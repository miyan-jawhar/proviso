"""
Upload & Live Audit Workbench
=============================
Upload an arbitrary vendor PDF/TXT contract and invoice CSV, index both live
into ChromaDB and SQLite/PostgreSQL, and execute the 3-agent compliance audit.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import (  # noqa: E402
    build_audit_alert_json,
    build_audit_brief_markdown,
    render_inline_login,
)

API_URL = os.getenv("BACKEND_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Upload & Audit — Proviso", page_icon=":material/upload_file:", layout="wide")

st.title("Upload Contract & Invoice Workbench")
st.caption(
    "Ingest any vendor contract PDF/TXT and invoice CSV into the live backend, "
    "then run the 3-agent Legal -> Finance -> Risk Synthesizer audit."
)

if not render_inline_login("upload_audit"):
    st.stop()

if st.session_state.get("user_role") != "admin":
    st.warning(
        "Uploading contracts and ledger CSVs modifies global validation state and requires an "
        "administrator session (`admin`). Sign out from the Home sidebar to switch accounts if needed."
    )

headers = {"Authorization": f"Bearer {st.session_state['auth_token']}"}

col_contract, col_invoices = st.columns(2)

_MAX_CLIENT_BYTES = 10 * 1024 * 1024

with col_contract:
    with st.container(border=True):
        st.subheader("1. Contract Ingestion (ChromaDB)")
        st.caption("Backend enforces a 10 MB per-file upload limit.")
        uploaded_contract = st.file_uploader(
            "Upload Vendor Contract (.pdf or .txt, max 10 MB)",
            type=["pdf", "txt"],
            key="contract_uploader",
        )
        vendor_override = st.text_input(
            "Vendor Legal Name (optional override)",
            placeholder="e.g., Acme Cloud Holdings Inc.",
            key="ingest_vendor_name",
        )
        currency_choice = st.selectbox("Contract Currency", ["USD", "INR", "GBP", "EUR"], index=0)

        oversize_contract = uploaded_contract is not None and len(uploaded_contract.getvalue()) > _MAX_CLIENT_BYTES
        if oversize_contract:
            st.error("Selected contract exceeds the 10 MB upload limit.")

        if st.button("Index Contract into ChromaDB", type="primary", disabled=uploaded_contract is None or oversize_contract):
            with st.spinner("Extracting clauses, term dates, and embeddings..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/contracts/ingest",
                        files={"file": (uploaded_contract.name, uploaded_contract.getvalue())},
                        data={"vendor_name": vendor_override, "currency": currency_choice},
                        headers=headers,
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        info = resp.json()
                        st.session_state["last_uploaded_vendor"] = info["vendor_name"]
                        st.session_state["last_ingest_info"] = info
                        st.success(
                            f"Indexed **{info['chunks_indexed']}** chunks for **{info['vendor_name']}** "
                            f"({info['pages_extracted']} page(s))."
                        )
                    else:
                        st.error(f"Ingestion failed ({resp.status_code}): {resp.text[:300]}")
                except requests.RequestException as exc:
                    st.error(f"Backend unreachable: {exc}")

        if "last_ingest_info" in st.session_state:
            info = st.session_state["last_ingest_info"]
            st.caption(
                f"Detected dates: `{info.get('effective_date') or 'N/A'}` to "
                f"`{info.get('expiry_date') or 'N/A'}` | "
                f"Caps found: `{info.get('extracted_caps')}`"
            )
            if info.get("has_stepped_or_conflicting_caps"):
                st.warning(
                    "Multiple or stepped cap values were detected — Legal Agent will safely "
                    "escalate for an effective-dated schedule instead of guessing one."
                )

with col_invoices:
    with st.container(border=True):
        st.subheader("2. Invoice Ledger Upload (SQL)")
        st.caption(
            "Supports `invoice_ref` to group multiple line items under one invoice plus "
            "`category`, `quantity`, `unit_rate`, and `recipient_name` for deterministic reconciliation."
        )
        sample_vendor = st.session_state.get("last_uploaded_vendor", "Acme Cloud Holdings Inc.")
        sample_csv = (
            "vendor_name,invoice_ref,invoice_date,amount_due,payment_status,category,quantity,unit_rate,recipient_name\n"
            f"{sample_vendor},INV-2025-0201,2025-02-10,12000.00,PAID,RETAINER,1,12000.00,\n"
            f"{sample_vendor},INV-2025-0201,2025-02-10,2500.00,PAID,OVERTIME_HOURS,10,250.00,\n"
            f"{sample_vendor},INV-2025-0301,2025-03-05,18500.00,OVERDUE,FIXED_FEE,1,18500.00,\n"
        )
        st.download_button(
            "Download Sample Invoice CSV Template",
            data=sample_csv,
            file_name="sample_invoices.csv",
            mime="text/csv",
        )
        uploaded_csv = st.file_uploader("Upload Invoice CSV (max 10 MB)", type=["csv"], key="invoice_csv_uploader")
        oversize_csv = uploaded_csv is not None and len(uploaded_csv.getvalue()) > _MAX_CLIENT_BYTES
        if oversize_csv:
            st.error("Selected CSV exceeds the 10 MB upload limit.")
        if st.button("Load Invoices into SQL Ledger", disabled=uploaded_csv is None or oversize_csv):
            with st.spinner("Validating and inserting invoice rows..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/invoices/upload",
                        files={"file": (uploaded_csv.name, uploaded_csv.getvalue())},
                        data={"default_vendor_name": sample_vendor},
                        headers=headers,
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        res = resp.json()
                        st.success(
                            f"Inserted **{res['inserted_invoices']}** invoices for: "
                            + ", ".join(res["vendors_updated"])
                        )
                    else:
                        st.error(f"Upload failed ({resp.status_code}): {resp.text[:300]}")
                except requests.RequestException as exc:
                    st.error(f"Backend unreachable: {exc}")

st.divider()
st.subheader("3. Run Cross-Domain Compliance Audit")

target_vendor = st.text_input(
    "Vendor to audit",
    value=st.session_state.get("last_uploaded_vendor", "Mcclain, Miller and Henderson"),
    key="upload_audit_vendor",
)
audit_query = f"Are we overpaying {target_vendor} based on their contract terms?"
st.caption(f"Audit query: `{audit_query}`")

if st.button("Run Live 3-Agent Audit", type="primary"):
    with st.spinner("Executing supervisor -> legal_agent -> finance_agent -> risk_synthesizer..."):
        try:
            resp = requests.post(
                f"{API_URL}/query",
                json={"query": audit_query},
                headers=headers,
                timeout=120,
            )
            if resp.status_code == 200:
                st.session_state["last_upload_audit"] = (audit_query, resp.json())
            else:
                st.error(f"Audit failed ({resp.status_code}): {resp.text[:300]}")
        except requests.RequestException as exc:
            st.error(f"Backend unreachable: {exc}")

if "last_upload_audit" in st.session_state:
    q_text, audit_res = st.session_state["last_upload_audit"]
    st.markdown(audit_res.get("answer", ""))

    if audit_res.get("review_escalations"):
        for esc in audit_res["review_escalations"]:
            st.warning(f"[{esc.get('reason_code', '')}] {esc.get('reason', '')}")

    dcol1, dcol2 = st.columns(2)
    with dcol1:
        st.download_button(
            "Download Audit Brief (.md)",
            data=build_audit_brief_markdown(q_text, audit_res),
            file_name="proviso_audit_brief.md",
            mime="text/markdown",
            key="dl_upload_brief",
        )
    with dcol2:
        st.download_button(
            "Download Incident Alert Payload (.json)",
            data=build_audit_alert_json(q_text, audit_res),
            file_name="proviso_audit_alert.json",
            mime="application/json",
            key="dl_upload_json",
        )
