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


def _post_authenticated(
    path: str,
    *,
    headers: dict[str, str],
    action_label: str,
    **kwargs,
) -> dict | None:
    """Execute authenticated POST, clearing stale JWT on 401 before rerunning."""
    try:
        resp = requests.post(f"{API_URL}{path}", headers=headers, **kwargs)
        if resp.status_code == 401:
            st.session_state["auth_token"] = None
            st.warning("Session expired — please sign in again.")
            st.rerun()
            return None
        if resp.status_code == 200:
            return resp.json()
        st.error(f"{action_label} failed ({resp.status_code}): {resp.text[:300]}")
    except requests.RequestException as exc:
        st.error(f"Backend unreachable: {exc}")
    return None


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
                info = _post_authenticated(
                    "/contracts/ingest",
                    headers=headers,
                    action_label="Ingestion",
                    files={"file": (uploaded_contract.name, uploaded_contract.getvalue())},
                    data={"vendor_name": vendor_override, "currency": currency_choice},
                    timeout=120,
                )
                if info:
                    st.session_state["last_uploaded_vendor"] = info["vendor_name"]
                    st.session_state["last_ingest_info"] = info
                    st.success(
                        f"Indexed **{info['chunks_indexed']}** chunks for **{info['vendor_name']}** "
                        f"({info['pages_extracted']} page(s))."
                    )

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
        st.subheader("2. Invoice Ledger Upload (CSV or PDF)")
        st.caption(
            "Upload structured CSVs (`invoice_ref`, `currency`, `category`, `quantity`, `unit_rate`, `recipient_name`) "
            "or vendor PDF invoices (table geometry + CPU RapidOCR for scans, currency check, and total reconciliation)."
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
        uploaded_inv = st.file_uploader(
            "Upload Invoice (.csv or .pdf, max 10 MB)",
            type=["csv", "pdf"],
            key="invoice_csv_uploader",
        )
        oversize_inv = uploaded_inv is not None and len(uploaded_inv.getvalue()) > _MAX_CLIENT_BYTES
        if oversize_inv:
            st.error("Selected invoice exceeds the 10 MB upload limit.")
        if st.button("Load Invoices into SQL Ledger", disabled=uploaded_inv is None or oversize_inv):
            is_pdf_invoice = Path(uploaded_inv.name).suffix.lower() == ".pdf"
            endpoint = "/invoices/ingest-pdf" if is_pdf_invoice else "/invoices/upload"
            spinner_msg = (
                "Extracting and reconciling PDF invoice line items..."
                if is_pdf_invoice
                else "Validating and inserting invoice rows..."
            )
            with st.spinner(spinner_msg):
                res = _post_authenticated(
                    endpoint,
                    headers=headers,
                    action_label="Upload",
                    files={"file": (uploaded_inv.name, uploaded_inv.getvalue())},
                    data={"default_vendor_name": sample_vendor},
                    timeout=30,
                )
                if res:
                    st.success(
                        f"Inserted **{res['inserted_invoices']}** invoices "
                        f"({res.get('inserted_line_items', 0)} line items) for: "
                        + ", ".join(res["vendors_updated"])
                    )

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
        audit_payload = _post_authenticated(
            "/query",
            headers=headers,
            action_label="Audit",
            json={"query": audit_query},
            timeout=120,
        )
        if audit_payload:
            st.session_state["last_upload_audit"] = (audit_query, audit_payload)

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
