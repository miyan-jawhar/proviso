"""A focused, deterministic demonstration of Proviso's cap-compliance policy."""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import (  # noqa: E402
    API_URL,
    api_get,
    build_audit_alert_json,
    build_audit_brief_markdown,
    currency_symbol,
    render_inline_login,
)

st.set_page_config(page_title="Proof view — Proviso", page_icon=":material/verified:", layout="wide")

st.title("Proof view")
st.caption("Same ledger. Same vendor. One flawed comparison versus one contract-valid decision.")

if not render_inline_login("proof"):
    st.stop()

if "audit_results_by_vendor" not in st.session_state:
    st.session_state["audit_results_by_vendor"] = {}

vendors_payload = api_get("/analytics/vendors")
overview_payload = api_get("/analytics/cost-overview")

if not vendors_payload or not overview_payload:
    st.error("Unable to load vendor contracts and ledger records from the API.")
    st.stop()

contracts_df = pd.DataFrame(vendors_payload)
monthly_all = pd.DataFrame(overview_payload.get("monthly_vendor_records", []))
avg_by_vendor = overview_payload.get("average_invoice_by_vendor", {})

default_vendor = "Mcclain, Miller and Henderson"
vendor_names = contracts_df["vendor_name"].sort_values().tolist()
default_index = vendor_names.index(default_vendor) if default_vendor in vendor_names else 0
selected_vendor = st.selectbox(
    "Vendor",
    vendor_names,
    index=default_index,
    help="The default vendor demonstrates why an invoice average cannot test a monthly contract cap.",
)

contract = contracts_df.loc[contracts_df["vendor_name"] == selected_vendor].iloc[0]
vendor_id = int(contract["vendor_id"])
eff_raw = contract.get("effective_date")
exp_raw = contract.get("expiry_date")
effective_date = pd.Timestamp(eff_raw) if pd.notna(eff_raw) and eff_raw else None
expiry_date = pd.Timestamp(exp_raw) if pd.notna(exp_raw) and exp_raw else None
cap_raw = contract.get("monthly_cap")
monthly_cap = float(cap_raw) if pd.notna(cap_raw) else 0.0
currency_code = str(contract.get("currency") or "INR")
currency_sym = currency_symbol(currency_code)

monthly = (
    monthly_all.loc[monthly_all["vendor_id"] == vendor_id].sort_values("month").copy()
    if not monthly_all.empty
    else pd.DataFrame(columns=["month", "monthly_invoiced", "monthly_cap", "excess", "invoice_count", "is_breach"])
)
monthly["decision"] = (
    monthly["is_breach"].map({True: "Breach", False: "Within cap"})
    if not monthly.empty and "is_breach" in monthly.columns
    else (monthly["excess"].gt(0).map({True: "Breach", False: "Within cap"}) if not monthly.empty else [])
)
breaches = monthly.loc[monthly["decision"] == "Breach"].copy() if not monthly.empty else pd.DataFrame()
mismatches_by_vendor = {
    int(m["vendor_id"]): m
    for m in (overview_payload.get("currency_mismatches") or [])
    if m.get("vendor_id") is not None
}
vendor_mismatch = mismatches_by_vendor.get(vendor_id)
fp_eliminated_count = (
    int(monthly["false_positive_prevented"].fillna(False).astype(bool).sum())
    if not monthly.empty and "false_positive_prevented" in monthly.columns
    else 0
)

average_invoice = float(avg_by_vendor.get(str(vendor_id), 0.0))
naive_says_no_breach = average_invoice <= monthly_cap
total_valid_invoices = int(monthly["invoice_count"].sum()) if not monthly.empty else 0

left, right = st.columns(2, vertical_alignment="top")
with left:
    with st.container(border=True):
        st.subheader(":material/error: Naïve baseline")
        st.caption("This comparison is intentionally flawed: it compares an invoice average with a monthly policy limit.")
        st.metric("Average contract-valid invoice", f"{currency_sym}{average_invoice:,.0f}", border=True)
        st.metric("Monthly contract cap", f"{currency_sym}{monthly_cap:,.0f}", border=True)
        if naive_says_no_breach:
            st.warning("Naïve result: no breach detected.")
        else:
            st.warning("Naïve result: a breach may exist, but this still does not test monthly compliance.")
        if not breaches.empty and naive_says_no_breach:
            st.error("This is wrong for the contract policy: several calendar-month totals exceed the cap.")
        else:
            st.info("An average cannot establish monthly compliance, even when it happens to agree with the result.")

with right:
    with st.container(border=True):
        st.subheader(":material/verified: Proviso decision")
        st.caption("Contract-valid invoices are summed by calendar month and reconciled against cited allowances.")
        st.metric("Breach months", len(breaches), border=True)
        st.metric(
            "Largest monthly excess",
            f"{currency_sym}{breaches['excess'].max():,.0f}" if not breaches.empty else f"{currency_sym}0",
            border=True,
        )
        if fp_eliminated_count > 0:
            st.info(
                f"Line-item algebra prevented {fp_eliminated_count} false-positive retainer alert(s) "
                "using documented overtime/expense/milestone/recipient allowances."
            )
        if vendor_mismatch:
            mm_currs = ", ".join(vendor_mismatch.get("mismatched_currencies") or [])
            st.warning(
                f"Currency mismatch: invoices carry `{mm_currs}` while contract specifies "
                f"`{vendor_mismatch.get('contract_currency')}`. Cross-currency cap comparison is withheld."
            )
        elif breaches.empty:
            st.success("No contract-valid calendar month exceeds the cap.")
        else:
            st.error(f"Cap exceeded in {len(breaches)} contract-valid calendar month(s).")
        st.caption("The conclusion is deterministic: no LLM arithmetic or average-invoice heuristic is involved.")

st.space("small")
with st.container(border=True):
    st.subheader("Contract-to-spend proof")
    evidence, computation, outcome = st.columns(3, vertical_alignment="top")
    with evidence:
        st.markdown("**1. Contract evidence**")
        st.write(contract.get("filename", "Unknown"))
        term_str = (
            f"{effective_date:%d %b %Y} to {expiry_date:%d %b %Y}"
            if effective_date is not None and expiry_date is not None
            else "Contract dates unavailable"
        )
        st.caption(f"{contract.get('contract_number', '?')} · {term_str}")
        if not monthly.empty and "monthly_cap" in monthly.columns and monthly["monthly_cap"].nunique() > 1:
            lo_cap = float(monthly["monthly_cap"].min())
            hi_cap = float(monthly["monthly_cap"].max())
            st.caption(f"Indexed term: monthly limits range from {currency_sym}{lo_cap:,.0f} to {currency_sym}{hi_cap:,.0f} (stepped/reconciled).")
        else:
            st.caption(f"Indexed term: maximum monthly limit of {currency_sym}{monthly_cap:,.0f}.")
    with computation:
        st.markdown("**2. Constrained computation**")
        st.write(f"{total_valid_invoices:,} contract-valid invoices")
        st.caption(f"Grouped into {len(monthly)} vendor-month records; dates outside the term are excluded.")
    with outcome:
        st.markdown("**3. Evidence-bounded outcome**")
        st.write("No over-cap month found" if breaches.empty else f"{len(breaches)} months require review")
        st.caption("Page-level retrieval citations and the agent trace are available through the authenticated Chat route.")

if not monthly.empty:
    bars = alt.Chart(monthly).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("month:N", title="Contract-valid calendar month", sort=None),
        y=alt.Y("monthly_invoiced:Q", title=f"Invoice total ({currency_code})"),
        color=alt.Color(
            "decision:N",
            scale=alt.Scale(domain=["Within cap", "Breach"], range=["#4C78A8", "#E45756"]),
            legend=alt.Legend(title="Decision"),
        ),
        tooltip=[
            alt.Tooltip("month:N", title="Month"),
            alt.Tooltip("monthly_invoiced:Q", title="Monthly invoices", format=",.2f"),
            alt.Tooltip("monthly_cap:Q", title="Contract cap", format=",.2f"),
            alt.Tooltip("excess:Q", title="Excess", format=",.2f"),
            alt.Tooltip("invoice_count:Q", title="Invoices"),
        ],
    )
    cap_rule = alt.Chart(monthly).mark_line(
        color="#F2A900", strokeDash=[6, 4], strokeWidth=2, point=True
    ).encode(
        x=alt.X("month:N", sort=None),
        y="monthly_cap:Q",
    )
    st.altair_chart(
        (bars + cap_rule).properties(height=360, title="Monthly invoice totals against the cited cap"),
        width="stretch",
    )

if not breaches.empty:
    st.subheader("Exact breach months")
    breach_display = breaches[["month", "monthly_invoiced", "monthly_cap", "excess", "invoice_count"]].rename(
        columns={
            "month": "Month",
            "monthly_invoiced": "Invoice total",
            "monthly_cap": "Contract cap",
            "excess": "Variance",
            "invoice_count": "Invoices",
        }
    )
    st.dataframe(
        breach_display,
        column_config={
            "Invoice total": st.column_config.NumberColumn(format=f"{currency_sym}%,.2f"),
            "Contract cap": st.column_config.NumberColumn(format=f"{currency_sym}%,.2f"),
            "Variance": st.column_config.NumberColumn(format=f"{currency_sym}%,.2f"),
            "Invoices": st.column_config.NumberColumn(format="%d"),
        },
        hide_index=True,
        width="stretch",
    )

with st.expander("Show the read-only SQL shape", expanded=False):
    st.caption("Equivalent parameterized SQLite query used for this bounded calculation. The Finance Agent records its executed SQL in Chat responses.")
    st.code(
        """SELECT
    strftime('%Y-%m', i.invoice_date) AS invoice_month,
    SUM(i.amount_due) AS monthly_invoiced,
    ? AS monthly_cap,
    SUM(i.amount_due) - ? AS excess
FROM invoices AS i
WHERE i.vendor_id = ?
  AND i.invoice_date BETWEEN ? AND ?
GROUP BY invoice_month
HAVING SUM(i.amount_due) > ?
ORDER BY invoice_month;""",
        language="sql",
    )
    st.code(
        f"Parameters: monthly_cap={monthly_cap:.2f}, vendor_id={vendor_id}, "
        f"effective_date={effective_date.date() if effective_date is not None else 'N/A'}, "
        f"expiry_date={expiry_date.date() if expiry_date is not None else 'N/A'}",
        language="text",
    )

st.caption("Synthetic demonstration fixture. This view validates the contract-month policy; it is not evidence of real-world savings or independently measured accuracy.")

# ── Live Agent Audit Hub ───────────────────────────────────────────────────────
st.divider()
st.subheader("🤖 Live Agent Audit")
st.caption(
    "Trigger the full 3-agent pipeline for this vendor. "
    "Legal Agent retrieves contract clauses (RAG) → Finance Agent queries the ledger (SQL) "
    "→ Risk Synthesizer compiles a scorecard."
)

_col_status, _col_signout = st.columns([4, 1])
with _col_status:
    st.success(f"✓ Signed in as **{st.session_state.get('username') or 'authenticated user'}**")
with _col_signout:
    if st.button("Sign out", key="audit_signout"):
        st.session_state["auth_token"] = None
        st.session_state["username"] = ""
        st.session_state["user_role"] = "analyst"
        st.session_state["audit_results_by_vendor"] = {}
        st.rerun()

audit_queries = {
    f"Are we overpaying {selected_vendor} based on their contract terms?":
        "Cross-domain: cap audit (Legal → Finance → Risk Synthesizer)",
    f"What is the monthly billing cap for {selected_vendor}?":
        "Legal: cap extraction (RAG)",
    f"Does {selected_vendor} have a GDPR data protection clause?":
        "Legal: GDPR check (RAG)",
    f"Show me invoice totals for {selected_vendor} by month":
        "Finance: spend analysis (SQL)",
}
query_label = st.selectbox(
    "Audit query",
    list(audit_queries.keys()),
    format_func=lambda q: f"{audit_queries[q]}",
    key="audit_query_select",
)
st.caption(f"Query: *{query_label}*")

if st.button(
    f"🔍 Run Agent Audit for {selected_vendor}",
    type="primary",
    key="run_audit_btn",
):
    with st.spinner("Running 3-agent pipeline… Legal Agent → Finance Agent → Risk Synthesizer"):
        try:
            resp = requests.post(
                f"{API_URL}/query",
                json={"query": query_label},
                headers={"Authorization": f"Bearer {st.session_state['auth_token']}"},
                timeout=120,
            )
            if resp.status_code == 401:
                st.session_state["auth_token"] = None
                st.error("Session expired — please sign in again.")
                st.rerun()
            elif resp.status_code == 200:
                st.session_state["audit_results_by_vendor"][selected_vendor] = {
                    "query": query_label,
                    "response": resp.json(),
                }
            else:
                st.error(f"Agent error {resp.status_code}: {resp.text[:300]}")
        except Exception as exc:
            st.error(f"Backend unreachable: {exc}")

_vendor_audit = st.session_state["audit_results_by_vendor"].get(selected_vendor)
if _vendor_audit:
    result = _vendor_audit["response"]
    query_used = _vendor_audit["query"]

    st.markdown(f"**Query:** *{query_used}*")
    st.markdown("---")

    scorecard = result.get("risk_scorecard")
    if scorecard and isinstance(scorecard, dict):
        severity = scorecard.get("overall_severity", "UNKNOWN")
        _sev_icons = {
            "CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢", "UNKNOWN": "⚪",
        }
        icon = _sev_icons.get(severity, "⚪")

        with st.container(border=True):
            st.markdown(f"### {icon} Risk Scorecard — Overall: **{severity}**")
            st.caption(
                f"Method: {scorecard.get('synthesis_method', '?')} · "
                f"Citations: {scorecard.get('evidence_summary', {}).get('citations_count', 0)}"
            )
            dims = scorecard.get("risk_dimensions", [])
            if dims:
                for dim in dims:
                    dim_sev = dim.get("severity", "?")
                    dim_icon = _sev_icons.get(dim_sev, "⚪")
                    dcol1, dcol2 = st.columns([1.8, 3.2])
                    with dcol1:
                        st.markdown(f"**{dim.get('dimension', 'Risk')}**")
                        st.markdown(f"### {dim_icon} {dim_sev}")
                    with dcol2:
                        st.write(dim.get("finding", ""))
                        st.caption(f"Evidence: {dim.get('evidence_type', 'N/A')}")
            actions = scorecard.get("recommended_actions", [])
            if actions:
                st.markdown("**Recommended Actions:**")
                for action in actions:
                    st.markdown(f"- {action}")

    answer = result.get("answer", "")
    if answer:
        with st.container(border=True):
            st.markdown("### 📋 Agent Response")
            st.markdown(answer)

    sources = result.get("cited_sources", [])
    if sources:
        with st.expander(f"📄 Contract Citations ({len(sources)})", expanded=False):
            for src in sources:
                st.markdown(
                    f"**{src.get('filename', 'Unknown')}** "
                    f"p.{src.get('page_number', '?')} — "
                    f"*{src.get('vendor_name', '')}*"
                )
                if src.get("clause"):
                    st.caption(f"> {src['clause'][:200]}")

    sql_queries = result.get("sql_queries", [])
    if sql_queries:
        with st.expander(f"🗄️ Executed SQL ({len(sql_queries)})", expanded=False):
            for sql in sql_queries:
                st.code(sql, language="sql")

    trace = result.get("agent_trace", [])
    if trace:
        with st.expander(f"🔗 Agent Trace ({len(trace)} steps)", expanded=False):
            for step in trace:
                role = step.get("agent", step.get("role", "?"))
                content = step.get("action", step.get("content", ""))[:300]
                st.markdown(f"**{role}:** {content}")

    errors = result.get("error_log", [])
    escalations = result.get("review_escalations", [])
    if errors or escalations:
        with st.expander("⚠️ Flags & Escalations", expanded=False):
            for e in errors:
                st.warning(e)
            for esc in escalations:
                st.error(
                    f"**{esc.get('agent', 'agent')}** [{esc.get('reason_code', '')}]: "
                    f"{esc.get('reason', '')}"
                )

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Audit Brief (.md)",
            data=build_audit_brief_markdown(query_used, result),
            file_name="proviso_proof_audit_brief.md",
            mime="text/markdown",
            key="proof_dl_md",
        )
    with dl2:
        st.download_button(
            "Download Incident Alert (.json)",
            data=build_audit_alert_json(query_used, result),
            file_name="proviso_proof_alert.json",
            mime="application/json",
            key="proof_dl_json",
        )

st.caption("Synthetic demonstration fixture. This view validates the contract-month policy; it is not evidence of real-world savings or independently measured accuracy.")
