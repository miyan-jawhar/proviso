"""
Cost Analytics
===============
Payment anomaly detection, contract cap vs actual spend, and overpayment analysis
backed by live SQL queries through the authenticated backend API.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import api_get, currency_symbol, render_inline_login  # noqa: E402

st.set_page_config(page_title="Cost Analytics — Proviso", page_icon="💰", layout="wide")

st.markdown("""
<style>
    .cost-header {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    .cost-header h2 { color: white; margin: 0; }
    .cost-header p { color: rgba(255,255,255,0.85); margin: 0.3rem 0 0 0; }
</style>
<div class="cost-header">
    <h2>💰 Cost Analytics & Anomaly Detection</h2>
    <p>Contract cap compliance, overpayment detection, payment trend analysis</p>
</div>
""", unsafe_allow_html=True)

if not render_inline_login("cost"):
    st.stop()

overview = api_get("/analytics/cost-overview")
if not overview:
    st.warning("Cost overview could not be loaded from the backend API.")
    st.stop()

monthly_vendor_raw = overview.get("monthly_vendor_records", [])
totals_by_currency = overview.get("totals_by_currency") or {}
available_currencies = (
    sorted(totals_by_currency.keys())
    if totals_by_currency
    else sorted({str(r.get("currency") or "INR") for r in monthly_vendor_raw}) or ["INR"]
)
default_currency = str(overview.get("totals_currency") or available_currencies[0])

if len(available_currencies) > 1:
    st.info(
        f"Multiple ledger currencies detected ({', '.join(available_currencies)}). "
        "Totals and charts are scoped per currency without unscaled cross-currency addition."
    )
    selected_currency = st.selectbox(
        "Currency Scope",
        available_currencies,
        index=available_currencies.index(default_currency) if default_currency in available_currencies else 0,
        key="cost_currency_scope",
    )
else:
    selected_currency = available_currencies[0]

for mismatch in overview.get("currency_mismatches") or []:
    st.warning(
        f"Currency mismatch for **{mismatch.get('vendor_name', 'vendor')}**: "
        f"contract uses `{mismatch.get('contract_currency')}` while invoices carry "
        f"`{', '.join(mismatch.get('mismatched_currencies') or [])}`; held out of cap math."
    )

scoped_totals = totals_by_currency.get(selected_currency, overview.get("totals", {}))
total_spend = float(scoped_totals.get("total_invoiced", 0.0))
paid_total = float(scoped_totals.get("paid", 0.0))
overdue_total = float(scoped_totals.get("overdue", 0.0))
pending_total = float(scoped_totals.get("pending", 0.0))
monthly_vendor = pd.DataFrame(monthly_vendor_raw)
if not monthly_vendor.empty and "currency" in monthly_vendor.columns:
    monthly_vendor = monthly_vendor[monthly_vendor["currency"] == selected_currency].copy()
recon_summary = overview.get("reconciliation_summary", {})
if not monthly_vendor.empty and "false_positive_prevented" in monthly_vendor.columns:
    fp_eliminated_total = int(monthly_vendor["false_positive_prevented"].eq(True).sum())
elif len(available_currencies) <= 1:
    fp_eliminated_total = int(recon_summary.get("false_positives_eliminated") or 0)
else:
    fp_eliminated_total = 0

unit_sym = currency_symbol(selected_currency)
unit_label = selected_currency

def _fmt_spend(val: float) -> str:
    if selected_currency == "INR":
        return f"₹{val/1e7:.1f} Cr"
    return f"{unit_sym}{val:,.0f}"

# ── KPI Row ────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric(f"Total Invoiced ({selected_currency})", _fmt_spend(total_spend))
with c2:
    pct_paid = f"{paid_total/total_spend*100:.0f}%" if total_spend else "0%"
    st.metric("Paid", _fmt_spend(paid_total), delta=pct_paid)
with c3:
    pct_overdue = f"-{overdue_total/total_spend*100:.1f}%" if total_spend else "0%"
    st.metric("Overdue", _fmt_spend(overdue_total), delta=pct_overdue, delta_color="inverse")
with c4:
    st.metric("Pending", _fmt_spend(pending_total))
with c5:
    st.metric(
        "False Positives Prevented",
        fp_eliminated_total,
        help="Months where line-item allowances reconciled gross excess cleanly.",
    )

st.markdown("---")

# ── Monthly Payment Trends ────────────────────────────────────────
st.markdown("### 📈 Monthly Payment Trends")
series_by_currency = overview.get("monthly_status_series_by_currency") or {}
monthly = pd.DataFrame(
    series_by_currency.get(selected_currency, overview.get("monthly_status_series", []))
)
if not monthly.empty:
    fig_trend = px.area(
        monthly,
        x="month",
        y="amount_due",
        color="payment_status",
        color_discrete_map={"PAID": "#2ed573", "PENDING": "#ffa502", "OVERDUE": "#ff4757"},
        labels={"amount_due": f"Amount ({unit_label})", "month": "Month"},
    )
    fig_trend.update_layout(
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ccc"),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
        legend=dict(orientation="h", y=1.1),
        margin=dict(t=10, l=10, r=10, b=40),
    )
    st.plotly_chart(fig_trend, use_container_width=True)
else:
    st.info("No invoice records found in ledger.")

st.markdown("---")

# ── Contract Cap vs Actual Spend ──────────────────────────────────
st.markdown("### 🔴 Contract Cap vs Actual Payments")

avg_by_vendor = overview.get("average_invoice_by_vendor", {})

if not monthly_vendor.empty:
    breach_months = monthly_vendor[monthly_vendor["is_breach"]].copy()
    demo_vendor_name = "Mcclain, Miller and Henderson"
    demo_months = monthly_vendor[monthly_vendor["vendor_name"] == demo_vendor_name].sort_values("month")
    if not demo_months.empty:
        demo_vid = str(int(demo_months["vendor_id"].iloc[0]))
        demo_cap = float(demo_months["monthly_cap"].iloc[0])
        demo_curr = str(demo_months["currency"].iloc[0]) if "currency" in demo_months.columns else "INR"
        demo_sym = currency_symbol(demo_curr)
        average_invoice = float(avg_by_vendor.get(demo_vid, 0.0))
        demo_breaches = demo_months[demo_months["is_breach"]]

        st.markdown("### 🎬 Why average-invoice logic fails")
        st.caption(
            "This is an intentionally rejected baseline. Contract policy compares a "
            "calendar-month total with the cited monthly cap, not an individual-invoice average."
        )
        naive_col, evidence_col = st.columns(2)
        with naive_col:
            st.metric("Naïve average invoice", f"{demo_sym}{average_invoice:,.0f}")
            st.metric("Monthly contract cap", f"{demo_sym}{demo_cap:,.0f}")
            st.warning("Naïve conclusion: no breach — incorrect policy test.")
        with evidence_col:
            st.metric("Policy-aware breach months", len(demo_breaches))
            st.metric(
                "Largest monthly excess",
                f"{demo_sym}{demo_breaches['excess'].max():,.0f}" if not demo_breaches.empty else f"{demo_sym}0",
            )
            st.error("Correct conclusion: the cited cap was exceeded in calendar-month totals.")

        demo_chart = go.Figure()
        demo_chart.add_trace(go.Bar(
            name="Monthly invoices",
            x=demo_months["month"],
            y=demo_months["monthly_invoiced"],
            marker_color=["#ff4757" if value > demo_cap else "#667eea" for value in demo_months["monthly_invoiced"]],
        ))
        demo_chart.add_hline(
            y=demo_cap,
            line_color="#ffa502",
            line_dash="dash",
            annotation_text="Cited monthly cap",
        )
        demo_chart.update_layout(
            height=330,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#ccc"),
            yaxis=dict(title=f"Amount ({demo_curr})", gridcolor="rgba(255,255,255,0.05)"),
            xaxis=dict(title="Contract-valid calendar month", showgrid=False),
            margin=dict(t=35, l=10, r=10, b=40),
        )
        st.plotly_chart(demo_chart, use_container_width=True)

    st.markdown("---")
    if not breach_months.empty:
        if "currency" not in breach_months.columns:
            breach_months["currency"] = "INR"
        cap_df = (
            breach_months.groupby(["vendor_id", "vendor_name", "currency"], as_index=False)
            .agg(
                monthly_cap=("monthly_cap", "max"),
                breach_months=("month", "count"),
                highest_monthly_invoiced=("monthly_invoiced", "max"),
                overpayment=("excess", "sum"),
                largest_monthly_excess=("excess", "max"),
            )
        )
        over_vendors = cap_df.sort_values("overpayment", ascending=False).head(15)

        fig_cap = go.Figure()
        fig_cap.add_trace(go.Bar(
            name="Contract Cap",
            x=over_vendors["vendor_name"],
            y=over_vendors["monthly_cap"],
            marker_color="#667eea",
        ))
        fig_cap.add_trace(go.Bar(
            name="Highest Invoiced Month",
            x=over_vendors["vendor_name"],
            y=over_vendors["highest_monthly_invoiced"],
            marker_color="#ff4757",
        ))
        fig_cap.update_layout(
            barmode="group",
            height=450,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#ccc"),
            xaxis=dict(tickangle=-45, showgrid=False),
            yaxis=dict(title=f"Amount ({unit_label})", showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
            legend=dict(orientation="h", y=1.1),
            margin=dict(t=10, l=10, r=10, b=100),
        )
        st.plotly_chart(fig_cap, use_container_width=True)

        st.markdown("#### 💸 Overpayment Summary")
        display_df = over_vendors[[
            "vendor_name", "currency", "monthly_cap", "breach_months", "highest_monthly_invoiced",
            "largest_monthly_excess", "overpayment",
        ]].copy()
        display_df.columns = [
            "Vendor", "Currency", "Monthly Cap", "Breach Months", "Highest Invoiced Month",
            "Largest Monthly Excess", "Total Excess Across Breach Months",
        ]
        st.dataframe(display_df.round(0), use_container_width=True, hide_index=True)

        with st.expander("Show vendor-month calculations", expanded=False):
            monthly_display = breach_months[[
                "vendor_name", "month", "monthly_cap", "monthly_invoiced", "excess", "invoice_count",
            ]].sort_values(["vendor_name", "month"])
            st.dataframe(monthly_display.round(0), use_container_width=True, hide_index=True)
    else:
        st.success("✅ No vendors are exceeding their contract caps.")
else:
    st.info("Contract cap data not available.")

st.markdown("---")

# ── Invoice Amount Distribution (Anomaly Scatter) ─────────────────
st.markdown("### 🎯 Invoice Amount Distribution & Outliers")
sample_df = pd.DataFrame(overview.get("invoice_sample", []))
if not sample_df.empty and "currency" in sample_df.columns:
    sample_df = sample_df[sample_df["currency"] == selected_currency].copy()
if not sample_df.empty:
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        status_filter = st.multiselect(
            "Payment Status", ["PAID", "PENDING", "OVERDUE"],
            default=["PAID", "PENDING", "OVERDUE"],
        )
    with col_f2:
        top_n = st.slider("Top N vendors by spend", 5, 50, 20)

    filtered = sample_df[sample_df["payment_status"].isin(status_filter)]
    top_vendors = filtered.groupby("vendor_name")["amount_due"].sum().nlargest(top_n).index
    filtered_top = filtered[filtered["vendor_name"].isin(top_vendors)]

    fig_scatter = px.scatter(
        filtered_top,
        x="invoice_date",
        y="amount_due",
        color="payment_status",
        hover_data=["vendor_name"],
        color_discrete_map={"PAID": "#2ed573", "PENDING": "#ffa502", "OVERDUE": "#ff4757"},
        opacity=0.6,
        labels={"amount_due": f"Invoice Amount ({unit_label})", "invoice_date": "Date"},
    )
    fig_scatter.update_layout(
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ccc"),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
        legend=dict(orientation="h", y=1.1),
        margin=dict(t=10, l=10, r=10, b=40),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# ── Duplicate Payment Detection ───────────────────────────────────
st.markdown("---")
st.markdown("### 🔍 Potential Duplicate Payments")
dups = pd.DataFrame(overview.get("duplicate_payments", []))
if not dups.empty and "currency" in dups.columns:
    dups = dups[dups["currency"] == selected_currency].copy()
if not dups.empty:
    st.error(f"⚠️ Found {len(dups)} potential duplicate payment entries!")
    dups_disp = dups[["vendor_name", "invoice_date", "amount_due", "occurrences"]].copy()
    dups_disp.columns = ["Vendor", "Date", "Amount", "Occurrences"]
    st.dataframe(dups_disp, use_container_width=True, hide_index=True)
else:
    st.success("✅ No duplicate payments detected.")
