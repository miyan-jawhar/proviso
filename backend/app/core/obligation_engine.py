"""Executable obligation algebra and line-item invoice reconciliation engine.

Compiles contract terms (`hard_cap`, `fixed_retainer`, `fixed_installment`,
`stepped_schedule`) and extracted modifiers (`overtime_hours_threshold`,
`overtime_hourly_rate`, `reimbursable_expenses`, `reimbursement_cap`,
`aggregate_cap`, `milestone_bonus`, `upfront_deposit`,
`per_recipient_multiplier`) into deterministic monthly & cumulative ledger
reconciliations without calling an LLM on dollar math.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Any, Iterable, Mapping

from app.core.cap_compliance import _as_date, _resolve_tier_cap

_BASE_CATEGORIES = {"RETAINER", "FIXED_FEE"}
_OVERTIME_CATEGORY = "OVERTIME_HOURS"
_EXPENSE_CATEGORY = "EXPENSE_REIMBURSEMENT"
_MILESTONE_CATEGORIES = {"MILESTONE", "DEPOSIT"}
_CREDIT_CATEGORIES = {"CREDIT_MEMO", "SLA_CREDIT"}


def reconcile_contract_ledger(
    contract: Mapping[str, Any],
    invoices: Iterable[Mapping[str, Any]],
    line_items: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Reconcile invoices and optional line items against compiled contract obligations.

    Enforces currency match verification, calendar-month cap / stepped-schedule
    allowances, authorized overtime, pass-through expenses, milestones/deposits,
    per-recipient splits, YoY CPI escalation ceilings, cancellation notice cutoffs,
    and verified negative credit-memo / SLA-credit netting without LLM math.
    """
    effective_date = _as_date(contract["effective_date"])
    expiry_date = _as_date(contract["expiry_date"])
    base_cap = float(contract.get("monthly_cap") or 0.0)
    contract_currency = str(contract.get("currency") or "").strip().upper()
    obligation_type = str(contract.get("obligation_type") or "hard_cap")
    modifiers = dict(contract.get("contract_modifiers") or {})
    tier_spec = {
        "monthly_cap": base_cap,
        "cap_tiers": list(contract.get("cap_tiers") or []),
    }

    ot_threshold = float(modifiers.get("overtime_hours_threshold") or 0.0)
    ot_rate = float(modifiers.get("overtime_hourly_rate") or 0.0)
    allows_overtime = ot_rate > 0.0
    allows_expenses = bool(modifiers.get("reimbursable_expenses") or modifiers.get("reimbursement_cap"))
    reimbursement_cap = (
        float(modifiers["reimbursement_cap"])
        if modifiers.get("reimbursement_cap") is not None
        else None
    )
    aggregate_cap = (
        float(modifiers["aggregate_cap"])
        if modifiers.get("aggregate_cap") is not None
        else None
    )
    milestone_allowance = float(modifiers.get("milestone_bonus") or 0.0)
    allows_deposit = bool(modifiers.get("upfront_deposit") or modifiers.get("milestone_credits"))
    recipient_multiplier = int(modifiers.get("per_recipient_multiplier") or 1)
    esc_cap_pct = (
        float(modifiers["escalation_cap_pct"])
        if modifiers.get("escalation_cap_pct") is not None
        else None
    )
    auto_renew = bool(modifiers.get("auto_renew"))
    cutoff_raw = modifiers.get("cancellation_cutoff_date")
    cancellation_cutoff = (
        _as_date(cutoff_raw)
        if isinstance(cutoff_raw, str) and cutoff_raw
        else None
    )

    inv_list = list(invoices)
    item_list = list(line_items)
    if contract_currency:
        mismatched_currencies: set[str] = set()
        for row in (*inv_list, *item_list):
            row_curr = str(row.get("currency") or "").strip().upper()
            if row_curr and row_curr != contract_currency:
                mismatched_currencies.add(row_curr)
        if mismatched_currencies:
            return {
                "obligation_type": obligation_type,
                "currency_mismatch": True,
                "contract_currency": contract_currency,
                "mismatched_currencies": sorted(mismatched_currencies),
                "aggregate_cap": aggregate_cap,
                "cumulative_spend": 0.0,
                "aggregate_breach": False,
                "naive_breach_months": 0,
                "reconciled_breach_months": 0,
                "false_positives_eliminated": 0,
                "cpi_breach_months": 0,
                "renewal_cutoff_alerts": [],
                "monthly_records": [],
            }

    # Index valid invoices by month and invoice_id, plus notice-cutoff exposure
    valid_invoices: list[dict[str, Any]] = []
    valid_ids: set[int] = set()
    renewal_cutoff_alerts: list[str] = []
    for inv in inv_list:
        inv_date = _as_date(inv["invoice_date"])
        if cancellation_cutoff is not None and auto_renew and inv_date > cancellation_cutoff and inv_date <= expiry_date:
            m_tag = inv_date.strftime("%Y-%m")
            if m_tag not in renewal_cutoff_alerts:
                renewal_cutoff_alerts.append(m_tag)
        if not (effective_date <= inv_date <= expiry_date):
            if inv_date > expiry_date and auto_renew:
                renewal_cutoff_alerts.append(f"post_expiry:{inv_date.strftime('%Y-%m')}")
            continue
        inv_id = int(inv["invoice_id"])
        valid_ids.add(inv_id)
        valid_invoices.append({
            "invoice_id": inv_id,
            "invoice_date": inv_date,
            "month": inv_date.strftime("%Y-%m"),
            "amount_due": float(inv["amount_due"]),
        })

    items_by_month: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in item_list:
        item_inv_id = item.get("invoice_id")
        if item_inv_id is not None and valid_ids and int(item_inv_id) not in valid_ids:
            continue
        inv_date = _as_date(item["invoice_date"])
        if not (effective_date <= inv_date <= expiry_date):
            continue
        qty_raw = item.get("quantity")
        rate_raw = item.get("unit_rate")
        amt_val = float(item.get("amount") or 0.0)
        qty_val = float(qty_raw) if isinstance(qty_raw, (int, float, str)) and str(qty_raw) else 1.0
        rate_val = float(rate_raw) if isinstance(rate_raw, (int, float, str)) and str(rate_raw) else amt_val
        items_by_month[inv_date.strftime("%Y-%m")].append({
            "year": inv_date.year,
            "category": str(item.get("category") or "FIXED_FEE").upper(),
            "quantity": qty_val,
            "unit_rate": rate_val if rate_val > 0 else amt_val,
            "amount": amt_val,
            "recipient_name": str(item.get("recipient_name") or "").strip(),
            "base_hours": float(item["base_hours"]) if item.get("base_hours") is not None else None,
        })

    baseline_rates_by_cat: dict[str, tuple[int, float]] = {}
    if esc_cap_pct is not None:
        for m_key in sorted(items_by_month):
            for it in items_by_month[m_key]:
                if it["category"] in _BASE_CATEGORIES and it["unit_rate"] > 0:
                    prev = baseline_rates_by_cat.get(it["category"])
                    if prev is None or it["year"] < prev[0]:
                        baseline_rates_by_cat[it["category"]] = (it["year"], float(it["unit_rate"]))

    month_totals: dict[str, float] = defaultdict(float)
    month_dates: dict[str, date] = {}
    month_counts: dict[str, int] = defaultdict(int)
    for inv in valid_invoices:
        m = inv["month"]
        month_totals[m] += inv["amount_due"]
        month_counts[m] += 1
        month_dates.setdefault(m, inv["invoice_date"])

    cumulative_spend = 0.0
    cumulative_expenses = 0.0
    milestone_used = False
    monthly_records: list[dict[str, Any]] = []
    false_positives_eliminated = 0
    naive_breach_months = 0
    reconciled_breach_months = 0
    cpi_breach_months = 0

    for month in sorted(month_totals):
        prev_cumulative = cumulative_spend
        gross_invoiced = round(month_totals[month], 2)
        cumulative_spend = round(cumulative_spend + gross_invoiced, 2)
        tier_cap = _resolve_tier_cap(tier_spec, month_dates[month])
        month_items = items_by_month.get(month, [])

        naive_excess = round(max(gross_invoiced - tier_cap, 0.0), 2) if tier_cap > 0 or obligation_type != "no_monetary_cap" else 0.0
        naive_is_breach = naive_excess > 0.0
        if naive_is_breach:
            naive_breach_months += 1

        notes: list[str] = []
        if month in renewal_cutoff_alerts:
            notes.append(
                f"Invoice {month} dated inside non-renewal notice cutoff window ({cutoff_raw})"
            )

        if not month_items:
            # No line items provided: evaluate strictly against base tier ceiling + cumulative cap
            authorized_allowance = tier_cap
            reconciled_excess = naive_excess
            reasons: list[str] = []
            if reconciled_excess > 0.0:
                reasons.append("monthly_cap_exceeded")
            if aggregate_cap is not None and cumulative_spend > aggregate_cap:
                agg_excess = round(cumulative_spend - max(prev_cumulative, aggregate_cap), 2)
                reconciled_excess = max(reconciled_excess, agg_excess)
                reasons.append("aggregate_cap_exceeded")
            is_breach = reconciled_excess > 0.0
        else:
            raw_base_amt = sum(it["amount"] for it in month_items if it["category"] in _BASE_CATEGORIES)
            credit_items = [it for it in month_items if it["category"] in _CREDIT_CATEGORIES]
            credit_deduction = round(sum(abs(float(it["amount"])) for it in credit_items), 2)
            base_amt = round(max(raw_base_amt - credit_deduction, 0.0), 2)
            if credit_deduction > 0:
                notes.append(f"Applied credit memo / SLA credit offset: -{credit_deduction:,.2f}")

            ot_items = [it for it in month_items if it["category"] == _OVERTIME_CATEGORY]
            exp_amt = sum(it["amount"] for it in month_items if it["category"] == _EXPENSE_CATEGORY)
            mile_items = [it for it in month_items if it["category"] in _MILESTONE_CATEGORIES]
            known_cats = _BASE_CATEGORIES | {_OVERTIME_CATEGORY, _EXPENSE_CATEGORY} | _MILESTONE_CATEGORIES | _CREDIT_CATEGORIES
            unknown_amt = sum(
                it["amount"]
                for it in month_items
                if it["category"] not in known_cats
            )

            # 1. Base / Per-Recipient Allowance (and pure CPI-cap exemption when no dollar cap exists)
            recipients = {it["recipient_name"] for it in month_items if it["recipient_name"]}
            effective_recipients = min(max(len(recipients), 1), max(recipient_multiplier, 1)) if recipient_multiplier > 1 else 1
            if obligation_type == "no_monetary_cap" and esc_cap_pct is not None and tier_cap <= 0:
                base_limit = base_amt
                base_excess = 0.0
            elif recipient_multiplier > 1 and recipients:
                base_limit = round(tier_cap * effective_recipients, 2)
                per_rec_spend: dict[str, float] = defaultdict(float)
                for it in month_items:
                    if it["recipient_name"] and it["category"] in _BASE_CATEGORIES:
                        per_rec_spend[it["recipient_name"]] += it["amount"]
                over_rec = {k: round(v - tier_cap, 2) for k, v in per_rec_spend.items() if v > tier_cap + 0.01}
                base_excess = round(max(base_amt - base_limit, 0.0, *(over_rec.values() or [0.0])), 2)
                if effective_recipients > 1:
                    notes.append(f"Per-recipient allowance: {effective_recipients} recipients x {tier_cap:,.0f} = {base_limit:,.0f}")
            else:
                base_limit = tier_cap
                base_excess = round(max(base_amt - base_limit, 0.0), 2)

            # 2. Overtime Allowance
            authorized_ot = 0.0
            ot_excess = 0.0
            ot_billed = sum(it["amount"] for it in ot_items)
            if ot_items:
                if not allows_overtime:
                    ot_excess = round(ot_billed, 2)
                    notes.append("Overtime billed without contract overtime rate clause")
                else:
                    explicit_hours = [it["base_hours"] for it in month_items if it.get("base_hours") is not None]
                    base_items = [it for it in month_items if it["category"] in _BASE_CATEGORIES]
                    hourly_base_items = [
                        it for it in base_items
                        if it["quantity"] > 1.0 and (tier_cap <= 0 or it["unit_rate"] < tier_cap * 0.5)
                    ]
                    threshold_shortfall = False
                    if ot_threshold > 0:
                        if explicit_hours:
                            total_base_hrs = sum(float(h) for h in explicit_hours)
                            threshold_shortfall = total_base_hrs < ot_threshold - 0.01
                        elif hourly_base_items:
                            total_base_hrs = sum(float(it["quantity"]) for it in hourly_base_items)
                            threshold_shortfall = total_base_hrs < ot_threshold - 0.01
                        elif tier_cap > 0 and base_amt + 0.01 < tier_cap:
                            threshold_shortfall = True

                    if threshold_shortfall:
                        ot_excess = round(ot_billed, 2)
                        notes.append(
                            f"Overtime rejected: base hours/retainer below required {int(ot_threshold)}h threshold"
                        )
                    else:
                        for it in ot_items:
                            qty = it["quantity"]
                            rate = it["unit_rate"] or (it["amount"] / qty if qty > 0 else 0.0)
                            if rate <= ot_rate + 0.01:
                                authorized_ot += it["amount"]
                            else:
                                authorized_ot += qty * ot_rate
                                ot_excess += max(it["amount"] - qty * ot_rate, 0.0)
                        authorized_ot = round(authorized_ot, 2)
                        ot_excess = round(ot_excess, 2)
                        notes.append(
                            f"Authorized overtime: {authorized_ot:,.2f} at <= {ot_rate:,.2f}/hr (over {int(ot_threshold)}h threshold)"
                        )

            # 3. Reimbursable Expenses
            authorized_exp = 0.0
            exp_excess = 0.0
            if exp_amt > 0:
                if not allows_expenses:
                    exp_excess = round(exp_amt, 2)
                    notes.append("Expense pass-through billed without reimbursement clause")
                else:
                    prev_exp = cumulative_expenses
                    cumulative_expenses = round(cumulative_expenses + exp_amt, 2)
                    if reimbursement_cap is not None:
                        remaining_exp_cap = max(reimbursement_cap - prev_exp, 0.0)
                        authorized_exp = round(min(exp_amt, remaining_exp_cap), 2)
                        exp_excess = round(max(exp_amt - remaining_exp_cap, 0.0), 2)
                    else:
                        authorized_exp = round(exp_amt, 2)
                    notes.append(f"Pass-through expenses allowed: {authorized_exp:,.2f}")

            # 4. Milestones & Deposits
            authorized_mile = 0.0
            mile_excess = 0.0
            mile_amt = sum(it["amount"] for it in mile_items)
            if mile_amt > 0:
                for it in mile_items:
                    if it["category"] == "DEPOSIT" and allows_deposit:
                        authorized_mile += it["amount"]
                    elif it["category"] == "MILESTONE" and milestone_allowance > 0 and not milestone_used:
                        allow = min(it["amount"], milestone_allowance)
                        authorized_mile += allow
                        mile_excess += max(it["amount"] - allow, 0.0)
                        milestone_used = True
                    elif it["category"] == "MILESTONE" and allows_deposit:
                        authorized_mile += it["amount"]
                    else:
                        mile_excess += it["amount"]
                authorized_mile = round(authorized_mile, 2)
                mile_excess = round(mile_excess, 2)
                if authorized_mile > 0:
                    notes.append(f"Authorized deposit/milestone: {authorized_mile:,.2f}")

            # 5. Annual CPI / Escalation Cap Check against baseline-year unit pricing
            cpi_excess = 0.0
            if esc_cap_pct is not None and baseline_rates_by_cat:
                for it in month_items:
                    if it["category"] in _BASE_CATEGORIES and it["unit_rate"] > 0:
                        base_year, base_rate = baseline_rates_by_cat[it["category"]]
                        years_elapsed = max(0, it["year"] - base_year)
                        if years_elapsed > 0:
                            allowed_rate = base_rate * ((1.0 + esc_cap_pct / 100.0) ** years_elapsed)
                            if it["unit_rate"] > allowed_rate + 0.01:
                                cpi_excess += (it["unit_rate"] - allowed_rate) * max(it["quantity"], 1.0)
                                notes.append(
                                    f"Unit rate {it['unit_rate']:,.2f} exceeds {esc_cap_pct:g}% annual CPI cap "
                                    f"(allowed <= {allowed_rate:,.2f} from {base_year} baseline {base_rate:,.2f})"
                                )
            cpi_excess = round(cpi_excess, 2)
            if cpi_excess > 0.0:
                cpi_breach_months += 1

            authorized_allowance = round(base_limit + authorized_ot + authorized_exp + authorized_mile, 2)
            reconciled_excess = round(
                max(base_excess, cpi_excess) + ot_excess + exp_excess + mile_excess + unknown_amt,
                2,
            )
            reasons = []
            if cpi_excess > 0.0:
                reasons.append("cpi_escalation_cap_exceeded")
            if (base_excess + ot_excess + exp_excess + mile_excess + unknown_amt) > 0.0:
                reasons.append("line_item_policy_excess")

            # 6. Cumulative / Lifetime Aggregate Ceiling (incremental month overage only)
            if aggregate_cap is not None and cumulative_spend > aggregate_cap:
                agg_excess = round(cumulative_spend - max(prev_cumulative, aggregate_cap), 2)
                reconciled_excess = max(reconciled_excess, agg_excess)
                reasons.append("aggregate_cap_exceeded")
                notes.append(
                    f"Cumulative spend {cumulative_spend:,.2f} exceeds lifetime aggregate cap {aggregate_cap:,.2f}"
                )

            is_breach = reconciled_excess > 0.0
            if naive_is_breach and not is_breach:
                false_positives_eliminated += 1

        if is_breach:
            reconciled_breach_months += 1

        monthly_records.append({
            "month": month,
            "invoice_count": month_counts[month],
            "gross_invoiced": gross_invoiced,
            "cumulative_spend": cumulative_spend,
            "base_tier_cap": tier_cap,
            "authorized_allowance": authorized_allowance,
            "naive_flat_breach": naive_is_breach,
            "naive_excess": naive_excess,
            "reconciled_excess": reconciled_excess,
            "is_breach": is_breach,
            "has_line_items": bool(month_items),
            "false_positive_prevented": bool(naive_is_breach and not is_breach),
            "breach_reasons": reasons,
            "notes": notes,
        })

    return {
        "obligation_type": obligation_type,
        "currency_mismatch": False,
        "contract_currency": contract_currency or None,
        "mismatched_currencies": [],
        "aggregate_cap": aggregate_cap,
        "cumulative_spend": cumulative_spend,
        "aggregate_breach": aggregate_cap is not None and cumulative_spend > aggregate_cap,
        "naive_breach_months": naive_breach_months,
        "reconciled_breach_months": reconciled_breach_months,
        "false_positives_eliminated": false_positives_eliminated,
        "cpi_breach_months": cpi_breach_months,
        "renewal_cutoff_alerts": sorted(set(renewal_cutoff_alerts)),
        "monthly_records": monthly_records,
    }
