"""
Health & Analytics Routes
==========================
Health check + live SQL dashboard data endpoints backed by SQL `contract_terms`
with legacy `contracts_metadata.json` fallback when vendor names match.
"""

import json
from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import NullPool

from app.config import DATA_DIR, get_settings
from app.core.auth import get_current_user
from app.core.cap_compliance import _as_date, _resolve_tier_cap
from app.core.obligation_engine import reconcile_contract_ledger
from app.core.persistence import table_has_column

router = APIRouter(tags=["System"])

METADATA_FILE = DATA_DIR / "contracts_metadata.json"
LEDGER_FILE = DATA_DIR / "enterprise_ledger.db"
INVOICES_FILE = DATA_DIR / "seed" / "invoices.csv"
MANIFEST_FILE = DATA_DIR / "seed" / "anomaly_manifest.json"


def _load_contract_metadata_map() -> dict[int, dict[str, Any]]:
    if not METADATA_FILE.exists():
        return {}
    with METADATA_FILE.open(encoding="utf-8") as handle:
        records = json.load(handle)
    return {int(item["vendor_id"]): item for item in records if "vendor_id" in item}


def _load_sql_contract_terms(conn) -> dict[int, dict[str, Any]]:
    """Read ingested/seeded contract terms from SQL; degrade cleanly if table absent."""
    try:
        rows = conn.execute(text("""
            SELECT vendor_id, vendor_name, filename, contract_number, contract_type,
                   effective_date, expiry_date, monthly_cap, currency, obligation_type,
                   contract_modifiers_json, cap_tiers_json, late_fee_pct, include_gdpr
            FROM contract_terms
        """)).mappings().all()
    except Exception:
        return {}

    result: dict[int, dict[str, Any]] = {}
    for row in rows:
        modifiers = {}
        tiers = []
        if row["contract_modifiers_json"]:
            try:
                modifiers = json.loads(row["contract_modifiers_json"])
            except Exception:
                modifiers = {}
        if row["cap_tiers_json"]:
            try:
                tiers = json.loads(row["cap_tiers_json"])
            except Exception:
                tiers = []
        result[int(row["vendor_id"])] = {
            "vendor_id": int(row["vendor_id"]),
            "vendor_name": row["vendor_name"],
            "filename": row["filename"] or "Unknown",
            "contract_number": row["contract_number"] or "Unknown",
            "contract_type": row["contract_type"] or "uploaded",
            "effective_date": row["effective_date"],
            "expiry_date": row["expiry_date"],
            "monthly_cap": float(row["monthly_cap"] or 0),
            "currency": row["currency"] or "INR",
            "obligation_type": row["obligation_type"] or "hard_cap",
            "contract_modifiers": modifiers,
            "cap_tiers": tiers,
            "late_fee_pct": float(row["late_fee_pct"] or 0),
            "include_gdpr": bool(row["include_gdpr"]),
        }
    return result


def _load_sql_line_items(conn, dialect: str) -> dict[int, list[dict[str, Any]]]:
    """Read structured invoice_line_items by vendor_id; degrade cleanly if absent."""
    try:
        curr_sel = (
            ", currency"
            if table_has_column(conn, dialect, "invoice_line_items", "currency")
            else ""
        )
        rows = conn.execute(text(f"""
            SELECT invoice_id, vendor_id, invoice_date, category,
                   quantity, unit_rate, amount{curr_sel}, recipient_name
            FROM invoice_line_items
            ORDER BY invoice_date, line_id
        """)).mappings().all()
    except Exception:
        return {}

    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        item_curr = str(row.get("currency") or "").strip().upper() or None
        grouped.setdefault(int(row["vendor_id"]), []).append({
            "invoice_id": int(row["invoice_id"]),
            "vendor_id": int(row["vendor_id"]),
            "invoice_date": str(row["invoice_date"])[:10],
            "category": str(row["category"]),
            "quantity": float(row["quantity"] or 1.0),
            "unit_rate": float(row["unit_rate"] or 0.0),
            "amount": float(row["amount"] or 0.0),
            "currency": item_curr,
            "recipient_name": row["recipient_name"] or "",
        })
    return grouped


def _merge_vendor_contract_meta(
    vid: int,
    vendor_name: str,
    sql_terms: dict[int, dict[str, Any]],
    file_meta_map: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Prefer SQL `contract_terms` over static JSON; fall back only on matching vendor name."""
    if vid in sql_terms:
        return sql_terms[vid]
    static_meta = file_meta_map.get(vid, {})
    if static_meta.get("vendor_name") == vendor_name:
        return static_meta
    return {}


def _readonly_engine(settings):
    options: dict[str, Any] = {"pool_pre_ping": True}
    if settings.database_readonly_url.startswith("sqlite"):
        options["poolclass"] = NullPool
    engine = create_engine(settings.database_readonly_url, **options)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _set_query_only(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA query_only = ON")
            cursor.close()
    return engine


def _query_vendors_with_ledger() -> list[dict[str, Any]]:
    """Join live SQL vendor + invoice aggregates with SQL/fallback contract terms."""
    settings = get_settings()
    file_contracts = _load_contract_metadata_map()
    engine = _readonly_engine(settings)
    try:
        with engine.connect() as conn:
            sql_terms = _load_sql_contract_terms(conn)
            vendor_rows = conn.execute(text("""
                SELECT
                    v.vendor_id,
                    v.vendor_name,
                    v.country,
                    v.risk_tier,
                    COUNT(i.invoice_id) AS total_invoices,
                    COALESCE(SUM(i.amount_due), 0) AS total_amount,
                    SUM(CASE WHEN i.payment_status = 'OVERDUE' THEN 1 ELSE 0 END) AS overdue_count
                FROM vendors AS v
                LEFT JOIN invoices AS i ON i.vendor_id = v.vendor_id
                GROUP BY v.vendor_id, v.vendor_name, v.country, v.risk_tier
                ORDER BY v.vendor_id
            """)).mappings().all()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Ledger database unavailable.") from exc
    finally:
        engine.dispose()

    merged: list[dict[str, Any]] = []
    for row in vendor_rows:
        vid = int(row["vendor_id"])
        vname = str(row["vendor_name"])
        meta = _merge_vendor_contract_meta(vid, vname, sql_terms, file_contracts)
        has_contract = bool(meta)
        gdpr_flag = meta.get("include_gdpr") if has_contract else None
        merged.append({
            "vendor_id": vid,
            "vendor_name": vname,
            "country": row["country"],
            "risk_tier": row["risk_tier"],
            "total_invoices": int(row["total_invoices"] or 0),
            "total_amount": round(float(row["total_amount"] or 0.0), 2),
            "overdue_count": int(row["overdue_count"] or 0),
            "has_contract": has_contract,
            "contract_number": meta.get("contract_number", "Unknown"),
            "contract_type": meta.get("contract_type", "uncontracted" if not has_contract else "normal"),
            "effective_date": meta.get("effective_date"),
            "expiry_date": meta.get("expiry_date"),
            "monthly_cap": meta.get("monthly_cap", 0),
            "currency": meta.get("currency", "INR"),
            "obligation_type": meta.get("obligation_type", "hard_cap"),
            "late_fee_pct": meta.get("late_fee_pct", 0),
            "has_gdpr": gdpr_flag,
            "include_gdpr": gdpr_flag,
            "filename": meta.get("filename", "Unknown"),
        })
    return merged


def _reasoning_status(settings) -> dict:
    """Describe configuration without leaking provider credentials."""
    provider = settings.llm_provider.strip().lower()
    if provider == "gemini":
        configured = bool(settings.gemini_api_key)
        execution = "hosted"
    elif provider == "openai":
        configured = bool(settings.openai_api_key)
        execution = "hosted"
    elif provider == "ollama":
        configured = bool(settings.ollama_model)
        execution = "local"
    else:
        configured = False
        execution = "unconfigured"

    return {
        "configured_provider": provider,
        "execution": execution,
        "open_ended_reasoning_configured": configured,
        "service_verified": False if provider == "ollama" else None,
    }


def _deterministic_audit_status() -> dict:
    """Report whether the local files needed for the bounded cap audit exist."""
    ledger_available = LEDGER_FILE.exists() or INVOICES_FILE.exists()
    contract_metadata_available = METADATA_FILE.exists()
    return {
        "execution": "local",
        "available": ledger_available and contract_metadata_available,
        "ledger_available": ledger_available,
        "contract_metadata_available": contract_metadata_available,
        "ground_truth_manifest_available": MANIFEST_FILE.exists(),
    }


@router.get("/health")
async def health_check():
    """System health check."""
    settings = get_settings()
    return {
        "status": "healthy",
        "service": "Proviso",
        "version": "1.0.0",
        "operating_mode": {
            "open_ended_reasoning": _reasoning_status(settings),
            "deterministic_cap_audit": _deterministic_audit_status(),
            "demo_mode": bool(getattr(settings, "seed_demo_admin", False)),
        },
    }


@router.get("/analytics/compliance")
async def compliance_metrics(current_user: dict = Depends(get_current_user)):
    """Return compliance metrics from contracted ledger vendors (excluding contractless rows)."""
    contracts = _query_vendors_with_ledger()
    contracted = [c for c in contracts if c.get("has_contract") and c.get("include_gdpr") is not None]
    total = len(contracted)
    gdpr_ok = sum(1 for c in contracted if c.get("include_gdpr") is True)
    gdpr_missing = total - gdpr_ok
    high_penalty = sum(1 for c in contracted if (c.get("late_fee_pct") or 0) > 10)

    return {
        "total_contracts": total,
        "uncontracted_vendors": len(contracts) - total,
        "gdpr_compliant": gdpr_ok,
        "gdpr_missing": gdpr_missing,
        "high_penalty_count": high_penalty,
        "compliance_rate": round(gdpr_ok / total * 100, 1) if total else 0,
    }


@router.get("/analytics/vendors")
async def vendor_summary(current_user: dict = Depends(get_current_user)):
    """Return vendor risk summary backed by SQL ledger + contract terms."""
    return _query_vendors_with_ledger()


@router.get("/analytics/anomalies")
async def cost_anomalies(current_user: dict = Depends(get_current_user)):
    """Return detected cost anomalies (contracts with low caps or high penalties)."""
    contracts = _query_vendors_with_ledger()
    anomalies = []
    for c in contracts:
        issues = []
        if (c.get("late_fee_pct") or 0) > 10:
            issues.append(f"High penalty: {c['late_fee_pct']}%")
        if c.get("has_contract") and c.get("include_gdpr") is False:
            issues.append("Missing GDPR clause")
        if c.get("contract_type") == "low_cap":
            issues.append(f"Low monthly cap: {c.get('currency', 'INR')} {c['monthly_cap']:,}")

        if issues:
            anomalies.append({
                "vendor_id": c["vendor_id"],
                "vendor_name": c["vendor_name"],
                "contract_number": c["contract_number"],
                "issues": issues,
                "risk_tier": c.get("risk_tier", "UNKNOWN"),
            })

    return anomalies


@router.get("/analytics/cost-overview")
async def cost_overview(
    sample_limit: int = Query(default=2000, ge=100, le=10000),
    current_user: dict = Depends(get_current_user),
):
    """Return SQL-aggregated invoice totals, monthly trends, duplicates, and cap breaches."""
    settings = get_settings()
    file_contracts = _load_contract_metadata_map()
    engine = _readonly_engine(settings)
    is_sqlite = engine.dialect.name == "sqlite"
    month_expr = (
        "strftime('%Y-%m', i.invoice_date)"
        if is_sqlite
        else "TO_CHAR(DATE_TRUNC('month', i.invoice_date), 'YYYY-MM')"
    )
    try:
        with engine.connect() as conn:
            sql_terms = _load_sql_contract_terms(conn)
            line_items_by_vendor = _load_sql_line_items(conn, engine.dialect.name)
            has_inv_curr = table_has_column(conn, engine.dialect.name, "invoices", "currency")
            inv_curr_expr = "COALESCE(NULLIF(UPPER(TRIM(i.currency)), ''), '')"
            inv_curr_select = (
                f"{inv_curr_expr} AS invoice_currency"
                if has_inv_curr
                else "'' AS invoice_currency"
            )
            inv_curr_group = f", {inv_curr_expr}" if has_inv_curr else ""
            inv_curr_extra = f", {inv_curr_select}" if has_inv_curr else ""
            inv_curr_row_sel = ", i.currency" if has_inv_curr else ""
            vendors_rows = conn.execute(
                text("SELECT vendor_id, vendor_name FROM vendors ORDER BY vendor_id")
            ).mappings().all()
            vendor_currency: dict[int, str] = {}
            for vrow in vendors_rows:
                vid = int(vrow["vendor_id"])
                vname = str(vrow["vendor_name"])
                meta = _merge_vendor_contract_meta(vid, vname, sql_terms, file_contracts)
                vendor_currency[vid] = str(meta.get("currency") or "INR").strip().upper() or "INR"

            status_rows = conn.execute(text(f"""
                SELECT i.vendor_id, i.payment_status, {inv_curr_select}, COALESCE(SUM(i.amount_due), 0) AS total_amount
                FROM invoices AS i
                GROUP BY i.vendor_id, i.payment_status{inv_curr_group}
            """)).mappings().all()

            monthly_rows = conn.execute(text(f"""
                SELECT {month_expr} AS month, i.vendor_id, i.payment_status, {inv_curr_select}, SUM(i.amount_due) AS amount_due
                FROM invoices AS i
                GROUP BY {month_expr}, i.vendor_id, i.payment_status{inv_curr_group}
                ORDER BY month
            """)).mappings().all()

            # Aggregate monthly totals per contract-valid vendor strictly in SQL
            monthly_records: list[dict[str, Any]] = []
            currency_mismatches: list[dict[str, Any]] = []
            naive_breach_months_total = 0
            reconciled_breach_months_total = 0
            false_positives_eliminated_total = 0

            for vrow in vendors_rows:
                vid = int(vrow["vendor_id"])
                vname = str(vrow["vendor_name"])
                meta = _merge_vendor_contract_meta(vid, vname, sql_terms, file_contracts)
                eff = meta.get("effective_date")
                exp = meta.get("expiry_date")
                cap_val = meta.get("monthly_cap")
                modifiers = meta.get("contract_modifiers") or {}
                v_currency = str(meta.get("currency") or "INR").strip().upper() or "INR"
                if (
                    not eff
                    or not exp
                    or (
                        float(cap_val or 0.0) <= 0
                        and not modifiers.get("aggregate_cap")
                        and not modifiers.get("escalation_cap_pct")
                    )
                ):
                    continue
                try:
                    eff_date_obj = date.fromisoformat(str(eff)[:10])
                    exp_date_obj = date.fromisoformat(str(exp)[:10])
                except ValueError:
                    continue
                eff_param = eff_date_obj.isoformat() if is_sqlite else eff_date_obj
                exp_param = exp_date_obj.isoformat() if is_sqlite else exp_date_obj
                contract_spec = {
                    "vendor_id": vid,
                    "vendor_name": vname,
                    "effective_date": eff,
                    "expiry_date": exp,
                    "monthly_cap": float(cap_val or 0.0),
                    "currency": v_currency,
                    "obligation_type": str(meta.get("obligation_type") or "hard_cap"),
                    "contract_modifiers": modifiers,
                    "cap_tiers": meta.get("cap_tiers") or [],
                }
                v_line_items = line_items_by_vendor.get(vid, [])
                if v_line_items or modifiers.get("aggregate_cap") or modifiers.get("escalation_cap_pct"):
                    inv_rows = conn.execute(
                        text(f"""
                            SELECT invoice_id, vendor_id, invoice_date, amount_due{inv_curr_row_sel.replace('i.', '')}
                            FROM invoices
                            WHERE vendor_id = :vid
                              AND invoice_date BETWEEN :eff AND :exp
                            ORDER BY invoice_date, invoice_id
                        """),
                        {"vid": vid, "eff": eff_param, "exp": exp_param},
                    ).mappings().all()
                    recon = reconcile_contract_ledger(
                        contract_spec,
                        [dict(r) for r in inv_rows],
                        v_line_items,
                    )
                    if recon.get("currency_mismatch"):
                        currency_mismatches.append({
                            "vendor_id": vid,
                            "vendor_name": vname,
                            "contract_currency": recon.get("contract_currency"),
                            "mismatched_currencies": recon.get("mismatched_currencies", []),
                        })
                        continue
                    naive_breach_months_total += recon["naive_breach_months"]
                    reconciled_breach_months_total += recon["reconciled_breach_months"]
                    false_positives_eliminated_total += recon["false_positives_eliminated"]
                    for rec in recon["monthly_records"]:
                        monthly_records.append({
                            "vendor_id": vid,
                            "vendor_name": vname,
                            "currency": v_currency,
                            "month": rec["month"],
                            "monthly_cap": rec["authorized_allowance"],
                            "base_tier_cap": rec["base_tier_cap"],
                            "monthly_invoiced": rec["gross_invoiced"],
                            "excess": rec["reconciled_excess"],
                            "naive_flat_breach": rec["naive_flat_breach"],
                            "false_positive_prevented": rec["false_positive_prevented"],
                            "resolution_notes": rec["notes"],
                            "invoice_count": rec["invoice_count"],
                            "is_breach": rec["is_breach"],
                        })
                    continue

                if has_inv_curr:
                    inv_currs = conn.execute(
                        text("""
                            SELECT DISTINCT UPPER(TRIM(i.currency))
                            FROM invoices AS i
                            WHERE i.vendor_id = :vid
                              AND i.invoice_date BETWEEN :eff AND :exp
                              AND i.currency IS NOT NULL AND TRIM(i.currency) != ''
                        """),
                        {"vid": vid, "eff": eff_param, "exp": exp_param},
                    ).fetchall()
                    mismatched_currs = sorted(
                        {str(r[0]) for r in inv_currs if r and r[0] and str(r[0]) != v_currency}
                    )
                    if mismatched_currs:
                        currency_mismatches.append({
                            "vendor_id": vid,
                            "vendor_name": vname,
                            "contract_currency": v_currency,
                            "mismatched_currencies": mismatched_currs,
                        })
                        continue

                agg_rows = conn.execute(
                    text(f"""
                        SELECT {month_expr} AS invoice_month,
                               MIN(i.invoice_date) AS sample_date,
                               COUNT(*) AS invoice_count,
                               SUM(i.amount_due) AS monthly_invoiced
                        FROM invoices AS i
                        WHERE i.vendor_id = :vid
                          AND i.invoice_date BETWEEN :eff AND :exp
                        GROUP BY {month_expr}
                        ORDER BY invoice_month
                    """),
                    {"vid": vid, "eff": eff_param, "exp": exp_param},
                ).mappings().all()
                for arow in agg_rows:
                    month_str = str(arow["invoice_month"])
                    sample_dt = _as_date(arow["sample_date"]) if arow.get("sample_date") else date.fromisoformat(f"{month_str}-15")
                    eff_cap = _resolve_tier_cap(contract_spec, sample_dt)
                    monthly_invoiced = round(float(arow["monthly_invoiced"] or 0.0), 2)
                    excess = round(max(monthly_invoiced - eff_cap, 0.0), 2)
                    is_breach = excess > 0
                    if is_breach:
                        naive_breach_months_total += 1
                        reconciled_breach_months_total += 1
                    monthly_records.append({
                        "vendor_id": vid,
                        "vendor_name": vname,
                        "currency": v_currency,
                        "month": month_str,
                        "monthly_cap": eff_cap,
                        "base_tier_cap": eff_cap,
                        "monthly_invoiced": monthly_invoiced,
                        "excess": excess,
                        "naive_flat_breach": is_breach,
                        "false_positive_prevented": False,
                        "resolution_notes": [],
                        "invoice_count": int(arow["invoice_count"] or 0),
                        "is_breach": is_breach,
                    })

            dup_rows = conn.execute(text(f"""
                SELECT v.vendor_id, v.vendor_name, i.invoice_date, i.amount_due{inv_curr_extra}, COUNT(*) AS occurrences
                FROM invoices AS i
                JOIN vendors AS v ON v.vendor_id = i.vendor_id
                GROUP BY v.vendor_id, v.vendor_name, i.invoice_date, i.amount_due{inv_curr_group}
                HAVING COUNT(*) > 1
                ORDER BY occurrences DESC, i.invoice_date DESC
            """)).mappings().all()

            sample_rows = conn.execute(text(f"""
                SELECT v.vendor_id, v.vendor_name, i.invoice_date, i.amount_due, i.payment_status{inv_curr_extra}
                FROM invoices AS i
                JOIN vendors AS v ON v.vendor_id = i.vendor_id
                ORDER BY i.invoice_date DESC
                LIMIT :limit
            """), {"limit": sample_limit}).mappings().all()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Ledger database unavailable.") from exc
    finally:
        engine.dispose()

    # Aggregate financial KPIs and time-series strictly per currency (never sum INR + USD).
    def _row_curr(row) -> str:
        explicit = str(row.get("invoice_currency") or "").strip().upper()
        return explicit or vendor_currency.get(int(row["vendor_id"]), "INR")

    status_by_curr: dict[str, dict[str, float]] = {}
    for r in status_rows:
        curr = _row_curr(r)
        st_key = str(r["payment_status"])
        bucket = status_by_curr.setdefault(curr, {})
        bucket[st_key] = bucket.get(st_key, 0.0) + float(r["total_amount"] or 0.0)

    totals_by_currency: dict[str, dict[str, float]] = {}
    for curr, st_map in sorted(status_by_curr.items()):
        paid_v = round(st_map.get("PAID", 0.0), 2)
        overdue_v = round(st_map.get("OVERDUE", 0.0), 2)
        pending_v = round(st_map.get("PENDING", 0.0), 2)
        total_v = round(sum(st_map.values()), 2)
        totals_by_currency[curr] = {
            "total_invoiced": total_v,
            "paid": paid_v,
            "overdue": overdue_v,
            "pending": pending_v,
        }

    monthly_agg: dict[str, dict[tuple[str, str], float]] = {}
    for r in monthly_rows:
        curr = _row_curr(r)
        key = (str(r["month"]), str(r["payment_status"]))
        c_map = monthly_agg.setdefault(curr, {})
        c_map[key] = c_map.get(key, 0.0) + float(r["amount_due"] or 0.0)

    monthly_status_series_by_currency: dict[str, list[dict[str, Any]]] = {
        curr: [
            {
                "month": m,
                "payment_status": st,
                "currency": curr,
                "amount_due": round(amt, 2),
            }
            for (m, st), amt in sorted(c_map.items())
        ]
        for curr, c_map in sorted(monthly_agg.items())
    }

    currencies = sorted(totals_by_currency.keys())
    primary_currency = "INR" if "INR" in totals_by_currency else (currencies[0] if currencies else "INR")
    is_mixed_currency = len(currencies) > 1
    primary_totals = totals_by_currency.get(
        primary_currency,
        {"total_invoiced": 0.0, "paid": 0.0, "overdue": 0.0, "pending": 0.0},
    )

    avg_by_vendor: dict[int, float] = {}
    vendor_totals: dict[int, float] = {}
    vendor_counts: dict[int, int] = {}
    for rec in monthly_records:
        vid = int(rec["vendor_id"])
        vendor_totals[vid] = vendor_totals.get(vid, 0.0) + float(rec["monthly_invoiced"])
        vendor_counts[vid] = vendor_counts.get(vid, 0) + int(rec["invoice_count"])
    for vid, tot in vendor_totals.items():
        if vendor_counts.get(vid):
            avg_by_vendor[vid] = round(tot / vendor_counts[vid], 2)

    return {
        "totals": primary_totals,
        "totals_currency": primary_currency,
        "is_mixed_currency": is_mixed_currency,
        "currencies": currencies,
        "totals_by_currency": totals_by_currency,
        "monthly_status_series": monthly_status_series_by_currency.get(primary_currency, []),
        "monthly_status_series_by_currency": monthly_status_series_by_currency,
        "monthly_vendor_records": monthly_records,
        "currency_mismatches": currency_mismatches,
        "average_invoice_by_vendor": avg_by_vendor,
        "reconciliation_summary": {
            "naive_breach_months": naive_breach_months_total,
            "reconciled_breach_months": reconciled_breach_months_total,
            "false_positives_eliminated": false_positives_eliminated_total,
        },
        "duplicate_payments": [
            {
                "vendor_id": int(r["vendor_id"]),
                "vendor_name": r["vendor_name"],
                "currency": _row_curr(r),
                "invoice_date": str(r["invoice_date"])[:10],
                "amount_due": float(r["amount_due"]),
                "occurrences": int(r["occurrences"]),
            }
            for r in dup_rows
        ],
        "invoice_sample": [
            {
                "vendor_id": int(r["vendor_id"]),
                "vendor_name": r["vendor_name"],
                "currency": _row_curr(r),
                "invoice_date": str(r["invoice_date"])[:10],
                "amount_due": float(r["amount_due"]),
                "payment_status": r["payment_status"],
            }
            for r in sample_rows
        ],
    }
