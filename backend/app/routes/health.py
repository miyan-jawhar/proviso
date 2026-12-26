"""
Health & Analytics Routes
==========================
Health check + dashboard data endpoints.
"""

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import NullPool

from app.config import DATA_DIR, get_settings
from app.core.auth import get_current_user
from app.core.cap_compliance import calculate_monthly_cap_records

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
    """Join live SQL vendor + invoice aggregates with indexed contract metadata."""
    settings = get_settings()
    contracts = _load_contract_metadata_map()
    engine = _readonly_engine(settings)
    try:
        with engine.connect() as conn:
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
        meta = contracts.get(vid, {})
        merged.append({
            "vendor_id": vid,
            "vendor_name": row["vendor_name"],
            "country": row["country"],
            "risk_tier": row["risk_tier"],
            "total_invoices": int(row["total_invoices"] or 0),
            "total_amount": round(float(row["total_amount"] or 0.0), 2),
            "overdue_count": int(row["overdue_count"] or 0),
            "contract_number": meta.get("contract_number", "Unknown"),
            "contract_type": meta.get("contract_type", "normal"),
            "effective_date": meta.get("effective_date"),
            "expiry_date": meta.get("expiry_date"),
            "monthly_cap": meta.get("monthly_cap", 0),
            "late_fee_pct": meta.get("late_fee_pct", 0),
            "has_gdpr": meta.get("include_gdpr", True),
            "include_gdpr": meta.get("include_gdpr", True),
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
        # A configured model does not prove the local Ollama service is running;
        # the endpoint intentionally reports configuration, not a network probe.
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
    """Return compliance metrics from live ledger vendors and contract metadata."""
    contracts = _query_vendors_with_ledger()
    total = len(contracts)
    gdpr_ok = sum(1 for c in contracts if c.get("include_gdpr", True))
    gdpr_missing = total - gdpr_ok
    high_penalty = sum(1 for c in contracts if (c.get("late_fee_pct") or 0) > 10)

    return {
        "total_contracts": total,
        "gdpr_compliant": gdpr_ok,
        "gdpr_missing": gdpr_missing,
        "high_penalty_count": high_penalty,
        "compliance_rate": round(gdpr_ok / total * 100, 1) if total else 0,
    }


@router.get("/analytics/vendors")
async def vendor_summary(current_user: dict = Depends(get_current_user)):
    """Return vendor risk summary backed by SQL ledger + contract metadata."""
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
        if not c.get("include_gdpr", True):
            issues.append("Missing GDPR clause")
        if c.get("contract_type") == "low_cap":
            issues.append(f"Low monthly cap: INR {c['monthly_cap']:,}")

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
    """Return live SQL invoice totals, monthly trends, duplicates, and cap breaches."""
    settings = get_settings()
    contracts_map = _load_contract_metadata_map()
    engine = _readonly_engine(settings)
    try:
        with engine.connect() as conn:
            status_rows = conn.execute(text("""
                SELECT payment_status, COALESCE(SUM(amount_due), 0) AS total_amount
                FROM invoices GROUP BY payment_status
            """)).mappings().all()

            month_expr = (
                "strftime('%Y-%m', i.invoice_date)"
                if engine.dialect.name == "sqlite"
                else "TO_CHAR(DATE_TRUNC('month', i.invoice_date), 'YYYY-MM')"
            )
            monthly_rows = conn.execute(text(f"""
                SELECT {month_expr} AS month, i.payment_status, SUM(i.amount_due) AS amount_due
                FROM invoices AS i
                GROUP BY {month_expr}, i.payment_status
                ORDER BY month
            """)).mappings().all()

            invoice_rows = conn.execute(text("""
                SELECT i.invoice_id, i.vendor_id, i.invoice_date, i.amount_due, i.payment_status
                FROM invoices AS i
            """)).mappings().all()

            dup_rows = conn.execute(text("""
                SELECT v.vendor_name, i.invoice_date, i.amount_due, COUNT(*) AS occurrences
                FROM invoices AS i
                JOIN vendors AS v ON v.vendor_id = i.vendor_id
                GROUP BY v.vendor_name, i.invoice_date, i.amount_due
                HAVING COUNT(*) > 1
                ORDER BY occurrences DESC, i.invoice_date DESC
            """)).mappings().all()

            sample_rows = conn.execute(text("""
                SELECT v.vendor_id, v.vendor_name, i.invoice_date, i.amount_due, i.payment_status
                FROM invoices AS i
                JOIN vendors AS v ON v.vendor_id = i.vendor_id
                ORDER BY i.invoice_date DESC
                LIMIT :limit
            """), {"limit": sample_limit}).mappings().all()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Ledger database unavailable.") from exc
    finally:
        engine.dispose()

    status_totals = {str(r["payment_status"]): round(float(r["total_amount"] or 0), 2) for r in status_rows}
    total_spend = round(sum(status_totals.values()), 2)

    contracts = [
        {
            "vendor_id": vid,
            "vendor_name": meta["vendor_name"],
            "monthly_cap": meta["monthly_cap"],
            "effective_date": meta["effective_date"],
            "expiry_date": meta["expiry_date"],
        }
        for vid, meta in contracts_map.items()
        if meta.get("effective_date") and meta.get("expiry_date") and meta.get("monthly_cap") is not None
    ]
    invoices = [
        {
            "invoice_id": int(r["invoice_id"]),
            "vendor_id": int(r["vendor_id"]),
            "invoice_date": str(r["invoice_date"])[:10],
            "amount_due": float(r["amount_due"]),
        }
        for r in invoice_rows
    ]
    monthly_records = calculate_monthly_cap_records(invoices, contracts)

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
        "totals": {
            "total_invoiced": total_spend,
            "paid": status_totals.get("PAID", 0.0),
            "overdue": status_totals.get("OVERDUE", 0.0),
            "pending": status_totals.get("PENDING", 0.0),
        },
        "monthly_status_series": [
            {
                "month": r["month"],
                "payment_status": r["payment_status"],
                "amount_due": round(float(r["amount_due"] or 0), 2),
            }
            for r in monthly_rows
        ],
        "monthly_vendor_records": monthly_records,
        "average_invoice_by_vendor": avg_by_vendor,
        "duplicate_payments": [
            {
                "vendor_name": r["vendor_name"],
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
                "invoice_date": str(r["invoice_date"])[:10],
                "amount_due": float(r["amount_due"]),
                "payment_status": r["payment_status"],
            }
            for r in sample_rows
        ],
    }
