"""
Proviso — Terms. Spend. Proof.
Database Schema & Seeding Script
===================================
Creates PostgreSQL schema and seeds from generated CSV files.
Also creates a read-only user for the Finance Agent (security best practice).
Supports both PostgreSQL and SQLite fallback.
"""

import csv
import json
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from pwdlib import PasswordHash
from sqlalchemy import (
    Column,
    Date,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    inspect,
    text,
)

DATA_DIR = Path(__file__).parent.parent / "data"
CONTRACTS_METADATA_FILE = DATA_DIR / "contracts_metadata.json"
VENDORS_CSV = DATA_DIR / "seed" / "vendors.csv"
INVOICES_CSV = DATA_DIR / "seed" / "invoices.csv"
REAL_METADATA_FILE = DATA_DIR / "real_contracts_metadata.json"
REAL_DB_URL = f"sqlite:///{DATA_DIR / 'real_contracts_ledger.db'}"

# Default to SQLite for local dev; override with env var for Docker/PostgreSQL
DB_URL = os.getenv(
    "DATABASE_URL_SYNC",
    f"sqlite:///{DATA_DIR / 'enterprise_ledger.db'}"
)

metadata = MetaData()

vendors_table = Table(
    "vendors", metadata,
    Column("vendor_id", Integer, primary_key=True),
    Column("vendor_name", String(255), nullable=False),
    Column("country", String(100), nullable=False),
    Column("risk_tier", String(20), nullable=False),
)

invoices_table = Table(
    "invoices", metadata,
    Column("invoice_id", Integer, primary_key=True),
    Column("vendor_id", Integer, ForeignKey("vendors.vendor_id"), nullable=False),
    Column("invoice_date", Date, nullable=False),
    Column("amount_due", Float, nullable=False),
    Column("payment_status", String(20), nullable=False),
)

feedback_table = Table(
    "feedback", metadata,
    Column("feedback_id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(100)),
    Column("query_text", String(2000)),
    Column("response_text", String(5000)),
    Column("rating", Integer),
    Column("comment", String(1000)),
    Column("created_at", String(50)),
)

users_table = Table(
    "users", metadata,
    Column("user_id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(100), unique=True, nullable=False),
    Column("hashed_password", String(500), nullable=False),
    Column("full_name", String(255)),
    Column("role", String(50), default="analyst"),
    Column("is_active", Integer, default=1),
)

contract_terms_table = Table(
    "contract_terms", metadata,
    Column("vendor_id", Integer, primary_key=True),
    Column("vendor_name", String(255), nullable=False),
    Column("filename", String(255)),
    Column("contract_number", String(100)),
    Column("contract_type", String(50), default="normal"),
    Column("effective_date", String(20)),
    Column("expiry_date", String(20)),
    Column("monthly_cap", Float, default=0.0),
    Column("currency", String(10), default="INR"),
    Column("obligation_type", String(50), default="hard_cap"),
    Column("contract_modifiers_json", Text),
    Column("cap_tiers_json", Text),
    Column("late_fee_pct", Float, default=0.0),
    Column("include_gdpr", Integer, default=1),
    Column("updated_at", String(50)),
)

refresh_tokens_table = Table(
    "refresh_tokens", metadata,
    Column("jti", String(64), primary_key=True),
    Column("username", String(100), nullable=False),
    Column("expires_at", String(50), nullable=False),
    Column("revoked", Integer, default=0),
    Column("created_at", String(50), nullable=False),
)

invoice_line_items_table = Table(
    "invoice_line_items", metadata,
    Column("line_id", Integer, primary_key=True, autoincrement=True),
    Column("invoice_id", Integer, ForeignKey("invoices.invoice_id"), nullable=False),
    Column("vendor_id", Integer, nullable=False),
    Column("invoice_date", Date, nullable=False),
    Column("category", String(50), default="FIXED_FEE", nullable=False),
    Column("quantity", Float, default=1.0, nullable=False),
    Column("unit_rate", Float, default=0.0, nullable=False),
    Column("amount", Float, nullable=False),
    Column("recipient_name", String(255)),
)

vendor_aliases_table = Table(
    "vendor_aliases", metadata,
    Column("alias_id", Integer, primary_key=True, autoincrement=True),
    Column("alias_display", String(255), nullable=False),
    Column("alias_normalized", String(255), unique=True, nullable=False),
    Column("canonical_vendor_id", Integer, nullable=False),
    Column("canonical_vendor_name", String(255), nullable=False),
    Column("evidence_note", String(1000), nullable=False),
    Column("approved_by", String(100), nullable=False),
    Column("created_at", String(50), nullable=False),
)

review_queue_table = Table(
    "review_queue", metadata,
    Column("review_id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(100), nullable=False),
    Column("query_text", String(2000), nullable=False),
    Column("reason_code", String(100), nullable=False),
    Column("reason", String(2000), nullable=False),
    Column("candidate_identifier", String(255)),
    Column("status", String(30), default="OPEN", nullable=False),
    Column("resolution_note", String(1000)),
    Column("resolved_by", String(100)),
    Column("resolved_audit_id", Integer),
    Column("created_at", String(50), nullable=False),
    Column("resolved_at", String(50)),
)

system_state_table = Table(
    "system_state", metadata,
    Column("state_key", String(64), primary_key=True),
    Column("state_value", String(255), nullable=False),
    Column("updated_at", String(50)),
)

query_audit_logs_table = Table(
    "query_audit_logs", metadata,
    Column("audit_id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(100), nullable=False),
    Column("query_text", String(2000), nullable=False),
    Column("answer", Text, nullable=False),
    Column("overall_severity", String(30)),
    Column("cited_sources_json", Text),
    Column("sql_queries_json", Text),
    Column("agent_trace_json", Text),
    Column("risk_scorecard_json", Text),
    Column("review_escalations_json", Text),
    Column("created_at", String(50), nullable=False),
)


def create_readonly_user(engine):
    """Create a read-only PostgreSQL user for the Finance Agent."""
    if "postgresql" not in str(engine.url):
        print("  [SKIP] Read-only user creation (SQLite mode)")
        return
    try:
        with engine.connect() as conn:
            conn.execute(text("COMMIT"))  # exit any transaction
            # Check if role exists
            result = conn.execute(text(
                "SELECT 1 FROM pg_roles WHERE rolname = 'readonly_agent'"
            ))
            if not result.fetchone():
                ro_password = os.getenv("POSTGRES_READONLY_PASSWORD", "readonly_changeme").replace("'", "''")
                conn.execute(text(
                    f"CREATE ROLE readonly_agent WITH LOGIN PASSWORD '{ro_password}'"
                ))
                print("  [+] Created role: readonly_agent")
            conn.execute(text(
                "GRANT CONNECT ON DATABASE enterprise_ledger TO readonly_agent"
            ))
            conn.execute(text(
                "GRANT USAGE ON SCHEMA public TO readonly_agent"
            ))
            conn.execute(text(
                "GRANT SELECT ON TABLE vendors, invoices, contract_terms, "
                "invoice_line_items, vendor_aliases, system_state TO readonly_agent"
            ))
            conn.commit()
            print(
                "  [+] Granted read-only permissions (vendors, invoices, contract_terms, "
                "invoice_line_items, vendor_aliases, system_state) to readonly_agent"
            )
    except Exception as e:
        print(f"  [WARN] Read-only user setup: {e}")


def seed_data(engine):
    """Load CSV data into the database."""
    # Seed vendors
    with open(VENDORS_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            rows.append({
                "vendor_id": int(r["vendor_id"]),
                "vendor_name": r["vendor_name"],
                "country": r["country"],
                "risk_tier": r["risk_tier"],
            })
    with engine.begin() as conn:
        conn.execute(vendors_table.insert(), rows)
    print(f"  [+] Seeded {len(rows)} vendors")

    # Seed invoices
    with open(INVOICES_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            rows.append({
                "invoice_id": int(r["invoice_id"]),
                "vendor_id": int(r["vendor_id"]),
                # SQLAlchemy's Date type requires a Python date object.  CSV
                # values are ISO-8601 strings, so convert them at the boundary.
                "invoice_date": date.fromisoformat(r["invoice_date"]),
                "amount_due": float(r["amount_due"]),
                "payment_status": r["payment_status"],
            })
    # Insert in batches of 1000
    with engine.begin() as conn:
        batch_size = 1000
        for i in range(0, len(rows), batch_size):
            conn.execute(invoices_table.insert(), rows[i:i + batch_size])
    print(f"  [+] Seeded {len(rows)} invoices")

    # Seed contract_terms from contracts_metadata.json so SQL analytics works without file joins
    if CONTRACTS_METADATA_FILE.exists():
        meta_records = json.loads(CONTRACTS_METADATA_FILE.read_text(encoding="utf-8"))
        now_iso = datetime.now(timezone.utc).isoformat()
        term_rows = [
            {
                "vendor_id": int(m["vendor_id"]),
                "vendor_name": m["vendor_name"],
                "filename": m.get("filename"),
                "contract_number": m.get("contract_number"),
                "contract_type": m.get("contract_type", "normal"),
                "effective_date": m.get("effective_date"),
                "expiry_date": m.get("expiry_date"),
                "monthly_cap": float(m.get("monthly_cap") or 0),
                "currency": "INR",
                "obligation_type": "hard_cap",
                "contract_modifiers_json": "{}",
                "cap_tiers_json": json.dumps([{
                    "monthly_cap": float(m.get("monthly_cap") or 0),
                    "currency": "INR",
                    "obligation_type": "hard_cap",
                    "period_start": m.get("effective_date"),
                    "period_end": m.get("expiry_date"),
                }]),
                "late_fee_pct": float(m.get("late_fee_pct") or 0),
                "include_gdpr": 1 if m.get("include_gdpr", True) else 0,
                "updated_at": now_iso,
            }
            for m in meta_records
        ]
        with engine.begin() as conn:
            conn.execute(contract_terms_table.insert(), term_rows)
        print(f"  [+] Seeded {len(term_rows)} contract_terms records")

    # Seed representative invoice_line_items for standard vendor #2 (Doyle Ltd) so
    # line-item reconciliation paths contain durable ledger rows on initial bootstrap
    # without altering the 30 controlled hard-cap breach periods in anomaly_manifest.json.
    doyle_lines = [
        {
            "invoice_id": int(row["invoice_id"]),
            "vendor_id": int(row["vendor_id"]),
            "invoice_date": row["invoice_date"],
            "category": "FIXED_FEE",
            "quantity": 1.0,
            "unit_rate": float(row["amount_due"]),
            "amount": float(row["amount_due"]),
            "recipient_name": None,
        }
        for row in rows
        if int(row["vendor_id"]) == 2
    ]
    if doyle_lines:
        with engine.begin() as conn:
            conn.execute(invoice_line_items_table.insert(), doyle_lines)
        print(f"  [+] Seeded {len(doyle_lines)} invoice_line_items records")

    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO system_state (state_key, state_value, updated_at)
                VALUES ('inventory_version', '1', :ts)
                ON CONFLICT(state_key) DO NOTHING
            """),
            {"ts": datetime.now(timezone.utc).isoformat()},
        )

    # Seed default local demo admin only when SEED_DEMO_ADMIN is enabled
    seed_demo = os.getenv("SEED_DEMO_ADMIN", "true").strip().lower() == "true"
    if seed_demo:
        try:
            with engine.begin() as conn:
                conn.execute(users_table.insert(), [{
                    "username": "admin",
                    "hashed_password": PasswordHash.recommended().hash("admin123"),
                    "full_name": "System Administrator",
                    "role": "admin",
                    "is_active": 1,
                }])
            print("  [+] Seeded local demo admin user (admin / admin123)")
        except Exception:
            print("  [SKIP] Admin user already exists")
    else:
        print("  [SKIP] Demo admin seeding disabled (SEED_DEMO_ADMIN=false)")


def _build_real_contract_rows(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Build deterministic vendor and contract-valid invoice rows for SEC filings."""
    vendors: list[dict] = []
    # Fixed invoice schedule mapped by vendor_id (covers breach, compliant, and out-of-term control rows)
    invoice_schedule: dict[int, list[tuple[str, float, str]]] = {
        101: [
            ("2022-08-15", 600000.0, "PAID"),      # Pre-effective control row (excluded by term filter)
            ("2024-01-15", 350000.0, "PAID"),
            ("2024-02-15", 390000.0, "PAID"),
            ("2024-03-15", 510000.0, "PAID"),      # Breach #1 (+22.4% over $416,667 cap)
            ("2024-04-15", 540000.0, "OVERDUE"),   # Breach #2 (+29.6% over $416,667 cap -> CRITICAL)
        ],
        102: [
            ("2022-06-15", 8500.0, "PAID"),
            ("2022-07-15", 9800.0, "PAID"),
            ("2022-08-15", 11200.0, "OVERDUE"),    # Breach (+12.0% over $10,000 cap)
        ],
        103: [
            ("2023-01-15", 12000.0, "PAID"),
            ("2023-02-15", 12500.0, "PAID"),
        ],
        104: [
            ("2025-05-15", 450.0, "PAID"),
            ("2025-06-15", 500.0, "PAID"),
        ],
        105: [
            ("2021-03-15", 14000.0, "PAID"),
            ("2021-06-15", 19500.0, "OVERDUE"),    # Breach (+30.0% over $15,000 cap)
        ],
        106: [
            ("2025-01-15", 25000.0, "PAID"),
            ("2025-02-15", 27500.0, "PAID"),
        ],
        107: [
            ("2023-11-15", 2777.0, "PAID"),
            ("2024-11-15", 6500.0, "OVERDUE"),
        ],
        108: [
            ("2024-01-15", 48000.0, "PAID"),
            ("2024-02-15", 49200.0, "PAID"),
        ],
    }
    invoices: list[dict] = []
    next_invoice_id = 90001
    for item in records:
        vid = int(item["vendor_id"])
        cap = item.get("monthly_cap")
        risk = "High" if vid in (101, 102, 105) else ("Medium" if cap is None or vid == 107 else "Low")
        vendors.append({
            "vendor_id": vid,
            "vendor_name": item["vendor_name"],
            "country": "United States",
            "risk_tier": risk,
        })
        for inv_date, amt, status in invoice_schedule.get(vid, []):
            invoices.append({
                "invoice_id": next_invoice_id,
                "vendor_id": vid,
                "invoice_date": date.fromisoformat(inv_date),
                "amount_due": float(amt),
                "payment_status": status,
            })
            next_invoice_id += 1
    return vendors, invoices


def seed_real_contracts_db(reset: bool = False) -> None:
    """Create and seed data/real_contracts_ledger.db for held-out SEC evaluation."""
    if not REAL_METADATA_FILE.exists():
        print(f"ERROR: Metadata file not found: {REAL_METADATA_FILE}")
        sys.exit(1)

    records = json.loads(REAL_METADATA_FILE.read_text(encoding="utf-8"))
    vendors, invoices = _build_real_contract_rows(records)
    engine = create_engine(REAL_DB_URL, echo=False)
    try:
        existing = inspect(engine).get_table_names()
        if "vendors" in existing:
            if not reset:
                print("  [SKIP] real_contracts_ledger.db already exists (pass --reset to rebuild)")
                return
            metadata.drop_all(engine)

        metadata.create_all(engine)
        sec_line_items: list[dict] = []
        for inv in invoices:
            vid = int(inv["vendor_id"])
            if vid == 102 and abs(float(inv["amount_due"]) - 11200.0) < 0.01:
                sec_line_items.extend([
                    {
                        "invoice_id": int(inv["invoice_id"]),
                        "vendor_id": vid,
                        "invoice_date": inv["invoice_date"],
                        "category": "RETAINER",
                        "quantity": 1.0,
                        "unit_rate": 10000.0,
                        "amount": 10000.0,
                        "recipient_name": None,
                    },
                    {
                        "invoice_id": int(inv["invoice_id"]),
                        "vendor_id": vid,
                        "invoice_date": inv["invoice_date"],
                        "category": "FIXED_FEE",
                        "quantity": 1.0,
                        "unit_rate": 1200.0,
                        "amount": 1200.0,
                        "recipient_name": None,
                    },
                ])
            elif vid in (102, 103, 104):
                sec_line_items.append({
                    "invoice_id": int(inv["invoice_id"]),
                    "vendor_id": vid,
                    "invoice_date": inv["invoice_date"],
                    "category": "RETAINER",
                    "quantity": 1.0,
                    "unit_rate": float(inv["amount_due"]),
                    "amount": float(inv["amount_due"]),
                    "recipient_name": None,
                })

        with engine.begin() as conn:
            conn.execute(vendors_table.insert(), vendors)
            conn.execute(invoices_table.insert(), invoices)
            if sec_line_items:
                conn.execute(invoice_line_items_table.insert(), sec_line_items)

        print(
            f"  [+] Seeded real_contracts_ledger.db ({len(vendors)} SEC vendors, "
            f"{len(invoices)} invoices, {len(sec_line_items)} line items)"
        )
    finally:
        engine.dispose()


def main():
    if "--real-contracts" in sys.argv:
        seed_real_contracts_db(reset="--reset" in sys.argv)
        return

    # Verify CSV files exist
    if not VENDORS_CSV.exists() or not INVOICES_CSV.exists():
        print("ERROR: CSV files not found. Run generate_contracts.py and generate_invoices.py first.")
        sys.exit(1)

    db_display = str(DB_URL).encode('ascii', 'replace').decode()
    print(f"Connecting to: {db_display}")
    engine = create_engine(DB_URL, echo=False)

    # Check if tables already exist
    inspector = inspect(engine)
    existing = inspector.get_table_names()
    if "vendors" in existing:
        if "--reset" in sys.argv:
            print("Existing tables found; --reset supplied.")
            metadata.drop_all(engine)
            print("  [+] Dropped existing tables")
        elif "--if-empty" in sys.argv:
            with engine.connect() as conn:
                count = conn.execute(text("SELECT COUNT(*) FROM vendors")).scalar() or 0
            if count > 0:
                print(f"  [SKIP] Database already seeded ({count} vendors).")
                create_readonly_user(engine)
                return
        else:
            print("Tables already exist. Drop and recreate? (y/n): ", end="")
            if input().strip().lower() == "y":
                metadata.drop_all(engine)
                print("  [+] Dropped existing tables")
            else:
                print("  [SKIP] Using existing tables")
                return

    # Create tables
    metadata.create_all(engine)
    print("  [+] Created tables: vendors, invoices, feedback, users")

    # Seed data
    seed_data(engine)

    # Create read-only user
    create_readonly_user(engine)

    # Summary
    with engine.connect() as conn:
        v_count = conn.execute(text("SELECT COUNT(*) FROM vendors")).scalar()
        i_count = conn.execute(text("SELECT COUNT(*) FROM invoices")).scalar()
        overdue = conn.execute(text(
            "SELECT COUNT(*) FROM invoices WHERE payment_status = 'OVERDUE'"
        )).scalar()

    print(f"\n{'='*60}")
    db_mode = "PostgreSQL" if "postgresql" in str(engine.url) else "SQLite local"
    print(f"  Database ready ({db_mode})")
    print(f"  Vendors: {v_count}")
    print(f"  Invoices: {i_count}")
    print(f"  Overdue invoices: {overdue}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
