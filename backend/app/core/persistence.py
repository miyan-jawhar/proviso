"""Local and Docker durable storage for Proviso tables, identities, audit logs, and read-only role."""

from __future__ import annotations

import logging
import re

from sqlalchemy import text
from sqlalchemy.engine import make_url

from app.config import get_settings
from app.core.auth import hash_password
from app.core.database import get_engine

logger = logging.getLogger("proviso.persistence")

_DEMO_ADMIN_USERNAME = "admin"
_PLACEHOLDER_ADMIN_HASH = "$argon2id$v=19$m=65536,t=3,p=4$placeholder_admin_hash"


async def _ensure_postgres_readonly_role(connection, settings) -> None:
    """Idempotently provision the read-only PostgreSQL role used by Finance/Analytics."""
    readonly_url = getattr(settings, "database_readonly_url", "")
    if not readonly_url.startswith("postgresql"):
        return
    try:
        parsed_ro = make_url(readonly_url)
        parsed_main = make_url(settings.database_url)
    except Exception:
        return

    ro_user = parsed_ro.username
    ro_pass = parsed_ro.password or "readonly_changeme"
    db_name = parsed_main.database or "enterprise_ledger"
    if not ro_user or ro_user == parsed_main.username:
        return
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ro_user):
        return
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", db_name):
        return

    escaped_pass = ro_pass.replace("'", "''")
    try:
        exists = (
            await connection.execute(
                text("SELECT 1 FROM pg_roles WHERE rolname = :rolname"),
                {"rolname": ro_user},
            )
        ).first()
        if exists is None:
            await connection.execute(
                text(f"CREATE ROLE {ro_user} WITH LOGIN PASSWORD '{escaped_pass}'")
            )
        else:
            await connection.execute(
                text(f"ALTER ROLE {ro_user} WITH PASSWORD '{escaped_pass}'")
            )
        await connection.execute(text(f"GRANT CONNECT ON DATABASE {db_name} TO {ro_user}"))
        await connection.execute(text(f"GRANT USAGE ON SCHEMA public TO {ro_user}"))
        await connection.execute(
            text(
                f"GRANT SELECT ON TABLE vendors, invoices, contract_terms, "
                f"invoice_line_items, vendor_aliases, system_state TO {ro_user}"
            )
        )
    except Exception as exc:
        logger.warning("Could not provision PostgreSQL read-only role '%s': %s", ro_user, exc)


async def ensure_persistence_schema(settings=None) -> None:
    """Create or migrate auth, feedback, ledger, contract_terms, refresh_tokens, and audit logs."""
    settings = settings or get_settings()
    engine = get_engine(settings)
    dialect = engine.dialect.name

    try:
        async with engine.begin() as connection:
            if dialect == "sqlite":
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS users (
                        user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username VARCHAR(100) UNIQUE NOT NULL,
                        hashed_password VARCHAR(500) NOT NULL,
                        full_name VARCHAR(255),
                        role VARCHAR(50) NOT NULL DEFAULT 'analyst',
                        is_active INTEGER NOT NULL DEFAULT 1
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS feedback (
                        feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username VARCHAR(100),
                        query_text VARCHAR(2000),
                        response_text VARCHAR(5000),
                        rating INTEGER NOT NULL,
                        comment VARCHAR(1000),
                        created_at VARCHAR(50) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS vendors (
                        vendor_id INTEGER PRIMARY KEY,
                        vendor_name VARCHAR(255) NOT NULL,
                        country VARCHAR(100) NOT NULL,
                        risk_tier VARCHAR(20) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS invoices (
                        invoice_id INTEGER PRIMARY KEY,
                        vendor_id INTEGER NOT NULL,
                        invoice_date DATE NOT NULL,
                        amount_due FLOAT NOT NULL,
                        currency VARCHAR(10),
                        payment_status VARCHAR(20) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS contract_terms (
                        vendor_id INTEGER PRIMARY KEY,
                        vendor_name VARCHAR(255) NOT NULL,
                        filename VARCHAR(255),
                        contract_number VARCHAR(100),
                        contract_type VARCHAR(50) NOT NULL DEFAULT 'normal',
                        effective_date VARCHAR(20),
                        expiry_date VARCHAR(20),
                        monthly_cap FLOAT NOT NULL DEFAULT 0,
                        currency VARCHAR(10) NOT NULL DEFAULT 'INR',
                        obligation_type VARCHAR(50) NOT NULL DEFAULT 'hard_cap',
                        contract_modifiers_json TEXT,
                        cap_tiers_json TEXT,
                        late_fee_pct FLOAT NOT NULL DEFAULT 0,
                        include_gdpr INTEGER NOT NULL DEFAULT 1,
                        updated_at VARCHAR(50)
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS refresh_tokens (
                        jti VARCHAR(64) PRIMARY KEY,
                        username VARCHAR(100) NOT NULL,
                        expires_at VARCHAR(50) NOT NULL,
                        revoked INTEGER NOT NULL DEFAULT 0,
                        created_at VARCHAR(50) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS query_audit_logs (
                        audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username VARCHAR(100) NOT NULL,
                        query_text VARCHAR(2000) NOT NULL,
                        answer TEXT NOT NULL,
                        overall_severity VARCHAR(30),
                        cited_sources_json TEXT,
                        sql_queries_json TEXT,
                        agent_trace_json TEXT,
                        risk_scorecard_json TEXT,
                        review_escalations_json TEXT,
                        created_at VARCHAR(50) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS invoice_line_items (
                        line_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        invoice_id INTEGER NOT NULL,
                        vendor_id INTEGER NOT NULL,
                        invoice_date DATE NOT NULL,
                        category VARCHAR(50) NOT NULL DEFAULT 'FIXED_FEE',
                        quantity FLOAT NOT NULL DEFAULT 1.0,
                        unit_rate FLOAT NOT NULL DEFAULT 0.0,
                        amount FLOAT NOT NULL,
                        currency VARCHAR(10),
                        recipient_name VARCHAR(255)
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS vendor_aliases (
                        alias_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        alias_display VARCHAR(255) NOT NULL,
                        alias_normalized VARCHAR(255) UNIQUE NOT NULL,
                        canonical_vendor_id INTEGER NOT NULL,
                        canonical_vendor_name VARCHAR(255) NOT NULL,
                        evidence_note VARCHAR(1000) NOT NULL,
                        approved_by VARCHAR(100) NOT NULL,
                        created_at VARCHAR(50) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS review_queue (
                        review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username VARCHAR(100) NOT NULL,
                        query_text VARCHAR(2000) NOT NULL,
                        reason_code VARCHAR(100) NOT NULL,
                        reason VARCHAR(2000) NOT NULL,
                        candidate_identifier VARCHAR(255),
                        status VARCHAR(30) NOT NULL DEFAULT 'OPEN',
                        resolution_note VARCHAR(1000),
                        resolved_by VARCHAR(100),
                        resolved_audit_id INTEGER,
                        created_at VARCHAR(50) NOT NULL,
                        resolved_at VARCHAR(50)
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS system_state (
                        state_key VARCHAR(64) PRIMARY KEY,
                        state_value VARCHAR(255) NOT NULL,
                        updated_at VARCHAR(50)
                    )
                """))
                await connection.execute(text("""
                    INSERT OR IGNORE INTO system_state (state_key, state_value, updated_at)
                    VALUES ('inventory_version', '1', '')
                """))

                user_columns = {
                    row["name"]
                    for row in (await connection.execute(text("PRAGMA table_info(users)"))).mappings()
                }
                feedback_columns = {
                    row["name"]
                    for row in (await connection.execute(text("PRAGMA table_info(feedback)"))).mappings()
                }
                invoice_columns = {
                    row["name"]
                    for row in (await connection.execute(text("PRAGMA table_info(invoices)"))).mappings()
                }
                line_item_columns = {
                    row["name"]
                    for row in (await connection.execute(text("PRAGMA table_info(invoice_line_items)"))).mappings()
                }
                if "is_active" not in user_columns:
                    await connection.execute(text(
                        "ALTER TABLE users ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1"
                    ))
                if "username" not in feedback_columns:
                    await connection.execute(text(
                        "ALTER TABLE feedback ADD COLUMN username VARCHAR(100)"
                    ))
                if "currency" not in invoice_columns:
                    await connection.execute(text(
                        "ALTER TABLE invoices ADD COLUMN currency VARCHAR(10)"
                    ))
                if "currency" not in line_item_columns:
                    await connection.execute(text(
                        "ALTER TABLE invoice_line_items ADD COLUMN currency VARCHAR(10)"
                    ))
            else:
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS users (
                        user_id SERIAL PRIMARY KEY,
                        username VARCHAR(100) UNIQUE NOT NULL,
                        hashed_password VARCHAR(500) NOT NULL,
                        full_name VARCHAR(255),
                        role VARCHAR(50) NOT NULL DEFAULT 'analyst',
                        is_active INTEGER NOT NULL DEFAULT 1
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS feedback (
                        feedback_id SERIAL PRIMARY KEY,
                        username VARCHAR(100),
                        query_text VARCHAR(2000),
                        response_text VARCHAR(5000),
                        rating INTEGER NOT NULL,
                        comment VARCHAR(1000),
                        created_at VARCHAR(50) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS vendors (
                        vendor_id INTEGER PRIMARY KEY,
                        vendor_name VARCHAR(255) NOT NULL,
                        country VARCHAR(100) NOT NULL,
                        risk_tier VARCHAR(20) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS invoices (
                        invoice_id INTEGER PRIMARY KEY,
                        vendor_id INTEGER NOT NULL REFERENCES vendors(vendor_id),
                        invoice_date DATE NOT NULL,
                        amount_due FLOAT NOT NULL,
                        currency VARCHAR(10),
                        payment_status VARCHAR(20) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS contract_terms (
                        vendor_id INTEGER PRIMARY KEY,
                        vendor_name VARCHAR(255) NOT NULL,
                        filename VARCHAR(255),
                        contract_number VARCHAR(100),
                        contract_type VARCHAR(50) NOT NULL DEFAULT 'normal',
                        effective_date VARCHAR(20),
                        expiry_date VARCHAR(20),
                        monthly_cap FLOAT NOT NULL DEFAULT 0,
                        currency VARCHAR(10) NOT NULL DEFAULT 'INR',
                        obligation_type VARCHAR(50) NOT NULL DEFAULT 'hard_cap',
                        contract_modifiers_json TEXT,
                        cap_tiers_json TEXT,
                        late_fee_pct FLOAT NOT NULL DEFAULT 0,
                        include_gdpr INTEGER NOT NULL DEFAULT 1,
                        updated_at VARCHAR(50)
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS refresh_tokens (
                        jti VARCHAR(64) PRIMARY KEY,
                        username VARCHAR(100) NOT NULL,
                        expires_at VARCHAR(50) NOT NULL,
                        revoked INTEGER NOT NULL DEFAULT 0,
                        created_at VARCHAR(50) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS query_audit_logs (
                        audit_id SERIAL PRIMARY KEY,
                        username VARCHAR(100) NOT NULL,
                        query_text VARCHAR(2000) NOT NULL,
                        answer TEXT NOT NULL,
                        overall_severity VARCHAR(30),
                        cited_sources_json TEXT,
                        sql_queries_json TEXT,
                        agent_trace_json TEXT,
                        risk_scorecard_json TEXT,
                        review_escalations_json TEXT,
                        created_at VARCHAR(50) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS invoice_line_items (
                        line_id SERIAL PRIMARY KEY,
                        invoice_id INTEGER NOT NULL REFERENCES invoices(invoice_id),
                        vendor_id INTEGER NOT NULL,
                        invoice_date DATE NOT NULL,
                        category VARCHAR(50) NOT NULL DEFAULT 'FIXED_FEE',
                        quantity FLOAT NOT NULL DEFAULT 1.0,
                        unit_rate FLOAT NOT NULL DEFAULT 0.0,
                        amount FLOAT NOT NULL,
                        currency VARCHAR(10),
                        recipient_name VARCHAR(255)
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS vendor_aliases (
                        alias_id SERIAL PRIMARY KEY,
                        alias_display VARCHAR(255) NOT NULL,
                        alias_normalized VARCHAR(255) UNIQUE NOT NULL,
                        canonical_vendor_id INTEGER NOT NULL,
                        canonical_vendor_name VARCHAR(255) NOT NULL,
                        evidence_note VARCHAR(1000) NOT NULL,
                        approved_by VARCHAR(100) NOT NULL,
                        created_at VARCHAR(50) NOT NULL
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS review_queue (
                        review_id SERIAL PRIMARY KEY,
                        username VARCHAR(100) NOT NULL,
                        query_text VARCHAR(2000) NOT NULL,
                        reason_code VARCHAR(100) NOT NULL,
                        reason VARCHAR(2000) NOT NULL,
                        candidate_identifier VARCHAR(255),
                        status VARCHAR(30) NOT NULL DEFAULT 'OPEN',
                        resolution_note VARCHAR(1000),
                        resolved_by VARCHAR(100),
                        resolved_audit_id INTEGER,
                        created_at VARCHAR(50) NOT NULL,
                        resolved_at VARCHAR(50)
                    )
                """))
                await connection.execute(text("""
                    CREATE TABLE IF NOT EXISTS system_state (
                        state_key VARCHAR(64) PRIMARY KEY,
                        state_value VARCHAR(255) NOT NULL,
                        updated_at VARCHAR(50)
                    )
                """))
                await connection.execute(text("""
                    INSERT INTO system_state (state_key, state_value, updated_at)
                    VALUES ('inventory_version', '1', '')
                    ON CONFLICT (state_key) DO NOTHING
                """))
                await connection.execute(text(
                    "ALTER TABLE users ADD COLUMN IF NOT EXISTS is_active INTEGER NOT NULL DEFAULT 1"
                ))
                await connection.execute(text(
                    "ALTER TABLE feedback ADD COLUMN IF NOT EXISTS username VARCHAR(100)"
                ))
                await connection.execute(text(
                    "ALTER TABLE invoices ADD COLUMN IF NOT EXISTS currency VARCHAR(10)"
                ))
                await connection.execute(text(
                    "ALTER TABLE invoice_line_items ADD COLUMN IF NOT EXISTS currency VARCHAR(10)"
                ))
                await _ensure_postgres_readonly_role(connection, settings)

            if getattr(settings, "seed_demo_admin", True):
                existing = (await connection.execute(text("""
                    SELECT hashed_password FROM users WHERE username = :username
                """), {"username": _DEMO_ADMIN_USERNAME})).mappings().first()
                if existing is None:
                    await connection.execute(text("""
                        INSERT INTO users (username, hashed_password, full_name, role, is_active)
                        VALUES (:username, :hashed_password, :full_name, 'admin', 1)
                    """), {
                        "username": _DEMO_ADMIN_USERNAME,
                        "hashed_password": hash_password("admin123"),
                        "full_name": "System Administrator",
                    })
                elif existing["hashed_password"] == _PLACEHOLDER_ADMIN_HASH:
                    await connection.execute(text("""
                        UPDATE users SET hashed_password = :hashed_password, role = 'admin', is_active = 1
                        WHERE username = :username
                    """), {
                        "username": _DEMO_ADMIN_USERNAME,
                        "hashed_password": hash_password("admin123"),
                    })
    finally:
        await engine.dispose()


def normalize_alias_key(text_value: str) -> str:
    """Canonical lowercase normalized alias lookup key preserving legal suffixes."""
    from app.core.entity_matching import vendor_name_profile

    base_tokens, legal_tokens = vendor_name_profile(text_value)
    return "|".join([",".join(sorted(base_tokens)), ",".join(sorted(legal_tokens))])


def bump_inventory_version_sync(connection, timestamp_iso: str) -> int:
    """Increment SQL inventory_version cleanly so multi-worker caches refresh."""
    connection.execute(text("""
        CREATE TABLE IF NOT EXISTS system_state (
            state_key VARCHAR(64) PRIMARY KEY,
            state_value VARCHAR(255) NOT NULL,
            updated_at VARCHAR(50)
        )
    """))
    row = connection.execute(
        text("SELECT state_value FROM system_state WHERE state_key = 'inventory_version'")
    ).first()
    next_version = (int(row[0]) + 1) if row and str(row[0]).isdigit() else 2
    connection.execute(
        text("""
            INSERT INTO system_state (state_key, state_value, updated_at)
            VALUES ('inventory_version', :val, :ts)
            ON CONFLICT(state_key) DO UPDATE SET
                state_value = excluded.state_value,
                updated_at = excluded.updated_at
        """),
        {"val": str(next_version), "ts": timestamp_iso},
    )
    return next_version


async def bump_inventory_version_async(connection, timestamp_iso: str) -> int:
    """Async counterpart to bump SQL inventory_version across workers."""
    row = (
        await connection.execute(
            text("SELECT state_value FROM system_state WHERE state_key = 'inventory_version'")
        )
    ).first()
    next_version = (int(row[0]) + 1) if row and str(row[0]).isdigit() else 2
    await connection.execute(
        text("""
            INSERT INTO system_state (state_key, state_value, updated_at)
            VALUES ('inventory_version', :val, :ts)
            ON CONFLICT(state_key) DO UPDATE SET
                state_value = excluded.state_value,
                updated_at = excluded.updated_at
        """),
        {"val": str(next_version), "ts": timestamp_iso},
    )
    return next_version


def table_has_column(conn, dialect: str, table_name: str, column_name: str) -> bool:
    """Safely inspect whether a schema column exists without breaking unmigrated fixtures."""
    if table_name not in {"invoices", "invoice_line_items"}:
        return False
    try:
        if dialect == "sqlite":
            cols = {
                str(r["name"])
                for r in conn.execute(text(f"PRAGMA table_info({table_name})")).mappings()
            }
            return column_name in cols
        row = conn.execute(
            text(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = :tname AND column_name = :cname LIMIT 1"
            ),
            {"tname": table_name, "cname": column_name},
        ).first()
        return row is not None
    except Exception:
        return False
