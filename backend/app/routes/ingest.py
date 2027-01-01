"""Self-service contract PDF/TXT and invoice CSV ingestion routes."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import re
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import fitz
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool

from app.agents.graph import _build_vectorstore
from app.agents.legal_agent import invalidate_vendor_inventory_cache
from app.config import get_settings
from app.core.auth import require_admin
from app.core.clause_obligations import extract_all_clause_obligations
from app.core.contract_parser import extract_contract_dates, summarize_contract_preview
from app.core.entity_matching import vendor_name_profile
from app.core.invoice_parser import parse_invoice_pdf_bytes
from app.core.persistence import bump_inventory_version_sync
from app.core.rate_limit import limiter
from app.schemas import ContractIngestResponse, InvoiceUploadResponse

router = APIRouter(tags=["Ingestion"])

_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_ALLOWED_STATUSES = {"PAID", "PENDING", "OVERDUE"}
_ALLOWED_LINE_CATEGORIES = {
    "RETAINER",
    "FIXED_FEE",
    "OVERTIME_HOURS",
    "EXPENSE_REIMBURSEMENT",
    "MILESTONE",
    "DEPOSIT",
    "CREDIT_MEMO",
    "SLA_CREDIT",
}

_vectorstore_cache = None
_vectorstore_lock = threading.Lock()
_ingest_db_lock = threading.Lock()


def _get_vectorstore():
    global _vectorstore_cache
    if _vectorstore_cache is None:
        with _vectorstore_lock:
            if _vectorstore_cache is None:
                _vectorstore_cache = _build_vectorstore()
    return _vectorstore_cache


def _sync_engine(settings):
    options: dict[str, Any] = {"pool_pre_ping": True}
    if settings.database_url_sync.startswith("sqlite"):
        options["poolclass"] = NullPool
    return create_engine(settings.database_url_sync, **options)


def _ensure_ledger_schema(conn, dialect: str) -> None:
    if dialect == "sqlite":
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS vendors (
                vendor_id INTEGER PRIMARY KEY,
                vendor_name VARCHAR(255) NOT NULL,
                country VARCHAR(100) NOT NULL,
                risk_tier VARCHAR(20) NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS invoices (
                invoice_id INTEGER PRIMARY KEY,
                vendor_id INTEGER NOT NULL,
                invoice_date DATE NOT NULL,
                amount_due FLOAT NOT NULL,
                currency VARCHAR(10),
                payment_status VARCHAR(20) NOT NULL
            )
        """))
    else:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS vendors (
                vendor_id INTEGER PRIMARY KEY,
                vendor_name VARCHAR(255) NOT NULL,
                country VARCHAR(100) NOT NULL,
                risk_tier VARCHAR(20) NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS invoices (
                invoice_id INTEGER PRIMARY KEY,
                vendor_id INTEGER NOT NULL REFERENCES vendors(vendor_id),
                invoice_date DATE NOT NULL,
                amount_due FLOAT NOT NULL,
                currency VARCHAR(10),
                payment_status VARCHAR(20) NOT NULL
            )
        """))
    conn.execute(text("""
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
    if dialect == "sqlite":
        conn.execute(text("""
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
        inv_cols = {r["name"] for r in conn.execute(text("PRAGMA table_info(invoices)")).mappings()}
        li_cols = {r["name"] for r in conn.execute(text("PRAGMA table_info(invoice_line_items)")).mappings()}
        if "currency" not in inv_cols:
            conn.execute(text("ALTER TABLE invoices ADD COLUMN currency VARCHAR(10)"))
        if "currency" not in li_cols:
            conn.execute(text("ALTER TABLE invoice_line_items ADD COLUMN currency VARCHAR(10)"))
    else:
        conn.execute(text("""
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
        conn.execute(text("ALTER TABLE invoices ADD COLUMN IF NOT EXISTS currency VARCHAR(10)"))
        conn.execute(text("ALTER TABLE invoice_line_items ADD COLUMN IF NOT EXISTS currency VARCHAR(10)"))


def _get_or_create_vendor(
    conn, vendor_name: str, country: str = "Unknown", risk_tier: str = "MEDIUM"
) -> tuple[int, str]:
    rows = conn.execute(text("SELECT vendor_id, vendor_name FROM vendors")).fetchall()
    target_profile = vendor_name_profile(vendor_name)
    for existing_id, existing_name in rows:
        if existing_name == vendor_name:
            return int(existing_id), str(existing_name)
        if target_profile[0] and vendor_name_profile(str(existing_name)) == target_profile:
            return int(existing_id), str(existing_name)

    next_id = int(conn.execute(text("SELECT COALESCE(MAX(vendor_id), 0) + 1 FROM vendors")).scalar() or 1)
    conn.execute(
        text("""
            INSERT INTO vendors (vendor_id, vendor_name, country, risk_tier)
            VALUES (:vid, :vname, :country, :risk_tier)
        """),
        {"vid": next_id, "vname": vendor_name, "country": country, "risk_tier": risk_tier},
    )
    return next_id, vendor_name


def _upsert_contract_terms(
    conn,
    *,
    vendor_id: int,
    vendor_name: str,
    filename: str,
    effective_date: str | None,
    expiry_date: str | None,
    currency: str,
    preview: dict[str, Any],
) -> None:
    caps = preview.get("extracted_caps") or []
    primary_cap = float(caps[-1]["amount"]) if caps else 0.0
    cap_currency = (caps[0].get("currency") if caps else None) or currency.upper()
    obligation_type = str(preview.get("obligation_type", "no_monetary_cap"))
    contract_type = "stepped_schedule" if obligation_type == "stepped_schedule" else (
        "high_penalty" if float(preview.get("late_fee_pct") or 0) > 10 else (
            "missing_gdpr" if not preview.get("has_gdpr", True) else "uploaded"
        )
    )
    tiers_payload = [
        {
            "monthly_cap": float(c["amount"]),
            "currency": c.get("currency", cap_currency),
            "obligation_type": c.get("obligation_type", obligation_type),
            "period_start": c.get("period_start") or effective_date,
            "period_end": c.get("period_end") or expiry_date,
        }
        for c in caps
    ]
    now_iso = datetime.now(timezone.utc).isoformat()
    params = {
        "vendor_id": vendor_id,
        "vendor_name": vendor_name,
        "filename": filename,
        "contract_number": f"UPL-{vendor_id:04d}",
        "contract_type": contract_type,
        "effective_date": effective_date or None,
        "expiry_date": expiry_date or None,
        "monthly_cap": primary_cap,
        "currency": cap_currency,
        "obligation_type": obligation_type,
        "contract_modifiers_json": json.dumps(preview.get("contract_modifiers") or {}),
        "cap_tiers_json": json.dumps(tiers_payload),
        "late_fee_pct": float(preview.get("late_fee_pct") or 0.0),
        "include_gdpr": 1 if preview.get("has_gdpr", False) else 0,
        "updated_at": now_iso,
    }
    conn.execute(
        text("""
            INSERT INTO contract_terms (
                vendor_id, vendor_name, filename, contract_number, contract_type,
                effective_date, expiry_date, monthly_cap, currency, obligation_type,
                contract_modifiers_json, cap_tiers_json, late_fee_pct, include_gdpr, updated_at
            ) VALUES (
                :vendor_id, :vendor_name, :filename, :contract_number, :contract_type,
                :effective_date, :expiry_date, :monthly_cap, :currency, :obligation_type,
                :contract_modifiers_json, :cap_tiers_json, :late_fee_pct, :include_gdpr, :updated_at
            )
            ON CONFLICT(vendor_id) DO UPDATE SET
                vendor_name = excluded.vendor_name,
                filename = excluded.filename,
                contract_type = excluded.contract_type,
                effective_date = excluded.effective_date,
                expiry_date = excluded.expiry_date,
                monthly_cap = excluded.monthly_cap,
                currency = excluded.currency,
                obligation_type = excluded.obligation_type,
                contract_modifiers_json = excluded.contract_modifiers_json,
                cap_tiers_json = excluded.cap_tiers_json,
                late_fee_pct = excluded.late_fee_pct,
                include_gdpr = excluded.include_gdpr,
                updated_at = excluded.updated_at
        """),
        params,
    )


def _infer_vendor_name(text_content: str, filename: str) -> str:
    between_match = re.search(
        r"\bAnd:\s*([A-Z][A-Za-z0-9,&.' -]{2,80}?)\s*(?:\(|$|\n)",
        text_content,
    )
    if between_match:
        return between_match.group(1).strip()
    stem = Path(filename).stem.replace("_", " ").strip()
    return stem or "Uploaded Vendor"


def _ingest_contract_sync(
    *,
    raw: bytes,
    filename: str,
    ext: str,
    vendor_name: str | None,
    currency: str,
    effective_date: str | None,
    expiry_date: str | None,
) -> ContractIngestResponse:
    pages: list[tuple[int, str]] = []
    if ext == ".pdf":
        try:
            doc = fitz.open(stream=raw, filetype="pdf")
            for idx in range(len(doc)):
                page_txt = doc[idx].get_text("text")
                if page_txt.strip():
                    pages.append((idx + 1, page_txt))
            doc.close()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Could not parse uploaded PDF.") from exc
    else:
        decoded = raw.decode("utf-8", errors="replace").strip()
        if decoded:
            page_splitter = RecursiveCharacterTextSplitter(
                chunk_size=3000, chunk_overlap=250, separators=["\n\n", "\n", ". ", " "]
            )
            pages = [(i, chunk) for i, chunk in enumerate(page_splitter.split_text(decoded), 1) if chunk.strip()]

    if not pages:
        raise HTTPException(status_code=400, detail="Uploaded contract contains no extractable text.")

    full_text = "\n\n".join(txt for _, txt in pages)
    resolved_vendor = (vendor_name or "").strip() or _infer_vendor_name(full_text, filename)
    preview = summarize_contract_preview(full_text)
    parsed_eff, parsed_exp = extract_contract_dates(full_text)

    if effective_date and effective_date.strip():
        try:
            eff = date.fromisoformat(effective_date.strip()).isoformat()
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="effective_date must be a valid ISO date (YYYY-MM-DD).",
            ) from exc
    else:
        eff = parsed_eff or ""

    if expiry_date and expiry_date.strip():
        try:
            exp = date.fromisoformat(expiry_date.strip()).isoformat()
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="expiry_date must be a valid ISO date (YYYY-MM-DD).",
            ) from exc
    else:
        exp = parsed_exp or ""

    if eff and exp and date.fromisoformat(eff) > date.fromisoformat(exp):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="effective_date cannot be later than expiry_date.",
        )

    extended = extract_all_clause_obligations(full_text, expiry_date=exp or None)
    merged_modifiers = dict(preview.get("contract_modifiers") or {})
    merged_modifiers.update(extended.get("extended_modifiers") or {})
    preview["contract_modifiers"] = merged_modifiers

    caps = preview.get("extracted_caps") or []
    resolved_currency = (caps[0].get("currency") if caps else None) or (currency or "USD").strip().upper() or "USD"

    risk_tier = (
        "HIGH"
        if (not preview.get("has_gdpr", True) or float(preview.get("late_fee_pct") or 0) > 10)
        else ("MEDIUM" if preview.get("extracted_caps") else "LOW")
    )
    doc_type = "amendment" if "amendment" in filename.lower() or "amendment" in full_text[:400].lower() else "contract"

    settings = get_settings()
    with _ingest_db_lock:
        engine = _sync_engine(settings)
        try:
            with engine.begin() as conn:
                _ensure_ledger_schema(conn, engine.dialect.name)
                if engine.dialect.name == "postgresql":
                    conn.execute(text("LOCK TABLE vendors IN SHARE ROW EXCLUSIVE MODE"))
                vendor_id, canonical_vendor = _get_or_create_vendor(
                    conn, resolved_vendor, risk_tier=risk_tier
                )
                conn.execute(
                    text("UPDATE vendors SET risk_tier = :risk WHERE vendor_id = :vid"),
                    {"risk": risk_tier, "vid": vendor_id},
                )
                _upsert_contract_terms(
                    conn,
                    vendor_id=vendor_id,
                    vendor_name=canonical_vendor,
                    filename=filename,
                    effective_date=eff or None,
                    expiry_date=exp or None,
                    currency=resolved_currency,
                    preview=preview,
                )
                bump_inventory_version_sync(conn, datetime.now(timezone.utc).isoformat())
        finally:
            engine.dispose()

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500, chunk_overlap=200, separators=["\n\n", "\n", ". ", " "]
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=100, separators=["\n\n", "\n", ". ", " "]
    )

    chunks: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []
    for page_num, page_text in pages:
        for pi, parent_chunk in enumerate(parent_splitter.split_text(page_text)):
            for ci, child_chunk in enumerate(child_splitter.split_text(parent_chunk)):
                chunks.append(child_chunk)
                ids.append(f"upload_{vendor_id}_{filename}_p{page_num}_par{pi}_ch{ci}")
                metadatas.append({
                    "filename": filename,
                    "vendor_name": canonical_vendor,
                    "vendor_id": str(vendor_id),
                    "page_number": page_num,
                    "chunk_type": "child",
                    "contract_type": doc_type,
                    "parent_text": parent_chunk[:1500],
                    "effective_date": eff,
                    "expiry_date": exp,
                    "currency": resolved_currency,
                })

    vectorstore = _get_vectorstore()
    if doc_type != "amendment":
        try:
            if hasattr(vectorstore, "get") and hasattr(vectorstore, "delete"):
                existing_vs = vectorstore.get(
                    where={"vendor_name": canonical_vendor},
                    include=["metadatas"],
                )
                existing_ids = existing_vs.get("ids") or []
                existing_metas = existing_vs.get("metadatas") or []
                stale_ids = [
                    str(doc_id)
                    for doc_id, meta in zip(existing_ids, existing_metas)
                    if not isinstance(meta, dict) or meta.get("contract_type") != "amendment"
                ]
                if stale_ids:
                    vectorstore.delete(ids=stale_ids)
        except Exception:
            pass
    vectorstore.add_texts(texts=chunks, metadatas=metadatas, ids=ids)
    invalidate_vendor_inventory_cache()

    return ContractIngestResponse(
        vendor_id=vendor_id,
        vendor_name=canonical_vendor,
        filename=filename,
        pages_extracted=len(pages),
        chunks_indexed=len(chunks),
        effective_date=eff or None,
        expiry_date=exp or None,
        extracted_caps=preview["extracted_caps"],
        has_stepped_or_conflicting_caps=preview["has_stepped_or_conflicting_caps"],
    )


def _upload_invoices_sync(parsed_rows: list[dict[str, Any]]) -> InvoiceUploadResponse:
    settings = get_settings()
    vendors_touched: set[str] = set()
    with _ingest_db_lock:
        engine = _sync_engine(settings)
        is_sqlite = engine.dialect.name == "sqlite"
        try:
            with engine.begin() as conn:
                _ensure_ledger_schema(conn, engine.dialect.name)
                if engine.dialect.name == "postgresql":
                    conn.execute(text("LOCK TABLE vendors, invoices IN SHARE ROW EXCLUSIVE MODE"))
                next_inv_id = int(
                    conn.execute(text("SELECT COALESCE(MAX(invoice_id), 0) + 1 FROM invoices")).scalar() or 1
                )
                vendor_ids: dict[str, int] = {}
                grouped_rows: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
                for idx, item in enumerate(parsed_rows):
                    vname = item["vendor_name"]
                    if vname not in vendor_ids:
                        vid, canonical_name = _get_or_create_vendor(conn, vname)
                        vendor_ids[vname] = vid
                        vendors_touched.add(canonical_name)
                    vid = vendor_ids[vname]
                    inv_ref = (item.get("invoice_ref") or "").strip()
                    inv_date_iso = item["invoice_date"].isoformat()
                    group_key: tuple[Any, ...] = (
                        ("ref", vid, inv_date_iso, inv_ref)
                        if inv_ref
                        else ("row", idx, vid, inv_date_iso)
                    )
                    grouped_rows.setdefault(group_key, []).append(item)

                insert_payload: list[dict[str, Any]] = []
                line_item_payload: list[dict[str, Any]] = []
                for group in grouped_rows.values():
                    first = group[0]
                    vid = vendor_ids[first["vendor_name"]]
                    inv_dt = first["invoice_date"]
                    dt_val = inv_dt.isoformat() if is_sqlite else inv_dt
                    total_amount = round(sum(float(r["amount_due"]) for r in group), 2)
                    inv_curr = next(
                        (
                            str(r["currency"]).strip().upper()
                            for r in group
                            if (r.get("currency") or "").strip()
                        ),
                        None,
                    )
                    insert_payload.append({
                        "invoice_id": next_inv_id,
                        "vendor_id": vid,
                        "invoice_date": dt_val,
                        "amount_due": total_amount,
                        "currency": inv_curr,
                        "payment_status": first["payment_status"],
                    })
                    has_line_cats = any(r.get("category") for r in group)
                    if has_line_cats:
                        for item in group:
                            line_item_payload.append({
                                "invoice_id": next_inv_id,
                                "vendor_id": vid,
                                "invoice_date": dt_val,
                                "category": item.get("category") or "FIXED_FEE",
                                "quantity": item["quantity"],
                                "unit_rate": item["unit_rate"],
                                "amount": item["amount_due"],
                                "currency": (item.get("currency") or inv_curr or "").strip().upper() or None,
                                "recipient_name": item.get("recipient_name") or None,
                            })
                    next_inv_id += 1
                conn.execute(
                    text("""
                        INSERT INTO invoices (invoice_id, vendor_id, invoice_date, amount_due, currency, payment_status)
                        VALUES (:invoice_id, :vendor_id, :invoice_date, :amount_due, :currency, :payment_status)
                    """),
                    insert_payload,
                )
                if line_item_payload:
                    conn.execute(
                        text("""
                            INSERT INTO invoice_line_items (
                                invoice_id, vendor_id, invoice_date, category,
                                quantity, unit_rate, amount, currency, recipient_name
                            ) VALUES (
                                :invoice_id, :vendor_id, :invoice_date, :category,
                                :quantity, :unit_rate, :amount, :currency, :recipient_name
                            )
                        """),
                        line_item_payload,
                    )
        finally:
            engine.dispose()

    return InvoiceUploadResponse(
        inserted_invoices=len(insert_payload),
        inserted_line_items=len(line_item_payload),
        vendors_updated=sorted(vendors_touched),
    )


@router.post("/contracts/ingest", response_model=ContractIngestResponse)
@limiter.limit(lambda: f"{get_settings().rate_limit_per_minute}/minute")
async def ingest_contract(
    request: Request,
    file: UploadFile = File(...),
    vendor_name: str | None = Form(default=None),
    currency: str = Form(default="USD"),
    effective_date: str | None = Form(default=None),
    expiry_date: str | None = Form(default=None),
    current_user: dict = Depends(require_admin),
):
    """Extract, parse, embed, and index an uploaded PDF or TXT contract off the ASGI loop."""
    filename = Path(file.filename or "uploaded_contract.txt").name
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf and .txt contract files are supported.",
        )

    raw = await file.read()
    if not raw or len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Contract file must be non-empty and under 10 MB.",
        )

    return await asyncio.to_thread(
        _ingest_contract_sync,
        raw=raw,
        filename=filename,
        ext=ext,
        vendor_name=vendor_name,
        currency=currency,
        effective_date=effective_date,
        expiry_date=expiry_date,
    )


@router.post("/invoices/upload", response_model=InvoiceUploadResponse)
@limiter.limit(lambda: f"{get_settings().rate_limit_per_minute}/minute")
async def upload_invoices(
    request: Request,
    file: UploadFile = File(...),
    default_vendor_name: str | None = Form(default=None),
    current_user: dict = Depends(require_admin),
):
    """Validate and insert uploaded invoice CSV rows into the SQL ledger off the loop."""
    raw = await file.read()
    if not raw or len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="CSV file must be non-empty and under 10 MB.")

    decoded = raw.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(decoded))
    required_cols = {"invoice_date", "amount_due"}
    if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
        raise HTTPException(
            status_code=400,
            detail="CSV must include 'invoice_date' and 'amount_due' columns (plus 'vendor_name' or default).",
        )

    parsed_rows: list[dict[str, Any]] = []
    for row in reader:
        vname = (row.get("vendor_name") or default_vendor_name or "").strip()
        if not vname:
            raise HTTPException(status_code=400, detail="Every invoice row must specify vendor_name.")
        try:
            inv_date = date.fromisoformat((row["invoice_date"] or "").strip())
            amount = float(row["amount_due"])
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid invoice_date or amount_due value.") from exc
        raw_cat = (row.get("category") or "").strip().upper()
        category = raw_cat if raw_cat in _ALLOWED_LINE_CATEGORIES else None
        is_credit = category in {"CREDIT_MEMO", "SLA_CREDIT"}
        if not math.isfinite(amount) or (amount < 0 and not is_credit):
            raise HTTPException(status_code=400, detail="amount_due must be finite and non-negative.")
        if is_credit and amount > 0:
            amount = -amount
        status_val = (row.get("payment_status") or "PENDING").strip().upper()
        if status_val not in _ALLOWED_STATUSES:
            status_val = "PENDING"
        try:
            qty = float(row["quantity"]) if row.get("quantity") not in (None, "") else 1.0
            unit_rate = float(row["unit_rate"]) if row.get("unit_rate") not in (None, "") else abs(amount)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid quantity or unit_rate value.") from exc
        if not math.isfinite(qty) or not math.isfinite(unit_rate) or qty < 0 or unit_rate < 0:
            raise HTTPException(status_code=400, detail="quantity and unit_rate must be finite and non-negative.")
        inv_ref = (row.get("invoice_ref") or row.get("invoice_number") or "").strip()
        row_curr = (row.get("currency") or "").strip().upper() or None
        parsed_rows.append({
            "vendor_name": vname,
            "invoice_date": inv_date,
            "amount_due": amount,
            "currency": row_curr,
            "payment_status": status_val,
            "invoice_ref": inv_ref,
            "category": category,
            "quantity": qty,
            "unit_rate": unit_rate,
            "recipient_name": (row.get("recipient_name") or "").strip(),
        })

    if not parsed_rows:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no rows.")

    seen_ref_status: dict[tuple[str, str, str], str] = {}
    seen_ref_currency: dict[tuple[str, str, str], str] = {}
    for item in parsed_rows:
        if item["invoice_ref"]:
            v_profile = vendor_name_profile(item["vendor_name"])
            v_norm = (
                ",".join(sorted(v_profile[0])) + "|" + ",".join(sorted(v_profile[1]))
                if v_profile[0]
                else item["vendor_name"].lower()
            )
            rkey = (v_norm, item["invoice_date"].isoformat(), item["invoice_ref"])
            prev_st = seen_ref_status.setdefault(rkey, item["payment_status"])
            if prev_st != item["payment_status"]:
                raise HTTPException(
                    status_code=400,
                    detail=f"Conflicting payment_status values for invoice_ref '{item['invoice_ref']}'.",
                )
            if item["currency"]:
                prev_curr = seen_ref_currency.setdefault(rkey, item["currency"])
                if prev_curr != item["currency"]:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Conflicting currency values for invoice_ref '{item['invoice_ref']}'.",
                    )

    return await asyncio.to_thread(_upload_invoices_sync, parsed_rows)


@router.post("/invoices/ingest-pdf", response_model=InvoiceUploadResponse)
@limiter.limit(lambda: f"{get_settings().rate_limit_per_minute}/minute")
async def ingest_invoice_pdf(
    request: Request,
    file: UploadFile = File(...),
    default_vendor_name: str | None = Form(default=None),
    current_user: dict = Depends(require_admin),
):
    """Extract, arithmetically reconcile, and insert a PDF invoice and its line items."""
    filename = Path(file.filename or "invoice.pdf").name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf invoice files are accepted by this endpoint.",
        )

    raw = await file.read()
    if not raw or len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PDF invoice must be non-empty and under 10 MB.",
        )

    try:
        parsed_rows = await asyncio.to_thread(
            parse_invoice_pdf_bytes,
            raw,
            filename,
            default_vendor_name=default_vendor_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return await asyncio.to_thread(_upload_invoices_sync, parsed_rows)
