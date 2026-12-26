"""Self-service contract PDF/TXT and invoice CSV ingestion routes."""

from __future__ import annotations

import csv
import io
import re
from datetime import date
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
from app.core.auth import get_current_user
from app.core.contract_parser import extract_contract_dates, summarize_contract_preview
from app.core.rate_limit import limiter
from app.schemas import ContractIngestResponse, InvoiceUploadResponse

router = APIRouter(tags=["Ingestion"])

_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_ALLOWED_STATUSES = {"PAID", "PENDING", "OVERDUE"}


def _get_vectorstore():
    return _build_vectorstore()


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
                payment_status VARCHAR(20) NOT NULL
            )
        """))


def _get_or_create_vendor(conn, vendor_name: str, country: str = "Unknown", risk_tier: str = "MEDIUM") -> int:
    row = conn.execute(
        text("SELECT vendor_id FROM vendors WHERE vendor_name = :name"),
        {"name": vendor_name},
    ).fetchone()
    if row is not None:
        return int(row[0])
    next_id = int(conn.execute(text("SELECT COALESCE(MAX(vendor_id), 0) + 1 FROM vendors")).scalar() or 1)
    conn.execute(
        text("""
            INSERT INTO vendors (vendor_id, vendor_name, country, risk_tier)
            VALUES (:vid, :vname, :country, :risk_tier)
        """),
        {"vid": next_id, "vname": vendor_name, "country": country, "risk_tier": risk_tier},
    )
    return next_id


def _infer_vendor_name(text_content: str, filename: str) -> str:
    between_match = re.search(
        r"\bAnd:\s*([A-Z][A-Za-z0-9,&.' -]{2,80}?)\s*(?:\(|$|\n)",
        text_content,
    )
    if between_match:
        return between_match.group(1).strip()
    stem = Path(filename).stem.replace("_", " ").strip()
    return stem or "Uploaded Vendor"


@router.post("/contracts/ingest", response_model=ContractIngestResponse)
@limiter.limit(lambda: f"{get_settings().rate_limit_per_minute}/minute")
async def ingest_contract(
    request: Request,
    file: UploadFile = File(...),
    vendor_name: str | None = Form(default=None),
    currency: str = Form(default="USD"),
    effective_date: str | None = Form(default=None),
    expiry_date: str | None = Form(default=None),
    current_user: dict = Depends(get_current_user),
):
    """Extract, parse, embed, and index an uploaded PDF or TXT contract."""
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
    eff = (effective_date or "").strip() or parsed_eff or ""
    exp = (expiry_date or "").strip() or parsed_exp or ""

    settings = get_settings()
    engine = _sync_engine(settings)
    try:
        with engine.begin() as conn:
            _ensure_ledger_schema(conn, engine.dialect.name)
            vendor_id = _get_or_create_vendor(conn, resolved_vendor)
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
                    "vendor_name": resolved_vendor,
                    "vendor_id": str(vendor_id),
                    "page_number": page_num,
                    "chunk_type": "child",
                    "parent_text": parent_chunk[:1500],
                    "effective_date": eff,
                    "expiry_date": exp,
                    "currency": currency.upper(),
                })

    vectorstore = _get_vectorstore()
    vectorstore.add_texts(texts=chunks, metadatas=metadatas, ids=ids)
    invalidate_vendor_inventory_cache()

    return ContractIngestResponse(
        vendor_id=vendor_id,
        vendor_name=resolved_vendor,
        filename=filename,
        pages_extracted=len(pages),
        chunks_indexed=len(chunks),
        effective_date=eff or None,
        expiry_date=exp or None,
        extracted_caps=preview["extracted_caps"],
        has_stepped_or_conflicting_caps=preview["has_stepped_or_conflicting_caps"],
    )


@router.post("/invoices/upload", response_model=InvoiceUploadResponse)
@limiter.limit(lambda: f"{get_settings().rate_limit_per_minute}/minute")
async def upload_invoices(
    request: Request,
    file: UploadFile = File(...),
    default_vendor_name: str | None = Form(default=None),
    current_user: dict = Depends(get_current_user),
):
    """Validate and insert uploaded invoice CSV rows into the SQL ledger."""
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
        if amount < 0:
            raise HTTPException(status_code=400, detail="amount_due cannot be negative.")
        status_val = (row.get("payment_status") or "PENDING").strip().upper()
        if status_val not in _ALLOWED_STATUSES:
            status_val = "PENDING"
        parsed_rows.append({
            "vendor_name": vname,
            "invoice_date": inv_date,
            "amount_due": amount,
            "payment_status": status_val,
        })

    if not parsed_rows:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no rows.")

    settings = get_settings()
    engine = _sync_engine(settings)
    vendors_touched: set[str] = set()
    try:
        with engine.begin() as conn:
            _ensure_ledger_schema(conn, engine.dialect.name)
            next_inv_id = int(conn.execute(text("SELECT COALESCE(MAX(invoice_id), 0) + 1 FROM invoices")).scalar() or 1)
            vendor_ids: dict[str, int] = {}
            insert_payload: list[dict[str, Any]] = []
            for item in parsed_rows:
                vname = item["vendor_name"]
                if vname not in vendor_ids:
                    vendor_ids[vname] = _get_or_create_vendor(conn, vname)
                    vendors_touched.add(vname)
                insert_payload.append({
                    "invoice_id": next_inv_id,
                    "vendor_id": vendor_ids[vname],
                    "invoice_date": item["invoice_date"],
                    "amount_due": item["amount_due"],
                    "payment_status": item["payment_status"],
                })
                next_inv_id += 1
            conn.execute(
                text("""
                    INSERT INTO invoices (invoice_id, vendor_id, invoice_date, amount_due, payment_status)
                    VALUES (:invoice_id, :vendor_id, :invoice_date, :amount_due, :payment_status)
                """),
                insert_payload,
            )
    finally:
        engine.dispose()

    return InvoiceUploadResponse(
        inserted_invoices=len(parsed_rows),
        vendors_updated=sorted(vendors_touched),
    )
