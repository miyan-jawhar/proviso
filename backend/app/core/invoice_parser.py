"""Deterministic PDF invoice extraction with table geometry, OCR fallback, and currency checks."""

from __future__ import annotations

import logging
import math
import re
from datetime import date
from pathlib import Path
from typing import Any

import fitz

from app.core.contract_parser import CURRENCY_MAP, _parse_date_token, extract_currency_from_text

logger = logging.getLogger("proviso.invoice_parser")

_CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "CREDIT_MEMO",
        re.compile(
            r"\b(?:credit\s+memo|sla\s+credit|service\s+credit|credit\s+adjustment|billing\s+credit|rebate)\b",
            re.IGNORECASE,
        ),
    ),
    ("OVERTIME_HOURS", re.compile(r"\b(?:overtime|ot\s+hours?|extra\s+hours?)\b", re.IGNORECASE)),
    (
        "EXPENSE_REIMBURSEMENT",
        re.compile(
            r"\b(?:expense|reimburs(?:able|ement)?|travel|lodging|airfare|disbursement|legal\s+fees?)\b",
            re.IGNORECASE,
        ),
    ),
    ("MILESTONE", re.compile(r"\b(?:milestone|deliverable|completion\s+bonus)\b", re.IGNORECASE)),
    ("DEPOSIT", re.compile(r"\b(?:deposit|upfront|advance\s+payment)\b", re.IGNORECASE)),
    (
        "RETAINER",
        re.compile(
            r"\b(?:retainer|base\s+fee|monthly\s+fee|consulting\s+fee|management\s+fee|subscription|hosting)\b",
            re.IGNORECASE,
        ),
    ),
)

_SUMMARY_LINE_RE = re.compile(
    r"^\s*(?:sub[\s-]?total|tax|vat|gst|sales\s+tax|previous\s+balance|total\s+(?:amount\s+)?due|"
    r"balance\s+due|amount\s+due|grand\s+total|invoice\s+total|total\s+sales|total)\b",
    re.IGNORECASE,
)

_CURRENCY_TOKEN_STR = r"INR|USD|GBP|EUR|AUD|CAD|CHF|£|\$|€|₹|Rs\.?"
_AMOUNT_TOKEN = rf"(?:{_CURRENCY_TOKEN_STR})?\s*([(\-]?[0-9][0-9,]*(?:\.[0-9]{{1,2}})?\)?)"

_LINE_WITH_QTY_RATE_RE = re.compile(
    rf"^(?P<desc>[A-Za-z][A-Za-z0-9 ,.&()/_\-]{{2,95}}?)\s+"
    rf"(?P<qty>\d+(?:\.\d+)?)\s+(?:hrs?|hours?|units?|days?|seats?|months?)?\s*[@x×]?\s*"
    rf"(?:{_CURRENCY_TOKEN_STR})?\s*(?P<rate>[0-9][0-9,]*(?:\.[0-9]{{1,2}})?)\s+"
    rf"(?:{_CURRENCY_TOKEN_STR})?\s*(?P<amt>[\-\(]?[0-9][0-9,]*(?:\.[0-9]{{1,2}})?\)?)\s*$",
    re.IGNORECASE,
)

_LINE_DESC_RATE_QTY_RE = re.compile(
    rf"^(?P<desc>[A-Za-z][A-Za-z0-9 ,.&()/_\-]{{2,95}}?)\s+"
    rf"(?:{_CURRENCY_TOKEN_STR})\s*(?P<rate>[0-9][0-9,]*\.[0-9]{{2}})\s+"
    rf"(?P<qty>\d+(?:\.\d+)?)\s+"
    rf"(?:{_CURRENCY_TOKEN_STR})?\s*(?P<amt>[\-\(]?[0-9][0-9,]*\.[0-9]{{2}}\)?)\s*$",
    re.IGNORECASE,
)

_LINE_LEADING_QTY_RE = re.compile(
    rf"^(?P<qty>\d+(?:\.\d+)?)\s+"
    rf"(?P<desc>[A-Za-z][A-Za-z0-9 ,.&()/_\-]{{2,85}}?)\s+"
    rf"(?P<rate>[0-9][0-9,]*(?:\.[0-9]{{1,2}})?)\s+"
    rf"(?:{_CURRENCY_TOKEN_STR})\s*(?P<amt>[\-\(]?[0-9][0-9,]*(?:\.[0-9]{{1,2}})?\)?)\s*$",
    re.IGNORECASE,
)

_LINE_SIMPLE_RE = re.compile(
    rf"^(?P<desc>[A-Za-z][A-Za-z0-9 ,.&()/_\-]{{2,95}}?)\s+"
    rf"(?:(?P<qty>\d+(?:\.\d+)?)\s*(?:hrs?|hours?|units?|days?|seats?|months?)\s*[@x×]\s*{_AMOUNT_TOKEN}\s+)?"
    r"(?:"
    rf"(?:{_CURRENCY_TOKEN_STR})\s*(?P<amt_curr>[\-\(]?[0-9][0-9,]*(?:\.[0-9]{{1,2}})?\)?)"
    r"|"
    r"(?P<amt_dec>[\-\(]?[0-9][0-9,]*\.[0-9]{2}\)?)"
    r")\s*$",
    re.IGNORECASE,
)

_DATE_FIELD_RE = re.compile(
    r"(?:Invoice\s+Date|Date\s+of\s+Invoice|Billing\s+Date|Issue\s+Date|Created|Date)\s*[:\-\s]\s*"
    r"(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|[A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}|\d{1,2}\s+[A-Za-z]+,?\s+\d{4})",
    re.IGNORECASE,
)

_TOTAL_DUE_RE = re.compile(
    rf"(?:Total\s+(?:Amount\s+)?Due|Balance\s+Due|Amount\s+Due|Grand\s+Total|Invoice\s+Total|"
    rf"Total\s+Sales\s*\([^\)]*\)|Total\b)"
    rf"\s*[:\-]?\s*{_AMOUNT_TOKEN}",
    re.IGNORECASE,
)

_SUBTOTAL_RE = re.compile(
    rf"\b(?:Sub[\s-]?total|Total\s+Sales\s*\(Excluding\s+GST\))\s*[:\-]?\s*{_AMOUNT_TOKEN}",
    re.IGNORECASE,
)
_TAX_RE = re.compile(
    rf"\b(?:Sales\s+Tax|Total\s*GST|GST|VAT|Tax)\s*[:\-]?\s*(?:{_CURRENCY_TOKEN_STR})\s*([0-9][0-9,]*\.[0-9]{{2}})",
    re.IGNORECASE,
)
_PREV_BAL_RE = re.compile(
    rf"\bPrevious\s+Balance\s*[:\-]?\s*{_AMOUNT_TOKEN}",
    re.IGNORECASE,
)

_HEADER_SKIP_RE = re.compile(
    r"^(?:Vendor|Supplier|Bill\s+(?:To|From)|Invoice\s*(?:#|No|Number|Date)|Status|Payment\s+Status|Currency)\s*:",
    re.IGNORECASE,
)

_TAX_SUMMARY_SECTION_RE = re.compile(r"^\s*(?:GST|TAX|VAT)\s*SUMMARY\b", re.IGNORECASE)

_rapidocr_engine: Any = None


def _get_rapidocr():
    """Lazily load local CPU RapidOCR engine when scanned PDFs lack embedded text."""
    global _rapidocr_engine
    if _rapidocr_engine is not None:
        return _rapidocr_engine
    try:
        from rapidocr_onnxruntime import RapidOCR

        _rapidocr_engine = RapidOCR()
        return _rapidocr_engine
    except Exception:
        return None


def _parse_signed_amount(raw_token: str) -> float:
    cleaned = raw_token.strip().replace(",", "")
    negative = cleaned.startswith("-") or (cleaned.startswith("(") and cleaned.endswith(")"))
    cleaned = cleaned.strip("()-")
    val = float(cleaned)
    return -val if negative else val


def _classify_line_category(description: str, amount: float = 0.0) -> str:
    for category, pattern in _CATEGORY_PATTERNS:
        if pattern.search(description):
            return category
    if amount < 0:
        return "CREDIT_MEMO"
    return "FIXED_FEE"


def _cluster_boxes_to_lines(items: list[tuple[float, float, str]], *, y_tol: float = 5.0) -> list[str]:
    """Reconstruct visual rows from `(x0, y0, text)` spans for multi-column PDFs."""
    if not items:
        return []
    ordered = sorted(items, key=lambda item: (item[1], item[0]))
    rows: list[list[tuple[float, float, str]]] = []
    for x0, y0, txt in ordered:
        if not txt.strip():
            continue
        if rows and abs(y0 - rows[-1][0][1]) <= y_tol:
            rows[-1].append((x0, y0, txt.strip()))
        else:
            rows.append([(x0, y0, txt.strip())])
    return [" ".join(tok for _x, _y, tok in sorted(row, key=lambda r: r[0])) for row in rows]


def _extract_table_lines(page: fitz.Page) -> list[str]:
    """Extract structured table rows via PyMuPDF `find_tables()` when present."""
    if not hasattr(page, "find_tables"):
        return []
    table_lines: list[str] = []
    try:
        tables = page.find_tables()
        for tab in getattr(tables, "tables", []) or []:
            for row in tab.extract() or []:
                cells = [re.sub(r"\s+", " ", c or "").strip() for c in row]
                non_empty = [c for c in cells if c]
                if len(non_empty) >= 2:
                    joined = " ".join(non_empty)
                    if not (
                        _SUMMARY_LINE_RE.match(joined)
                        or re.search(r"^(?:description|item|service|qty|quantity|rate|amount)\b", joined, re.I)
                    ):
                        table_lines.append(joined)
    except Exception:
        return []
    return table_lines


def _parse_invoice_date_token(token: str) -> str | None:
    """Parse ISO, written English, or slash numeric (MM/DD/YYYY or DD/MM/YYYY) dates."""
    parsed = _parse_date_token(token)
    if parsed:
        return parsed
    m = re.fullmatch(r"\s*(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\s*", token)
    if not m:
        return None
    p1, p2, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if yr < 100:
        yr += 2000
    # Prefer MM/DD when <= 12, fall back to DD/MM when day exceeds 12
    month, day = (p2, p1) if p1 > 12 else (p1, p2)
    try:
        return date(yr, month, day).isoformat()
    except ValueError:
        try:
            return date(yr, p2, p1).isoformat()
        except ValueError:
            return None


def _extract_pdf_lines_and_mode(raw: bytes) -> tuple[str, list[str], str]:
    """Extract ordered visual lines from PDF text/tables, falling back to local CPU OCR."""
    try:
        doc = fitz.open(stream=raw, filetype="pdf")
    except Exception as exc:
        raise ValueError("Could not parse uploaded PDF invoice.") from exc

    text_blocks: list[str] = []
    visual_lines: list[str] = []
    table_lines: list[str] = []
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            raw_txt = page.get_text("text") or ""
            if raw_txt.strip():
                text_blocks.append(raw_txt)
            words = page.get_text("words") or []
            word_spans = [(float(w[0]), float(w[1]), str(w[4])) for w in words if len(w) >= 5]
            visual_lines.extend(_cluster_boxes_to_lines(word_spans, y_tol=4.5))
            table_lines.extend(_extract_table_lines(page))

        full_text = "\n".join(p for p in text_blocks if p.strip()).strip()
        if len(full_text) >= 20:
            merged_lines = visual_lines or [ln.strip() for ln in full_text.splitlines() if ln.strip()]
            seen = set(merged_lines)
            for tl in table_lines:
                if tl not in seen:
                    merged_lines.append(tl)
                    seen.add(tl)
            return full_text, merged_lines, "embedded_text_and_tables"

        # Scanned/image-only PDF fallback: render at 200 DPI and run local CPU RapidOCR
        ocr = _get_rapidocr()
        if ocr is None:
            raise ValueError(
                "Uploaded PDF invoice contains no extractable text and local CPU OCR is unavailable."
            )

        import numpy as np

        ocr_lines: list[str] = []
        for idx in range(len(doc)):
            pix = doc[idx].get_pixmap(dpi=200, colorspace=fitz.csRGB)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            result, _ = ocr(img)
            if not result:
                continue
            spans: list[tuple[float, float, str]] = []
            for entry in result:
                box, text_val = entry[0], str(entry[1])
                x0 = min(float(pt[0]) for pt in box)
                y0 = min(float(pt[1]) for pt in box)
                spans.append((x0, y0, text_val))
            ocr_lines.extend(_cluster_boxes_to_lines(spans, y_tol=12.0))

        ocr_text = "\n".join(ocr_lines).strip()
        if not ocr_text:
            raise ValueError("Uploaded PDF invoice contains no extractable text even after OCR.")
        return ocr_text, ocr_lines, "local_rapidocr"
    finally:
        doc.close()


def _detect_line_currency(line: str) -> str | None:
    m = re.search(r"\b(INR|USD|GBP|EUR|AUD|CAD|CHF|Rs\.?)\b|(£|\$|€|₹)", line, re.IGNORECASE)
    if not m:
        return None
    token = (m.group(1) or m.group(2)).lower()
    return CURRENCY_MAP.get(token, token.upper())


def parse_invoice_pdf_bytes(
    raw: bytes,
    filename: str,
    *,
    default_vendor_name: str | None = None,
) -> list[dict[str, Any]]:
    """Extract header, currency, and reconciled line-item rows from text or scanned PDF invoices."""
    text_blob, ordered_lines, extraction_mode = _extract_pdf_lines_and_mode(raw)
    full_text = "\n".join(ordered_lines) if ordered_lines else text_blob
    combined_search = f"{text_blob}\n{full_text}" if text_blob != full_text else full_text

    explicit_curr_m = re.search(r"\bCurrency\s*[:\-]\s*(INR|USD|GBP|EUR|AUD|CAD|CHF)\b", combined_search, re.I)
    doc_currency = (
        explicit_curr_m.group(1).upper()
        if explicit_curr_m
        else extract_currency_from_text(combined_search)
    )

    vendor_match = re.search(
        r"(?:^|\n)\s*(?:Vendor(?:\s+Name)?|Supplier|Bill\s+From|Issued\s+By|From)\s*[:\-]\s*([^\n]{2,120})",
        combined_search,
        re.IGNORECASE,
    )
    default_vendor = (default_vendor_name or "").strip()
    if vendor_match:
        vendor_name = vendor_match.group(1).strip()
    elif default_vendor:
        vendor_name = default_vendor
    else:
        corp_m = re.search(
            r"(?:^|\n)\s*([A-Z][A-Za-z0-9,&.' -]{2,65}?\s+(?:LTD\.?|LLC|INC\.?|CORP\.?|GMBH|PTY\s+LTD))(?:\s+Bill\s+To|\s*$)",
            combined_search[:900],
            re.IGNORECASE | re.MULTILINE,
        )
        vendor_name = corp_m.group(1).strip() if corp_m else ""
    if not vendor_name:
        raise ValueError("PDF invoice must include a vendor name or supply default_vendor_name.")

    ref_match = re.search(
        r"\b(?:Invoice\s*(?:#|No\.?|Number|Ref\.?)|Doc\s+No\.?|Ref\.?\s*#?|PO#)\s*[:\-]?\s*([A-Za-z0-9][A-Za-z0-9_-]{2,40})",
        combined_search,
        re.IGNORECASE,
    )
    invoice_ref = ref_match.group(1).strip() if ref_match else (Path(filename).stem[:40] or "PDF-INV")

    date_match = _DATE_FIELD_RE.search(combined_search)
    inv_date_iso = _parse_invoice_date_token(date_match.group(1)) if date_match else None
    if not inv_date_iso:
        iso_fallback = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", combined_search[:1500])
        if iso_fallback:
            inv_date_iso = _parse_invoice_date_token(iso_fallback.group(1))
    if not inv_date_iso:
        raise ValueError("PDF invoice must include a valid Invoice Date.")
    inv_date = date.fromisoformat(inv_date_iso)

    status_match = re.search(
        r"\b(?:Payment\s+Status|Status)\s*[:\-]?\s*(PAID|OVERDUE|PENDING)\b",
        combined_search,
        re.IGNORECASE,
    )
    if status_match:
        payment_status = status_match.group(1).upper()
    elif re.search(r"\bOVERDUE\b", combined_search[:1500], re.IGNORECASE):
        payment_status = "OVERDUE"
    elif re.search(r"\bPAID\b", combined_search[:1500], re.IGNORECASE):
        payment_status = "PAID"
    else:
        payment_status = "PENDING"

    total_matches = list(_TOTAL_DUE_RE.finditer(combined_search))
    stated_total: float | None = None
    if total_matches:
        raw_total = _parse_signed_amount(total_matches[-1].group(1))
        if not math.isfinite(raw_total):
            raise ValueError("Stated invoice total must be finite.")
        stated_total = round(raw_total, 2)

    sub_m = _SUBTOTAL_RE.search(combined_search)
    stated_subtotal = round(_parse_signed_amount(sub_m.group(1)), 2) if sub_m else None
    tax_m = _TAX_RE.search(combined_search)
    tax_amt = round(float(tax_m.group(1).replace(",", "")), 2) if tax_m else 0.0
    prev_m = _PREV_BAL_RE.search(combined_search)
    prev_bal_amt = round(_parse_signed_amount(prev_m.group(1)), 2) if prev_m else 0.0

    extracted_items: list[dict[str, Any]] = []
    seen_currencies: set[str] = set()
    for raw_line in ordered_lines or full_text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if _TAX_SUMMARY_SECTION_RE.match(line):
            break
        if not line or _SUMMARY_LINE_RE.match(line) or _HEADER_SKIP_RE.match(line):
            continue

        desc: str | None = None
        qty = 1.0
        unit_rate = 0.0
        amount = 0.0

        m_qr = _LINE_WITH_QTY_RATE_RE.match(line)
        if m_qr:
            desc = m_qr.group("desc").strip()
            q_val = float(m_qr.group("qty"))
            r_val = float(m_qr.group("rate").replace(",", ""))
            a_val = _parse_signed_amount(m_qr.group("amt"))
            if abs(abs(q_val * r_val) - abs(a_val)) <= max(0.10, abs(a_val) * 0.01):
                qty, unit_rate, amount = q_val, r_val, a_val
            else:
                desc = None

        if desc is None:
            m_drq = _LINE_DESC_RATE_QTY_RE.match(line)
            if m_drq:
                desc = m_drq.group("desc").strip()
                r_val = float(m_drq.group("rate").replace(",", ""))
                q_val = float(m_drq.group("qty"))
                a_val = _parse_signed_amount(m_drq.group("amt"))
                if abs(abs(q_val * r_val) - abs(a_val)) <= max(0.10, abs(a_val) * 0.01):
                    qty, unit_rate, amount = q_val, r_val, a_val
                else:
                    desc = None

        if desc is None:
            m_lq = _LINE_LEADING_QTY_RE.match(line)
            if m_lq:
                desc = m_lq.group("desc").strip()
                q_val = float(m_lq.group("qty"))
                r_val = float(m_lq.group("rate").replace(",", ""))
                a_val = _parse_signed_amount(m_lq.group("amt"))
                if abs(abs(q_val * r_val) - abs(a_val)) <= max(0.10, abs(a_val) * 0.01):
                    qty, unit_rate, amount = q_val, r_val, a_val
                else:
                    desc = None

        if desc is None:
            m_simple = _LINE_SIMPLE_RE.match(line)
            if m_simple:
                desc = m_simple.group("desc").strip()
                raw_amt = m_simple.group("amt_curr") or m_simple.group("amt_dec")
                amount = _parse_signed_amount(raw_amt)
                if m_simple.group("qty") and m_simple.group(3):
                    qty = float(m_simple.group("qty"))
                    unit_rate = abs(_parse_signed_amount(m_simple.group(3)))
                else:
                    qty = 1.0
                    unit_rate = abs(amount)

        if desc is None:
            continue

        if not (math.isfinite(amount) and math.isfinite(qty) and math.isfinite(unit_rate)):
            raise ValueError("Extracted PDF line item contains non-finite numbers.")
        if qty < 0 or unit_rate < 0:
            raise ValueError("Extracted PDF line item contains negative quantity or unit rate.")

        cat = _classify_line_category(desc, amount=amount)
        if cat == "CREDIT_MEMO" and amount > 0:
            amount = -amount
        if amount < 0 and cat != "CREDIT_MEMO":
            raise ValueError("Negative line amount is only valid for Credit Memo / SLA Credit entries.")

        line_curr = _detect_line_currency(line)
        if line_curr:
            seen_currencies.add(line_curr)

        recipient = ""
        rec_match = re.search(r"\bRecipient\s*:\s*([A-Za-z0-9 .,'-]{2,60})", desc, re.IGNORECASE)
        if rec_match:
            recipient = rec_match.group(1).strip()

        extracted_items.append({
            "vendor_name": vendor_name,
            "invoice_date": inv_date,
            "amount_due": round(amount, 2),
            "payment_status": payment_status,
            "invoice_ref": invoice_ref,
            "currency": line_curr or doc_currency,
            "category": cat,
            "quantity": qty,
            "unit_rate": unit_rate,
            "recipient_name": recipient,
            "extraction_mode": extraction_mode,
        })

    if len(seen_currencies) > 1:
        raise ValueError(
            f"PDF invoice mixes conflicting line-item currencies: {sorted(seen_currencies)}"
        )

    final_currency = (next(iter(seen_currencies)) if seen_currencies else doc_currency) or None
    for row in extracted_items:
        row["currency"] = final_currency

    if extracted_items and stated_total is not None:
        line_sum = round(sum(item["amount_due"] for item in extracted_items), 2)
        matches_direct = abs(line_sum - stated_total) <= 0.15
        matches_subtotal = stated_subtotal is not None and abs(line_sum - stated_subtotal) <= 0.15
        matches_with_adjustments = abs((line_sum + tax_amt + prev_bal_amt) - stated_total) <= 0.15
        if not (matches_direct or matches_subtotal or matches_with_adjustments):
            raise ValueError(
                f"Extracted line items sum ({line_sum:,.2f}) does not reconcile to "
                f"stated invoice total ({stated_total:,.2f})."
            )

    if not extracted_items:
        if stated_total is None:
            raise ValueError("Could not extract line items or Total Due amount from invoice PDF.")
        extracted_items.append({
            "vendor_name": vendor_name,
            "invoice_date": inv_date,
            "amount_due": stated_total,
            "payment_status": payment_status,
            "invoice_ref": invoice_ref,
            "currency": final_currency,
            "category": "FIXED_FEE",
            "quantity": 1.0,
            "unit_rate": abs(stated_total),
            "recipient_name": "",
            "extraction_mode": extraction_mode,
        })

    logger.info(
        "Parsed PDF invoice '%s' via %s (%d item(s), currency=%s).",
        filename,
        extraction_mode,
        len(extracted_items),
        final_currency or "unspecified",
    )
    return extracted_items
