"""Deterministic contract parsing helpers for monthly caps, currency, and dates.

Shared by Legal Agent retrieval analysis and self-service contract ingestion
so term dates and billing ceilings follow identical parsing and conflict rules.
"""

from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import Any

_CURRENCY_PREFIX = (
    r"(?:(?:INR|USD|GBP|EUR|AUD|CAD|CHF)\s+)?"
    r"(?P<curr>INR|USD|GBP|EUR|AUD|CAD|CHF|£|\$|€|₹|Rs\.?)"
)
_CAP_AMOUNT = r"(?P<num>[0-9][0-9,]*(?:\.[0-9]+)?)(?!\s*%)(?:\s*(?P<scale>thousand|million|k|m))?"

MONTHLY_CAP_PATTERN = re.compile(
    rf"""
    (?:
        # Form 1: explicit cap / ceiling / monthly fee keyword before amount
        (?:maximum\s+|not[\s\-]to[\s\-]exceed\s+)?
        monthly\s+(?:[a-z\-]+\s+){{0,5}}?
        (?:cap|limit|ceiling|fee|retainer|not[\s\-]to[\s\-]exceed(?:\s+amount)?)
        (?:\s+(?:for\s+[^.,;\n]{{1,60}}?))?
        \s+(?:of|is|at|shall\s+be)\s+
        {_CURRENCY_PREFIX}\s*{_CAP_AMOUNT}
    |
        # Form 2: "not to exceed [amount of] <CURRENCY> <AMOUNT> (...) per month"
        (?:not[\s\-]to[\s\-]exceed|maximum(?:\s+(?:monthly|billing|fee|cap))?\s+of)
        (?:\s+(?:amount|cap|limit|fee|ceiling)\s+of)?\s+
        (?:(?:INR|USD|GBP|EUR|AUD|CAD|CHF)\s+)?
        (?:INR|USD|GBP|EUR|AUD|CAD|CHF|£|\$|€|₹|Rs\.?)\s*
        ([0-9][0-9,]*(?:\.[0-9]+)?)(?!\s*%)(?:\s*(thousand|million|k|m))?
        (?:\s*\([^)]*\))?
        \s*(?:per\s+month|each\s+month|/\s*mo(?:nth)?)
    |
        # Form 3: "<CURRENCY> <AMOUNT> monthly ... fee"
        (?:(?:INR|USD|GBP|EUR|AUD|CAD|CHF)\s+)?
        (?:INR|USD|GBP|EUR|AUD|CAD|CHF|£|\$|€|₹|Rs\.?)\s*
        ([0-9][0-9,]*(?:\.[0-9]+)?)(?!\s*%)(?:\s*(thousand|million|k|m))?
        \s+monthly\s+(?:consulting|service|services|retainer|management|billing)?\s*fee\b
    |
        # Form 4: "(monthly fee|fixed fee|retainer|installments) (of|at) <CURRENCY> <AMOUNT> (...) per month"
        (?:monthly\s+(?:fee|retainer|installments?)|fixed\s+fee|retainer|installments?)\s+
        (?:of|at|is)\s+
        (?:(?:INR|USD|GBP|EUR|AUD|CAD|CHF)\s+)?
        (?:INR|USD|GBP|EUR|AUD|CAD|CHF|£|\$|€|₹|Rs\.?)\s*
        ([0-9][0-9,]*(?:\.[0-9]+)?)(?!\s*%)(?:\s*(thousand|million|k|m))?
        (?:\s*\([^)]*\))?
        \s*(?:per\s+month|each\s+month)
    |
        # Form 5: parenthetical per-month rate e.g. "($2,777 per month)" in stepped schedules
        \(\s*(?:(?:INR|USD|GBP|EUR|AUD|CAD|CHF)\s+)?
        (?:INR|USD|GBP|EUR|AUD|CAD|CHF|£|\$|€|₹|Rs\.?)\s*
        ([0-9][0-9,]*(?:\.[0-9]+)?)(?!\s*%)(?:\s*(thousand|million|k|m))?
        \s*(?:per\s+month|each\s+month|/\s*mo(?:nth)?)\s*\)
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

CURRENCY_MAP = {
    "$": "USD",
    "usd": "USD",
    "£": "GBP",
    "gbp": "GBP",
    "€": "EUR",
    "eur": "EUR",
    "₹": "INR",
    "rs": "INR",
    "rs.": "INR",
    "inr": "INR",
    "aud": "AUD",
    "cad": "CAD",
    "chf": "CHF",
}

_MONTHS = {
    name.lower(): idx
    for idx, name in enumerate(calendar.month_name)
    if name
}
_MONTHS.update({
    name.lower(): idx
    for idx, name in enumerate(calendar.month_abbr)
    if name
})


def extract_cap_amount(match: re.Match) -> int | None:
    """Extract the numeric cap amount (with optional k/m multiplier) from a match."""
    num_str: str | None = None
    scale_str: str | None = None
    for group in match.groups():
        if not group:
            continue
        if re.fullmatch(r"[0-9][0-9,]*(?:\.[0-9]+)?", group):
            if num_str is None:
                num_str = group
        elif group.lower() in {"k", "m", "thousand", "million"} and scale_str is None:
            scale_str = group.lower()
    if num_str is None:
        return None
    try:
        value = float(num_str.replace(",", ""))
    except ValueError:
        return None
    if scale_str in {"k", "thousand"}:
        value *= 1_000
    elif scale_str in {"m", "million"}:
        value *= 1_000_000
    return int(round(value))


def extract_cap_currency(match: re.Match, metadata: dict | None = None) -> str:
    """Resolve currency ISO code from a matched cap snippet or chunk metadata."""
    snippet = match.group(0)
    curr_match = re.search(
        r"\b(INR|USD|GBP|EUR|AUD|CAD|CHF)\b|(£|\$|€|₹|Rs\.?)",
        snippet,
        re.IGNORECASE,
    )
    if curr_match:
        token = (curr_match.group(1) or curr_match.group(2)).lower()
        return CURRENCY_MAP.get(token, token.upper())
    if metadata and isinstance(metadata.get("currency"), str) and metadata["currency"]:
        return metadata["currency"].upper()
    return "INR"


def _parse_date_token(raw: str) -> str | None:
    """Parse ISO or English month-day-year dates into YYYY-MM-DD."""
    text = re.sub(r"\s+", " ", raw.strip(" ,.;"))
    iso_match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text)
    if iso_match:
        try:
            return date.fromisoformat(text).isoformat()
        except ValueError:
            return None

    # Day Month Year ("9th day of September 2022" or "15 September 2022")
    dmy = re.fullmatch(
        r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?([A-Za-z]+),?\s+(\d{4})",
        text,
        re.IGNORECASE,
    )
    if dmy:
        month = _MONTHS.get(dmy.group(2).lower())
        if month:
            try:
                return date(int(dmy.group(3)), month, int(dmy.group(1))).isoformat()
            except ValueError:
                return None

    # Month Day Year ("September 9, 2022" or "August 4, 2023")
    mdy = re.fullmatch(
        r"([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})",
        text,
        re.IGNORECASE,
    )
    if mdy:
        month = _MONTHS.get(mdy.group(1).lower())
        if month:
            try:
                return date(int(mdy.group(3)), month, int(mdy.group(2))).isoformat()
            except ValueError:
                return None
    return None


def extract_contract_dates(text: str) -> tuple[str | None, str | None]:
    """Extract effective_date and expiry_date (YYYY-MM-DD) from raw contract text."""
    normalized = re.sub(r"\s+", " ", text)
    date_expr = (
        r"(?:\d{4}-\d{2}-\d{2}"
        r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?[A-Za-z]+,?\s+\d{4}"
        r"|[A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})"
    )

    eff_date: str | None = None
    eff_patterns = [
        rf"(?:effective\s+(?:date|as\s+of)|becomes\s+effective\s+on|entered\s+into\s+(?:as\s+of|on)|dated\s+as\s+of)\s+(?:this\s+)?({date_expr})",
        rf"({date_expr})\s*\(\s*the\s+[“\"]?effective\s+date[”\"]?\s*\)",
    ]
    for pattern in eff_patterns:
        m = re.search(pattern, normalized, re.IGNORECASE)
        if m:
            eff_date = _parse_date_token(m.group(1))
            if eff_date:
                break

    exp_date: str | None = None
    exp_patterns = [
        rf"(?:expir(?:ing|es)\s+on|expiration\s+date(?:\s+of)?|terminat(?:es|ing)\s+on|through|until)\s+({date_expr})",
    ]
    for pattern in exp_patterns:
        m = re.search(pattern, normalized, re.IGNORECASE)
        if m:
            exp_date = _parse_date_token(m.group(1))
            if exp_date:
                break

    if eff_date and not exp_date:
        dur_match = re.search(
            r"\b(?:remains\s+in\s+force\s+for|for\s+a\s+(?:term|period)\s+of\s+|term\s+of(?:\s+the\s+agreement)?\s+(?:shall\s+be\s+)?(?:for\s+)?(?:a\s+period\s+of\s+)?)"
            r"(?:\w+\s*\()?"
            r"(\d+)\s*(months?|years?)\b",
            normalized,
            re.IGNORECASE,
        )
        if dur_match:
            qty = int(dur_match.group(1))
            unit = dur_match.group(2).lower()
            days = qty * 365 if unit.startswith("year") else qty * 30
            exp_date = (date.fromisoformat(eff_date) + timedelta(days=days)).isoformat()

    return eff_date, exp_date


def summarize_contract_preview(text: str) -> dict[str, Any]:
    """Summarize extractable cap/date/currency metadata for uploaded contracts."""
    eff_date, exp_date = extract_contract_dates(text)
    caps: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for match in MONTHLY_CAP_PATTERN.finditer(text):
        amt = extract_cap_amount(match)
        if amt is None:
            continue
        curr = extract_cap_currency(match)
        if (amt, curr) not in seen:
            seen.add((amt, curr))
            caps.append({"amount": amt, "currency": curr, "clause": match.group(0).strip()})
    return {
        "effective_date": eff_date,
        "expiry_date": exp_date,
        "extracted_caps": caps,
        "has_stepped_or_conflicting_caps": len({c["amount"] for c in caps}) > 1,
    }
