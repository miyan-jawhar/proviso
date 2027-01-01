"""Deterministic contract parsing helpers for monthly caps, currency, and dates.

Shared by Legal Agent retrieval analysis and self-service contract ingestion
so term dates and billing ceilings follow identical parsing and conflict rules.
"""

from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import Any

from app.core.entity_matching import vendor_name_profile  # noqa: F401

_CURRENCY_PREFIX = (
    r"(?:(?:INR|USD|GBP|EUR|AUD|CAD|CHF)\s+)?"
    r"(?P<curr>INR|USD|GBP|EUR|AUD|CAD|CHF|£|\$|€|₹|Rs\.?)"
)
_CAP_AMOUNT = r"(?P<num>[0-9][0-9,]*(?:\.[0-9]+)?)(?![0-9,]|\.\d)(?!\s*%)(?:\s*(?P<scale>thousand|million|k|m))?"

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


def extract_currency_from_text(snippet: str) -> str | None:
    """Resolve ISO currency code from a clause snippet without matching word substrings."""
    curr_match = re.search(
        r"\b(INR|USD|GBP|EUR|AUD|CAD|CHF|Rs\.?)\b|(£|\$|€|₹)",
        snippet,
        re.IGNORECASE,
    )
    if curr_match:
        token = (curr_match.group(1) or curr_match.group(2)).lower()
        return CURRENCY_MAP.get(token, token.upper())
    return None


def extract_cap_currency(match: re.Match, metadata: dict | None = None) -> str:
    """Resolve currency ISO code from a matched cap snippet or chunk metadata."""
    detected = extract_currency_from_text(match.group(0))
    if detected:
        return detected
    if metadata and isinstance(metadata.get("currency"), str) and metadata["currency"]:
        return metadata["currency"].upper()
    return "INR"


_PARENTHETICAL_REQUIRE_CTX = re.compile(
    r"\b(?:retainer|fee|fees|compensation|installment|installments|cap|limit|"
    r"ceiling|quarter|payable|paid|rate|salary|consulting)\b",
    re.IGNORECASE,
)
_PARENTHETICAL_EXCLUDE_CTX = re.compile(
    r"\b(?:previously|prior\s+agreement|prior\s+contract|superseded|"
    r"replaced\s+by|formerly|waived|statutory|for\s+example|illustrative|not\s+applicable)\b",
    re.IGNORECASE,
)


def is_valid_cap_match(text: str, match: re.Match) -> bool:
    """Filter out parenthetical matches lacking compensation context or marked superseded."""
    snippet = match.group(0).strip()
    if not snippet.startswith("("):
        return True
    sent_start = max(text.rfind(".", 0, match.start()) + 1, text.rfind("\n", 0, match.start()) + 1, 0)
    sent_end_dot = text.find(".", match.end())
    sent_end_nl = text.find("\n", match.end())
    candidates = [pos for pos in (sent_end_dot, sent_end_nl) if pos != -1]
    sent_end = min(candidates) if candidates else min(len(text), match.end() + 180)
    sentence = text[sent_start:sent_end]
    if _PARENTHETICAL_EXCLUDE_CTX.search(sentence):
        return False
    return bool(_PARENTHETICAL_REQUIRE_CTX.search(sentence))


def iter_cap_matches(text: str):
    """Yield validated MONTHLY_CAP_PATTERN matches across contract text."""
    for match in MONTHLY_CAP_PATTERN.finditer(text):
        if is_valid_cap_match(text, match):
            yield match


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
        rf"(?:expir(?:ing|es)\s+on|expiration\s+date(?:\s+of)?|terminat(?:es|ing)\s+on)\s+({date_expr})",
        rf"\b(?:through|until)\s+({date_expr})",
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
            r"(?:[A-Za-z]+\s+)?\(?\s*(\d+)\s*\)?\s*(months?|years?)\b",
            normalized,
            re.IGNORECASE,
        )
        if dur_match:
            qty = int(dur_match.group(1))
            unit = dur_match.group(2).lower()
            days = qty * 365 if unit.startswith("year") else qty * 30
            exp_date = (date.fromisoformat(eff_date) + timedelta(days=days)).isoformat()

    return eff_date, exp_date


def _add_months(d: date, months: int) -> date:
    """Shift a calendar date cleanly by N months."""
    zero_month = (d.month - 1) + months
    year = d.year + zero_month // 12
    month = zero_month % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def classify_cap_clause(snippet: str, context: str = "") -> str:
    """Classify a monthly monetary match as hard_cap, stepped_schedule, fixed_installment, or fixed_retainer."""
    if re.search(
        r"\b(?:cap|ceiling|limit|maximum|not[\s\-]to[\s\-]exceed|capped\s+at)\b",
        snippet,
        re.IGNORECASE,
    ):
        return "hard_cap"
    combined = f"{snippet} {context}"
    if (
        re.search(
            r"\(\s*(?:(?:INR|USD|GBP|EUR|AUD|CAD|CHF)\s+)?(?:INR|USD|GBP|EUR|AUD|CAD|CHF|£|\$|€|₹|Rs\.?)\s*[0-9,]+(?:\.[0-9]+)?\s*(?:per\s+month|each\s+month|/\s*mo(?:nth)?)\s*\)",
            snippet,
            re.IGNORECASE,
        )
        or re.search(r"\b(?:first|next)\s+\d+\s+quarters\b|\bQ[1-8]\s*[-–]\s*Q[1-8]\b", combined, re.IGNORECASE)
    ):
        return "stepped_schedule"
    if re.search(r"\binstallments?\b", snippet, re.IGNORECASE):
        return "fixed_installment"
    return "fixed_retainer"


def extract_gdpr_flag(text: str) -> bool:
    """Return True if GDPR or data-protection compliance language is present."""
    normalized = re.sub(r"\s+", " ", text).lower()
    has_gdpr = bool(re.search(
        r"\bgdpr\b|general\s+data\s+protection\s+regulation|data\s+protection",
        normalized,
    ))
    if (
        has_gdpr
        and not re.search(r"\bgdpr\b|general\s+data\s+protection\s+regulation", normalized)
        and re.search(r"\bno\s+(?:personal\s+)?data\s+(?:protection|processing)\s+agreement", normalized)
    ):
        return False
    return has_gdpr


def extract_late_fee_pct(text: str) -> float | None:
    """Extract numeric monthly late-payment penalty percentage when present."""
    normalized = re.sub(r"\s+", " ", text).lower()
    penalty_match = re.search(
        r"late\s+payment\s+(?:fee|penalty)\s+of\s+(\d+(?:\.\d+)?)%|"
        r"late[-\s]?fee\s+(?:of\s+)?(\d+(?:\.\d+)?)%|"
        r"late\s+(?:payments?|charges?)\b[^.\n]{0,100}?\(?(\d+(?:\.\d+)?)\s*%\)?",
        normalized,
    )
    if not penalty_match:
        return None
    raw = next((g for g in penalty_match.groups() if g), None)
    return float(raw) if raw is not None else None


_WORD_MULTIPLIERS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def extract_contract_modifiers(text: str) -> dict[str, Any]:
    """Identify billing modifiers that differentiate retainers from exclusive spending caps."""
    normalized = re.sub(r"\s+", " ", text)
    modifiers: dict[str, Any] = {}

    overtime_match = re.search(
        r"hours\s+over\s+(\d+)\s+hours\s+per\s+month[^.\n]{0,80}?"
        r"(?:\$|USD|£|EUR|INR)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        normalized,
        re.IGNORECASE,
    )
    if overtime_match:
        modifiers["overtime_hours_threshold"] = int(overtime_match.group(1))
        modifiers["overtime_hourly_rate"] = float(overtime_match.group(2).replace(",", ""))

    for agg_match in re.finditer(
        r"(?:total\s+(?:amount\s+of\s+compensation|aggregate\s+fixed\s+fee)[^.\n]{0,80}?|"
        r"not\s+to\s+exceed\s+)"
        r"(?:\$|USD|£|EUR|INR)\s*([0-9][0-9,]*(?:\.[0-9]+)?)(?![0-9,]|\.\d)"
        r"(?!\s*(?:per\s+(?:calendar\s+|billing\s+)?month|each\s+(?:calendar\s+|billing\s+)?month|/\s*mo))",
        normalized,
        re.IGNORECASE,
    ):
        preceding = normalized[max(0, agg_match.start() - 50) : agg_match.start()]
        if re.search(r"\b(?:start-up\s+costs?|reimburs\w*|expenses?|office\s+space)\s*(?:of|in\s+an\s+amount)?\s*$", preceding, re.IGNORECASE):
            continue
        agg_val = float(agg_match.group(1).replace(",", ""))
        if agg_val >= 1000:
            modifiers["aggregate_cap"] = int(round(agg_val))
            break

    milestone_match = re.search(
        r"additional\s+one[-\s]time\s+payment\s+of\s+(?:\$|USD|£|EUR|INR)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        normalized,
        re.IGNORECASE,
    )
    if milestone_match:
        modifiers["milestone_bonus"] = float(milestone_match.group(1).replace(",", ""))
    elif re.search(r"\bmilestone\s+payments?\b", normalized, re.IGNORECASE):
        modifiers["milestone_credits"] = True

    reimb_match = re.search(
        r"(?:reimburs(?:e|able)\s+[^.\n]{0,90}?(?:expenses?|travel|start-up\s+costs|attorneys['’]?\s+fees|legal\s+fees)|"
        r"start-up\s+costs\s+not\s+to\s+exceed\s+(?:\$|USD|£|EUR|INR)?\s*([0-9][0-9,]+)|"
        r"up\s+to\s+(?:\$|USD|£|EUR|INR)?\s*([0-9][0-9,]+)\s+for[^.\n]{0,50}?(?:legal|attorneys['’]?)\s+fees)",
        normalized,
        re.IGNORECASE,
    )
    if reimb_match:
        modifiers["reimbursable_expenses"] = True
        cap_amt = next((g for g in reimb_match.groups() if g), None)
        if cap_amt:
            modifiers["reimbursement_cap"] = float(cap_amt.replace(",", ""))

    deposit_match = re.search(
        r"pay[^.\n]{0,40}?deposit\s+(?:equal\s+to\s+)?(?:\$|USD|£|EUR|INR)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        normalized,
        re.IGNORECASE,
    )
    if deposit_match:
        modifiers["upfront_deposit"] = float(deposit_match.group(1).replace(",", ""))

    mult_match = re.search(
        r"each\s+of\s+the\s+(two|three|four|five|six|\d+)\s+(?:founders|advisors|consultants|parties)",
        normalized,
        re.IGNORECASE,
    )
    if mult_match:
        raw_mult = mult_match.group(1).lower()
        modifiers["per_recipient_multiplier"] = _WORD_MULTIPLIERS.get(raw_mult) or int(raw_mult)

    return modifiers


def extract_cap_period_bounds(
    text: str,
    match_start: int,
    match_end: int,
    effective_date: str | None,
    expiry_date: str | None,
) -> tuple[str | None, str | None]:
    """Infer effective period [period_start, period_end] for a cap tier when explicitly stated."""
    raw_tail = text[match_end : min(len(text), match_end + 140)]
    sentence_break = re.search(r"[.;\n](?!\d)", raw_tail)
    tail = raw_tail[: sentence_break.start()] if sentence_break else raw_tail
    raw_head = text[max(0, match_start - 100) : match_start]
    head = raw_head.split(".")[-1]
    local_ctx = f"{head} {text[match_start:match_end]} {tail}"
    date_expr = (
        r"(?:\d{4}-\d{2}-\d{2}"
        r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?[A-Za-z]+,?\s+\d{4}"
        r"|[A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})"
    )

    range_match = re.search(
        rf"(?:from|between)\s+({date_expr})\s+(?:to|through|until|and)\s+({date_expr})",
        local_ctx,
        re.IGNORECASE,
    )
    if range_match:
        p_start = _parse_date_token(range_match.group(1))
        p_end = _parse_date_token(range_match.group(2))
        if p_start and p_end:
            return p_start, p_end

    until_match = re.search(rf"\b(?:until|through|prior\s+to)\s+({date_expr})", tail, re.IGNORECASE)
    if until_match:
        p_end = _parse_date_token(until_match.group(1))
        if p_end:
            return effective_date or p_end, p_end

    from_match = re.search(rf"\b(?:from|effective|starting|beginning)\s+({date_expr})", tail, re.IGNORECASE)
    if from_match:
        p_start = _parse_date_token(from_match.group(1))
        if p_start:
            return p_start, expiry_date or p_start

    # Quarter-based stepped tiers relative to contract effective_date (e.g., Applife Q1-Q4 / Q5-Q8)
    if effective_date:
        eff_dt = date.fromisoformat(effective_date)
        first_q = re.search(r"\bfor\s+the\s+first\s+(\d+)\s+quarters\b|\bQ1\s*[-–]\s*Q(\d+)\b", tail, re.IGNORECASE)
        if first_q:
            q_count = int(first_q.group(1) or first_q.group(2))
            p_end = (_add_months(eff_dt, q_count * 3) - timedelta(days=1)).isoformat()
            return effective_date, p_end

        next_q = re.search(r"\bfor\s+the\s+next\s+(\d+)\s+quarters\b|\bQ(\d+)\s*[-–]\s*Q(\d+)\b", tail, re.IGNORECASE)
        if next_q:
            if next_q.group(1):
                prior_matches = list(
                    re.finditer(
                        r"\bfor\s+the\s+first\s+(\d+)\s+quarters\b|\bQ1\s*[-–]\s*Q(\d+)\b",
                        text[:match_start],
                        re.IGNORECASE,
                    )
                )
                prior_q = (
                    int(prior_matches[-1].group(1) or prior_matches[-1].group(2))
                    if prior_matches
                    else 4
                )
            else:
                prior_q = max(0, int(next_q.group(2)) - 1)
            span_q = int(next_q.group(1)) if next_q.group(1) else (int(next_q.group(3)) - prior_q)
            tier_start = _add_months(eff_dt, prior_q * 3)
            tier_end = expiry_date or (_add_months(tier_start, span_q * 3) - timedelta(days=1)).isoformat()
            return tier_start.isoformat(), tier_end

    return None, None


def _extract_queried_month(query: str) -> str | None:
    """Return YYYY-MM when a query explicitly narrows compliance to one month."""
    if not query:
        return None
    iso_m = re.search(r"\b(\d{4}-\d{2})\b", query)
    if iso_m:
        return iso_m.group(1)
    text_m = re.search(r"\b([A-Za-z]+)\s+(\d{4})\b", query)
    if text_m:
        m_num = _MONTHS.get(text_m.group(1).lower())
        if m_num:
            return f"{int(text_m.group(2)):04d}-{m_num:02d}"
    return None


def is_mid_month_boundary(boundary_date: str, *, is_start: bool, contract_start: str | None = None, contract_end: str | None = None) -> bool:
    """Return True if a tier transition splits a calendar month strictly inside the term."""
    dt = date.fromisoformat(boundary_date)
    if is_start:
        if contract_start and boundary_date == contract_start:
            return False
        return dt.day > 1
    if contract_end and boundary_date == contract_end:
        return False
    last_day = calendar.monthrange(dt.year, dt.month)[1]
    return dt.day < last_day


def has_unresolved_cap_conflict(contract_cap_terms: list[dict[str, Any]], query: str = "") -> bool:
    """Return True when multiple caps cannot be resolved into disjoint calendar tiers."""
    by_vendor: dict[str, list[dict[str, Any]]] = {}
    for term in contract_cap_terms:
        vendor_name = str(term.get("vendor_name", "Unknown"))
        by_vendor.setdefault(vendor_name, []).append(term)

    queried_month = _extract_queried_month(query)
    for terms in by_vendor.values():
        distinct_caps: set[int] = set()
        for t in terms:
            raw_amt = t.get("monthly_cap_amount") or t.get("monthly_cap_inr")
            if isinstance(raw_amt, (int, float)):
                distinct_caps.add(int(raw_amt))
        if len(distinct_caps) <= 1:
            continue

        # Every distinct tier must carry explicit ISO period bounds
        parsed_tiers: list[tuple[str, str, int, str | None, str | None]] = []
        for t in terms:
            p_start = t.get("period_start")
            p_end = t.get("period_end")
            amt = t.get("monthly_cap_amount") or t.get("monthly_cap_inr")
            if not (
                isinstance(p_start, str)
                and isinstance(p_end, str)
                and isinstance(amt, (int, float))
                and re.fullmatch(r"\d{4}-\d{2}-\d{2}", p_start)
                and re.fullmatch(r"\d{4}-\d{2}-\d{2}", p_end)
            ):
                return True
            eff_v = t.get("effective_date")
            exp_v = t.get("expiry_date")
            parsed_tiers.append((
                p_start,
                p_end,
                int(amt),
                eff_v if isinstance(eff_v, str) else None,
                exp_v if isinstance(exp_v, str) else None,
            ))

        parsed_tiers.sort(key=lambda item: (item[0], item[1]))
        for idx in range(len(parsed_tiers) - 1):
            prev_s, prev_e, prev_amt, _, _ = parsed_tiers[idx]
            next_s, next_e, next_amt, _, _ = parsed_tiers[idx + 1]
            if prev_e >= next_s:
                return True
            if queried_month and prev_amt != next_amt:
                # If the user explicitly asks about a month in which two different caps coexist, escalate
                if (prev_e[:7] == queried_month and is_mid_month_boundary(prev_e, is_start=False)) or (
                    next_s[:7] == queried_month and is_mid_month_boundary(next_s, is_start=True)
                ):
                    return True
    return False


def summarize_contract_preview(text: str) -> dict[str, Any]:
    """Summarize extractable cap/date/currency/obligation metadata for uploaded contracts."""
    eff_date, exp_date = extract_contract_dates(text)
    modifiers = extract_contract_modifiers(text)
    has_gdpr = extract_gdpr_flag(text)
    late_fee_pct = extract_late_fee_pct(text)
    caps: list[dict[str, Any]] = []
    seen: set[tuple[int, str, str | None, str | None]] = set()
    for match in iter_cap_matches(text):
        amt = extract_cap_amount(match)
        if amt is None:
            continue
        curr = extract_cap_currency(match)
        snippet = match.group(0).strip()
        p_start, p_end = extract_cap_period_bounds(text, match.start(), match.end(), eff_date, exp_date)
        clause_ctx = text[max(0, match.start() - 60):min(len(text), match.end() + 80)]
        ob_type = classify_cap_clause(snippet, clause_ctx)
        key = (amt, curr, p_start, p_end)
        if key not in seen:
            seen.add(key)
            caps.append({
                "amount": amt,
                "currency": curr,
                "obligation_type": ob_type,
                "period_start": p_start,
                "period_end": p_end,
                "clause": snippet,
            })

    ob_types = {c["obligation_type"] for c in caps}
    if not caps:
        primary_ob_type = "no_monetary_cap"
    elif len({c["amount"] for c in caps}) > 1 and all(c["period_start"] and c["period_end"] for c in caps):
        primary_ob_type = "stepped_schedule"
    elif "hard_cap" in ob_types:
        primary_ob_type = "hard_cap"
    else:
        primary_ob_type = next(iter(ob_types))

    return {
        "effective_date": eff_date,
        "expiry_date": exp_date,
        "extracted_caps": caps,
        "obligation_type": primary_ob_type,
        "contract_modifiers": modifiers,
        "has_gdpr": has_gdpr,
        "late_fee_pct": late_fee_pct or 0.0,
        "has_stepped_or_conflicting_caps": has_unresolved_cap_conflict([
            {
                "vendor_name": "preview",
                "monthly_cap_amount": c["amount"],
                "period_start": c["period_start"],
                "period_end": c["period_end"],
                "effective_date": eff_date,
                "expiry_date": exp_date,
            }
            for c in caps
        ]),
    }
