"""Extended contractual entitlement, escalation, renewal, SLA, and DPA extractors.

Kept separate from ``contract_parser.py`` so monthly cap regexes retain a locked
baseline while multi-clause auditing covers non-cap procurement obligations:
1. Annual CPI / percentage price-escalation caps & floors
2. Auto-renewal flags and written termination/non-renewal notice cutoffs
3. SLA uptime thresholds, service-credit commitments, and volume/credit-memo terms
4. Structured Article 28 Data Processing Agreement (DPA) sub-clause verification
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from app.core.contract_parser import extract_contract_dates

_CPI_MAX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:cpi|consumer\s+price\s+index|automatic\s+increase|annual\s+fee\s+increase|"
        r"cost/fee\s+adjustments?|escalation|price\s+adjustment)\b[\s\S]{0,600}?"
        r"(?:minimum\s+of\s+(?:[a-z\s½]+\(\s*)?(?P<floor>\d+(?:\.\d+)?)\s*%\s*\)?[\s\S]{0,300}?)?"
        r"(?:in\s+no\s+event\s+shall[^;\n]{0,90}?exceed|not\s+to\s+exceed|maximum\s+of|capped\s+at)\s+"
        r"(?:[a-z\s]+\(\s*)?(?P<cap>\d+(?:\.\d+)?)\s*%\)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:not\s+to\s+exceed|maximum(?:\s+annual)?\s+(?:price\s+)?(?:increase|escalation)\s+of|"
        r"escalation\s+cap\s+of)\s+(?:[a-z\s]+\(\s*)?(?P<cap>\d+(?:\.\d+)?)\s*%\)?"
        r"[^;\n]{0,100}?\b(?:cpi|annually|per\s+year|each\s+year)\b",
        re.IGNORECASE,
    ),
)

_AUTO_RENEW_RE = re.compile(
    r"\b(?:automatically\s+renew|auto[-\s]?renew(?:al|s)?|shall\s+renew\s+for\s+successive)\b",
    re.IGNORECASE,
)

_NOTICE_WINDOW_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:written\s+notice\s+of\s+(?:non[-\s]?renewal|termination)|"
        r"notice\s+not\s+to\s+renew|terminate\s+(?:this\s+agreement\s+)?(?:upon|with))\b[^.\n]{0,120}?"
        r"\b(?:at\s+least\s+)?(?:[a-z]+\s+\(\s*)?(?P<days>\d+)\s*\)?\s*days\b"
        r"(?:\s*(?:prior\s+written|prior\s+to|before))?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:at\s+least\s+)?(?:[a-z]+\s+\(\s*)?(?P<days>\d+)\s*\)?\s*days['’]?\s+"
        r"(?:prior\s+)?written\s+notice\s+prior\s+to\s+(?:the\s+)?(?:end|expiration|renewal|termination)\b",
        re.IGNORECASE,
    ),
)

_SLA_UPTIME_RE = re.compile(
    r"(?:\b(\d{2}(?:\.\d+)?)\s*%\s+(?:uptime|availability)\b|"
    r"\b(?:uptime|availability|service\s+level)\b[^.\n]{0,50}?\b(\d{2}(?:\.\d+)?)\s*%)",
    re.IGNORECASE,
)
_SLA_CREDIT_RE = re.compile(
    r"(?:\b(\d+(?:\.\d+)?)\s*%\s+(?:service\s+credit|sla\s+credit|fee\s+credit|credit\s+memo)\b|"
    r"\b(?:service\s+credit|sla\s+credit|fee\s+credit|credit\s+memo)\b[^.\n]{0,80}?\b(\d+(?:\.\d+)?)\s*%?)",
    re.IGNORECASE,
)
_VOLUME_DISCOUNT_RE = re.compile(
    r"(?:\b(\d+(?:\.\d+)?)\s*%\s+(?:volume\s+discount|tiered\s+discount|step[-\s]?down\s+discount)\b|"
    r"\b(?:volume\s+discount|tiered\s+discount|step[-\s]?down\s+discount|most\s+favored)\b[^.\n]{0,100}?"
    r"(?:(\d+(?:\.\d+)?)\s*%)?)",
    re.IGNORECASE,
)

_BREACH_WINDOW_RE = re.compile(
    r"(?:\bwithin\s+(?P<hours>\d+)\s*(?:hours?|hrs?)\b[^.\n]{0,90}?"
    r"(?:breach|security\s+incident|unauthorized\s+(?:use|disclosure)|notification))|"
    r"(?:(?:breach|security\s+incident|unauthorized\s+(?:use|disclosure))\b[^.\n]{0,100}?"
    r"(?:\bwithin\s+(?P<hours_post>\d+)\s*(?:hours?|hrs?)|without\s+undue\s+delay))",
    re.IGNORECASE,
)


def extract_cpi_escalation_terms(text: str) -> dict[str, Any]:
    """Extract annual CPI / fee-escalation percentage caps and floors from contract text."""
    normalized = re.sub(r"\s+", " ", text)
    for pattern in _CPI_MAX_PATTERNS:
        m = pattern.search(normalized)
        if m:
            groups = m.groupdict()
            cap_raw = groups.get("cap")
            floor_raw = groups.get("floor")
            if floor_raw is None:
                floor_window = normalized[max(0, m.start() - 450) : m.end()]
                fl_m = re.search(
                    r"\b(?:minimum|floor|greater\s+of)\b[^%\n]{0,70}?(\d+(?:\.\d+)?)\s*%",
                    floor_window,
                    re.IGNORECASE,
                )
                floor_raw = fl_m.group(1) if fl_m else None
            cap_pct = float(cap_raw) if cap_raw is not None else None
            floor_pct = float(floor_raw) if floor_raw is not None else None
            index_match = re.search(r"\b(CPI|Consumer\s+Price\s+Index|PPI|salary)\b", m.group(0), re.I)
            return {
                "has_escalation_clause": True,
                "escalation_cap_pct": cap_pct,
                "escalation_floor_pct": floor_pct,
                "escalation_index": index_match.group(1).upper() if index_match else "FIXED",
                "clause_snippet": m.group(0).strip()[:280],
            }
    return {
        "has_escalation_clause": False,
        "escalation_cap_pct": None,
        "escalation_floor_pct": None,
        "escalation_index": None,
        "clause_snippet": "",
    }


def extract_renewal_notice_terms(
    text: str,
    *,
    expiry_date: str | None = None,
) -> dict[str, Any]:
    """Extract auto-renewal status, required non-renewal notice days, and cutoff date."""
    normalized = re.sub(r"\s+", " ", text)
    if not expiry_date:
        _, expiry_date = extract_contract_dates(normalized)

    auto_renew = bool(_AUTO_RENEW_RE.search(normalized))
    notice_days: int | None = None
    snippet = ""

    for pattern in _NOTICE_WINDOW_PATTERNS:
        m = pattern.search(normalized)
        if m:
            days = int(m.group("days"))
            if 1 <= days <= 365:
                notice_days = days
                snippet = m.group(0).strip()[:280]
                break

    if not snippet and auto_renew:
        m_ar = _AUTO_RENEW_RE.search(normalized)
        if m_ar:
            snippet = normalized[max(0, m_ar.start() - 40) : min(len(normalized), m_ar.end() + 140)].strip()

    cutoff_date: str | None = None
    if expiry_date and notice_days is not None:
        try:
            cutoff_date = (date.fromisoformat(expiry_date) - timedelta(days=notice_days)).isoformat()
        except ValueError:
            cutoff_date = None

    return {
        "auto_renew": auto_renew,
        "renewal_notice_days": notice_days,
        "cancellation_cutoff_date": cutoff_date,
        "expiry_date": expiry_date,
        "clause_snippet": snippet,
    }


def extract_sla_and_discount_terms(text: str) -> dict[str, Any]:
    """Extract SLA uptime commitments, service-credit ratios, and volume discount clauses."""
    normalized = re.sub(r"\s+", " ", text)
    up_m = _SLA_UPTIME_RE.search(normalized)
    cred_m = _SLA_CREDIT_RE.search(normalized)
    vol_m = _VOLUME_DISCOUNT_RE.search(normalized)
    uptime_pct = (up_m.group(1) or up_m.group(2)) if up_m else None
    credit_pct = (cred_m.group(1) or cred_m.group(2)) if cred_m else None
    vol_pct = (vol_m.group(1) or vol_m.group(2)) if vol_m else None
    return {
        "has_sla_clause": bool(up_m or cred_m),
        "sla_uptime_pct": float(uptime_pct) if uptime_pct else None,
        "sla_credit_pct": float(credit_pct) if credit_pct else None,
        "has_credit_memo_or_sla_credit": bool(cred_m),
        "has_volume_discount": bool(vol_m),
        "volume_discount_pct": float(vol_pct) if vol_pct else None,
    }


def extract_dpa_obligations(text: str) -> dict[str, Any]:
    """Audit structured GDPR / Article 28 DPA sub-clauses instead of single-keyword presence."""
    normalized = re.sub(r"\s+", " ", text).lower()
    explicit_negative = bool(
        re.search(r"\bno\s+(?:personal\s+)?data\s+(?:protection|processing)\s+agreement", normalized)
    )
    has_privacy_scope = bool(
        re.search(
            r"\bgdpr\b|general\s+data\s+protection\s+regulation|"
            r"data\s+(?:protection|processing)\s+(?:agreement|addendum|law|laws|requirements)|"
            r"\bapplicable\s+data\s+protections?\s+law",
            normalized,
        )
    ) and not explicit_negative

    if not has_privacy_scope:
        return {
            "data_protection_present": False,
            "role_defined": False,
            "security_measures": False,
            "breach_notification_clause": False,
            "breach_notification_hours": None,
            "subprocessor_controls": False,
            "data_return_or_deletion": False,
            "covered_pillars": 0,
            "total_pillars": 5,
            "missing_subclauses": [
                "data_protection_scope",
                "controller_processor_role",
                "technical_security_measures",
                "breach_notification_window",
                "subprocessor_authorization",
                "return_or_deletion_on_termination",
            ],
            "compliance_grade": "HIGH",
        }

    role_defined = bool(
        re.search(
            r"\b(?:data\s+processor|data\s+controller|service\s+provider\s+shall\s+process|"
            r"acting\s+as\s+(?:a\s+)?(?:processor|controller))\b",
            normalized,
        )
    )
    security_measures = bool(
        re.search(
            r"\b(?:technical\s+and\s+organizational\s+measures|appropriate\s+safeguards|"
            r"encryption\s+at\s+rest|security\s+of\s+personal\s+data)\b",
            normalized,
        )
    )
    breach_match = _BREACH_WINDOW_RE.search(normalized)
    breach_clause = bool(
        breach_match
        or re.search(
            r"\breport[^.\n]{0,80}?(?:unauthorized|security\s+breach|personal\s+(?:data|information)\s+breach|"
            r"(?:use\s+or\s+)?disclosure\s+of\s+personal\s+(?:data|information)\s+not\s+permitted)",
            normalized,
        )
    )
    breach_hours: int | None = None
    if breach_match:
        raw_h = breach_match.group("hours") or breach_match.group("hours_post")
        if raw_h:
            breach_hours = int(raw_h)

    subprocessor_controls = bool(
        re.search(
            r"\bsub[-\s]?processor|ensure\s+that\s+any\s+of\s+its\s+(?:agents|subcontractors|affiliates|employees)(?:\s+or\s+\w+)?\s+agrees?\b",
            normalized,
        )
    )
    return_or_deletion = bool(
        re.search(
            r"\b(?:return\s+or\s+destroy|delete\s+or\s+return|destroy\s+all\s+personal)\b",
            normalized,
        )
    )

    pillars = {
        "controller_processor_role": role_defined,
        "technical_security_measures": security_measures,
        "breach_notification_window": breach_clause,
        "subprocessor_authorization": subprocessor_controls,
        "return_or_deletion_on_termination": return_or_deletion,
    }
    covered = sum(1 for v in pillars.values() if v)
    missing = [name for name, present in pillars.items() if not present]
    grade = "LOW" if covered >= 2 else "MEDIUM"

    return {
        "data_protection_present": True,
        "role_defined": role_defined,
        "security_measures": security_measures,
        "breach_notification_clause": breach_clause,
        "breach_notification_hours": breach_hours,
        "subprocessor_controls": subprocessor_controls,
        "data_return_or_deletion": return_or_deletion,
        "covered_pillars": covered,
        "total_pillars": 5,
        "missing_subclauses": missing,
        "compliance_grade": grade,
    }


def extract_all_clause_obligations(
    text: str,
    *,
    expiry_date: str | None = None,
) -> dict[str, Any]:
    """Return structured CPI escalation, renewal notice, SLA/discount, and DPA metadata."""
    cpi = extract_cpi_escalation_terms(text)
    renewal = extract_renewal_notice_terms(text, expiry_date=expiry_date)
    sla = extract_sla_and_discount_terms(text)
    dpa = extract_dpa_obligations(text)

    modifiers: dict[str, Any] = {}
    if cpi["has_escalation_clause"] and cpi["escalation_cap_pct"] is not None:
        modifiers["escalation_cap_pct"] = cpi["escalation_cap_pct"]
        if cpi["escalation_floor_pct"] is not None:
            modifiers["escalation_floor_pct"] = cpi["escalation_floor_pct"]
    if renewal["auto_renew"]:
        modifiers["auto_renew"] = True
    if renewal["renewal_notice_days"] is not None:
        modifiers["renewal_notice_days"] = renewal["renewal_notice_days"]
    if renewal["cancellation_cutoff_date"] is not None:
        modifiers["cancellation_cutoff_date"] = renewal["cancellation_cutoff_date"]
    if sla["sla_credit_pct"] is not None:
        modifiers["sla_credit_pct"] = sla["sla_credit_pct"]
    if sla["has_volume_discount"] and sla["volume_discount_pct"] is not None:
        modifiers["volume_discount_pct"] = sla["volume_discount_pct"]

    return {
        "cpi_escalation": cpi,
        "renewal_notice": renewal,
        "sla_and_discount": sla,
        "dpa_obligations": dpa,
        "extended_modifiers": modifiers,
    }
