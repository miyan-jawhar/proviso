"""Deterministic vendor identity matching and query-intent classification."""

from __future__ import annotations

import re

_NAME_SPAN_PATTERN = re.compile(
    r"\b[A-Z][A-Za-z0-9&.'-]*(?:\s*,?\s+(?:[A-Z][A-Za-z0-9&.'-]*|and|&))*"
)
_QUERY_PREFIXES = {
    "are", "assess", "audit", "check", "compare", "does", "did", "find",
    "have", "is", "review", "show", "summarize", "what",
}
_NAME_CONNECTORS = {"and", "the"}
_LEGAL_DESIGNATORS = {
    "ag", "bv", "co", "company", "corp", "corporation", "gmbh", "group",
    "inc", "incorporated", "limited", "llc", "llp", "lp", "ltd", "plc",
    "private", "pvt", "sa",
}
_IGNORED_NON_VENDOR_TOKENS = {
    "GDPR", "SQL", "INR", "USD", "GBP", "EUR", "AUD", "CAD", "CHF",
    "SLA", "DPA", "MSA", "SOW", "NDA", "LOI", "PDF", "AI", "LLM", "XAI",
    "Q1", "Q2", "Q3", "Q4", "ID",
}
_DOCUMENT_REF_PATTERN = re.compile(
    r"^(?:id|article|section|clause|page|exhibit|schedule|table|appendix)\s*#?[a-z0-9.]+$",
    re.IGNORECASE,
)

_ORG_INDICATOR_TOKENS = _LEGAL_DESIGNATORS | {
    "associates", "bio", "bioscience", "capital", "cloud", "consulting",
    "enterprises", "holdings", "industries", "labs", "logistics",
    "partners", "services", "solutions", "systems", "tech", "technologies",
}
_GENERIC_SUBJECT_TOKENS = {
    "a", "above", "agreement", "agreements", "all", "amount", "an", "any", "april",
    "august", "average", "below", "billing", "cap", "caps", "clause", "clauses",
    "client", "clients", "company", "compliance", "compliant", "contract",
    "contracts", "cost", "costs", "data", "december", "different", "draft",
    "duplicate", "duplicates", "each", "email", "every", "exceed", "exceeded",
    "exceeds", "executed", "february", "fee", "fees", "find", "first", "five",
    "for", "from", "gdpr", "have", "here", "how", "in", "invoice", "invoices",
    "is", "it", "its", "january", "july", "june", "last", "late", "ledger",
    "limit", "list", "march", "maximum", "may", "missing", "month", "monthly",
    "my", "new", "no", "november", "october", "of", "old", "on", "original",
    "other", "our", "overdue", "overpay", "overpaying", "overpayment", "paid",
    "pay", "payment", "payments", "penalty", "period", "protection", "revised",
    "same", "second", "september", "some", "spend", "spending", "such",
    "supplier", "suppliers", "ten", "term", "terms", "termination", "that",
    "the", "their", "them", "there", "these", "they", "third", "this", "those",
    "top", "total", "under", "vendor", "vendors", "we", "what", "whether",
    "which", "who", "with", "year", "your",
}

_LOWER_SUBJECT_PATTERN = re.compile(
    r"\b(?:for|of|to|with|between|against|overpaying|audit|assess|check|review|compare|does|did|is|are|has|was|were)\s+"
    r"([a-z0-9][a-z0-9,&.' -]{1,80}?)"
    r"(?='s\b|\s+(?:based\s+on|contract|agreement|amendment|billing|monthly|annual|cap|limit|"
    r"ceiling|maximum|gdpr|data[\s\-]?protection|late|penalty|payment|payments|"
    r"invoice|invoices|spend|cost|obligation|obligations|termination|clause|clauses|"
    r"compliance|compliant|comply|complies|overrun|overruns|exceed|exceeds|exceeded|"
    r"breach|breached|breaches|meet|meets|met|contain|contains|violate|violates|"
    r"under|within|during|for\s+(?:contract|gdpr|monthly|payment|late|termination|compliance)|"
    r"has|have|had|is|are|in\s+\d{4})|[?.!,;]|$)",
    re.IGNORECASE,
)


def is_monthly_cap_question(query: str) -> bool:
    """Identify billing-cap / overpayment compliance questions consistently."""
    return bool(re.search(
        r"\b(monthly\s+)?cap\b|\boverpay(?:ment|ing)?\b|\bbilling\s+limit\b|"
        r"\bmaximum\s+allowed\b|\bnot[\s\-]to[\s\-]exceed\b",
        query,
        re.IGNORECASE,
    ))


def vendor_name_profile(text: str) -> tuple[frozenset[str], frozenset[str]]:
    """Normalize punctuation and &/and connectors while preserving legal suffixes."""
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    legal_designators = frozenset(tokens & _LEGAL_DESIGNATORS)
    base_tokens = frozenset(tokens - _NAME_CONNECTORS - _LEGAL_DESIGNATORS)
    return base_tokens, legal_designators


def _extract_lowercase_candidates(query: str) -> list[str]:
    """Capture explicit vendor spans from lowercase queries without false positives."""
    candidates: list[str] = []
    seen: set[str] = set()
    leading_fillers = _QUERY_PREFIXES | {
        "a", "an", "any", "auditing", "breach", "breaching", "checking",
        "exceed", "exceeded", "exceeding", "for", "if", "my", "our", "overpay",
        "overpaying", "pay", "paying", "reviewing", "the", "there", "they",
        "we", "whether", "you",
    }
    for match in _LOWER_SUBJECT_PATTERN.finditer(query):
        raw = re.sub(r"(?i)'s\b", "", match.group(1)).strip(" ,.")
        tokens = re.findall(r"[a-z0-9]+", raw.lower())
        while tokens and tokens[0] in leading_fillers:
            tokens.pop(0)
        while tokens and tokens[-1] in {"for", "of", "with", "to", "in", "by", "on"}:
            tokens.pop()
        if not tokens:
            continue
        if all(tok in _GENERIC_SUBJECT_TOKENS or tok.isdigit() for tok in tokens):
            continue
        non_generic = [tok for tok in tokens if tok not in _GENERIC_SUBJECT_TOKENS]
        has_org_cue = any(tok in _ORG_INDICATOR_TOKENS for tok in tokens)
        if len(non_generic) < 2 and not has_org_cue:
            continue
        normalized = " ".join(tokens)
        if normalized not in seen:
            candidates.append(normalized)
            seen.add(normalized)
    return candidates


def vendor_name_candidates(query: str) -> list[str]:
    """Extract user-supplied entity name spans (capitalized first, then lowercase spans)."""
    candidates: list[str] = []
    seen: set[str] = set()

    for match in _NAME_SPAN_PATTERN.finditer(query):
        candidate = re.sub(r"(?i)'s\b", "", match.group(0)).strip(" ,.")
        tokens = re.findall(r"[A-Za-z0-9]+", candidate)
        while tokens and tokens[0].lower() in _QUERY_PREFIXES:
            tokens.pop(0)
        if not tokens:
            continue
        normalized = " ".join(tokens)
        if normalized.lower() not in seen:
            candidates.append(normalized)
            seen.add(normalized.lower())

    for lower_cand in _extract_lowercase_candidates(query):
        if lower_cand not in seen:
            candidates.append(lower_cand)
            seen.add(lower_cand)

    return candidates


def match_vendor_with_provenance(
    vendor_names: set[str],
    query: str,
    *,
    vendor_id_map: dict[str, str] | None = None,
    approved_aliases: dict[tuple[frozenset[str], frozenset[str]], tuple[str, dict]] | None = None,
) -> tuple[str | None, dict | None]:
    """Return canonical vendor name plus alias provenance when resolved via registry."""
    if not vendor_names:
        return None, None
    if vendor_id_map:
        id_match = re.search(r"\bvendor\s+(?:with\s+)?id\s*#?\s*(\d+)\b", query, re.IGNORECASE)
        if id_match:
            resolved = vendor_id_map.get(id_match.group(1))
            if resolved in vendor_names:
                return resolved, None

    vendor_profiles = {
        vendor_name: vendor_name_profile(vendor_name)
        for vendor_name in vendor_names
    }
    candidates = vendor_name_candidates(query)
    matches: set[str] = set()
    for candidate in candidates:
        candidate_profile = vendor_name_profile(candidate)
        if not candidate_profile[0]:
            continue
        for vendor_name, vendor_profile in vendor_profiles.items():
            if candidate_profile == vendor_profile:
                matches.add(vendor_name)

    if len(matches) == 1:
        return next(iter(matches)), None

    # Check approved vendor aliases only when exact legal names did not resolve
    if approved_aliases:
        alias_hits: list[tuple[str, str, dict]] = []
        for candidate in candidates:
            candidate_profile = vendor_name_profile(candidate)
            if candidate_profile in approved_aliases:
                canon_name, prov = approved_aliases[candidate_profile]
                if canon_name in vendor_names:
                    alias_hits.append((candidate, canon_name, prov))
        unique_canon = {item[1] for item in alias_hits}
        if len(unique_canon) == 1:
            matched_cand, canon_name, prov = alias_hits[0]
            return canon_name, {**prov, "matched_query_span": matched_cand}

    # Only fall back to lowercase full-span scanning when candidate extraction found
    # no explicit entity span (so failed variants like "Davis and Sons India" or
    # "Doyle Limited" never fall through to partial/substring matching).
    if not candidates:
        normalized_query = " " + re.sub(r"[^a-z0-9]+", " ", query.lower()).strip() + " "
        allowed_boundary = _GENERIC_SUBJECT_TOKENS | _QUERY_PREFIXES | {"and", "or", "for", "of", "with", "to", "in", "on", "by"}
        profile_hits: set[str] = set()
        for vendor_name in vendor_names:
            tokens = [
                tok
                for tok in re.findall(r"[a-z0-9]+", vendor_name.lower())
                if tok not in _NAME_CONNECTORS
            ]
            if len(tokens) < 2:
                continue
            pattern = r"\b" + r"\s+(?:and\s+)?".join(re.escape(tok) for tok in tokens) + r"\b"
            m = re.search(pattern, normalized_query)
            if not m:
                continue
            trailing = normalized_query[m.end():].strip().split()
            leading = normalized_query[:m.start()].strip().split()
            if trailing and trailing[0] not in allowed_boundary:
                continue
            if leading and leading[-1] not in allowed_boundary:
                continue
            profile_hits.add(vendor_name)
        if len(profile_hits) == 1:
            return next(iter(profile_hits)), None

    return None, None


def match_vendor_from_inventory(
    vendor_names: set[str],
    query: str,
    *,
    vendor_id_map: dict[str, str] | None = None,
    approved_aliases: dict[tuple[frozenset[str], frozenset[str]], tuple[str, dict]] | None = None,
) -> str | None:
    """Return an exact normalized legal vendor name (or approved alias) from an explicit span or ID."""
    matched, _ = match_vendor_with_provenance(
        vendor_names,
        query,
        vendor_id_map=vendor_id_map,
        approved_aliases=approved_aliases,
    )
    return matched


_NON_ENTITY_TOKENS = _GENERIC_SUBJECT_TOKENS | _QUERY_PREFIXES | {
    "am", "been", "being", "can", "could", "did", "do", "does",
    "had", "has", "may", "might", "must", "shall", "should",
    "was", "were", "will", "would",
}


def has_explicit_vendor_subject(query: str) -> bool:
    """Return True when the query names a vendor entity or numeric vendor ID."""
    if re.search(r"\bvendor\s+(?:with\s+)?id\s*#?\s*\d+\b", query, re.IGNORECASE):
        return True
    for candidate in vendor_name_candidates(query):
        upper = candidate.upper()
        if upper in _IGNORED_NON_VENDOR_TOKENS or _DOCUMENT_REF_PATTERN.fullmatch(candidate):
            continue
        tokens = re.findall(r"[a-z0-9]+", candidate.lower())
        if any(tok not in _NON_ENTITY_TOKENS and not tok.isdigit() for tok in tokens):
            return True
    return False


def unmatched_reference_from_inventory(
    vendor_names: set[str], query: str, matched_vendor: str | None
) -> str | None:
    """Return an explicit named vendor reference that failed exact entity matching."""
    if not vendor_names or matched_vendor:
        return None
    id_match = re.search(r"\bvendor\s+(?:with\s+)?id\s*#?\s*(\d+)\b", query, re.IGNORECASE)
    if id_match:
        return f"Vendor ID {id_match.group(1)}"
    for candidate in vendor_name_candidates(query):
        upper = candidate.upper()
        if upper in _IGNORED_NON_VENDOR_TOKENS or _DOCUMENT_REF_PATTERN.fullmatch(candidate):
            continue
        if vendor_name_profile(candidate)[0]:
            return candidate
    return None
