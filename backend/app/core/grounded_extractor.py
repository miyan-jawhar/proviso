"""Span-grounded LLM clause extractor with deterministic verbatim verification.

Used only when deterministic regex rules match no structured monthly obligation
on an open-ended legal cap/spend query. The LLM proposes structured JSON plus an
exact verbatim quote; deterministic checks reject and escalate anything whose
quote is not present verbatim in indexed Chroma chunks or whose numeric amount
cannot be confirmed from that exact quote.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.core.contract_parser import extract_currency_from_text

_EXTRACTOR_SYSTEM_PROMPT = """Extract explicit *monthly* recurring spending caps, retainer fees, installment payments, or stepped monthly fee schedules from the contract excerpts.
Return ONLY valid JSON matching ONE of these shapes:
1) {"found": false}  (if no explicit dollar/currency monthly rate or cap exists)
2) Single monthly obligation:
{
  "found": true,
  "obligation_type": "hard_cap" | "fixed_retainer" | "fixed_installment",
  "amount": <numeric monthly amount>,
  "currency": "<3-letter ISO code e.g. USD, INR, GBP, EUR>",
  "effective_date": "<YYYY-MM-DD or null>",
  "expiry_date": "<YYYY-MM-DD or null>",
  "exact_quote": "<verbatim contiguous substring from the excerpts containing the monthly rate>"
}
3) Multiple monthly rates or stepped tiers (different periods or dual monthly fees):
{
  "found": true,
  "obligation_type": "stepped_schedule",
  "currency": "<3-letter ISO code e.g. USD>",
  "effective_date": "<YYYY-MM-DD or null>",
  "expiry_date": "<YYYY-MM-DD or null>",
  "tiers": [
    {
      "amount": <numeric monthly amount>,
      "currency": "USD",
      "period_start": "<YYYY-MM-DD or null>",
      "period_end": "<YYYY-MM-DD or null>",
      "exact_quote": "<verbatim contiguous substring for this monthly tier/fee>"
    }
  ]
}
Strict Rules:
- Return {"found": false} if the contract ONLY states hourly rates (e.g. "$400/hr"), unit prices, annual lump sums/salaries without an explicit monthly dollar amount, percentage-only fees, or expense pass-throughs without a fixed monthly fee/cap.
- Never divide an annual amount by 12 or compute implied numbers that are not explicitly written.
- Every exact_quote MUST appear verbatim in the provided excerpts and explicitly contain the numeric amount and monthly cadence.
"""

_NON_MONTHLY_UNIT_RE = re.compile(
    r"\b(?:per\s+hour|/\s*hr|hourly\s+rate|per\s+annum|per\s+year|annually|annual\s+retainer|one[-\s]?time|lump\s+sum)\b",
    re.IGNORECASE,
)
_MONTHLY_CADENCE_RE = re.compile(
    r"\b(?:per\s+month|each\s+month|monthly|every\s+month|calendar\s+month|/\s*mo(?:nth)?)\b",
    re.IGNORECASE,
)
_COMP_KEYWORD_RE = re.compile(
    r"(?:\b(?:compensation|remuneration|retainer|consulting\s+fee|monthly|per\s+month|each\s+month|cap|ceiling|not\s+to\s+exceed|installment|payable|stipend|fee)\b|[$£€₹]\s*[0-9])",
    re.IGNORECASE,
)


class GroundedTierProposal(BaseModel):
    """One verified monthly rate or stepped-schedule tier inside a grounded proposal."""

    amount: float = Field(..., gt=0)
    currency: str = Field(default="USD", min_length=1, max_length=5)
    period_start: str | None = None
    period_end: str | None = None
    exact_quote: str = Field(..., min_length=6)


class GroundedClauseProposal(BaseModel):
    """Structured clause output required from fallback LLM extraction."""

    found: bool = True
    obligation_type: Literal[
        "hard_cap", "fixed_retainer", "fixed_installment", "stepped_schedule"
    ] = "fixed_retainer"
    amount: float | None = Field(default=None, gt=0)
    currency: str = Field(default="USD", min_length=1, max_length=5)
    effective_date: str | None = None
    expiry_date: str | None = None
    exact_quote: str = Field(default="")
    tiers: list[GroundedTierProposal] = Field(default_factory=list)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def select_compensation_excerpts(
    full_text: str,
    *,
    chunk_size: int = 1800,
    overlap: int = 250,
    max_chunks: int = 8,
) -> list[str]:
    """Select the highest-signal compensation/payment excerpts from long legal texts."""
    cleaned = full_text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    windows: list[tuple[int, int, str]] = []
    step = max(chunk_size - overlap, 200)
    pos = 0
    idx = 0
    while pos < len(cleaned):
        chunk = cleaned[pos:pos + chunk_size]
        kw_hits = len(_COMP_KEYWORD_RE.findall(chunk))
        month_hits = len(_MONTHLY_CADENCE_RE.findall(chunk))
        money_hits = len(re.findall(r"(?:USD|\$|INR|EUR|GBP)\s*[0-9][0-9,]+", chunk, re.I))
        score = month_hits * 5 + money_hits * 3 + kw_hits
        windows.append((score, idx, chunk))
        if pos + chunk_size >= len(cleaned):
            break
        pos += step
        idx += 1

    # Always keep lead header chunk (index 0) for effective dates + vendor context, plus top scoring windows
    top_scored = sorted(windows, key=lambda x: (-x[0], x[1]))[:max_chunks]
    chosen_indices = {w[1] for w in top_scored if w[0] > 0} | {0}
    ordered = [w[2] for w in windows if w[1] in chosen_indices]
    return ordered[:max_chunks]


def _extract_numbers_with_scale(text: str) -> list[float]:
    values: list[float] = []
    for match in re.finditer(
        r"([0-9][0-9,]*(?:\.[0-9]+)?)(?![0-9,]|\.\d)(?!\s*%)(?:\s*(thousand|million|k|m))?",
        text,
        re.IGNORECASE,
    ):
        try:
            num = float(match.group(1).replace(",", ""))
        except ValueError:
            continue
        scale = (match.group(2) or "").lower()
        if scale in {"k", "thousand"}:
            num *= 1_000
        elif scale in {"m", "million"}:
            num *= 1_000_000
        values.append(num)
    return values


def _verify_single_quote(
    *,
    amount: float,
    currency: str,
    exact_quote: str,
    normalized_corpus: list[str],
    joined_corpus: str,
) -> tuple[bool, str]:
    normalized_quote = _normalize_ws(exact_quote)
    if len(normalized_quote) < 6:
        return False, "Proposed quote is too short for reliable span verification."

    matched_chunk = (normalized_quote in joined_corpus) or any(
        normalized_quote in src for src in normalized_corpus
    )
    if not matched_chunk:
        return False, "Proposed exact_quote is not a verbatim substring of indexed contract evidence."

    quote_numbers = _extract_numbers_with_scale(exact_quote)
    if not any(abs(val - amount) <= max(1.0, amount * 0.001) for val in quote_numbers):
        return False, f"Numeric amount {amount} is not verified inside exact_quote."

    if _NON_MONTHLY_UNIT_RE.search(exact_quote) and not _MONTHLY_CADENCE_RE.search(exact_quote):
        return False, "Proposed quote expresses hourly/annual/one-time rate rather than a monthly obligation."

    curr_upper = currency.upper()
    resolved_curr = extract_currency_from_text(exact_quote)
    if resolved_curr and resolved_curr != curr_upper:
        return False, f"Currency mismatch: proposal={curr_upper}, exact_quote={resolved_curr}."
    return True, ""


def verify_grounded_proposal(
    proposal: GroundedClauseProposal, source_texts: list[str]
) -> tuple[bool, str]:
    """Deterministically verify quote substring containment, cadence, currency, and numeric match."""
    normalized_corpus = [_normalize_ws(src) for src in source_texts if src]
    joined_corpus = " ".join(normalized_corpus)

    if proposal.tiers:
        for tier in proposal.tiers:
            ok, err = _verify_single_quote(
                amount=tier.amount,
                currency=tier.currency or proposal.currency,
                exact_quote=tier.exact_quote,
                normalized_corpus=normalized_corpus,
                joined_corpus=joined_corpus,
            )
            if not ok:
                return False, err
        return True, ""

    if proposal.amount is None or not proposal.exact_quote.strip():
        return False, "Structured proposal omitted both tiers and scalar amount/exact_quote."

    return _verify_single_quote(
        amount=proposal.amount,
        currency=proposal.currency,
        exact_quote=proposal.exact_quote,
        normalized_corpus=normalized_corpus,
        joined_corpus=joined_corpus,
    )


def extract_span_grounded_clause(
    llm: Any,
    vendor_name: str,
    context_texts: list[str],
    raw_chunks: list[str],
) -> dict[str, Any]:
    """Attempt schema-constrained LLM extraction verified verbatim against retrieved chunks."""
    if llm is None:
        return {"status": "no_llm", "terms": [], "reason": "No LLM configured for fallback extraction."}

    from app.agents.llm_utils import response_text

    prompt = (
        f"VENDOR: {vendor_name}\n\nEXCERPTS:\n"
        + "\n---\n".join(context_texts)
    )
    try:
        response = llm.invoke([
            SystemMessage(content=_EXTRACTOR_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])
        raw_content = response_text(response).strip()
    except Exception as exc:
        return {"status": "llm_error", "terms": [], "reason": f"Extractor invocation failed: {exc}"}

    if "```" in raw_content:
        parts = raw_content.split("```")
        raw_content = parts[1] if len(parts) > 1 else raw_content
        if raw_content.lstrip().startswith("json"):
            raw_content = raw_content.lstrip()[4:]
    raw_content = raw_content.strip()

    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError:
        return {"status": "not_found", "terms": [], "reason": "LLM returned prose without structured clause JSON."}

    if not isinstance(payload, dict) or payload.get("found") is False:
        return {"status": "not_found", "terms": [], "reason": "No structured monthly obligation clause found."}

    try:
        proposal = GroundedClauseProposal(**payload)
    except Exception as exc:
        return {
            "status": "ungrounded",
            "terms": [],
            "reason": f"Structured extraction proposal failed schema validation: {exc}",
        }

    ok, err = verify_grounded_proposal(proposal, raw_chunks)
    if not ok:
        return {"status": "ungrounded", "terms": [], "reason": err}

    if proposal.tiers:
        terms = [
            {
                "vendor_name": vendor_name,
                "monthly_cap_inr": int(round(tier.amount)),
                "monthly_cap_amount": int(round(tier.amount)),
                "currency": (tier.currency or proposal.currency).upper(),
                "obligation_type": proposal.obligation_type,
                "period_start": tier.period_start or proposal.effective_date,
                "period_end": tier.period_end or proposal.expiry_date,
                "effective_date": proposal.effective_date,
                "expiry_date": proposal.expiry_date,
                "extraction_method": "span_grounded_llm",
                "grounded_quote": tier.exact_quote,
            }
            for tier in proposal.tiers
        ]
    else:
        assert proposal.amount is not None
        terms = [{
            "vendor_name": vendor_name,
            "monthly_cap_inr": int(round(proposal.amount)),
            "monthly_cap_amount": int(round(proposal.amount)),
            "currency": proposal.currency.upper(),
            "obligation_type": proposal.obligation_type,
            "period_start": proposal.effective_date,
            "period_end": proposal.expiry_date,
            "effective_date": proposal.effective_date,
            "expiry_date": proposal.expiry_date,
            "extraction_method": "span_grounded_llm",
            "grounded_quote": proposal.exact_quote,
        }]

    return {
        "status": "verified",
        "terms": terms,
        "reason": "",
    }
