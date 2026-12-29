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

from app.agents.llm_utils import response_text
from app.core.contract_parser import extract_currency_from_text

_EXTRACTOR_SYSTEM_PROMPT = """Extract any explicit monthly spending cap, retainer fee, installment rate, or stepped fee schedule from the contract excerpts.
Return ONLY valid JSON matching this schema (or {"found": false} if none exists):
{
  "found": true,
  "obligation_type": "hard_cap" | "fixed_retainer" | "fixed_installment" | "stepped_schedule",
  "amount": <numeric monthly amount>,
  "currency": "<3-letter ISO code e.g. USD, INR, GBP, EUR>",
  "effective_date": "<YYYY-MM-DD or null>",
  "expiry_date": "<YYYY-MM-DD or null>",
  "exact_quote": "<verbatim contiguous substring from the excerpts containing the rate>"
}
Rules:
- exact_quote MUST appear verbatim in the provided excerpts.
- Never guess or calculate an implied rate that is not explicitly written.
"""


class GroundedClauseProposal(BaseModel):
    """Structured clause output required from fallback LLM extraction."""

    found: bool = True
    obligation_type: Literal[
        "hard_cap", "fixed_retainer", "fixed_installment", "stepped_schedule"
    ] = "fixed_retainer"
    amount: float = Field(..., gt=0)
    currency: str = Field(default="USD", min_length=3, max_length=5)
    effective_date: str | None = None
    expiry_date: str | None = None
    exact_quote: str = Field(..., min_length=6)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _extract_numbers_with_scale(text: str) -> list[float]:
    values: list[float] = []
    for match in re.finditer(
        r"([0-9][0-9,]*(?:\.[0-9]+)?)(?!\s*%)(?:\s*(thousand|million|k|m))?",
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


def verify_grounded_proposal(
    proposal: GroundedClauseProposal, source_texts: list[str]
) -> tuple[bool, str]:
    """Deterministically verify quote substring containment, currency, and numeric match."""
    normalized_quote = _normalize_ws(proposal.exact_quote)
    if len(normalized_quote) < 6:
        return False, "Proposed quote is too short for reliable span verification."

    matched_chunk = any(
        normalized_quote in _normalize_ws(src)
        for src in source_texts
        if src
    )
    if not matched_chunk:
        return False, "Proposed exact_quote is not a verbatim substring of indexed contract evidence."

    quote_numbers = _extract_numbers_with_scale(proposal.exact_quote)
    if not any(abs(val - proposal.amount) <= max(1.0, proposal.amount * 0.001) for val in quote_numbers):
        return False, f"Numeric amount {proposal.amount} is not verified inside exact_quote."

    curr_upper = proposal.currency.upper()
    resolved_curr = extract_currency_from_text(proposal.exact_quote)
    if resolved_curr and resolved_curr != curr_upper:
        return False, f"Currency mismatch: proposal={curr_upper}, exact_quote={resolved_curr}."

    return True, ""


def extract_span_grounded_clause(
    llm: Any,
    vendor_name: str,
    context_texts: list[str],
    raw_chunks: list[str],
) -> dict[str, Any]:
    """Attempt schema-constrained LLM extraction verified verbatim against retrieved chunks."""
    if llm is None:
        return {"status": "no_llm", "terms": [], "reason": "No LLM configured for fallback extraction."}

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

    return {
        "status": "verified",
        "terms": [{
            "vendor_name": vendor_name,
            "monthly_cap_inr": int(round(proposal.amount)),
            "monthly_cap_amount": int(round(proposal.amount)),
            "currency": proposal.currency.upper(),
            "obligation_type": proposal.obligation_type,
            "effective_date": proposal.effective_date,
            "expiry_date": proposal.expiry_date,
            "extraction_method": "span_grounded_llm",
            "grounded_quote": proposal.exact_quote,
        }],
        "reason": "",
    }
