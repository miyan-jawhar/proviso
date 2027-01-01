"""Frozen single-pass blind evaluation over 16 untouched CUAD & SEC EX-10 contracts.

IMPORTANT: ``backend/app/core/contract_parser.py`` was locked *before* downloading
and annotating ``data/blind_contracts/``. Do NOT tune regexes on misses observed here;
this script exists to measure true out-of-sample generalization and surface real
unseen legal formatting failure modes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.contract_parser import (  # noqa: E402
    extract_cap_amount,
    extract_contract_dates,
    extract_gdpr_flag,
    extract_late_fee_pct,
    iter_cap_matches,
    summarize_contract_preview,
)
from app.core.entity_matching import match_vendor_from_inventory  # noqa: E402
from app.core.grounded_extractor import (  # noqa: E402
    extract_span_grounded_clause,
    has_unparsed_monthly_clauses,
    select_compensation_excerpts,
)

BLIND_DIR = PROJECT_ROOT / "data" / "blind_contracts"
BLIND_METADATA = PROJECT_ROOT / "data" / "blind_contracts_metadata.json"
PARSER_PATH = BACKEND_DIR / "app" / "core" / "contract_parser.py"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_blind_evaluation(
    *,
    use_llm: bool = False,
    delay_seconds: float = 1.0,
    provider_override: str | None = None,
) -> dict[str, Any]:
    records = json.loads(BLIND_METADATA.read_text(encoding="utf-8"))
    inventory = {r["vendor_name"] for r in records}
    llm = None
    model_name = "none (regex-only)"
    if use_llm:
        from app.agents.graph import _build_llm
        from app.config import get_settings

        settings = get_settings()
        if provider_override:
            settings = settings.model_copy(update={"llm_provider": provider_override})
        llm = _build_llm(settings)
        model_name = (
            settings.gemini_model
            if settings.llm_provider.lower() == "gemini"
            else (settings.ollama_model if settings.llm_provider.lower() == "ollama" else settings.openai_model)
        )

    rows: list[dict[str, Any]] = []
    tp = fp = fn = tn = 0
    entity_hits = gdpr_hits = late_hits = exact_set_hits = 0
    llm_invocations = 0
    llm_verified_hits = 0
    ungrounded_rejections = 0

    for idx, item in enumerate(records):
        txt_path = BLIND_DIR / item["filename"]
        text = txt_path.read_text(encoding="utf-8", errors="replace")
        preview = summarize_contract_preview(text)
        extracted_amounts = sorted({int(c["amount"]) for c in preview["extracted_caps"]})
        expected_amounts = sorted(int(v) for v in item["expected_monthly_amounts"])
        extraction_source = "regex" if extracted_amounts else "none"
        llm_status = None
        llm_reason = None

        # Invoke span-grounded LLM fallback when regex found nothing OR missed stepped tiers
        needs_fallback = not extracted_amounts or has_unparsed_monthly_clauses(
            text, set(extracted_amounts)
        )
        if use_llm and llm is not None and needs_fallback:
            excerpts = select_compensation_excerpts(text)
            if llm_invocations > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)
            llm_invocations += 1
            grounded = extract_span_grounded_clause(llm, item["vendor_name"], excerpts, [text])
            for wait_s in (12.0, 25.0):
                if grounded["status"] != "llm_error" or not any(
                    tok in (grounded.get("reason") or "").upper()
                    for tok in ("429", "503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED", "TIMED OUT")
                ):
                    break
                time.sleep(wait_s)
                grounded = extract_span_grounded_clause(llm, item["vendor_name"], excerpts, [text])
            if grounded["status"] == "not_found" and len(text) > 7500:
                wider_excerpts = select_compensation_excerpts(text, chunk_size=1600, max_chunks=6)
                if len(wider_excerpts) > len(excerpts):
                    time.sleep(delay_seconds)
                    grounded = extract_span_grounded_clause(llm, item["vendor_name"], wider_excerpts, [text])
            llm_status = grounded["status"]
            llm_reason = grounded.get("reason") or None
            if grounded["status"] == "verified":
                grounded_amounts = sorted({int(t["monthly_cap_amount"]) for t in grounded["terms"]})
                extracted_amounts = sorted(set(extracted_amounts) | set(grounded_amounts))
                extraction_source = (
                    "hybrid_regex_and_grounded_llm" if extraction_source == "regex" else "span_grounded_llm"
                )
                llm_verified_hits += 1
            elif grounded["status"] == "ungrounded":
                ungrounded_rejections += 1
            print(
                f"  [{item['id']}] {item['vendor_name']} -> llm_status={llm_status} "
                f"extracted={extracted_amounts} (expected={expected_amounts})",
                flush=True,
            )
        elif use_llm:
            print(
                f"  [{item['id']}] {item['vendor_name']} -> regex extracted={extracted_amounts} "
                f"(expected={expected_amounts})",
                flush=True,
            )

        expected_pos = bool(item["has_monthly_obligation"])
        detected_pos = bool(extracted_amounts)

        if expected_pos and detected_pos:
            tp += 1
        elif not expected_pos and detected_pos:
            fp += 1
        elif expected_pos and not detected_pos:
            fn += 1
        else:
            tn += 1

        exact_set_match = extracted_amounts == expected_amounts
        if exact_set_match:
            exact_set_hits += 1

        matched_vendor = match_vendor_from_inventory(
            inventory,
            f"What is the monthly fee or cap terms for {item['vendor_name']}?",
        )
        entity_ok = matched_vendor == item["vendor_name"]
        if entity_ok:
            entity_hits += 1

        gdpr_ok = bool(extract_gdpr_flag(text)) == bool(item["has_gdpr_equivalent"])
        if gdpr_ok:
            gdpr_hits += 1

        detected_late = extract_late_fee_pct(text)
        expected_late = item.get("late_payment_rate")
        late_ok = (
            (detected_late is None and expected_late is None)
            or (
                detected_late is not None
                and expected_late is not None
                and abs(float(detected_late) - float(expected_late)) <= 0.01
            )
        )
        if late_ok:
            late_hits += 1

        eff_dt, _exp_dt = extract_contract_dates(text)
        rows.append({
            "id": item["id"],
            "source_dataset": item["source_dataset"],
            "vendor_name": item["vendor_name"],
            "expected_amounts": expected_amounts,
            "extracted_amounts": extracted_amounts,
            "exact_amount_set_match": exact_set_match,
            "extraction_source": extraction_source,
            "llm_status": llm_status,
            "llm_reason": llm_reason,
            "entity_bind_ok": entity_ok,
            "gdpr_ok": gdpr_ok,
            "late_fee_ok": late_ok,
            "detected_late_fee": detected_late,
            "detected_effective_date": eff_dt,
            "miss_reason": (
                None if exact_set_match
                else f"expected={expected_amounts}, extracted={extracted_amounts}"
            ),
        })

    precision = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0

    # Unused imports check guard cleanly
    _ = (Document, extract_cap_amount, iter_cap_matches)

    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "protocol": (
            "Hybrid evaluation (locked frozen regex + live verbatim span-grounded LLM fallback)"
            if use_llm
            else "Frozen single-pass out-of-sample evaluation (zero regex tuning after download)"
        ),
        "mode": "hybrid_live_llm" if use_llm else "regex_only",
        "llm_model": model_name,
        "llm_invocations": llm_invocations,
        "llm_verified_hits": llm_verified_hits,
        "ungrounded_rejections": ungrounded_rejections,
        "parser_sha256": _sha256(PARSER_PATH),
        "blind_metadata_sha256": _sha256(BLIND_METADATA),
        "total_contracts": len(records),
        "obligation_presence_metrics": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "exact_amount_set_matches": f"{exact_set_hits}/{len(records)}",
        "entity_binding_accuracy": f"{entity_hits}/{len(records)}",
        "gdpr_accuracy": f"{gdpr_hits}/{len(records)}",
        "late_fee_accuracy": f"{late_hits}/{len(records)}",
        "unseen_failure_modes": [
            {
                "id": r["id"],
                "vendor_name": r["vendor_name"],
                "source_dataset": r["source_dataset"],
                "detail": r["miss_reason"],
            }
            for r in rows
            if not r["exact_amount_set_match"]
        ],
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--with-llm", action="store_true", help="Invoke configured LLM for verbatim span-grounded fallback on regex misses")
    parser.add_argument("--delay-seconds", type=float, default=1.0, help="Pause between live LLM fallback calls to respect free-tier rate limits")
    parser.add_argument("--provider", choices=["gemini", "ollama", "openai"], default=None, help="Optional LLM provider override")
    args = parser.parse_args()

    records = json.loads(BLIND_METADATA.read_text(encoding="utf-8"))
    if args.dry_run:
        print(json.dumps({"blind_contract_count": len(records), "with_llm": args.with_llm, "provider": args.provider}, indent=2))
        return

    report = run_blind_evaluation(use_llm=args.with_llm, delay_seconds=args.delay_seconds, provider_override=args.provider)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = "blind-contracts-hybrid" if args.with_llm else "blind-contracts"
    out = RESULTS_DIR / f"{prefix}-{report['timestamp']}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "results"}
    print(json.dumps({"summary": summary, "result_file": str(out)}, indent=2))


if __name__ == "__main__":
    main()
