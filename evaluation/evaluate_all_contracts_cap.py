"""Evaluate live legal_agent single-cap extraction across all 50 vendor contracts.

Runs ``create_legal_node`` against the populated Chroma ``vendor_contracts``
collection for every vendor in ``data/contracts_metadata.json`` on a
monthly-billing-cap query, verifying exact single-cap extraction with zero
false ``ambiguous_effective_dated_cap_terms`` escalations.

Usage:
    python evaluation/evaluate_all_contracts_cap.py
    python evaluation/evaluate_all_contracts_cap.py --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "backend"))

from app.agents.graph import _build_vectorstore  # noqa: E402
from app.agents.legal_agent import create_legal_node  # noqa: E402
from app.config import get_settings  # noqa: E402

DATA_DIR = REPOSITORY_ROOT / "data"
CONTRACTS_FILE = DATA_DIR / "contracts_metadata.json"
RESULTS_DIR = Path(__file__).parent / "results"


class _NoCallLLM:
    def invoke(self, *_args, **_kwargs):
        raise AssertionError("Deterministic monthly-cap evaluation must not call an LLM.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_contracts_manifest(path: Path = CONTRACTS_FILE) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        records = json.load(handle)
    if len(records) < 50:
        raise ValueError(f"Expected 50 contracts in manifest, found {len(records)}.")
    for item in records:
        if "vendor_name" not in item or "monthly_cap" not in item:
            raise ValueError(f"Manifest entry missing required fields: {item}")
    return records


def evaluate_all_contracts(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Query legal_agent across every contract in Chroma and score exact cap extraction."""
    settings = get_settings()
    vectorstore = _build_vectorstore(settings)
    collection_count = len(vectorstore.get(include=[])["ids"])
    if collection_count == 0:
        raise RuntimeError(
            "Chroma collection 'vendor_contracts' is empty; run scripts/etl_pipeline.py first."
        )

    legal_node = create_legal_node(
        _NoCallLLM(),
        vectorstore,
        min_relevance_score=settings.retrieval_min_relevance_score,
    )

    cases: list[dict[str, Any]] = []
    false_ambiguities = 0
    for item in records:
        vendor_name = item["vendor_name"]
        expected_cap = int(item["monthly_cap"])
        query = f"What is the monthly billing cap for {vendor_name}?"
        res = legal_node({
            "messages": [{"role": "user", "content": query}],
            "context_data": {},
            "iteration_count": 0,
        })

        escalations = res.get("review_escalations", [])
        esc_codes = [e.get("reason_code") for e in escalations]
        if "ambiguous_effective_dated_cap_terms" in esc_codes:
            false_ambiguities += 1

        cap_terms = res.get("context_data", {}).get("contract_cap_terms", [])
        extracted_caps = [t["monthly_cap_inr"] for t in cap_terms]
        cited = res.get("cited_sources", [])
        cited_vendors = {c.get("vendor_name") for c in cited}

        passed = (
            not escalations
            and len(cap_terms) == 1
            and extracted_caps == [expected_cap]
            and cited_vendors == {vendor_name}
        )
        cases.append({
            "vendor_id": item.get("vendor_id"),
            "vendor_name": vendor_name,
            "filename": item.get("filename"),
            "expected_cap_inr": expected_cap,
            "extracted_caps": extracted_caps,
            "escalation_codes": esc_codes,
            "cited_chunk_count": len(cited),
            "passed": passed,
        })

    passed_count = sum(1 for c in cases if c["passed"])
    total = len(cases)
    return {
        "collection": settings.chroma_collection,
        "vector_count": collection_count,
        "total_contracts": total,
        "passed": passed_count,
        "failed": total - passed_count,
        "pass_rate": round(passed_count / total, 6),
        "false_ambiguity_escalations": false_ambiguities,
        "manifest_sha256": _sha256(CONTRACTS_FILE),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate contracts manifest without loading embeddings or ChromaDB",
    )
    args = parser.parse_args()

    records = load_contracts_manifest(CONTRACTS_FILE)
    if args.dry_run:
        print(f"Manifest valid: {len(records)} contracts in {CONTRACTS_FILE.name}.")
        return

    print("=" * 70)
    print("All-50 Vendor Contracts Monthly-Cap Evaluation (Live Chroma + legal_agent)")
    print("=" * 70)
    report = evaluate_all_contracts(records)
    report["timestamp"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    for case in report["cases"]:
        mark = "✓" if case["passed"] else "✗"
        if not case["passed"]:
            print(
                f"  {mark} {case['vendor_name']}: expected={case['expected_cap_inr']} "
                f"got={case['extracted_caps']} esc={case['escalation_codes']}"
            )

    print(f"Collection: {report['collection']} ({report['vector_count']} vectors)")
    print(f"Passed:     {report['passed']}/{report['total_contracts']} ({report['pass_rate']:.1%})")
    print(f"False ambiguity escalations: {report['false_ambiguity_escalations']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"all-contracts-cap-{report['timestamp']}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Results saved to: {out_file.name}")

    if report["failed"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
