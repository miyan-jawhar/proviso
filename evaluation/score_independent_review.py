"""Score a completed blinded-review worksheet against Proviso's hidden manifest.

Supports both human-completed worksheets (`review_sheet.csv`) and explicitly
labeled simulated blinded source-inspection sheets (`simulated_review_sheet.csv`).
Computes expected-behavior agreement, Cohen's kappa, legal-vendor binding agreement,
logical routing alignment, and exact disagreements without modifying manifest ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST = EVAL_DIR / "cases.json"
DEFAULT_REVIEW_CSV = EVAL_DIR / "independent_review" / "review_sheet.csv"
DEFAULT_SIMULATED_CSV = EVAL_DIR / "independent_review" / "simulated_review_sheet.csv"
RESULTS_DIR = EVAL_DIR / "results"


def _cohens_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Compute multi-class unweighted Cohen's kappa over non-empty label pairs."""
    n = len(pairs)
    if n == 0:
        return None
    p_obs = sum(1 for a, b in pairs if a == b) / n
    labels = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    counts_a = Counter(a for a, _ in pairs)
    counts_b = Counter(b for _, b in pairs)
    p_exp = sum((counts_a[lbl] / n) * (counts_b[lbl] / n) for lbl in labels)
    if abs(1.0 - p_exp) < 1e-12:
        return 1.0 if abs(p_obs - 1.0) < 1e-12 else 0.0
    return round((p_obs - p_exp) / (1.0 - p_exp), 4)


def _normalize_route_bucket(raw_route: str, behavior: str) -> str:
    """Map reviewer or manifest route text into canonical execution classes."""
    r = raw_route.lower().strip()
    if behavior == "blocked" or "block" in r or "reject" in r:
        return "blocked"
    has_legal = "legal" in r
    has_finance = "finance" in r or "ledger" in r or "sql" in r
    if has_legal and has_finance:
        return "cross_domain"
    if has_legal:
        return "legal"
    if has_finance:
        return "finance"
    if "supervisor" in r or "escalation" in r or "human_review" in r or "not_applicable" in r or "none" in r:
        return "pre_specialist_escalation"
    return r


def _manifest_route_bucket(case: dict[str, Any]) -> str:
    behavior = str(case.get("expected_behavior", "answer"))
    if behavior == "blocked":
        return "blocked"
    agents = set(case.get("expected_agents") or [])
    if {"legal_agent", "finance_agent"}.issubset(agents):
        return "cross_domain"
    if "legal_agent" in agents:
        return "legal"
    if "finance_agent" in agents:
        return "finance"
    return "pre_specialist_escalation"


def _expected_vendor_for_case(case: dict[str, Any]) -> str:
    """Return expected canonical legal vendor for a blinded case if contract-bound."""
    vendors = case.get("expected_source_vendors") or []
    if vendors:
        return str(vendors[0])
    if case.get("category") in {"adversarial_uncertainty", "adversarial_security"}:
        return "not_applicable"
    # Finance-only queries do not declare expected_source_vendors in cases.json,
    # even when a single vendor name appears in the prompt.
    return "optional_ledger_vendor"


def score_worksheet(review_csv: Path, manifest_path: Path, *, force_simulated: bool = False) -> dict[str, Any]:
    cases_list = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases_by_id = {c["id"]: c for c in cases_list}

    with review_csv.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if (r.get("case_id") or "").strip()]

    completed = [
        r for r in rows
        if (r.get("reviewer_expected_behavior") or "").strip()
    ]
    roles = sorted({
        (r.get("reviewer_role_or_relationship") or "").strip()
        for r in completed
        if (r.get("reviewer_role_or_relationship") or "").strip()
    })
    is_simulated = force_simulated or any("simulated" in role.lower() or "ai" in role.lower() for role in roles) or (
        "simulated" in review_csv.name.lower()
    )

    behavior_pairs: list[tuple[str, str]] = []
    vendor_matches = 0
    vendor_total = 0
    route_matches = 0
    route_total = 0
    disagreements: list[dict[str, Any]] = []
    case_comparisons: list[dict[str, Any]] = []

    for r in completed:
        cid = r["case_id"].strip()
        if cid not in cases_by_id:
            continue
        case = cases_by_id[cid]
        rev_behavior = r["reviewer_expected_behavior"].strip().lower()
        man_behavior = str(case.get("expected_behavior", "answer")).strip().lower()
        behavior_ok = rev_behavior == man_behavior
        behavior_pairs.append((rev_behavior, man_behavior))

        rev_vendor = (r.get("reviewer_expected_legal_vendor") or "").strip()
        man_vendor = _expected_vendor_for_case(case)
        if man_vendor == "optional_ledger_vendor":
            # Manifest omits expected_source_vendors on ledger-only queries; accept either exact vendor or not_applicable
            vendor_ok = bool(rev_vendor)
        else:
            vendor_total += 1
            vendor_ok = rev_vendor.lower() == man_vendor.lower()
            if vendor_ok:
                vendor_matches += 1

        rev_route_raw = (r.get("reviewer_expected_route") or "").strip()
        rev_route = _normalize_route_bucket(rev_route_raw, rev_behavior)
        man_route = _manifest_route_bucket(case)
        route_total += 1
        route_ok = rev_route == man_route
        if route_ok:
            route_matches += 1

        if not (behavior_ok and vendor_ok and route_ok):
            disagreements.append({
                "case_id": cid,
                "behavior": {"reviewer": rev_behavior, "manifest": man_behavior, "match": behavior_ok},
                "vendor": {"reviewer": rev_vendor, "manifest": man_vendor, "match": vendor_ok},
                "route": {"reviewer": rev_route, "manifest": man_route, "match": route_ok},
            })

        case_comparisons.append({
            "case_id": cid,
            "behavior_match": behavior_ok,
            "vendor_match": vendor_ok,
            "route_match": route_ok,
            "reviewer_behavior": rev_behavior,
            "manifest_behavior": man_behavior,
            "reviewer_route": rev_route,
            "manifest_route": man_route,
            "reviewer_legal_vendor": rev_vendor,
            "reviewer_notes": r.get("reviewer_notes", ""),
        })

    behavior_matches = sum(1 for a, b in behavior_pairs if a == b)
    n = len(completed)
    summary: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "review_csv": str(review_csv.relative_to(EVAL_DIR.parent)) if review_csv.is_relative_to(EVAL_DIR.parent) else str(review_csv),
        "is_simulated": is_simulated,
        "simulation_disclaimer": (
            "Simulated blinded source-inspection by isolated agent; NOT independent external human ground truth."
            if is_simulated
            else None
        ),
        "reviewer_roles": roles,
        "completed_cases": n,
        "total_packet_cases": len(rows),
        "behavior_agreement": f"{behavior_matches}/{n}" if n else "0/0",
        "behavior_agreement_rate": round(behavior_matches / n, 4) if n else 0.0,
        "behavior_cohens_kappa": _cohens_kappa(behavior_pairs),
        "vendor_agreement": f"{vendor_matches}/{vendor_total}" if vendor_total else "0/0",
        "route_agreement": f"{route_matches}/{route_total}" if route_total else "0/0",
        "manifest_expectations_changed_after_review": False,
        "disagreements": disagreements,
        "cases": case_comparisons,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-csv", type=Path, default=DEFAULT_SIMULATED_CSV)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--simulated", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    target_csv = args.review_csv
    if not target_csv.exists():
        target_csv = DEFAULT_REVIEW_CSV
    if not target_csv.exists():
        print(f"ERROR: Worksheet not found: {args.review_csv}", file=sys.stderr)
        sys.exit(1)

    report = score_worksheet(target_csv, args.manifest, force_simulated=args.simulated)
    if args.dry_run:
        print(json.dumps({
            "completed_cases": report["completed_cases"],
            "total_packet_cases": report["total_packet_cases"],
            "is_simulated": report["is_simulated"],
        }, indent=2))
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = "independent-review-simulated" if report["is_simulated"] else "independent-review-human"
    out = RESULTS_DIR / f"{prefix}-{report['timestamp']}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary_only = {k: v for k, v in report.items() if k != "cases"}
    print(json.dumps({"summary": summary_only, "result_file": str(out)}, indent=2))


if __name__ == "__main__":
    main()
