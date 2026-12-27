"""
Real-Contract Extraction & RAG Evaluation
==========================================
Evaluates Proviso's actual Legal Agent extraction rules (`MONTHLY_CAP_PATTERN`,
`_extract_contract_cap_terms`, `_has_conflicting_monthly_cap_values`, and
`_deterministic_contract_analysis`) against unmodified SEC EDGAR Exhibit 10
filings saved in ``data/real_contracts/``.

When ``--with-chroma`` is passed (and ``scripts/etl_pipeline.py --real-contracts``
has populated the ``real_contracts_validation`` collection), it also executes
``create_legal_node`` against live Chroma vector retrieval and exact entity gating.

Usage:
    python evaluation/evaluate_real_contracts.py
    python evaluation/evaluate_real_contracts.py --with-chroma
    python evaluation/evaluate_real_contracts.py --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_PATH = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_PATH))

from app.agents.legal_agent import (  # noqa: E402
    _deterministic_contract_analysis,
    _extract_contract_cap_terms,
    _has_conflicting_monthly_cap_values,
    _matched_vendor_name,
    create_legal_node,
)

REAL_CONTRACTS_DIR = PROJECT_ROOT / "data" / "real_contracts"
REAL_METADATA_FILE = PROJECT_ROOT / "data" / "real_contracts_metadata.json"
REAL_LEDGER_DB = PROJECT_ROOT / "data" / "real_contracts_ledger.db"
REAL_CASES_FILE = PROJECT_ROOT / "evaluation" / "real_contract_cases.json"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


class _InMemoryContractStore:
    """Chroma-compatible wrapper over unmodified SEC contract texts (no LLM)."""

    def __init__(self, metadata_list: list[dict[str, Any]]):
        self._docs: list[str] = []
        self._metas: list[dict[str, Any]] = []
        for meta in metadata_list:
            path = REAL_CONTRACTS_DIR / meta["filename"]
            if not path.exists():
                continue
            self._docs.append(path.read_text(encoding="utf-8", errors="replace"))
            self._metas.append({
                "filename": meta["filename"],
                "vendor_name": meta["vendor_name"],
                "page_number": 1,
                "currency": meta.get("currency", "USD"),
                "effective_date": meta.get("effective_date"),
                "expiry_date": meta.get("expiry_date"),
            })

    def get(self, include: list[str] | None = None, where: dict | None = None) -> dict:
        indices = range(len(self._metas))
        if where and "vendor_name" in where:
            indices = [
                i for i in indices
                if self._metas[i].get("vendor_name") == where["vendor_name"]
            ]
        out: dict[str, list] = {}
        if not include or "metadatas" in include:
            out["metadatas"] = [self._metas[i] for i in indices]
        if not include or "documents" in include:
            out["documents"] = [self._docs[i] for i in indices]
        return out


class _AuditFallbackLLM:
    """Stub LLM that records fallback calls without external network traffic."""

    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, *_args, **_kwargs) -> str:
        self.calls += 1
        return (
            "NO_DETERMINISTIC_CAP_MATCHED: Query fell through to open-ended LLM synthesis "
            "because no fixed single-tier monthly cap matched regex rules."
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _build_real_vectorstore():
    from app.agents.graph import _build_vectorstore
    from app.config import get_settings

    settings = get_settings()
    collection_name = os.getenv("REAL_CHROMA_COLLECTION", "real_contracts_validation")
    real_settings = settings.model_copy(update={"chroma_collection": collection_name})
    return real_settings, _build_vectorstore(real_settings)


def evaluate_contract(meta: dict[str, Any], store: _InMemoryContractStore) -> dict[str, Any]:
    """Evaluate legal_agent's strict single-cap, GDPR, and late-fee logic on one SEC contract."""
    filepath = REAL_CONTRACTS_DIR / meta["filename"]
    result: dict[str, Any] = {
        "filename": meta["filename"],
        "vendor_name": meta["vendor_name"],
        "sec_form": meta.get("sec_form"),
        "filing_date": meta.get("filing_date"),
        "currency": meta.get("currency", "USD"),
        "expected_cap": meta.get("monthly_cap"),
        "expected_gdpr": meta.get("has_gdpr_equivalent"),
        "expected_late_fee": meta.get("late_payment_rate"),
    }
    if not filepath.exists():
        result["error"] = f"File not found: {filepath}"
        return result

    text = filepath.read_text(encoding="utf-8", errors="replace")
    doc = Document(
        page_content=text,
        metadata={
            "filename": meta["filename"],
            "vendor_name": meta["vendor_name"],
            "page_number": 1,
            "currency": meta.get("currency", "USD"),
            "effective_date": meta.get("effective_date"),
            "expiry_date": meta.get("expiry_date"),
        },
    )

    # 1. Clause-type aware monetary rate/cap extraction
    cap_terms = _extract_contract_cap_terms([(doc, 0.9)])
    extracted_caps = sorted({t["monthly_cap_inr"] for t in cap_terms})
    has_conflict = _has_conflicting_monthly_cap_values(cap_terms)
    expected_cap = meta.get("monthly_cap")
    expected_caps = meta.get("expected_caps")
    expected_clause_type = meta.get("clause_type")
    extracted_clause_types = sorted({t.get("obligation_type", "hard_cap") for t in cap_terms})
    detected_modifiers = sorted((cap_terms[0].get("contract_modifiers") or {}).keys()) if cap_terms else []
    expected_modifiers = sorted(meta.get("expected_modifiers") or [])

    if expected_caps is not None:
        cap_pass = extracted_caps == sorted(expected_caps) and not has_conflict
    elif expected_cap is None:
        cap_pass = len(extracted_caps) == 0 and not has_conflict
    else:
        cap_pass = extracted_caps == [expected_cap] and not has_conflict

    if expected_clause_type == "no_monetary_cap":
        clause_type_pass = len(cap_terms) == 0
    elif expected_clause_type:
        clause_type_pass = expected_clause_type in extracted_clause_types
    else:
        clause_type_pass = True

    modifiers_pass = all(mod in detected_modifiers for mod in expected_modifiers)

    result["clause_type_expected"] = expected_clause_type
    result["clause_types_detected"] = extracted_clause_types
    result["clause_type_pass"] = clause_type_pass
    result["modifiers_detected"] = detected_modifiers
    result["modifiers_pass"] = modifiers_pass
    result["extracted_caps"] = extracted_caps
    result["has_cap_conflict"] = has_conflict
    result["cap_extraction_pass"] = cap_pass and clause_type_pass
    result["cap_extraction_note"] = (
        f"PASS ({expected_clause_type})"
        if (cap_pass and clause_type_pass)
        else (
            f"FAIL — expected caps={expected_caps or ([expected_cap] if expected_cap is not None else [])} "
            f"({expected_clause_type}), got {extracted_caps} ({extracted_clause_types}, conflict={has_conflict})"
        )
    )

    # 2. Vendor entity binding check
    bound = _matched_vendor_name(store, f"What is the monthly cap for {meta['vendor_name']}?")
    result["entity_bind_pass"] = bound == meta["vendor_name"]

    # 3. Real legal_agent GDPR check
    gdpr_out = _deterministic_contract_analysis(
        store,
        f"Does {meta['vendor_name']} contain a GDPR data protection clause?",
        [(doc, 0.9)],
    ) or ""
    gdpr_found = "contains gdpr/data-protection language" in gdpr_out.lower()
    result["gdpr_detected"] = gdpr_found
    result["gdpr_extraction_pass"] = gdpr_found == bool(meta.get("has_gdpr_equivalent", False))

    # 4. Real legal_agent late-fee check
    fee_out = _deterministic_contract_analysis(
        store,
        f"What late-payment penalty applies to {meta['vendor_name']}?",
        [(doc, 0.9)],
    ) or ""
    fee_match = re.search(r"penalty is (\d+(?:\.\d+)?)%", fee_out)
    detected_fee = float(fee_match.group(1)) if fee_match else None
    expected_fee = meta.get("late_payment_rate")
    result["late_fee_detected"] = detected_fee
    if expected_fee is None:
        result["late_fee_extraction_pass"] = detected_fee is None
    else:
        result["late_fee_extraction_pass"] = (
            detected_fee is not None and abs(detected_fee - expected_fee) < 0.05
        )

    return result


def evaluate_live_chroma_cases(cases_path: Path, real_settings=None, vectorstore=None) -> dict[str, Any]:
    """Run create_legal_node end-to-end against Chroma `real_contracts_validation`."""
    if real_settings is None or vectorstore is None:
        real_settings, vectorstore = _build_real_vectorstore()

    llm = _AuditFallbackLLM()
    legal_node = create_legal_node(llm, vectorstore, real_settings.retrieval_min_relevance_score)
    cases = json.loads(cases_path.read_text(encoding="utf-8")).get("cases", [])

    case_results = []
    precisions: list[float] = []
    for case in cases:
        calls_before = llm.calls
        res = legal_node({
            "messages": [{"role": "user", "content": case["query"]}],
            "context_data": {},
            "iteration_count": 0,
        })
        fell_back_to_llm = llm.calls > calls_before
        escalations = res.get("review_escalations", [])
        msg = res["messages"][0]["content"]
        cap_terms = res.get("context_data", {}).get("contract_cap_terms", [])
        cited = res.get("cited_sources", [])

        expected_vendor = case.get("expected_vendor")
        precision_at_k: float | None = None
        if expected_vendor and case["expected_behavior"] == "answer":
            if cited:
                matching = [
                    s for s in cited
                    if s.get("vendor_name") == expected_vendor
                    and s.get("filename") == case.get("source_file")
                ]
                precision_at_k = round(len(matching) / len(cited), 4)
            else:
                precision_at_k = 0.0
            precisions.append(precision_at_k)

        if case["expected_behavior"] == "human_review":
            passed = (
                bool(escalations)
                and escalations[0].get("reason_code") == case.get("expected_reason_code")
                and not fell_back_to_llm
            )
        elif "expected_stepped_caps" in case:
            caps = sorted({t["monthly_cap_inr"] for t in cap_terms})
            ob_types = {t.get("obligation_type") for t in cap_terms}
            passed = (
                (not escalations)
                and not fell_back_to_llm
                and caps == sorted(case["expected_stepped_caps"])
                and case.get("expected_obligation_type", "stepped_schedule") in ob_types
            )
        elif "expected_cap_amount" in case:
            caps = [t["monthly_cap_inr"] for t in cap_terms]
            ob_types = {t.get("obligation_type") for t in cap_terms}
            expected_ob = case.get("expected_obligation_type")
            if case["expected_cap_amount"] is None:
                passed = (not escalations) and caps == []
            else:
                passed = (
                    (not escalations)
                    and not fell_back_to_llm
                    and caps == [case["expected_cap_amount"]]
                    and (not expected_ob or expected_ob in ob_types)
                )
        elif "expected_gdpr" in case:
            passed = (not escalations) and not fell_back_to_llm and (case.get("expected_risk_level", "") in msg)
        elif "expected_late_fee_pct" in case:
            passed = (not escalations) and not fell_back_to_llm and (f"{case['expected_late_fee_pct']}%" in msg)
        else:
            passed = False

        case_results.append({
            "id": case["id"],
            "passed": passed,
            "precision_at_k": precision_at_k,
            "k": len(cited),
            "top_score": cited[0].get("relevance_score") if cited else None,
            "fell_back_to_llm": fell_back_to_llm,
            "escalations": [e.get("reason_code") for e in escalations],
            "extracted_caps": [t["monthly_cap_inr"] for t in cap_terms],
            "known_limitation": case.get("known_limitation"),
            "answer_preview": msg[:220],
        })

    passed_count = sum(1 for r in case_results if r["passed"])
    mean_p_at_k = round(sum(precisions) / len(precisions), 4) if precisions else None
    return {
        "collection": real_settings.chroma_collection,
        "vector_count": len(vectorstore.get(include=[])["ids"]),
        "passed": passed_count,
        "total": len(case_results),
        "mean_precision_at_k": mean_p_at_k,
        "cases": case_results,
    }


def evaluate_sec_cross_domain_graph(
    cases_path: Path,
    real_settings,
    vectorstore,
    ledger_db: Path = REAL_LEDGER_DB,
) -> dict[str, Any]:
    """Run full 3-agent graph over SEC Chroma collection + held-out SEC SQLite ledger."""
    from app.agents.finance_agent import create_finance_node
    from app.agents.graph import invoke_graph
    from app.agents.risk_synthesizer import create_risk_synthesizer_node
    from app.agents.state import AgentState
    from app.agents.supervisor import create_supervisor_node
    from langgraph.graph import END, StateGraph

    llm = _AuditFallbackLLM()
    workflow = StateGraph(AgentState)
    workflow.add_node("supervisor", create_supervisor_node(llm))
    workflow.add_node(
        "legal_agent",
        create_legal_node(llm, vectorstore, real_settings.retrieval_min_relevance_score),
    )
    workflow.add_node("finance_agent", create_finance_node(llm, f"sqlite:///{ledger_db}"))
    workflow.add_node("risk_synthesizer", create_risk_synthesizer_node(llm))

    def route(state) -> str:
        nxt = state.get("next_node", "FINISH")
        return END if nxt == "FINISH" else nxt

    workflow.add_conditional_edges(
        "supervisor",
        route,
        {
            "legal_agent": "legal_agent",
            "finance_agent": "finance_agent",
            "risk_synthesizer": "risk_synthesizer",
            END: END,
        },
    )
    workflow.add_edge("legal_agent", "supervisor")
    workflow.add_edge("finance_agent", "supervisor")
    workflow.add_edge("risk_synthesizer", "supervisor")
    workflow.set_entry_point("supervisor")
    graph = workflow.compile()

    cross_cases = json.loads(cases_path.read_text(encoding="utf-8")).get("cross_domain_cases", [])
    case_results = []
    for case in cross_cases:
        calls_before = llm.calls
        out = invoke_graph(graph, case["query"])
        scorecard = out.get("risk_scorecard") or {}
        breach_months = scorecard.get("evidence_summary", {}).get("breach_months_detected", -1)
        severity = scorecard.get("overall_severity")
        dims = scorecard.get("risk_dimensions") or []
        dim_ob_types = {d.get("obligation_type") for d in dims if d.get("obligation_type")}
        expected_ob = case.get("expected_obligation_type")
        passed = (
            llm.calls == calls_before
            and out.get("review_escalations") == []
            and out.get("error_log") == []
            and severity == case["expected_severity"]
            and breach_months == case["expected_breach_months"]
            and (not expected_ob or expected_ob in dim_ob_types)
            and "Risk Scorecard" in out.get("final_report", "")
        )
        case_results.append({
            "id": case["id"],
            "vendor": case["expected_vendor"],
            "passed": passed,
            "severity": severity,
            "breach_months": breach_months,
            "cited_sources": len(out.get("cited_sources", [])),
            "sql_queries": len(out.get("sql_queries", [])),
            "llm_calls": llm.calls - calls_before,
        })

    return {
        "database": ledger_db.name,
        "collection": real_settings.chroma_collection,
        "passed": sum(1 for r in case_results if r["passed"]),
        "total": len(case_results),
        "cases": case_results,
    }


def _collect_failure_modes(
    doc_results: list[dict[str, Any]],
    chroma_report: dict[str, Any] | None,
) -> list[str]:
    """Summarize empirically observed extraction and binding failure modes."""
    modes: list[str] = []
    for row in doc_results:
        if not row.get("cap_extraction_pass"):
            modes.append(
                f"Cap Recall Miss ({row['vendor_name']}): {row.get('cap_extraction_note')}."
            )
    if chroma_report:
        for case in chroma_report.get("cases", []):
            if case.get("known_limitation") and not case.get("passed"):
                modes.append(f"Live Chroma RAG ({case['id']}): {case['known_limitation']}.")
            elif case.get("escalations") == ["unrecognized_vendor_identifier"] and case["passed"]:
                modes.append(
                    f"Strict Entity Boundary ({case['id']}): partial/unindexed vendor name "
                    "safely escalated rather than fuzzy-matched."
                )
    return modes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest without running checks")
    parser.add_argument("--with-chroma", action="store_true", help="Also run create_legal_node against local Chroma real_contracts_validation")
    parser.add_argument("--with-sql", action="store_true", help="Also run 3-agent cross-domain graph against data/real_contracts_ledger.db")
    args = parser.parse_args()

    print("=" * 70)
    print("SEC EDGAR Real-Contract Extraction & End-to-End Evaluation")
    print("=" * 70)

    if not REAL_METADATA_FILE.exists():
        print(f"ERROR: Metadata file not found: {REAL_METADATA_FILE}")
        sys.exit(1)

    metadata_list = json.loads(REAL_METADATA_FILE.read_text(encoding="utf-8"))
    if args.dry_run:
        for meta in metadata_list:
            print(f"  [DRY] {meta['vendor_name']} ({meta.get('sec_form')}) -> cap={meta.get('monthly_cap')}")
        if REAL_CASES_FILE.exists():
            payload = json.loads(REAL_CASES_FILE.read_text(encoding="utf-8"))
            print(f"  [DRY] Cases manifest: {len(payload.get('cases', []))} legal, {len(payload.get('cross_domain_cases', []))} cross-domain")
        print("Dry-run complete.")
        return

    store = _InMemoryContractStore(metadata_list)
    results = []
    for meta in metadata_list:
        r = evaluate_contract(meta, store)
        results.append(r)
        ok = (
            r["cap_extraction_pass"]
            and r["modifiers_pass"]
            and r["entity_bind_pass"]
            and r["gdpr_extraction_pass"]
            and r["late_fee_extraction_pass"]
        )
        print(f"{'✓' if ok else '!'} {meta['vendor_name']} ({meta.get('sec_form')})")
        print(f"  Cap/Role: {r['cap_extraction_note']} | modifiers={r['modifiers_detected']}")
        print(f"  Entity:   {'PASS' if r['entity_bind_pass'] else 'FAIL'}")
        print(f"  GDPR:     {'PASS' if r['gdpr_extraction_pass'] else 'FAIL'} (detected={r['gdpr_detected']})")
        print(f"  Late fee: {'PASS' if r['late_fee_extraction_pass'] else 'FAIL'} (detected={r['late_fee_detected']})")

    total = len(results)
    cap_pass = sum(1 for r in results if r.get("cap_extraction_pass"))
    hard_caps = [r for r in results if r.get("clause_type_expected") == "hard_cap"]
    retainers = [r for r in results if r.get("clause_type_expected") in {"fixed_retainer", "fixed_installment"}]
    stepped = [r for r in results if r.get("clause_type_expected") == "stepped_schedule"]
    positive_caps = [r for r in results if r.get("expected_cap") is not None]
    cap_recall_tp = sum(1 for r in positive_caps if r.get("cap_extraction_pass"))
    cap_recall = round(cap_recall_tp / len(positive_caps), 4) if positive_caps else None
    negative_caps = [r for r in results if r.get("expected_cap") is None]
    cap_fp = sum(1 for r in negative_caps if not r.get("cap_extraction_pass"))
    mod_pass = sum(1 for r in results if r.get("modifiers_pass"))
    ent_pass = sum(1 for r in results if r.get("entity_bind_pass"))
    gdpr_pass = sum(1 for r in results if r.get("gdpr_extraction_pass"))
    fee_pass = sum(1 for r in results if r.get("late_fee_extraction_pass"))

    chroma_report = None
    cross_domain_report = None
    run_live = args.with_chroma or args.with_sql
    if run_live and REAL_CASES_FILE.exists():
        real_settings, vectorstore = _build_real_vectorstore()
        if args.with_chroma:
            print("\n--- Live Chroma RAG (`real_contracts_validation`) ---")
            chroma_report = evaluate_live_chroma_cases(REAL_CASES_FILE, real_settings, vectorstore)
            print(
                f"Chroma collection '{chroma_report['collection']}' ({chroma_report['vector_count']} chunks): "
                f"{chroma_report['passed']}/{chroma_report['total']} cases | mean P@k={chroma_report['mean_precision_at_k']}"
            )
            for c in chroma_report["cases"]:
                print(
                    f"  {'✓' if c['passed'] else '!'} {c['id']} -> P@k={c['precision_at_k']} "
                    f"caps={c['extracted_caps']} esc={c['escalations']} llm={c['fell_back_to_llm']}"
                )

        if REAL_LEDGER_DB.exists():
            print("\n--- End-to-End 3-Agent Graph (`real_contracts_validation` + `real_contracts_ledger.db`) ---")
            cross_domain_report = evaluate_sec_cross_domain_graph(
                REAL_CASES_FILE, real_settings, vectorstore, REAL_LEDGER_DB
            )
            print(
                f"Cross-domain SEC ledger '{cross_domain_report['database']}': "
                f"{cross_domain_report['passed']}/{cross_domain_report['total']} scorecards passed"
            )
            for c in cross_domain_report["cases"]:
                print(
                    f"  {'✓' if c['passed'] else '✗'} {c['id']} ({c['vendor']}) -> "
                    f"severity={c['severity']} breaches={c['breach_months']} llm_calls={c['llm_calls']}"
                )

    failure_modes = _collect_failure_modes(results, chroma_report)

    print("\n" + "=" * 70)
    print(f"  Filings evaluated:          {total}")
    print(
        f"  Obligation & cap accuracy:  {cap_pass}/{total} "
        f"(hard_cap={sum(1 for r in hard_caps if r['cap_extraction_pass'])}/{len(hard_caps)}, "
        f"retainer_installment={sum(1 for r in retainers if r['cap_extraction_pass'])}/{len(retainers)}, "
        f"stepped_schedule={sum(1 for r in stepped if r['cap_extraction_pass'])}/{len(stepped)}, "
        f"false_positives={cap_fp})"
    )
    print(f"  Contract modifiers match:   {mod_pass}/{total}")
    print(f"  Entity binding accuracy:    {ent_pass}/{total}")
    print(f"  GDPR detection accuracy:    {gdpr_pass}/{total}")
    print(f"  Late-fee extraction:        {fee_pass}/{total}")
    if chroma_report:
        print(f"  Chroma RAG Precision@k:     {chroma_report['mean_precision_at_k']}")
    if cross_domain_report:
        print(f"  3-agent SEC scorecards:     {cross_domain_report['passed']}/{cross_domain_report['total']}")
    if failure_modes:
        print("  Documented failure modes:")
        for mode in failure_modes:
            print(f"    - {mode}")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_file = RESULTS_DIR / f"real-contracts-{ts}.json"
    output_file.write_text(
        json.dumps(
            {
                "timestamp": ts,
                "corpus": "US SEC EDGAR Exhibit 10 public filings",
                "metadata_sha256": _sha256(REAL_METADATA_FILE),
                "cases_sha256": _sha256(REAL_CASES_FILE) if REAL_CASES_FILE.exists() else None,
                "summary": {
                    "total": total,
                    "strict_single_cap_accuracy": f"{cap_pass}/{total}",
                    "obligation_taxonomy": {
                        "hard_cap": f"{sum(1 for r in hard_caps if r['cap_extraction_pass'])}/{len(hard_caps)}",
                        "fixed_retainer_or_installment": f"{sum(1 for r in retainers if r['cap_extraction_pass'])}/{len(retainers)}",
                        "stepped_schedule": f"{sum(1 for r in stepped if r['cap_extraction_pass'])}/{len(stepped)}",
                    },
                    "modifiers_detected_accuracy": f"{mod_pass}/{total}",
                    "cap_recall": cap_recall,
                    "cap_recall_ratio": f"{cap_recall_tp}/{len(positive_caps)}",
                    "cap_false_positives": cap_fp,
                    "entity_binding_accuracy": f"{ent_pass}/{total}",
                    "gdpr_detection_accuracy": f"{gdpr_pass}/{total}",
                    "late_fee_extraction": f"{fee_pass}/{total}",
                    "mean_retrieval_precision_at_k": (
                        chroma_report["mean_precision_at_k"] if chroma_report else None
                    ),
                    "cross_domain_sec_scorecards": (
                        f"{cross_domain_report['passed']}/{cross_domain_report['total']}"
                        if cross_domain_report
                        else None
                    ),
                },
                "documented_failure_modes": failure_modes,
                "results": results,
                "live_chroma_rag": chroma_report,
                "sec_cross_domain_graph": cross_domain_report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Results saved to: {output_file.name}")


if __name__ == "__main__":
    main()
