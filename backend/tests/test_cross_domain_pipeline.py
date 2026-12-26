"""End-to-end graph and multi-currency regression tests (no live LLM calls)."""

from __future__ import annotations

import unittest
from pathlib import Path

from app.agents.finance_agent import create_finance_node
from app.agents.graph import build_graph, invoke_graph
from app.agents.legal_agent import (
    MONTHLY_CAP_PATTERN,
    _extract_cap_amount,
    _extract_contract_cap_terms,
    _has_conflicting_monthly_cap_values,
    create_legal_node,
)
from app.agents.risk_synthesizer import create_risk_synthesizer_node
from app.agents.state import AgentState
from app.agents.supervisor import create_supervisor_node
from app.config import get_settings
from langchain_core.documents import Document
from langgraph.graph import END, StateGraph


class _NeverCallLLM:
    def invoke(self, *_args, **_kwargs):
        raise AssertionError("Deterministic cross-domain pipeline should not call the LLM.")


class _McclainVectorStore:
    """Simulates a real Chroma Page 2 chunk pairing Clause 4.1 (cap) and Clause 4.3 (late fee)."""

    _doc = Document(
        page_content=(
            "4.1 The Client shall compensate the Vendor at rates in the applicable SOW, "
            "subject to a maximum monthly billing cap of INR 456,170.\n"
            "4.3 A late payment fee of 2% per month shall be applied to all outstanding invoices."
        ),
        metadata={
            "vendor_id": "3",
            "vendor_name": "Mcclain, Miller and Henderson",
            "filename": "contract_001_Mcclain_Miller_and_Henderson.pdf",
            "page_number": 2,
            "effective_date": "2024-01-01",
            "expiry_date": "2026-12-31",
        },
    )

    def get(self, include=None, where=None):
        if where:
            return {"documents": [self._doc.page_content], "metadatas": [self._doc.metadata]}
        return {"metadatas": [self._doc.metadata]}

    def similarity_search_with_relevance_scores(self, _query, **_kwargs):
        return [(self._doc, 0.92)]


class _HighPenaltyStore:
    """Simulates a contract with both a monthly cap breach and a 37% penalty clause."""

    _doc = Document(
        page_content=(
            "4.1 Maximum monthly billing cap of INR 456,170.\n"
            "4.3 A late payment fee of 37% per month applies to overdue balances."
        ),
        metadata={
            "vendor_id": "3",
            "vendor_name": "Mcclain, Miller and Henderson",
            "filename": "contract_003_Mcclain_Miller_and_Henderson.pdf",
            "page_number": 2,
            "effective_date": "2024-01-01",
            "expiry_date": "2026-12-31",
        },
    )

    def get(self, include=None, where=None):
        if where:
            return {"documents": [self._doc.page_content], "metadatas": [self._doc.metadata]}
        return {"metadatas": [self._doc.metadata]}

    def similarity_search_with_relevance_scores(self, _query, **_kwargs):
        return [(self._doc, 0.92)]


class CrossDomainPipelineTests(unittest.TestCase):
    def test_cap_pattern_ignores_adjacent_late_fee_percentage(self):
        doc = _McclainVectorStore._doc
        terms = _extract_contract_cap_terms([(doc, 0.92)])
        self.assertEqual(len(terms), 1)
        self.assertEqual(terms[0]["monthly_cap_inr"], 456170)
        self.assertEqual(terms[0]["currency"], "INR")
        self.assertFalse(_has_conflicting_monthly_cap_values(terms))

    def test_multi_currency_and_multiplier_patterns(self):
        samples = [
            ("The maximum monthly billing cap of USD 45,000 applies.", 45000, "USD"),
            ("Not to exceed $450k per month for cloud support.", 450000, "USD"),
            ("The maximum monthly fee of £85,000 applies.", 85000, "GBP"),
            ("The not-to-exceed amount of EUR 62,000 per month covers services.", 62000, "EUR"),
            ("Late fee of 1.5% per month; termination fee not to exceed $12,000.", None, None),
        ]
        for text, expected_amt, expected_curr in samples:
            doc = Document(page_content=text, metadata={"vendor_name": "Test Co", "filename": "t.txt", "page_number": 1})
            terms = _extract_contract_cap_terms([(doc, 0.9)])
            if expected_amt is None:
                self.assertEqual(terms, [], msg=f"Unexpected cap matched in: {text}")
            else:
                self.assertEqual(len(terms), 1, msg=f"Expected 1 cap in: {text}")
                self.assertEqual(terms[0]["monthly_cap_amount"], expected_amt)
                self.assertEqual(terms[0]["currency"], expected_curr)

    def test_end_to_end_graph_wires_breach_into_critical_risk_scorecard(self):
        db_path = Path(__file__).resolve().parents[2] / "data" / "enterprise_ledger.db"
        if not db_path.exists():
            self.skipTest("Seeded SQLite ledger not present.")

        llm = _NeverCallLLM()
        workflow = StateGraph(AgentState)
        workflow.add_node("supervisor", create_supervisor_node(llm))
        workflow.add_node("legal_agent", create_legal_node(llm, _McclainVectorStore()))
        workflow.add_node("finance_agent", create_finance_node(llm, get_settings().database_readonly_url))
        workflow.add_node("risk_synthesizer", create_risk_synthesizer_node(llm))

        def route(state: AgentState) -> str:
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

        out = invoke_graph(
            graph,
            "Are we overpaying Mcclain, Miller and Henderson based on their contract terms?",
        )
        self._assert_mcclain_critical_report(out)

    def test_unmocked_build_graph_mcclain_produces_critical_scorecard(self):
        project_root = Path(__file__).resolve().parents[2]
        db_path = project_root / "data" / "enterprise_ledger.db"
        chroma_path = project_root / "data" / "chroma_db"
        if not db_path.exists() or not chroma_path.exists():
            self.skipTest("Seeded SQLite ledger or local Chroma store not present.")

        settings = get_settings()
        if settings.llm_provider.lower() == "gemini" and not settings.gemini_api_key:
            settings = settings.model_copy(update={"gemini_api_key": "deterministic-test-placeholder"})

        graph = build_graph(settings)
        out = invoke_graph(
            graph,
            "Are we overpaying Mcclain, Miller and Henderson based on their contract terms?",
        )

        self.assertEqual(out["error_log"], [])
        self.assertGreater(len(out["cited_sources"]), 0)
        self.assertGreater(len(out["sql_queries"]), 0)
        self._assert_mcclain_critical_report(out)

    def _assert_mcclain_critical_report(self, out: dict) -> None:
        self.assertEqual(out["review_escalations"], [])
        self.assertIsNotNone(out["risk_scorecard"])
        self.assertEqual(out["risk_scorecard"]["overall_severity"], "CRITICAL")
        self.assertEqual(out["risk_scorecard"]["evidence_summary"]["breach_months_detected"], 4)
        self.assertIn("Risk Scorecard", out["final_report"])
        self.assertIn("CRITICAL", out["final_report"])
        self.assertIn("BREACH: 4 calendar month(s)", out["final_report"])
        self.assertIn("URGENT: Engage vendor for overpayment recovery", out["final_report"])

    def test_compound_cap_and_penalty_query_surfaces_high_penalty_dimension(self):
        db_path = Path(__file__).resolve().parents[2] / "data" / "enterprise_ledger.db"
        if not db_path.exists():
            self.skipTest("Seeded SQLite ledger not present.")

        llm = _NeverCallLLM()
        workflow = StateGraph(AgentState)
        workflow.add_node("supervisor", create_supervisor_node(llm))
        workflow.add_node("legal_agent", create_legal_node(llm, _HighPenaltyStore()))
        workflow.add_node("finance_agent", create_finance_node(llm, get_settings().database_readonly_url))
        workflow.add_node("risk_synthesizer", create_risk_synthesizer_node(llm))

        def route(state: AgentState) -> str:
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

        out = invoke_graph(
            graph,
            "Check Mcclain, Miller and Henderson for late-payment penalty risk and cap breaches.",
        )

        dims = {d["dimension"]: d["severity"] for d in out["risk_scorecard"]["risk_dimensions"]}
        self.assertEqual(dims.get("Cap Compliance"), "CRITICAL")
        self.assertEqual(dims.get("Late-Payment Penalty"), "HIGH")
        self.assertIn("Late-Payment Penalty (HIGH)", out["final_report"])

    def test_vendor_id_lookup_and_unknown_id_handling(self):
        node = create_legal_node(_NeverCallLLM(), _McclainVectorStore())
        ok_res = node({
            "messages": [{"role": "user", "content": "What late-payment penalty applies to vendor with ID 3?"}],
            "context_data": {},
            "iteration_count": 0,
        })
        self.assertEqual(ok_res["review_escalations"], [])
        self.assertIn("Mcclain, Miller and Henderson", ok_res["messages"][0]["content"])

        unknown_res = node({
            "messages": [{"role": "user", "content": "What late-payment penalty applies to vendor with ID 999?"}],
            "context_data": {},
            "iteration_count": 0,
        })
        self.assertEqual(unknown_res["review_escalations"][0]["reason_code"], "unrecognized_vendor_identifier")

    def test_finance_standard_metric_normalizes_ampersand_vendor_name(self):
        db_path = Path(__file__).resolve().parents[2] / "data" / "enterprise_ledger.db"
        if not db_path.exists():
            self.skipTest("Seeded SQLite ledger not present.")

        node = create_finance_node(_NeverCallLLM(), get_settings().database_readonly_url)
        res = node({
            "messages": [{"role": "user", "content": "What is the total overdue amount for Mcclain, Miller & Henderson?"}],
            "context_data": {},
            "iteration_count": 0,
        })
        self.assertEqual(res["review_escalations"], [])
        self.assertIn("'Mcclain, Miller and Henderson'", res["sql_queries"][0])
