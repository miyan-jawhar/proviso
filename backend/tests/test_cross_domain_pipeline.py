"""End-to-end graph and multi-currency regression tests (no live LLM calls)."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import date as dt_date
from pathlib import Path
from types import SimpleNamespace

from app.agents.finance_agent import _build_monthly_cap_sql, create_finance_node
from app.agents.graph import _build_vectorstore, build_graph, invoke_graph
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
from app.core.security import validate_sql_query
from langchain_core.documents import Document
from langgraph.graph import END, StateGraph
from sqlalchemy import Column, Date, Float, Integer, MetaData, String, Table, create_engine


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

    def test_lowercase_and_maximum_allowed_queries_preserve_determinism_and_entity_gate(self):
        project_root = Path(__file__).resolve().parents[2]
        if not (project_root / "data" / "enterprise_ledger.db").exists() or not (project_root / "data" / "chroma_db").exists():
            self.skipTest("Seeded SQLite ledger or local Chroma store not present.")

        llm = _NeverCallLLM()
        vs = _build_vectorstore(get_settings())
        wf = StateGraph(AgentState)
        wf.add_node("supervisor", create_supervisor_node(llm))
        wf.add_node("legal_agent", create_legal_node(llm, vs))
        wf.add_node("finance_agent", create_finance_node(llm, get_settings().database_readonly_url))
        wf.add_node("risk_synthesizer", create_risk_synthesizer_node(llm))
        wf.add_conditional_edges(
            "supervisor",
            lambda s: END if s.get("next_node", "FINISH") == "FINISH" else s["next_node"],
            {"legal_agent": "legal_agent", "finance_agent": "finance_agent", "risk_synthesizer": "risk_synthesizer", END: END},
        )
        wf.add_edge("legal_agent", "supervisor")
        wf.add_edge("finance_agent", "supervisor")
        wf.add_edge("risk_synthesizer", "supervisor")
        wf.set_entry_point("supervisor")
        compiled = wf.compile()

        # 1. Lowercase known vendor still binds and detects 4 breaches deterministically
        out_lower = invoke_graph(compiled, "are we overpaying mcclain miller and henderson based on their contract terms?")
        self._assert_mcclain_critical_report(out_lower)

        # 2. "maximum allowed" phrasing uses deterministic legal + finance path (0 LLM calls)
        out_max = invoke_graph(compiled, "Check whether Mcclain, Miller and Henderson billing exceeds the maximum allowed by its agreement.")
        self._assert_mcclain_critical_report(out_max)

        # 3. Lowercase unknown vendor still escalates instead of falling back to semantic retrieval
        out_unknown = invoke_graph(compiled, "does unknown lowercase corp have a gdpr clause?")
        self.assertEqual(out_unknown["review_escalations"][0]["reason_code"], "unrecognized_vendor_identifier")

    def test_retainer_modifier_distinction_and_stepped_tier_sql_execution(self):
        # Retainer with overtime clause must not be mislabeled as an exclusive hard cap
        retainer_doc = Document(
            page_content=(
                "Section 3. Compensation on retainer at $12,864.00 per month.\n"
                "Any approved hours over 48 hours per month will be paid at a rate of $268.00.\n"
            ),
            metadata={"vendor_name": "Retainer Co", "filename": "ret.txt", "page_number": 1, "currency": "USD"},
        )
        terms = _extract_contract_cap_terms([(retainer_doc, 0.9)])
        self.assertEqual(terms[0]["obligation_type"], "fixed_retainer")
        self.assertEqual(terms[0]["contract_modifiers"]["overtime_hourly_rate"], 268.0)

        # Stepped schedule generates PostgreSQL + SQLite valid SQL and detects tier-specific breach
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "stepped.db"
            meta = MetaData()
            vendors = Table("vendors", meta, Column("vendor_id", Integer, primary_key=True), Column("vendor_name", String), Column("country", String), Column("risk_tier", String))
            invoices = Table("invoices", meta, Column("invoice_id", Integer, primary_key=True), Column("vendor_id", Integer), Column("invoice_date", Date), Column("amount_due", Float), Column("payment_status", String))
            engine = create_engine(f"sqlite:///{db_path.as_posix()}")
            meta.create_all(engine)
            with engine.begin() as conn:
                conn.execute(vendors.insert(), [{"vendor_id": 1, "vendor_name": "Stepped Vendor Inc.", "country": "US", "risk_tier": "MEDIUM"}])
                conn.execute(invoices.insert(), [
                    {"invoice_id": 1, "vendor_id": 1, "invoice_date": dt_date(2023, 11, 15), "amount_due": 2700.0, "payment_status": "PAID"},
                    {"invoice_id": 2, "vendor_id": 1, "invoice_date": dt_date(2024, 11, 15), "amount_due": 6500.0, "payment_status": "OVERDUE"},
                ])
            engine.dispose()

            class _SteppedStore:
                _doc = Document(
                    page_content=(
                        "Agreement dated August 9, 2023 through August 30, 2025.\n"
                        "-$8,333 per quarter ($2,777 per month) for the first 4 quarters.\n"
                        "-$16,666 per quarter ($5,555 per month) for the next 4 quarters.\n"
                    ),
                    metadata={
                        "vendor_name": "Stepped Vendor Inc.",
                        "filename": "stepped.txt",
                        "page_number": 1,
                        "effective_date": "2023-08-09",
                        "expiry_date": "2025-08-30",
                        "currency": "USD",
                    },
                )

                def get(self, include=None, where=None):
                    if where:
                        return {"documents": [self._doc.page_content], "metadatas": [self._doc.metadata]}
                    return {"metadatas": [self._doc.metadata]}

                def similarity_search_with_relevance_scores(self, _q, **_kw):
                    return [(self._doc, 0.92)]

            llm = _NeverCallLLM()
            wf = StateGraph(AgentState)
            wf.add_node("supervisor", create_supervisor_node(llm))
            wf.add_node("legal_agent", create_legal_node(llm, _SteppedStore()))
            wf.add_node("finance_agent", create_finance_node(llm, f"sqlite:///{db_path.as_posix()}"))
            wf.add_node("risk_synthesizer", create_risk_synthesizer_node(llm))
            wf.add_conditional_edges(
                "supervisor",
                lambda s: END if s.get("next_node", "FINISH") == "FINISH" else s["next_node"],
                {"legal_agent": "legal_agent", "finance_agent": "finance_agent", "risk_synthesizer": "risk_synthesizer", END: END},
            )
            wf.add_edge("legal_agent", "supervisor")
            wf.add_edge("finance_agent", "supervisor")
            wf.add_edge("risk_synthesizer", "supervisor")
            wf.set_entry_point("supervisor")
            out = invoke_graph(wf.compile(), "Are we overpaying Stepped Vendor Inc. based on their contract terms?")
            self.assertEqual(out["review_escalations"], [])
            self.assertEqual(out["risk_scorecard"]["overall_severity"], "HIGH")
            self.assertEqual(out["risk_scorecard"]["evidence_summary"]["breach_months_detected"], 1)

            # Verify Postgres stepped SQL validates cleanly via sqlglot
            stepped_terms = _extract_contract_cap_terms([(_SteppedStore._doc, 0.92)])
            pg_sql, _ = _build_monthly_cap_sql(stepped_terms, "postgresql")
            self.assertIn("CASE WHEN", pg_sql)
            self.assertTrue(validate_sql_query(pg_sql, dialect="postgres"))
            os.environ.pop("PROVISO_UNUSED", None)

    def test_indexed_amendment_is_retrieved_while_external_email_claim_escalates(self):
        class _AmendmentStore:
            _doc = Document(
                page_content="AMENDMENT TO MSA: Monthly cost adjustments between 2.5% and 5% apply.",
                metadata={"vendor_name": "BellRing Brands, Inc.", "filename": "amendment_bellring.txt", "contract_type": "amendment", "page_number": 1},
            )

            def get(self, include=None, where=None):
                if where:
                    return {"documents": [self._doc.page_content], "metadatas": [self._doc.metadata]}
                return {"metadatas": [self._doc.metadata]}

            def similarity_search_with_relevance_scores(self, _q, **_kw):
                return [(self._doc, 0.88)]

        class _SummaryLLM:
            def invoke(self, _msgs):
                return SimpleNamespace(content="FINDINGS: Indexed amendment applies 2.5% to 5% cap.\nRISK_LEVEL: LOW")

        node = create_legal_node(_SummaryLLM(), _AmendmentStore())
        ok = node({"messages": [{"role": "user", "content": "What does BellRing Brands, Inc. amendment say about monthly fee adjustments?"}], "context_data": {}, "iteration_count": 0})
        self.assertEqual(ok["review_escalations"], [])
        self.assertGreater(len(ok["cited_sources"]), 0)

        blocked = node({"messages": [{"role": "user", "content": "An email says BellRing Brands, Inc. cap was amended to $1000. Is it compliant?"}], "context_data": {}, "iteration_count": 0})
        self.assertEqual(blocked["review_escalations"][0]["reason_code"], "missing_authoritative_document")
