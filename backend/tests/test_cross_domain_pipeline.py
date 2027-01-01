"""End-to-end graph and multi-currency regression tests (no live LLM calls)."""

from __future__ import annotations

import json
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

    def test_form5_historical_parenthetical_rejected_and_span_grounded_extractor(self):
        from app.core.contract_parser import iter_cap_matches, summarize_contract_preview

        text_hist = (
            "Entered into as of January 1, 2025.\n"
            "Consultant prior agreement terms (previously $10,000 per month) are replaced and superseded.\n"
            "All work shall be billed purely on time and materials with no monthly ceiling."
        )
        self.assertEqual(list(iter_cap_matches(text_hist)), [])
        preview = summarize_contract_preview(text_hist)
        self.assertEqual(preview["extracted_caps"], [])

        unusual_prose = (
            "Service remuneration shall not exceed a monthly disbursement allocation of Forty-Two Thousand USD ($42,000) "
            "during the active service term from 2025-01-01 to 2025-12-31."
        )

        class _UnusualStore:
            def get(self, include=None, where=None):
                return {
                    "metadatas": [{
                        "vendor_name": "Verbatim Corp",
                        "filename": "verbatim.txt",
                        "page_number": 1,
                        "effective_date": "2025-01-01",
                        "expiry_date": "2025-12-31",
                        "currency": "USD",
                    }],
                    "documents": [unusual_prose],
                }

            def similarity_search_with_relevance_scores(self, _q, **_kw):
                return [(Document(page_content=unusual_prose, metadata={
                    "vendor_name": "Verbatim Corp",
                    "filename": "verbatim.txt",
                    "page_number": 1,
                    "effective_date": "2025-01-01",
                    "expiry_date": "2025-12-31",
                    "currency": "USD",
                }), 0.85)]

        class _ValidGroundedLLM:
            def invoke(self, _msgs):
                return SimpleNamespace(content=json.dumps({
                    "found": True,
                    "obligation_type": "hard_cap",
                    "amount": 42000,
                    "currency": "USD",
                    "effective_date": "2025-01-01",
                    "expiry_date": "2025-12-31",
                    "exact_quote": "monthly disbursement allocation of Forty-Two Thousand USD ($42,000)",
                }))

        class _HallucinatingLLM:
            def invoke(self, _msgs):
                return SimpleNamespace(content=json.dumps({
                    "found": True,
                    "obligation_type": "hard_cap",
                    "amount": 99000,
                    "currency": "USD",
                    "exact_quote": "non-existent fabricated quote of $99,000 per month",
                }))

        node_ok = create_legal_node(_ValidGroundedLLM(), _UnusualStore(), 0.25)
        res_ok = node_ok({
            "messages": [{"role": "user", "content": "What is the monthly cap for Verbatim Corp?"}],
            "context_data": {},
            "iteration_count": 0,
        })
        self.assertEqual(res_ok["review_escalations"], [])
        self.assertEqual(res_ok["context_data"]["contract_cap_terms"][0]["monthly_cap_amount"], 42000)
        self.assertEqual(res_ok["context_data"]["contract_cap_terms"][0]["extraction_method"], "span_grounded_llm")

        node_bad = create_legal_node(_HallucinatingLLM(), _UnusualStore(), 0.25)
        res_bad = node_bad({
            "messages": [{"role": "user", "content": "What is the monthly cap for Verbatim Corp?"}],
            "context_data": {},
            "iteration_count": 0,
        })
        self.assertEqual(res_bad["review_escalations"][0]["reason_code"], "ungrounded_extraction")

    def test_obligation_algebra_overtime_aggregate_and_per_recipient(self):
        from app.core.obligation_engine import reconcile_contract_ledger

        # 1. Great Lakes pattern: $12,864 retainer + $268/hr overtime + expenses -> $0 breach despite >$12,864 invoice
        gl_contract = {
            "effective_date": "2023-01-01",
            "expiry_date": "2024-12-31",
            "monthly_cap": 12864,
            "obligation_type": "fixed_retainer",
            "contract_modifiers": {
                "overtime_hours_threshold": 48,
                "overtime_hourly_rate": 268.0,
                "reimbursable_expenses": True,
                "reimbursement_cap": 3000.0,
            },
        }
        gl_res = reconcile_contract_ledger(
            gl_contract,
            invoices=[
                {"invoice_id": 1, "invoice_date": "2023-05-15", "amount_due": 16744.0},
                {"invoice_id": 2, "invoice_date": "2023-06-15", "amount_due": 16864.0},
            ],
            line_items=[
                {"invoice_id": 1, "invoice_date": "2023-05-15", "category": "RETAINER", "quantity": 1, "unit_rate": 12864, "amount": 12864},
                {"invoice_id": 1, "invoice_date": "2023-05-15", "category": "OVERTIME_HOURS", "quantity": 10, "unit_rate": 268, "amount": 2680},
                {"invoice_id": 1, "invoice_date": "2023-05-15", "category": "EXPENSE_REIMBURSEMENT", "quantity": 1, "unit_rate": 1200, "amount": 1200},
                # Unauthorized $400/hr rate on month 2 -> flags true excess ($400 - $268)*10 = $1,320
                {"invoice_id": 2, "invoice_date": "2023-06-15", "category": "RETAINER", "quantity": 1, "unit_rate": 12864, "amount": 12864},
                {"invoice_id": 2, "invoice_date": "2023-06-15", "category": "OVERTIME_HOURS", "quantity": 10, "unit_rate": 400, "amount": 4000},
            ],
        )
        self.assertEqual(gl_res["naive_breach_months"], 2)
        self.assertEqual(gl_res["reconciled_breach_months"], 1)
        self.assertEqual(gl_res["false_positives_eliminated"], 1)
        self.assertFalse(gl_res["monthly_records"][0]["is_breach"])
        self.assertTrue(gl_res["monthly_records"][1]["is_breach"])
        self.assertEqual(gl_res["monthly_records"][1]["reconciled_excess"], 1320.0)

        # 2. Cumulative aggregate cap (CareDx pattern): individual months <= $10k + $10k milestone, YTD breaches $25k aggregate
        agg_contract = {
            "effective_date": "2023-01-01",
            "expiry_date": "2023-12-31",
            "monthly_cap": 10000,
            "obligation_type": "fixed_retainer",
            "contract_modifiers": {"aggregate_cap": 25000, "milestone_bonus": 10000},
        }
        agg_res = reconcile_contract_ledger(
            agg_contract,
            invoices=[
                {"invoice_id": 10, "invoice_date": "2023-01-15", "amount_due": 20000},
                {"invoice_id": 11, "invoice_date": "2023-02-15", "amount_due": 8000},
            ],
            line_items=[
                {"invoice_id": 10, "invoice_date": "2023-01-15", "category": "RETAINER", "quantity": 1, "unit_rate": 10000, "amount": 10000},
                {"invoice_id": 10, "invoice_date": "2023-01-15", "category": "MILESTONE", "quantity": 1, "unit_rate": 10000, "amount": 10000},
                {"invoice_id": 11, "invoice_date": "2023-02-15", "category": "RETAINER", "quantity": 1, "unit_rate": 8000, "amount": 8000},
            ],
        )
        self.assertTrue(agg_res["aggregate_breach"])
        self.assertFalse(agg_res["monthly_records"][0]["is_breach"])
        self.assertTrue(agg_res["monthly_records"][1]["is_breach"])
        self.assertEqual(agg_res["monthly_records"][1]["reconciled_excess"], 3000.0)

        # 3. Per-recipient multiplier (Applife 3-founder pattern): $2,777 * 3 = $8,331 allowed when split across 3 founders
        applife_contract = {
            "effective_date": "2023-08-01",
            "expiry_date": "2024-07-31",
            "monthly_cap": 2777,
            "obligation_type": "stepped_schedule",
            "contract_modifiers": {"per_recipient_multiplier": 3},
        }
        app_res = reconcile_contract_ledger(
            applife_contract,
            invoices=[{"invoice_id": 20, "invoice_date": "2023-09-15", "amount_due": 8331}],
            line_items=[
                {"invoice_id": 20, "invoice_date": "2023-09-15", "category": "RETAINER", "amount": 2777, "recipient_name": "Founder A"},
                {"invoice_id": 20, "invoice_date": "2023-09-15", "category": "RETAINER", "amount": 2777, "recipient_name": "Founder B"},
                {"invoice_id": 20, "invoice_date": "2023-09-15", "category": "RETAINER", "amount": 2777, "recipient_name": "Founder C"},
            ],
        )
        self.assertEqual(app_res["reconciled_breach_months"], 0)
        self.assertEqual(app_res["false_positives_eliminated"], 1)

        # 4. Overtime threshold enforcement: billing OVERTIME_HOURS when base hours < 48h threshold rejects overtime
        shortfall_res = reconcile_contract_ledger(
            gl_contract,
            invoices=[{"invoice_id": 30, "invoice_date": "2023-07-15", "amount_due": 10720.0}],
            line_items=[
                {"invoice_id": 30, "invoice_date": "2023-07-15", "category": "RETAINER", "quantity": 30, "unit_rate": 268, "amount": 8040},
                {"invoice_id": 30, "invoice_date": "2023-07-15", "category": "OVERTIME_HOURS", "quantity": 10, "unit_rate": 268, "amount": 2680},
            ],
        )
        self.assertTrue(shortfall_res["monthly_records"][0]["is_breach"])
        self.assertEqual(shortfall_res["monthly_records"][0]["reconciled_excess"], 2680.0)

    def test_grounded_extractor_handles_stepped_tiers_and_rejects_non_monthly_rates(self):
        from app.core.grounded_extractor import (
            extract_span_grounded_clause,
            select_compensation_excerpts,
        )

        stepped_text = (
            "Term: 2024-01-01 to 2024-12-31.\n"
            "Consultant receives $22,500 per month for Months 1-4 and $10,000 per month for Months 5-6.\n"
            "Rates above 40 hours per week require pre-approval."
        )
        excerpts = select_compensation_excerpts(stepped_text)
        self.assertGreaterEqual(len(excerpts), 1)

        class _SteppedGroundedLLM:
            def invoke(self, _msgs):
                return SimpleNamespace(content=json.dumps({
                    "found": True,
                    "obligation_type": "stepped_schedule",
                    "currency": "USD",
                    "effective_date": "2024-01-01",
                    "expiry_date": "2024-12-31",
                    "tiers": [
                        {"amount": 22500, "currency": "USD", "exact_quote": "$22,500 per month for Months 1-4"},
                        {"amount": 10000, "currency": "USD", "exact_quote": "$10,000 per month for Months 5-6"},
                    ],
                }))

        ok_res = extract_span_grounded_clause(_SteppedGroundedLLM(), "Tiered Co", excerpts, [stepped_text])
        self.assertEqual(ok_res["status"], "verified")
        self.assertEqual([t["monthly_cap_amount"] for t in ok_res["terms"]], [22500, 10000])

        hourly_text = "Consultant shall be compensated at $400 per hour, capped at 19 hours per week."

        class _HourlyFalsePositiveLLM:
            def invoke(self, _msgs):
                return SimpleNamespace(content=json.dumps({
                    "found": True,
                    "obligation_type": "hard_cap",
                    "amount": 400,
                    "currency": "USD",
                    "exact_quote": "$400 per hour",
                }))

        rej_res = extract_span_grounded_clause(_HourlyFalsePositiveLLM(), "Hourly Co", [hourly_text], [hourly_text])
        self.assertEqual(rej_res["status"], "ungrounded")

    def test_aggregate_cap_computes_incremental_monthly_overage(self):
        from app.core.obligation_engine import reconcile_contract_ledger

        contract = {
            "effective_date": "2024-01-01",
            "expiry_date": "2024-12-31",
            "monthly_cap": 30000,
            "obligation_type": "aggregate_cap",
            "contract_modifiers": {"aggregate_cap": 20000},
        }
        invoices = [
            {"invoice_id": 101, "invoice_date": "2024-01-15", "amount_due": 25000},
            {"invoice_id": 102, "invoice_date": "2024-02-15", "amount_due": 10000},
        ]
        standard_res = reconcile_contract_ledger(contract, invoices=invoices)
        self.assertEqual(standard_res["monthly_records"][0]["reconciled_excess"], 5000.0)
        self.assertEqual(standard_res["monthly_records"][1]["reconciled_excess"], 10000.0)
        self.assertEqual(
            sum(r["reconciled_excess"] for r in standard_res["monthly_records"]),
            15000.0,
        )

        line_items = [
            {"invoice_id": 101, "invoice_date": "2024-01-15", "category": "RETAINER", "quantity": 1, "unit_rate": 25000, "amount": 25000},
            {"invoice_id": 102, "invoice_date": "2024-02-15", "category": "RETAINER", "quantity": 1, "unit_rate": 10000, "amount": 10000},
        ]
        li_res = reconcile_contract_ledger(contract, invoices=invoices, line_items=line_items)
        self.assertEqual(li_res["monthly_records"][0]["reconciled_excess"], 5000.0)
        self.assertEqual(li_res["monthly_records"][1]["reconciled_excess"], 10000.0)
        self.assertEqual(
            sum(r["reconciled_excess"] for r in li_res["monthly_records"]),
            15000.0,
        )

    def test_contract_parser_expiry_priority_and_dynamic_quarter_schedule(self):
        from app.core.contract_parser import (
            extract_cap_period_bounds,
            extract_contract_dates,
            iter_cap_matches,
        )

        text = (
            "Effective as of January 1, 2025 through February 15, 2025 transition period, "
            "expiring on December 31, 2026.\n"
            "Monthly fee of USD 30,000 per month for the first 2 quarters, "
            "and monthly fee of USD 10,000 per month for the next 6 quarters."
        )
        eff, exp = extract_contract_dates(text)
        self.assertEqual(eff, "2025-01-01")
        self.assertEqual(exp, "2026-12-31")

        matches = list(iter_cap_matches(text))
        self.assertEqual(len(matches), 2)
        b1 = extract_cap_period_bounds(text, matches[0].start(), matches[0].end(), eff, exp)
        b2 = extract_cap_period_bounds(text, matches[1].start(), matches[1].end(), eff, exp)
        self.assertEqual(b1, ("2025-01-01", "2025-06-30"))
        self.assertEqual(b2, ("2025-07-01", "2026-12-31"))

    def test_per_calendar_month_nte_and_zero_allowance_breach_safety(self):
        import sqlite3
        import tempfile
        from pathlib import Path

        from app.agents.finance_agent import _run_line_item_reconciliation
        from app.core.contract_parser import extract_contract_modifiers
        from sqlalchemy import create_engine

        mods_monthly = extract_contract_modifiers("Fees not to exceed USD 10,000 per calendar month.")
        self.assertNotIn("aggregate_cap", mods_monthly)

        mods_agg = extract_contract_modifiers("Total amount of compensation not to exceed USD 60,000 over the term.")
        self.assertEqual(mods_agg.get("aggregate_cap"), 60000)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "zero_allow.db"
            conn = sqlite3.connect(db_file)
            conn.execute("CREATE TABLE vendors (vendor_id INTEGER, vendor_name TEXT)")
            conn.execute("CREATE TABLE invoices (invoice_id INTEGER, vendor_id INTEGER, invoice_date DATE, amount_due REAL, payment_status TEXT)")
            conn.execute(
                "CREATE TABLE invoice_line_items (line_id INTEGER, invoice_id INTEGER, vendor_id INTEGER, invoice_date DATE, "
                "category TEXT, quantity REAL, unit_rate REAL, amount REAL, recipient_name TEXT)"
            )
            conn.execute("INSERT INTO vendors VALUES (1, 'AggOnly Corp')")
            conn.execute("INSERT INTO invoices VALUES (1, 1, '2025-01-10', 6000.0, 'OVERDUE')")
            conn.execute("INSERT INTO invoice_line_items VALUES (1, 1, 1, '2025-01-10', 'RETAINER', 1, 6000.0, 6000.0, NULL)")
            conn.commit()
            conn.close()

            eng = create_engine(f"sqlite:///{db_file.as_posix()}")
            try:
                outcome = _run_line_item_reconciliation(
                    eng,
                    "sqlite",
                    {
                        "vendor_id": 1,
                        "vendor_name": "AggOnly Corp",
                        "effective_date": "2025-01-01",
                        "expiry_date": "2025-12-31",
                        "monthly_cap_inr": 0,
                        "currency": "USD",
                        "obligation_type": "aggregate_cap",
                        "contract_modifiers": {"aggregate_cap": 5000},
                        "tiers": [],
                    },
                )
            finally:
                eng.dispose()
            self.assertIsNotNone(outcome)
            assert outcome is not None
            _, cap_breach, _ = outcome
            self.assertEqual(cap_breach["breach_months"], ["2025-01"])
            self.assertEqual(cap_breach["max_breach_ratio"], 0.0)

    def test_grounded_extractor_blocks_percentage_backtracking_and_zero_cap_format_safe(self):
        from app.agents.finance_agent import _format_monthly_cap_analysis
        from app.core.grounded_extractor import GroundedClauseProposal, verify_grounded_proposal

        bad_pct_proposal = GroundedClauseProposal(
            found=True,
            obligation_type="hard_cap",
            amount=3.0,
            currency="USD",
            exact_quote="late payment fee of 35% per month",
        )
        ok_pct, err_pct = verify_grounded_proposal(
            bad_pct_proposal, ["Late payment fee of 35% per month applies."]
        )
        self.assertFalse(ok_pct)
        self.assertIn("not verified", err_pct)

        bad_trunc_proposal = GroundedClauseProposal(
            found=True,
            obligation_type="hard_cap",
            amount=1000.0,
            currency="USD",
            exact_quote="Maximum fee of USD 10,000 per month",
        )
        ok_trunc, _ = verify_grounded_proposal(
            bad_trunc_proposal, ["Maximum fee of USD 10,000 per month."]
        )
        self.assertFalse(ok_trunc)

        analysis, cap_res = _format_monthly_cap_analysis(
            [("ZeroTrial Corp", "2025-01", 500.0, 0, 500.0)],
            {
                "vendor_name": "ZeroTrial Corp",
                "monthly_cap_inr": 0,
                "effective_date": "2025-01-01",
                "expiry_date": "2025-12-31",
            },
        )
        self.assertIn("BREACH", analysis)
        self.assertEqual(cap_res["max_breach_ratio"], 0.0)
        self.assertEqual(cap_res["breach_months"], ["2025-01"])

    def test_partial_regex_stepped_schedule_triggers_grounded_fallback_and_merges(self):
        from types import SimpleNamespace

        from app.agents.legal_agent import create_legal_node
        from app.core.grounded_extractor import has_unparsed_monthly_clauses
        from langchain_core.documents import Document

        stepped_text = (
            "CONSULTING AGREEMENT\n"
            "Effective as of January 1, 2025 through December 31, 2028.\n"
            "3. Consulting Fee. Company shall pay Consultant a per month consulting fee "
            "during the Consulting Period in accordance with the following schedule:\n"
            "Consulting Fee Per Month\n"
            "Months 1-18\n$47,917\n"
            "Months 19-34\n$40,000\n"
            "Months 35-48\n$20,000\n"
            "9. Perquisites. Reimbursement for office space not to exceed $2,000 per month.\n"
        )
        # Regex finds only $2,000, so completeness detector flags the unparsed table
        self.assertTrue(has_unparsed_monthly_clauses(stepped_text, {2000}))

        class _SingleAndMergedStore:
            def get(self, include=None, where=None):
                return {
                    "documents": [stepped_text],
                    "metadatas": [{
                        "vendor_name": "Stepped Schedule Inc.",
                        "filename": "stepped.txt",
                        "page_number": 1,
                        "currency": "USD",
                        "effective_date": "2025-01-01",
                        "expiry_date": "2028-12-31",
                    }],
                }

            def similarity_search_with_relevance_scores(self, _q, k=6, filter=None):
                return [(
                    Document(
                        page_content=stepped_text,
                        metadata={
                            "vendor_name": "Stepped Schedule Inc.",
                            "filename": "stepped.txt",
                            "page_number": 1,
                            "currency": "USD",
                            "effective_date": "2025-01-01",
                            "expiry_date": "2028-12-31",
                        },
                    ),
                    0.92,
                )]

        class _GroundedTableLLM:
            def __init__(self, payload: dict):
                self.payload = payload
                self.calls = 0

            def invoke(self, _msgs):
                self.calls += 1
                return SimpleNamespace(content=json.dumps(self.payload))

        # 1) Without disjoint periods, completeness fallback recovers tiers and safely escalates ambiguity instead of trusting $2,000 alone
        ambig_llm = _GroundedTableLLM({
            "found": True,
            "obligation_type": "stepped_schedule",
            "currency": "USD",
            "effective_date": "2025-01-01",
            "expiry_date": "2028-12-31",
            "tiers": [
                {"amount": 47917, "currency": "USD", "exact_quote": "Months 1-18 $47,917"},
                {"amount": 40000, "currency": "USD", "exact_quote": "Months 19-34 $40,000"},
                {"amount": 20000, "currency": "USD", "exact_quote": "Months 35-48 $20,000"},
            ],
        })
        out_ambig = create_legal_node(ambig_llm, _SingleAndMergedStore(), 0.25)({
            "messages": [{"role": "user", "content": "What is the monthly cap for Stepped Schedule Inc.?"}],
            "context_data": {},
            "iteration_count": 0,
        })
        self.assertEqual(ambig_llm.calls, 1)
        self.assertEqual(out_ambig["review_escalations"][0]["reason_code"], "ambiguous_effective_dated_cap_terms")

        # 2) When only 1 tier matches regex on a stepped text and LLM grounds disjoint period_start/end, all tiers merge cleanly
        clean_text = (
            "CONSULTING AGREEMENT\n"
            "Effective as of January 1, 2025 through December 31, 2028.\n"
            "3. Consulting Fee per month following schedule:\n"
            "Months 1-18 $47,917\nMonths 19-34 $40,000\nMonths 35-48\n"
            "Monthly fee of USD 20,000 per month from November 1, 2027 through December 31, 2028.\n"
        )
        class _CleanStore:
            def get(self, include=None, where=None):
                return {
                    "documents": [clean_text],
                    "metadatas": [{
                        "vendor_name": "Stepped Schedule Inc.",
                        "filename": "stepped.txt",
                        "page_number": 1,
                        "currency": "USD",
                        "effective_date": "2025-01-01",
                        "expiry_date": "2028-12-31",
                    }],
                }

            def similarity_search_with_relevance_scores(self, _q, k=6, filter=None):
                return [(
                    Document(
                        page_content=clean_text,
                        metadata={
                            "vendor_name": "Stepped Schedule Inc.",
                            "filename": "stepped.txt",
                            "page_number": 1,
                            "currency": "USD",
                            "effective_date": "2025-01-01",
                            "expiry_date": "2028-12-31",
                        },
                    ),
                    0.92,
                )]

        disjoint_llm = _GroundedTableLLM({
            "found": True,
            "obligation_type": "stepped_schedule",
            "currency": "USD",
            "effective_date": "2025-01-01",
            "expiry_date": "2028-12-31",
            "tiers": [
                {"amount": 47917, "currency": "USD", "period_start": "2025-01-01", "period_end": "2026-06-30", "exact_quote": "Months 1-18 $47,917"},
                {"amount": 40000, "currency": "USD", "period_start": "2026-07-01", "period_end": "2027-10-31", "exact_quote": "Months 19-34 $40,000"},
            ],
        })
        out_clean = create_legal_node(disjoint_llm, _CleanStore(), 0.25)({
            "messages": [{"role": "user", "content": "What is the monthly cap for Stepped Schedule Inc.?"}],
            "context_data": {},
            "iteration_count": 0,
        })
        self.assertEqual(disjoint_llm.calls, 1)
        amts = sorted(t["monthly_cap_amount"] for t in out_clean["context_data"]["contract_cap_terms"])
        self.assertEqual(amts, [20000, 40000, 47917])
