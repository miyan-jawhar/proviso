"""Unit and integration tests for multi-clause obligations, currency gating, and OCR PDF ingestion."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from fpdf import FPDF
from langchain_core.documents import Document
from langgraph.graph import END, StateGraph
from sqlalchemy import create_engine, text

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used-in-unit-tests")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-unit-tests-only")
os.environ.setdefault("USE_LOCAL_CHROMA", "true")

from app.agents.finance_agent import create_finance_node  # noqa: E402
from app.agents.graph import invoke_graph  # noqa: E402
from app.agents.legal_agent import _deterministic_gdpr_section, create_legal_node  # noqa: E402
from app.agents.risk_synthesizer import create_risk_synthesizer_node  # noqa: E402
from app.agents.state import AgentState  # noqa: E402
from app.agents.supervisor import create_supervisor_node  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.core.clause_obligations import (  # noqa: E402
    extract_all_clause_obligations,
    extract_cpi_escalation_terms,
    extract_dpa_obligations,
    extract_renewal_notice_terms,
    extract_sla_and_discount_terms,
)
from app.core.invoice_parser import parse_invoice_pdf_bytes  # noqa: E402
from app.core.obligation_engine import reconcile_contract_ledger  # noqa: E402
from app.main import app  # noqa: E402


class MultiClauseExtractionTests(unittest.TestCase):
    def test_extracts_real_sec_bellring_cpi_escalation_cap(self):
        bellring_path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "real_contracts"
            / "sec_ex10_bellring_amendment.txt"
        )
        text_content = bellring_path.read_text(encoding="utf-8", errors="replace")
        cpi = extract_cpi_escalation_terms(text_content)
        self.assertTrue(cpi["has_escalation_clause"])
        self.assertEqual(cpi["escalation_floor_pct"], 2.5)
        self.assertEqual(cpi["escalation_cap_pct"], 5.0)

    def test_extracts_renewal_notice_window_and_cutoff_date(self):
        txt = (
            "This Agreement shall automatically renew for successive 12-month periods unless "
            "either party provides written notice of non-renewal at least 60 days prior to expiration."
        )
        renewal = extract_renewal_notice_terms(txt, expiry_date="2025-12-31")
        self.assertTrue(renewal["auto_renew"])
        self.assertEqual(renewal["renewal_notice_days"], 60)
        self.assertEqual(renewal["cancellation_cutoff_date"], "2025-11-01")

    def test_extracts_sla_and_structured_dpa_pillars_on_inclin_sec_contract(self):
        inclin_path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "real_contracts"
            / "sec_ex10_inclin_oramed_msa.txt"
        )
        text_content = inclin_path.read_text(encoding="utf-8", errors="replace")
        dpa = extract_dpa_obligations(text_content)
        self.assertTrue(dpa["data_protection_present"])
        self.assertTrue(dpa["security_measures"])
        self.assertTrue(dpa["breach_notification_clause"])
        self.assertTrue(dpa["subprocessor_controls"])
        self.assertTrue(dpa["data_return_or_deletion"])
        self.assertEqual(dpa["compliance_grade"], "LOW")

        gdpr_report = _deterministic_gdpr_section("InClin, Inc.", text_content.lower())
        self.assertIn("Article 28 DPA pillars verified", gdpr_report)
        self.assertIn("RISK_LEVEL: LOW", gdpr_report)

    def test_bare_keyword_dpa_flags_medium_with_missing_subclauses(self):
        dpa = extract_dpa_obligations("Vendor acknowledges applicable data protection law.")
        self.assertTrue(dpa["data_protection_present"])
        self.assertEqual(dpa["covered_pillars"], 0)
        self.assertEqual(dpa["compliance_grade"], "MEDIUM")
        self.assertIn("breach_notification_window", dpa["missing_subclauses"])

    def test_sla_and_discount_terms(self):
        txt = (
            "Provider guarantees 99.9% uptime availability and issues a 5% service credit upon breach; "
            "orders above tier qualify for a 10% volume discount."
        )
        sla = extract_sla_and_discount_terms(txt)
        self.assertTrue(sla["has_sla_clause"])
        self.assertEqual(sla["sla_uptime_pct"], 99.9)
        self.assertEqual(sla["sla_credit_pct"], 5.0)
        self.assertEqual(sla["volume_discount_pct"], 10.0)


class ObligationAlgebraExtendedTests(unittest.TestCase):
    def test_cpi_escalation_creep_caught_on_no_monetary_cap_contract(self):
        contract = {
            "effective_date": "2024-01-01",
            "expiry_date": "2025-12-31",
            "monthly_cap": 0.0,
            "currency": "USD",
            "obligation_type": "no_monetary_cap",
            "contract_modifiers": {"escalation_cap_pct": 5.0},
        }
        invoices = [
            {"invoice_id": 1, "invoice_date": "2024-06-01", "amount_due": 10000.0, "currency": "USD"},
            {"invoice_id": 2, "invoice_date": "2025-06-01", "amount_due": 10400.0, "currency": "USD"},
            {"invoice_id": 3, "invoice_date": "2025-07-01", "amount_due": 11200.0, "currency": "USD"},
        ]
        line_items = [
            {"invoice_id": 1, "invoice_date": "2024-06-01", "category": "RETAINER", "quantity": 1, "unit_rate": 10000.0, "amount": 10000.0},
            {"invoice_id": 2, "invoice_date": "2025-06-01", "category": "RETAINER", "quantity": 1, "unit_rate": 10400.0, "amount": 10400.0},
            {"invoice_id": 3, "invoice_date": "2025-07-01", "category": "RETAINER", "quantity": 1, "unit_rate": 11200.0, "amount": 11200.0},
        ]
        recon = reconcile_contract_ledger(contract, invoices, line_items)
        self.assertFalse(recon["currency_mismatch"])
        self.assertEqual(recon["cpi_breach_months"], 1)
        self.assertEqual(recon["reconciled_breach_months"], 1)
        by_month = {r["month"]: r for r in recon["monthly_records"]}
        self.assertFalse(by_month["2025-06"]["is_breach"])
        self.assertTrue(by_month["2025-07"]["is_breach"])
        self.assertEqual(by_month["2025-07"]["reconciled_excess"], 700.0)
        self.assertIn("cpi_escalation_cap_exceeded", by_month["2025-07"]["breach_reasons"])

    def test_credit_memo_and_renewal_cutoff_alert(self):
        contract = {
            "effective_date": "2025-01-01",
            "expiry_date": "2025-12-31",
            "monthly_cap": 10000.0,
            "currency": "USD",
            "obligation_type": "hard_cap",
            "contract_modifiers": {"auto_renew": True, "cancellation_cutoff_date": "2025-11-01"},
        }
        invoices = [
            {"invoice_id": 1, "invoice_date": "2025-12-10", "amount_due": 9500.0, "currency": "USD"},
        ]
        line_items = [
            {"invoice_id": 1, "invoice_date": "2025-12-10", "category": "RETAINER", "quantity": 1, "unit_rate": 11000.0, "amount": 11000.0},
            {"invoice_id": 1, "invoice_date": "2025-12-10", "category": "SLA_CREDIT", "quantity": 1, "unit_rate": 1500.0, "amount": -1500.0},
        ]
        recon = reconcile_contract_ledger(contract, invoices, line_items)
        self.assertEqual(recon["reconciled_breach_months"], 0)
        self.assertEqual(recon["renewal_cutoff_alerts"], ["2025-12"])

    def test_currency_mismatch_halts_comparison(self):
        contract = {
            "effective_date": "2025-01-01",
            "expiry_date": "2025-12-31",
            "monthly_cap": 10000.0,
            "currency": "USD",
        }
        invoices = [{"invoice_id": 1, "invoice_date": "2025-02-01", "amount_due": 50000.0, "currency": "INR"}]
        recon = reconcile_contract_ledger(contract, invoices)
        self.assertTrue(recon["currency_mismatch"])
        self.assertEqual(recon["mismatched_currencies"], ["INR"])


class PdfTableOcrAndCurrencyApiTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_ocr_curr.db"
        self.prev_env = {
            "DATABASE_URL": os.environ.get("DATABASE_URL"),
            "DATABASE_URL_SYNC": os.environ.get("DATABASE_URL_SYNC"),
            "DATABASE_READONLY_URL": os.environ.get("DATABASE_READONLY_URL"),
        }
        os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{self.db_path.as_posix()}"
        os.environ["DATABASE_URL_SYNC"] = f"sqlite:///{self.db_path.as_posix()}"
        os.environ["DATABASE_READONLY_URL"] = f"sqlite:///{self.db_path.as_posix()}"
        get_settings.cache_clear()

    def tearDown(self):
        for k, v in self.prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        get_settings.cache_clear()
        self.tmpdir.cleanup()

    def test_multi_column_pdf_and_scanned_image_pdf_via_rapidocr(self):
        import fitz

        # 1. Multi-column layout drawn with explicit separated x-coordinates
        multi_col_doc = fitz.open()
        page = multi_col_doc.new_page()
        page.insert_text((50, 60), "Vendor: Acme Precision Ltd")
        page.insert_text((50, 80), "Invoice #: MC-2025-01")
        page.insert_text((50, 100), "Invoice Date: 2025-04-12")
        page.insert_text((50, 140), "Monthly Retainer Fee")
        page.insert_text((420, 140), "USD 12,000.00")
        page.insert_text((50, 165), "SLA Credit Adjustment")
        page.insert_text((420, 165), "USD -1,000.00")
        page.insert_text((50, 200), "Total Due:")
        page.insert_text((420, 200), "USD 11,000.00")
        multi_bytes = multi_col_doc.tobytes()
        multi_col_doc.close()

        parsed_multi = parse_invoice_pdf_bytes(multi_bytes, "multicolumn.pdf")
        self.assertEqual(len(parsed_multi), 2)
        self.assertEqual(parsed_multi[0]["currency"], "USD")
        self.assertEqual(parsed_multi[0]["amount_due"], 12000.0)
        self.assertEqual(parsed_multi[1]["category"], "CREDIT_MEMO")
        self.assertEqual(parsed_multi[1]["amount_due"], -1000.0)

        # 2. Image-only scanned PDF rendered to high-contrast PNG -> new image-only PDF (0 embedded text)
        src_doc = fitz.open()
        sp = src_doc.new_page(width=650, height=400)
        sp.insert_text((40, 60), "Vendor: Scanned Vendor Corp", fontsize=16)
        sp.insert_text((40, 100), "Invoice No: SCN-991", fontsize=16)
        sp.insert_text((40, 140), "Invoice Date: 2025-06-15", fontsize=16)
        sp.insert_text((40, 200), "Monthly Consulting Fee $4,500.00", fontsize=16)
        sp.insert_text((40, 250), "Total Due: $4,500.00", fontsize=16)
        pix = sp.get_pixmap(dpi=180)
        img_bytes = pix.tobytes("png")
        src_doc.close()

        img_pdf = fitz.open()
        ip = img_pdf.new_page(width=pix.width, height=pix.height)
        ip.insert_image(ip.rect, stream=img_bytes)
        scan_bytes = img_pdf.tobytes()
        img_pdf.close()

        parsed_scan = parse_invoice_pdf_bytes(scan_bytes, "scanned_inv.pdf")
        self.assertEqual(parsed_scan[0]["extraction_mode"], "local_rapidocr")
        self.assertEqual(parsed_scan[0]["currency"], "USD")
        self.assertEqual(round(sum(r["amount_due"] for r in parsed_scan), 2), 4500.0)

    def test_currency_mismatch_escalates_cleanly_in_live_api_graph(self):
        class _MemStore:
            def __init__(self):
                self.docs: dict[str, tuple[str, dict]] = {}

            def add_texts(self, texts, metadatas=None, ids=None):
                for idx, txt in enumerate(texts):
                    cid = ids[idx] if ids and idx < len(ids) else f"c-{len(self.docs)+idx}"
                    self.docs[cid] = (txt, metadatas[idx] if metadatas else {})

            def get(self, include=None, where=None):
                cids = [k for k, (_t, m) in self.docs.items() if not where or all(m.get(x) == y for x, y in where.items())]
                return {"ids": cids, "documents": [self.docs[c][0] for c in cids], "metadatas": [self.docs[c][1] for c in cids]}

            def delete(self, ids=None):
                for cid in ids or []:
                    self.docs.pop(cid, None)

            def similarity_search_with_relevance_scores(self, _query, k=6, filter=None):
                docs = [
                    Document(page_content=t, metadata=m)
                    for t, m in self.docs.values()
                    if not filter or all(m.get(x) == y for x, y in filter.items())
                ]
                return [(d, 0.93) for d in docs[:k]]

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        for ln in [
            "INVOICE # INV-INR-01",
            "Vendor: CrossCurrency Holdings Inc.",
            "Invoice Date: 2025-04-15",
            "Currency: INR",
            "Monthly Consulting Retainer INR 9000.00",
            "Total Due: INR 9,000.00",
        ]:
            pdf.cell(0, 8, ln, new_x="LMARGIN", new_y="NEXT")
        inr_pdf = bytes(pdf.output())

        contract_bytes = (
            b"CONSULTING AGREEMENT\n"
            b"Effective as of January 1, 2025, through December 31, 2025.\n"
            b"Monthly cap of USD 10,000 per month.\n"
        )
        mem = _MemStore()
        with TestClient(app) as client:
            reg = client.post("/auth/register", json={"username": "curr_admin", "password": "password123"})
            self.assertEqual(reg.status_code, 201)
            eng = create_engine(f"sqlite:///{self.db_path.as_posix()}")
            with eng.begin() as conn:
                conn.execute(text("UPDATE users SET role = 'admin' WHERE username = 'curr_admin'"))
            eng.dispose()
            tok = client.post("/auth/login", json={"username": "curr_admin", "password": "password123"}).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            with patch("app.routes.ingest._get_vectorstore", return_value=mem):
                ing = client.post(
                    "/contracts/ingest",
                    files={"file": ("cc.txt", contract_bytes)},
                    data={"vendor_name": "CrossCurrency Holdings Inc.", "currency": "USD"},
                    headers=headers,
                )
                self.assertEqual(ing.status_code, 200, ing.text)

            up = client.post(
                "/invoices/ingest-pdf",
                files={"file": ("inv_inr.pdf", inr_pdf)},
                headers=headers,
            )
            self.assertEqual(up.status_code, 200, up.text)

            class _NoLLM:
                def invoke(self, *_a, **_kw):
                    raise AssertionError("Should execute deterministically")

            llm = _NoLLM()
            wf = StateGraph(AgentState)
            wf.add_node("supervisor", create_supervisor_node(llm))
            wf.add_node("legal_agent", create_legal_node(llm, mem, 0.25, get_settings().database_readonly_url))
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
            out = invoke_graph(
                wf.compile(),
                "Are we overpaying CrossCurrency Holdings Inc. relative to their monthly cap?",
            )
            self.assertTrue(out["review_escalations"])
            self.assertEqual(out["review_escalations"][0]["reason_code"], "currency_mismatch")


class RegressionFixTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_reg_fixes.db"
        self.prev_env = {
            "DATABASE_URL": os.environ.get("DATABASE_URL"),
            "DATABASE_URL_SYNC": os.environ.get("DATABASE_URL_SYNC"),
            "DATABASE_READONLY_URL": os.environ.get("DATABASE_READONLY_URL"),
        }
        os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{self.db_path.as_posix()}"
        os.environ["DATABASE_URL_SYNC"] = f"sqlite:///{self.db_path.as_posix()}"
        os.environ["DATABASE_READONLY_URL"] = f"sqlite:///{self.db_path.as_posix()}"
        get_settings.cache_clear()

    def tearDown(self):
        for k, v in self.prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        get_settings.cache_clear()
        self.tmpdir.cleanup()

    def test_legal_node_preserves_extended_modifiers_and_risk_synthesizer_medium_dpa(self):
        from app.agents.risk_synthesizer import _detect_gdpr_risk

        # 1. Partial DPA finding (RISK_LEVEL: MEDIUM) must not downgrade to LOW in RiskSynthesizer
        medium_report = _deterministic_gdpr_section(
            "Partial DPA Vendor",
            "vendor acknowledges applicable data protection law.",
        )
        self.assertIn("RISK_LEVEL: MEDIUM", medium_report)
        gdpr_dim = _detect_gdpr_risk(medium_report)
        self.assertIsNotNone(gdpr_dim)
        self.assertEqual(gdpr_dim["severity"], "MEDIUM")

        # 2. legal_node merges full_vendor_text without stripping extended_modifiers (CPI + auto_renew)
        contract_text = (
            "MASTER SERVICE AGREEMENT\n"
            "Effective as of January 1, 2024 through December 31, 2025.\n"
            "Monthly retainer fee of USD 10,000 per month.\n"
            "Reimbursable travel expenses shall be passed through at actual cost up to $5,000.\n"
            "Annual fee adjustments shall not exceed CPI change, capped at 5% per year.\n"
            "This Agreement shall automatically renew for 12-month periods unless written notice "
            "of non-renewal is delivered at least 60 days prior to expiration.\n"
        )

        class _Store:
            def get(self, include=None, where=None):
                return {
                    "documents": [contract_text],
                    "metadatas": [{
                        "vendor_name": "MultiClause Co",
                        "filename": "multiclause.txt",
                        "page_number": 1,
                        "effective_date": "2024-01-01",
                        "expiry_date": "2025-12-31",
                        "currency": "USD",
                    }],
                }

            def similarity_search_with_relevance_scores(self, _q, k=6, filter=None):
                return [(
                    Document(
                        page_content="Monthly retainer fee of USD 10,000 per month.",
                        metadata={
                            "vendor_name": "MultiClause Co",
                            "filename": "multiclause.txt",
                            "page_number": 1,
                            "effective_date": "2024-01-01",
                            "expiry_date": "2025-12-31",
                            "currency": "USD",
                        },
                    ),
                    0.92,
                )]

        node = create_legal_node(None, _Store(), 0.25)
        out = node({
            "messages": [{"role": "user", "content": "Are we overpaying MultiClause Co relative to its monthly cap?"}],
            "context_data": {},
            "iteration_count": 0,
        })
        mods = out["context_data"]["contract_cap_terms"][0]["contract_modifiers"]
        self.assertTrue(mods.get("reimbursable_expenses"))
        self.assertEqual(mods.get("escalation_cap_pct"), 5.0)
        self.assertTrue(mods.get("auto_renew"))
        self.assertEqual(mods.get("cancellation_cutoff_date"), "2025-11-01")

    def test_finance_aggregate_cap_without_line_items_and_zero_cap_sql(self):
        from app.agents.finance_agent import _build_monthly_cap_sql

        sql, _spec = _build_monthly_cap_sql(
            [{
                "vendor_name": "ZeroCap",
                "monthly_cap_amount": 0,
                "currency": "USD",
                "effective_date": "2025-01-01",
                "expiry_date": "2025-12-31",
            }],
            "sqlite",
        )
        self.assertIn("0 AS monthly_cap", sql)

        class _AggMemStore:
            def __init__(self):
                self.docs: dict[str, tuple[str, dict]] = {}

            def add_texts(self, texts, metadatas=None, ids=None):
                for idx, txt in enumerate(texts):
                    cid = ids[idx] if ids and idx < len(ids) else f"agg-{len(self.docs) + idx}"
                    self.docs[cid] = (txt, metadatas[idx] if metadatas else {})

            def get(self, include=None, where=None):
                cids = [k for k, (_t, m) in self.docs.items() if not where or all(m.get(x) == y for x, y in where.items())]
                return {"ids": cids, "documents": [self.docs[c][0] for c in cids], "metadatas": [self.docs[c][1] for c in cids]}

            def delete(self, ids=None):
                for cid in ids or []:
                    self.docs.pop(cid, None)

            def similarity_search_with_relevance_scores(self, _q, k=6, filter=None):
                docs = [
                    Document(page_content=t, metadata=m)
                    for t, m in self.docs.values()
                    if not filter or all(m.get(x) == y for x, y in filter.items())
                ]
                return [(d, 0.93) for d in docs[:k]]

        mem = _AggMemStore()
        contract_txt = (
            b"CONSULTING AGREEMENT\n"
            b"Effective as of January 1, 2025 through December 31, 2025.\n"
            b"Monthly retainer of USD 15,000 per month.\n"
            b"Total amount of compensation not to exceed USD 20,000.\n"
        )
        std_csv = (
            b"vendor_name,invoice_date,amount_due,payment_status\n"
            b"AggNoLine Corp,2025-02-10,15000,PAID\n"
            b"AggNoLine Corp,2025-03-10,10000,OVERDUE\n"
        )

        with TestClient(app) as client:
            client.post("/auth/register", json={"username": "agg_user", "password": "password123"})
            eng = create_engine(f"sqlite:///{self.db_path.as_posix()}")
            with eng.begin() as conn:
                conn.execute(text("UPDATE users SET role = 'admin' WHERE username = 'agg_user'"))
            eng.dispose()
            tok = client.post("/auth/login", json={"username": "agg_user", "password": "password123"}).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            with patch("app.routes.ingest._get_vectorstore", return_value=mem):
                self.assertEqual(
                    client.post(
                        "/contracts/ingest",
                        files={"file": ("agg.txt", contract_txt)},
                        data={"vendor_name": "AggNoLine Corp", "currency": "USD"},
                        headers=headers,
                    ).status_code,
                    200,
                )
            self.assertEqual(
                client.post(
                    "/invoices/upload",
                    files={"file": ("agg.csv", std_csv)},
                    headers=headers,
                ).status_code,
                200,
            )

            wf = StateGraph(AgentState)
            wf.add_node("supervisor", create_supervisor_node(None))
            wf.add_node("legal_agent", create_legal_node(None, mem, 0.25, get_settings().database_readonly_url))
            wf.add_node("finance_agent", create_finance_node(None, get_settings().database_readonly_url))
            wf.add_node("risk_synthesizer", create_risk_synthesizer_node(None))
            wf.add_conditional_edges(
                "supervisor",
                lambda s: END if s.get("next_node", "FINISH") == "FINISH" else s["next_node"],
                {"legal_agent": "legal_agent", "finance_agent": "finance_agent", "risk_synthesizer": "risk_synthesizer", END: END},
            )
            wf.add_edge("legal_agent", "supervisor")
            wf.add_edge("finance_agent", "supervisor")
            wf.add_edge("risk_synthesizer", "supervisor")
            wf.set_entry_point("supervisor")
            out = invoke_graph(wf.compile(), "Are we overpaying AggNoLine Corp based on their contract terms?")
            self.assertEqual(out["review_escalations"], [])
            self.assertEqual(out["risk_scorecard"]["evidence_summary"]["breach_months_detected"], 1)
            self.assertEqual(out["risk_scorecard"]["overall_severity"], "CRITICAL")

    def test_ingest_currency_conflict_and_cost_overview_currency_guard(self):
        class _MemStore:
            def __init__(self):
                self.docs: dict[str, tuple[str, dict]] = {}

            def add_texts(self, texts, metadatas=None, ids=None):
                for idx, txt in enumerate(texts):
                    cid = ids[idx] if ids and idx < len(ids) else f"c-{len(self.docs) + idx}"
                    self.docs[cid] = (txt, metadatas[idx] if metadatas else {})

            def get(self, include=None, where=None):
                cids = [k for k, (_t, m) in self.docs.items() if not where or all(m.get(x) == y for x, y in where.items())]
                return {"ids": cids, "documents": [self.docs[c][0] for c in cids], "metadatas": [self.docs[c][1] for c in cids]}

            def delete(self, ids=None):
                for cid in ids or []:
                    self.docs.pop(cid, None)

        mem = _MemStore()
        with TestClient(app) as client:
            client.post("/auth/register", json={"username": "curr_admin2", "password": "password123"})
            eng = create_engine(f"sqlite:///{self.db_path.as_posix()}")
            with eng.begin() as conn:
                conn.execute(text("UPDATE users SET role = 'admin' WHERE username = 'curr_admin2'"))
            eng.dispose()
            tok = client.post("/auth/login", json={"username": "curr_admin2", "password": "password123"}).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            # Conflicting currency under one invoice_ref must return 400
            conflict_curr_csv = (
                b"vendor_name,invoice_ref,invoice_date,amount_due,payment_status,currency,category,quantity,unit_rate\n"
                b"CurrencyMix Corp,INV-MIX-1,2025-02-10,500,PAID,USD,RETAINER,1,500\n"
                b"CurrencyMix Corp,INV-MIX-1,2025-02-10,500,PAID,INR,FIXED_FEE,1,500\n"
            )
            bad = client.post("/invoices/upload", files={"file": ("bad_curr.csv", conflict_curr_csv)}, headers=headers)
            self.assertEqual(bad.status_code, 400)
            self.assertIn("Conflicting currency", bad.text)

            # Normalized lowercase contract currency without monetary cap uses normalized ISO code
            with patch("app.routes.ingest._get_vectorstore", return_value=mem):
                ok_ing = client.post(
                    "/contracts/ingest",
                    files={"file": ("nocap_eur.txt", b"MASTER SERVICE AGREEMENT\nEffective 2025-01-01 to 2025-12-31.\nTime and materials basis only.")},
                    data={"vendor_name": "Euro Services GmbH", "currency": " eur "},
                    headers=headers,
                )
            self.assertEqual(ok_ing.status_code, 200)
            v_eur = next(v for v in client.get("/analytics/vendors", headers=headers).json() if v["vendor_name"] == "Euro Services GmbH")
            self.assertEqual(v_eur["currency"], "EUR")

            # Mismatched INR invoice against USD contract must appear in currency_mismatches (not fake breach)
            with patch("app.routes.ingest._get_vectorstore", return_value=mem):
                ing_usd = client.post(
                    "/contracts/ingest",
                    files={"file": ("usd_cap.txt", b"Effective as of 2025-01-01 through 2025-12-31.\nMaximum monthly billing cap of USD 1,000.")},
                    data={"vendor_name": "Mismatch Analytics LLC", "currency": "USD"},
                    headers=headers,
                )
                self.assertEqual(ing_usd.status_code, 200)
                ing_std_mm = client.post(
                    "/contracts/ingest",
                    files={"file": ("std_mm.txt", b"Effective as of 2025-01-01 through 2025-12-31.\nMaximum monthly billing cap of USD 2,000.")},
                    data={"vendor_name": "Mismatch Standard LLC", "currency": "USD"},
                    headers=headers,
                )
                self.assertEqual(ing_std_mm.status_code, 200)
            mismatch_csv = (
                b"vendor_name,invoice_ref,invoice_date,amount_due,payment_status,currency,category,quantity,unit_rate\n"
                b"Mismatch Analytics LLC,INV-M-1,2025-03-01,25000,PAID,INR,FIXED_FEE,1,25000\n"
                b"Mismatch Standard LLC,,2025-03-02,15000,PAID,INR,,,\n"
                b"Contractless USD Co,INV-U-1,2025-03-05,400,PAID,USD,FIXED_FEE,1,400\n"
            )
            self.assertEqual(
                client.post("/invoices/upload", files={"file": ("m.csv", mismatch_csv)}, headers=headers).status_code,
                200,
            )

            ov = client.get("/analytics/cost-overview", headers=headers).json()
            mm_vendors = {m["vendor_name"]: m["mismatched_currencies"] for m in ov["currency_mismatches"]}
            self.assertIn("INR", mm_vendors.get("Mismatch Analytics LLC", []))
            self.assertIn("INR", mm_vendors.get("Mismatch Standard LLC", []))
            self.assertFalse(
                any(r["vendor_name"] in {"Mismatch Analytics LLC", "Mismatch Standard LLC"} for r in ov["monthly_vendor_records"])
            )
            self.assertEqual(ov["totals_by_currency"]["USD"]["total_invoiced"], 400.0)


_ = extract_all_clause_obligations
