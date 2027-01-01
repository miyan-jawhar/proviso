"""Security, token-type, rate-limit, and live analytics API regression tests."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
import warnings
from datetime import date
from pathlib import Path
from unittest.mock import patch

from app.agents.finance_agent import _build_monthly_cap_sql, _build_standard_metric_query
from app.agents.graph import _build_vectorstore, invoke_graph
from app.agents.legal_agent import _extract_contract_cap_terms, create_legal_node
from app.agents.risk_synthesizer import create_risk_synthesizer_node
from app.agents.state import AgentState
from app.agents.supervisor import create_supervisor_node
from app.config import get_settings
from app.core import database
from app.core.contract_parser import extract_contract_dates
from app.core.rate_limit import limiter
from app.core.security import validate_sql_query
from app.main import app
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langgraph.graph import END, StateGraph
from sqlalchemy import Column, Date, Float, Integer, MetaData, String, Table, create_engine


class SecurityAndAnalyticsAPITests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "security-test.db"
        self.original_env = {
            name: os.environ.get(name)
            for name in (
                "DATABASE_URL",
                "DATABASE_URL_SYNC",
                "DATABASE_READONLY_URL",
                "AUTH_RATE_LIMIT_PER_MINUTE",
                "SEED_DEMO_ADMIN",
            )
        }
        os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{self.db_path.as_posix()}"
        os.environ["DATABASE_URL_SYNC"] = f"sqlite:///{self.db_path.as_posix()}"
        os.environ["DATABASE_READONLY_URL"] = f"sqlite:///{self.db_path.as_posix()}"
        os.environ["SEED_DEMO_ADMIN"] = "false"
        self._create_ledger_tables()
        get_settings.cache_clear()
        database._engine = None
        database._session_factory = None
        limiter.reset()

    def tearDown(self):
        if database._engine is not None:
            asyncio.run(database._engine.dispose())
        database._engine = None
        database._session_factory = None
        limiter.reset()
        for name, value in self.original_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        get_settings.cache_clear()
        self.temp_dir.cleanup()

    def _create_ledger_tables(self):
        meta = MetaData()
        vendors = Table(
            "vendors", meta,
            Column("vendor_id", Integer, primary_key=True),
            Column("vendor_name", String(255), nullable=False),
            Column("country", String(100), nullable=False),
            Column("risk_tier", String(20), nullable=False),
        )
        invoices = Table(
            "invoices", meta,
            Column("invoice_id", Integer, primary_key=True),
            Column("vendor_id", Integer, nullable=False),
            Column("invoice_date", Date, nullable=False),
            Column("amount_due", Float, nullable=False),
            Column("payment_status", String(20), nullable=False),
        )
        engine = create_engine(f"sqlite:///{self.db_path.as_posix()}")
        meta.create_all(engine)
        with engine.begin() as conn:
            conn.execute(vendors.insert(), [{
                "vendor_id": 1,
                "vendor_name": "Live SQL Test Vendor",
                "country": "United States",
                "risk_tier": "HIGH",
            }])
            conn.execute(invoices.insert(), [
                {"invoice_id": 1, "vendor_id": 1, "invoice_date": date(2025, 4, 10), "amount_due": 2500.0, "payment_status": "OVERDUE"},
                {"invoice_id": 2, "vendor_id": 1, "invoice_date": date(2025, 4, 20), "amount_due": 1500.0, "payment_status": "PAID"},
            ])
        engine.dispose()

    def test_refresh_token_rejected_on_protected_routes(self):
        with TestClient(app) as client:
            reg = client.post("/auth/register", json={
                "username": "token-tester",
                "password": "secure-password",
                "full_name": "Token Tester",
            })
            self.assertEqual(reg.status_code, 201, reg.text)
            refresh_tok = reg.json()["refresh_token"]

            for path in ("/feedback", "/analytics/vendors", "/analytics/compliance"):
                resp = client.get(path, headers={"Authorization": f"Bearer {refresh_tok}"})
                self.assertEqual(resp.status_code, 401, f"Expected 401 for refresh token on {path}")

    def test_analytics_require_auth_and_read_live_sql(self):
        with TestClient(app) as client:
            for path in ("/analytics/vendors", "/analytics/compliance", "/analytics/anomalies", "/analytics/cost-overview"):
                unauth = client.get(path)
                self.assertEqual(unauth.status_code, 401, f"Expected 401 without auth on {path}")

            reg = client.post("/auth/register", json={
                "username": "analytics-user",
                "password": "secure-password",
            })
            access_tok = reg.json()["access_token"]
            headers = {"Authorization": f"Bearer {access_tok}"}

            vendors = client.get("/analytics/vendors", headers=headers)
            self.assertEqual(vendors.status_code, 200, vendors.text)
            rows = vendors.json()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["vendor_name"], "Live SQL Test Vendor")
            self.assertEqual(rows[0]["total_invoices"], 2)
            self.assertEqual(rows[0]["total_amount"], 4000.0)
            self.assertEqual(rows[0]["overdue_count"], 1)

            overview = client.get("/analytics/cost-overview", headers=headers)
            self.assertEqual(overview.status_code, 200, overview.text)
            data = overview.json()
            self.assertEqual(data["totals"]["total_invoiced"], 4000.0)
            self.assertEqual(data["totals"]["overdue"], 2500.0)
            self.assertEqual(data["totals"]["paid"], 1500.0)

    def test_demo_admin_not_seeded_when_disabled(self):
        with TestClient(app) as client:
            resp = client.post("/auth/login", json={"username": "admin", "password": "admin123"})
            self.assertEqual(resp.status_code, 401)

    def test_auth_login_is_rate_limited(self):
        os.environ["AUTH_RATE_LIMIT_PER_MINUTE"] = "2"
        get_settings.cache_clear()
        limiter.reset()
        with TestClient(app) as client:
            r1 = client.post("/auth/login", json={"username": "x", "password": "y"})
            r2 = client.post("/auth/login", json={"username": "x", "password": "y"})
            r3 = client.post("/auth/login", json={"username": "x", "password": "y"})
            self.assertEqual(r1.status_code, 401)
            self.assertEqual(r2.status_code, 401)
            self.assertEqual(r3.status_code, 429)

    def test_query_masks_internal_exceptions(self):
        with TestClient(app) as client:
            reg = client.post("/auth/register", json={
                "username": "query-tester",
                "password": "secure-password",
            })
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            with patch("app.routes.query._run_sync_query", side_effect=RuntimeError("SECRET_INTERNAL_TRACE")):
                resp = client.post("/query", json={"query": "Show vendors"}, headers=headers)
            self.assertEqual(resp.status_code, 500)
            self.assertNotIn("SECRET_INTERNAL_TRACE", resp.text)

    def test_demo_session_gated_by_seed_demo_admin(self):
        with TestClient(app) as client:
            health = client.get("/health").json()
            self.assertFalse(health["operating_mode"]["demo_mode"])
            disabled = client.post("/auth/demo-session")
            self.assertEqual(disabled.status_code, 403)

        os.environ["SEED_DEMO_ADMIN"] = "true"
        get_settings.cache_clear()
        with TestClient(app) as client:
            health = client.get("/health").json()
            self.assertTrue(health["operating_mode"]["demo_mode"])
            enabled = client.post("/auth/demo-session")
            self.assertEqual(enabled.status_code, 200)
            tok = enabled.json()["access_token"]
            vendors = client.get("/analytics/vendors", headers={"Authorization": f"Bearer {tok}"})
            self.assertEqual(vendors.status_code, 200)

    def test_self_service_ingest_and_csv_upload_drive_full_audit(self):
        class _MemoryVectorStore:
            def __init__(self):
                self._texts: list[str] = []
                self._metas: list[dict] = []

            def add_texts(self, texts, metadatas=None, ids=None):
                self._texts.extend(texts)
                self._metas.extend(metadatas or [{} for _ in texts])

            def get(self, include=None, where=None):
                indices = range(len(self._metas))
                if where and "vendor_name" in where:
                    indices = [i for i in indices if self._metas[i].get("vendor_name") == where["vendor_name"]]
                return {
                    "documents": [self._texts[i] for i in indices],
                    "metadatas": [self._metas[i] for i in indices],
                }

            def similarity_search_with_relevance_scores(self, _query, k=6, filter=None):
                indices = range(len(self._metas))
                if filter and "vendor_name" in filter:
                    indices = [i for i in indices if self._metas[i].get("vendor_name") == filter["vendor_name"]]
                return [(Document(page_content=self._texts[i], metadata=self._metas[i]), 0.91) for i in list(indices)[:k]]

        mem_store = _MemoryVectorStore()
        contract_bytes = (
            b"MASTER SERVICES AGREEMENT\n"
            b"Effective as of March 1, 2025, expiring on February 28, 2027.\n"
            b"Client shall pay Vendor a maximum monthly billing cap of USD 20,000.\n"
        )
        csv_bytes = (
            b"vendor_name,invoice_date,amount_due,payment_status\n"
            b"Uploaded Cloud Corp,2025-04-10,26000.0,OVERDUE\n"
        )

        with TestClient(app) as client:
            reg = client.post("/auth/register", json={"username": "ingester", "password": "secure-password"})
            analyst_headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            with patch("app.routes.ingest._get_vectorstore", return_value=mem_store):
                forbidden_ing = client.post(
                    "/contracts/ingest",
                    files={"file": ("uploaded_cloud.txt", contract_bytes)},
                    data={"vendor_name": "Uploaded Cloud Corp", "currency": "USD"},
                    headers=analyst_headers,
                )
            self.assertEqual(forbidden_ing.status_code, 403)
            forbidden_inv = client.post(
                "/invoices/upload",
                files={"file": ("inv.csv", csv_bytes)},
                headers=analyst_headers,
            )
            self.assertEqual(forbidden_inv.status_code, 403)

            # Promote ingester to admin and obtain a fresh admin access token via /auth/login
            eng = create_engine(f"sqlite:///{self.db_path.as_posix()}")
            with eng.begin() as conn:
                from sqlalchemy import text as sql_text
                conn.execute(sql_text("UPDATE users SET role = 'admin' WHERE username = 'ingester'"))
            eng.dispose()
            admin_login = client.post("/auth/login", json={"username": "ingester", "password": "secure-password"})
            self.assertEqual(admin_login.status_code, 200)
            self.assertEqual(admin_login.json().get("role"), "admin")
            headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

            with patch("app.routes.ingest._get_vectorstore", return_value=mem_store):
                ing = client.post(
                    "/contracts/ingest",
                    files={"file": ("uploaded_cloud.txt", contract_bytes)},
                    data={"vendor_name": "Uploaded Cloud Corp", "currency": "USD"},
                    headers=headers,
                )
            self.assertEqual(ing.status_code, 200, ing.text)
            payload = ing.json()
            self.assertEqual(payload["effective_date"], "2025-03-01")
            self.assertEqual(payload["expiry_date"], "2027-02-28")
            self.assertEqual(payload["extracted_caps"][0]["amount"], 20000)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", DeprecationWarning)
                inv = client.post(
                    "/invoices/upload",
                    files={"file": ("inv.csv", csv_bytes)},
                    headers=headers,
                )
            self.assertEqual(inv.status_code, 200, inv.text)
            self.assertEqual(inv.json()["inserted_invoices"], 1)
            sqlite_date_warnings = [w for w in caught if "default date adapter" in str(w.message)]
            self.assertEqual(sqlite_date_warnings, [])

            # Uploaded contract metadata must flow live into /analytics/vendors,
            # /analytics/compliance, and /analytics/cost-overview (no split-brain).
            vendors_resp = client.get("/analytics/vendors", headers=headers)
            self.assertEqual(vendors_resp.status_code, 200)
            uploaded_row = next(
                (v for v in vendors_resp.json() if v["vendor_name"] == "Uploaded Cloud Corp"),
                None,
            )
            self.assertIsNotNone(uploaded_row)
            self.assertEqual(uploaded_row["monthly_cap"], 20000.0)
            self.assertEqual(uploaded_row["effective_date"], "2025-03-01")
            self.assertEqual(uploaded_row["expiry_date"], "2027-02-28")
            self.assertEqual(uploaded_row["currency"], "USD")
            self.assertFalse(uploaded_row["include_gdpr"])

            comp_resp = client.get("/analytics/compliance", headers=headers)
            self.assertEqual(comp_resp.status_code, 200)
            self.assertEqual(comp_resp.json()["gdpr_missing"], 1)

            overview_resp = client.get("/analytics/cost-overview", headers=headers)
            self.assertEqual(overview_resp.status_code, 200)
            ov = overview_resp.json()
            self.assertTrue(ov["is_mixed_currency"])
            self.assertEqual(ov["totals_by_currency"]["INR"]["total_invoiced"], 4000.0)
            self.assertEqual(ov["totals_by_currency"]["USD"]["total_invoiced"], 26000.0)
            # Legacy top-level totals never silently sum INR + USD together
            self.assertEqual(ov["totals"]["total_invoiced"], 4000.0)
            uploaded_months = [
                r for r in ov["monthly_vendor_records"]
                if r["vendor_name"] == "Uploaded Cloud Corp"
            ]
            self.assertEqual(len(uploaded_months), 1)
            self.assertTrue(uploaded_months[0]["is_breach"])
            self.assertEqual(uploaded_months[0]["excess"], 6000.0)

            # Verify live 3-agent graph audits uploaded contract + invoices and persists /query/history
            class _NoLLM:
                def invoke(self, *_args, **_kwargs):
                    raise AssertionError("Should be deterministic")

            from app.agents.finance_agent import create_finance_node
            llm = _NoLLM()
            wf = StateGraph(AgentState)
            wf.add_node("supervisor", create_supervisor_node(llm))
            wf.add_node("legal_agent", create_legal_node(llm, mem_store))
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
            compiled_wf = wf.compile()
            out = invoke_graph(compiled_wf, "Are we overpaying Uploaded Cloud Corp based on their contract terms?")
            self.assertEqual(out["risk_scorecard"]["overall_severity"], "CRITICAL")
            self.assertEqual(out["risk_scorecard"]["evidence_summary"]["breach_months_detected"], 1)

            with patch("app.routes.query._get_graph", return_value=compiled_wf):
                q_resp = client.post(
                    "/query",
                    json={"query": "Are we overpaying Uploaded Cloud Corp based on their contract terms?"},
                    headers=headers,
                )
            self.assertEqual(q_resp.status_code, 200)
            self.assertIsNotNone(q_resp.json()["audit_id"])
            hist_resp = client.get("/query/history", headers=headers)
            self.assertEqual(hist_resp.status_code, 200)
            self.assertEqual(len(hist_resp.json()["records"]), 1)
            self.assertEqual(hist_resp.json()["records"][0]["overall_severity"], "CRITICAL")

    def test_refresh_token_rotation_and_replay_rejection(self):
        with TestClient(app) as client:
            reg = client.post("/auth/register", json={
                "username": "rotator",
                "password": "secure-password",
            })
            self.assertEqual(reg.status_code, 201)
            r1 = reg.json()["refresh_token"]

            rotated = client.post("/auth/refresh", json={"refresh_token": r1})
            self.assertEqual(rotated.status_code, 200)
            r2 = rotated.json()["refresh_token"]
            self.assertNotEqual(r1, r2)

            # Replaying the consumed refresh token must fail (401) and revoke active session tokens
            replay = client.post("/auth/refresh", json={"refresh_token": r1})
            self.assertEqual(replay.status_code, 401)
            after_reuse = client.post("/auth/refresh", json={"refresh_token": r2})
            self.assertEqual(after_reuse.status_code, 401)

    def test_postgres_readonly_role_bootstrap_sql(self):
        from app.core.persistence import _ensure_postgres_readonly_role

        executed: list[str] = []

        class _FakeResult:
            def __init__(self, first_val=None):
                self._first = first_val

            def first(self):
                return self._first

        class _FakeConn:
            async def execute(self, stmt, _params=None):
                sql = str(stmt)
                executed.append(sql)
                if "pg_roles" in sql:
                    return _FakeResult(None)
                return _FakeResult()

        settings = get_settings().model_copy(update={
            "database_url": "postgresql+asyncpg://postgres:pw@postgres:5432/enterprise_ledger",
            "database_readonly_url": "postgresql+psycopg2://readonly_agent:ro_pw@postgres:5432/enterprise_ledger",
        })
        asyncio.run(_ensure_postgres_readonly_role(_FakeConn(), settings))
        joined = "\n".join(executed)
        self.assertIn("CREATE ROLE readonly_agent", joined)
        self.assertIn(
            "GRANT SELECT ON TABLE vendors, invoices, contract_terms, "
            "invoice_line_items, vendor_aliases, system_state TO readonly_agent",
            joined,
        )
        self.assertNotIn("users", joined)

    def test_postgres_dialect_sql_and_http_chroma_configuration(self):
        cap_sql, _ = _build_monthly_cap_sql([{
            "vendor_name": "Acme Ltd",
            "monthly_cap_amount": 50000,
            "currency": "USD",
            "effective_date": "2025-01-01",
            "expiry_date": "2025-12-31",
        }], dialect="postgresql")
        self.assertIn("DATE_TRUNC('month'", cap_sql)
        self.assertTrue(validate_sql_query(cap_sql, dialect="postgres"))

        metric = _build_standard_metric_query("How much did we pay Acme Ltd in 2025?", dialect="postgresql")
        self.assertIsNotNone(metric)
        self.assertIn("EXTRACT(YEAR FROM i.invoice_date) = 2025", metric["sql_query"])
        self.assertTrue(validate_sql_query(metric["sql_query"], dialect="postgres"))

        settings = get_settings().model_copy(update={"use_local_chroma": False, "chroma_host": "chromadb", "chroma_port": 8000})
        with patch("app.agents.graph.HuggingFaceEmbeddings", return_value=object()), \
             patch("app.agents.graph.chromadb.HttpClient") as mock_http, \
             patch("app.agents.graph.Chroma") as mock_chroma:
            _build_vectorstore(settings)
            mock_http.assert_called_once_with(host="chromadb", port=8000)
            mock_chroma.assert_called_once()

    def test_stepped_schedule_date_extraction_and_conflict_escalation(self):
        txt = (
            "Entered into as of August 9, 2023 for a period of 24 months.\n"
            "Advisory fee: -$8,333 per quarter ($2,777 per month) Q1-Q4; "
            "-$16,666 per quarter ($5,555 per month) Q5-Q8."
        )
        eff, exp = extract_contract_dates(txt)
        self.assertEqual(eff, "2023-08-09")
        self.assertEqual(exp, "2025-07-29")
        terms = _extract_contract_cap_terms([(Document(page_content=txt, metadata={"vendor_name": "Stepped Co", "filename": "s.txt", "page_number": 1}), 0.9)])
        self.assertEqual(sorted({t["monthly_cap_amount"] for t in terms}), [2777, 5555])

    def test_hitl_alias_approval_and_line_item_csv_reconciliation(self):
        class _MemoryStore:
            def __init__(self):
                self._texts: list[str] = []
                self._metas: list[dict] = []

            def add_texts(self, texts, metadatas=None, ids=None):
                self._texts.extend(texts)
                self._metas.extend(metadatas or [{} for _ in texts])

            def get(self, include=None, where=None):
                indices = range(len(self._metas))
                if where and "vendor_name" in where:
                    indices = [i for i in indices if self._metas[i].get("vendor_name") == where["vendor_name"]]
                return {
                    "documents": [self._texts[i] for i in indices],
                    "metadatas": [self._metas[i] for i in indices],
                }

            def similarity_search_with_relevance_scores(self, _query, k=6, filter=None):
                indices = range(len(self._metas))
                if filter and "vendor_name" in filter:
                    indices = [i for i in indices if self._metas[i].get("vendor_name") == filter["vendor_name"]]
                return [(Document(page_content=self._texts[i], metadata=self._metas[i]), 0.91) for i in list(indices)[:k]]

        mem_store = _MemoryStore()
        with TestClient(app) as client:
            reg_analyst = client.post("/auth/register", json={
                "username": "hitl_analyst",
                "password": "password123",
                "full_name": "HITL Analyst",
            })
            self.assertEqual(reg_analyst.status_code, 201)
            analyst_headers = {"Authorization": f"Bearer {reg_analyst.json()['access_token']}"}

            reg_other = client.post("/auth/register", json={
                "username": "other_analyst",
                "password": "password123",
                "full_name": "Other Analyst",
            })
            self.assertEqual(reg_other.status_code, 201)
            other_headers = {"Authorization": f"Bearer {reg_other.json()['access_token']}"}

            reg_admin = client.post("/auth/register", json={
                "username": "hitl_admin",
                "password": "password123",
                "full_name": "HITL Admin",
            })
            self.assertEqual(reg_admin.status_code, 201)
            eng = create_engine(f"sqlite:///{self.db_path.as_posix()}")
            with eng.begin() as conn:
                from sqlalchemy import text as sql_text
                conn.execute(sql_text("UPDATE users SET role = 'admin' WHERE username = 'hitl_admin'"))
            eng.dispose()
            admin_tok = client.post("/auth/login", json={"username": "hitl_admin", "password": "password123"}).json()["access_token"]
            headers = {"Authorization": f"Bearer {admin_tok}"}
            settings = get_settings()

            with patch("app.routes.ingest._get_vectorstore", return_value=mem_store):
                # Build real graph with deterministic memory store cleanly
                from app.agents.finance_agent import create_finance_node
                from app.agents.legal_agent import create_legal_node
                from app.agents.risk_synthesizer import create_risk_synthesizer_node
                from app.agents.supervisor import create_supervisor_node
                from langgraph.graph import END, StateGraph

                wf = StateGraph(AgentState)
                wf.add_node("supervisor", create_supervisor_node(None))
                wf.add_node("legal_agent", create_legal_node(None, mem_store, 0.25, settings.database_readonly_url))
                wf.add_node("finance_agent", create_finance_node(None, settings.database_readonly_url))
                wf.add_node("risk_synthesizer", create_risk_synthesizer_node(None))
                wf.add_conditional_edges(
                    "supervisor",
                    lambda s: END if s.get("next_node") == "FINISH" else s.get("next_node"),
                    {"legal_agent": "legal_agent", "finance_agent": "finance_agent", "risk_synthesizer": "risk_synthesizer", END: END},
                )
                wf.add_edge("legal_agent", "supervisor")
                wf.add_edge("finance_agent", "supervisor")
                wf.add_edge("risk_synthesizer", "supervisor")
                wf.set_entry_point("supervisor")
                test_graph = wf.compile()

                import app.routes.query as query_route
                with patch.object(query_route, "_get_graph", return_value=test_graph):
                    contract_txt = (
                        b"MASTER CONSULTING AGREEMENT\n"
                        b"Between: Client Corp And: Alpha Cloud Holdings Inc.\n"
                        b"Effective as of January 1, 2025 through December 31, 2025.\n"
                        b"Consultant monthly retainer fee of USD 10,000 per month, plus overtime hours over 40 hours per month at $250/hr.\n"
                    )
                    ing = client.post(
                        "/contracts/ingest",
                        files={"file": ("alpha_retainer.txt", contract_txt, "text/plain")},
                        data={"vendor_name": "Alpha Cloud Holdings Inc.", "currency": "USD"},
                        headers=headers,
                    )
                    self.assertEqual(ing.status_code, 200, ing.text)
                    canon_vid = ing.json()["vendor_id"]

                    # Multi-line CSV grouped under one invoice_ref creates 1 invoice row + 2 line items
                    csv_bytes = (
                        "vendor_name,invoice_ref,invoice_date,amount_due,payment_status,category,quantity,unit_rate\n"
                        "Alpha Cloud Holdings Inc.,INV-AC-202502,2025-02-10,10000.00,PAID,RETAINER,1,10000\n"
                        "Alpha Cloud Holdings Inc.,INV-AC-202502,2025-02-10,2500.00,PAID,OVERTIME_HOURS,10,250\n"
                    ).encode("utf-8")
                    up = client.post(
                        "/invoices/upload",
                        files={"file": ("alpha_lines.csv", csv_bytes, "text/csv")},
                        headers=headers,
                    )
                    self.assertEqual(up.status_code, 200, up.text)
                    self.assertEqual(up.json()["inserted_invoices"], 1)
                    self.assertEqual(up.json()["inserted_line_items"], 2)

                    # Check /analytics/cost-overview eliminates the naive flat retainer false positive cleanly
                    cov = client.get("/analytics/cost-overview", headers=headers)
                    self.assertEqual(cov.status_code, 200)
                    summary = cov.json()["reconciliation_summary"]
                    self.assertGreaterEqual(summary["false_positives_eliminated"], 1)

                    # Analyst queries unapproved shorthand "Alpha Cloud" -> escalates & creates OPEN review queue entry
                    q1 = client.post(
                        "/query",
                        json={"query": "Are we overpaying Alpha Cloud based on their contract terms?"},
                        headers=analyst_headers,
                    )
                    self.assertEqual(q1.status_code, 200, q1.text)
                    self.assertEqual(q1.json()["review_escalations"][0]["reason_code"], "unrecognized_vendor_identifier")

                    revs = client.get("/reviews", params={"status": "OPEN"}, headers=headers)
                    self.assertEqual(revs.status_code, 200)
                    open_items = revs.json()["records"]
                    self.assertEqual(len(open_items), 1)
                    review_id = open_items[0]["review_id"]
                    self.assertEqual(open_items[0]["candidate_identifier"], "Alpha Cloud")

                    # Analyst MUST be blocked (403) from approving global alias; unrelated user blocked (403) from dismissing
                    forbidden_approve = client.post(
                        f"/reviews/{review_id}/approve-alias",
                        json={
                            "alias_name": "Alpha Cloud",
                            "canonical_vendor_id": canon_vid,
                            "evidence_note": "Unauthorized analyst approval attempt",
                            "rerun_query": True,
                        },
                        headers=analyst_headers,
                    )
                    self.assertEqual(forbidden_approve.status_code, 403)

                    forbidden_dismiss = client.post(
                        f"/reviews/{review_id}/dismiss",
                        json={"resolution_note": "Cross-user dismiss attempt"},
                        headers=other_headers,
                    )
                    self.assertEqual(forbidden_dismiss.status_code, 403)

                    # Admin approves alias & triggers one-click re-audit
                    app_res = client.post(
                        f"/reviews/{review_id}/approve-alias",
                        json={
                            "alias_name": "Alpha Cloud",
                            "canonical_vendor_id": canon_vid,
                            "evidence_note": "Approved MSA DBA mapping",
                            "rerun_query": True,
                        },
                        headers=headers,
                    )
                    self.assertEqual(app_res.status_code, 200, app_res.text)
                    body = app_res.json()
                    self.assertEqual(body["status"], "APPROVED_ALIAS")
                    rerun = body["rerun_result"]
                    self.assertEqual(rerun["review_escalations"], [])
                    self.assertEqual(rerun["risk_scorecard"]["overall_severity"], "LOW")
                    self.assertIn("Alias Provenance", rerun["answer"])

                    aliases = client.get("/aliases", headers=headers)
                    self.assertEqual(aliases.status_code, 200)
                    self.assertEqual(len(aliases.json()["records"]), 1)

                    # Duplicate resolution / dismissal after closing must fail cleanly with 409 Conflict
                    dup_approve = client.post(
                        f"/reviews/{review_id}/approve-alias",
                        json={
                            "alias_name": "Alpha Cloud",
                            "canonical_vendor_id": canon_vid,
                            "evidence_note": "Duplicate resolve",
                            "rerun_query": False,
                        },
                        headers=headers,
                    )
                    self.assertEqual(dup_approve.status_code, 409)
                    dup_dismiss = client.post(
                        f"/reviews/{review_id}/dismiss",
                        json={"resolution_note": "Dismiss after resolve"},
                        headers=headers,
                    )
                    self.assertEqual(dup_dismiss.status_code, 409)

                    # Re-audit history entry is attributed to the original requester (hitl_analyst), not admin
                    analyst_hist = client.get("/query/history", headers=analyst_headers)
                    self.assertEqual(analyst_hist.status_code, 200)
                    hist_ids = [r["audit_id"] for r in analyst_hist.json()["records"]]
                    self.assertIn(body["resolved_audit_id"], hist_ids)

    def test_ingest_reupload_validation_and_uncontracted_compliance_isolation(self):
        class _DeletingMemoryStore:
            def __init__(self):
                self.docs: dict[str, tuple[str, dict]] = {}

            def add_texts(self, texts, metadatas=None, ids=None):
                for idx, text in enumerate(texts):
                    cid = ids[idx] if ids and idx < len(ids) else f"doc-{len(self.docs) + idx}"
                    meta = metadatas[idx] if metadatas and idx < len(metadatas) else {}
                    self.docs[cid] = (text, meta)

            def get(self, include=None, where=None):
                matched_ids = [
                    cid for cid, (_txt, meta) in self.docs.items()
                    if not where or all(meta.get(k) == v for k, v in where.items())
                ]
                return {
                    "ids": matched_ids,
                    "documents": [self.docs[cid][0] for cid in matched_ids],
                    "metadatas": [self.docs[cid][1] for cid in matched_ids],
                }

            def delete(self, ids=None):
                for cid in ids or []:
                    self.docs.pop(cid, None)

            def similarity_search_with_relevance_scores(self, _query, k=6, filter=None):
                matched = [
                    Document(page_content=txt, metadata=meta)
                    for txt, meta in self.docs.values()
                    if not filter or all(meta.get(k) == v for k, v in filter.items())
                ]
                return [(doc, 0.9) for doc in matched[:k]]

        mem_store = _DeletingMemoryStore()
        with TestClient(app) as client:
            reg = client.post("/auth/register", json={"username": "val_admin", "password": "secure-password"})
            self.assertEqual(reg.status_code, 201)
            eng = create_engine(f"sqlite:///{self.db_path.as_posix()}")
            with eng.begin() as conn:
                from sqlalchemy import text as sql_text
                conn.execute(sql_text("UPDATE users SET role = 'admin' WHERE username = 'val_admin'"))
            eng.dispose()
            tok = client.post("/auth/login", json={"username": "val_admin", "password": "secure-password"}).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            # 1. Malformed / inverted dates and invalid CSV rows fail with 400
            with patch("app.routes.ingest._get_vectorstore", return_value=mem_store):
                bad_date = client.post(
                    "/contracts/ingest",
                    files={"file": ("c.txt", b"Monthly billing cap of USD 5,000.")},
                    data={"vendor_name": "Date Check Vendor", "effective_date": "2025/01/01"},
                    headers=headers,
                )
                self.assertEqual(bad_date.status_code, 400)
                inv_date = client.post(
                    "/contracts/ingest",
                    files={"file": ("c.txt", b"Monthly billing cap of USD 5,000.")},
                    data={"vendor_name": "Date Check Vendor", "effective_date": "2026-01-01", "expiry_date": "2025-01-01"},
                    headers=headers,
                )
                self.assertEqual(inv_date.status_code, 400)

                # 2. Contract re-upload purges stale Chroma chunks and preserves single canonical currency
                first_ing = client.post(
                    "/contracts/ingest",
                    files={"file": ("v1.txt", b"Effective as of 2025-01-01 through 2025-12-31. Monthly cap USD 8,000.")},
                    data={"vendor_name": "Reupload Vendor Ltd", "currency": "USD"},
                    headers=headers,
                )
                self.assertEqual(first_ing.status_code, 200)
                second_ing = client.post(
                    "/contracts/ingest",
                    files={
                        "file": (
                            "v2.txt",
                            b"Effective as of 2025-01-01 through 2025-12-31. Monthly cap EUR 9,500. Includes full GDPR compliance obligations.",
                        )
                    },
                    data={"vendor_name": "Reupload Vendor Ltd", "currency": "EUR"},
                    headers=headers,
                )
                self.assertEqual(second_ing.status_code, 200)
                stored_texts = " ".join(t for t, _m in mem_store.docs.values())
                self.assertNotIn("8,000", stored_texts)
                self.assertIn("9,500", stored_texts)
                self.assertTrue(all(m["currency"] == "EUR" for _t, m in mem_store.docs.values()))

            # 3. Negative quantity & conflicting invoice_ref statuses return 400
            neg_csv = b"vendor_name,invoice_ref,invoice_date,amount_due,payment_status,category,quantity,unit_rate\nReupload Vendor Ltd,INV-N,2025-02-01,100,PAID,CONSULTING,-2,50\n"
            self.assertEqual(client.post("/invoices/upload", files={"file": ("neg.csv", neg_csv)}, headers=headers).status_code, 400)

            conflict_csv = (
                b"vendor_name,invoice_ref,invoice_date,amount_due,payment_status,category,quantity,unit_rate\n"
                b"Reupload Vendor Ltd,INV-C,2025-02-01,500,PAID,CONSULTING,1,500\n"
                b"Reupload Vendor Ltd,INV-C,2025-02-01,500,OVERDUE,CONSULTING,1,200\n"
            )
            self.assertEqual(client.post("/invoices/upload", files={"file": ("conf.csv", conflict_csv)}, headers=headers).status_code, 400)

            # 4. Contractless invoice-only vendor does NOT pollute gdpr_missing or anomalies
            uncontracted_csv = b"vendor_name,invoice_date,amount_due,payment_status\nContractless Vendor LLC,2025-02-10,1200.0,PAID\n"
            up_un = client.post("/invoices/upload", files={"file": ("un.csv", uncontracted_csv)}, headers=headers)
            self.assertEqual(up_un.status_code, 200)

            comp = client.get("/analytics/compliance", headers=headers)
            self.assertEqual(comp.status_code, 200)
            self.assertEqual(comp.json()["gdpr_compliant"], 1)
            self.assertEqual(comp.json()["gdpr_missing"], 0)
            # Live SQL Test Vendor (seeded by setUp with no contract) + Contractless Vendor LLC
            self.assertEqual(comp.json()["uncontracted_vendors"], 2)

            anom = client.get("/analytics/anomalies", headers=headers)
            self.assertEqual(anom.status_code, 200)
            self.assertEqual(anom.json(), [])

            vlist = client.get("/analytics/vendors", headers=headers).json()
            uncontracted_row = next(v for v in vlist if v["vendor_name"] == "Contractless Vendor LLC")
            self.assertFalse(uncontracted_row["has_contract"])
            self.assertIsNone(uncontracted_row["include_gdpr"])

    def test_nan_inf_csv_blank_username_and_aggregate_cap_cost_overview(self):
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

        with TestClient(app) as client:
            blank_reg = client.post("/auth/register", json={"username": "   ", "password": "secure-password"})
            self.assertEqual(blank_reg.status_code, 422)

            reg = client.post("/auth/register", json={"username": "agg_admin", "password": "secure-password"})
            self.assertEqual(reg.status_code, 201)
            eng = create_engine(f"sqlite:///{self.db_path.as_posix()}")
            with eng.begin() as conn:
                from sqlalchemy import text as sql_text
                conn.execute(sql_text("UPDATE users SET role = 'admin' WHERE username = 'agg_admin'"))
            eng.dispose()
            tok = client.post("/auth/login", json={"username": "agg_admin", "password": "secure-password"}).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            nan_csv = b"vendor_name,invoice_date,amount_due,payment_status\nNaN Vendor,2025-02-01,nan,PAID\n"
            inf_csv = b"vendor_name,invoice_date,amount_due,payment_status,quantity\nInf Vendor,2025-02-01,100,PAID,inf\n"
            self.assertEqual(client.post("/invoices/upload", files={"file": ("nan.csv", nan_csv)}, headers=headers).status_code, 400)
            self.assertEqual(client.post("/invoices/upload", files={"file": ("inf.csv", inf_csv)}, headers=headers).status_code, 400)

            contract_txt = (
                b"CONSULTING AGREEMENT\n"
                b"Effective as of January 1, 2025 through December 31, 2025.\n"
                b"Monthly retainer of USD 15,000 per month.\n"
                b"Total amount of compensation not to exceed USD 20,000.\n"
            )
            with patch("app.routes.ingest._get_vectorstore", return_value=_AggMemStore()):
                ing = client.post(
                    "/contracts/ingest",
                    files={"file": ("agg.txt", contract_txt)},
                    data={"vendor_name": "Aggregate Standard Corp", "currency": "USD"},
                    headers=headers,
                )
            self.assertEqual(ing.status_code, 200, ing.text)

            std_csv = (
                b"vendor_name,invoice_date,amount_due,payment_status\n"
                b"Aggregate Standard Corp,2025-02-10,15000,PAID\n"
                b"Aggregate Standard Corp,2025-03-10,10000,OVERDUE\n"
            )
            up = client.post("/invoices/upload", files={"file": ("std.csv", std_csv)}, headers=headers)
            self.assertEqual(up.status_code, 200, up.text)

            ov = client.get("/analytics/cost-overview", headers=headers)
            self.assertEqual(ov.status_code, 200)
            agg_rows = [
                r for r in ov.json()["monthly_vendor_records"]
                if r["vendor_name"] == "Aggregate Standard Corp"
            ]
            self.assertEqual([r["month"] for r in agg_rows], ["2025-02", "2025-03"])
            self.assertFalse(agg_rows[0]["is_breach"])
            self.assertTrue(agg_rows[1]["is_breach"])
            self.assertEqual(agg_rows[1]["excess"], 5000.0)

            # Stepped contract starting on the 20th of a month must resolve Tier 1 (not fallback cap)
            stepped_txt = (
                b"MASTER SERVICE AGREEMENT\n"
                b"Effective as of May 20, 2025, expiring on December 31, 2025.\n"
                b"Monthly fee of USD 25,000 per month from May 20, 2025 through August 31, 2025, "
                b"and monthly fee of USD 5,000 per month from September 1, 2025 through December 31, 2025.\n"
            )
            with patch("app.routes.ingest._get_vectorstore", return_value=_AggMemStore()):
                ing_step = client.post(
                    "/contracts/ingest",
                    files={"file": ("step20.txt", stepped_txt)},
                    data={"vendor_name": "LateMonth Stepped LLC", "currency": "USD"},
                    headers=headers,
                )
            self.assertEqual(ing_step.status_code, 200, ing_step.text)

            step_csv = (
                b"vendor_name,invoice_date,amount_due,payment_status\n"
                b"LateMonth Stepped LLC,2025-05-25,15000,PAID\n"
            )
            up_step = client.post("/invoices/upload", files={"file": ("step.csv", step_csv)}, headers=headers)
            self.assertEqual(up_step.status_code, 200, up_step.text)

            ov2 = client.get("/analytics/cost-overview", headers=headers)
            self.assertEqual(ov2.status_code, 200)
            step_rows = [
                r for r in ov2.json()["monthly_vendor_records"]
                if r["vendor_name"] == "LateMonth Stepped LLC"
            ]
            self.assertEqual(len(step_rows), 1)
            self.assertEqual(step_rows[0]["monthly_cap"], 25000.0)
            self.assertFalse(step_rows[0]["is_breach"])

    def test_pdf_invoice_ingestion_reconciles_with_real_sec_contract_end_to_end(self):
        from fpdf import FPDF

        class _SecMemStore:
            def __init__(self):
                self.docs: dict[str, tuple[str, dict]] = {}

            def add_texts(self, texts, metadatas=None, ids=None):
                for idx, txt in enumerate(texts):
                    cid = ids[idx] if ids and idx < len(ids) else f"sec-{len(self.docs) + idx}"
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

        def _make_pdf_bytes(lines: list[str]) -> bytes:
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", size=11)
            for ln in lines:
                pdf.cell(0, 8, ln, new_x="LMARGIN", new_y="NEXT")
            return bytes(pdf.output())

        sec_path = Path(__file__).resolve().parents[2] / "data" / "real_contracts" / "sec_ex10_great_lakes_consulting.txt"
        sec_bytes = sec_path.read_bytes()
        mem_store = _SecMemStore()

        # Valid itemized PDF invoice reconciling $12,864 retainer + $2,680 overtime (10h @ $268) = $15,544
        valid_pdf = _make_pdf_bytes([
            "INVOICE # INV-GL-2023-05",
            "Vendor: Great Lakes Dredge & Dock Company, LLC",
            "Invoice Date: 2023-05-15",
            "Payment Status: PAID",
            "Monthly Retainer Base Fee (60 hrs) 12864.00",
            "Overtime Hours 10 hrs @ $268.00 $2,680.00",
            "Total Due: $15,544.00",
        ])
        bad_math_pdf = _make_pdf_bytes([
            "INVOICE # INV-GL-BAD",
            "Vendor: Great Lakes Dredge & Dock Company, LLC",
            "Invoice Date: 2023-05-20",
            "Monthly Retainer Fee $12,864.00",
            "Total Due: $99,999.00",
        ])

        with TestClient(app) as client:
            reg = client.post("/auth/register", json={"username": "pdf_admin", "password": "secure-password"})
            self.assertEqual(reg.status_code, 201)
            eng = create_engine(f"sqlite:///{self.db_path.as_posix()}")
            with eng.begin() as conn:
                from sqlalchemy import text as sql_text
                conn.execute(sql_text("UPDATE users SET role = 'admin' WHERE username = 'pdf_admin'"))
            eng.dispose()
            tok = client.post("/auth/login", json={"username": "pdf_admin", "password": "secure-password"}).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            with patch("app.routes.ingest._get_vectorstore", return_value=mem_store):
                ing = client.post(
                    "/contracts/ingest",
                    files={"file": ("sec_ex10_great_lakes_consulting.txt", sec_bytes)},
                    data={"vendor_name": "Great Lakes Dredge & Dock Company, LLC", "currency": "USD"},
                    headers=headers,
                )
                self.assertEqual(ing.status_code, 200, ing.text)

            bad_resp = client.post(
                "/invoices/ingest-pdf",
                files={"file": ("bad_invoice.pdf", bad_math_pdf)},
                headers=headers,
            )
            self.assertEqual(bad_resp.status_code, 400)
            self.assertIn("does not reconcile", bad_resp.text)

            ok_resp = client.post(
                "/invoices/ingest-pdf",
                files={"file": ("gl_may_invoice.pdf", valid_pdf)},
                headers=headers,
            )
            self.assertEqual(ok_resp.status_code, 200, ok_resp.text)
            self.assertEqual(ok_resp.json()["inserted_invoices"], 1)
            self.assertEqual(ok_resp.json()["inserted_line_items"], 2)

            # Live 3-agent graph reconciles the PDF invoice + SEC contract cleanly with 0 false breaches
            from app.agents.finance_agent import create_finance_node
            class _NoLLM:
                def invoke(self, *_a, **_kw):
                    raise AssertionError("Should execute deterministically")

            llm = _NoLLM()
            wf = StateGraph(AgentState)
            wf.add_node("supervisor", create_supervisor_node(llm))
            wf.add_node("legal_agent", create_legal_node(llm, mem_store, 0.25, get_settings().database_readonly_url))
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
                "Are we overpaying Great Lakes Dredge & Dock Company, LLC based on their contract terms?",
            )
            self.assertEqual(out["review_escalations"], [])
            self.assertEqual(out["risk_scorecard"]["overall_severity"], "LOW")
            self.assertEqual(out["risk_scorecard"]["evidence_summary"]["breach_months_detected"], 0)

