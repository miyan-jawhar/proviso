"""Headless Streamlit AppTest smoke & multi-currency tests across all Proviso pages."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

FRONTEND_DIR = Path(__file__).resolve().parents[1]
PAGES_DIR = FRONTEND_DIR / "pages"


class _FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def _mock_get(url: str, **_kwargs):
    if url.endswith("/health"):
        return _FakeResponse({"status": "healthy", "operating_mode": {"demo_mode": True}})
    if url.endswith("/analytics/vendors"):
        return _FakeResponse([
            {
                "vendor_id": 101,
                "vendor_name": "Alpha Cloud Holdings Inc.",
                "country": "United States",
                "risk_tier": "LOW",
                "total_invoices": 3,
                "total_amount": 31000.0,
                "overdue_count": 0,
                "contract_number": "UPL-0101",
                "contract_type": "uploaded",
                "effective_date": "2025-01-01",
                "expiry_date": "2025-12-31",
                "monthly_cap": 10000.0,
                "currency": "USD",
                "obligation_type": "fixed_retainer",
                "late_fee_pct": 1.5,
                "include_gdpr": True,
                "has_gdpr": True,
                "filename": "alpha.txt",
            }
        ])
    if url.endswith("/analytics/cost-overview"):
        return _FakeResponse({
            "totals": {"total_invoiced": 31000.0, "paid": 12500.0, "overdue": 18500.0, "pending": 0.0},
            "monthly_status_series": [
                {"month": "2025-02", "payment_status": "PAID", "amount_due": 12500.0},
                {"month": "2025-03", "payment_status": "OVERDUE", "amount_due": 18500.0},
            ],
            "monthly_vendor_records": [
                {
                    "vendor_id": 101,
                    "vendor_name": "Alpha Cloud Holdings Inc.",
                    "currency": "USD",
                    "month": "2025-02",
                    "monthly_cap": 12500.0,
                    "base_tier_cap": 10000.0,
                    "monthly_invoiced": 12500.0,
                    "excess": 0.0,
                    "naive_flat_breach": True,
                    "false_positive_prevented": True,
                    "resolution_notes": ["Authorized overtime: 2,500.00"],
                    "invoice_count": 2,
                    "is_breach": False,
                },
                {
                    "vendor_id": 101,
                    "vendor_name": "Alpha Cloud Holdings Inc.",
                    "currency": "USD",
                    "month": "2025-03",
                    "monthly_cap": 10000.0,
                    "base_tier_cap": 10000.0,
                    "monthly_invoiced": 18500.0,
                    "excess": 8500.0,
                    "naive_flat_breach": True,
                    "false_positive_prevented": False,
                    "resolution_notes": [],
                    "invoice_count": 1,
                    "is_breach": True,
                },
            ],
            "average_invoice_by_vendor": {"101": 10333.33},
            "reconciliation_summary": {
                "naive_breach_months": 2,
                "reconciled_breach_months": 1,
                "false_positives_eliminated": 1,
            },
            "duplicate_payments": [],
            "invoice_sample": [
                {
                    "vendor_id": 101,
                    "vendor_name": "Alpha Cloud Holdings Inc.",
                    "invoice_date": "2025-03-05",
                    "amount_due": 18500.0,
                    "payment_status": "OVERDUE",
                }
            ],
        })
    if url.endswith("/query/history"):
        return _FakeResponse({
            "records": [{
                "audit_id": 1,
                "query_text": "Are we overpaying Alpha Cloud Holdings Inc.?",
                "answer": "CRITICAL breach detected in 2025-03.",
                "overall_severity": "CRITICAL",
                "cited_sources": [{"filename": "alpha.txt", "page_number": 1}],
                "sql_queries": ["SELECT 1"],
                "agent_trace": [{"agent": "legal_agent", "action": "Checked USD cap"}],
                "risk_scorecard": {"overall_severity": "CRITICAL", "synthesis_method": "deterministic"},
                "created_at": "2026-12-27T10:00:00Z",
            }]
        })
    if url.endswith("/feedback"):
        return _FakeResponse({"records": [{"feedback_id": 1, "rating": 5, "comment": "Clear"}]})
    if url.endswith("/reviews"):
        return _FakeResponse({
            "records": [{
                "review_id": 7,
                "username": "admin",
                "query_text": "Audit Alpha Cloud for cap compliance",
                "reason_code": "unrecognized_vendor_identifier",
                "reason": "'Alpha Cloud' did not match unambiguously.",
                "candidate_identifier": "Alpha Cloud",
                "status": "OPEN",
                "created_at": "2026-12-27T10:05:00Z",
            }]
        })
    if url.endswith("/aliases"):
        return _FakeResponse({
            "records": [{
                "alias_id": 1,
                "alias_display": "Alpha Cloud",
                "canonical_vendor_id": 101,
                "canonical_vendor_name": "Alpha Cloud Holdings Inc.",
                "evidence_note": "Approved MSA DBA",
                "approved_by": "admin",
                "created_at": "2026-12-27T10:06:00Z",
            }]
        })
    return _FakeResponse({})


def _run_authenticated_page(page_path: Path, *, role: str = "admin"):
    at = AppTest.from_file(str(page_path), default_timeout=20)
    at.session_state["auth_token"] = "test-access-token"
    at.session_state["username"] = "admin" if role == "admin" else "analyst_user"
    at.session_state["user_role"] = role
    with patch("requests.get", side_effect=_mock_get):
        at.run()
    assert not at.exception, f"Uncaught exception on {page_path.name}: {at.exception}"
    return at


def test_ui_home_renders_cleanly():
    at = AppTest.from_file(str(FRONTEND_DIR / "UI.py"), default_timeout=20)
    with patch("requests.get", side_effect=_mock_get):
        at.run()
    assert not at.exception


def test_all_pages_render_and_respect_currency_and_hitl():
    for fname in ("1_Chat.py", "2_Risk_Dashboard.py", "6_Upload_Audit.py"):
        _run_authenticated_page(PAGES_DIR / fname)

    # Verify analyst role gets governance/upload warning banner cleanly without crash
    analyst_upload = _run_authenticated_page(PAGES_DIR / "6_Upload_Audit.py", role="analyst")
    assert any("administrator" in w.value.lower() for w in analyst_upload.warning)

    cost_at = _run_authenticated_page(PAGES_DIR / "3_Cost_Analytics.py")
    metric_pairs = {m.label: m.value for m in cost_at.metric}
    assert metric_pairs.get("False Positives Prevented") == "1"
    assert metric_pairs.get("Total Invoiced (USD)", "").startswith("$")

    xai_at = _run_authenticated_page(PAGES_DIR / "4_XAI_Explorer.py")
    markdown_blob = "\n".join(el.value for el in xai_at.markdown)
    assert "Closed-Loop Escalation & Governed Alias Registry" in markdown_blob
    assert "Alpha Cloud" in markdown_blob

    proof_at = _run_authenticated_page(PAGES_DIR / "5_Proof_View.py")
    proof_metrics = {m.label: m.value for m in proof_at.metric}
    assert proof_metrics.get("Monthly contract cap", "").startswith("$")
    assert "₹" not in proof_metrics.get("Largest monthly excess", "")
    info_blob = "\n".join(el.value for el in proof_at.info)
    assert "Line-item algebra prevented 1 false-positive" in info_blob
    caption_blob = "\n".join(el.value for el in proof_at.caption)
    assert "monthly limits range from $10,000 to $12,500 (stepped/reconciled)." in caption_blob


def test_cost_analytics_mixed_currency_scopes_separately():
    def _mixed_get(url: str, **kwargs):
        if url.endswith("/analytics/cost-overview"):
            return _FakeResponse({
                "totals": {"total_invoiced": 500000.0, "paid": 500000.0, "overdue": 0.0, "pending": 0.0},
                "totals_currency": "INR",
                "is_mixed_currency": True,
                "currencies": ["INR", "USD"],
                "totals_by_currency": {
                    "INR": {"total_invoiced": 500000.0, "paid": 500000.0, "overdue": 0.0, "pending": 0.0},
                    "USD": {"total_invoiced": 12500.0, "paid": 12500.0, "overdue": 0.0, "pending": 0.0},
                },
                "monthly_status_series_by_currency": {
                    "INR": [{"month": "2025-01", "payment_status": "PAID", "currency": "INR", "amount_due": 500000.0}],
                    "USD": [{"month": "2025-02", "payment_status": "PAID", "currency": "USD", "amount_due": 12500.0}],
                },
                "monthly_vendor_records": [
                    {
                        "vendor_id": 1,
                        "vendor_name": "INR Vendor Ltd",
                        "currency": "INR",
                        "month": "2025-01",
                        "monthly_cap": 600000.0,
                        "monthly_invoiced": 500000.0,
                        "excess": 0.0,
                        "invoice_count": 1,
                        "is_breach": False,
                    },
                    {
                        "vendor_id": 101,
                        "vendor_name": "USD Cloud Inc.",
                        "currency": "USD",
                        "month": "2025-02",
                        "monthly_cap": 10000.0,
                        "monthly_invoiced": 12500.0,
                        "excess": 0.0,
                        "false_positive_prevented": True,
                        "invoice_count": 1,
                        "is_breach": False,
                    },
                ],
                "average_invoice_by_vendor": {"1": 500000.0, "101": 12500.0},
                "reconciliation_summary": {"false_positives_eliminated": 1},
                "duplicate_payments": [],
                "invoice_sample": [],
            })
        return _mock_get(url, **kwargs)

    at = AppTest.from_file(str(PAGES_DIR / "3_Cost_Analytics.py"), default_timeout=20)
    at.session_state["auth_token"] = "test-access-token"
    at.session_state["username"] = "admin"
    at.session_state["user_role"] = "admin"
    with patch("requests.get", side_effect=_mixed_get):
        at.run()
        assert not at.exception
        assert any("without unscaled cross-currency addition" in el.value for el in at.info)
        # Switch currency selector from INR to USD and confirm USD metrics scope independently (never 512,500)
        assert {m.label: m.value for m in at.metric}.get("False Positives Prevented") == "0"
        at.selectbox[0].set_value("USD").run()
        assert not at.exception
        metrics = {m.label: m.value for m in at.metric}
        assert metrics.get("Total Invoiced (USD)") == "$12,500"
        assert metrics.get("False Positives Prevented") == "1"


def test_chat_requires_login_when_unauthenticated_and_dashboard_handles_uncontracted():
    # Unauthenticated 1_Chat.py must block with inline login and make zero backend calls
    def _only_health_get(url: str, **kwargs):
        if url.endswith("/health"):
            return _mock_get(url, **kwargs)
        raise AssertionError(f"Unexpected API GET while unauthenticated: {url}")

    unauth_chat = AppTest.from_file(str(PAGES_DIR / "1_Chat.py"), default_timeout=20)
    with patch("requests.get", side_effect=_only_health_get), \
         patch("requests.post", side_effect=AssertionError("Unexpected API POST while unauthenticated")):
        unauth_chat.run()
    assert not unauth_chat.exception
    assert len(unauth_chat.text_input) >= 2

    # 2_Risk_Dashboard.py must handle uncontracted vendors (include_gdpr=None, monthly_cap=None) cleanly
    def _uncontracted_dash_get(url: str, **kwargs):
        if url.endswith("/analytics/vendors"):
            return _FakeResponse([
                {
                    "vendor_id": 1,
                    "vendor_name": "Contractless Vendor",
                    "has_contract": False,
                    "invoice_count": 2,
                    "total_invoiced": 2500.0,
                    "overdue_count": 0,
                    "contract_number": None,
                    "contract_type": "uncontracted",
                    "effective_date": None,
                    "expiry_date": None,
                    "monthly_cap": None,
                    "currency": "USD",
                    "obligation_type": None,
                    "late_fee_pct": None,
                    "include_gdpr": None,
                    "has_gdpr": None,
                    "filename": None,
                },
                {
                    "vendor_id": 2,
                    "vendor_name": "Contracted Vendor",
                    "has_contract": True,
                    "invoice_count": 1,
                    "total_invoiced": 5000.0,
                    "overdue_count": 0,
                    "contract_number": "UPL-002",
                    "contract_type": "uploaded",
                    "effective_date": "2025-01-01",
                    "expiry_date": "2025-12-31",
                    "monthly_cap": 10000.0,
                    "currency": "USD",
                    "obligation_type": "fixed_retainer",
                    "late_fee_pct": 1.5,
                    "include_gdpr": False,
                    "has_gdpr": False,
                    "filename": "c2.txt",
                },
            ])
        return _mock_get(url, **kwargs)

    dash_at = AppTest.from_file(str(PAGES_DIR / "2_Risk_Dashboard.py"), default_timeout=20)
    dash_at.session_state["auth_token"] = "test-access-token"
    dash_at.session_state["username"] = "admin"
    dash_at.session_state["user_role"] = "admin"
    with patch("requests.get", side_effect=_uncontracted_dash_get):
        dash_at.run()
    assert not dash_at.exception
    dash_metrics = {m.label: m.value for m in dash_at.metric}
    assert dash_metrics.get("GDPR Compliant") == "0/1"
    assert dash_metrics.get("GDPR Compliant", "") != "1/2"

    # 4_XAI_Explorer.py GDPR "Missing" filter must exclude uncontracted (include_gdpr=None) vendors
    xai_at = AppTest.from_file(str(PAGES_DIR / "4_XAI_Explorer.py"), default_timeout=20)
    xai_at.session_state["auth_token"] = "test-access-token"
    xai_at.session_state["username"] = "admin"
    xai_at.session_state["user_role"] = "admin"
    with patch("requests.get", side_effect=_uncontracted_dash_get):
        xai_at.run()
        gdpr_sel = next(s for s in xai_at.selectbox if s.label == "GDPR Status")
        gdpr_sel.set_value("Missing").run()
    assert not xai_at.exception
    assert any("Showing 1 of 2 contracts" in c.value for c in xai_at.caption)


def test_live_fastapi_unmocked_ui_pages():
    import asyncio
    import os
    import socket
    import sys
    import tempfile
    import threading
    import time

    import requests
    import uvicorn
    from langchain_core.documents import Document

    repo_root = Path(__file__).resolve().parents[2]
    backend_dir = str(repo_root / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)

    from app.config import get_settings
    from app.core import database
    from app.main import app

    class _LiveMemStore:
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
            return {"documents": [self._texts[i] for i in indices], "metadatas": [self._metas[i] for i in indices]}

        def similarity_search_with_relevance_scores(self, _q, k=6, filter=None):
            indices = range(len(self._metas))
            if filter and "vendor_name" in filter:
                indices = [i for i in indices if self._metas[i].get("vendor_name") == filter["vendor_name"]]
            return [(Document(page_content=self._texts[i], metadata=self._metas[i]), 0.92) for i in list(indices)[:k]]

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "live_ui.db"
        orig_env = {
            k: os.environ.get(k)
            for k in ("DATABASE_URL", "DATABASE_URL_SYNC", "DATABASE_READONLY_URL", "SEED_DEMO_ADMIN", "BACKEND_API_URL")
        }
        os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{db_path.as_posix()}"
        os.environ["DATABASE_URL_SYNC"] = f"sqlite:///{db_path.as_posix()}"
        os.environ["DATABASE_READONLY_URL"] = f"sqlite:///{db_path.as_posix()}"
        os.environ["SEED_DEMO_ADMIN"] = "true"
        get_settings.cache_clear()
        database._engine = None
        database._session_factory = None

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        live_url = f"http://127.0.0.1:{port}"
        os.environ["BACKEND_API_URL"] = live_url

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        mem_store = _LiveMemStore()

        try:
            import app.routes.query as query_route
            from app.agents.finance_agent import create_finance_node
            from app.agents.legal_agent import create_legal_node
            from app.agents.risk_synthesizer import create_risk_synthesizer_node
            from app.agents.state import AgentState
            from app.agents.supervisor import create_supervisor_node
            from langgraph.graph import END, StateGraph

            live_settings = get_settings()
            wf = StateGraph(AgentState)
            wf.add_node("supervisor", create_supervisor_node(None))
            wf.add_node("legal_agent", create_legal_node(None, mem_store, 0.25, live_settings.database_readonly_url))
            wf.add_node("finance_agent", create_finance_node(None, live_settings.database_readonly_url))
            wf.add_node("risk_synthesizer", create_risk_synthesizer_node(None))
            wf.add_conditional_edges(
                "supervisor",
                lambda s: END if s.get("next_node") == "FINISH" else s["next_node"],
                {"legal_agent": "legal_agent", "finance_agent": "finance_agent", "risk_synthesizer": "risk_synthesizer", END: END},
            )
            wf.add_edge("legal_agent", "supervisor")
            wf.add_edge("finance_agent", "supervisor")
            wf.add_edge("risk_synthesizer", "supervisor")
            wf.set_entry_point("supervisor")
            live_graph = wf.compile()

            with patch("app.routes.ingest._get_vectorstore", return_value=mem_store), \
                 patch.object(query_route, "_get_graph", return_value=live_graph):
                thread.start()
                for _ in range(50):
                    try:
                        if requests.get(f"{live_url}/health", timeout=0.5).status_code == 200:
                            break
                    except requests.RequestException:
                        time.sleep(0.1)

                login_resp = requests.post(
                    f"{live_url}/auth/login",
                    json={"username": "admin", "password": "admin123"},
                    timeout=5,
                )
                assert login_resp.status_code == 200, login_resp.text
                admin_token = login_resp.json()["access_token"]
                headers = {"Authorization": f"Bearer {admin_token}"}

                contract_txt = (
                    b"SERVICE AGREEMENT\n"
                    b"Between: Client Corp And: Unmocked UI Vendor Inc.\n"
                    b"Effective as of January 1, 2025 through December 31, 2025.\n"
                    b"Monthly billing cap of USD 10,000.\n"
                )
                ing = requests.post(
                    f"{live_url}/contracts/ingest",
                    files={"file": ("unmocked_vendor.txt", contract_txt, "text/plain")},
                    data={"vendor_name": "Unmocked UI Vendor Inc.", "currency": "USD"},
                    headers=headers,
                    timeout=10,
                )
                assert ing.status_code == 200, ing.text

                csv_bytes = (
                    b"vendor_name,invoice_ref,invoice_date,amount_due,payment_status,category,quantity,unit_rate\n"
                    b"Unmocked UI Vendor Inc.,INV-U-1,2025-03-10,14500.00,OVERDUE,FIXED_FEE,1,14500\n"
                )
                inv = requests.post(
                    f"{live_url}/invoices/upload",
                    files={"file": ("unmocked.csv", csv_bytes, "text/csv")},
                    headers=headers,
                    timeout=10,
                )
                assert inv.status_code == 200, inv.text

                # Exercise Streamlit pages directly against the live TCP FastAPI server with ZERO HTTP mocks
                if str(FRONTEND_DIR) not in sys.path:
                    sys.path.insert(0, str(FRONTEND_DIR))
                import api_client
                orig_api_url = api_client.API_URL
                api_client.API_URL = live_url
                try:
                    for page_name in ("3_Cost_Analytics.py", "4_XAI_Explorer.py", "6_Upload_Audit.py"):
                        at = AppTest.from_file(str(PAGES_DIR / page_name), default_timeout=20)
                        at.session_state["auth_token"] = admin_token
                        at.session_state["username"] = "admin"
                        at.session_state["user_role"] = "admin"
                        at.run()
                        assert not at.exception, f"Live unmocked exception on {page_name}: {at.exception}"

                    proof_at = AppTest.from_file(str(PAGES_DIR / "5_Proof_View.py"), default_timeout=20)
                    proof_at.session_state["auth_token"] = admin_token
                    proof_at.session_state["username"] = "admin"
                    proof_at.session_state["user_role"] = "admin"
                    proof_at.run()
                    p_metrics = {m.label: m.value for m in proof_at.metric}
                    assert p_metrics.get("Monthly contract cap") == "$10,000"
                    assert p_metrics.get("Largest monthly excess") == "$4,500"
                    # Click live "Run Agent Audit" button -> real POST /query -> Risk Scorecard UI
                    audit_btn = next(b for b in proof_at.button if b.key == "run_audit_btn")
                    audit_btn.click().run()
                    assert not proof_at.exception
                    md_all = "\n".join(el.value for el in proof_at.markdown)
                    assert "CRITICAL" in md_all

                    # Also verify "Show me invoice totals ... by month" runs deterministically without LLM
                    q_sel = next(s for s in proof_at.selectbox if s.key == "audit_query_select")
                    q_sel.set_value("Show me invoice totals for Unmocked UI Vendor Inc. by month").run()
                    audit_btn = next(b for b in proof_at.button if b.key == "run_audit_btn")
                    audit_btn.click().run()
                    assert not proof_at.exception
                    md_totals = "\n".join(el.value for el in proof_at.markdown)
                    assert "Monthly invoice totals" in md_totals
                finally:
                    api_client.API_URL = orig_api_url
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            if database._engine is not None:
                asyncio.run(database._engine.dispose())
            database._engine = None
            database._session_factory = None
            for k, val in orig_env.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val
            get_settings.cache_clear()


def test_chat_timeout_and_proof_view_null_cap_and_hitl_rerun_display():
    import requests as req_lib

    # 1. 1_Chat.py handles ReadTimeout gracefully and renders metadata after 200 submit
    chat_at = AppTest.from_file(str(PAGES_DIR / "1_Chat.py"), default_timeout=20)
    chat_at.session_state["auth_token"] = "test-access-token"
    chat_at.session_state["username"] = "admin"
    chat_at.session_state["user_role"] = "admin"

    def _timeout_post(*_a, **_kw):
        raise req_lib.exceptions.ReadTimeout("Simulated 120s timeout")

    with patch("requests.get", side_effect=_mock_get), \
         patch("requests.post", side_effect=_timeout_post):
        chat_at.run()
        chat_at.chat_input[0].set_value("Check Acme timeout").run()
    assert not chat_at.exception
    assert any("Request failed" in e.value for e in chat_at.error)

    chat_ok = AppTest.from_file(str(PAGES_DIR / "1_Chat.py"), default_timeout=20)
    chat_ok.session_state["auth_token"] = "test-access-token"
    chat_ok.session_state["username"] = "admin"
    chat_ok.session_state["user_role"] = "admin"
    ok_payload = {
        "answer": "CRITICAL breach on Acme",
        "cited_sources": [{"filename": "acme.pdf", "page_number": 2, "vendor_name": "Acme", "relevance_score": 0.91}],
        "sql_queries": ["SELECT 1"],
        "agent_trace": [{"agent": "legal_agent", "action": "Checked cap"}],
        "iterations": 2,
        "review_escalations": [],
        "risk_scorecard": {"overall_severity": "CRITICAL", "synthesis_method": "deterministic", "risk_dimensions": [], "recommended_actions": []},
    }
    with patch("requests.get", side_effect=_mock_get), \
         patch("requests.post", return_value=_FakeResponse(ok_payload)):
        chat_ok.run()
        chat_ok.chat_input[0].set_value("Audit Acme").run()
    assert not chat_ok.exception
    assert any("Risk Scorecard — CRITICAL" in ex.label for ex in chat_ok.expander)

    # 2. 5_Proof_View.py renders $0 instead of $nan when mixed with contractless vendors (monthly_cap=None)
    def _null_cap_get(url: str, **kwargs):
        if url.endswith("/analytics/vendors"):
            return _FakeResponse([{
                "vendor_id": 500,
                "vendor_name": "Contractless Null Cap Co",
                "has_contract": False,
                "contract_number": "Unknown",
                "contract_type": "uncontracted",
                "effective_date": None,
                "expiry_date": None,
                "monthly_cap": None,
                "currency": "USD",
                "late_fee_pct": None,
                "include_gdpr": None,
                "filename": "Unknown",
            }])
        if url.endswith("/analytics/cost-overview"):
            return _FakeResponse({
                "totals": {"total_invoiced": 0.0, "paid": 0.0, "overdue": 0.0, "pending": 0.0},
                "monthly_vendor_records": [],
                "average_invoice_by_vendor": {},
            })
        return _mock_get(url, **kwargs)

    proof_null = AppTest.from_file(str(PAGES_DIR / "5_Proof_View.py"), default_timeout=20)
    proof_null.session_state["auth_token"] = "test-access-token"
    proof_null.session_state["username"] = "admin"
    proof_null.session_state["user_role"] = "admin"
    with patch("requests.get", side_effect=_null_cap_get):
        proof_null.run()
    assert not proof_null.exception
    proof_metrics = {m.label: m.value for m in proof_null.metric}
    assert proof_metrics.get("Monthly contract cap") == "$0"
    assert "nan" not in str(proof_metrics.get("Monthly contract cap", "")).lower()

    # 3. 4_XAI_Explorer.py preserves HITL resolution banner across st.rerun()
    xai_at = AppTest.from_file(str(PAGES_DIR / "4_XAI_Explorer.py"), default_timeout=20)
    xai_at.session_state["auth_token"] = "test-access-token"
    xai_at.session_state["username"] = "admin"
    xai_at.session_state["user_role"] = "admin"
    approve_payload = {
        "review_id": 7,
        "status": "APPROVED_ALIAS",
        "resolution_note": "Mapped alias 'Alpha Cloud' -> 'Alpha Cloud Holdings Inc.'",
        "rerun_result": {"answer": "Re-audit complete: LOW risk after overtime reconciliation."},
    }
    with patch("requests.get", side_effect=_mock_get), \
         patch("requests.post", return_value=_FakeResponse(approve_payload)):
        xai_at.run()
        approve_btn = next(b for b in xai_at.button if b.key == "approve_btn_7")
        approve_btn.click().run()
    assert not xai_at.exception
    assert any("Mapped alias 'Alpha Cloud'" in s.value for s in xai_at.success)
    assert any("LOW risk after overtime reconciliation" in m.value for m in xai_at.markdown)

    # 4. 5_Proof_View.py surfaces currency_mismatch instead of green compliance banner
    def _mm_get(url: str, **kwargs):
        if url.endswith("/analytics/vendors"):
            return _FakeResponse([{
                "vendor_id": 600,
                "vendor_name": "FX Mismatch Vendor",
                "has_contract": True,
                "contract_number": "UPL-0600",
                "contract_type": "uploaded",
                "effective_date": "2025-01-01",
                "expiry_date": "2025-12-31",
                "monthly_cap": 1000.0,
                "currency": "USD",
                "late_fee_pct": 0.0,
                "include_gdpr": True,
                "filename": "fx.txt",
            }])
        if url.endswith("/analytics/cost-overview"):
            return _FakeResponse({
                "totals": {"total_invoiced": 25000.0, "paid": 25000.0, "overdue": 0.0, "pending": 0.0},
                "monthly_vendor_records": [],
                "currency_mismatches": [{
                    "vendor_id": 600,
                    "vendor_name": "FX Mismatch Vendor",
                    "contract_currency": "USD",
                    "mismatched_currencies": ["INR"],
                }],
                "average_invoice_by_vendor": {},
            })
        return _mock_get(url, **kwargs)

    proof_mm = AppTest.from_file(str(PAGES_DIR / "5_Proof_View.py"), default_timeout=20)
    proof_mm.session_state["auth_token"] = "test-access-token"
    proof_mm.session_state["username"] = "admin"
    proof_mm.session_state["user_role"] = "admin"
    with patch("requests.get", side_effect=_mm_get):
        proof_mm.run()
    assert not proof_mm.exception
    assert any("Currency mismatch" in w.value for w in proof_mm.warning)
    assert not any("exceeds the cap" in s.value for s in proof_mm.success)

    # 5. 6_Upload_Audit.py clears expired auth_token on 401 cleanly
    up_at = AppTest.from_file(str(PAGES_DIR / "6_Upload_Audit.py"), default_timeout=20)
    up_at.session_state["auth_token"] = "expired-token"
    up_at.session_state["username"] = "admin"
    up_at.session_state["user_role"] = "admin"
    with patch("requests.get", side_effect=_mock_get), \
         patch("requests.post", return_value=_FakeResponse({"detail": "Expired"}, status_code=401)):
        up_at.run()
        run_btn = next(b for b in up_at.button if "Run Live 3-Agent Audit" in b.label)
        run_btn.click().run()
    assert not up_at.exception
    assert up_at.session_state["auth_token"] is None
