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


def _run_authenticated_page(page_path: Path):
    at = AppTest.from_file(str(page_path), default_timeout=20)
    at.session_state["auth_token"] = "test-access-token"
    at.session_state["username"] = "admin"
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

    cost_at = _run_authenticated_page(PAGES_DIR / "3_Cost_Analytics.py")
    metric_pairs = {m.label: m.value for m in cost_at.metric}
    assert metric_pairs.get("False Positives Prevented") == "1"
    assert metric_pairs.get("Total Invoiced", "").startswith("$")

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
