"""Pydantic v2 Schemas — Auth, Query, Feedback."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ── Auth Schemas ───────────────────────────────────────────────────
class UserRegister(BaseModel):
    username: str = Field(..., min_length=3, max_length=100)
    password: str = Field(..., min_length=6, max_length=200)
    full_name: Optional[str] = None

    @field_validator("username")
    @classmethod
    def _validate_username_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("username must contain at least 3 non-whitespace characters")
        return cleaned

class UserLogin(BaseModel):
    username: str
    password: str

class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    role: str = "analyst"

class TokenRefresh(BaseModel):
    refresh_token: str

class UserInfo(BaseModel):
    username: str
    full_name: Optional[str]
    role: str


# ── Query Schemas ──────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000,
                       description="Natural language query")

class SourceCitation(BaseModel):
    filename: str = ""
    page_number: int | str = ""
    vendor_name: str = ""
    clause: str = ""
    relevance_rank: int = 0
    relevance_score: float | None = None


class ReviewEscalation(BaseModel):
    status: Literal["human_review_required"]
    agent: str
    reason_code: str
    reason: str
    confidence: float | None = None
    confidence_threshold: float | None = None
    recommended_action: str
    blocking: bool = True

class RiskScorecard(BaseModel):
    overall_severity: str = "UNKNOWN"
    risk_dimensions: list[dict] = []
    recommended_actions: list[str] = []
    evidence_summary: dict = {}
    synthesis_method: str = "deterministic"


class QueryResponse(BaseModel):
    answer: str
    cited_sources: list[SourceCitation] = []
    sql_queries: list[str] = []
    agent_trace: list[dict] = []
    iterations: int = 0
    error_log: list[str] = []
    review_escalations: list[ReviewEscalation] = []
    risk_scorecard: Optional[RiskScorecard] = None
    audit_id: Optional[int] = None


# ── Feedback Schemas ───────────────────────────────────────────────
class FeedbackCreate(BaseModel):
    query_text: str
    response_text: str
    rating: int = Field(..., ge=1, le=5)
    comment: Optional[str] = None

class FeedbackResponse(BaseModel):
    feedback_id: int
    message: str = "Feedback recorded successfully"


# ── Dashboard / Analytics Schemas ──────────────────────────────────
class VendorRiskSummary(BaseModel):
    vendor_id: int
    vendor_name: str
    country: str
    risk_tier: str
    total_invoices: int = 0
    total_amount: float = 0.0
    overdue_count: int = 0

class ComplianceMetrics(BaseModel):
    total_contracts: int
    gdpr_compliant: int
    gdpr_missing: int
    high_penalty_count: int
    compliance_rate: float

class CostAnomaly(BaseModel):
    vendor_name: str
    contract_cap: float
    actual_amount: float
    overpayment: float
    period: str


class ContractIngestResponse(BaseModel):
    vendor_id: int
    vendor_name: str
    filename: str
    pages_extracted: int
    chunks_indexed: int
    effective_date: Optional[str] = None
    expiry_date: Optional[str] = None
    extracted_caps: list[dict] = []
    has_stepped_or_conflicting_caps: bool = False


class InvoiceUploadResponse(BaseModel):
    inserted_invoices: int
    inserted_line_items: int = 0
    vendors_updated: list[str] = []


# ── HITL Review & Governed Alias Schemas ───────────────────────────
class ApproveAliasRequest(BaseModel):
    alias_name: Optional[str] = Field(default=None, max_length=255)
    canonical_vendor_id: int
    evidence_note: str = Field(..., min_length=3, max_length=1000)
    rerun_query: bool = True


class DismissReviewRequest(BaseModel):
    resolution_note: str = Field(..., min_length=3, max_length=1000)


class VendorAliasRecord(BaseModel):
    alias_id: int
    alias_display: str
    canonical_vendor_id: int
    canonical_vendor_name: str
    evidence_note: str
    approved_by: str
    created_at: str


class ReviewQueueItem(BaseModel):
    review_id: int
    username: str
    query_text: str
    reason_code: str
    reason: str
    candidate_identifier: Optional[str] = None
    status: str
    resolution_note: Optional[str] = None
    resolved_by: Optional[str] = None
    resolved_audit_id: Optional[int] = None
    created_at: str
    resolved_at: Optional[str] = None
