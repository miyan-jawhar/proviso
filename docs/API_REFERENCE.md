# Proviso API Reference

Local API base URL: `http://127.0.0.1:8000`.

## Authentication

### `POST /auth/register`

Creates a durable user in local SQLite and returns access and refresh JWTs.

```json
{"username":"analyst","password":"a-secure-password","full_name":"Analyst Name"}
```

### `POST /auth/login`

Returns access and refresh JWTs plus the caller's resolved `role`.

```json
{"username":"admin","password":"admin123"}
```

### `POST /auth/refresh`

Rotates a refresh token (`type=refresh`, unique `jti`) once for a new access/refresh pair. Replaying an already-consumed refresh token returns `401` and revokes active refresh tokens for that user. Refresh tokens are rejected as Bearer credentials on protected endpoints.

```json
{"refresh_token":"<refresh-token>"}
```

Auth routes (`/auth/register`, `/auth/login`, `/auth/refresh`) are rate-limited (`AUTH_RATE_LIMIT_PER_MINUTE`, default `15/minute`). Use the access token (`type=access`) on protected endpoints:

### `POST /auth/demo-session`

Available strictly when `SEED_DEMO_ADMIN=true` (`403 Forbidden` otherwise). Issues a 15-minute `analyst` access token for local sandbox evaluation without embedding static passwords in client HTML.

```text
Authorization: Bearer <access-token>
```

## Analysis

### `POST /query`

Protected endpoint for a contract, finance, or cross-domain request.

```json
{"query":"Are we overpaying Mcclain Miller and Henderson based on their contract terms?"}
```

The response contains:

- `answer`: evidence-bounded analysis or a human-review handoff.
- `cited_sources`: document filename, page, vendor, clause, and relevance.
- `sql_queries`: read-only statements actually executed.
- `agent_trace`: supervisor/legal/finance/risk-synthesizer transitions.
- `risk_scorecard`: structured `RiskScorecard` (`overall_severity`, `risk_dimensions`,
  `recommended_actions`, `evidence_summary`, `synthesis_method`) when synthesized.
- `review_escalations`: structured reason, recommended action, and optional
  retrieval confidence when Proviso declines a conclusion.
- `audit_id`: durable database record ID in `query_audit_logs`.

### `GET /query/history?limit=50`

Protected endpoint returning persisted audit traces, SQL queries, cited sources,
escalations, and scorecards for the caller (`admin` sees all records, max `limit=200`).

The route limits queries to 2,000 characters and applies per-client rate
limiting. SQL-like destructive input is rejected before agent execution.

## Feedback

### `POST /feedback`

Protected endpoint that stores a 1–5 rating in SQLite.

```json
{
  "query_text":"Did the monthly total breach the cap?",
  "response_text":"The cited contract cap was exceeded.",
  "rating":5,
  "comment":"Clear trace."
}
```

### `GET /feedback?limit=100`

Returns the caller's feedback records. An administrator can view all records.
The maximum limit is 500.

## Self-Service Ingestion endpoints (administrator role required)

Requires a valid `admin` access token (`403 Forbidden` for `analyst` users):

- `POST /contracts/ingest`: multipart PDF or TXT upload (`<= 10 MB`), parses term dates, obligation classes (`hard_cap`, `stepped_schedule`, `fixed_retainer`, `fixed_installment`), extended CPI escalation / renewal notice / SLA modifiers, and structured GDPR/late-fee terms, embeds chunks into ChromaDB off the event loop, and persists `vendors` + `contract_terms` rows in SQL so `/analytics/*` and `Proof View` reflect uploaded contracts immediately.
- `POST /invoices/upload`: multipart CSV upload (`<= 10 MB`, required `vendor_name`, `invoice_date`, `amount_due`, `payment_status`; optional `currency`, `invoice_ref`/`invoice_number` for consolidating multi-line CSV items under one parent `invoices` row, plus `category`, `quantity`, `unit_rate`, `recipient_name`; negative/credit values permitted for `CREDIT_MEMO` and `SLA_CREDIT`) validating schema and dates before inserting `invoices` and `invoice_line_items` into the SQL ledger.
- `POST /invoices/ingest-pdf`: multipart PDF invoice upload (`<= 10 MB`), extracts header metadata (`vendor_name`, `invoice_ref`, `invoice_date`, `payment_status`, `currency`) and structured line items via PyMuPDF table/row geometry or CPU `RapidOCR` for scanned image PDFs (`app/core/invoice_parser.py`), enforces single-currency consistency and arithmetic subtotal/tax/total reconciliation before insertion (`400` on mismatch), and inserts parent `invoices` + `invoice_line_items`.

## Governance & HITL Alias endpoints (protected)

- `GET /reviews?status=OPEN&limit=50`: lists escalated queries recorded in `review_queue` (`admin` sees all; `analyst` sees own reviews).
- `GET /aliases`: returns approved mappings in `vendor_aliases` with `evidence_note` and `approved_by` provenance.
- `POST /reviews/{review_id}/approve-alias`: **administrator-only** (`403` for `analyst`); binds an alias to a canonical `vendor_id`, bumps SQL `inventory_version` across workers, marks the review resolved, and optionally re-runs the queued query automatically (`resolved_audit_id`, `rerun_result`).
- `POST /reviews/{review_id}/dismiss`: requires `admin` or ownership by the creating user (`403` otherwise); dismisses an open review escalation with an audit note.

## Analytics endpoints (protected)

All `/analytics/*` endpoints require a valid access token (`Authorization: Bearer <access-token>`) and read SQL `vendors`, `invoices`, and `contract_terms` records (with matching-name fallback to `contracts_metadata.json` for legacy seeded DBs):

- `GET /analytics/vendors`: per-vendor spend totals, invoice counts, overdue counts, currency, obligation type, and contract risk attributes.
- `GET /analytics/compliance`: GDPR coverage and high-penalty contract counts.
- `GET /analytics/anomalies`: flagged contracts (high penalties, missing GDPR, low monthly caps).
- `GET /analytics/cost-overview`: SQL-aggregated spend totals broken out per currency (`totals_by_currency`, `monthly_status_series_by_currency`, `is_mixed_currency` so `INR` and `USD` sums are never mixed unscaled), vendor-month cap breaches (including stepped schedules and line-item reconciliation), duplicate payment candidates, and recent invoice sample.

## System endpoints

- `GET /health`: service, version, and status.  It also returns a credential-free
  `operating_mode` object: whether hosted or local open-ended reasoning is
  configured and whether the local deterministic cap-audit inputs are present.
  An Ollama configuration is not reported as service-verified, because this
  lightweight health endpoint does not make a network call to the model server.
- `GET /docs`: interactive OpenAPI documentation.
- `GET /redoc`: ReDoc API view.

## Error behavior

- `401`: missing, expired, or invalid JWT.
- `409`: duplicate username during registration.
- `422`: invalid request payload.
- `429`: rate limit exceeded.
- `500`: unavailable model/vector/database dependency or another internal
  error. Do not treat a `500` as a compliance conclusion.
