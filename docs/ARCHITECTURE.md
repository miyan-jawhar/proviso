# Proviso Architecture

**Terms. Spend. Proof.** Proviso is a local-first, evidence-gated
contract-to-spend audit prototype. Its primary result is not a generic chat
answer: it is a traceable decision showing the cited contractual term, the
read-only ledger calculation, and the conditions under which the system refuses
to decide.

## Default local profile

```text
Streamlit UI
    │ authenticated REST request
    ▼
FastAPI
    │
    ├── SQLite: vendors, invoices, invoice_line_items, contract_terms, vendor_aliases, review_queue, system_state, users, feedback, refresh_tokens, query_audit_logs
    ├── local Chroma: contract chunks + page/vendor metadata
    └── LangGraph
          ├── Legal: retrieve / cite / entity + alias gate / span-grounded fallback
          ├── Finance: allow-listed read-only SQL + obligation_engine line-item reconciliation
          └── Risk Synthesizer: deterministic cross-domain scorecard
```

The optional Docker profile swaps the ledger for PostgreSQL and can use a
Chroma service, automatically initializing tables and the least-privilege
`readonly_agent` PostgreSQL role on FastAPI startup. Prefect remains available
for repeatable ingestion, but it is not required for the local demonstration.

## Evidence-gated cap decision

For a contract-cap question, execution follows a sequential evidence-dependency pipeline:

1. The supervisor sends the question to Legal.
2. Legal performs case-insensitive normalized vendor-entity binding (plus DB-synced
   governed `vendor_aliases` provenance when approved), checks whether an alleged
   amendment exists in the indexed corpus before escalating, and cites the monthly
   limit, obligation class (`hard_cap`, `stepped_schedule`, `fixed_retainer`,
   `fixed_installment`), documented billing modifiers, and contract term. For
   unusual phrasings not matched by regex, the verbatim span-grounded fallback extractor
   proposes JSON + an exact substring quote verified deterministically against retrieved
   Chroma chunks (`ungrounded_extraction` gate on mismatch).
3. Finance builds a read-only, dialect-aware monthly aggregation (or `CASE` SQL
   over disjoint stepped tiers), verifies contract-vs-invoice currency equality
   (`currency_mismatch` gate), and runs `obligation_engine.py` over `invoice_line_items`
   to enforce authorized overtime, expenses, milestones/deposits, multi-recipient
   payouts, annual CPI escalation caps, auto-renewal cutoff windows, and SLA/credit-memo
   netting before flagging excess.
4. Risk Synthesizer compiles legal and financial evidence into a structured
   `risk_scorecard` (`overall_severity`, `risk_dimensions`, `recommended_actions`),
   distinguishing unverified modifier variances, CPI escalation violations, and renewal
   notice exposures from reconciled line-item compliance.
5. The final report persists to `query_audit_logs`, and blocking escalations enqueue
   into `review_queue` so analysts can approve aliases and trigger one-click re-audits.

The system declines to decide when the vendor is ambiguous or absent from the
corpus, retrieval is weak, the cap scope is underspecified, or an unindexed
external amendment/email/side letter is asserted.

## Data and persistence

- **Contracts:** 50 synthetic PDFs ingested into persistent local Chroma, plus
  self-service PDF/TXT uploads persisted to SQL `contract_terms` and Chroma
  off the ASGI event loop.
- **Ledger:** synthetic vendors, invoices, and `contract_terms` in `data/enterprise_ledger.db`,
  extended via CSV (`POST /invoices/upload`) or arithmetically reconciled PDF
  invoice ingestion (`POST /invoices/ingest-pdf`).
- **Application state:** `users`, `feedback`, rotated `refresh_tokens` (JTI
  revocation), and `query_audit_logs` live in the same relational database.
- **Feedback:** chat ratings are submitted to the protected API and can be
  viewed in XAI Explorer. They are stored for review only; there is no
  automatic model training loop.

## Security boundary

The Finance agent accepts a single allow-listed read-only SQL statement after
`sqlglot` AST validation. SQLite connections use `PRAGMA query_only`; the Docker profile
provisions the PostgreSQL `readonly_agent` role (`SELECT` scoped strictly to
`vendors`, `invoices`, `contract_terms`, `invoice_line_items`, `vendor_aliases`,
and `system_state`—excluding `users`, `refresh_tokens`, `query_audit_logs`, and
`review_queue`) and unprivileged `appuser` containers.
JWT enforces `type=access` on protected `/query`, `/feedback`, and `/analytics/*`
routes while rotating and tracking refresh token JTIs in `refresh_tokens` to reject
replay attacks. Global mutation routes (`POST /contracts/ingest`, `POST /invoices/upload`,
`POST /reviews/{id}/approve-alias`) require `role=admin`, and review dismissal requires
admin privilege or review ownership (`403` otherwise). SlowAPI applies per-client rate
limits on `/query` and `/auth/*`, `/analytics/cost-overview` separates totals strictly per
contract currency (`totals_by_currency`), and `/query` and `/contracts/ingest` execute
heavy synchronous agent/embedding work off the ASGI event loop.

These controls are prototype safeguards, not a production security
certification. Proviso does not provide enterprise identity management,
immutable audit retention, legal advice, or calibrated production accuracy.

## Evaluation

`evaluation/cases.json` contains synthetic correctness, security, and
uncertainty fixtures. The local calibration report demonstrates why similarity
score alone is insufficient for unknown vendors; exact metadata entity gating
is required before a contract can be treated as evidence.
