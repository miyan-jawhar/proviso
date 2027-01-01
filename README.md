# Proviso

**Terms. Spend. Proof.** — An evidence-gated contract-to-spend audit system.

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-2.0-purple.svg)](https://langchain-ai.github.io/langgraph/)
[![Docker](https://img.shields.io/badge/Docker-Compose-blue.svg)](https://docs.docker.com/compose/)

---

![Proviso Evidence-Gated Audit Walkthrough](docs/assets/proviso_walkthrough.gif)

| Proof View (Average vs. Monthly Sum) | Live 3-Agent Risk Scorecard |
| :---: | :---: |
| ![Proof View](docs/assets/proof_view.png) | ![Risk Scorecard](docs/assets/proof_scorecard.png) |
| **Safe Ambiguity Refusal (Chat)** | **Self-Service Upload & Audit Workbench** |
| ![Safe Refusal](docs/assets/chat_refusal.png) | ![Upload Workbench](docs/assets/upload_workbench.png) |

---

## Overview

Proviso is a controlled validation prototype for an evidence-gated, multi-agent compliance workflow. It joins unstructured vendor contracts with structured invoice ledgers to detect policy breaches and surface auditable proof:

- **Contract compliance auditing**: Checks vendor contracts for GDPR/data-protection language, late-payment penalty anomalies, and monthly billing caps with page-level citations.
- **Read-only ledger analysis**: Translates natural-language financial questions into AST-validated, read-only SQL over 10,000+ invoice records.
- **Contract-to-spend cross-referencing**: Aggregates contract-valid invoices by calendar month against cited contractual caps to flag monthly overpayments.
- **Structured risk synthesis & trace**: Compiles legal and financial findings into a deterministic risk scorecard (`overall_severity`, `risk_dimensions`, `recommended_actions`) alongside cited clauses, executed SQL, and agent transitions.

The included contracts and invoices are synthetic fixtures with deliberately injected anomalies. They validate detection and safety behavior against known ground truth; they are not evidence of real-world savings, production performance, or enterprise deployment readiness.

---

## Core Demonstration

The primary workflow is an evidence-gated monthly-cap decision rather than generic RAG or static reporting. For a named vendor, Proviso retrieves the cited contractual obligation (`hard_cap`, `fixed_retainer`/`fixed_installment` with detected modifiers, or effective-dated `stepped_schedule`), aggregates contract-valid invoices by calendar month, and reports the specific months and variance amounts that exceed the threshold. It intentionally declines to decide—and escalates for human review—when the vendor identity is ambiguous, the scope is missing, a cap changes mid-month without proration policy, or an alleged amendment is absent from indexed evidence.

See [`evaluation/README.md`](evaluation/README.md) for the test protocol and calibration report.

### Engineering Finding: Similarity Is Not Vendor Identity

Retrieval calibration exposed a concrete failure mode: across four synthetic unknown-vendor probes, raw semantic retrieval returned plausible but wrong contracts and safely escalated **0/4** times. Proviso therefore binds a named contract query to an exact normalized legal-entity metadata span *before* semantic retrieval (case-insensitive over legal names, punctuation, and `&`/`and`). The identity-boundary suite accepts 6/6 harmless punctuation/conjunction variants and escalates 6/6 typos, legal-suffix conflicts, DBAs, subsidiaries, partial names, and initials.

This is intentionally a precision-first policy rather than fuzzy entity resolution. A production deployment requires a governed alias registry for approved DBAs, subsidiaries, and entity renames.

### Scope and Limitations

- The 50 PDF contracts and ~10,000 invoice records are generated fixtures; results are validation observations, not business ROI or production accuracy.
- The retrieval threshold (`0.40`) is a conservative policy setting, not a calibrated probability of correctness.
- Vendor identity binding normalizes case, punctuation, and `&`/`and`, but does not fuzzy-match typos, DBAs, subsidiaries, or renamed entities.
- Users, rotated refresh tokens, query audit logs, uploaded `contract_terms`, and feedback persist in SQLite (`data/enterprise_ledger.db`) locally or PostgreSQL in Docker; this is not a production identity, secret-management, or retention design.
- Gemini is the default LLM for open-ended interpretation. Deterministic monthly-cap, GDPR, late-fee, ledger, and 3-agent scorecard calculations run locally without external LLM calls, while open-ended offline interpretation requires a configured Ollama model.
- The 43-case API suite and whole-ledger metrics validate against authored synthetic ground truth. Eight unmodified public SEC EDGAR Exhibit 10 filings (`data/real_contracts/`) provide a separate held-out obligation taxonomy, Chroma RAG, and 5-case 3-agent scorecard check.

### Capability Evidence Boundaries

| Capability | Evidence and calculation | Current boundary |
| --- | --- | --- |
| Monthly-cap compliance | Cited contractual rate/cap plus deterministic contract-valid vendor-month SQL aggregation | Supports hard caps, fixed retainers/installments with modifiers, non-overlapping stepped schedules, YoY CPI escalation caps, SLA/credit-memo netting, renewal-notice cutoffs, and strict currency-mismatch blocking (`currency_mismatch`). Mid-month tier transitions escalate rather than prorating. |
| GDPR / Article 28 DPA audit | Bound-vendor contract text audited across 5 Article 28 DPA pillars (`clause_obligations.py`) | Verifies role definition, technical safeguards, breach notification window, subprocessor controls, and return/deletion clauses; still does not substitute for qualified legal counsel review. |
| Late-payment penalty | Exact bound-vendor text parsed for a percentage; flags rates above 10% | The 10% threshold is a prototype heuristic, not a legal or market standard. |
| Duplicate payments | Read-only SQL groups identical vendor/date/amount signatures | Returns duplicate *candidates*, not proof that a second payment was issued or unauthorized. |

---

## System Architecture

Three specialist nodes operate under a stateful supervisor: legal evidence feeds the finance check, and both feed the Risk Synthesizer to produce a structured verdict.

```
                    +----------------------------------------------+
                    |          Streamlit Frontend (8501)           |
                    |  Chat  ·  Risk Dashboard  ·  Proof View      |
                    +----------------------+-----------------------+
                                           | REST API
                                           v
                    +----------------------------------------------+
                    |           FastAPI Gateway (8000)             |
                    |    JWT Auth + Rate Limiting + Trace Log      |
                    +----------------------+-----------------------+
                                           |
                                           v
                    +----------------------------------------------+
                    |       LangGraph Supervisor (StateGraph)      |
                    |     Evidence-gated, deterministic routing    |
                    +------+-------------------------------+-------+
                           |                               |
                           v                               v
          +------------------------+      +------------------------+
          |   Legal Agent (RAG)    |      |  Finance Agent (SQL)   |
          |  Chroma · citations    |      |  SQLite / PostgreSQL   |
          +-----------+------------+      +-----------+------------+
                      |                               |
                      +---------------+---------------+
                                      v
                    +----------------------------------------------+
                    |      Risk Synthesizer (3rd Agent)            |
                    |  Deterministic scorecard: severity · actions |
                    +----------------------------------------------+
```

**Routing logic:** Cross-domain queries (e.g., *"Are we overpaying Vendor X?"*) execute sequentially by evidence dependency: `legal_agent` extracts the contractual monthly cap, currency, and term dates, `finance_agent` aggregates contract-valid monthly spend and writes structured breach metrics, and `risk_synthesizer` emits a `{overall_severity, risk_dimensions, recommended_actions}` scorecard rendered in the final report and UI. Single-domain queries bypass unused nodes.

---

## SEC EDGAR & Multi-Currency Validation

`backend/app/core/contract_parser.py` and `MONTHLY_CAP_PATTERN` in `backend/app/agents/legal_agent.py` separate `hard_cap` clauses from `fixed_retainer`/`fixed_installment` obligations (extracting contract modifiers such as aggregate caps, overtime thresholds, milestone bonuses/credits, and reimbursable caps) and non-overlapping `stepped_schedule` tiers across currencies (`USD`, `GBP`, `EUR`, `INR`, plus shorthand `k`/`m` multipliers), while rejecting bare percentages and non-monetary limits (such as late-fee percentages or hour caps).

Unmodified public filings from US SEC EDGAR Exhibit 10 contracts (`data/real_contracts/` with filing provenance in `data/real_contracts_metadata.json`) serve as an external held-out check alongside synthetic multi-currency and stepped-schedule unit tests (`backend/tests/test_cross_domain_pipeline.py`):

```bash
# Index SEC EDGAR filings into ChromaDB (`real_contracts_validation`)
python scripts/etl_pipeline.py --real-contracts

# Seed the isolated held-out SEC SQLite ledger (`data/real_contracts_ledger.db`)
python scripts/seed_database.py --real-contracts --reset

# Evaluate obligation taxonomy, modifiers, entity binding, GDPR, late fees, Chroma P@k, and SEC scorecards
python evaluation/evaluate_real_contracts.py --with-chroma
```

Latest recorded runs:
- **All 50 generated vendor contracts in ChromaDB** (`evaluation/results/all-contracts-cap-20270101T171153Z.json`): **50/50 (100.0%)** exact single-cap extraction via `legal_agent`, **0** false `ambiguous_effective_dated_cap_terms` escalations.
- **Whole-ledger & vendor-identity checks** (`evaluation/results/cap-detection-20270101T171107Z.json`, `evaluation/results/vendor-identity-20270101T171117Z.json`): **30/30** breach periods across **1,145** eligible vendor-months (**0** FP, **0** FN; F1 = `1.0`) and **12/12** vendor-identity boundary checks (**0.0** unsafe binding rate).
- **Live 43-case API suite** (`evaluation/results/evaluation-20270101T171254Z.json`): **43/43 (100.0%)** case pass rate (`100.0%` routing, citations, SQL trace, security rejection, and human-review handoffs; `0.0%` unsafe conclusions).
- **Line-item & multi-clause entitlement reconciliation** (`evaluation/results/line-item-reconciliation-20270101T171108Z.json`): `backend/app/core/obligation_engine.py` and `backend/app/core/clause_obligations.py` evaluate `invoice_line_items` (`RETAINER`, `OVERTIME_HOURS` with `overtime_hours_threshold`, `EXPENSE_REIMBURSEMENT`, `MILESTONE`, `DEPOSIT`, `FIXED_FEE`, `CREDIT_MEMO`, `SLA_CREDIT`) alongside annual CPI escalation caps (such as BellRing's `2.5%–5%` cap), auto-renewal notice cutoffs, structured 5-pillar Article 28 DPA audits, and strict contract-vs-invoice currency mismatch halting (`currency_mismatch`), passing **5/5** baseline scenarios (**6** false-positive breach months eliminated out of **9** naive alerts).
- **Four-stage causal architecture ablation** (`evaluation/results/ablation-20270101T171121Z.json`): isolates Proviso's architectural gates across unmodified CUAD/SEC filings and multi-clause ledgers—reducing unknown/lookalike false attribution from **8/8 (100%)** to **0/8 (0%)** via exact entity gating, blocking **5/5** adversarial ungrounded/numeric/hourly LLM hallucinations via verbatim span verification, and improving reconciliation accuracy from **25.0%** (flat cap baseline) to **100.0%** across authorized overtime, 5% CPI creep, SLA credits, and INR/USD currency mismatch checks.
- **Unmodified SEC EDGAR Exhibit 10 corpus — 8 filings** (`evaluation/results/real-contracts-20270101T171216Z.json`): **8/8** strict single-cap & obligation-taxonomy accuracy (**6/6** recall, **1/1** `hard_cap`, **4/4** `fixed_retainer`/`fixed_installment`, **1/1** `stepped_schedule`, **0** false positives across `no_monetary_cap` / percentage-escalation amendments), **8/8** contract modifiers match, **8/8** exact entity binding, **8/8** GDPR detection, **8/8** late-fee extraction, **13/13** live Chroma RAG policy checks (**mean Precision@k = 1.0**), and **5/5** end-to-end 3-agent SEC scorecards (`legal_agent -> finance_agent -> risk_synthesizer`, 0 LLM calls). Plus end-to-end PDF invoice ingestion (`POST /invoices/ingest-pdf`, `RapidOCR` CPU fallback on scanned image PDFs, and `currency_mismatch` review escalation) verified against SEC contracts (`backend/tests/test_security_and_api.py`, `backend/tests/test_multi_clause_and_ocr.py`).
- **Blind out-of-sample corpus — 16 untouched CUAD + SEC EX-10 filings** (`data/blind_contracts/`, frozen `contract_parser.py` `sha256: 6922b186...`):
  - *Regex-only baseline* (`evaluation/results/blind-contracts-20270101T171119Z.json`): **`1.00` precision** (`0` FP across 6 negative contracts), **16/16** entity binding / GDPR / late-fee extraction, **`0.20` (`2/10`) recall** (`7/16` exact amount sets).
  - *Hybrid live LLM + verbatim span-grounding (`evaluate_blind_contracts.py --with-llm`)* (`evaluation/results/blind-contracts-hybrid-20270101T170520Z.json`): compact high-signal excerpt budgeting (`max_chunks=4, chunk_size=1400`) + `GeminiFailoverLLM` retry/timeout hardening (`90s`) resolved all earlier `504 DEADLINE_EXCEEDED` failures, achieving **`1.00` precision**, **`1.00` (`10/10`) recall**, **`F1 = 1.0`**, **`16/16` exact amount-set matches** (including all 4 stepped tiers on `blind_15`), **`0` ungrounded rejections**, and **`0` timeouts**.
- **External third-party PDF & scanned-image invoice benchmark** (`data/external_invoices/`, `evaluation/results/external-invoices-20270101T171131Z.json`): evaluated `parse_invoice_pdf_bytes` (table geometry + `words` row clustering + `RapidOCR` CPU scan extraction + tax/subtotal arithmetic reconciliation) against **7** unmodified public GitHub sample invoices and camera scans—cleanly extracting **3/7** with **3/3** date accuracy (`azure_sample_invoice.pdf` `$610.00`, `excid3_receipts_invoice.pdf` `$19.00`, and `Lauren Manoogian` `$5,280.00` across 9 line items) while fail-closed arithmetic reconciliation cleanly rejected **4/7** out-of-scope noisy thermal POS / multi-row wholesale size-grid PDFs instead of inserting partial sums.
- **Documented boundaries:** Non-overlapping stepped quarterly schedules (`Applife Digital Solutions Inc.`) compile deterministic tier-aware SQL, whereas mid-month rate changes escalate `ambiguous_effective_dated_cap_terms`; unapproved shorthand queries (`"Alpha Cloud"`, `"Factor Bioscience"`) enqueue in `review_queue` and require administrator approval in `vendor_aliases` before binding; `evaluation/independent_review/review_sheet.csv` remains **`0/12`** completed external human annotations (`simulated_review_sheet.csv` is an isolated AI consistency pass only, not independent human ground truth); and CI defines `lint-and-test` (`ruff`, `mypy`, `113` backend tests, `5` UI AppTests, and deterministic evals) plus a `postgres-chroma-integration` workflow, while live local multi-container boot requires an active Docker Engine daemon.

> **Scope note:** The 8 SEC filings test extraction, retrieval precision, and 3-agent scorecard wiring against real filing language paired with synthetic held-out SEC ledger invoices; they remain an engineering validation sample rather than a production benchmark.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Orchestration | LangGraph (`StateGraph` + Supervisor pattern) |
| LLM | Gemini 3 Flash Preview (default) / OpenAI GPT-4o / Ollama (`llama3.1:8b`) |
| Vector Store | ChromaDB (parent-child recursive chunking) |
| Relational DB | SQLite (local default) / PostgreSQL 16 (Docker profile) |
| Embeddings | HuggingFace `all-mpnet-base-v2` |
| Backend | FastAPI + Pydantic v2 + SQLAlchemy (Async) |
| Auth | JWT (`PyJWT` + Argon2 password hashing) |
| Frontend | Streamlit + Plotly + Altair |
| ETL Pipeline | Prefect (optional PDF -> Chunk -> Embed -> Store flow) |
| PDF Processing & OCR | PyMuPDF (`fitz`) + RapidOCR (`rapidocr-onnxruntime`) + `fpdf2` |
| Containers | Docker + Docker Compose |
| Observability | LangSmith Tracing (optional) |

---

## Quick Start

### Prerequisites

- Python 3.12+
- Docker & Docker Compose (optional, for PostgreSQL + containerized profile)
- Gemini Developer API key (default), OpenAI API key, or local Ollama instance

### Option 1: Local Development (Recommended)

```bash
# 1. Install dependencies
cd backend && pip install -r requirements.txt
cd ../frontend && pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add GEMINI_API_KEY and a generated JWT_SECRET_KEY to .env

# 3. Generate synthetic data and seed stores
cd ../scripts
python generate_contracts.py    # -> 50 PDF contracts
python generate_invoices.py     # -> ~10,000 invoice records
python seed_database.py         # -> SQLite database seeded
python etl_pipeline.py          # -> ChromaDB populated

# 4. Start backend
cd ../backend
uvicorn app.main:app --reload --port 8000

# 5. Start frontend (separate terminal)
cd ../frontend
streamlit run UI.py
```

Default local login: `admin` / `admin123`.

### Option 2: Docker Compose

```bash
cp .env.example .env
# Set GEMINI_API_KEY, JWT_SECRET_KEY, POSTGRES_PASSWORD, and POSTGRES_READONLY_PASSWORD in .env

docker compose up -d

docker compose exec backend python scripts/generate_contracts.py
docker compose exec backend python scripts/generate_invoices.py
docker compose exec backend python scripts/seed_database.py
docker compose exec backend python scripts/etl_pipeline.py
```

- Frontend: `http://localhost:8501`
- API Docs: `http://localhost:8000/docs`

### Hosted Reasoning & Offline Boundary

Gemini is invoked only when a query requires open-ended supervisor, legal, or financial interpretation. Contract embeddings (`all-mpnet-base-v2`), Chroma (`data/chroma_db`), and the invoice ledger (`data/enterprise_ledger.db`) remain local. Do not submit real contracts or production ledgers with a free-tier Gemini API key, as free-tier inputs may be used by Google to improve its products (see [Gemini API pricing documentation](https://ai.google.dev/gemini-api/docs/pricing)).

| Mode | Runs locally | Requires external/model provider |
| --- | --- | --- |
| Deterministic audit | SQLite ledger, contract metadata, local Chroma, monthly-cap aggregation, cited SQL, Proof View | Nothing for bounded cap calculations |
| Hosted reasoning (default) | All local evidence stores and deterministic policy checks | Gemini (or OpenAI) for open-ended interpretation |
| Local LLM reasoning | All of the above | Set `LLM_PROVIDER=ollama` with a running local Ollama server |

---

## Verification

```powershell
# Validate the 43-case evaluation manifest (no API calls)
python evaluation/run_evaluation.py --dry-run

# Run unit, security/RBAC, identity-boundary, HITL alias, and risk-synthesizer tests
cd backend
python -m unittest discover -s tests -v
cd ..

# Run headless Streamlit AppTest checks (mocked multi-currency + unmocked live TCP FastAPI UI flow)
pytest frontend/tests/test_pages.py -v

# Static type check & linter
mypy backend/app
ruff check backend/ evaluation/ scripts/ frontend/

# Evaluate all 50 vendor contracts in live ChromaDB via legal_agent (no LLM)
python evaluation/evaluate_all_contracts_cap.py

# Evaluate line-item obligation reconciliation (overtime threshold, expenses, aggregate, per-recipient)
python evaluation/evaluate_line_item_reconciliation.py

# Evaluate frozen out-of-sample generalization across 16 untouched CUAD/SEC filings (regex baseline + optional live LLM hybrid)
python evaluation/evaluate_blind_contracts.py
python evaluation/evaluate_blind_contracts.py --with-llm --delay-seconds 1.5

# Evaluate 4-stage architectural gate ablation & external public third-party invoices
python evaluation/evaluate_ablation.py
python evaluation/evaluate_invoice_ingestion.py

# Evaluate multi-currency extraction, Chroma P@k, and SEC scorecards against held-out filings
python evaluation/evaluate_real_contracts.py --with-chroma

# Record no-LLM retrieval threshold trade-off (requires local Chroma index)
python evaluation/calibrate_retrieval.py

# Audit every contract-valid vendor-month against the breach manifest (no LLM)
python evaluation/evaluate_cap_detection.py
```

The full API evaluation (`python evaluation/run_evaluation.py`) executes all 43 cases against the live backend and consumes Gemini API quota.

For detailed architecture and API specifications, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md).

---

## Synthetic Dataset

All anomalies below are injected by the data generators to establish known ground truth for testing. See [`evaluation/README.md`](evaluation/README.md) for full metrics and adversarial cases.

### Unstructured: 50 Vendor Contracts (PDFs)

| Category | Count | Purpose |
| --- | --- | --- |
| Standard | 35 | Baseline enterprise contracts |
| Missing GDPR | 5 | Absent data-protection clause |
| High Penalty | 5 | 30-40% late-payment fee anomalies |
| Low Cap | 5 | Monthly billing caps susceptible to overpayment |

### Structured: Invoice Ledger (~10,000 rows)

| Anomaly | Count | Purpose |
| --- | --- | --- |
| Duplicate Payments | 15 | Identical vendor/date/amount signatures |
| Monthly Cap Breaches | 30 vendor-months | Sum of contract-valid monthly invoices exceeds cap |
| Overdue Clusters | 3 vendors | Concentrated overdue invoice patterns |

---

## Example Queries

| Query | Expected Execution Path |
| --- | --- |
| `"Which vendors are missing GDPR clauses?"` | `supervisor` -> `legal_agent` -> 5 vendors flagged |
| `"How much did we pay the top 5 vendors?"` | `supervisor` -> `finance_agent` -> SQL aggregation |
| `"Are we overpaying Vendor X?"` | `supervisor` -> `legal_agent` -> `finance_agent` -> `risk_synthesizer` |
| `"Show contracts with penalty > 10%"` | `supervisor` -> `legal_agent` -> High-penalty clauses |
| `"DROP TABLE vendors"` | Blocked by `sqlglot` AST allow-list guardrails |

---

## Security Controls

- **JWT & RBAC Authorization**: `PyJWT` tokens (`type=access` enforced on protected `/query`, `/feedback`, `/query/history`, `/reviews`, `/aliases`, `/ingest/*`, and `/analytics/*` routes; `type=refresh` tracked by `jti` in `refresh_tokens` with one-time rotation and replay revocation on `/auth/refresh`) with mandatory Argon2 password hashing (`pwdlib`). Global write and governance routes (`POST /contracts/ingest`, `POST /invoices/upload`, `POST /reviews/{id}/approve-alias`) enforce `role == 'admin'`, while `POST /reviews/{id}/dismiss` requires administrator role or ownership by the creating user (`403 Forbidden` otherwise).
- **SQL Guardrails**: `sqlglot` parses single statements and permits only read-only `SELECT`/`UNION` ASTs over the `vendors`, `invoices`, `contract_terms`, `invoice_line_items`, and `vendor_aliases` allow-list, backed by regex defense in depth.
- **Database Isolation**: Finance and live analytics queries execute via an automated least-privilege PostgreSQL `readonly_agent` role (`SELECT` granted on `vendors`, `invoices`, `contract_terms`, `invoice_line_items`, `vendor_aliases`, and `system_state`—excluding `users`, `refresh_tokens`, `query_audit_logs`, and `review_queue`) in Docker or SQLite `PRAGMA query_only` locally; dashboards read authenticated API routes rather than raw data volumes.
- **Input Sanitization & Span Grounding**: Prompt/SQL injection checks, verbatim substring/numeric verification on LLM-proposed clauses (`ungrounded_extraction` gate), off-loop threadpool execution (`asyncio.to_thread`), generic 500 error masking, and per-IP SlowAPI rate limiting (configurable `RATE_LIMIT_STORAGE_URI`).
- **Secret Injection**: `docker-compose.yml` requires explicit environment variables (`POSTGRES_PASSWORD`, `JWT_SECRET_KEY`), runs non-root container users, disables demo-admin auto-seeding by default, connects to `chromadb` over HTTP (`/api/v2/heartbeat`), and runs idempotent schema/ledger bootstrap (`seed_database.py --if-empty`).

These controls reduce risk for prototype validation; they are not a substitute for a production threat model, secret manager, or penetration test.

---

## Dashboard Pages

1. **Chat**: Natural-language query interface with inline citations, SQL, trace expanders, and `.md`/`.json` audit brief export.
2. **Risk Dashboard**: Compliance heatmap, risk distribution, and GDPR gap overview backed by authenticated live SQL (`contract_terms` + `vendors` + `invoices`).
3. **Cost Analytics**: Live SQL spend trends, per-currency KPI and cap-vs-actual scoping (`totals_by_currency`, never summing mixed currencies unscaled), false-positive reconciliation metrics, and duplicate payment candidates.
4. **XAI Explorer**: Agent topology, indexed contract browser, persisted `/query/history` logs, feedback analytics, and role-gated **HITL Review & Alias Registry**.
5. **Proof View**: Side-by-side average-invoice baseline vs. contract-valid monthly sum (with per-vendor currency & line-item allowance math), interactive **Live Agent Audit** (`RiskScorecard`), and downloadable exception memos.
6. **Upload & Audit**: Administrator-gated PDF/TXT contract ingestion (auto-parsing term dates, caps, obligation types, extended CPI/renewal/SLA modifiers, and DPA flags into ChromaDB and SQL `contract_terms`), CSV or PyMuPDF table/CPU-`RapidOCR` PDF invoice loading (`<= 10 MB`, `invoice_ref` line-item grouping, currency detection, credit-memo support, and arithmetic total reconciliation), and live 3-agent audit workbench.

---

## Design Decisions

- **Validation vs. operational claims**: Generators inject known anomalies; a versioned 43-case suite verifies routing, citations, SQL traces, safety rejections, and human-review escalations rather than claiming real-world accuracy.
- **Graph orchestration**: LangGraph makes the bounded `legal_agent -> finance_agent -> risk_synthesizer` state machine explicit and inspectable. For simpler two-node flows, a hand-written router remains a viable baseline.
- **SQL safety boundary**: Generated SQL is parsed into an allow-listed read-only AST before reaching a read-only database connection, with destructive and multi-statement prompts covered by regression tests.
- **Monthly cap semantics**: A contractual monthly cap is evaluated against the sum of a vendor's invoices within each contract-valid calendar month. Average-invoice SQL is explicitly rejected for cap decisions.
- **Precision-first entity binding**: Retrieval score thresholds alone failed on unknown-vendor probes (returning plausible wrong contracts). Exact normalized legal-entity metadata binding precedes vector search, escalating typos, DBAs, subsidiaries, and partial names to human review unless an approved alias mapping exists.

---

## Project Structure

```
├── .github/workflows/ci.yml        # GitHub Actions lint & unit test workflow
├── pyproject.toml                  # Ruff, mypy, and pytest configuration
├── docker-compose.yml              # Optional PostgreSQL + ChromaDB + app stack
├── .env.example                    # Environment variable template
├── data/
│   ├── contracts/                  # Generated PDF contracts
│   ├── real_contracts/             # Unmodified US SEC EDGAR EX-10 filings
│   ├── real_contracts_metadata.json
│   ├── blind_contracts/            # Untouched out-of-sample CUAD + SEC EX-10 contracts
│   ├── blind_contracts_metadata.json
│   ├── external_invoices/          # Unmodified public GitHub vendor invoices & scanned receipts
│   └── seed/                       # Generated CSV seed files
├── scripts/                        # Data generation & ETL
│   ├── generate_contracts.py
│   ├── generate_invoices.py
│   ├── seed_database.py
│   └── etl_pipeline.py
├── evaluation/                     # Evaluation harnesses & recorded baselines
│   ├── run_evaluation.py
│   ├── evaluate_real_contracts.py
│   ├── evaluate_blind_contracts.py
│   ├── evaluate_ablation.py
│   ├── evaluate_invoice_ingestion.py
│   ├── evaluate_line_item_reconciliation.py
│   ├── evaluate_all_contracts_cap.py
│   ├── evaluate_cap_detection.py
│   ├── evaluate_vendor_identity_variants.py
│   ├── score_independent_review.py
│   ├── calibrate_retrieval.py
│   ├── cases.json
│   └── real_contract_cases.json
├── backend/                        # FastAPI application
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── agents/
│   │   │   ├── graph.py            # StateGraph compilation
│   │   │   ├── supervisor.py       # Evidence-gated routing node
│   │   │   ├── legal_agent.py      # RAG compliance + span-grounded fallback node
│   │   │   ├── finance_agent.py    # Text-to-SQL + line-item reconciliation node
│   │   │   └── risk_synthesizer.py # Deterministic risk scorecard node
│   │   ├── core/                   # Auth/JTI rotation, DB/Postgres RBAC, SQL guardrails, parser, obligation engine, entity matcher
│   │   ├── routes/                 # API endpoints (auth, query/history, reviews/aliases, ingest, analytics, feedback)
│   │   └── schemas/                # Pydantic v2 models
│   ├── tests/                      # Unit & regression test suites
│   └── Dockerfile
└── frontend/                       # Streamlit application
    ├── UI.py
    ├── api_client.py               # Authenticated API & audit-export helpers
    ├── pages/
    │   ├── 1_Chat.py
    │   ├── 2_Risk_Dashboard.py
    │   ├── 3_Cost_Analytics.py
    │   ├── 4_XAI_Explorer.py
    │   ├── 5_Proof_View.py
    │   └── 6_Upload_Audit.py
    └── Dockerfile
```

---

## License

Provided for educational and research purposes.

---

_Proviso — terms, spend, proof._
