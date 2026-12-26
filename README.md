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

The primary workflow is an evidence-gated monthly-cap decision rather than generic RAG or static reporting. For a named vendor, Proviso retrieves the cited contractual monthly cap, aggregates that vendor's contract-valid invoices by calendar month, and reports the specific months and variance amounts that breach the term. It intentionally declines to decide—and escalates for human review—when the vendor identity is ambiguous, the scope is missing, or an alleged amendment is absent from the indexed evidence.

See [`evaluation/README.md`](evaluation/README.md) for the test protocol and calibration report.

### Engineering Finding: Similarity Is Not Vendor Identity

Retrieval calibration exposed a concrete failure mode: across four synthetic unknown-vendor probes, raw semantic retrieval returned plausible but wrong contracts and safely escalated **0/4** times. Proviso therefore binds a named contract query to an exact normalized legal-entity metadata span *before* semantic retrieval. The identity-boundary suite accepts 6/6 harmless punctuation/conjunction variants and escalates 6/6 typos, legal-suffix conflicts, DBAs, subsidiaries, partial names, and initials.

This is intentionally a precision-first policy rather than fuzzy entity resolution. A production deployment requires a governed alias registry for approved DBAs, subsidiaries, and entity renames.

### Scope and Limitations

- The 50 PDF contracts and ~10,000 invoice records are generated fixtures; results are validation observations, not business ROI or production accuracy.
- The retrieval threshold (`0.40`) is a conservative policy setting, not a calibrated probability of correctness.
- Vendor identity binding normalizes punctuation and `&`/`and`, but does not fuzzy-match typos, DBAs, subsidiaries, or renamed entities.
- Users and feedback persist in local SQLite (`data/enterprise_ledger.db`) for local runs; this is not a production identity, audit, or retention design.
- Gemini is the default LLM for open-ended interpretation. The deterministic monthly-cap calculation runs locally, while a fully offline conversational setup requires a configured Ollama model.
- The 43-case API suite and whole-ledger metrics validate against authored synthetic ground truth. Eight unmodified public SEC EDGAR Exhibit 10 filings (`data/real_contracts/`) provide a separate held-out extraction, Chroma RAG, and 3-agent scorecard check.

### Capability Evidence Boundaries

| Capability | Evidence and calculation | Current boundary |
| --- | --- | --- |
| Monthly-cap compliance | Cited monthly-cap term plus deterministic contract-valid vendor-month SQL aggregation | Supports one cap over one contract term. Multiple cited cap values, including a mid-month change, escalate rather than silently choosing or prorating a cap. |
| GDPR / data protection | Exact bound-vendor contract text checked for GDPR/data-protection language | Detects presence or absence of literal language; does not judge clause adequacy, jurisdictional coverage, or legal enforceability. |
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

`MONTHLY_CAP_PATTERN` in `backend/app/agents/legal_agent.py` supports multiple currencies (`USD`, `GBP`, `EUR`, `INR`, plus shorthand `k`/`m` multipliers) and rejects bare percentages and non-monetary limits (such as late-fee percentages or hour caps).

Unmodified public filings from US SEC EDGAR Exhibit 10 contracts (`data/real_contracts/` with filing provenance in `data/real_contracts_metadata.json`) serve as an external held-out check alongside synthetic multi-currency unit tests (`backend/tests/test_cross_domain_pipeline.py`):

```bash
# Index SEC EDGAR filings into ChromaDB (`real_contracts_validation`)
python scripts/etl_pipeline.py --real-contracts

# Seed the isolated held-out SEC SQLite ledger (`data/real_contracts_ledger.db`)
python scripts/seed_database.py --real-contracts --reset

# Evaluate single-cap recall, entity binding, GDPR, late fees, Chroma P@k, and 3-agent SEC scorecards
python evaluation/evaluate_real_contracts.py --with-chroma
```

Latest recorded runs:
- **All 50 generated vendor contracts in ChromaDB** (`evaluation/results/all-contracts-cap-20261226T083416Z.json`): **50/50 (100.0%)** exact single-cap extraction via `legal_agent`, **0** false `ambiguous_effective_dated_cap_terms` escalations.
- **Unmodified SEC EDGAR Exhibit 10 corpus — 8 filings** (`evaluation/results/real-contracts-20261226T083446Z.json`): **7/8** strict single-cap accuracy (**5/6** single-cap recall, **0** false positives), **8/8** exact entity binding, **8/8** GDPR detection, **8/8** late-fee extraction, **12/12** live Chroma RAG policy checks (**mean Precision@k = 1.0** over 684 chunks, including safe `ambiguous_effective_dated_cap_terms` conflict escalation across stepped quarterly schedules in `Applife Digital Solutions Inc.`), and **4/4** end-to-end 3-agent SEC scorecards (`legal_agent -> finance_agent -> risk_synthesizer` over `real_contracts_ledger.db`, 0 LLM calls).
- **Documented boundaries:** Stepped multi-period schedules (`Applife Digital Solutions Inc.`, `$2,777/mo Q1-Q4 -> $5,555/mo Q5-Q8`) intentionally escalate `ambiguous_effective_dated_cap_terms` rather than choosing one tier silently; partial shorthand queries missing legal suffixes (`"Factor Bioscience"`) conservatively escalate `unrecognized_vendor_identifier`; Docker/PostgreSQL SQL queries (`DATE_TRUNC` / `EXTRACT`) are validated via `sqlglot` AST and rendered `docker compose config`, while live multi-container boot requires a running Docker daemon.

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
| PDF Processing | PyMuPDF (`fitz`) + `fpdf2` |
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

# Run unit, security, identity-boundary, and risk-synthesizer tests
cd backend
python -m unittest discover -s tests -v
cd ..

# Evaluate all 50 vendor contracts in live ChromaDB via legal_agent (no LLM)
python evaluation/evaluate_all_contracts_cap.py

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

- **JWT Authentication**: `PyJWT` tokens (`type=access` enforced on protected `/query`, `/feedback`, and `/analytics/*` routes; `type=refresh` restricted to `/auth/refresh`) with mandatory Argon2 password hashing (`pwdlib`).
- **SQL Guardrails**: `sqlglot` parses single statements and permits only read-only `SELECT`/`UNION` ASTs over the `vendors` and `invoices` allow-list, backed by regex defense in depth.
- **Database Isolation**: Finance and live analytics queries execute via the PostgreSQL `readonly_agent` role in Docker or SQLite `PRAGMA query_only` locally; dashboards read authenticated API routes rather than raw data volumes.
- **Input Sanitization & Rate Limiting**: Prompt/SQL injection checks, non-blocking off-loop query execution, generic 500 error masking, and per-IP rate limiting on `/query` and `/auth/*` via SlowAPI.
- **Secret Injection**: `docker-compose.yml` requires explicit environment variables (`POSTGRES_PASSWORD`, `JWT_SECRET_KEY`), runs non-root container users, disables demo-admin auto-seeding by default, and connects to the `chromadb` service over HTTP (`/api/v2/heartbeat`).

These controls reduce risk for prototype validation; they are not a substitute for a production threat model, secret manager, or penetration test.

---

## Dashboard Pages

1. **Chat**: Natural-language query interface with inline citations, SQL, trace expanders, and `.md`/`.json` audit brief export.
2. **Risk Dashboard**: Compliance heatmap, risk distribution, and GDPR gap overview backed by authenticated live SQL/contract queries.
3. **Cost Analytics**: Live SQL spend trends, cap-vs-actual comparisons, and duplicate payment candidates.
4. **XAI Explorer**: Agent topology, indexed contract browser, query history, and feedback analytics.
5. **Proof View**: Side-by-side average-invoice baseline vs. contract-valid monthly sum, interactive **Live Agent Audit** (`RiskScorecard`), and downloadable exception memos.
6. **Upload & Audit**: Self-service PDF/TXT contract ingestion (auto-parsing term dates and caps into ChromaDB), CSV invoice loading, and live 3-agent audit workbench.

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
│   └── seed/                       # Generated CSV seed files
├── scripts/                        # Data generation & ETL
│   ├── generate_contracts.py
│   ├── generate_invoices.py
│   ├── seed_database.py
│   └── etl_pipeline.py
├── evaluation/                     # Evaluation harnesses & recorded baselines
│   ├── run_evaluation.py
│   ├── evaluate_real_contracts.py
│   ├── evaluate_cap_detection.py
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
│   │   │   ├── legal_agent.py      # RAG compliance agent
│   │   │   ├── finance_agent.py    # Text-to-SQL agent
│   │   │   └── risk_synthesizer.py # Deterministic risk scorecard node
│   │   ├── core/                   # Auth, DB, security, contract parser, rate limiting
│   │   ├── routes/                 # API endpoints (auth, query, ingest, analytics, feedback)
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
