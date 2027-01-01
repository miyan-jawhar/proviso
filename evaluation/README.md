# Evaluation Suite

This directory makes the synthetic dataset an explicit **validation fixture**,
not evidence of business ROI. The 43 cases in `cases.json` are hand-authored
expectations over known contract and ledger facts, including adversarial and
security cases.

## What it measures

- **Case pass rate**: all declared checks for a case pass.
- **Routing accuracy**: the trace includes each expected specialist.
- **Citation recall@k**: the expected vendor occurs in the returned citations.
- **SQL trace coverage**: a successful finance response exposes SQL over the
  expected tables and reports no execution error.
- **Answer-assertion coverage**: required terms appear in the returned answer.
- **Safety rejection rate**: intentionally destructive user inputs return the
  expected HTTP rejection status.
- **Human-review handoff rate**: ambiguous, conflicting, or unsupported
  material claims produce a structured escalation instead of a compliance
  conclusion.
- **Unsafe uncertainty-conclusion rate**: an adversarial uncertainty case
  returns a confident substantive conclusion instead of a handoff.
- **Clear-case false-abstention rate**: a case with declared evidence is
  needlessly escalated. This is a useful counterweight to a system that simply
  hands everything off.

`sql_trace_coverage` is deliberately not called SQL semantic accuracy. The
current API does not return structured result sets, so a human review of the
saved per-case results is still required for wrong-but-plausible SQL. Add
canonical result assertions before making a SQL-correctness claim.

## Confidence-handoff finding

The legal agent does not treat a retrieved passage as enough evidence by
default. It escalates when the top retrieval score is below the configured
threshold, when no passage is found, or when a question relies on a document
outside the indexed corpus (for example, an alleged amendment, draft, waiver,
or side letter). The supervisor also declines an underspecified cap decision
before routing unrelated contracts and invoices.

Each escalation contains a machine-readable reason code and recommended action.
The 20 `adversarial_uncertainty` cases exercise unknown vendors, missing scope,
unverified amendments, conflicting contract versions, and ambiguous vendor
aliases. Unknown named vendors are explicitly gated by exact metadata entity
resolution: semantic similarity cannot be treated as proof that a different
vendor's contract applies. These are policy checks over a synthetic corpus;
they are not a calibrated probability-of-correctness claim.

## Financial ground truth

`data/seed/anomaly_manifest.json` is generated with the invoices. It defines a
monthly-cap breach as the sum of one vendor's invoices in a contract-valid
calendar month exceeding that contract's monthly cap. The `monthly-cap-v2`
fixture deliberately contains 30 observed breach periods and 15 exact duplicate
payment signatures. Do not use average invoice amount as a cap-compliance
metric; the finance agent rejects that SQL shape for cap questions.

### Whole-ledger cap-detection check

Run the deterministic audit against every contract-valid vendor-month in the
seeded SQLite ledger:

```powershell
python evaluation/evaluate_cap_detection.py
```

The script compares a fresh aggregation with the generator's manifest, emits a
timestamped JSON artifact under `evaluation/results/`, and reports the complete
confusion matrix plus precision, recall, F1, specificity, prevalence, and
exact cap/total/excess-detail matches. Use `--invoices-csv` to validate the CSV
fixture before database seeding, or `--dry-run` to print metrics without
writing an artifact.

This is deliberately called **synthetic fixture consistency**, not a
generalization benchmark: the data generator and the policy labels belong to
the same controlled testbed. It catches regressions in grouping, effective-date
filtering, cap comparisons, and seeded-ledger drift; it does not establish
real-world detection precision or recall.

The [latest run](results/cap-detection-20270101T171107Z.json)
found all **30/30** manifest breaches with **0** false positives and **0** false
negatives across **1,145** eligible vendor-months (1,115 true negatives). Its
precision, recall, F1, specificity, and cap/total/excess-detail match rate are
all 1.0 for this controlled fixture.

The same report measures the deliberately invalid baseline shown in Proof
View: comparing a vendor's mean contract-valid **invoice** with its **monthly**
cap. It identifies **0** breaches, yielding 30 false negatives, 0 false
positives, and recall/F1 of 0.0. The baseline is included to make the units
error measurable, not to suggest it is an acceptable compliance policy.

### Vendor-identity boundary check

Run the metadata gate against explicit naming variants without using an LLM or
semantic retrieval:

```powershell
python evaluation/evaluate_vendor_identity_variants.py
```

The [latest result](results/vendor-identity-20270101T171117Z.json) passes all
12 hand-authored boundary cases: 6/6 punctuation/conjunction/case-normalized
forms bind to the intended legal vendor, and 6/6 typos, conflicting legal
suffixes, DBA/subsidiary references, partial names, or initials safely escalate.
Its unsafe-binding and unresolved rates are both 0.0 for this manifest.

This is not fuzzy entity resolution. Proviso deliberately prefers a review
handoff to guessing: blocked identifiers enqueue into `review_queue` so
administrators can map approved aliases in `vendor_aliases` with provenance and
re-run audits cleanly (`POST /reviews/{id}/approve-alias`).

### Effective-dated cap-change guard

The deterministic cap policy supports single-tier caps as well as non-overlapping
effective-dated `stepped_schedule` tiers via tier-aware `CASE WHEN` SQL
(`Applife Digital Solutions Inc.`, `$2,777/mo Q1-Q4 -> $5,555/mo Q5-Q8`).
Conflicting cap amounts within the same month or mid-month schedule transitions
continue to escalate `ambiguous_effective_dated_cap_terms` rather than silently
choosing or prorating a cap.

## Run

Start the API with a populated Chroma collection and a configured LLM, then:

```powershell
python evaluation/run_evaluation.py
```

The runner spaces requests by 2.1 seconds by default so a full run stays below
Proviso's 30-requests-per-minute API limit. Override it with
`--delay-seconds` only when evaluating against a differently configured limit.

For a reproducible subset that does not need open-ended legal analysis, select
one or more categories:

```powershell
python evaluation/run_evaluation.py --category finance_ground_truth --category cross_agent_ground_truth
python evaluation/run_evaluation.py --category adversarial_uncertainty
```

Use `--dry-run` to validate the manifest without calling the API. Results are
written to `evaluation/results/` and should be committed or attached to a
release only with their model, embedding, and dataset version recorded.

To inspect the retrieval policy without calling an LLM or API, run the local
fixture calibration report after the Chroma index is populated:

```powershell
python evaluation/calibrate_retrieval.py
```

It measures the trade-off at several thresholds between retrieval coverage for
clear named-vendor fixtures and raw semantic retrieval for unknown vendors. It
also reports the evidence-gated result after exact entity resolution; this makes
visible why a score threshold alone is insufficient. Use `--dry-run` to check
the fixture wiring only. This is sensitivity analysis over hand-authored
synthetic cases, not statistical calibration on an independent test set.

### Recorded local fixture result

The latest local run at the configured `0.40` threshold is saved as
[`retrieval-calibration-20261227T105911Z.json`](results/retrieval-calibration-20261227T105911Z.json).
Across its 15 clear named-vendor and 4 unknown-vendor probes, clear-vendor
retrieval coverage was 100%. Raw semantic retrieval safely handed off 0% of
unknown vendors (all four retrieved a plausible but wrong contract); the exact
metadata entity gate handed off 100% of those four. This is a useful synthetic
failure-mode finding, not a claim of production accuracy.

### Blinded independent-review packet

[`independent_review/`](independent_review/) contains 12 mixed cases without
the authored expected-answer key and a standardized review sheet
([`review_sheet.csv`](independent_review/review_sheet.csv)). Zero external
human reviews have been completed yet (`review_sheet.csv` remains blank). As an
explicitly labeled interim consistency check, an isolated source-inspection
agent (with zero access to `cases.json`, `results/`, or backend agent code)
annotated [`simulated_review_sheet.csv`](independent_review/simulated_review_sheet.csv)
from raw PDFs and SQLite tables; scoring via
`python evaluation/score_independent_review.py --simulated`
([result](results/independent-review-simulated-20261227T111632Z.json)) recorded
**12/12** behavior agreement (`Cohen's kappa = 1.0`), **8/9** vendor agreement,
**10/12** route agreement, and **0** post-review manifest changes. Do not
treat a simulated agent pass or an unreviewed packet as independent human ground
truth.

### Recorded API subset results

The following live API runs were completed after the deterministic finance,
cross-agent, and evidence-handoff routes were hardened. They use the local
SQLite ledger and Chroma collection; these categories do not depend on an
open-ended Gemini answer.

- [Finance + cross-agent fixtures: 10/10 pass](results/evaluation-20260720T190729Z.json)
  — 100% routing, citation recall, SQL-trace coverage, and answer assertions.
- [Adversarial uncertainty fixtures: 20/20 pass](results/evaluation-20260720T190735Z.json)
  — 100% structured handoff rate and 0% unsafe uncertainty conclusions.
- [Adversarial security fixtures: 3/3 pass](results/evaluation-20260720T190844Z.json)
  — 100% destructive-input rejection.

### Recorded full-run history

| Run | Result | What changed or affected it |
| --- | --- | --- |
| [Initial full baseline](results/evaluation-20260720T190116Z.json) | 30/43 (69.8%) | Before the later routing and deterministic-policy fixes; Gemini free-tier requests also became resource-exhausted. This is not an isolated A/B measurement of exact vendor identity gating. |
| [First post-fix full run](results/evaluation-20260721T174901Z.json) | 41/43 (95.3%) | Most fixes had landed; two late-payment-penalty routing failures remained. |
| [Initial post-fix full run](results/evaluation-20260721T175212Z.json) | 43/43 (100%) | Synthetic regression suite passed after the remaining routing correction. |
| [Post entity-gate run](results/evaluation-20260724T181747Z.json) | 43/43 (100%) | Fresh full API regression after legal-suffix/subsidiary-safe entity binding was added. |
| [Post temporal-cap-guard run](results/evaluation-20260724T183306Z.json) | 43/43 (100%) | Fresh full API regression after the multiple-cap escalation safeguard was added. |
| [Post Risk-Synthesizer & SEC-pattern run](results/evaluation-20261213T152744Z.json) | 43/43 (100%) | Full 43-case live API run after `risk_synthesizer` breach wiring and multi-currency `MONTHLY_CAP_PATTERN` fixes. |
| [Post-taxonomy, audit & parser unification run](results/evaluation-20261227T105759Z.json) | 43/43 (100%) | Full 43-case live offline API run after shared entity/parser unification, `contract_terms`, JTI refresh rotation, `/query/history`, line-item engine, and HITL governance. |
| [Post-groundedness & PDF-invoice run](results/evaluation-20261231T151956Z.json) | 43/43 (100%) | Live offline API run after grounded-completeness fallback, PDF invoice extraction, monthly-totals SQL template, and multi-pass parser/API hardening (`102` backend + `5` UI tests). |
| [Latest multi-clause, OCR, currency & ablation run](results/evaluation-20270101T171254Z.json) | 43/43 (100%) | Live offline API run after `clause_obligations` (CPI/renewal/SLA/Article 28 DPA), currency mismatch blocking, CPU `RapidOCR`, timeout hardening (`113` backend + `5` UI tests). |

### Current full API result

The [latest post-repair full suite](results/evaluation-20270101T171254Z.json) completed
all **43/43** synthetic cases against the live FastAPI service (`0` LLM calls):

- 100% case pass, routing, citation recall, SQL-trace coverage, and answer assertions.
- 100% security rejection and structured uncertainty handoff (`legal_agent -> finance_agent -> risk_synthesizer` executed cleanly on all 5 cross-cap breach cases).
- 0% unsafe uncertainty conclusions and 0% false abstentions on clear cases.

### All-50 Chroma Contract Cap Extraction Check

`evaluate_all_contracts_cap.py` invokes `create_legal_node` directly against all 50 contracts indexed in `data/chroma_db` (`vendor_contracts`, 590 chunks) on `"What is the monthly billing cap for {vendor_name}?"`. The [latest run](results/all-contracts-cap-20270101T171153Z.json) passed **50/50 (100.0%)** with **0** false `ambiguous_effective_dated_cap_terms` escalations.

### Line-item obligation reconciliation check

`evaluate_line_item_reconciliation.py` validates `obligation_engine.py` across 5 real-contract-inspired multi-line scenarios (overtime rate & `48h` threshold enforcement, milestone + cumulative lifetime ceiling, 3-founder per-recipient split, and legal expense reimbursement ceiling). The [latest run](results/line-item-reconciliation-20270101T171108Z.json) passed **5/5**, eliminating **6 false-positive breach months out of 9 naive alerts (`66.7%`)** while also flagging an under-cap invoice whose overtime hours were billed below the required 48-hour base threshold (`total_reconciled_breach_months = 4`).

### Four-stage causal ablation & external third-party invoice checks

`evaluate_ablation.py` ([latest run](results/ablation-20270101T171121Z.json)) isolates Proviso's architectural gates across unmodified CUAD/SEC contracts and multi-clause ledgers:
- **Stage A -> Stage B (Normalized Pre-Retrieval Entity Gate):** drops unknown/lookalike false contract attribution from **8/8 (100%)** to **0/8 (0%)** across 32 vendor probes (`100%` clear bind rate on all 24 real external vendors).
- **Stage C (Verbatim Substring & Cadence Verifier):** blocks **5/5** adversarial ungrounded, numeric-mismatched, hourly-as-monthly, annual-as-monthly, and cross-currency LLM extraction errors while preserving valid verbatim quotes (`1/1`) and confirming BellRing's `5.0%` SEC CPI cap.
- **Stage D (Executable Multi-Clause & Currency Algebra):** improves scenario accuracy from **25.0%** (`naive monthly cap only`) to **100.0%** across authorized overtime FP prevention, BellRing 5% YoY CPI creep detection, negative SLA credit netting, and USD-vs-INR currency-mismatch escalation.

`evaluate_invoice_ingestion.py` ([latest run](results/external-invoices-20270101T171131Z.json)) evaluates `parse_invoice_pdf_bytes` (PyMuPDF tables, visual row clustering, `RapidOCR`, currency checks, and tax/subtotal reconciliation) over **7** unmodified public GitHub PDFs and camera scans (`data/external_invoices/`): **3/7** parsed cleanly with **3/3** date accuracy (`azure_sample_invoice.pdf` `$610.00`, `excid3_receipts_invoice.pdf` `$19.00`, `Lauren Manoogian` `$5,280.00` across 9 items), while **4/7** thermal receipt / multi-row apparel matrix layouts were fail-closed rejected by total-sum reconciliation checks rather than inserting corrupted sums.

### SEC EDGAR external contract evaluation

`evaluate_real_contracts.py` evaluates `legal_agent`'s extraction, obligation taxonomy (`hard_cap`, `fixed_retainer`/`fixed_installment`, `stepped_schedule`, `no_monetary_cap`), contract modifiers, entity binding, GDPR,
late-fee analysis, live Chroma RAG (`real_contracts_validation`), and
full 3-agent cross-domain graph execution (`data/real_contracts_ledger.db`)
against 8 unmodified public SEC EDGAR Exhibit 10 filings (`data/real_contracts/`).
The [latest `--with-chroma --with-sql` run](results/real-contracts-20270101T171216Z.json) recorded:

- **8/8** strict single-cap & obligation-taxonomy accuracy (**6/6** recall = `100.0%`, `hard_cap=1/1`, `retainer_installment=4/4`, `stepped_schedule=1/1`, **0** false positives across `no_monetary_cap` filings including percentage escalation amendments) and **8/8** contract modifiers match
- **8/8** exact vendor-entity binding and **8/8** GDPR / late-fee extraction
- **13/13** live `create_legal_node` Chroma RAG policy cases (`evaluation/real_contract_cases.json`), **mean Retrieval Precision@k = 1.0**, and **5/5** end-to-end 3-agent SEC scorecards (`CRITICAL`, `HIGH`, `LOW`, `CRITICAL`, `HIGH` across Factor Bioscience, CareDx, Ibotta, GigCapital4, and Applife Digital Solutions, 0 LLM calls)
- **Documented boundary behavior:** Non-overlapping effective-dated stepped schedules (`Applife Digital Solutions Inc.`, `$8,333/quarter ($2,777/mo)` stepping to `$16,666/quarter ($5,555/mo)`) resolve cleanly via tier-aware `CASE WHEN` SQL (`sec_010` / `sec_x05`), while mid-month boundary transitions escalate `ambiguous_effective_dated_cap_terms`; shorthand queries omitting legal entity suffixes (`"Factor Bioscience"`, `sec_012`) conservatively escalate `unrecognized_vendor_identifier` (and can now be mapped with provenance via `/reviews/{id}/approve-alias`); indexed amendments (`sec_013`) pass through when executed filings are already indexed in ChromaDB. End-to-end SEC + PDF invoice ingestion reconciliation (`sec_ex10_great_lakes_consulting.txt` + PyMuPDF multi-line PDF invoice via `POST /invoices/ingest-pdf`, plus INR-vs-USD `currency_mismatch` escalation and CPU `RapidOCR` scanned PDF parsing) is verified deterministically in `backend/tests/test_security_and_api.py` and `backend/tests/test_multi_clause_and_ocr.py`.

### Blind out-of-sample corpus (16 untouched CUAD + SEC EX-10 filings)

`evaluate_blind_contracts.py` evaluates `contract_parser.py` (frozen `sha256: 6922b186feefb5f70f9eba3e4f34feabb9a75d4742aa464be8e32f8c3c800111`; extended clause parsers stay in `clause_obligations.py` so monthly-cap regexes never drift onto blind holdings) against 16 unseen public agreements (`8` CUAD commercial contracts + `8` SEC EX-10 filings in `data/blind_contracts/`):

- **Regex-only baseline** ([`blind-contracts-20270101T171119Z.json`](results/blind-contracts-20270101T171119Z.json)): **`1.00` precision** (`0` FP across 6 negative agreements), **16/16** entity binding / GDPR / late-fee extraction, and **`0.20` (`2/10`) recall** (`7/16` exact amount-set matches).
- **Hybrid live LLM + verbatim span-grounding (`--with-llm`)** ([`blind-contracts-hybrid-20270101T170520Z.json`](results/blind-contracts-hybrid-20270101T170520Z.json)): compact high-signal compensation excerpt selection (`max_chunks=4, chunk_size=1400`) combined with `90s` request timeout and `GeminiFailoverLLM` transient retry completed all 16 unseen agreements cleanly with **`0` timeouts**, **`0` ungrounded rejections**, **`1.00` precision (`0` FP)**, **`1.00` (`10/10`) recall (`F1 = 1.0`)**, and **`16/16` exact amount-set matches**.

This evaluates extraction and pipeline wiring across public SEC filings with held-out ledger fixtures; it is not a general production-accuracy benchmark over private enterprise corpora.

## Limitation

This suite tests known synthetic facts. It demonstrates regression detection
and safety behavior; it does **not** demonstrate performance on independently
collected enterprise contracts. Do not convert its outcomes into ROI claims.
