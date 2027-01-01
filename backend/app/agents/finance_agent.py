"""
Finance Agent (Text-to-SQL)
============================
Financial analyst agent with read-only SQL access to PostgreSQL.
Converts natural language to SQL, executes safely, and returns results.
Features: SQL guardrails, self-correction loop, query logging for XAI.
"""

import ast
import json
import logging
import re
from datetime import date

from langchain_community.utilities import SQLDatabase
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import NullPool

from app.agents.llm_utils import response_text
from app.agents.review import build_review_escalation
from app.agents.state import AgentState
from app.core.contract_parser import has_unresolved_cap_conflict, is_mid_month_boundary
from app.core.entity_matching import is_monthly_cap_question as _is_monthly_cap_question
from app.core.entity_matching import vendor_name_profile as _vendor_name_profile
from app.core.obligation_engine import reconcile_contract_ledger
from app.core.persistence import table_has_column as _table_has_column
from app.core.security import SQLValidationError, validate_sql_query

logger = logging.getLogger("proviso.finance_agent")

# Blocked SQL keywords (case-insensitive)
BLOCKED_KEYWORDS = re.compile(
    r'\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|EXEC|EXECUTE)\b',
    re.IGNORECASE
)

FINANCE_SYSTEM_PROMPT = """You are an Enterprise Financial Analyst AI.
You have read-only access to a vendor invoice and payment database.

DATABASE SCHEMA:
================
Table: vendors
  - vendor_id (INTEGER, PRIMARY KEY)
  - vendor_name (VARCHAR)
  - country (VARCHAR)
  - risk_tier (VARCHAR) — values: LOW, MEDIUM, HIGH, CRITICAL

Table: invoices
  - invoice_id (INTEGER, PRIMARY KEY)
  - vendor_id (INTEGER, FOREIGN KEY -> vendors.vendor_id)
  - invoice_date (DATE)
  - amount_due (FLOAT)
  - payment_status (VARCHAR) — values: PAID, PENDING, OVERDUE

IMPORTANT RULES:
1. ONLY generate SELECT queries. Never generate DROP, DELETE, UPDATE, INSERT, or any DDL.
2. Always use JOINs when the query involves vendor names (the invoices table only has vendor_id).
3. Format monetary amounts clearly (e.g., "INR 5,00,000").
4. When asked about overpayments, compare actual amounts against any contract cap provided in context.
5. Be precise with date filters — the data spans the last 24 months.

RESPONSE FORMAT:
Provide your response as:
SQL_QUERY: [The exact SQL query you want to execute]
ANALYSIS: [Your interpretation of the results]
"""

MAX_SQL_RETRIES = 3

MONTHLY_CAP_POLICY = """

MONTHLY CAP-COMPLIANCE POLICY:
- A contract monthly cap applies to the SUM of one vendor's invoices in each calendar month.
- For a cap-compliance query, NEVER use AVG(amount_due), a single average invoice,
  or a whole-period total. Group by vendor and calendar month and return the
  month, monthly sum, supplied cap, and excess.
- Use only CONTRACT CAP EVIDENCE supplied from cited legal retrieval. If it is
  absent or ambiguous, do not invent a cap; the task must be escalated.
- Include only invoices in the supplied contract effective term and use the
  database dialect for calendar-month grouping.
- Do not prorate or choose between multiple cap values. If the cited evidence
  contains an effective-dated cap change, escalate for an approved schedule and
  month-splitting policy.
"""


def create_finance_node(llm, db_url: str):
    """Create the Finance Agent node with SQL database access."""

    # PostgreSQL uses the dedicated readonly_agent role. SQLite is used for
    # local development, so every connection is additionally put in query-only
    # mode before SQLDatabase can execute agent-generated statements.
    from typing import Any

    engine_options: dict[str, Any] = {"pool_pre_ping": True}
    # A local SQLite file is embedded in-process; do not leave pooled DB-API
    # connections around between agent calls. PostgreSQL retains normal pooling.
    if db_url.startswith("sqlite"):
        engine_options["poolclass"] = NullPool
    engine = create_engine(db_url, **engine_options)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _set_sqlite_query_only(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA query_only = ON")
            cursor.close()

    db = SQLDatabase(engine=engine)

    def finance_node(state: AgentState) -> dict:
        """Finance Agent: converts NL to SQL, executes, analyzes results."""
        messages = state.get("messages", [])
        context = state.get("context_data", {})

        # Extract query
        query = _extract_query(messages)
        if not query:
            return _empty_response("No query found for financial analysis.")

        # Build prompt with legal findings and cited structured cap evidence.
        context_sections = []
        if "legal_findings" in context:
            context_sections.append(f"CONTEXT FROM LEGAL REVIEW:\n{context['legal_findings']}")
        contract_cap_terms = _select_query_cap_terms(
            context.get("contract_cap_terms", []), query
        )
        cap_question = _is_monthly_cap_question(query)
        if cap_question and not contract_cap_terms:
            return _review_response(
                state,
                reason=(
                    "No cited monthly contract-cap evidence was available for a cap-compliance "
                    "calculation, so the finance agent cannot select an authoritative threshold."
                ),
                attempted_queries=[],
                reason_code="missing_contract_cap_evidence",
                recommended_action=(
                    "Retrieve the executed contract's monthly cap and effective term before "
                    "comparing ledger activity."
                ),
            )
        if cap_question and _has_conflicting_monthly_cap_values(contract_cap_terms, query=query):
            return _review_response(
                state,
                reason=(
                    "Cited legal evidence contains multiple monthly cap values for the same "
                    "vendor. The deterministic finance policy cannot select one or prorate a "
                    "month without an authoritative effective-dated schedule."
                ),
                attempted_queries=[],
                reason_code="ambiguous_effective_dated_cap_terms",
                recommended_action=(
                    "Provide the executed amendment or an approved effective-dated cap schedule, "
                    "including the policy for a month in which the cap changes."
                ),
            )
        if contract_cap_terms:
            context_sections.append(
                "CONTRACT CAP EVIDENCE (cited contract terms):\n"
                f"{json.dumps(contract_cap_terms, indent=2)}"
            )
        context_info = "\n\n" + "\n\n".join(context_sections) if context_sections else ""

        # A cited monthly cap is a fixed policy computation, not an open-ended
        # text-to-SQL task. Build its SELECT statement deterministically from
        # the legal evidence and the live database dialect. This makes the
        # high-stakes result reproducible and prevents a model from switching
        # between PostgreSQL and SQLite date syntax.
        if cap_question:
            return _monthly_cap_response(
                state=state,
                context=context,
                db=db,
                dialect=db.dialect,
                contract_cap_terms=contract_cap_terms,
                engine=engine,
            )

        # Standard audit metrics are deterministic read-only calculations.
        # Keeping these templates local avoids turning simple, auditable ledger
        # questions into an availability dependency on a free-tier model. More
        # open-ended financial questions still use the LLM flow below.
        db_vendor_names = _load_db_vendor_names(engine)
        standard_metric = _build_standard_metric_query(
            query, db.dialect, vendor_names=db_vendor_names
        )
        if standard_metric:
            return _standard_metric_response(
                state=state,
                context=context,
                db=db,
                sql_query=standard_metric["sql_query"],
                vendor_name=standard_metric["vendor_name"],
                finding_label=standard_metric["finding_label"],
            )

        # Get database schema info
        try:
            table_info = db.get_table_info()
        except Exception:
            table_info = "(Schema info unavailable)"

        # Generate SQL with self-correction loop
        sql_query = None
        results = None
        executed_queries = []
        last_error = None

        for attempt in range(MAX_SQL_RETRIES):
            # Build messages for SQL generation
            gen_messages = [
                SystemMessage(content=FINANCE_SYSTEM_PROMPT + MONTHLY_CAP_POLICY),
                HumanMessage(content=(
                    f"USER QUERY: {query}{context_info}\n\n"
                    f"DATABASE DIALECT: {db.dialect}\n"
                    "Use syntax that is valid for this exact dialect.\n\n"
                    f"LIVE TABLE INFO:\n{table_info}\n\n"
                    f"Generate a SELECT query to answer this question."
                )),
            ]

            # If previous attempt failed, include the error
            if last_error:
                gen_messages.append(HumanMessage(content=(
                    f"The previous SQL query failed with this error:\n"
                    f"Query: {sql_query}\n"
                    f"Error: {last_error}\n\n"
                    f"Please fix the query and try again."
                )))

            try:
                response = llm.invoke(gen_messages)
                content = response_text(response)

                # Extract SQL from response
                sql_query = _extract_sql(content)
                if not sql_query:
                    last_error = "Could not extract a valid SQL query from LLM response."
                    continue

                if cap_question and not _is_monthly_cap_sql(sql_query, contract_cap_terms):
                    last_error = (
                        "A monthly-cap calculation must group SUM(amount_due) by calendar month, "
                        "use a cited cap value, and must not use AVG(amount_due)."
                    )
                    executed_queries.append(f"/* REJECTED: MONTHLY CAP POLICY */ {sql_query}")
                    continue

                # Guardrail: block destructive SQL
                if BLOCKED_KEYWORDS.search(sql_query):
                    return _empty_response(
                        "SECURITY VIOLATION: Attempted to execute a destructive SQL command. "
                        "Only SELECT queries are permitted."
                    )

                try:
                    validate_sql_query(sql_query, dialect=db.dialect)
                except SQLValidationError as exc:
                    return _empty_response(
                        f"SECURITY VIOLATION: Generated SQL was rejected: {exc}"
                    )

                # Execute query
                results = db.run(sql_query)
                executed_queries.append(sql_query)
                last_error = None
                break  # Success

            except Exception as e:
                last_error = str(e)
                if sql_query:
                    executed_queries.append(f"/* FAILED */ {sql_query}")
                continue

        # Generate analysis of results
        if results is not None and last_error is None:
            analysis_messages = [
                SystemMessage(content=(
                    "You are a financial analyst. Interpret the following SQL query results "
                    "and provide a clear, business-friendly analysis. Highlight any anomalies."
                )),
                HumanMessage(content=(
                    f"ORIGINAL QUESTION: {query}\n\n"
                    f"SQL QUERY:\n{sql_query}\n\n"
                    f"RESULTS:\n{results}\n\n"
                    f"Provide your analysis."
                )),
            ]
            try:
                analysis_response = llm.invoke(analysis_messages)
                analysis = response_text(analysis_response)
            except Exception as e:
                analysis = f"Query results:\n{results}\n\n(Analysis generation failed: {e})"
        else:
            return _review_response(
                state,
                reason=(
                    f"Unable to execute a read-only financial query after {MAX_SQL_RETRIES} attempts. "
                    f"Last error: {last_error}"
                ),
                attempted_queries=executed_queries,
            )

        # Update context
        updated_context = dict(context)
        updated_context["finance_findings"] = analysis
        updated_context["sql_results"] = str(results)[:2000] if results else None

        return {
            "messages": [{"role": "finance_agent", "content": analysis}],
            "context_data": updated_context,
            "cited_sources": [],
            "sql_queries": executed_queries,
            "error_log": [last_error] if last_error else [],
            "review_escalations": [],
            "next_node": "supervisor",
            "final_report": "",
            "iteration_count": state.get("iteration_count", 0),
        }

    return finance_node


def _has_mid_month_invoice_split(engine, cap_term: dict) -> str | None:
    """Return YYYY-MM if any invoice falls inside a calendar month split by stepped tiers."""
    tiers = cap_term.get("tiers") or []
    if len(tiers) <= 1 or engine is None:
        return None
    vendor_name = cap_term["vendor_name"]
    split_months: set[str] = set()
    eff = cap_term["effective_date"]
    exp = cap_term["expiry_date"]
    for idx in range(len(tiers) - 1):
        prev_end = tiers[idx][3]
        next_start = tiers[idx + 1][2]
        if is_mid_month_boundary(prev_end, is_start=False, contract_end=exp):
            split_months.add(prev_end[:7])
        if is_mid_month_boundary(next_start, is_start=True, contract_start=eff):
            split_months.add(next_start[:7])
    if not split_months:
        return None
    try:
        is_sqlite = engine.dialect.name == "sqlite"
        eff_param = str(eff)[:10] if is_sqlite else date.fromisoformat(str(eff)[:10])
        exp_param = str(exp)[:10] if is_sqlite else date.fromisoformat(str(exp)[:10])
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT DISTINCT i.invoice_date "
                    "FROM invoices AS i JOIN vendors AS v ON v.vendor_id = i.vendor_id "
                    "WHERE v.vendor_name = :vendor_name AND i.invoice_date BETWEEN :eff AND :exp"
                ),
                {"vendor_name": vendor_name, "eff": eff_param, "exp": exp_param},
            ).fetchall()
        for row in rows:
            ym = str(row[0])[:7]
            if ym in split_months:
                return ym
    except Exception as exc:
        logger.warning("Mid-month split check failed for '%s': %s", vendor_name, exc)
        return None
    return None


def _find_invoice_currency_mismatch(engine, dialect: str, cap_term: dict) -> list[str]:
    """Return mismatched ISO currency codes between vendor invoices and contract currency."""
    contract_currency = str(cap_term.get("currency") or "").strip().upper()
    if engine is None or not contract_currency:
        return []
    vendor_name = cap_term["vendor_name"]
    eff = cap_term["effective_date"]
    exp = cap_term["expiry_date"]
    is_sqlite = dialect == "sqlite"
    try:
        eff_param = str(eff)[:10] if is_sqlite else date.fromisoformat(str(eff)[:10])
        exp_param = str(exp)[:10] if is_sqlite else date.fromisoformat(str(exp)[:10])
        with engine.connect() as conn:
            if not _table_has_column(conn, dialect, "invoices", "currency"):
                return []
            rows = conn.execute(
                text(
                    "SELECT DISTINCT UPPER(TRIM(i.currency)) "
                    "FROM invoices AS i "
                    "JOIN vendors AS v ON v.vendor_id = i.vendor_id "
                    "WHERE v.vendor_name = :vname "
                    "AND i.invoice_date BETWEEN :eff AND :exp "
                    "AND i.currency IS NOT NULL AND TRIM(i.currency) != ''"
                ),
                {"vname": vendor_name, "eff": eff_param, "exp": exp_param},
            ).fetchall()
            return sorted({str(r[0]) for r in rows if r and r[0] and str(r[0]) != contract_currency})
    except Exception:
        return []


def _run_line_item_reconciliation(engine, dialect: str, cap_term: dict) -> tuple[str, dict, str] | None:
    """Execute read-only invoice_line_items (and aggregate-cap) reconciliation when applicable."""
    if engine is None:
        return None
    vendor_name = cap_term["vendor_name"]
    eff = cap_term["effective_date"]
    exp = cap_term["expiry_date"]
    vendor_sql = vendor_name.replace("'", "''")
    has_agg_cap = (cap_term.get("contract_modifiers") or {}).get("aggregate_cap") is not None
    line_sql = (
        "SELECT li.invoice_id, li.vendor_id, li.invoice_date, li.category, "
        "li.quantity, li.unit_rate, li.amount, li.recipient_name "
        "FROM invoice_line_items AS li "
        "JOIN vendors AS v ON v.vendor_id = li.vendor_id "
        f"WHERE v.vendor_name = '{vendor_sql}' "
        f"AND li.invoice_date BETWEEN '{eff}' AND '{exp}' "
        "ORDER BY li.invoice_date, li.line_id"
    )
    inv_sql = (
        "SELECT i.invoice_id, i.vendor_id, i.invoice_date, i.amount_due "
        "FROM invoices AS i "
        "JOIN vendors AS v ON v.vendor_id = i.vendor_id "
        f"WHERE v.vendor_name = '{vendor_sql}' "
        f"AND i.invoice_date BETWEEN '{eff}' AND '{exp}' "
        "ORDER BY i.invoice_date, i.invoice_id"
    )
    try:
        validate_sql_query(line_sql, dialect=dialect)
        validate_sql_query(inv_sql, dialect=dialect)
        is_sqlite = dialect == "sqlite"
        eff_param = str(eff)[:10] if is_sqlite else date.fromisoformat(str(eff)[:10])
        exp_param = str(exp)[:10] if is_sqlite else date.fromisoformat(str(exp)[:10])
        with engine.connect() as conn:
            has_li_curr = _table_has_column(conn, dialect, "invoice_line_items", "currency")
            has_inv_curr = _table_has_column(conn, dialect, "invoices", "currency")
            li_curr_sel = ", li.currency" if has_li_curr else ""
            inv_curr_sel = ", i.currency" if has_inv_curr else ""
            try:
                line_rows = [
                    dict(r)
                    for r in conn.execute(
                        text(f"""
                            SELECT li.invoice_id, li.vendor_id, li.invoice_date, li.category,
                                   li.quantity, li.unit_rate, li.amount{li_curr_sel}, li.recipient_name
                            FROM invoice_line_items AS li
                            JOIN vendors AS v ON v.vendor_id = li.vendor_id
                            WHERE v.vendor_name = :vname
                              AND li.invoice_date BETWEEN :eff AND :exp
                            ORDER BY li.invoice_date, li.line_id
                        """),
                        {"vname": vendor_name, "eff": eff_param, "exp": exp_param},
                    ).mappings().all()
                ]
            except Exception:
                line_rows = []
            if not line_rows and not has_agg_cap:
                return None
            inv_rows = [
                dict(r)
                for r in conn.execute(
                    text(f"""
                        SELECT i.invoice_id, i.vendor_id, i.invoice_date, i.amount_due{inv_curr_sel}
                        FROM invoices AS i
                        JOIN vendors AS v ON v.vendor_id = i.vendor_id
                        WHERE v.vendor_name = :vname
                          AND i.invoice_date BETWEEN :eff AND :exp
                        ORDER BY i.invoice_date, i.invoice_id
                    """),
                    {"vname": vendor_name, "eff": eff_param, "exp": exp_param},
                ).mappings().all()
            ]
    except Exception as exc:
        logger.warning("Line-item reconciliation skipped for '%s': %s", vendor_name, exc)
        return None

    trace_sql = line_sql if line_rows else inv_sql

    contract_spec = {
        "vendor_name": vendor_name,
        "effective_date": eff,
        "expiry_date": exp,
        "monthly_cap": cap_term["monthly_cap_inr"],
        "currency": cap_term.get("currency", ""),
        "obligation_type": cap_term.get("obligation_type", "hard_cap"),
        "contract_modifiers": cap_term.get("contract_modifiers") or {},
        "cap_tiers": [
            {"monthly_cap": amt, "period_start": ps, "period_end": pe}
            for _v, amt, ps, pe in (cap_term.get("tiers") or [])
        ],
    }
    recon = reconcile_contract_ledger(contract_spec, inv_rows, line_rows)
    if recon.get("currency_mismatch"):
        return "CURRENCY_MISMATCH", recon, trace_sql
    records = recon["monthly_records"]
    breach_rows = [r for r in records if r["is_breach"]]
    currency = cap_term.get("currency", "INR")
    ob_type = cap_term.get("obligation_type", "hard_cap")
    fp_eliminated = recon["false_positives_eliminated"]
    cpi_breach_months = int(recon.get("cpi_breach_months") or 0)
    renewal_cutoff_alerts = list(recon.get("renewal_cutoff_alerts") or [])

    breach_months = [r["month"] for r in breach_rows]
    excesses = [float(r["reconciled_excess"]) for r in breach_rows]
    allowances = [float(r["authorized_allowance"]) for r in breach_rows]
    max_excess = round(max(excesses), 2) if excesses else 0.0
    total_excess = round(sum(excesses), 2) if excesses else 0.0
    ratio_values = [
        r["reconciled_excess"] / r["authorized_allowance"]
        for r in breach_rows
        if r["authorized_allowance"] > 0
    ]
    max_ratio = round(max(ratio_values, default=0.0), 4)
    worst_allow = allowances[excesses.index(max(excesses))] if excesses else cap_term["monthly_cap_inr"]

    cap_breach_result = {
        "vendor_name": vendor_name,
        "monthly_cap": worst_allow,
        "currency": currency,
        "obligation_type": ob_type,
        "contract_modifiers": cap_term.get("contract_modifiers") or {},
        "breach_months": breach_months,
        "max_excess_amount": max_excess,
        "total_excess_amount": total_excess,
        "max_breach_ratio": max_ratio,
        "reconciled": True,
        "naive_breach_months": recon["naive_breach_months"],
        "false_positives_eliminated": fp_eliminated,
        "aggregate_breach": recon["aggregate_breach"],
        "cpi_breach_months": cpi_breach_months,
        "renewal_cutoff_alerts": renewal_cutoff_alerts,
    }

    if breach_rows:
        conclusion = (
            f"BREACH (line-item reconciled): {len(breach_rows)} calendar month(s) exceeded "
            f"authorized contract allowances ({fp_eliminated} naive flat-rate alert(s) cleared cleanly)."
        )
        risk_level = "HIGH"
    elif fp_eliminated > 0:
        conclusion = (
            f"AUTHORIZED VARIANCE: 0 true breach month(s); {fp_eliminated} month(s) exceeded flat base "
            f"rate but reconciled cleanly to 0 excess via documented line-item contract allowances."
        )
        risk_level = "LOW"
    else:
        conclusion = "NO BREACH FOUND: all line items reconciled within contractual monthly allowances."
        risk_level = "LOW"

    detail_summary = [
        (r["month"], r["gross_invoiced"], r["authorized_allowance"], r["reconciled_excess"], r["notes"])
        for r in records
    ]
    analysis = (
        "FINDINGS:\n"
        f"- Vendor: {vendor_name}\n"
        f"- Cited monthly limit / rate ({ob_type}): {currency} {cap_term['monthly_cap_inr']:,}\n"
        f"- Contract term evaluated: {eff} to {exp}\n"
        f"- {conclusion}\n"
        f"- Line-item reconciliation detail: {detail_summary}\n"
        f"RISK_LEVEL: {risk_level}"
    )
    return analysis, cap_breach_result, trace_sql


def _monthly_cap_response(
    *,
    state: AgentState,
    context: dict,
    db: SQLDatabase,
    dialect: str,
    contract_cap_terms: list[dict],
    engine=None,
) -> dict:
    """Execute a cited contract-cap calculation without model-generated SQL."""
    try:
        sql_query, cap_term = _build_monthly_cap_sql(contract_cap_terms, dialect)
        split_month = _has_mid_month_invoice_split(engine, cap_term)
        if split_month:
            return _review_response(
                state,
                reason=(
                    f"Invoices exist in {split_month}, where the stepped schedule changes caps mid-month. "
                    "Proviso cannot prorate a split month without an approved allocation policy."
                ),
                attempted_queries=[],
                reason_code="ambiguous_effective_dated_cap_terms",
                recommended_action=(
                    "Supply an approved month-splitting or daily proration policy for mid-month cap transitions."
                ),
            )
        mismatched = _find_invoice_currency_mismatch(engine, dialect, cap_term)
        if mismatched:
            return _review_response(
                state,
                reason=(
                    f"Invoice currency {mismatched} does not match contract cap currency "
                    f"{cap_term.get('currency', 'INR')}. Proviso refuses cross-currency cap math without FX terms."
                ),
                attempted_queries=[],
                reason_code="currency_mismatch",
                recommended_action=(
                    "Re-upload invoices with matching contract currency or supply documented FX conversion rates."
                ),
            )
        validate_sql_query(sql_query, dialect=dialect)
        recon_outcome = _run_line_item_reconciliation(engine, dialect, cap_term)
        if recon_outcome is not None:
            if recon_outcome[0] == "CURRENCY_MISMATCH":
                recon_info = recon_outcome[1]
                return _review_response(
                    state,
                    reason=(
                        f"Invoice/line-item currency {recon_info.get('mismatched_currencies')} does not match "
                        f"contract currency {recon_info.get('contract_currency')}."
                    ),
                    attempted_queries=[recon_outcome[2]],
                    reason_code="currency_mismatch",
                    recommended_action=(
                        "Verify currency denominations on uploaded invoices against the contract currency before compliance math."
                    ),
                )
            analysis, cap_breach_result, line_sql = recon_outcome
            executed_queries = [sql_query, line_sql]
            sql_res_preview = str(cap_breach_result)[:2000]
        else:
            results = db.run(sql_query)
            analysis, cap_breach_result = _format_monthly_cap_analysis(results, cap_term)
            executed_queries = [sql_query]
            sql_res_preview = str(results)[:2000]
    except (SQLValidationError, ValueError, Exception) as exc:
        return _review_response(
            state,
            reason=(
                "Unable to execute the deterministic read-only monthly-cap calculation. "
                f"Error: {exc}"
            ),
            attempted_queries=[],
            reason_code="monthly_cap_calculation_unavailable",
            recommended_action=(
                "Have a financial reviewer validate the contract term, vendor identity, "
                "and local ledger availability before making a payment conclusion."
            ),
        )

    updated_context = dict(context)
    updated_context["finance_findings"] = analysis
    updated_context["sql_results"] = sql_res_preview
    updated_context["cap_breach_result"] = cap_breach_result

    return {
        "messages": [{"role": "finance_agent", "content": analysis}],
        "context_data": updated_context,
        "cited_sources": [],
        "sql_queries": executed_queries,
        "error_log": [],
        "review_escalations": [],
        "next_node": "supervisor",
        "final_report": "",
        "iteration_count": state.get("iteration_count", 0),
    }


def _load_db_vendor_names(engine) -> list[str]:
    """Load canonical vendor names from the read-only vendors table."""
    try:
        with engine.connect() as conn:
            rows = conn.execute(text("SELECT vendor_name FROM vendors")).fetchall()
        return [str(row[0]) for row in rows if row[0]]
    except Exception:
        return []


def _resolve_db_vendor_name(candidate: str, vendor_names: list[str] | None) -> str:
    """Resolve harmless punctuation or &/and variants against DB vendor names."""
    if not vendor_names or candidate in vendor_names:
        return candidate
    candidate_profile = _vendor_name_profile(candidate)
    if not candidate_profile[0]:
        return candidate
    matches = [name for name in vendor_names if _vendor_name_profile(name) == candidate_profile]
    return matches[0] if len(matches) == 1 else candidate


def _build_standard_metric_query(
    query: str, dialect: str, *, vendor_names: list[str] | None = None
) -> dict | None:
    """Build allow-listed SQL for common one-vendor ledger audit questions."""
    normalized = query.lower()
    vendor_name = None
    sql_query = None
    finding_label = None

    spend_match = re.search(
        r"\b(?:invoice|spend(?:\s+with)?|pay|paid)\s+(?:for\s+)?(.+?)\s+in\s+(\d{4})\b",
        query,
        re.IGNORECASE,
    )
    if ("how much" in normalized or "total" in normalized) and spend_match:
        vendor_name, year = spend_match.groups()
        year_predicate = (
            f"CAST(strftime('%Y', i.invoice_date) AS INTEGER) = {int(year)}"
            if dialect == "sqlite"
            else f"EXTRACT(YEAR FROM i.invoice_date) = {int(year)}"
        )
        finding_label = f"Total invoiced amount in {year}"
        sql_query = (
            "SELECT v.vendor_name, SUM(i.amount_due) AS total_invoiced "
            "FROM invoices AS i JOIN vendors AS v ON v.vendor_id = i.vendor_id "
            f"WHERE v.vendor_name = {{vendor_literal}} AND {year_predicate} "
            "GROUP BY v.vendor_name"
        )

    overdue_count_match = re.search(
        r"\boverdue\s+invoices?.*?\b(?:belong\s+to|for)\s+(.+?)[?.]?$",
        query,
        re.IGNORECASE,
    )
    if sql_query is None and overdue_count_match and "how many" in normalized:
        vendor_name = overdue_count_match.group(1)
        finding_label = "Overdue invoice count"
        sql_query = (
            "SELECT v.vendor_name, COUNT(*) AS overdue_invoice_count "
            "FROM invoices AS i JOIN vendors AS v ON v.vendor_id = i.vendor_id "
            "WHERE v.vendor_name = {vendor_literal} AND i.payment_status = 'OVERDUE' "
            "GROUP BY v.vendor_name"
        )

    overdue_amount_match = re.search(
        r"\btotal\s+overdue\s+amount\s+for\s+(.+?)[?.]?$",
        query,
        re.IGNORECASE,
    )
    if sql_query is None and overdue_amount_match:
        vendor_name = overdue_amount_match.group(1)
        finding_label = "Total overdue amount"
        sql_query = (
            "SELECT v.vendor_name, SUM(i.amount_due) AS total_overdue_amount "
            "FROM invoices AS i JOIN vendors AS v ON v.vendor_id = i.vendor_id "
            "WHERE v.vendor_name = {vendor_literal} AND i.payment_status = 'OVERDUE' "
            "GROUP BY v.vendor_name"
        )

    duplicate_match = re.search(
        r"\bduplicate(?:\s+invoice)?\s+payments?\s+for\s+(.+?)[?.]?$",
        query,
        re.IGNORECASE,
    )
    if sql_query is None and duplicate_match:
        vendor_name = duplicate_match.group(1)
        finding_label = "Potential duplicate invoice payments"
        sql_query = (
            "SELECT v.vendor_name, i.invoice_date, i.amount_due, COUNT(*) AS duplicate_count "
            "FROM invoices AS i JOIN vendors AS v ON v.vendor_id = i.vendor_id "
            "WHERE v.vendor_name = {vendor_literal} "
            "GROUP BY v.vendor_name, i.invoice_date, i.amount_due HAVING COUNT(*) > 1 "
            "ORDER BY duplicate_count DESC"
        )

    average_match = re.search(
        r"\baverage\s+invoice\s+amount\s+for\s+(.+?)[?.]?$",
        query,
        re.IGNORECASE,
    )
    if sql_query is None and average_match:
        vendor_name = average_match.group(1)
        finding_label = "Average invoice amount"
        sql_query = (
            "SELECT v.vendor_name, AVG(i.amount_due) AS average_invoice_amount "
            "FROM invoices AS i JOIN vendors AS v ON v.vendor_id = i.vendor_id "
            "WHERE v.vendor_name = {vendor_literal} GROUP BY v.vendor_name"
        )

    monthly_totals_match = re.search(
        r"\binvoice\s+totals?\s+(?:for\s+)?(.+?)\s+by\s+month[?.]?$|"
        r"\bmonthly\s+invoice\s+totals?\s+(?:for\s+)?(.+?)[?.]?$",
        query,
        re.IGNORECASE,
    )
    if sql_query is None and monthly_totals_match:
        vendor_name = next((g for g in monthly_totals_match.groups() if g), None)
        finding_label = "Monthly invoice totals"
        month_expr = (
            "strftime('%Y-%m', i.invoice_date)"
            if dialect == "sqlite"
            else "TO_CHAR(DATE_TRUNC('month', i.invoice_date), 'YYYY-MM')"
        )
        sql_query = (
            f"SELECT v.vendor_name, {month_expr} AS invoice_month, "
            "COUNT(*) AS invoice_count, SUM(i.amount_due) AS monthly_invoiced "
            "FROM invoices AS i JOIN vendors AS v ON v.vendor_id = i.vendor_id "
            "WHERE v.vendor_name = {vendor_literal} "
            f"GROUP BY v.vendor_name, {month_expr} "
            "ORDER BY invoice_month"
        )

    vendor_name = _normalise_vendor_literal(vendor_name)
    if not vendor_name or not sql_query:
        return None
    canonical_vendor = _resolve_db_vendor_name(vendor_name, vendor_names)
    return {
        "vendor_name": canonical_vendor,
        "finding_label": finding_label,
        "sql_query": sql_query.format(vendor_literal=_sql_string_literal(canonical_vendor)),
    }


def _normalise_vendor_literal(value: str | None) -> str | None:
    if not value:
        return None
    candidate = value.strip(" .?\t\n")
    # Templates only use a literal vendor name when it contains ordinary
    # display-name characters. Everything else falls back to the guarded LLM.
    if not re.fullmatch(r"[A-Za-z0-9,&.' -]+", candidate):
        return None
    return candidate


def _sql_string_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _standard_metric_response(
    *,
    state: AgentState,
    context: dict,
    db: SQLDatabase,
    sql_query: str,
    vendor_name: str,
    finding_label: str,
) -> dict:
    """Execute and present a deterministic standard ledger calculation."""
    try:
        validate_sql_query(sql_query, dialect=db.dialect)
        results = db.run(sql_query)
    except (SQLValidationError, Exception) as exc:
        return _review_response(
            state,
            reason=f"Unable to execute the deterministic read-only financial calculation. Error: {exc}",
            attempted_queries=[],
            reason_code="standard_finance_calculation_unavailable",
            recommended_action=(
                "Have a financial reviewer confirm the vendor identity and local ledger availability "
                "before making a payment conclusion."
            ),
        )

    analysis = (
        "FINDINGS:\n"
        f"- Vendor: {vendor_name}\n"
        f"- {finding_label}: {results}\n"
        "- This value was calculated with the read-only SQL shown below.\n"
        "RISK_LEVEL: REVIEW"
    )
    updated_context = dict(context)
    updated_context["finance_findings"] = analysis
    updated_context["sql_results"] = str(results)[:2000]
    return {
        "messages": [{"role": "finance_agent", "content": analysis}],
        "context_data": updated_context,
        "cited_sources": [],
        "sql_queries": [sql_query],
        "error_log": [],
        "review_escalations": [],
        "next_node": "supervisor",
        "final_report": "",
        "iteration_count": state.get("iteration_count", 0),
    }


def _extract_numeric_cap(term: dict) -> int | None:
    raw_amt = term.get("monthly_cap_amount")
    if raw_amt is None:
        raw_amt = term.get("monthly_cap_inr")
    if isinstance(raw_amt, bool) or not isinstance(raw_amt, (int, float)):
        return None
    return int(raw_amt)


def _build_monthly_cap_sql(contract_cap_terms: list[dict], dialect: str) -> tuple[str, dict]:
    if not contract_cap_terms:
        raise ValueError("No contract cap terms supplied.")

    if dialect == "sqlite":
        month_expression = "strftime('%Y-%m', i.invoice_date)"
    elif dialect in {"postgresql", "postgres"}:
        month_expression = "TO_CHAR(DATE_TRUNC('month', i.invoice_date), 'YYYY-MM')"
    else:
        raise ValueError(f"Unsupported database dialect for monthly-cap calculation: {dialect}")

    vendor_names = {term.get("vendor_name") for term in contract_cap_terms}
    if len(vendor_names) != 1:
        raise ValueError("Monthly cap evidence spans multiple vendors.")
    vendor_name = next(iter(vendor_names))
    if not isinstance(vendor_name, str):
        raise ValueError("Monthly cap evidence lacks a vendor name.")
    vendor_sql = vendor_name.replace("'", "''")

    first = contract_cap_terms[0]
    currency = first.get("currency", "INR")
    obligation_type = first.get("obligation_type", "hard_cap")
    contract_modifiers = first.get("contract_modifiers") or {}

    unique_amounts: set[int] = set()
    for t in contract_cap_terms:
        cap_val = _extract_numeric_cap(t)
        if cap_val is not None:
            unique_amounts.add(cap_val)
    if not unique_amounts:
        raise ValueError("Monthly cap evidence lacks a numeric cap.")

    if len(unique_amounts) == 1:
        cap = unique_amounts.pop()
        eff_dates = {t.get("effective_date") for t in contract_cap_terms if t.get("effective_date")}
        exp_dates = {t.get("expiry_date") for t in contract_cap_terms if t.get("expiry_date")}
        effective_date = next(iter(eff_dates)) if len(eff_dates) == 1 else None
        expiry_date = next(iter(exp_dates)) if len(exp_dates) == 1 else None
        if not _is_iso_date(effective_date) or not _is_iso_date(expiry_date):
            raise ValueError("Monthly cap evidence lacks valid effective and expiry dates.")
        sql = (
            f"SELECT v.vendor_name, {month_expression} AS invoice_month, "
            f"SUM(i.amount_due) AS monthly_invoiced, {cap} AS monthly_cap, "
            f"SUM(i.amount_due) - {cap} AS excess "
            "FROM invoices AS i "
            "JOIN vendors AS v ON v.vendor_id = i.vendor_id "
            f"WHERE v.vendor_name = '{vendor_sql}' "
            f"AND i.invoice_date BETWEEN '{effective_date}' AND '{expiry_date}' "
            f"GROUP BY v.vendor_name, {month_expression} "
            f"HAVING SUM(i.amount_due) > {cap} "
            "ORDER BY invoice_month"
        )
        return sql, {
            "vendor_name": vendor_name,
            "monthly_cap_inr": cap,
            "currency": currency,
            "obligation_type": obligation_type,
            "contract_modifiers": contract_modifiers,
            "effective_date": effective_date,
            "expiry_date": expiry_date,
            "tiers": [(vendor_name, cap, effective_date, expiry_date)],
        }

    if has_unresolved_cap_conflict(contract_cap_terms):
        raise ValueError("Monthly cap evidence is ambiguous across contract terms.")

    tiers_dict: dict[tuple[str, str], int] = {}
    for term in contract_cap_terms:
        amt = _extract_numeric_cap(term)
        if amt is None:
            raise ValueError("Monthly cap tier lacks a numeric amount.")
        ps = str(term.get("period_start"))
        pe = str(term.get("period_end"))
        tiers_dict[(ps, pe)] = amt

    sorted_tiers = sorted(
        [(vendor_name, amt, ps, pe) for (ps, pe), amt in tiers_dict.items()],
        key=lambda item: (item[2], item[3]),
    )
    overall_eff = sorted_tiers[0][2]
    overall_exp = max(item[3] for item in sorted_tiers)
    when_clauses = " ".join(
        f"WHEN i.invoice_date BETWEEN '{ps}' AND '{pe}' THEN {amt}"
        for _v, amt, ps, pe in sorted_tiers
    )
    default_cap = sorted_tiers[-1][1]
    case_expr = f"CASE {when_clauses} ELSE {default_cap} END"

    sql = (
        f"SELECT v.vendor_name, {month_expression} AS invoice_month, "
        f"SUM(i.amount_due) AS monthly_invoiced, MAX({case_expr}) AS monthly_cap, "
        f"SUM(i.amount_due) - MAX({case_expr}) AS excess "
        "FROM invoices AS i "
        "JOIN vendors AS v ON v.vendor_id = i.vendor_id "
        f"WHERE v.vendor_name = '{vendor_sql}' "
        f"AND i.invoice_date BETWEEN '{overall_eff}' AND '{overall_exp}' "
        f"GROUP BY v.vendor_name, {month_expression} "
        f"HAVING SUM(i.amount_due) > MAX({case_expr}) "
        "ORDER BY invoice_month"
    )
    return sql, {
        "vendor_name": vendor_name,
        "monthly_cap_inr": default_cap,
        "currency": currency,
        "obligation_type": "stepped_schedule",
        "contract_modifiers": contract_modifiers,
        "effective_date": overall_eff,
        "expiry_date": overall_exp,
        "tiers": sorted_tiers,
    }


def _format_monthly_cap_analysis(results, cap_term: dict) -> tuple[str, dict]:
    """Return an auditable conclusion and structured breach summary."""
    try:
        rows = ast.literal_eval(results) if isinstance(results, str) else results
    except (SyntaxError, ValueError):
        rows = []
    rows_list = rows if isinstance(rows, list) else []
    breach_count = len(rows_list)
    vendor_name = cap_term["vendor_name"]
    cap = cap_term["monthly_cap_inr"]
    currency = cap_term.get("currency", "INR")
    obligation_type = cap_term.get("obligation_type", "hard_cap")
    contract_modifiers = cap_term.get("contract_modifiers") or {}

    breach_months = [str(row[1]) for row in rows_list if len(row) >= 5]
    excesses = [float(row[4]) for row in rows_list if len(row) >= 5]
    row_caps = [float(row[3]) for row in rows_list if len(row) >= 5]
    max_excess = round(max(excesses), 2) if excesses else 0.0
    total_excess = round(sum(excesses), 2) if excesses else 0.0
    ratio_values = [
        float(row[4]) / float(row[3])
        for row in rows_list
        if len(row) >= 5 and float(row[3]) > 0
    ]
    max_ratio = round(max(ratio_values, default=0.0), 4)
    worst_row_cap = row_caps[excesses.index(max(excesses))] if excesses else cap

    cap_breach_result = {
        "vendor_name": vendor_name,
        "monthly_cap": worst_row_cap,
        "currency": currency,
        "obligation_type": obligation_type,
        "contract_modifiers": contract_modifiers,
        "breach_months": breach_months,
        "max_excess_amount": max_excess,
        "total_excess_amount": total_excess,
        "max_breach_ratio": max_ratio,
    }

    if breach_count:
        conclusion = (
            f"BREACH: {breach_count} calendar month(s) exceeded the cited monthly cap."
            if obligation_type in {"hard_cap", "stepped_schedule"}
            else f"VARIANCE ({obligation_type}): {breach_count} calendar month(s) exceeded the scheduled base fee; verify contract modifiers."
        )
        risk_level = "HIGH"
    else:
        conclusion = "NO BREACH FOUND: no calendar-month aggregate exceeded the cited cap."
        risk_level = "LOW"

    cap_label = (
        f"Stepped schedule ({' ; '.join(f'{currency} {amt:,} [{ps}..{pe}]' for _, amt, ps, pe in cap_term['tiers'])})"
        if len(cap_term.get("tiers") or []) > 1
        else f"{currency} {cap:,}"
    )

    analysis = (
        "FINDINGS:\n"
        f"- Vendor: {vendor_name}\n"
        f"- Cited monthly limit / rate ({obligation_type}): {cap_label}\n"
        f"- Contract term evaluated: {cap_term['effective_date']} to {cap_term['expiry_date']}\n"
        f"- {conclusion}\n"
        f"- Read-only monthly aggregation result: {results}\n"
        f"RISK_LEVEL: {risk_level}"
    )
    return analysis, cap_breach_result


def _is_iso_date(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value))


def _extract_sql(text: str) -> str | None:
    """Extract SQL query from LLM response."""
    # Try to find SQL in code blocks
    code_block = re.search(r'```(?:sql)?\s*\n?(.*?)\n?```', text, re.DOTALL | re.IGNORECASE)
    if code_block:
        return code_block.group(1).strip()

    # Try SQL_QUERY: prefix
    sql_match = re.search(r'SQL_QUERY:\s*(.+?)(?:\n\n|ANALYSIS:|$)', text, re.DOTALL)
    if sql_match:
        return sql_match.group(1).strip()

    # Try to find any SELECT statement
    select_match = re.search(r'(SELECT\s+.+?)(?:;|\n\n|$)', text, re.DOTALL | re.IGNORECASE)
    if select_match:
        return select_match.group(1).strip()

    return None


def _extract_query(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg["role"] == "user":
            return msg["content"]
    if messages:
        return messages[-1].get("content", "")
    return ""


def _select_query_cap_terms(contract_cap_terms: list[dict], query: str) -> list[dict]:
    """Avoid applying a cap retrieved for a different vendor to this query."""
    if not contract_cap_terms:
        return []
    normalized_query = query.lower()
    matching_terms = [
        term
        for term in contract_cap_terms
        if term.get("vendor_name", "").lower() in normalized_query
    ]
    if matching_terms:
        return matching_terms

    from app.core.entity_matching import vendor_name_candidates

    cand_profiles = [
        _vendor_name_profile(c)
        for c in vendor_name_candidates(query)
        if _vendor_name_profile(c)[0]
    ]
    profile_matches = [
        term
        for term in contract_cap_terms
        if _vendor_name_profile(str(term.get("vendor_name", ""))) in cand_profiles
    ]
    if profile_matches:
        return profile_matches

    vendor_names = {term.get("vendor_name") for term in contract_cap_terms}
    return contract_cap_terms if len(vendor_names) == 1 else []


def _has_conflicting_monthly_cap_values(contract_cap_terms: list[dict], query: str = "") -> bool:
    """Guard against selecting a cap from unresolved or mid-month conflicting terms."""
    return has_unresolved_cap_conflict(contract_cap_terms, query=query)


def _is_monthly_cap_sql(sql_query: str, contract_cap_terms: list[dict]) -> bool:
    """Enforce the minimum shape of a cap-compliance calculation before execution."""
    normalized = sql_query.lower()
    compact_sql = re.sub(r"[\s,]", "", normalized)
    has_month_grouping = bool(re.search(
        r"strftime|date_trunc|to_char|extract|substr\s*\(\s*.*invoice_date",
        normalized,
    ))
    cap_literals = {
        str(int(term["monthly_cap_inr"]))
        for term in contract_cap_terms
        if term.get("monthly_cap_inr") is not None
    }
    contract_terms = {
        (str(term.get("effective_date")), str(term.get("expiry_date")))
        for term in contract_cap_terms
        if term.get("effective_date") and term.get("expiry_date")
    }
    has_contract_term_filter = not contract_terms or any(
        effective_date in normalized and expiry_date in normalized
        for effective_date, expiry_date in contract_terms
    )
    return (
        "avg(" not in normalized
        and "sum(" in normalized
        and "group by" in normalized
        and has_month_grouping
        and any(cap in compact_sql for cap in cap_literals)
        and has_contract_term_filter
    )


def _empty_response(error_msg: str) -> dict:
    return {
        "messages": [{"role": "finance_agent", "content": error_msg}],
        "context_data": {},
        "cited_sources": [],
        "sql_queries": [],
        "error_log": [error_msg],
        "review_escalations": [],
        "next_node": "supervisor",
        "final_report": "",
        "iteration_count": 0,
    }


def _review_response(
    state: AgentState,
    *,
    reason: str,
    attempted_queries: list[str],
    reason_code: str = "finance_query_inconclusive",
    recommended_action: str | None = None,
) -> dict:
    """Escalate an inconclusive finance task rather than inventing a result."""
    updated_context = dict(state.get("context_data", {}))
    updated_context.setdefault("abstentions", []).append({
        "agent": "finance_agent",
        "reason": reason,
    })
    escalation = build_review_escalation(
        agent="finance_agent",
        reason_code=reason_code,
        reason=reason,
        recommended_action=recommended_action or (
            "Have a financial reviewer validate the intended ledger fields, date range, "
            "and generated SQL before making a payment conclusion."
        ),
    )
    return {
        "messages": [{"role": "finance_agent", "content": f"ABSTAINED: {reason}"}],
        "context_data": updated_context,
        "cited_sources": [],
        "sql_queries": attempted_queries,
        "error_log": [reason],
        "review_escalations": [escalation],
        "next_node": "supervisor",
        "final_report": "",
        "iteration_count": state.get("iteration_count", 0),
    }
