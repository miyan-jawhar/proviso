"""
Legal Agent (RAG)
==================
Compliance auditor agent that searches vendor contracts in ChromaDB.
Outputs source citations (filename, page number, relevant clause) for XAI.
"""

import re

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import NullPool

from app.agents.llm_utils import response_text
from app.agents.review import build_review_escalation
from app.agents.state import AgentState
from app.core.clause_obligations import extract_all_clause_obligations, extract_dpa_obligations
from app.core.contract_parser import (
    MONTHLY_CAP_PATTERN,
    classify_cap_clause,
    extract_cap_amount,
    extract_cap_currency,
    extract_cap_period_bounds,
    extract_contract_dates,
    extract_contract_modifiers,
    extract_gdpr_flag,
    extract_late_fee_pct,
    has_unresolved_cap_conflict,
    iter_cap_matches,
)
from app.core.entity_matching import (
    is_monthly_cap_question as _is_monthly_cap_question,
)
from app.core.entity_matching import (
    match_vendor_from_inventory as _match_vendor_from_inventory,
)
from app.core.entity_matching import (
    match_vendor_with_provenance as _match_vendor_with_provenance,
)
from app.core.entity_matching import (
    unmatched_reference_from_inventory as _unmatched_reference_from_inventory,
)
from app.core.entity_matching import (
    vendor_name_candidates as _vendor_name_candidates,
)
from app.core.entity_matching import (
    vendor_name_profile as _vendor_name_profile,
)
from app.core.grounded_extractor import (
    extract_span_grounded_clause,
    has_unparsed_monthly_clauses,
    select_compensation_excerpts,
)

# Re-export aliases preserved for callers and unit tests
_extract_cap_amount = extract_cap_amount
_extract_cap_currency = extract_cap_currency

LEGAL_SYSTEM_PROMPT = """You are an Enterprise Legal Compliance Auditor AI.
Your role is to analyze vendor contracts and identify compliance risks.

You have access to a vector database containing enterprise vendor contracts.
When answering questions, you MUST:

1. Search the contract database for relevant clauses
2. Always cite your sources: filename, page number, and the exact clause text
3. Flag any compliance risks found:
   - Missing GDPR/data protection clauses
   - Unusually high penalty fees (anything above 10% is suspicious)
   - Missing or weak termination protections
   - Regulatory non-compliance indicators

4. Provide your response in this structured format:
   FINDINGS: [Your analysis]
   RISK_LEVEL: [LOW / MEDIUM / HIGH / CRITICAL]
   SOURCES: [List of source documents with page numbers]

Be precise and factual. Only state what the contracts actually say.
Do not speculate or make assumptions about terms not present in the documents.
For a billing-cap question, quote the cap, identify its monthly cadence, and
state the cited contract page. Do not convert the cap into an invoice average.
"""


def create_legal_node(
    llm,
    vectorstore,
    min_relevance_score: float = 0.40,
    db_url: str | None = None,
):
    """Create the Legal Agent node with calibrated ChromaDB retrieval."""

    def legal_node(state: AgentState) -> dict:
        """Legal Agent: searches contracts and analyzes compliance."""
        messages = state.get("messages", [])
        context = state.get("context_data", {})

        # Extract the query from messages
        query = _extract_query(messages)
        if not query:
            return _abstain_response(
                state,
                reason="No query found for legal analysis.",
                reason_code="missing_query",
                recommended_action="Provide the vendor, contract, and compliance question to review.",
            )

        # Inspect indexed vendor inventory + governed SQL aliases first so explicit
        # entities bind cleanly across workers, lowercase queries, and amendments.
        vendor_names, vendor_id_map, approved_aliases = _load_vendor_inventory(
            vectorstore, db_url=db_url
        )
        matched_vendor, alias_provenance = (
            _match_vendor_with_provenance(
                vendor_names,
                query,
                vendor_id_map=vendor_id_map,
                approved_aliases=approved_aliases,
            )
            if vendor_names is not None
            else (None, None)
        )
        unmatched_vendor = (
            _unmatched_reference_from_inventory(vendor_names, query, matched_vendor)
            if vendor_names
            else None
        )

        # Unverified external claims (email, draft, side letter, waiver) or
        # explicit assertions that an amendment is missing/not uploaded cannot
        # be settled by RAG. However, queries referencing an *amendment* that
        # IS indexed for the bound vendor should retrieve and audit it normally.
        if _has_unverified_material_document_claim(
            query,
            has_indexed_amendment=_vendor_has_indexed_amendment(vectorstore, matched_vendor),
        ):
            return _abstain_response(
                state,
                reason=(
                    "The question relies on an amendment, draft, side letter, waiver, "
                    "or other document that is not verified in the indexed contract corpus."
                ),
                reason_code="missing_authoritative_document",
                recommended_action=(
                    "Attach or identify the executed amendment and effective date before "
                    "making a compliance or payment-cap determination."
                ),
            )

        retrieval_query, search_kwargs = _build_retrieval_plan(
            vectorstore, query, matched_vendor=matched_vendor
        )
        if unmatched_vendor:
            return _abstain_response(
                state,
                reason=(
                    f"'{unmatched_vendor}' does not match an unambiguous legal vendor "
                    "identifier in the indexed contract corpus."
                ),
                reason_code="unrecognized_vendor_identifier",
                recommended_action=(
                    "Provide the vendor's legal name, an approved alias mapping, or the "
                    "executed contract before making a compliance determination."
                ),
            )

        # Retrieve relevance scores rather than treating every top-k result as
        # evidence. The threshold is configurable and must be calibrated with
        # the evaluation suite before production use.
        try:
            scored_results = vectorstore.similarity_search_with_relevance_scores(
                retrieval_query, **search_kwargs
            )
        except Exception as e:
            return _abstain_response(
                state,
                reason=f"Vector database search failed: {str(e)}",
                reason_code="retrieval_unavailable",
                recommended_action="Restore contract-index access and rerun the review.",
            )

        # A vendor-bound cap decision needs the actual cap clause, not merely
        # a semantically related payment paragraph. If the top-k search missed
        # that clause, inspect the already-filtered vendor documents and add
        # the cited cap passage as deterministic evidence.
        scored_results = _add_vendor_cap_evidence(
            vectorstore, query, scored_results, matched_vendor=matched_vendor
        )

        if not scored_results:
            return _abstain_response(
                state,
                reason="No contract passages were retrieved, so the legal agent cannot answer reliably.",
                reason_code="no_contract_evidence",
                recommended_action="Provide the executed contract or a more specific vendor identifier.",
            )

        top_score = float(scored_results[0][1])
        if top_score < min_relevance_score:
            return _abstain_response(
                state,
                reason=(
                    "Top contract retrieval relevance "
                    f"({top_score:.2f}) is below the configured confidence threshold "
                    f"({min_relevance_score:.2f})."
                ),
                reason_code="low_retrieval_confidence",
                recommended_action=(
                    "Confirm the vendor name or upload the authoritative contract before "
                    "making a compliance determination."
                ),
                confidence=top_score,
                confidence_threshold=min_relevance_score,
            )

        # Build context from search results
        sources = []
        context_texts = []
        for i, (doc, score) in enumerate(scored_results):
            meta = doc.metadata
            sources.append({
                "filename": meta.get("filename", "Unknown"),
                "page_number": meta.get("page_number", "?"),
                "vendor_name": meta.get("vendor_name", "Unknown"),
                "clause": doc.page_content[:200],
                "relevance_rank": i + 1,
                "relevance_score": round(float(score), 4),
            })
            context_texts.append(
                f"[Source {i+1}: {meta.get('filename', '?')}, "
                f"Page {meta.get('page_number', '?')}, "
                f"Vendor: {meta.get('vendor_name', '?')}]\n"
                f"{doc.page_content}\n"
            )

        full_vendor_text = _vendor_contract_text(vectorstore, matched_vendor) if matched_vendor else ""
        contract_cap_terms = _extract_contract_cap_terms(scored_results)
        regex_amounts = {
            int(t["monthly_cap_amount"])
            for t in contract_cap_terms
            if isinstance(t.get("monthly_cap_amount"), (int, float))
        }
        incomplete_regex = bool(
            full_vendor_text and has_unparsed_monthly_clauses(full_vendor_text, regex_amounts)
        )
        if _is_monthly_cap_question(query) and llm is not None and (not contract_cap_terms or incomplete_regex):
            fallback_excerpts = (
                select_compensation_excerpts(full_vendor_text)
                if full_vendor_text
                else []
            )
            fallback_contexts = list(dict.fromkeys([*context_texts, *fallback_excerpts]))
            fallback_raw = [
                *(doc.page_content for doc, _ in scored_results),
                *fallback_excerpts,
                *([full_vendor_text] if full_vendor_text else []),
            ]
            grounded_res = extract_span_grounded_clause(
                llm,
                matched_vendor or "Unknown",
                fallback_contexts,
                fallback_raw,
            )
            if grounded_res["status"] == "ungrounded" and not contract_cap_terms:
                return _abstain_response(
                    state,
                    reason=grounded_res["reason"],
                    reason_code="ungrounded_extraction",
                    recommended_action=(
                        "Inspect the cited clause text directly; automated extraction failed "
                        "verbatim quote and numeric grounding."
                    ),
                )
            if grounded_res["status"] == "verified":
                first_meta = scored_results[0][0].metadata if scored_results else {}
                grounded_terms = [
                    {
                        **term,
                        "source_file": first_meta.get("filename", "Unknown"),
                        "page_number": first_meta.get("page_number", "?"),
                    }
                    for term in grounded_res["terms"]
                ]
                if not contract_cap_terms:
                    contract_cap_terms = grounded_terms
                else:
                    seen_amts = set(regex_amounts)
                    for gterm in grounded_terms:
                        g_amt = gterm.get("monthly_cap_amount")
                        if isinstance(g_amt, (int, float)) and int(g_amt) not in seen_amts:
                            contract_cap_terms.append(gterm)
                            seen_amts.add(int(g_amt))

        if matched_vendor and contract_cap_terms:
            modifiers = extract_contract_modifiers(full_vendor_text) if full_vendor_text else {}
            full_eff, full_exp = (
                extract_contract_dates(full_vendor_text)
                if full_vendor_text and any(
                    not term.get("effective_date") or not term.get("expiry_date")
                    for term in contract_cap_terms
                )
                else (None, None)
            )
            sample_exp = full_exp or next(
                (term.get("expiry_date") for term in contract_cap_terms if term.get("expiry_date")),
                None,
            )
            ext_mods = (
                extract_all_clause_obligations(full_vendor_text, expiry_date=sample_exp).get(
                    "extended_modifiers"
                )
                or {}
                if full_vendor_text
                else {}
            )
            for term in contract_cap_terms:
                term["effective_date"] = term.get("effective_date") or full_eff
                term["expiry_date"] = term.get("expiry_date") or full_exp
                merged_mods = {
                    **(term.get("contract_modifiers") or {}),
                    **modifiers,
                    **ext_mods,
                }
                if full_vendor_text and term.get("expiry_date") and ext_mods.get("auto_renew") and ext_mods.get("renewal_notice_days"):
                    term_ext = (
                        extract_all_clause_obligations(
                            full_vendor_text, expiry_date=term.get("expiry_date")
                        ).get("extended_modifiers")
                        or {}
                    )
                    merged_mods.update(term_ext)
                if merged_mods:
                    term["contract_modifiers"] = merged_mods
                if full_vendor_text and term.get("obligation_type") == "stepped_schedule" and (
                    not term.get("period_start") or not term.get("period_end")
                ):
                    for m in iter_cap_matches(full_vendor_text):
                        if extract_cap_amount(m) == term.get("monthly_cap_amount"):
                            ps, pe = extract_cap_period_bounds(
                                full_vendor_text, m.start(), m.end(),
                                term.get("effective_date"), term.get("expiry_date"),
                            )
                            if ps and pe:
                                term["period_start"], term["period_end"] = ps, pe
                                break
        if _is_monthly_cap_question(query) and _has_conflicting_monthly_cap_values(contract_cap_terms, query=query):
            return _abstain_response(
                state,
                reason=(
                    "The cited contract evidence contains more than one monthly cap value for "
                    "the same vendor. Proviso cannot choose a cap or prorate a calendar month "
                    "without an authoritative effective-dated cap schedule."
                ),
                reason_code="ambiguous_effective_dated_cap_terms",
                recommended_action=(
                    "Provide the executed amendment or an approved effective-dated cap schedule, "
                    "including the policy for months in which the cap changes."
                ),
            )
        # The cap amount, cadence, and source page are explicitly structured
        # in retrieved evidence. Preserve that deterministic evidence for a
        # cap-compliance request instead of spending a free-tier model call to
        # restate it; Gemini remains the analyst for open-ended legal reviews.
        deterministic_analysis = _deterministic_contract_analysis(
            vectorstore, query, scored_results, matched_vendor=matched_vendor
        )
        if _is_monthly_cap_question(query) and contract_cap_terms:
            cap_summary = _format_contract_cap_analysis(contract_cap_terms)
            if deterministic_analysis:
                analysis = f"{cap_summary}\n\n{deterministic_analysis}"
            else:
                analysis = cap_summary
        elif deterministic_analysis:
            analysis = deterministic_analysis
        else:
            analysis_messages = [
                SystemMessage(content=LEGAL_SYSTEM_PROMPT),
                HumanMessage(content=(
                    f"QUERY: {query}\n\n"
                    f"RETRIEVED CONTRACT DOCUMENTS:\n"
                    f"{'---'.join(context_texts)}\n\n"
                    f"Analyze the above documents and provide your compliance assessment."
                )),
            ]

            try:
                response = llm.invoke(analysis_messages)
                analysis = response_text(response)
            except Exception as e:
                analysis = f"LLM analysis failed: {str(e)}"

        if alias_provenance:
            prov_note = (
                f"- Alias Provenance: Resolved '{alias_provenance.get('matched_query_span')}' "
                f"-> '{matched_vendor}' (approved by {alias_provenance.get('approved_by')}: "
                f"{alias_provenance.get('evidence_note')})."
            )
            analysis = f"{prov_note}\n{analysis}"

        # Update shared context with legal findings
        updated_context = dict(context)
        updated_context["legal_findings"] = analysis
        updated_context["legal_sources"] = sources
        updated_context["retrieval_confidence"] = round(top_score, 4)
        if alias_provenance:
            updated_context["alias_provenance"] = alias_provenance
        if contract_cap_terms:
            updated_context["contract_cap_terms"] = contract_cap_terms

        # Extract vendor-specific data if mentioned
        for src in sources:
            vendor = src.get("vendor_name", "")
            if vendor and vendor != "Unknown":
                updated_context.setdefault("vendors_analyzed", [])
                if vendor not in updated_context["vendors_analyzed"]:
                    updated_context["vendors_analyzed"].append(vendor)

        return {
            "messages": [{
                "role": "legal_agent",
                "content": analysis,
            }],
            "context_data": updated_context,
            "cited_sources": sources,
            "sql_queries": [],
            "error_log": [],
            "review_escalations": [],
            "next_node": "supervisor",
            "final_report": "",
            "iteration_count": state.get("iteration_count", 0),
        }

    return legal_node


def _extract_query(messages: list[dict]) -> str:
    """Extract the user's original query from messages."""
    for msg in reversed(messages):
        if msg["role"] == "user":
            return msg["content"]
    # Fallback: use last message content
    if messages:
        return messages[-1].get("content", "")
    return ""


def _has_unverified_material_document_claim(
    query: str, *, has_indexed_amendment: bool = False
) -> bool:
    """Return true for external document claims absent from Chroma."""
    material_decision = (
        r"\b(cap|compliance|compliant|overpay|exceed|invoice|payment|"
        r"obligation|gdpr|termination|penalty|term|adjustments?|fees?)\b"
    )
    if not re.search(material_decision, query, re.IGNORECASE):
        return False

    always_unindexed_signal = (
        r"\b(draft|email|side\s+letter|waiver|change\s+order|verbal\s+agreement|"
        r"not\s+(?:been\s+)?uploaded|unindexed)\b"
    )
    if re.search(always_unindexed_signal, query, re.IGNORECASE):
        return True

    if re.search(r"\b(amended|amendment)\b", query, re.IGNORECASE):
        return not has_indexed_amendment

    return False


def _vendor_has_indexed_amendment(vectorstore, matched_vendor: str | None) -> bool:
    """Check whether Chroma holds an indexed amendment document for the bound vendor."""
    if not matched_vendor:
        return False
    try:
        stored = vectorstore.get(
            where={"vendor_name": matched_vendor},
            include=["metadatas", "documents"],
        )
    except Exception:
        return False
    for meta in stored.get("metadatas", []) or []:
        if not isinstance(meta, dict):
            continue
        fname = str(meta.get("filename", "")).lower()
        ctype = str(meta.get("contract_type", "")).lower()
        if "amendment" in fname or ctype == "amendment":
            return True
    for doc in (stored.get("documents", []) or [])[:3]:
        if isinstance(doc, str) and re.search(r"\bAMENDMENT\s+TO\b", doc[:300]):
            return True
    return False


_VENDOR_INVENTORY_CACHE: dict[
    tuple[int, str],
    tuple[int, int, set[str], dict[str, str], dict[tuple[frozenset[str], frozenset[str]], tuple[str, dict]]],
] = {}


def invalidate_vendor_inventory_cache() -> None:
    """Clear cached Chroma vendor inventories after contract ingestion or alias approval."""
    _VENDOR_INVENTORY_CACHE.clear()


def _load_sql_inventory_state(
    db_url: str | None,
) -> tuple[int, dict[tuple[frozenset[str], frozenset[str]], tuple[str, dict]]]:
    """Read cross-worker inventory_version and governed vendor aliases from SQL."""
    if not db_url:
        return 0, {}
    options: dict = {"pool_pre_ping": True}
    if db_url.startswith("sqlite"):
        options["poolclass"] = NullPool
    engine = create_engine(db_url, **options)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _set_query_only(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA query_only = ON")
            cursor.close()

    inv_version = 0
    aliases: dict[tuple[frozenset[str], frozenset[str]], tuple[str, dict]] = {}
    try:
        with engine.connect() as conn:
            try:
                v_row = conn.execute(
                    text("SELECT state_value FROM system_state WHERE state_key = 'inventory_version'")
                ).first()
                if v_row and str(v_row[0]).isdigit():
                    inv_version = int(v_row[0])
            except Exception:
                inv_version = 0
            try:
                a_rows = conn.execute(
                    text("""
                        SELECT alias_display, canonical_vendor_id, canonical_vendor_name,
                               evidence_note, approved_by, created_at
                        FROM vendor_aliases
                    """)
                ).mappings().all()
                for row in a_rows:
                    profile = _vendor_name_profile(str(row["alias_display"]))
                    if profile[0]:
                        aliases[profile] = (
                            str(row["canonical_vendor_name"]),
                            {
                                "alias_display": row["alias_display"],
                                "canonical_vendor_id": int(row["canonical_vendor_id"]),
                                "canonical_vendor_name": row["canonical_vendor_name"],
                                "evidence_note": row["evidence_note"],
                                "approved_by": row["approved_by"],
                                "created_at": row["created_at"],
                            },
                        )
            except Exception:
                pass
    except Exception:
        return 0, {}
    finally:
        engine.dispose()
    return inv_version, aliases


def _load_vendor_inventory(
    vectorstore, *, db_url: str | None = None
) -> tuple[
    set[str] | None,
    dict[str, str],
    dict[tuple[frozenset[str], frozenset[str]], tuple[str, dict]],
]:
    """Load unique vendor names, IDs, and governed aliases, synced via SQL inventory_version."""
    inv_version, approved_aliases = _load_sql_inventory_state(db_url)
    cache_key = (id(vectorstore), db_url or "")
    collection = getattr(vectorstore, "_collection", None)
    if collection is not None and hasattr(collection, "count"):
        try:
            count = int(collection.count())
            cached = _VENDOR_INVENTORY_CACHE.get(cache_key)
            if cached is not None and cached[0] == count and cached[1] == inv_version:
                return set(cached[2]), dict(cached[3]), dict(cached[4])
        except Exception:
            count = -1
    else:
        count = -1

    try:
        stored = vectorstore.get(include=["metadatas"])
        metadatas = stored.get("metadatas", [])
    except Exception:
        return None, {}, approved_aliases

    names: set[str] = set()
    id_map: dict[str, str] = {}
    for metadata in metadatas:
        if not isinstance(metadata, dict):
            continue
        vendor_name = metadata.get("vendor_name")
        if vendor_name:
            names.add(vendor_name)
            vendor_id = metadata.get("vendor_id")
            if vendor_id is not None:
                id_map.setdefault(str(vendor_id).strip(), vendor_name)

    if count >= 0:
        _VENDOR_INVENTORY_CACHE[cache_key] = (
            count,
            inv_version,
            set(names),
            dict(id_map),
            dict(approved_aliases),
        )
    return names, id_map, approved_aliases


def _load_vendor_names(vectorstore) -> set[str] | None:
    """Load unique vendor names from Chroma metadata."""
    names, _, _ = _load_vendor_inventory(vectorstore)
    return names


def _matched_vendor_name(vectorstore, query: str) -> str | None:
    """Return an exact normalized legal vendor name from an explicit name span."""
    vendor_names, vendor_id_map, approved_aliases = _load_vendor_inventory(vectorstore)
    if vendor_names is None:
        return None
    return _match_vendor_from_inventory(
        vendor_names,
        query,
        vendor_id_map=vendor_id_map,
        approved_aliases=approved_aliases,
    )


def _build_retrieval_plan(
    vectorstore, query: str, *, matched_vendor: str | None = None
) -> tuple[str, dict]:
    """Build the same vendor-bound retrieval request used by the legal agent."""
    vendor_name = matched_vendor if matched_vendor is not None else _matched_vendor_name(vectorstore, query)
    if not vendor_name:
        return query, {"k": 6}

    retrieval_query = f"{vendor_name} contract terms relevant to: {query}"
    if _is_monthly_cap_question(query):
        retrieval_query += " monthly billing cap"
    return retrieval_query, {"k": 6, "filter": {"vendor_name": vendor_name}}


def _add_vendor_cap_evidence(
    vectorstore,
    query: str,
    scored_results: list[tuple],
    *,
    matched_vendor: str | None = None,
) -> list[tuple]:
    """Include all cap-bearing chunks for a bound vendor so conflicting terms cannot hide."""
    if not _is_monthly_cap_question(query):
        return scored_results

    vendor_name = matched_vendor if matched_vendor is not None else _matched_vendor_name(vectorstore, query)
    if not vendor_name:
        return scored_results
    try:
        stored = vectorstore.get(
            where={"vendor_name": vendor_name},
            include=["documents", "metadatas"],
        )
    except Exception:
        return scored_results

    existing = {doc.page_content for doc, _ in scored_results if doc.page_content}
    augmented = list(scored_results)
    documents = stored.get("documents", [])
    metadatas = stored.get("metadatas", [])
    for page_content, metadata in zip(documents, metadatas):
        if page_content and page_content not in existing and any(iter_cap_matches(page_content)):
            augmented.append((Document(page_content=page_content, metadata=metadata), 1.0))
            existing.add(page_content)
    return augmented


def _unmatched_vendor_reference(vectorstore, query: str) -> str | None:
    """Return an obvious named vendor reference that is absent from the corpus."""
    vendor_names = _load_vendor_names(vectorstore)
    if not vendor_names:
        return None
    matched_vendor = _match_vendor_from_inventory(vendor_names, query)
    return _unmatched_reference_from_inventory(vendor_names, query, matched_vendor)


def _format_contract_cap_analysis(contract_cap_terms: list[dict]) -> str:
    lines = ["FINDINGS:"]
    for term in contract_cap_terms:
        amount = term.get("monthly_cap_amount") or term.get("monthly_cap_inr", 0)
        currency = term.get("currency", "INR")
        ob_type = term.get("obligation_type", "hard_cap")
        period_note = (
            f"active tier {term['period_start']} to {term['period_end']}"
            if term.get("period_start") and term.get("period_end")
            else f"term: {term['effective_date']} to {term['expiry_date']}"
        )
        label = (
            "a stepped monthly rate"
            if ob_type == "stepped_schedule"
            else (
                "a fixed monthly installment/retainer (not an exclusive spend ceiling)"
                if ob_type in {"fixed_retainer", "fixed_installment"}
                else "a maximum monthly billing cap"
            )
        )
        lines.append(
            f"- The cited contract sets {label} of {currency} {amount:,} for {term['vendor_name']} "
            f"[obligation_type={ob_type}] (source: {term.get('source_file', 'Unknown')}, "
            f"page {term.get('page_number', '?')}; {period_note})."
        )
        mods = term.get("contract_modifiers") or {}
        if mods:
            lines.append(
                "- Documented billing modifiers require review alongside monthly variance: "
                + ", ".join(f"{k}={v}" for k, v in sorted(mods.items()))
                + "."
            )
    lines.extend([
        "- This evidence establishes a monthly aggregate comparison policy; "
        "the finance agent must compare the sum of invoices in each calendar month.",
        "RISK_LEVEL: MEDIUM",
    ])
    return "\n".join(lines)


def _deterministic_contract_analysis(
    vectorstore,
    query: str,
    scored_results: list[tuple],
    *,
    matched_vendor: str | None = None,
) -> str | None:
    """Answer standard GDPR and late-fee checks from cited contract text.

    These are literal contract-fact checks, so a model adds availability risk
    without improving the result. Open-ended legal interpretation remains on
    the configured LLM path below.
    """
    if not (_is_gdpr_question(query) or _is_penalty_question(query)):
        return None

    vendor_name = matched_vendor if matched_vendor is not None else _matched_vendor_name(vectorstore, query)
    if not vendor_name:
        return None
    corpus = _vendor_contract_text(vectorstore, vendor_name)
    if not corpus:
        corpus = "\n".join(document.page_content for document, _ in scored_results)
    normalized = re.sub(r"\s+", " ", corpus).lower()

    if _is_gdpr_question(query) and _is_penalty_question(query):
        sections = [
            _deterministic_gdpr_section(vendor_name, normalized),
            _deterministic_penalty_section(vendor_name, normalized),
        ]
        return "\n\n".join(sections)

    if _is_gdpr_question(query):
        return _deterministic_gdpr_section(vendor_name, normalized)

    return _deterministic_penalty_section(vendor_name, normalized)


def _deterministic_gdpr_section(vendor_name: str, normalized: str) -> str:
    dpa = extract_dpa_obligations(normalized)
    if dpa["data_protection_present"]:
        verified_parts = []
        if dpa["role_defined"]:
            verified_parts.append("controller/processor_role")
        if dpa["security_measures"]:
            verified_parts.append("security_measures")
        if dpa["breach_notification_clause"]:
            hrs = dpa.get("breach_notification_hours")
            verified_parts.append(f"breach_notice({hrs}h)" if hrs else "breach_notice")
        if dpa["subprocessor_controls"]:
            verified_parts.append("subprocessor_controls")
        if dpa["data_return_or_deletion"]:
            verified_parts.append("return_or_deletion")
        missing = dpa.get("missing_subclauses") or []
        finding = (
            f"The cited contract contains GDPR/data-protection language "
            f"({dpa['covered_pillars']}/{dpa['total_pillars']} Article 28 DPA pillars verified: "
            f"{', '.join(verified_parts) if verified_parts else 'keyword presence only'}; "
            f"unverified/missing sub-clauses: {', '.join(missing) if missing else 'none'})."
        )
        risk_level = dpa["compliance_grade"]
    else:
        finding = (
            "No GDPR/data-protection clause was found in the cited contract text "
            "(missing Article 28 DPA role, safeguards, breach notice, sub-processor controls, and data return/deletion)."
        )
        risk_level = "HIGH"
    return "\n".join([
        "FINDINGS:",
        f"- Vendor: {vendor_name}",
        f"- {finding}",
        f"RISK_LEVEL: {risk_level}",
    ])


def _deterministic_penalty_section(vendor_name: str, normalized: str) -> str:
    rate = extract_late_fee_pct(normalized)
    if rate is not None:
        percentage = f"{rate:g}%"
        assessment = "unusually high" if rate > 10 else "within the prototype's normal range"
        finding = f"The cited late-payment penalty is {percentage} per month, which is {assessment}."
        risk_level = "HIGH" if rate > 10 else "LOW"
    else:
        finding = "No explicit late-payment penalty percentage was found in the cited contract text."
        risk_level = "MEDIUM"
    return "\n".join([
        "FINDINGS:",
        f"- Vendor: {vendor_name}",
        f"- {finding}",
        f"RISK_LEVEL: {risk_level}",
    ])


def _vendor_contract_text(vectorstore, vendor_name: str) -> str:
    """Read already-indexed child and parent chunks for one exact vendor."""
    try:
        stored = vectorstore.get(
            where={"vendor_name": vendor_name},
            include=["documents", "metadatas"],
        )
    except Exception:
        return ""
    texts: list[str] = []
    seen: set[str] = set()
    for document in stored.get("documents", []):
        if document and document not in seen:
            texts.append(document)
            seen.add(document)
    for metadata in stored.get("metadatas", []) or []:
        if isinstance(metadata, dict):
            parent_text = metadata.get("parent_text")
            if isinstance(parent_text, str) and parent_text and parent_text not in seen:
                texts.append(parent_text)
                seen.add(parent_text)
    return "\n".join(texts)


def _is_gdpr_question(query: str) -> bool:
    return bool(re.search(r"\bgdpr\b|data[-\s]?protection", query, re.IGNORECASE))


def _is_penalty_question(query: str) -> bool:
    return bool(re.search(r"penalty|late[-\s]?fee|late[-\s]?payment", query, re.IGNORECASE))


def _extract_contract_cap_terms(scored_results: list[tuple]) -> list[dict]:
    """Carry cited monthly-cap and obligation metadata into Finance without LLM parsing."""
    terms = []
    seen = set()
    parsed_eff: str | None = None
    parsed_exp: str | None = None
    joined_text = "\n".join(d.page_content for d, _ in scored_results)
    modifiers = extract_contract_modifiers(joined_text) if joined_text else {}
    if joined_text:
        ext_mods = extract_all_clause_obligations(joined_text).get("extended_modifiers") or {}
        if ext_mods:
            modifiers = {**modifiers, **ext_mods}
    for document, _score in scored_results:
        for match in iter_cap_matches(document.page_content):
            metadata = document.metadata
            vendor_name = metadata.get("vendor_name", "Unknown")
            amount = _extract_cap_amount(match)
            if amount is None:
                continue
            currency = _extract_cap_currency(match, metadata)
            eff_date = metadata.get("effective_date") or None
            exp_date = metadata.get("expiry_date") or None
            if not eff_date or not exp_date:
                if parsed_eff is None and parsed_exp is None:
                    parsed_eff, parsed_exp = extract_contract_dates(joined_text)
                eff_date = eff_date or parsed_eff
                exp_date = exp_date or parsed_exp

            snippet = match.group(0).strip()
            clause_ctx = document.page_content[max(0, match.start() - 60):min(len(document.page_content), match.end() + 80)]
            obligation_type = classify_cap_clause(snippet, clause_ctx)
            period_start, period_end = extract_cap_period_bounds(
                document.page_content, match.start(), match.end(), eff_date, exp_date
            )
            key = (vendor_name, amount, currency, period_start, period_end, metadata.get("filename"), metadata.get("page_number"))
            if key in seen:
                continue
            seen.add(key)
            terms.append({
                "vendor_name": vendor_name,
                "monthly_cap_inr": amount,   # kept for backward compat
                "monthly_cap_amount": amount,
                "currency": currency,
                "obligation_type": obligation_type,
                "period_start": period_start,
                "period_end": period_end,
                "contract_modifiers": modifiers,
                "source_file": metadata.get("filename", "Unknown"),
                "page_number": metadata.get("page_number", "?"),
                "effective_date": eff_date,
                "expiry_date": exp_date,
            })
    return terms


def _has_conflicting_monthly_cap_values(contract_cap_terms: list[dict], query: str = "") -> bool:
    """Return true when multiple caps lack disjoint effective periods or split a queried month."""
    return has_unresolved_cap_conflict(contract_cap_terms, query=query)


def _abstain_response(
    state: AgentState,
    *,
    reason: str,
    reason_code: str,
    recommended_action: str,
    confidence: float | None = None,
    confidence_threshold: float | None = None,
) -> dict:
    """Decline a legal conclusion when the retrieved evidence is unreliable."""
    updated_context = dict(state.get("context_data", {}))
    updated_context.setdefault("abstentions", []).append({
        "agent": "legal_agent",
        "reason": reason,
    })
    escalation = build_review_escalation(
        agent="legal_agent",
        reason_code=reason_code,
        reason=reason,
        recommended_action=recommended_action,
        confidence=round(confidence, 4) if confidence is not None else None,
        confidence_threshold=confidence_threshold,
    )
    return {
        "messages": [{
            "role": "legal_agent",
            "content": f"ABSTAINED: {reason} No legal conclusion was made.",
        }],
        "context_data": updated_context,
        "cited_sources": [],
        "sql_queries": [],
        "error_log": [reason],
        "review_escalations": [escalation],
        "next_node": "supervisor",
        "final_report": "",
        "iteration_count": state.get("iteration_count", 0),
    }
