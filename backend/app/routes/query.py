"""
Query Route
=============
Main agent endpoint — accepts natural language, invokes LangGraph, persists audit trail, returns structured response.
"""

import asyncio
import json
import logging
import re
import threading
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.graph import build_graph, invoke_graph
from app.config import get_settings
from app.core.auth import get_current_user
from app.core.database import get_db
from app.core.rate_limit import limiter
from app.core.security import validate_user_query
from app.schemas import QueryRequest, QueryResponse, ReviewEscalation, SourceCitation

router = APIRouter(tags=["Query"])
logger = logging.getLogger("proviso.query")

_graph = None
_graph_lock = threading.Lock()


def _get_graph():
    global _graph
    if _graph is None:
        with _graph_lock:
            if _graph is None:
                logger.info("Building LangGraph agent graph (first request)...")
                _graph = build_graph()
                logger.info("Graph ready.")
    return _graph


def _run_sync_query(clean_query: str) -> dict:
    graph = _get_graph()
    return invoke_graph(graph, clean_query)


def _extract_candidate_vendor(reason_code: str, reason: str) -> str | None:
    if reason_code == "unrecognized_vendor_identifier":
        m = re.search(r"'([^']{2,150})'", reason)
        if m:
            return m.group(1).strip()
    return None


async def execute_and_log_query(
    *,
    clean_query: str,
    username: str,
    db: AsyncSession,
    enqueue_reviews: bool = True,
) -> QueryResponse:
    """Execute LangGraph pipeline, persist query_audit_logs, and enqueue HITL escalations."""
    logger.info(f"Query from {username}: {clean_query[:100]}...")
    start = time.time()

    try:
        result = await asyncio.to_thread(_run_sync_query, clean_query)
    except Exception:
        logger.exception("Agent graph invocation failed")
        raise HTTPException(
            status_code=500,
            detail="Agent processing failed. Please verify backend dependencies and retry.",
        )

    elapsed = round(time.time() - start, 2)
    logger.info(f"Query completed in {elapsed}s, iterations={result.get('iterations', 0)}")

    sources = [
        SourceCitation(
            filename=s.get("filename", ""),
            page_number=s.get("page_number", ""),
            vendor_name=s.get("vendor_name", ""),
            clause=s.get("clause", ""),
            relevance_rank=s.get("relevance_rank", 0),
            relevance_score=s.get("relevance_score"),
        )
        for s in result.get("cited_sources", [])
    ]

    trace = [
        {
            "agent": msg["role"],
            "action": msg.get("content", "")[:300],
        }
        for msg in result.get("messages", [])
        if msg.get("role") in ("supervisor", "legal_agent", "finance_agent", "risk_synthesizer")
    ]

    answer = result.get("final_report", "No response generated.")
    sql_queries = result.get("sql_queries", [])
    escalations = [
        ReviewEscalation(**escalation)
        for escalation in result.get("review_escalations", [])
    ]
    scorecard = result.get("risk_scorecard")
    severity = scorecard.get("overall_severity") if isinstance(scorecard, dict) else (
        "REVIEW" if escalations else "INFO"
    )
    now_iso = datetime.now(timezone.utc).isoformat()

    audit_id = None
    try:
        inserted = await db.execute(
            text("""
                INSERT INTO query_audit_logs (
                    username, query_text, answer, overall_severity,
                    cited_sources_json, sql_queries_json, agent_trace_json,
                    risk_scorecard_json, review_escalations_json, created_at
                ) VALUES (
                    :username, :query_text, :answer, :overall_severity,
                    :cited_sources_json, :sql_queries_json, :agent_trace_json,
                    :risk_scorecard_json, :review_escalations_json, :created_at
                )
                RETURNING audit_id
            """),
            {
                "username": username,
                "query_text": clean_query,
                "answer": answer[:8000],
                "overall_severity": severity,
                "cited_sources_json": json.dumps([s.model_dump() for s in sources]),
                "sql_queries_json": json.dumps(sql_queries),
                "agent_trace_json": json.dumps(trace),
                "risk_scorecard_json": json.dumps(scorecard) if scorecard else None,
                "review_escalations_json": json.dumps([e.model_dump() for e in escalations]),
                "created_at": now_iso,
            },
        )
        audit_id = inserted.scalar_one()
        if enqueue_reviews and escalations:
            for esc in escalations:
                await db.execute(
                    text("""
                        INSERT INTO review_queue (
                            username, query_text, reason_code, reason,
                            candidate_identifier, status, created_at
                        ) VALUES (
                            :username, :query_text, :reason_code, :reason,
                            :candidate_identifier, 'OPEN', :created_at
                        )
                    """),
                    {
                        "username": username,
                        "query_text": clean_query,
                        "reason_code": esc.reason_code,
                        "reason": esc.reason[:2000],
                        "candidate_identifier": _extract_candidate_vendor(esc.reason_code, esc.reason),
                        "created_at": now_iso,
                    },
                )
        await db.commit()
    except Exception:
        logger.warning("Could not persist query audit log or review item", exc_info=True)
        await db.rollback()

    return QueryResponse(
        answer=answer,
        cited_sources=sources,
        sql_queries=sql_queries,
        agent_trace=trace,
        iterations=result.get("iterations", 0),
        error_log=result.get("error_log", []),
        review_escalations=escalations,
        risk_scorecard=scorecard,
        audit_id=audit_id,
    )


@router.post("/query", response_model=QueryResponse)
@limiter.limit(lambda: f"{get_settings().rate_limit_per_minute}/minute")
async def query_agents(
    request: Request,
    query_request: QueryRequest,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Submit a natural language query to the multi-agent system and record an audit log."""
    clean_query = validate_user_query(query_request.query)
    return await execute_and_log_query(
        clean_query=clean_query,
        username=current_user["username"],
        db=db,
        enqueue_reviews=True,
    )


@router.get("/query/history")
async def list_query_history(
    limit: int = Query(default=50, ge=1, le=200),
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return durable audit history for the caller (or all users for admin)."""
    if current_user.get("role") == "admin":
        stmt = text("""
            SELECT audit_id, username, query_text, answer, overall_severity,
                   cited_sources_json, sql_queries_json, agent_trace_json,
                   risk_scorecard_json, review_escalations_json, created_at
            FROM query_audit_logs ORDER BY audit_id DESC LIMIT :limit
        """)
        params: dict[str, object] = {"limit": limit}
    else:
        stmt = text("""
            SELECT audit_id, username, query_text, answer, overall_severity,
                   cited_sources_json, sql_queries_json, agent_trace_json,
                   risk_scorecard_json, review_escalations_json, created_at
            FROM query_audit_logs WHERE username = :username ORDER BY audit_id DESC LIMIT :limit
        """)
        params = {"username": current_user["username"], "limit": limit}

    rows = (await db.execute(stmt, params)).mappings().all()
    records = []
    for r in rows:
        records.append({
            "audit_id": r["audit_id"],
            "username": r["username"],
            "query_text": r["query_text"],
            "answer": r["answer"],
            "overall_severity": r["overall_severity"],
            "cited_sources": json.loads(r["cited_sources_json"] or "[]"),
            "sql_queries": json.loads(r["sql_queries_json"] or "[]"),
            "agent_trace": json.loads(r["agent_trace_json"] or "[]"),
            "risk_scorecard": json.loads(r["risk_scorecard_json"]) if r["risk_scorecard_json"] else None,
            "review_escalations": json.loads(r["review_escalations_json"] or "[]"),
            "created_at": r["created_at"],
        })
    return {"records": records}
