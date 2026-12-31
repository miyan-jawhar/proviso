"""Human-in-the-Loop (HITL) Review Queue and Governed Vendor Alias Routes."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.legal_agent import invalidate_vendor_inventory_cache
from app.core.auth import get_current_user, require_admin
from app.core.database import get_db
from app.core.persistence import bump_inventory_version_async, normalize_alias_key
from app.routes.query import execute_and_log_query
from app.schemas import ApproveAliasRequest, DismissReviewRequest

router = APIRouter(tags=["Governance"])


def _extract_candidate_identifier(reason_code: str, reason: str, query_text: str) -> str | None:
    if reason_code == "unrecognized_vendor_identifier":
        quoted = re.search(r"'([^']{2,150})'", reason)
        if quoted:
            return quoted.group(1).strip()
    return None


@router.get("/reviews")
async def list_reviews(
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """List HITL review-queue items persisted from blocked/ambiguous agent escalations."""
    where_clause = ""
    params: dict[str, object] = {"limit": limit}
    conditions: list[str] = []
    if current_user.get("role") != "admin":
        conditions.append("username = :username")
        params["username"] = current_user["username"]
    if status_filter:
        conditions.append("status = :status_val")
        params["status_val"] = status_filter.strip().upper()
    if conditions:
        where_clause = "WHERE " + " AND ".join(conditions)

    rows = (
        await db.execute(
            text(f"""
                SELECT review_id, username, query_text, reason_code, reason,
                       candidate_identifier, status, resolution_note,
                       resolved_by, resolved_audit_id, created_at, resolved_at
                FROM review_queue
                {where_clause}
                ORDER BY review_id DESC
                LIMIT :limit
            """),
            params,
        )
    ).mappings().all()
    return {"records": [dict(r) for r in rows]}


@router.get("/aliases")
async def list_vendor_aliases(
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """List approved governed vendor aliases and their provenance."""
    rows = (
        await db.execute(text("""
            SELECT alias_id, alias_display, canonical_vendor_id,
                   canonical_vendor_name, evidence_note, approved_by, created_at
            FROM vendor_aliases
            ORDER BY alias_id DESC
        """))
    ).mappings().all()
    return {"records": [dict(r) for r in rows]}


@router.post("/reviews/{review_id}/approve-alias")
async def approve_alias_and_resolve(
    review_id: int,
    body: ApproveAliasRequest,
    current_user: dict = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    """Approve an alias mapping for a queued escalation, bump inventory cache, and optionally re-run the audit."""
    review_row = (
        await db.execute(
            text("""
                SELECT review_id, username, query_text, reason_code, candidate_identifier, status
                FROM review_queue WHERE review_id = :rid
            """),
            {"rid": review_id},
        )
    ).mappings().first()
    if review_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review item not found.")
    if str(review_row["status"]).upper() != "OPEN":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Review item is already resolved ({review_row['status']}).",
        )

    vendor_row = (
        await db.execute(
            text("SELECT vendor_id, vendor_name FROM vendors WHERE vendor_id = :vid"),
            {"vid": body.canonical_vendor_id},
        )
    ).mappings().first()
    if vendor_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Canonical vendor not found.")

    alias_display = (body.alias_name or review_row["candidate_identifier"] or "").strip()
    if not alias_display:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="alias_name is required when candidate_identifier is absent.",
        )

    alias_norm = normalize_alias_key(alias_display)
    if not alias_norm or alias_norm == "|":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Alias name contains no valid tokens.")

    now_iso = datetime.now(timezone.utc).isoformat()
    canon_vid = int(vendor_row["vendor_id"])
    canon_name = str(vendor_row["vendor_name"])
    approver = str(current_user["username"])

    await db.execute(
        text("""
            INSERT INTO vendor_aliases (
                alias_display, alias_normalized, canonical_vendor_id,
                canonical_vendor_name, evidence_note, approved_by, created_at
            ) VALUES (
                :alias_display, :alias_normalized, :canonical_vendor_id,
                :canonical_vendor_name, :evidence_note, :approved_by, :created_at
            )
            ON CONFLICT(alias_normalized) DO UPDATE SET
                alias_display = excluded.alias_display,
                canonical_vendor_id = excluded.canonical_vendor_id,
                canonical_vendor_name = excluded.canonical_vendor_name,
                evidence_note = excluded.evidence_note,
                approved_by = excluded.approved_by,
                created_at = excluded.created_at
        """),
        {
            "alias_display": alias_display,
            "alias_normalized": alias_norm,
            "canonical_vendor_id": canon_vid,
            "canonical_vendor_name": canon_name,
            "evidence_note": body.evidence_note.strip(),
            "approved_by": approver,
            "created_at": now_iso,
        },
    )
    await bump_inventory_version_async(db, now_iso)
    await db.commit()
    invalidate_vendor_inventory_cache()

    rerun_response = None
    resolved_audit_id = None
    if body.rerun_query:
        target_username = str(review_row["username"] or approver)
        rerun_response = await execute_and_log_query(
            clean_query=str(review_row["query_text"]),
            username=target_username,
            db=db,
            enqueue_reviews=False,
        )
        resolved_audit_id = rerun_response.audit_id

    note = (
        f"Mapped alias '{alias_display}' -> '{canon_name}' (ID {canon_vid}): "
        f"{body.evidence_note.strip()}"
    )
    await db.execute(
        text("""
            UPDATE review_queue
            SET status = 'APPROVED_ALIAS',
                resolution_note = :note,
                resolved_by = :resolved_by,
                resolved_audit_id = :resolved_audit_id,
                resolved_at = :resolved_at
            WHERE review_id = :rid
        """),
        {
            "note": note,
            "resolved_by": approver,
            "resolved_audit_id": resolved_audit_id,
            "resolved_at": now_iso,
            "rid": review_id,
        },
    )
    await db.commit()

    alias_row = (
        await db.execute(
            text("""
                SELECT alias_id, alias_display, canonical_vendor_id,
                       canonical_vendor_name, evidence_note, approved_by, created_at
                FROM vendor_aliases WHERE alias_normalized = :norm
            """),
            {"norm": alias_norm},
        )
    ).mappings().first()

    return {
        "review_id": review_id,
        "status": "APPROVED_ALIAS",
        "alias": dict(alias_row) if alias_row else None,
        "resolution_note": note,
        "resolved_audit_id": resolved_audit_id,
        "rerun_result": json.loads(rerun_response.model_dump_json()) if rerun_response else None,
    }


@router.post("/reviews/{review_id}/dismiss")
async def dismiss_review(
    review_id: int,
    body: DismissReviewRequest,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Mark an open review queue escalation as dismissed with an audit note."""
    existing = (
        await db.execute(
            text("SELECT review_id, username, status FROM review_queue WHERE review_id = :rid"),
            {"rid": review_id},
        )
    ).mappings().first()
    if existing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review item not found.")
    if current_user.get("role") != "admin" and existing["username"] != current_user["username"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not permitted to dismiss another user's review escalation.",
        )
    if str(existing["status"]).upper() != "OPEN":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Review item is already resolved ({existing['status']}).",
        )

    now_iso = datetime.now(timezone.utc).isoformat()
    await db.execute(
        text("""
            UPDATE review_queue
            SET status = 'DISMISSED',
                resolution_note = :note,
                resolved_by = :resolved_by,
                resolved_at = :resolved_at
            WHERE review_id = :rid
        """),
        {
            "note": body.resolution_note.strip(),
            "resolved_by": current_user["username"],
            "resolved_at": now_iso,
            "rid": review_id,
        },
    )
    await db.commit()
    return {"review_id": review_id, "status": "DISMISSED"}
