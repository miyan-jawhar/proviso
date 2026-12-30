"""
Auth Routes
=============
User registration, login (JWT), token refresh with JTI rotation, and demo-session endpoints.
"""

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.auth import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.core.database import get_db
from app.core.rate_limit import limiter
from app.schemas import TokenRefresh, TokenResponse, UserLogin, UserRegister

router = APIRouter(prefix="/auth", tags=["Authentication"])


async def _issue_and_persist_tokens(db: AsyncSession, username: str, role: str, *, access_minutes: int | None = None) -> TokenResponse:
    """Create access + refresh JWTs and record the refresh JTI for one-time rotation."""
    settings = get_settings()
    delta = timedelta(minutes=access_minutes) if access_minutes is not None else None
    access = create_access_token({"sub": username, "role": role}, expires_delta=delta)
    refresh = create_refresh_token({"sub": username})
    refresh_payload = decode_token(refresh, expected_type="refresh")
    now_iso = datetime.now(timezone.utc).isoformat()
    exp_ts = refresh_payload.get("exp")
    exp_iso = (
        datetime.fromtimestamp(float(exp_ts), tz=timezone.utc).isoformat()
        if isinstance(exp_ts, (int, float))
        else (datetime.now(timezone.utc) + timedelta(days=settings.refresh_token_expire_days)).isoformat()
    )
    await db.execute(
        text("""
            INSERT INTO refresh_tokens (jti, username, expires_at, revoked, created_at)
            VALUES (:jti, :username, :expires_at, 0, :created_at)
        """),
        {
            "jti": str(refresh_payload["jti"]),
            "username": username,
            "expires_at": exp_iso,
            "created_at": now_iso,
        },
    )
    await db.commit()
    return TokenResponse(access_token=access, refresh_token=refresh, role=role)


@router.post("/register", response_model=TokenResponse, status_code=201)
@limiter.limit(lambda: f"{get_settings().auth_rate_limit_per_minute}/minute")
async def register(request: Request, user: UserRegister, db: AsyncSession = Depends(get_db)):
    """Register a durable local user account."""
    try:
        await db.execute(text("""
            INSERT INTO users (username, hashed_password, full_name, role, is_active)
            VALUES (:username, :hashed_password, :full_name, 'analyst', 1)
        """), {
            "username": user.username,
            "hashed_password": hash_password(user.password),
            "full_name": user.full_name or user.username,
        })
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username already exists",
        )

    return await _issue_and_persist_tokens(db, user.username, "analyst")


@router.post("/login", response_model=TokenResponse)
@limiter.limit(lambda: f"{get_settings().auth_rate_limit_per_minute}/minute")
async def login(request: Request, credentials: UserLogin, db: AsyncSession = Depends(get_db)):
    """Authenticate and receive JWT tokens."""
    user = (await db.execute(text("""
        SELECT username, hashed_password, role, is_active
        FROM users WHERE username = :username
    """), {"username": credentials.username})).mappings().first()
    if (
        not user
        or not bool(user["is_active"])
        or not verify_password(credentials.password, user["hashed_password"])
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )

    return await _issue_and_persist_tokens(db, user["username"], user["role"])


@router.post("/refresh", response_model=TokenResponse)
@limiter.limit(lambda: f"{get_settings().auth_rate_limit_per_minute}/minute")
async def refresh_token(request: Request, body: TokenRefresh, db: AsyncSession = Depends(get_db)):
    """Rotate a refresh token once and reject any reuse of a previously rotated token."""
    payload = decode_token(body.refresh_token, expected_type="refresh")

    username = payload.get("sub")
    jti = payload.get("jti")
    if not username or not jti:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")

    stored = (await db.execute(
        text("SELECT jti, username, revoked FROM refresh_tokens WHERE jti = :jti"),
        {"jti": str(jti)},
    )).mappings().first()
    if stored is None or stored["username"] != username:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unknown refresh token")
    if bool(stored["revoked"]):
        # Token reuse detected: revoke all active refresh tokens for this user.
        await db.execute(
            text("UPDATE refresh_tokens SET revoked = 1 WHERE username = :username"),
            {"username": username},
        )
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has already been rotated or revoked",
        )

    consumed = await db.execute(
        text("UPDATE refresh_tokens SET revoked = 1 WHERE jti = :jti AND revoked = 0"),
        {"jti": str(jti)},
    )
    if getattr(consumed, "rowcount", None) == 0:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has already been rotated or revoked",
        )

    if username == "demo-reviewer":
        settings = get_settings()
        if not getattr(settings, "seed_demo_admin", False):
            await db.commit()
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Demo session disabled.")
        return await _issue_and_persist_tokens(db, "demo-reviewer", "analyst", access_minutes=15)

    user = (await db.execute(text("""
        SELECT username, role, is_active FROM users WHERE username = :username
    """), {"username": username})).mappings().first()
    if not user or not bool(user["is_active"]):
        await db.commit()
        raise HTTPException(status_code=404, detail="User not found")

    return await _issue_and_persist_tokens(db, username, user["role"])


@router.post("/demo-session", response_model=TokenResponse)
@limiter.limit(lambda: f"{get_settings().auth_rate_limit_per_minute}/minute")
async def create_demo_session(request: Request, db: AsyncSession = Depends(get_db)):
    """Issue a short-lived analyst token strictly in explicit local-demo mode."""
    settings = get_settings()
    if not getattr(settings, "seed_demo_admin", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Demo session access is disabled.",
        )
    return await _issue_and_persist_tokens(db, "demo-reviewer", "analyst", access_minutes=15)
