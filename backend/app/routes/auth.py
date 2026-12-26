"""
Auth Routes
=============
User registration, login (JWT), and token refresh endpoints.
"""

from datetime import timedelta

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

    access = create_access_token({"sub": user.username, "role": "analyst"})
    refresh = create_refresh_token({"sub": user.username})
    return TokenResponse(access_token=access, refresh_token=refresh)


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

    access = create_access_token({"sub": user["username"], "role": user["role"]})
    refresh = create_refresh_token({"sub": user["username"]})
    return TokenResponse(access_token=access, refresh_token=refresh)


@router.post("/refresh", response_model=TokenResponse)
@limiter.limit(lambda: f"{get_settings().auth_rate_limit_per_minute}/minute")
async def refresh_token(request: Request, body: TokenRefresh, db: AsyncSession = Depends(get_db)):
    """Exchange a refresh token for new access + refresh tokens."""
    payload = decode_token(body.refresh_token, expected_type="refresh")

    username = payload.get("sub")
    user = (await db.execute(text("""
        SELECT username, role, is_active FROM users WHERE username = :username
    """), {"username": username})).mappings().first()
    if not user or not bool(user["is_active"]):
        raise HTTPException(status_code=404, detail="User not found")

    access = create_access_token({"sub": username, "role": user["role"]})
    refresh = create_refresh_token({"sub": username})
    return TokenResponse(access_token=access, refresh_token=refresh)


@router.post("/demo-session", response_model=TokenResponse)
@limiter.limit(lambda: f"{get_settings().auth_rate_limit_per_minute}/minute")
async def create_demo_session(request: Request):
    """Issue a short-lived analyst token strictly in explicit local-demo mode."""
    settings = get_settings()
    if not getattr(settings, "seed_demo_admin", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Demo session access is disabled.",
        )
    access = create_access_token(
        {"sub": "demo-reviewer", "role": "analyst"},
        expires_delta=timedelta(minutes=15),
    )
    refresh = create_refresh_token({"sub": "demo-reviewer"})
    return TokenResponse(access_token=access, refresh_token=refresh)
