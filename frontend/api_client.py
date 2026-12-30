"""Shared authenticated HTTP, demo-session, and audit-export helpers for Proviso UI."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import requests
import streamlit as st

API_URL = os.getenv("BACKEND_API_URL", "http://localhost:8000")

CURRENCY_SYMBOLS = {
    "USD": "$",
    "GBP": "£",
    "EUR": "€",
    "INR": "₹",
}


def currency_symbol(currency_code: str | None) -> str:
    """Return display symbol for a 3-letter ISO currency code."""
    code = str(currency_code or "INR").strip().upper()
    return CURRENCY_SYMBOLS.get(code, f"{code} ")


def ensure_auth_state() -> None:
    if "auth_token" not in st.session_state:
        st.session_state["auth_token"] = None
    if "username" not in st.session_state:
        st.session_state["username"] = ""
    if "user_role" not in st.session_state:
        st.session_state["user_role"] = "analyst"


def is_demo_mode_enabled() -> bool:
    """Ask FastAPI /health whether local synthetic demo-session access is enabled."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=3)
        if resp.status_code == 200:
            mode = resp.json().get("operating_mode", {})
            return bool(mode.get("demo_mode", False))
    except requests.RequestException:
        pass
    return False


def activate_demo_session() -> bool:
    """Request a short-lived local demo session token from FastAPI."""
    try:
        resp = requests.post(f"{API_URL}/auth/demo-session", timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            st.session_state["auth_token"] = data["access_token"]
            st.session_state["username"] = "demo-reviewer"
            st.session_state["user_role"] = data.get("role", "analyst")
            return True
        st.error(f"Demo session unavailable ({resp.status_code}).")
    except requests.RequestException:
        st.error("Backend API unavailable. Start FastAPI (`uvicorn app.main:app`).")
    return False


def authenticate_user(username: str, password: str) -> tuple[bool, str]:
    """Authenticate against POST /auth/login and populate session state."""
    try:
        resp = requests.post(
            f"{API_URL}/auth/login",
            json={"username": username, "password": password},
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            st.session_state["auth_token"] = data["access_token"]
            st.session_state["username"] = username
            st.session_state["user_role"] = data.get("role", "analyst")
            return True, ""
        return False, f"Sign in failed ({resp.status_code})."
    except requests.RequestException:
        return False, "Backend API unavailable. Start FastAPI (`uvicorn app.main:app`)."


def register_user(username: str, password: str, full_name: str = "") -> tuple[bool, str]:
    """Register against POST /auth/register and populate session state."""
    try:
        resp = requests.post(
            f"{API_URL}/auth/register",
            json={"username": username, "password": password, "full_name": full_name or username},
            timeout=10,
        )
        if resp.status_code == 201:
            data = resp.json()
            st.session_state["auth_token"] = data["access_token"]
            st.session_state["username"] = username
            st.session_state["user_role"] = data.get("role", "analyst")
            return True, ""
        return False, f"Registration failed ({resp.status_code}): {resp.text[:200]}"
    except requests.RequestException:
        return False, "Backend API unavailable. Start FastAPI (`uvicorn app.main:app`)."


def render_inline_login(key_prefix: str = "page") -> bool:
    """Render an inline login box (plus 1-click sandbox access in demo mode)."""
    ensure_auth_state()
    if st.session_state.get("auth_token"):
        return True

    st.info("Sign in to query live contract and ledger analytics from the backend API.")
    if is_demo_mode_enabled():
        if st.button(
            "Launch Local Demo Session (Synthetic Sandbox)",
            key=f"{key_prefix}_demo_btn",
            type="primary",
            use_container_width=True,
        ):
            if activate_demo_session():
                st.rerun()

    with st.form(f"{key_prefix}_login_form"):
        col_u, col_p, col_b = st.columns([2, 2, 1])
        with col_u:
            username = st.text_input("Username", value="", placeholder="Enter username")
        with col_p:
            password = st.text_input("Password", type="password", value="")
        with col_b:
            st.write("")
            st.write("")
            submitted = st.form_submit_button("Sign in", use_container_width=True)

        if submitted:
            ok, err = authenticate_user(username, password)
            if ok:
                st.rerun()
            else:
                st.error(err)

    with st.expander("Create account (when demo mode is disabled)", expanded=False):
        with st.form(f"{key_prefix}_register_form"):
            r_user = st.text_input("New Username", value="", placeholder="analyst", key=f"{key_prefix}_reg_u")
            r_name = st.text_input("Full Name", value="", placeholder="Analyst User", key=f"{key_prefix}_reg_n")
            r_pass = st.text_input("Password (min 6 chars)", type="password", value="", key=f"{key_prefix}_reg_p")
            reg_submitted = st.form_submit_button("Register & Sign in", use_container_width=True)
            if reg_submitted:
                ok, err = register_user(r_user, r_pass, r_name)
                if ok:
                    st.rerun()
                else:
                    st.error(err)
    return False


def api_get(path: str, *, params: dict[str, Any] | None = None, timeout: int = 15) -> Any | None:
    """Issue an authenticated GET request to FastAPI and handle 401/errors cleanly."""
    token = st.session_state.get("auth_token")
    if not token:
        return None
    try:
        resp = requests.get(
            f"{API_URL}{path}",
            params=params,
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
        )
        if resp.status_code == 401:
            st.session_state["auth_token"] = None
            st.warning("Session expired. Please sign in again.")
            return None
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Backend request failed for {path}: {exc}")
        return None


def api_post(path: str, payload: dict[str, Any], *, timeout: int = 30) -> Any | None:
    """Issue an authenticated POST request to FastAPI and handle errors cleanly."""
    token = st.session_state.get("auth_token")
    if not token:
        return None
    try:
        resp = requests.post(
            f"{API_URL}{path}",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
        )
        if resp.status_code == 401:
            st.session_state["auth_token"] = None
            st.warning("Session expired. Please sign in again.")
            return None
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Backend request failed for {path}: {exc}")
        return None


def build_audit_brief_markdown(query: str, payload: dict[str, Any]) -> str:
    """Format a self-contained Markdown compliance audit exception memo."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Proviso Compliance Audit Brief",
        f"- **Generated:** {ts}",
        f"- **Query:** {query}",
    ]

    scorecard = payload.get("risk_scorecard")
    if isinstance(scorecard, dict) and scorecard.get("overall_severity"):
        lines.extend([
            f"- **Overall Severity:** {scorecard['overall_severity']}",
            f"- **Synthesis Method:** {scorecard.get('synthesis_method', 'deterministic')}",
            "",
            "## Risk Dimensions",
        ])
        for dim in scorecard.get("risk_dimensions", []):
            lines.append(
                f"- **{dim.get('dimension', 'Dimension')} ({dim.get('severity', '?')})**: "
                f"{dim.get('finding', '')}"
            )
        actions = scorecard.get("recommended_actions", [])
        if actions:
            lines.extend(["", "## Recommended Actions"])
            for action in actions:
                lines.append(f"- {action}")

    escalations = payload.get("review_escalations", [])
    if escalations:
        lines.extend(["", "## Human Review Escalations"])
        for esc in escalations:
            lines.append(
                f"- **{esc.get('agent', 'agent')}** [`{esc.get('reason_code', '')}`]: "
                f"{esc.get('reason', '')} — *Action:* {esc.get('recommended_action', '')}"
            )

    lines.extend(["", "## Analysis", payload.get("answer", "")])

    sources = payload.get("cited_sources", [])
    if sources:
        lines.extend(["", "## Cited Contract Evidence"])
        for src in sources:
            lines.append(
                f"- **{src.get('filename', '?')}** (Page {src.get('page_number', '?')}, "
                f"Vendor: {src.get('vendor_name', '?')}): `{src.get('clause', '')[:180]}`"
            )

    sqls = payload.get("sql_queries", [])
    if sqls:
        lines.extend(["", "## Executed Read-Only SQL"])
        for q in sqls:
            lines.append(f"```sql\n{q}\n```")

    return "\n".join(lines) + "\n"


def build_audit_alert_json(query: str, payload: dict[str, Any]) -> str:
    """Build a webhook-compatible incident payload with full audit evidence."""
    scorecard = payload.get("risk_scorecard") or {}
    severity = scorecard.get("overall_severity", "UNKNOWN") if isinstance(scorecard, dict) else "UNKNOWN"
    return json.dumps(
        {
            "event_type": "proviso.compliance_alert" if severity in {"HIGH", "CRITICAL"} else "proviso.audit_completed",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "risk_scorecard": scorecard,
            "review_escalations": payload.get("review_escalations", []),
            "cited_sources": payload.get("cited_sources", []),
            "sql_queries": payload.get("sql_queries", []),
            "answer": payload.get("answer", ""),
        },
        indent=2,
    )
