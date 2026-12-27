"""
🔍 XAI Explorer
=================
Explainability dashboard — browse past queries, view full agent traces,
inspect ChromaDB retrieval results, and examine SQL queries.
"""

import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import api_get, render_inline_login  # noqa: E402

st.set_page_config(page_title="XAI Explorer — Proviso", page_icon="🔍", layout="wide")

API_URL = os.getenv("BACKEND_API_URL", "http://localhost:8000")

# ── Header ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    .xai-header {
        background: linear-gradient(135deg, #a18cd1 0%, #fbc2eb 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    .xai-header h2 { color: #1a1a2e; margin: 0; }
    .xai-header p { color: rgba(26,26,46,0.8); margin: 0.3rem 0 0 0; }
    .trace-step {
        background: #1a1a2e;
        border-left: 3px solid #667eea;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
    }
</style>
<div class="xai-header">
    <h2>🔍 Explainability (XAI) Explorer</h2>
    <p>Full transparency: inspect agent reasoning, source documents, SQL queries, and decision traces</p>
</div>
""", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🧠 Agent Architecture",
    "📄 Contract Index",
    "🗃️ Query History",
    "📊 Feedback Analytics"
])

# ── Tab 1: Agent Architecture ─────────────────────────────────────
with tab1:
    st.markdown("### Multi-Agent System Architecture")
    st.markdown("""
    The system uses a **LangGraph StateGraph** with a **Supervisor Pattern** to orchestrate
    three specialist nodes (`legal_agent`, `finance_agent`, and `risk_synthesizer`):
    """)

    st.markdown("""
    ```mermaid
    graph TD
        A[User Query] --> B[Supervisor Node]
        B -->|Contract/Compliance| C[Legal Agent - RAG]
        B -->|Payment/Invoice| D[Finance Agent - SQL]
        C --> B
        D --> B
        B -->|Both legal & finance gathered| S[Risk Synthesizer]
        S --> B
        B -->|Complete or escalated| E[Final Report + Scorecard]
        C --> F[(ChromaDB)]
        D --> G[(SQLite / PostgreSQL)]
        E --> H[User Response + XAI]
    ```
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### ⚖️ Legal Agent (RAG)")
        st.markdown("""
        - **Role**: Compliance Auditor
        - **Data**: Vendor contracts (ChromaDB)
        - **Embeddings**: `all-mpnet-base-v2`
        - **Identity Gate**: Normalized exact vendor binding
        - **Output**: Findings + Source Citations
        """)

    with col2:
        st.markdown("#### 💰 Finance Agent (SQL)")
        st.markdown("""
        - **Role**: Financial Analyst
        - **Data**: 10,000+ invoice records
        - **Database**: SQLite / PostgreSQL (read-only)
        - **Safety**: `sqlglot` AST allow-list + `PRAGMA query_only`
        - **Output**: Cap-breach & metric SQL + results
        """)

    with col3:
        st.markdown("#### 🛡️ Risk Synthesizer")
        st.markdown("""
        - **Role**: Cross-Domain Scorecard
        - **Inputs**: Legal + Finance findings
        - **Output**: `RiskScorecard` (severity, dimensions, actions)
        """)

    st.markdown("---")
    st.markdown("### 🔒 Security Guardrails")
    st.info("""
    **SQL Injection Prevention**: Generated SQL is parsed by `sqlglot` into a single-statement
    read-only `SELECT`/`UNION` AST strictly over the `vendors` and `invoices` allow-list.

    **Authentication**: JWT tokens (HS256) with Argon2 hashing (`pwdlib`) and refresh token rotation.

    **Rate Limiting**: Configured requests/minute per client IP via SlowAPI.

    **Read-Only DB Isolation**: Finance uses `PRAGMA query_only = ON` on local SQLite or the
    `readonly_agent` PostgreSQL role in Docker.
    """)

# ── Tab 2: Contract Index ─────────────────────────────────────────
with tab2:
    st.markdown("### 📄 Indexed Contract Documents")

    contracts = api_get("/analytics/vendors") if render_inline_login("xai_contracts") else None
    if contracts:
        df = pd.DataFrame(contracts)

        # Filters
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            type_filter = st.multiselect(
                "Contract Type",
                df["contract_type"].unique().tolist(),
                default=df["contract_type"].unique().tolist()
            )
        with fc2:
            gdpr_filter = st.selectbox("GDPR Status", ["All", "Compliant", "Missing"])
        with fc3:
            risk_filter = st.multiselect(
                "Risk Tier",
                df["risk_tier"].unique().tolist() if "risk_tier" in df.columns else [],
                default=df["risk_tier"].unique().tolist() if "risk_tier" in df.columns else []
            )

        filtered = df[df["contract_type"].isin(type_filter)]
        if gdpr_filter == "Compliant":
            filtered = filtered[filtered["include_gdpr"].astype(bool)]
        elif gdpr_filter == "Missing":
            filtered = filtered[~filtered["include_gdpr"].astype(bool)]
        if risk_filter and "risk_tier" in df.columns:
            filtered = filtered[filtered["risk_tier"].isin(risk_filter)]

        display_cols = ["vendor_id", "vendor_name", "country", "contract_type",
                        "monthly_cap", "late_fee_pct", "include_gdpr", "risk_tier"]
        available_cols = [c for c in display_cols if c in filtered.columns]

        st.dataframe(
            filtered[available_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "monthly_cap": st.column_config.NumberColumn("Monthly Cap (INR)", format="₹%d"),
                "late_fee_pct": st.column_config.NumberColumn("Late Fee %", format="%d%%"),
                "include_gdpr": st.column_config.CheckboxColumn("GDPR"),
            }
        )

        st.caption(f"Showing {len(filtered)} of {len(df)} contracts")
    elif st.session_state.get("auth_token"):
        st.warning("Contract metadata not found.")

# ── Tab 3: Query History ──────────────────────────────────────────
with tab3:
    st.markdown("### 🗃️ Persisted Audit & Query History")

    history_payload = api_get("/query/history", params={"limit": 50}) if st.session_state.get("auth_token") else None
    persisted_records = (history_payload or {}).get("records", []) if isinstance(history_payload, dict) else []

    if persisted_records:
        for idx, rec in enumerate(persisted_records):
            sev = rec.get("overall_severity") or "INFO"
            q_preview = str(rec.get("query_text", ""))[:80]
            with st.expander(f"[{sev}] {q_preview} · {str(rec.get('created_at', ''))[:19]}", expanded=(idx < 2)):
                st.markdown(f"**Query:** {rec.get('query_text', '')}")
                st.markdown(f"**Response:** {str(rec.get('answer', ''))[:1000]}")
                if rec.get("risk_scorecard"):
                    sc = rec["risk_scorecard"]
                    st.caption(
                        f"Severity: {sc.get('overall_severity', '?')} | "
                        f"Method: {sc.get('synthesis_method', '?')}"
                    )
                if rec.get("sql_queries"):
                    st.markdown("**SQL Queries:**")
                    for q in rec["sql_queries"]:
                        st.code(q, language="sql")
                if rec.get("cited_sources"):
                    st.markdown("**Sources:**")
                    for s in rec["cited_sources"]:
                        st.markdown(f"- {s.get('filename', '?')} p.{s.get('page_number', '?')}")
                if rec.get("agent_trace"):
                    st.markdown("**Agent Trace:**")
                    for step in rec["agent_trace"]:
                        st.caption(f"• **{step.get('agent', '?')}**: {str(step.get('action', ''))[:200]}")
    elif "chat_history" in st.session_state and st.session_state.chat_history:
        for i, msg in enumerate(reversed(st.session_state.chat_history)):
            if msg["role"] == "user":
                with st.expander(f"🧑‍💼 Query: {msg['content'][:80]}...", expanded=(i < 2)):
                    st.markdown(f"**Query:** {msg['content']}")

                    idx = len(st.session_state.chat_history) - 1 - i
                    if idx + 1 < len(st.session_state.chat_history):
                        resp = st.session_state.chat_history[idx + 1]
                        if resp["role"] == "assistant":
                            st.markdown(f"**Response:** {resp['content'][:500]}")

                            if "metadata" in resp:
                                meta = resp["metadata"]
                                if meta.get("sql_queries"):
                                    st.markdown("**SQL Queries:**")
                                    for q in meta["sql_queries"]:
                                        st.code(q, language="sql")
                                if meta.get("cited_sources"):
                                    st.markdown("**Sources:**")
                                    for s in meta["cited_sources"]:
                                        st.markdown(f"- {s.get('filename', '?')} p.{s.get('page_number', '?')}")
                                st.caption(f"Iterations: {meta.get('iterations', '?')}")
    else:
        st.info("No queries recorded yet. Sign in and run an audit in Chat, Proof View, or Upload & Audit.")

# ── Tab 4: Feedback Analytics ─────────────────────────────────────
with tab4:
    st.markdown("### 📊 User Feedback (RLHF Loop)")

    token = st.session_state.get("auth_token")
    if not token:
        st.info("Log in on the Proviso home page to view persisted feedback.")
    else:
        try:
            response = requests.get(
                f"{API_URL}/feedback",
                headers={"Authorization": f"Bearer {token}"},
                timeout=10,
            )
            response.raise_for_status()
            records = response.json().get("records", [])
        except requests.RequestException:
            records = None
            st.error("Persisted feedback could not be loaded from the API.")

        if records:
            fb_df = pd.DataFrame(records)
            avg_rating = fb_df["rating"].mean()

            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                st.metric("Total Feedback", len(records))
            with fc2:
                st.metric("Average Rating", f"{avg_rating:.1f}/5.0")
            with fc3:
                st.metric("Positive (4-5)", len(fb_df[fb_df["rating"] >= 4]))

            # Rating distribution
            if len(fb_df) > 0:
                import plotly.express as px
                fig = px.histogram(fb_df, x="rating", nbins=5,
                                   color_discrete_sequence=["#667eea"])
                fig.update_layout(
                    height=300,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#ccc"),
                    xaxis_title="Rating",
                    yaxis_title="Count",
                )
                st.plotly_chart(fig, use_container_width=True)

            st.dataframe(fb_df, use_container_width=True, hide_index=True)
        else:
            st.info("No feedback recorded yet.")

# ── Sidebar ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔍 XAI Controls")
    st.markdown("""
    **Explainability Features:**
    - 📄 Source citations (PDF + page)
    - 🗃️ SQL query visibility
    - 🔗 Full agent decision trace
    - 📊 User feedback analytics
    - 🔒 Security audit log
    """)

    st.markdown("---")
    st.markdown("#### 🔗 Quick Links")
    api_url = os.getenv("BACKEND_API_URL", "http://localhost:8000")
    st.markdown(f"- [API Docs]({api_url}/docs)")
    st.markdown(f"- [Health Check]({api_url}/health)")

    langsmith_url = os.getenv("LANGSMITH_URL", "https://smith.langchain.com")
    st.markdown(f"- [LangSmith Traces]({langsmith_url})")
