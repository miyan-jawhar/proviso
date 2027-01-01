"""
LangGraph Orchestration
========================
Compiles the multi-agent StateGraph with supervisor routing.
Entry: supervisor → conditional edges → legal/finance agents → back to supervisor → FINISH
"""

import os
import time
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from app.agents.finance_agent import create_finance_node
from app.agents.legal_agent import create_legal_node
from app.agents.risk_synthesizer import create_risk_synthesizer_node
from app.agents.state import AgentState
from app.agents.supervisor import create_supervisor_node
from app.config import get_settings


class GeminiFailoverLLM:
    """Use fallback Gemini model + bounded transient backoff for timeout/overload resilience."""

    _TRANSIENT_MARKERS = (
        "429",
        "500",
        "502",
        "503",
        "504",
        "UNAVAILABLE",
        "RESOURCE_EXHAUSTED",
        "DEADLINE_EXCEEDED",
        "TIMED OUT",
    )

    def __init__(self, primary: Any, fallback: Any, *, retry_delay: float = 4.0):
        self.primary = primary
        self.fallback = fallback
        self.retry_delay = retry_delay

    def _is_transient(self, exc: Exception) -> bool:
        upper = str(exc).upper()
        return any(marker in upper for marker in self._TRANSIENT_MARKERS)

    def invoke(self, *args, **kwargs):
        try:
            return self.primary.invoke(*args, **kwargs)
        except Exception as primary_exc:
            if not self._is_transient(primary_exc):
                raise
            try:
                return self.fallback.invoke(*args, **kwargs)
            except Exception as fallback_exc:
                if not self._is_transient(fallback_exc):
                    raise
                if self.retry_delay > 0:
                    time.sleep(self.retry_delay)
                return self.primary.invoke(*args, **kwargs)


def _build_llm(settings=None):
    """Build the LLM based on configuration."""
    if settings is None:
        settings = get_settings()

    provider = settings.llm_provider.lower()
    timeout_s = int(getattr(settings, "llm_timeout_seconds", 90))
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is required when LLM_PROVIDER=gemini. "
                "Add a Gemini Developer API key to .env."
            )
        primary = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            api_key=settings.gemini_api_key,
            temperature=0,
            max_retries=0,
            timeout=timeout_s,
        )
        fallback_model = getattr(settings, "gemini_fallback_model", "")
        if fallback_model and fallback_model != settings.gemini_model:
            fallback = ChatGoogleGenerativeAI(
                model=fallback_model,
                api_key=settings.gemini_api_key,
                temperature=0,
                max_retries=0,
                timeout=timeout_s,
            )
            return GeminiFailoverLLM(primary, fallback)
        return primary

    if provider == "openai":
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0,
        )

    if provider == "ollama":
        # Ollama via ChatOpenAI-compatible endpoint
        return ChatOpenAI(
            model=settings.ollama_model,
            base_url=f"{settings.ollama_base_url}/v1",
            api_key="ollama",
            temperature=0,
        )

    raise ValueError(
        "Unsupported LLM_PROVIDER. Choose one of: gemini, openai, ollama."
    )


def _build_vectorstore(settings=None):
    """Build the ChromaDB vector store used by the Legal Agent."""
    if settings is None:
        settings = get_settings()

    # Embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        cache_folder=settings.embedding_cache_dir,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # ChromaDB connection
    if settings.use_local_chroma:
        vectorstore = Chroma(
            collection_name=settings.chroma_collection,
            embedding_function=embeddings,
            persist_directory=settings.local_chroma_dir,
        )
    else:
        chroma_client = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
        )
        vectorstore = Chroma(
            client=chroma_client,
            collection_name=settings.chroma_collection,
            embedding_function=embeddings,
        )

    return vectorstore


def build_graph(settings=None):
    """Build and compile the LangGraph multi-agent graph.

    Returns:
        Compiled LangGraph application ready for invocation.
    """
    if settings is None:
        settings = get_settings()

    # Initialize components
    llm = _build_llm(settings)
    vectorstore = _build_vectorstore(settings)

    # Create agent nodes
    supervisor = create_supervisor_node(llm)
    legal = create_legal_node(
        llm,
        vectorstore,
        min_relevance_score=settings.retrieval_min_relevance_score,
        db_url=settings.database_readonly_url,
    )
    finance = create_finance_node(llm, settings.database_readonly_url)
    risk_synthesizer = create_risk_synthesizer_node(llm)

    # Build the graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("supervisor", supervisor)
    workflow.add_node("legal_agent", legal)
    workflow.add_node("finance_agent", finance)
    workflow.add_node("risk_synthesizer", risk_synthesizer)

    # Routing: supervisor decides next node
    def route_to_agent(state: AgentState) -> str:
        next_node = state.get("next_node", "FINISH")
        if next_node == "FINISH":
            return END
        return next_node

    workflow.add_conditional_edges(
        "supervisor",
        route_to_agent,
        {
            "legal_agent": "legal_agent",
            "finance_agent": "finance_agent",
            "risk_synthesizer": "risk_synthesizer",
            END: END,
        }
    )

    # Sub-agents always return to supervisor for next decision
    workflow.add_edge("legal_agent", "supervisor")
    workflow.add_edge("finance_agent", "supervisor")
    workflow.add_edge("risk_synthesizer", "supervisor")

    # Entry point
    workflow.set_entry_point("supervisor")

    # Compile
    graph = workflow.compile()
    return graph


def invoke_graph(graph, user_query: str) -> dict:
    """Invoke the compiled graph with a user query.

    Args:
        graph: Compiled LangGraph application
        user_query: Natural language query string

    Returns:
        dict with keys: final_report, cited_sources, sql_queries, error_log, messages
    """
    initial_state = {
        "messages": [{"role": "user", "content": user_query}],
        "next_node": "",
        "context_data": {},
        "final_report": "",
        "cited_sources": [],
        "sql_queries": [],
        "error_log": [],
        "review_escalations": [],
        "iteration_count": 0,
        "risk_scorecard": {},
    }

    # Run the graph
    result = graph.invoke(initial_state)

    # Extract risk_scorecard from top-level state or final context_data
    final_context = result.get("context_data", {})
    scorecard = result.get("risk_scorecard") or final_context.get("risk_scorecard")
    return {
        "final_report": result.get("final_report", ""),
        "cited_sources": result.get("cited_sources", []),
        "sql_queries": result.get("sql_queries", []),
        "error_log": result.get("error_log", []),
        "review_escalations": result.get("review_escalations", []),
        "messages": result.get("messages", []),
        "iterations": result.get("iteration_count", 0),
        "risk_scorecard": scorecard,
    }
