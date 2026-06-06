"""LangGraph StateGraph assembly, conditional routing edges, and tracing callbacks."""

from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from agentic_rag.config import Settings
from agentic_rag.graph.nodes import AgentWorkflowNodes
from agentic_rag.graph.state import AgentState
from agentic_rag.logging import get_logger

logger = get_logger(__name__)


def route_after_analysis(
    state: AgentState,
) -> Literal["request_clarification", "retrieve_and_rerank"]:
    """Route ambiguous queries to clarification; all others to hybrid retrieval."""
    if state.get("route") == "clarify":
        return "request_clarification"
    return "retrieve_and_rerank"


def route_after_grading(
    state: AgentState,
) -> Literal["generate_answer", "rewrite_query", "abstain"]:
    """CRAG conditional edge enforcing a hard retry ceiling before controlled abstention."""
    grade = state.get("retrieval_grade")
    if grade is not None and grade.is_sufficient and state.get("relevant_chunks"):
        return "generate_answer"
    if state.get("retry_count", 0) < state.get("max_retries", 2):
        return "rewrite_query"
    return "abstain"


def route_after_groundedness(
    state: AgentState,
) -> Literal["finalize_answer", "generate_answer", "abstain"]:
    """Hallucination guard edge: pass, bounded regeneration, or controlled abstention."""
    check = state.get("groundedness")
    if check is not None and check.is_grounded:
        return "finalize_answer"
    if state.get("generation_retry_count", 0) < state.get("max_generation_retries", 1):
        return "generate_answer"
    return "abstain"


def build_agent_graph(
    nodes: AgentWorkflowNodes,
    checkpointer: Any = None,
) -> Any:
    """Compile the stateful Agentic RAG LangGraph workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("analyze_query", nodes.analyze_query)
    graph.add_node("request_clarification", nodes.request_clarification)
    graph.add_node("retrieve_and_rerank", nodes.retrieve_and_rerank)
    graph.add_node("grade_retrieval", nodes.grade_retrieval)
    graph.add_node("rewrite_query", nodes.rewrite_query)
    graph.add_node("generate_answer", nodes.generate_answer)
    graph.add_node("verify_groundedness", nodes.verify_groundedness)
    graph.add_node("finalize_answer", nodes.finalize_answer)
    graph.add_node("abstain", nodes.abstain)

    graph.add_edge(START, "analyze_query")
    graph.add_conditional_edges(
        "analyze_query",
        route_after_analysis,
        {
            "request_clarification": "request_clarification",
            "retrieve_and_rerank": "retrieve_and_rerank",
        },
    )
    graph.add_edge("request_clarification", END)

    graph.add_edge("retrieve_and_rerank", "grade_retrieval")
    graph.add_conditional_edges(
        "grade_retrieval",
        route_after_grading,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "abstain": "abstain",
        },
    )
    graph.add_edge("rewrite_query", "retrieve_and_rerank")

    graph.add_edge("generate_answer", "verify_groundedness")
    graph.add_conditional_edges(
        "verify_groundedness",
        route_after_groundedness,
        {
            "finalize_answer": "finalize_answer",
            "generate_answer": "generate_answer",
            "abstain": "abstain",
        },
    )
    graph.add_edge("finalize_answer", END)
    graph.add_edge("abstain", END)

    return graph.compile(checkpointer=checkpointer)


def build_tracing_callbacks(settings: Settings) -> list[Any]:
    """Attach optional Langfuse callback handler (LangSmith runs automatically via env vars)."""
    callbacks: list[Any] = []
    if settings.langfuse_enabled and settings.langfuse_public_key and settings.langfuse_secret_key:
        try:
            from langfuse.callback import CallbackHandler

            callbacks.append(
                CallbackHandler(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
            )
        except Exception as exc:
            logger.warning("langfuse_callback_init_failed", error=str(exc))
    return callbacks
