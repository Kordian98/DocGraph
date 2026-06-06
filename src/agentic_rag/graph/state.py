"""LangGraph AgentState definition and initial state factory."""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

from agentic_rag.schemas.documents import DocumentType
from agentic_rag.schemas.graph import (
    Citation,
    ExecutionMetrics,
    GroundednessCheck,
    RetrievalGrade,
    RetrievedChunk,
)


class AgentState(TypedDict):
    """Typed state passed across all nodes in the Agentic RAG LangGraph workflow."""

    messages: Annotated[list[AnyMessage], add_messages]
    thread_id: str
    original_query: str
    project_id: str | None
    doc_type_filter: DocumentType | None
    max_retries: int
    max_generation_retries: int

    # Query analysis & decomposition
    route: Literal["clarify", "retrieve"]
    clarification_question: str | None
    sub_queries: list[str]
    active_queries: list[str]

    # Retrieval & CRAG loop
    retrieved_chunks: list[RetrievedChunk]
    relevant_chunks: list[RetrievedChunk]
    retrieval_grade: RetrievalGrade | None
    retry_count: int

    # Generation & Hallucination Guard
    draft_answer: str
    citations: list[Citation]
    groundedness: GroundednessCheck | None
    generation_retry_count: int

    # Final output & telemetry
    final_answer: str
    status: Literal["answered", "clarification_needed", "abstained"]
    abstention_reason: str | None
    metrics: ExecutionMetrics


def build_initial_state(
    query: str,
    thread_id: str,
    project_id: str | None = None,
    doc_type_filter: DocumentType | None = None,
    max_retries: int = 2,
    max_generation_retries: int = 1,
) -> AgentState:
    """Create a fresh initial AgentState for a user request."""
    return AgentState(
        messages=[HumanMessage(content=query)],
        thread_id=thread_id,
        original_query=query,
        project_id=project_id,
        doc_type_filter=doc_type_filter,
        max_retries=max_retries,
        max_generation_retries=max_generation_retries,
        route="retrieve",
        clarification_question=None,
        sub_queries=[],
        active_queries=[],
        retrieved_chunks=[],
        relevant_chunks=[],
        retrieval_grade=None,
        retry_count=0,
        draft_answer="",
        citations=[],
        groundedness=None,
        generation_retry_count=0,
        final_answer="",
        status="abstained",
        abstention_reason=None,
        metrics=ExecutionMetrics(),
    )
