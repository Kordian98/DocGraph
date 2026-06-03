"""Structured Pydantic v2 models used inside the LangGraph agent workflow."""

from typing import Literal

from pydantic import BaseModel, Field

from agentic_rag.schemas.documents import DocumentType


class RetrievedChunk(BaseModel):
    """A retrieved and scored chunk passed through the CRAG pipeline."""

    chunk_id: str
    content: str
    project_id: str = "default"
    source_file: str
    section_header: str | None = None
    doc_type: DocumentType = "markdown"
    endpoint_path: str | None = None
    http_method: str | None = None
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class QueryAnalysis(BaseModel):
    """Structured output of the Query Analyzer / Router node."""

    intent: Literal["clarify", "retrieve"] = Field(
        ...,
        description="Use 'clarify' only when the query is genuinely too ambiguous to search.",
    )
    clarification_question: str | None = Field(
        default=None,
        description="Concise question asking the user to disambiguate, when intent == 'clarify'.",
    )
    sub_queries: list[str] = Field(
        default_factory=list,
        description="1 to 4 focused search sub-queries preserving exact technical identifiers.",
    )
    reasoning: str = Field(..., description="Brief rationale for routing and decomposition.")


class RetrievalGrade(BaseModel):
    """Structured output of the CRAG Retrieval Grader node."""

    is_sufficient: bool = Field(
        ...,
        description="True if retrieved chunks contain concrete evidence to answer the query.",
    )
    relevant_chunk_ids: list[str] = Field(
        default_factory=list,
        description="IDs of chunks that directly contribute evidence toward the answer.",
    )
    missing_information: str | None = Field(
        default=None,
        description="Specific missing facts needed when is_sufficient is False.",
    )
    reasoning: str = Field(..., description="Concise justification for the grading decision.")


class QueryRewrite(BaseModel):
    """Structured output of the Query Rewriter node."""

    rewritten_queries: list[str] = Field(
        ...,
        min_length=1,
        max_length=4,
        description="Targeted reformulations focusing on missing facts and exact technical terms.",
    )
    reasoning: str = Field(..., description="Why the rewritten queries should improve recall.")


class Citation(BaseModel):
    """An explicit citation linking an answer claim to a verified source chunk."""

    chunk_id: str
    source_file: str
    section_header: str | None = None
    endpoint_path: str | None = None
    quote_excerpt: str = Field(
        default="",
        description="Short verbatim snippet from the chunk supporting the claim.",
    )


class GroundedAnswer(BaseModel):
    """Structured output of the Grounded Generator node."""

    answer: str = Field(
        ...,
        description="Answer strictly backed by retrieved chunks with inline [source_file] citations.",
    )
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="IDs of retrieved chunks cited in the answer.",
    )


class GroundednessCheck(BaseModel):
    """Structured output of the Hallucination / Groundedness Guard node."""

    is_grounded: bool = Field(
        ...,
        description="True only if every factual claim, code snippet, and API parameter is backed by context.",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="List of specific claims not supported by the retrieved chunks.",
    )
    reasoning: str = Field(..., description="Concise audit explanation.")


class ExecutionMetrics(BaseModel):
    """Operational telemetry collected during a single graph execution."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    latency_ms: float = 0.0
    node_timings_ms: dict[str, float] = Field(default_factory=dict)
