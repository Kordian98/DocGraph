"""FastAPI request, response, and SSE event contracts."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from agentic_rag.schemas.documents import DocumentType
from agentic_rag.schemas.graph import Citation, ExecutionMetrics


class HealthResponse(BaseModel):
    """Response contract for GET /health."""

    status: Literal["ok", "degraded"]
    postgres: bool
    pgvector: bool
    indexed_chunks: int
    llm_provider: str
    embedding_provider: str


class IngestRequest(BaseModel):
    """Request contract for POST /v1/ingest."""

    project_id: str = Field(
        default="default",
        min_length=1,
        max_length=128,
        description="Project namespace (e.g., 'blokheads', 'paypulse') to isolate indexed docs.",
    )
    directory_path: str = Field(
        default="sample_docs",
        description="Directory containing Markdown, OpenAPI, ADR, and runbook files.",
    )
    force_reindex: bool = Field(
        default=False,
        description="If true, re-embed and replace all files even if unchanged.",
    )
    prune_deleted: bool = Field(
        default=False,
        description="If true, delete indexed chunks for files that no longer exist on disk.",
    )


class IngestResponse(BaseModel):
    """Response contract for POST /v1/ingest."""

    project_id: str
    files_processed: int
    files_skipped: int = 0
    files_deleted: int = 0
    chunks_created: int
    chunks_deduplicated: int
    chunks_indexed: int
    duration_ms: float
    errors: list[str] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    """Summary of an indexed source file."""

    project_id: str = "default"
    source_file: str
    doc_type: DocumentType
    chunk_count: int
    updated_at: datetime | None = None


class DocumentListResponse(BaseModel):
    """Response contract for GET /v1/documents."""

    total_files: int
    total_chunks: int
    documents: list[DocumentSummary]


class ProjectSummary(BaseModel):
    """Summary of an indexed project namespace."""

    project_id: str
    file_count: int
    chunk_count: int
    updated_at: datetime | None = None


class ProjectListResponse(BaseModel):
    """Response contract for GET /v1/projects."""

    total_projects: int
    projects: list[ProjectSummary]


class UpdateDocumentRequest(BaseModel):
    """Request contract for POST /v1/documents/update."""

    project_id: str = Field(
        default="default",
        min_length=1,
        max_length=128,
        description="Project namespace owning the document.",
    )
    file_path: str = Field(
        ...,
        min_length=1,
        description="Path to the single Markdown, OpenAPI, ADR, or runbook file to update.",
    )
    base_dir: str | None = Field(
        default=None,
        description="Optional docs root used to compute the relative source_file key.",
    )
    force: bool = Field(
        default=False,
        description="Re-embed and replace chunks even if the file content hash is unchanged.",
    )


class UpdateDocumentResponse(BaseModel):
    """Response contract for POST /v1/documents/update."""

    project_id: str
    source_file: str
    action: Literal["updated", "unchanged", "deleted", "unsupported"]
    chunks_deleted: int = 0
    chunks_created: int = 0
    chunks_deduplicated: int = 0
    chunks_indexed: int = 0
    duration_ms: float


class DeleteDocumentResponse(BaseModel):
    """Response contract for DELETE /v1/documents/{source_file}."""

    project_id: str
    source_file: str
    deleted_chunks: int


class ChatRequest(BaseModel):
    """Request contract for POST /v1/chat and POST /v1/chat/stream."""

    query: str = Field(..., min_length=1, max_length=4000)
    project_id: str | None = Field(
        default=None,
        description="Optional project namespace restricting retrieval to one project.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Optional conversation thread ID for LangGraph checkpoint persistence.",
    )
    doc_type_filter: DocumentType | None = Field(
        default=None,
        description="Optional filter restricting retrieval to a specific document type.",
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Hard upper bound on CRAG retrieval retry loops.",
    )


class ChatResponse(BaseModel):
    """Response contract for POST /v1/chat."""

    thread_id: str
    status: Literal["answered", "clarification_needed", "abstained"]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    sub_queries: list[str] = Field(default_factory=list)
    retry_count: int = 0
    groundedness_passed: bool | None = None
    abstention_reason: str | None = None
    metrics: ExecutionMetrics = Field(default_factory=ExecutionMetrics)


class ThreadMessage(BaseModel):
    """A single turn recorded in a LangGraph checkpoint thread."""

    role: Literal["human", "ai", "system"]
    content: str


class ThreadStateResponse(BaseModel):
    """Response contract for GET /v1/threads/{thread_id}."""

    thread_id: str
    found: bool
    status: str | None = None
    messages: list[ThreadMessage] = Field(default_factory=list)
    last_citations: list[Citation] = Field(default_factory=list)
