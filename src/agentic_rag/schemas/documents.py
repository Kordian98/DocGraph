"""Document and chunk schemas used across ingestion and vector storage."""

from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, Field

DocumentType = Literal["markdown", "openapi", "adr", "runbook"]


class ChunkMetadata(BaseModel):
    """Structured metadata attached to every indexed chunk."""

    project_id: str = Field(
        default="default",
        min_length=1,
        max_length=128,
        description="Project namespace isolating multi-repository documentation.",
    )
    source_file: str = Field(..., description="Repository-relative source file path.")
    doc_type: DocumentType = Field(..., description="Logical category of technical document.")
    section_header: str | None = Field(
        default=None,
        description="Heading hierarchy or OpenAPI operation title.",
    )
    endpoint_path: str | None = Field(
        default=None,
        description="OpenAPI endpoint path (e.g., /v2/webhooks) when applicable.",
    )
    http_method: str | None = Field(
        default=None,
        description="Upper-case HTTP method (GET, POST, etc.) when applicable.",
    )
    operation_id: str | None = Field(
        default=None,
        description="OpenAPI operationId when applicable.",
    )
    adr_id: str | None = Field(
        default=None,
        description="Architecture Decision Record identifier (e.g., ADR-001).",
    )
    chunk_index: int = Field(default=0, ge=0, description="Zero-based chunk order within the file.")
    contains_code: bool = Field(
        default=False,
        description="Whether the chunk contains a fenced code block or schema.",
    )
    contains_table: bool = Field(
        default=False,
        description="Whether the chunk contains a Markdown table.",
    )


class DocumentChunk(BaseModel):
    """A self-contained, structure-preserving unit of technical knowledge."""

    chunk_id: str = Field(
        ..., description="Deterministic identifier derived from source & content."
    )
    content: str = Field(..., min_length=1, description="Chunk body text.")
    content_hash: str = Field(..., description="SHA-256 hash of normalized content.")
    metadata: ChunkMetadata
    embedding: list[float] | None = Field(
        default=None,
        description="Dense vector embedding assigned during ingestion.",
    )

    @classmethod
    def create(cls, content: str, metadata: ChunkMetadata) -> "DocumentChunk":
        """Build a chunk with deterministic hash and identifier."""
        normalized = " ".join(content.strip().split())
        content_hash = sha256(normalized.encode("utf-8")).hexdigest()
        raw_id = f"{metadata.project_id}:{metadata.source_file}:{metadata.chunk_index}:{content_hash[:16]}"
        chunk_id = sha256(raw_id.encode("utf-8")).hexdigest()[:24]
        return cls(
            chunk_id=chunk_id,
            content=content.strip(),
            content_hash=content_hash,
            metadata=metadata,
        )
