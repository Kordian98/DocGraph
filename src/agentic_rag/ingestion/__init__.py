"""Deterministic ingestion pipeline (zero LLM calls)."""

from agentic_rag.ingestion.dedup import DeduplicationStats, deduplicate_chunks
from agentic_rag.ingestion.pipeline import IngestionPipeline

__all__ = ["DeduplicationStats", "IngestionPipeline", "deduplicate_chunks"]
