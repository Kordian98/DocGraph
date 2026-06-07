"""Application dependency container wired during FastAPI lifespan or tests."""

from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from agentic_rag.config import Settings
from agentic_rag.db.repository import DocumentStore
from agentic_rag.ingestion.pipeline import IngestionPipeline
from agentic_rag.retrieval.hybrid import HybridRetriever


@dataclass
class AppContainer:
    """Runtime services attached to FastAPI app.state."""

    settings: Settings
    repository: DocumentStore
    ingestion_pipeline: IngestionPipeline
    retriever: HybridRetriever
    graph: Any
    callbacks: list[Any] = field(default_factory=list)


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency returning the initialized AppContainer."""
    container: AppContainer | None = getattr(request.app.state, "container", None)
    if container is None:
        raise RuntimeError("Application container is not initialized.")
    return container
