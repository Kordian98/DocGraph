"""Health and readiness probe endpoint."""

from fastapi import APIRouter, Depends

from agentic_rag.api.dependencies import AppContainer, get_container
from agentic_rag.schemas.api import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness and readiness check")
async def health_check(container: AppContainer = Depends(get_container)) -> HealthResponse:
    """Report PostgreSQL connectivity, pgvector status, and indexed chunk count."""
    pg_ok, pgvector_ok, chunk_count = await container.repository.health_check()
    return HealthResponse(
        status="ok" if (pg_ok and pgvector_ok) else "degraded",
        postgres=pg_ok,
        pgvector=pgvector_ok,
        indexed_chunks=chunk_count,
        llm_provider=container.settings.llm_provider,
        embedding_provider=container.settings.embedding_provider,
    )
