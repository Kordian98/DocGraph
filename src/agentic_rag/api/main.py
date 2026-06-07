"""FastAPI application factory, lifecycle management, and observability middleware."""

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agentic_rag import __version__
from agentic_rag.api.dependencies import AppContainer
from agentic_rag.api.routes import chat, health, ingest
from agentic_rag.config import Settings, get_settings
from agentic_rag.db.checkpointer import PostgresCheckpointerManager
from agentic_rag.db.engine import DatabasePoolManager, init_database_schema
from agentic_rag.db.repository import PostgresDocumentRepository
from agentic_rag.graph.nodes import AgentWorkflowNodes, LLMAgentBrain
from agentic_rag.graph.workflow import build_agent_graph, build_tracing_callbacks
from agentic_rag.ingestion.pipeline import IngestionPipeline
from agentic_rag.logging import configure_logging, get_logger
from agentic_rag.providers.factory import build_chat_model, build_embeddings
from agentic_rag.retrieval.hybrid import HybridRetriever
from agentic_rag.retrieval.reranker import build_reranker

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    container_override: AppContainer | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, log_format=cfg.log_format)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if container_override is not None:
            app_instance.state.container = container_override
            yield
            return

        db_manager = DatabasePoolManager(database_url=cfg.database_url)
        cp_manager = PostgresCheckpointerManager(database_url=cfg.database_url)
        pool = await db_manager.start()
        await init_database_schema(pool, embedding_dimensions=cfg.embedding_dimensions)
        checkpointer = await cp_manager.start()

        repository = PostgresDocumentRepository(pool)
        embeddings = build_embeddings(cfg)
        reranker = build_reranker(cfg)

        ingestion_pipeline = IngestionPipeline(
            repository=repository,
            embeddings=embeddings,
            max_chars=cfg.chunk_max_chars,
            dedup_cosine_threshold=cfg.dedup_cosine_threshold,
        )
        retriever = HybridRetriever(
            repository=repository,
            embeddings=embeddings,
            reranker=reranker,
            top_k_dense=cfg.retrieval_top_k_dense,
            top_k_sparse=cfg.retrieval_top_k_sparse,
            final_top_k=cfg.retrieval_final_top_k,
            rrf_k=cfg.rrf_k,
            dedup_threshold=cfg.dedup_cosine_threshold,
        )
        brain = LLMAgentBrain(
            fast_llm=build_chat_model(cfg, role="fast"),
            main_llm=build_chat_model(cfg, role="main"),
            fast_model_name=cfg.active_fast_model,
            main_model_name=cfg.active_main_model,
        )
        nodes = AgentWorkflowNodes(retriever=retriever, brain=brain)
        graph = build_agent_graph(nodes=nodes, checkpointer=checkpointer)
        callbacks = build_tracing_callbacks(cfg)

        app_instance.state.container = AppContainer(
            settings=cfg,
            repository=repository,
            ingestion_pipeline=ingestion_pipeline,
            retriever=retriever,
            graph=graph,
            callbacks=callbacks,
        )
        logger.info(
            "api_lifespan_started",
            llm_provider=cfg.llm_provider,
            embedding_provider=cfg.embedding_provider,
        )
        try:
            yield
        finally:
            await cp_manager.close()
            await db_manager.close()

    fastapi_app = FastAPI(
        title="DocGraph API",
        version=__version__,
        description=("Agentic RAG service for Markdown docs, OpenAPI specs, ADRs, and runbooks."),
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.middleware("http")
    async def request_logging_middleware(request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        started = time.perf_counter()
        response: Response = await call_next(request)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
        return response

    @fastapi_app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        status_code = int(getattr(exc, "status_code", 500) or 500)
        if status_code not in {400, 401, 403, 404, 422, 429, 502, 503}:
            status_code = 500
        logger.error(
            "api_unhandled_error",
            path=request.url.path,
            error_type=type(exc).__name__,
            status_code=status_code,
            error=str(exc),
        )
        return JSONResponse(
            status_code=status_code,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    fastapi_app.include_router(health.router)
    fastapi_app.include_router(ingest.router)
    fastapi_app.include_router(chat.router)
    return fastapi_app


app = create_app()
