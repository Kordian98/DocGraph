"""Standalone FastMCP server compatible with Claude Code, Codex, and Cursor.

Connects directly to PostgreSQL + pgvector (no running FastAPI server required) and exposes
multi-project tools and prompts:
1. ingest_docs: Deterministically chunk, deduplicate, and index a local docs folder under project_id
2. list_projects: List all indexed project namespaces and chunk counts
3. delete_project: Remove all indexed chunks for a specific project namespace
4. search_technical_docs: Hybrid RRF retrieval + reranking scoped to project_id
5. ask_technical_docs: Full self-verifying LangGraph CRAG workflow with inline citations
6. grep_source_code: Read-only ripgrep symbol lookup (source code is never vectorized)
7. Prompt `ingest-docs`: Guided slash-command flow asking for project_id and docs folder path
"""

import asyncio
import uuid
from dataclasses import dataclass
from typing import Any

from mcp.server.mcpserver import MCPServer as FastMCP

from agentic_rag.config import Settings, get_settings
from agentic_rag.db.checkpointer import PostgresCheckpointerManager
from agentic_rag.db.engine import DatabasePoolManager, init_database_schema
from agentic_rag.db.repository import DocumentStore, PostgresDocumentRepository
from agentic_rag.graph.nodes import AgentWorkflowNodes, LLMAgentBrain
from agentic_rag.graph.state import build_initial_state
from agentic_rag.graph.workflow import build_agent_graph, build_tracing_callbacks
from agentic_rag.ingestion.pipeline import IngestionPipeline
from agentic_rag.providers.factory import build_chat_model, build_embeddings
from agentic_rag.retrieval.grep_tool import grep_codebase
from agentic_rag.retrieval.hybrid import HybridRetriever
from agentic_rag.retrieval.reranker import build_reranker
from agentic_rag.schemas.documents import DocumentType


@dataclass
class _MCPRuntime:
    """In-process DocGraph runtime used directly by the MCP server."""

    repository: DocumentStore
    ingestion_pipeline: IngestionPipeline
    retriever: HybridRetriever
    graph: Any
    callbacks: list[Any]


class _LazyMCPRuntimeProvider:
    """Lazily initializes PostgreSQL + pgvector + LangGraph when MCP runs standalone."""

    def __init__(
        self,
        settings: Settings,
        runtime: _MCPRuntime | None = None,
    ) -> None:
        self.settings = settings
        self._runtime = runtime
        self._lock = asyncio.Lock()

    async def get(self) -> _MCPRuntime:
        if self._runtime is not None:
            return self._runtime

        async with self._lock:
            if self._runtime is not None:
                return self._runtime

            cfg = self.settings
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

            self._runtime = _MCPRuntime(
                repository=repository,
                ingestion_pipeline=ingestion_pipeline,
                retriever=retriever,
                graph=graph,
                callbacks=callbacks,
            )
            return self._runtime


def create_mcp_server(
    settings: Settings | None = None,
    repository: DocumentStore | None = None,
    ingestion_pipeline: IngestionPipeline | None = None,
    retriever: HybridRetriever | None = None,
    graph: Any = None,
) -> FastMCP:
    """Create a standalone DocGraph MCP server with multi-project ingestion and RAG tools."""
    cfg = settings or get_settings()
    injected_runtime = (
        _MCPRuntime(
            repository=repository,
            ingestion_pipeline=ingestion_pipeline,
            retriever=retriever,
            graph=graph,
            callbacks=[],
        )
        if (
            repository is not None
            and ingestion_pipeline is not None
            and retriever is not None
            and graph is not None
        )
        else None
    )
    runtime_provider = _LazyMCPRuntimeProvider(settings=cfg, runtime=injected_runtime)

    mcp = FastMCP(
        name="docgraph",
        instructions=(
            "Multi-project technical documentation RAG server. Use `ingest_docs` to index a "
            "repository's Markdown, OpenAPI, ADR, and runbook files under a `project_id` "
            "(e.g. 'blokheads'), `list_projects` to inspect indexed projects, "
            "`search_technical_docs` or `ask_technical_docs` with `project_id` to query grounded "
            "docs with citations, and `grep_source_code` for exact read-only code symbol search."
        ),
    )

    @mcp.prompt(
        name="ingest-docs",
        description=(
            "Guided workflow to index a repository's technical documentation (Markdown, OpenAPI, "
            "ADRs, runbooks) into DocGraph under a dedicated project_id."
        ),
    )
    def ingest_docs_prompt(
        project_id: str = "",
        directory_path: str = "",
    ) -> str:
        """Return instructions prompting for project_id and docs folder before running ingest_docs."""
        missing: list[str] = []
        if not project_id.strip():
            missing.append("project_id (e.g., repository or service name like `blokheads`)")
        if not directory_path.strip():
            missing.append(
                "directory_path (path to the folder containing Markdown, OpenAPI, ADRs, or runbooks, e.g., `./docs`)"
            )

        if missing:
            missing_list = "\n".join(f"- {item}" for item in missing)
            return (
                "You are running the DocGraph `/ingest-docs` workflow.\n"
                "Ask the user concisely for the missing parameter(s) before indexing:\n"
                f"{missing_list}\n\n"
                "Once confirmed, call the `ingest_docs` MCP tool with `project_id`, "
                "`directory_path`, and `force_reindex=true` if they want to refresh existing docs, "
                "then report how many files and chunks were indexed and deduplicated."
            )

        return (
            f"Run the DocGraph `ingest_docs` MCP tool now with:\n"
            f"- project_id: `{project_id}`\n"
            f"- directory_path: `{directory_path}`\n"
            f"- force_reindex: `true`\n\n"
            "After completion, summarize files processed, chunks indexed, chunks deduplicated, "
            "and any errors."
        )

    @mcp.prompt(
        name="update-document",
        description=(
            "Guided workflow to incrementally update (or remove if deleted) a single document "
            "inside a DocGraph project without re-indexing unchanged files."
        ),
    )
    def update_document_prompt(
        project_id: str = "",
        file_path: str = "",
        base_dir: str = "",
    ) -> str:
        """Return instructions prompting for project_id and file_path before calling update_document."""
        missing: list[str] = []
        if not project_id.strip():
            missing.append("project_id (e.g., `blokheads`)")
        if not file_path.strip():
            missing.append("file_path (absolute path to the edited or deleted document file)")

        if missing:
            missing_list = "\n".join(f"- {item}" for item in missing)
            return (
                "You are running the DocGraph `/update-document` workflow.\n"
                "Ask the user concisely for the missing parameter(s):\n"
                f"{missing_list}\n"
                "- Optional: `base_dir` (the docs root folder so the relative `source_file` key matches existing chunks)\n\n"
                "Once confirmed, call the `update_document` MCP tool and report whether the "
                "document was updated, unchanged, or deleted."
            )

        base_line = f"- base_dir: `{base_dir}`\n" if base_dir.strip() else ""
        return (
            f"Run the DocGraph `update_document` MCP tool now with:\n"
            f"- project_id: `{project_id}`\n"
            f"- file_path: `{file_path}`\n"
            f"{base_line}\n"
            "Report the action taken (`updated`, `unchanged`, or `deleted`), chunks deleted, "
            "and chunks indexed."
        )

    @mcp.tool()
    async def ingest_docs(
        directory_path: str,
        project_id: str = "default",
        force_reindex: bool = False,
        prune_deleted: bool = False,
    ) -> dict[str, Any]:
        """Incrementally chunk, embed, deduplicate, and index docs for a specific project_id.

        Skips unchanged files automatically when force_reindex=False. Set prune_deleted=True
        to remove chunks for files deleted from disk.
        """
        rt = await runtime_provider.get()
        result = await rt.ingestion_pipeline.ingest_directory(
            directory_path=directory_path,
            force_reindex=force_reindex,
            project_id=project_id,
            prune_deleted=prune_deleted,
        )
        return result.model_dump()

    @mcp.tool()
    async def update_document(
        file_path: str,
        project_id: str = "default",
        base_dir: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Incrementally update (or delete if removed on disk) a single technical document."""
        rt = await runtime_provider.get()
        result = await rt.ingestion_pipeline.update_document(
            file_path=file_path,
            project_id=project_id,
            base_dir=base_dir,
            force=force,
        )
        return result.model_dump()

    @mcp.tool()
    async def list_projects() -> dict[str, Any]:
        """List all indexed DocGraph project namespaces with file and chunk counts."""
        rt = await runtime_provider.get()
        projects = await rt.repository.list_projects()
        return {
            "total_projects": len(projects),
            "projects": [p.model_dump(mode="json") for p in projects],
        }

    @mcp.tool()
    async def delete_project(project_id: str) -> dict[str, Any]:
        """Delete all indexed documentation chunks belonging to a project_id."""
        rt = await runtime_provider.get()
        deleted = await rt.repository.delete_project(project_id)
        return {"project_id": project_id, "deleted_chunks": deleted}

    @mcp.tool()
    async def search_technical_docs(
        query: str,
        project_id: str | None = None,
        doc_type: DocumentType | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Run hybrid (pgvector dense + FTS keyword + RRF + rerank) search scoped to project_id."""
        rt = await runtime_provider.get()
        chunks = await rt.retriever.retrieve(
            queries=[query],
            original_query=query,
            doc_type=doc_type,
            project_id=project_id,
            top_k=top_k,
        )
        return {
            "project_id": project_id,
            "query": query,
            "count": len(chunks),
            "results": [
                {
                    "chunk_id": c.chunk_id,
                    "project_id": c.project_id,
                    "source_file": c.source_file,
                    "section_header": c.section_header,
                    "doc_type": c.doc_type,
                    "endpoint_path": c.endpoint_path,
                    "http_method": c.http_method,
                    "rrf_score": c.rrf_score,
                    "rerank_score": c.rerank_score,
                    "content": c.content,
                }
                for c in chunks
            ],
        }

    @mcp.tool()
    async def ask_technical_docs(
        query: str,
        project_id: str | None = None,
        thread_id: str | None = None,
        doc_type: DocumentType | None = None,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Ask the self-verifying Agentic RAG workflow and return a grounded, cited answer."""
        rt = await runtime_provider.get()
        effective_thread = thread_id or f"mcp_{uuid.uuid4().hex[:12]}"
        initial = build_initial_state(
            query=query,
            thread_id=effective_thread,
            project_id=project_id,
            doc_type_filter=doc_type,
            max_retries=max_retries,
            max_generation_retries=cfg.graph_max_generation_retries,
        )
        run_config: dict[str, Any] = {"configurable": {"thread_id": effective_thread}}
        if rt.callbacks:
            run_config["callbacks"] = rt.callbacks

        result = await rt.graph.ainvoke(initial, config=run_config)
        grounded = result.get("groundedness")
        return {
            "project_id": project_id,
            "thread_id": effective_thread,
            "status": result.get("status", "abstained"),
            "answer": result.get("final_answer", ""),
            "citations": [c.model_dump() for c in result.get("citations", [])],
            "groundedness_passed": grounded.is_grounded if grounded is not None else None,
            "abstention_reason": result.get("abstention_reason"),
        }

    @mcp.tool()
    def grep_source_code(
        pattern: str,
        root_dir: str | None = None,
        glob: str | None = None,
        max_matches: int = 25,
    ) -> dict[str, Any]:
        """Search raw source code via read-only ripgrep (raw code is never vectorized)."""
        matches = grep_codebase(
            pattern=pattern,
            root_dir=root_dir or cfg.code_grep_root,
            glob=glob,
            max_matches=max_matches,
        )
        return {
            "pattern": pattern,
            "count": len(matches),
            "matches": [m.model_dump() for m in matches],
        }

    return mcp


def main() -> None:
    """Run the FastMCP server over stdio transport (default for Claude Code / Codex / Cursor)."""
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
