"""Integration contract tests for FastAPI endpoints, SSE streaming, checkpoints, and FastMCP."""

from fastapi.testclient import TestClient

from agentic_rag.api.dependencies import AppContainer
from agentic_rag.api.main import create_app
from agentic_rag.config import Settings
from agentic_rag.db.checkpointer import PostgresCheckpointerManager
from agentic_rag.db.repository import InMemoryDocumentRepository
from agentic_rag.graph.nodes import AgentWorkflowNodes, HeuristicOfflineBrain
from agentic_rag.graph.workflow import build_agent_graph
from agentic_rag.ingestion.pipeline import IngestionPipeline
from agentic_rag.mcp.server import create_mcp_server
from agentic_rag.providers.factory import DeterministicHashEmbeddings
from agentic_rag.retrieval.hybrid import HybridRetriever


def _build_test_container() -> AppContainer:
    settings = Settings(app_env="test", log_format="console")
    repo = InMemoryDocumentRepository()
    embeddings = DeterministicHashEmbeddings(dimensions=384)
    pipeline = IngestionPipeline(repository=repo, embeddings=embeddings)
    retriever = HybridRetriever(repository=repo, embeddings=embeddings)
    nodes = AgentWorkflowNodes(retriever=retriever, brain=HeuristicOfflineBrain())
    graph = build_agent_graph(
        nodes=nodes,
        checkpointer=PostgresCheckpointerManager.create_memory_checkpointer(),
    )
    return AppContainer(
        settings=settings,
        repository=repo,
        ingestion_pipeline=pipeline,
        retriever=retriever,
        graph=graph,
    )


def test_fastapi_full_lifecycle_ingest_chat_sse_threads_and_delete() -> None:
    container = _build_test_container()
    app = create_app(settings=container.settings, container_override=container)

    with TestClient(app) as client:
        # 1. Health check
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        # 2. Ingest sample_docs under project 'paypulse'
        ingest_resp = client.post(
            "/v1/ingest",
            json={
                "project_id": "paypulse",
                "directory_path": "sample_docs",
                "force_reindex": True,
            },
        )
        assert ingest_resp.status_code == 200
        ingest_body = ingest_resp.json()
        assert ingest_body["project_id"] == "paypulse"
        assert ingest_body["files_processed"] == 7
        assert ingest_body["chunks_indexed"] > 10

        # 3. List indexed projects and documents
        proj_resp = client.get("/v1/projects")
        assert proj_resp.status_code == 200
        assert proj_resp.json()["total_projects"] == 1
        assert proj_resp.json()["projects"][0]["project_id"] == "paypulse"

        docs_resp = client.get("/v1/documents", params={"project_id": "paypulse"})
        assert docs_resp.status_code == 200
        assert docs_resp.json()["total_files"] == 7

        # Searching a different empty project namespace must abstain (no cross-project bleed)
        isolated_resp = client.post(
            "/v1/chat",
            json={
                "query": "What causes error code ERR_4092?",
                "project_id": "blokheads",
                "max_retries": 0,
            },
        )
        assert isolated_resp.status_code == 200
        assert isolated_resp.json()["status"] == "abstained"

        # 4. Synchronous chat scoped to 'paypulse'
        chat_resp = client.post(
            "/v1/chat",
            json={
                "query": "What causes error code ERR_4092 and how do I unquarantine it?",
                "project_id": "paypulse",
                "thread_id": "thread_sync_1",
            },
        )
        assert chat_resp.status_code == 200
        chat_body = chat_resp.json()
        assert chat_body["status"] == "answered"
        assert chat_body["groundedness_passed"] is True
        assert chat_body["citations"]

        # 5. Thread checkpoint history
        thread_resp = client.get("/v1/threads/thread_sync_1")
        assert thread_resp.status_code == 200
        thread_body = thread_resp.json()
        assert thread_body["found"] is True
        assert len(thread_body["messages"]) == 2

        # 6. SSE streaming endpoint
        with client.stream(
            "POST",
            "/v1/chat/stream",
            json={
                "query": "What HTTP status code does POST /v2/webhooks return on success?",
                "project_id": "paypulse",
                "thread_id": "thread_sse_1",
            },
        ) as sse_resp:
            assert sse_resp.status_code == 200
            raw_stream = "".join(sse_resp.iter_text())
            assert "event: status" in raw_stream
            assert "event: retrieval" in raw_stream
            assert "event: token" in raw_stream
            assert "event: done" in raw_stream

        # 7. Delete a document inside 'paypulse'
        del_resp = client.delete(
            "/v1/documents/docs/webhooks.md",
            params={"project_id": "paypulse"},
        )
        assert del_resp.status_code == 200
        assert del_resp.json()["project_id"] == "paypulse"
        assert del_resp.json()["deleted_chunks"] >= 1


async def test_fastmcp_server_registers_and_executes_tools(tmp_path) -> None:
    container = _build_test_container()
    mcp = create_mcp_server(
        settings=container.settings,
        repository=container.repository,
        ingestion_pipeline=container.ingestion_pipeline,
        retriever=container.retriever,
        graph=container.graph,
    )

    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert {
        "ingest_docs",
        "update_document",
        "list_projects",
        "delete_project",
        "search_technical_docs",
        "ask_technical_docs",
        "grep_source_code",
    } <= tool_names

    prompts = await mcp.list_prompts()
    prompt_names = {p.name for p in prompts}
    assert {"ingest-docs", "update-document"} <= prompt_names
    prompt_res = await mcp.get_prompt("ingest-docs", {})
    assert "blokheads" in str(prompt_res)
    upd_prompt = await mcp.get_prompt("update-document", {})
    assert "file_path" in str(upd_prompt)

    # Ingest two isolated projects strictly via MCP tools (no HTTP API needed)
    blokheads_dir = tmp_path / "blokheads_docs"
    blokheads_dir.mkdir()
    arch_file = blokheads_dir / "architecture.md"
    arch_file.write_text(
        "# Blokheads Architecture\n\nBlokheads uses error code `ERR_BLK_101` for shard lock timeouts.\n",
        encoding="utf-8",
    )
    await mcp.call_tool(
        "ingest_docs",
        {"directory_path": "sample_docs", "project_id": "paypulse", "force_reindex": True},
    )
    await mcp.call_tool(
        "ingest_docs",
        {"directory_path": str(blokheads_dir), "project_id": "blokheads", "force_reindex": True},
    )

    # Second incremental ingest must skip unchanged files (0 chunks created)
    second_ingest = await mcp.call_tool(
        "ingest_docs",
        {"directory_path": str(blokheads_dir), "project_id": "blokheads", "force_reindex": False},
    )
    assert '"files_skipped": 1' in str(second_ingest)

    # Single-document update via dedicated `update_document` MCP tool
    arch_file.write_text(
        "# Blokheads Architecture\n\nBlokheads uses error code `ERR_BLK_202` for shard failover.\n",
        encoding="utf-8",
    )
    update_out = await mcp.call_tool(
        "update_document",
        {
            "file_path": str(arch_file),
            "project_id": "blokheads",
            "base_dir": str(blokheads_dir),
        },
    )
    assert '"action": "updated"' in str(update_out)

    projects_out = await mcp.call_tool("list_projects", {})
    assert "blokheads" in str(projects_out)
    assert "paypulse" in str(projects_out)

    search_blok = await mcp.call_tool(
        "search_technical_docs",
        {"query": "ERR_BLK_202", "project_id": "blokheads", "top_k": 3},
    )
    assert "ERR_BLK_202" in str(search_blok)

    grep_out = await mcp.call_tool(
        "grep_source_code",
        {"pattern": "class HybridRetriever", "glob": "*.py", "max_matches": 5},
    )
    assert "hybrid.py" in str(grep_out)
