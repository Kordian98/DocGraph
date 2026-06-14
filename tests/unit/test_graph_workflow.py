"""Unit tests for LangGraph routing, CRAG retry ceilings, groundedness guard, and abstention."""

from pathlib import Path

from agentic_rag.db.checkpointer import PostgresCheckpointerManager
from agentic_rag.db.repository import InMemoryDocumentRepository
from agentic_rag.graph.nodes import AgentWorkflowNodes, HeuristicOfflineBrain, UsageDelta
from agentic_rag.graph.state import build_initial_state
from agentic_rag.graph.workflow import build_agent_graph
from agentic_rag.ingestion.pipeline import IngestionPipeline
from agentic_rag.providers.factory import DeterministicHashEmbeddings
from agentic_rag.retrieval.hybrid import HybridRetriever
from agentic_rag.schemas.graph import (
    GroundedAnswer,
    GroundednessCheck,
    QueryAnalysis,
    QueryRewrite,
    RetrievalGrade,
    RetrievedChunk,
)


async def _build_offline_graph():
    repo = InMemoryDocumentRepository()
    embeddings = DeterministicHashEmbeddings(dimensions=384)
    pipeline = IngestionPipeline(repository=repo, embeddings=embeddings)
    await pipeline.ingest_directory(Path("sample_docs"), force_reindex=True)
    retriever = HybridRetriever(repository=repo, embeddings=embeddings)
    nodes = AgentWorkflowNodes(retriever=retriever, brain=HeuristicOfflineBrain())
    return build_agent_graph(
        nodes=nodes,
        checkpointer=PostgresCheckpointerManager.create_memory_checkpointer(),
    )


async def test_graph_routes_ambiguous_query_to_clarification() -> None:
    graph = await _build_offline_graph()
    state = build_initial_state(query="errors?", thread_id="t_clarify")
    result = await graph.ainvoke(state, config={"configurable": {"thread_id": "t_clarify"}})

    assert result["status"] == "clarification_needed"
    assert "clarify" in result["final_answer"].lower()
    assert result["citations"] == []


async def test_graph_answers_exact_lookup_with_citations_and_passes_guard() -> None:
    graph = await _build_offline_graph()
    state = build_initial_state(
        query="What causes error code ERR_4092 and what CLI command unquarantines it?",
        thread_id="t_exact",
    )
    result = await graph.ainvoke(state, config={"configurable": {"thread_id": "t_exact"}})

    assert result["status"] == "answered"
    assert result["groundedness"] is not None
    assert result["groundedness"].is_grounded is True
    assert "ERR_4092" in result["final_answer"]
    assert any(c.source_file == "docs/webhooks.md" for c in result["citations"])


async def test_graph_enforces_max_retries_and_abstains_on_unanswerable_trap() -> None:
    graph = await _build_offline_graph()
    state = build_initial_state(
        query="What is the GraphQL mutation schema for Bitcoin subscriptions with ERR_5512?",
        thread_id="t_trap",
        max_retries=2,
    )
    result = await graph.ainvoke(state, config={"configurable": {"thread_id": "t_trap"}})

    assert result["status"] == "abstained"
    assert result["retry_count"] == 2
    assert result["abstention_reason"] is not None
    assert result["citations"] == []


class _HallucinatingBrain:
    """Test double that fails groundedness twice to verify bounded regeneration -> abstention."""

    def __init__(self) -> None:
        self.generate_calls = 0

    async def analyze_query(self, query: str) -> tuple[QueryAnalysis, UsageDelta]:
        return (
            QueryAnalysis(intent="retrieve", sub_queries=[query], reasoning="retrieve"),
            UsageDelta(),
        )

    async def grade_retrieval(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> tuple[RetrievalGrade, UsageDelta]:
        return (
            RetrievalGrade(
                is_sufficient=True,
                relevant_chunk_ids=[c.chunk_id for c in chunks[:2]],
                reasoning="sufficient",
            ),
            UsageDelta(),
        )

    async def rewrite_query(
        self, query: str, missing_info: str | None, previous_queries: list[str]
    ) -> tuple[QueryRewrite, UsageDelta]:
        return QueryRewrite(rewritten_queries=[query], reasoning="noop"), UsageDelta()

    async def generate_answer(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        unsupported_feedback: list[str] | None = None,
    ) -> tuple[GroundedAnswer, UsageDelta]:
        self.generate_calls += 1
        return (
            GroundedAnswer(
                answer="PayPulse uses undocumented endpoint POST /v9/magic.",
                cited_chunk_ids=[chunks[0].chunk_id] if chunks else [],
            ),
            UsageDelta(),
        )

    async def verify_groundedness(
        self, query: str, draft_answer: str, chunks: list[RetrievedChunk]
    ) -> tuple[GroundednessCheck, UsageDelta]:
        return (
            GroundednessCheck(
                is_grounded=False,
                unsupported_claims=["POST /v9/magic is not present in retrieved chunks."],
                reasoning="Hallucinated endpoint detected.",
            ),
            UsageDelta(),
        )


async def test_groundedness_guard_blocks_persistent_hallucinations() -> None:
    repo = InMemoryDocumentRepository()
    embeddings = DeterministicHashEmbeddings(dimensions=384)
    await IngestionPipeline(repo, embeddings).ingest_directory(Path("sample_docs"))
    retriever = HybridRetriever(repo, embeddings)
    brain = _HallucinatingBrain()
    graph = build_agent_graph(
        AgentWorkflowNodes(retriever=retriever, brain=brain),
        checkpointer=PostgresCheckpointerManager.create_memory_checkpointer(),
    )

    state = build_initial_state(
        query="What endpoint creates a webhook?",
        thread_id="t_guard",
        max_generation_retries=1,
    )
    result = await graph.ainvoke(state, config={"configurable": {"thread_id": "t_guard"}})

    assert brain.generate_calls == 2
    assert result["status"] == "abstained"
    assert "POST /v9/magic" in (result["abstention_reason"] or "")
