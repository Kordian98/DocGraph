"""Naive RAG baseline for side-by-side comparison against Agentic RAG.

Deliberately omits sparse FTS, RRF fusion, query decomposition, reranking, CRAG grading,
retry loops, groundedness verification, and controlled abstention.
"""

import asyncio
import time

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from agentic_rag.db.repository import DocumentStore
from agentic_rag.graph.nodes import _extract_usage
from agentic_rag.schemas.graph import ExecutionMetrics, RetrievedChunk


class BaselineOutput(BaseModel):
    """Output returned by the Naive RAG baseline."""

    status: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    metrics: ExecutionMetrics


class NaiveRAGBaseline:
    """Single-shot dense-only top-k RAG baseline (no CRAG, no hybrid search, no abstention)."""

    def __init__(
        self,
        repository: DocumentStore,
        embeddings: Embeddings,
        llm: BaseChatModel | None = None,
        model_name: str = "gpt-4o-mini",
        top_k: int = 3,
    ) -> None:
        self.repository = repository
        self.embeddings = embeddings
        self.llm = llm
        self.model_name = model_name
        self.top_k = top_k

    async def ask(self, query: str) -> BaselineOutput:
        started = time.perf_counter()
        query_vec = await asyncio.to_thread(self.embeddings.embed_query, query)
        chunks = await self.repository.dense_search(query_embedding=query_vec, top_k=self.top_k)

        prompt_tokens = 0
        completion_tokens = 0
        cost_usd = 0.0

        if self.llm is not None:
            context = "\n\n".join(c.content for c in chunks)
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content="Answer the user's question using the context below."),
                    HumanMessage(content=f"Context:\n{context}\n\nQuestion:\n{query}"),
                ]
            )
            answer = (
                response.content if isinstance(response.content, str) else str(response.content)
            )
            usage = _extract_usage(response, self.model_name)
            prompt_tokens = usage.prompt_tokens
            completion_tokens = usage.completion_tokens
            cost_usd = usage.cost_usd
        else:
            # Offline naive baseline: blindly stitches top-1 dense chunk even for trap queries
            if chunks:
                snippet = chunks[0].content.splitlines()
                body = " ".join(ln.strip() for ln in snippet[1:4] if ln.strip())
                answer = f"Based on the docs: {body or chunks[0].content[:220]}"
            else:
                answer = "No documentation found, defaulting to standard configuration."
            prompt_tokens = 180
            completion_tokens = 65

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return BaselineOutput(
            status="answered",
            answer=answer,
            retrieved_chunks=chunks,
            metrics=ExecutionMetrics(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_cost_usd=cost_usd,
                latency_ms=latency_ms,
            ),
        )
