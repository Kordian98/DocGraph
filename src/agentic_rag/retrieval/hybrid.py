"""Hybrid retriever combining pgvector dense search, PostgreSQL FTS, RRF, and reranking."""

import asyncio

import numpy as np
from langchain_core.embeddings import Embeddings

from agentic_rag.db.repository import DocumentStore
from agentic_rag.retrieval.reranker import BaseReranker, HybridLexicalReranker
from agentic_rag.schemas.documents import DocumentType
from agentic_rag.schemas.graph import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Merge multiple ranked retrieval lists via Reciprocal Rank Fusion (RRF).

    Score(d) = sum_i 1 / (rrf_k + rank_i(d)), preserving peak dense and sparse scores.
    """
    fused_scores: dict[str, float] = {}
    merged_chunks: dict[str, RetrievedChunk] = {}

    for results in ranked_lists:
        for rank, chunk in enumerate(results, start=1):
            fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )
            existing = merged_chunks.get(chunk.chunk_id)
            if existing is None:
                merged_chunks[chunk.chunk_id] = chunk
            else:
                merged_chunks[chunk.chunk_id] = existing.model_copy(
                    update={
                        "dense_score": max(existing.dense_score, chunk.dense_score),
                        "sparse_score": max(existing.sparse_score, chunk.sparse_score),
                    }
                )

    ordered: list[RetrievedChunk] = []
    for chunk_id, score in sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True):
        ordered.append(merged_chunks[chunk_id].model_copy(update={"rrf_score": round(score, 6)}))
    return ordered


def deduplicate_retrieved_chunks(
    chunks: list[RetrievedChunk],
    embeddings: Embeddings,
    cosine_threshold: float = 0.96,
) -> list[RetrievedChunk]:
    """Post-retrieval near-duplicate filter to keep the LLM context window clean."""
    if len(chunks) <= 1:
        return chunks

    vectors = embeddings.embed_documents([c.content for c in chunks])
    accepted: list[RetrievedChunk] = []
    accepted_vecs: list[np.ndarray] = []

    for chunk, vec in zip(chunks, vectors, strict=True):
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            accepted.append(chunk)
            continue
        unit = arr / norm
        if accepted_vecs:
            max_sim = float(np.max(np.vstack(accepted_vecs) @ unit))
            if max_sim >= cosine_threshold:
                continue
        accepted.append(chunk)
        accepted_vecs.append(unit)

    return accepted


class HybridRetriever:
    """Executes dense + sparse search across sub-queries, fuses via RRF, deduplicates, and reranks."""

    def __init__(
        self,
        repository: DocumentStore,
        embeddings: Embeddings,
        reranker: BaseReranker | None = None,
        top_k_dense: int = 12,
        top_k_sparse: int = 12,
        final_top_k: int = 6,
        rrf_k: int = 60,
        dedup_threshold: float = 0.96,
    ) -> None:
        self.repository = repository
        self.embeddings = embeddings
        self.reranker = reranker or HybridLexicalReranker()
        self.top_k_dense = top_k_dense
        self.top_k_sparse = top_k_sparse
        self.final_top_k = final_top_k
        self.rrf_k = rrf_k
        self.dedup_threshold = dedup_threshold

    async def _search_single_query(
        self,
        query: str,
        doc_type: DocumentType | None = None,
        project_id: str | None = None,
    ) -> list[list[RetrievedChunk]]:
        query_vec = await asyncio.to_thread(self.embeddings.embed_query, query)
        dense_task = self.repository.dense_search(
            query_embedding=query_vec,
            top_k=self.top_k_dense,
            doc_type=doc_type,
            project_id=project_id,
        )
        sparse_task = self.repository.sparse_search(
            query_text=query,
            top_k=self.top_k_sparse,
            doc_type=doc_type,
            project_id=project_id,
        )
        dense_res, sparse_res = await asyncio.gather(dense_task, sparse_task)
        return [dense_res, sparse_res]

    async def retrieve(
        self,
        queries: list[str],
        original_query: str | None = None,
        doc_type: DocumentType | None = None,
        project_id: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Run multi-query hybrid retrieval + RRF + post-retrieval dedup + reranking."""
        clean_queries = [q.strip() for q in queries if q.strip()]
        if not clean_queries:
            return []

        per_query_lists = await asyncio.gather(
            *(
                self._search_single_query(q, doc_type=doc_type, project_id=project_id)
                for q in clean_queries
            )
        )
        all_ranked_lists = [lst for pair in per_query_lists for lst in pair if lst]
        if not all_ranked_lists:
            return []

        fused = reciprocal_rank_fusion(all_ranked_lists, rrf_k=self.rrf_k)
        deduped = await asyncio.to_thread(
            deduplicate_retrieved_chunks,
            fused[: max(self.top_k_dense, self.top_k_sparse)],
            self.embeddings,
            self.dedup_threshold,
        )
        rerank_query = original_query or " ".join(clean_queries)
        limit = top_k or self.final_top_k
        return self.reranker.rerank(query=rerank_query, chunks=deduped, top_k=limit)
