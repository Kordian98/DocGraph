"""Unit tests for vector deduplication, Reciprocal Rank Fusion, reranker, and grep tool."""

from agentic_rag.ingestion.dedup import deduplicate_chunks
from agentic_rag.retrieval.grep_tool import grep_codebase
from agentic_rag.retrieval.hybrid import reciprocal_rank_fusion
from agentic_rag.retrieval.reranker import HybridLexicalReranker
from agentic_rag.schemas.documents import ChunkMetadata, DocumentChunk
from agentic_rag.schemas.graph import RetrievedChunk


def test_deduplicate_chunks_removes_exact_and_near_duplicates() -> None:
    meta_a = ChunkMetadata(source_file="a.md", doc_type="markdown", chunk_index=0)
    meta_b = ChunkMetadata(source_file="b.md", doc_type="markdown", chunk_index=0)
    meta_c = ChunkMetadata(source_file="c.md", doc_type="markdown", chunk_index=0)

    c1 = DocumentChunk.create("Webhook timeout is 5 seconds.", meta_a)
    c1.embedding = [1.0, 0.0, 0.0]

    # Exact text duplicate
    c2 = DocumentChunk.create("Webhook   timeout   is 5 seconds.", meta_b)
    c2.embedding = [1.0, 0.0, 0.0]

    # Near-duplicate vector (cosine similarity ~0.995 > 0.95)
    c3 = DocumentChunk.create("Webhook delivery timeout equals five seconds.", meta_b)
    c3.embedding = [0.995, 0.099, 0.0]

    # Distinct orthogonal vector
    c4 = DocumentChunk.create("Patroni promotes standby within 15 seconds.", meta_c)
    c4.embedding = [0.0, 0.0, 1.0]

    kept, stats = deduplicate_chunks([c1, c2, c3, c4], cosine_threshold=0.95)
    assert [c.chunk_id for c in kept] == [c1.chunk_id, c4.chunk_id]
    assert stats.exact_duplicates_removed == 1
    assert stats.near_duplicates_removed == 1
    assert stats.kept_count == 2


def test_reciprocal_rank_fusion_combines_dense_and_sparse_ranks() -> None:
    c_dense_only = RetrievedChunk(
        chunk_id="c1", content="alpha", source_file="a.md", dense_score=0.91
    )
    c_both = RetrievedChunk(
        chunk_id="c2", content="ERR_4092 details", source_file="b.md", dense_score=0.80
    )
    c_both_sparse = RetrievedChunk(
        chunk_id="c2", content="ERR_4092 details", source_file="b.md", sparse_score=4.2
    )
    c_sparse_only = RetrievedChunk(
        chunk_id="c3", content="gamma", source_file="c.md", sparse_score=3.1
    )

    fused = reciprocal_rank_fusion(
        [[c_dense_only, c_both], [c_both_sparse, c_sparse_only]], rrf_k=60
    )
    assert fused[0].chunk_id == "c2"
    assert fused[0].dense_score == 0.80
    assert fused[0].sparse_score == 4.2
    assert fused[0].rrf_score > fused[1].rrf_score


def test_hybrid_lexical_reranker_boosts_exact_error_codes() -> None:
    reranker = HybridLexicalReranker()
    chunks = [
        RetrievedChunk(
            chunk_id="generic",
            content="Webhooks deliver events asynchronously over HTTPS.",
            source_file="docs/webhooks.md",
            section_header="Overview",
            rrf_score=0.032,
        ),
        RetrievedChunk(
            chunk_id="exact",
            content="Error code ERR_4092 indicates WEBHOOK_ENDPOINT_QUARANTINED after 50 failures.",
            source_file="docs/webhooks.md",
            section_header="Webhook Error Codes",
            rrf_score=0.025,
        ),
    ]
    ranked = reranker.rerank("What triggers ERR_4092?", chunks, top_k=2)
    assert ranked[0].chunk_id == "exact"


def test_read_only_grep_codebase_finds_exact_symbol() -> None:
    matches = grep_codebase(
        pattern="reciprocal_rank_fusion",
        root_dir="src/agentic_rag",
        glob="*.py",
        max_matches=10,
    )
    assert matches
    assert any("retrieval/hybrid.py" in m.file_path for m in matches)
