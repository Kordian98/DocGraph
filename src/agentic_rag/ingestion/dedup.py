"""Deterministic exact-hash and embedding cosine-similarity deduplication."""

from dataclasses import dataclass

import numpy as np

from agentic_rag.schemas.documents import DocumentChunk


@dataclass(frozen=True)
class DeduplicationStats:
    """Counters emitted by vector deduplication."""

    input_count: int
    kept_count: int
    exact_duplicates_removed: int
    near_duplicates_removed: int

    @property
    def total_removed(self) -> int:
        return self.exact_duplicates_removed + self.near_duplicates_removed


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors safely."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def deduplicate_chunks(
    chunks: list[DocumentChunk],
    cosine_threshold: float = 0.95,
    existing_hashes: set[str] | None = None,
    existing_embeddings: list[list[float]] | None = None,
) -> tuple[list[DocumentChunk], DeduplicationStats]:
    """Filter exact duplicates and near-duplicate chunks by cosine similarity.

    Maintains original order so earlier authoritative chunks are preserved.
    """
    seen_hashes: set[str] = set(existing_hashes or set())
    accepted_vectors: list[np.ndarray] = []
    if existing_embeddings:
        for emb in existing_embeddings:
            arr = np.asarray(emb, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                accepted_vectors.append(arr / norm)

    kept: list[DocumentChunk] = []
    exact_removed = 0
    near_removed = 0

    for chunk in chunks:
        if chunk.content_hash in seen_hashes:
            exact_removed += 1
            continue

        unit_vec: np.ndarray | None = None
        if chunk.embedding is not None:
            arr = np.asarray(chunk.embedding, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                unit_vec = arr / norm
                if accepted_vectors:
                    # Vectorized dot product against all accepted unit vectors
                    matrix = np.vstack(accepted_vectors)
                    max_sim = float(np.max(matrix @ unit_vec))
                    if max_sim >= cosine_threshold:
                        near_removed += 1
                        continue

        seen_hashes.add(chunk.content_hash)
        if unit_vec is not None:
            accepted_vectors.append(unit_vec)
        kept.append(chunk)

    stats = DeduplicationStats(
        input_count=len(chunks),
        kept_count=len(kept),
        exact_duplicates_removed=exact_removed,
        near_duplicates_removed=near_removed,
    )
    return kept, stats
