"""Reranker abstractions: fast hybrid lexical/semantic reranker and optional CrossEncoder."""

import re
from typing import Protocol

from agentic_rag.config import Settings
from agentic_rag.schemas.graph import RetrievedChunk

_WORD_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_TECH_SYMBOL_RE = re.compile(
    r"\b(?:ERR_\d+|ADR-\d{3,4}|[A-Z]{3,6}\s+/[a-zA-Z0-9_{}/-]+|/[a-zA-Z0-9_{}/-]{2,}|--[a-z0-9-]+)\b"
)


class BaseReranker(Protocol):
    """Protocol implemented by all reranker backends."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 6,
    ) -> list[RetrievedChunk]: ...


class HybridLexicalReranker:
    """Fast, zero-dependency reranker combining RRF prior with exact technical match boosts.

    Prioritizes chunks that match exact error codes, API paths, CLI flags, and high
    query-term overlap without pulling heavy PyTorch weights into the default image.
    """

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 6,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        query_lower = query.lower()
        query_terms = {t for t in _WORD_RE.findall(query_lower) if len(t) > 2}
        tech_symbols = [m.group(0).lower() for m in _TECH_SYMBOL_RE.finditer(query)]

        max_rrf = max((c.rrf_score for c in chunks), default=1.0) or 1.0
        rescored: list[RetrievedChunk] = []

        for chunk in chunks:
            haystack = (
                f"{chunk.section_header or ''} {chunk.endpoint_path or ''} {chunk.content}".lower()
            )
            haystack_terms = set(_WORD_RE.findall(haystack))

            normalized_rrf = chunk.rrf_score / max_rrf
            lexical_overlap = (
                len(query_terms & haystack_terms) / len(query_terms) if query_terms else 0.0
            )
            symbol_hits = sum(1 for sym in tech_symbols if sym in haystack)
            symbol_boost = (symbol_hits / len(tech_symbols)) if tech_symbols else 0.0

            header_text = f"{chunk.section_header or ''} {chunk.endpoint_path or ''}".lower()
            header_terms = set(_WORD_RE.findall(header_text))
            header_boost = (
                len(query_terms & header_terms) / len(query_terms) if query_terms else 0.0
            )

            score = (
                0.45 * normalized_rrf
                + 0.25 * lexical_overlap
                + 0.20 * symbol_boost
                + 0.10 * header_boost
            )
            rescored.append(chunk.model_copy(update={"rerank_score": round(score, 6)}))

        rescored.sort(key=lambda c: c.rerank_score, reverse=True)
        return rescored[:top_k]


class CrossEncoderReranker:
    """Cross-encoder reranker backed by sentence-transformers (optional extra)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):  # type: ignore[no-untyped-def]
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 6,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        model = self._load()
        pairs = [(query, c.content) for c in chunks]
        scores = model.predict(pairs)
        rescored = [
            chunk.model_copy(update={"rerank_score": float(score)})
            for chunk, score in zip(chunks, scores, strict=True)
        ]
        rescored.sort(key=lambda c: c.rerank_score, reverse=True)
        return rescored[:top_k]


def build_reranker(settings: Settings) -> BaseReranker:
    """Build the configured reranker backend."""
    if settings.reranker_backend == "cross_encoder":
        return CrossEncoderReranker(model_name=settings.cross_encoder_model)
    return HybridLexicalReranker()
