"""Factory for chat models and embedding providers (OpenAI, Anthropic, Ollama, Offline)."""

import hashlib
import math
import re
from typing import Literal

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import SecretStr

from agentic_rag.config import Settings

ModelRole = Literal["fast", "main", "judge"]
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")


class DeterministicHashEmbeddings(Embeddings):
    """Lightweight deterministic n-gram hashing embeddings for offline tests & CI.

    Maps token unigrams, character trigrams, and exact technical identifiers onto a
    unit-normalized dense vector so cosine similarity behaves predictably without
    external API calls.
    """

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        features: list[tuple[str, float]] = []
        for token in tokens:
            # Upweight exact technical identifiers (error codes, endpoints, flags)
            weight = 2.5 if ("_" in token or "/" in token or token.startswith("--")) else 1.0
            features.append((f"tok:{token}", weight))
            if len(token) >= 4:
                for i in range(len(token) - 2):
                    features.append((f"tri:{token[i : i + 3]}", 0.35))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0.0:
            vec = [x / norm for x in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents deterministically."""
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query deterministically."""
        return self._embed_text(text)


def build_chat_model(
    settings: Settings,
    role: ModelRole = "main",
    temperature: float = 0.0,
) -> BaseChatModel:
    """Instantiate the configured LangChain chat model for a given workflow role."""
    model_name = {
        "fast": settings.active_fast_model,
        "main": settings.active_main_model,
        "judge": settings.active_judge_model,
    }[role]

    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        anthropic_key = SecretStr(settings.anthropic_api_key or "")
        return ChatAnthropic(
            model_name=model_name,
            api_key=anthropic_key,
            temperature=temperature,
            timeout=60,
            stop=None,
        )

    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model_name,
            base_url=settings.ollama_base_url,
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    openai_key = SecretStr(settings.openai_api_key) if settings.openai_api_key else None
    return ChatOpenAI(
        model=model_name,
        api_key=openai_key,
        temperature=temperature,
    )


def build_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the configured dense embedding provider."""
    if settings.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=settings.ollama_embedding_model,
            base_url=settings.ollama_base_url,
        )

    from langchain_openai import OpenAIEmbeddings

    openai_key = SecretStr(settings.openai_api_key) if settings.openai_api_key else None
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        dimensions=settings.embedding_dimensions,
        api_key=openai_key,
    )
