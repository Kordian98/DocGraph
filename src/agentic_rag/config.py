"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized typed configuration for the Agentic RAG service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"

    # Database
    database_url: str = "postgresql://postgres:postgres@localhost:5432/docgraph"

    # Providers
    llm_provider: Literal["openai", "anthropic", "ollama"] = "openai"
    embedding_provider: Literal["openai", "ollama"] = "openai"

    # OpenAI
    openai_api_key: str | None = None
    openai_fast_model: str = "gpt-4o-mini"
    openai_main_model: str = "gpt-4o"
    openai_judge_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=1536, ge=64, le=4096)

    # Anthropic
    anthropic_api_key: str | None = None
    anthropic_fast_model: str = "claude-3-5-haiku-latest"
    anthropic_main_model: str = "claude-3-5-sonnet-latest"
    anthropic_judge_model: str = "claude-3-5-sonnet-latest"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_fast_model: str = "llama3.2:3b"
    ollama_main_model: str = "llama3.1:8b"
    ollama_judge_model: str = "llama3.1:8b"
    ollama_embedding_model: str = "nomic-embed-text"

    # Ingestion & Retrieval
    chunk_max_chars: int = Field(default=1800, ge=300, le=12000)
    dedup_cosine_threshold: float = Field(default=0.95, ge=0.5, le=1.0)
    retrieval_top_k_dense: int = Field(default=12, ge=1, le=50)
    retrieval_top_k_sparse: int = Field(default=12, ge=1, le=50)
    retrieval_final_top_k: int = Field(default=6, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=200)
    reranker_backend: Literal["hybrid_lexical", "cross_encoder"] = "hybrid_lexical"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LangGraph Guardrails
    graph_max_retries: int = Field(default=2, ge=0, le=5)
    graph_max_generation_retries: int = Field(default=1, ge=0, le=3)

    # Optional read-only code grep root (never vectorized)
    code_grep_root: str = "."

    # Observability
    langchain_tracing_v2: bool = False
    langchain_api_key: str | None = None
    langchain_project: str = "docgraph-techdocs"
    langfuse_enabled: bool = False
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def active_fast_model(self) -> str:
        """Return the model name used for fast routing and CRAG grading."""
        if self.llm_provider == "anthropic":
            return self.anthropic_fast_model
        if self.llm_provider == "ollama":
            return self.ollama_fast_model
        return self.openai_fast_model

    @property
    def active_main_model(self) -> str:
        """Return the model name used for answer generation and query rewriting."""
        if self.llm_provider == "anthropic":
            return self.anthropic_main_model
        if self.llm_provider == "ollama":
            return self.ollama_main_model
        return self.openai_main_model

    @property
    def active_judge_model(self) -> str:
        """Return the model name used by the LLM-as-a-Judge evaluator."""
        if self.llm_provider == "anthropic":
            return self.anthropic_judge_model
        if self.llm_provider == "ollama":
            return self.ollama_judge_model
        return self.openai_judge_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
