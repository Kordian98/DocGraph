"""Deterministic document ingestion pipeline (zero LLM calls).

Discovers Markdown, ADR, runbook, and OpenAPI files, applies structure-aware chunking,
computes dense embeddings, deduplicates exact and near-duplicate vectors, and stores
both dense embeddings and full-text indexes in the repository. Supports incremental
directory sync (skipping unchanged files) and single-document updates.
"""

import asyncio
import time
from pathlib import Path

from langchain_core.embeddings import Embeddings

from agentic_rag.db.repository import DocumentStore
from agentic_rag.ingestion.chunkers.markdown import chunk_markdown_document
from agentic_rag.ingestion.chunkers.openapi import chunk_openapi_document, is_openapi_document
from agentic_rag.ingestion.dedup import deduplicate_chunks
from agentic_rag.logging import get_logger
from agentic_rag.schemas.api import IngestResponse, UpdateDocumentResponse
from agentic_rag.schemas.documents import DocumentChunk

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".yaml", ".yml", ".json"}
EXCLUDED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache"}


class IngestionPipeline:
    """Deterministic Python ingestion pipeline for technical documentation."""

    def __init__(
        self,
        repository: DocumentStore,
        embeddings: Embeddings,
        max_chars: int = 1800,
        dedup_cosine_threshold: float = 0.95,
    ) -> None:
        self.repository = repository
        self.embeddings = embeddings
        self.max_chars = max_chars
        self.dedup_cosine_threshold = dedup_cosine_threshold

    def discover_files(self, directory: Path) -> list[Path]:
        """Recursively find supported technical doc and OpenAPI files."""
        if not directory.exists():
            raise FileNotFoundError(f"Ingestion directory does not exist: {directory}")

        files: list[Path] = []
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            if any(part in EXCLUDED_DIRS for part in path.parts):
                continue
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(path)
        return files

    def chunk_file(
        self,
        file_path: Path,
        base_dir: Path,
        project_id: str = "default",
    ) -> list[DocumentChunk]:
        """Parse and chunk a single file deterministically based on its structure."""
        rel_path = file_path.relative_to(base_dir).as_posix()
        raw_text = file_path.read_text(encoding="utf-8")
        if not raw_text.strip():
            return []

        suffix = file_path.suffix.lower()
        if suffix in {".md", ".markdown"}:
            return chunk_markdown_document(
                raw_text,
                source_file=rel_path,
                max_chars=self.max_chars,
                project_id=project_id,
            )

        if suffix in {".yaml", ".yml", ".json"} and is_openapi_document(raw_text, rel_path):
            return chunk_openapi_document(raw_text, source_file=rel_path, project_id=project_id)

        return []

    async def ingest_directory(
        self,
        directory_path: str | Path,
        force_reindex: bool = False,
        project_id: str = "default",
        prune_deleted: bool = False,
    ) -> IngestResponse:
        """Run incremental or full deterministic ingestion scoped to a project_id.

        When force_reindex is False, unchanged files (identical chunk content hashes) are
        skipped with zero embedding calls, while modified files are cleanly replaced.
        """
        started = time.perf_counter()
        base_dir = await asyncio.to_thread(lambda: Path(directory_path).resolve())
        files = await asyncio.to_thread(self.discover_files, base_dir)

        existing_file_hashes = await self.repository.get_project_file_hashes(project_id=project_id)

        chunks_to_index: list[DocumentChunk] = []
        changed_sources: set[str] = set()
        discovered_sources: set[str] = set()
        files_skipped = 0
        files_deleted = 0
        errors: list[str] = []

        for file_path in files:
            rel = file_path.relative_to(base_dir).as_posix()
            try:
                file_chunks = self.chunk_file(file_path, base_dir, project_id=project_id)
            except Exception as exc:
                errors.append(f"{rel}: {exc}")
                logger.warning(
                    "ingestion_file_error",
                    project_id=project_id,
                    source_file=rel,
                    error=str(exc),
                )
                continue

            if not file_chunks:
                continue

            discovered_sources.add(rel)
            new_hashes = {c.content_hash for c in file_chunks}
            if not force_reindex and existing_file_hashes.get(rel) == new_hashes:
                files_skipped += 1
                continue

            chunks_to_index.extend(file_chunks)
            changed_sources.add(rel)

        # Delete stale chunks for any modified file (or all files when force_reindex=True)
        for src in changed_sources:
            if src in existing_file_hashes or force_reindex:
                await self.repository.delete_by_source_file(src, project_id=project_id)

        # Optionally remove files that no longer exist on disk
        if prune_deleted:
            for stale_source in set(existing_file_hashes) - discovered_sources:
                deleted = await self.repository.delete_by_source_file(
                    stale_source,
                    project_id=project_id,
                )
                if deleted > 0:
                    files_deleted += 1

        # Embed and deduplicate ONLY new/modified chunks
        dedup_removed = 0
        indexed_count = 0
        if chunks_to_index:
            vectors = self.embeddings.embed_documents([c.content for c in chunks_to_index])
            for chunk, vec in zip(chunks_to_index, vectors, strict=True):
                chunk.embedding = vec

            (
                existing_hashes,
                existing_embeddings,
            ) = await self.repository.get_existing_hashes_and_embeddings(
                project_id=project_id,
                exclude_source_files=changed_sources,
            )

            kept_chunks, dedup_stats = deduplicate_chunks(
                chunks=chunks_to_index,
                cosine_threshold=self.dedup_cosine_threshold,
                existing_hashes=existing_hashes,
                existing_embeddings=existing_embeddings,
            )
            dedup_removed = dedup_stats.total_removed
            indexed_count = await self.repository.upsert_chunks(kept_chunks)

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "ingestion_completed",
            project_id=project_id,
            directory=str(directory_path),
            files_processed=len(changed_sources),
            files_skipped=files_skipped,
            files_deleted=files_deleted,
            chunks_created=len(chunks_to_index),
            chunks_deduplicated=dedup_removed,
            chunks_indexed=indexed_count,
            duration_ms=duration_ms,
        )

        return IngestResponse(
            project_id=project_id,
            files_processed=len(changed_sources),
            files_skipped=files_skipped,
            files_deleted=files_deleted,
            chunks_created=len(chunks_to_index),
            chunks_deduplicated=dedup_removed,
            chunks_indexed=indexed_count,
            duration_ms=duration_ms,
            errors=errors,
        )

    async def update_document(
        self,
        file_path: str | Path,
        project_id: str = "default",
        base_dir: str | Path | None = None,
        force: bool = False,
    ) -> UpdateDocumentResponse:
        """Incrementally update (or delete if removed from disk) a single technical document."""
        started = time.perf_counter()
        target = await asyncio.to_thread(lambda: Path(file_path).resolve())
        root = (
            await asyncio.to_thread(lambda: Path(base_dir).resolve())
            if base_dir is not None
            else target.parent
        )
        try:
            rel_source = target.relative_to(root).as_posix()
        except ValueError:
            rel_source = target.name

        if not target.exists():
            deleted = await self.repository.delete_by_source_file(
                rel_source,
                project_id=project_id,
            )
            return UpdateDocumentResponse(
                project_id=project_id,
                source_file=rel_source,
                action="deleted",
                chunks_deleted=deleted,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )

        file_chunks = self.chunk_file(target, root, project_id=project_id)
        if not file_chunks:
            return UpdateDocumentResponse(
                project_id=project_id,
                source_file=rel_source,
                action="unsupported",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )

        existing_file_hashes = await self.repository.get_project_file_hashes(project_id=project_id)
        new_hashes = {c.content_hash for c in file_chunks}
        if not force and existing_file_hashes.get(rel_source) == new_hashes:
            return UpdateDocumentResponse(
                project_id=project_id,
                source_file=rel_source,
                action="unchanged",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )

        deleted = await self.repository.delete_by_source_file(rel_source, project_id=project_id)

        vectors = self.embeddings.embed_documents([c.content for c in file_chunks])
        for chunk, vec in zip(file_chunks, vectors, strict=True):
            chunk.embedding = vec

        (
            existing_hashes,
            existing_embeddings,
        ) = await self.repository.get_existing_hashes_and_embeddings(
            project_id=project_id,
            exclude_source_files={rel_source},
        )
        kept_chunks, dedup_stats = deduplicate_chunks(
            chunks=file_chunks,
            cosine_threshold=self.dedup_cosine_threshold,
            existing_hashes=existing_hashes,
            existing_embeddings=existing_embeddings,
        )
        indexed = await self.repository.upsert_chunks(kept_chunks)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)

        logger.info(
            "document_updated",
            project_id=project_id,
            source_file=rel_source,
            chunks_deleted=deleted,
            chunks_indexed=indexed,
            chunks_deduplicated=dedup_stats.total_removed,
            duration_ms=duration_ms,
        )

        return UpdateDocumentResponse(
            project_id=project_id,
            source_file=rel_source,
            action="updated",
            chunks_deleted=deleted,
            chunks_created=len(file_chunks),
            chunks_deduplicated=dedup_stats.total_removed,
            chunks_indexed=indexed,
            duration_ms=duration_ms,
        )
