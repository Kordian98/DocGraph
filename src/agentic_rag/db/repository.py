"""Hybrid vector + full-text document repositories (PostgreSQL+pgvector & In-Memory)."""

import math
import re
from datetime import UTC, datetime
from typing import Protocol

import numpy as np
from pgvector import Vector
from psycopg_pool import AsyncConnectionPool

from agentic_rag.schemas.api import DocumentSummary, ProjectSummary
from agentic_rag.schemas.documents import DocumentChunk, DocumentType
from agentic_rag.schemas.graph import RetrievedChunk

_BM25_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")


def _vector_to_list(emb: object) -> list[float]:
    """Convert a pgvector.Vector, numpy.ndarray, or sequence into a plain list[float]."""
    to_list = getattr(emb, "to_list", None)
    if callable(to_list):
        return [float(x) for x in to_list()]
    tolist = getattr(emb, "tolist", None)
    if callable(tolist):
        return [float(x) for x in tolist()]
    return [float(x) for x in emb]  # type: ignore[attr-defined]


class DocumentStore(Protocol):
    """Protocol shared by PostgreSQL and in-memory hybrid repositories."""

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> int: ...

    async def delete_by_source_file(
        self,
        source_file: str,
        project_id: str = "default",
    ) -> int: ...

    async def delete_project(self, project_id: str) -> int: ...

    async def list_documents(
        self,
        doc_type: DocumentType | None = None,
        project_id: str | None = None,
    ) -> list[DocumentSummary]: ...

    async def list_projects(self) -> list[ProjectSummary]: ...

    async def get_existing_hashes_and_embeddings(
        self,
        project_id: str = "default",
        exclude_source_files: set[str] | None = None,
    ) -> tuple[set[str], list[list[float]]]: ...

    async def get_project_file_hashes(
        self,
        project_id: str = "default",
    ) -> dict[str, set[str]]: ...

    async def dense_search(
        self,
        query_embedding: list[float],
        top_k: int = 12,
        doc_type: DocumentType | None = None,
        project_id: str | None = None,
    ) -> list[RetrievedChunk]: ...

    async def sparse_search(
        self,
        query_text: str,
        top_k: int = 12,
        doc_type: DocumentType | None = None,
        project_id: str | None = None,
    ) -> list[RetrievedChunk]: ...

    async def health_check(self) -> tuple[bool, bool, int]: ...


class PostgresDocumentRepository:
    """Production PostgreSQL repository using pgvector (dense) + tsvector GIN (sparse)."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        sql = """
        INSERT INTO document_chunks (
            chunk_id, project_id, source_file, doc_type, section_header, endpoint_path,
            http_method, operation_id, adr_id, chunk_index,
            contains_code, contains_table, content, content_hash, embedding, updated_at
        )
        VALUES (
            %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s, %s, %s, NOW()
        )
        ON CONFLICT (chunk_id) DO UPDATE SET
            project_id = EXCLUDED.project_id,
            section_header = EXCLUDED.section_header,
            endpoint_path = EXCLUDED.endpoint_path,
            http_method = EXCLUDED.http_method,
            operation_id = EXCLUDED.operation_id,
            adr_id = EXCLUDED.adr_id,
            content = EXCLUDED.content,
            content_hash = EXCLUDED.content_hash,
            embedding = EXCLUDED.embedding,
            updated_at = NOW();
        """
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                for chunk in chunks:
                    if chunk.embedding is None:
                        raise ValueError(f"Chunk {chunk.chunk_id} is missing dense embedding.")
                    m = chunk.metadata
                    await cur.execute(
                        sql,
                        (
                            chunk.chunk_id,
                            m.project_id,
                            m.source_file,
                            m.doc_type,
                            m.section_header,
                            m.endpoint_path,
                            m.http_method,
                            m.operation_id,
                            m.adr_id,
                            m.chunk_index,
                            m.contains_code,
                            m.contains_table,
                            chunk.content,
                            chunk.content_hash,
                            Vector(chunk.embedding),
                        ),
                    )
            await conn.commit()
        return len(chunks)

    async def delete_by_source_file(
        self,
        source_file: str,
        project_id: str = "default",
    ) -> int:
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM document_chunks WHERE project_id = %s AND source_file = %s;",
                    (project_id, source_file),
                )
                deleted = cur.rowcount or 0
            await conn.commit()
        return deleted

    async def delete_project(self, project_id: str) -> int:
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM document_chunks WHERE project_id = %s;",
                    (project_id,),
                )
                deleted = cur.rowcount or 0
            await conn.commit()
        return deleted

    async def list_documents(
        self,
        doc_type: DocumentType | None = None,
        project_id: str | None = None,
    ) -> list[DocumentSummary]:
        clauses: list[str] = []
        params: list[object] = []
        if project_id:
            clauses.append("project_id = %s")
            params.append(project_id)
        if doc_type:
            clauses.append("doc_type = %s")
            params.append(doc_type)

        where_clause = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
        SELECT project_id, source_file, doc_type, COUNT(*) AS chunk_count, MAX(updated_at) AS updated_at
        FROM document_chunks
        {where_clause}
        GROUP BY project_id, source_file, doc_type
        ORDER BY project_id ASC, source_file ASC;
        """
        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, tuple(params))
            rows = await cur.fetchall()
        return [
            DocumentSummary(
                project_id=row[0],
                source_file=row[1],
                doc_type=row[2],
                chunk_count=int(row[3]),
                updated_at=row[4],
            )
            for row in rows
        ]

    async def list_projects(self) -> list[ProjectSummary]:
        sql = """
        SELECT
            project_id,
            COUNT(DISTINCT source_file) AS file_count,
            COUNT(*) AS chunk_count,
            MAX(updated_at) AS updated_at
        FROM document_chunks
        GROUP BY project_id
        ORDER BY project_id ASC;
        """
        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql)
            rows = await cur.fetchall()
        return [
            ProjectSummary(
                project_id=row[0],
                file_count=int(row[1]),
                chunk_count=int(row[2]),
                updated_at=row[3],
            )
            for row in rows
        ]

    async def get_existing_hashes_and_embeddings(
        self,
        project_id: str = "default",
        exclude_source_files: set[str] | None = None,
    ) -> tuple[set[str], list[list[float]]]:
        if exclude_source_files:
            sql = """
            SELECT content_hash, embedding
            FROM document_chunks
            WHERE project_id = %s AND NOT (source_file = ANY(%s));
            """
            params: tuple[object, ...] = (project_id, list(exclude_source_files))
        else:
            sql = "SELECT content_hash, embedding FROM document_chunks WHERE project_id = %s;"
            params = (project_id,)

        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, params)
            rows = await cur.fetchall()

        hashes: set[str] = set()
        embeddings: list[list[float]] = []
        for content_hash, emb in rows:
            hashes.add(str(content_hash))
            if emb is not None:
                embeddings.append(_vector_to_list(emb))
        return hashes, embeddings

    async def get_project_file_hashes(
        self,
        project_id: str = "default",
    ) -> dict[str, set[str]]:
        sql = "SELECT source_file, content_hash FROM document_chunks WHERE project_id = %s;"
        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, (project_id,))
            rows = await cur.fetchall()

        result: dict[str, set[str]] = {}
        for source_file, content_hash in rows:
            result.setdefault(str(source_file), set()).add(str(content_hash))
        return result

    async def dense_search(
        self,
        query_embedding: list[float],
        top_k: int = 12,
        doc_type: DocumentType | None = None,
        project_id: str | None = None,
    ) -> list[RetrievedChunk]:
        clauses: list[str] = []
        vec = Vector(query_embedding)
        params: list[object] = [vec]
        if project_id:
            clauses.append("project_id = %s")
            params.append(project_id)
        if doc_type:
            clauses.append("doc_type = %s")
            params.append(doc_type)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
        SELECT
            chunk_id, project_id, content, source_file, section_header, doc_type,
            endpoint_path, http_method,
            1.0 - (embedding <=> %s::vector) AS dense_score
        FROM document_chunks
        {where}
        ORDER BY embedding <=> %s::vector ASC
        LIMIT %s;
        """
        params.extend([vec, top_k])

        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, tuple(params))
            rows = await cur.fetchall()

        return [
            RetrievedChunk(
                chunk_id=row[0],
                project_id=row[1],
                content=row[2],
                source_file=row[3],
                section_header=row[4],
                doc_type=row[5],
                endpoint_path=row[6],
                http_method=row[7],
                dense_score=float(row[8] or 0.0),
            )
            for row in rows
        ]

    async def sparse_search(
        self,
        query_text: str,
        top_k: int = 12,
        doc_type: DocumentType | None = None,
        project_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Full-text keyword search combining simple (exact symbols) + english tsvector."""
        extra_clauses: list[str] = []
        params: list[object] = [query_text, query_text]
        if project_id:
            extra_clauses.append("AND d.project_id = %s")
            params.append(project_id)
        if doc_type:
            extra_clauses.append("AND d.doc_type = %s")
            params.append(doc_type)
        params.append(top_k)

        where_filter = " ".join(extra_clauses)
        sql = f"""
        WITH q AS (
            SELECT
                websearch_to_tsquery('simple', %s) AS q_simple,
                websearch_to_tsquery('english', %s) AS q_english
        )
        SELECT
            d.chunk_id, d.project_id, d.content, d.source_file, d.section_header, d.doc_type,
            d.endpoint_path, d.http_method,
            (
                ts_rank_cd(d.fts_vector, q.q_simple, 32) * 1.5
                + ts_rank_cd(d.fts_vector, q.q_english, 32)
            ) AS sparse_score
        FROM document_chunks d, q
        WHERE (d.fts_vector @@ q.q_simple OR d.fts_vector @@ q.q_english)
        {where_filter}
        ORDER BY sparse_score DESC
        LIMIT %s;
        """

        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, tuple(params))
            rows = await cur.fetchall()

        return [
            RetrievedChunk(
                chunk_id=row[0],
                project_id=row[1],
                content=row[2],
                source_file=row[3],
                section_header=row[4],
                doc_type=row[5],
                endpoint_path=row[6],
                http_method=row[7],
                sparse_score=float(row[8] or 0.0),
            )
            for row in rows
        ]

    async def health_check(self) -> tuple[bool, bool, int]:
        try:
            async with self.pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector');"
                )
                pgvector_row = await cur.fetchone()
                pgvector_ok = bool(pgvector_row and pgvector_row[0])

                await cur.execute("SELECT COUNT(*) FROM document_chunks;")
                count_row = await cur.fetchone()
                chunk_count = int(count_row[0]) if count_row else 0
            return True, pgvector_ok, chunk_count
        except Exception:
            return False, False, 0


class InMemoryDocumentRepository:
    """In-memory hybrid store implementing cosine dense search + BM25 sparse search.

    Used by unit tests and offline evaluation mode so the full ingestion, hybrid RRF,
    and CRAG pipeline runs identically without requiring a live PostgreSQL server.
    """

    def __init__(self) -> None:
        self._chunks: dict[str, DocumentChunk] = {}
        self._updated_at: dict[str, datetime] = {}

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        now = datetime.now(UTC)
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
            self._updated_at[chunk.chunk_id] = now
        return len(chunks)

    async def delete_by_source_file(
        self,
        source_file: str,
        project_id: str = "default",
    ) -> int:
        to_delete = [
            cid
            for cid, c in self._chunks.items()
            if c.metadata.project_id == project_id and c.metadata.source_file == source_file
        ]
        for cid in to_delete:
            del self._chunks[cid]
            self._updated_at.pop(cid, None)
        return len(to_delete)

    async def delete_project(self, project_id: str) -> int:
        to_delete = [cid for cid, c in self._chunks.items() if c.metadata.project_id == project_id]
        for cid in to_delete:
            del self._chunks[cid]
            self._updated_at.pop(cid, None)
        return len(to_delete)

    async def list_documents(
        self,
        doc_type: DocumentType | None = None,
        project_id: str | None = None,
    ) -> list[DocumentSummary]:
        grouped: dict[tuple[str, str, DocumentType], list[datetime]] = {}
        for cid, chunk in self._chunks.items():
            if project_id and chunk.metadata.project_id != project_id:
                continue
            if doc_type and chunk.metadata.doc_type != doc_type:
                continue
            key = (chunk.metadata.project_id, chunk.metadata.source_file, chunk.metadata.doc_type)
            grouped.setdefault(key, []).append(self._updated_at.get(cid, datetime.now(UTC)))

        return [
            DocumentSummary(
                project_id=proj,
                source_file=source_file,
                doc_type=dtype,
                chunk_count=len(timestamps),
                updated_at=max(timestamps),
            )
            for (proj, source_file, dtype), timestamps in sorted(grouped.items())
        ]

    async def list_projects(self) -> list[ProjectSummary]:
        files_by_proj: dict[str, set[str]] = {}
        counts_by_proj: dict[str, int] = {}
        updated_by_proj: dict[str, list[datetime]] = {}
        for cid, chunk in self._chunks.items():
            proj = chunk.metadata.project_id
            files_by_proj.setdefault(proj, set()).add(chunk.metadata.source_file)
            counts_by_proj[proj] = counts_by_proj.get(proj, 0) + 1
            updated_by_proj.setdefault(proj, []).append(
                self._updated_at.get(cid, datetime.now(UTC))
            )

        return [
            ProjectSummary(
                project_id=proj,
                file_count=len(files_by_proj[proj]),
                chunk_count=counts_by_proj[proj],
                updated_at=max(updated_by_proj[proj]),
            )
            for proj in sorted(counts_by_proj)
        ]

    async def get_existing_hashes_and_embeddings(
        self,
        project_id: str = "default",
        exclude_source_files: set[str] | None = None,
    ) -> tuple[set[str], list[list[float]]]:
        excluded = exclude_source_files or set()
        hashes: set[str] = set()
        embeddings: list[list[float]] = []
        for chunk in self._chunks.values():
            if chunk.metadata.project_id != project_id:
                continue
            if chunk.metadata.source_file in excluded:
                continue
            hashes.add(chunk.content_hash)
            if chunk.embedding is not None:
                embeddings.append(chunk.embedding)
        return hashes, embeddings

    async def get_project_file_hashes(
        self,
        project_id: str = "default",
    ) -> dict[str, set[str]]:
        result: dict[str, set[str]] = {}
        for chunk in self._chunks.values():
            if chunk.metadata.project_id != project_id:
                continue
            result.setdefault(chunk.metadata.source_file, set()).add(chunk.content_hash)
        return result

    async def dense_search(
        self,
        query_embedding: list[float],
        top_k: int = 12,
        doc_type: DocumentType | None = None,
        project_id: str | None = None,
    ) -> list[RetrievedChunk]:
        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []

        scored: list[tuple[float, DocumentChunk]] = []
        for chunk in self._chunks.values():
            if project_id and chunk.metadata.project_id != project_id:
                continue
            if doc_type and chunk.metadata.doc_type != doc_type:
                continue
            if chunk.embedding is None:
                continue
            c_vec = np.asarray(chunk.embedding, dtype=np.float32)
            c_norm = float(np.linalg.norm(c_vec))
            sim = float(np.dot(q_vec, c_vec) / (q_norm * c_norm)) if c_norm > 0.0 else 0.0
            scored.append((sim, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=c.chunk_id,
                project_id=c.metadata.project_id,
                content=c.content,
                source_file=c.metadata.source_file,
                section_header=c.metadata.section_header,
                doc_type=c.metadata.doc_type,
                endpoint_path=c.metadata.endpoint_path,
                http_method=c.metadata.http_method,
                dense_score=score,
            )
            for score, c in scored[:top_k]
        ]

    async def sparse_search(
        self,
        query_text: str,
        top_k: int = 12,
        doc_type: DocumentType | None = None,
        project_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Okapi BM25 scoring with exact technical identifier boost."""
        candidates = [
            c
            for c in self._chunks.values()
            if (project_id is None or c.metadata.project_id == project_id)
            and (doc_type is None or c.metadata.doc_type == doc_type)
        ]
        if not candidates:
            return []

        query_terms = [t.lower() for t in _BM25_TOKEN_RE.findall(query_text) if len(t) > 1]
        if not query_terms:
            return []

        doc_tokens: list[list[str]] = [
            [
                t.lower()
                for t in _BM25_TOKEN_RE.findall(
                    f"{c.metadata.section_header or ''} {c.metadata.endpoint_path or ''} {c.content}"
                )
            ]
            for c in candidates
        ]
        num_docs = len(candidates)
        avgdl = sum(len(toks) for toks in doc_tokens) / max(num_docs, 1)

        df: dict[str, int] = {}
        for toks in doc_tokens:
            for term in set(toks):
                df[term] = df.get(term, 0) + 1

        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, DocumentChunk]] = []

        for chunk, toks in zip(candidates, doc_tokens, strict=True):
            tf: dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1

            dl = len(toks)
            score = 0.0
            for q_term in query_terms:
                freq = tf.get(q_term, 0)
                if freq == 0:
                    continue
                doc_freq = df.get(q_term, 0)
                idf = math.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
                term_weight = (
                    2.0 if ("_" in q_term or "/" in q_term or q_term.startswith("--")) else 1.0
                )
                score += term_weight * idf * ((freq * (k1 + 1.0)) / denom)

            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=c.chunk_id,
                project_id=c.metadata.project_id,
                content=c.content,
                source_file=c.metadata.source_file,
                section_header=c.metadata.section_header,
                doc_type=c.metadata.doc_type,
                endpoint_path=c.metadata.endpoint_path,
                http_method=c.metadata.http_method,
                sparse_score=score,
            )
            for score, c in scored[:top_k]
        ]

    async def health_check(self) -> tuple[bool, bool, int]:
        return True, True, len(self._chunks)
