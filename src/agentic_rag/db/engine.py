"""Async PostgreSQL connection pool and pgvector/FTS schema initialization."""

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from agentic_rag.logging import get_logger

logger = get_logger(__name__)


async def _configure_connection(conn: AsyncConnection) -> None:
    """Register pgvector codec on every pooled async connection."""
    await register_vector_async(conn)


class DatabasePoolManager:
    """Lifecycle manager for the async psycopg3 connection pool."""

    def __init__(self, database_url: str, min_size: int = 2, max_size: int = 10) -> None:
        self.database_url = database_url
        self.min_size = min_size
        self.max_size = max_size
        self.pool: AsyncConnectionPool | None = None

    async def start(self) -> AsyncConnectionPool:
        """Ensure pgvector extension exists, then open the connection pool."""
        # Bootstrap the pgvector extension before registering vector codecs on pooled connections
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        self.pool = AsyncConnectionPool(
            conninfo=self.database_url,
            min_size=self.min_size,
            max_size=self.max_size,
            open=False,
            configure=_configure_connection,
        )
        await self.pool.open(wait=True)
        logger.info("database_pool_opened", min_size=self.min_size, max_size=self.max_size)
        return self.pool

    async def close(self) -> None:
        """Gracefully close the connection pool."""
        if self.pool is not None:
            await self.pool.close()
            self.pool = None
            logger.info("database_pool_closed")


async def init_database_schema(pool: AsyncConnectionPool, embedding_dimensions: int = 1536) -> None:
    """Ensure pgvector extension, document_chunks table, HNSW and GIN FTS indexes exist."""
    ddl_statements = [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        f"""
        CREATE TABLE IF NOT EXISTS document_chunks (
            chunk_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL DEFAULT 'default',
            source_file TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            section_header TEXT,
            endpoint_path TEXT,
            http_method TEXT,
            operation_id TEXT,
            adr_id TEXT,
            chunk_index INTEGER NOT NULL,
            contains_code BOOLEAN NOT NULL DEFAULT FALSE,
            contains_table BOOLEAN NOT NULL DEFAULT FALSE,
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            embedding vector({embedding_dimensions}) NOT NULL,
            fts_vector tsvector GENERATED ALWAYS AS (
                setweight(
                    to_tsvector(
                        'simple',
                        coalesce(section_header, '') || ' '
                        || coalesce(endpoint_path, '') || ' '
                        || coalesce(adr_id, '')
                    ),
                    'A'
                ) ||
                setweight(to_tsvector('simple', content), 'B') ||
                setweight(to_tsvector('english', content), 'C')
            ) STORED,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        """
        ALTER TABLE document_chunks
        ADD COLUMN IF NOT EXISTS project_id TEXT NOT NULL DEFAULT 'default';
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
        ON document_chunks USING hnsw (embedding vector_cosine_ops);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_document_chunks_fts_gin
        ON document_chunks USING gin (fts_vector);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_document_chunks_project_id
        ON document_chunks (project_id);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_document_chunks_project_source
        ON document_chunks (project_id, source_file);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_document_chunks_source_file
        ON document_chunks (source_file);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_type
        ON document_chunks (doc_type);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_document_chunks_content_hash
        ON document_chunks (content_hash);
        """,
    ]

    async with pool.connection() as conn:
        for stmt in ddl_statements:
            await conn.execute(stmt)
        await conn.commit()
    logger.info("database_schema_initialized", embedding_dimensions=embedding_dimensions)
