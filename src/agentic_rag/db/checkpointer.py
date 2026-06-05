"""LangGraph PostgreSQL checkpointer lifecycle manager."""

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from agentic_rag.logging import get_logger

logger = get_logger(__name__)


class PostgresCheckpointerManager:
    """Manages AsyncPostgresSaver setup with clean fallback to MemorySaver in tests."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self._pool: AsyncConnectionPool[Any] | None = None
        self.checkpointer: Any = None

    async def start(self) -> Any:
        """Initialize AsyncPostgresSaver tables and return the checkpointer instance."""
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        # LangGraph's checkpointer requires autocommit=True and dict_row for setup() and queries
        self._pool = AsyncConnectionPool(
            conninfo=self.database_url,
            min_size=1,
            max_size=5,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        )
        await self._pool.open(wait=True)
        serde = JsonPlusSerializer(
            allowed_msgpack_modules=[
                ("agentic_rag.schemas.graph", "Citation"),
                ("agentic_rag.schemas.graph", "ExecutionMetrics"),
                ("agentic_rag.schemas.graph", "GroundednessCheck"),
                ("agentic_rag.schemas.graph", "RetrievalGrade"),
                ("agentic_rag.schemas.graph", "RetrievedChunk"),
            ]
        )
        saver = AsyncPostgresSaver(self._pool, serde=serde)
        await saver.setup()
        self.checkpointer = saver
        logger.info("langgraph_postgres_checkpointer_ready")
        return saver

    async def close(self) -> None:
        """Close the dedicated checkpointer connection pool."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            self.checkpointer = None
            logger.info("langgraph_postgres_checkpointer_closed")

    @staticmethod
    def create_memory_checkpointer() -> MemorySaver:
        """Return an in-memory checkpointer for offline evaluation and unit testing."""
        return MemorySaver()
