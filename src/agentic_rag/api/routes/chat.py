"""Synchronous chat, SSE streaming chat, and thread checkpoint history endpoints."""

import json
import uuid
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import APIRouter, Depends
from sse_starlette.sse import EventSourceResponse

from agentic_rag.api.dependencies import AppContainer, get_container
from agentic_rag.graph.state import build_initial_state
from agentic_rag.schemas.api import (
    ChatRequest,
    ChatResponse,
    ThreadMessage,
    ThreadStateResponse,
)
from agentic_rag.schemas.graph import Citation, ExecutionMetrics

router = APIRouter(prefix="/v1", tags=["Chat"])


def _build_run_config(thread_id: str, container: AppContainer) -> dict[str, object]:
    config: dict[str, object] = {"configurable": {"thread_id": thread_id}}
    if container.callbacks:
        config["callbacks"] = container.callbacks
    return config


@router.post("/chat", response_model=ChatResponse, summary="Ask the Agentic RAG synchronously")
async def chat(
    payload: ChatRequest,
    container: AppContainer = Depends(get_container),
) -> ChatResponse:
    """Run the full CRAG + Groundedness LangGraph workflow and return structured results."""
    thread_id = payload.thread_id or f"thread_{uuid.uuid4().hex[:12]}"
    initial_state = build_initial_state(
        query=payload.query,
        thread_id=thread_id,
        project_id=payload.project_id,
        doc_type_filter=payload.doc_type_filter,
        max_retries=payload.max_retries,
        max_generation_retries=container.settings.graph_max_generation_retries,
    )
    final_state = await container.graph.ainvoke(
        initial_state,
        config=_build_run_config(thread_id, container),
    )

    groundedness = final_state.get("groundedness")
    return ChatResponse(
        thread_id=thread_id,
        status=final_state.get("status", "abstained"),
        answer=final_state.get("final_answer", ""),
        citations=final_state.get("citations", []),
        sub_queries=final_state.get("sub_queries", []),
        retry_count=int(final_state.get("retry_count", 0)),
        groundedness_passed=groundedness.is_grounded if groundedness is not None else None,
        abstention_reason=final_state.get("abstention_reason"),
        metrics=final_state.get("metrics") or ExecutionMetrics(),
    )


@router.post(
    "/chat/stream",
    summary="Stream Agentic RAG workflow stages and response via Server-Sent Events (SSE)",
)
async def chat_stream(
    payload: ChatRequest,
    container: AppContainer = Depends(get_container),
) -> EventSourceResponse:
    """Stream typed SSE events (`status`, `retrieval`, `token`, `citations`, `done`, `error`)."""
    thread_id = payload.thread_id or f"thread_{uuid.uuid4().hex[:12]}"
    initial_state = build_initial_state(
        query=payload.query,
        thread_id=thread_id,
        project_id=payload.project_id,
        doc_type_filter=payload.doc_type_filter,
        max_retries=payload.max_retries,
        max_generation_retries=container.settings.graph_max_generation_retries,
    )
    run_config = _build_run_config(thread_id, container)

    async def event_generator() -> AsyncIterator[dict[str, str]]:
        last_status = "abstained"
        last_metrics = ExecutionMetrics()
        last_grounded: bool | None = None
        last_citations: list[Citation] = []
        final_answer = ""

        try:
            async for update in container.graph.astream(
                initial_state,
                config=run_config,
                stream_mode="updates",
            ):
                for node_name, node_output in update.items():
                    if not isinstance(node_output, dict):
                        continue

                    if "metrics" in node_output and isinstance(
                        node_output["metrics"], ExecutionMetrics
                    ):
                        last_metrics = node_output["metrics"]

                    if node_name == "analyze_query":
                        sub_q = node_output.get("sub_queries", [])
                        route = node_output.get("route", "retrieve")
                        yield {
                            "event": "status",
                            "data": json.dumps(
                                {
                                    "node": node_name,
                                    "detail": (
                                        "Clarification requested"
                                        if route == "clarify"
                                        else f"Decomposed into {len(sub_q)} sub-query(ies)"
                                    ),
                                    "sub_queries": sub_q,
                                }
                            ),
                        }

                    elif node_name == "retrieve_and_rerank":
                        chunks = node_output.get("retrieved_chunks", [])
                        yield {
                            "event": "retrieval",
                            "data": json.dumps(
                                {
                                    "node": node_name,
                                    "chunks_found": len(chunks),
                                    "sources": sorted({c.source_file for c in chunks}),
                                }
                            ),
                        }

                    elif node_name == "grade_retrieval":
                        grade = node_output.get("retrieval_grade")
                        rel = node_output.get("relevant_chunks", [])
                        yield {
                            "event": "status",
                            "data": json.dumps(
                                {
                                    "node": node_name,
                                    "detail": (
                                        f"CRAG grade: sufficient ({len(rel)} relevant chunks)"
                                        if grade and grade.is_sufficient
                                        else "CRAG grade: insufficient evidence"
                                    ),
                                }
                            ),
                        }

                    elif node_name == "rewrite_query":
                        yield {
                            "event": "status",
                            "data": json.dumps(
                                {
                                    "node": node_name,
                                    "detail": f"Retry #{node_output.get('retry_count', 1)}: rewritten queries",
                                    "active_queries": node_output.get("active_queries", []),
                                }
                            ),
                        }

                    elif node_name == "generate_answer":
                        last_citations = node_output.get("citations", [])
                        yield {
                            "event": "status",
                            "data": json.dumps(
                                {
                                    "node": node_name,
                                    "detail": f"Drafted grounded response with {len(last_citations)} citation(s)",
                                }
                            ),
                        }

                    elif node_name == "verify_groundedness":
                        check = node_output.get("groundedness")
                        if check is not None:
                            last_grounded = check.is_grounded
                            yield {
                                "event": "status",
                                "data": json.dumps(
                                    {
                                        "node": node_name,
                                        "detail": (
                                            "Groundedness guard passed"
                                            if check.is_grounded
                                            else "Groundedness guard flagged unsupported claims"
                                        ),
                                    }
                                ),
                            }

                    elif node_name in {"finalize_answer", "request_clarification", "abstain"}:
                        last_status = node_output.get("status", last_status)
                        final_answer = node_output.get("final_answer", "")
                        if "citations" in node_output:
                            last_citations = node_output["citations"]

            # Stream final verified answer in clean token-sized slices after groundedness audit
            if final_answer:
                words = final_answer.split(" ")
                chunk_size = 8
                for i in range(0, len(words), chunk_size):
                    piece = " ".join(words[i : i + chunk_size])
                    if i + chunk_size < len(words):
                        piece += " "
                    yield {"event": "token", "data": json.dumps({"delta": piece})}

            if last_citations:
                yield {
                    "event": "citations",
                    "data": json.dumps({"citations": [c.model_dump() for c in last_citations]}),
                }

            yield {
                "event": "done",
                "data": json.dumps(
                    {
                        "thread_id": thread_id,
                        "status": last_status,
                        "groundedness_passed": last_grounded,
                        "metrics": last_metrics.model_dump(),
                    }
                ),
            }
        except Exception as exc:
            yield {
                "event": "error",
                "data": json.dumps({"code": "WORKFLOW_ERROR", "message": str(exc)}),
            }

    return EventSourceResponse(event_generator())


@router.get(
    "/threads/{thread_id}",
    response_model=ThreadStateResponse,
    summary="Inspect checkpointed thread state",
)
async def get_thread_state(
    thread_id: str,
    container: AppContainer = Depends(get_container),
) -> ThreadStateResponse:
    """Return persisted conversation turns and citations from the LangGraph checkpointer."""
    snapshot = await container.graph.aget_state({"configurable": {"thread_id": thread_id}})
    values = getattr(snapshot, "values", None) or {}
    if not values:
        return ThreadStateResponse(thread_id=thread_id, found=False)

    raw_messages = values.get("messages", [])
    messages: list[ThreadMessage] = []
    for msg in raw_messages:
        msg_type = getattr(msg, "type", "ai")
        role: Literal["human", "ai", "system"] = (
            "human" if msg_type == "human" else ("system" if msg_type == "system" else "ai")
        )
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        messages.append(ThreadMessage(role=role, content=content))

    return ThreadStateResponse(
        thread_id=thread_id,
        found=True,
        status=values.get("status"),
        messages=messages,
        last_citations=values.get("citations", []),
    )
