"""LangGraph workflow nodes and brain abstractions (Live LLM + Deterministic Offline)."""

import re
import time
from typing import Any, Protocol, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from agentic_rag.graph.prompts import (
    GROUNDED_GENERATOR_PROMPT,
    GROUNDEDNESS_GUARD_PROMPT,
    QUERY_ANALYZER_PROMPT,
    QUERY_REWRITER_PROMPT,
    RETRIEVAL_GRADER_PROMPT,
)
from agentic_rag.graph.state import AgentState
from agentic_rag.logging import get_logger
from agentic_rag.providers.pricing import estimate_cost_usd
from agentic_rag.retrieval.hybrid import HybridRetriever
from agentic_rag.schemas.graph import (
    Citation,
    ExecutionMetrics,
    GroundedAnswer,
    GroundednessCheck,
    QueryAnalysis,
    QueryRewrite,
    RetrievalGrade,
    RetrievedChunk,
)

logger = get_logger(__name__)
_T = TypeVar("_T", bound=BaseModel)

_STOPWORDS = {
    "what",
    "when",
    "where",
    "which",
    "does",
    "with",
    "from",
    "that",
    "this",
    "have",
    "should",
    "after",
    "before",
    "about",
    "there",
    "their",
    "would",
    "could",
    "into",
    "your",
    "they",
    "them",
    "then",
    "than",
    "been",
    "were",
    "will",
    "also",
    "used",
    "how",
    "why",
    "the",
    "and",
    "for",
    "are",
    "can",
    "you",
    "our",
    "not",
    "use",
    "do",
    "is",
    "in",
    "on",
    "to",
    "of",
    "at",
    "by",
    "an",
    "as",
    "or",
    "if",
}
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_TECH_ID_RE = re.compile(
    r"\b(?:ERR_\d+|ADR-\d{3,4}|/[a-zA-Z0-9_{}/-]{2,}|--[a-z0-9-]+|X-[A-Za-z0-9-]+|Idempotency-Key)\b"
)


class UsageDelta(BaseModel):
    """Token and USD cost delta returned by a single structured model invocation."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class AgentBrain(Protocol):
    """Protocol abstracting structured LLM reasoning for every graph node."""

    async def analyze_query(self, query: str) -> tuple[QueryAnalysis, UsageDelta]: ...

    async def grade_retrieval(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[RetrievalGrade, UsageDelta]: ...

    async def rewrite_query(
        self,
        query: str,
        missing_info: str | None,
        previous_queries: list[str],
    ) -> tuple[QueryRewrite, UsageDelta]: ...

    async def generate_answer(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        unsupported_feedback: list[str] | None = None,
    ) -> tuple[GroundedAnswer, UsageDelta]: ...

    async def verify_groundedness(
        self,
        query: str,
        draft_answer: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[GroundednessCheck, UsageDelta]: ...


def _format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> str:
    """Serialize retrieved chunks with explicit IDs and metadata for LLM inspection."""
    formatted: list[str] = []
    for chunk in chunks:
        header = chunk.section_header or "General"
        endpoint = (
            f" | endpoint={chunk.http_method} {chunk.endpoint_path}" if chunk.endpoint_path else ""
        )
        formatted.append(
            f"--- CHUNK id={chunk.chunk_id} | source={chunk.source_file} "
            f"| section={header}{endpoint} ---\n{chunk.content}"
        )
    return "\n\n".join(formatted)


def _extract_usage(raw_message: Any, model_name: str) -> UsageDelta:
    """Extract prompt/completion token counts and estimated USD cost from a LangChain message."""
    usage = getattr(raw_message, "usage_metadata", None)
    if not isinstance(usage, dict):
        meta = getattr(raw_message, "response_metadata", {}) or {}
        usage = meta.get("token_usage") or meta.get("usage") or {}

    prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    cost = estimate_cost_usd(model_name, prompt_tokens, completion_tokens)
    return UsageDelta(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost,
    )


class LLMAgentBrain:
    """Production AgentBrain backed by fast & main LangChain structured-output chat models."""

    def __init__(
        self,
        fast_llm: BaseChatModel,
        main_llm: BaseChatModel,
        fast_model_name: str,
        main_model_name: str,
    ) -> None:
        self.fast_llm = fast_llm
        self.main_llm = main_llm
        self.fast_model_name = fast_model_name
        self.main_model_name = main_model_name

    async def _invoke_structured(
        self,
        llm: BaseChatModel,
        model_name: str,
        schema: type[_T],
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[_T, UsageDelta]:
        structured = llm.with_structured_output(schema, include_raw=True)
        result = await structured.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        if isinstance(result, dict) and "parsed" in result:
            parsed = result["parsed"]
            if parsed is None:
                parsing_error = result.get("parsing_error")
                raise ValueError(
                    f"Structured output parsing failed for {schema.__name__}: {parsing_error}"
                )
            usage = _extract_usage(result.get("raw"), model_name)
            typed_parsed = parsed if isinstance(parsed, schema) else schema.model_validate(parsed)
            return typed_parsed, usage
        typed_result = result if isinstance(result, schema) else schema.model_validate(result)
        return typed_result, UsageDelta()

    async def analyze_query(self, query: str) -> tuple[QueryAnalysis, UsageDelta]:
        return await self._invoke_structured(
            self.fast_llm,
            self.fast_model_name,
            QueryAnalysis,
            QUERY_ANALYZER_PROMPT,
            f"User query:\n{query}",
        )

    async def grade_retrieval(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[RetrievalGrade, UsageDelta]:
        context = _format_chunks_for_prompt(chunks)
        return await self._invoke_structured(
            self.fast_llm,
            self.fast_model_name,
            RetrievalGrade,
            RETRIEVAL_GRADER_PROMPT,
            f"User query:\n{query}\n\nRetrieved chunks:\n{context}",
        )

    async def rewrite_query(
        self,
        query: str,
        missing_info: str | None,
        previous_queries: list[str],
    ) -> tuple[QueryRewrite, UsageDelta]:
        user_prompt = (
            f"Original user query:\n{query}\n\n"
            f"Previous search queries:\n{previous_queries}\n\n"
            f"Missing information identified by grader:\n{missing_info or 'General low recall'}"
        )
        return await self._invoke_structured(
            self.main_llm,
            self.main_model_name,
            QueryRewrite,
            QUERY_REWRITER_PROMPT,
            user_prompt,
        )

    async def generate_answer(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        unsupported_feedback: list[str] | None = None,
    ) -> tuple[GroundedAnswer, UsageDelta]:
        context = _format_chunks_for_prompt(chunks)
        feedback_section = ""
        if unsupported_feedback:
            bullets = "\n".join(f"- {item}" for item in unsupported_feedback)
            feedback_section = f"\n\nIMPORTANT: Your previous draft contained unsupported claims that MUST be removed:\n{bullets}"
        user_prompt = (
            f"User query:\n{query}\n\nVerified context chunks:\n{context}{feedback_section}"
        )
        return await self._invoke_structured(
            self.main_llm,
            self.main_model_name,
            GroundedAnswer,
            GROUNDED_GENERATOR_PROMPT,
            user_prompt,
        )

    async def verify_groundedness(
        self,
        query: str,
        draft_answer: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[GroundednessCheck, UsageDelta]:
        context = _format_chunks_for_prompt(chunks)
        user_prompt = (
            f"User query:\n{query}\n\n"
            f"Draft answer:\n{draft_answer}\n\n"
            f"Verified context chunks:\n{context}"
        )
        return await self._invoke_structured(
            self.fast_llm,
            self.fast_model_name,
            GroundednessCheck,
            GROUNDEDNESS_GUARD_PROMPT,
            user_prompt,
        )


class HeuristicOfflineBrain:
    """Deterministic zero-API-call brain for unit tests and offline evaluation mode.

    Exercises every LangGraph branch (clarification, multi-query decomposition, CRAG
    grading, query rewriting, citation extraction, groundedness guard, and abstention)
    without requiring external LLM credentials.
    """

    def _extract_key_terms(self, text: str) -> set[str]:
        tokens = {t.lower().strip("?,.:;()[]") for t in _TOKEN_RE.findall(text)}
        return {t for t in tokens if len(t) > 2 and t not in _STOPWORDS}

    async def analyze_query(self, query: str) -> tuple[QueryAnalysis, UsageDelta]:
        stripped = query.strip()
        words = [w for w in _TOKEN_RE.findall(stripped) if w]
        if len(words) <= 2 and not _TECH_ID_RE.search(stripped):
            return (
                QueryAnalysis(
                    intent="clarify",
                    clarification_question=(
                        f"Could you clarify which PayPulse endpoint, error code, ADR, or operational "
                        f"procedure you are asking about regarding '{stripped}'?"
                    ),
                    sub_queries=[],
                    reasoning="Query is underspecified and lacks technical identifiers.",
                ),
                UsageDelta(prompt_tokens=40, completion_tokens=25, cost_usd=0.0),
            )

        # Decompose multi-part queries joined by "and" / "also" / "," / "?"
        sub_queries = [stripped]
        parts = [
            p.strip(" ?,")
            for p in re.split(
                r"(?:,?\s*\band\s+(?:also|how|what|which|when)\b|;|\?)",
                stripped,
                flags=re.IGNORECASE,
            )
            if len(p.strip()) > 12
        ]
        if len(parts) > 1:
            sub_queries = parts[:3]
        return (
            QueryAnalysis(
                intent="retrieve",
                sub_queries=sub_queries,
                reasoning=f"Decomposed into {len(sub_queries)} focused sub-query(ies).",
            ),
            UsageDelta(prompt_tokens=60, completion_tokens=30, cost_usd=0.0),
        )

    async def grade_retrieval(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[RetrievalGrade, UsageDelta]:
        if not chunks:
            return (
                RetrievalGrade(
                    is_sufficient=False,
                    relevant_chunk_ids=[],
                    missing_information="No chunks retrieved.",
                    reasoning="Retrieval returned an empty result set.",
                ),
                UsageDelta(prompt_tokens=50, completion_tokens=20, cost_usd=0.0),
            )

        q_terms = self._extract_key_terms(query)
        tech_ids = [m.group(0).lower() for m in _TECH_ID_RE.finditer(query)]

        relevant_ids: list[str] = []
        covered_terms: set[str] = set()
        covered_tech_ids: set[str] = set()

        for chunk in chunks:
            haystack = (
                f"{chunk.section_header or ''} {chunk.endpoint_path or ''} {chunk.content}".lower()
            )
            c_terms = self._extract_key_terms(haystack)
            overlap = q_terms & c_terms
            tech_hits = {tid for tid in tech_ids if tid in haystack}

            if tech_hits or (q_terms and (len(overlap) / len(q_terms)) >= 0.30):
                relevant_ids.append(chunk.chunk_id)
                covered_terms |= overlap
                covered_tech_ids |= tech_hits

        missing_tech = [tid for tid in tech_ids if tid not in covered_tech_ids]
        term_coverage = (len(covered_terms) / len(q_terms)) if q_terms else 0.0
        is_sufficient = bool(relevant_ids) and not missing_tech and term_coverage >= 0.45

        missing_info = None
        if not is_sufficient:
            missing = sorted((q_terms - covered_terms) | set(missing_tech))[:6]
            missing_info = f"Missing grounded evidence for terms: {', '.join(missing)}"

        return (
            RetrievalGrade(
                is_sufficient=is_sufficient,
                relevant_chunk_ids=relevant_ids,
                missing_information=missing_info,
                reasoning=f"Term coverage={term_coverage:.2f}, missing_tech={missing_tech}",
            ),
            UsageDelta(prompt_tokens=120, completion_tokens=35, cost_usd=0.0),
        )

    async def rewrite_query(
        self,
        query: str,
        missing_info: str | None,
        previous_queries: list[str],
    ) -> tuple[QueryRewrite, UsageDelta]:
        terms = sorted(self._extract_key_terms(query))
        rewritten = [" ".join(terms[:8]) or query]
        if missing_info:
            rewritten.append(f"{query} {missing_info}")
        return (
            QueryRewrite(
                rewritten_queries=rewritten[:2],
                reasoning="Focused query on exact technical keywords and missing facts.",
            ),
            UsageDelta(prompt_tokens=70, completion_tokens=25, cost_usd=0.0),
        )

    async def generate_answer(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        unsupported_feedback: list[str] | None = None,
    ) -> tuple[GroundedAnswer, UsageDelta]:
        q_terms = self._extract_key_terms(query)
        selected_lines: list[str] = []
        cited_ids: list[str] = []

        for chunk in chunks[:5]:
            # Preserve structured YAML/code/table evidence alongside highest-overlap lines
            lines = [
                ln.strip()
                for ln in chunk.content.splitlines()
                if ln.strip() and not ln.startswith("[") and not ln.startswith("```")
            ]
            if not lines:
                continue

            if chunk.doc_type == "openapi" or len(lines) <= 12:
                chosen = lines[:28]
            else:
                scored_indices = sorted(
                    range(len(lines)),
                    key=lambda idx: len(q_terms & self._extract_key_terms(lines[idx])),
                    reverse=True,
                )
                picked_idx: set[int] = set()
                for idx in scored_indices[:4]:
                    for offset in range(0, 3):
                        if idx + offset < len(lines):
                            picked_idx.add(idx + offset)
                chosen = [lines[i] for i in sorted(picked_idx)][:10]

            if chosen:
                section = chunk.section_header or "Document"
                snippet = " ".join(chosen)
                selected_lines.append(f"{snippet} [{chunk.source_file} § {section}]")
                cited_ids.append(chunk.chunk_id)

        answer = "\n".join(selected_lines)
        return (
            GroundedAnswer(answer=answer, cited_chunk_ids=cited_ids),
            UsageDelta(prompt_tokens=220, completion_tokens=90, cost_usd=0.0),
        )

    async def verify_groundedness(
        self,
        query: str,
        draft_answer: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[GroundednessCheck, UsageDelta]:
        corpus = "\n".join(c.content.lower() for c in chunks)
        has_citation = "[" in draft_answer and "]" in draft_answer
        draft_tech_ids = [m.group(0).lower() for m in _TECH_ID_RE.finditer(draft_answer)]
        unsupported = [tid for tid in draft_tech_ids if tid not in corpus]
        is_grounded = bool(draft_answer.strip()) and has_citation and not unsupported
        return (
            GroundednessCheck(
                is_grounded=is_grounded,
                unsupported_claims=unsupported,
                reasoning="Verified inline citations and technical symbols against retrieved chunks.",
            ),
            UsageDelta(prompt_tokens=150, completion_tokens=30, cost_usd=0.0),
        )


def _merge_metrics(
    current: ExecutionMetrics,
    node_name: str,
    elapsed_ms: float,
    usage: UsageDelta | None = None,
) -> ExecutionMetrics:
    timings = dict(current.node_timings_ms)
    timings[node_name] = round(timings.get(node_name, 0.0) + elapsed_ms, 2)
    prompt_tokens = current.prompt_tokens + (usage.prompt_tokens if usage else 0)
    completion_tokens = current.completion_tokens + (usage.completion_tokens if usage else 0)
    cost = round(current.total_cost_usd + (usage.cost_usd if usage else 0.0), 8)
    total_latency = round(sum(timings.values()), 2)
    return ExecutionMetrics(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_cost_usd=cost,
        latency_ms=total_latency,
        node_timings_ms=timings,
    )


class AgentWorkflowNodes:
    """Implements all stateful LangGraph nodes for the CRAG + Groundedness pipeline."""

    def __init__(self, retriever: HybridRetriever, brain: AgentBrain) -> None:
        self.retriever = retriever
        self.brain = brain

    async def analyze_query(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        analysis, usage = await self.brain.analyze_query(state["original_query"])
        elapsed = (time.perf_counter() - started) * 1000

        sub_queries = analysis.sub_queries or [state["original_query"]]
        logger.info(
            "node_analyze_query",
            thread_id=state["thread_id"],
            intent=analysis.intent,
            sub_queries=sub_queries,
        )
        return {
            "route": analysis.intent,
            "clarification_question": analysis.clarification_question,
            "sub_queries": sub_queries,
            "active_queries": sub_queries,
            "metrics": _merge_metrics(state["metrics"], "analyze_query", elapsed, usage),
        }

    async def request_clarification(self, state: AgentState) -> dict[str, Any]:
        question = state.get("clarification_question") or (
            "Your question is ambiguous. Could you specify the exact endpoint, error code, "
            "service, or operational scenario you need help with?"
        )
        return {
            "final_answer": question,
            "status": "clarification_needed",
            "citations": [],
            "messages": [AIMessage(content=question)],
        }

    async def retrieve_and_rerank(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        queries = state.get("active_queries") or [state["original_query"]]
        chunks = await self.retriever.retrieve(
            queries=queries,
            original_query=state["original_query"],
            doc_type=state.get("doc_type_filter"),
            project_id=state.get("project_id"),
        )
        elapsed = (time.perf_counter() - started) * 1000
        logger.info(
            "node_retrieve_and_rerank",
            thread_id=state["thread_id"],
            retry_count=state["retry_count"],
            chunks_retrieved=len(chunks),
        )
        return {
            "retrieved_chunks": chunks,
            "metrics": _merge_metrics(state["metrics"], "retrieve_and_rerank", elapsed),
        }

    async def grade_retrieval(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        chunks = state.get("retrieved_chunks", [])
        grade, usage = await self.brain.grade_retrieval(state["original_query"], chunks)
        elapsed = (time.perf_counter() - started) * 1000

        relevant_set = set(grade.relevant_chunk_ids)
        relevant_chunks = [c for c in chunks if c.chunk_id in relevant_set]
        if grade.is_sufficient and not relevant_chunks:
            # Guard against model marking sufficient without listing IDs
            relevant_chunks = chunks[:3]

        logger.info(
            "node_grade_retrieval",
            thread_id=state["thread_id"],
            is_sufficient=grade.is_sufficient,
            relevant_count=len(relevant_chunks),
            retry_count=state["retry_count"],
        )
        return {
            "retrieval_grade": grade,
            "relevant_chunks": relevant_chunks,
            "metrics": _merge_metrics(state["metrics"], "grade_retrieval", elapsed, usage),
        }

    async def rewrite_query(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        grade = state.get("retrieval_grade")
        missing = grade.missing_information if grade is not None else None
        rewrite, usage = await self.brain.rewrite_query(
            query=state["original_query"],
            missing_info=missing,
            previous_queries=state.get("active_queries", []),
        )
        elapsed = (time.perf_counter() - started) * 1000
        next_retry = state["retry_count"] + 1
        logger.info(
            "node_rewrite_query",
            thread_id=state["thread_id"],
            retry_count=next_retry,
            rewritten_queries=rewrite.rewritten_queries,
        )
        return {
            "active_queries": rewrite.rewritten_queries,
            "retry_count": next_retry,
            "metrics": _merge_metrics(state["metrics"], "rewrite_query", elapsed, usage),
        }

    async def generate_answer(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        chunks = state.get("relevant_chunks") or state.get("retrieved_chunks", [])
        prior_check = state.get("groundedness")
        unsupported = (
            prior_check.unsupported_claims
            if prior_check is not None and not prior_check.is_grounded
            else None
        )

        generated, usage = await self.brain.generate_answer(
            query=state["original_query"],
            chunks=chunks,
            unsupported_feedback=unsupported,
        )
        elapsed = (time.perf_counter() - started) * 1000

        chunk_map = {c.chunk_id: c for c in chunks}
        cited_ids = [cid for cid in generated.cited_chunk_ids if cid in chunk_map]
        if not cited_ids:
            cited_ids = [c.chunk_id for c in chunks[:3]]

        citations = [
            Citation(
                chunk_id=chunk_map[cid].chunk_id,
                source_file=chunk_map[cid].source_file,
                section_header=chunk_map[cid].section_header,
                endpoint_path=chunk_map[cid].endpoint_path,
                quote_excerpt=chunk_map[cid].content[:180].replace("\n", " "),
            )
            for cid in cited_ids
        ]

        next_gen_retry = state["generation_retry_count"] + (1 if unsupported else 0)
        return {
            "draft_answer": generated.answer,
            "citations": citations,
            "generation_retry_count": next_gen_retry,
            "metrics": _merge_metrics(state["metrics"], "generate_answer", elapsed, usage),
        }

    async def verify_groundedness(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        chunks = state.get("relevant_chunks") or state.get("retrieved_chunks", [])
        check, usage = await self.brain.verify_groundedness(
            query=state["original_query"],
            draft_answer=state.get("draft_answer", ""),
            chunks=chunks,
        )
        elapsed = (time.perf_counter() - started) * 1000
        logger.info(
            "node_verify_groundedness",
            thread_id=state["thread_id"],
            is_grounded=check.is_grounded,
            unsupported_count=len(check.unsupported_claims),
        )
        return {
            "groundedness": check,
            "metrics": _merge_metrics(state["metrics"], "verify_groundedness", elapsed, usage),
        }

    async def finalize_answer(self, state: AgentState) -> dict[str, Any]:
        answer = state.get("draft_answer", "")
        return {
            "final_answer": answer,
            "status": "answered",
            "abstention_reason": None,
            "messages": [AIMessage(content=answer)],
        }

    async def abstain(self, state: AgentState) -> dict[str, Any]:
        grade = state.get("retrieval_grade")
        grounded = state.get("groundedness")

        if grounded is not None and not grounded.is_grounded:
            reason = (
                "Generated draft failed the groundedness audit due to unsupported claims: "
                + "; ".join(grounded.unsupported_claims or [grounded.reasoning])
            )
        elif grade is not None and grade.missing_information:
            reason = grade.missing_information
        else:
            reason = (
                "Insufficient verified documentation was retrieved after exhausting retry limits."
            )

        message = (
            "I cannot answer this question reliably because the indexed technical documentation "
            f"does not contain sufficient verified evidence. Details: {reason}"
        )
        logger.info("node_abstain", thread_id=state["thread_id"], reason=reason)
        return {
            "final_answer": message,
            "status": "abstained",
            "abstention_reason": reason,
            "citations": [],
            "messages": [AIMessage(content=message)],
        }
