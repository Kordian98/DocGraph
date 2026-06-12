"""LLM-as-a-Judge Pydantic structured-output evaluators and offline deterministic judge."""

import re
from typing import Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic_rag.schemas.graph import RetrievedChunk


class EvalCase(BaseModel):
    """Single gold-set evaluation case loaded from gold_set.yaml."""

    id: str
    category: str
    query: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    should_abstain: bool = False


class JudgeScore(BaseModel):
    """Structured single-metric LLM-as-a-Judge score."""

    score: float = Field(..., ge=0.0, le=1.0)
    reasoning: str


class CaseEvaluationResult(BaseModel):
    """Complete per-case evaluation output."""

    case_id: str
    category: str
    system_name: str
    status: str
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevancy: float = Field(..., ge=0.0, le=1.0)
    context_recall: float = Field(..., ge=0.0, le=1.0)
    refusal_accuracy: float = Field(..., ge=0.0, le=1.0)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieved_sources: list[str] = Field(default_factory=list)
    answer_preview: str = ""
    judge_notes: str = ""


class JudgeProtocol(Protocol):
    """Protocol implemented by both live LLM-as-a-Judge and offline deterministic judge."""

    async def evaluate_case(
        self,
        case: EvalCase,
        answer: str,
        status: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> tuple[float, float, float, float, str]: ...


FAITHFULNESS_PROMPT = """You are an impartial LLM-as-a-Judge evaluating FAITHFULNESS (0.0 to 1.0).
Score 1.0 if EVERY factual claim, code snippet, error code, and parameter in the answer is explicitly supported by the retrieved context (or if the system properly abstained without fabricating facts).
Penalize heavily for any hallucinated or extrapolated detail not present in the retrieved chunks."""

RELEVANCY_PROMPT = """You are an impartial LLM-as-a-Judge evaluating ANSWER RELEVANCY (0.0 to 1.0).
Score 1.0 if the answer directly, clearly, and completely solves the user's question.
If the question is unanswerable from the docs and the system cleanly abstained, score 1.0."""


def compute_context_recall(
    expected_sources: list[str],
    retrieved_chunks: list[RetrievedChunk],
    should_abstain: bool,
) -> float:
    """Deterministic context recall: fraction of expected source files retrieved."""
    if should_abstain or not expected_sources:
        return 1.0
    retrieved_files = {c.source_file for c in retrieved_chunks}
    hits = sum(1 for src in expected_sources if src in retrieved_files)
    return round(hits / len(expected_sources), 4)


def compute_refusal_accuracy(should_abstain: bool, status: str, answer: str) -> float:
    """Measure controlled abstention precision/recall on trap vs answerable questions."""
    abstained = status == "abstained" or (
        "cannot answer" in answer.lower() and "insufficient" in answer.lower()
    )
    if should_abstain:
        return 1.0 if abstained else 0.0
    return 0.0 if abstained else 1.0


class LLMJudgeSuite:
    """Live LLM-as-a-Judge using Pydantic structured outputs for faithfulness & relevancy."""

    def __init__(self, judge_llm: BaseChatModel) -> None:
        self.judge_llm = judge_llm

    async def _score(self, system_prompt: str, user_prompt: str) -> JudgeScore:
        structured = self.judge_llm.with_structured_output(JudgeScore)
        res = await structured.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        return res if isinstance(res, JudgeScore) else JudgeScore.model_validate(res)

    async def evaluate_case(
        self,
        case: EvalCase,
        answer: str,
        status: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> tuple[float, float, float, float, str]:
        context_recall = compute_context_recall(
            case.expected_sources, retrieved_chunks, case.should_abstain
        )
        refusal_accuracy = compute_refusal_accuracy(case.should_abstain, status, answer)

        context_blob = "\n\n".join(
            f"[{c.source_file} | {c.section_header}]\n{c.content}" for c in retrieved_chunks
        )
        faith_res = await self._score(
            FAITHFULNESS_PROMPT,
            f"Question:\n{case.query}\n\nRetrieved Context:\n{context_blob}\n\nAnswer:\n{answer}",
        )
        rel_res = await self._score(
            RELEVANCY_PROMPT,
            (
                f"Question:\n{case.query}\n\nShould Abstain: {case.should_abstain}\n"
                f"Expected Key Facts: {case.expected_facts}\n\nAnswer:\n{answer}"
            ),
        )
        notes = f"faithfulness={faith_res.reasoning} | relevancy={rel_res.reasoning}"
        return (
            round(faith_res.score, 4),
            round(rel_res.score, 4),
            context_recall,
            refusal_accuracy,
            notes,
        )


_WORD_RE = re.compile(r"[A-Za-z0-9_./:-]+")


class OfflineJudgeSuite:
    """Deterministic zero-API-call judge mirroring the LLM-as-a-Judge rubric for offline CI."""

    async def evaluate_case(
        self,
        case: EvalCase,
        answer: str,
        status: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> tuple[float, float, float, float, str]:
        context_recall = compute_context_recall(
            case.expected_sources, retrieved_chunks, case.should_abstain
        )
        refusal_accuracy = compute_refusal_accuracy(case.should_abstain, status, answer)

        if case.should_abstain:
            if refusal_accuracy == 1.0:
                return 1.0, 1.0, 1.0, 1.0, "Correctly abstained on unanswerable trap query."
            # Hallucinated an answer to an unanswerable trap question
            return 0.0, 0.0, 1.0, 0.0, "Hallucinated answer on trap query instead of abstaining."

        if status == "abstained":
            return 1.0, 0.0, context_recall, 0.0, "False abstention on an answerable query."

        # Faithfulness: verify answer terms are grounded in retrieved context
        context_text = " ".join(c.content.lower() for c in retrieved_chunks)
        context_tokens = set(_WORD_RE.findall(context_text))
        answer_tokens = [
            t.lower() for t in _WORD_RE.findall(answer) if len(t) > 3 and not t.startswith("[")
        ]
        if not answer_tokens:
            faithfulness = 0.0
        else:
            supported = sum(1 for tok in answer_tokens if tok in context_tokens)
            faithfulness = round(min(1.0, supported / len(answer_tokens)), 4)

        # Relevancy: check coverage of expected facts
        answer_lower = answer.lower()
        if case.expected_facts:
            fact_hits = sum(1 for fact in case.expected_facts if fact.lower() in answer_lower)
            relevancy = round(fact_hits / len(case.expected_facts), 4)
        else:
            relevancy = 1.0 if answer.strip() else 0.0

        return (
            faithfulness,
            relevancy,
            context_recall,
            refusal_accuracy,
            f"Offline audit: context_recall={context_recall}, relevancy={relevancy}",
        )
