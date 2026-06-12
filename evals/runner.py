"""CLI evaluation runner comparing Naive RAG vs. Agentic RAG with CI threshold gating.

Exits with code 0 when all CI thresholds pass and code 1 when any threshold is breached.
"""

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, Field

from agentic_rag.config import Settings, get_settings
from agentic_rag.db.checkpointer import PostgresCheckpointerManager
from agentic_rag.db.repository import InMemoryDocumentRepository
from agentic_rag.graph.nodes import (
    AgentBrain,
    AgentWorkflowNodes,
    HeuristicOfflineBrain,
    LLMAgentBrain,
)
from agentic_rag.graph.state import build_initial_state
from agentic_rag.graph.workflow import build_agent_graph
from agentic_rag.ingestion.pipeline import IngestionPipeline
from agentic_rag.providers.factory import (
    DeterministicHashEmbeddings,
    build_chat_model,
    build_embeddings,
)
from agentic_rag.retrieval.hybrid import HybridRetriever
from agentic_rag.retrieval.reranker import build_reranker
from evals.baselines import NaiveRAGBaseline
from evals.judges import (
    CaseEvaluationResult,
    EvalCase,
    JudgeProtocol,
    LLMJudgeSuite,
    OfflineJudgeSuite,
)


class ThresholdConfig(BaseModel):
    """CI quality gate thresholds loaded from thresholds.yaml."""

    faithfulness: float = 0.90
    answer_relevancy: float = 0.85
    context_recall: float = 0.85
    refusal_accuracy: float = 0.90
    max_avg_cost_usd: float = 0.05
    max_p95_latency_ms: float = 15000.0


class SystemSummary(BaseModel):
    """Aggregate quality and operational metrics for a single evaluated system."""

    system_name: str
    total_cases: int
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    refusal_accuracy: float
    avg_cost_usd: float
    total_cost_usd: float
    avg_tokens: float
    p50_latency_ms: float
    p95_latency_ms: float


class EvaluationReport(BaseModel):
    """Full comparison report serialized to JSON and Markdown."""

    generated_at: str
    mode: str
    gold_set_path: str
    passed_gate: bool
    gate_failures: list[str] = Field(default_factory=list)
    thresholds: ThresholdConfig
    agentic_summary: SystemSummary
    baseline_summary: SystemSummary
    cases: list[CaseEvaluationResult]


def load_gold_set(path: Path) -> list[EvalCase]:
    """Load evaluation cases from a YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw.get("cases", [])]


def load_thresholds(path: Path) -> ThresholdConfig:
    """Load CI quality gate thresholds from YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ThresholdConfig.model_validate(raw.get("thresholds", {}))


def summarize_results(system_name: str, results: list[CaseEvaluationResult]) -> SystemSummary:
    """Compute mean quality scores, cost metrics, and p50/p95 latency."""
    n = max(len(results), 1)
    latencies = [r.latency_ms for r in results] or [0.0]
    total_cost = sum(r.cost_usd for r in results)
    avg_tokens = sum(r.prompt_tokens + r.completion_tokens for r in results) / n

    return SystemSummary(
        system_name=system_name,
        total_cases=len(results),
        faithfulness=round(sum(r.faithfulness for r in results) / n, 4),
        answer_relevancy=round(sum(r.answer_relevancy for r in results) / n, 4),
        context_recall=round(sum(r.context_recall for r in results) / n, 4),
        refusal_accuracy=round(sum(r.refusal_accuracy for r in results) / n, 4),
        avg_cost_usd=round(total_cost / n, 6),
        total_cost_usd=round(total_cost, 6),
        avg_tokens=round(avg_tokens, 1),
        p50_latency_ms=round(float(np.percentile(latencies, 50)), 2),
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
    )


def evaluate_ci_gate(
    summary: SystemSummary,
    thresholds: ThresholdConfig,
) -> tuple[bool, list[str]]:
    """Verify Agentic RAG summary metrics against configured CI quality gate thresholds."""
    failures: list[str] = []
    if summary.faithfulness < thresholds.faithfulness:
        failures.append(
            f"faithfulness {summary.faithfulness:.3f} < threshold {thresholds.faithfulness:.3f}"
        )
    if summary.answer_relevancy < thresholds.answer_relevancy:
        failures.append(
            f"answer_relevancy {summary.answer_relevancy:.3f} < threshold {thresholds.answer_relevancy:.3f}"
        )
    if summary.context_recall < thresholds.context_recall:
        failures.append(
            f"context_recall {summary.context_recall:.3f} < threshold {thresholds.context_recall:.3f}"
        )
    if summary.refusal_accuracy < thresholds.refusal_accuracy:
        failures.append(
            f"refusal_accuracy {summary.refusal_accuracy:.3f} < threshold {thresholds.refusal_accuracy:.3f}"
        )
    if summary.avg_cost_usd > thresholds.max_avg_cost_usd:
        failures.append(
            f"avg_cost_usd ${summary.avg_cost_usd:.5f} > threshold ${thresholds.max_avg_cost_usd:.5f}"
        )
    if summary.p95_latency_ms > thresholds.max_p95_latency_ms:
        failures.append(
            f"p95_latency_ms {summary.p95_latency_ms:.1f}ms > threshold {thresholds.max_p95_latency_ms:.1f}ms"
        )
    return len(failures) == 0, failures


def render_markdown_report(report: EvaluationReport) -> str:
    """Render a GitHub-flavored Markdown comparison report for PRs and CI logs."""
    a = report.agentic_summary
    b = report.baseline_summary
    t = report.thresholds
    gate_badge = "PASS" if report.passed_gate else "FAIL"

    lines = [
        f"# DocGraph Evaluation Report (CI Gate: **{gate_badge}**)",
        "",
        f"- **Generated At:** `{report.generated_at}`",
        f"- **Mode:** `{report.mode}`",
        f"- **Gold Set:** `{report.gold_set_path}` ({a.total_cases} cases)",
        "",
        "## Naive RAG vs. DocGraph Comparison",
        "",
        "| Metric | Naive RAG Baseline | DocGraph | Delta | CI Threshold | Status |",
        "| :--- | ---: | ---: | ---: | ---: | :---: |",
        f"| Faithfulness | {b.faithfulness:.3f} | **{a.faithfulness:.3f}** | {a.faithfulness - b.faithfulness:+.3f} | >= {t.faithfulness:.2f} | {'PASS' if a.faithfulness >= t.faithfulness else 'FAIL'} |",
        f"| Answer Relevancy | {b.answer_relevancy:.3f} | **{a.answer_relevancy:.3f}** | {a.answer_relevancy - b.answer_relevancy:+.3f} | >= {t.answer_relevancy:.2f} | {'PASS' if a.answer_relevancy >= t.answer_relevancy else 'FAIL'} |",
        f"| Context Recall | {b.context_recall:.3f} | **{a.context_recall:.3f}** | {a.context_recall - b.context_recall:+.3f} | >= {t.context_recall:.2f} | {'PASS' if a.context_recall >= t.context_recall else 'FAIL'} |",
        f"| Refusal Accuracy | {b.refusal_accuracy:.3f} | **{a.refusal_accuracy:.3f}** | {a.refusal_accuracy - b.refusal_accuracy:+.3f} | >= {t.refusal_accuracy:.2f} | {'PASS' if a.refusal_accuracy >= t.refusal_accuracy else 'FAIL'} |",
        f"| Avg Cost / Query (USD) | ${b.avg_cost_usd:.5f} | ${a.avg_cost_usd:.5f} | ${a.avg_cost_usd - b.avg_cost_usd:+.5f} | <= ${t.max_avg_cost_usd:.3f} | {'PASS' if a.avg_cost_usd <= t.max_avg_cost_usd else 'FAIL'} |",
        f"| Avg Tokens / Query | {b.avg_tokens:.1f} | {a.avg_tokens:.1f} | {a.avg_tokens - b.avg_tokens:+.1f} | n/a | n/a |",
        f"| p50 Latency (ms) | {b.p50_latency_ms:.1f} | {a.p50_latency_ms:.1f} | {a.p50_latency_ms - b.p50_latency_ms:+.1f} | n/a | n/a |",
        f"| p95 Latency (ms) | {b.p95_latency_ms:.1f} | {a.p95_latency_ms:.1f} | {a.p95_latency_ms - b.p95_latency_ms:+.1f} | <= {t.max_p95_latency_ms:.1f} | {'PASS' if a.p95_latency_ms <= t.max_p95_latency_ms else 'FAIL'} |",
        "",
    ]

    if report.gate_failures:
        lines.append("## Gate Breaches")
        lines.append("")
        for breach in report.gate_failures:
            lines.append(f"- {breach}")
        lines.append("")

    lines.extend(
        [
            "## Per-Case Breakdown (Agentic RAG)",
            "",
            "| Case ID | Category | Status | Faithfulness | Relevancy | Context Recall | Refusal Acc | Latency (ms) |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for case in report.cases:
        if case.system_name != "agentic_rag":
            continue
        lines.append(
            f"| `{case.case_id}` | {case.category} | `{case.status}` | "
            f"{case.faithfulness:.2f} | {case.answer_relevancy:.2f} | "
            f"{case.context_recall:.2f} | {case.refusal_accuracy:.2f} | {case.latency_ms:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


async def run_evaluation(
    gold_set_path: Path,
    thresholds_path: Path,
    docs_dir: Path,
    offline: bool = False,
    settings: Settings | None = None,
) -> EvaluationReport:
    """Execute end-to-end Naive RAG vs. Agentic RAG evaluation over the gold set."""
    cfg = settings or get_settings()
    cases = load_gold_set(gold_set_path)
    thresholds = load_thresholds(thresholds_path)

    repository = InMemoryDocumentRepository()
    embeddings: Any
    brain: AgentBrain
    judge: JudgeProtocol
    baseline_llm = None

    if offline:
        embeddings = DeterministicHashEmbeddings(dimensions=384)
        brain = HeuristicOfflineBrain()
        judge = OfflineJudgeSuite()
    else:
        embeddings = build_embeddings(cfg)
        fast_llm = build_chat_model(cfg, role="fast")
        main_llm = build_chat_model(cfg, role="main")
        judge_llm = build_chat_model(cfg, role="judge")
        brain = LLMAgentBrain(
            fast_llm=fast_llm,
            main_llm=main_llm,
            fast_model_name=cfg.active_fast_model,
            main_model_name=cfg.active_main_model,
        )
        judge = LLMJudgeSuite(judge_llm=judge_llm)
        baseline_llm = fast_llm

    pipeline = IngestionPipeline(
        repository=repository,
        embeddings=embeddings,
        max_chars=cfg.chunk_max_chars,
        dedup_cosine_threshold=cfg.dedup_cosine_threshold,
    )
    await pipeline.ingest_directory(docs_dir, force_reindex=True)

    retriever = HybridRetriever(
        repository=repository,
        embeddings=embeddings,
        reranker=build_reranker(cfg),
        top_k_dense=cfg.retrieval_top_k_dense,
        top_k_sparse=cfg.retrieval_top_k_sparse,
        final_top_k=cfg.retrieval_final_top_k,
        rrf_k=cfg.rrf_k,
        dedup_threshold=cfg.dedup_cosine_threshold,
    )
    nodes = AgentWorkflowNodes(retriever=retriever, brain=brain)
    graph = build_agent_graph(
        nodes=nodes,
        checkpointer=PostgresCheckpointerManager.create_memory_checkpointer(),
    )
    baseline = NaiveRAGBaseline(
        repository=repository,
        embeddings=embeddings,
        llm=baseline_llm,
        model_name=cfg.active_fast_model,
    )

    semaphore = asyncio.Semaphore(1 if offline else 4)

    async def _evaluate_one(case: EvalCase) -> tuple[CaseEvaluationResult, CaseEvaluationResult]:
        async with semaphore:
            # 1. Agentic RAG evaluation
            started = time.perf_counter()
            thread_id = f"eval_{case.id}"
            initial = build_initial_state(
                query=case.query,
                thread_id=thread_id,
                max_retries=cfg.graph_max_retries,
                max_generation_retries=cfg.graph_max_generation_retries,
            )
            state = await graph.ainvoke(initial, config={"configurable": {"thread_id": thread_id}})
            agent_latency = round((time.perf_counter() - started) * 1000, 2)
            agent_chunks = state.get("relevant_chunks") or state.get("retrieved_chunks", [])
            agent_answer = state.get("final_answer", "")
            agent_status = state.get("status", "abstained")
            agent_metrics = state.get("metrics")

            faith, rel, recall, refusal, notes = await judge.evaluate_case(
                case=case,
                answer=agent_answer,
                status=agent_status,
                retrieved_chunks=agent_chunks,
            )
            agentic_row = CaseEvaluationResult(
                case_id=case.id,
                category=case.category,
                system_name="agentic_rag",
                status=agent_status,
                faithfulness=faith,
                answer_relevancy=rel,
                context_recall=recall,
                refusal_accuracy=refusal,
                latency_ms=agent_latency,
                cost_usd=agent_metrics.total_cost_usd if agent_metrics else 0.0,
                prompt_tokens=agent_metrics.prompt_tokens if agent_metrics else 0,
                completion_tokens=agent_metrics.completion_tokens if agent_metrics else 0,
                retrieved_sources=sorted({c.source_file for c in agent_chunks}),
                answer_preview=agent_answer[:160],
                judge_notes=notes,
            )

            # 2. Naive RAG baseline evaluation
            base_out = await baseline.ask(case.query)
            b_faith, b_rel, b_recall, b_refusal, b_notes = await judge.evaluate_case(
                case=case,
                answer=base_out.answer,
                status=base_out.status,
                retrieved_chunks=base_out.retrieved_chunks,
            )
            baseline_row = CaseEvaluationResult(
                case_id=case.id,
                category=case.category,
                system_name="naive_rag",
                status=base_out.status,
                faithfulness=b_faith,
                answer_relevancy=b_rel,
                context_recall=b_recall,
                refusal_accuracy=b_refusal,
                latency_ms=base_out.metrics.latency_ms,
                cost_usd=base_out.metrics.total_cost_usd,
                prompt_tokens=base_out.metrics.prompt_tokens,
                completion_tokens=base_out.metrics.completion_tokens,
                retrieved_sources=sorted({c.source_file for c in base_out.retrieved_chunks}),
                answer_preview=base_out.answer[:160],
                judge_notes=b_notes,
            )
            return agentic_row, baseline_row

    paired_results = await asyncio.gather(*(_evaluate_one(case) for case in cases))
    agentic_results = [pair[0] for pair in paired_results]
    baseline_results = [pair[1] for pair in paired_results]

    agentic_summary = summarize_results("agentic_rag", agentic_results)
    baseline_summary = summarize_results("naive_rag", baseline_results)
    passed, failures = evaluate_ci_gate(agentic_summary, thresholds)

    return EvaluationReport(
        generated_at=datetime.now(UTC).isoformat(),
        mode="offline" if offline else f"live:{cfg.llm_provider}",
        gold_set_path=str(gold_set_path),
        passed_gate=passed,
        gate_failures=failures,
        thresholds=thresholds,
        agentic_summary=agentic_summary,
        baseline_summary=baseline_summary,
        cases=[*agentic_results, *baseline_results],
    )


def main() -> None:
    """CLI entrypoint for executing the evaluation suite and enforcing CI thresholds."""
    parser = argparse.ArgumentParser(
        description="Run the Agentic RAG LLM-as-a-Judge evaluation suite and CI quality gate."
    )
    parser.add_argument("--gold-set", type=Path, default=Path("evals/gold_set.yaml"))
    parser.add_argument("--thresholds", type=Path, default=Path("evals/thresholds.yaml"))
    parser.add_argument("--docs-dir", type=Path, default=Path("sample_docs"))
    parser.add_argument("--output-dir", type=Path, default=Path("evals/reports"))
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run with deterministic local embeddings and offline judge (zero API cost).",
    )
    args = parser.parse_args()

    report = asyncio.run(
        run_evaluation(
            gold_set_path=args.gold_set,
            thresholds_path=args.thresholds,
            docs_dir=args.docs_dir,
            offline=args.offline,
        )
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "latest_report.json"
    md_path = args.output_dir / "latest_report.md"

    json_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    md_content = render_markdown_report(report)
    md_path.write_text(md_content, encoding="utf-8")

    print(md_content)
    print(f"Reports written to {md_path} and {json_path}")

    if not report.passed_gate:
        print("CI Quality Gate FAILED:", "; ".join(report.gate_failures), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
