"""Unit tests for the evaluation harness gold set, CI threshold gating, and baseline comparison."""

from pathlib import Path

from evals.runner import (
    SystemSummary,
    ThresholdConfig,
    evaluate_ci_gate,
    load_gold_set,
    load_thresholds,
    run_evaluation,
)


def test_gold_set_meets_coverage_requirements() -> None:
    cases = load_gold_set(Path("evals/gold_set.yaml"))
    assert 20 <= len(cases) <= 30

    categories = {c.category for c in cases}
    assert {"exact_lookup", "multi_hop", "unanswerable_trap"} <= categories

    traps = [c for c in cases if c.should_abstain]
    assert len(traps) >= 6


def test_ci_quality_gate_detects_threshold_breach() -> None:
    thresholds = ThresholdConfig(
        faithfulness=0.90,
        answer_relevancy=0.85,
        context_recall=0.85,
        refusal_accuracy=0.90,
    )
    failing_summary = SystemSummary(
        system_name="agentic_rag",
        total_cases=25,
        faithfulness=0.84,
        answer_relevancy=0.88,
        context_recall=0.90,
        refusal_accuracy=0.80,
        avg_cost_usd=0.002,
        total_cost_usd=0.05,
        avg_tokens=800.0,
        p50_latency_ms=400.0,
        p95_latency_ms=900.0,
    )
    passed, failures = evaluate_ci_gate(failing_summary, thresholds)
    assert passed is False
    assert len(failures) == 2
    assert any("faithfulness" in f for f in failures)
    assert any("refusal_accuracy" in f for f in failures)


async def test_offline_eval_suite_passes_gate_and_beats_naive_baseline() -> None:
    report = await run_evaluation(
        gold_set_path=Path("evals/gold_set.yaml"),
        thresholds_path=Path("evals/thresholds.yaml"),
        docs_dir=Path("sample_docs"),
        offline=True,
    )
    thresholds = load_thresholds(Path("evals/thresholds.yaml"))
    assert report.passed_gate is True, f"Gate failed: {report.gate_failures}"
    assert report.agentic_summary.faithfulness >= thresholds.faithfulness
    assert report.agentic_summary.refusal_accuracy > report.baseline_summary.refusal_accuracy
