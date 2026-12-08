"""Core pipeline tests including backwards-compatible facade and full DistillationWorkbench runs."""

from pathlib import Path

from src.distill import (
    DistilabelPipeline,
    DistillationExample,
    DistillationWorkbench,
    load_eval_benchmark,
    load_seed_prompts,
)
from src.models import PipelineRunRequest


def test_distilabel_filtering_and_arbitrage():
    """Backwards-compatible smoke test for the lightweight DistilabelPipeline facade."""
    pipe = DistilabelPipeline(min_judge_score=4.0)
    samples = [
        DistillationExample("Query 1", "Good answer", 4.7, "trace 1"),
        DistillationExample("Query 2", "Weak answer", 2.5, "trace 2"),
    ]
    kept = pipe.filter_synthetic_corpus(samples)
    assert len(kept) == 1
    assert kept[0].judge_score == 4.7

    metrics = pipe.compute_arbitrage_metrics(
        teacher_cost_per_1m_tokens=15.0,
        student_cost_per_1m_tokens=0.80,
        teacher_latency_ms=3200.0,
        student_latency_ms=650.0,
        teacher_accuracy=0.91,
        student_accuracy=0.895,
    )
    assert metrics["cost_reduction_pct"] > 90.0
    assert metrics["latency_speedup_x"] > 4.5
    assert metrics["accuracy_retention_pct"] > 98.0


def test_seed_and_eval_corpora_loaded():
    from src.judge import DeterministicVerifier
    from src.models import TeacherTrajectory

    seeds = load_seed_prompts()
    evals = load_eval_benchmark()
    assert len(seeds) == 24
    assert len(evals) == 12
    assert {s.domain for s in seeds} == {
        "supply_chain_exception",
        "financial_compliance",
        "sql_analytics",
    }
    assert set(s.prompt_id for s in seeds).isdisjoint({e.prompt_id for e in evals})

    # Verify every golden reference answer passes the deterministic verifier cleanly
    verifier = DeterministicVerifier()
    for prompt in seeds + evals:
        ref_traj = TeacherTrajectory(
            trajectory_id=f"ref_{prompt.prompt_id}",
            prompt_id=prompt.prompt_id,
            domain=prompt.domain,
            model_id="golden_reference",
            provider="reference",
            response=prompt.reference_answer,
            reasoning_trace="Verified ground-truth reference answer.",
        )
        check = verifier.verify(prompt, ref_traj)
        assert check.passed_precheck is True, f"{prompt.prompt_id} failed: {check.rejection_reasons}"


def test_full_workbench_pipeline_and_export(tmp_path: Path):
    wb = DistillationWorkbench()
    req = PipelineRunRequest(
        provider="mock",
        teacher_model="frontier-teacher-70b",
        student_model="qwen2.5-7b-instruct",
        min_judge_score=4.0,
    )
    export_dir = tmp_path / "export"
    res = wb.run_pipeline(request=req, export_dir=export_dir)

    assert res.seed_count == 24
    assert res.passed_count > 15
    assert res.rejected_count >= 1
    assert res.sft_dataset_size == res.passed_count
    assert res.dpo_pairs_count >= 5
    assert res.contamination_report.clean is True
    assert res.contamination_report.contamination_rate_pct == 0.0
    assert len(res.provenance_sha256) == 64

    # Arbitrage assertions
    assert res.arbitrage_report.cost_reduction_pct >= 90.0
    assert res.arbitrage_report.latency_speedup_x >= 4.0
    assert res.arbitrage_report.accuracy_retention_pct >= 95.0
    assert res.arbitrage_report.payback_days < 30.0

    # Distilled student should outperform baseline zero-shot student on held-out eval
    baseline = res.eval_comparison["baseline_student"]
    distilled = res.eval_comparison["distilled_student"]
    assert distilled.pass_rate_pct >= baseline.pass_rate_pct

    # Export files exist
    assert (export_dir / "sft_train.jsonl").exists()
    assert (export_dir / "dpo_preferences.jsonl").exists()
    assert (export_dir / "DATASET_CARD.md").exists()
