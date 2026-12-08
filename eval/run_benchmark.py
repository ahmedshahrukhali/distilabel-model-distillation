"""Reproducible evaluation & distillation benchmark harness.

Runs the full synthetic curation + Prometheus-2 filtering + held-out benchmark pipeline,
exporting JSON metrics and a human-readable Markdown report into `eval/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.distill import DistillationWorkbench  # noqa: E402
from src.models import PipelineRunRequest  # noqa: E402


def render_markdown_summary(report: dict) -> str:
    """Format benchmark comparison and arbitrage findings as Markdown."""
    ec = report["eval_comparison"]
    arb = report["arbitrage_report"]
    contam = report["contamination_report"]
    dedup = report["dedup_stats"]
    recipe = report["qlora_recipe"]

    lines = [
        "# Distillation Benchmark Report",
        "",
        f"- **Run ID:** `{report['run_id']}`",
        f"- **Provider:** `{report['provider']}`",
        f"- **Teacher:** `{report['teacher_model']}` | **Judge:** `{report['judge_model']}` | **Student:** `{report['student_model']}`",
        f"- **Seeds Processed:** `{report['seed_count']}` | **Passed Judge (>={report['min_judge_score']}):** `{report['passed_count']}` | **Rejected:** `{report['rejected_count']}`",
        f"- **Curated SFT Records:** `{report['sft_dataset_size']}` (dedup removed `{dedup['exact_duplicates_removed']}` exact, `{dedup['near_duplicates_removed']}` near)",
        f"- **Curated DPO Preference Pairs:** `{report['dpo_pairs_count']}`",
        f"- **Held-Out Eval Contamination ({contam['ngram_size']}-gram):** `{contam['contamination_rate_pct']}%` (`clean={contam['clean']}`)",
        f"- **Provenance SHA-256:** `{report['provenance_sha256']}`",
        "",
        "## Held-Out Benchmark Comparison (12 Disjoint Enterprise Tasks)",
        "",
        "| Model Tier | Pass Rate | Schema Valid | Avg Fact Coverage | Hallucination Rate | Avg Judge Score | p50 Latency | Cost / 1M Tok |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier in ("frontier_teacher", "baseline_student", "distilled_student"):
        m = ec[tier]
        lines.append(
            f"| **{m['label']}** | {m['pass_rate_pct']:.1f}% | {m['schema_validity_pct']:.1f}% | "
            f"{m['avg_fact_coverage_pct']:.1f}% | {m['hallucination_rate_pct']:.1f}% | "
            f"{m['avg_judge_score']:.2f}/5.0 | {m['p50_latency_ms']:.0f} ms | ${m['est_cost_per_1m_tokens_usd']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Production Cost, Latency & ROI Arbitrage",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| **Inference Cost Reduction** | **{arb['cost_reduction_pct']:.2f}%** |",
            f"| **p50 Latency Speedup** | **{arb['latency_speedup_x']:.2f}x** |",
            f"| **Accuracy Retention (vs. Teacher)** | **{arb['accuracy_retention_pct']:.2f}%** |",
            f"| **Distillation Lift (vs. Zero-Shot Student)** | **+{arb['distillation_accuracy_lift_pts']:.2f} pts** |",
            f"| **Monthly Teacher Cost ({arb['daily_requests']:,} req/day)** | ${arb['monthly_teacher_cost_usd']:,.2f} |",
            f"| **Monthly Student Cost ({arb['daily_requests']:,} req/day)** | ${arb['monthly_student_cost_usd']:,.2f} |",
            f"| **Monthly Net Savings** | **${arb['monthly_savings_usd']:,.2f}** |",
            f"| **One-Time Campaign + QLoRA Cost** | ${arb['one_time_distillation_cost_usd']:,.2f} |",
            f"| **Payback Period** | **{arb['payback_days']:.2f} days** |",
            f"| **QLoRA VRAM Budget ({recipe['student_model_hf_id']})** | {recipe['estimated_vram_gb']:.2f} GB ({recipe['recommended_gpu']}) |",
            "",
            "## Judge Rejection Taxonomy",
            "",
        ]
    )
    if report["rejection_taxonomy"]:
        for reason, count in sorted(report["rejection_taxonomy"].items()):
            lines.append(f"- `{reason}`: {count}")
    else:
        lines.append("- None")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run distillation benchmark harness.")
    parser.add_argument("--provider", default="mock", help="LLM backend provider")
    parser.add_argument("--teacher", default="frontier-teacher-70b", help="Teacher model ID")
    parser.add_argument("--judge", default="prometheus-2-8x7b", help="Judge model ID")
    parser.add_argument("--student", default="qwen2.5-7b-instruct", help="Student model ID")
    parser.add_argument("--min-score", type=float, default=4.0, help="Min judge score")
    parser.add_argument("--limit-seeds", type=int, default=None, help="Optional cap on seed prompts")
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Optional directory to export curated SFT/DPO JSONL & HF DatasetDict",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=PROJECT_ROOT / "eval" / "latest_report.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=PROJECT_ROOT / "eval" / "benchmark_summary.md",
        help="Output Markdown path",
    )
    args = parser.parse_args()

    req = PipelineRunRequest(
        provider=args.provider,
        teacher_model=args.teacher,
        judge_model=args.judge,
        student_model=args.student,
        min_judge_score=args.min_score,
        limit_seeds=args.limit_seeds,
    )
    wb = DistillationWorkbench()
    res = wb.run_pipeline(request=req, export_dir=args.export_dir)

    # Exclude verbose raw trajectory bodies from committed summary JSON for readability
    compact = res.model_dump(exclude={"trajectories", "sft_examples"})
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(compact, indent=2), encoding="utf-8")
    args.out_md.write_text(render_markdown_summary(compact), encoding="utf-8")

    print(
        f"Benchmark complete -> {args.out_json} & {args.out_md} | "
        f"Cost Reduction={res.arbitrage_report.cost_reduction_pct}% | "
        f"Speedup={res.arbitrage_report.latency_speedup_x}x | "
        f"Retention={res.arbitrage_report.accuracy_retention_pct}%"
    )


if __name__ == "__main__":
    main()
