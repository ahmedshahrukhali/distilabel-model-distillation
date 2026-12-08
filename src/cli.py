"""Typer + Rich CLI for running distillation pipelines, ROI simulations, and recipe exports."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from src.arbitrage import SERVING_CATALOG, compute_arbitrage_report
from src.config import get_settings
from src.distilabel_dag import export_distilabel_pipeline_script
from src.distill import DistillationWorkbench
from src.models import PipelineRunRequest
from src.storage import RunLedger
from src.trainer_recipes import build_qlora_recipe, render_trl_training_script

app = typer.Typer(
    name="distill-bench",
    help="Frontier-to-Student LLM Distillation & Synthetic Data Curation CLI.",
)
console = Console()


@app.command()
def run(
    provider: str = typer.Option("mock", help="Backend: mock, gemini, openai, openrouter, groq, ollama, vllm"),
    teacher_model: str = typer.Option("frontier-teacher-70b", help="Teacher model identifier"),
    judge_model: str = typer.Option("prometheus-2-8x7b", help="LLM-as-a-Judge model identifier"),
    student_model: str = typer.Option("qwen2.5-7b-instruct", help="Target 7B/8B student model"),
    min_score: float = typer.Option(4.0, help="Minimum Prometheus-2 judge score (1.0 - 5.0)"),
    min_dpo_margin: float = typer.Option(0.5, help="Minimum score gap for DPO preference pairs"),
    daily_requests: int = typer.Option(50_000, help="Production daily traffic for ROI calculation"),
    limit_seeds: Optional[int] = typer.Option(None, help="Optional cap on seed prompts"),
    out: Optional[Path] = typer.Option(None, help="Directory to export SFT/DPO JSONL & HF DatasetDict"),
) -> None:
    """Execute the end-to-end synthetic distillation DAG and print benchmark tables."""
    req = PipelineRunRequest(
        provider=provider,
        teacher_model=teacher_model,
        judge_model=judge_model,
        student_model=student_model,
        min_judge_score=min_score,
        min_dpo_margin=min_dpo_margin,
        daily_requests=daily_requests,
        limit_seeds=limit_seeds,
    )
    wb = DistillationWorkbench()
    res = wb.run_pipeline(request=req, export_dir=out)

    settings = get_settings()
    RunLedger(settings.db_path).save_run(res)

    console.print(f"\n[bold cyan]Run Completed:[/bold cyan] {res.run_id} (provider={res.provider})")
    console.print(
        f"Seeds: {res.seed_count} | Passed Judge: [green]{res.passed_count}[/green] | "
        f"Rejected: [red]{res.rejected_count}[/red] | SFT Curated: {res.sft_dataset_size} | "
        f"DPO Pairs: {res.dpo_pairs_count} | Contamination Clean: [bold]{res.contamination_report.clean}[/bold]"
    )

    table = Table(title="Held-Out Benchmark Comparison")
    table.add_column("Tier", style="bold")
    table.add_column("Pass Rate")
    table.add_column("Schema Valid")
    table.add_column("Hallucination")
    table.add_column("Avg Judge")
    table.add_column("p50 Latency")
    table.add_column("Cost / 1M Tok")

    for summary in res.eval_comparison.values():
        table.add_row(
            summary.label,
            f"{summary.pass_rate_pct:.1f}%",
            f"{summary.schema_validity_pct:.1f}%",
            f"{summary.hallucination_rate_pct:.1f}%",
            f"{summary.avg_judge_score:.2f}/5.0",
            f"{summary.p50_latency_ms:.0f} ms",
            f"${summary.est_cost_per_1m_tokens_usd:.2f}",
        )
    console.print(table)

    arb = res.arbitrage_report
    console.print(
        f"\n[bold green]Arbitrage Summary:[/bold green] "
        f"Cost Reduction = [bold]{arb.cost_reduction_pct}%[/bold] | "
        f"Speedup = [bold]{arb.latency_speedup_x}x[/bold] | "
        f"Accuracy Retention = [bold]{arb.accuracy_retention_pct}%[/bold] | "
        f"Monthly Savings = [bold]${arb.monthly_savings_usd:,.2f}[/bold] | "
        f"Payback = [bold]{arb.payback_days} days[/bold]\n"
    )
    if out is not None:
        console.print(f"Exported artifacts to: [cyan]{out.resolve()}[/cyan]")


@app.command()
def arbitrage(
    teacher: str = typer.Option("gpt-4o", help="Teacher model key in serving catalog"),
    student: str = typer.Option("qwen2.5-7b-instruct", help="Student model key"),
    daily_requests: int = typer.Option(50_000, help="Daily production requests"),
) -> None:
    """Compute teacher-vs-student cost/latency arbitrage & GPU training payback."""
    t = SERVING_CATALOG.get(teacher, SERVING_CATALOG["gpt-4o"])
    s = SERVING_CATALOG.get(student, SERVING_CATALOG["qwen2.5-7b-instruct"])
    rep = compute_arbitrage_report(
        teacher_model=teacher,
        student_model=student,
        teacher_cost_per_1m_tokens=t["cost_per_1m"],
        student_cost_per_1m_tokens=s["cost_per_1m"],
        teacher_latency_ms=t["latency_ms"],
        student_latency_ms=s["latency_ms"],
        teacher_accuracy=t["accuracy"],
        student_accuracy=s["accuracy"],
        daily_requests=daily_requests,
    )
    console.print_json(rep.model_dump_json(indent=2))


@app.command("export-recipe")
def export_recipe(
    student: str = typer.Option("qwen2.5-7b-instruct", help="Target 7B/8B student"),
    method: Literal["sft", "dpo"] = typer.Option("sft", help="Training method: sft or dpo"),
    out: Path = typer.Option(Path("recipes/train_qlora.py"), help="Destination script path"),
) -> None:
    """Generate a validated Hugging Face peft + trl QLoRA training script."""
    recipe = build_qlora_recipe(student_model=student, method=method)
    script = render_trl_training_script(recipe)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(script, encoding="utf-8")
    console.print(
        f"Wrote {method.upper()} QLoRA script for [cyan]{recipe.student_model_hf_id}[/cyan] -> {out} "
        f"(VRAM={recipe.estimated_vram_gb} GB, peft_validated={recipe.peft_validated})"
    )


@app.command("export-distilabel")
def export_distilabel(
    teacher: str = typer.Option("gpt-4o", help="Teacher model"),
    judge: str = typer.Option("prometheus-eval/prometheus-7b-v2.0", help="Judge model"),
    out: Path = typer.Option(Path("recipes/run_distilabel_pipeline.py"), help="Destination script path"),
) -> None:
    """Export a standalone Hugging Face `distilabel` Pipeline Python script."""
    script = export_distilabel_pipeline_script(teacher_model=teacher, judge_model=judge)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(script, encoding="utf-8")
    console.print(f"Wrote Hugging Face distilabel pipeline script -> {out}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Launch the FastAPI Distillation Workbench API & interactive dashboard."""
    uvicorn.run("src.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
