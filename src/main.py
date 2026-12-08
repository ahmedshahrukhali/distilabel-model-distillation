"""FastAPI REST API & interactive Distillation Workbench web application."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.arbitrage import SERVING_CATALOG, compute_arbitrage_report
from src.config import get_settings
from src.dashboard_html import render_dashboard_html
from src.distilabel_dag import export_distilabel_pipeline_script, is_distilabel_installed
from src.distill import DistillationWorkbench, load_seed_prompts
from src.models import ArbitrageReport, PipelineRunRequest, PipelineRunResult, QLoRATrainingRecipe
from src.storage import RunLedger
from src.trainer_recipes import build_qlora_recipe, render_trl_training_script

app = FastAPI(
    title="Distilabel Model Distillation Workbench",
    version="1.0.0",
    description=(
        "Synthetic trajectory curation, Prometheus-2 / DeepEval LLM-as-a-Judge filtering, "
        "QLoRA SFT/DPO recipe generation, and teacher-to-student cost/latency arbitrage."
    ),
)


def _get_ledger() -> RunLedger:
    settings = get_settings()
    return RunLedger(settings.db_path)


class ArbitrageSimRequest(BaseModel):
    teacher_model: str = "frontier-teacher-70b"
    student_model: str = "qwen2.5-7b-instruct"
    daily_requests: int = Field(default=50_000, ge=100)
    avg_tokens_per_request: int = Field(default=1_200, ge=100)
    one_time_distillation_cost_usd: float = Field(default=42.50, ge=0.0)


class RecipeRequest(BaseModel):
    student_model: str = "qwen2.5-7b-instruct"
    method: Literal["sft", "dpo"] = "sft"
    dataset_size: int = Field(default=2000, ge=20)
    lora_r: int = Field(default=16, ge=4, le=128)
    lora_alpha: int = Field(default=32, ge=8, le=256)
    max_seq_length: int = Field(default=2048, ge=512, le=8192)


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    """Serve the interactive Distillation Workbench UI."""
    return render_dashboard_html()


@app.get("/health")
def health() -> Dict[str, Any]:
    """Liveness and capability probe."""
    settings = get_settings()
    return {
        "status": "ok",
        "version": "1.0.0",
        "default_provider": settings.provider,
        "native_distilabel_installed": is_distilabel_installed(),
        "seed_prompts_loaded": len(load_seed_prompts()),
    }


@app.get("/api/v1/seeds")
def list_seeds() -> List[Dict[str, Any]]:
    """Return all curated domain seed prompts."""
    return [s.model_dump() for s in load_seed_prompts()]


@app.post("/api/v1/runs", response_model=PipelineRunResult)
def create_run(request: PipelineRunRequest) -> PipelineRunResult:
    """Execute an end-to-end distillation pipeline run and persist it to the SQLite ledger."""
    try:
        workbench = DistillationWorkbench()
        result = workbench.run_pipeline(request=request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _get_ledger().save_run(result)
    return result


@app.get("/api/v1/runs")
def list_runs(limit: int = 25) -> List[Dict[str, Any]]:
    """List recent distillation pipeline runs from the provenance ledger."""
    return _get_ledger().list_runs(limit=limit)


@app.get("/api/v1/runs/{run_id}", response_model=PipelineRunResult)
def get_run(run_id: str) -> PipelineRunResult:
    """Retrieve a persisted run artifact by run_id."""
    result = _get_ledger().get_run(run_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return result


@app.get("/api/v1/runs/{run_id}/export/{artifact_format}", response_class=PlainTextResponse)
def export_run_artifact(
    run_id: str,
    artifact_format: Literal["sft_jsonl", "dpo_jsonl", "qlora_script", "distilabel_script"],
) -> PlainTextResponse:
    """Download curated SFT JSONL, DPO JSONL, QLoRA TRL script, or Distilabel pipeline script."""
    result = _get_ledger().get_run(run_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    if artifact_format == "sft_jsonl":
        body = "\n".join(json.dumps(ex.model_dump()) for ex in result.sft_examples)
        return PlainTextResponse(
            content=body + ("\n" if body else ""),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="{run_id}_sft.jsonl"'},
        )
    if artifact_format == "dpo_jsonl":
        body = "\n".join(json.dumps(p.model_dump()) for p in result.dpo_pairs)
        return PlainTextResponse(
            content=body + ("\n" if body else ""),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="{run_id}_dpo.jsonl"'},
        )
    if artifact_format == "qlora_script":
        script = render_trl_training_script(result.qlora_recipe)
        return PlainTextResponse(
            content=script,
            media_type="text/x-python",
            headers={"Content-Disposition": f'attachment; filename="{run_id}_train_qlora.py"'},
        )
    script = export_distilabel_pipeline_script(
        teacher_model=result.teacher_model,
        judge_model=result.judge_model,
        min_judge_score=result.min_judge_score,
    )
    return PlainTextResponse(
        content=script,
        media_type="text/x-python",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_distilabel_pipeline.py"'},
    )


@app.post("/api/v1/arbitrage/simulate", response_model=ArbitrageReport)
def simulate_arbitrage(req: ArbitrageSimRequest) -> ArbitrageReport:
    """Simulate teacher-vs-student production unit economics and GPU payback period."""
    t_prof = SERVING_CATALOG.get(req.teacher_model, SERVING_CATALOG["frontier-teacher-70b"])
    s_prof = SERVING_CATALOG.get(req.student_model, SERVING_CATALOG["qwen2.5-7b-instruct"])
    return compute_arbitrage_report(
        teacher_model=req.teacher_model,
        student_model=req.student_model,
        teacher_cost_per_1m_tokens=t_prof["cost_per_1m"],
        student_cost_per_1m_tokens=s_prof["cost_per_1m"],
        teacher_latency_ms=t_prof["latency_ms"],
        student_latency_ms=s_prof["latency_ms"],
        teacher_accuracy=t_prof["accuracy"],
        student_accuracy=s_prof["accuracy"],
        daily_requests=req.daily_requests,
        avg_tokens_per_request=req.avg_tokens_per_request,
        one_time_distillation_cost_usd=req.one_time_distillation_cost_usd,
    )


@app.post("/api/v1/recipes/qlora", response_model=QLoRATrainingRecipe)
def generate_qlora_recipe(req: RecipeRequest) -> QLoRATrainingRecipe:
    """Validate and budget a QLoRA SFT or DPO recipe."""
    return build_qlora_recipe(
        student_model=req.student_model,
        method=req.method,
        dataset_size=req.dataset_size,
        lora_r=req.lora_r,
        lora_alpha=req.lora_alpha,
        max_seq_length=req.max_seq_length,
    )
