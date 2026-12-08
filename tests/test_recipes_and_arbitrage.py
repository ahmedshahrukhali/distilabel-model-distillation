"""Tests for QLoRA PEFT/TRL recipe validation, script generation, and arbitrage ROI math."""

import ast

from src.arbitrage import compute_arbitrage_report
from src.distilabel_dag import export_distilabel_pipeline_script
from src.trainer_recipes import build_qlora_recipe, render_trl_training_script


def test_qlora_sft_and_dpo_recipes_and_valid_python_syntax():
    sft_recipe = build_qlora_recipe(student_model="qwen2.5-7b-instruct", method="sft", dataset_size=2000)
    assert sft_recipe.student_model_hf_id == "Qwen/Qwen2.5-7B-Instruct"
    assert 5.0 <= sft_recipe.estimated_vram_gb <= 16.0
    assert isinstance(sft_recipe.peft_validated, bool)

    sft_script = render_trl_training_script(sft_recipe)
    ast.parse(sft_script)
    assert "SFTTrainer" in sft_script
    assert "BitsAndBytesConfig" in sft_script

    dpo_recipe = build_qlora_recipe(student_model="llama-3.1-8b-instruct", method="dpo", dataset_size=1500)
    assert dpo_recipe.estimated_vram_gb > sft_recipe.estimated_vram_gb
    dpo_script = render_trl_training_script(dpo_recipe)
    ast.parse(dpo_script)
    assert "DPOTrainer" in dpo_script

    distilabel_script = export_distilabel_pipeline_script()
    ast.parse(distilabel_script)
    assert "UltraFeedback" in distilabel_script


def test_arbitrage_roi_and_payback_calculation():
    rep = compute_arbitrage_report(
        teacher_model="gpt-4o",
        student_model="qwen2.5-7b-instruct",
        teacher_cost_per_1m_tokens=5.125,
        student_cost_per_1m_tokens=0.29,
        teacher_latency_ms=2850.0,
        student_latency_ms=620.0,
        teacher_accuracy=0.94,
        student_accuracy=0.925,
        baseline_student_accuracy=0.75,
        daily_requests=50_000,
        avg_tokens_per_request=1_200,
        one_time_distillation_cost_usd=60.0,
    )
    assert rep.cost_reduction_pct > 94.0
    assert rep.latency_speedup_x > 4.5
    assert rep.accuracy_retention_pct > 98.0
    assert rep.distillation_accuracy_lift_pts == 17.5
    assert rep.monthly_savings_usd > 8000.0
    assert rep.payback_days < 1.0
    assert rep.pareto_optimal is True
