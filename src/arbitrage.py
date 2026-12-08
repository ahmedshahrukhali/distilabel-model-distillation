"""Production teacher-to-student cost/latency arbitrage & distillation payback ROI calculator."""

from __future__ import annotations

from typing import Dict, Optional

from src.models import ArbitrageReport

# Reference serving profiles for interactive ROI simulations
SERVING_CATALOG: Dict[str, Dict[str, float]] = {
    "frontier-teacher-70b": {"cost_per_1m": 8.50, "latency_ms": 3200.0, "accuracy": 0.94},
    "gpt-4o": {"cost_per_1m": 5.125, "latency_ms": 2850.0, "accuracy": 0.94},
    "claude-3-5-sonnet": {"cost_per_1m": 7.20, "latency_ms": 3100.0, "accuracy": 0.95},
    "gemini-2.5-pro": {"cost_per_1m": 4.31, "latency_ms": 2600.0, "accuracy": 0.93},
    "qwen2.5-7b-instruct": {"cost_per_1m": 0.29, "latency_ms": 620.0, "accuracy": 0.925},
    "llama-3.1-8b-instruct": {"cost_per_1m": 0.31, "latency_ms": 650.0, "accuracy": 0.918},
    "mistral-7b-instruct-v0.3": {"cost_per_1m": 0.26, "latency_ms": 590.0, "accuracy": 0.91},
}


def compute_arbitrage_report(
    teacher_model: str,
    student_model: str,
    teacher_cost_per_1m_tokens: float,
    student_cost_per_1m_tokens: float,
    teacher_latency_ms: float,
    student_latency_ms: float,
    teacher_accuracy: float,
    student_accuracy: float,
    baseline_student_accuracy: Optional[float] = None,
    daily_requests: int = 50_000,
    avg_tokens_per_request: int = 1_200,
    one_time_distillation_cost_usd: float = 42.50,
) -> ArbitrageReport:
    """Compute cost reduction %, latency speedup, quality retention, monthly savings, and GPU payback days."""
    cost_reduction_pct = (
        (teacher_cost_per_1m_tokens - student_cost_per_1m_tokens)
        / max(teacher_cost_per_1m_tokens, 1e-6)
    ) * 100.0
    latency_speedup_x = teacher_latency_ms / max(student_latency_ms, 1e-6)
    accuracy_retention_pct = (student_accuracy / max(teacher_accuracy, 1e-6)) * 100.0

    lift_pts: Optional[float] = None
    if baseline_student_accuracy is not None:
        lift_pts = round((student_accuracy - baseline_student_accuracy) * 100.0, 2)

    monthly_tokens_m = (daily_requests * 30.0 * avg_tokens_per_request) / 1_000_000.0
    monthly_teacher_cost = monthly_tokens_m * teacher_cost_per_1m_tokens
    monthly_student_cost = monthly_tokens_m * student_cost_per_1m_tokens
    monthly_savings = max(0.0, monthly_teacher_cost - monthly_student_cost)
    daily_savings = monthly_savings / 30.0
    payback_days = (
        round(one_time_distillation_cost_usd / daily_savings, 2)
        if daily_savings > 0
        else 999.0
    )

    pareto_optimal = (
        cost_reduction_pct >= 50.0
        and latency_speedup_x >= 2.0
        and accuracy_retention_pct >= 95.0
    )

    return ArbitrageReport(
        teacher_model=teacher_model,
        student_model=student_model,
        teacher_cost_per_1m_tokens=round(teacher_cost_per_1m_tokens, 4),
        student_cost_per_1m_tokens=round(student_cost_per_1m_tokens, 4),
        teacher_latency_ms=round(teacher_latency_ms, 2),
        student_latency_ms=round(student_latency_ms, 2),
        teacher_accuracy=round(teacher_accuracy, 4),
        student_accuracy=round(student_accuracy, 4),
        baseline_student_accuracy=(
            round(baseline_student_accuracy, 4) if baseline_student_accuracy is not None else None
        ),
        cost_reduction_pct=round(cost_reduction_pct, 2),
        latency_speedup_x=round(latency_speedup_x, 2),
        accuracy_retention_pct=round(accuracy_retention_pct, 2),
        distillation_accuracy_lift_pts=lift_pts,
        daily_requests=daily_requests,
        avg_tokens_per_request=avg_tokens_per_request,
        monthly_teacher_cost_usd=round(monthly_teacher_cost, 2),
        monthly_student_cost_usd=round(monthly_student_cost, 2),
        monthly_savings_usd=round(monthly_savings, 2),
        one_time_distillation_cost_usd=round(one_time_distillation_cost_usd, 2),
        payback_days=payback_days,
        pareto_optimal=pareto_optimal,
    )
