"""Pydantic v2 domain models for synthetic data curation, judge evaluation, and distillation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

DomainType = Literal["supply_chain_exception", "financial_compliance", "sql_analytics"]
DifficultyType = Literal["easy", "medium", "hard"]


class SeedPrompt(BaseModel):
    """Curated enterprise task prompt with verifiable structural and factual ground truth."""

    prompt_id: str
    domain: DomainType
    difficulty: DifficultyType = "medium"
    instruction: str
    context: str
    required_schema_keys: List[str] = Field(default_factory=list)
    must_include_facts: List[str] = Field(default_factory=list)
    forbidden_claims: List[str] = Field(default_factory=list)
    reference_answer: str = ""


class TeacherTrajectory(BaseModel):
    """Single teacher or candidate generation trajectory with latency/token telemetry."""

    trajectory_id: str
    prompt_id: str
    domain: str
    model_id: str
    provider: str
    role: Literal["teacher", "weak_candidate", "baseline_student", "distilled_student"] = "teacher"
    temperature: float = 0.2
    response: str
    reasoning_trace: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class DeterministicCheckResult(BaseModel):
    """Zero-cost neuro-symbolic verifier executed before LLM-as-a-Judge scoring."""

    json_parseable: bool
    missing_keys: List[str] = Field(default_factory=list)
    matched_facts: List[str] = Field(default_factory=list)
    missing_facts: List[str] = Field(default_factory=list)
    forbidden_hits: List[str] = Field(default_factory=list)
    fact_coverage: float = Field(ge=0.0, le=1.0)
    passed_precheck: bool
    rejection_reasons: List[str] = Field(default_factory=list)


class JudgeCriterion(BaseModel):
    """Weighted rubric criterion following Prometheus-2 1-5 absolute scoring."""

    name: str
    weight: float = Field(gt=0.0, le=1.0)
    description: str


class JudgeRubric(BaseModel):
    """Complete scoring rubric for Prometheus-2 / DeepEval-style evaluation."""

    rubric_name: str = "prometheus_enterprise_v1"
    min_passing_score: float = Field(default=4.0, ge=1.0, le=5.0)
    criteria: List[JudgeCriterion] = Field(
        default_factory=lambda: [
            JudgeCriterion(
                name="faithfulness",
                weight=0.35,
                description="Strictly grounded in context facts with zero fabricated numbers or forbidden claims.",
            ),
            JudgeCriterion(
                name="schema_compliance",
                weight=0.25,
                description="Valid JSON containing every required schema key with appropriate types.",
            ),
            JudgeCriterion(
                name="reasoning_rigor",
                weight=0.20,
                description="Clear, domain-accurate chain-of-thought reasoning trace justifying the conclusion.",
            ),
            JudgeCriterion(
                name="completeness",
                weight=0.20,
                description="Actionable, complete answer covering all required facts and edge-case policies.",
            ),
        ]
    )


class JudgeEvaluation(BaseModel):
    """Structured LLM-as-a-Judge output with Prometheus-2 + DeepEval-compatible metrics."""

    trajectory_id: str
    prompt_id: str
    judge_model: str
    rubric_name: str
    scores_by_criterion: Dict[str, float]
    weighted_score: float = Field(ge=1.0, le=5.0)
    deepeval_metrics: Dict[str, float] = Field(default_factory=dict)
    hallucination_flag: bool = False
    format_valid: bool = True
    passed: bool
    rejection_reason: Optional[str] = None
    critique: str
    deterministic_check: DeterministicCheckResult
    judge_latency_ms: float = 0.0
    judge_cost_usd: float = 0.0


class SFTExample(BaseModel):
    """Chat-formatted supervised fine-tuning record ready for Hugging Face trl.SFTTrainer."""

    prompt_id: str
    domain: str
    teacher_model: str
    judge_score: float
    messages: List[Dict[str, str]]
    reasoning_trace: str = ""


class PreferencePair(BaseModel):
    """Pairwise chosen/rejected preference sample ready for Hugging Face trl.DPOTrainer."""

    prompt_id: str
    domain: str
    prompt: str
    chosen: str
    rejected: str
    chosen_score: float
    rejected_score: float
    margin: float
    position_consistent: bool = True
    judge_critique: str = ""


class DeduplicationStats(BaseModel):
    """Exact + near-duplicate filtering metrics."""

    input_count: int
    exact_duplicates_removed: int
    near_duplicates_removed: int
    retained_count: int
    near_dedup_threshold: float


class ContaminationReport(BaseModel):
    """N-gram overlap audit between curated synthetic training records and held-out eval prompts."""

    ngram_size: int
    checked_train_records: int
    eval_benchmark_size: int
    contaminated_prompt_ids: List[str] = Field(default_factory=list)
    contamination_rate_pct: float = 0.0
    clean: bool = True


class ModelEvalSummary(BaseModel):
    """Aggregate benchmark performance for teacher, baseline student, or distilled student."""

    label: str
    model_id: str
    total_tasks: int
    pass_rate_pct: float
    schema_validity_pct: float
    avg_fact_coverage_pct: float
    hallucination_rate_pct: float
    avg_judge_score: float
    p50_latency_ms: float
    p95_latency_ms: float
    est_cost_per_1m_tokens_usd: float


class ArbitrageReport(BaseModel):
    """Production unit economics, latency speedup, quality retention, and GPU payback ROI."""

    teacher_model: str
    student_model: str
    teacher_cost_per_1m_tokens: float
    student_cost_per_1m_tokens: float
    teacher_latency_ms: float
    student_latency_ms: float
    teacher_accuracy: float
    student_accuracy: float
    baseline_student_accuracy: Optional[float] = None
    cost_reduction_pct: float
    latency_speedup_x: float
    accuracy_retention_pct: float
    distillation_accuracy_lift_pts: Optional[float] = None
    daily_requests: int = 50_000
    avg_tokens_per_request: int = 1_200
    monthly_teacher_cost_usd: float = 0.0
    monthly_student_cost_usd: float = 0.0
    monthly_savings_usd: float = 0.0
    one_time_distillation_cost_usd: float = 0.0
    payback_days: float = 0.0
    pareto_optimal: bool = True


class QLoRATrainingRecipe(BaseModel):
    """Validated PEFT/TRL QLoRA recipe and hardware VRAM budget."""

    student_model_hf_id: str
    method: Literal["sft", "dpo"] = "sft"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    optim: str = "paged_adamw_8bit"
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 2048
    dpo_beta: float = 0.1
    estimated_vram_gb: float = 0.0
    recommended_gpu: str = "RTX 4090 / A10G (24 GB)"
    estimated_gpu_hours: float = 0.0
    estimated_training_cost_usd: float = 0.0
    peft_validated: bool = False


class PipelineRunRequest(BaseModel):
    """API/CLI request payload to execute a full distillation pipeline run."""

    provider: str = "mock"
    teacher_model: str = "frontier-teacher-70b"
    judge_model: str = "prometheus-2-8x7b"
    student_model: str = "qwen2.5-7b-instruct"
    domains: Optional[List[DomainType]] = None
    min_judge_score: float = Field(default=4.0, ge=1.0, le=5.0)
    min_dpo_margin: float = Field(default=0.5, ge=0.1, le=4.0)
    daily_requests: int = Field(default=50_000, ge=100)
    limit_seeds: Optional[int] = Field(default=None, ge=1, le=200)


class PipelineRunResult(BaseModel):
    """Full provenance-tracked artifact returned by DistillationWorkbench."""

    run_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provider: str
    teacher_model: str
    judge_model: str
    student_model: str
    min_judge_score: float
    seed_count: int
    teacher_trajectories_count: int
    passed_count: int
    rejected_count: int
    rejection_taxonomy: Dict[str, int] = Field(default_factory=dict)
    score_histogram: Dict[str, int] = Field(default_factory=dict)
    sft_dataset_size: int
    dpo_pairs_count: int
    dedup_stats: DeduplicationStats
    contamination_report: ContaminationReport
    eval_comparison: Dict[str, ModelEvalSummary] = Field(default_factory=dict)
    arbitrage_report: ArbitrageReport
    qlora_recipe: QLoRATrainingRecipe
    provenance_sha256: str
    trajectories: List[TeacherTrajectory] = Field(default_factory=list)
    evaluations: List[JudgeEvaluation] = Field(default_factory=list)
    sft_examples: List[SFTExample] = Field(default_factory=list)
    dpo_pairs: List[PreferencePair] = Field(default_factory=list)
    step_timings_ms: Dict[str, float] = Field(default_factory=dict)
    extra_metadata: Dict[str, Any] = Field(default_factory=dict)
