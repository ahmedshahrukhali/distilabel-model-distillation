"""Frontier-to-Student Model Distillation & Synthetic Preference Pipeline (Hugging Face distilabel).

Orchestrates:
1. Seed prompt ingestion & domain filtering
2. Teacher + weak-candidate trajectory synthesis (via composable `LocalDistilabelDAG`)
3. Hybrid neuro-symbolic + Prometheus-2 LLM-as-a-Judge filtering & DPO preference curation
4. Exact/near deduplication + held-out eval contamination audit
5. Teacher vs. Baseline Student vs. Distilled Student evaluation + production cost/latency ROI
6. Validated PEFT/TRL QLoRA recipe generation & SHA-256 provenance receipt

Also preserves the original `DistillationExample` and `DistilabelPipeline` facade for
backwards compatibility.
"""

from __future__ import annotations

import hashlib
import json
import sys
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.arbitrage import compute_arbitrage_report
from src.config import DATA_DIR
from src.curator import DatasetCurator
from src.distilabel_dag import DAGStep, LocalDistilabelDAG
from src.judge import PrometheusJudgeEngine
from src.llm_backends import (
    BaseLLMBackend,
    MockDistillationBackend,
    blended_cost_per_1m_tokens,
    build_backend,
)
from src.models import (
    JudgeEvaluation,
    JudgeRubric,
    ModelEvalSummary,
    PipelineRunRequest,
    PipelineRunResult,
    PreferencePair,
    SeedPrompt,
    SFTExample,
    TeacherTrajectory,
)
from src.trainer_recipes import build_qlora_recipe


# ---------------------------------------------------------------------------
# Backwards-compatible lightweight facade
# ---------------------------------------------------------------------------
@dataclass
class DistillationExample:
    """Lightweight synthetic example record."""

    instruction: str
    teacher_response: str
    judge_score: float  # 1.0 to 5.0 scale
    reasoning_trace: str


class DistilabelPipeline:
    """Curates high-quality synthetic SFT/DPO datasets using LLM-as-a-Judge filtering."""

    def __init__(self, min_judge_score: float = 4.2):
        self.min_judge_score = min_judge_score

    def filter_synthetic_corpus(
        self, samples: List[DistillationExample]
    ) -> List[DistillationExample]:
        """Retains only teacher generations exceeding the LLM-as-a-Judge quality threshold."""
        return [s for s in samples if s.judge_score >= self.min_judge_score]

    @staticmethod
    def compute_arbitrage_metrics(
        teacher_cost_per_1m_tokens: float,
        student_cost_per_1m_tokens: float,
        teacher_latency_ms: float,
        student_latency_ms: float,
        teacher_accuracy: float,
        student_accuracy: float,
    ) -> Dict[str, float]:
        """Calculates production cost reduction, latency speedup, and accuracy retention."""
        report = compute_arbitrage_report(
            teacher_model="teacher",
            student_model="student",
            teacher_cost_per_1m_tokens=teacher_cost_per_1m_tokens,
            student_cost_per_1m_tokens=student_cost_per_1m_tokens,
            teacher_latency_ms=teacher_latency_ms,
            student_latency_ms=student_latency_ms,
            teacher_accuracy=teacher_accuracy,
            student_accuracy=student_accuracy,
        )
        return {
            "cost_reduction_pct": report.cost_reduction_pct,
            "latency_speedup_x": report.latency_speedup_x,
            "accuracy_retention_pct": report.accuracy_retention_pct,
        }


# ---------------------------------------------------------------------------
# Composable distilabel-style DAG Steps
# ---------------------------------------------------------------------------
class TeacherSynthesisStep(DAGStep):
    """Generates frontier teacher trajectories plus noisy candidate trajectories for DPO."""

    name = "teacher_synthesis"

    def __init__(
        self,
        backend: BaseLLMBackend,
        teacher_model: str,
        weak_model: Optional[str] = None,
        max_workers: int = 1,
    ) -> None:
        self.backend = backend
        self.teacher_model = teacher_model
        self.weak_model = weak_model or teacher_model
        self.max_workers = max(1, max_workers)

    def _run_one(self, row: Dict[str, Any]) -> Dict[str, Any]:
        prompt: SeedPrompt = row["seed"]
        teacher_traj = self.backend.generate(
            prompt, model_id=self.teacher_model, role="teacher", temperature=0.2
        )
        weak_traj = self.backend.generate(
            prompt, model_id=self.weak_model, role="weak_candidate", temperature=0.85
        )
        if self.max_workers > 1:
            print(f"[distill] synthesized {prompt.prompt_id} ({teacher_traj.latency_ms:.0f}ms)", file=sys.stderr, flush=True)
        return {
            **row,
            "teacher_trajectory": teacher_traj,
            "weak_trajectory": weak_traj,
        }

    def process(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if self.max_workers == 1:
            return [self._run_one(r) for r in rows]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self._run_one, rows))


class PrometheusJudgeStep(DAGStep):
    """Scores teacher & weak candidate trajectories with deterministic + Prometheus-2 rubrics."""

    name = "prometheus_judge_scoring"

    def __init__(
        self,
        judge: PrometheusJudgeEngine,
        min_judge_score: float,
        min_dpo_margin: float,
        max_workers: int = 1,
    ) -> None:
        self.judge = judge
        self.min_judge_score = min_judge_score
        self.min_dpo_margin = min_dpo_margin
        self.max_workers = max(1, max_workers)

    def _score_one(self, row: Dict[str, Any]) -> Dict[str, Any]:
        prompt: SeedPrompt = row["seed"]
        t_traj: TeacherTrajectory = row["teacher_trajectory"]
        w_traj: TeacherTrajectory = row["weak_trajectory"]

        t_eval = self.judge.evaluate(prompt, t_traj, min_score_override=self.min_judge_score)
        w_eval = self.judge.evaluate(prompt, w_traj, min_score_override=self.min_judge_score)
        pair = self.judge.build_preference_pair(
            prompt, t_traj, t_eval, w_traj, w_eval, min_margin=self.min_dpo_margin
        )
        return {
            **row,
            "teacher_eval": t_eval,
            "weak_eval": w_eval,
            "preference_pair": pair,
        }

    def process(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if self.max_workers == 1:
            return [self._score_one(r) for r in rows]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self._score_one, rows))


# ---------------------------------------------------------------------------
# Data Loading & High-Level Workbench Orchestrator
# ---------------------------------------------------------------------------
def load_seed_prompts(path: Optional[Path] = None) -> List[SeedPrompt]:
    """Load curated enterprise seed prompts from JSON."""
    target = path or (DATA_DIR / "seed_prompts.json")
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [SeedPrompt.model_validate(item) for item in raw]


def load_eval_benchmark(path: Optional[Path] = None) -> List[SeedPrompt]:
    """Load held-out evaluation benchmark prompts from JSON."""
    target = path or (DATA_DIR / "eval_benchmark.json")
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [SeedPrompt.model_validate(item) for item in raw]


class DistillationWorkbench:
    """End-to-end synthetic data curation, distillation benchmark, and ROI workbench."""

    def __init__(
        self,
        backend: Optional[BaseLLMBackend] = None,
        rubric: Optional[JudgeRubric] = None,
        seed_path: Optional[Path] = None,
        eval_path: Optional[Path] = None,
    ) -> None:
        self.backend = backend
        self.rubric = rubric or JudgeRubric()
        self.seed_path = seed_path
        self.eval_path = eval_path

    def _evaluate_model_on_benchmark(
        self,
        backend: BaseLLMBackend,
        judge: PrometheusJudgeEngine,
        eval_prompts: List[SeedPrompt],
        label: str,
        model_id: str,
        role: str,
        min_judge_score: float,
        exemplars_by_domain: Optional[Dict[str, List[SFTExample]]] = None,
        max_workers: int = 1,
    ) -> ModelEvalSummary:
        def _eval_one(ep: SeedPrompt) -> tuple[TeacherTrajectory, JudgeEvaluation]:
            domain_exemplars = (
                exemplars_by_domain.get(ep.domain, []) if exemplars_by_domain else None
            )
            traj = backend.generate(
                ep,
                model_id=model_id,
                role=role,
                temperature=0.1,
                exemplars=domain_exemplars,
            )
            ev = judge.evaluate(ep, traj, min_score_override=min_judge_score)
            if max_workers > 1:
                print(
                    f"[distill] eval[{role}] {ep.prompt_id}: score={ev.weighted_score:.2f} pass={ev.passed} ({traj.latency_ms:.0f}ms)",
                    file=sys.stderr,
                    flush=True,
                )
            return traj, ev

        if max_workers == 1:
            pairs = [_eval_one(ep) for ep in eval_prompts]
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                pairs = list(pool.map(_eval_one, eval_prompts))

        trajs = [p[0] for p in pairs]
        evals = [p[1] for p in pairs]

        n = max(1, len(evals))
        latencies = [t.latency_ms for t in trajs]
        pass_rate = (sum(1 for e in evals if e.passed) / n) * 100.0
        schema_rate = (sum(1 for e in evals if e.format_valid) / n) * 100.0
        fact_cov = (sum(e.deterministic_check.fact_coverage for e in evals) / n) * 100.0
        halluc_rate = (sum(1 for e in evals if e.hallucination_flag) / n) * 100.0
        avg_score = sum(e.weighted_score for e in evals) / n

        return ModelEvalSummary(
            label=label,
            model_id=model_id,
            total_tasks=len(evals),
            pass_rate_pct=round(pass_rate, 2),
            schema_validity_pct=round(schema_rate, 2),
            avg_fact_coverage_pct=round(fact_cov, 2),
            hallucination_rate_pct=round(halluc_rate, 2),
            avg_judge_score=round(avg_score, 2),
            p50_latency_ms=round(float(np.percentile(latencies, 50)), 2),
            p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
            est_cost_per_1m_tokens_usd=blended_cost_per_1m_tokens(model_id),
        )

    def run_pipeline(
        self,
        request: Optional[PipelineRunRequest] = None,
        export_dir: Optional[Path] = None,
    ) -> PipelineRunResult:
        req = request or PipelineRunRequest()
        backend = self.backend or build_backend(req.provider)
        seeds = load_seed_prompts(self.seed_path)
        eval_prompts = load_eval_benchmark(self.eval_path)

        if req.domains:
            allowed = set(req.domains)
            seeds = [s for s in seeds if s.domain in allowed]
            eval_prompts = [e for e in eval_prompts if e.domain in allowed] or eval_prompts
        if req.limit_seeds is not None and req.limit_seeds < len(seeds):
            # Round-robin stratified selection across domains so every domain is represented
            by_domain: Dict[str, List[SeedPrompt]] = {}
            for s in seeds:
                by_domain.setdefault(s.domain, []).append(s)
            stratified: List[SeedPrompt] = []
            domain_keys = list(by_domain.keys())
            idx = 0
            while len(stratified) < req.limit_seeds:
                bucket = by_domain[domain_keys[idx % len(domain_keys)]]
                if bucket:
                    stratified.append(bucket.pop(0))
                idx += 1
            seeds = stratified

        judge = PrometheusJudgeEngine(
            backend=backend,
            judge_model=req.judge_model,
            rubric=self.rubric,
        )

        # Execute distilabel-style DAG
        is_mock = isinstance(backend, MockDistillationBackend)
        live_workers = 1 if is_mock else 2
        if not is_mock:
            print(
                f"[distill] Running live DAG ({req.provider}, workers={live_workers}) on {len(seeds)} seeds...",
                file=sys.stderr,
                flush=True,
            )
        dag = LocalDistilabelDAG(
            name="enterprise-teacher-student-distillation",
            steps=[
                TeacherSynthesisStep(
                    backend=backend,
                    teacher_model=req.teacher_model,
                    weak_model=req.teacher_model if is_mock else req.student_model,
                    max_workers=live_workers,
                ),
                PrometheusJudgeStep(
                    judge=judge,
                    min_judge_score=req.min_judge_score,
                    min_dpo_margin=req.min_dpo_margin,
                    max_workers=live_workers,
                ),
            ],
        )
        dag_rows, step_timings, lineage = dag.run([{"seed": s} for s in seeds])
        if not is_mock:
            print(
                f"[distill] Seed DAG done ({step_timings}). Evaluating 3 tiers on {len(eval_prompts)} held-out tasks...",
                file=sys.stderr,
                flush=True,
            )

        trajectories: List[TeacherTrajectory] = []
        evaluations: List[JudgeEvaluation] = []
        raw_sft: List[SFTExample] = []
        dpo_pairs: List[PreferencePair] = []
        rejection_counter: Counter[str] = Counter()
        score_buckets: Counter[str] = Counter(
            {"1.0-1.9": 0, "2.0-2.9": 0, "3.0-3.9": 0, "4.0-4.4": 0, "4.5-5.0": 0}
        )

        synth_cost_usd = 0.0
        for row in dag_rows:
            seed: SeedPrompt = row["seed"]
            t_traj: TeacherTrajectory = row["teacher_trajectory"]
            t_eval: JudgeEvaluation = row["teacher_eval"]
            pair: Optional[PreferencePair] = row["preference_pair"]

            trajectories.append(t_traj)
            evaluations.append(t_eval)
            synth_cost_usd += t_traj.estimated_cost_usd + t_eval.judge_cost_usd

            sc = t_eval.weighted_score
            if sc < 2.0:
                score_buckets["1.0-1.9"] += 1
            elif sc < 3.0:
                score_buckets["2.0-2.9"] += 1
            elif sc < 4.0:
                score_buckets["3.0-3.9"] += 1
            elif sc < 4.5:
                score_buckets["4.0-4.4"] += 1
            else:
                score_buckets["4.5-5.0"] += 1

            if t_eval.passed:
                raw_sft.append(
                    DatasetCurator.build_sft_example(
                        prompt=seed,
                        response=t_traj.response,
                        reasoning_trace=t_traj.reasoning_trace,
                        teacher_model=req.teacher_model,
                        judge_score=t_eval.weighted_score,
                    )
                )
            else:
                rejection_counter[t_eval.rejection_reason or "unknown"] += 1

            if pair is not None:
                dpo_pairs.append(pair)

        curator = DatasetCurator()
        curated_sft, dedup_stats = curator.deduplicate_sft(raw_sft)
        contamination_report = curator.audit_contamination(curated_sft, eval_prompts)

        # Group top curated SFT examples per domain for live in-context distillation transfer
        exemplars_by_domain: Dict[str, List[SFTExample]] = {}
        for ex in sorted(curated_sft, key=lambda x: x.judge_score, reverse=True):
            bucket = exemplars_by_domain.setdefault(ex.domain, [])
            if len(bucket) < 2:
                bucket.append(ex)

        # Held-out benchmark comparison: Teacher vs Baseline Student vs Distilled Student
        teacher_eval_summary = self._evaluate_model_on_benchmark(
            backend,
            judge,
            eval_prompts,
            label="Frontier Teacher",
            model_id=req.teacher_model,
            role="teacher",
            min_judge_score=req.min_judge_score,
            max_workers=live_workers,
        )
        baseline_eval_summary = self._evaluate_model_on_benchmark(
            backend,
            judge,
            eval_prompts,
            label="Zero-Shot Student (Baseline)",
            model_id=req.student_model,
            role="baseline_student",
            min_judge_score=req.min_judge_score,
            max_workers=live_workers,
        )
        distilled_label = (
            "Distilled Student (QLoRA SFT+DPO)"
            if is_mock
            else "Distilled Student (Curated Teacher Exemplars)"
        )
        distilled_eval_summary = self._evaluate_model_on_benchmark(
            backend,
            judge,
            eval_prompts,
            label=distilled_label,
            model_id=req.student_model,
            role="distilled_student",
            min_judge_score=req.min_judge_score,
            exemplars_by_domain=None if is_mock else exemplars_by_domain,
            max_workers=live_workers,
        )

        qlora_recipe = build_qlora_recipe(
            student_model=req.student_model,
            method="sft",
            dataset_size=max(len(curated_sft) * 25, 500),
        )
        # Scale synthetic data cost to realistic 2,000-example distillation campaign + GPU training cost
        campaign_scale = 2000.0 / max(1, len(seeds))
        one_time_cost = round(
            (synth_cost_usd * campaign_scale) + qlora_recipe.estimated_training_cost_usd + 12.0,
            2,
        )

        arbitrage = compute_arbitrage_report(
            teacher_model=req.teacher_model,
            student_model=req.student_model,
            teacher_cost_per_1m_tokens=teacher_eval_summary.est_cost_per_1m_tokens_usd,
            student_cost_per_1m_tokens=distilled_eval_summary.est_cost_per_1m_tokens_usd,
            teacher_latency_ms=teacher_eval_summary.p50_latency_ms,
            student_latency_ms=distilled_eval_summary.p50_latency_ms,
            teacher_accuracy=teacher_eval_summary.pass_rate_pct / 100.0,
            student_accuracy=distilled_eval_summary.pass_rate_pct / 100.0,
            baseline_student_accuracy=baseline_eval_summary.pass_rate_pct / 100.0,
            daily_requests=req.daily_requests,
            one_time_distillation_cost_usd=one_time_cost,
        )

        run_id = f"distill_{uuid.uuid4().hex[:10]}"
        provenance_payload = json.dumps(
            {
                "run_id": run_id,
                "teacher_model": req.teacher_model,
                "judge_model": req.judge_model,
                "student_model": req.student_model,
                "sft_ids": [e.prompt_id for e in curated_sft],
                "dpo_ids": [p.prompt_id for p in dpo_pairs],
                "contamination_clean": contamination_report.clean,
            },
            sort_keys=True,
        )
        provenance_sha = hashlib.sha256(provenance_payload.encode("utf-8")).hexdigest()

        exported_paths: Dict[str, str] = {}
        if export_dir is not None:
            exported_paths = DatasetCurator.export_jsonl_and_hf_dataset(
                output_dir=export_dir,
                sft_examples=curated_sft,
                dpo_pairs=dpo_pairs,
                run_metadata={
                    "run_id": run_id,
                    "teacher_model": req.teacher_model,
                    "judge_model": req.judge_model,
                    "contamination_clean": contamination_report.clean,
                    "provenance_sha256": provenance_sha,
                },
            )

        passed_count = sum(1 for e in evaluations if e.passed)
        return PipelineRunResult(
            run_id=run_id,
            provider=req.provider,
            teacher_model=req.teacher_model,
            judge_model=req.judge_model,
            student_model=req.student_model,
            min_judge_score=req.min_judge_score,
            seed_count=len(seeds),
            teacher_trajectories_count=len(trajectories),
            passed_count=passed_count,
            rejected_count=len(evaluations) - passed_count,
            rejection_taxonomy=dict(rejection_counter),
            score_histogram=dict(score_buckets),
            sft_dataset_size=len(curated_sft),
            dpo_pairs_count=len(dpo_pairs),
            dedup_stats=dedup_stats,
            contamination_report=contamination_report,
            eval_comparison={
                "frontier_teacher": teacher_eval_summary,
                "baseline_student": baseline_eval_summary,
                "distilled_student": distilled_eval_summary,
            },
            arbitrage_report=arbitrage,
            qlora_recipe=qlora_recipe,
            provenance_sha256=provenance_sha,
            trajectories=trajectories,
            evaluations=evaluations,
            sft_examples=curated_sft,
            dpo_pairs=dpo_pairs,
            step_timings_ms=step_timings,
            extra_metadata={"dag_lineage": lineage, "exported_paths": exported_paths},
        )
