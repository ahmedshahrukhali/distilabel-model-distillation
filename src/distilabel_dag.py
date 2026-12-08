"""Hugging Face `distilabel` DAG execution engine and native Pipeline adapter.

Design:
- Mirrors Hugging Face `distilabel`'s composable `Step` -> `Task` -> `Distiset` architecture
  with step-level batching, lineage tracking, and timing telemetry.
- When `distilabel` is installed (`pip install -e ".[distilabel]"`), `build_native_distilabel_pipeline`
  constructs an executable `distilabel.pipeline.Pipeline` using `LoadDataFromDicts`,
  `TextGeneration`, and `UltraFeedback` / `PrometheusEval`.
- Always provides `export_distilabel_pipeline_script()` so any run produces a standalone,
  reproducible Hugging Face `distilabel` Python script.
"""

from __future__ import annotations

import importlib.util
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple


def is_distilabel_installed() -> bool:
    """Return True if the `distilabel` package is available in the active Python env."""
    return importlib.util.find_spec("distilabel") is not None


class DAGStep(ABC):
    """Composable pipeline step mirroring `distilabel.steps.Step` semantics."""

    name: str = "step"

    @abstractmethod
    def process(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Transform a batch of row dicts and return enriched/filtered rows."""


class LocalDistilabelDAG:
    """Lightweight, deterministic DAG runner executing ordered `DAGStep` stages."""

    def __init__(self, name: str, steps: List[DAGStep]) -> None:
        self.name = name
        self.steps = steps

    def run(
        self, initial_rows: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float], List[Dict[str, Any]]]:
        """Execute all stages sequentially, collecting per-step timings and row-count lineage."""
        rows = list(initial_rows)
        timings_ms: Dict[str, float] = {}
        lineage: List[Dict[str, Any]] = []

        for step in self.steps:
            in_count = len(rows)
            t0 = time.perf_counter()
            rows = step.process(rows)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            timings_ms[step.name] = elapsed
            lineage.append(
                {
                    "step": step.name,
                    "input_rows": in_count,
                    "output_rows": len(rows),
                    "elapsed_ms": elapsed,
                }
            )
        return rows, timings_ms, lineage


def build_native_distilabel_pipeline(
    seed_rows: List[Dict[str, Any]],
    teacher_model: str = "gpt-4o",
    judge_model: str = "prometheus-eval/prometheus-7b-v2.0",
    pipeline_name: str = "enterprise-teacher-student-distillation",
) -> Any:
    """Construct a real `distilabel.pipeline.Pipeline` if `distilabel` is installed.

    Raises ImportError with installation hint when optional `distilabel` extra is not installed.
    """
    if not is_distilabel_installed():
        raise ImportError(
            "Optional package `distilabel` is not installed. "
            'Install it with `pip install -e ".[distilabel]"` or use `LocalDistilabelDAG`.'
        )

    from distilabel.llms import OpenAILLM  # type: ignore[import-not-found]
    from distilabel.pipeline import Pipeline  # type: ignore[import-not-found]
    from distilabel.steps import LoadDataFromDicts  # type: ignore[import-not-found]
    from distilabel.steps.tasks import (  # type: ignore[import-not-found]
        TextGeneration,
        UltraFeedback,
    )

    with Pipeline(name=pipeline_name) as pipe:
        loader = LoadDataFromDicts(name="load_seed_prompts", data=seed_rows)
        teacher_gen = TextGeneration(
            name="teacher_trajectory_generation",
            llm=OpenAILLM(model=teacher_model),
            input_mappings={"instruction": "instruction"},
        )
        judge_step = UltraFeedback(
            name="prometheus_rubric_judge",
            llm=OpenAILLM(model=judge_model),
            aspect="overall-rating",
        )
        loader >> teacher_gen >> judge_step
    return pipe


def export_distilabel_pipeline_script(
    teacher_model: str = "gpt-4o",
    judge_model: str = "prometheus-eval/prometheus-7b-v2.0",
    seed_path: str = "data/seed_prompts.json",
    output_dir: str = "runs/distiset_export",
    min_judge_score: float = 4.0,
) -> str:
    """Generate a standalone, runnable Hugging Face `distilabel` Python pipeline script."""
    return f'''"""Auto-generated Hugging Face `distilabel` Synthetic Distillation Pipeline.

Run with:
    pip install "distilabel[openai,hf-inference-endpoints]>=1.4.0" datasets
    export OPENAI_API_KEY=...
    python run_distilabel_pipeline.py
"""

import json
from pathlib import Path

from distilabel.llms import OpenAILLM
from distilabel.pipeline import Pipeline
from distilabel.steps import LoadDataFromDicts
from distilabel.steps.tasks import TextGeneration, UltraFeedback


def main() -> None:
    seeds = json.loads(Path("{seed_path}").read_text(encoding="utf-8"))
    rows = [
        {{
            "prompt_id": s["prompt_id"],
            "domain": s["domain"],
            "instruction": f"{{s['instruction']}}\\n\\nContext:\\n{{s['context']}}",
        }}
        for s in seeds
    ]

    with Pipeline(name="enterprise-teacher-student-distillation") as pipeline:
        load_data = LoadDataFromDicts(name="load_seed_prompts", data=rows)

        teacher = TextGeneration(
            name="frontier_teacher_generation",
            llm=OpenAILLM(model="{teacher_model}"),
            num_generations=2,
            group_generations=True,
        )

        judge = UltraFeedback(
            name="rubric_judge_scoring",
            llm=OpenAILLM(model="{judge_model}"),
            aspect="overall-rating",
        )

        load_data >> teacher >> judge

    distiset = pipeline.run(use_cache=True)
    out = Path("{output_dir}")
    out.mkdir(parents=True, exist_ok=True)
    distiset.save_to_disk(str(out))

    # Filter high-scoring teacher generations (>= {min_judge_score}) for SFT/DPO export
    ds = distiset["default"]["train"]
    kept = [row for row in ds if max(row.get("ratings") or [0]) >= {min_judge_score}]
    print(f"Distiset saved to {{out}} | Total={{len(ds)}} | Kept(>={min_judge_score})={{len(kept)}}")


if __name__ == "__main__":
    main()
'''
