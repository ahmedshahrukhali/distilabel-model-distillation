"""Runtime configuration for the distillation pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    """Typed environment settings with offline-safe defaults."""

    model_config = SettingsConfigDict(
        env_prefix="DISTILL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider: str = "mock"
    teacher_model: str = "frontier-teacher-70b"
    judge_model: str = "prometheus-2-8x7b"
    student_model: str = "qwen2.5-7b-instruct"

    min_judge_score: float = 4.0
    min_dpo_margin: float = 0.6
    near_dedup_threshold: float = 0.82
    contamination_ngram: int = 8

    db_path: str = str(PROJECT_ROOT / "distillation_runs.db")

    # Optional external API keys (read directly from standard env names too)
    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    ollama_base_url: str = "http://localhost:11434/v1"
    vllm_base_url: str = "http://localhost:8001/v1"


def get_settings() -> Settings:
    """Load settings from environment and optional .env file."""
    return Settings()
