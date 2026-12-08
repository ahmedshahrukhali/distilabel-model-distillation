"""End-to-end FastAPI tests covering dashboard, pipeline runs, ledger retrieval, and artifact exports."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.main import app


def test_api_end_to_end(monkeypatch, tmp_path: Path):
    db_file = tmp_path / "test_runs.db"
    monkeypatch.setenv("DISTILL_DB_PATH", str(db_file))

    client = TestClient(app)

    # 1. Dashboard & Health
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Distilabel Model Distillation Workbench" in r_home.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["seed_prompts_loaded"] == 24

    # 2. Seeds listing
    r_seeds = client.get("/api/v1/seeds")
    assert r_seeds.status_code == 200
    assert len(r_seeds.json()) == 24

    # 3. Create distillation run
    r_run = client.post(
        "/api/v1/runs",
        json={
            "provider": "mock",
            "teacher_model": "frontier-teacher-70b",
            "student_model": "qwen2.5-7b-instruct",
            "min_judge_score": 4.0,
            "limit_seeds": 12,
        },
    )
    assert r_run.status_code == 200
    run_data = r_run.json()
    run_id = run_data["run_id"]
    assert run_data["seed_count"] == 12
    assert run_data["contamination_report"]["clean"] is True

    # 4. List & Get persisted run
    r_list = client.get("/api/v1/runs")
    assert r_list.status_code == 200
    assert any(item["run_id"] == run_id for item in r_list.json())

    r_get = client.get(f"/api/v1/runs/{run_id}")
    assert r_get.status_code == 200
    assert r_get.json()["provenance_sha256"] == run_data["provenance_sha256"]

    # 5. Export artifacts
    for fmt in ("sft_jsonl", "dpo_jsonl", "qlora_script", "distilabel_script"):
        r_exp = client.get(f"/api/v1/runs/{run_id}/export/{fmt}")
        assert r_exp.status_code == 200
        assert len(r_exp.text.strip()) > 20
        if fmt == "sft_jsonl":
            first_line = json.loads(r_exp.text.splitlines()[0])
            assert "messages" in first_line

    # 6. Arbitrage simulator & QLoRA recipe endpoints
    r_arb = client.post(
        "/api/v1/arbitrage/simulate",
        json={"teacher_model": "gpt-4o", "student_model": "qwen2.5-7b-instruct", "daily_requests": 25000},
    )
    assert r_arb.status_code == 200
    assert r_arb.json()["cost_reduction_pct"] > 90.0

    r_rec = client.post(
        "/api/v1/recipes/qlora",
        json={"student_model": "qwen2.5-7b-instruct", "method": "dpo", "dataset_size": 1000},
    )
    assert r_rec.status_code == 200
    assert r_rec.json()["method"] == "dpo"

    # 7. Error handling
    assert client.get("/api/v1/runs/nonexistent_id").status_code == 404
    assert client.post("/api/v1/runs", json={"provider": "unknown_backend"}).status_code == 400
