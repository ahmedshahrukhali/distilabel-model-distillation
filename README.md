# Distilabel Model Distillation Workbench

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20UI-009688.svg)](https://fastapi.tiangolo.com/)
[![HuggingFace distilabel](https://img.shields.io/badge/🤗%20distilabel-Synthetic%20Data-yellow.svg)](https://distilabel.argilla.io/)
[![TRL / PEFT](https://img.shields.io/badge/🤗%20TRL%20%2B%20PEFT-QLoRA%20SFT%2FDPO-orange.svg)](https://github.com/huggingface/trl)

An end-to-end **Frontier-to-Student LLM Distillation & Synthetic Data Engineering Workbench** built around **Hugging Face `distilabel`** DAG semantics, **Prometheus-2 / DeepEval** rubric-based LLM-as-a-Judge filtering, **exact + near deduplication**, **n-gram eval contamination auditing**, **QLoRA SFT/DPO (`peft` + `trl`)** recipe generation, and **production cost/latency/payback ROI arbitrage**.

Includes a **FastAPI REST API**, an **interactive web dashboard** (Tailwind CSS + Chart.js), a **Typer + Rich CLI**, a **SQLite provenance ledger**, and a **zero-key deterministic CI harness**.

---

## Architecture

```mermaid
flowchart TD
    A[Curated Enterprise Seed Prompts<br/>Supply Chain S&OP • Financial Compliance • Read-Only SQL] --> B[Distilabel DAG: TeacherSynthesisStep<br/>Frontier Teacher + Noisy Candidate Trajectories]
    B --> C[Deterministic Neuro-Symbolic Pre-Filter<br/>JSON Parse • Required Schema Keys • Fact Coverage • Forbidden Claims]
    C --> D[Prometheus-2 Rubric & DeepEval Judge<br/>1–5 Weighted Scoring • Pairwise Position-Bias Check]
    D -->|Rejected Trajectories| R[Rejection Taxonomy Ledger<br/>Hallucination • Invalid JSON • Missing Keys]
    D -->|Passed >= Threshold| E[DatasetCurator<br/>SHA-256 Exact Dedup • 3-Gram Jaccard Near-Dedup • 8-Gram Eval Contamination Guard]
    E --> F[Export Artifacts<br/>SFT JSONL • DPO JSONL • HF DatasetDict • DATASET_CARD.md]
    F --> G[QLoRA Recipe & TRL Script Generator<br/>NF4 + Double Quant • Qwen2.5-7B / Llama-3.1-8B • VRAM Budget]
    G --> H[Held-Out Disjoint Eval & Arbitrage Engine<br/>Teacher vs. Zero-Shot Student vs. Distilled Student • Payback Days]
    H --> I[SQLite Provenance Ledger + FastAPI Workbench UI]
```

---

## Core Engineering Pillars

| Layer | Responsibility | Implementation |
|---|---|---|
| **Synthetic DAG Engine** | Composable `Step` -> `Task` pipeline execution + native HF `distilabel` adapter & script exporter | `src/distilabel_dag.py`, `src/distill.py` |
| **Provider-Agnostic Backends** | Live frontier/local adapters (`gemini`, `openai`, `openrouter`, `groq`, `ollama`, `vllm`) + offline CI simulator (`mock`) | `src/llm_backends.py` |
| **Hybrid Judge & Verifier** | Zero-cost deterministic schema/fact/policy pre-filter + **Prometheus-2** `[FEEDBACK]/[RESULT]` 1–5 rubric + **DeepEval** metrics + position-consistent **DPO** preference pair builder | `src/judge.py` |
| **Curation & Data Hygiene** | SHA-256 exact dedup, word 3-gram Jaccard near-dedup, 8-gram train/eval contamination guard, SFT/DPO JSONL + Hugging Face `DatasetDict` export | `src/curator.py` |
| **QLoRA SFT / DPO Recipes** | NF4 + Double Quantization VRAM budgeting, optional runtime `peft.LoraConfig` validation, executable `trl.SFTTrainer` / `trl.DPOTrainer` script generation | `src/trainer_recipes.py` |
| **Unit Economics & ROI** | Cost reduction %, p50 latency speedup, accuracy retention, monthly net savings, and one-time distillation GPU payback period | `src/arbitrage.py` |
| **API, UI & Ledger** | FastAPI REST endpoints, Chart.js interactive workbench dashboard, artifact download routes, SQLite SHA-256 provenance ledger | `src/main.py`, `src/dashboard_html.py`, `src/storage.py` |

---

## Curated Domain Corpora (Zero Train/Eval Leakage)

- **Seed Corpus (`data/seed_prompts.json`, 24 tasks):**
  1. `supply_chain_exception` (8 tasks): Gating supply shortages, Croston/SBA intermittent/lumpy demand classification, port delays, BOM last-time-buy, multi-echelon allocation.
  2. `financial_compliance` (8 tasks): Commercial credit covenant verification (Leverage, FCCR, Debt-to-Equity, mixed-scale liquidity), missing-input `NOT_FOUND` abstention, Canadian SIN/PII redaction, OSFI E-23 HITL export blocks, indirect prompt-injection blocking.
  3. `sql_analytics` (8 tasks): Read-only SQLite query generation with fan-out guards (`WITH`/`DISTINCT`/`LEFT JOIN`), RBAC PII column refusal, and destructive DDL/DML blocking.
- **Held-Out Evaluation Benchmark (`data/eval_benchmark.json`, 12 tasks):** Strictly disjoint enterprise scenarios and schemas (`accounts_b2b`, `subscriptions`, `invoices`, `shipments` for SQL) verified at **0.0% 8-gram overlap** by `DatasetCurator.audit_contamination()`.

---

## Live Gemini Benchmark Results (`gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite-preview`)

Measured end-to-end on live Google Gemini endpoints (`py eval/run_benchmark.py --provider gemini --teacher gemini-3.5-flash-lite --judge gemini-3.1-flash-lite-preview --student gemini-3.1-flash-lite-preview --limit-seeds 12`):

- **Live Synthetic Curation Pass (12 stratified seeds across all 3 domains):** `10/12` teacher trajectories passed the Prometheus-2 rubric (`>= 4.0`, avg score **4.92/5.0**), `2` were automatically rejected (`1 invalid_json`, `1 low_fact_coverage`), yielding **10 curated SFT records**, **7 high-margin DPO preference pairs**, and **0.0% 8-gram eval contamination (`clean=True`)**.
- **In-Context Distillation Transfer:** On the 12 unseen held-out tasks, conditioning the compact student (`gemini-3.1-flash-lite-preview`) on the top-2 judge-filtered teacher exemplars per domain drove a **+25.0 pt pass-rate lift** and cut hallucinations from **25.0% -> 0.0%**.

| Model Tier (12 Held-Out Disjoint Tasks — Live API) | Pass Rate | Schema Valid | Avg Fact Coverage | Hallucination Rate | Avg Judge Score | p50 Latency | Blended Cost / 1M Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Teacher (`gemini-3.5-flash-lite`)** | 83.3% (10/12) | 91.7% | 84.0% | 8.3% | 4.63 / 5.0 | 4,282 ms | \$0.51 |
| **Zero-Shot Student (`gemini-3.1-flash-lite-preview`)** | 66.7% (8/12) | 100.0% | 78.5% | 25.0% | 3.96 / 5.0 | 1,410 ms | \$0.20 |
| **Distilled Student (`gemini-3.1-flash-lite-preview` + Curated Exemplars)** | **91.7% (11/12)** | **100.0%** | **86.8%** | **0.0%** | **4.79 / 5.0** | **1,818 ms** | **\$0.20** |

### Live Engineering Findings & Real Artifacts
- **Real DPO Contrastive Signal:** In [`examples/live_gemini_export/dpo_preferences.jsonl`](examples/live_gemini_export/dpo_preferences.jsonl), the weak compact candidate misclassified a `3.50x` vs `3.25x` leverage breach (`fin_001`) as `"compliant"` (caught by the deterministic verifier as `hallucination_or_policy_violation`, margin `+2.10`) and leaked restricted table names on `sql_003` (margin `+1.59`), giving the DPO trainer sharp, verifiable negative examples.
- **Latency & Cost Arbitrage (Live API):** Conditioning the compact model on judge-filtered teacher trajectories delivered **60.0% inference cost reduction**, **2.36x p50 latency speedup** (`4,282 ms -> 1,818 ms`), **+25.0 pts lift** over zero-shot compact inference, and **0.71-day payback** at 50k req/day.
- **Inspect Full Live Artifacts:**
  - JSON Report: [`eval/latest_report_gemini.json`](eval/latest_report_gemini.json)
  - Markdown Summary: [`eval/benchmark_summary_gemini.md`](eval/benchmark_summary_gemini.md)
  - Curated Live SFT / DPO JSONL & Dataset Card: [`examples/live_gemini_export/`](examples/live_gemini_export/DATASET_CARD.md)

---

## Offline Deterministic CI Benchmark Results (`provider=mock`)

Measured end-to-end with zero external API keys via `py eval/run_benchmark.py` (full artifacts in [`eval/latest_report.json`](eval/latest_report.json) and [`eval/benchmark_summary.md`](eval/benchmark_summary.md)) modeling frontier-70B -> QLoRA 7B/8B unit economics:

- **Synthetic Curation Pass:** `24` seeds -> `21` passed Prometheus-2 rubric (`>= 4.0`) -> `3` rejected (`1` hallucination/policy violation, `2` invalid JSON) -> `21` curated SFT records & `21` high-margin DPO pairs -> **`0.0%` 8-gram eval contamination (`clean=True`)**.

| Model Tier (12 Held-Out Disjoint Tasks — Offline Simulator) | Pass Rate | Schema Valid | Avg Fact Coverage | Hallucination Rate | Avg Judge Score | p50 Latency | Blended Cost / 1M Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Frontier Teacher (`frontier-teacher-70b`)** | 100.0% | 100.0% | 100.0% | 0.0% | 4.94 / 5.0 | 3,509 ms | \$8.50 |
| **Zero-Shot Student (`qwen2.5-7b-instruct`)** | 75.0% | 75.0% | 95.1% | 0.0% | 4.62 / 5.0 | 670 ms | \$0.29 |
| **Distilled Student (QLoRA SFT+DPO)** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **4.94 / 5.0** | **623 ms** | **\$0.29** |

### Frontier-70B -> QLoRA 7B/8B Cost, Latency & Payback Modeling (50,000 req/day, 1,200 tok/req)

| Arbitrage Metric | Value |
|---|---:|
| **Inference Cost Reduction** | **96.62%** (\$15,300/mo -> \$517.50/mo) |
| **p50 Latency Speedup** | **5.63x** (3,509 ms -> 623 ms) |
| **Accuracy Retention (vs. Teacher)** | **100.00%** (+25.00 pts over zero-shot 7B baseline) |
| **Monthly Net Savings** | **\$14,782.50 / month** |
| **QLoRA VRAM Budget (`Qwen/Qwen2.5-7B-Instruct`, NF4+DQ)** | **8.70 GB** (fits RTX 4090 / A10G / L4 24 GB) |
| **Estimated Distillation Payback Period** | **< 1 day** (0.04 days at 50k req/day) |

> **Verification Note:** `MockDistillationBackend` is strictly for zero-key CI regression testing and frontier-70B -> self-hosted 7B QLoRA unit-economics modeling; all live-model metrics above come exclusively from real Google Gemini API executions.

---

## REST API & Interactive Workbench

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Interactive Distillation Workbench UI (Chart.js score histogram, benchmark comparison, artifact exports) |
| `/health` | `GET` | Liveness probe, seed count, and native `distilabel` availability |
| `/api/v1/seeds` | `GET` | List all 24 curated multi-domain seed prompts |
| `/api/v1/runs` | `POST` | Execute full distillation DAG, eval benchmark, and persist to SQLite ledger |
| `/api/v1/runs` | `GET` | List persisted runs with provenance SHA-256 receipts |
| `/api/v1/runs/{run_id}` | `GET` | Retrieve full run artifact, evaluations, SFT/DPO datasets, and arbitrage report |
| `/api/v1/runs/{run_id}/export/{format}` | `GET` | Download `sft_jsonl`, `dpo_jsonl`, `qlora_script`, or `distilabel_script` |
| `/api/v1/arbitrage/simulate` | `POST` | Simulate teacher-vs-student unit economics & GPU payback days |
| `/api/v1/recipes/qlora` | `POST` | Generate NF4+DQ QLoRA SFT/DPO configuration and VRAM budget |

---

## Quickstart

### 1. Install
```bash
pip install -r requirements.txt
# Optional extras:
# pip install -e ".[distilabel,training,eval,dev]"
```

### 2. Run the CLI Distillation Pipeline & Export Hugging Face DatasetDict
```bash
# Offline zero-key run + export SFT/DPO JSONL & HF DatasetDict
py -m src.cli run --provider mock --min-score 4.0 --out runs/demo

# Live provider example (set GEMINI_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY)
py -m src.cli run --provider gemini --teacher-model gemini-2.5-pro --judge-model gemini-2.5-flash --out runs/live_gemini

# Export executable QLoRA SFT/DPO TRL script & standalone Hugging Face distilabel pipeline script
py -m src.cli export-recipe --student qwen2.5-7b-instruct --method sft --out recipes/train_sft.py
py -m src.cli export-distilabel --teacher gpt-4o --out recipes/run_distilabel.py

# Simulate teacher-vs-student ROI
py -m src.cli arbitrage --teacher gpt-4o --student qwen2.5-7b-instruct --daily-requests 50000
```

### 3. Launch the Interactive Web Workbench & REST API
```bash
py -m src.cli serve --port 8000
# Open http://127.0.0.1:8000 (or /docs for OpenAPI Swagger UI)
```

### 4. Run Tests, Lint & Benchmark Harness
```bash
py -m ruff check src tests eval
py -m pytest -v
py eval/run_benchmark.py
```
