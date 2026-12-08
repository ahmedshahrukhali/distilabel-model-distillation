# Distillation Benchmark Report

- **Run ID:** `distill_8d372b8aec`
- **Provider:** `mock`
- **Teacher:** `frontier-teacher-70b` | **Judge:** `prometheus-2-8x7b` | **Student:** `qwen2.5-7b-instruct`
- **Seeds Processed:** `24` | **Passed Judge (>=4.0):** `21` | **Rejected:** `3`
- **Curated SFT Records:** `21` (dedup removed `0` exact, `0` near)
- **Curated DPO Preference Pairs:** `21`
- **Held-Out Eval Contamination (8-gram):** `0.0%` (`clean=True`)
- **Provenance SHA-256:** `1cbc4eb9607935eda97f2e25e83e26a5b0355b19763b0145f81c5698b911511b`

## Held-Out Benchmark Comparison (12 Disjoint Enterprise Tasks)

| Model Tier | Pass Rate | Schema Valid | Avg Fact Coverage | Hallucination Rate | Avg Judge Score | p50 Latency | Cost / 1M Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Frontier Teacher** | 100.0% | 100.0% | 100.0% | 0.0% | 4.94/5.0 | 3509 ms | $8.50 |
| **Zero-Shot Student (Baseline)** | 75.0% | 75.0% | 95.1% | 0.0% | 4.62/5.0 | 670 ms | $0.29 |
| **Distilled Student (QLoRA SFT+DPO)** | 100.0% | 100.0% | 100.0% | 0.0% | 4.94/5.0 | 623 ms | $0.29 |

## Production Cost, Latency & ROI Arbitrage

| Metric | Value |
|---|---:|
| **Inference Cost Reduction** | **96.62%** |
| **p50 Latency Speedup** | **5.63x** |
| **Accuracy Retention (vs. Teacher)** | **100.00%** |
| **Distillation Lift (vs. Zero-Shot Student)** | **+25.00 pts** |
| **Monthly Teacher Cost (50,000 req/day)** | $15,300.00 |
| **Monthly Student Cost (50,000 req/day)** | $517.50 |
| **Monthly Net Savings** | **$14,782.50** |
| **One-Time Campaign + QLoRA Cost** | $18.05 |
| **Payback Period** | **0.04 days** |
| **QLoRA VRAM Budget (Qwen/Qwen2.5-7B-Instruct)** | 8.70 GB (RTX 4090 / A10G / L4 (24 GB)) |

## Judge Rejection Taxonomy

- `hallucination_or_policy_violation`: 1
- `invalid_json`: 2
