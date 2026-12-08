# Distillation Benchmark Report

- **Run ID:** `distill_768617ac37`
- **Provider:** `gemini`
- **Teacher:** `gemini-3.5-flash-lite` | **Judge:** `gemini-3.1-flash-lite-preview` | **Student:** `gemini-3.1-flash-lite-preview`
- **Seeds Processed:** `12` | **Passed Judge (>=4.0):** `10` | **Rejected:** `2`
- **Curated SFT Records:** `10` (dedup removed `0` exact, `0` near)
- **Curated DPO Preference Pairs:** `7`
- **Held-Out Eval Contamination (8-gram):** `0.0%` (`clean=True`)
- **Provenance SHA-256:** `7a84207f47795d59367b135a1a98c0a29f0dc13720fd236e7c2ce5fcc2827bf4`

## Held-Out Benchmark Comparison (12 Disjoint Enterprise Tasks)

| Model Tier | Pass Rate | Schema Valid | Avg Fact Coverage | Hallucination Rate | Avg Judge Score | p50 Latency | Cost / 1M Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Frontier Teacher** | 83.3% | 91.7% | 84.0% | 8.3% | 4.63/5.0 | 4282 ms | $0.51 |
| **Zero-Shot Student (Baseline)** | 66.7% | 100.0% | 78.5% | 25.0% | 3.96/5.0 | 1410 ms | $0.20 |
| **Distilled Student (Curated Teacher Exemplars)** | 91.7% | 100.0% | 86.8% | 0.0% | 4.79/5.0 | 1818 ms | $0.20 |

## Production Cost, Latency & ROI Arbitrage

| Metric | Value |
|---|---:|
| **Inference Cost Reduction** | **60.00%** |
| **p50 Latency Speedup** | **2.36x** |
| **Accuracy Retention (vs. Teacher)** | **110.01%** |
| **Distillation Lift (vs. Zero-Shot Student)** | **+25.00 pts** |
| **Monthly Teacher Cost (50,000 req/day)** | $922.50 |
| **Monthly Student Cost (50,000 req/day)** | $369.00 |
| **Monthly Net Savings** | **$553.50** |
| **One-Time Campaign + QLoRA Cost** | $13.14 |
| **Payback Period** | **0.71 days** |
| **QLoRA VRAM Budget (Qwen/Qwen2.5-7B-Instruct)** | 8.70 GB (RTX 4090 / A10G / L4 (24 GB)) |

## Judge Rejection Taxonomy

- `invalid_json`: 1
- `low_fact_coverage`: 1
