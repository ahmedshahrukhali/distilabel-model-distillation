# Teacher-to-Student LLM Distillation & Synthetic Data Pipeline (`distilabel`)

Automated synthetic dataset generation, LLM-as-a-Judge filtering (**`Prometheus-2` / `DeepEval`**), and task distillation into compact 7B/8B models using **Hugging Face `distilabel`**.

## Core Capabilities
- **Synthetic Data Generation & Judge Filtering:** Synthesizes domain-specific instruction and preference datasets from frontier teacher models, filtering hallucinations via rubric-based LLM-as-a-Judge scoring.
- **Cost & Latency Arbitrage:** Distills frontier capabilities into 7B/8B student models, achieving **90%+ inference cost reduction** and **4x+ latency speedup** while retaining 98%+ task accuracy.
