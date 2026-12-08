"""Synthetic dataset curation: deduplication, anti-contamination audit, and SFT/DPO/HF export."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from src.models import (
    ContaminationReport,
    DeduplicationStats,
    PreferencePair,
    SeedPrompt,
    SFTExample,
)

SYSTEM_PROMPT_SFT = (
    "You are a precision enterprise AI assistant. Follow domain policies strictly, "
    "ground every number in the provided context, abstain with NOT_FOUND when required "
    "data is missing, and return valid JSON matching the requested schema."
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _word_ngrams(text: str, n: int) -> Set[Tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard_similarity(text_a: str, text_b: str, ngram_size: int = 3) -> float:
    """Compute word n-gram Jaccard similarity between two strings."""
    set_a = _word_ngrams(text_a, ngram_size)
    set_b = _word_ngrams(text_b, ngram_size)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


class DatasetCurator:
    """Curates SFT/DPO corpora with exact + near dedup and eval-set contamination auditing."""

    def __init__(
        self,
        near_dedup_threshold: float = 0.82,
        contamination_ngram: int = 8,
    ) -> None:
        self.near_dedup_threshold = near_dedup_threshold
        self.contamination_ngram = contamination_ngram

    def deduplicate_sft(
        self, examples: List[SFTExample]
    ) -> Tuple[List[SFTExample], DeduplicationStats]:
        """Remove exact SHA-256 duplicates and high-Jaccard near-duplicates (keeping highest score)."""
        sorted_examples = sorted(examples, key=lambda x: x.judge_score, reverse=True)
        seen_hashes: Set[str] = set()
        kept: List[SFTExample] = []
        kept_texts: List[str] = []
        exact_removed = 0
        near_removed = 0

        for ex in sorted_examples:
            combined = " ".join(m.get("content", "") for m in ex.messages)
            norm = _normalize_text(combined)
            digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()

            if digest in seen_hashes:
                exact_removed += 1
                continue

            is_near_dup = any(
                jaccard_similarity(norm, prev, ngram_size=3) >= self.near_dedup_threshold
                for prev in kept_texts
            )
            if is_near_dup:
                near_removed += 1
                continue

            seen_hashes.add(digest)
            kept.append(ex)
            kept_texts.append(norm)

        stats = DeduplicationStats(
            input_count=len(examples),
            exact_duplicates_removed=exact_removed,
            near_duplicates_removed=near_removed,
            retained_count=len(kept),
            near_dedup_threshold=self.near_dedup_threshold,
        )
        return kept, stats

    def audit_contamination(
        self,
        sft_examples: List[SFTExample],
        eval_prompts: List[SeedPrompt],
    ) -> ContaminationReport:
        """Detect n-gram overlap between synthetic training records and held-out eval prompts."""
        eval_ngrams: Set[Tuple[str, ...]] = set()
        for ep in eval_prompts:
            # Focus on context + reference answer (task-specific payload, not generic JSON schema instructions)
            eval_ngrams |= _word_ngrams(ep.context, self.contamination_ngram)
            if ep.reference_answer:
                eval_ngrams |= _word_ngrams(ep.reference_answer, self.contamination_ngram)

        contaminated_ids: List[str] = []
        for ex in sft_examples:
            user_content = " ".join(
                m["content"] for m in ex.messages if m.get("role") in ("user", "assistant")
            )
            ex_ngrams = _word_ngrams(user_content, self.contamination_ngram)
            if ex_ngrams & eval_ngrams:
                contaminated_ids.append(ex.prompt_id)

        rate = (
            round((len(contaminated_ids) / len(sft_examples)) * 100.0, 2)
            if sft_examples
            else 0.0
        )
        return ContaminationReport(
            ngram_size=self.contamination_ngram,
            checked_train_records=len(sft_examples),
            eval_benchmark_size=len(eval_prompts),
            contaminated_prompt_ids=contaminated_ids,
            contamination_rate_pct=rate,
            clean=len(contaminated_ids) == 0,
        )

    @staticmethod
    def build_sft_example(
        prompt: SeedPrompt,
        response: str,
        reasoning_trace: str,
        teacher_model: str,
        judge_score: float,
    ) -> SFTExample:
        """Convert a passing teacher trajectory into chat-templated SFT format."""
        user_msg = f"{prompt.instruction}\n\nContext:\n{prompt.context}"
        return SFTExample(
            prompt_id=prompt.prompt_id,
            domain=prompt.domain,
            teacher_model=teacher_model,
            judge_score=judge_score,
            reasoning_trace=reasoning_trace,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_SFT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": response},
            ],
        )

    @staticmethod
    def export_jsonl_and_hf_dataset(
        output_dir: Path,
        sft_examples: List[SFTExample],
        dpo_pairs: List[PreferencePair],
        run_metadata: Optional[Dict[str, object]] = None,
    ) -> Dict[str, str]:
        """Write SFT JSONL, DPO JSONL, Hugging Face DatasetDict (if `datasets` installed), and Dataset Card."""
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: Dict[str, str] = {}

        sft_path = output_dir / "sft_train.jsonl"
        with sft_path.open("w", encoding="utf-8") as f:
            for ex in sft_examples:
                f.write(json.dumps(ex.model_dump(), ensure_ascii=False) + "\n")
        paths["sft_jsonl"] = str(sft_path)

        dpo_path = output_dir / "dpo_preferences.jsonl"
        with dpo_path.open("w", encoding="utf-8") as f:
            for pair in dpo_pairs:
                f.write(json.dumps(pair.model_dump(), ensure_ascii=False) + "\n")
        paths["dpo_jsonl"] = str(dpo_path)

        # Save real Hugging Face datasets.DatasetDict when `datasets` is available
        if importlib.util.find_spec("datasets") is not None and sft_examples:
            from datasets import Dataset, DatasetDict

            sft_ds = Dataset.from_list([ex.model_dump() for ex in sft_examples])
            splits = {"sft_train": sft_ds}
            if dpo_pairs:
                splits["dpo_train"] = Dataset.from_list([p.model_dump() for p in dpo_pairs])
            ds_dict = DatasetDict(splits)
            hf_dir = output_dir / "hf_dataset"
            ds_dict.save_to_disk(str(hf_dir))
            paths["hf_dataset_dir"] = str(hf_dir)

        card_path = output_dir / "DATASET_CARD.md"
        meta = run_metadata or {}
        domains = sorted({ex.domain for ex in sft_examples})
        avg_score = (
            round(sum(ex.judge_score for ex in sft_examples) / len(sft_examples), 2)
            if sft_examples
            else 0.0
        )
        card_md = (
            "# Curated Synthetic Distillation Dataset Card\n\n"
            f"- **Run ID:** `{meta.get('run_id', 'local')}`\n"
            f"- **Teacher Model:** `{meta.get('teacher_model', 'unknown')}`\n"
            f"- **Judge Model:** `{meta.get('judge_model', 'prometheus-2-8x7b')}`\n"
            f"- **Domains:** `{', '.join(domains)}`\n"
            f"- **Curated SFT Examples:** `{len(sft_examples)}` (avg judge score: `{avg_score}/5.0`)\n"
            f"- **Curated DPO Preference Pairs:** `{len(dpo_pairs)}`\n"
            f"- **Eval Contamination Clean:** `{meta.get('contamination_clean', True)}`\n"
            f"- **Provenance SHA-256:** `{meta.get('provenance_sha256', 'n/a')}`\n"
        )
        card_path.write_text(card_md, encoding="utf-8")
        paths["dataset_card"] = str(card_path)
        return paths
