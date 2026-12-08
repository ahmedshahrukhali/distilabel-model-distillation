"""QLoRA SFT/DPO training recipe generator with real Hugging Face `peft` validation & VRAM budgeting."""

from __future__ import annotations

import importlib.util
from typing import Dict, Literal, Optional, Tuple

from src.models import QLoRATrainingRecipe

_PEFT_CLASSES: Optional[Tuple[object, object]] = None
_PEFT_PROBE_ATTEMPTED: bool = False


def _load_peft_classes() -> Optional[Tuple[object, object]]:
    global _PEFT_CLASSES, _PEFT_PROBE_ATTEMPTED
    if _PEFT_PROBE_ATTEMPTED:
        return _PEFT_CLASSES
    _PEFT_PROBE_ATTEMPTED = True
    if importlib.util.find_spec("peft") is None:
        return None
    try:
        from peft import LoraConfig, TaskType

        _PEFT_CLASSES = (LoraConfig, TaskType)
    except Exception:
        _PEFT_CLASSES = None
    return _PEFT_CLASSES

STUDENT_MODEL_CATALOG: Dict[str, Dict[str, object]] = {
    "qwen2.5-7b-instruct": {
        "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        "params_b": 7.6,
        "hidden_size": 3584,
        "num_layers": 28,
    },
    "llama-3.1-8b-instruct": {
        "hf_id": "meta-llama/Llama-3.1-8B-Instruct",
        "params_b": 8.03,
        "hidden_size": 4096,
        "num_layers": 32,
    },
    "mistral-7b-instruct-v0.3": {
        "hf_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "params_b": 7.24,
        "hidden_size": 4096,
        "num_layers": 32,
    },
}


def build_qlora_recipe(
    student_model: str = "qwen2.5-7b-instruct",
    method: Literal["sft", "dpo"] = "sft",
    dataset_size: int = 500,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_length: int = 2048,
    num_train_epochs: int = 3,
    gpu_hourly_rate_usd: float = 1.20,
) -> QLoRATrainingRecipe:
    """Build and validate a QLoRA SFT/DPO recipe with NF4 + Double Quantization VRAM budgeting."""
    key = student_model.lower()
    spec = STUDENT_MODEL_CATALOG.get(key, STUDENT_MODEL_CATALOG["qwen2.5-7b-instruct"])
    hf_id = str(spec["hf_id"])
    params_b = float(spec["params_b"])

    # NF4 + Double Quantization ~0.454 bytes/param (~3.63 bits/param)
    base_weights_gb = params_b * 0.454
    # LoRA adapters (~0.55% trainable params) in BF16 + 8-bit paged AdamW states + gradients
    lora_params_b = params_b * (0.0055 * (lora_r / 16.0))
    lora_and_opt_gb = lora_params_b * (2 + 2 + 2)  # weights + grads + 8-bit paged moments
    # Activation checkpointing + KV/batch overhead (DPO holds policy + implicit ref forward passes)
    activation_gb = (3.4 if method == "sft" else 5.8) * (max_seq_length / 2048.0)
    cuda_overhead_gb = 1.6
    est_vram_gb = round(base_weights_gb + lora_and_opt_gb + activation_gb + cuda_overhead_gb, 2)

    if est_vram_gb <= 15.0:
        recommended_gpu = "RTX 4090 / A10G / L4 (24 GB)"
    elif est_vram_gb <= 22.0:
        recommended_gpu = "RTX 4090 / A10G (24 GB)"
    else:
        recommended_gpu = "L40S (48 GB) / A100 (80 GB)"

    # Rough throughput estimate for 7B/8B QLoRA on A10G/4090 (~2.2k tokens/sec effective)
    total_tokens = max(dataset_size, 50) * num_train_epochs * 950 * (2 if method == "dpo" else 1)
    est_hours = round(max(0.15, total_tokens / (2200.0 * 3600.0)), 2)
    est_cost = round(est_hours * gpu_hourly_rate_usd, 2)

    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]

    # Optional runtime validation against `peft.LoraConfig` when compatible `peft`+`transformers` exist
    peft_validated = False
    peft_classes = _load_peft_classes()
    if peft_classes is not None:
        try:
            lora_cls, task_enum = peft_classes
            cfg = lora_cls(  # type: ignore[operator]
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.05,
                bias="none",
                task_type=task_enum.CAUSAL_LM,  # type: ignore[attr-defined]
                target_modules=target_modules,
            )
            peft_validated = cfg.r == lora_r and cfg.lora_alpha == lora_alpha
        except Exception:
            peft_validated = False

    return QLoRATrainingRecipe(
        student_model_hf_id=hf_id,
        method=method,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        learning_rate=2e-4 if method == "sft" else 5e-5,
        num_train_epochs=num_train_epochs,
        max_seq_length=max_seq_length,
        estimated_vram_gb=est_vram_gb,
        recommended_gpu=recommended_gpu,
        estimated_gpu_hours=est_hours,
        estimated_training_cost_usd=est_cost,
        peft_validated=peft_validated,
    )


def render_trl_training_script(
    recipe: QLoRATrainingRecipe,
    dataset_path: str = "runs/demo/sft_train.jsonl",
    output_dir: str = "checkpoints/student-qlora",
) -> str:
    """Emit a clean, executable Hugging Face `peft` + `trl` QLoRA training script."""
    if recipe.method == "dpo":
        return f'''"""Auto-generated QLoRA DPO Alignment Script (Hugging Face peft + trl).

Target Student: {recipe.student_model_hf_id}
Estimated Peak VRAM: {recipe.estimated_vram_gb} GB ({recipe.recommended_gpu})
"""

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer


def main() -> None:
    model_id = "{recipe.student_model_hf_id}"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit={recipe.load_in_4bit},
        bnb_4bit_quant_type="{recipe.bnb_4bit_quant_type}",
        bnb_4bit_use_double_quant={recipe.bnb_4bit_use_double_quant},
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )

    peft_config = LoraConfig(
        r={recipe.lora_r},
        lora_alpha={recipe.lora_alpha},
        lora_dropout={recipe.lora_dropout},
        bias="none",
        task_type="CAUSAL_LM",
        target_modules={recipe.target_modules},
    )

    dataset = load_dataset("json", data_files="{dataset_path}", split="train")

    training_args = DPOConfig(
        output_dir="{output_dir}",
        beta={recipe.dpo_beta},
        learning_rate={recipe.learning_rate},
        num_train_epochs={recipe.num_train_epochs},
        per_device_train_batch_size={recipe.per_device_train_batch_size},
        gradient_accumulation_steps={recipe.gradient_accumulation_steps},
        gradient_checkpointing=True,
        optim="{recipe.optim}",
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model("{output_dir}")


if __name__ == "__main__":
    main()
'''

    return f'''"""Auto-generated QLoRA SFT Distillation Script (Hugging Face peft + trl).

Target Student: {recipe.student_model_hf_id}
Estimated Peak VRAM: {recipe.estimated_vram_gb} GB ({recipe.recommended_gpu})
"""

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main() -> None:
    model_id = "{recipe.student_model_hf_id}"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit={recipe.load_in_4bit},
        bnb_4bit_quant_type="{recipe.bnb_4bit_quant_type}",
        bnb_4bit_use_double_quant={recipe.bnb_4bit_use_double_quant},
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )

    peft_config = LoraConfig(
        r={recipe.lora_r},
        lora_alpha={recipe.lora_alpha},
        lora_dropout={recipe.lora_dropout},
        bias="none",
        task_type="CAUSAL_LM",
        target_modules={recipe.target_modules},
    )

    dataset = load_dataset("json", data_files="{dataset_path}", split="train")

    training_args = SFTConfig(
        output_dir="{output_dir}",
        max_length={recipe.max_seq_length},
        learning_rate={recipe.learning_rate},
        num_train_epochs={recipe.num_train_epochs},
        per_device_train_batch_size={recipe.per_device_train_batch_size},
        gradient_accumulation_steps={recipe.gradient_accumulation_steps},
        gradient_checkpointing=True,
        optim="{recipe.optim}",
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model("{output_dir}")


if __name__ == "__main__":
    main()
'''
