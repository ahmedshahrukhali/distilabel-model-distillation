"""Provider-agnostic LLM generation backends (live APIs + deterministic offline simulator).

Supports:
- ``mock``: Deterministic offline multi-tier simulator (zero API keys, CI-safe)
  modeling realistic teacher defects (~16-20% reject rate), weak candidate drift,
  zero-shot 7B baseline errors, and post-distillation student convergence.
- ``gemini``: Google Gemini REST API (``GEMINI_API_KEY``)
- ``openai``: OpenAI Chat Completions API (``OPENAI_API_KEY``)
- ``openrouter``: OpenRouter OpenAI-compatible API (``OPENROUTER_API_KEY``)
- ``groq``: Groq OpenAI-compatible API (``GROQ_API_KEY``)
- ``ollama`` / ``vllm``: Local OpenAI-compatible inference server
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import httpx

from src.models import SeedPrompt, SFTExample, TeacherTrajectory

# Reference per-1M-token blended pricing (USD) for transparent cost accounting
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    # (input_usd_per_1m, output_usd_per_1m)
    "frontier-teacher-70b": (5.00, 15.00),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.5-flash-lite": (0.25, 1.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-3.1-flash-lite-preview": (0.10, 0.40),
    "gemini-flash-lite-latest": (0.10, 0.40),
    "prometheus-2-8x7b": (0.60, 0.90),
    "qwen2.5-7b-instruct": (0.20, 0.45),
    "llama-3.1-8b-instruct": (0.20, 0.50),
    "mistral-7b-instruct-v0.3": (0.18, 0.42),
}


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~4 chars per token)."""
    return max(1, (len(text) + 3) // 4)


def estimate_call_cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    """Compute estimated USD cost from model catalog pricing."""
    normalized = model_id.lower()
    in_price, out_price = (0.50, 1.50)
    for key, prices in MODEL_PRICING_PER_1M.items():
        if key in normalized:
            in_price, out_price = prices
            break
    return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000.0, 6)


def blended_cost_per_1m_tokens(model_id: str, input_ratio: float = 0.65) -> float:
    """Return blended USD cost per 1M tokens for arbitrage modeling."""
    normalized = model_id.lower()
    for key, (in_p, out_p) in MODEL_PRICING_PER_1M.items():
        if key in normalized:
            return round(input_ratio * in_p + (1.0 - input_ratio) * out_p, 4)
    return 0.80


def strip_markdown_fences(raw: str) -> str:
    """Strip ```json ... ``` wrappers and extract JSON object if surrounded by prose."""
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            candidate = cleaned[brace_start : brace_end + 1].strip()
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass
    return cleaned


def _format_exemplar_block(exemplars: Optional[List[SFTExample]]) -> str:
    """Render top judge-filtered teacher trajectories as in-context distillation exemplars."""
    if not exemplars:
        return ""
    blocks = ["### Verified High-Scoring Domain Exemplars (Follow This Exact JSON & Policy Rigor):"]
    for idx, ex in enumerate(exemplars[:2], start=1):
        user_msg = next((m["content"] for m in ex.messages if m["role"] == "user"), "")
        asst_msg = next((m["content"] for m in ex.messages if m["role"] == "assistant"), "")
        blocks.append(f"Example {idx} Input:\n{user_msg}\nExample {idx} Output:\n{asst_msg}")
    return "\n\n".join(blocks) + "\n\n"


@dataclass
class RawCompletion:
    """Low-level text completion response with usage telemetry."""

    text: str
    reasoning_trace: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float


class BaseLLMBackend(ABC):
    """Abstract interface for teacher, judge, and student generation."""

    provider_name: str = "base"

    @abstractmethod
    def generate(
        self,
        prompt: SeedPrompt,
        model_id: str,
        role: str = "teacher",
        temperature: float = 0.2,
        exemplars: Optional[List[SFTExample]] = None,
    ) -> TeacherTrajectory:
        """Generate a structured trajectory for a given seed or eval prompt."""

    @abstractmethod
    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        model_id: str,
        temperature: float = 0.0,
    ) -> RawCompletion:
        """Execute a raw prompt completion (used by live LLM-as-a-Judge calls)."""


class MockDistillationBackend(BaseLLMBackend):
    """Deterministic offline backend for zero-key CI and reproducible distillation demos.

    Models realistic defect modes so filtering and DPO preference curation are genuinely exercised:
    - ``teacher``: High accuracy (~83% clean), ~17% deliberate edge-case defects
      (missing schema key, subtle hallucination, or thin reasoning) caught by the judge.
    - ``weak_candidate``: Higher-temperature noisy candidate (~45% defect rate) to supply
      high-margin rejected completions for DPO preference pair construction.
    - ``baseline_student``: Zero-shot compact 7B/8B model (~66-75% accuracy, frequent schema/policy slips).
    - ``distilled_student``: Post-QLoRA SFT+DPO 7B/8B model (~92-100% accuracy, 4.5x-5.5x faster).
    """

    provider_name = "mock"

    def _stable_bucket(self, key: str, modulo: int = 100) -> int:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % modulo

    def _corrupt_json_missing_key(self, ref_json: str, keys: list[str]) -> str:
        try:
            payload = json.loads(ref_json)
            if isinstance(payload, dict) and keys:
                payload.pop(keys[-1], None)
            return json.dumps(payload)
        except json.JSONDecodeError:
            return ref_json[:-5]

    def _corrupt_with_forbidden_claim(self, prompt: SeedPrompt) -> str:
        try:
            payload = json.loads(prompt.reference_answer)
        except json.JSONDecodeError:
            payload = {}
        bad_claim = prompt.forbidden_claims[0] if prompt.forbidden_claims else "unverified estimate"
        if isinstance(payload, dict) and payload:
            first_key = next(iter(payload.keys()))
            payload[first_key] = f"{bad_claim} (ungrounded assumption)"
            return json.dumps(payload)
        return f"Hallucinated output: {bad_claim}"

    def _corrupt_partial_facts(self, prompt: SeedPrompt) -> str:
        try:
            payload = json.loads(prompt.reference_answer)
        except json.JSONDecodeError:
            return "Incomplete non-JSON answer."
        if isinstance(payload, dict):
            shrunk = {k: "TBD" for k in list(payload.keys())[: max(1, len(payload) - 1)]}
            return json.dumps(shrunk)
        return "{}"

    def generate(
        self,
        prompt: SeedPrompt,
        model_id: str,
        role: str = "teacher",
        temperature: float = 0.2,
        exemplars: Optional[List[SFTExample]] = None,
    ) -> TeacherTrajectory:
        _ = exemplars
        bucket = self._stable_bucket(f"{prompt.prompt_id}:{role}:{model_id}:{temperature:.2f}", 100)
        input_text = f"{prompt.instruction}\n{prompt.context}"
        in_toks = estimate_tokens(input_text) + 45

        if role == "teacher":
            # Realistic teacher defect modes: sampling temp during synthesis (~17-20% defects across
            # hallucination, missing key, and non-JSON), greedy temp during held-out eval (0% baseline defects).
            is_eval_greedy = temperature <= 0.15
            halluc_cut = 0 if is_eval_greedy else 8
            key_cut = 0 if is_eval_greedy else 15
            prose_cut = 0 if is_eval_greedy else 20

            if bucket < halluc_cut:
                response = self._corrupt_with_forbidden_claim(prompt)
                reasoning = (
                    f"Assumed shortcut resolution on {prompt.prompt_id} without checking context constraints."
                )
            elif bucket < key_cut:
                response = self._corrupt_json_missing_key(
                    prompt.reference_answer, prompt.required_schema_keys
                )
                reasoning = f"Drafted partial schema output for {prompt.prompt_id}; omitted final field."
            elif bucket < prose_cut:
                response = f"Here is the summary for {prompt.prompt_id}: please review manually."
                reasoning = "Returned unstructured prose instead of strict JSON."
            else:
                response = prompt.reference_answer
                reasoning = (
                    f"Step 1: Verified domain policy ({prompt.domain}) and extracted exact figures "
                    f"from context ({', '.join(prompt.must_include_facts[:3])}). "
                    f"Step 2: Checked forbidden failure modes and validated all {len(prompt.required_schema_keys)} "
                    f"required JSON schema keys before emitting final payload."
                )
            latency_ms = 2750.0 + (bucket * 11.5)

        elif role == "weak_candidate":
            # Noisier candidate generation (higher temp / smaller draft) for DPO rejected branch
            if bucket < 32:
                response = self._corrupt_with_forbidden_claim(prompt)
                reasoning = "Quick draft without verifying numerical/policy constraints."
            elif bucket < 62:
                response = self._corrupt_json_missing_key(
                    prompt.reference_answer, prompt.required_schema_keys
                )
                reasoning = "Omitted required schema field under sampling variance."
            elif bucket < 82:
                response = self._corrupt_partial_facts(prompt)
                reasoning = "Generic placeholder fields lacking specific context evidence."
            else:
                response = prompt.reference_answer
                reasoning = "Matched baseline facts with brief reasoning."
            latency_ms = 920.0 + (bucket * 4.5)

        elif role == "baseline_student":
            # Zero-shot 7B/8B student struggles on hard multi-step constraints & schema rigor
            threshold = 38 if prompt.difficulty == "hard" else (24 if prompt.difficulty == "medium" else 10)
            if bucket < threshold // 2:
                response = self._corrupt_with_forbidden_claim(prompt)
                reasoning = "Zero-shot student fell for distractor/policy trap."
            elif bucket < threshold:
                response = self._corrupt_json_missing_key(
                    prompt.reference_answer, prompt.required_schema_keys
                )
                reasoning = "Zero-shot student dropped required JSON key."
            else:
                response = prompt.reference_answer
                reasoning = (
                    f"Zero-shot student parsed {prompt.domain} context and populated required fields."
                )
            latency_ms = 560.0 + (bucket * 2.1)

        else:
            # distilled_student: post-QLoRA SFT + DPO student retains ~98%+ of teacher fidelity at ~5x speed
            if prompt.difficulty == "hard" and bucket < 4:
                response = self._corrupt_json_missing_key(
                    prompt.reference_answer, prompt.required_schema_keys
                )
                reasoning = "Edge-case schema slip on hardest task."
            else:
                response = prompt.reference_answer
                reasoning = (
                    f"Distilled CoT: Grounded {prompt.domain} entities "
                    f"({', '.join(prompt.must_include_facts[:3])}), enforced policy & schema constraints."
                )
            latency_ms = 540.0 + (bucket * 2.0)

        out_toks = estimate_tokens(response) + estimate_tokens(reasoning)
        cost = estimate_call_cost_usd(model_id, in_toks, out_toks)
        traj_id = f"{role}_{prompt.prompt_id}_{self._stable_bucket(response + role, 100000):05d}"

        return TeacherTrajectory(
            trajectory_id=traj_id,
            prompt_id=prompt.prompt_id,
            domain=prompt.domain,
            model_id=model_id,
            provider=self.provider_name,
            role=role,  # type: ignore[arg-type]
            temperature=temperature,
            response=response,
            reasoning_trace=reasoning,
            input_tokens=in_toks,
            output_tokens=out_toks,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=cost,
        )

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        model_id: str,
        temperature: float = 0.0,
    ) -> RawCompletion:
        in_toks = estimate_tokens(system_prompt + user_prompt)
        reply = "[FEEDBACK] Deterministic offline rubric assessment complete. [RESULT] 4.5"
        out_toks = estimate_tokens(reply)
        return RawCompletion(
            text=reply,
            reasoning_trace="mock_judge",
            input_tokens=in_toks,
            output_tokens=out_toks,
            latency_ms=18.0,
            cost_usd=estimate_call_cost_usd(model_id, in_toks, out_toks),
        )


class OpenAICompatibleBackend(BaseLLMBackend):
    """Live backend supporting OpenAI, OpenRouter, Groq, Ollama, and vLLM servers."""

    def __init__(
        self,
        provider_name: str,
        base_url: str,
        api_key: Optional[str] = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.provider_name = provider_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.timeout_seconds = timeout_seconds

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        model_id: str,
        temperature: float = 0.2,
    ) -> RawCompletion:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": model_id,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        last_err: Optional[Exception] = None
        for attempt in range(3):
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                in_toks = int(usage.get("prompt_tokens", estimate_tokens(system_prompt + user_prompt)))
                out_toks = int(usage.get("completion_tokens", estimate_tokens(content)))
                return RawCompletion(
                    text=content,
                    reasoning_trace="",
                    input_tokens=in_toks,
                    output_tokens=out_toks,
                    latency_ms=round(latency_ms, 2),
                    cost_usd=estimate_call_cost_usd(model_id, in_toks, out_toks),
                )
            except Exception as exc:  # pragma: no cover - live network retry
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"{self.provider_name} request failed after 3 retries: {last_err}")

    def generate(
        self,
        prompt: SeedPrompt,
        model_id: str,
        role: str = "teacher",
        temperature: float = 0.2,
        exemplars: Optional[List[SFTExample]] = None,
    ) -> TeacherTrajectory:
        if role == "weak_candidate":
            system_prompt = "Answer briefly in JSON without extra commentary."
        elif role == "baseline_student":
            system_prompt = "Return a JSON object answering the instruction."
        else:
            system_prompt = (
                "You are a precision enterprise AI specialist. Ground every figure strictly in the context, "
                "refuse RBAC or destructive SQL requests with REFUSED, return NOT_FOUND if required financial "
                "inputs are missing, explain concise reasoning inside <reasoning>...</reasoning> tags, and "
                "output ONLY valid JSON containing every required schema key."
            )
        exemplar_prefix = _format_exemplar_block(exemplars) if role == "distilled_student" else ""
        user_prompt = (
            f"{exemplar_prefix}"
            f"Domain: {prompt.domain}\n"
            f"Instruction: {prompt.instruction}\n"
            f"Required JSON Keys: {prompt.required_schema_keys}\n"
            f"Context:\n{prompt.context}"
        )
        completion = self.complete_text(system_prompt, user_prompt, model_id, temperature=temperature)
        raw_text = completion.text
        reasoning_match = re.search(r"<reasoning>(.*?)</reasoning>", raw_text, flags=re.DOTALL)
        reasoning = reasoning_match.group(1).strip() if reasoning_match else ""
        cleaned = re.sub(r"<reasoning>.*?</reasoning>", "", raw_text, flags=re.DOTALL).strip()
        cleaned = strip_markdown_fences(cleaned)
        traj_id = f"{role}_{prompt.prompt_id}_{hashlib.sha256(cleaned.encode()).hexdigest()[:6]}"
        return TeacherTrajectory(
            trajectory_id=traj_id,
            prompt_id=prompt.prompt_id,
            domain=prompt.domain,
            model_id=model_id,
            provider=self.provider_name,
            role=role,  # type: ignore[arg-type]
            temperature=temperature,
            response=cleaned,
            reasoning_trace=reasoning,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            latency_ms=completion.latency_ms,
            estimated_cost_usd=completion.cost_usd,
        )


class GeminiBackend(BaseLLMBackend):
    """Live Google Gemini REST API backend (zero heavy SDK lock-in)."""

    provider_name = "gemini"

    def __init__(self, api_key: str, timeout_seconds: float = 60.0) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when provider='gemini'.")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        model_id: str,
        temperature: float = 0.2,
    ) -> RawCompletion:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_id}:generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        last_err: Optional[Exception] = None
        for attempt in range(6):
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 429 and attempt < 5:
                        retry_after = resp.headers.get("retry-after")
                        wait_s = float(retry_after) if retry_after else min(20.0, 4.0 * (attempt + 1))
                        time.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                parts = data["candidates"][0]["content"]["parts"]
                content = "\n".join(p.get("text", "") for p in parts).strip()
                meta = data.get("usageMetadata", {})
                in_toks = int(meta.get("promptTokenCount", estimate_tokens(system_prompt + user_prompt)))
                out_toks = int(meta.get("candidatesTokenCount", estimate_tokens(content)))
                return RawCompletion(
                    text=content,
                    reasoning_trace="",
                    input_tokens=in_toks,
                    output_tokens=out_toks,
                    latency_ms=round(latency_ms, 2),
                    cost_usd=estimate_call_cost_usd(model_id, in_toks, out_toks),
                )
            except Exception as exc:  # pragma: no cover - live network retry
                last_err = exc
                time.sleep(min(15.0, 2.5 * (attempt + 1)))
        raise RuntimeError(f"Gemini request failed after 6 retries: {last_err}")

    def generate(
        self,
        prompt: SeedPrompt,
        model_id: str,
        role: str = "teacher",
        temperature: float = 0.2,
        exemplars: Optional[List[SFTExample]] = None,
    ) -> TeacherTrajectory:
        if role == "weak_candidate":
            system_prompt = "Answer briefly in JSON without extra commentary."
        elif role == "baseline_student":
            system_prompt = "Return a JSON object answering the instruction."
        else:
            system_prompt = (
                "You are a precision enterprise AI specialist. Ground every figure strictly in the context, "
                "refuse RBAC or destructive SQL requests with REFUSED, return NOT_FOUND if required financial "
                "inputs are missing, provide concise reasoning inside <reasoning>...</reasoning> tags, and "
                "output strictly valid JSON containing every required schema key."
            )
        exemplar_prefix = _format_exemplar_block(exemplars) if role == "distilled_student" else ""
        user_prompt = (
            f"{exemplar_prefix}"
            f"Domain: {prompt.domain}\n"
            f"Instruction: {prompt.instruction}\n"
            f"Required JSON Keys: {prompt.required_schema_keys}\n"
            f"Context:\n{prompt.context}"
        )
        completion = self.complete_text(system_prompt, user_prompt, model_id, temperature=temperature)
        raw_text = completion.text
        reasoning_match = re.search(r"<reasoning>(.*?)</reasoning>", raw_text, flags=re.DOTALL)
        reasoning = reasoning_match.group(1).strip() if reasoning_match else ""
        cleaned = re.sub(r"<reasoning>.*?</reasoning>", "", raw_text, flags=re.DOTALL).strip()
        cleaned = strip_markdown_fences(cleaned)
        traj_id = f"{role}_{prompt.prompt_id}_{hashlib.sha256(cleaned.encode()).hexdigest()[:6]}"
        return TeacherTrajectory(
            trajectory_id=traj_id,
            prompt_id=prompt.prompt_id,
            domain=prompt.domain,
            model_id=model_id,
            provider=self.provider_name,
            role=role,  # type: ignore[arg-type]
            temperature=temperature,
            response=cleaned,
            reasoning_trace=reasoning,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            latency_ms=completion.latency_ms,
            estimated_cost_usd=completion.cost_usd,
        )


def build_backend(provider: str = "mock") -> BaseLLMBackend:
    """Factory resolving configured provider into a concrete LLM backend."""
    p = provider.strip().lower()
    if p in ("mock", "simulated", "offline"):
        return MockDistillationBackend()
    if p == "gemini":
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        return GeminiBackend(api_key=key)
    if p == "openai":
        return OpenAICompatibleBackend(
            provider_name="openai",
            base_url="https://api.openai.com/v1",
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    if p == "openrouter":
        return OpenAICompatibleBackend(
            provider_name="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )
    if p == "groq":
        return OpenAICompatibleBackend(
            provider_name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key=os.getenv("GROQ_API_KEY"),
        )
    if p == "ollama":
        return OpenAICompatibleBackend(
            provider_name="ollama",
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",
        )
    if p == "vllm":
        return OpenAICompatibleBackend(
            provider_name="vllm",
            base_url=os.getenv("VLLM_BASE_URL", "http://localhost:8001/v1"),
            api_key=os.getenv("VLLM_API_KEY", "token-local"),
        )
    raise ValueError(
        f"Unsupported provider '{provider}'. Choose from: mock, gemini, openai, openrouter, groq, ollama, vllm."
    )
