"""T-010 强模型参考：通过 vLLM 的 OpenAI 兼容接口生成，接口与 QwenPolicy 相同（generate(messages) -> str）。

只用于零样本参考评测，不参与训练。生成参数沿用正式评测合同（GenerationConfig），
上下文预算与 QwenPolicy 相同：先用服务端 /tokenize 按同一个 chat template 数出输入长度，
max_tokens 取 min(max_new_tokens, max_context_tokens - 输入长度)，剩余 ≤ 0 时不调用模型。
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

from training.policy import GenerationConfig


class OpenAICompatPolicy:
    tokenizer = None  # 本地不加载分词器；eval 的 prompt_profile 因此记为 None

    def __init__(self, endpoint: str, served_model: str, generation: GenerationConfig,
                 *, client: Any = None, retries: int = 3) -> None:
        import httpx
        self.endpoint = endpoint.rstrip("/")
        self.served_model = served_model
        self.generation = generation
        self.retries = retries
        self.client = client or httpx.Client(timeout=httpx.Timeout(600.0, connect=15.0))
        self.last_usage: dict[str, int] = {}
        self.last_generation: dict[str, Any] = {}

    def _post(self, path: str, payload: dict) -> dict:
        import httpx
        for attempt in range(self.retries + 1):
            try:
                response = self.client.post(self.endpoint + path, json=payload)
                if response.status_code < 500:
                    response.raise_for_status()
                    return response.json()
            except httpx.TransportError:
                if attempt == self.retries:
                    raise
            time.sleep(2 ** attempt)
        response.raise_for_status()
        return response.json()

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        g = self.generation
        kwargs = dict(g.chat_template_kwargs)
        prompt_length = int(self._post("/tokenize", {
            "model": self.served_model, "messages": list(messages), "add_generation_prompt": True,
            "chat_template_kwargs": kwargs})["count"])
        remaining = g.max_context_tokens - prompt_length
        effective = max(0, min(g.max_new_tokens, remaining))
        self.last_generation = {
            "input_tokens_before_generation": prompt_length, "configured_max_new_tokens": g.max_new_tokens,
            "effective_max_new_tokens": effective, "remaining_context_tokens": remaining,
            "context_budget_reduced": effective < g.max_new_tokens, "generated_tokens": 0,
            "eos_reached": False, "context_window_cap": False, "normal_generation_cap": False,
            "context_limit": remaining <= 0, "model_called": remaining > 0,
            "token_ids": [], "raw_text": "", "ended_with_eos": False, "enable_thinking": False,
        }
        self.last_usage = {"input_tokens": prompt_length, "generated_tokens": 0}
        if remaining <= 0:
            return ""
        payload = {"model": self.served_model, "messages": list(messages), "max_tokens": effective,
                   "chat_template_kwargs": kwargs}
        if g.do_sample:
            payload.update(temperature=g.temperature, top_p=g.top_p)
            payload.update({k: getattr(g, k) for k in ("top_k", "min_p") if getattr(g, k) is not None})
        else:
            payload["temperature"] = 0.0
        data = self._post("/v1/chat/completions", payload)
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        generated = int(data["usage"]["completion_tokens"])
        ended = choice.get("finish_reason") == "stop"
        capped = not ended and generated >= effective
        self.last_usage = {"input_tokens": prompt_length, "generated_tokens": generated}
        self.last_generation.update(
            raw_text=text, generated_tokens=generated, ended_with_eos=ended, eos_reached=ended,
            context_window_cap=capped and effective < g.max_new_tokens,
            context_limit=capped and effective < g.max_new_tokens,
            normal_generation_cap=capped and effective == g.max_new_tokens,
            finish_reason=choice.get("finish_reason"))
        return text.strip()
