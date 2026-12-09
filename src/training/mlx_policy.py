"""Apple Silicon MLX-LM policy runtime matching `QwenPolicy`'s exact `generate(messages)` contract.

Design goals:
- Enforces Apple Metal GPU execution (`mx.default_device().type == mx.gpu`, no silent CPU fallback).
- Preserves identical `GenerationConfig` (`enable_thinking=False`, `temperature`, `top_p`, `top_k`,
  `min_p`, `max_new_tokens`, `max_context_tokens`), `last_usage`, `last_generation`, and
  `context_limit` / `context_window_cap` semantics as `QwenPolicy`.
- Supports mathematically exact prefix KV-cache reuse across turns via `trim_prompt_cache`
  (verified bit-for-bit identical under greedy decoding), resetting & clearing Metal cache
  automatically when a new episode starts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from training.policy import GenerationConfig


def _normalize_token_ids(encoded: Any) -> list[int]:
    if hasattr(encoded, "input_ids"):
        ids = encoded.input_ids
    elif isinstance(encoded, Mapping) and "input_ids" in encoded:
        ids = encoded["input_ids"]
    else:
        ids = encoded
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


class MLXQwenPolicy:
    """Drop-in local Apple GPU MLX-LM policy for Phase II behavioral evaluation."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        generation: GenerationConfig | None = None,
        enable_prefix_cache: bool = True,
    ) -> None:
        self.model_path = str(model_path)
        self.generation = generation or GenerationConfig()
        self.enable_prefix_cache = bool(enable_prefix_cache)
        self.last_usage: dict[str, int] = {}
        self.last_generation: dict[str, Any] = {}
        self._prompt_cache: Any = None
        self._cached_token_ids: list[int] = []
        self.runtime_metadata: dict[str, Any] = {}
        self._load_runtime()

    def _load_runtime(self) -> None:
        import time
        import mlx.core as mx
        import mlx_lm

        if mx.default_device().type != mx.DeviceType.gpu:
            raise RuntimeError(f"MLXQwenPolicy requires Apple Metal GPU; got {mx.default_device()}")

        t0 = time.monotonic()
        self.model, self._mlx_tokenizer = mlx_lm.load(self.model_path)
        self.tokenizer = getattr(self._mlx_tokenizer, "_tokenizer", self._mlx_tokenizer)
        load_s = round(time.monotonic() - t0, 3)

        conv_id_path = Path(self.model_path) / "mlx_conversion_identity.json"
        conv_identity = (
            json.loads(conv_id_path.read_text(encoding="utf-8"))
            if conv_id_path.is_file()
            else None
        )
        self.runtime_metadata = {
            "backend": "mlx-lm",
            "device": str(mx.default_device()),
            "device_info": mx.device_info(),
            "mlx_version": mx.__version__,
            "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
            "model_load_s": load_s,
            "active_memory_gb_after_load": round(mx.get_active_memory() / 1e9, 3),
            "enable_prefix_cache": self.enable_prefix_cache,
            "conversion_identity": conv_identity,
        }

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def reset_cache(self) -> None:
        import mlx.core as mx

        self._prompt_cache = None
        self._cached_token_ids = []
        mx.clear_cache()

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        if not self.is_loaded:
            raise RuntimeError("MLXQwenPolicy runtime not loaded")

        self.last_usage = {}
        self.last_generation = {}

        encoded = self.tokenizer.apply_chat_template(
            list(messages),
            add_generation_prompt=True,
            tokenize=True,
            **dict(self.generation.chat_template_kwargs),
        )
        prompt_ids = _normalize_token_ids(encoded)
        prompt_length = len(prompt_ids)
        remaining = self.generation.max_context_tokens - prompt_length
        effective = max(0, min(self.generation.max_new_tokens, remaining))

        self.last_generation = {
            "input_tokens_before_generation": prompt_length,
            "configured_max_new_tokens": self.generation.max_new_tokens,
            "effective_max_new_tokens": effective,
            "remaining_context_tokens": remaining,
            "context_budget_reduced": effective < self.generation.max_new_tokens,
            "generated_tokens": 0,
            "eos_reached": False,
            "context_window_cap": False,
            "normal_generation_cap": False,
            "context_limit": remaining <= 0,
            "model_called": remaining > 0,
            "token_ids": [],
            "raw_text": "",
            "ended_with_eos": False,
            "enable_thinking": False,
            "backend": "mlx-lm",
        }
        if remaining <= 0:
            self.last_usage = {"input_tokens": prompt_length, "generated_tokens": 0}
            return ""

        if self.generation.do_sample:
            sampler = make_sampler(
                temp=float(self.generation.temperature),
                top_p=float(self.generation.top_p),
                min_p=float(self.generation.min_p or 0.0),
                top_k=int(self.generation.top_k or 0),
            )
        else:
            sampler = make_sampler(temp=0.0)

        reused_tokens = 0
        feed_ids = prompt_ids
        active_cache = None
        if self.enable_prefix_cache:
            if self._prompt_cache is not None and self._cached_token_ids:
                common = 0
                for a, b in zip(self._cached_token_ids, prompt_ids):
                    if a != b:
                        break
                    common += 1
                # Must leave at least 1 token to feed into stream_generate
                common = min(common, len(prompt_ids) - 1)
                if common > 0 and self._prompt_cache[0].offset >= common:
                    trim_n = self._prompt_cache[0].offset - common
                    if trim_n > 0:
                        trim_prompt_cache(self._prompt_cache, trim_n)
                    reused_tokens = common
                    feed_ids = prompt_ids[common:]
                    active_cache = self._prompt_cache
                else:
                    # New episode or diverged conversation: clear Metal cache cleanly
                    self._prompt_cache = None
                    self._cached_token_ids = []
                    mx.clear_cache()
            if active_cache is None:
                active_cache = make_prompt_cache(self.model)
                self._prompt_cache = active_cache

        token_ids: list[int] = []
        last_resp = None
        for resp in stream_generate(
            self.model,
            self._mlx_tokenizer,
            prompt=feed_ids,
            max_tokens=effective,
            sampler=sampler,
            prompt_cache=active_cache,
        ):
            token_ids.append(int(resp.token))
            last_resp = resp

        if self.enable_prefix_cache:
            self._cached_token_ids = list(prompt_ids) + list(token_ids)

        ended_with_eos = bool(last_resp is not None and last_resp.finish_reason == "stop")
        context_cap = (
            effective < self.generation.max_new_tokens
            and len(token_ids) >= effective
            and not ended_with_eos
        )
        self.last_usage = {"input_tokens": prompt_length, "generated_tokens": len(token_ids)}
        eos_val = getattr(self.tokenizer, "eos_token_id", None)
        eos_ids = eos_val if isinstance(eos_val, list) else [eos_val] if eos_val is not None else []
        self.last_generation.update(
            token_ids=token_ids,
            raw_text=str(self.tokenizer.decode(token_ids, skip_special_tokens=False)),
            eos_token_ids=eos_ids,
            ended_with_eos=ended_with_eos,
            eos_reached=ended_with_eos,
            generated_tokens=len(token_ids),
            context_window_cap=context_cap,
            context_limit=context_cap,
            normal_generation_cap=(
                effective == self.generation.max_new_tokens
                and len(token_ids) >= effective
                and not ended_with_eos
            ),
            prompt_tps=round(float(last_resp.prompt_tps), 2) if last_resp else None,
            generation_tps=round(float(last_resp.generation_tps), 2) if last_resp else None,
            peak_memory_gb=round(float(last_resp.peak_memory), 3) if last_resp else None,
            kv_cache_reused_tokens=reused_tokens,
            kv_cache_prefill_tokens=len(feed_ids),
        )
        return str(self.tokenizer.decode(token_ids, skip_special_tokens=True)).strip()
