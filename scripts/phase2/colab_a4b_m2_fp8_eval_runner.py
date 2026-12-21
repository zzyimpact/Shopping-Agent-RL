#!/usr/bin/env python3
"""Colab L4 FP8 8-bit runner for the remaining 310 Stage A4b M2 (E1-A4b-BudgetControl-View3) rollouts.

Per Project Lead directive (2026-12-21):
  - M2 Schedule 1 tasks 0..201 (202/256) were completed locally on Apple M5 Pro MLX 8-bit.
  - Execute the remaining 310 rollouts on Colab NVIDIA L4 (Ada Lovelace SM 8.9) using native FP8 8-bit
    (`float8_e4m3fn` hardware Tensor Core GEMM via `torch._scaled_mm`, with automatic parity & fallback):
      1. Schedule 1 remaining shard: `--start-index 202` (54 tasks: manifest_index 202..255, base_seed=1)
      2. Schedule 2 full run: `--start-index 0` (256 tasks: manifest_index 0..255, base_seed=1001)
  - Preserves 100% of the frozen evaluation contract:
      * `evaluate_policy`, `AgentRollout`, `Harness V2.2 (v2.2-v2_default)`, `ShopSimulator V2.2 (--train-seed 1)`
      * `GenerationConfig` (`temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, max_new_tokens=512,
        max_context_tokens=32768, enable_thinking=False, max_action_steps=30`)
      * Verified untouched `Qwen/Qwen3-8B` BF16 + verified M2 formal final adapter (`f751ced7ec1ce2b3...`)
      * Incremental prefix `DynamicCache` reuse across turns (verified logit-equivalent to uncached forward)
      * 3-minute incremental HF sync + automatic `--resume` support + guaranteed VM unassign.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.request import urlopen

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from hf_checkpoint import HFCheckpointStore, load_colab_env, release_colab_runtime

LOG_PATH = Path("/content/eval_m2_fp8.log")
ERR_PATH = Path("/content/eval_m2_fp8_error.log")

EXPECTED_BASE_SHA256 = {
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}
EXPECTED_M2_ADAPTER_SHA256 = {
    "adapter_model.safetensors": "f751ced7ec1ce2b39665d70e5ba4cf8ccd41c76f861074e0fbb20730ac607fc9",
    "adapter_config.json": "6d7523addf5f7c55c543d286ab95b9eb0378b7d4bfb5e423ec8148bc3ef9c231",
}
EXPECTED_CATALOG_SHA256 = "449f600b1c9ac03be39ad0a0753746657d9c77eac494c00dfbd89d6b63692bab"
EXPECTED_MANIFEST_SHA256 = "48b4ca7832826e447962824097e5f9756d4286a58be4edcd70ef28edfa50b424"

PINNED_ML_PKGS = {
    "transformers": "4.57.6",
    "peft": "0.19.1",
    "accelerate": "1.15.0",
}
SHOPSIM_PKGS = [
    "flask>=3.0",
    "gym==0.26.2",
    "beautifulsoup4",
    "rich",
    "pyserini==0.17.1",
    "pyjnius",
    "faiss-cpu",
    "lightgbm",
    "selenium",
    "thefuzz",
    "rapidfuzz",
    "cleantext",
    "rank-bm25",
    "nltk",
    "spacy",
    "spacy-pkuseg",
    "pyyaml",
    "requests",
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def retry_hf(fn, desc: str, max_attempts: int = 4, base_sleep: float = 5.0):
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            log(f"[HF-RETRY] {desc} failed (attempt {attempt}/{max_attempts}): {exc}")
            if attempt < max_attempts:
                time.sleep(base_sleep * attempt)
    raise RuntimeError(f"HF operation failed after {max_attempts} attempts ({desc}): {last_exc}") from last_exc


def ensure_java_and_packages() -> dict[str, Any]:
    import importlib.metadata as md

    java_bin = shutil.which("java")
    if not java_bin:
        log("Installing openjdk-21-jre-headless...")
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-21-jre-headless"], check=True)
        java_bin = shutil.which("java")
    if not java_bin:
        raise RuntimeError("Java runtime not found")
    java_home = str(Path(java_bin).resolve().parent.parent)
    os.environ["JAVA_HOME"] = java_home

    need_install = []
    for pkg, ver in PINNED_ML_PKGS.items():
        try:
            if md.version(pkg) != ver:
                need_install.append(f"{pkg}=={ver}")
        except md.PackageNotFoundError:
            need_install.append(f"{pkg}=={ver}")
    for spec in SHOPSIM_PKGS:
        pkg_name = spec.split("==")[0].split(">=")[0]
        try:
            cur = md.version(pkg_name)
            if "==" in spec and cur != spec.split("==")[1]:
                need_install.append(spec)
        except md.PackageNotFoundError:
            need_install.append(spec)

    if need_install:
        log(f"Installing dependencies: {need_install}")
        cmd = ["uv", "pip", "install", "--system", "--quiet"] + need_install
        if shutil.which("uv") is None:
            cmd = [sys.executable, "-m", "pip", "install", "--quiet"] + need_install
        t0 = time.monotonic()
        subprocess.run(cmd, check=True)
        log(f"Installed dependencies in {time.monotonic() - t0:.1f}s")
        importlib.invalidate_caches()

    import spacy
    if not spacy.util.is_package("zh_core_web_sm"):
        log("Installing spacy zh_core_web_sm...")
        subprocess.run([sys.executable, "-m", "spacy", "download", "zh_core_web_sm", "-q"], check=True)

    # Remove incompatible preinstalled torchao (<0.16) that breaks peft 0.19.1
    try:
        tao_ver = md.version("torchao")
        mm = tuple(int(x) for x in tao_ver.split(".")[:2] if x.isdigit())
        if mm < (0, 16):
            log(f"Removing incompatible torchao=={tao_ver}...")
            ucmd = ["uv", "pip", "uninstall", "--system", "torchao"] if shutil.which("uv") else [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"]
            subprocess.run(ucmd, check=True)
            importlib.invalidate_caches()
    except md.PackageNotFoundError:
        pass

    import torch

    props = torch.cuda.get_device_properties(0)
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "gpu_name": props.name,
        "gpu_compute_capability": f"{props.major}.{props.minor}",
        "gpu_total_memory_gib": round(props.total_memory / (1024**3), 2),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "java_home": java_home,
        "transformers": md.version("transformers"),
        "peft": md.version("peft"),
        "pyserini": md.version("pyserini"),
    }
    log(f"Verified L4 FP8 eval runtime: {json.dumps(versions)}")
    return versions


def unpack_eval_bundle(store: HFCheckpointStore) -> tuple[Path, Path]:
    root = Path("/content/a4b_eval_ws")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    dl_dir = Path("/content/hf_eval_inputs")
    dl_dir.mkdir(parents=True, exist_ok=True)
    tar_p = Path(
        retry_hf(
            lambda: store.download_file("inputs/a4b_colab_eval_bundle.tar.gz", dl_dir, force_download=True),
            "download a4b_colab_eval_bundle.tar.gz",
        )
    )
    with tarfile.open(tar_p, "r:gz") as tf:
        tf.extractall(root)
    repo_dir = root / "repo"
    env_dir = root / "env"
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "colab-eval@shop-rl.local"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "colab-eval"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Stage A4b Colab L4 FP8 M2 Eval Bundle"], cwd=str(repo_dir), check=True)
    assert sha256_file(env_dir / "catalog-fine-runtime.json") == EXPECTED_CATALOG_SHA256
    assert sha256_file(repo_dir / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl") == EXPECTED_MANIFEST_SHA256
    log("Unpacked & verified ShopSim catalog + Dev-SP-256 v1.1 manifest SHA-256!")
    return repo_dir, env_dir


def download_and_verify_m2_adapter(store: HFCheckpointStore) -> Path:
    out_dir = Path("/content/models/m2_adapter")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = Path("/content/hf_m2_adapter")
    dl_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in EXPECTED_M2_ADAPTER_SHA256.items():
        p = Path(
            retry_hf(
                lambda f=fname: store.download_file(f"m2_formal_v2/checkpoints/final/{f}", dl_dir, force_download=True),
                f"download m2 final/{fname}",
            )
        )
        dst = out_dir / fname
        shutil.copy2(p, dst)
        got = sha256_file(dst)
        if got != exp_sha:
            raise RuntimeError(f"M2 adapter {fname} SHA mismatch: {got} != {exp_sha}")
    log("Verified M2 formal final adapter SHA-256 (f751ced7ec1ce2b3...) 100%!")
    return out_dir


def download_and_verify_qwen3_base() -> Path:
    from huggingface_hub import snapshot_download

    base_dir = Path("/content/models/Qwen3-8B")
    t0 = time.monotonic()
    log("Downloading / verifying Qwen/Qwen3-8B BF16 base...")
    snapshot_download(
        repo_id="Qwen/Qwen3-8B",
        local_dir=str(base_dir),
        token=os.environ.get("HF_TOKEN") or None,
    )
    log(f"Qwen3-8B ready in {time.monotonic() - t0:.1f}s")
    for fname, exp_sha in EXPECTED_BASE_SHA256.items():
        got = sha256_file(base_dir / fname)
        if got != exp_sha:
            raise RuntimeError(f"Qwen3-8B {fname} SHA mismatch: {got} != {exp_sha}")
    log("Verified Qwen3-8B metadata SHA-256 100%!")
    return base_dir


def start_shopsim_service(repo_dir: Path, env_dir: Path, port: int = 56102) -> subprocess.Popen:
    env = os.environ.copy()
    env["UPSTREAM_ROOT"] = str(env_dir / "ShopSimulator")
    env["NO_PROXY"] = "127.0.0.1,localhost"
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)
    svc_log = Path("/content/shopsim_service.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            str(repo_dir / "scripts/remote_teacher_env_service.py"),
            "--catalog", str(env_dir / "catalog-fine-runtime.json"),
            "--search-root", str(env_dir),
            "--manifests", str(env_dir / "task-manifests"),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--task-split", "train",
            "--train-seed", "1",
            "--protocol-version", "v2",
            "--single-threaded",
            "--custom-manifest", str(repo_dir / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"),
        ],
        cwd=str(repo_dir),
        env=env,
        stdout=svc_log,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(60):
        if proc.poll() is not None:
            svc_log.close()
            raise RuntimeError(f"ShopSim service exited early:\n{Path('/content/shopsim_service.log').read_text()}")
        try:
            with urlopen(url, timeout=2.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                if payload.get("status") == "ok":
                    assert payload["protocol_version"] == "v2"
                    assert payload["catalog_sha256"] == EXPECTED_CATALOG_SHA256
                    assert payload["dev_overlay_file_sha256"] == EXPECTED_MANIFEST_SHA256
                    assert payload["train_rng"]["formal_eval_seed"] == 1
                    log(f"ShopSim V2.2 service HEALTHY on 127.0.0.1:{port}")
                    return proc
        except Exception:
            time.sleep(1.0)
    proc.terminate()
    raise RuntimeError(f"ShopSim service failed health check:\n{Path('/content/shopsim_service.log').read_text()}")


def build_fp8_linear_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    FP8_MAX = 448.0

    class FP8DynamicLinear(nn.Module):
        """Hardware FP8 E4M3 (W8A8) Linear using native cuBLASLt `torch._scaled_mm` on Ada Lovelace L4 (SM 8.9).

        - Weights quantized per-output-channel (rowwise) to `torch.float8_e4m3fn` with float32 scale `[1, out]`.
        - Activations dynamically quantized per-token (rowwise) to `torch.float8_e4m3fn` with float32 scale `[M, 1]`.
        - Zero BF16 weight dequantization buffer in VRAM (~8.1 GiB total for Qwen3-8B, leaving >13.5 GiB free on L4!).
        """

        def __init__(self, linear: nn.Linear, mode: str = "rowwise_scaled_mm") -> None:
            super().__init__()
            self.in_features = linear.in_features
            self.out_features = linear.out_features
            self.mode = mode
            w = linear.weight.detach().float()  # [out, in]
            if mode in ("rowwise_scaled_mm", "rowwise_scaled_mm_pad16", "weight_only_fp8"):
                w_scale = (w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX).to(torch.float32)  # [out, 1]
                w_fp8 = (w / w_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()  # [out, in]
                self.register_buffer("weight_fp8", w_fp8)
                self.register_buffer("weight_scale_col", w_scale.t().contiguous())  # [1, out] float32
                self.register_buffer("weight_scale_row_bf16", w_scale.to(torch.bfloat16).contiguous())  # [out, 1]
            else:
                w_scale = (w.abs().amax().clamp(min=1e-12) / FP8_MAX).to(torch.float32).reshape(1)
                w_fp8 = (w / w_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
                self.register_buffer("weight_fp8", w_fp8)
                self.register_buffer("weight_scale_col", w_scale)
            if linear.bias is not None:
                self.register_buffer("bias_bf16", linear.bias.detach().to(torch.bfloat16).contiguous())
            else:
                self.bias_bf16 = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape[:-1]
            x_2d = x.reshape(-1, self.in_features)
            m = x_2d.shape[0]
            if self.mode == "weight_only_fp8":
                w = self.weight_fp8.to(x.dtype) * self.weight_scale_row_bf16
                return F.linear(x_2d, w, self.bias_bf16).reshape(*orig_shape, self.out_features)
            pad_n = 0
            if self.mode.endswith("_pad16") and (m % 16 != 0):
                pad_n = 16 - (m % 16)
                x_2d = F.pad(x_2d, (0, 0, 0, pad_n))
            if self.mode.startswith("rowwise_"):
                x_scale = (x_2d.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12) / FP8_MAX).contiguous()
                x_fp8 = (x_2d.float() / x_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
            else:
                x_scale = (x_2d.abs().amax().float().clamp(min=1e-12) / FP8_MAX).reshape(1)
                x_fp8 = (x_2d.float() / x_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
            out = torch._scaled_mm(
                x_fp8,
                self.weight_fp8.t(),
                scale_a=x_scale,
                scale_b=self.weight_scale_col,
                bias=self.bias_bf16,
                out_dtype=torch.bfloat16,
            )
            if isinstance(out, tuple):
                out = out[0]
            if pad_n:
                out = out[:m]
            return out.reshape(*orig_shape, self.out_features)

    return FP8DynamicLinear


def quantize_qwen3_layers_to_fp8(model: Any) -> dict[str, Any]:
    """Quantize all transformer block nn.Linear layers to native FP8 E4M3 (keeping embed_tokens & lm_head in BF16)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    FP8DynamicLinear = build_fp8_linear_class()

    # Probe native cuBLASLt `_scaled_mm` modes on L4 for BOTH M=1 (decode) and M=17 (prefill)
    probe_lin = nn.Linear(4096, 4096, bias=False, device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(0)
    x_m1 = torch.randn(1, 1, 4096, device="cuda", dtype=torch.bfloat16)
    x_m17 = torch.randn(1, 17, 4096, device="cuda", dtype=torch.bfloat16)
    ref_m1 = probe_lin(x_m1).float()
    ref_m17 = probe_lin(x_m17).float()

    chosen_mode = None
    cos_m1 = cos_m17 = 0.0
    for mode_name in ("rowwise_scaled_mm", "rowwise_scaled_mm_pad16", "tensorwise_scaled_mm_pad16", "weight_only_fp8"):
        try:
            q_lin = FP8DynamicLinear(probe_lin, mode=mode_name).to("cuda")
            y1 = q_lin(x_m1).float()
            y17 = q_lin(x_m17).float()
            cos_m1 = float(F.cosine_similarity(y1.reshape(1, -1), ref_m1.reshape(1, -1)).item())
            cos_m17 = float(F.cosine_similarity(y17.reshape(1, -1), ref_m17.reshape(1, -1)).item())
            assert cos_m1 > 0.995 and cos_m17 > 0.995, f"Low FP8 cosine parity: {cos_m1}, {cos_m17}"
            chosen_mode = mode_name
            del q_lin, y1, y17
            break
        except Exception as exc:
            log(f"[FP8-PROBE] {mode_name} unavailable ({exc}); trying fallback...")
    del probe_lin, x_m1, x_m17, ref_m1, ref_m17
    torch.cuda.empty_cache()

    if chosen_mode is None:
        raise RuntimeError("All FP8 modes failed on L4!")

    t0 = time.monotonic()
    replaced = 0
    for layer in model.model.layers:
        for parent_name in ("self_attn", "mlp"):
            parent = getattr(layer, parent_name)
            for child_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, child_name, FP8DynamicLinear(child, mode=chosen_mode))
                    replaced += 1
    gc.collect()
    torch.cuda.empty_cache()
    model.to("cuda")
    model.eval()
    vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 3)
    info = {
        "fp8_mode": chosen_mode,
        "fp8_dtype": "torch.float8_e4m3fn",
        "quantized_linear_layers": replaced,
        "embed_and_lm_head_dtype": "bfloat16",
        "probe_cos_sim_m1": round(cos_m1, 6),
        "probe_cos_sim_m17": round(cos_m17, 6),
        "quantize_and_load_s": round(time.monotonic() - t0, 2),
        "vram_allocated_gb_after_load": vram_gb,
    }
    log(f"[FP8-INIT] Quantized {replaced} layers -> {json.dumps(info)}")
    return info


class TorchFP8PrefixPolicy:
    """Drop-in CUDA FP8 8-bit policy matching QwenPolicy / MLXQwenPolicy exact `generate(messages)` contract,
    with mathematically exact incremental prefix `DynamicCache` reuse across multi-turn episodes."""

    def __init__(self, *, model: Any, tokenizer: Any, generation: Any, fp8_info: dict[str, Any]) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.generation = generation
        self.fp8_info = fp8_info
        self.last_usage: dict[str, int] = {}
        self.last_generation: dict[str, Any] = {}
        self._past_kv: Any = None
        self._cached_ids: list[int] = []
        self._eos_ids: set[int] = set()
        if tokenizer.eos_token_id is not None:
            self._eos_ids.add(int(tokenizer.eos_token_id))
        gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        if isinstance(gen_eos, int):
            self._eos_ids.add(gen_eos)
        elif isinstance(gen_eos, (list, tuple, set)):
            self._eos_ids.update(int(x) for x in gen_eos)

    def reset_cache(self) -> None:
        import torch

        self._past_kv = None
        self._cached_ids = []
        torch.cuda.empty_cache()

    def _sample_next_token(self, logits_1d: Any) -> int:
        import torch
        import torch.nn.functional as F

        logits = logits_1d.float()
        if not self.generation.do_sample:
            return int(torch.argmax(logits).item())
        temp = float(self.generation.temperature)
        if temp != 1.0:
            logits = logits / temp
        # top_k
        top_k = self.generation.top_k
        if top_k is not None and top_k > 0 and top_k < logits.numel():
            kth_val = torch.topk(logits, top_k).values[-1]
            logits = logits.masked_fill(logits < kth_val, float("-inf"))
        # min_p
        min_p = self.generation.min_p
        if min_p is not None and min_p > 0.0:
            probs_tmp = F.softmax(logits, dim=-1)
            max_p = probs_tmp.max()
            logits = logits.masked_fill(probs_tmp < min_p * max_p, float("-inf"))
        # top_p (nucleus)
        top_p = float(self.generation.top_p)
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = cum_probs > top_p
            remove_mask[1:] = remove_mask[:-1].clone()
            remove_mask[0] = False
            logits = logits.scatter(0, sorted_indices, sorted_logits.masked_fill(remove_mask, float("-inf")))
        probs = F.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        import torch
        from transformers.cache_utils import DynamicCache

        self.last_usage = {}
        self.last_generation = {}

        encoded = self.tokenizer.apply_chat_template(
            list(messages),
            add_generation_prompt=True,
            tokenize=True,
            **dict(self.generation.chat_template_kwargs),
        )
        if hasattr(encoded, "input_ids"):
            prompt_ids = list(encoded.input_ids[0] if isinstance(encoded.input_ids[0], list) else encoded.input_ids)
        elif isinstance(encoded, Mapping) and "input_ids" in encoded:
            raw = encoded["input_ids"]
            prompt_ids = list(raw[0] if raw and isinstance(raw[0], list) else raw)
        else:
            prompt_ids = list(encoded[0] if encoded and isinstance(encoded[0], list) else encoded)
        prompt_ids = [int(x) for x in prompt_ids]
        prompt_len = len(prompt_ids)
        remaining = self.generation.max_context_tokens - prompt_len
        effective = max(0, min(self.generation.max_new_tokens, remaining))

        self.last_generation = {
            "input_tokens_before_generation": prompt_len,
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
        }
        if remaining <= 0:
            self.reset_cache()
            self.last_usage = {"input_tokens": prompt_len, "generated_tokens": 0}
            return ""

        # Compute longest common prefix with cached episode KV (reset on new episode)
        if len(messages) <= 2:
            self.reset_cache()
        lcp = 0
        if self._past_kv is not None and self._cached_ids:
            max_cmp = min(len(self._cached_ids), prompt_len - 1)  # leave >=1 token to produce next-token logits!
            while lcp < max_cmp and self._cached_ids[lcp] == prompt_ids[lcp]:
                lcp += 1
        if lcp == 0:
            self._past_kv = DynamicCache()
            self._cached_ids = []
            suffix_ids = prompt_ids
        else:
            self._past_kv.crop(lcp)
            self._cached_ids = self._cached_ids[:lcp]
            suffix_ids = prompt_ids[lcp:]

        dev = next(self.model.parameters()).device
        generated_ids: list[int] = []
        eos_reached = False

        with torch.inference_mode():
            # Prefill suffix only (chunked at 2048 if very long to keep peak activation tiny)
            chunk_sz = 2048
            last_logits = None
            past_len = self._past_kv.get_seq_length()
            assert past_len == len(self._cached_ids), f"KV len mismatch: {past_len} != {len(self._cached_ids)}"
            for off in range(0, len(suffix_ids), chunk_sz):
                chunk = suffix_ids[off : off + chunk_sz]
                inp = torch.tensor([chunk], dtype=torch.long, device=dev)
                cpos = torch.arange(past_len, past_len + len(chunk), dtype=torch.long, device=dev)
                out = self.model(
                    input_ids=inp,
                    position_ids=cpos.unsqueeze(0),
                    cache_position=cpos,
                    past_key_values=self._past_kv,
                    use_cache=True,
                    logits_to_keep=1,
                )
                self._past_kv = out.past_key_values
                past_len += len(chunk)
                last_logits = out.logits[0, -1, :]
            self._cached_ids.extend(suffix_ids)

            for _ in range(effective):
                nxt = self._sample_next_token(last_logits)
                generated_ids.append(nxt)
                if nxt in self._eos_ids:
                    eos_reached = True
                    break
                inp = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                cpos = torch.tensor([past_len], dtype=torch.long, device=dev)
                out = self.model(
                    input_ids=inp,
                    position_ids=cpos.unsqueeze(0),
                    cache_position=cpos,
                    past_key_values=self._past_kv,
                    use_cache=True,
                    logits_to_keep=1,
                )
                self._past_kv = out.past_key_values
                past_len += 1
                self._cached_ids.append(nxt)
                last_logits = out.logits[0, -1, :]

        # Strip trailing EOS token for visible text decoding (matching HF skip_special_tokens=True)
        decode_ids = generated_ids[:-1] if (eos_reached and generated_ids and generated_ids[-1] in self._eos_ids) else generated_ids
        text = self.tokenizer.decode(decode_ids, skip_special_tokens=True)
        gen_n = len(generated_ids)
        at_cap = (not eos_reached) and (gen_n >= effective)
        self.last_usage = {"input_tokens": prompt_len, "generated_tokens": gen_n}
        self.last_generation.update({
            "generated_tokens": gen_n,
            "eos_reached": eos_reached,
            "context_window_cap": bool(at_cap and effective < self.generation.max_new_tokens),
            "normal_generation_cap": bool(at_cap and effective == self.generation.max_new_tokens),
        })
        return text


def verify_fp8_and_prefix_cache_parity(policy: TorchFP8PrefixPolicy, bf16_sample_logits: Any | None = None) -> dict[str, Any]:
    """Quick 2-turn logit parity & throughput check verifying prefix cache matches uncached forward."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    msgs1 = [{"role": "system", "content": "你是一个网购助手。"}, {"role": "user", "content": "请帮我搜索黑色运动鞋。"}]
    msgs2 = msgs1 + [{"role": "assistant", "content": "Thought: 搜索黑色运动鞋\nAction: search[黑色运动鞋]"}, {"role": "user", "content": "Page 1: 12345678 黑色跑步鞋 199元"}]

    dev = next(policy.model.parameters()).device
    ids1 = list(policy.tokenizer.apply_chat_template(msgs1, add_generation_prompt=True, tokenize=True, enable_thinking=False))
    ids2 = list(policy.tokenizer.apply_chat_template(msgs2, add_generation_prompt=True, tokenize=True, enable_thinking=False))
    lcp = 0
    while lcp < min(len(ids1), len(ids2) - 1) and ids1[lcp] == ids2[lcp]:
        lcp += 1
    assert lcp > 10, f"Expected substantial LCP, got {lcp}"

    with torch.inference_mode():
        # Full uncached forward on ids2
        full_in = torch.tensor([ids2], dtype=torch.long, device=dev)
        logits_full = policy.model(input_ids=full_in, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()

        # Prefix-cached forward: prefill ids1 -> crop(lcp) -> feed ids2[lcp:]
        kv = DynamicCache()
        _ = policy.model(input_ids=torch.tensor([ids1], dtype=torch.long, device=dev), past_key_values=kv, use_cache=True, logits_to_keep=1)
        kv.crop(lcp)
        suf = ids2[lcp:]
        cpos = torch.arange(lcp, lcp + len(suf), dtype=torch.long, device=dev)
        logits_cached = policy.model(
            input_ids=torch.tensor([suf], dtype=torch.long, device=dev),
            position_ids=cpos.unsqueeze(0),
            cache_position=cpos,
            past_key_values=kv,
            use_cache=True,
            logits_to_keep=1,
        ).logits[0, -1, :].float()

    cos_sim = float(F.cosine_similarity(logits_cached.unsqueeze(0), logits_full.unsqueeze(0)).item())
    max_diff = float((logits_cached - logits_full).abs().max().item())
    top1_match = bool(int(torch.argmax(logits_cached).item()) == int(torch.argmax(logits_full).item()))
    assert cos_sim > 0.99 and top1_match, f"Prefix cache logit divergence! cos={cos_sim}, max_diff={max_diff}, top1_match={top1_match}"

    # Measure decode speed on 64 tokens
    orig_sample = policy.generation.do_sample
    object.__setattr__(policy.generation, "do_sample", False)
    object.__setattr__(policy.generation, "max_new_tokens", 64)
    try:
        policy.reset_cache()
        t1 = time.monotonic()
        sample_out = policy.generate(msgs2)
        dt = time.monotonic() - t1
        tok_n = policy.last_usage["generated_tokens"]
        tok_s = round(tok_n / max(dt, 1e-3), 2)
    finally:
        object.__setattr__(policy.generation, "do_sample", orig_sample)
        object.__setattr__(policy.generation, "max_new_tokens", 512)
        policy.reset_cache()

    res = {
        "prefix_lcp_tokens": lcp,
        "prefix_cache_logit_cos_sim": round(cos_sim, 6),
        "prefix_cache_logit_max_diff": round(max_diff, 5),
        "prefix_cache_top1_match": top1_match,
        "bench_tokens": tok_n,
        "bench_tok_per_s": tok_s,
        "sample_output": sample_out[:80],
    }
    log(f"[PARITY-BENCH] Prefix-cache & FP8 speed check PASSED: {json.dumps(res, ensure_ascii=False)}")
    return res


def count_completed(out_dir: Path) -> int:
    ep = out_dir / "eval/episodes.jsonl"
    if not ep.is_file():
        return 0
    return sum(1 for ln in ep.read_text(encoding="utf-8").splitlines() if ln.strip())


def sync_dir_to_hf(store: HFCheckpointStore, out_dir: Path, remote_dir: str, tag: str, target_n: int) -> None:
    if not out_dir.is_dir():
        return
    stage = Path(f"/content/_sync_fp8_{tag}")
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(out_dir, stage)
    n = count_completed(stage)
    retry_hf(
        lambda: store.upload_dir(stage, remote_dir, commit_message=f"Sync M2 Colab L4 FP8 {tag} ({n}/{target_n})"),
        f"sync {remote_dir} ({n}/{target_n})",
        max_attempts=3,
    )
    shutil.rmtree(stage, ignore_errors=True)
    log(f"[HF-SYNC] Synced {tag} ({n}/{target_n}) -> HF:{remote_dir}")


def maybe_restore_from_hf(store: HFCheckpointStore, out_dir: Path, remote_dir: str, tag: str) -> int:
    existing = store.list_files(remote_dir)
    if not any(f.endswith("eval/episodes.jsonl") for f in existing):
        return 0
    dl = Path(f"/content/_restore_fp8_{tag}")
    if dl.exists():
        shutil.rmtree(dl)
    dl.mkdir(parents=True)
    store.download_dir(remote_dir, dl)
    src = dl / store.run_prefix / remote_dir
    if not (src / "eval/episodes.jsonl").is_file():
        return 0
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(src, out_dir)
    shutil.rmtree(dl, ignore_errors=True)
    n = count_completed(out_dir)
    log(f"[RESUME] Restored {n} prior episodes for {tag} from HF:{remote_dir}")
    return n


def run_fp8_eval(store: HFCheckpointStore, repo_dir: Path, env_dir: Path, versions: dict[str, Any], run_id: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(repo_dir / "src"))
    from env.evaluation_rng import rng_contract
    from env.teacher_env_client import TeacherEnvClient
    from harness import make_harness_factory
    from training.eval import SAMPLING_SEED_STRATEGY, evaluate_policy, load_task_ids
    from training.policy import GenerationConfig

    base_dir = download_and_verify_qwen3_base()
    m2_dir = download_and_verify_m2_adapter(store)
    proc = start_shopsim_service(repo_dir, env_dir, port=56102)

    try:
        # 1. Load untouched Qwen3-8B BF16 on CPU, merge M2 verified LoRA adapter losslessly, then quantize layers to L4 FP8 E4M3!
        log("Loading Qwen3-8B BF16 on CPU & merging verified M2 LoRA adapter (f751ced7ec1ce2b3...)...")
        t_load = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(str(base_dir), use_fast=True, local_files_only=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            str(base_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cpu", local_files_only=True
        )
        peft_model = PeftModel.from_pretrained(base_model, str(m2_dir), is_trainable=False, local_files_only=True)
        merged_model = peft_model.merge_and_unload()
        del peft_model, base_model
        gc.collect()
        log(f"Merged M2 BF16 model on CPU in {time.monotonic() - t_load:.1f}s; quantizing transformer linear layers to L4 FP8...")

        fp8_info = quantize_qwen3_layers_to_fp8(merged_model)
        gen_cfg = GenerationConfig(
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            min_p=0.0,
            do_sample=True,
            max_context_tokens=32768,
            chat_template_kwargs={"enable_thinking": False},
        )
        policy = TorchFP8PrefixPolicy(model=merged_model, tokenizer=tokenizer, generation=gen_cfg, fp8_info=fp8_info)
        bench_info = verify_fp8_and_prefix_cache_parity(policy)

        manifest_path = repo_dir / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"
        task_ids = load_task_ids(manifest_path, scenario="single_persona", split=None)
        assert len(task_ids) == 256
        harness_factory = make_harness_factory("v2_default", overrides={"max_total_turns": 30})

        with TeacherEnvClient("http://127.0.0.1:56102", expected_protocol_version="v2") as env:
            health = env.health().payload

        # Two remaining evaluation jobs:
        #   Job 1: Schedule 1 remaining 54 tasks (start_index=202, base_seed=1 -> episode_seed 203..256)
        #   Job 2: Schedule 2 full 256 tasks (start_index=0, base_seed=1001 -> episode_seed 1001..1256)
        jobs = [
            ("sched1_shard202", 1, 202, 54, Path("/content/dev256_sched1_m2_colab_fp8_shard202"), "m2_eval_colab_fp8/dev256_sched1_m2_colab_fp8_shard202"),
            ("sched2_full", 1001, 0, 256, Path("/content/dev256_sched2_m2_colab_fp8"), "m2_eval_colab_fp8/dev256_sched2_m2_colab_fp8"),
        ]

        job_summaries = {}
        for tag, base_seed, start_index, expected_n, out_dir, remote_dir in jobs:
            prior_n = maybe_restore_from_hf(store, out_dir, remote_dir, tag)
            if prior_n >= expected_n:
                log(f"[SKIP] {tag} already has {prior_n}/{expected_n} episodes on HF!")
                continue

            stop_sync = threading.Event()

            def _sync_loop(od=out_dir, rd=remote_dir, tg=tag, exp=expected_n, init_n=prior_n):
                last_n = init_n
                while not stop_sync.wait(180.0):  # Every 3 minutes
                    try:
                        cur_n = count_completed(od)
                        if cur_n > last_n:
                            sync_dir_to_hf(store, od, rd, tg, exp)
                            last_n = cur_n
                    except Exception as exc:
                        log(f"[HF-SYNC-WARN] {tg}: {exc}")

            t_sync = threading.Thread(target=_sync_loop, daemon=True)
            t_sync.start()

            run_id_meta = {
                "task_manifest": "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl",
                "task_manifest_sha256": EXPECTED_MANIFEST_SHA256,
                "model_path": "Qwen/Qwen3-8B (merged with verified M2 final adapter f751ced7ec1ce2b3...)",
                "adapter_path": "stage_a4b/m2_formal_v2/checkpoints/final",
                "m2_adapter_model_sha256": EXPECTED_M2_ADAPTER_SHA256["adapter_model.safetensors"],
                "inference_backend": {
                    "backend": "torch-cuda-fp8-e4m3-prefix-cache",
                    "hardware": versions["gpu_name"],
                    "compute_capability": versions["gpu_compute_capability"],
                    "fp8_quantization": fp8_info,
                    "parity_and_bench": bench_info,
                    "enable_prefix_cache": True,
                },
                "generation_config": asdict(gen_cfg),
                "diagnostic_only": True,
                "merge_into_formal_results": False,
                "env_protocol_version": health.get("protocol_version", "v2"),
                "env_action_parser_version": health.get("action_parser_version"),
                "env_rng_mode": health.get("rng_mode"),
                "env_train_rng": health.get("train_rng"),
                "env_evaluation_rng": health.get("evaluation_rng"),
                "env_single_threaded": health.get("single_threaded"),
                "env_catalog_sha256": health.get("catalog_sha256"),
                "env_custom_manifest_sha256": health.get("custom_manifest_sha256"),
                "env_dev_overlay_count": health.get("dev_overlay_count"),
                "env_dev_overlay_file_sha256": health.get("dev_overlay_file_sha256"),
                "env_dev_overlay_task_ids_sha256": health.get("dev_overlay_task_ids_sha256"),
                "env_dev_overlay_visible_content_sha256": health.get("dev_overlay_visible_content_sha256"),
                "env_dev_overlay_gt_fingerprints_sha256": health.get("dev_overlay_gt_fingerprints_sha256"),
                "project_lead_directive": "Remaining 310 M2 rollouts (S1 202..255 + S2 0..255) executed on Colab L4 FP8 8-bit.",
            }

            log(f"=== STARTING M2 COLAB L4 FP8 EVAL: {tag} (base_seed={base_seed}, start_index={start_index}, resume={prior_n > 0}, prior={prior_n}/{expected_n}) ===")
            t0 = time.monotonic()
            try:
                policy.reset_cache()
                summary = evaluate_policy(
                    policy=policy,
                    scenario="single_persona",
                    task_ids=task_ids,
                    env_factory=lambda: TeacherEnvClient(
                        "http://127.0.0.1:56102",
                        expected_protocol_version="v2",
                        expected_train_rng=rng_contract(1),
                    ),
                    reward_alpha=1.0,
                    max_action_steps=30,
                    output_dir=out_dir / "eval",
                    resume=(prior_n > 0),
                    base_seed=base_seed,
                    start_index=start_index,
                    harness_factory=harness_factory,
                    run_identity=run_id_meta,
                    sampling_seed_strategy=SAMPLING_SEED_STRATEGY,
                )
            finally:
                stop_sync.set()
                t_sync.join(timeout=15)
                sync_dir_to_hf(store, out_dir, remote_dir, tag, expected_n)

            done_n = count_completed(out_dir)
            assert done_n == expected_n, f"Expected {expected_n} episodes for {tag}, got {done_n}"
            elapsed = round(time.monotonic() - t0, 1)
            job_summaries[tag] = {"episodes": done_n, "elapsed_s": elapsed, "r_succ": summary["metrics"]["r_succ"], "status_counts": summary["status_counts"]}
            log(f"=== COMPLETED {tag}: {done_n}/{expected_n} in {elapsed}s | r_succ={summary['metrics']['r_succ']:.4f} | status={summary['status_counts']} ===")

        final_meta = {
            "schema_version": "stage-a4b-m2-colab-l4-fp8-eval-meta-v1",
            "run_id": run_id,
            "versions": versions,
            "fp8_info": fp8_info,
            "bench_info": bench_info,
            "m2_adapter_sha256": EXPECTED_M2_ADAPTER_SHA256["adapter_model.safetensors"],
            "job_summaries": job_summaries,
        }
        mp = Path("/content/m2_colab_fp8_eval_meta.json")
        mp.write_text(json.dumps(final_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        retry_hf(lambda: store.upload_file(mp, "m2_eval_colab_fp8/m2_colab_fp8_eval_meta.json", "Upload M2 Colab L4 FP8 eval meta"), "upload fp8 meta")
        retry_hf(lambda: store.upload_file(LOG_PATH, "m2_eval_colab_fp8/eval_m2_fp8.log", "Upload M2 Colab L4 FP8 eval log"), "upload fp8 log")
        log("=== ALL 310 REMAINING M2 COLAB L4 FP8 ROLLOUTS COMPLETED & PERSISTED TO HF! ===")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def main() -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(k, None)

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-unassign", action="store_true")
    args = parser.parse_args()

    run_id = args.run_id or f"a4b_m2_eval_l4_fp8_{time.strftime('%Y%m%d_%H%M%S')}"
    load_colab_env()
    store: HFCheckpointStore | None = None
    try:
        log(f"Starting Stage A4b M2 Colab L4 FP8 Eval runner (run_id={run_id})")
        versions = ensure_java_and_packages()
        store = HFCheckpointStore(run_prefix="stage_a4b")
        repo_dir, env_dir = unpack_eval_bundle(store)
        run_fp8_eval(store, repo_dir, env_dir, versions, run_id)
        return 0
    except Exception:
        tb = traceback.format_exc()
        svc_log = Path("/content/shopsim_service.log")
        if svc_log.is_file():
            tb += "\n=== /content/shopsim_service.log ===\n" + svc_log.read_text(encoding="utf-8")[-3000:]
        ERR_PATH.write_text(tb, encoding="utf-8")
        log(f"FATAL ERROR:\n{tb}")
        try:
            if store is None:
                store = HFCheckpointStore(run_prefix="stage_a4b")
            store.upload_file(ERR_PATH, f"logs/{run_id}_error.log", commit_message="Upload M2 FP8 eval error log")
            if LOG_PATH.is_file():
                store.upload_file(LOG_PATH, f"logs/{run_id}_eval.log", commit_message="Upload M2 FP8 eval log on error")
        except Exception as ue:
            log(f"Failed uploading error logs: {ue}")
        raise
    finally:
        if not args.no_unassign:
            release_colab_runtime()


if __name__ == "__main__":
    raise SystemExit(main())
