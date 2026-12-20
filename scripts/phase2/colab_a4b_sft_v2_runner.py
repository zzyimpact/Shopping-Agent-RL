#!/usr/bin/env python3
"""Colab remote runner for Phase II Stage A4b Controlled SFT-V2 Training & NLL Diagnostics.

Reliability & Provenance Hardening (WP-A4b.3):
  1. Pure-CPU smoke mode (`--mode cpu_smoke`): verifies pinned packages, M1 & M2 approved manifest loading,
     TRL SFTTrainer + PEFT adapter_continue + warmup_ratio=0.05 + max_steps + README.md stripping
     + HF upload + HF read-back SHA-256 verification (0 GPU CU).
  2. Immediate per-epoch HF backup during training (strips auto-generated README.md).
  3. Immediately after `trainer.train()` completes — STRICTLY BEFORE post-train NLL diagnostics:
       a. Saves `checkpoints/final` (adapter, config, tokenizer, trainer_state, resolved_runtime_config,
          optimizer.pt, scheduler.pt) and strips ALL `README.md` files.
       b. Reloads `checkpoints/final` locally on-VM and asserts `max_abs_diff == 0.0` across all 288 LoRA tensors.
       c. Uploads `checkpoints/final` + training logs/summaries to private HF repo with exponential-backoff retries.
       d. Downloads `adapter_model.safetensors` & `adapter_config.json` back from HF (`force_download=True`)
          and asserts exact SHA-256 match (`hf_readback_verified == True`).
  4. Only AFTER `checkpoints/final` is read-back verified on HF, computes post-training diagnostic NLL
     on the exact same verified weights across all frozen slices (View3-A4a-rev1 119, A3.2-New 129, Heldout-19 19)
     broken down by Thought / Action / EOS, data_origin, decision_category, and sub_config.
  5. Single-run 100% provenance binding: training, final checkpoint, NLL diagnostics, and subsequent MLX export
     all bind to the exact same run ID and SHA-256.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from hf_checkpoint import HFCheckpointStore, load_colab_env, release_colab_runtime

LOG_PATH = Path("/content/train.log")
ERR_PATH = Path("/content/error_traceback.log")

EXPECTED_BASE_SHA256 = {
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}
EXPECTED_E1_ADAPTER_SHA256 = {
    "adapter_model.safetensors": "7669546df261ca3bb1012ba466c746c133580f29d7ca8e2d5cde7c960944f0fe",
    "adapter_config.json": "6d7523addf5f7c55c543d286ab95b9eb0378b7d4bfb5e423ec8148bc3ef9c231",
}
EXPECTED_A4A_ADAPTER_SHA256 = "0607a22cef9abc838777d1c5f7a52b70721b377185cb16f08f040c2baeeb34b4"
PINNED_PKGS = {
    "transformers": "4.57.6",
    "trl": "1.12.0",
    "peft": "0.19.1",
    "accelerate": "1.15.0",
    "datasets": "4.8.5",
}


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


def strip_all_readmes(directory: Path) -> list[str]:
    """Remove PEFT auto-generated README.md files (which contain local paths rejected by HF Hub YAML validator)."""
    removed: list[str] = []
    for p in directory.rglob("README.md"):
        if p.is_file():
            p.unlink()
            removed.append(str(p))
    return removed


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


def ensure_pinned_packages() -> dict[str, Any]:
    import importlib.metadata as md

    need_install = []
    for pkg, ver in PINNED_PKGS.items():
        try:
            if md.version(pkg) != ver:
                need_install.append(f"{pkg}=={ver}")
        except md.PackageNotFoundError:
            need_install.append(f"{pkg}=={ver}")

    if need_install:
        log(f"Installing pinned stack BEFORE import: {need_install}")
        cmd = ["uv", "pip", "install", "--system", "--quiet"] + need_install
        if shutil.which("uv") is None:
            cmd = [sys.executable, "-m", "pip", "install", "--quiet"] + need_install
        t0 = time.monotonic()
        subprocess.run(cmd, check=True)
        log(f"Pinned stack installed in {time.monotonic() - t0:.1f}s")
        importlib.invalidate_caches()

    try:
        tao_ver = md.version("torchao")
        major_minor = tuple(int(x) for x in tao_ver.split(".")[:2] if x.isdigit())
        if major_minor < (0, 16):
            log(f"Removing incompatible preinstalled torchao=={tao_ver} (conflicts with peft==0.19.1)...")
            ucmd = (
                ["uv", "pip", "uninstall", "--system", "torchao"]
                if shutil.which("uv")
                else [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"]
            )
            subprocess.run(ucmd, check=True)
            importlib.invalidate_caches()
    except md.PackageNotFoundError:
        pass

    import torch

    disk = shutil.disk_usage("/content")
    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "disk_free_gib": round(disk.free / (1024**3), 2),
        "disk_total_gib": round(disk.total / (1024**3), 2),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        versions["gpu_name"] = props.name
        versions["gpu_total_memory_gib"] = round(props.total_memory / (1024**3), 2)
        versions["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    for pkg in ("transformers", "trl", "peft", "accelerate", "datasets", "huggingface_hub", "safetensors"):
        mod = importlib.import_module(pkg)
        versions[pkg] = getattr(mod, "__version__", "unknown")
    for pkg, expected_ver in PINNED_PKGS.items():
        if versions.get(pkg) != expected_ver:
            raise RuntimeError(f"Pinned package mismatch for {pkg}: got {versions.get(pkg)!r}, expected {expected_ver!r}")
    log(f"Verified pinned runtime & disk: {json.dumps(versions)}")
    return versions


def download_and_unpack_workspace(store: HFCheckpointStore) -> tuple[Path, Path]:
    ws = Path("/content/shop-rl-a4b")
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)

    dl_dir = Path("/content/hf_inputs")
    dl_dir.mkdir(parents=True, exist_ok=True)
    tar_local = Path(
        retry_hf(
            lambda: store.download_file("inputs/a4b_code_and_data.tar.gz", dl_dir, force_download=True),
            "download a4b_code_and_data.tar.gz",
        )
    )
    with tarfile.open(tar_local, "r:gz") as tf:
        tf.extractall(ws)

    e1_dir = Path("/content/models/e1_adapter")
    if e1_dir.exists():
        shutil.rmtree(e1_dir)
    e1_dir.mkdir(parents=True, exist_ok=True)
    for fname, expected_sha in EXPECTED_E1_ADAPTER_SHA256.items():
        p = Path(
            retry_hf(
                lambda f=fname: store.download_file(f"inputs/e1_adapter/{f}", dl_dir, force_download=True),
                f"download e1_adapter/{fname}",
            )
        )
        dst = e1_dir / fname
        shutil.copy2(p, dst)
        actual_sha = sha256_file(dst)
        if actual_sha != expected_sha:
            raise RuntimeError(f"E1 adapter {fname} SHA mismatch: {actual_sha} != {expected_sha}")
    log(f"Unpacked workspace -> {ws} and verified untouched Phase I E1 adapter SHA-256")
    return ws, e1_dir


def download_a4a_exported_adapter() -> Path:
    """Download persisted formal E1-A4a adapter (0607a22c...) from HF for exact 4-model NLL comparison."""
    a4a_store = HFCheckpointStore(run_prefix="stage_a4a")
    dl_dir = Path("/content/hf_a4a_adapter")
    dl_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/models/a4a_adapter")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_model.safetensors", "adapter_config.json"):
        p = Path(
            retry_hf(
                lambda f=fname: a4a_store.download_file(f"formal_run_export/checkpoints/final/{f}", dl_dir, force_download=True),
                f"download a4a_export/{fname}",
            )
        )
        shutil.copy2(p, out_dir / fname)
    actual_sha = sha256_file(out_dir / "adapter_model.safetensors")
    if actual_sha != EXPECTED_A4A_ADAPTER_SHA256:
        raise RuntimeError(f"A4a exported adapter SHA mismatch: {actual_sha} != {EXPECTED_A4A_ADAPTER_SHA256}")
    log(f"Verified persisted A4a formal adapter SHA-256={actual_sha[:16]}...")
    return out_dir


def download_and_verify_qwen3_base() -> Path:
    from huggingface_hub import snapshot_download

    base_dir = Path("/content/models/Qwen3-8B")
    t0 = time.monotonic()
    log("Downloading / verifying Qwen/Qwen3-8B BF16 base from Hugging Face Hub...")
    snapshot_download(
        repo_id="Qwen/Qwen3-8B",
        local_dir=str(base_dir),
        token=os.environ.get("HF_TOKEN") or None,
    )
    log(f"Qwen3-8B ready in {time.monotonic() - t0:.1f}s")
    for fname, expected_sha in EXPECTED_BASE_SHA256.items():
        actual = sha256_file(base_dir / fname)
        if actual != expected_sha:
            raise RuntimeError(f"Qwen3-8B {fname} SHA mismatch vs Phase I contract: {actual} != {expected_sha}")
    log("Verified Qwen3-8B metadata SHA-256 byte-for-byte identical to Phase I E1 base!")
    return base_dir


def snapshot_model_fingerprints(model: Any) -> dict[str, Any]:
    import torch

    base_h = hashlib.sha256()
    lora_h = hashlib.sha256()
    lora_sq = 0.0
    lora_tensors: dict[str, Any] = {}
    base_n = 0
    lora_n = 0
    for name, p in model.named_parameters():
        with torch.no_grad():
            if p.requires_grad:
                arr = p.detach().float().cpu()
                lora_sq += float((arr * arr).sum().item())
                lora_h.update(name.encode("utf-8"))
                lora_h.update(arr.numpy().tobytes())
                lora_tensors[name] = arr.clone()
                lora_n += 1
            else:
                flat = p.detach().reshape(-1)
                step = max(1, flat.numel() // 64)
                sample = flat[::step][:64].float().cpu().numpy().tobytes()
                base_h.update(name.encode("utf-8"))
                base_h.update(sample)
                base_n += 1
    return {
        "base_tensors": base_n,
        "base_sample_sha256": base_h.hexdigest(),
        "lora_tensors": lora_n,
        "lora_exact_sha256": lora_h.hexdigest(),
        "lora_l2_norm": math.sqrt(lora_sq),
        "_lora": lora_tensors,
    }


def annotate_token_roles(tokenizer: Any, example: Any, row: dict[str, Any], assistant_prefix_mode: str) -> list[str]:
    from training.sft_v2_data import render_qwen3_messages_with_spans

    rendered, _, turn_details = render_qwen3_messages_with_spans(
        example.messages, example.turn_loss_mask, assistant_prefix_mode=assistant_prefix_mode
    )
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    roles = ["mask"] * len(offsets)
    for tok_idx, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        for det in turn_details:
            lo, hi = det["content_span"]
            if lo <= start and end <= hi:
                t_lo, t_hi = det["thought_span"]
                a_lo, a_hi = det["action_span"]
                e_lo, e_hi = det["eos_span"]
                if e_lo <= start and end <= e_hi:
                    roles[tok_idx] = "eos"
                elif a_lo <= start and end <= a_hi:
                    roles[tok_idx] = "action"
                elif t_lo <= start and end <= t_hi:
                    roles[tok_idx] = "thought"
                else:
                    roles[tok_idx] = "action"
                break
    assert len(roles) == len(row["input_ids"])
    return roles


def classify_nll_sub_bucket(ex: Any) -> tuple[str, str]:
    """Return (cap_bucket, fine_sub_bucket) covering A, B1, B2, B-Exit-alpha, G, C, and Historical anchors."""
    tags = list(ex.capability_tags or [])
    orig = ex.data_origin
    rid = ex.record_id

    if orig == "historical_tier1_v22_reprojected":
        if any("multi_product_backtrack" in t for t in tags):
            return ("historical_anchor", "hist_multi_product_backtrack")
        if any("non_top1_straight_direct" in t for t in tags):
            return ("historical_anchor", "hist_non_top1_straight_direct")
        return ("historical_anchor", "hist_a31_anchor")

    # Fine sub_config tag from A3.2
    for t in tags:
        if t.startswith("subconfig_"):
            sc = t[len("subconfig_") :]
            if sc.startswith("B1"):
                return ("B_item_verification_recovery", "B1_delta")
            if sc.startswith("B2"):
                return ("B_item_verification_recovery", "B2_delta")
            if sc.startswith("B_Exit"):
                return ("B_item_verification_recovery", "B_Exit_alpha")
            if sc.startswith("A_"):
                return ("A_list_selection", sc)
            if sc.startswith("G_"):
                return ("G_query_rewrite", "G_gamma")
            if sc.startswith("C_"):
                return ("C_pre_purchase_decision", sc)

    # Fallback for A3.1 / Heldout-19 records
    bm = ex.metadata.get("branch_metadata") or {}
    cap_bucket = bm.get("decision_category") or bm.get("capability_bucket") or bm.get("category")
    if not cap_bucket:
        if any(t.startswith("G_") or "query_rewrite" in t for t in tags) or orig == "teacher_delta_gamma":
            cap_bucket = "G_query_rewrite"
        elif any(t.startswith("B_") or "wrong_product" in t or "recovery" in t for t in tags):
            cap_bucket = "B_item_verification_recovery"
        elif any(t.startswith("A_") or "list_selection" in t for t in tags):
            cap_bucket = "A_list_selection"
        elif any(t.startswith("C_") or "option" in t or "price" in t or "buy" in t for t in tags):
            cap_bucket = "C_pre_purchase_decision"
        else:
            cap_bucket = "other_teacher"

    if cap_bucket == "B_item_verification_recovery":
        fine = "B_Exit_alpha" if orig == "teacher_alpha" else "B_a31_or_heldout_delta"
    elif cap_bucket == "A_list_selection":
        fine = "A_Prevention_alpha" if orig == "teacher_alpha" else "A_Prevention_delta"
    elif cap_bucket == "G_query_rewrite":
        fine = "G_gamma"
    elif cap_bucket == "C_pre_purchase_decision":
        fine = "C_Control_alpha" if orig == "teacher_alpha" else "C_Control_delta"
    else:
        fine = f"{cap_bucket}_{orig}"
    return (cap_bucket, fine)


def compute_diagnostic_nll(
    model: Any,
    rows: list[dict[str, Any]],
    examples: list[Any],
    *,
    tag: str,
    view3_ids: set[str],
    heldout_ids: set[str],
) -> dict[str, Any]:
    """Compute exact per-token Thought/Action/EOS NLL broken down by slice, origin, capability, and fine sub_bucket."""
    import torch
    import torch.nn.functional as F

    model.eval()
    t0 = time.monotonic()
    ex_by_id = {e.record_id: e for e in examples}

    def _new_bucket():
        return {
            "nll_sum": 0.0, "tokens": 0, "samples": 0,
            "thought_nll": 0.0, "thought_toks": 0,
            "action_nll": 0.0, "action_toks": 0,
            "eos_nll": 0.0, "eos_toks": 0,
        }

    agg_total = _new_bucket()
    by_slice: dict[str, dict[str, float]] = defaultdict(_new_bucket)
    by_origin: dict[str, dict[str, float]] = defaultdict(_new_bucket)
    by_cap: dict[str, dict[str, float]] = defaultdict(_new_bucket)
    by_fine: dict[str, dict[str, float]] = defaultdict(_new_bucket)
    by_slice_and_fine: dict[str, dict[str, float]] = defaultdict(_new_bucket)
    per_record: list[dict[str, Any]] = []

    with torch.no_grad():
        base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
        dev = next(model.parameters()).device
        for row in rows:
            rid = row["record_id"]
            ex = ex_by_id[rid]
            ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=dev)
            attn = torch.tensor([row.get("attention_mask") or ([1] * len(row["input_ids"]))], dtype=torch.long, device=dev)
            labs = torch.tensor([row["labels"]], dtype=torch.long, device=dev)

            target = labs[:, 1:]
            valid_mask = target != -100
            valid_n = int(valid_mask.sum().item())
            if valid_n == 0:
                continue

            hidden = base_causal.model(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state[:, :-1, :]
            hidden_valid = hidden[valid_mask]
            logits_valid = base_causal.lm_head(hidden_valid).float()
            target_valid = target[valid_mask]
            nll_valid = F.cross_entropy(logits_valid, target_valid, reduction="none")

            rec_nll_sum = float(nll_valid.sum().item())
            roles = row["token_roles"]
            shifted_roles = roles[1:]
            v_list = valid_mask[0].cpu().tolist()
            valid_roles = [rname for rname, is_v in zip(shifted_roles, v_list) if is_v]
            nll_list = nll_valid.cpu().tolist()
            assert len(valid_roles) == len(nll_list)

            t_sum = t_cnt = a_sum = a_cnt = e_sum = e_cnt = 0.0
            for rname, val in zip(valid_roles, nll_list):
                if rname == "thought":
                    t_sum += val
                    t_cnt += 1
                elif rname == "action":
                    a_sum += val
                    a_cnt += 1
                elif rname == "eos":
                    e_sum += val
                    e_cnt += 1

            slice_name = (
                "heldout_19_unseen_all"
                if rid in heldout_ids
                else ("view3_a4a_rev1_shared_119" if rid in view3_ids else "a32_new_additions_129_m1_only")
            )
            orig = ex.data_origin
            cap_bucket, fine_bucket = classify_nll_sub_bucket(ex)

            for b in (
                agg_total,
                by_slice[slice_name],
                by_origin[orig],
                by_cap[cap_bucket],
                by_fine[fine_bucket],
                by_slice_and_fine[f"{slice_name}__{fine_bucket}"],
            ):
                b["nll_sum"] += rec_nll_sum
                b["tokens"] += valid_n
                b["samples"] += 1
                b["thought_nll"] += t_sum
                b["thought_toks"] += int(t_cnt)
                b["action_nll"] += a_sum
                b["action_toks"] += int(a_cnt)
                b["eos_nll"] += e_sum
                b["eos_toks"] += int(e_cnt)

            per_record.append({
                "record_id": rid,
                "task_id": ex.task_id,
                "slice": slice_name,
                "data_origin": orig,
                "cap_bucket": cap_bucket,
                "fine_bucket": fine_bucket,
                "supervised_tokens": valid_n,
                "mean_nll": round(rec_nll_sum / valid_n, 6),
                "thought_tokens": int(t_cnt),
                "thought_mean_nll": round(t_sum / t_cnt, 6) if t_cnt else None,
                "action_tokens": int(a_cnt),
                "action_mean_nll": round(a_sum / a_cnt, 6) if a_cnt else None,
            })
            del ids, attn, labs, hidden, hidden_valid, logits_valid, nll_valid

    torch.cuda.empty_cache()

    def _fmt(b: dict[str, float]) -> dict[str, Any]:
        toks = int(b["tokens"])
        tt = int(b["thought_toks"])
        at = int(b["action_toks"])
        et = int(b["eos_toks"])
        return {
            "samples": int(b["samples"]),
            "tokens": toks,
            "mean_nll": round(b["nll_sum"] / toks, 6) if toks else None,
            "thought_tokens": tt,
            "thought_mean_nll": round(b["thought_nll"] / tt, 6) if tt else None,
            "action_tokens": at,
            "action_mean_nll": round(b["action_nll"] / at, 6) if at else None,
            "action_mean_logprob": round(-b["action_nll"] / at, 6) if at else None,
            "eos_tokens": et,
            "eos_mean_nll": round(b["eos_nll"] / et, 6) if et else None,
        }

    return {
        "tag": tag,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "conditional_action_nll_disclaimer": (
            "Action NLL is evaluated teacher-forced conditioned on ground-truth Thought prefixes; "
            "it measures conditional action likelihood rather than free autoregressive decision capability."
        ),
        "overall": _fmt(agg_total),
        "by_slice": {k: _fmt(v) for k, v in sorted(by_slice.items())},
        "by_data_origin": {k: _fmt(v) for k, v in sorted(by_origin.items())},
        "by_capability_bucket": {k: _fmt(v) for k, v in sorted(by_cap.items())},
        "by_fine_bucket": {k: _fmt(v) for k, v in sorted(by_fine.items())},
        "by_slice_and_fine_bucket": {k: _fmt(v) for k, v in sorted(by_slice_and_fine.items())},
        "per_record": per_record,
    }


def run_cpu_smoke(store: HFCheckpointStore, ws: Path, versions: dict[str, Any]) -> None:
    """Mandatory 0-GPU pure-CPU smoke test verifying M1/M2 manifests, warmup_ratio=0.05, max_steps,
    README.md stripping, local reload parity, and HF upload + read-back SHA-256 verification."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    sys.path.insert(0, str(ws / "src"))
    from training.sft_v2 import SFTV2ConfigSpec, build_sft_v2_trainer
    from training.sft_v2_data import load_sft_v2_selection_view

    reg_path = ws / "experiments/phase2/governance/task_governance_registry.csv.gz"
    ex_m1, gov_m1 = load_sft_v2_selection_view(
        master_pool_jsonl=ws / "experiments/phase2/stage_a4b/data/master_pool_a3_2_rev1.jsonl",
        selection_manifest_json=ws / "experiments/phase2/stage_a4b/data/selection_manifest_view_a4b_primary_rev1.json",
        registry_path=reg_path,
        require_formal_approval=True,
    )
    assert len(ex_m1) == 248 and gov_m1["violation_count"] == 0
    ex_m2, gov_m2 = load_sft_v2_selection_view(
        master_pool_jsonl=ws / "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl",
        selection_manifest_json=ws / "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json",
        registry_path=reg_path,
        require_formal_approval=True,
    )
    assert len(ex_m2) == 119 and gov_m2["violation_count"] == 0
    log(f"[CPU-SMOKE] Verified M1 (248, 0 violations) & M2 (119, 0 violations) approved manifests!")

    smoke_dir = Path("/content/a4b_cpu_smoke")
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True)

    tiny_cfg = Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )
    torch.manual_seed(1)
    tiny_base = Qwen3ForCausalLM(tiny_cfg)
    init_adapter_dir = smoke_dir / "init_adapter"
    lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    get_peft_model(tiny_base, lora_cfg).save_pretrained(str(init_adapter_dir))
    del tiny_base

    vocab = {f"tok_{i}": i for i in range(256)}
    vocab["<pad>"] = 0
    vocab["<eos>"] = 1
    backend_tok = HFTokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    backend_tok.pre_tokenizer = Whitespace()
    smoke_tok = PreTrainedTokenizerFast(tokenizer_object=backend_tok, pad_token="<pad>", eos_token="<eos>", model_max_length=512)

    ds = Dataset.from_list([
        {"input_ids": [2, 3, 4, 5, 6, 1], "labels": [-100, -100, 4, 5, 6, 1], "attention_mask": [1] * 6},
        {"input_ids": [2, 7, 8, 9, 10, 11, 12, 1], "labels": [-100, -100, -100, 9, 10, -100, 12, 1], "attention_mask": [1] * 8},
        {"input_ids": [2, 13, 14, 15, 1], "labels": [-100, 13, 14, 15, 1], "attention_mask": [1] * 5},
    ])

    # Test max_steps=3 across >1 epoch with warmup_ratio=0.05 & linear scheduler (exact M2 behavior!)
    torch.manual_seed(1)
    spec = SFTV2ConfigSpec(
        output_dir=smoke_dir / "run",
        init_mode="adapter_continue",
        base_model_path="tiny_qwen3",
        init_adapter_path=str(init_adapter_dir),
        num_train_epochs=5.0,
        max_steps=3,
        learning_rate=2e-5,
        warmup_ratio=0.05,
        effective_batch_size=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_length=512,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        gradient_checkpointing=False,
        save_strategy="epoch",
        logging_steps=1,
        seed=1,
    )
    trainer, init_report = build_sft_v2_trainer(
        base_model=Qwen3ForCausalLM(tiny_cfg),
        tokenizer=smoke_tok,
        train_dataset=ds,
        config=spec,
        use_cpu=True,
    )
    assert init_report["warmup_ratio"] == 0.05
    assert init_report["max_steps"] == 3
    assert init_report["lr_scheduler_type"] == "linear"
    res = trainer.train()
    assert res.global_step == 3, f"Expected max_steps=3, got {res.global_step}"

    # Verify save + optimizer/scheduler state + README strip + local reload + HF upload + HF read-back SHA-256!
    final_dir = smoke_dir / "run/checkpoints/final"
    trainer.save_model(str(final_dir))
    smoke_tok.save_pretrained(str(final_dir))
    trainer.state.save_to_json(str(final_dir / "trainer_state.json"))
    torch.save(trainer.optimizer.state_dict(), final_dir / "optimizer.pt")
    torch.save(trainer.lr_scheduler.state_dict(), final_dir / "scheduler.pt")
    strip_all_readmes(final_dir)
    assert not (final_dir / "README.md").exists()

    post_fp = snapshot_model_fingerprints(trainer.model)
    from safetensors.torch import load_file as load_safetensors
    saved_sd = load_safetensors(str(final_dir / "adapter_model.safetensors"))
    sd_checked = 0
    sd_max_diff = 0.0
    for k_saved, t_saved in saved_sd.items():
        k_mem = k_saved.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
        assert k_mem in post_fp["_lora"], f"Saved tensor {k_saved} -> {k_mem} not in post_fp keys {list(post_fp['_lora'].keys())[:3]}"
        sd_max_diff = max(sd_max_diff, float((t_saved.float() - post_fp["_lora"][k_mem]).abs().max().item()))
        sd_checked += 1
    assert sd_checked == post_fp["lora_tensors"] and sd_max_diff == 0.0, f"sd_checked={sd_checked}, sd_max_diff={sd_max_diff}"

    reloaded = PeftModel.from_pretrained(Qwen3ForCausalLM(tiny_cfg), str(final_dir), is_trainable=False)
    max_diff = 0.0
    for n, p in reloaded.named_parameters():
        if n in post_fp["_lora"]:
            max_diff = max(max_diff, float((p.detach().float().cpu() - post_fp["_lora"][n]).abs().max().item()))
    assert max_diff == 0.0, f"Reload diff {max_diff}"

    local_sha = sha256_file(final_dir / "adapter_model.safetensors")
    retry_hf(lambda: store.upload_dir(final_dir, "smoke_cpu/checkpoints/final", "Stage A4b CPU smoke final checkpoint"), "upload smoke final")
    rb_file = Path(
        retry_hf(
            lambda: store.download_file("smoke_cpu/checkpoints/final/adapter_model.safetensors", smoke_dir / "readback", force_download=True),
            "readback smoke adapter",
        )
    )
    rb_sha = sha256_file(rb_file)
    assert rb_sha == local_sha, f"HF read-back SHA mismatch: {rb_sha} != {local_sha}"

    steps_logged = [json.loads(ln) for ln in (smoke_dir / "run/optimizer_steps.jsonl").read_text().splitlines() if ln.strip()]
    assert len(steps_logged) == 3
    report = {
        "schema_version": "stage-a4b-cpu-smoke-v1",
        "status": "PASSED",
        "versions": versions,
        "m1_samples": len(ex_m1),
        "m2_samples": len(ex_m2),
        "init_report": init_report,
        "global_step": res.global_step,
        "optimizer_steps": steps_logged,
        "local_reload_max_abs_diff": max_diff,
        "hf_readback_sha256_verified": True,
        "smoke_adapter_sha256": local_sha,
    }
    rep_p = smoke_dir / "cpu_smoke_report.json"
    rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    store.upload_file(rep_p, "smoke_cpu/cpu_smoke_report.json", commit_message="Stage A4b CPU smoke report PASSED")
    log("[CPU-SMOKE] PASSED 100%! (M1/M2 manifests + warmup_ratio=0.05 + max_steps + README strip + HF readback SHA-256)")


def persist_and_verify_final_checkpoint(
    *,
    store: HFCheckpointStore,
    remote_prefix: str,
    final_dir: Path,
    model_name: str,
    run_id: str,
) -> dict[str, Any]:
    """Strip README.md, upload final checkpoint with retries, and perform HF read-back SHA-256 verification."""
    removed_readmes = strip_all_readmes(final_dir)
    if removed_readmes:
        log(f"[PERSIST] Stripped auto-generated README.md: {removed_readmes}")

    required_files = ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "resolved_runtime_config.json")
    for rf in required_files:
        if not (final_dir / rf).is_file():
            raise RuntimeError(f"Missing required final checkpoint file: {final_dir / rf}")

    local_manifest = []
    local_hashes: dict[str, str] = {}
    for fp in sorted(final_dir.rglob("*")):
        if fp.is_file():
            rel = str(fp.relative_to(final_dir))
            h = sha256_file(fp)
            local_hashes[rel] = h
            local_manifest.append({"rel_path": rel, "bytes": fp.stat().st_size, "sha256": h})

    remote_final_dir = f"{remote_prefix}/checkpoints/final"
    t0 = time.monotonic()
    log(f"[PERSIST] Uploading {model_name} checkpoints/final ({len(local_manifest)} files) -> HF:{remote_final_dir} ...")
    commit_oid = retry_hf(
        lambda: store.upload_dir(final_dir, remote_final_dir, commit_message=f"Persist {model_name} ({run_id}) final checkpoint"),
        f"upload {remote_final_dir}",
    )
    upload_s = round(time.monotonic() - t0, 2)
    log(f"[PERSIST] Uploaded {remote_final_dir} in {upload_s}s (commit={commit_oid}). Starting HF read-back SHA-256 verification...")

    # Read-back verification of critical weight/config files directly from HF Hub!
    rb_dir = Path("/content/hf_readback_verify") / run_id
    if rb_dir.exists():
        shutil.rmtree(rb_dir)
    rb_dir.mkdir(parents=True, exist_ok=True)
    readback_checks = {}
    for check_fname in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json"):
        rb_path = Path(
            retry_hf(
                lambda fn=check_fname: store.download_file(f"{remote_final_dir}/{fn}", rb_dir, force_download=True),
                f"readback {remote_final_dir}/{check_fname}",
            )
        )
        rb_sha = sha256_file(rb_path)
        exp_sha = local_hashes[check_fname]
        if rb_sha != exp_sha:
            raise RuntimeError(f"HF read-back SHA-256 mismatch for {check_fname}: {rb_sha} != {exp_sha}")
        readback_checks[check_fname] = {"sha256": rb_sha, "bytes": rb_path.stat().st_size, "matched": True}

    shutil.rmtree(rb_dir, ignore_errors=True)
    log(f"[PERSIST] HF READ-BACK VERIFIED 100% for {model_name} (adapter sha256={local_hashes['adapter_model.safetensors'][:16]}...)")
    return {
        "schema_version": "stage-a4b-persistence-verification-v1",
        "model_name": model_name,
        "run_id": run_id,
        "hf_repo_id": store.repo_id,
        "remote_final_dir": f"{store.run_prefix}/{remote_final_dir}",
        "hf_commit_oid": commit_oid,
        "upload_elapsed_s": upload_s,
        "stripped_readmes": removed_readmes,
        "local_files": local_manifest,
        "hf_readback_verified": True,
        "hf_readback_checks": readback_checks,
    }


def run_formal_training(
    *,
    model_key: str,
    store: HFCheckpointStore,
    ws: Path,
    e1_dir: Path,
    versions: dict[str, Any],
    run_id: str,
) -> None:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed

    sys.path.insert(0, str(ws / "src"))
    from training.sft_v2 import SFTV2ConfigSpec, build_sft_v2_trainer
    from training.sft_v2_data import (
        build_tokenized_view_and_stats,
        load_sft_v2_selection_view,
        tokenize_sft_v2_example,
        validate_sft_v2_record,
    )

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Formal training requires CUDA GPU with native BF16 support")

    base_dir = download_and_verify_qwen3_base()
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), use_fast=True, local_files_only=True)
    reg_path = ws / "experiments/phase2/governance/task_governance_registry.csv.gz"

    # Load ALL THREE diagnostic slices (View-A4b-Primary-rev1 248 = View3 119 + A3.2-New 129; Heldout-19 19)
    m1_pool_path = ws / "experiments/phase2/stage_a4b/data/master_pool_a3_2_rev1.jsonl"
    m1_man_path = ws / "experiments/phase2/stage_a4b/data/selection_manifest_view_a4b_primary_rev1.json"
    m2_pool_path = ws / "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl"
    m2_man_path = ws / "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json"
    heldout_path = ws / "experiments/phase2/stage_a4a/data/diagnostic_heldout_train_side_records.jsonl"

    m1_examples, m1_gov = load_sft_v2_selection_view(
        master_pool_jsonl=m1_pool_path,
        selection_manifest_json=m1_man_path,
        registry_path=reg_path,
        allow_converted_single=False,
        allow_duplicate_lineage=False,
        require_formal_approval=True,
    )
    m2_examples, m2_gov = load_sft_v2_selection_view(
        master_pool_jsonl=m2_pool_path,
        selection_manifest_json=m2_man_path,
        registry_path=reg_path,
        allow_converted_single=False,
        allow_duplicate_lineage=False,
        require_formal_approval=True,
    )
    assert len(m1_examples) == 248 and m1_gov["violation_count"] == 0
    assert len(m2_examples) == 119 and m2_gov["violation_count"] == 0

    m1_rows, m1_stats = build_tokenized_view_and_stats(
        tokenizer, m1_examples, assistant_prefix_mode="empty_think_all_turns", max_length=32768, fail_on_over_length=True
    )
    m2_rows, m2_stats = build_tokenized_view_and_stats(
        tokenizer, m2_examples, assistant_prefix_mode="empty_think_all_turns", max_length=32768, fail_on_over_length=True
    )
    m1_ex_by_id = {e.record_id: e for e in m1_examples}
    for r in m1_rows:
        r["attention_mask"] = list(r.get("attention_mask") or ([1] * len(r["input_ids"])))
        r["token_roles"] = annotate_token_roles(tokenizer, m1_ex_by_id[r["record_id"]], r, "empty_think_all_turns")
    for r in m2_rows:
        r["attention_mask"] = list(r.get("attention_mask") or ([1] * len(r["input_ids"])))

    heldout_examples = [
        validate_sft_v2_record(json.loads(ln), strict_provenance=True)
        for ln in heldout_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    heldout_rows = []
    for ex in heldout_examples:
        r = tokenize_sft_v2_example(tokenizer, ex, assistant_prefix_mode="empty_think_all_turns", max_length=32768)
        r["attention_mask"] = list(r.get("attention_mask") or ([1] * len(r["input_ids"])))
        r["token_roles"] = annotate_token_roles(tokenizer, ex, r, "empty_think_all_turns")
        heldout_rows.append(r)

    # Common 267-record frozen diagnostic set: View-A4b-Primary-rev1 (248) + Heldout-19 (19)
    diag_examples = list(m1_examples) + list(heldout_examples)
    diag_rows = list(m1_rows) + list(heldout_rows)
    view3_ids = {e.record_id for e in m2_examples}
    heldout_ids = {e.record_id for e in heldout_examples}
    log(f"Prepared common 267-record diagnostic set: View3(119) + A3.2-New(129) + Heldout(19)")

    is_m1 = model_key == "m1"
    model_name = "E1-A4b-Continue-Primary" if is_m1 else "E1-A4b-BudgetControl-View3"
    remote_prefix = "m1_formal_v2" if is_m1 else "m2_formal_v2"
    train_rows = m1_rows if is_m1 else m2_rows
    train_stats = m1_stats if is_m1 else m2_stats
    train_pool_path = m1_pool_path if is_m1 else m2_pool_path
    train_man_path = m1_man_path if is_m1 else m2_man_path
    num_epochs = 3.0 if is_m1 else 7.0
    max_steps = -1 if is_m1 else 93

    formal_dir = Path(f"/content/a4b_{model_key}_formal")
    if formal_dir.exists():
        shutil.rmtree(formal_dir)
    formal_dir.mkdir(parents=True)

    # On M1 session, compute Pre-Train E1 & Persisted A4a (0607a22c...) baseline NLLs on the common 267-record set
    # (Auto-skip if already persisted on HF from an earlier run to save GPU time!)
    if is_m1:
        existing_baselines = store.list_files("baselines")
        if any(f.endswith("nll_baselines_e1_and_a4a.json") for f in existing_baselines):
            log("=== SKIPPING BASELINE NLLs: baselines/nll_baselines_e1_and_a4a.json ALREADY PERSISTED ON HF ===")
        else:
            log("=== COMPUTING COMMON 267-RECORD BASELINE NLLs (UNTOUCHED E1 + PERSISTED A4a 0607a22c...) ===")
            a4a_dir = download_a4a_exported_adapter()
            eval_base = AutoModelForCausalLM.from_pretrained(
                str(base_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
            )
            e1_eval_model = PeftModel.from_pretrained(eval_base, str(e1_dir), is_trainable=False, local_files_only=True).to("cuda")
            nll_e1 = compute_diagnostic_nll(
                e1_eval_model, diag_rows, diag_examples, tag="baseline_e1_orig_7669546d", view3_ids=view3_ids, heldout_ids=heldout_ids
            )
            log(f"BASELINE E1 NLL by slice: {json.dumps({k: v['mean_nll'] for k, v in nll_e1['by_slice'].items()})}")
            unloaded = e1_eval_model.unload()
            del e1_eval_model
            torch.cuda.empty_cache()

            a4a_eval_model = PeftModel.from_pretrained(unloaded, str(a4a_dir), is_trainable=False, local_files_only=True).to("cuda")
            nll_a4a = compute_diagnostic_nll(
                a4a_eval_model, diag_rows, diag_examples, tag="baseline_a4a_export_0607a22c", view3_ids=view3_ids, heldout_ids=heldout_ids
            )
            log(f"BASELINE A4a NLL by slice: {json.dumps({k: v['mean_nll'] for k, v in nll_a4a['by_slice'].items()})}")
            del a4a_eval_model, unloaded, eval_base
            gc.collect()
            torch.cuda.empty_cache()

            baselines_nll = {
                "schema_version": "stage-a4b-baseline-nll-common267-v1",
                "e1_adapter_sha256": EXPECTED_E1_ADAPTER_SHA256["adapter_model.safetensors"],
                "a4a_adapter_sha256": EXPECTED_A4A_ADAPTER_SHA256,
                "e1_orig": nll_e1,
                "a4a_export": nll_a4a,
            }
            bp = formal_dir / "nll_baselines_e1_and_a4a.json"
            bp.write_text(json.dumps(baselines_nll, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            retry_hf(
                lambda: store.upload_file(bp, "baselines/nll_baselines_e1_and_a4a.json", commit_message="Upload Stage A4b common-267 E1 & A4a baseline NLLs"),
                "upload baseline NLLs",
            )
            log("Uploaded common-267 E1 & A4a baseline NLLs to HF!")

    # Verify untouched E1 adapter before fresh training init
    for fname, expected_sha in EXPECTED_E1_ADAPTER_SHA256.items():
        assert sha256_file(e1_dir / fname) == expected_sha

    gpu_mem_gib = float(versions.get("gpu_total_memory_gib", 0.0))
    # On >=35 GiB VRAM GPUs (A100 40GB / H100), activation offloading is unnecessary (0 overhead, proven cos=1.0000).
    # On <35 GiB GPUs (e.g., L4 22GB), sft_v2 uses synchronous torch.autograd.graph.save_on_cpu (NEVER TRL async offload).
    use_act_offload = bool(gpu_mem_gib < 35.0)
    log(
        f"GPU VRAM = {gpu_mem_gib:.2f} GiB -> activation_offloading={use_act_offload} "
        f"(backend={'pytorch_sync_save_on_cpu' if use_act_offload else 'disabled_high_vram'})"
    )
    train_ds = Dataset.from_list([
        {"input_ids": list(r["input_ids"]), "labels": list(r["labels"]), "attention_mask": list(r["attention_mask"])}
        for r in train_rows
    ])

    set_seed(1)
    torch.cuda.reset_peak_memory_stats()
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    spec = SFTV2ConfigSpec(
        output_dir=formal_dir,
        init_mode="adapter_continue",
        base_model_path=str(base_dir),
        init_adapter_path=str(e1_dir),
        assistant_prefix_mode="empty_think_all_turns",
        num_train_epochs=num_epochs,
        max_steps=max_steps,
        learning_rate=2e-5,
        warmup_ratio=0.05,
        effective_batch_size=8,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        max_length=32768,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        gradient_checkpointing=True,
        activation_offloading=use_act_offload,
        save_strategy="epoch",
        logging_steps=1,
        seed=1,
    )

    epoch_backups: list[dict[str, Any]] = []

    class HFEpochBackupCallback(TrainerCallback):
        """Immediately strip README.md and upload each epoch checkpoint to HF during training."""

        def on_save(self, args, state, control, **kwargs):
            if not state.is_world_process_zero:
                return
            step = int(state.global_step)
            ckpt_dir = Path(args.output_dir) / f"checkpoint-{step}"
            if not ckpt_dir.is_dir():
                return
            try:
                stage_dir = formal_dir / f"_epoch_upload_step_{step}"
                if stage_dir.exists():
                    shutil.rmtree(stage_dir)
                stage_dir.mkdir(parents=True)
                for keep in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "scheduler.pt"):
                    src = ckpt_dir / keep
                    if src.is_file():
                        shutil.copy2(src, stage_dir / keep)
                strip_all_readmes(stage_dir)
                rel_dest = f"{remote_prefix}/checkpoints/step_{step:03d}"
                oid = retry_hf(
                    lambda: store.upload_dir(stage_dir, rel_dest, commit_message=f"Backup {model_name} step {step}"),
                    f"epoch backup step {step}",
                    max_attempts=2,
                )
                epoch_backups.append({
                    "global_step": step,
                    "epoch": round(float(state.epoch or 0.0), 4),
                    "remote_dir": f"{store.run_prefix}/{rel_dest}",
                    "adapter_sha256": sha256_file(stage_dir / "adapter_model.safetensors"),
                    "hf_commit_oid": oid,
                })
                shutil.rmtree(stage_dir, ignore_errors=True)
                log(f"[EPOCH-BACKUP] Backed up step {step} -> HF:{rel_dest} (oid={oid[:10]})")
            except Exception as exc:
                log(f"[EPOCH-BACKUP-WARN] Non-fatal backup error at step {step}: {exc}")

    trainer, init_report = build_sft_v2_trainer(
        base_model=base_model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        config=spec,
        use_cpu=False,
        callbacks=[HFEpochBackupCallback()],
    )
    pre_fp = snapshot_model_fingerprints(trainer.model)
    init_report["pre_train_base_sample_sha256"] = pre_fp["base_sample_sha256"]
    init_report["pre_train_lora_exact_sha256"] = pre_fp["lora_exact_sha256"]
    init_report["pre_train_lora_l2_norm"] = round(pre_fp["lora_l2_norm"], 6)
    (formal_dir / "sft_v2_init_report.json").write_text(json.dumps(init_report, indent=2) + "\n", encoding="utf-8")

    # Emit exact resolved runtime config BEFORE training (WP-A4b.2.4)
    resolved_runtime_config = {
        "schema_version": "stage-a4b-resolved-runtime-config-v1",
        "run_id": run_id,
        "model_key": model_key,
        "model_name": model_name,
        "versions": versions,
        "base_model_verified_sha256": EXPECTED_BASE_SHA256,
        "init_e1_adapter_verified_sha256": EXPECTED_E1_ADAPTER_SHA256,
        "train_master_pool": str(train_pool_path.relative_to(ws)),
        "train_master_pool_sha256": sha256_file(train_pool_path),
        "train_selection_manifest": str(train_man_path.relative_to(ws)),
        "train_selection_manifest_sha256": sha256_file(train_man_path),
        "projected_view_sha256": train_stats.get("projected_view_sha256"),
        "dataset_samples": len(train_ds),
        "dataset_supervised_turns_per_epoch": train_stats["total_supervised_turns"],
        "dataset_supervised_tokens_per_epoch": train_stats["total_supervised_tokens"],
        "dataset_input_tokens_per_epoch": train_stats["total_input_tokens"],
        "trainer_args_resolved": {
            "num_train_epochs": float(trainer.args.num_train_epochs),
            "max_steps": int(trainer.args.max_steps),
            "per_device_train_batch_size": int(trainer.args.per_device_train_batch_size),
            "gradient_accumulation_steps": int(trainer.args.gradient_accumulation_steps),
            "effective_batch_size": int(trainer.args.per_device_train_batch_size) * int(trainer.args.gradient_accumulation_steps),
            "learning_rate": float(trainer.args.learning_rate),
            "warmup_ratio": float(trainer.args.warmup_ratio),
            "lr_scheduler_type": str(getattr(trainer.args.lr_scheduler_type, "value", trainer.args.lr_scheduler_type)),
            "optim": str(getattr(trainer.args.optim, "value", trainer.args.optim)),
            "max_grad_norm": float(trainer.args.max_grad_norm),
            "bf16": bool(trainer.args.bf16),
            "fp16": bool(trainer.args.fp16),
            "gradient_checkpointing": bool(trainer.args.gradient_checkpointing),
            "activation_offloading": bool(init_report.get("activation_offloading", False)),
            "activation_offloading_backend": init_report.get("activation_offloading_backend", "disabled"),
            "trl_async_activation_offloading": bool(getattr(trainer.args, "activation_offloading", False)),
            "save_strategy": str(getattr(trainer.args.save_strategy, "value", trainer.args.save_strategy)),
            "logging_steps": int(trainer.args.logging_steps),
            "seed": int(trainer.args.seed),
            "data_seed": int(trainer.args.data_seed),
            "packing": bool(getattr(trainer.args, "packing", False)),
            "loss_type": str(getattr(getattr(trainer.args, "loss_type", None), "value", getattr(trainer.args, "loss_type", None)) or "chunked_nll_default"),
        },
        "init_report": init_report,
    }
    rrc_path = formal_dir / "resolved_runtime_config.json"
    rrc_path.write_text(json.dumps(resolved_runtime_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"RESOLVED RUNTIME CONFIG ({model_name}): {json.dumps(resolved_runtime_config['trainer_args_resolved'])}")
    retry_hf(
        lambda: store.upload_file(rrc_path, f"{remote_prefix}/resolved_runtime_config.json", commit_message=f"Upload {model_name} resolved runtime config"),
        "upload resolved_runtime_config.json",
    )

    # =========================================================================
    # MANDATORY FAIL-CLOSED BF16 GRADIENT PARITY GATE (INC-A4b-001 GUARD)
    # =========================================================================
    from contextlib import nullcontext
    import torch.nn.functional as F

    trainer.model.train()
    if getattr(trainer.args, "gradient_checkpointing", False):
        trainer.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(trainer.model, "enable_input_require_grads"):
            trainer.model.enable_input_require_grads()
    offload_ctx = getattr(trainer, "maybe_activation_offload_context", None) or nullcontext()
    dev = next(trainer.model.parameters()).device

    # Choose a real medium-length training sample (~2000-4000 tok) so exact pure-PyTorch CE fits easily in VRAM
    med_candidates = [r for r in train_rows if 1500 <= len(r["input_ids"]) <= 4500]
    parity_row = sorted(med_candidates or train_rows, key=lambda r: len(r["input_ids"]))[0]
    log(
        f"[GRAD-PARITY-CHECK] Verifying lossless BF16 gradients on real sample "
        f"{parity_row['record_id']} ({len(parity_row['input_ids'])} tok)..."
    )
    _p_ids = torch.tensor([parity_row["input_ids"]], dtype=torch.long, device=dev)
    _p_attn = torch.tensor([parity_row["attention_mask"]], dtype=torch.long, device=dev)
    _p_labs = torch.tensor([parity_row["labels"]], dtype=torch.long, device=dev)

    # 1. Exact pure-PyTorch CE reference (GC=True, offload=False; only project valid supervised tokens so L4 never OOMs)
    trainer.model.zero_grad(set_to_none=True)
    _base_causal = trainer.model.get_base_model() if hasattr(trainer.model, "get_base_model") else trainer.model
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ref_h = _base_causal.model(input_ids=_p_ids, attention_mask=_p_attn, use_cache=False).last_hidden_state[:, :-1, :]
        _ref_targets = _p_labs[:, 1:]
        _ref_valid = _ref_targets != -100
        _ref_logits = _base_causal.lm_head(_ref_h[_ref_valid]).float()
        _ref_loss = F.cross_entropy(_ref_logits, _ref_targets[_ref_valid], reduction="mean")
    _ref_loss.backward()
    _g_ref = torch.cat([p.grad.detach().float().cpu().reshape(-1) for p in trainer.model.parameters() if p.requires_grad])
    _ref_loss_val = float(_ref_loss.item())
    trainer.model.zero_grad(set_to_none=True)
    del _ref_h, _ref_logits, _ref_targets, _ref_valid, _ref_loss
    torch.cuda.empty_cache()

    # 2. Exact active training path (trainer.compute_loss + active maybe_activation_offload_context)
    with offload_ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _act_loss = trainer.compute_loss(
            trainer.model, {"input_ids": _p_ids, "attention_mask": _p_attn, "labels": _p_labs}
        )
    _act_loss.backward()
    _g_act = torch.cat([p.grad.detach().float().cpu().reshape(-1) for p in trainer.model.parameters() if p.requires_grad])
    _act_loss_val = float(_act_loss.item())
    trainer.model.zero_grad(set_to_none=True)
    del _p_ids, _p_attn, _p_labs, _act_loss
    torch.cuda.empty_cache()

    _cos_sim = float(F.cosine_similarity(_g_act.unsqueeze(0), _g_ref.unsqueeze(0)).item())
    _max_abs_diff = float((_g_act - _g_ref).abs().max().item())
    _ref_norm = float(_g_ref.norm().item())
    _act_norm = float(_g_act.norm().item())
    _abs_loss_diff = abs(_act_loss_val - _ref_loss_val)
    del _g_ref, _g_act
    grad_parity_check = {
        "sample_record_id": parity_row["record_id"],
        "sample_tokens": len(parity_row["input_ids"]),
        "activation_offloading_backend": init_report.get("activation_offloading_backend", "disabled"),
        "ref_loss": round(_ref_loss_val, 6),
        "active_loss": round(_act_loss_val, 6),
        "abs_loss_diff": round(_abs_loss_diff, 8),
        "ref_grad_l2": round(_ref_norm, 6),
        "active_grad_l2": round(_act_norm, 6),
        "grad_cosine_similarity": round(_cos_sim, 6),
        "grad_max_abs_diff": round(_max_abs_diff, 6),
        "passed": bool(_cos_sim >= 0.9995 and _abs_loss_diff < 1e-4),
    }
    log(f"[GRAD-PARITY-CHECK] Result: {json.dumps(grad_parity_check)}")
    if not grad_parity_check["passed"]:
        raise RuntimeError(f"FAIL-CLOSED GRADIENT PARITY GATE FAILED: {grad_parity_check}")

    resolved_runtime_config["grad_parity_check"] = grad_parity_check
    rrc_path.write_text(json.dumps(resolved_runtime_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    retry_hf(
        lambda: store.upload_file(rrc_path, f"{remote_prefix}/resolved_runtime_config.json", commit_message=f"Update {model_name} resolved runtime config with grad parity gate"),
        "re-upload resolved_runtime_config.json",
    )

    # =========================================================================
    # FAIL-FAST LONGEST-SAMPLE MEMORY CHECK (ZERO WEIGHT UPDATE, WITH GC + ACTIVE OFFLOAD!)
    # =========================================================================
    longest_row = max(train_rows, key=lambda r: len(r["input_ids"]))
    log(f"[MEM-CHECK] Verifying longest sample fits in VRAM: {longest_row['record_id']} ({len(longest_row['input_ids'])} tok)...")
    torch.cuda.reset_peak_memory_stats()
    _ids = torch.tensor([longest_row["input_ids"]], dtype=torch.long, device=dev)
    _attn = torch.tensor([longest_row["attention_mask"]], dtype=torch.long, device=dev)
    _labs = torch.tensor([longest_row["labels"]], dtype=torch.long, device=dev)
    with offload_ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _loss = trainer.compute_loss(trainer.model, {"input_ids": _ids, "attention_mask": _attn, "labels": _labs})
    _loss.backward()
    trainer.model.zero_grad(set_to_none=True)
    del _ids, _attn, _labs, _loss
    torch.cuda.empty_cache()
    mem_check_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    log(f"[MEM-CHECK] PASSED! Longest sample ({len(longest_row['input_ids'])} tok) peak VRAM = {mem_check_mb} MB (zero weight update)")

    # =========================================================================
    # FORMAL TRAINING
    # =========================================================================
    log(f"=== STARTING FORMAL TRAINING: {model_name} (run_id={run_id}) ===")
    trainer.model.train()
    set_seed(1)
    torch.cuda.reset_peak_memory_stats()
    t_train = time.monotonic()
    train_res = trainer.train()
    train_wall_s = round(time.monotonic() - t_train, 3)

    # =========================================================================
    # PRIORITY #1: SAVE, RELOAD-VERIFY, PERSIST TO HF & READ-BACK VERIFY FINAL CHECKPOINT BEFORE ANY NLL!
    # =========================================================================
    final_dir = formal_dir / "checkpoints/final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    trainer.state.save_to_json(str(final_dir / "trainer_state.json"))
    shutil.copy2(rrc_path, final_dir / "resolved_runtime_config.json")
    if trainer.optimizer is not None:
        torch.save(trainer.optimizer.state_dict(), final_dir / "optimizer.pt")
    if trainer.lr_scheduler is not None:
        torch.save(trainer.lr_scheduler.state_dict(), final_dir / "scheduler.pt")
    strip_all_readmes(final_dir)

    post_fp = snapshot_model_fingerprints(trainer.model)
    delta_sq = 0.0
    changed_tensors = 0
    max_abs = 0.0
    for name, pre_arr in pre_fp["_lora"].items():
        diff = post_fp["_lora"][name] - pre_arr
        delta_sq += float((diff * diff).sum().item())
        d_max = float(diff.abs().max().item()) if diff.numel() else 0.0
        if d_max > 0.0:
            changed_tensors += 1
        if d_max > max_abs:
            max_abs = d_max

    peak_mem_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    steps_logged = [
        json.loads(ln)
        for ln in (formal_dir / "optimizer_steps.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert int(train_res.global_step) == 93, f"Expected exact 93 optimizer steps, got {train_res.global_step}"
    assert len(steps_logged) == 93, f"Expected 93 logged steps, got {len(steps_logged)}"
    assert pre_fp["base_sample_sha256"] == post_fp["base_sample_sha256"], "Frozen base weights mutated!"
    assert pre_fp["lora_exact_sha256"] != post_fp["lora_exact_sha256"], "LoRA weights unchanged!"
    assert all(math.isfinite(s["loss"]) for s in steps_logged), "Non-finite loss!"
    assert all(s["grad_norm"] is not None and math.isfinite(s["grad_norm"]) for s in steps_logged), "Non-finite grad_norm!"

    # Verify saved final adapter safetensors matches in-memory post-train LoRA tensors EXACTLY (max_abs_diff == 0.0)!
    from safetensors.torch import load_file as load_safetensors
    saved_sd = load_safetensors(str(final_dir / "adapter_model.safetensors"))
    reload_max_diff = 0.0
    reload_checked = 0
    for k_saved, t_saved in saved_sd.items():
        # Map saved key (e.g. base_model.model...lora_A.weight) to in-memory parameter key (...lora_A.default.weight)
        k_mem = k_saved.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
        assert k_mem in post_fp["_lora"], f"Saved tensor {k_saved} not found in post_fp!"
        d = float((t_saved.float() - post_fp["_lora"][k_mem]).abs().max().item())
        reload_max_diff = max(reload_max_diff, d)
        reload_checked += 1
    assert reload_checked == post_fp["lora_tensors"], f"Expected {post_fp['lora_tensors']} LoRA tensors, checked {reload_checked}"
    assert reload_max_diff == 0.0, f"Saved final adapter diverged from in-memory model: max_diff={reload_max_diff}"
    log(f"[INTEGRITY] Saved final adapter matches in-memory weights EXACTLY ({reload_checked} tensors, max_abs_diff=0.0)")

    # Persist checkpoints/final to HF & read-back verify IMMEDIATELY BEFORE NLL!
    persist_ver = persist_and_verify_final_checkpoint(
        store=store,
        remote_prefix=remote_prefix,
        final_dir=final_dir,
        model_name=model_name,
        run_id=run_id,
    )
    pv_path = formal_dir / "persistence_verification.json"
    pv_path.write_text(json.dumps(persist_ver, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Save & upload train summary + step logs immediately too
    train_summary = {
        "schema_version": "sft-v2-train-summary-a4b-v1",
        "run_id": run_id,
        "model_key": model_key,
        "research_model_name": model_name,
        "versions": versions,
        "global_step": int(train_res.global_step),
        "training_loss": float(train_res.training_loss),
        "metrics": dict(train_res.metrics),
        "total_samples_consumed": sum(s["samples_in_step"] for s in steps_logged),
        "total_supervised_tokens_consumed": sum(s["supervised_tokens_in_step"] for s in steps_logged),
        "total_input_tokens_consumed": sum(s["input_tokens_in_step"] for s in steps_logged),
        "warmup_steps_observed": sum(1 for i in range(len(steps_logged) - 1) if steps_logged[i + 1]["learning_rate"] > steps_logged[i]["learning_rate"]) + 1,
        "peak_lr_observed": max(s["learning_rate"] for s in steps_logged),
        "final_lr_observed": steps_logged[-1]["learning_rate"],
        "train_wall_time_s": train_wall_s,
        "cuda_max_memory_allocated_mb": peak_mem_mb,
        "base_weights_unchanged": True,
        "pre_train_base_sample_sha256": pre_fp["base_sample_sha256"],
        "post_train_base_sample_sha256": post_fp["base_sample_sha256"],
        "lora_weights_updated": True,
        "pre_train_lora_exact_sha256": pre_fp["lora_exact_sha256"],
        "post_train_lora_exact_sha256": post_fp["lora_exact_sha256"],
        "pre_train_lora_l2_norm": round(pre_fp["lora_l2_norm"], 6),
        "post_train_lora_l2_norm": round(post_fp["lora_l2_norm"], 6),
        "lora_delta_l2_norm": round(math.sqrt(delta_sq), 6),
        "lora_delta_max_abs": round(max_abs, 8),
        "lora_tensors_changed": changed_tensors,
        "lora_tensors_total": pre_fp["lora_tensors"],
        "local_reload_max_abs_diff": reload_max_diff,
        "final_adapter_model_sha256": sha256_file(final_dir / "adapter_model.safetensors"),
        "final_adapter_config_sha256": sha256_file(final_dir / "adapter_config.json"),
        "hf_readback_verified": persist_ver["hf_readback_verified"],
        "grad_parity_check": grad_parity_check,
        "mem_check_peak_mb": mem_check_mb,
        "epoch_backups": epoch_backups,
    }
    ts_path = formal_dir / "sft_v2_train_summary.json"
    ts_path.write_text(json.dumps(train_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for fname in (
        "sft_v2_init_report.json",
        "sft_v2_train_summary.json",
        "optimizer_steps.jsonl",
        "persistence_verification.json",
        "resolved_runtime_config.json",
    ):
        fp = formal_dir / fname
        if fp.is_file():
            retry_hf(
                lambda p=fp, n=fname: store.upload_file(p, f"{remote_prefix}/{n}", commit_message=f"Upload {model_name} {n}"),
                f"upload {fname}",
            )
    log(f"=== {model_name} CHECKPOINT & TRAINING LOGS 100% PERSISTED AND READ-BACK VERIFIED ON HF! ===")

    # =========================================================================
    # POST-TRAINING DIAGNOSTIC NLL (STRICTLY BOUND TO EXACT VERIFIED FINAL WEIGHTS!)
    # =========================================================================
    log(f"=== COMPUTING POST-TRAINING DIAGNOSTIC NLL FOR {model_name} FINAL (COMMON 267 SET) ===")
    nll_final = compute_diagnostic_nll(
        trainer.model,
        diag_rows,
        diag_examples,
        tag=f"{model_key}_final_step93_{train_summary['final_adapter_model_sha256'][:12]}",
        view3_ids=view3_ids,
        heldout_ids=heldout_ids,
    )
    nll_report = {
        "schema_version": "stage-a4b-model-nll-common267-v1",
        "run_id": run_id,
        "model_key": model_key,
        "model_name": model_name,
        "exact_bound_adapter_sha256": train_summary["final_adapter_model_sha256"],
        "exact_bound_post_train_lora_sha256": train_summary["post_train_lora_exact_sha256"],
        "global_step": 93,
        "final_nll": nll_final,
    }
    nll_path = formal_dir / f"nll_{model_key}_final.json"
    nll_path.write_text(json.dumps(nll_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    retry_hf(
        lambda: store.upload_file(nll_path, f"{remote_prefix}/nll_{model_key}_final.json", commit_message=f"Upload {model_name} final common-267 NLL"),
        f"upload nll_{model_key}_final.json",
    )
    log(f"POST-TRAIN {model_name} NLL by slice: {json.dumps({k: v['mean_nll'] for k, v in nll_final['by_slice'].items()})}")

    retry_hf(
        lambda: store.upload_file(LOG_PATH, f"{remote_prefix}/train.log", commit_message=f"Upload {model_name} train.log"),
        "upload train.log",
    )
    log(f"=== ALL STAGE A4B {model_name} WORK COMPLETED & VERIFIED! ===")


def main() -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu_smoke", "train_m1", "train_m2"), required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-unassign", action="store_true")
    args = parser.parse_args()

    run_id = args.run_id or f"a4b_{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}"
    load_colab_env()
    store: HFCheckpointStore | None = None
    try:
        log(f"Starting Stage A4b Colab runner (mode={args.mode}, run_id={run_id})")
        versions = ensure_pinned_packages()
        store = HFCheckpointStore(run_prefix="stage_a4b")
        ws, e1_dir = download_and_unpack_workspace(store)
        if args.mode == "cpu_smoke":
            run_cpu_smoke(store, ws, versions)
        elif args.mode == "train_m1":
            run_formal_training(model_key="m1", store=store, ws=ws, e1_dir=e1_dir, versions=versions, run_id=run_id)
        elif args.mode == "train_m2":
            run_formal_training(model_key="m2", store=store, ws=ws, e1_dir=e1_dir, versions=versions, run_id=run_id)
        return 0
    except Exception:
        tb = traceback.format_exc()
        ERR_PATH.write_text(tb, encoding="utf-8")
        log(f"FATAL ERROR:\n{tb}")
        try:
            if store is None:
                store = HFCheckpointStore(run_prefix="stage_a4b")
            store.upload_file(ERR_PATH, f"logs/{run_id}_error_traceback.log", commit_message="Upload error traceback")
            if LOG_PATH.is_file():
                store.upload_file(LOG_PATH, f"logs/{run_id}_train.log", commit_message="Upload train log on error")
        except Exception as upload_exc:
            log(f"Failed to upload error logs: {upload_exc}")
        raise
    finally:
        if not args.no_unassign:
            release_colab_runtime()


if __name__ == "__main__":
    raise SystemExit(main())
