#!/usr/bin/env python3
"""Colab remote runner for Stage A4a SFT-V2:
  - `--mode cpu_smoke`: 0-GPU pure-CPU smoke test (mandatory per AGENTS.md & SKILL.md)
  - `--mode full_gpu`: Real A100 BF16 Engineering Preflight (WP-A4a.0-2 §2.4, 12 assertions)
                       -> strict memory reset & untouched re-init
                       -> §3.3 pre-training diagnostic NLL
                       -> WP-A4a.1 formal 2-epoch adapter_continue training (30 steps)
                       -> §3.3 post-training diagnostic NLL (Epoch 1 & Epoch 2 Final)
                       -> HF private repo artifact upload & dual-safeguard runtime release.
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

# Ensure /content is importable for hf_checkpoint.py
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


def ensure_pinned_packages(install_torch_exact: bool = False) -> dict[str, Any]:
    """Verify/install pinned transformers/trl/peft/accelerate/datasets BEFORE importing them (using importlib.metadata)."""
    import importlib.metadata as md

    need_install = []
    for pkg, ver in PINNED_PKGS.items():
        try:
            cur = md.version(pkg)
            if cur != ver:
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

    # Remove incompatible preinstalled torchao (<0.16.0) that breaks peft==0.19.1 dispatcher (we train in pure BF16, never using torchao)
    try:
        tao_ver = md.version("torchao")
        major_minor = tuple(int(x) for x in tao_ver.split(".")[:2] if x.isdigit())
        if major_minor < (0, 16):
            log(f"Removing incompatible preinstalled torchao=={tao_ver} (conflicts with peft==0.19.1, unused for BF16 LoRA)...")
            ucmd = ["uv", "pip", "uninstall", "--system", "torchao"] if shutil.which("uv") else [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"]
            subprocess.run(ucmd, check=True)
            importlib.invalidate_caches()
    except md.PackageNotFoundError:
        pass

    import torch

    log(f"Runtime torch={torch.__version__}, cuda={torch.version.cuda}, cuda_avail={torch.cuda.is_available()}")

    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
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
    log(f"Verified pinned runtime versions: {json.dumps(versions)}")
    return versions


def download_and_unpack_workspace(store: HFCheckpointStore) -> tuple[Path, Path]:
    ws = Path("/content/shop-rl-a4a")
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)

    dl_dir = Path("/content/hf_inputs")
    dl_dir.mkdir(parents=True, exist_ok=True)
    tar_local = Path(store.download_file("inputs/a4a_code_and_data.tar.gz", dl_dir, force_download=True))
    with tarfile.open(tar_local, "r:gz") as tf:
        tf.extractall(ws)

    e1_dir = Path("/content/models/e1_adapter")
    if e1_dir.exists():
        shutil.rmtree(e1_dir)
    e1_dir.mkdir(parents=True, exist_ok=True)
    for fname, expected_sha in EXPECTED_E1_ADAPTER_SHA256.items():
        p = Path(store.download_file(f"inputs/e1_adapter/{fname}", dl_dir, force_download=True))
        dst = e1_dir / fname
        shutil.copy2(p, dst)
        actual_sha = sha256_file(dst)
        if actual_sha != expected_sha:
            raise RuntimeError(f"E1 adapter {fname} SHA mismatch: {actual_sha} != {expected_sha}")
    log(f"Unpacked workspace -> {ws} and verified E1 adapter SHA-256 ({e1_dir})")
    return ws, e1_dir


def download_and_verify_qwen3_base() -> Path:
    from huggingface_hub import snapshot_download

    base_dir = Path("/content/models/Qwen3-8B")
    t0 = time.monotonic()
    log("Downloading / verifying Qwen/Qwen3-8B from Hugging Face Hub...")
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


def run_cpu_smoke(store: HFCheckpointStore, ws: Path, versions: dict[str, Any]) -> None:
    """Mandatory pure-CPU smoke test verifying TRL SFTTrainer + PEFT adapter_continue + HF round-trip."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM, PreTrainedTokenizerFast

    sys.path.insert(0, str(ws / "src"))
    from training.sft_v2 import SFTV2ConfigSpec, build_sft_v2_trainer
    from training.sft_v2_data import load_sft_v2_selection_view

    # 1. Verify View3-A4a-rev1 formal manifest loading & governance gate
    examples, gov = load_sft_v2_selection_view(
        master_pool_jsonl=ws / "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl",
        selection_manifest_json=ws / "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json",
        registry_path=ws / "experiments/phase2/governance/task_governance_registry.csv.gz",
        require_formal_approval=True,
    )
    assert len(examples) == 119 and gov["violation_count"] == 0
    log(f"[CPU-SMOKE] View3-A4a-rev1 formal manifest & governance verified: {len(examples)} samples, 0 violations")

    # 2. Build tiny Qwen3 model + initial LoRA adapter on disk, then test real TRL SFTTrainer adapter_continue
    smoke_dir = Path("/content/cpu_smoke_tmp")
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True)

    tiny_cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    torch.manual_seed(1)
    tiny_base = Qwen3ForCausalLM(tiny_cfg)
    init_adapter_dir = smoke_dir / "init_adapter"
    lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    peft_init = get_peft_model(tiny_base, lora_cfg)
    peft_init.save_pretrained(str(init_adapter_dir))
    del peft_init, tiny_base

    # Fresh base for adapter_continue
    torch.manual_seed(1)
    fresh_base = Qwen3ForCausalLM(tiny_cfg)

    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {f"tok_{i}": i for i in range(256)}
    vocab["<pad>"] = 0
    vocab["<eos>"] = 1
    backend_tok = HFTokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    backend_tok.pre_tokenizer = Whitespace()
    smoke_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend_tok,
        pad_token="<pad>",
        eos_token="<eos>",
        model_max_length=512,
    )

    # Variable-length rows with Turn-Mask -100, 3 samples with eff_bs=2 -> 2 optimizer steps (full=2, partial=1)
    ds = Dataset.from_list([
        {"input_ids": [2, 3, 4, 5, 6, 1], "labels": [-100, -100, 4, 5, 6, 1], "attention_mask": [1]*6},
        {"input_ids": [2, 7, 8, 9, 10, 11, 12, 1], "labels": [-100, -100, -100, 9, 10, -100, 12, 1], "attention_mask": [1]*8},
        {"input_ids": [2, 13, 14, 15, 1], "labels": [-100, 13, 14, 15, 1], "attention_mask": [1]*5},
    ])

    spec = SFTV2ConfigSpec(
        output_dir=smoke_dir / "run",
        init_mode="adapter_continue",
        base_model_path="tiny_qwen3",
        init_adapter_path=str(init_adapter_dir),
        num_train_epochs=1.0,
        learning_rate=1e-4,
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
        base_model=fresh_base,
        tokenizer=smoke_tok,
        train_dataset=ds,
        config=spec,
        use_cpu=True,
    )
    assert init_report["pass_peft_config_to_trainer"] is False
    assert init_report["non_lora_trainable_count"] == 0
    assert list(trainer.model.peft_config.keys()) == ["default"]

    # Check collator preserves exact input_ids & -100 labels
    dl_iter = iter(trainer.get_train_dataloader())
    b0 = next(dl_iter)
    assert "input_ids" in b0 and "labels" in b0 and "attention_mask" in b0
    assert (b0["labels"] == -100).any()

    res = trainer.train()
    assert res.global_step == 2, f"Expected 2 steps (2 + partial 1), got {res.global_step}"
    assert math.isfinite(res.training_loss)
    final_dir = smoke_dir / "run/checkpoints/final"
    trainer.save_model(str(final_dir))

    # Reload saved adapter onto fresh base
    reloaded = PeftModel.from_pretrained(Qwen3ForCausalLM(tiny_cfg), str(final_dir), is_trainable=False)
    assert "default" in reloaded.peft_config
    steps_logged = [json.loads(ln) for ln in (smoke_dir / "run/optimizer_steps.jsonl").read_text().splitlines() if ln.strip()]
    assert len(steps_logged) == 2

    smoke_report = {
        "schema_version": "stage-a4a-cpu-smoke-v1",
        "status": "PASSED",
        "versions": versions,
        "view3_a4a_rev1_samples": len(examples),
        "governance_violations": gov["violation_count"],
        "init_report": init_report,
        "global_step": res.global_step,
        "training_loss": res.training_loss,
        "optimizer_steps": steps_logged,
    }
    rep_path = smoke_dir / "cpu_smoke_report.json"
    rep_path.write_text(json.dumps(smoke_report, indent=2) + "\n", encoding="utf-8")
    store.upload_file(rep_path, "smoke_cpu/cpu_smoke_report.json", commit_message="Stage A4a CPU smoke test report")
    # Read-back verification
    rb = Path(store.download_file("smoke_cpu/cpu_smoke_report.json", smoke_dir / "readback", force_download=True))
    assert json.loads(rb.read_text())["status"] == "PASSED"
    log("[CPU-SMOKE] PASSED 100% (TRL SFTTrainer + PEFT adapter_continue + partial-batch grad accum + HF round-trip)")


def compute_diagnostic_nll(
    model: Any,
    rows: list[dict[str, Any]],
    examples: list[Any],
    *,
    tag: str,
) -> dict[str, Any]:
    """Compute per-token NLL (loss) broken down by data_origin, capability_bucket, and Thought vs Action vs EOS."""
    import torch
    import torch.nn.functional as F

    model.eval()
    t0 = time.monotonic()
    # Map record_id -> example for metadata
    ex_by_id = {e.record_id: e for e in examples}

    agg_total = {"nll_sum": 0.0, "tokens": 0, "samples": 0}
    by_origin: dict[str, dict[str, float]] = defaultdict(lambda: {"nll_sum": 0.0, "tokens": 0, "samples": 0})
    by_cap: dict[str, dict[str, float]] = defaultdict(lambda: {"nll_sum": 0.0, "tokens": 0, "samples": 0})
    by_role: dict[str, dict[str, float]] = defaultdict(lambda: {"nll_sum": 0.0, "tokens": 0})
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

            # Compute logits ONLY at supervised (valid_mask) positions -> exact same NLL, <0.6 GiB peak VRAM!
            hidden = base_causal.model(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state[:, :-1, :]
            hidden_valid = hidden[valid_mask]
            logits_valid = base_causal.lm_head(hidden_valid).float()
            target_valid = target[valid_mask]
            nll_valid = F.cross_entropy(logits_valid, target_valid, reduction="none")

            rec_nll_sum = float(nll_valid.sum().item())
            agg_total["nll_sum"] += rec_nll_sum
            agg_total["tokens"] += valid_n
            agg_total["samples"] += 1

            orig = ex.data_origin
            by_origin[orig]["nll_sum"] += rec_nll_sum
            by_origin[orig]["tokens"] += valid_n
            by_origin[orig]["samples"] += 1

            # Determine A/B/C/G bucket from branch_metadata or capability_tags
            bm = ex.metadata.get("branch_metadata") or {}
            cap_bucket = bm.get("decision_category") or bm.get("capability_bucket") or bm.get("category")
            if not cap_bucket:
                tags = list(ex.capability_tags or [])
                if any(t.startswith("G_") or "query_rewrite" in t for t in tags):
                    cap_bucket = "G_query_rewrite"
                elif any(t.startswith("B_") or "wrong_product" in t or "recovery" in t for t in tags):
                    cap_bucket = "B_item_verification_recovery"
                elif any(t.startswith("A_") or "list_selection" in t for t in tags):
                    cap_bucket = "A_list_selection"
                elif any(t.startswith("C_") or "option" in t or "price" in t or "buy" in t for t in tags):
                    cap_bucket = "C_pre_purchase_decision"
                else:
                    cap_bucket = "historical_or_unclassified"
            by_cap[cap_bucket]["nll_sum"] += rec_nll_sum
            by_cap[cap_bucket]["tokens"] += valid_n
            by_cap[cap_bucket]["samples"] += 1

            # Exact Thought vs Action vs EOS token breakdown using precomputed token_roles
            roles = row.get("token_roles")
            rec_role_nll = defaultdict(lambda: [0.0, 0])
            if roles is not None:
                shifted_roles = roles[1:]
                v_list = valid_mask[0].cpu().tolist()
                valid_roles = [rname for rname, is_v in zip(shifted_roles, v_list) if is_v]
                nll_list = nll_valid.cpu().tolist()
                assert len(valid_roles) == len(nll_list)
                for rname, val in zip(valid_roles, nll_list):
                    by_role[rname]["nll_sum"] += val
                    by_role[rname]["tokens"] += 1
                    rec_role_nll[rname][0] += val
                    rec_role_nll[rname][1] += 1

            per_record.append({
                "record_id": rid,
                "task_id": ex.task_id,
                "data_origin": orig,
                "cap_bucket": cap_bucket,
                "supervised_tokens": valid_n,
                "mean_nll": round(rec_nll_sum / valid_n, 6),
                "action_mean_nll": (
                    round(rec_role_nll["action"][0] / rec_role_nll["action"][1], 6)
                    if rec_role_nll["action"][1] > 0
                    else None
                ),
                "thought_mean_nll": (
                    round(rec_role_nll["thought"][0] / rec_role_nll["thought"][1], 6)
                    if rec_role_nll["thought"][1] > 0
                    else None
                ),
            })

            del ids, attn, labs, hidden, hidden_valid, logits_valid, nll_valid
    torch.cuda.empty_cache()

    def _finalize(d: dict[str, dict[str, float]]) -> dict[str, Any]:
        out_d = {}
        for k, v in sorted(d.items()):
            toks = int(v["tokens"])
            out_d[k] = {
                **({"samples": int(v["samples"])} if "samples" in v else {}),
                "tokens": toks,
                "mean_nll": round(v["nll_sum"] / toks, 6) if toks else None,
                "mean_logprob": round(-v["nll_sum"] / toks, 6) if toks else None,
            }
        return out_d

    return {
        "tag": tag,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "overall": {
            "samples": agg_total["samples"],
            "tokens": agg_total["tokens"],
            "mean_nll": round(agg_total["nll_sum"] / agg_total["tokens"], 6) if agg_total["tokens"] else None,
        },
        "by_data_origin": _finalize(by_origin),
        "by_capability_bucket": _finalize(by_cap),
        "by_token_role": _finalize(by_role),
        "per_record": per_record,
    }


def annotate_token_roles(tokenizer: Any, example: Any, row: dict[str, Any], assistant_prefix_mode: str) -> list[str]:
    """Return per-token role label ('mask', 'thought', 'action', 'eos') aligned to row['input_ids']."""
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


def run_full_gpu(store: HFCheckpointStore, ws: Path, e1_dir: Path, versions: dict[str, Any], *, skip_preflight_and_nll: bool = False) -> None:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    sys.path.insert(0, str(ws / "src"))
    from training.sft_v2 import SFTV2ConfigSpec, build_sft_v2_trainer
    from training.sft_v2_data import (
        build_tokenized_view_and_stats,
        load_sft_v2_selection_view,
        tokenize_sft_v2_example,
        validate_sft_v2_record,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("full_gpu mode requires CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support native BF16 required by SFT-V2 contract")

    base_dir = download_and_verify_qwen3_base()
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), use_fast=True, local_files_only=True)

    pool_path = ws / "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl"
    man_path = ws / "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json"
    reg_path = ws / "experiments/phase2/governance/task_governance_registry.csv.gz"
    heldout_path = ws / "experiments/phase2/stage_a4a/data/diagnostic_heldout_train_side_records.jsonl"

    examples, gov_report = load_sft_v2_selection_view(
        master_pool_jsonl=pool_path,
        selection_manifest_json=man_path,
        registry_path=reg_path,
        allow_converted_single=False,
        allow_duplicate_lineage=False,
        require_formal_approval=True,
    )
    tokenized_rows, view_stats = build_tokenized_view_and_stats(
        tokenizer,
        examples,
        assistant_prefix_mode="empty_think_all_turns",
        max_length=32768,
        fail_on_over_length=True,
    )
    ex_by_id = {e.record_id: e for e in examples}
    for r in tokenized_rows:
        r["attention_mask"] = list(r.get("attention_mask") or ([1] * len(r["input_ids"])))
        r["token_roles"] = annotate_token_roles(tokenizer, ex_by_id[r["record_id"]], r, "empty_think_all_turns")

    # Also load held-out legal train-side diagnostic records for §3.3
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
    log(f"Tokenized View3-A4a-rev1 ({len(tokenized_rows)} rows) + held-out diagnostic ({len(heldout_rows)} rows)")

    # =========================================================================
    # PHASE 1: WP-A4a.0-2 §2.4 REAL GPU ENGINEERING PREFLIGHT (ISOLATED TMP DIR)
    # =========================================================================
    use_act_offload = versions.get("gpu_total_memory_gib", 80.0) < 30.0
    log(f"GPU VRAM={versions.get('gpu_total_memory_gib')} GiB -> lossless activation_offloading={use_act_offload}")
    preflight_report: dict[str, Any] = {}
    if not skip_preflight_and_nll:
        log("=== PHASE 1: REAL COLAB GPU PREFLIGHT (§2.4, 2 REAL OPTIMIZER STEPS) ===")
        preflight_dir = Path("/content/a4a_preflight_tmp")
        if preflight_dir.exists():
            shutil.rmtree(preflight_dir)
        preflight_dir.mkdir(parents=True)

        # Select 15 real View3-A4a-rev1 samples including the LONGEST (13,199 tok) + variable lengths -> 8 + 7 = 2 steps!
        by_len = sorted(tokenized_rows, key=lambda x: len(x["input_ids"]), reverse=True)
        preflight_subset = by_len[:3] + by_len[55:61] + by_len[-6:]  # 15 samples: 3 longest, 6 mid, 6 shortest
        assert len(preflight_subset) == 15
        preflight_ds = Dataset.from_list([
            {"input_ids": list(r["input_ids"]), "labels": list(r["labels"]), "attention_mask": list(r["attention_mask"])}
            for r in preflight_subset
        ])

        t_pf = time.monotonic()
        set_seed(1)
        torch.cuda.reset_peak_memory_stats()
        pf_base = AutoModelForCausalLM.from_pretrained(
            str(base_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        pf_spec = SFTV2ConfigSpec(
            output_dir=preflight_dir,
            init_mode="adapter_continue",
            base_model_path=str(base_dir),
            init_adapter_path=str(e1_dir),
            assistant_prefix_mode="empty_think_all_turns",
            num_train_epochs=1.0,
            learning_rate=1e-5,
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
            save_strategy="no",
            logging_steps=1,
            max_steps=2,
            seed=1,
        )
        pf_trainer, pf_init = build_sft_v2_trainer(
            base_model=pf_base,
            tokenizer=tokenizer,
            train_dataset=preflight_ds,
            config=pf_spec,
            use_cpu=False,
        )

        # Check 1-6: Double-PEFT, trainable params, DataLoader/Collator exact parity & -100 Turn-Mask preservation
        assert type(pf_trainer.model).__name__ == "PeftModelForCausalLM", type(pf_trainer.model).__name__
        assert list(pf_trainer.model.peft_config.keys()) == ["default"]
        assert pf_init["pass_peft_config_to_trainer"] is False
        assert pf_init["non_lora_trainable_count"] == 0
        assert pf_init["model_accepts_loss_kwargs"] is True

        # Verify exact DataLoader batch parity against pre-tokenized rows (no re-tokenization / label overwrite!)
        dl = pf_trainer.get_train_dataloader()
        expected_by_sig = {(len(r["input_ids"]), tuple(r["input_ids"][:12]), tuple(r["labels"][-12:])): r for r in preflight_subset}
        checked_batches = 0
        for batch in dl:
            ids_l = batch["input_ids"][0].tolist()
            labs_l = batch["labels"][0].tolist()
            attn_l = batch["attention_mask"][0].tolist()
            sig = (len(ids_l), tuple(ids_l[:12]), tuple(labs_l[-12:]))
            assert sig in expected_by_sig, "DataLoader batch altered input_ids or labels!"
            ref = expected_by_sig[sig]
            assert ids_l == ref["input_ids"], "input_ids mismatch"
            assert labs_l == ref["labels"], "labels mismatch (Turn-Mask overwritten!)"
            assert attn_l == ref["attention_mask"], "attention_mask mismatch"
            assert any(x == -100 for x in labs_l) and any(x != -100 for x in labs_l)
            checked_batches += 1
        assert checked_batches == 15

        # Check 7: Explicitly verify collator padding -100 on 2 variable-length items
        from training.sft_v2 import make_sft_v2_data_collator
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        col_check = make_sft_v2_data_collator(pad_id)([preflight_subset[0], preflight_subset[-1]])
        short_len = len(preflight_subset[-1]["input_ids"])
        long_len = len(preflight_subset[0]["input_ids"])
        assert col_check["input_ids"].shape == (2, long_len)
        assert (col_check["labels"][1, short_len:] == -100).all()
        assert (col_check["attention_mask"][1, short_len:] == 0).all()

        pf_pre_fp = snapshot_model_fingerprints(pf_trainer.model)
        pf_res = pf_trainer.train()
        pf_post_fp = snapshot_model_fingerprints(pf_trainer.model)

        pf_steps = [json.loads(ln) for ln in (preflight_dir / "optimizer_steps.jsonl").read_text().splitlines() if ln.strip()]
        assert pf_res.global_step == 2, f"Expected 2 preflight steps, got {pf_res.global_step}"
        assert len(pf_steps) == 2, f"Expected 2 logged steps, got {len(pf_steps)}"
        assert pf_steps[0]["samples_in_step"] == 8 and pf_steps[1]["samples_in_step"] == 7, (
            f"Expected full batch 8 + partial final batch 7, got {[s['samples_in_step'] for s in pf_steps]}"
        )
        for st in pf_steps:
            assert math.isfinite(st["loss"]) and st["loss"] > 0.0
            assert st["grad_norm"] is not None and math.isfinite(st["grad_norm"]) and st["grad_norm"] > 0.0

        assert pf_pre_fp["base_sample_sha256"] == pf_post_fp["base_sample_sha256"], "Frozen base weights mutated!"
        assert pf_pre_fp["lora_exact_sha256"] != pf_post_fp["lora_exact_sha256"], "LoRA weights did not update!"

        # Save & reload temporary adapter
        pf_save_dir = preflight_dir / "checkpoints/final"
        pf_trainer.save_model(str(pf_save_dir))
        saved_sha = sha256_file(pf_save_dir / "adapter_model.safetensors")
        pf_merged_check_base = pf_trainer.model.unload()
        reloaded_pf = PeftModel.from_pretrained(pf_merged_check_base, str(pf_save_dir), is_trainable=False, local_files_only=True)
        reloaded_max_diff = 0.0
        reloaded_matched_tensors = 0
        for name, p in reloaded_pf.named_parameters():
            if name in pf_post_fp["_lora"]:
                d = float((p.detach().float().cpu() - pf_post_fp["_lora"][name]).abs().max().item())
                reloaded_max_diff = max(reloaded_max_diff, d)
                reloaded_matched_tensors += 1
        assert reloaded_matched_tensors == pf_post_fp["lora_tensors"]
        assert reloaded_max_diff < 1e-4, f"Reloaded adapter weights diverged: max_diff={reloaded_max_diff}"

        pf_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        pf_wall_s = round(time.monotonic() - t_pf, 2)
        preflight_report = {
            "schema_version": "stage-a4a-colab-gpu-preflight-v1",
            "status": "PASSED",
            "versions": versions,
            "base_model_verified_sha256": EXPECTED_BASE_SHA256,
            "e1_adapter_verified_sha256": EXPECTED_E1_ADAPTER_SHA256,
            "preflight_samples": len(preflight_subset),
            "preflight_max_seq_len": max(len(r["input_ids"]) for r in preflight_subset),
            "dataloader_batches_verified_exact": checked_batches,
            "collator_padding_mask_verified": True,
            "init_report": pf_init,
            "pre_train_lora_exact_sha256": pf_pre_fp["lora_exact_sha256"],
            "post_train_lora_exact_sha256": pf_post_fp["lora_exact_sha256"],
            "optimizer_steps": pf_steps,
            "base_weights_unchanged": True,
            "lora_weights_updated": True,
            "saved_adapter_sha256": saved_sha,
            "reload_exact_match": reloaded_max_diff == 0.0,
            "reload_max_abs_diff": reloaded_max_diff,
            "reload_matched_tensors": reloaded_matched_tensors,
            "cuda_max_memory_allocated_mb": pf_peak_mb,
            "preflight_wall_time_s": pf_wall_s,
        }
        (preflight_dir / "colab_preflight_report.json").write_text(json.dumps(preflight_report, indent=2) + "\n", encoding="utf-8")
        store.upload_file(
            preflight_dir / "colab_preflight_report.json",
            "formal_run/colab_preflight_report.json",
            commit_message="Upload Stage A4a real Colab GPU preflight report (PASSED)",
        )
        log(f"=== PHASE 1 PREFLIGHT PASSED! peak_mem={pf_peak_mb} MB, wall={pf_wall_s}s, steps={len(pf_steps)} ===")

        del reloaded_pf, pf_merged_check_base, pf_trainer, pf_base, pf_pre_fp, pf_post_fp
        gc.collect()
        torch.cuda.empty_cache()
        for fname, expected_sha in EXPECTED_E1_ADAPTER_SHA256.items():
            assert sha256_file(e1_dir / fname) == expected_sha, f"Untouched E1 adapter {fname} hash check failed!"

    # =========================================================================
    # PHASE 2: FRESH FORMAL CONTROLLED SFT-V2 TRAINING (WP-A4a.1) + §3.3 NLL
    # =========================================================================
    log("=== PHASE 2: FORMAL CONTROLLED TRAINING (FRESH RE-INIT FROM UNTOUCHED E1) ===")
    formal_dir = Path("/content/a4a_formal_run")
    if formal_dir.exists():
        shutil.rmtree(formal_dir)
    formal_dir.mkdir(parents=True)

    formal_ds = Dataset.from_list([
        {"input_ids": list(r["input_ids"]), "labels": list(r["labels"]), "attention_mask": list(r["attention_mask"])}
        for r in tokenized_rows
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
        num_train_epochs=2.0,
        learning_rate=1e-5,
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
        max_steps=-1,
        seed=1,
    )
    trainer, init_report = build_sft_v2_trainer(
        base_model=base_model,
        tokenizer=tokenizer,
        train_dataset=formal_ds,
        config=spec,
        use_cpu=False,
    )
    pre_fp = snapshot_model_fingerprints(trainer.model)
    init_report["pre_train_base_sample_sha256"] = pre_fp["base_sample_sha256"]
    init_report["pre_train_lora_exact_sha256"] = pre_fp["lora_exact_sha256"]
    init_report["pre_train_lora_l2_norm"] = round(pre_fp["lora_l2_norm"], 6)
    if preflight_report:
        init_report["fresh_init_matches_preflight_initial_e1"] = (
            pre_fp["lora_exact_sha256"] == preflight_report["pre_train_lora_exact_sha256"]
        )
        assert init_report["fresh_init_matches_preflight_initial_e1"], "Formal init LoRA diverged from untouched initial E1!"
    (formal_dir / "sft_v2_init_report.json").write_text(json.dumps(init_report, indent=2) + "\n", encoding="utf-8")

    # §3.3 Pre-training diagnostic NLL (untouched E1 on View3-A4a-rev1 + held-out legal train-side)
    nll_pre_train = None
    nll_pre_heldout = None
    if not skip_preflight_and_nll:
        log("Computing §3.3 PRE-TRAINING diagnostic NLL (untouched E1)...")
        nll_pre_train = compute_diagnostic_nll(trainer.model, tokenized_rows, examples, tag="pre_train_e1_on_view3_rev1")
        nll_pre_heldout = compute_diagnostic_nll(trainer.model, heldout_rows, heldout_examples, tag="pre_train_e1_on_heldout_train_side")
        log(f"PRE-TRAIN NLL: view3_rev1={nll_pre_train['overall']['mean_nll']} | heldout={nll_pre_heldout['overall']['mean_nll']}")

    # Reset seed & peak mem right before formal training
    trainer.model.train()
    set_seed(1)
    torch.cuda.reset_peak_memory_stats()

    t_train = time.monotonic()
    train_res = trainer.train()
    train_wall_s = round(time.monotonic() - t_train, 3)

    final_dir = formal_dir / "checkpoints/final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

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

    # Verify all §3.2 integrity assertions
    assert train_res.global_step == len(steps_logged), f"Step log mismatch: {train_res.global_step} vs {len(steps_logged)}"
    assert pre_fp["base_sample_sha256"] == post_fp["base_sample_sha256"], "Base weights mutated!"
    assert pre_fp["lora_exact_sha256"] != post_fp["lora_exact_sha256"], "LoRA weights unchanged!"
    assert all(math.isfinite(s["loss"]) for s in steps_logged), "Non-finite loss detected!"
    assert all(s["grad_norm"] is not None and math.isfinite(s["grad_norm"]) for s in steps_logged), "Non-finite grad_norm!"
    total_samples_consumed = sum(s["samples_in_step"] for s in steps_logged)
    assert total_samples_consumed == len(tokenized_rows) * 2, (
        f"Expected {len(tokenized_rows)*2} sample passes over 2 epochs, got {total_samples_consumed}"
    )

    ckpt_dirs = sorted(
        (p for p in (formal_dir / "checkpoints").iterdir() if p.is_dir() and p.name.startswith("checkpoint-")),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    log(f"Formal training DONE: global_step={train_res.global_step}, loss={train_res.training_loss:.6f}, wall={train_wall_s}s, peak_mem={peak_mem_mb} MB, ckpts={[p.name for p in ckpt_dirs]}")

    # §3.3 Post-training diagnostic NLL on Epoch 2 Final & Epoch 1 (skipped if already computed in v8)
    if not skip_preflight_and_nll:
        log("Computing §3.3 POST-TRAINING diagnostic NLL (Epoch 2 Final)...")
        nll_post_e2_train = compute_diagnostic_nll(trainer.model, tokenized_rows, examples, tag="post_epoch2_final_on_view3_rev1")
        nll_post_e2_heldout = compute_diagnostic_nll(trainer.model, heldout_rows, heldout_examples, tag="post_epoch2_final_on_heldout_train_side")
        log(f"POST-EPOCH2 NLL: view3_rev1={nll_post_e2_train['overall']['mean_nll']} | heldout={nll_post_e2_heldout['overall']['mean_nll']}")

        nll_post_e1_train = None
        nll_post_e1_heldout = None
        if ckpt_dirs:
            ep1_dir = ckpt_dirs[0]
            log(f"Computing §3.3 EPOCH-1 diagnostic NLL ({ep1_dir.name})...")
            unloaded_base = trainer.model.unload()
            ep1_model = PeftModel.from_pretrained(unloaded_base, str(ep1_dir), is_trainable=False, local_files_only=True).to("cuda")
            nll_post_e1_train = compute_diagnostic_nll(ep1_model, tokenized_rows, examples, tag=f"post_epoch1_{ep1_dir.name}_on_view3_rev1")
            nll_post_e1_heldout = compute_diagnostic_nll(ep1_model, heldout_rows, heldout_examples, tag=f"post_epoch1_{ep1_dir.name}_on_heldout_train_side")
            log(f"POST-EPOCH1 NLL: view3_rev1={nll_post_e1_train['overall']['mean_nll']} | heldout={nll_post_e1_heldout['overall']['mean_nll']}")
            del ep1_model, unloaded_base
            torch.cuda.empty_cache()

        diag_nll = {
            "schema_version": "stage-a4a-diagnostic-nll-v1",
            "scope_note": (
                "Training-set NLL measures direct fitting of supervision signals only and MUST NOT be interpreted "
                "as unseen-task generalization. Held-out train-side records are 100% legal non-View3 training records "
                "(0 Dev/TEST overlap) used solely for auxiliary log-likelihood diagnostics."
            ),
            "pre_train_e1_view3": nll_pre_train,
            "post_epoch1_view3": nll_post_e1_train,
            "post_epoch2_final_view3": nll_post_e2_train,
            "pre_train_e1_heldout_train_side": nll_pre_heldout,
            "post_epoch1_heldout_train_side": nll_post_e1_heldout,
            "post_epoch2_final_heldout_train_side": nll_post_e2_heldout,
        }
        (formal_dir / "diagnostic_nll_report.json").write_text(json.dumps(diag_nll, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Remove PEFT auto-generated README.md (contains local path `/content/models/Qwen3-8B` which HF Hub rejects!)
    remote_prefix = "formal_run_export" if skip_preflight_and_nll else "formal_run"
    for rm_readme in (final_dir / "README.md",):
        if rm_readme.is_file():
            rm_readme.unlink()

    artifact_entries = []
    upload_dirs: list[tuple[Path, str]] = [(final_dir, f"{remote_prefix}/checkpoints/final")]
    for idx_c, cd in enumerate(ckpt_dirs, 1):
        clean_cd = formal_dir / f"export_epoch_{idx_c}_{cd.name}"
        clean_cd.mkdir(parents=True, exist_ok=True)
        for keep_name in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json"):
            src_f = cd / keep_name
            if src_f.is_file():
                shutil.copy2(src_f, clean_cd / keep_name)
        upload_dirs.append((clean_cd, f"{remote_prefix}/checkpoints/epoch_{idx_c}_{cd.name}"))

    for local_d, remote_rel in upload_dirs:
        for fp in sorted(local_d.rglob("*")):
            if fp.is_file():
                artifact_entries.append({
                    "remote_rel_path": f"{remote_rel}/{fp.relative_to(local_d)}",
                    "bytes": fp.stat().st_size,
                    "sha256": sha256_file(fp),
                })

    train_summary = {
        "schema_version": "sft-v2-train-summary-v1",
        "research_model_name": "E1-A4a-Continue-v1",
        "versions": versions,
        "global_step": int(train_res.global_step),
        "training_loss": float(train_res.training_loss),
        "metrics": dict(train_res.metrics),
        "total_samples_consumed": total_samples_consumed,
        "total_supervised_tokens_consumed": sum(s["supervised_tokens_in_step"] for s in steps_logged),
        "total_input_tokens_consumed": sum(s["input_tokens_in_step"] for s in steps_logged),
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
        "saved_epoch_checkpoints": [p.name for p in ckpt_dirs],
        "final_adapter_model_sha256": sha256_file(final_dir / "adapter_model.safetensors"),
        "final_adapter_config_sha256": sha256_file(final_dir / "adapter_config.json"),
    }
    (formal_dir / "sft_v2_train_summary.json").write_text(json.dumps(train_summary, indent=2) + "\n", encoding="utf-8")

    artifact_manifest = {
        "schema_version": "stage-a4a-artifact-manifest-v1",
        "hf_repo_id": store.repo_id,
        "run_prefix": "stage_a4a",
        "artifacts": artifact_entries,
    }
    (formal_dir / "artifact_manifest.json").write_text(json.dumps(artifact_manifest, indent=2) + "\n", encoding="utf-8")

    # Upload all formal artifacts to private HF repo (checkpoints FIRST, zero README.md YAML conflicts!)
    log(f"Uploading formal checkpoints (Epoch 1, Epoch 2, Final) and logs to private HF repo ({remote_prefix}/)...")
    for local_d, remote_rel in upload_dirs:
        store.upload_dir(local_d, remote_rel, commit_message=f"Upload Stage A4a {remote_rel}")

    for fname in (
        "sft_v2_init_report.json",
        "sft_v2_train_summary.json",
        "optimizer_steps.jsonl",
        "diagnostic_nll_report.json",
        "artifact_manifest.json",
    ):
        fp = formal_dir / fname
        if fp.is_file():
            store.upload_file(fp, f"{remote_prefix}/{fname}", commit_message=f"Upload Stage A4a {fname}")

    store.upload_file(LOG_PATH, f"{remote_prefix}/train.log", commit_message="Upload Stage A4a Colab train.log")
    log("=== ALL STAGE A4A COLAB GPU WORK COMPLETED & PERSISTED TO PRIVATE HF REPO ===")


def main() -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu_smoke", "full_gpu", "train_export_only"), required=True)
    parser.add_argument("--no-unassign", action="store_true")
    args = parser.parse_args()

    load_colab_env()
    store: HFCheckpointStore | None = None
    try:
        log(f"Starting Stage A4a Colab runner (mode={args.mode})")
        versions = ensure_pinned_packages()
        store = HFCheckpointStore(run_prefix="stage_a4a")
        ws, e1_dir = download_and_unpack_workspace(store)
        if args.mode == "cpu_smoke":
            run_cpu_smoke(store, ws, versions)
        elif args.mode == "train_export_only":
            run_full_gpu(store, ws, e1_dir, versions, skip_preflight_and_nll=True)
        else:
            run_full_gpu(store, ws, e1_dir, versions, skip_preflight_and_nll=False)
        return 0
    except Exception:
        tb = traceback.format_exc()
        ERR_PATH.write_text(tb, encoding="utf-8")
        log(f"FATAL ERROR:\n{tb}")
        try:
            if store is None:
                store = HFCheckpointStore(run_prefix="stage_a4a")
            store.upload_file(ERR_PATH, f"logs/{args.mode}_error_traceback.log", commit_message="Upload error traceback")
            if LOG_PATH.is_file():
                store.upload_file(LOG_PATH, f"logs/{args.mode}_train.log", commit_message="Upload train log on error")
        except Exception as upload_exc:
            log(f"Failed to upload error logs: {upload_exc}")
        raise
    finally:
        if not args.no_unassign:
            release_colab_runtime()


if __name__ == "__main__":
    raise SystemExit(main())
