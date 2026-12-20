#!/usr/bin/env python3
"""Phase II Stage A2.4 / A4a: Isolated SFT-V2 Training & Dry-Run Preflight Entrypoint.

Strictly isolated from Phase I frozen `scripts/train_sft.py`.
Supports:
  - `--dry-run`: runs full Phase II governance gate, Master Pool + selection_manifest
    projection (with duplicate-lineage guard), Qwen3 Turn-Masked tokenization, over-length
    rejection check, dual-metric & Thought/Action/capability statistics, and config validation
    WITHOUT launching GPU training.
  - Full training execution (reserved for authorized Stage A4a/A4b remote GPU runs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH
from training.sft_v2 import (
    ALLOWED_INIT_MODES,
    SFTV2ConfigSpec,
    assert_formal_training_authorized,
    build_sft_v2_trainer,
)
from training.sft_v2_data import (
    ALLOWED_ASSISTANT_PREFIX_MODES,
    build_tokenized_view_and_stats,
    load_sft_v2_selection_view,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SFT-V2 isolated training & dry-run preflight entrypoint")
    p.add_argument("--master-pool", required=True, help="Path to SFT-V2 master pool JSONL")
    p.add_argument("--selection-manifest", required=True, help="Path to SFT-V2 selection_manifest.json")
    p.add_argument("--tokenizer-path", required=True, help="Local Qwen3 tokenizer/model path")
    p.add_argument("--base-model-path", default=None, help="Optional separate base model path (defaults to --tokenizer-path)")
    p.add_argument("--output-dir", required=True, help="Output directory for dry-run report / checkpoints")
    p.add_argument("--registry-path", default=str(REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH))
    p.add_argument("--init-mode", choices=ALLOWED_INIT_MODES, default="base_fresh_lora")
    p.add_argument("--init-adapter-path", default=None)
    p.add_argument("--assistant-prefix-mode", choices=ALLOWED_ASSISTANT_PREFIX_MODES, default="empty_think_all_turns")
    p.add_argument("--num-train-epochs", type=float, default=2.0)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.0)
    p.add_argument("--max-length", type=int, default=32768)
    p.add_argument("--per-device-train-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=32)
    p.add_argument("--effective-batch-size", type=int, default=32)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    p.add_argument("--save-strategy", choices=("steps", "epoch", "no"), default="steps")
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--activation-offloading", action="store_true")
    p.add_argument("--allow-duplicate-lineage", action="store_true")
    p.add_argument("--allow-converted-single", action="store_true")
    p.add_argument("--fail-on-over-length", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Verify governance, tokenization, stats, and config without training")
    p.add_argument(
        "--authorize-formal-training",
        action="store_true",
        help="Explicit authorization guard required for non-dry-run formal training (must also pair with an approved manifest)",
    )
    return p.parse_args(argv)


def _snapshot_param_fingerprints(model: Any) -> dict[str, Any]:
    """Compute lightweight deterministic fingerprints of frozen base weights vs trainable LoRA weights."""
    import torch

    base_hasher = hashlib.sha256()
    lora_hasher = hashlib.sha256()
    lora_sq_sum = 0.0
    lora_tensors: dict[str, Any] = {}
    base_count = 0
    lora_count = 0
    for name, param in model.named_parameters():
        with torch.no_grad():
            if param.requires_grad:
                arr = param.detach().float().cpu()
                lora_sq_sum += float((arr * arr).sum().item())
                lora_hasher.update(name.encode("utf-8"))
                lora_hasher.update(arr.numpy().tobytes())
                lora_tensors[name] = arr.clone()
                lora_count += 1
            else:
                # Hash shape + deterministic slice of every frozen parameter to detect any unintended mutation
                flat = param.detach().reshape(-1)
                step = max(1, flat.numel() // 64)
                sample = flat[::step][:64].float().cpu().numpy().tobytes()
                base_hasher.update(name.encode("utf-8"))
                base_hasher.update(sample)
                base_count += 1
    return {
        "base_param_tensors": base_count,
        "base_sample_sha256": base_hasher.hexdigest(),
        "lora_param_tensors": lora_count,
        "lora_exact_sha256": lora_hasher.hexdigest(),
        "lora_l2_norm": math.sqrt(lora_sq_sum),
        "_lora_tensors": lora_tensors,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fail-closed guard BEFORE loading weights if invoked without --dry-run and without formal authorization
    manifest_peek = json.loads(Path(args.selection_manifest).read_text(encoding="utf-8"))
    assert_formal_training_authorized(
        dry_run=bool(args.dry_run),
        authorize_formal_training=bool(args.authorize_formal_training),
        manifest_approval_status=manifest_peek.get("approval_status") if isinstance(manifest_peek, dict) else None,
    )

    base_model_path = args.base_model_path or args.tokenizer_path
    spec = SFTV2ConfigSpec(
        output_dir=out_dir,
        init_mode=args.init_mode,
        base_model_path=base_model_path,
        init_adapter_path=args.init_adapter_path,
        assistant_prefix_mode=args.assistant_prefix_mode,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        effective_batch_size=args.effective_batch_size,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=tuple(x.strip() for x in args.target_modules.split(",") if x.strip()),
        gradient_checkpointing=not bool(args.no_gradient_checkpointing),
        activation_offloading=bool(args.activation_offloading),
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    spec.validate()

    examples, gov_report = load_sft_v2_selection_view(
        master_pool_jsonl=args.master_pool,
        selection_manifest_json=args.selection_manifest,
        registry_path=args.registry_path,
        allow_converted_single=args.allow_converted_single,
        allow_duplicate_lineage=args.allow_duplicate_lineage,
        require_formal_approval=not bool(args.dry_run),
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    tokenized_rows, view_stats = build_tokenized_view_and_stats(
        tokenizer,
        examples,
        assistant_prefix_mode=spec.assistant_prefix_mode,
        max_length=spec.max_length,
        fail_on_over_length=args.fail_on_over_length,
    )

    preflight_report = {
        "schema_version": "sft-v2-preflight-report-v1",
        "dry_run": bool(args.dry_run),
        "config": {
            "init_mode": spec.init_mode,
            "base_model_path": spec.base_model_path,
            "init_adapter_path": spec.init_adapter_path,
            "assistant_prefix_mode": spec.assistant_prefix_mode,
            "num_train_epochs": spec.num_train_epochs,
            "learning_rate": spec.learning_rate,
            "warmup_ratio": spec.warmup_ratio,
            "lr_scheduler_type": "linear",
            "optim": "adamw_torch",
            "max_grad_norm": 1.0,
            "max_length": spec.max_length,
            "effective_batch_size": spec.effective_batch_size,
            "per_device_train_batch_size": spec.per_device_train_batch_size,
            "gradient_accumulation_steps": spec.gradient_accumulation_steps,
            "lora_r": spec.lora_r,
            "lora_alpha": spec.lora_alpha,
            "lora_dropout": spec.lora_dropout,
            "target_modules": list(spec.target_modules),
            "gradient_checkpointing": spec.gradient_checkpointing,
            "activation_offloading": spec.activation_offloading,
            "save_strategy": spec.save_strategy,
            "save_steps": spec.save_steps,
            "logging_steps": spec.logging_steps,
            "max_steps": spec.max_steps,
            "seed": spec.seed,
        },
        "governance_report": gov_report,
        "view_statistics": view_stats,
    }
    report_path = out_dir / "sft_v2_preflight_report.json"
    report_path.write_text(json.dumps(preflight_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(preflight_report, ensure_ascii=False, indent=2))

    if args.dry_run:
        return

    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, set_seed

    set_seed(spec.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train_ds = Dataset.from_list([
        {
            "input_ids": list(r["input_ids"]),
            "labels": list(r["labels"]),
            "attention_mask": list(r.get("attention_mask") or ([1] * len(r["input_ids"]))),
        }
        for r in tokenized_rows
    ])

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    trainer, init_report = build_sft_v2_trainer(
        base_model=base_model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        config=spec,
        use_cpu=False,
    )

    pre_fp = _snapshot_param_fingerprints(trainer.model)
    init_report["pre_train_base_sample_sha256"] = pre_fp["base_sample_sha256"]
    init_report["pre_train_lora_exact_sha256"] = pre_fp["lora_exact_sha256"]
    init_report["pre_train_lora_l2_norm"] = round(pre_fp["lora_l2_norm"], 6)
    (out_dir / "sft_v2_init_report.json").write_text(
        json.dumps(init_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    t0 = time.monotonic()
    train_result = trainer.train()
    train_wall_s = round(time.monotonic() - t0, 3)

    final_dir = out_dir / "checkpoints/final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    post_fp = _snapshot_param_fingerprints(trainer.model)
    delta_sq_sum = 0.0
    changed_tensors = 0
    max_abs_delta = 0.0
    for name, pre_arr in pre_fp["_lora_tensors"].items():
        diff = post_fp["_lora_tensors"][name] - pre_arr
        d_sq = float((diff * diff).sum().item())
        d_max = float(diff.abs().max().item()) if diff.numel() else 0.0
        delta_sq_sum += d_sq
        if d_max > 0.0:
            changed_tensors += 1
        if d_max > max_abs_delta:
            max_abs_delta = d_max

    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
    )
    train_summary = {
        "schema_version": "sft-v2-train-summary-v1",
        "global_step": int(train_result.global_step),
        "training_loss": float(train_result.training_loss),
        "metrics": dict(train_result.metrics),
        "train_wall_time_s": train_wall_s,
        "cuda_max_memory_allocated_mb": peak_mem_mb,
        "base_weights_unchanged": pre_fp["base_sample_sha256"] == post_fp["base_sample_sha256"],
        "pre_train_base_sample_sha256": pre_fp["base_sample_sha256"],
        "post_train_base_sample_sha256": post_fp["base_sample_sha256"],
        "lora_weights_updated": pre_fp["lora_exact_sha256"] != post_fp["lora_exact_sha256"],
        "pre_train_lora_exact_sha256": pre_fp["lora_exact_sha256"],
        "post_train_lora_exact_sha256": post_fp["lora_exact_sha256"],
        "pre_train_lora_l2_norm": round(pre_fp["lora_l2_norm"], 6),
        "post_train_lora_l2_norm": round(post_fp["lora_l2_norm"], 6),
        "lora_delta_l2_norm": round(math.sqrt(delta_sq_sum), 6),
        "lora_delta_max_abs": round(max_abs_delta, 8),
        "lora_tensors_changed": changed_tensors,
        "lora_tensors_total": pre_fp["lora_param_tensors"],
        "final_adapter_dir": str(final_dir),
    }
    (out_dir / "sft_v2_train_summary.json").write_text(
        json.dumps(train_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(train_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
