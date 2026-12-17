#!/usr/bin/env python3
"""Phase II Stage A2.4: Isolated SFT-V2 Training & Dry-Run Preflight Entrypoint.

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
import json
import sys
from pathlib import Path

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SFT-V2 isolated training & dry-run preflight entrypoint")
    p.add_argument("--master-pool", required=True, help="Path to SFT-V2 master pool JSONL")
    p.add_argument("--selection-manifest", required=True, help="Path to SFT-V2 selection_manifest.json")
    p.add_argument("--tokenizer-path", required=True, help="Local Qwen3 tokenizer/model path")
    p.add_argument("--output-dir", required=True, help="Output directory for dry-run report / checkpoints")
    p.add_argument("--registry-path", default=str(REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH))
    p.add_argument("--init-mode", choices=ALLOWED_INIT_MODES, default="base_fresh_lora")
    p.add_argument("--init-adapter-path", default=None)
    p.add_argument("--assistant-prefix-mode", choices=ALLOWED_ASSISTANT_PREFIX_MODES, default="empty_think_all_turns")
    p.add_argument("--max-length", type=int, default=32768)
    p.add_argument("--per-device-train-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=32)
    p.add_argument("--effective-batch-size", type=int, default=32)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    p.add_argument("--allow-duplicate-lineage", action="store_true")
    p.add_argument("--allow-converted-single", action="store_true")
    p.add_argument("--fail-on-over-length", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Verify governance, tokenization, stats, and config without training")
    p.add_argument(
        "--authorize-formal-training",
        action="store_true",
        help="Explicit authorization guard required for non-dry-run formal training (must also pair with an approved manifest)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fail-closed guard BEFORE loading weights if invoked without --dry-run and without formal authorization
    manifest_peek = json.loads(Path(args.selection_manifest).read_text(encoding="utf-8"))
    assert_formal_training_authorized(
        dry_run=bool(args.dry_run),
        authorize_formal_training=bool(args.authorize_formal_training),
        manifest_approval_status=manifest_peek.get("approval_status") if isinstance(manifest_peek, dict) else None,
    )

    spec = SFTV2ConfigSpec(
        output_dir=out_dir,
        init_mode=args.init_mode,
        base_model_path=args.tokenizer_path,
        init_adapter_path=args.init_adapter_path,
        assistant_prefix_mode=args.assistant_prefix_mode,
        effective_batch_size=args.effective_batch_size,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=tuple(x.strip() for x in args.target_modules.split(",") if x.strip()),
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
            "init_adapter_path": spec.init_adapter_path,
            "assistant_prefix_mode": spec.assistant_prefix_mode,
            "max_length": spec.max_length,
            "effective_batch_size": spec.effective_batch_size,
            "per_device_train_batch_size": spec.per_device_train_batch_size,
            "gradient_accumulation_steps": spec.gradient_accumulation_steps,
            "lora_r": spec.lora_r,
            "lora_alpha": spec.lora_alpha,
            "target_modules": list(spec.target_modules),
        },
        "governance_report": gov_report,
        "view_statistics": view_stats,
    }
    report_path = out_dir / "sft_v2_preflight_report.json"
    report_path.write_text(json.dumps(preflight_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(preflight_report, ensure_ascii=False, indent=2))

    if args.dry_run:
        return

    import torch
    from transformers import AutoModelForCausalLM

    base_model = AutoModelForCausalLM.from_pretrained(
        args.tokenizer_path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    trainer, init_report = build_sft_v2_trainer(
        base_model=base_model,
        tokenizer=tokenizer,
        train_dataset=tokenized_rows,
        config=spec,
        use_cpu=False,
    )
    (out_dir / "sft_v2_init_report.json").write_text(json.dumps(init_report, ensure_ascii=False, indent=2), encoding="utf-8")
    trainer.train()
    trainer.save_model(str(out_dir / "checkpoints/final"))


if __name__ == "__main__":
    main()
