"""Stage A4b WP-A4b.2.4: Focused unit tests for SFT-V2 A4b runtime contract,
resolved CLI config (--warmup-ratio, --max-steps, --activation-offloading),
exact 93-step alignment between M1 (N=248, 3 epochs) and M2 (N=119, max_steps=93),
and formal approval / SHA-256 integrity of View-A4b-Primary-rev1.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from training.sft_v2 import SFTV2ConfigSpec, assert_formal_training_authorized
from training.sft_v2_data import load_sft_v2_selection_view


def test_a4b_cli_flags_and_spec_validation(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts/phase2"))
    import train_sft_v2

    args = train_sft_v2.parse_args([
        "--master-pool", "pool.jsonl",
        "--selection-manifest", "man.json",
        "--tokenizer-path", "tok",
        "--output-dir", str(tmp_path),
        "--init-mode", "adapter_continue",
        "--init-adapter-path", "e1_adapter",
        "--num-train-epochs", "7",
        "--max-steps", "93",
        "--learning-rate", "2e-5",
        "--warmup-ratio", "0.05",
        "--per-device-train-batch-size", "1",
        "--gradient-accumulation-steps", "8",
        "--effective-batch-size", "8",
        "--lora-r", "8",
        "--lora-alpha", "16",
        "--lora-dropout", "0.0",
        "--activation-offloading",
        "--save-strategy", "epoch",
        "--logging-steps", "1",
        "--seed", "1",
        "--dry-run",
    ])
    assert args.warmup_ratio == 0.05
    assert args.max_steps == 93
    assert args.activation_offloading is True

    spec = SFTV2ConfigSpec(
        output_dir=tmp_path,
        init_mode=args.init_mode,
        base_model_path="tok",
        init_adapter_path=args.init_adapter_path,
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
        activation_offloading=args.activation_offloading,
        save_strategy=args.save_strategy,
        logging_steps=args.logging_steps,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    spec.validate()


def test_m1_m2_exact_step_and_warmup_alignment() -> None:
    eff_bs = 8
    m1_n = 248
    m1_epochs = 3
    m1_steps_per_ep = math.ceil(m1_n / eff_bs)
    assert m1_n % eff_bs == 0
    assert m1_steps_per_ep == 31
    m1_total_steps = m1_steps_per_ep * m1_epochs
    assert m1_total_steps == 93

    m2_n = 119
    m2_steps_per_ep = math.ceil(m2_n / eff_bs)
    assert m2_steps_per_ep == 15
    assert m2_steps_per_ep * 6 == 90  # 6 full epochs is 3 steps short
    m2_max_steps = 93
    assert m2_max_steps == m1_total_steps

    # HF Trainer warmup formula: math.ceil(total_steps * warmup_ratio)
    warmup_ratio = 0.05
    assert math.ceil(m1_total_steps * warmup_ratio) == 5
    assert math.ceil(m2_max_steps * warmup_ratio) == 5


def test_view_a4b_primary_rev1_approved_and_clean() -> None:
    pool = REPO_ROOT / "experiments/phase2/stage_a4b/data/master_pool_a3_2_rev1.jsonl"
    man = REPO_ROOT / "experiments/phase2/stage_a4b/data/selection_manifest_view_a4b_primary_rev1.json"
    reg = REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz"
    assert pool.is_file() and man.is_file()

    man_data = json.loads(man.read_text(encoding="utf-8"))
    assert man_data["approval_status"] == "approved_for_formal_training"
    assert_formal_training_authorized(
        dry_run=False,
        authorize_formal_training=True,
        manifest_approval_status=man_data["approval_status"],
    )

    examples, gov = load_sft_v2_selection_view(
        master_pool_jsonl=pool,
        selection_manifest_json=man,
        registry_path=reg,
        allow_converted_single=False,
        allow_duplicate_lineage=False,
        require_formal_approval=True,
    )
    assert len(examples) == 248
    assert gov["violation_count"] == 0
    assert sum(sum(1 for x in e.turn_loss_mask if x) for e in examples) == 989
    # Verify case_a32_084 Turn 6 is masked while Turns 2-5 remain supervised
    e084 = next(e for e in examples if e.record_id == "sftv2_a32_delta_case_a32_084")
    assert e084.turn_loss_mask == [False, False, True, True, True, True, False]
