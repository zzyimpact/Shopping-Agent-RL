"""Stage A4a unit tests for SFT-V2 configuration completion and View3-A4a-rev1 gates."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts/phase2"))

from training.sft_v2 import (
    FormalTrainingAuthorizationError,
    SFTV2ConfigSpec,
    assert_formal_training_authorized,
)
from training.sft_v2_data import load_sft_v2_selection_view
import train_sft_v2


def test_sft_v2_config_spec_supports_epoch_save_and_zero_dropout(tmp_path: Path):
    spec = SFTV2ConfigSpec(
        output_dir=tmp_path,
        init_mode="adapter_continue",
        base_model_path="/models/Qwen3-8B",
        init_adapter_path="/models/e1-adapter",
        num_train_epochs=2.0,
        learning_rate=1e-5,
        effective_batch_size=8,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        save_strategy="epoch",
        logging_steps=1,
        max_steps=-1,
        seed=1,
    )
    spec.validate()

    with pytest.raises(ValueError, match="save_strategy"):
        SFTV2ConfigSpec(
            output_dir=tmp_path,
            effective_batch_size=8,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            save_strategy="invalid",
        ).validate()

    with pytest.raises(ValueError, match="lora_dropout"):
        SFTV2ConfigSpec(
            output_dir=tmp_path,
            effective_batch_size=8,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            lora_dropout=-0.1,
        ).validate()

    with pytest.raises(ValueError, match="max_steps"):
        SFTV2ConfigSpec(
            output_dir=tmp_path,
            effective_batch_size=8,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            max_steps=0,
        ).validate()


def test_train_sft_v2_cli_parses_a4a_flags():
    args = train_sft_v2.parse_args([
        "--master-pool", "pool.jsonl",
        "--selection-manifest", "manifest.json",
        "--tokenizer-path", "/models/Qwen3-8B",
        "--output-dir", "/tmp/out",
        "--init-mode", "adapter_continue",
        "--init-adapter-path", "/models/e1",
        "--num-train-epochs", "2",
        "--learning-rate", "1e-5",
        "--effective-batch-size", "8",
        "--per-device-train-batch-size", "1",
        "--gradient-accumulation-steps", "8",
        "--lora-r", "8",
        "--lora-alpha", "16",
        "--lora-dropout", "0.0",
        "--save-strategy", "epoch",
        "--logging-steps", "1",
        "--max-steps", "2",
        "--seed", "1",
        "--dry-run",
    ])
    assert args.num_train_epochs == 2.0
    assert args.learning_rate == 1e-5
    assert args.lora_dropout == 0.0
    assert args.save_strategy == "epoch"
    assert args.logging_steps == 1
    assert args.max_steps == 2
    assert args.seed == 1
    assert args.dry_run is True


def test_formal_training_guard_remains_fail_closed():
    with pytest.raises(FormalTrainingAuthorizationError):
        assert_formal_training_authorized(
            dry_run=False,
            authorize_formal_training=False,
            manifest_approval_status="approved_for_formal_training",
        )
    with pytest.raises(FormalTrainingAuthorizationError):
        assert_formal_training_authorized(
            dry_run=False,
            authorize_formal_training=True,
            manifest_approval_status="draft_exploratory",
        )


def test_view3_a4a_rev1_manifest_passes_formal_gate():
    pool_p = REPO_ROOT / "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl"
    man_p = REPO_ROOT / "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json"
    reg_p = REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz"
    if not pool_p.is_file() or not man_p.is_file():
        pytest.skip("View3-A4a-rev1 assets not generated")
    examples, gov = load_sft_v2_selection_view(
        master_pool_jsonl=pool_p,
        selection_manifest_json=man_p,
        registry_path=reg_p,
        allow_converted_single=False,
        allow_duplicate_lineage=False,
        require_formal_approval=True,
    )
    assert len(examples) == 119
    assert gov["violation_count"] == 0
    # Verify case_a31_008 Turn 10 is masked and downgraded to partial
    ex008 = next(e for e in examples if e.record_id == "sftv2_a31_delta_case_a31_008")
    assert ex008.review_status == "partial_supervision_candidate"
    assert ex008.turn_loss_mask[10] is False
    # Verify case_a31_018 Turn 6,7 masked; case_a31_057 Turn 5-8 masked; case_a31_014 Turn 5-9 masked
    ex018 = next(e for e in examples if e.record_id == "sftv2_a31_delta_case_a31_018")
    assert ex018.turn_loss_mask[6] is False and ex018.turn_loss_mask[7] is False
    ex057 = next(e for e in examples if e.record_id == "sftv2_a31_delta_case_a31_057")
    assert all(ex057.turn_loss_mask[t] is False for t in (5, 6, 7, 8))
    ex014 = next(e for e in examples if e.record_id == "sftv2_a31_delta_case_a31_014")
    assert all(ex014.turn_loss_mask[t] is False for t in (5, 6, 7, 8, 9))


def test_wp_design7_m4_intervention_and_loop_abort_disaggregation():
    import stage_a4a_wp2_analyze_paired_evals as ana

    ep = {
        "task_id": "732389748473",
        "status": "loop_aborted",
        "steps": 3,
        "actions": ["search[近视镜]", "click[678055222623]", "click[1.60]"],
        "reward_metrics": {"r_succ": 0.0},
    }
    turns = [
        {
            "executed_action": 'search["近视镜"]',
            "sent_to_env": True,
            "action_valid": True,
            "harness_intervention": "normalized_quotes_ws",
            "intervention_category": "m1_format_normalization",
            "intervention_reason": "exact_stripped_quotes",
            "post_step_available_actions": {"clickables": ["678055222623"]},
        },
        {
            "executed_action": "click[bad_opt]",
            "sent_to_env": False,
            "action_valid": False,
            "harness_intervention": "soft_invalid_recovery",
            "intervention_category": "m4_local_invalid_recovery",
            "intervention_reason": "unmatched_click",
        },
        {
            "executed_action": "click[1.60]",
            "sent_to_env": False,
            "action_valid": False,
            "harness_intervention": "blocked_redundant_reclick",
            "intervention_category": "m4_local_loop_guard",
            "intervention_reason": "already_selected:镜片折射率",
        },
        {
            "executed_action": "click[1.60]",
            "sent_to_env": False,
            "action_valid": False,
            "harness_intervention": "blocked_redundant_reclick_exhausted",
            "intervention_category": "m4_budget_exhausted",
            "intervention_reason": "redundant_reclick_budget_exhausted",
        },
    ]
    beh = ana.extract_episode_behavior(ep, turns, [])
    assert beh["interventions"] == 4
    assert beh["m1_norm"] == 1
    assert beh["m4_soft_invalid_recovery"] == 1
    assert beh["m4_redundant_reclick"] == 2
    assert beh["m4_alt_search"] == 0
    assert beh["m4_budget_exhausted"] == 1
    assert beh["loop_abort_reason"] == "redundant_reclick_budget_exhausted"
    assert beh["action_valid_false_all_local_blocks"] == 3

