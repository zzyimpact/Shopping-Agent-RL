#!/usr/bin/env python3
"""Freeze Stage A4a Pre-Training Experiment Contract & Both Dev-SP-256 Seed Schedules."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from training.eval import episode_seed, load_task_ids
from training.sft_runtime_contract import MODEL_METADATA_SHA256, PINNED
from training.sft_v2_data import sha256_file

A4A_DIR = REPO_ROOT / "experiments/phase2/stage_a4a"
DEV_MANIFEST = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"
E1_ADAPTER_DIR = WORKSPACE_ROOT / "wp6-local-models/e1-adapter/sft-single-persona-full32k-4epochs-v1-final-adapter/run"
E1_MLX_DIR = WORKSPACE_ROOT / "wp6-local-models/qwen3-8b-e1-mlx-q8"
BASE_MODEL_DIR = WORKSPACE_ROOT / "models/Qwen3-8B"
E1_ORIG_DEV_EVAL = WORKSPACE_ROOT / "phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2/eval"


def main() -> int:
    sched_dir = A4A_DIR / "eval_schedules"
    sched_dir.mkdir(parents=True, exist_ok=True)

    task_ids = load_task_ids(DEV_MANIFEST, scenario="single_persona", split=None)
    assert len(task_ids) == 256, f"Expected 256 Dev tasks, got {len(task_ids)}"

    def build_schedule(name: str, base_seed: int, config_rel: str) -> tuple[Path, str]:
        rows = [
            {
                "manifest_index": i,
                "task_id": tid,
                "model_sampling_seed": episode_seed(base_seed, i),
                "env_train_seed": 1,
            }
            for i, tid in enumerate(task_ids)
        ]
        payload = {
            "schema_version": "stage-a4a-dev-seed-schedule-v1",
            "schedule_name": name,
            "frozen_before_training": True,
            "task_manifest": str(DEV_MANIFEST.relative_to(REPO_ROOT)),
            "task_manifest_sha256": sha256_file(DEV_MANIFEST),
            "task_count": len(task_ids),
            "sampling_seed_strategy": "per_episode_manifest_index_v1",
            "base_seed": base_seed,
            "env_train_seed": 1,
            "env_rng_strategy": "test_runtime_task_session_sha256_v1",
            "eval_config": config_rel,
            "eval_config_sha256": sha256_file(REPO_ROOT / config_rel),
            "entries": rows,
        }
        out = sched_dir / f"{name}.json"
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return out, sha256_file(out)

    s1_path, s1_sha = build_schedule(
        "seed_schedule_1_frozen_orig",
        base_seed=1,
        config_rel="configs/experiments/phase2_dev_mlx_v2_2.yaml",
    )
    s2_path, s2_sha = build_schedule(
        "seed_schedule_2_prefrozen_a4a",
        base_seed=1001,
        config_rel="experiments/phase2/stage_a4a/configs/phase2_dev_mlx_v2_2_seed2.yaml",
    )

    pool_p = A4A_DIR / "data/master_pool_a4a_rev1.jsonl"
    man_p = A4A_DIR / "data/selection_manifest_view3_a4a_rev1.json"
    dry_p = A4A_DIR / "dry_runs/view3_a4a_rev1_empty_think/sft_v2_preflight_report.json"
    dry_stats = json.loads(dry_p.read_text(encoding="utf-8"))["view_statistics"]

    n_samples = int(dry_stats["actual_training_samples"])
    eff_bs = 8
    epochs = 2
    expected_steps = math.ceil(n_samples / eff_bs) * epochs

    contract = {
        "schema_version": "stage-a4a-experiment-contract-v1",
        "frozen_stage": "pre_training_freeze_before_colab_gpu_and_dev_eval",
        "research_model_name": "E1-A4a-Continue-v1",
        "scope_note": (
            "Controlled diagnostic SFT-V2 experiment only; does NOT constitute final Improved SFT base "
            "or authorize A3.2/A4b/HPO/E0-retrain."
        ),
        "data_view": {
            "view_name": "View3-A4a-rev1",
            "master_pool_path": str(pool_p.relative_to(REPO_ROOT)),
            "master_pool_sha256": sha256_file(pool_p),
            "selection_manifest_path": str(man_p.relative_to(REPO_ROOT)),
            "selection_manifest_sha256": sha256_file(man_p),
            "governance_registry_sha256": sha256_file(REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz"),
            "projected_view_sha256": dry_stats["projected_view_sha256"],
            "actual_training_samples": n_samples,
            "unique_tasks": dry_stats["unique_tasks"],
            "total_supervised_turns": dry_stats["total_supervised_turns"],
            "total_supervised_tokens": dry_stats["total_supervised_tokens"],
            "total_input_tokens": dry_stats["total_input_tokens"],
        },
        "base_and_init_adapter_identity": {
            "base_model_hf_id": "Qwen/Qwen3-8B",
            "base_model_local_path": str(BASE_MODEL_DIR),
            "base_model_expected_metadata_sha256": dict(MODEL_METADATA_SHA256),
            "base_model_verified_local_sha256": {
                k: sha256_file(BASE_MODEL_DIR / k) for k in MODEL_METADATA_SHA256
            },
            "e1_adapter_local_path": str(E1_ADAPTER_DIR),
            "e1_adapter_model_sha256": sha256_file(E1_ADAPTER_DIR / "adapter_model.safetensors"),
            "e1_adapter_config_sha256": sha256_file(E1_ADAPTER_DIR / "adapter_config.json"),
            "e1_adapter_config": json.loads((E1_ADAPTER_DIR / "adapter_config.json").read_text(encoding="utf-8")),
        },
        "training_contract": {
            "init_mode": "adapter_continue",
            "peft_config_passed_to_trainer": None,
            "fresh_optimizer": True,
            "assistant_prefix_mode": "empty_think_all_turns",
            "known_template_boundary": (
                "empty_think_all_turns masks 4-token <think>\\n\\n</think>\\n\\n on all assistant turns, "
                "whereas frozen eval_policy.py strips empty think blocks from historical assistant turns "
                "and keeps it only on the generation prompt. Frozen eval_policy.py is NOT modified."
            ),
            "loss_normalization": "trl_hf_default_global_valid_token_mean_num_items_in_batch",
            "action_loss_weighting": False,
            "sample_type_reweighting": False,
            "packing": False,
            "max_length": 32768,
            "zero_silent_truncation": True,
            "optimizer": "adamw_torch",
            "lr_scheduler": "linear (HF Trainer default, warmup_ratio=0.0)",
            "max_grad_norm": 1.0,
            "learning_rate": 1e-5,
            "num_train_epochs": epochs,
            "effective_batch_size": eff_bs,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "expected_optimizer_steps": expected_steps,
            "expected_steps_per_epoch": math.ceil(n_samples / eff_bs),
            "lora_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "gradient_checkpointing": True,
            "gradient_checkpointing_use_reentrant": False,
            "seed": 1,
            "save_strategy": "epoch",
            "logging_steps": 1,
            "primary_checkpoint_for_eval": "epoch_2_final (checkpoints/final)",
            "epoch_1_checkpoint_role": "training_diagnostic_and_archival_only_not_for_dev_selection",
        },
        "colab_compute_and_stack_plan": {
            "pinned_remote_stack": dict(PINNED),
            "selected_gpu": "A100",
            "gpu_selection_rationale": (
                "Qwen3-8B BF16 weights (~16.4 GB) + FP32 LM-head logits on max sample length 13,199 tokens "
                "(13199 * 151936 * 4 B = 8.02 GB) exceed 24.4 GB before activations/grads. "
                "T4 (15 GB, no native BF16) and L4 (24 GB) cannot run BF16 zero-truncation training safely; "
                "A100 (40/80 GB, native BF16) is the minimum Colab GPU satisfying the unmodified SFT-V2 contract "
                "without precision downgrade or data truncation, while avoiding unnecessary H100 cost."
            ),
            "preflight_isolation": (
                "Preflight runs 2 real optimizer steps in a separate output dir; formal training re-initializes "
                "from untouched original Qwen3-8B base + original E1 adapter."
            ),
        },
        "mlx_conversion_and_eval_contract": {
            "conversion_script": "scripts/phase2/prepare_local_mlx_model.py",
            "q_bits": 8,
            "q_group_size": 64,
            "eval_backend": "mlx-lm (local Apple M5 Pro GPU)",
            "harness_preset": "v2_default (v2.2-v2_default, M5 off)",
            "diagnostic_only": True,
            "merge_into_formal_results": False,
            "reused_e1_schedule_1_eval_dir": str(E1_ORIG_DEV_EVAL),
            "reused_e1_schedule_1_episodes_sha256": sha256_file(E1_ORIG_DEV_EVAL / "episodes.jsonl"),
            "seed_schedule_1": {"path": str(s1_path.relative_to(REPO_ROOT)), "sha256": s1_sha, "base_seed": 1},
            "seed_schedule_2": {"path": str(s2_path.relative_to(REPO_ROOT)), "sha256": s2_sha, "base_seed": 1001},
            "primary_metric": "paired_delta_r_succ (E1-A4a-Continue-v1 minus E1)",
            "secondary_metrics": ["r_strict", "r_loose", "r_finish", "r_option", "r_attribute", "r_category", "r_price"],
            "statistical_analysis_plan": [
                "Per-schedule paired contingency table (S->S, S->F, F->S, F->F), net delta, 95% paired bootstrap CI, exact two-sided McNemar test",
                "Joint 2-schedule analysis: task-averaged success rate difference with task-clustered paired bootstrap (resampling 256 task clusters, preserving both seeds and both models per task; NOT treating 512 rollouts as 512 independent tasks)",
                "Supplementary Pass@2 and Both-Seed-Success (distinct from seed-averaged Pass@1)",
                "E1 self-variance across Schedule 1 vs Schedule 2 (score delta & flip rate) as noise reference",
                "Directional consistency across Schedule 1 and Schedule 2 + A/B/C/G behavioral & side-effect decomposition",
            ],
        },
    }

    out_path = A4A_DIR / "EXPERIMENT_CONTRACT.json"
    out_path.write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen contract written to {out_path} (sha256={sha256_file(out_path)})")
    print(f"Schedule 1: {s1_path} (sha256={s1_sha})")
    print(f"Schedule 2: {s2_path} (sha256={s2_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
