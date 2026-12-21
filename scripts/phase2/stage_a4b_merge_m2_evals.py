#!/usr/bin/env python3
"""Deterministic merger & integrity verifier for Stage A4b M2 Dev-SP-256 v1.1 dual-seed evals.

Per Project Lead directive (2026-12-21):
  - Schedule 1 (base_seed=1, 256 tasks):
      * manifest_index 0..201 (202 tasks): Local Apple M5 Pro MLX 8-bit (q_bits=8, gs=64)
        at phase2-stage-a4b-runs/dev256_sched1_m2_budget_ctrl/eval
      * manifest_index 202..255 (54 tasks): Colab NVIDIA L4 FP8 8-bit (rowwise_scaled_mm e4m3fn)
        at phase2-stage-a4b-runs/colab_fp8_m2/stage_a4b/m2_eval_colab_fp8/dev256_sched1_m2_colab_fp8_shard202/eval
    -> Merged (non-destructively, keeping both raw shards untouched) into:
        phase2-stage-a4b-runs/dev256_sched1_m2_budget_ctrl_merged/eval
  - Schedule 2 (base_seed=1001, 256 tasks):
      * manifest_index 0..255 (256 tasks): Colab NVIDIA L4 FP8 8-bit (rowwise_scaled_mm e4m3fn)
        at phase2-stage-a4b-runs/colab_fp8_m2/stage_a4b/m2_eval_colab_fp8/dev256_sched2_m2_colab_fp8/eval
    -> Verified and staged into:
        phase2-stage-a4b-runs/dev256_sched2_m2_budget_ctrl/eval
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
WS_ROOT = REPO_ROOT.parent
RUNS_ROOT = WS_ROOT / "phase2-stage-a4b-runs"
DEV_256_JSONL = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"

S1_MLX_EVAL = RUNS_ROOT / "dev256_sched1_m2_budget_ctrl/eval"
S1_FP8_EVAL = RUNS_ROOT / "colab_fp8_m2/stage_a4b/m2_eval_colab_fp8/dev256_sched1_m2_colab_fp8_shard202/eval"
S1_MERGED_EVAL = RUNS_ROOT / "dev256_sched1_m2_budget_ctrl_merged/eval"

S2_FP8_EVAL = RUNS_ROOT / "colab_fp8_m2/stage_a4b/m2_eval_colab_fp8/dev256_sched2_m2_colab_fp8/eval"
S2_STAGED_EVAL = RUNS_ROOT / "dev256_sched2_m2_budget_ctrl/eval"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_manifest_task_ids() -> list[str]:
    rows = read_jsonl(DEV_256_JSONL)
    assert len(rows) == 256, f"Expected 256 manifest tasks, got {len(rows)}"
    return [str(r["task_id"]) for r in rows]


def recompute_summary(episodes: list[dict[str, Any]], expected_episodes: int = 256) -> dict[str, Any]:
    n = len(episodes)
    assert n == expected_episodes, f"Expected {expected_episodes} episodes, got {n}"

    def avg_metric(key: str) -> float:
        return sum(float((e.get("reward_metrics") or {}).get(key, 0.0) or 0.0) for e in episodes) / n

    def total_num(key: str) -> float:
        return sum(float(e.get(key, 0.0) or 0.0) for e in episodes)

    def total_int(key: str) -> int:
        return sum(int(e.get(key, 0) or 0) for e in episodes)

    status_counts = Counter(str(e.get("status", "unknown")) for e in episodes)
    total_wall = total_num("wall_time_s")
    total_gen_s = total_num("generation_time_s")
    total_gen_tok = total_int("generated_tokens")
    infra_errs = sum(1 for e in episodes if e.get("status") == "error" or e.get("error"))
    finish_count = sum(1 for e in episodes if float((e.get("reward_metrics") or {}).get("r_finish", 0.0) or 0.0) > 0.0)
    success_count = sum(1 for e in episodes if float((e.get("reward_metrics") or {}).get("r_succ", 0.0) or 0.0) >= 1.0)
    total_steps = total_int("steps")

    return {
        "scenario": "single_persona",
        "reward_alpha": 1.0,
        "episodes": n,
        "expected_episodes": expected_episodes,
        "complete": True,
        "metrics": {
            "r_loose": avg_metric("r_loose"),
            "r_strict": avg_metric("r_strict"),
            "r_succ": avg_metric("r_succ"),
            "r_finish": avg_metric("r_finish"),
            "r_category": avg_metric("r_category"),
            "r_attribute": avg_metric("r_attribute"),
            "r_option": avg_metric("r_option"),
            "r_price": avg_metric("r_price"),
        },
        "status_counts": dict(status_counts),
        "diagnostics": {
            "invocation_wall_s": total_wall,
            "completed_episode_wall_s": total_wall,
            "infrastructure_errors": infra_errs,
            "error_count": infra_errs,
            "action_count": total_steps,
            "invalid_action_count": total_int("invalid_action_count"),
            "malformed_action_count": total_int("malformed_action_count"),
            "max_steps_count": status_counts.get("max_steps", 0),
            "context_limit_count": status_counts.get("context_limit", 0),
            "finish_count": finish_count,
            "success_count": success_count,
            "trajectories_per_hour": (n / (total_wall / 3600.0)) if total_wall > 0 else 0.0,
            "generation_tokens_per_second": (total_gen_tok / total_gen_s) if total_gen_s > 0 else 0.0,
            "mean_steps": total_steps / n,
            "total_steps": total_steps,
            "mean_wall_time_s": total_wall / n,
            "total_wall_time_s": total_wall,
            "mean_generation_count": total_int("generation_count") / n,
            "total_generation_count": total_int("generation_count"),
            "mean_generation_time_s": total_gen_s / n,
            "total_generation_time_s": total_gen_s,
            "mean_environment_wait_s": total_num("environment_wait_s") / n,
            "total_environment_wait_s": total_num("environment_wait_s"),
            "mean_response_characters": total_int("response_characters") / n,
            "total_response_characters": total_int("response_characters"),
            "mean_input_tokens": total_int("input_tokens") / n,
            "total_input_tokens": total_int("input_tokens"),
            "mean_generated_tokens": total_gen_tok / n,
            "total_generated_tokens": total_gen_tok,
            "mean_full_trajectory_tokens": total_int("full_trajectory_tokens") / n,
            "total_full_trajectory_tokens": total_int("full_trajectory_tokens"),
            "mean_observation_header_tokens": total_int("observation_header_tokens") / n,
            "total_observation_header_tokens": total_int("observation_header_tokens"),
            "mean_generation_cap_count": total_int("generation_cap_count") / n,
            "total_generation_cap_count": total_int("generation_cap_count"),
            "mean_context_window_cap_count": total_int("context_window_cap_count") / n,
            "total_context_window_cap_count": total_int("context_window_cap_count"),
            "mean_local_intervention_count": total_int("local_intervention_count") / n,
            "total_local_intervention_count": total_int("local_intervention_count"),
            "mean_normalized_action_count": total_int("normalized_action_count") / n,
            "total_normalized_action_count": total_int("normalized_action_count"),
        },
    }


def verify_complete_episodes(
    episodes: list[dict[str, Any]],
    manifest_task_ids: list[str],
    base_seed: int,
    label: str,
) -> None:
    assert len(episodes) == 256, f"[{label}] Expected 256 episodes, got {len(episodes)}"
    seen_ids: set[str] = set()
    for idx, ep in enumerate(episodes):
        mi = int(ep["manifest_index"])
        tid = str(ep["task_id"])
        seed = int(ep["episode_seed"])
        assert mi == idx, f"[{label}] manifest_index mismatch at row {idx}: got {mi}"
        assert tid == manifest_task_ids[idx], f"[{label}] task_id mismatch at {idx}: got {tid}, expected {manifest_task_ids[idx]}"
        assert seed == base_seed + idx, f"[{label}] episode_seed mismatch at {idx}: got {seed}, expected {base_seed + idx}"
        assert tid not in seen_ids, f"[{label}] Duplicate task_id {tid}"
        seen_ids.add(tid)
        assert ep.get("status") != "error" and not ep.get("error"), f"[{label}] Infra error at {idx}: {ep.get('error')}"


def merge_schedule_1(manifest_task_ids: list[str]) -> dict[str, Any]:
    id_a = json.loads((S1_MLX_EVAL / "eval_identity.json").read_text(encoding="utf-8"))
    id_b = json.loads((S1_FP8_EVAL / "eval_identity.json").read_text(encoding="utf-8"))

    # Verify strict contract parity across both shards
    for key in (
        "scenario",
        "reward_alpha",
        "max_action_steps",
        "effective_max_generation_turns",
        "base_seed",
        "task_manifest_sha256",
        "env_catalog_sha256",
        "env_dev_overlay_task_ids_sha256",
        "env_dev_overlay_visible_content_sha256",
        "env_dev_overlay_gt_fingerprints_sha256",
        "generation_config",
    ):
        assert id_a[key] == id_b[key], f"Contract mismatch on {key}: {id_a[key]} vs {id_b[key]}"
    assert id_a["harness"]["harness_config_sha256"] == id_b["harness"]["harness_config_sha256"]
    assert (
        id_a["inference_backend"]["conversion_identity"]["merge_info"]["adapter_model_sha256"]
        == id_b["m2_adapter_model_sha256"]
    ), "M2 adapter SHA-256 mismatch between MLX and Colab FP8 shards!"

    eps_a = read_jsonl(S1_MLX_EVAL / "episodes.jsonl")
    eps_b = read_jsonl(S1_FP8_EVAL / "episodes.jsonl")
    assert len(eps_a) == 202, f"Expected 202 episodes in MLX shard, got {len(eps_a)}"
    assert len(eps_b) == 54, f"Expected 54 episodes in FP8 shard, got {len(eps_b)}"
    assert [int(e["manifest_index"]) for e in eps_a] == list(range(0, 202))
    assert [int(e["manifest_index"]) for e in eps_b] == list(range(202, 256))

    merged_eps = eps_a + eps_b
    verify_complete_episodes(merged_eps, manifest_task_ids, base_seed=1, label="M2-Sched1-Merged")

    S1_MERGED_EVAL.mkdir(parents=True, exist_ok=True)
    for fname in ("episodes.jsonl", "turns.jsonl", "responses.jsonl"):
        lines_a = [ln for ln in (S1_MLX_EVAL / fname).read_text(encoding="utf-8").splitlines() if ln.strip()]
        lines_b = [ln for ln in (S1_FP8_EVAL / fname).read_text(encoding="utf-8").splitlines() if ln.strip()]
        (S1_MERGED_EVAL / fname).write_text("\n".join(lines_a + lines_b) + "\n", encoding="utf-8")

    summary = recompute_summary(merged_eps, expected_episodes=256)
    summary["mixed_backend_shards"] = {
        "shard_0_mlx_8bit": {
            "manifest_index_range": [0, 201],
            "episodes": len(eps_a),
            "success_count": sum(1 for e in eps_a if float((e.get("reward_metrics") or {}).get("r_succ", 0.0)) >= 1.0),
            "r_succ": sum(float((e.get("reward_metrics") or {}).get("r_succ", 0.0)) for e in eps_a) / len(eps_a),
            "max_steps_count": sum(1 for e in eps_a if e.get("status") == "max_steps"),
            "backend": "mlx-lm (Apple M5 Pro, 8-bit q_bits=8 gs=64)",
        },
        "shard_1_colab_l4_fp8": {
            "manifest_index_range": [202, 255],
            "episodes": len(eps_b),
            "success_count": sum(1 for e in eps_b if float((e.get("reward_metrics") or {}).get("r_succ", 0.0)) >= 1.0),
            "r_succ": sum(float((e.get("reward_metrics") or {}).get("r_succ", 0.0)) for e in eps_b) / len(eps_b),
            "max_steps_count": sum(1 for e in eps_b if e.get("status") == "max_steps"),
            "backend": "torch-cuda-fp8-e4m3-prefix-cache (Colab NVIDIA L4, FP8 8-bit rowwise_scaled_mm)",
        },
    }
    (S1_MERGED_EVAL / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    merged_identity = dict(id_a)
    merged_identity["start_index"] = 0
    merged_identity["task_count"] = 256
    merged_identity["m2_adapter_model_sha256"] = id_b["m2_adapter_model_sha256"]
    merged_identity["inference_backend"] = {
        "backend": "mixed_8bit_shards (mlx-lm-8bit[0..201] + colab-l4-fp8-8bit[202..255])",
        "project_lead_directive": (
            "Schedule 1 manifest_index 0..201 completed locally on Apple M5 Pro MLX 8-bit before unexpected server restart; "
            "per Project Lead directive (2026-12-21), remaining 54 tasks (202..255) were completed on Colab NVIDIA L4 FP8 8-bit."
        ),
        "shard_0_mlx_8bit": {
            "manifest_index_range": [0, 201],
            "source_dir": str(S1_MLX_EVAL),
            "episodes_jsonl_sha256": sha256_file(S1_MLX_EVAL / "episodes.jsonl"),
            "inference_backend": id_a["inference_backend"],
        },
        "shard_1_colab_l4_fp8": {
            "manifest_index_range": [202, 255],
            "source_dir": str(S1_FP8_EVAL),
            "episodes_jsonl_sha256": sha256_file(S1_FP8_EVAL / "episodes.jsonl"),
            "inference_backend": id_b["inference_backend"],
        },
    }
    (S1_MERGED_EVAL / "eval_identity.json").write_text(
        json.dumps(merged_identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "schedule": 1,
        "output_dir": str(S1_MERGED_EVAL),
        "episodes": len(merged_eps),
        "r_succ": summary["metrics"]["r_succ"],
        "success_count": summary["diagnostics"]["success_count"],
        "max_steps_count": summary["diagnostics"]["max_steps_count"],
        "infrastructure_errors": summary["diagnostics"]["infrastructure_errors"],
        "shard_breakdown": summary["mixed_backend_shards"],
        "merged_episodes_sha256": sha256_file(S1_MERGED_EVAL / "episodes.jsonl"),
    }


def stage_schedule_2(manifest_task_ids: list[str]) -> dict[str, Any]:
    eps = read_jsonl(S2_FP8_EVAL / "episodes.jsonl")
    verify_complete_episodes(eps, manifest_task_ids, base_seed=1001, label="M2-Sched2-ColabFP8")

    S2_STAGED_EVAL.mkdir(parents=True, exist_ok=True)
    for fname in ("episodes.jsonl", "turns.jsonl", "responses.jsonl", "eval_identity.json", "summary.json"):
        shutil.copy2(S2_FP8_EVAL / fname, S2_STAGED_EVAL / fname)

    # Re-verify summary consistency
    summary = json.loads((S2_STAGED_EVAL / "summary.json").read_text(encoding="utf-8"))
    assert summary["episodes"] == 256 and summary["complete"] is True
    assert summary["diagnostics"]["infrastructure_errors"] == 0
    return {
        "schedule": 2,
        "output_dir": str(S2_STAGED_EVAL),
        "episodes": len(eps),
        "r_succ": summary["metrics"]["r_succ"],
        "success_count": summary["diagnostics"]["success_count"],
        "max_steps_count": summary["diagnostics"]["max_steps_count"],
        "infrastructure_errors": summary["diagnostics"]["infrastructure_errors"],
        "backend": "torch-cuda-fp8-e4m3-prefix-cache (Colab NVIDIA L4, FP8 8-bit)",
        "episodes_sha256": sha256_file(S2_STAGED_EVAL / "episodes.jsonl"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sched1-only", action="store_true")
    args = parser.parse_args()

    manifest_task_ids = load_manifest_task_ids()
    report: dict[str, Any] = {"sched1": merge_schedule_1(manifest_task_ids)}
    if not args.sched1_only:
        report["sched2"] = stage_schedule_2(manifest_task_ids)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
