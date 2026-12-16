#!/usr/bin/env python3
"""Stage A1 WP-A1-4: Local Apple GPU (MLX 8-bit) Student Inference Probe on Legal Training Pool.

Runs E1 SFT and E0 Base under frozen Harness V2.2 (`v2.2-v2_default`, M5 off) and V2 protocol
(`train_seed=1`) on the 48-task legal training probe manifest (K=1 on all 48 tasks, K=1..4 on
the pre-designated 24-task multi-sample subset).

Key guarantees:
- Explicitly separates `env_seed=1` (fixed per task by remote_teacher_env_service --train-seed 1)
  from model `sampling_seed` (`base_seed + sample_k * 1000 + manifest_index`).
- Persists EVERY episode immediately (full native turns, messages, raw responses, interventions,
  reward metrics, timing, token counts, Metal memory) with seamless `--resume` support.
- Preserves ALL native trajectories (success, failure, errors); never drops failed runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
sys.path.insert(0, str(REPO_ROOT / "src"))

from env.teacher_env_client import TeacherEnvClient
from harness import HarnessV2Config, make_harness_factory
from training.eval import seed_episode
from training.mlx_policy import MLXQwenPolicy
from training.policy import GenerationConfig
from training.rollout import AgentRollout


def load_completed_keys(episodes_path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not episodes_path.is_file():
        return done
    with episodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                done.add((str(row["task_id"]), int(row["sample_k"])))
            except Exception:
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-label", required=True, choices=("E0", "E1"))
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:56103")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-sampling-seed", type=int, default=1001)
    parser.add_argument("--env-seed", type=int, default=1)
    parser.add_argument("--max-k-subset", type=int, default=4, help="Max K for pre-designated K4 subset (1..4)")
    parser.add_argument("--only-k1", action="store_true", help="Run only K=1 on all 48 tasks")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = out_dir / "episodes.jsonl"
    turns_path = out_dir / "turns.jsonl"
    errors_path = out_dir / "errors.jsonl"
    meta_path = out_dir / "run_metadata.json"

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    assert manifest.get("governance_violation_count") == 0, "Manifest must have 0 governance violations!"
    tasks = manifest["tasks"]

    # Build deterministic job schedule: all 48 tasks at k=1 first, then pre-designated 24 tasks at k=2..max_k
    jobs: list[tuple[dict[str, Any], int]] = []
    for t in tasks:
        jobs.append((t, 1))
    if not args.only_k1:
        for k in range(2, args.max_k_subset + 1):
            for t in tasks:
                if t.get("in_k4_subset"):
                    jobs.append((t, k))

    completed = load_completed_keys(episodes_path)
    pending = [(t, k) for (t, k) in jobs if (str(t["task_id"]), k) not in completed]
    print(f"[{args.model_label}] Total planned episodes: {len(jobs)}, already completed: {len(completed)}, pending: {len(pending)}", flush=True)
    if not pending:
        print(f"[{args.model_label}] Nothing pending; exiting cleanly.", flush=True)
        return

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
    harness_cfg = HarnessV2Config()
    harness_id = harness_cfg.identity()

    print(f"[{args.model_label}] Loading MLX model from {args.model_path}...", flush=True)
    policy = MLXQwenPolicy(args.model_path, generation=gen_cfg, enable_prefix_cache=True)
    rollout = AgentRollout(
        env_factory=lambda: TeacherEnvClient(args.endpoint, timeout=60.0),
        policy=policy,
        scenario="single_persona",
        max_action_steps=30,
        harness_factory=make_harness_factory("v2_default"),
    )

    run_meta = {
        "model_label": args.model_label,
        "model_path": args.model_path,
        "manifest_path": str(Path(args.manifest).resolve()),
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "harness_version": harness_id.harness_version,
        "harness_config_sha256": harness_id.harness_config_sha256,
        "env_protocol_version": "v2",
        "env_seed": args.env_seed,
        "sampling_seed_formula": "base_sampling_seed + (sample_k - 1) * 1000 + manifest_index",
        "base_sampling_seed": args.base_sampling_seed,
        "generation_config": {
            "max_new_tokens": gen_cfg.max_new_tokens,
            "temperature": gen_cfg.temperature,
            "top_p": gen_cfg.top_p,
            "top_k": gen_cfg.top_k,
            "min_p": gen_cfg.min_p,
            "do_sample": gen_cfg.do_sample,
            "max_context_tokens": gen_cfg.max_context_tokens,
            "enable_thinking": False,
        },
        "runtime_metadata": policy.runtime_metadata,
        "diagnostic_only": True,
        "legal_training_pool_probe": True,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    meta_path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    import mlx.core as mx

    t_start = time.monotonic()
    n_done_now = 0
    n_succ_now = 0

    for t, sample_k in pending:
        tid = str(t["task_id"])
        midx = int(t["manifest_index"])
        samp_seed = args.base_sampling_seed + (sample_k - 1) * 1000 + midx
        policy.reset_cache()
        seed_episode(samp_seed)
        t_ep0 = time.monotonic()
        try:
            res = rollout.run(tid)
            wall_s = round(time.monotonic() - t_ep0, 3)
            peak_gb = round(mx.get_peak_memory() / 1e9, 3)
            mx.reset_peak_memory()

            rm = dict(res.reward_metrics or {})
            r_succ = float(rm.get("r_succ", 0.0))
            if r_succ >= 1.0:
                n_succ_now += 1
            n_done_now += 1

            ep_record = {
                "model_label": args.model_label,
                "task_id": tid,
                "manifest_index": midx,
                "probe_stratum": t["probe_stratum"],
                "in_k4_subset": bool(t["in_k4_subset"]),
                "in_frozen_sft": bool(t["in_frozen_sft"]),
                "sample_k": sample_k,
                "env_seed": args.env_seed,
                "sampling_seed": samp_seed,
                "harness_version": harness_id.harness_version,
                "harness_config_sha256": harness_id.harness_config_sha256,
                "status": res.status,
                "steps": res.steps,
                "generation_turns": len(res.turn_traces),
                "reward_metrics": rm,
                "reward_detail": res.reward_detail,
                "terminal_purchase": res.terminal_purchase,
                "actions": res.actions,
                "visible_responses": res.visible_responses,
                "intervention_counts": dict(res.intervention_counts or {}),
                "local_intervention_count": res.local_intervention_count,
                "normalized_action_count": res.normalized_action_count,
                "invalid_action_count": res.invalid_action_count,
                "malformed_action_count": res.malformed_action_count,
                "input_tokens": res.input_tokens,
                "generated_tokens": res.generated_tokens,
                "generation_time_s": round(res.generation_time_s, 3),
                "environment_wait_s": round(res.environment_wait_s, 3),
                "wall_s": wall_s,
                "peak_metal_gb": peak_gb,
                "messages": res.messages,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            }
            with episodes_path.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps(ep_record, ensure_ascii=False) + "\n")

            with turns_path.open("a", encoding="utf-8") as tf:
                for tr in res.turn_traces:
                    tr_row = {
                        "model_label": args.model_label,
                        "task_id": tid,
                        "manifest_index": midx,
                        "sample_k": sample_k,
                        "env_seed": args.env_seed,
                        "sampling_seed": samp_seed,
                        **tr,
                    }
                    tf.write(json.dumps(tr_row, ensure_ascii=False) + "\n")

            elapsed = time.monotonic() - t_start
            avg_s = elapsed / n_done_now
            eta_m = avg_s * (len(pending) - n_done_now) / 60.0
            print(
                f"[{args.model_label}] {n_done_now}/{len(pending)} tid={tid} k={sample_k} "
                f"stratum={t['probe_stratum'][:14]} status={res.status} r_succ={r_succ:.0f} "
                f"steps={res.steps} wall={wall_s:.1f}s peak={peak_gb:.2f}GB "
                f"(run_succ={n_succ_now}/{n_done_now}, eta={eta_m:.1f}m)",
                flush=True,
            )
        except Exception as exc:
            wall_s = round(time.monotonic() - t_ep0, 3)
            err_row = {
                "model_label": args.model_label,
                "task_id": tid,
                "sample_k": sample_k,
                "env_seed": args.env_seed,
                "sampling_seed": samp_seed,
                "error_type": type(exc).__name__,
                "error_msg": str(exc),
                "wall_s": wall_s,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            }
            with errors_path.open("a", encoding="utf-8") as errf:
                errf.write(json.dumps(err_row, ensure_ascii=False) + "\n")
            print(f"[{args.model_label}] ERROR tid={tid} k={sample_k}: {type(exc).__name__}: {exc}", flush=True)

    print(f"[{args.model_label}] Finished {n_done_now} episodes in {(time.monotonic()-t_start)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
