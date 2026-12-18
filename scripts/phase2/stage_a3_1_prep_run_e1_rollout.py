#!/usr/bin/env python3
"""Stage A3.1-Prep WP2: Authorized Local Apple M5 Pro GPU (MLX 8-bit) E1 Student Rollout (K=1).

Mirrors Stage A1's verified E1 SFT MLX 8-bit inference path on the frozen legal official SP manifests:
- Model: /Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-mlx-q8 (formal E1 adapter 7669546d...)
- Decoding: max_new_tokens=512, temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, do_sample=True,
  max_context_tokens=32768, enable_thinking=False
- Harness: frozen Harness V2.2 (`v2.2-v2_default`, M5 off, config sha256=7b12670c...)
- Env protocol: V2 (`--train-seed 1`, max_action_steps=30)
- K=1 per independent task (no implicit K>1 cherry-picking)

Additional A3.1-Prep non-invasive provenance guarantees:
- Transparent `TimedPolicyProxy` records exact per-turn inference latency & token usage without
  modifying frozen `src/training/rollout.py` or `src/harness/`.
- Persists EVERY episode immediately (success, failure, timeout, infra error) with `--resume`
  and duplicate-task protection; separates tracked infra errors from policy failures.
- Verifies `/health` on V2 env server before running and records server identity + manifest SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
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

EXPECTED_HARNESS_SHA = "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9"


class TimedPolicyProxy:
    """Zero-behavior-change proxy around MLXQwenPolicy to capture per-turn latency & token counts."""

    def __init__(self, inner: MLXQwenPolicy) -> None:
        self._inner = inner
        self.turn_timings: list[dict[str, Any]] = []

    def reset_episode_timings(self) -> None:
        self.turn_timings = []

    def reset_cache(self) -> None:
        self._inner.reset_cache()

    @property
    def last_usage(self) -> dict[str, Any]:
        return self._inner.last_usage

    @property
    def runtime_metadata(self) -> dict[str, Any]:
        return self._inner.runtime_metadata

    def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        t0 = time.monotonic()
        out = self._inner.generate(messages, **kwargs)
        dt = round(time.monotonic() - t0, 4)
        usage = dict(self._inner.last_usage or {})
        self.turn_timings.append({
            "turn_gen_time_s": dt,
            "turn_input_tokens": usage.get("input_tokens"),
            "turn_generated_tokens": usage.get("generated_tokens"),
        })
        return out

    def generate_with_metadata(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, dict[str, Any]]:
        t0 = time.monotonic()
        out, meta = self._inner.generate_with_metadata(messages, **kwargs)
        dt = round(time.monotonic() - t0, 4)
        usage = dict(self._inner.last_usage or {})
        self.turn_timings.append({
            "turn_gen_time_s": dt,
            "turn_input_tokens": usage.get("input_tokens"),
            "turn_generated_tokens": usage.get("generated_tokens"),
            "context_limit": bool(meta.get("context_limit", False)),
        })
        return out, meta

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def fetch_env_health(endpoint: str) -> dict[str, Any]:
    url = endpoint.rstrip("/") + "/health"
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_completed_task_ids(episodes_path: Path) -> set[str]:
    done: set[str] = set()
    if not episodes_path.is_file():
        return done
    with episodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            done.add(str(row["task_id"]))
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A3.1-Prep WP2 E1 K=1 MLX Rollout")
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--model-path",
        default="/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-mlx-q8",
    )
    parser.add_argument("--endpoint", default="http://127.0.0.1:56112")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-sampling-seed", type=int, default=2001)
    parser.add_argument("--env-seed", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on total completed episodes (e.g. 8 for smoke)")
    parser.add_argument("--max-infra-retries", type=int, default=1, help="Tracked retries for transient infra errors only (not policy failures)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = out_dir / "episodes.jsonl"
    turns_path = out_dir / "turns.jsonl"
    errors_path = out_dir / "infra_errors.jsonl"
    meta_path = out_dir / "run_metadata.json"

    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("governance_violation_count") != 0:
        raise RuntimeError("Refusing to run on manifest with non-zero governance_violation_count!")
    tasks = list(manifest["tasks"])
    if args.limit is not None:
        tasks = tasks[: int(args.limit)]

    health = fetch_env_health(args.endpoint)
    if health.get("protocol_version") != "v2":
        raise RuntimeError(f"Expected V2 env service protocol_version='v2', got: {health}")

    completed = load_completed_task_ids(episodes_path)
    pending = [t for t in tasks if str(t["task_id"]) not in completed]
    print(
        f"[E1-A3.1-Prep] Manifest={manifest['manifest_name']} target={len(tasks)} "
        f"already_done={len(completed)} pending={len(pending)} endpoint={args.endpoint}",
        flush=True,
    )
    if not pending:
        print("[E1-A3.1-Prep] Nothing pending; exiting cleanly.", flush=True)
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
    if harness_id.harness_config_sha256 != EXPECTED_HARNESS_SHA:
        raise RuntimeError(
            f"Harness V2.2 config hash drift! Expected {EXPECTED_HARNESS_SHA}, got {harness_id.harness_config_sha256}"
        )

    print(f"[E1-A3.1-Prep] Loading MLX E1 8-bit model from {args.model_path}...", flush=True)
    raw_policy = MLXQwenPolicy(args.model_path, generation=gen_cfg, enable_prefix_cache=True)
    policy = TimedPolicyProxy(raw_policy)
    rollout = AgentRollout(
        env_factory=lambda: TeacherEnvClient(args.endpoint, timeout=60.0, expected_protocol_version="v2"),
        policy=policy,
        scenario="single_persona",
        max_action_steps=30,
        harness_factory=make_harness_factory("v2_default"),
    )

    run_meta = {
        "schema_version": "stage-a3_1_prep-wp2-run-metadata-v1",
        "model_label": "E1",
        "model_path": args.model_path,
        "manifest_name": manifest["manifest_name"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "governance_registry_sha256": manifest["governance_registry_sha256"],
        "harness_version": harness_id.harness_version,
        "harness_config_sha256": harness_id.harness_config_sha256,
        "env_endpoint": args.endpoint,
        "env_health_at_start": health,
        "env_protocol_version": "v2",
        "env_seed": args.env_seed,
        "k_per_task": 1,
        "max_action_steps": 30,
        "sampling_seed_formula": "base_sampling_seed + manifest_index",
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
        "runtime_metadata": raw_policy.runtime_metadata,
        "diagnostic_only": True,
        "legal_training_pool_expansion": True,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    meta_path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    import mlx.core as mx

    t_start = time.monotonic()
    n_done_now = 0
    n_succ_now = 0
    n_infra_err_now = 0
    consecutive_infra_errors = 0

    for t in pending:
        tid = str(t["task_id"])
        midx = int(t["manifest_index"])
        samp_seed = args.base_sampling_seed + midx
        attempt = 0
        succeeded_exec = False

        while attempt <= int(args.max_infra_retries) and not succeeded_exec:
            attempt += 1
            policy.reset_cache()
            policy.reset_episode_timings()
            seed_episode(samp_seed)
            mx.reset_peak_memory()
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
                consecutive_infra_errors = 0
                succeeded_exec = True

                ep_record = {
                    "schema_version": "stage-a3_1_prep-native-episode-v1",
                    "model_label": "E1",
                    "batch_name": t.get("batch_name", manifest["manifest_name"]),
                    "task_id": tid,
                    "manifest_index": midx,
                    "probe_stratum": t["probe_stratum"],
                    "domain_zh": t["domain_zh"],
                    "category": t["category"],
                    "sft_pool": t["sft_pool"],
                    "in_frozen_sft": bool(t["in_frozen_sft"]),
                    "in_grpo_u50": bool(t["in_grpo_u50"]),
                    "in_teacher_sp_raw": bool(t["in_teacher_sp_raw"]),
                    "n_teacher_sp_attempts": int(t["n_teacher_sp_attempts"]),
                    "is_multi_opt": bool(t["is_multi_opt"]),
                    "opt_exceeds_budget": bool(t["opt_exceeds_budget"]),
                    "has_single_val_group": bool(t["has_single_val_group"]),
                    "any_persona_only_opt": bool(t["any_persona_only_opt"]),
                    "blind_kw0_rank": t["blind_kw0_rank"],
                    "sample_k": 1,
                    "infra_attempt": attempt,
                    "env_seed": args.env_seed,
                    "sampling_seed": samp_seed,
                    "harness_version": harness_id.harness_version,
                    "harness_config_sha256": harness_id.harness_config_sha256,
                    "manifest_sha256": run_meta["manifest_sha256"],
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
                    "initial_system_prompt_sha256": hashlib.sha256(
                        str(res.messages[0]["content"]).encode("utf-8")
                    ).hexdigest() if res.messages else None,
                    "messages": res.messages,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S CST"),
                }
                with episodes_path.open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps(ep_record, ensure_ascii=False) + "\n")

                turn_timings = list(policy.turn_timings)
                with turns_path.open("a", encoding="utf-8") as tf:
                    for idx_tr, tr in enumerate(res.turn_traces):
                        tt = turn_timings[idx_tr] if idx_tr < len(turn_timings) else {}
                        sent_act = tr.get("executed_action") if tr.get("sent_to_env") else None
                        tr_row = {
                            "model_label": "E1",
                            "batch_name": ep_record["batch_name"],
                            "task_id": tid,
                            "manifest_index": midx,
                            "sample_k": 1,
                            "infra_attempt": attempt,
                            "env_seed": args.env_seed,
                            "sampling_seed": samp_seed,
                            "normalized_action": sent_act,
                            "was_m1_normalized": tr.get("harness_intervention") == "m1_normalized",
                            "turn_gen_time_s": tt.get("turn_gen_time_s"),
                            "turn_input_tokens": tt.get("turn_input_tokens"),
                            "turn_generated_tokens": tt.get("turn_generated_tokens"),
                            **tr,
                        }
                        tf.write(json.dumps(tr_row, ensure_ascii=False) + "\n")

                elapsed = time.monotonic() - t_start
                avg_s = elapsed / n_done_now
                eta_m = avg_s * (len(pending) - n_done_now) / 60.0
                print(
                    f"[E1] {n_done_now}/{len(pending)} (total {len(completed)+n_done_now}/{len(tasks)}) "
                    f"tid={tid} stratum={t['probe_stratum'][:18]} status={res.status} "
                    f"r_succ={r_succ:.0f} steps={res.steps} gen_turns={len(res.turn_traces)} "
                    f"wall={wall_s:.1f}s peak={peak_gb:.2f}GB (succ={n_succ_now}/{n_done_now}, eta={eta_m:.1f}m)",
                    flush=True,
                )
            except Exception as exc:
                wall_s = round(time.monotonic() - t_ep0, 3)
                peak_gb = round(mx.get_peak_memory() / 1e9, 3)
                n_infra_err_now += 1
                err_row = {
                    "model_label": "E1",
                    "batch_name": t.get("batch_name", manifest["manifest_name"]),
                    "task_id": tid,
                    "manifest_index": midx,
                    "sample_k": 1,
                    "infra_attempt": attempt,
                    "env_seed": args.env_seed,
                    "sampling_seed": samp_seed,
                    "error_type": type(exc).__name__,
                    "error_msg": str(exc),
                    "wall_s": wall_s,
                    "peak_metal_gb": peak_gb,
                    "will_retry": attempt <= int(args.max_infra_retries),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S CST"),
                }
                with errors_path.open("a", encoding="utf-8") as errf:
                    errf.write(json.dumps(err_row, ensure_ascii=False) + "\n")
                print(
                    f"[E1] INFRA_ERROR tid={tid} attempt={attempt}: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                if attempt <= int(args.max_infra_retries):
                    time.sleep(2.0)
                else:
                    consecutive_infra_errors += 1

        if consecutive_infra_errors >= 3:
            raise RuntimeError("Aborting rollout: 3 consecutive unrecoverable infrastructure errors!")

    total_m = (time.monotonic() - t_start) / 60.0
    print(
        f"[E1-A3.1-Prep] Finished {n_done_now} episodes (succ={n_succ_now}, infra_errors={n_infra_err_now}) "
        f"in {total_m:.2f} min.",
        flush=True,
    )


if __name__ == "__main__":
    main()
