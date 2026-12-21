"""Sequential manifest evaluation through the shared AgentRollout."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping

from rewards.shopsim_reward import METRIC_KEYS
from training.rollout import AgentRollout, RolloutResult
from training.runtime import append_metrics


SAMPLING_SEED_STRATEGY = "per_episode_manifest_index_v1"


def episode_seed(base_seed: int, manifest_index: int) -> int:
    if (type(base_seed) is not int or type(manifest_index) is not int
            or base_seed < 0 or manifest_index < 0 or base_seed + manifest_index >= 2**32):
        raise ValueError("episode seed requires nonnegative integers with sum < 2**32")
    return base_seed + manifest_index


def seed_episode(seed: int) -> None:
    # Evaluator only: never reseed QwenPolicy.generate or GRPO group sampling.
    import random
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        from transformers import set_seed
        set_seed(seed)  # Python, NumPy, torch CPU and all CUDA devices, once per episode.
    except ImportError:
        pass
    try:
        import mlx.core as mx
        mx.random.seed(seed)
    except ImportError:
        pass


def load_task_ids(path: str | Path, *, scenario: str | None = None,
                  split: str | None = None) -> list[str]:
    target = Path(path)
    raw_text = target.read_text(encoding="utf-8")
    if target.suffix == ".jsonl":
        value: Any = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        items = value
        top_scenario = None
    else:
        value = json.loads(raw_text)
        items = value.get("tasks") if isinstance(value, Mapping) else value
        top_scenario = value.get("scenario_target") if isinstance(value, Mapping) else None
    if not isinstance(items, list) or not items:
        raise ValueError("task manifest must contain a non-empty task list")
    task_ids = []
    for item in items:
        if scenario is not None:
            if not isinstance(item, Mapping):
                raise ValueError("task manifest scenario mismatch")
            item_scenario = item.get("scenario")
            if item_scenario is not None:
                if item_scenario != scenario:
                    raise ValueError("task manifest scenario mismatch")
            elif split is not None:
                # Frozen Phase I TEST manifests always require explicit per-item scenario.
                raise ValueError("task manifest scenario mismatch")
            else:
                # Phase II Dev manifests/JSONLs may declare scenario_target at top level
                # or carry synthesized `instruction_simple` + `user_persona` for single_persona.
                is_synth_sp = (
                    scenario == "single_persona"
                    and isinstance(item.get("instruction_simple"), str)
                    and isinstance(item.get("user_persona"), Mapping)
                )
                is_smoke_sp = (
                    scenario == "single_persona"
                    and isinstance(value, Mapping)
                    and str(value.get("dataset_version") or "").startswith("dev_smoke_")
                )
                if top_scenario != scenario and not is_synth_sp and not is_smoke_sp:
                    raise ValueError("task manifest scenario mismatch")
        if split is not None and (not isinstance(item, Mapping) or item.get("official_split") != split):
            raise ValueError("task manifest official_split mismatch")
        task_id = item.get("task_id") if isinstance(item, Mapping) else item
        if task_id is None or not str(task_id):
            raise ValueError("task manifest missing task_id")
        task_ids.append(str(task_id))
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("task manifest contains duplicate task_id")
    return task_ids


def episode_summary(result: RolloutResult) -> dict[str, Any]:
    # Keep full visible conversation in memory for one episode only, never evaluator-only payloads.
    row = asdict(result)
    row["response_characters"] = sum(map(len, row.pop("visible_responses")))
    row.pop("messages")
    row.pop("token_trace")  # Training-only capture does not change evaluation output.
    row.pop("turn_traces", None)
    row.pop("reset_observation_raw", None)
    row.pop("reset_observation_sent", None)
    row.pop("reset_available_actions", None)
    return row


def prompt_profile(policy: Any, messages: list[dict[str, str]]) -> dict[str, int] | None:
    """Count the actual final rendered generation input; never retokenize sampled output.

    Historical assistant text is rendered by evaluation's existing native template.
    Context counts are not a claim that this history equals GRPO's append-only stream.
    """
    import re
    tokenizer = getattr(policy, "tokenizer", None)
    if tokenizer is None:
        return None
    kwargs = dict(policy.generation.chat_template_kwargs)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    raw_actual = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **kwargs)
    actual = (
        list(raw_actual.input_ids)
        if hasattr(raw_actual, "input_ids")
        else list(raw_actual["input_ids"]) if isinstance(raw_actual, Mapping) else list(raw_actual)
    )
    if encoded["input_ids"] != actual:
        raise ValueError("profiling template IDs disagree with generation input")
    # Role headers are externally inserted. Content + im_end inside historical
    # assistant blocks are assistant context, including native thinking rendering.
    spans = [(m.start(1), m.end(1)) for m in re.finditer(
        r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", text, re.DOTALL)]
    assistant = sum(hi > lo and any(start <= lo < hi <= end for start, end in spans)
                    for lo, hi in encoded["offset_mapping"])
    return {"rendered_input_tokens": len(actual),
            "observation_header_tokens": len(actual) - assistant}


def completed_rows(path: Path, task_ids: list[str], scenario: str,
                   *, base_seed: int | None = None, start_index: int = 0) -> list[dict]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if ([str(row["task_id"]) for row in rows] != task_ids[start_index:start_index + len(rows)]
            or any(row["scenario"] != scenario for row in rows)):
        raise ValueError("saved episodes are not a unique ordered prefix of this manifest")
    if base_seed is not None:
        for index, row in enumerate(rows, start=start_index):
            if (row.get("manifest_index") != index
                    or row.get("episode_seed") != episode_seed(base_seed, index)):
                raise ValueError("saved episode seed/manifest_index mismatch")
    return rows


def evaluation_summary(rows, *, scenario, reward_alpha, expected, invocation_s, errors):
    count = len(rows)
    statuses = Counter(row["status"] for row in rows)
    means = {key: sum(row["reward_metrics"][key] for row in rows) / count if count else None
             for key in METRIC_KEYS}
    wall = sum(row["wall_time_s"] for row in rows)
    generation_s = sum(row["generation_time_s"] for row in rows)
    generated = [row["generated_tokens"] for row in rows if row["generated_tokens"] is not None]
    diagnostics = {"invocation_wall_s": invocation_s, "completed_episode_wall_s": wall,
                   "infrastructure_errors": sum(e["event"] == "infrastructure_error" for e in errors),
                   "error_count": len(errors),
                   "action_count": sum(len(row["actions"]) for row in rows),
                   "invalid_action_count": sum(row["invalid_action_count"] for row in rows),
                   "malformed_action_count": sum(row["malformed_action_count"] for row in rows),
                   "max_steps_count": statuses.get("max_steps", 0),
                   "context_limit_count": statuses.get("context_limit", 0),
                   "finish_count": sum(row["reward_metrics"]["r_finish"] == 1 for row in rows),
                   "success_count": sum(row["reward_metrics"]["r_succ"] == 1 for row in rows),
                   "trajectories_per_hour": count / wall * 3600 if wall else None,
                   "generation_tokens_per_second": sum(generated) / generation_s
                       if len(generated) == count and generation_s else None}
    for key in ("steps", "wall_time_s", "generation_count", "generation_time_s", "environment_wait_s",
                "response_characters", "input_tokens", "generated_tokens", "full_trajectory_tokens",
                "observation_header_tokens", "generation_cap_count", "context_window_cap_count",
                "local_intervention_count", "normalized_action_count"):
        values = [row[key] for row in rows if row.get(key) is not None]
        diagnostics[f"mean_{key}"] = sum(values) / len(values) if values else None
        diagnostics[f"total_{key}"] = sum(values) if len(values) == count and count else None
    return {"scenario": scenario, "reward_alpha": reward_alpha, "episodes": count,
            "expected_episodes": expected, "complete": count == expected,
            "metrics": means, "status_counts": dict(statuses), "diagnostics": diagnostics}


def _probe_thermal_status() -> str | None:
    """Best-effort non-invasive macOS thermal pressure snapshot; never alters system settings."""
    if sys.platform != "darwin":
        return None
    try:
        res = subprocess.run(
            ["pmset", "-g", "therm"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        return " | ".join(lines) if lines else None
    except (OSError, subprocess.SubprocessError):
        return None


def _clear_mlx_idle_cache() -> None:
    mx = sys.modules.get("mlx.core")
    clear_fn = getattr(mx, "clear_cache", None) if mx is not None else None
    if callable(clear_fn):
        clear_fn()


def evaluate_policy(*, policy: Any, scenario: str, task_ids: Iterable[str], env_factory: Any,
                    reward_alpha: float = 1.0, max_action_steps: int = 30,
                    output_dir: str | Path | None = None, resume: bool = False,
                    base_seed: int = 1, start_index: int = 0,
                    harness_factory: Any = None,
                    run_identity: Mapping[str, Any] | None = None,
                    sampling_seed_strategy: str = SAMPLING_SEED_STRATEGY,
                    thermal_rest_interval_s: float | None = None,
                    thermal_rest_duration_s: float | None = None,
                    sleep_fn: Any = time.sleep,
                    clock_fn: Any = time.monotonic) -> dict[str, Any]:
    """start_index>0 只跑 tasks[start_index:]（分片），题号与种子仍按完整清单计。"""
    from env.teacher_env_client import TeacherEnvError
    tasks = list(map(str, task_ids))
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError("evaluation requires nonempty unique task IDs")
    if sampling_seed_strategy != SAMPLING_SEED_STRATEGY:
        raise ValueError("unsupported evaluation sampling_seed_strategy")
    episode_seed(base_seed, len(tasks) - 1)
    if type(start_index) is not int or not 0 <= start_index < len(tasks):
        raise ValueError("start_index must index into the manifest")
    path = Path(output_dir) if output_dir is not None else None
    if resume and path is None:
        raise ValueError("resume requires output_dir")
    if path:
        path.mkdir(parents=True, exist_ok=True)
        if (path / "episodes.jsonl").exists() and not resume:
            raise FileExistsError("evaluation episodes already exist in output_dir")
    rows = completed_rows(path / "episodes.jsonl", tasks, scenario, base_seed=base_seed,
                          start_index=start_index) if path and resume else []
    errors = ([json.loads(line) for line in (path / "errors.jsonl").read_text().splitlines()]
              if path and (path / "errors.jsonl").exists() else [])

    class ObservedPolicy:
        last_messages = None
        caps = 0
        context_caps = 0
        turn = 0

        @property
        def last_usage(self):
            return policy.last_usage

        @property
        def last_generation(self):
            return getattr(policy, "last_generation", {})

        def generate(self, messages):
            # 少样本基线会在生成前改写 system 消息；profiling 要统计实际输入。
            inject = getattr(policy, "inject", None)
            self.last_messages = [dict(m) for m in (inject(messages) if inject else messages)]
            response = policy.generate(messages)
            usage = getattr(policy, "last_usage", {})
            limit = getattr(getattr(policy, "generation", None), "max_new_tokens", None)
            generation = self.last_generation
            normal_cap = generation.get("normal_generation_cap", limit is not None and usage.get("generated_tokens") == limit)
            self.caps += int(normal_cap)
            self.context_caps += int(generation.get("context_window_cap", False))
            self.turn += 1
            if path:
                append_metrics(path / "responses.jsonl", {
                    "task_id": current_task, "turn": self.turn, "captured_at_ns": time.time_ns(),
                    "manifest_index": manifest_index, "episode_seed": current_seed,
                    "visible_response": response, "generated_tokens": usage.get("generated_tokens"),
                    "at_token_cap": normal_cap,
                    **generation,
                })
            print(json.dumps({"event": "turn", "task_id": current_task,
                              "generated_tokens": usage.get("generated_tokens"),
                              "at_token_cap": normal_cap,
                              **{key: generation.get(key) for key in (
                                  "input_tokens_before_generation", "configured_max_new_tokens",
                                  "effective_max_new_tokens", "remaining_context_tokens",
                                  "context_budget_reduced", "eos_reached", "context_window_cap",
                                  "normal_generation_cap", "context_limit", "model_called")}}), flush=True)
            return response

    observed = ObservedPolicy()
    runner = AgentRollout(policy=observed, env_factory=env_factory, scenario=scenario,
                          reward_alpha=reward_alpha, max_action_steps=max_action_steps,
                          harness_factory=harness_factory)
    started = clock_fn()
    thermal_rest_enabled = (
        thermal_rest_interval_s is not None
        and thermal_rest_interval_s > 0
        and thermal_rest_duration_s is not None
        and thermal_rest_duration_s > 0
    )
    active_segment_start = started
    cumulative_rest_s = 0.0
    rest_events: list[dict[str, Any]] = []
    if path and resume and (path / "thermal_rest_log.jsonl").exists():
        for ln in (path / "thermal_rest_log.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("event") == "thermal_rest_end":
                    rest_events.append(rec)
                    cumulative_rest_s += float(rec.get("actual_rest_s", 0.0))
    current_task = None

    if path:
        from rollout.harness_interface import NoOpV1Harness
        probe_harness = harness_factory() if harness_factory else NoOpV1Harness()
        harness_cfg = getattr(probe_harness, "config", None)
        harness_max = getattr(harness_cfg, "max_total_turns", None)
        effective_max_turns = (
            min(max_action_steps, int(harness_max))
            if isinstance(harness_max, int) and harness_max >= 1
            else max_action_steps
        )
        identity_doc = {
            "trace_provenance": "native",
            "scenario": scenario,
            "reward_alpha": reward_alpha,
            "max_action_steps": max_action_steps,
            "effective_max_generation_turns": effective_max_turns,
            "base_seed": base_seed,
            "start_index": start_index,
            "task_count": len(tasks),
            "harness": probe_harness.identity().to_dict(),
            **(
                {"harness_config": harness_cfg.to_dict()}
                if hasattr(harness_cfg, "to_dict")
                else {}
            ),
            **(dict(run_identity) if isinstance(run_identity, Mapping) else {}),
        }
        (path / "eval_identity.json").write_text(
            json.dumps(identity_doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def save_summary():
        total_invocation_s = clock_fn() - started
        result = evaluation_summary(rows, scenario=scenario, reward_alpha=reward_alpha,
                                    expected=len(tasks) - start_index,
                                    invocation_s=total_invocation_s, errors=errors)
        if thermal_rest_enabled:
            session_rest_s = sum(float(ev.get("actual_rest_s", 0.0)) for ev in rest_events if ev.get("in_current_process"))
            thermal_meta = {
                "enabled": True,
                "configured_interval_s": float(thermal_rest_interval_s),
                "configured_duration_s": float(thermal_rest_duration_s),
                "rest_count": len(rest_events),
                "cumulative_rest_s": round(cumulative_rest_s, 3),
                "active_eval_wall_s": round(sum(float(r.get("wall_time_s", 0.0)) for r in rows), 3),
                "session_wall_with_rest_s": round(total_invocation_s, 3),
                "session_active_without_rest_s": round(max(0.0, total_invocation_s - session_rest_s), 3),
                "total_wall_with_rest_s": round(
                    sum(float(r.get("wall_time_s", 0.0)) for r in rows) + cumulative_rest_s, 3
                ),
            }
            result["thermal_rest"] = thermal_meta
            if path:
                ts_tmp = path / "thermal_rest_summary.json.tmp"
                ts_tmp.write_text(
                    json.dumps({**thermal_meta, "rest_events": rest_events}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                ts_tmp.replace(path / "thermal_rest_summary.json")
        if start_index:
            result["start_index"] = start_index
        if path:
            temp = path / "summary.json.tmp"
            temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            temp.replace(path / "summary.json")
        return result

    try:
        begin = start_index + len(rows)
        for manifest_index, current_task in enumerate(tasks[begin:], start=begin):
            current_seed = episode_seed(base_seed, manifest_index)
            seed_episode(current_seed)
            print(json.dumps({"event": "task_start", "task_id": current_task,
                              "index": manifest_index + 1, "total": len(tasks),
                              "manifest_index": manifest_index, "episode_seed": current_seed}), flush=True)
            observed.caps = 0
            observed.context_caps = 0
            observed.turn = 0
            observed.last_messages = None
            result = runner.run(current_task)
            row = episode_summary(result)
            row.update(manifest_index=manifest_index, episode_seed=current_seed)
            row["generation_cap_count"] = observed.caps
            row["context_window_cap_count"] = observed.context_caps
            profile = prompt_profile(policy, observed.last_messages) if observed.last_messages else None
            row["full_trajectory_tokens"] = (profile["rendered_input_tokens"] + policy.last_usage["generated_tokens"]
                                             if profile else None)
            row["observation_header_tokens"] = profile["observation_header_tokens"] if profile else None
            # Completed rows survive Ctrl+C; incomplete current task gets a fresh reset on resume.
            if path:
                for turn_rec in result.turn_traces:
                    append_metrics(path / "turns.jsonl", {
                        "task_id": current_task,
                        "manifest_index": manifest_index,
                        "episode_seed": current_seed,
                        "trace_provenance": result.trace_provenance,
                        "harness_version": result.harness_version,
                        **turn_rec,
                    })
                append_metrics(path / "episodes.jsonl", row)
            rows.append(row)
            save_summary()
            print(json.dumps({"event": "task_complete", "index": len(rows), "total": len(tasks),
                              **row}, ensure_ascii=False), flush=True)
            if thermal_rest_enabled and (manifest_index + 1) < len(tasks):
                active_elapsed = clock_fn() - active_segment_start
                if active_elapsed >= float(thermal_rest_interval_s):
                    rest_idx = len(rest_events) + 1
                    _clear_mlx_idle_cache()
                    therm_before = _probe_thermal_status()
                    start_ev = {
                        "event": "thermal_rest_start",
                        "rest_index": rest_idx,
                        "completed_episodes": len(rows),
                        "last_completed_manifest_index": manifest_index,
                        "last_completed_task_id": current_task,
                        "active_since_last_rest_s": round(active_elapsed, 3),
                        "planned_rest_s": float(thermal_rest_duration_s),
                        "wall_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "thermal_status_before": therm_before,
                    }
                    if path:
                        append_metrics(path / "thermal_rest_log.jsonl", start_ev)
                    print(json.dumps(start_ev, ensure_ascii=False), flush=True)
                    t_rest0 = clock_fn()
                    sleep_fn(float(thermal_rest_duration_s))
                    actual_rest = clock_fn() - t_rest0
                    if actual_rest <= 0.0:
                        actual_rest = float(thermal_rest_duration_s)
                    cumulative_rest_s += actual_rest
                    therm_after = _probe_thermal_status()
                    end_ev = {
                        "event": "thermal_rest_end",
                        "rest_index": rest_idx,
                        "completed_episodes": len(rows),
                        "last_completed_manifest_index": manifest_index,
                        "last_completed_task_id": current_task,
                        "active_since_last_rest_s": round(active_elapsed, 3),
                        "planned_rest_s": float(thermal_rest_duration_s),
                        "actual_rest_s": round(actual_rest, 3),
                        "cumulative_rest_s": round(cumulative_rest_s, 3),
                        "wall_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "thermal_status_before": therm_before,
                        "thermal_status_after": therm_after,
                        "in_current_process": True,
                    }
                    rest_events.append(end_ev)
                    if path:
                        append_metrics(path / "thermal_rest_log.jsonl", end_ev)
                    print(json.dumps(end_ev, ensure_ascii=False), flush=True)
                    active_segment_start = clock_fn()
                    save_summary()
    except (Exception, KeyboardInterrupt) as exc:
        event = "interrupted" if isinstance(exc, KeyboardInterrupt) else (
            "infrastructure_error" if isinstance(exc, TeacherEnvError) else "error")
        error = {"event": event, "task_id": current_task, "error_type": type(exc).__name__}
        errors.append(error)
        if path:
            append_metrics(path / "errors.jsonl", error)
        save_summary()
        print(json.dumps(error), flush=True)
        raise
    return save_summary()
