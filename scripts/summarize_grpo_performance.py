#!/usr/bin/env python3
"""只读 metrics.jsonl，输出可比较的 P0 JSON；不导入训练库或触碰 GPU。"""
import argparse
import json
from pathlib import Path
import statistics


def summarize(path, *, warmup=1, groups_per_update=1):
    if warmup < 0 or groups_per_update < 1:
        raise ValueError("warmup >= 0 and groups_per_update >= 1 required")
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    rollout_by_step, groups = {}, []
    seen = set()
    for row in rows:
        if row.get("event") == "rollout":
            rollout_by_step[row["update_index"] + 1] = row
        if row.get("event") != "update":
            continue
        step = row["step"]
        if step in seen:
            raise ValueError(f"duplicate update step {step}: {path}")
        seen.add(step)
        rollout = rollout_by_step.pop(step)
        perf, rp = row.get("performance", {}), rollout.get("performance", {})
        legacy_wall = rollout["rollout_wall_s"] + row["update_wall_s"]
        item = {
            "step": step,
            "legacy_seconds_per_group": legacy_wall / groups_per_update,
            "instrumented_seconds_per_group": (
                perf["step_wall_with_final_sync_s"] / groups_per_update
                if "step_wall_with_final_sync_s" in perf else None),
            "task_ids": rollout.get("task_ids"), "schedule_indices": rollout.get("schedule_indices"),
            "rollout_wall_s": rollout["rollout_wall_s"],
            "generation_wall_s": rollout["generation_wall_s"],
            "environment_wait_s": rollout["environment_wait_s"],
            "update_wall_s": row["update_wall_s"],
            "sampled_policy_tokens": rollout.get("generated_policy_tokens"),
            "reward_mean": rollout.get("reward_mean"),
            "r_strict": rollout.get("r_strict"),
            "rollout_performance": rp,
            "update_performance": perf,
        }
        if rp:
            item["generation_wall_s_including_context_cap"] = sum(
                p["generation_wall_s"] for p in rp["trajectory_profiles"])
        groups.append(item)
    measured = groups[warmup:]
    seconds = [item["legacy_seconds_per_group"] for item in measured]
    return {
        "summary_protocol_version": "grpo-p0-summary-v1",
        "path": str(path), "excluded_warmup_updates": warmup,
        "groups_per_update": groups_per_update, "measured_updates": len(measured),
        "legacy_seconds_per_group": {
            "median": statistics.median(seconds) if seconds else None,
            "mean": statistics.mean(seconds) if seconds else None,
            "min": min(seconds) if seconds else None, "max": max(seconds) if seconds else None,
        },
        "updates_including_warmup": groups,
        "checkpoint_and_logging": [r for r in rows if r.get("event") in {
            "performance_checkpoint", "performance_logging"}],
        "train_runtime_records": [r["train_runtime"] for r in rows if "train_runtime" in r],
        "lora_hashes": [r for r in rows if r.get("event") == "lora_hash"],
    }


def compare(baseline, candidate):
    left = baseline["updates_including_warmup"][baseline["excluded_warmup_updates"]:]
    right = candidate["updates_including_warmup"][candidate["excluded_warmup_updates"]:]
    matched = len(left) == len(right) and bool(left) and all(
        all(a[key] == b[key] for key in ("step", "task_ids", "schedule_indices", "sampled_policy_tokens", "reward_mean", "r_strict"))
        for a, b in zip(left, right))
    before = baseline["legacy_seconds_per_group"]["median"]
    after = candidate["legacy_seconds_per_group"]["median"]
    return {
        "baseline": baseline["path"], "candidate": candidate["path"],
        "observable_workload_matches": matched,
        # 摘要相等不代表 token stream 逐位相等；还必须审查 manifest / LoRA hashes。
        "median_wall_change_fraction": after / before - 1 if matched and before else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--groups-per-update", type=int, default=1)
    args = parser.parse_args(argv)
    reports = [summarize(path, warmup=args.warmup, groups_per_update=args.groups_per_update)
               for path in args.metrics]
    print(json.dumps({"runs": reports, "comparisons_to_first": [compare(reports[0], r) for r in reports[1:]]},
                     indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
