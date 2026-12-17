#!/usr/bin/env python3
"""Stage A2.3: Config alpha single-step local patch execution & environment verification runner.

Takes a JSON mapping of `{anon_case_id: raw_teacher_response}` produced by an isolated
Decision Teacher (who ONLY saw the sanitized Decision View), replays each case's student
prefix deterministically through frozen Harness V2.2 + V2 ShopSimulator, executes the single
Teacher step, and persists complete native execution records + post-step observations.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
sys.path.insert(0, str(REPO_ROOT / "src"))

from env.teacher_env_client import TeacherEnvClient
from training.sft_v2_replay import replay_to_branch

DEFAULT_INTERNAL_STORE = REPO_ROOT / "experiments/phase2/stage_a2/internal_case_store/cases.json"
DEFAULT_ENV_ENDPOINT = os.environ.get("SFT_V2_ENV_ENDPOINT", "http://127.0.0.1:56108")


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute and verify Config alpha single-step Teacher outputs in V2.2 env")
    parser.add_argument("--internal-store", default=str(DEFAULT_INTERNAL_STORE))
    parser.add_argument("--responses-json", required=True, help="JSON file with list of {anon_case_id, raw_response, teacher_wall_s?, isolation_level?, teacher_actor?}")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--endpoint", default=DEFAULT_ENV_ENDPOINT)
    args = parser.parse_args()

    store = json.loads(Path(args.internal_store).read_text(encoding="utf-8"))
    by_case = {c["anon_case_id"]: c for c in store["cases"]}
    submissions = json.loads(Path(args.responses_json).read_text(encoding="utf-8"))
    if isinstance(submissions, dict):
        submissions = submissions.get("submissions") or [
            {"anon_case_id": k, "raw_response": v} for k, v in submissions.items()
        ]

    client = TeacherEnvClient(args.endpoint, expected_protocol_version="v2")
    runs: list[dict[str, Any]] = []

    for sub in submissions:
        cid = str(sub["anon_case_id"])
        icase = by_case[cid]
        raw_resp = str(sub["raw_response"]).strip()
        t0 = time.monotonic()
        exp_prefix_turns = icase.get("prefix_turns_verified")
        exp_branch_rec = {
            "policy_observation_sent": icase["branch_observation_sent"],
            "available_actions": icase["branch_available_actions"],
            "pre_step_tracker_state_snapshot": icase.get("branch_tracker_snapshot"),
            "env_seed": int(icase["env_seed"]),
            "turn_1based": int(icase["branch_turn_1based"]),
        }
        ver, live = replay_to_branch(
            client=client,
            task_id=icase["task_id"],
            scenario=icase["scenario"],
            prefix_raw_responses=icase["prefix_raw_responses"],
            expected_native_turns=exp_prefix_turns,
            expected_branch_turn_record=exp_branch_rec,
            expected_harness_config_sha256=icase.get("harness_config_sha256"),
            expected_env_seed=int(icase["env_seed"]),
            harness_preset="v2_default",
            env_seed=int(icase["env_seed"]),
            keep_session_open=True,
            replay_mode="raw_responses",
        )
        replay_ok = (ver.verified_exact if exp_prefix_turns is not None else (not ver.diffs and not ver.error))
        if not replay_ok or live is None:
            if live is not None:
                live.close()
            runs.append({
                "anon_case_id": cid,
                "source_candidate_id": icase["source_candidate_id"],
                "task_id": icase["task_id"],
                "config_type": "teacher_alpha",
                "isolation_level": sub.get("isolation_level", "restricted_context_procedural"),
                "teacher_actor": sub.get("teacher_actor", "teacher_sub_alpha"),
                "replay_verified_exact": False,
                "replay_verification_status": ver.verification_status,
                "error": ver.error or str(ver.diffs),
                "teacher_turns": [],
                "stop_status": "replay_failed",
            })
            continue

        try:
            rec = live.step_teacher(raw_resp, actor=str(sub.get("teacher_actor", "teacher_sub_alpha")))
            env_elapsed = round(time.monotonic() - t0, 3)
            runs.append({
                "schema_version": "sft-v2-alpha-run-v1",
                "anon_case_id": cid,
                "source_candidate_id": icase["source_candidate_id"],
                "task_id": icase["task_id"],
                "scenario": icase["scenario"],
                "config_type": "teacher_alpha",
                "isolation_level": sub.get("isolation_level", "restricted_context_procedural"),
                "teacher_actor": sub.get("teacher_actor", "teacher_sub_alpha"),
                "harness_version": ver.harness_version,
                "harness_config_sha256": ver.harness_config_sha256,
                "env_seed": int(icase["env_seed"]),
                "branch_turn_1based": int(icase["branch_turn_1based"]),
                "replay_verified_exact": True,
                "env_exec_s": env_elapsed,
                "teacher_wall_s": sub.get("teacher_wall_s"),
                "prefix_raw_responses": icase["prefix_raw_responses"],
                "prefix_messages": icase["prefix_messages_verified"],
                "teacher_turns": [rec.to_dict()],
                "env_done": bool(live.done),
                "terminal_metrics": live.terminal_metrics,
                "terminal_purchase": live.terminal_purchase,
                "stop_status": ("terminal_done" if live.done else "single_step_completed"),
                "executed_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            })
        finally:
            live.close()

    out = {
        "schema_version": "sft-v2-alpha-batch-v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "total_cases": len(runs),
        "replay_exact_count": sum(1 for r in runs if r.get("replay_verified_exact")),
        "valid_env_exec_count": sum(
            1 for r in runs
            if r.get("teacher_turns") and r["teacher_turns"][0].get("sent_to_env") and r["teacher_turns"][0].get("action_valid")
        ),
        "runs": runs,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
