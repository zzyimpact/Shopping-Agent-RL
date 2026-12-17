#!/usr/bin/env python3
"""Stage A2.2: Narrow Restricted-Visibility Interactive CLI for Config delta (and gamma).

Exposes a minimal, auditable command loop for a subscription Coding Agent (or human
independent session) to perform genuine multi-turn interactive recovery from a verified
student error prefix WITHOUT ever seeing task_id, target ASIN annotations, ground-truth
options, price_upper, or reward metrics.

Commands:
  - start  --case <anon_case_id> [--max-teacher-steps 10]
  - state  --session <session_id>
  - step   --session <session_id> --expected-step <1based_teacher_step> (--response <text> | --response-file <path>)
  - finish --session <session_id> --status <completed|partial_stop|abandoned> [--note <text>]

Persistence & safety:
  - Deterministically replays `prefix_raw_responses + prior_teacher_raw_responses` on each
    `step` call through frozen Harness V2.2 + V2 ShopSimulator, avoiding stale HTTP sessions
    and supporting crash/resume cleanly.
  - Enforces `--expected-step` idempotency guard against duplicate submissions.
  - Saves full native trace + terminal reward metrics strictly in internal session storage;
    NEVER echoes task_id, ground truth, or reward scores to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
sys.path.insert(0, str(REPO_ROOT / "src"))

from env.teacher_env_client import TeacherEnvClient
from training.sft_v2_replay import replay_to_branch
from training.sft_v2_teacher_views import assert_decision_view_clean, build_decision_view

DEFAULT_INTERNAL_STORE = REPO_ROOT / "experiments/phase2/stage_a2/internal_case_store/cases.json"
DEFAULT_SESSION_DIR = REPO_ROOT / "experiments/phase2/stage_a2/delta_sessions"
DEFAULT_ENV_ENDPOINT = os.environ.get("SFT_V2_ENV_ENDPOINT", "http://127.0.0.1:56108")


def _load_internal_case(store_path: Path, anon_case_id: str) -> dict[str, Any]:
    data = json.loads(store_path.read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else data
    for c in cases:
        if c["anon_case_id"] == anon_case_id:
            return c
    raise KeyError(f"Unknown anon_case_id: {anon_case_id}")


def _session_path(session_dir: Path, session_id: str) -> Path:
    return session_dir / f"{session_id}.json"


def _emit_safe(payload: dict[str, Any], forbidden_task_id: str | None = None) -> None:
    """Emit JSON to stdout after checking that no internal truth keys are present."""
    for bad in ("task_id", "target_asin", "terminal_metrics", "reward_metrics", "student_original_reward_metrics"):
        if bad in payload:
            raise RuntimeError(f"Refusing to emit forbidden field '{bad}' to Teacher stdout")
    if forbidden_task_id:
        for k, v in payload.items():
            # Legitimate page observations, clickable button lists, and Teacher's own executed_action
            # may naturally contain the product ASIN when visible on the page.
            if k in ("messages", "current_observation", "next_observation", "available_actions", "executed_action"):
                continue
            if str(forbidden_task_id) in json.dumps(v, ensure_ascii=False):
                raise RuntimeError(f"CLI_SAFETY_GUARD_TRIGGERED in field '{k}'")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def cmd_start(args: argparse.Namespace) -> None:
    store_path = Path(args.internal_store)
    session_dir = Path(args.session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)

    icase = _load_internal_case(store_path, args.case)
    client = TeacherEnvClient(args.endpoint, expected_protocol_version="v2")

    t0 = time.monotonic()
    ver, live = replay_to_branch(
        client=client,
        task_id=icase["task_id"],
        scenario=icase["scenario"],
        prefix_raw_responses=icase["prefix_raw_responses"],
        harness_preset="v2_default",
        env_seed=int(icase["env_seed"]),
        keep_session_open=False,
        replay_mode="raw_responses",
    )
    replay_s = round(time.monotonic() - t0, 3)
    if not ver.verified_exact or ver.error:
        raise RuntimeError(f"Prefix replay failed for {args.case}: err={ver.error}")
    if ver.branch_observation_sent != icase["branch_observation_sent"]:
        raise RuntimeError(f"Branch observation hash mismatch for {args.case}; refusing to fabricate state")

    dview = build_decision_view(
        icase,
        decision_mode="delta_multi_turn",
        max_teacher_steps=args.max_teacher_steps,
    )
    assert_decision_view_clean(dview, forbidden_task_id=icase["task_id"])

    session_id = f"delta_{args.case}_{uuid.uuid4().hex[:8]}"
    state = {
        "schema_version": "sft-v2-delta-session-v1",
        "session_id": session_id,
        "anon_case_id": icase["anon_case_id"],
        "source_candidate_id": icase["source_candidate_id"],
        "task_id": icase["task_id"],
        "scenario": icase["scenario"],
        "config_type": args.config_type,
        "isolation_level": args.isolation_level,
        "teacher_actor": args.teacher_actor,
        "harness_version": ver.harness_version,
        "harness_config_sha256": ver.harness_config_sha256,
        "env_seed": int(icase["env_seed"]),
        "branch_turn_1based": int(icase["branch_turn_1based"]),
        "max_teacher_steps": int(args.max_teacher_steps),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "status": "active",
        "stop_status": None,
        "stop_note": None,
        "env_done": False,
        "prefix_replay_s": replay_s,
        "env_step_total_s": 0.0,
        "prefix_raw_responses": icase["prefix_raw_responses"],
        "prefix_messages": dview["messages"],
        "current_observation_sent": ver.branch_observation_sent,
        "current_available_actions": ver.branch_available_actions,
        "teacher_turns": [],
        "terminal_metrics": None,
        "terminal_purchase": None,
        "duplicate_or_rejected_submissions": [],
    }
    _session_path(session_dir, session_id).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    _emit_safe(
        {
            "session_id": session_id,
            "anon_case_id": icase["anon_case_id"],
            "status": "active",
            "next_teacher_step": 1,
            "max_teacher_steps": int(args.max_teacher_steps),
            "current_env_turn_1based": int(icase["branch_turn_1based"]),
            "protocol_reminder": dview["protocol_reminder"],
            "messages": dview["messages"],
            "current_observation": ver.branch_observation_sent,
            "available_actions": ver.branch_available_actions,
        },
        forbidden_task_id=icase["task_id"],
    )


def cmd_state(args: argparse.Namespace) -> None:
    sp = _session_path(Path(args.session_dir), args.session)
    state = json.loads(sp.read_text(encoding="utf-8"))
    next_step = len(state["teacher_turns"]) + 1
    _emit_safe(
        {
            "session_id": state["session_id"],
            "anon_case_id": state["anon_case_id"],
            "status": state["status"],
            "env_done": state["env_done"],
            "completed_teacher_steps": len(state["teacher_turns"]),
            "next_teacher_step": next_step,
            "max_teacher_steps": state["max_teacher_steps"],
            "current_observation": state["current_observation_sent"],
            "available_actions": state["current_available_actions"],
        },
        forbidden_task_id=state["task_id"],
    )


def cmd_step(args: argparse.Namespace) -> None:
    sp = _session_path(Path(args.session_dir), args.session)
    state = json.loads(sp.read_text(encoding="utf-8"))
    tid = state["task_id"]

    if state["status"] != "active" or state["env_done"]:
        state["duplicate_or_rejected_submissions"].append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            "reason": f"session_not_active:{state['status']}",
            "expected_step": args.expected_step,
        })
        sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(f"ERROR: session {args.session} is not active (status={state['status']}, env_done={state['env_done']})")

    expected = len(state["teacher_turns"]) + 1
    if args.expected_step is not None and int(args.expected_step) != expected:
        state["duplicate_or_rejected_submissions"].append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            "reason": f"step_mismatch:got={args.expected_step},expected={expected}",
        })
        sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(f"ERROR: duplicate/out-of-order step submission: expected_step={expected}, got={args.expected_step}")

    if expected > int(state["max_teacher_steps"]):
        state["status"] = "budget_exhausted"
        state["stop_status"] = "budget_exhausted"
        sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(f"ERROR: max_teacher_steps={state['max_teacher_steps']} reached")

    if args.response_file:
        raw_response = Path(args.response_file).read_text(encoding="utf-8").strip()
    elif args.response is not None:
        raw_response = args.response.strip()
    else:
        raise SystemExit("ERROR: must specify --response or --response-file")

    prior_responses = list(state["prefix_raw_responses"]) + [t["raw_model_response"] for t in state["teacher_turns"]]
    client = TeacherEnvClient(args.endpoint, expected_protocol_version="v2")

    t0 = time.monotonic()
    ver, live = replay_to_branch(
        client=client,
        task_id=tid,
        scenario=state["scenario"],
        prefix_raw_responses=prior_responses,
        harness_preset="v2_default",
        env_seed=int(state["env_seed"]),
        keep_session_open=True,
        replay_mode="raw_responses",
    )
    if not ver.verified_exact or live is None:
        if live is not None:
            live.close()
        raise RuntimeError(f"State restoration failed before step {expected}: {ver.error}")

    try:
        if live.current_obs_sent != state["current_observation_sent"]:
            raise RuntimeError("State drift detected during deterministic resume; aborting step.")
        rec = live.step_teacher(raw_response, actor=state["teacher_actor"])
        step_elapsed = round(time.monotonic() - t0, 3)

        state["teacher_turns"].append(rec.to_dict())
        state["env_step_total_s"] = round(float(state["env_step_total_s"]) + step_elapsed, 3)
        state["current_observation_sent"] = live.current_obs_sent
        state["current_available_actions"] = live.current_avail
        state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S CST")

        if live.done:
            state["env_done"] = True
            state["status"] = "completed_env"
            state["stop_status"] = rec.terminated_by or "terminal_done"
            state["terminal_metrics"] = live.terminal_metrics
            state["terminal_purchase"] = live.terminal_purchase
        elif len(state["teacher_turns"]) >= int(state["max_teacher_steps"]):
            state["status"] = "budget_exhausted"
            state["stop_status"] = "teacher_step_budget_reached"

        sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

        _emit_safe(
            {
                "session_id": state["session_id"],
                "anon_case_id": state["anon_case_id"],
                "teacher_step_executed": expected,
                "env_turn_1based": rec.turn_1based,
                "executed_action": rec.executed_action,
                "sent_to_env": rec.sent_to_env,
                "action_valid": rec.action_valid,
                "harness_intervention": rec.harness_intervention,
                "intervention_reason": rec.intervention_reason,
                "episode_ended": bool(live.done),
                "session_status": state["status"],
                "remaining_teacher_steps": max(0, int(state["max_teacher_steps"]) - len(state["teacher_turns"])),
                "next_observation": live.current_obs_sent if not live.done else "[会话已结束：动作已触发环境终局]",
                "available_actions": live.current_avail if not live.done else None,
            },
            forbidden_task_id=tid,
        )
    finally:
        live.close()


def cmd_finish(args: argparse.Namespace) -> None:
    sp = _session_path(Path(args.session_dir), args.session)
    state = json.loads(sp.read_text(encoding="utf-8"))
    if state["status"] == "active":
        state["status"] = args.status
        state["stop_status"] = args.status
    state["stop_note"] = args.note
    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S CST")
    sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    _emit_safe(
        {
            "session_id": state["session_id"],
            "anon_case_id": state["anon_case_id"],
            "status": state["status"],
            "stop_status": state["stop_status"],
            "total_teacher_steps": len(state["teacher_turns"]),
            "env_done": state["env_done"],
            "stop_note": args.note,
        },
        forbidden_task_id=state["task_id"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A2 Config delta/gamma restricted interactive CLI")
    parser.add_argument("--internal-store", default=str(DEFAULT_INTERNAL_STORE))
    parser.add_argument("--session-dir", default=str(DEFAULT_SESSION_DIR))
    parser.add_argument("--endpoint", default=DEFAULT_ENV_ENDPOINT)

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start")
    p_start.add_argument("--case", required=True, help="Anonymous case ID (e.g., case_a2_001)")
    p_start.add_argument("--max-teacher-steps", type=int, default=10)
    p_start.add_argument("--config-type", default="teacher_delta")
    p_start.add_argument("--isolation-level", default="restricted_context_procedural")
    p_start.add_argument("--teacher-actor", default="teacher_sub_delta")

    p_state = sub.add_parser("state")
    p_state.add_argument("--session", required=True)

    p_step = sub.add_parser("step")
    p_step.add_argument("--session", required=True)
    p_step.add_argument("--expected-step", type=int, default=None)
    p_step.add_argument("--response", default=None)
    p_step.add_argument("--response-file", default=None)

    p_fin = sub.add_parser("finish")
    p_fin.add_argument("--session", required=True)
    p_fin.add_argument("--status", choices=["completed", "partial_stop", "abandoned"], default="partial_stop")
    p_fin.add_argument("--note", default="")

    args = parser.parse_args()
    if args.cmd == "start":
        cmd_start(args)
    elif args.cmd == "state":
        cmd_state(args)
    elif args.cmd == "step":
        cmd_step(args)
    elif args.cmd == "finish":
        cmd_finish(args)


if __name__ == "__main__":
    main()
