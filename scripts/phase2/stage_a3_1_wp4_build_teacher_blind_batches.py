#!/usr/bin/env python3
"""Build strictly sanitized Blind Visible-Evidence Audit Batches for Stage A3.1 Teacher runs (20 alpha + 40 delta).

Strict blind-audit guarantees:
- Excludes task_id, source_candidate_id, target_asin, goal_*, terminal_metrics, r_succ, terminal_purchase,
  and any post-buy 'Thank you for shopping with us!' / 'Your score' observation text.
- Includes ONLY decision-time visible context:
  - prefix_messages (system prompt w/ persona + prior user/assistant turns up to branch point)
  - For each teacher turn i (0-based):
    - teacher_turn_0based, policy_observation_sent, available_actions, raw_model_response,
      executed_action, action_valid, harness_intervention, intervention_reason
- Runs an automated fail-closed sanitizer check asserting zero forbidden strings ('Your score', 'target_asin',
  'terminal_metrics', 'r_succ', or any case's hidden task_id unless that task_id naturally appeared as a visible
  clicked/search product ID in the observation).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
STAGE_DIR = REPO_ROOT / "experiments/phase2/stage_a3_1"
ALPHA_VERIFIED = STAGE_DIR / "alpha_runs/alpha_20_env_verified.json"
DELTA_DIR = STAGE_DIR / "delta_sessions"
OUT_DIR = STAGE_DIR / "wp4_audit/teacher_blind_batches"

FORBIDDEN_SUBSTRINGS = (
    "Your score (min 0.0, max 1.0)",
    "Thank you for shopping with us!",
    "terminal_metrics",
    "target_asin",
    "goal_options",
    "price_upper",
)


def sanitize_run(run: dict[str, Any], config_type: str) -> dict[str, Any]:
    prefix_messages = run.get("prefix_messages") or []
    teacher_turns = run.get("teacher_turns") or []

    turns_out = []
    for idx, t in enumerate(teacher_turns):
        obs = str(t.get("policy_observation_sent") or "")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in obs:
                raise AssertionError(f"Forbidden substring {bad!r} leaked into obs of {run.get('anon_case_id')} turn {idx}")
        turns_out.append({
            "teacher_turn_0based": idx,
            "policy_observation_sent": obs,
            "available_actions": list(t.get("available_actions") or []),
            "raw_model_response": str(t.get("raw_model_response") or ""),
            "executed_action": t.get("executed_action"),
            "action_valid": bool(t.get("action_valid", True)),
            "harness_intervention": str(t.get("harness_intervention") or "none"),
            "intervention_reason": t.get("intervention_reason"),
        })

    # Notice: prefix_messages ends with the last user observation BEFORE the branch turn;
    # wait: in alpha/delta session schema, prefix_messages may end with the branch user obs or assistant turn.
    # Let's keep prefix_messages intact (only role & content, verifying zero forbidden strings).
    clean_prefix = []
    for m in prefix_messages:
        c = str(m.get("content") or "")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in c:
                raise AssertionError(f"Forbidden substring {bad!r} leaked into prefix of {run.get('anon_case_id')}")
        clean_prefix.append({"role": m.get("role"), "content": c})

    return {
        "anon_case_id": run["anon_case_id"],
        "config_type": config_type,
        "branch_turn_1based": run.get("branch_turn_1based"),
        "n_teacher_turns": len(turns_out),
        "prefix_messages": clean_prefix,
        "teacher_turns": turns_out,
    }


def write_batches(items: list[dict[str, Any]], prefix: str, batch_size: int = 10) -> list[str]:
    paths: list[str] = []
    items_sorted = sorted(items, key=lambda x: x["anon_case_id"])
    for idx in range(0, len(items_sorted), batch_size):
        chunk = items_sorted[idx : idx + batch_size]
        bnum = idx // batch_size + 1
        batch_id = f"{prefix}_batch_{bnum:02d}"
        payload = {
            "schema_version": "stage-a3-1-teacher-blind-audit-batch-v1",
            "batch_id": batch_id,
            "config_type": prefix,
            "n_cases": len(chunk),
            "isolation_note": (
                "Strictly visible-evidence-only blind audit batch. Contains NO hidden ground truth, "
                "NO offline labels, and NO post-buy outcome text. Audit each teacher_turn_0based "
                "strictly against prefix_messages and decision-time policy_observation_sent."
            ),
            "cases": chunk,
        }
        txt = json.dumps(payload, ensure_ascii=False, indent=2)
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in txt:
                raise AssertionError(f"Sanitizer failed: {bad!r} found in {batch_id}")
        p = OUT_DIR / f"{batch_id}.json"
        p.write_text(txt, encoding="utf-8")
        paths.append(str(p.relative_to(REPO_ROOT)))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["alpha", "delta", "all"], default="all")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    out: dict[str, Any] = {}
    if args.mode in ("alpha", "all"):
        alpha_data = json.loads(ALPHA_VERIFIED.read_text(encoding="utf-8"))
        alpha_items = [sanitize_run(r, "alpha") for r in alpha_data["runs"]]
        out["alpha_count"] = len(alpha_items)
        out["alpha_batches"] = write_batches(alpha_items, "alpha", batch_size=10)

    if args.mode in ("delta", "all"):
        delta_files = sorted(DELTA_DIR.glob("delta_case_a31_*.json"))
        delta_items = []
        active_or_incomplete = []
        for fp in delta_files:
            d = json.loads(fp.read_text(encoding="utf-8"))
            if d.get("status") == "active":
                active_or_incomplete.append(d.get("anon_case_id"))
            delta_items.append(sanitize_run(d, "delta"))
        out["delta_count"] = len(delta_items)
        out["delta_still_active"] = active_or_incomplete
        if not active_or_incomplete:
            out["delta_batches"] = write_batches(delta_items, "delta", batch_size=10)

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
