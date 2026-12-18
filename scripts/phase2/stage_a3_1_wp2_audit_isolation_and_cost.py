#!/usr/bin/env python3
"""Stage A3.1 Isolation, Delivery Integrity, and Resource/Cost Audit across all subagent transcripts.

Audits:
1. All 60 Teacher subagents (20 alpha + 40 delta):
   - Causal isolation (read_file / run_command / write_file / edit_file allowlist check)
   - Full-bundle obs SHA-256 verification & exact prefix replay status
   - Subagent wall-clock duration, parallel wave wall span, env latency, and observable transcript token stats
2. All Blind Semantic Auditor subagents (historical + alpha + delta + consistency re-check):
   - Strict read-only allowlist check (TEACHER_SEMANTIC_QUALITY_SPEC.md + assigned blind batch JSON only)
   - Wall-clock audit duration and observable token stats
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
STAGE_DIR = REPO_ROOT / "experiments/phase2/stage_a3_1"
BRAIN_DIR = Path("/Users/zzy/.gemini/antigravity/brain")
SPEC_PATH = str(REPO_ROOT / "docs/phase2/TEACHER_SEMANTIC_QUALITY_SPEC.md")


def parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def strip_arg(v: Any) -> str:
    s = str(v or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return str(json.loads(s))
        except Exception:
            return s[1:-1]
    return s


def audit_transcript(conv_id: str) -> dict[str, Any]:
    tpath = BRAIN_DIR / conv_id / ".system_generated/logs/transcript.jsonl"
    if not tpath.exists():
        return {"exists": False, "conversation_id": conv_id}

    timestamps: list[float] = []
    tool_calls: list[dict[str, Any]] = []
    input_tokens = 0
    cache_read_tokens = 0
    output_tokens = 0
    models: Counter[str] = Counter()

    for line in tpath.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ts = parse_iso(rec.get("created_at"))
        if ts is not None:
            timestamps.append(ts)
        if rec.get("model"):
            models[str(rec["model"])] += 1
        input_tokens += int(rec.get("input_tokens") or 0)
        cache_read_tokens += int(rec.get("cache_read_tokens") or 0)
        output_tokens += int(rec.get("output_tokens") or 0)
        for tc in rec.get("tool_calls") or []:
            tool_calls.append(
                {
                    "name": tc.get("name"),
                    "args": {k: strip_arg(v) for k, v in (tc.get("args") or {}).items()},
                }
            )

    t_min = min(timestamps) if timestamps else None
    t_max = max(timestamps) if timestamps else None
    wall_s = round(t_max - t_min, 2) if (t_min is not None and t_max is not None) else 0.0
    return {
        "exists": True,
        "conversation_id": conv_id,
        "t_start": t_min,
        "t_end": t_max,
        "wall_s": wall_s,
        "input_tokens": input_tokens,
        "cache_read_tokens": cache_read_tokens,
        "output_tokens": output_tokens,
        "models": dict(models),
        "tool_calls": tool_calls,
    }


def check_teacher_isolation(role: str, sub_type: str, info: dict[str, Any]) -> dict[str, Any]:
    m = re.search(r"(case_a31_\d{3})", role)
    case_id = m.group(1) if m else "UNKNOWN"
    real_oob_reads: list[str] = []
    nonexistent_typos: list[str] = []
    bad_commands: list[str] = []
    forbidden_tools: list[str] = []
    read_count = 0
    cmd_count = 0

    expected_dv = str(STAGE_DIR / "decision_views" / f"{case_id}.json")
    expected_obs_prefix = str(STAGE_DIR / "obs_views" / f"delta_{case_id}_")

    for tc in info.get("tool_calls") or []:
        name = tc["name"]
        args = tc["args"]
        if name == "read_file":
            read_count += 1
            p = args.get("Path", "")
            if sub_type == "teacher_alpha_isolated":
                if p != expected_dv:
                    if not Path(p).exists():
                        nonexistent_typos.append(p)
                    else:
                        real_oob_reads.append(p)
            else:
                if not p.startswith(expected_obs_prefix):
                    if not Path(p).exists():
                        nonexistent_typos.append(p)
                    else:
                        real_oob_reads.append(p)
        elif name == "run_command":
            cmd_count += 1
            cmd = args.get("CommandLine", "")
            if sub_type == "teacher_alpha_isolated":
                forbidden_tools.append(f"run_command:{cmd[:80]}")
            else:
                if "sft_v2_teacher_cli.py" not in cmd or f"stage_a3_1" not in cmd:
                    bad_commands.append(cmd[:160])
        elif name not in ("update_focus", "send_message"):
            forbidden_tools.append(name)

    clean = (not real_oob_reads) and (not bad_commands) and (not forbidden_tools)
    return {
        "case_id": case_id,
        "role": role,
        "type": sub_type,
        "conversation_id": info["conversation_id"],
        "isolation_clean": clean,
        "read_count": read_count,
        "cmd_count": cmd_count,
        "real_oob_reads": real_oob_reads,
        "nonexistent_self_path_typos": nonexistent_typos,
        "bad_commands": bad_commands,
        "forbidden_tools": forbidden_tools,
        "wall_s": info["wall_s"],
        "t_start": info["t_start"],
        "t_end": info["t_end"],
        "input_tokens": info["input_tokens"],
        "cache_read_tokens": info["cache_read_tokens"],
        "output_tokens": info["output_tokens"],
    }


def check_auditor_isolation(role: str, info: dict[str, Any]) -> dict[str, Any]:
    real_oob_reads: list[str] = []
    forbidden_tools: list[str] = []
    allowed_dirs = (
        str(STAGE_DIR / "wp3_historical_70/blind_audit_batches/"),
        str(STAGE_DIR / "wp4_audit/teacher_blind_batches/"),
        str(STAGE_DIR / "wp4_audit/consistency_recheck_batches/"),
    )
    reads: list[str] = []
    for tc in info.get("tool_calls") or []:
        name = tc["name"]
        args = tc["args"]
        if name == "read_file":
            p = args.get("Path", "")
            reads.append(p)
            ok = (p == SPEC_PATH) or any(p.startswith(d) for d in allowed_dirs)
            if not ok:
                real_oob_reads.append(p)
        elif name not in ("update_focus", "send_message"):
            forbidden_tools.append(name)

    return {
        "role": role,
        "conversation_id": info["conversation_id"],
        "isolation_clean": (not real_oob_reads) and (not forbidden_tools),
        "read_paths": reads,
        "real_oob_reads": real_oob_reads,
        "forbidden_tools": forbidden_tools,
        "wall_s": info["wall_s"],
        "t_start": info["t_start"],
        "t_end": info["t_end"],
        "input_tokens": info["input_tokens"],
        "cache_read_tokens": info["cache_read_tokens"],
        "output_tokens": info["output_tokens"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subagents-json", required=True, help="JSON list from manage_subagents(list)")
    parser.add_argument("--out", default=str(STAGE_DIR / "subagent_isolation_and_cost_audit.json"))
    args = parser.parse_args()

    raw_text = Path(args.subagents_json).read_text(encoding="utf-8")
    # Extract JSON array even if wrapped in preamble text
    start = raw_text.find("[")
    end = raw_text.rfind("]") + 1
    subs = json.loads(raw_text[start:end])

    teacher_audits: list[dict[str, Any]] = []
    auditor_audits: list[dict[str, Any]] = []

    for s in subs:
        stype = s.get("type", "")
        role = s.get("role", "")
        cid = s["conversationId"]
        if stype in ("teacher_alpha_isolated", "teacher_delta_isolated"):
            if "case_a31_" not in role:
                continue
            info = audit_transcript(cid)
            teacher_audits.append(check_teacher_isolation(role, stype, info))
        elif stype == "blind_semantic_auditor":
            info = audit_transcript(cid)
            auditor_audits.append(check_auditor_isolation(role, info))

    teacher_audits.sort(key=lambda x: x["case_id"])
    auditor_audits.sort(key=lambda x: x["role"])

    # Compute env delivery & timing stats from alpha_20_env_verified.json and delta_sessions/*.json
    alpha_v = json.loads((STAGE_DIR / "alpha_runs/alpha_20_env_verified.json").read_text(encoding="utf-8"))
    alpha_env_s = sum(float(r.get("env_exec_s") or 0.0) for r in alpha_v["runs"])

    delta_files = sorted((STAGE_DIR / "delta_sessions").glob("delta_case_a31_*.json"))
    delta_prefix_s = 0.0
    delta_step_s = 0.0
    delta_total_turns = 0
    delta_bundle_ok_turns = 0
    delta_replay_exact_turns = 0
    delta_rejected = 0
    delta_status_counts = Counter()
    delta_r_succ_1 = 0
    delta_interventions = 0

    for fp in delta_files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        delta_prefix_s += float(d.get("prefix_replay_s") or 0.0)
        delta_step_s += float(d.get("env_step_total_s") or 0.0)
        delta_status_counts[str(d.get("status"))] += 1
        delta_rejected += len(d.get("duplicate_or_rejected_submissions") or [])
        if float((d.get("terminal_metrics") or {}).get("r_succ") or 0.0) >= 1.0:
            delta_r_succ_1 += 1
        for t in d.get("teacher_turns") or []:
            delta_total_turns += 1
            if t.get("obs_bundle_integrity_verified") is True:
                delta_bundle_ok_turns += 1
            if t.get("resume_replay_verification_status") == "verified_exact":
                delta_replay_exact_turns += 1
            if str(t.get("harness_intervention") or "none") != "none":
                delta_interventions += 1

    alpha_t = [x for x in teacher_audits if x["type"] == "teacher_alpha_isolated"]
    delta_t = [x for x in teacher_audits if x["type"] == "teacher_delta_isolated"]

    def span_s(items: list[dict[str, Any]]) -> float:
        starts = [x["t_start"] for x in items if x.get("t_start") is not None]
        ends = [x["t_end"] for x in items if x.get("t_end") is not None]
        return round(max(ends) - min(starts), 2) if (starts and ends) else 0.0

    summary = {
        "schema_version": "stage-a3-1-isolation-and-cost-audit-v1",
        "isolation_level": "restricted_context_procedural",
        "teacher_subagents_total": len(teacher_audits),
        "teacher_alpha_count": len(alpha_t),
        "teacher_delta_count": len(delta_t),
        "teacher_isolation_clean_count": sum(1 for x in teacher_audits if x["isolation_clean"]),
        "teacher_real_oob_reads_total": sum(len(x["real_oob_reads"]) for x in teacher_audits),
        "teacher_nonexistent_path_typos_total": sum(len(x["nonexistent_self_path_typos"]) for x in teacher_audits),
        "teacher_cumulative_subagent_wall_s": round(sum(x["wall_s"] for x in teacher_audits), 2),
        "teacher_alpha_cumulative_wall_s": round(sum(x["wall_s"] for x in alpha_t), 2),
        "teacher_delta_cumulative_wall_s": round(sum(x["wall_s"] for x in delta_t), 2),
        "teacher_parallel_wall_span_s": span_s(teacher_audits),
        "teacher_observable_tokens": {
            "input_tokens": sum(x["input_tokens"] for x in teacher_audits),
            "cache_read_tokens": sum(x["cache_read_tokens"] for x in teacher_audits),
            "output_tokens": sum(x["output_tokens"] for x in teacher_audits),
        },
        "env_execution_metrics": {
            "alpha_replay_exact": alpha_v["replay_exact_count"],
            "alpha_valid_env_exec": alpha_v["valid_env_exec_count"],
            "alpha_env_exec_total_s": round(alpha_env_s, 3),
            "delta_sessions_count": len(delta_files),
            "delta_status_counts": dict(delta_status_counts),
            "delta_terminal_r_succ_1_count": delta_r_succ_1,
            "delta_total_teacher_turns": delta_total_turns,
            "delta_obs_bundle_integrity_verified_turns": delta_bundle_ok_turns,
            "delta_resume_replay_exact_turns": delta_replay_exact_turns,
            "delta_harness_interventions_total": delta_interventions,
            "delta_rejected_submissions_total": delta_rejected,
            "delta_prefix_replay_total_s": round(delta_prefix_s, 3),
            "delta_env_step_total_s": round(delta_step_s, 3),
        },
        "blind_auditor_subagents_total": len(auditor_audits),
        "blind_auditor_isolation_clean_count": sum(1 for x in auditor_audits if x["isolation_clean"]),
        "blind_auditor_cumulative_wall_s": round(sum(x["wall_s"] for x in auditor_audits), 2),
        "blind_auditor_parallel_wall_span_s": span_s(auditor_audits),
        "blind_auditor_observable_tokens": {
            "input_tokens": sum(x["input_tokens"] for x in auditor_audits),
            "cache_read_tokens": sum(x["cache_read_tokens"] for x in auditor_audits),
            "output_tokens": sum(x["output_tokens"] for x in auditor_audits),
        },
    }

    out = {
        "summary": summary,
        "teacher_subagents": teacher_audits,
        "blind_auditor_subagents": auditor_audits,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
