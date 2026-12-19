#!/usr/bin/env python3
"""Stage A3.2 WP-A3.2.5: 16-Case Stratified 2nd-Opinion Consistency Analysis AND
Complete 149-Subagent Isolation Audit & Sanitized Transcript Index.

Covers:
  - 130 Teacher subagents (41 alpha + 89 delta/gamma across Batch-0/1/2)
  - 14 Teacher Blind Auditor subagents (2 Batch-0 + 6 Batch-1 + 6 Batch-2)
  - 3 Scarce Historical Anchor Blind Auditor subagents (WP-A3.2.6)
  - 2 Stratified 2nd-Opinion Consistency Re-Auditor subagents (16 cases)

Explicitly distinguishes:
  1. Server-side full-file 64-hex SHA-256 verification of complete observation bundles.
  2. Teacher-returned 16-hex SHA-256 acknowledgment prefix.
  3. Semantic reading, comprehension, and reasoning quality (audited independently).
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE_DIR = REPO_ROOT / "experiments/phase2/stage_a3_2"
BRAIN_DIR = Path("/Users/zzy/.gemini/antigravity/brain")
REGISTRY_PATH = STAGE_DIR / "subagent_registry.jsonl"


def strip_arg(v: Any) -> str:
    s = str(v or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return str(json.loads(s))
        except Exception:
            return s[1:-1]
    return s


def parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def sanitize_path(p: str) -> str:
    return (
        p.replace("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/", "<REPO>/")
        .replace("/Users/zzy/Desktop/Coding/shop-rl/", "<WORKSPACE>/")
        .replace("/Users/zzy/.gemini/antigravity/brain/", "<BRAIN>/")
    )


def audit_one_subagent(entry: dict[str, Any]) -> dict[str, Any]:
    cid = entry["conversation_id"]
    role = entry["role"]
    tpath = BRAIN_DIR / cid / ".system_generated/logs/transcript.jsonl"
    if not tpath.is_file():
        return {"conversation_id": cid, "role": role, "exists": False, "real_oob_reads": -1}

    t_sha256 = hashlib.sha256(tpath.read_bytes()).hexdigest()
    oob_reads: list[str] = []
    forbidden_cmds: list[str] = []
    other_tools: list[str] = []
    sanitized_tools: list[dict[str, Any]] = []
    timestamps: list[float] = []
    in_tok = 0
    cache_tok = 0
    out_tok = 0
    models = Counter()

    for ln in tpath.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        ts = parse_iso(rec.get("created_at"))
        if ts is not None:
            timestamps.append(ts)
        if rec.get("model"):
            models[str(rec["model"])] += 1
        in_tok += int(rec.get("input_tokens") or 0)
        cache_tok += int(rec.get("cache_read_tokens") or 0)
        out_tok += int(rec.get("output_tokens") or 0)

        for tc in rec.get("tool_calls") or []:
            name = str(tc.get("name") or "")
            args = {k: strip_arg(v) for k, v in (tc.get("args") or {}).items()}
            if name == "read_file":
                p = args.get("Path", "")
                sanitized_tools.append({"tool": "read_file", "path": sanitize_path(p)})
                if role == "teacher_alpha":
                    ok = p.endswith(f"decision_views/{entry['anon_case_id']}.json")
                elif role == "teacher_delta":
                    ok = p.endswith(f"decision_views/{entry['anon_case_id']}.json") or (
                        "/phase2-stage-a3_2-runs/teacher_obs/" in p
                        and f"_{entry['anon_case_id']}_" in p
                        and p.endswith(".json")
                    )
                else:
                    # Any blind auditor: ONLY spec + assigned blind batch JSON!
                    bid = entry.get("batch_id", "")
                    ok = p.endswith("docs/phase2/TEACHER_SEMANTIC_QUALITY_SPEC.md") or (
                        bool(bid) and p.endswith(f"{bid}.json")
                    )
                if not ok:
                    oob_reads.append(sanitize_path(p))
            elif name == "run_command":
                cmd = args.get("CommandLine", "")
                subcmd = "unknown"
                for sc in ("start", "step", "finish", "state"):
                    if f" {sc} " in cmd:
                        subcmd = sc
                        break
                sanitized_tools.append({"tool": "run_command", "cli_subcmd": subcmd})
                if role != "teacher_delta":
                    forbidden_cmds.append(cmd[:120])
                elif "sft_v2_teacher_cli.py" not in cmd or "--allow-missing-obs-ack" in cmd:
                    forbidden_cmds.append(cmd[:120])
                elif re.search(r"\b(cat|head|tail|less|grep|rg|ls|find)\b", cmd):
                    forbidden_cmds.append(cmd[:120])
            elif name in ("send_message", "finish"):
                sanitized_tools.append({"tool": name})
            else:
                other_tools.append(name)
                sanitized_tools.append({"tool": name})

    wall_s = round(max(timestamps) - min(timestamps), 2) if len(timestamps) >= 2 else 0.0
    return {
        "conversation_id": cid,
        "role": role,
        "batch_no": entry.get("batch_no"),
        "target_id": entry.get("anon_case_id") or entry.get("batch_id"),
        "exists": True,
        "transcript_sha256": t_sha256,
        "wall_s": wall_s,
        "models": dict(models),
        "input_tokens": in_tok,
        "cache_read_tokens": cache_tok,
        "output_tokens": out_tok,
        "n_tool_calls": len(sanitized_tools),
        "real_oob_reads": len(oob_reads),
        "oob_read_paths": oob_reads,
        "forbidden_cmds": forbidden_cmds,
        "other_tools": other_tools,
        "sanitized_tool_trace": sanitized_tools,
    }


def main() -> None:
    # 1. Consistency re-audit comparison (16 cases)
    primary_verdicts: dict[str, dict[str, Any]] = {}
    for bno in (0, 1, 2):
        for p in sorted(glob.glob(str(STAGE_DIR / f"wp4_batch{bno}/audit_results/*_verdict.json"))):
            for v in json.loads(Path(p).read_text(encoding="utf-8"))["verdicts"]:
                primary_verdicts[v["case_id"]] = v

    second_verdicts: dict[str, dict[str, Any]] = {}
    for p in sorted(glob.glob(str(STAGE_DIR / "wp5_consistency_reaudit/audit_results/*_verdict.json"))):
        for v in json.loads(Path(p).read_text(encoding="utf-8"))["verdicts"]:
            second_verdicts[v["case_id"]] = v

    cmp_rows = []
    exact_match = 0
    admit_match = 0
    primary_full_second_reject = 0
    primary_full_second_partial = 0
    for cid in sorted(second_verdicts):
        v1 = primary_verdicts[cid]
        v2 = second_verdicts[cid]
        same_v = v1["verdict"] == v2["verdict"]
        admit1 = v1["verdict"] in ("Full", "Partial")
        admit2 = v2["verdict"] in ("Full", "Partial")
        if same_v:
            exact_match += 1
        if admit1 == admit2:
            admit_match += 1
        if v1["verdict"] == "Full" and v2["verdict"] == "Reject":
            primary_full_second_reject += 1
        if v1["verdict"] == "Full" and v2["verdict"] == "Partial":
            primary_full_second_partial += 1
        cmp_rows.append({
            "case_id": cid,
            "primary_verdict": v1["verdict"],
            "second_opinion_verdict": v2["verdict"],
            "exact_match": same_v,
            "admissibility_match": admit1 == admit2,
            "primary_mask": v1.get("recommended_mask_turns_0based") or [],
            "second_mask": v2.get("recommended_mask_turns_0based") or [],
            "second_substantive_defects": v2.get("substantive_evidence_defects") or [],
            "second_efficiency_caveats": v2.get("efficiency_caveats") or [],
        })

    consistency_report = {
        "schema_version": "stage-a3_2-consistency-reaudit-report-v1",
        "n_cases_reaudited": len(cmp_rows),
        "exact_3way_agreement_count": exact_match,
        "exact_3way_agreement_pct": round(100.0 * exact_match / max(1, len(cmp_rows)), 2),
        "binary_admissibility_agreement_count": admit_match,
        "binary_admissibility_agreement_pct": round(100.0 * admit_match / max(1, len(cmp_rows)), 2),
        "primary_full_vs_second_reject_count": primary_full_second_reject,
        "primary_full_vs_second_partial_count": primary_full_second_partial,
        "scope_disclaimer": "Consistency metrics apply strictly to this 16-case stratified sample and the two independent blind auditor passes; they must NOT be extrapolated as a zero miss rate over the entire master pool.",
        "comparisons": cmp_rows,
    }
    (STAGE_DIR / "wp5_consistency_reaudit/consistency_reaudit_16_report.json").write_text(
        json.dumps(consistency_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2. Full 149-subagent isolation & sanitized transcript index
    reg_entries = [json.loads(ln) for ln in REGISTRY_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Deduplicate by conversation_id preserving order
    seen_cids = set()
    uniq_entries = []
    for e in reg_entries:
        if e["conversation_id"] not in seen_cids:
            seen_cids.add(e["conversation_id"])
            uniq_entries.append(e)

    audits = [audit_one_subagent(e) for e in uniq_entries]
    by_role = Counter(a["role"] for a in audits)
    total_oob = sum(max(0, a["real_oob_reads"]) for a in audits)
    total_forbid = sum(len(a.get("forbidden_cmds") or []) + len(a.get("other_tools") or []) for a in audits)

    # Aggregate token telemetry by role
    tokens_by_role: dict[str, dict[str, int]] = {}
    for r in sorted(by_role):
        sub = [a for a in audits if a["role"] == r]
        tokens_by_role[r] = {
            "count": len(sub),
            "input_tokens": sum(a.get("input_tokens", 0) for a in sub),
            "cache_read_tokens": sum(a.get("cache_read_tokens", 0) for a in sub),
            "output_tokens": sum(a.get("output_tokens", 0) for a in sub),
            "total_oob_reads": sum(max(0, a.get("real_oob_reads", 0)) for a in sub),
        }

    iso_index = {
        "schema_version": "stage-a3_2-subagent-isolation-and-transcript-index-v1",
        "total_subagents_audited": len(audits),
        "counts_by_role": dict(by_role),
        "total_real_oob_reads": total_oob,
        "total_forbidden_cmds_or_tools": total_forbid,
        "all_subagents_passed_isolation": (total_oob == 0 and total_forbid == 0 and all(a["exists"] for a in audits)),
        "three_way_verification_distinction": {
            "layer_1_server_64hex_sha256": "Server-side full-file 64-hex SHA-256 verification of the complete observation JSON bundle written to disk by sft_v2_teacher_cli.py v2.1.",
            "layer_2_teacher_16hex_ack": "Teacher-returned >=16-hex SHA-256 prefix proving the Teacher accessed the exact bundle file before submitting a step.",
            "layer_3_semantic_comprehension": "Independent visible-evidence semantic quality evaluation by read-only Blind Auditors (plus 16-case 2nd-opinion consistency re-audit). Neither 64-hex hash nor 16-hex ack proves semantic understanding.",
        },
        "tokens_and_isolation_by_role": tokens_by_role,
        "subagents": audits,
    }
    (STAGE_DIR / "wp5_subagent_isolation_and_transcript_index.json").write_text(
        json.dumps(iso_index, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "consistency_16": {k: v for k, v in consistency_report.items() if k != "comparisons"},
                "divergences": [r for r in cmp_rows if not r["exact_match"]],
                "total_subagents_audited": len(audits),
                "counts_by_role": dict(by_role),
                "total_real_oob_reads": total_oob,
                "total_forbidden_cmds_or_tools": total_forbid,
                "all_subagents_passed_isolation": iso_index["all_subagents_passed_isolation"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
