#!/usr/bin/env python3
"""Stage A3.2 WP-A3.2.4: Per-Batch Teacher Telemetry, Posterior Verification,
Transcript Isolation Audit (`real_oob_reads == 0`), and Sanitized Blind Audit Batch Exporter.

Works identically for Batch-0 (20), Batch-1 (55), Batch-2 (55), and optional Batch-3 (§8.2 δ-B supplement).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from analysis.sft_v2_action_taxonomy import detect_page_type

STAGE_DIR = REPO_ROOT / "experiments/phase2/stage_a3_2"
BRAIN_DIR = Path("/Users/zzy/.gemini/antigravity/brain")
MANIFEST_130 = STAGE_DIR / "wp2_manifest/production_manifest_130.json"
STORE_PATH = STAGE_DIR / "internal_case_store/cases.json"
REGISTRY_PATH = STAGE_DIR / "subagent_registry.jsonl"


def strip_arg(v: Any) -> str:
    s = str(v or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return str(json.loads(s))
        except Exception:
            return s[1:-1]
    return s


def audit_teacher_transcript(conv_id: str, anon_case_id: str, role: str) -> dict[str, Any]:
    tpath = BRAIN_DIR / conv_id / ".system_generated/logs/transcript.jsonl"
    if not tpath.is_file():
        return {"conversation_id": conv_id, "anon_case_id": anon_case_id, "exists": False, "real_oob_reads": -1}

    oob_reads: list[str] = []
    forbidden_cmds: list[str] = []
    other_tools: list[str] = []
    n_reads = 0
    n_cmds = 0
    in_tok = 0
    out_tok = 0

    for ln in tpath.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        in_tok += int(rec.get("input_tokens") or 0)
        out_tok += int(rec.get("output_tokens") or 0)
        for tc in rec.get("tool_calls") or []:
            name = tc.get("name")
            args = {k: strip_arg(v) for k, v in (tc.get("args") or {}).items()}
            if name == "read_file":
                n_reads += 1
                p = args.get("Path", "")
                ok_dv = p.endswith(f"decision_views/{anon_case_id}.json")
                ok_obs = (
                    role == "teacher_delta"
                    and "/phase2-stage-a3_2-runs/teacher_obs/" in p
                    and f"_{anon_case_id}_" in p
                    and p.endswith(".json")
                )
                if not (ok_dv or ok_obs):
                    oob_reads.append(p)
            elif name == "run_command":
                n_cmds += 1
                cmd = args.get("CommandLine", "")
                if role != "teacher_delta":
                    forbidden_cmds.append(cmd[:160])
                elif "sft_v2_teacher_cli.py" not in cmd or "--allow-missing-obs-ack" in cmd:
                    forbidden_cmds.append(cmd[:160])
                # Also ensure no cat/head/grep/python inspection of internal store or catalog
                elif re.search(r"\b(cat|head|tail|less|grep|rg|ls|find)\b", cmd):
                    forbidden_cmds.append(cmd[:160])
            elif name in ("send_message", "finish"):
                continue
            else:
                other_tools.append(str(name))

    return {
        "conversation_id": conv_id,
        "anon_case_id": anon_case_id,
        "role": role,
        "exists": True,
        "n_read_file_calls": n_reads,
        "n_run_command_calls": n_cmds,
        "real_oob_reads": len(oob_reads),
        "oob_read_paths": oob_reads,
        "forbidden_cmds": forbidden_cmds,
        "other_tools": other_tools,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-no", type=int, required=True)
    parser.add_argument("--manifest", default=str(MANIFEST_130))
    parser.add_argument("--internal-store", default=str(STORE_PATH))
    parser.add_argument("--sessions-dir", required=True)
    parser.add_argument("--alpha-exec-json", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--blind-batch-size", type=int, default=10)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blind_dir = out_dir / "blind_audit_batches"
    blind_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    store = json.loads(Path(args.internal_store).read_text(encoding="utf-8"))
    store_by_id = {c["anon_case_id"]: c for c in store["cases"]}
    batch_cases = [c for c in man["cases"] if int(c["batch_no"]) == args.batch_no]
    batch_ids = {c["anon_case_id"] for c in batch_cases}

    # Load delta sessions (keep latest completed session per anon_case_id if any retry exists)
    sess_dir = Path(args.sessions_dir)
    delta_by_id: dict[str, dict[str, Any]] = {}
    all_sessions_found: list[dict[str, Any]] = []
    if sess_dir.is_dir():
        for sp in sorted(sess_dir.glob("*.json")):
            sd = json.loads(sp.read_text(encoding="utf-8"))
            cid = str(sd.get("anon_case_id") or "")
            if cid not in batch_ids:
                continue
            sd["_session_file"] = str(sp)
            all_sessions_found.append(sd)
            prev = delta_by_id.get(cid)
            if prev is None or len(sd.get("teacher_turns") or []) >= len(prev.get("teacher_turns") or []):
                delta_by_id[cid] = sd

    # Load alpha exec results
    alpha_by_id: dict[str, dict[str, Any]] = {}
    if args.alpha_exec_json and Path(args.alpha_exec_json).is_file():
        ad = json.loads(Path(args.alpha_exec_json).read_text(encoding="utf-8"))
        for r in ad.get("runs") or ad.get("cases") or []:
            cid = str(r.get("anon_case_id") or "")
            if cid in batch_ids:
                alpha_by_id[cid] = r

    # Load subagent registry for this batch
    reg_entries = []
    if REGISTRY_PATH.is_file():
        for ln in REGISTRY_PATH.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("batch_no") == args.batch_no and row.get("anon_case_id") in batch_ids:
                reg_entries.append(row)

    # Audit every subagent transcript
    iso_audits = [
        audit_teacher_transcript(r["conversation_id"], r["anon_case_id"], r["role"])
        for r in reg_entries
    ]
    total_oob = sum(max(0, a["real_oob_reads"]) for a in iso_audits)
    total_forbid = sum(len(a.get("forbidden_cmds") or []) + len(a.get("other_tools") or []) for a in iso_audits)

    # Evaluate posterior metrics and build sanitized blind audit records
    case_summaries: list[dict[str, Any]] = []
    blind_records: list[dict[str, Any]] = []

    delta_n = 0
    delta_succ = 0
    delta_double_subpage = 0
    delta_any_subpage = 0
    delta_obs_ack_verified_turns = 0
    delta_total_turns = 0
    alpha_n = 0
    alpha_valid = 0
    alpha_posterior_ok = 0
    genuine_wrong_item_exits_total = 0

    for mc in batch_cases:
        cid = mc["anon_case_id"]
        tid = str(mc["task_id"])
        cfg = mc["config_type"]
        sc = mc["sub_config"]
        icase = store_by_id[cid]

        # Extract persona from system message
        sys_msg = icase["prefix_messages_verified"][0]["content"]
        marker = "用户的个人文档是："
        persona_str = sys_msg.split(marker, 1)[1].strip() if marker in sys_msg else sys_msg

        # Prefix history (user/assistant pairs before branch)
        prefix_msgs = icase["prefix_messages_verified"][1:]
        prefix_history = []
        for i in range(0, len(prefix_msgs) - 1, 2):
            prefix_history.append({
                "student_turn_0based": i // 2,
                "observation": prefix_msgs[i]["content"],
                "student_response": prefix_msgs[i + 1]["content"],
            })

        if cfg == "teacher_delta":
            delta_n += 1
            sd = delta_by_id.get(cid)
            if not sd:
                case_summaries.append({"anon_case_id": cid, "sub_config": sc, "config_type": cfg, "error": "MISSING_SESSION"})
                continue
            tturns = sd.get("teacher_turns") or []
            delta_total_turns += len(tturns)
            rm = sd.get("terminal_metrics") or sd.get("terminal_reward_metrics") or {}
            r_succ = float(rm.get("r_succ", 0.0))
            if r_succ >= 1.0:
                delta_succ += 1

            ack_ok_all = True
            has_feat = False
            has_desc = False
            exits_this = 0
            san_turns = []
            for idx_t, tt in enumerate(tturns):
                cur_obs = str(tt.get("policy_observation_sent") or "")
                if tt.get("obs_bundle_integrity_verified") is True and tt.get("obs_integrity_verified") is True:
                    delta_obs_ack_verified_turns += 1
                else:
                    ack_ok_all = False
                act = str(tt.get("executed_action") or "").strip()
                alow = act.lower()
                ptype = detect_page_type(cur_obs)
                if alow == "click[features]":
                    has_feat = True
                elif alow == "click[description]":
                    has_desc = True
                if ptype == "product_detail" and alow in ("click[< prev]", "click[back to search]"):
                    snap = tt.get("tracker_state_snapshot") or {}
                    cur_asin = str(snap.get("current_item_asin") or "")
                    # Use pre-step/current item check: exited a detail page whose ASIN != tid
                    if cur_asin != tid:
                        exits_this += 1
                san_turns.append({
                    "assistant_turn_0based": len(prefix_history) + idx_t,
                    "teacher_step_1based": idx_t + 1,
                    "policy_observation_sent_v22": cur_obs,
                    "raw_model_response": tt.get("raw_model_response") or tt.get("raw_response") or "",
                    "executed_action": act,
                    "action_valid": tt.get("action_valid"),
                })

            if has_feat or has_desc:
                delta_any_subpage += 1
            if has_feat and has_desc:
                delta_double_subpage += 1
            genuine_wrong_item_exits_total += exits_this

            case_summaries.append({
                "anon_case_id": cid,
                "task_id": tid,
                "sub_config": sc,
                "sub_bucket": mc["sub_bucket"],
                "config_type": cfg,
                "session_id": sd.get("session_id"),
                "status": sd.get("status"),
                "done": bool(sd.get("env_done") or sd.get("done")),
                "n_teacher_turns": len(tturns),
                "r_succ": r_succ,
                "r_option": float(rm.get("r_option", 0.0)),
                "r_price": float(rm.get("r_price", 0.0)),
                "obs_ack_all_verified": ack_ok_all,
                "has_features": has_feat,
                "has_description": has_desc,
                "double_subpage": bool(has_feat and has_desc),
                "n_wrong_item_exits": exits_this,
                "first_teacher_action": tturns[0].get("executed_action") if tturns else None,
            })
            blind_records.append({
                "case_id": cid,
                "mode": "multi_turn",
                "user_persona": persona_str,
                "student_prefix_history": prefix_history,
                "teacher_supervised_turns": san_turns,
            })
        else:
            alpha_n += 1
            ar = alpha_by_id.get(cid)
            if not ar:
                case_summaries.append({"anon_case_id": cid, "sub_config": sc, "config_type": cfg, "error": "MISSING_ALPHA_EXEC"})
                continue
            tturns = ar.get("teacher_turns") or []
            tt = tturns[0] if tturns else {}
            valid_exec = bool(ar.get("replay_verified_exact")) and bool(tt.get("action_valid"))
            if valid_exec:
                alpha_valid += 1
            act = str(tt.get("executed_action") or "").strip()
            alow = act.lower()
            cur_obs = icase["branch_observation_sent"]
            ptype = detect_page_type(cur_obs)
            # Posterior direction check (strictly offline!)
            post_ok = False
            post_note = ""
            if sc == "B_Exit_alpha":
                if alow in ("click[< prev]", "click[back to search]"):
                    post_ok = True
                    post_note = f"Exited wrong item via {act}"
                    if ptype == "product_detail":
                        genuine_wrong_item_exits_total += 1
                else:
                    post_note = f"Did not exit wrong item (action={act})"
            elif sc == "A_Prevention_alpha":
                if act == f"click[{tid}]":
                    post_ok = True
                    post_note = f"Directly selected target {tid}"
                else:
                    post_note = f"Selected non-target {act} (target={tid})"
            elif sc == "C_Control_alpha":
                # Must stay on target page (not exit) and execute a valid non-redundant option or buy now
                stu_act = str(mc.get("student_original_action_at_branch") or "").strip().lower()
                if alow not in ("click[< prev]", "click[back to search]") and alow != stu_act:
                    post_ok = True
                    post_note = f"Valid on-target C action {act} (vs student {stu_act})"
                elif alow == "click[buy now]":
                    post_ok = True
                    post_note = "Direct buy now closure"
                else:
                    post_note = f"Action {act} vs student {stu_act}"

            if valid_exec and post_ok:
                alpha_posterior_ok += 1

            case_summaries.append({
                "anon_case_id": cid,
                "task_id": tid,
                "sub_config": sc,
                "sub_bucket": mc["sub_bucket"],
                "config_type": cfg,
                "replay_verified_exact": bool(ar.get("replay_verified_exact")),
                "action_valid": bool(tt.get("action_valid")),
                "executed_action": act,
                "posterior_direction_ok": post_ok,
                "posterior_note": post_note,
            })
            blind_records.append({
                "case_id": cid,
                "mode": "single_step",
                "user_persona": persona_str,
                "student_prefix_history": prefix_history,
                "teacher_supervised_turns": [
                    {
                        "assistant_turn_0based": len(prefix_history),
                        "teacher_step_1based": 1,
                        "policy_observation_sent_v22": cur_obs,
                        "raw_model_response": tt.get("raw_model_response") or tt.get("raw_response") or "",
                        "executed_action": act,
                        "action_valid": tt.get("action_valid"),
                    }
                ],
            })

    # Write sanitized blind audit batches (NO task_id, NO target_asin, NO rewards, NO sub_config!)
    bsz = args.blind_batch_size
    blind_paths: list[str] = []
    for i in range(0, len(blind_records), bsz):
        chunk = blind_records[i : i + bsz]
        bid = f"batch{args.batch_no}_blind_{(i // bsz) + 1:02d}"
        bp = blind_dir / f"{bid}.json"
        bp.write_text(
            json.dumps(
                {
                    "schema_version": "stage-a3_2-teacher-blind-audit-batch-v1",
                    "batch_id": bid,
                    "n_cases": len(chunk),
                    "isolation_note": "Strictly visible-evidence-only observations, student prefix history, and Teacher responses. Zero task_id, zero target_asin, zero rewards, zero branch-type labels.",
                    "cases": chunk,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        blind_paths.append(str(bp.resolve().relative_to(REPO_ROOT)))

    # Breakdown by sub_config
    by_sc: dict[str, dict[str, Any]] = {}
    for sc in sorted({c["sub_config"] for c in case_summaries}):
        rows = [c for c in case_summaries if c["sub_config"] == sc]
        if rows[0]["config_type"] == "teacher_delta":
            n_ok = sum(1 for r in rows if r.get("r_succ", 0.0) >= 1.0)
            by_sc[sc] = {
                "n": len(rows),
                "r_succ_count": n_ok,
                "r_succ_pct": round(100.0 * n_ok / len(rows), 2),
                "double_subpage": sum(1 for r in rows if r.get("double_subpage")),
                "wrong_item_exits": sum(int(r.get("n_wrong_item_exits", 0)) for r in rows),
            }
        else:
            n_ok = sum(1 for r in rows if r.get("posterior_direction_ok") and r.get("action_valid"))
            by_sc[sc] = {
                "n": len(rows),
                "valid_and_posterior_ok": n_ok,
                "pct": round(100.0 * n_ok / len(rows), 2),
            }

    report = {
        "schema_version": "stage-a3_2-batch-telemetry-and-isolation-v1",
        "batch_no": args.batch_no,
        "total_cases": len(batch_cases),
        "delta_count": delta_n,
        "delta_r_succ_count": delta_succ,
        "delta_r_succ_pct": round(100.0 * delta_succ / delta_n, 2) if delta_n else 0.0,
        "delta_any_subpage_count": delta_any_subpage,
        "delta_double_subpage_count": delta_double_subpage,
        "delta_double_subpage_pct": round(100.0 * delta_double_subpage / delta_n, 2) if delta_n else 0.0,
        "delta_total_turns": delta_total_turns,
        "delta_obs_ack_verified_turns": delta_obs_ack_verified_turns,
        "alpha_count": alpha_n,
        "alpha_valid_exec_count": alpha_valid,
        "alpha_posterior_ok_count": alpha_posterior_ok,
        "alpha_posterior_ok_pct": round(100.0 * alpha_posterior_ok / alpha_n, 2) if alpha_n else 0.0,
        "genuine_wrong_item_exits_raw": genuine_wrong_item_exits_total,
        "by_sub_config": by_sc,
        "isolation_audit": {
            "subagents_audited": len(iso_audits),
            "total_real_oob_reads": total_oob,
            "total_forbidden_cmds_or_tools": total_forbid,
            "passed": (len(iso_audits) >= len(batch_cases) and total_oob == 0 and total_forbid == 0),
            "per_subagent": iso_audits,
        },
        "blind_audit_batches": blind_paths,
        "cases": case_summaries,
    }
    (out_dir / f"batch{args.batch_no}_telemetry_and_isolation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("cases", "isolation_audit")}
            | {"isolation_passed": report["isolation_audit"]["passed"], "total_real_oob_reads": total_oob, "total_forbidden": total_forbid},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
