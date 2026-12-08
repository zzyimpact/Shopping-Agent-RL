#!/usr/bin/env python3
"""Deterministically grade Blind Solvability Review predictions against GT and combine with Fidelity Review."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import extract_goal_options, is_single_valid_option, load_catalog, normalize_option_val


def _option_match(pred: str, gt: str) -> bool:
    p = normalize_option_val(pred)
    g = normalize_option_val(gt)
    if not p or not g:
        return False
    return p == g or p in g or g in p


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-jsonl", required=True, type=Path)
    parser.add_argument("--fidelity-dir", required=True, type=Path)
    parser.add_argument("--blind-dir", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz",
    )
    args = parser.parse_args()

    items = load_catalog(args.catalog)
    by_asin = {str(it["asin"]): it for it in items}
    tasks = [json.loads(l) for l in args.tasks_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    fid_map: dict[str, dict[str, Any]] = {}
    for p in sorted(args.fidelity_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = data["reviews"] if isinstance(data, dict) and "reviews" in data else data
        for r in rows:
            fid_map[str(r["dev_seq"])] = r

    blind_map: dict[str, dict[str, Any]] = {}
    for p in sorted(args.blind_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = data["reviews"] if isinstance(data, dict) and "reviews" in data else data
        for r in rows:
            blind_map[str(r["dev_seq"])] = r

    combined: list[dict[str, Any]] = []
    rework_queue: list[dict[str, Any]] = []
    fid_verdicts: Counter[str] = Counter()
    blind_verdicts: Counter[str] = Counter()

    for t in tasks:
        seq = str(t["dev_seq"])
        tid = str(t["task_id"])
        src = by_asin[tid]
        ins = src["instructions"][0]
        cust = src.get("customization_options") or {}
        goal_opts = extract_goal_options(ins)

        fid = fid_map.get(seq) or {"verdict": "missing"}
        bld = blind_map.get(seq) or {"blind_solvable": False, "verdict": "missing"}

        # Deterministically grade blind predicted_options against true goal_options
        pred_opts_raw = bld.get("predicted_options") or {}
        pred_vals: list[str] = []
        if isinstance(pred_opts_raw, dict):
            pred_vals = [str(v) for v in pred_opts_raw.values() if v]
        elif isinstance(pred_opts_raw, list):
            pred_vals = [str(v) for v in pred_opts_raw if v]

        opt_grades = []
        all_multival_matched = True
        for g in goal_opts:
            is_sv = is_single_valid_option(g, cust)
            matched = any(_option_match(pv, g) for pv in pred_vals)
            if is_sv:
                status = "page_unique_matched" if matched else "page_unique_auto_resolved"
            elif matched:
                status = "blind_exact_or_norm_match"
            else:
                status = "blind_missed"
                all_multival_matched = False
            opt_grades.append({"goal_option": g, "is_single_valid": is_sv, "status": status})

        blind_self_ok = bool(bld.get("blind_solvable", False))
        blind_pass = blind_self_ok and all_multival_matched
        blind_status = "pass" if blind_pass else ("missed_option" if not all_multival_matched else "flagged_ambiguous")

        fid_status = str(fid.get("verdict") or "missing").lower()
        fid_verdicts[fid_status] += 1
        blind_verdicts[blind_status] += 1

        needs_action = (fid_status == "fail") or (not blind_pass) or bool(fid.get("source_defect_detected"))
        rec = {
            "dev_seq": seq,
            "task_id": tid,
            "domain_zh": t["domain_zh"],
            "fidelity_verdict": fid_status,
            "fidelity_detail": fid,
            "blind_status": blind_status,
            "blind_all_multival_matched": all_multival_matched,
            "blind_option_grades": opt_grades,
            "blind_detail": bld,
            "dual_approved": (fid_status in ("pass", "minor_issue")) and blind_pass and not bool(fid.get("source_defect_detected")),
            "needs_action": needs_action,
        }
        combined.append(rec)
        if needs_action:
            rework_queue.append(rec)

    summary = {
        "total_tasks": len(combined),
        "fidelity_reviewed": len(fid_map),
        "blind_reviewed": len(blind_map),
        "fidelity_verdict_dist": dict(fid_verdicts),
        "blind_status_dist": dict(blind_verdicts),
        "dual_approved_count": sum(1 for c in combined if c["dual_approved"]),
        "needs_action_count": len(rework_queue),
        "rework_seqs": [r["dev_seq"] for r in rework_queue],
        "rework_queue": rework_queue,
        "all_results": combined,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rework_queue", "all_results")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
