#!/usr/bin/env python3
"""Pre-screen Dev-SP-256 primary (256) + backup (64) candidates, swap out upstream-defective
sources with matched-stratum clean backups, and export 8 title-free/shop-free/asin-free
generation batches (32 tasks each) under the scratch working directory.

Records every pre-screening replacement transparently in `experiments/phase2/dev_sp_256/source_prescreening_log.json`.
"""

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

from data.task_governance import (
    extract_core_tokens,
    extract_goal_options,
    is_single_valid_option,
    load_catalog,
)
from data.task_synthesis import build_generation_input


# Upstream-defective primary candidates identified during pre-screening (strictly no silent Task Repair!).
PRESCREEN_REJECTED_PRIMARY: dict[str, str] = {
    "596746924329": "upstream_underspecified_option:goal='套餐二' unmentioned among ['套餐一','套餐二','套餐三']",
    "684945030281": "upstream_mojibake_and_underspecified:contains '??' and unmentioned model 'QXA600'",
    "731944404277": "upstream_mojibake_instruction:contains corrupted '??' markers in original instruction",
    "811877731806": "upstream_underspecified_option:goal='1（74016）' unmentioned among 20+ numeric image codes",
    "754064090751": "upstream_ambiguous_option:orig='不超过50g' cannot disambiguate '49.9g' vs '50g'",
    "544536518628": "upstream_underspecified_option:goal='50R380P（拍下5个）' unmentioned among distinct MOSFET models",
    "860676935163": "upstream_ambiguous_option:orig='尺码要小号的' ambiguous between 'S' and 'XS'",
    "939874434883": "upstream_corrupted_option_value:goal='海淘不取消不退换' is a policy-notice string, not a product variant",
    "806671360225": "upstream_underspecified_option:goal='紫色大花葱1球装' color unmentioned among 蓝铜/紫色/白色/红巨星",
    "761058577236": "upstream_gt_contradiction:orig asks for '烟卡其色' while GT is 'T28黑色' despite 'T28烟卡其' sibling existing",
    "790703519610": "upstream_ambiguous_option:orig='要A款' ambiguous between 'A款短脚' and 'A款长脚'",
}


def _check_backup_clean(item: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    ins = item["instructions"][0]
    orig = str(ins.get("instruction") or "")
    if "??" in orig or "\ufffd" in orig:
        issues.append("mojibake")
    opts = extract_goal_options(ins)
    cust = item.get("customization_options") or {}
    for o in opts:
        if is_single_valid_option(o, cust):
            continue
        onorm = o.lower().strip()
        toks = extract_core_tokens(onorm) or [onorm]
        if not ((onorm in orig.lower()) or any(t in orig.lower() for t in toks if len(t) >= 2 or any(c.isdigit() for c in t))):
            # Flag generic/opaque codes in backup so we prefer cleanest backups first
            issues.append(f"unmatched_opt_lexical:{o}")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz",
    )
    parser.add_argument(
        "--candidates-json",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/governance/dev_sp_256_candidate_sources.json",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--log-out",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/dev_sp_256/source_prescreening_log.json",
    )
    args = parser.parse_args()

    items = load_catalog(args.catalog)
    by_asin = {str(it["asin"]): it for it in items}
    cands = json.loads(args.candidates_json.read_text(encoding="utf-8"))["tasks"]

    primary = [c for c in cands if c["role_status"] == "candidate_primary_not_generated"]
    backup = [c for c in cands if c["role_status"] == "candidate_backup_not_generated"]

    # Sort backups so completely lexically-clean backups come first
    backup_annotated = []
    for b in backup:
        b_issues = _check_backup_clean(by_asin[b["task_id"]])
        backup_annotated.append((len(b_issues), b, b_issues))
    backup_annotated.sort(key=lambda x: (x[0], x[1]["task_id"]))
    used_backups: set[str] = set()

    def pick_backup(domain_zh: str, is_multi: bool) -> dict[str, Any]:
        # Priority 1: exact (domain_zh, is_multi) + 0 issues
        for _, b, issues in backup_annotated:
            if b["task_id"] in used_backups:
                continue
            if b["domain_zh"] == domain_zh and (b["n_goal_opts"] >= 2) == is_multi and not issues:
                used_backups.add(b["task_id"])
                return b
        # Priority 2: exact (domain_zh, is_multi) even with minor lexical paraphrase
        for _, b, _ in backup_annotated:
            if b["task_id"] in used_backups:
                continue
            if b["domain_zh"] == domain_zh and (b["n_goal_opts"] >= 2) == is_multi:
                used_backups.add(b["task_id"])
                return b
        # Priority 3: exact domain_zh
        for _, b, issues in backup_annotated:
            if b["task_id"] in used_backups:
                continue
            if b["domain_zh"] == domain_zh and not issues:
                used_backups.add(b["task_id"])
                return b
        raise RuntimeError(f"No backup available for ({domain_zh}, multi={is_multi})")

    selected: list[dict[str, Any]] = []
    replacements: list[dict[str, Any]] = []
    for p in primary:
        tid = p["task_id"]
        if tid in PRESCREEN_REJECTED_PRIMARY:
            rep = pick_backup(p["domain_zh"], p["n_goal_opts"] >= 2)
            replacements.append({
                "rejected_task_id": tid,
                "rejected_domain_zh": p["domain_zh"],
                "rejected_n_goal_opts": p["n_goal_opts"],
                "reason": PRESCREEN_REJECTED_PRIMARY[tid],
                "replacement_task_id": rep["task_id"],
                "replacement_domain_zh": rep["domain_zh"],
                "replacement_n_goal_opts": rep["n_goal_opts"],
            })
            selected.append({**rep, "selection_origin": "backup_prescreen_replacement"})
        else:
            selected.append({**p, "selection_origin": "primary_candidate"})

    assert len(selected) == 256
    assert len({s["task_id"] for s in selected}) == 256

    # Order deterministically by domain then task_id so each batch of 32 is stratified across domains!
    # Interleave domains cleanly so batch_01..batch_08 all have balanced domains & multi-opt ratios.
    selected_sorted = sorted(selected, key=lambda x: (x["domain_zh"], -(x["n_goal_opts"]), x["task_id"]))
    # Round-robin into 8 batches of 32
    batches: list[list[dict[str, Any]]] = [[] for _ in range(8)]
    for idx, rec in enumerate(selected_sorted):
        batches[idx % 8].append(rec)

    gen_in_dir = args.work_dir / "gen_inputs"
    gen_in_dir.mkdir(parents=True, exist_ok=True)
    seq_map: dict[str, str] = {}
    seq_counter = 0
    for b_idx, batch in enumerate(batches, 1):
        batch_payload = []
        for rec in batch:
            seq_counter += 1
            seq_id = f"D{seq_counter:03d}"
            tid = rec["task_id"]
            seq_map[seq_id] = tid
            gen_in = build_generation_input(by_asin[tid], seq_id=seq_id)
            batch_payload.append(gen_in)
        out_path = gen_in_dir / f"batch_{b_idx:02d}.json"
        out_path.write_text(json.dumps(batch_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Save internal seq_id -> task_id map (kept outside generator input!)
    (args.work_dir / "seq_to_task_id.json").write_text(
        json.dumps(seq_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Also save remaining standby backups
    standby = [b for _, b, _ in backup_annotated if b["task_id"] not in used_backups]
    (args.work_dir / "standby_backups.json").write_text(
        json.dumps(standby, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    log_payload = {
        "total_primary": len(primary),
        "total_backup": len(backup),
        "prescreen_rejected_count": len(replacements),
        "standby_backups_remaining": len(standby),
        "selected_count": len(selected),
        "selected_domain_dist": dict(sorted(Counter(s["domain_zh"] for s in selected).items())),
        "selected_multi_opt_count": sum(1 for s in selected if s["n_goal_opts"] >= 2),
        "replacements": replacements,
    }
    args.log_out.parent.mkdir(parents=True, exist_ok=True)
    args.log_out.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log_payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
