#!/usr/bin/env python3
"""Select 256 clean Dev-SP-256 source tasks (replacing pre-screened defective primaries) and build 8 blind/sanitized generation batches."""

from __future__ import annotations

from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import random
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import extract_goal_options, normalize_option_val


REJECTED_PRIMARY_REASONS: dict[str, str] = {
    "596746924329": "source_underspec_package_option: 套餐二 vs 套餐一/三 not specified in original instruction",
    "684945030281": "source_garbled_punctuation_and_model_underspec: ?? garbled text + QXA600 not in original instruction",
    "790703519610": "source_underspec_option_ambiguous: A款短脚 vs A款长脚, original only says A款",
    "811877731806": "source_underspec_24_code_options: 1(74016) among 24 same-price pattern codes not in original",
    "754064090751": "source_ambiguous_option: 49.9g vs 50g at identical price 95 when original says <=50g",
    "544536518628": "source_underspec_13_model_options: 50R380P among 13 models not in original instruction",
    "939874434883": "source_invalid_policy_notice_option: goal_option='海淘不取消不退换' is not a product variant",
    "806671360225": "source_underspec_color_among_14_options: 紫色 not mentioned among 14 color variants",
    "761058577236": "source_contradiction_orig_vs_gt: original specifies 烟卡其色 while GT is T28黑色 (T28烟卡其 exists)",
    "731944404277": "source_garbled_punctuation: ?? garbled characters in original instruction",
    "938194201395": "source_category_mismatch: 短袖T恤 misclassified under 运动内衣套装",
    "849109991288": "source_category_mismatch: 男士丝袜 misclassified under 护膝/护腰/护肩/护颈",
    "779884137025": "source_category_mismatch: 短袖T恤 misclassified under 运动首饰›指环",
    "795543551922": "source_category_mismatch: 布艺沙发 misclassified under 生活电器›沙发清洗机",
}

REJECTED_BACKUP_REASONS: dict[str, str] = {
    "927571011496": "source_category_mismatch: 连衣裙 misclassified under 溜冰鞋/旱冰鞋",
    "915681085775": "source_underspec_size_among_6_options: XL not mentioned in original instruction",
    "862204127062": "source_nbsp_option_and_price_anomaly: single-val 1瓶=480 vs budget 50 + nbsp",
}

# Verified clean replacement from untouched Rem-TRAIN-single (singleton cluster, 0 exposure, multi-opt 生产材料农用品)
EXTRA_CLEAN_REPLACEMENTS = ["824772963051"]


def _summarize_option_groups(item: dict[str, Any]) -> list[dict[str, Any]]:
    cust = item.get("customization_options") or {}
    ins = item["instructions"][0]
    goal_opts = extract_goal_options(ins)
    goal_norms = [normalize_option_val(o) for o in goal_opts]
    groups = []
    for gname, vals in cust.items():
        if not isinstance(vals, list):
            continue
        real_vals = [
            str(v.get("value", "")).strip()
            for v in vals
            if isinstance(v, dict)
            and v.get("value") is not None
            and "勿拍" not in str(v.get("value", ""))
            and "测试" not in str(v.get("value", ""))
        ]
        matched_goal = None
        rv_norms = [normalize_option_val(rv) for rv in real_vals]
        for g_raw, gn in zip(goal_opts, goal_norms):
            if any(rvn == gn for rvn in rv_norms):
                matched_goal = g_raw
                break
        if matched_goal is None:
            for g_raw, gn in zip(goal_opts, goal_norms):
                if any(gn in rvn or rvn in gn for rvn in rv_norms):
                    matched_goal = g_raw
                    break
        groups.append({
            "group_name": str(gname),
            "n_valid_options": len(real_vals),
            "is_single_valid_option": len(real_vals) == 1,
            "goal_option": matched_goal,
            "sample_competing_options": [rv for rv in real_vals if matched_goal is None or normalize_option_val(rv) != normalize_option_val(matched_goal)][:5],
        })
    return groups


def main() -> int:
    catalog_path = WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz"
    gov_dir = PROJECT_ROOT / "experiments/phase2/governance"
    out_dir = PROJECT_ROOT / "experiments/phase2/dev_sp_256"
    batch_dir = out_dir / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)

    with gzip.open(catalog_path, "rt", encoding="utf-8") as fh:
        by_asin = {str(it["asin"]): it for it in json.load(fh)}

    cand_manifest = json.loads((gov_dir / "dev_sp_256_candidate_sources.json").read_text(encoding="utf-8"))
    primary_rows = [t for t in cand_manifest["tasks"] if "primary" in t["role_status"]]
    backup_rows = [t for t in cand_manifest["tasks"] if "backup" in t["role_status"]]

    # Load registry to verify extra replacement
    reg_by_id: dict[str, dict[str, Any]] = {}
    with gzip.open(gov_dir / "task_governance_registry.csv.gz", "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            reg_by_id[row["task_id"]] = row

    kept_primary = [t for t in primary_rows if str(t["task_id"]) not in REJECTED_PRIMARY_REASONS]
    rejected_primary = [t for t in primary_rows if str(t["task_id"]) in REJECTED_PRIMARY_REASONS]

    avail_backups = [t for t in backup_rows if str(t["task_id"]) not in REJECTED_BACKUP_REASONS]
    used_backup_ids: set[str] = set()
    replacements: list[dict[str, Any]] = []
    replacement_log: list[dict[str, Any]] = []

    for rej in rejected_primary:
        dom = rej["domain_zh"]
        is_multi = rej["n_goal_opts"] >= 2
        chosen = None
        for b in avail_backups:
            if b["task_id"] in used_backup_ids:
                continue
            if b["domain_zh"] == dom and (b["n_goal_opts"] >= 2) == is_multi:
                chosen = b
                used_backup_ids.add(b["task_id"])
                break
        source_origin = "promoted_from_reserved_backup_64"
        if chosen is None:
            # Pull from verified EXTRA_CLEAN_REPLACEMENTS
            for extra_id in EXTRA_CLEAN_REPLACEMENTS:
                if extra_id in used_backup_ids:
                    continue
                rr = reg_by_id[extra_id]
                if rr["domain_zh"] == dom and (rr["is_multi_opt"] == "True") == is_multi:
                    chosen = {
                        "task_id": extra_id,
                        "source_index": int(rr["source_index"]),
                        "official_split": rr["official_split"],
                        "domain_zh": rr["domain_zh"],
                        "category": rr["category"],
                        "title": by_asin[extra_id]["title"],
                        "title_cluster_id": rr["title_cluster_id"],
                        "n_goal_opts": int(rr["n_goal_opts"]),
                        "n_opt_groups": int(rr["n_opt_groups"]),
                        "n_goal_attrs": int(rr["n_goal_attrs"]),
                        "opt_exceeds_budget": rr["opt_exceeds_budget"] == "True",
                        "has_single_val_group": rr["has_single_val_group"] == "True",
                        "sft_pool": rr["sft_pool"],
                        "role_status": "promoted_from_clean_untouched_pool",
                        "quality_flags": [],
                    }
                    used_backup_ids.add(extra_id)
                    source_origin = "promoted_from_clean_untouched_rem_train_single"
                    break
        assert chosen is not None, f"Could not find replacement for {rej['task_id']} ({dom}, multi={is_multi})"
        replacements.append(chosen)
        replacement_log.append({
            "rejected_primary_id": rej["task_id"],
            "domain_zh": dom,
            "is_multi_opt": is_multi,
            "rejection_reason": REJECTED_PRIMARY_REASONS[rej["task_id"]],
            "replacement_id": chosen["task_id"],
            "replacement_origin": source_origin,
        })

    selected_256 = kept_primary + replacements
    assert len(selected_256) == 256
    assert len({t["task_id"] for t in selected_256}) == 256

    # Deterministically sort by (domain_zh, n_goal_opts, task_id) then interleave across 8 batches of 32
    selected_256.sort(key=lambda r: (r["domain_zh"], r["n_goal_opts"], r["task_id"]))
    # Interleave so every batch of 32 covers all 9 domains & ~25% multi-opt evenly!
    batches: list[list[dict[str, Any]]] = [[] for _ in range(8)]
    for idx, row in enumerate(selected_256):
        batches[idx % 8].append(row)

    ordered_plan: list[dict[str, Any]] = []
    seq = 1
    for b_idx, b_rows in enumerate(batches, 1):
        gen_items = []
        for row in b_rows:
            dev_seq = f"D{seq:03d}"
            seq += 1
            tid = str(row["task_id"])
            src = by_asin[tid]
            ins = src["instructions"][0]
            ordered_plan.append({
                "dev_seq": dev_seq,
                "batch_id": f"batch_{b_idx:02d}",
                **row,
            })
            # STRICTLY SANITIZED generation input: NO title, NO shop_name, NO raw asin leakage hint!
            gen_items.append({
                "dev_seq": dev_seq,
                "task_id": tid,
                "domain_zh": src["domain_zh"],
                "category": src["category"],
                "pricing": src.get("pricing"),
                "original_instruction": ins.get("instruction"),
                "goal_attributes": ins.get("attributes") or [],
                "goal_options": extract_goal_options(ins),
                "option_groups_summary": _summarize_option_groups(src),
            })
        (batch_dir / f"batch_{b_idx:02d}_gen_input.json").write_text(
            json.dumps(gen_items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    plan_summary = {
        "schema_version": "phase2-dev-sp-256-source-plan-v1",
        "total_selected": len(ordered_plan),
        "kept_from_stage0a_primary": len(kept_primary),
        "replaced_count": len(replacements),
        "domain_dist": dict(sorted(Counter(r["domain_zh"] for r in ordered_plan).items())),
        "n_goal_opts_dist": dict(sorted(Counter(r["n_goal_opts"] for r in ordered_plan).items())),
        "multi_opt_rate": round(sum(1 for r in ordered_plan if r["n_goal_opts"] >= 2) / 256.0, 4),
        "opt_exceeds_budget_count": sum(1 for r in ordered_plan if r["opt_exceeds_budget"]),
        "single_val_group_count": sum(1 for r in ordered_plan if r["has_single_val_group"]),
        "rejected_primary_reasons": REJECTED_PRIMARY_REASONS,
        "rejected_backup_reasons": REJECTED_BACKUP_REASONS,
        "replacement_log": replacement_log,
        "tasks": ordered_plan,
    }
    (out_dir / "dev_sp_256_source_plan.json").write_text(
        json.dumps(plan_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in plan_summary.items() if k != "tasks"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
