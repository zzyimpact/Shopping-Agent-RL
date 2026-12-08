#!/usr/bin/env python3
"""Prepare Round 2 source replacements (10 confirmed source defects) and 4 targeted rework packets (88 tasks)."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts/phase2"))

from data.task_governance import extract_core_tokens, extract_goal_options, normalize_option_val
from prepare_dev256_batches import REJECTED_BACKUP_REASONS, REJECTED_PRIMARY_REASONS, _summarize_option_groups

R1_SOURCE_DEFECT_REPLACEMENTS: dict[str, tuple[str, str]] = {
    "D012": ("909510491515", "r1_blind_confirmed_source_underspec: 2合1(48元) vs USB to TYPEC(44元) undistinguishable in orig inst"),
    "D016": ("936546841203", "r1_fidelity_confirmed_source_budget_typo: orig budget '3元' vs pricing [24,44]"),
    "D071": ("847153832267", "r1_fidelity_confirmed_source_underspec: 5 leather/velvet variants (29-30元), orig never mentions 黑皮 or budget"),
    "D109": ("894054508244", "r1_fidelity_confirmed_category_mismatch: poultry net misclassified under 户外电源 with 10kWh option"),
    "D150": ("937985534420", "r1_blind_confirmed_source_underspec: 单上片(18元) vs 砂轮片(24元) undistinguishable under 20元左右"),
    "D188": ("875749751072", "r1_blind_confirmed_source_underspec: 24/138(63元) vs 24/150/175(63元) same price, orig omits tire width"),
    "D194": ("832083834182", "r1_blind_confirmed_source_underspec: 迅龙2联名款(479元) vs 碳膜版(479元) same price, orig omits edition"),
    "D196": ("860676935163", "r1_blind_confirmed_source_underspec: 紫羽定金(998元) vs 红鸾定金(998元) same price + 小号 vs XS"),
    "D218": ("921057127324", "r1_fidelity_confirmed_source_underspec: 粉气垫 01号/1.5号/02号 all 173元, orig omits shade number"),
    "D229": ("756118397216", "r1_blind_confirmed_source_underspec: V30(105元) vs V27(115元) undistinguishable under 100元左右"),
}


def _source_looks_super_clean(item: dict[str, Any]) -> bool:
    ins = item["instructions"][0]
    fi = str(ins.get("instruction") or "")
    if "??" in fi or "？？" in fi:
        return False
    goal_opts = extract_goal_options(ins)
    cust = item.get("customization_options") or {}
    # Require every multi-option group's goal_option to have literal/token anchor in orig instruction
    for opt in goal_opts:
        on = str(opt).lower().strip()
        toks = extract_core_tokens(on) or [on]
        in_orig = (on in fi.lower()) or any(tk in fi.lower() for tk in toks if len(tk) >= 2 or any(c.isdigit() for c in tk))
        # Check group size
        gsize = 1
        for vals in cust.values():
            if isinstance(vals, list):
                rvals = [str(v.get("value","")).strip() for v in vals if isinstance(v, dict) and "勿拍" not in str(v.get("value","")) and "测试" not in str(v.get("value",""))]
                if any(normalize_option_val(rv) == normalize_option_val(opt) or on in rv.lower() for rv in rvals):
                    gsize = len(rvals)
                    break
        if gsize > 1 and not in_orig:
            return False
    return True


def main() -> int:
    catalog_path = WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz"
    gov_dir = PROJECT_ROOT / "experiments/phase2/governance"
    dev_dir = PROJECT_ROOT / "experiments/phase2/dev_sp_256"
    bdir = dev_dir / "batches"
    r2_dir = dev_dir / "round2"
    r2_dir.mkdir(parents=True, exist_ok=True)

    with gzip.open(catalog_path, "rt", encoding="utf-8") as fh:
        by_asin = {str(it["asin"]): it for it in json.load(fh)}

    plan = json.loads((dev_dir / "dev_sp_256_source_plan.json").read_text(encoding="utf-8"))
    cand_manifest = json.loads((gov_dir / "dev_sp_256_candidate_sources.json").read_text(encoding="utf-8"))
    used_ids = {str(t["task_id"]) for t in plan["tasks"]} | set(REJECTED_PRIMARY_REASONS) | set(REJECTED_BACKUP_REASONS)
    used_clusters = {str(t["title_cluster_id"]) for t in plan["tasks"]}

    # Load full registry for fallback clean replacements
    reg_rows = []
    with gzip.open(gov_dir / "task_governance_registry.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            reg_rows.append(r)
    reg_by_id = {r["task_id"]: r for r in reg_rows}
    blocked_cids = {
        r["title_cluster_id"] for r in reg_rows
        if r["governance_role"] != "train_pool_v2_single_unallocated" or r["in_teacher_single_raw"] == "True"
    } | used_clusters

    unused_backups = [
        t for t in cand_manifest["tasks"]
        if "backup" in t["role_status"] and str(t["task_id"]) not in used_ids
    ]

    plan_by_seq = {t["dev_seq"]: t for t in plan["tasks"]}
    replace_gen_inputs = []
    r2_replacement_log = []

    for dseq, (old_tid, reason) in sorted(R1_SOURCE_DEFECT_REPLACEMENTS.items()):
        old_entry = plan_by_seq[dseq]
        assert str(old_entry["task_id"]) == old_tid
        dom = old_entry["domain_zh"]
        is_multi = old_entry["n_goal_opts"] >= 2

        chosen = None
        origin = "promoted_from_reserved_backup_64_r2"
        for b in unused_backups:
            btid = str(b["task_id"])
            if btid in used_ids:
                continue
            if b["domain_zh"] == dom and (b["n_goal_opts"] >= 2) == is_multi and _source_looks_super_clean(by_asin[btid]):
                chosen = b
                used_ids.add(btid)
                break
        if chosen is None:
            origin = "promoted_from_clean_untouched_rem_train_single_r2"
            for r in reg_rows:
                rtid = r["task_id"]
                if rtid in used_ids:
                    continue
                if (
                    r["governance_role"] == "train_pool_v2_single_unallocated"
                    and r["in_teacher_single_raw"] == "False"
                    and r["v1_structurally_clean"] == "True"
                    and r["domain_zh"] == dom
                    and (r["is_multi_opt"] == "True") == is_multi
                    and int(r["title_cluster_size"]) == 1
                    and r["title_cluster_id"] not in blocked_cids
                    and _source_looks_super_clean(by_asin[rtid])
                ):
                    chosen = {
                        "task_id": rtid,
                        "source_index": int(r["source_index"]),
                        "official_split": r["official_split"],
                        "domain_zh": r["domain_zh"],
                        "category": r["category"],
                        "title": by_asin[rtid]["title"],
                        "title_cluster_id": r["title_cluster_id"],
                        "n_goal_opts": int(r["n_goal_opts"]),
                        "n_opt_groups": int(r["n_opt_groups"]),
                        "n_goal_attrs": int(r["n_goal_attrs"]),
                        "opt_exceeds_budget": r["opt_exceeds_budget"] == "True",
                        "has_single_val_group": r["has_single_val_group"] == "True",
                        "sft_pool": r["sft_pool"],
                        "role_status": "promoted_r2_clean_replacement",
                        "quality_flags": [],
                    }
                    used_ids.add(rtid)
                    blocked_cids.add(r["title_cluster_id"])
                    break
        assert chosen is not None, f"No clean replacement for {dseq} ({dom}, multi={is_multi})"
        new_tid = str(chosen["task_id"])
        src = by_asin[new_tid]
        ins = src["instructions"][0]
        replace_gen_inputs.append({
            "dev_seq": dseq,
            "batch_id": old_entry["batch_id"],
            "task_id": new_tid,
            "domain_zh": src["domain_zh"],
            "category": src["category"],
            "pricing": src.get("pricing"),
            "original_instruction": ins.get("instruction"),
            "goal_attributes": ins.get("attributes") or [],
            "goal_options": extract_goal_options(ins),
            "option_groups_summary": _summarize_option_groups(src),
        })
        r2_replacement_log.append({
            "dev_seq": dseq,
            "batch_id": old_entry["batch_id"],
            "rejected_r1_task_id": old_tid,
            "domain_zh": dom,
            "is_multi_opt": is_multi,
            "rejection_reason": reason,
            "replacement_task_id": new_tid,
            "replacement_title": src["title"],
            "replacement_origin": origin,
        })
        # Update plan entry in place
        plan_by_seq[dseq] = {"dev_seq": dseq, "batch_id": old_entry["batch_id"], **chosen}

    # Save updated source plan v2
    updated_tasks = [plan_by_seq[f"D{i:03d}"] for i in range(1, 257)]
    plan["schema_version"] = "phase2-dev-sp-256-source-plan-v2"
    plan["r2_replaced_count"] = len(r2_replacement_log)
    plan["r2_replacement_log"] = r2_replacement_log
    plan["all_rejected_source_reasons"] = {
        **plan["rejected_primary_reasons"],
        **{old_tid: reason for _, (old_tid, reason) in R1_SOURCE_DEFECT_REPLACEMENTS.items()},
    }
    plan["tasks"] = updated_tasks
    (dev_dir / "dev_sp_256_source_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (r2_dir / "replace10_gen_input.json").write_text(
        json.dumps(replace_gen_inputs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Collect all non-replaced tasks that need Round 2 targeted rework (failed auto, fidelity, or blind; note D093 passed blind high-conf and had zero synthesis errors so check explicitly)
    rework_items = []
    for i in range(1, 9):
        bid = f"batch_{i:02d}"
        gen_by_id = {str(x["task_id"]): x for x in json.loads((bdir / f"{bid}_r1_gen.json").read_text())}
        asm_by_id = {str(x["task_id"]): x for x in [json.loads(l) for l in (bdir / f"{bid}_r1_assembled.jsonl").read_text().splitlines() if l.strip()]}
        comb = json.loads((bdir / f"{bid}_r1_combined_review.json").read_text())
        for item in comb["rework_needed"]:
            dseq = item["dev_seq"]
            tid = str(item["task_id"])
            if dseq in R1_SOURCE_DEFECT_REPLACEMENTS:
                continue
            # D093: check if only source_defect_suspected while blind passed high-conf and synthesis was spotless
            if dseq == "D093" and item["blind_status"] == "blind_pass" and item["auto_passed"]:
                continue
            # D250: fidelity passed and blind passed high-conf; only failed old regex before our approx-unit fix! Still verify via r2 re-validate.
            if dseq == "D250" and item["fidelity_pass"] and item["blind_status"] == "blind_pass":
                continue
            asm = asm_by_id[tid]
            gen = gen_by_id[tid]
            src = by_asin[tid]
            rework_items.append({
                "dev_seq": dseq,
                "batch_id": bid,
                "task_id": tid,
                "domain_zh": src["domain_zh"],
                "category": src["category"],
                "pricing": src.get("pricing"),
                "original_instruction": asm["original_instruction"],
                "goal_attributes": asm["goal_attributes"],
                "goal_options": asm["goal_options"],
                "option_groups_summary": _summarize_option_groups(src),
                "assembled_region": asm["user_persona"]["地区信息"],
                "assembled_device": asm["user_persona"]["行为特征"]["常用设备"],
                "assembled_avg_order": asm["user_persona"]["交易特征"]["平均客单价"],
                "r1_instruction_simple": gen["instruction_simple"],
                "r1_split_rationale": gen.get("split_rationale", ""),
                "r1_semantic_persona": gen["semantic_persona"],
                "fidelity_issues": item["fidelity_issues"],
                "fidelity_suggestion": item["fidelity_suggestion"],
                "auto_errors": item["auto_errors"],
                "blind_status": item["blind_status"],
                "blind_notes": item["blind_notes"],
            })

    # Split rework_items into 4 even chunks
    n_chunks = 4
    chunks = [rework_items[i::n_chunks] for i in range(n_chunks)]
    for idx, ch in enumerate(chunks, 1):
        (r2_dir / f"rework_part{idx}_input.json").write_text(
            json.dumps(ch, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    print(f"Prepared 10 clean replacements + {len(rework_items)} targeted rework items across 4 parts: {[len(c) for c in chunks]}")
    for r in r2_replacement_log:
        print(f"  REPLACE {r['dev_seq']}: {r['rejected_r1_task_id']} -> {r['replacement_task_id']} ({r['domain_zh']}, multi={r['is_multi_opt']}, {r['replacement_origin']}) | {r['replacement_title'][:36]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
