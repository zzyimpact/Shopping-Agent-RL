#!/usr/bin/env python3
"""
Phase II Preliminary Investigation — Script 01:
Programmatic audit of Catalog-Fine (23,421), task manifests across scenarios,
Teacher/SFT/GRPO historical task exposure, the 664 unfrozen TRAIN pool,
and statistical comparison of Dev/Regression/Test candidate scales.

Outputs:
  - tables/01_catalog_and_scenario_breakdown.csv
  - tables/01_train_3323_exposure_matrix.csv
  - tables/01_grpo_schedule_audit.json
  - tables/01_unfrozen_664_profile.csv
  - tables/01_full_audit_summary.json
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl")
REPO = ROOT / "Shopping-Agent-RL-phase2-prep"
MAIN_REPO = ROOT / "Shopping-Agent-RL"
OUT_DIR = REPO / "experiments/results/phase2_preliminary/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CATALOG_GZ = ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz"
MANIFEST_DIR = ROOT / "mac-mps-direct-grpo-1000-1343/environment/task-manifests"
FIXED128_SP = ROOT / "release-intake-20261125/t005-t014-fixed128-v1/eval_128_single_persona.json"
FIXED128_S = MAIN_REPO / ".cache/p6a-prep/eval_128_single.json"
SFT_DIR = MAIN_REPO / "data/sft_frozen/single_persona_budgeted_v1"
TEACHER_RAW_SP_DB = MAIN_REPO / "data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151/state.sqlite"
TEACHER_RAW_S_DBS = [
    MAIN_REPO / "data/teacher_raw/single/formal-20260908T105001Z-61ae9b53/state.sqlite",
    MAIN_REPO / "data/teacher_raw/single/formal-20260908T105913Z-4eec9efd/state.sqlite",
]
ARCHIVE_DIR = REPO / "experiments/archive"


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_manifest_ids(path: Path) -> list[str]:
    d = load_json(path)
    if isinstance(d, dict) and "tasks" in d:
        return [str(t["task_id"]) for t in d["tasks"]]
    if isinstance(d, list):
        if d and isinstance(d[0], dict):
            return [str(t.get("task_id", t.get("asin"))) for t in d]
        return [str(x) for x in d]
    raise ValueError(f"Unexpected manifest structure in {path}")


def is_valid_persona(p: Any) -> bool:
    return isinstance(p, dict) and len(p) > 0


def parse_grpo_metrics(metrics_path: Path) -> dict[str, Any]:
    """Parse GRPO metrics.jsonl carefully, tracking updates, restarts, and exact task_ids."""
    events = []
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))

    event_types = Counter(e.get("event") for e in events)
    rollout_events = [e for e in events if e.get("event") == "rollout" or "task_ids" in e]
    # Also inspect update_index progression (could have resume overlaps)
    update_records = []
    all_groups_ordered = []  # list of (update_index, group_slot, task_id)
    by_update_index = defaultdict(list)

    for idx, e in enumerate(rollout_events):
        u = e.get("update_index")
        tids = e.get("task_ids", [])
        sidx = e.get("schedule_indices", [])
        # Collapse consecutive G=8 copies into groups
        groups = []
        if tids:
            # Verify G=8 grouping
            g_size = 8
            if len(tids) % g_size == 0:
                for g in range(len(tids) // g_size):
                    chunk = tids[g * g_size : (g + 1) * g_size]
                    groups.append((chunk[0], len(set(chunk)) == 1, len(chunk)))
            else:
                groups = [(t, True, 1) for t in tids]
        rec = {
            "line_idx": idx,
            "event": e.get("event"),
            "update_index": u,
            "n_trajs": len(tids),
            "group_task_ids": [g[0] for g in groups],
            "all_groups_pure_8": all(g[1] and g[2] == 8 for g in groups),
            "schedule_indices": sidx,
            "r_succ": e.get("r_succ"),
            "zero_variance_group_fraction": e.get("zero_variance_group_fraction"),
        }
        update_records.append(rec)
        by_update_index[u].append(rec)
        for slot, g in enumerate(groups):
            all_groups_ordered.append((u, slot, g[0]))

    # Deduplicate by update_index (keep last if resumed/overwritten, also track all)
    duplicate_updates = {u: len(recs) for u, recs in by_update_index.items() if len(recs) > 1}
    dedup_group_tasks = []
    for u in sorted(k for k in by_update_index.keys() if k is not None):
        dedup_group_tasks.extend(by_update_index[u][-1]["group_task_ids"])
    raw_group_tasks = [t for _, _, t in all_groups_ordered]

    return {
        "path": str(metrics_path),
        "event_types": dict(event_types),
        "n_rollout_events": len(rollout_events),
        "unique_update_indices": len(by_update_index),
        "update_index_min": min((u for u in by_update_index if u is not None), default=None),
        "update_index_max": max((u for u in by_update_index if u is not None), default=None),
        "duplicate_update_indices": duplicate_updates,
        "raw_group_slots": len(raw_group_tasks),
        "raw_unique_tasks": len(set(raw_group_tasks)),
        "dedup_group_slots": len(dedup_group_tasks),
        "dedup_unique_tasks": len(set(dedup_group_tasks)),
        "dedup_task_counts": dict(Counter(dedup_group_tasks)),
        "dedup_repeated_tasks": {k: v for k, v in Counter(dedup_group_tasks).items() if v > 1},
        "raw_group_tasks": raw_group_tasks,
        "dedup_group_tasks": dedup_group_tasks,
        "all_groups_pure_8": all(r["all_groups_pure_8"] for r in update_records),
    }


def extract_sqlite_exposure(db_path: Path) -> dict[str, Any]:
    if not db_path.exists():
        return {"exists": False}
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    info: dict[str, Any] = {"exists": True, "tables": tables}
    for t in tables:
        cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})").fetchall()]
        cnt = cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        info[f"table_{t}"] = {"cols": cols, "count": cnt}
    if "tasks" in tables:
        rows = cur.execute("SELECT task_id, status FROM tasks").fetchall()
        info["tasks_status_counts"] = dict(Counter(r[1] for r in rows))
        info["all_task_ids"] = [str(r[0]) for r in rows]
    if "attempts" in tables:
        cols = info["table_attempts"]["cols"]
        # Fetch task_id and status / outcome
        sel_cols = [c for c in ["task_id", "attempt_index", "status", "outcome", "is_genuine", "r_succ", "model", "pass_name"] if c in cols]
        rows = cur.execute(f"SELECT {', '.join(sel_cols)} FROM attempts").fetchall()
        attempted_ids = set()
        genuine_ids = set()
        accepted_ids = set()
        for r in rows:
            d = dict(zip(sel_cols, r))
            tid = str(d["task_id"])
            attempted_ids.add(tid)
            if d.get("status") not in ("infra_error", "network_error", "env_error", "rate_limit", "timeout_error"):
                genuine_ids.add(tid)
            if d.get("outcome") == "accepted" or d.get("status") == "accepted" or d.get("r_succ") == 1.0:
                accepted_ids.add(tid)
        info["attempted_unique_tasks"] = len(attempted_ids)
        info["attempted_task_ids"] = sorted(attempted_ids)
        info["attempts_status_counts"] = dict(Counter(dict(zip(sel_cols, r)).get("status") for r in rows)) if "status" in sel_cols else {}
        info["attempts_outcome_counts"] = dict(Counter(dict(zip(sel_cols, r)).get("outcome") for r in rows)) if "outcome" in sel_cols else {}
    conn.close()
    return info


def main() -> None:
    print("Loading Catalog-Fine...")
    with gzip.open(CATALOG_GZ, "rt", encoding="utf-8") as f:
        catalog = json.load(f)
    print(f"Loaded {len(catalog)} catalog items.")

    # Index catalog by asin
    asin_counts = Counter(str(it["asin"]) for it in catalog)
    dup_asins = {k: v for k, v in asin_counts.items() if v > 1}
    by_asin = {str(it["asin"]): it for it in catalog}

    # Check tag x user_persona x instructions structure
    tag_persona_counts = Counter()
    instr_len_counts = Counter()
    instr_keys_by_persona = Counter()
    attr_empty_counts = Counter()
    opt_group_counts_by_split = defaultdict(Counter)
    goal_opt_counts_by_split = defaultdict(Counter)
    persona_has_uid_leak = Counter()
    persona_keys_counter = Counter()
    non_persona_instr_fields = Counter()

    for it in catalog:
        tag = it.get("tag")
        has_p = is_valid_persona(it.get("user_persona"))
        p_type = type(it.get("user_persona")).__name__ if "user_persona" in it else "MISSING"
        tag_persona_counts[(tag, has_p, p_type)] += 1

        instrs = it.get("instructions") or []
        instr_len_counts[(tag, has_p, len(instrs))] += 1
        for ins in instrs:
            for k, v in ins.items():
                non_empty = (v is not None and v != "" and v != [] and v != {})
                instr_keys_by_persona[(has_p, k, non_empty)] += 1
                if not has_p and non_empty:
                    non_persona_instr_fields[k] += 1

        # Check instruction_attributes in item vs inside instructions
        has_item_instr_attr = "instruction_attributes" in it
        attrs_list = it.get("attribute") or []
        attr_empty_counts[(has_p, len(attrs_list) == 0, has_item_instr_attr)] += 1

        if has_p:
            up = it["user_persona"]
            for k in up.keys():
                persona_keys_counter[k] += 1
            if "用户ID" in up or any("用户ID" in str(k) for k in up.keys()):
                persona_has_uid_leak["top_level"] += 1
            elif str(it["asin"]) in json.dumps(up, ensure_ascii=False):
                persona_has_uid_leak["asin_in_json"] += 1
            else:
                persona_has_uid_leak["no_obvious_asin"] += 1

    # Load all official manifests
    train_s = load_manifest_ids(MANIFEST_DIR / "train_single.json")
    test_s = load_manifest_ids(MANIFEST_DIR / "test_single.json")
    train_sp = load_manifest_ids(MANIFEST_DIR / "train_single_persona.json")
    test_sp = load_manifest_ids(MANIFEST_DIR / "test_single_persona.json")
    fixed128_sp = load_manifest_ids(FIXED128_SP)
    fixed128_s = load_manifest_ids(FIXED128_S)

    set_catalog = set(by_asin.keys())
    set_train_s, set_test_s = set(train_s), set(test_s)
    set_train_sp, set_test_sp = set(train_sp), set(test_sp)
    set_fixed128_sp, set_fixed128_s = set(fixed128_sp), set(fixed128_s)

    # Check exact set identities
    set_identities = {
        "catalog_total": len(catalog),
        "catalog_unique_asins": len(set_catalog),
        "catalog_dup_asins": len(dup_asins),
        "train_single": len(train_s),
        "train_single_unique": len(set_train_s),
        "test_single": len(test_s),
        "test_single_unique": len(set_test_s),
        "train_single_union_test_single": len(set_train_s | set_test_s),
        "train_single_inter_test_single": len(set_train_s & set_test_s),
        "train_single_persona": len(train_sp),
        "test_single_persona": len(test_sp),
        "train_sp_subset_train_s": set_train_sp.issubset(set_train_s),
        "test_sp_subset_test_s": set_test_sp.issubset(set_test_s),
        "train_sp_inter_test_sp": len(set_train_sp & set_test_sp),
        "train_sp_union_test_sp": len(set_train_sp | set_test_sp),
        "remaining_total_catalog_minus_sp": len(set_catalog - (set_train_sp | set_test_sp)),
        "remaining_in_train_single": len(set_train_s - set_train_sp),
        "remaining_in_test_single": len(set_test_s - set_test_sp),
        "fixed128_sp_len": len(fixed128_sp),
        "fixed128_sp_subset_test_sp": set_fixed128_sp.issubset(set_test_sp),
        "fixed128_s_len": len(fixed128_s),
        "fixed128_s_subset_test_s": set_fixed128_s.issubset(set_test_s),
        "fixed128_s_inter_test_sp": len(set_fixed128_s & set_test_sp),
        "fixed128_s_inter_fixed128_sp": len(set_fixed128_s & set_fixed128_sp),
    }

    # Verify tag <-> split mapping
    tag_train_s = Counter(by_asin[a]["tag"] for a in set_train_s)
    tag_test_s = Counter(by_asin[a]["tag"] for a in set_test_s)
    tag_train_sp = Counter(by_asin[a]["tag"] for a in set_train_sp)
    tag_test_sp = Counter(by_asin[a]["tag"] for a in set_test_sp)

    # Check SFT frozen dataset & sub-splits (25%, 50%, 16k, 12k)
    sft_train_ids = []
    sft_seen_asins_in_obs = Counter()
    sft_clicked_asins = Counter()
    with open(SFT_DIR / "train.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            tid = str(rec.get("task_id", rec.get("asin")))
            sft_train_ids.append(tid)
            # Extract ASINs mentioned in user observations and assistant clicks
            msgs = rec.get("messages", [])
            for m in msgs:
                content = m.get("content", "")
                if m.get("role") == "user":
                    # Match 10-13 digit ASINs in catalog
                    for cand in set(re.findall(r"\b\d{10,13}\b", content)):
                        if cand in set_catalog:
                            sft_seen_asins_in_obs[cand] += 1
                elif m.get("role") == "assistant":
                    for cand in re.findall(r"click\[(\d{10,13})\]", content):
                        if cand in set_catalog:
                            sft_clicked_asins[cand] += 1
    set_sft = set(sft_train_ids)

    # Check SFT selection_manifest & stats
    sel_manifest = load_json(SFT_DIR / "selection_manifest.json")
    sft_stats = load_json(SFT_DIR / "stats.json")

    # Check Teacher raw DBs (single_persona & single)
    sp_db_info = extract_sqlite_exposure(TEACHER_RAW_SP_DB)
    s_db_infos = [extract_sqlite_exposure(p) for p in TEACHER_RAW_S_DBS]

    # Detailed inspection of single_persona Teacher DB to partition TRAIN 3,323
    conn = sqlite3.connect(str(TEACHER_RAW_SP_DB))
    cur = conn.cursor()
    att_cols = [r[1] for r in cur.execute("PRAGMA table_info(attempts)").fetchall()]
    att_rows = [dict(zip(att_cols, r)) for r in cur.execute("SELECT * FROM attempts").fetchall()]
    acc_rows = cur.execute("SELECT task_id, attempt_id, accepted_id FROM accepted").fetchall()
    rs_rows = dict(cur.execute("SELECT key, value FROM run_state").fetchall())
    conn.close()

    formal_state = json.loads(rs_rows.get("formal_state", "{}")) if "formal_state" in rs_rows else {}
    fs_tasks = formal_state.get("tasks", {})  # task_id -> metadata

    sp_db_attempts_by_task = defaultdict(list)
    att_status_counter = Counter()
    for r in att_rows:
        sp_db_attempts_by_task[str(r["task_id"])].append(r)
        att_status_counter[r["status"]] += 1

    teacher_accepted_online = {str(r[0]) for r in acc_rows}
    # Genuine attempt statuses: exclude infrastructure/provider errors
    NON_GENUINE_STATUSES = {
        "provider_config_error", "network_error", "rate_limit", "timeout",
        "env_error", "infra_error", "api_error", "http_error", "server_error",
        "connection_error", "interrupted",
    }
    teacher_attempted_any = set(sp_db_attempts_by_task.keys())
    teacher_attempted_genuine = set()
    for tid in set_train_sp:
        tmeta = fs_tasks.get(tid, {})
        if (tmeta.get("first_attempts", 0) + tmeta.get("b_attempts", 0) + tmeta.get("post_attempts", 0)) > 0:
            teacher_attempted_genuine.add(tid)
        else:
            for a in sp_db_attempts_by_task.get(tid, []):
                st = str(a.get("status", ""))
                if st not in NON_GENUINE_STATUSES and not st.endswith("_error"):
                    teacher_attempted_genuine.add(tid)

    # Partition TRAIN 3,323 into exact sub-pools
    unfrozen_664 = sorted(set_train_sp - set_sft)
    gate_rejected = sorted(teacher_accepted_online - set_sft)
    teacher_failed_pool = sorted((teacher_attempted_genuine - teacher_accepted_online) - set_sft)
    reserve_pool = sorted(set_train_sp - set_sft - set(gate_rejected) - set(teacher_failed_pool))

    # Also check teacher_raw/single DBs
    teacher_single_attempted = set()
    for info in s_db_infos:
        if info.get("exists"):
            teacher_single_attempted.update(info.get("attempted_task_ids", []))

    # Also check teacher_debug, teacher_profile, teacher_formal_smoke, teacher_concurrency_probe, configs/teacher/
    other_teacher_exposures = {}
    for folder in ["teacher_debug", "teacher_profile", "teacher_formal_smoke", "teacher_concurrency_probe"]:
        fdir = MAIN_REPO / "data" / folder
        found_ids = set()
        if fdir.exists():
            for p in fdir.rglob("*"):
                if p.suffix == ".sqlite":
                    info = extract_sqlite_exposure(p)
                    found_ids.update(info.get("attempted_task_ids", []))
                elif p.suffix == ".jsonl":
                    try:
                        with open(p, "r", encoding="utf-8") as fh:
                            for line in fh:
                                if line.strip():
                                    obj = json.loads(line)
                                    tid = obj.get("task_id") or obj.get("asin")
                                    if tid and str(tid) in set_catalog:
                                        found_ids.add(str(tid))
                    except Exception:
                        pass
                elif p.suffix == ".json":
                    try:
                        obj = load_json(p)
                        if isinstance(obj, list):
                            for x in obj:
                                if isinstance(x, dict) and str(x.get("task_id")) in set_catalog:
                                    found_ids.add(str(x["task_id"]))
                    except Exception:
                        pass
        other_teacher_exposures[folder] = {
            "total_unique": len(found_ids),
            "in_train_sp": len(found_ids & set_train_sp),
            "in_unfrozen_664": len(found_ids & set(unfrozen_664)),
            "in_test_sp": len(found_ids & set_test_sp),
            "in_remaining_18755": len(found_ids & (set_catalog - set_train_sp - set_test_sp)),
            "task_ids": sorted(found_ids),
        }

    # Check configs/teacher/p3a_*.json
    for cfg_name in ["p3a_single_persona_tasks.json", "p3a_single_persona_repair_tasks.json"]:
        p = REPO / "configs/teacher" / cfg_name
        if p.exists():
            d = load_json(p)
            ids = set(re.findall(r'"(\d{10,13})"', json.dumps(d))) & set_catalog
            other_teacher_exposures[cfg_name] = {
                "total_unique": len(ids),
                "in_train_sp": len(ids & set_train_sp),
                "in_unfrozen_664": len(ids & set(unfrozen_664)),
                "in_test_sp": len(ids & set_test_sp),
                "task_ids": sorted(ids),
            }

    # Audit ALL GRPO runs in experiments/archive/
    grpo_runs = {}
    for run_dir in sorted(ARCHIVE_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        if "grpo" not in run_dir.name:
            continue
        mp = run_dir / "metrics.jsonl"
        if mp.exists():
            parsed = parse_grpo_metrics(mp)
            if parsed["dedup_group_slots"] > 0:
                tset = set(parsed["dedup_group_tasks"])
                parsed["overlap_train_sp"] = len(tset & set_train_sp)
                parsed["overlap_test_sp"] = len(tset & set_test_sp)
                parsed["overlap_sft_2659"] = len(tset & set_sft)
                parsed["overlap_unfrozen_664"] = len(tset & set(unfrozen_664))
                parsed["overlap_teacher_failed_598"] = len(tset & set(teacher_failed_pool))
                parsed["overlap_reserve_52"] = len(tset & set(reserve_pool))
                parsed["overlap_gate_rejected_14"] = len(tset & set(gate_rejected))
                parsed["overlap_remaining_18755"] = len(tset & (set_catalog - set_train_sp - set_test_sp))
                # Also slot-level overlaps (counting repeated tasks if any)
                slots = parsed["dedup_group_tasks"]
                parsed["slot_overlap_sft_2659"] = sum(1 for t in slots if t in set_sft)
                parsed["slot_overlap_unfrozen_664"] = sum(1 for t in slots if t in set(unfrozen_664))
                grpo_runs[run_dir.name] = parsed

    # Direct vs SFT-init GRPO comparison
    direct_key = "project-grpo-g8k8-u50-v1-direct-single_persona-seed1"
    sftinit_key = "project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1"
    direct_tasks_seq = grpo_runs[direct_key]["dedup_group_tasks"]
    sftinit_tasks_seq = grpo_runs[sftinit_key]["dedup_group_tasks"]
    set_direct = set(direct_tasks_seq)
    set_sftinit = set(sftinit_tasks_seq)

    grpo_comparison = {
        "direct_slots": len(direct_tasks_seq),
        "direct_unique": len(set_direct),
        "sftinit_slots": len(sftinit_tasks_seq),
        "sftinit_unique": len(set_sftinit),
        "exact_sequence_identical": direct_tasks_seq == sftinit_tasks_seq,
        "intersection_unique": len(set_direct & set_sftinit),
        "union_unique": len(set_direct | set_sftinit),
        "direct_only": len(set_direct - set_sftinit),
        "sftinit_only": len(set_sftinit - set_direct),
        "direct_raw_vs_dedup_diff": grpo_runs[direct_key]["raw_group_slots"] - grpo_runs[direct_key]["dedup_group_slots"],
        "sftinit_raw_vs_dedup_diff": grpo_runs[sftinit_key]["raw_group_slots"] - grpo_runs[sftinit_key]["dedup_group_slots"],
        "direct_duplicate_updates": grpo_runs[direct_key]["duplicate_update_indices"],
        "sftinit_duplicate_updates": grpo_runs[sftinit_key]["duplicate_update_indices"],
    }
    # Check if raw events (before dedup) had any extra task_ids
    raw_direct_set = set(grpo_runs[direct_key]["raw_group_tasks"])
    raw_sftinit_set = set(grpo_runs[sftinit_key]["raw_group_tasks"])
    grpo_comparison["raw_direct_unique"] = len(raw_direct_set)
    grpo_comparison["raw_sftinit_unique"] = len(raw_sftinit_set)
    grpo_comparison["raw_direct_extra_vs_dedup"] = len(raw_direct_set - set_direct)
    grpo_comparison["raw_sftinit_extra_vs_dedup"] = len(raw_sftinit_set - set_sftinit)

    # Also check how many of the 18,755 items were seen as search candidates / clicked in SFT train.jsonl & E0/E1/E3 replays
    rem_18755 = set_catalog - set_train_sp - set_test_sp
    rem_train_18639 = set_train_s - set_train_sp
    rem_test_116 = set_test_s - set_test_sp

    sft_seen_in_rem = len(set(sft_seen_asins_in_obs.keys()) & rem_18755)
    sft_clicked_in_rem = len(set(sft_clicked_asins.keys()) & rem_18755)
    sft_seen_in_test_sp = len(set(sft_seen_asins_in_obs.keys()) & set_test_sp)
    sft_clicked_in_test_sp = len(set(sft_clicked_asins.keys()) & set_test_sp)

    # Helper to compute task complexity features for any item
    def item_features(asin: str) -> dict[str, Any]:
        it = by_asin[asin]
        instrs = it.get("instructions") or []
        ins = instrs[0] if instrs else {}
        goal_opts = ins.get("instruction_options") or []
        if isinstance(goal_opts, dict):
            n_goal_opts = len(goal_opts)
            goal_opt_vals = list(goal_opts.values())
        else:
            n_goal_opts = len(goal_opts)
            goal_opt_vals = list(goal_opts)

        cust = it.get("customization_options") or {}
        n_opt_groups = len(cust) if isinstance(cust, dict) else 0
        total_opt_vals = sum(len(v) for v in cust.values() if isinstance(v, list)) if isinstance(cust, dict) else 0

        # Check bracket inside option values
        has_bracket_opt = False
        has_single_val_group = False
        if isinstance(cust, dict):
            for gname, vals in cust.items():
                if isinstance(vals, list):
                    clean_vals = [v.get("value", "") for v in vals if isinstance(v, dict)]
                    if len(clean_vals) == 1:
                        has_single_val_group = True
                    if any("[" in v or "]" in v for v in clean_vals):
                        has_bracket_opt = True

        # Check option price jump risk (max option price > pricing[0] or pricing max > min)
        pricing = it.get("pricing") or []
        price_min = float(pricing[0]) if len(pricing) >= 1 else 100.0
        price_max = float(pricing[1]) if len(pricing) >= 2 else price_min
        has_price_range = len(pricing) >= 2 and price_max > price_min

        # Check if goal options have different prices or exceed verbal budget in instruction_simple
        ins_simple = ins.get("instruction_simple", "") or ""
        ins_full = ins.get("instruction", "") or ""
        m_budget = re.search(r"(\d+(?:\.\d+)?)\s*元以[内下]", ins_simple) or re.search(r"不超过\s*(\d+(?:\.\d+)?)\s*元", ins_simple)
        verbal_budget = float(m_budget.group(1)) if m_budget else None

        # Check option_to_price vs verbal budget
        opt_prices = {}
        if isinstance(cust, dict):
            for gname, vals in cust.items():
                if isinstance(vals, list):
                    for v in vals:
                        if isinstance(v, dict) and v.get("value") is not None:
                            opt_prices[str(v["value"]).strip().replace("/", " | ").lower()] = v.get("price")
        goal_opt_prices = []
        for g in goal_opt_vals:
            gn = str(g).strip().replace("/", " | ").lower()
            if gn in opt_prices and opt_prices[gn] is not None:
                try:
                    goal_opt_prices.append(float(opt_prices[gn]))
                except Exception:
                    pass
        goal_opt_exceeds_budget = (
            verbal_budget is not None and any(p > verbal_budget for p in goal_opt_prices)
        )

        # Check attributes
        goal_attrs = ins.get("instruction_attributes") or it.get("attribute") or []
        return {
            "asin": asin,
            "tag": it.get("tag"),
            "domain_zh": it.get("domain_zh"),
            "category": it.get("category"),
            "has_persona": is_valid_persona(it.get("user_persona")),
            "n_instructions": len(instrs),
            "n_goal_opts": n_goal_opts,
            "is_multi_opt": n_goal_opts >= 2,
            "n_opt_groups": n_opt_groups,
            "total_opt_vals": total_opt_vals,
            "n_attrs": len(goal_attrs),
            "has_price_range": has_price_range,
            "price_min": price_min,
            "price_max": price_max,
            "verbal_budget": verbal_budget,
            "goal_opt_exceeds_budget": goal_opt_exceeds_budget,
            "has_bracket_opt": has_bracket_opt,
            "has_single_val_group": has_single_val_group,
            "has_instruction": bool(ins_full.strip()),
            "has_instruction_simple": bool(ins_simple.strip()),
            "instruction_equals_simple": ins_full.strip() == ins_simple.strip(),
        }

    # Build per-task exposure table for all 3,323 TRAIN single_persona tasks
    train_sp_rows = []
    set_gate_rej = set(gate_rejected)
    set_t_failed = set(teacher_failed_pool)
    set_reserve = set(reserve_pool)
    set_liger = set(grpo_runs.get("sulab-grpo-liger-admission-single_persona-seed1", {}).get("dedup_group_tasks", []))
    set_adm_s1 = set(grpo_runs.get("admission-direct-grpo-single-seed1", {}).get("dedup_group_tasks", []))
    set_adm_s2 = set(grpo_runs.get("admission-direct-grpo-single-seed1-v2", {}).get("dedup_group_tasks", []))
    set_any_grpo_sp = set_direct | set_sftinit | set_liger

    for tid in train_sp:
        feat = item_features(tid)
        if tid in set_sft:
            sft_pool = "frozen_sft_2659"
        elif tid in set_t_failed:
            sft_pool = "teacher_failed_598"
        elif tid in set_reserve:
            sft_pool = "reserve_52"
        elif tid in set_gate_rej:
            sft_pool = "gate_rejected_14"
        else:
            sft_pool = "other"

        atts = sp_db_attempts_by_task.get(tid, [])
        row = {
            **feat,
            "sft_pool": sft_pool,
            "in_frozen_sft": tid in set_sft,
            "in_direct_grpo_u50": tid in set_direct,
            "in_sftinit_grpo_u50": tid in set_sftinit,
            "in_liger_grpo_adm": tid in set_liger,
            "in_any_grpo": tid in set_any_grpo_sp,
            "in_teacher_single_raw": tid in teacher_single_attempted,
            "n_teacher_sp_attempts": len(atts),
            "never_trained_any_model": (tid not in set_sft) and (tid not in set_any_grpo_sp),
            "never_touched_teacher_or_model": (tid not in set_sft) and (tid not in set_any_grpo_sp) and (len(atts) == 0),
        }
        train_sp_rows.append(row)

    # Save train_3323 exposure CSV
    with open(OUT_DIR / "01_train_3323_exposure_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(train_sp_rows[0].keys()))
        w.writeheader()
        w.writerows(train_sp_rows)

    # Profile subsets of interest for comparison
    def summarize_pool(name: str, asins: list[str]) -> dict[str, Any]:
        feats = [item_features(a) for a in asins]
        n = len(feats)
        if n == 0:
            return {"pool": name, "n": 0}
        return {
            "pool": name,
            "n": n,
            "n_goal_opt_0": sum(1 for x in feats if x["n_goal_opts"] == 0),
            "n_goal_opt_1": sum(1 for x in feats if x["n_goal_opts"] == 1),
            "n_goal_opt_2plus": sum(1 for x in feats if x["n_goal_opts"] >= 2),
            "pct_multi_opt": round(100.0 * sum(1 for x in feats if x["n_goal_opts"] >= 2) / n, 2),
            "mean_goal_opts": round(sum(x["n_goal_opts"] for x in feats) / n, 3),
            "mean_opt_groups": round(sum(x["n_opt_groups"] for x in feats) / n, 3),
            "mean_attrs": round(sum(x["n_attrs"] for x in feats) / n, 3),
            "pct_price_range": round(100.0 * sum(1 for x in feats if x["has_price_range"]) / n, 2),
            "pct_opt_price_exceeds_budget": round(100.0 * sum(1 for x in feats if x["goal_opt_exceeds_budget"]) / n, 2),
            "pct_bracket_opt": round(100.0 * sum(1 for x in feats if x["has_bracket_opt"]) / n, 2),
            "pct_single_val_group": round(100.0 * sum(1 for x in feats if x["has_single_val_group"]) / n, 2),
            "pct_has_instr_simple": round(100.0 * sum(1 for x in feats if x["has_instruction_simple"]) / n, 2),
            "pct_instr_eq_simple": round(100.0 * sum(1 for x in feats if x["instruction_equals_simple"]) / n, 2),
            "in_frozen_sft": sum(1 for a in asins if a in set_sft),
            "in_direct_grpo": sum(1 for a in asins if a in set_direct),
            "in_sftinit_grpo": sum(1 for a in asins if a in set_sftinit),
            "in_any_grpo": sum(1 for a in asins if a in set_any_grpo_sp),
            "never_trained_any": sum(1 for a in asins if (a not in set_sft and a not in set_any_grpo_sp)),
        }

    pools_summary = [
        summarize_pool("Catalog-Fine (all)", list(set_catalog)),
        summarize_pool("TRAIN-single (all)", train_s),
        summarize_pool("TEST-single (all)", test_s),
        summarize_pool("TRAIN-single_persona (all)", train_sp),
        summarize_pool("TEST-single_persona (all)", test_sp),
        summarize_pool("Fixed-128 (single_persona)", fixed128_sp),
        summarize_pool("Frozen SFT (2659)", sorted(set_sft)),
        summarize_pool("Unfrozen TRAIN-SP (664)", unfrozen_664),
        summarize_pool("  - Teacher-Failed (598)", teacher_failed_pool),
        summarize_pool("  - Reserve (52)", reserve_pool),
        summarize_pool("  - Gate-Rejected (14)", gate_rejected),
        summarize_pool("Unfrozen & Never-GRPO", [a for a in unfrozen_664 if a not in set_any_grpo_sp]),
        summarize_pool("  - Teacher-Failed & Never-GRPO", [a for a in teacher_failed_pool if a not in set_any_grpo_sp]),
        summarize_pool("  - Reserve & Never-GRPO", [a for a in reserve_pool if a not in set_any_grpo_sp]),
        summarize_pool("GRPO Direct u50 (unique)", sorted(set_direct)),
        summarize_pool("GRPO SFT-init u50 (unique)", sorted(set_sftinit)),
        summarize_pool("Remaining non-persona (18755)", sorted(rem_18755)),
        summarize_pool("  - Rem TRAIN-single (18639)", sorted(rem_train_18639)),
        summarize_pool("  - Rem TEST-single (116)", sorted(rem_test_116)),
    ]

    with open(OUT_DIR / "01_catalog_and_scenario_breakdown.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pools_summary[0].keys()))
        w.writeheader()
        w.writerows(pools_summary)

    # Unfrozen 664 detailed profile by sub_pool x multi_opt x grpo_exposure
    unfrozen_profile = []
    for sp_name, subset in [
        ("teacher_failed_598", teacher_failed_pool),
        ("reserve_52", reserve_pool),
        ("gate_rejected_14", gate_rejected),
        ("ALL_unfrozen_664", unfrozen_664),
    ]:
        feats = [item_features(a) for a in subset]
        for opt_bucket, pred in [
            ("all", lambda x: True),
            ("0_opt", lambda x: x["n_goal_opts"] == 0),
            ("1_opt", lambda x: x["n_goal_opts"] == 1),
            ("2+_opt", lambda x: x["n_goal_opts"] >= 2),
        ]:
            sub_asins = [x["asin"] for x in feats if pred(x)]
            unfrozen_profile.append({
                "sub_pool": sp_name,
                "opt_bucket": opt_bucket,
                "count": len(sub_asins),
                "in_direct_or_sftinit_grpo": sum(1 for a in sub_asins if a in (set_direct | set_sftinit)),
                "in_liger_adm": sum(1 for a in sub_asins if a in set_liger),
                "never_trained_any_model": sum(1 for a in sub_asins if a not in set_any_grpo_sp),
                "in_teacher_single_raw": sum(1 for a in sub_asins if a in teacher_single_attempted),
            })

    with open(OUT_DIR / "01_unfrozen_664_profile.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(unfrozen_profile[0].keys()))
        w.writeheader()
        w.writerows(unfrozen_profile)

    # Save GRPO audit JSON
    grpo_audit_out = {
        "comparison_direct_vs_sftinit": grpo_comparison,
        "runs": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("raw_group_tasks", "dedup_group_tasks", "dedup_task_counts")}
            for k, v in grpo_runs.items()
        },
    }
    with open(OUT_DIR / "01_grpo_schedule_audit.json", "w", encoding="utf-8") as f:
        json.dump(grpo_audit_out, f, ensure_ascii=False, indent=2)

    # Also compute sample size / statistical power table for Dev/Eval sizing
    # Using paired McNemar / discordant pairs (from Phase I: E1->E3 flipped ~215/1343 = 16.0%, same-model seed flip ~15.9%)
    # Paired SE(delta) = sqrt(p_disc / N) where p_disc ~ 0.16..0.22
    power_table = []
    for n_eval in [128, 200, 250, 300, 400, 500, 600, 1343]:
        # Unpaired binomial SE at p=0.30: sqrt(0.3*0.7/N)
        se_unpaired = math.sqrt(0.30 * 0.70 / n_eval)
        # Paired SE with discordant rate d=0.16 (same model / small change) and d=0.22 (moderate change)
        se_paired_16 = math.sqrt(0.16 / n_eval)
        se_paired_22 = math.sqrt(0.22 / n_eval)
        # MDE at alpha=0.05 (two-sided, 1.96), power=80% (0.84) -> 2.80 * SE
        mde_paired_16_80 = 2.80 * se_paired_16
        mde_paired_22_80 = 2.80 * se_paired_22
        ci95_half_paired_16 = 1.96 * se_paired_16
        # Approx single-GPU 4090D eval time: Phase I 1343 tasks took ~48-60 min on 1x4090D? Let's check actual from manifests later;
        # REPORT says 500 tasks ~ 18 min -> ~2.16 s/task (wait: 1302 tasks = 54 GPU-hours = 2.49 min/task! Let's check!)
        power_table.append({
            "N": n_eval,
            "ci95_half_unpaired_p30_pp": round(100 * 1.96 * se_unpaired, 2),
            "ci95_half_paired_d16_pp": round(100 * ci95_half_paired_16, 2),
            "mde_80pct_paired_d16_pp": round(100 * mde_paired_16_80, 2),
            "mde_80pct_paired_d22_pp": round(100 * mde_paired_22_80, 2),
        })

    # Full summary JSON
    full_summary = {
        "set_identities": set_identities,
        "tag_persona_counts": {str(k): v for k, v in tag_persona_counts.items()},
        "tag_by_manifest": {
            "train_single": dict(tag_train_s),
            "test_single": dict(tag_test_s),
            "train_single_persona": dict(tag_train_sp),
            "test_single_persona": dict(tag_test_sp),
        },
        "instr_len_counts": {str(k): v for k, v in instr_len_counts.items()},
        "instr_keys_by_persona": {str(k): v for k, v in instr_keys_by_persona.items()},
        "non_persona_instr_fields": dict(non_persona_instr_fields),
        "attr_empty_counts": {str(k): v for k, v in attr_empty_counts.items()},
        "persona_has_uid_leak": dict(persona_has_uid_leak),
        "persona_top_keys": dict(persona_keys_counter.most_common(20)),
        "train_sp_partition": {
            "total": len(set_train_sp),
            "frozen_sft": len(set_sft),
            "unfrozen_total": len(unfrozen_664),
            "teacher_failed": len(teacher_failed_pool),
            "reserve": len(reserve_pool),
            "gate_rejected": len(gate_rejected),
            "teacher_accepted_online": len(teacher_accepted_online),
            "teacher_attempted_genuine": len(teacher_attempted_genuine),
            "teacher_attempted_any": len(teacher_attempted_any),
            "sft_stats_excerpt": {k: sft_stats.get(k) for k in list(sft_stats.keys())[:10]} if isinstance(sft_stats, dict) else {},
        },
        "grpo_comparison": grpo_comparison,
        "teacher_single_raw_exposure": {
            "total_unique_attempted": len(teacher_single_attempted),
            "in_train_sp": len(teacher_single_attempted & set_train_sp),
            "in_unfrozen_664": len(teacher_single_attempted & set(unfrozen_664)),
            "in_test_sp": len(teacher_single_attempted & set_test_sp),
            "in_rem_train_18639": len(teacher_single_attempted & rem_train_18639),
            "in_rem_test_116": len(teacher_single_attempted & rem_test_116),
        },
        "other_teacher_exposures": {
            k: {kk: vv for kk, vv in v.items() if kk != "task_ids"}
            for k, v in other_teacher_exposures.items()
        },
        "sft_candidate_exposure": {
            "unique_asins_seen_in_sft_obs": len(sft_seen_asins_in_obs),
            "unique_asins_clicked_in_sft": len(sft_clicked_asins),
            "rem_18755_seen_in_sft_obs": sft_seen_in_rem,
            "rem_18755_clicked_in_sft": sft_clicked_in_rem,
            "test_sp_1343_seen_in_sft_obs": sft_seen_in_test_sp,
            "test_sp_1343_clicked_in_sft": sft_clicked_in_test_sp,
        },
        "power_table": power_table,
    }
    with open(OUT_DIR / "01_full_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, ensure_ascii=False, indent=2)

    print("=== AUDIT COMPLETE ===")
    print(json.dumps({
        "set_identities": set_identities,
        "train_sp_partition": full_summary["train_sp_partition"],
        "grpo_comparison": grpo_comparison,
        "teacher_single_raw_exposure": full_summary["teacher_single_raw_exposure"],
        "sft_candidate_exposure": full_summary["sft_candidate_exposure"],
    }, ensure_ascii=False, indent=2))
    print("\n--- POOLS SUMMARY ---")
    for row in pools_summary:
        print(f"{row['pool']:35s} | n={row['n']:5d} | multi={row['pct_multi_opt']:5.2f}% ({row['n_goal_opt_2plus']:4d}) | >bud={row['pct_opt_price_exceeds_budget']:5.2f}% | sft={row['in_frozen_sft']:4d} | grpo={row['in_any_grpo']:3d} | never_tr={row['never_trained_any']:5d}")


if __name__ == "__main__":
    main()
