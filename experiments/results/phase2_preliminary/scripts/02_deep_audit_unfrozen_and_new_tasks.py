#!/usr/bin/env python3
"""
Phase II Preliminary Investigation — Script 02:
1. Full 50-update Direct GRPO (Ascend complete log) vs SFT-init GRPO reconciliation.
2. Deep anatomy of the 598 Teacher-Failed tasks (attempt failure modes, epistemic under-specification,
   multi-option rate, budget mismatch, bracket bugs) vs Frozen SFT (2659), Reserve (52), TEST (1343), Fixed-128.
3. Deep feasibility & programmatic solvability audit of the 18,755 remaining non-persona `single` items:
   - Domain/category coverage vs single_persona
   - Self-solvability & reward-integrity check (parse_action, option normalization, attribute & option match)
   - Near-duplication vs TRAIN-3323 & TEST-1343
   - Exact `user_persona` schema, `instruction -> instruction_simple` compression ratio, and token/cost model
   - Lightweight CPU prototype: inspecting real conversion candidates & deterministic vs LLM split boundary
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import re
import sqlite3
import statistics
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
SFT_DIR = MAIN_REPO / "data/sft_frozen/single_persona_budgeted_v1"
TEACHER_SP_DIR = MAIN_REPO / "data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151"
DIRECT_ASCEND_METRICS = ROOT / "direct-grpo-ascend-20261126/training/metrics.jsonl"
SFTINIT_METRICS = REPO / "experiments/archive/project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1/metrics.jsonl"
EPISODES_LONG = REPO / "experiments/results/phase1_final/eval_audit/episodes_long.csv.gz"


def load_json(p: Path) -> Any:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_manifest_ids(p: Path) -> list[str]:
    d = load_json(p)
    if isinstance(d, dict) and "tasks" in d:
        return [str(t["task_id"]) for t in d["tasks"]]
    return [str(x["task_id"] if isinstance(x, dict) else x) for x in d]


def parse_budget_from_instruction(text: str) -> float | None:
    patterns = [
        r"(?:不超过|以内|以下|最多|预算[^\d]{0,4}|大概|约)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块钱|块)",
        r"预算\s*([0-9]+(?:\.[0-9]+)?)",
    ]
    vals = []
    for pat in patterns:
        for m in re.finditer(pat, text or ""):
            try:
                v = float(m.group(1))
                if v > 1.0:
                    vals.append(v)
            except ValueError:
                pass
    return max(vals) if vals else None


def extract_core_tokens(opt_str: str) -> list[str]:
    s = opt_str.lower().strip()
    alnum = re.findall(r"[0-9]+(?:\.[0-9]+)?(?:mm|cm|m|ml|l|g|kg|w|v|寸|码|岁|阶|只|片|装)?|[a-z]{1,6}", s)
    zh = re.findall(r"[\u4e00-\u9fff]{2,}", s)
    tokens = []
    stop_zh = {"推荐", "适合", "分类", "颜色", "尺寸", "尺码", "规格", "款式", "默认", "常规", "标准", "收藏", "加购", "发货", "现货"}
    for t in alnum:
        if len(t) >= 1 and not t.isdigit():
            tokens.append(t)
        elif t.isdigit() and len(t) >= 2:
            tokens.append(t)
    for z in zh:
        if z not in stop_zh:
            tokens.append(z)
            if len(z) >= 4:
                for i in range(len(z) - 1):
                    bg = z[i : i + 2]
                    if bg not in stop_zh:
                        tokens.append(bg)
    return list(dict.fromkeys(tokens))


def classify_goal_option_cue(opt: str, inst_simple: str, inst_full: str, persona: dict | None, cust_options: dict) -> str:
    opt_norm = str(opt).lower().strip()
    inst_s_low = (inst_simple or "").lower()
    persona_clean = {
        k: v for k, v in (persona or {}).items()
        if "用户id" not in str(k).lower() and str(k) != "用户ID"
    }
    kw_text = json.dumps((persona_clean.get("行为特征") or {}).get("最近14天搜索关键词", []), ensure_ascii=False).lower()
    size_pref = json.dumps(((persona_clean.get("商品属性偏好") or {}).get("尺码偏好", {})), ensure_ascii=False).lower()
    rest_persona = json.dumps(persona_clean, ensure_ascii=False).lower()

    tokens = extract_core_tokens(opt_norm) or [opt_norm]

    def matches_any(haystack: str) -> bool:
        if opt_norm and opt_norm in haystack:
            return True
        return any(tok in haystack for tok in tokens if len(tok) >= 2 or any(c.isdigit() for c in tok))

    if matches_any(inst_s_low):
        return "explicit_in_instruction_simple"
    if matches_any(size_pref):
        return "implicit_in_persona_size_pref"
    if matches_any(kw_text):
        return "implicit_in_persona_recent_keywords"
    if matches_any(rest_persona):
        return "implicit_in_persona_other_fields"

    # Check single-valid-choice option group
    for grp, vals in (cust_options or {}).items():
        if isinstance(vals, list):
            real_vals = [
                str(v.get("value", "")).strip().lower()
                for v in vals
                if isinstance(v, dict) and "勿拍" not in str(v.get("value", "")) and "测试" not in str(v.get("value", ""))
            ]
            if len(real_vals) == 1 and (opt_norm in real_vals[0] or real_vals[0] in opt_norm):
                return "single_valid_option_in_group"

    return "truly_underspecified"


def parse_action_upstream(action: str) -> tuple[str, str | None]:
    m = re.match(r"(.+)\[(.+)\]", action)
    if m is None:
        return action, None
    return m.group(1), m.group(2)


def normalize_option_val(val: str) -> str:
    return str(val).strip().replace("/", " | ").lower()


def check_item_solvability(it: dict[str, Any]) -> dict[str, Any]:
    """Replicate ShopSimulator engine.py + goal.py self-solvability checks on a single catalog item."""
    ins = (it.get("instructions") or [{}])[0]
    goal_opts = ins.get("instruction_options") or []
    if isinstance(goal_opts, dict):
        goal_opt_vals = [str(v) for v in goal_opts.values()]
    else:
        goal_opt_vals = [str(v) for v in goal_opts]

    cust = it.get("customization_options") or {}
    clickable_vals = set()
    clickable_by_group = {}
    opt_to_price = {}
    for gname, vals in cust.items():
        if not isinstance(vals, list):
            continue
        g_norm = gname.lower()
        c_list = []
        for v in vals:
            if isinstance(v, dict) and v.get("value") is not None:
                nv = normalize_option_val(v["value"])
                c_list.append(nv)
                clickable_vals.add(nv)
                if v.get("price") is not None:
                    try:
                        opt_to_price[nv] = float(v["price"])
                    except Exception:
                        pass
        clickable_by_group[g_norm] = c_list

    # Check if every goal option is clickable AND parseable by upstream regex
    n_goal_opts = len(goal_opt_vals)
    unmatched_goal_opts = []
    bracket_blocked_goal_opts = []
    matched_goal_opt_prices = []
    for g in goal_opt_vals:
        ng = normalize_option_val(g)
        # Check exact match in clickable_vals (or substring/fuzzy match fallback)
        matched_click = None
        if ng in clickable_vals:
            matched_click = ng
        else:
            # Check substring match
            cands = [cv for cv in clickable_vals if ng in cv or cv in ng]
            if cands:
                matched_click = cands[0]
        if matched_click is None:
            unmatched_goal_opts.append(g)
        else:
            # Test upstream parse_action(f"click[{matched_click}]")
            aname, aarg = parse_action_upstream(f"click[{matched_click}]")
            if aname != "click" or aarg != matched_click:
                bracket_blocked_goal_opts.append(matched_click)
            if matched_click in opt_to_price:
                matched_goal_opt_prices.append(opt_to_price[matched_click])

    # Check attributes self-match (goal.py checks purchased_product['Attributes'] == item['attribute'])
    goal_attrs = ins.get("attributes") or []
    item_attrs = it.get("attribute") or []
    # Note: in engine.py, item['Attributes'] = item['attribute'] (list of strings),
    # and goal['attributes'] = item['instruction_attributes'] or ins['attributes']
    # Let's check exact containment
    item_attr_set = {str(a).strip().lower() for a in item_attrs}
    title_low = str(it.get("title", "")).lower()
    desc_low = str(it.get("full_description", "")).lower()
    unmatched_attrs = [
        a for a in goal_attrs
        if str(a).strip().lower() not in item_attr_set
        and str(a).strip().lower() not in title_low
        and str(a).strip().lower() not in desc_low
    ]

    # Budget check (using instruction_simple if persona else instruction)
    has_p = isinstance(it.get("user_persona"), dict) and len(it["user_persona"]) > 0
    vis_inst = ins.get("instruction_simple", "") if has_p else ins.get("instruction", "")
    full_inst = ins.get("instruction", "") or ""
    budget = parse_budget_from_instruction(vis_inst) or parse_budget_from_instruction(full_inst)
    opt_exceeds_budget = (budget is not None and any(p > budget for p in matched_goal_opt_prices))
    opt_price_divergent = (len(set(matched_goal_opt_prices)) >= 2)

    # Check single-value option group
    has_single_val_group = any(len(v) == 1 for v in clickable_by_group.values())

    # Check goal option cue sources (for persona tasks; for non-persona check explicit in full instruction)
    cue_classes = []
    if has_p:
        for g in goal_opt_vals:
            cue_classes.append(
                classify_goal_option_cue(g, ins.get("instruction_simple", ""), full_inst, it.get("user_persona"), cust)
            )
    else:
        for g in goal_opt_vals:
            opt_norm = str(g).lower().strip()
            toks = extract_core_tokens(opt_norm) or [opt_norm]
            in_full = (opt_norm in full_inst.lower()) or any(
                t in full_inst.lower() for t in toks if len(t) >= 2 or any(c.isdigit() for c in t)
            )
            cue_classes.append("explicit_in_full_instruction" if in_full else "not_literal_in_full_instruction")

    return {
        "n_goal_opts": n_goal_opts,
        "is_multi_opt": n_goal_opts >= 2,
        "n_goal_attrs": len(goal_attrs),
        "has_unmatched_goal_opt": len(unmatched_goal_opts) > 0,
        "has_bracket_blocked_goal_opt": len(bracket_blocked_goal_opts) > 0,
        "has_unmatched_attr": len(unmatched_attrs) > 0,
        "verbal_budget": budget,
        "opt_exceeds_budget": opt_exceeds_budget,
        "opt_price_divergent": opt_price_divergent,
        "has_single_val_group": has_single_val_group,
        "cue_classes": cue_classes,
        "any_underspecified": "truly_underspecified" in cue_classes,
        "any_persona_implicit": any(c.startswith("implicit_in_persona_") for c in cue_classes),
        "self_solvable_strict": (len(unmatched_goal_opts) == 0 and len(bracket_blocked_goal_opts) == 0 and len(unmatched_attrs) == 0 and bool(full_inst.strip())),
    }


def main() -> None:
    print("Loading catalog...")
    with gzip.open(CATALOG_GZ, "rt", encoding="utf-8") as f:
        catalog = json.load(f)
    by_asin = {str(it["asin"]): it for it in catalog}

    train_sp = load_manifest_ids(MANIFEST_DIR / "train_single_persona.json")
    test_sp = load_manifest_ids(MANIFEST_DIR / "test_single_persona.json")
    train_s = load_manifest_ids(MANIFEST_DIR / "train_single.json")
    test_s = load_manifest_ids(MANIFEST_DIR / "test_single.json")
    fixed128_sp = load_manifest_ids(FIXED128_SP)
    set_train_sp, set_test_sp = set(train_sp), set(test_sp)
    rem_train_18639 = sorted(set(train_s) - set_train_sp)
    rem_test_116 = sorted(set(test_s) - set_test_sp)
    rem_18755 = rem_train_18639 + rem_test_116

    # SFT frozen set
    set_sft = set()
    with open(SFT_DIR / "train.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            set_sft.add(str(rec.get("task_id", rec.get("asin"))))

    # 1. Reconcile Direct GRPO (complete Ascend log 0..49) vs SFT-init GRPO (0..49)
    def parse_full_grpo(path: Path) -> dict[str, Any]:
        events = [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]
        rollouts = [e for e in events if e.get("event") == "rollout"]
        by_u = defaultdict(list)
        for r in rollouts:
            u = r["update_index"]
            tids = r["task_ids"]
            groups = [tids[i * 8] for i in range(len(tids) // 8)]
            by_u[u].append({
                "groups": groups,
                "schedule_indices": r.get("schedule_indices"),
                "r_succ": r.get("r_succ"),
                "zero_var": r.get("zero_variance_group_fraction"),
            })
        dedup_groups = []
        dup_updates = {}
        dup_same_tasks = True
        for u in sorted(by_u.keys()):
            recs = by_u[u]
            if len(recs) > 1:
                dup_updates[u] = len(recs)
                if len({tuple(x["groups"]) for x in recs}) > 1:
                    dup_same_tasks = False
            dedup_groups.extend(recs[-1]["groups"])
        return {
            "n_rollout_events": len(rollouts),
            "n_unique_updates": len(by_u),
            "update_range": [min(by_u.keys()), max(by_u.keys())],
            "dup_updates": dup_updates,
            "dup_updates_had_identical_tasks": dup_same_tasks,
            "dedup_groups": dedup_groups,
            "n_unique_tasks": len(set(dedup_groups)),
            "overlap_sft": sum(1 for t in set(dedup_groups) if t in set_sft),
        }

    direct_full = parse_full_grpo(DIRECT_ASCEND_METRICS)
    sftinit_full = parse_full_grpo(SFTINIT_METRICS)
    grpo_full50 = {
        "direct_full50": {k: v for k, v in direct_full.items() if k != "dedup_groups"},
        "sftinit_full50": {k: v for k, v in sftinit_full.items() if k != "dedup_groups"},
        "exact_400_sequence_identical": direct_full["dedup_groups"] == sftinit_full["dedup_groups"],
        "intersection_unique": len(set(direct_full["dedup_groups"]) & set(sftinit_full["dedup_groups"])),
        "expected_sft_overlap_under_uniform": round(400 * len(set_sft) / len(set_train_sp), 2),
        "observed_sft_overlap": direct_full["overlap_sft"],
    }
    with open(OUT_DIR / "02_direct_vs_sftinit_grpo_full50.json", "w", encoding="utf-8") as f:
        json.dump(grpo_full50, f, ensure_ascii=False, indent=2)
    print("GRPO full 50 reconciliation:", json.dumps(grpo_full50, ensure_ascii=False, indent=2))

    set_grpo400 = set(sftinit_full["dedup_groups"])

    # 2. Deep anatomy of Teacher-Failed 598 from state.sqlite + attempt JSONs
    conn = sqlite3.connect(str(TEACHER_SP_DIR / "state.sqlite"))
    cur = conn.cursor()
    att_rows = cur.execute("SELECT attempt_id, task_id, status, artifact_path FROM attempts").fetchall()
    acc_tasks = {str(r[0]) for r in cur.execute("SELECT task_id FROM accepted").fetchall()}
    rs_rows = dict(cur.execute("SELECT key, value FROM run_state").fetchall())
    conn.close()

    fs_tasks = json.loads(rs_rows.get("formal_state", "{}")).get("tasks", {})
    atts_by_task = defaultdict(list)
    for aid, tid, st, apath in att_rows:
        atts_by_task[str(tid)].append((aid, st, apath))

    gate_rejected = sorted(acc_tasks - set_sft)
    teacher_failed = sorted(
        tid for tid in (set_train_sp - set_sft - set(gate_rejected))
        if (fs_tasks.get(tid, {}).get("first_attempts", 0) + fs_tasks.get(tid, {}).get("b_attempts", 0) + fs_tasks.get(tid, {}).get("post_attempts", 0)) > 0
    )
    reserve_52 = sorted(set_train_sp - set_sft - set(gate_rejected) - set(teacher_failed))
    unfrozen_664 = sorted(set_train_sp - set_sft)

    # Inspect actual attempt JSON files for the 598 teacher-failed tasks
    tf_status_counts = Counter()
    tf_last_status_counts = Counter()
    tf_attempt_count_dist = Counter()
    tf_models = Counter()
    tf_metrics = defaultdict(list)
    tf_bought_target_fail = 0
    tf_bought_nontarget_fail = 0
    tf_not_finished = 0
    tf_r_opt_lt1 = 0
    tf_r_attr_lt1 = 0
    tf_r_price_0 = 0
    tf_r_cat_lt1 = 0
    tf_parsed_n = 0

    NON_GENUINE = {
        "provider_config_error", "network_error", "rate_limit", "timeout",
        "env_error", "infra_error", "api_error", "http_error", "server_error",
        "connection_error", "interrupted",
    }

    for tid in teacher_failed:
        genuine_atts = []
        for aid, st, apath in atts_by_task.get(tid, []):
            if st not in NON_GENUINE and not str(st).endswith("_error"):
                genuine_atts.append((aid, st, apath))
                tf_status_counts[st] += 1
        tf_attempt_count_dist[len(genuine_atts)] += 1
        if genuine_atts:
            aid, st, apath = genuine_atts[-1]
            tf_last_status_counts[st] += 1
            full_ap = TEACHER_SP_DIR / apath
            if full_ap.exists():
                try:
                    art = load_json(full_ap)
                    tf_parsed_n += 1
                    tf_models[art.get("teacher_model") or art.get("model") or "unknown"] += 1
                    rm = art.get("reward_metrics") or art.get("metrics") or {}
                    for k in ("r_loose", "r_strict", "r_succ", "r_finish", "r_category", "r_attribute", "r_option", "r_price"):
                        if k in rm and rm[k] is not None:
                            tf_metrics[k].append(float(rm[k]))
                    if float(rm.get("r_finish", 0)) >= 0.5:
                        # Check if bought target asin
                        ep = art.get("episode") or {}
                        actions = ep.get("actions") or art.get("actions") or []
                        clicked_target = any(f"click[{tid}]" in str(a) for a in actions)
                        if clicked_target:
                            tf_bought_target_fail += 1
                        else:
                            tf_bought_nontarget_fail += 1
                        if float(rm.get("r_option", 1)) < 1.0:
                            tf_r_opt_lt1 += 1
                        if float(rm.get("r_attribute", 1)) < 1.0:
                            tf_r_attr_lt1 += 1
                        if float(rm.get("r_price", 1)) < 1.0:
                            tf_r_price_0 += 1
                        if float(rm.get("r_category", 1)) < 1.0:
                            tf_r_cat_lt1 += 1
                    else:
                        tf_not_finished += 1
                except Exception:
                    pass

    teacher_failed_anatomy = {
        "n_tasks": len(teacher_failed),
        "parsed_last_attempt_artifacts": tf_parsed_n,
        "genuine_attempt_count_dist": dict(tf_attempt_count_dist),
        "all_genuine_status_counts": dict(tf_status_counts),
        "last_genuine_status_counts": dict(tf_last_status_counts),
        "last_attempt_models": dict(tf_models),
        "last_attempt_mean_metrics": {k: round(statistics.mean(v), 4) for k, v in tf_metrics.items() if v},
        "terminal_breakdown_last_attempt": {
            "finished_clicked_target_but_failed": tf_bought_target_fail,
            "finished_never_clicked_target": tf_bought_nontarget_fail,
            "not_finished": tf_not_finished,
            "among_finished_r_opt_lt1": tf_r_opt_lt1,
            "among_finished_r_attr_lt1": tf_r_attr_lt1,
            "among_finished_r_price_0": tf_r_price_0,
            "among_finished_r_cat_lt1": tf_r_cat_lt1,
        },
    }
    print("\nTeacher-Failed 598 Anatomy:", json.dumps(teacher_failed_anatomy, ensure_ascii=False, indent=2))

    # 3. Uniform solvability & cue-source audit across ALL pools
    print("\nRunning solvability & cue-source audit across all 23,421 items...")
    solv_cache = {asin: check_item_solvability(it) for asin, it in by_asin.items()}

    def pool_row(name: str, asins: list[str]) -> dict[str, Any]:
        n = len(asins)
        vals = [solv_cache[a] for a in asins]
        all_cues = Counter(c for v in vals for c in v["cue_classes"])
        tot_cues = sum(all_cues.values()) or 1
        return {
            "pool": name,
            "n": n,
            "pct_multi_opt": round(100 * sum(v["is_multi_opt"] for v in vals) / n, 2),
            "n_multi_opt": sum(v["is_multi_opt"] for v in vals),
            "pct_any_underspecified": round(100 * sum(v["any_underspecified"] for v in vals) / n, 2),
            "n_any_underspecified": sum(v["any_underspecified"] for v in vals),
            "pct_any_persona_implicit": round(100 * sum(v["any_persona_implicit"] for v in vals) / n, 2),
            "pct_opt_exceeds_budget": round(100 * sum(v["opt_exceeds_budget"] for v in vals) / n, 2),
            "n_opt_exceeds_budget": sum(v["opt_exceeds_budget"] for v in vals),
            "pct_opt_price_divergent": round(100 * sum(v["opt_price_divergent"] for v in vals) / n, 2),
            "pct_bracket_blocked_goal_opt": round(100 * sum(v["has_bracket_blocked_goal_opt"] for v in vals) / n, 2),
            "n_bracket_blocked_goal_opt": sum(v["has_bracket_blocked_goal_opt"] for v in vals),
            "pct_unmatched_goal_opt": round(100 * sum(v["has_unmatched_goal_opt"] for v in vals) / n, 2),
            "pct_unmatched_attr": round(100 * sum(v["has_unmatched_attr"] for v in vals) / n, 2),
            "pct_single_val_group": round(100 * sum(v["has_single_val_group"] for v in vals) / n, 2),
            "pct_self_solvable_strict": round(100 * sum(v["self_solvable_strict"] for v in vals) / n, 2),
            "opt_cue_explicit_pct": round(100 * (all_cues["explicit_in_instruction_simple"] + all_cues["explicit_in_full_instruction"]) / tot_cues, 2),
            "opt_cue_persona_pct": round(100 * (all_cues["implicit_in_persona_size_pref"] + all_cues["implicit_in_persona_recent_keywords"] + all_cues["implicit_in_persona_other_fields"]) / tot_cues, 2),
            "opt_cue_underspec_pct": round(100 * all_cues["truly_underspecified"] / tot_cues, 2),
        }

    pool_rows = [
        pool_row("TRAIN-single_persona (3323)", train_sp),
        pool_row("  Frozen SFT (2659)", sorted(set_sft)),
        pool_row("  Unfrozen TRAIN-SP (664)", unfrozen_664),
        pool_row("    Teacher-Failed (598)", teacher_failed),
        pool_row("    Reserve (52)", reserve_52),
        pool_row("    Gate-Rejected (14)", gate_rejected),
        pool_row("  Unfrozen Never-GRPO (586)", [a for a in unfrozen_664 if a not in set_grpo400]),
        pool_row("    TF Never-GRPO (533)", [a for a in teacher_failed if a not in set_grpo400]),
        pool_row("    Reserve Never-GRPO (43)", [a for a in reserve_52 if a not in set_grpo400]),
        pool_row("  GRPO-400 (both routes)", sorted(set_grpo400)),
        pool_row("TEST-single_persona (1343)", test_sp),
        pool_row("Fixed-128 (single_persona)", fixed128_sp),
        pool_row("Rem non-persona (18755)", rem_18755),
        pool_row("  Rem TRAIN-single (18639)", rem_train_18639),
        pool_row("  Rem TEST-single (116)", rem_test_116),
    ]
    with open(OUT_DIR / "02_pool_quality_and_difficulty_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pool_rows[0].keys()))
        w.writeheader()
        w.writerows(pool_rows)

    print("\n--- POOL QUALITY & DIFFICULTY COMPARISON ---")
    for r in pool_rows:
        print(f"{r['pool']:30s} | n={r['n']:5d} | multi={r['pct_multi_opt']:5.1f}% | underspec={r['pct_any_underspecified']:5.1f}% ({r['n_any_underspecified']:3d}) | >bud={r['pct_opt_exceeds_budget']:5.1f}% | brk={r['pct_bracket_blocked_goal_opt']:4.1f}% | solv={r['pct_self_solvable_strict']:5.1f}%")

    # 4. Deep check on Fixed-128 vs TEST-1343 performance & representativeness (canonical runs)
    fixed128_check = {}
    if EPISODES_LONG.exists():
        by_exp = defaultdict(list)
        with gzip.open(EPISODES_LONG, "rt", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("canonical") in ("True", "true", "1"):
                    by_exp[(row["experiment"], row["task_set"])].append(row)
        for (exp, ts), rows in sorted(by_exp.items()):
            rsucc = statistics.mean(float(r["r_succ"]) for r in rows)
            wall = statistics.mean(float(r["wall_time_s"]) for r in rows if r.get("wall_time_s"))
            steps = statistics.mean(float(r["steps"]) for r in rows if r.get("steps"))
            fixed128_check[f"{exp}__{ts}"] = {
                "n": len(rows),
                "r_succ_pct": round(100 * rsucc, 2),
                "mean_steps": round(steps, 2),
                "mean_wall_s": round(wall, 2),
                "device": rows[0].get("device"),
            }

    # 5. Deep feasibility audit of 18,755 remaining non-persona items (Module A4)
    # 5a. Domain & Category coverage
    dom_train_sp = Counter(by_asin[a]["domain_zh"] for a in train_sp)
    dom_test_sp = Counter(by_asin[a]["domain_zh"] for a in test_sp)
    dom_rem_train = Counter(by_asin[a]["domain_zh"] for a in rem_train_18639)
    dom_rem_test = Counter(by_asin[a]["domain_zh"] for a in rem_test_116)

    cat_train_sp = set(by_asin[a]["category"] for a in train_sp)
    cat_test_sp = set(by_asin[a]["category"] for a in test_sp)
    cat_rem_train = set(by_asin[a]["category"] for a in rem_train_18639)
    cat_rem_test = set(by_asin[a]["category"] for a in rem_test_116)

    # 5b. Near-duplicate check: rem_18755 vs TRAIN-3323 & TEST-1343
    sp_titles = {by_asin[a]["title"].strip(): a for a in (train_sp + test_sp)}
    sp_instrs = {(by_asin[a]["instructions"][0].get("instruction", "") or "").strip(): a for a in (train_sp + test_sp)}
    sp_shop_cat_titles = defaultdict(list)
    for a in (train_sp + test_sp):
        it = by_asin[a]
        toks = set(re.findall(r"[\u4e00-\u9fff]{2}|[a-z0-9]{2,}", it["title"].lower()))
        sp_shop_cat_titles[(it["shop_name"], it["category"])].append((a, toks))

    exact_title_dup = 0
    exact_instr_dup = 0
    near_dup_shop_cat_jacc80 = 0
    for a in rem_18755:
        it = by_asin[a]
        t = it["title"].strip()
        ins_t = (it["instructions"][0].get("instruction", "") or "").strip()
        if t in sp_titles:
            exact_title_dup += 1
        if ins_t in sp_instrs:
            exact_instr_dup += 1
        cands = sp_shop_cat_titles.get((it["shop_name"], it["category"]))
        if cands:
            toks = set(re.findall(r"[\u4e00-\u9fff]{2}|[a-z0-9]{2,}", t.lower()))
            if toks:
                for _, ctoks in cands:
                    if ctoks and (len(toks & ctoks) / len(toks | ctoks)) >= 0.8:
                        near_dup_shop_cat_jacc80 += 1
                        break

    # 5c. Exact user_persona schema & instruction->instruction_simple compression across all 4,666 persona items
    p_top_keys = Counter()
    p_sub_keys = Counter()
    p_char_lens = []
    inst_full_lens = []
    inst_simple_lens = []
    compression_ratios = []
    for a in (train_sp + test_sp):
        it = by_asin[a]
        up = {k: v for k, v in it["user_persona"].items() if k != "用户ID"}
        p_char_lens.append(len(json.dumps(up, ensure_ascii=False)))
        for k, v in up.items():
            p_top_keys[k] += 1
            if isinstance(v, dict):
                for sk in v.keys():
                    p_sub_keys[f"{k}.{sk}"] += 1
        ins = it["instructions"][0]
        lf = len(ins.get("instruction", "") or "")
        ls = len(ins.get("instruction_simple", "") or "")
        inst_full_lens.append(lf)
        inst_simple_lens.append(ls)
        if lf > 0:
            compression_ratios.append(ls / lf)

    # 5d. Check rem_18755 item metadata lengths (to estimate LLM input/output tokens for Path 2 conversion)
    rem_inst_lens = [len((by_asin[a]["instructions"][0].get("instruction", "") or "")) for a in rem_18755]
    rem_title_lens = [len(by_asin[a]["title"] or "") for a in rem_18755]
    rem_desc_lens = [len(by_asin[a].get("full_description", "") or "") for a in rem_18755]

    # 5e. Check why 116 eval items lack user_persona (source_index range & domain distribution)
    eval_indices_with_p = [i for i, it in enumerate(catalog) if it["tag"] == "eval" and isinstance(it.get("user_persona"), dict)]
    eval_indices_no_p = [i for i, it in enumerate(catalog) if it["tag"] == "eval" and not isinstance(it.get("user_persona"), dict)]
    train_indices_with_p = [i for i, it in enumerate(catalog) if it["tag"] == "train" and isinstance(it.get("user_persona"), dict)]
    train_indices_no_p = [i for i, it in enumerate(catalog) if it["tag"] == "train" and not isinstance(it.get("user_persona"), dict)]

    # 5f. Sample 5 real single_persona items & 5 real rem_train_18639 items to inspect concretely
    sample_sp = []
    for a in test_sp[:3] + train_sp[:2]:
        it = by_asin[a]
        ins = it["instructions"][0]
        up_clean = {k: v for k, v in it["user_persona"].items() if k != "用户ID"}
        sample_sp.append({
            "asin": a,
            "domain": it["domain_zh"],
            "category": it["category"],
            "title": it["title"],
            "pricing": it["pricing"],
            "instruction": ins.get("instruction"),
            "instruction_simple": ins.get("instruction_simple"),
            "goal_options": ins.get("instruction_options"),
            "goal_attributes": ins.get("attributes"),
            "persona_keys": list(up_clean.keys()),
            "persona_recent_kw": (up_clean.get("行为特征") or {}).get("最近14天搜索关键词"),
            "persona_size_pref": (up_clean.get("商品属性偏好") or {}).get("尺码偏好"),
        })

    sample_rem = []
    for a in rem_train_18639[:5]:
        it = by_asin[a]
        ins = it["instructions"][0]
        sample_rem.append({
            "asin": a,
            "domain": it["domain_zh"],
            "category": it["category"],
            "title": it["title"],
            "pricing": it["pricing"],
            "instruction": ins.get("instruction"),
            "goal_options": ins.get("instruction_options"),
            "goal_attributes": ins.get("attributes"),
            "solvability": solv_cache[a],
        })

    # Also check deterministic rule-based conversion feasibility on 18,639 rem_train items:
    # Specifically: on how many rem_train items do goal_options appear literally in `instruction` (so a rule could potentially redact them into persona),
    # vs NOT literally in `instruction` (paraphrased/synonymized by human annotators, requiring semantic understanding / LLM)?
    rem_opt_literal_stats = Counter()
    for a in rem_train_18639:
        it = by_asin[a]
        ins = it["instructions"][0]
        full_i = (ins.get("instruction") or "").lower()
        gopts = ins.get("instruction_options") or []
        if isinstance(gopts, dict):
            gopts = list(gopts.values())
        if not gopts:
            rem_opt_literal_stats["0_opts"] += 1
            continue
        exact_hits = sum(1 for g in gopts if str(g).strip().lower() in full_i)
        if exact_hits == len(gopts):
            rem_opt_literal_stats["all_opts_exact_substring"] += 1
        elif exact_hits > 0:
            rem_opt_literal_stats["some_opts_exact_substring"] += 1
        else:
            rem_opt_literal_stats["no_opt_exact_substring"] += 1

    feasibility_out = {
        "teacher_failed_598_anatomy": teacher_failed_anatomy,
        "canonical_eval_timings": fixed128_check,
        "index_ranges_in_catalog": {
            "eval_with_persona": [min(eval_indices_with_p), max(eval_indices_with_p), len(eval_indices_with_p)],
            "eval_no_persona": [min(eval_indices_no_p), max(eval_indices_no_p), len(eval_indices_no_p)],
            "train_with_persona": [min(train_indices_with_p), max(train_indices_with_p), len(train_indices_with_p)],
            "train_no_persona": [min(train_indices_no_p), max(train_indices_no_p), len(train_indices_no_p)],
        },
        "domain_distribution": {
            "train_sp_3323": dict(dom_train_sp),
            "test_sp_1343": dict(dom_test_sp),
            "rem_train_18639": dict(dom_rem_train),
            "rem_test_116": dict(dom_rem_test),
        },
        "category_coverage": {
            "n_cat_train_sp": len(cat_train_sp),
            "n_cat_test_sp": len(cat_test_sp),
            "n_cat_rem_train": len(cat_rem_train),
            "n_cat_rem_test": len(cat_rem_test),
            "rem_train_covers_pct_of_test_sp_cats": round(100 * len(cat_rem_train & cat_test_sp) / len(cat_test_sp), 2),
            "rem_train_new_cats_not_in_sp": len(cat_rem_train - (cat_train_sp | cat_test_sp)),
        },
        "near_duplicates_rem18755_vs_sp4666": {
            "exact_title_dup": exact_title_dup,
            "exact_instruction_dup": exact_instr_dup,
            "same_shop_cat_title_jacc_ge_08": near_dup_shop_cat_jacc80,
            "pct_clean_non_dup": round(100 * (len(rem_18755) - max(exact_title_dup, near_dup_shop_cat_jacc80)) / len(rem_18755), 2),
        },
        "persona_schema_and_lengths_sp4666": {
            "top_keys": dict(p_top_keys),
            "sub_keys": dict(p_sub_keys.most_common(40)),
            "persona_json_chars_mean": round(statistics.mean(p_char_lens), 1),
            "persona_json_chars_median": round(statistics.median(p_char_lens), 1),
            "inst_full_chars_mean": round(statistics.mean(inst_full_lens), 1),
            "inst_simple_chars_mean": round(statistics.mean(inst_simple_lens), 1),
            "simple_to_full_ratio_mean": round(statistics.mean(compression_ratios), 3),
        },
        "rem_18755_text_lengths": {
            "inst_full_chars_mean": round(statistics.mean(rem_inst_lens), 1),
            "title_chars_mean": round(statistics.mean(rem_title_lens), 1),
            "desc_chars_mean": round(statistics.mean(rem_desc_lens), 1),
            "rem_opt_literal_in_full_inst": dict(rem_opt_literal_stats),
        },
        "sample_single_persona_items": sample_sp,
        "sample_remaining_single_items": sample_rem,
    }
    with open(OUT_DIR / "02_remaining_18755_feasibility_and_solvability.json", "w", encoding="utf-8") as f:
        json.dump(feasibility_out, f, ensure_ascii=False, indent=2)

    print("\n--- FEASIBILITY HIGHLIGHTS ---")
    print("Index ranges:", feasibility_out["index_ranges_in_catalog"])
    print("Category coverage:", feasibility_out["category_coverage"])
    print("Near duplicates:", feasibility_out["near_duplicates_rem18755_vs_sp4666"])
    print("Persona lengths:", {k: v for k, v in feasibility_out["persona_schema_and_lengths_sp4666"].items() if "key" not in k})
    print("Rem literal opt match:", feasibility_out["rem_18755_text_lengths"]["rem_opt_literal_in_full_inst"])


if __name__ == "__main__":
    main()
