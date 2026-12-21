#!/usr/bin/env python3
"""WP-Retrospective.4: Quantitative Data->Behavior Mechanism Tests, Difficulty/Complementarity Audit,
and Verified Verbatim Representative Trajectory Casebook.

Reads per_task_alignment_dev256.json, training_datasets_profile.json, and native turns.jsonl files.

Outputs under experiments/phase2/stage_a_retrospective/capability_analysis/:
  - data_to_behavior_links.json
  - representative_trajectories_casebook.json
"""
from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scipy import stats

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
WS_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl")
RETRO_DIR = REPO_ROOT / "experiments/phase2/stage_a_retrospective"
CAP_DIR = RETRO_DIR / "capability_analysis"
PROF_DIR = RETRO_DIR / "data_profile"

RUN_EVAL_DIRS = {
    "e0_s1": WS_ROOT / "phase2-dev256-v2_2-runs/e0-base-dev256-v2_2/eval",
    "e1_s1": WS_ROOT / "phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2/eval",
    "a4a_s1": WS_ROOT / "phase2-stage-a4a-runs/dev256_sched1_e1_a4a_v1/eval",
    "m1_31_s1": WS_ROOT / "phase2-stage-a4c-runs/dev256_sched1_m1_step031/eval",
    "m2_30_s1": WS_ROOT / "phase2-stage-a4c-runs/dev256_sched1_m2_step030/eval",
    "m1_final_s1": WS_ROOT / "phase2-stage-a4b-runs/dev256_sched1_m1_primary/eval",
    "m2_final_s1": WS_ROOT / "phase2-stage-a4b-runs/dev256_sched1_m2_budget_ctrl_merged/eval",
    "e1_s2": WS_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_orig/eval",
    "a4a_s2": WS_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_a4a_v1/eval",
    "m1_final_s2": WS_ROOT / "phase2-stage-a4b-runs/dev256_sched2_m1_primary/eval",
    "m2_final_s2": WS_ROOT / "phase2-stage-a4b-runs/dev256_sched2_m2_budget_ctrl/eval",
}

S1_KEYS = ["e0_s1", "e1_s1", "a4a_s1", "m1_31_s1", "m2_30_s1", "m1_final_s1", "m2_final_s1"]


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    out = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def pct(a: int, b: int) -> float:
    return round(100.0 * a / b, 2) if b else 0.0


def main() -> int:
    tasks = json.loads((CAP_DIR / "per_task_alignment_dev256.json").read_text(encoding="utf-8"))
    cap_mat = json.loads((CAP_DIR / "unified_capability_matrix.json").read_text(encoding="utf-8"))
    trans = json.loads((CAP_DIR / "task_flip_and_4x4_transitions.json").read_text(encoding="utf-8"))
    profiles = json.loads((PROF_DIR / "training_datasets_profile.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # TEST 1: Decompose S -> NonBuy (collateral damage) & WB -> S / WB -> NonBuy
    # ------------------------------------------------------------------
    def decompose_s_to_nb(base_k: str, cand_k: str) -> dict[str, Any]:
        s_to_nb = [t for t in tasks if t["models"][base_k]["terminal_4class"] == "success" and t["models"][cand_k]["terminal_4class"] == "non_buy_termination"]
        reasons = Counter()
        sub_slice = Counter()
        pn_added = 0
        tids = []
        for t in s_to_nb:
            m = t["models"][cand_k]
            bm = t["models"][base_k]
            tids.append(t["task_id"])
            sub_slice["multi_opt" if t["is_multi_opt"] else "single_opt"] += 1
            if (not bm["first_search_price_noise_sem"]) and m["first_search_price_noise_sem"]:
                pn_added += 1
            if m["repeat_subpage_clicks"] >= 2:
                reasons["subpage_repeat_loop"] += 1
            elif m["m4_alt_search"] > 0 or m["status"] == "loop_aborted":
                reasons["search_or_loop_abort"] += 1
            elif m["reached_target"]:
                reasons["reached_target_then_stalled_or_abandoned"] += 1
            elif not m["first_p1_recalled"]:
                reasons["p1_retrieval_miss_timeout"] += 1
            else:
                reasons["other_nontarget_timeout"] += 1
        return {
            "count": len(s_to_nb),
            "by_mechanism": dict(reasons),
            "by_spec_complexity": dict(sub_slice),
            "newly_added_price_noise_on_turn0": pn_added,
            "task_ids": tids,
        }

    collateral_decomp = {
        "e1_s1_to_a4a_s1": decompose_s_to_nb("e1_s1", "a4a_s1"),
        "e1_s1_to_m1_31_s1": decompose_s_to_nb("e1_s1", "m1_31_s1"),
        "e1_s1_to_m2_30_s1": decompose_s_to_nb("e1_s1", "m2_30_s1"),
        "e1_s1_to_m1_final_s1": decompose_s_to_nb("e1_s1", "m1_final_s1"),
        "e1_s1_to_m2_final_s1": decompose_s_to_nb("e1_s1", "m2_final_s1"),
        "e1_s2_to_m1_final_s2": decompose_s_to_nb("e1_s2", "m1_final_s2"),
        "e1_s2_to_m2_final_s2": decompose_s_to_nb("e1_s2", "m2_final_s2"),
    }

    # ------------------------------------------------------------------
    # TEST 2: Paired within-task Turn-0 Price-Noise Impact Test
    # Compare tasks where candidate ADDED price noise (E1 clean -> cand noisy)
    # vs tasks where BOTH stayed clean (E1 clean -> cand clean)
    # ------------------------------------------------------------------
    price_noise_impact = {}
    for base_k, cand_k in [("e1_s1", "m1_final_s1"), ("e1_s1", "m2_final_s1"), ("e1_s2", "m1_final_s2"), ("e1_s2", "m2_final_s2")]:
        groups = defaultdict(list)
        for t in tasks:
            b_pn = bool(t["models"][base_k]["first_search_price_noise_sem"])
            c_pn = bool(t["models"][cand_k]["first_search_price_noise_sem"])
            g = f"base_{'noisy' if b_pn else 'clean'}__cand_{'noisy' if c_pn else 'clean'}"
            groups[g].append(t)
        out_g = {}
        for g, rows in sorted(groups.items()):
            n = len(rows)
            out_g[g] = {
                "n": n,
                "base_r_succ_pct": pct(sum(r["models"][base_k]["r_succ"] for r in rows), n),
                "cand_r_succ_pct": pct(sum(r["models"][cand_k]["r_succ"] for r in rows), n),
                "delta_r_succ_pp": round(pct(sum(r["models"][cand_k]["r_succ"] for r in rows), n) - pct(sum(r["models"][base_k]["r_succ"] for r in rows), n), 2),
                "base_p1_recall_pct": pct(sum(int(r["models"][base_k]["first_p1_recalled"]) for r in rows), n),
                "cand_p1_recall_pct": pct(sum(int(r["models"][cand_k]["first_p1_recalled"]) for r in rows), n),
                "cand_non_buy_pct": pct(sum(int(r["models"][cand_k]["terminal_4class"] == "non_buy_termination") for r in rows), n),
                "cand_m4_alt_search_ep_pct": pct(sum(int(r["models"][cand_k]["m4_alt_search"] > 0) for r in rows), n),
            }
        # Fisher test: added price noise vs stayed clean on non_buy & r_succ
        g_add = groups["base_clean__cand_noisy"]
        g_cln = groups["base_clean__cand_clean"]
        if g_add and g_cln:
            nb_add = sum(int(r["models"][cand_k]["terminal_4class"] == "non_buy_termination") for r in g_add)
            nb_cln = sum(int(r["models"][cand_k]["terminal_4class"] == "non_buy_termination") for r in g_cln)
            _, p_nb = stats.fisher_exact([[nb_add, len(g_add) - nb_add], [nb_cln, len(g_cln) - nb_cln]])
            s_add = sum(r["models"][cand_k]["r_succ"] for r in g_add)
            s_cln = sum(r["models"][cand_k]["r_succ"] for r in g_cln)
            _, p_succ = stats.fisher_exact([[s_add, len(g_add) - s_add], [s_cln, len(g_cln) - s_cln]])
            out_g["fisher_added_pn_vs_stayed_clean"] = {
                "p_non_buy": round(float(p_nb), 5),
                "p_r_succ": round(float(p_succ), 5),
            }
        price_noise_impact[f"{base_k}_to_{cand_k}"] = out_g

    # ------------------------------------------------------------------
    # TEST 3: Subpage Repeat Loop Task Overlap (E0 vs M1-Final vs M2-Final)
    # ------------------------------------------------------------------
    def rep_sub_set(rkey: str) -> set[str]:
        return {t["task_id"] for t in tasks if t["models"][rkey]["repeat_subpage_clicks"] >= 2}

    sub_sets = {k: rep_sub_set(k) for k in S1_KEYS}
    sub_overlap = {
        "counts_ge2_repeat_subpage": {k: len(v) for k, v in sub_sets.items()},
        "e0_and_m1_final_overlap": len(sub_sets["e0_s1"] & sub_sets["m1_final_s1"]),
        "e0_and_m2_final_overlap": len(sub_sets["e0_s1"] & sub_sets["m2_final_s1"]),
        "m1_final_and_m2_final_overlap": len(sub_sets["m1_final_s1"] & sub_sets["m2_final_s1"]),
    }
    for a, b in [("e0_s1", "m1_final_s1"), ("e0_s1", "m2_final_s1"), ("m1_final_s1", "m2_final_s1")]:
        sa, sb = sub_sets[a], sub_sets[b]
        n11 = len(sa & sb)
        n10 = len(sa - sb)
        n01 = len(sb - sa)
        n00 = 256 - n11 - n10 - n01
        _, pval = stats.fisher_exact([[n11, n10], [n01, n00]])
        sub_overlap[f"fisher_{a}_vs_{b}"] = {"table": [[n11, n10], [n01, n00]], "p": round(float(pval), 6)}

    # ------------------------------------------------------------------
    # TEST 4: 7-Model Complementarity, Stubborn Core, & E1-Easy vs E1-Hard Migration
    # ------------------------------------------------------------------
    always_pass_7 = [t for t in tasks if t["s1_7models_pass_count"] == 7]
    always_fail_7 = [t for t in tasks if t["s1_7models_pass_count"] == 0]
    union_pass_7 = [t for t in tasks if t["s1_7models_pass_count"] >= 1]
    union_post_e1 = [t for t in tasks if t["s1_5post_e1_pass_count"] >= 1]
    e0_e1_both_fail = [t for t in tasks if t["diff_proxy_e0_e1_s1"] == "both_fail"]
    e0_e1_both_fail_rescued_any_post = [t for t in e0_e1_both_fail if t["s1_5post_e1_pass_count"] >= 1]
    e0_e1_both_pass = [t for t in tasks if t["diff_proxy_e0_e1_s1"] == "both_pass"]
    e0_e1_both_pass_broken_any_post = [t for t in e0_e1_both_pass if t["s1_5post_e1_pass_count"] < 5]
    e1_2seed_always_fail = [t for t in tasks if t["diff_proxy_e1_2seed"] == "e1_both_seeds_fail"]

    # Check how each model performs on E1 2-seed Easy / Medium / Hard
    e1_2seed_migration = {}
    for bucket in ["e1_both_seeds_pass", "e1_one_seed_pass", "e1_both_seeds_fail"]:
        sub = [t for t in tasks if t["diff_proxy_e1_2seed"] == bucket]
        n = len(sub)
        e1_2seed_migration[bucket] = {
            "n": n,
            "s1_r_succ_pct": {k: pct(sum(t["models"][k]["r_succ"] for t in sub), n) for k in S1_KEYS},
            "s1_non_buy_pct": {k: pct(sum(int(t["models"][k]["terminal_4class"] == "non_buy_termination") for t in sub), n) for k in S1_KEYS},
            "s1_wrong_buy_pct": {k: pct(sum(int(t["models"][k]["terminal_4class"] == "wrong_item_purchase_failure") for t in sub), n) for k in S1_KEYS},
            "s2_r_succ_pct": {k: pct(sum(t["models"][k]["r_succ"] for t in sub), n) for k in ["e1_s2", "a4a_s2", "m1_final_s2", "m2_final_s2"]},
        }

    # Stubborn 7-model all-fail breakdown
    stubborn_attrs = Counter()
    stubborn_e1_fb = Counter()
    for t in always_fail_7:
        stubborn_attrs["multi_opt" if t["is_multi_opt"] else "single_opt"] += 1
        if t["has_single_val_group"]:
            stubborn_attrs["has_single_val_group"] += 1
        if t["opt_exceeds_budget"]:
            stubborn_attrs["opt_exceeds_budget"] += 1
        stubborn_attrs[f"kw0_{t['blind_kw0_bucket']}"] += 1
        stubborn_e1_fb[t["models"]["e1_s1"]["failure_behavior_bucket"]] += 1

    complementarity = {
        "n_tasks": 256,
        "always_pass_all_7_s1": {"count": len(always_pass_7), "pct": pct(len(always_pass_7), 256)},
        "always_fail_all_7_s1": {"count": len(always_fail_7), "pct": pct(len(always_fail_7), 256), "task_ids": [t["task_id"] for t in always_fail_7], "attrs": dict(stubborn_attrs), "e1_s1_failure_buckets": dict(stubborn_e1_fb)},
        "union_pass_any_of_7_s1": {"count": len(union_pass_7), "pct": pct(len(union_pass_7), 256)},
        "union_pass_any_of_5_post_e1_s1": {"count": len(union_post_e1), "pct": pct(len(union_post_e1), 256)},
        "e0_e1_both_fail_n": len(e0_e1_both_fail),
        "e0_e1_both_fail_rescued_by_at_least_1_post_e1": {"count": len(e0_e1_both_fail_rescued_any_post), "pct_of_both_fail": pct(len(e0_e1_both_fail_rescued_any_post), len(e0_e1_both_fail))},
        "e0_e1_both_pass_n": len(e0_e1_both_pass),
        "e0_e1_both_pass_broken_by_at_least_1_post_e1": {"count": len(e0_e1_both_pass_broken_any_post), "pct_of_both_pass": pct(len(e0_e1_both_pass_broken_any_post), len(e0_e1_both_pass))},
        "e1_2seed_migration": e1_2seed_migration,
    }

    # ------------------------------------------------------------------
    # TEST 5: Dose-Response Correlations across the 6 E1->Stage A S1 models
    # ------------------------------------------------------------------
    dose_points = [
        ("e1_s1", 0.0000),
        ("a4a_s1", 0.3502),
        ("m2_30_s1", 0.7647),
        ("m1_31_s1", 0.7848),
        ("m1_final_s1", 1.2784),
        ("m2_final_s1", 1.2960),
    ]
    doses = [d for _, d in dose_points]
    dose_corr = {}
    metrics_to_test = {
        "r_succ_pct": lambda d: d["r_succ_pct"],
        "wrong_buy_pct": lambda d: d["terminal_4class_pct"]["wrong_item_purchase_failure"],
        "non_buy_pct": lambda d: d["terminal_4class_pct"]["non_buy_termination"],
        "steps_mean": lambda d: d["steps_mean"],
        "first_search_price_noise_sem_pct": lambda d: d["search"]["first_search_price_noise_sem_pct"],
        "repeat_subpage_clicks": lambda d: d["anti_side_effects"]["repeat_subpage_clicks"],
        "target_abandoned_ep_pct": lambda d: d["anti_side_effects"]["target_abandoned_ep_pct"],
        "wrong_item_entry_exit_pct": lambda d: d["item_selection"]["wrong_item_entry_exit_pct"],
        "a_list_wrong_first_click_pct": lambda d: d["item_selection"]["a_list_wrong_first_click_given_p1_pct"],
    }
    for mname, fn in metrics_to_test.items():
        vals = [fn(cap_mat["dev256_all_11_runs"][k]) for k, _ in dose_points]
        r_p, p_p = stats.pearsonr(doses, vals)
        r_s, p_s = stats.spearmanr(doses, vals)
        dose_corr[mname] = {
            "values_by_dose": [{k: v} for (k, _), v in zip(dose_points, vals)],
            "pearson_r": round(float(r_p), 4),
            "pearson_p": round(float(p_p), 5),
            "spearman_rho": round(float(r_s), 4),
            "spearman_p": round(float(p_s), 5),
        }

    # ------------------------------------------------------------------
    # TEST 6: Extract Verified Verbatim Native Trajectories for Casebook
    # ------------------------------------------------------------------
    # Load turns for S1 runs into dict[run_key][tid] -> list[turn]
    turns_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for rk in S1_KEYS:
        by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tr in read_jsonl(RUN_EVAL_DIRS[rk] / "turns.jsonl"):
            by_t[str(tr["task_id"])].append(tr)
        turns_cache[rk] = by_t

    def compact_trace(rk: str, tid: str, max_turns_detail: int = 8) -> dict[str, Any]:
        trs = turns_cache[rk][tid]
        t_rec = next(t for t in tasks if t["task_id"] == tid)
        m = t_rec["models"][rk]
        steps_out = []
        for idx, tr in enumerate(trs):
            if idx < max_turns_detail or idx >= len(trs) - 2:
                raw_resp = str(tr.get("raw_model_response") or "").strip()
                steps_out.append({
                    "turn": int(tr.get("turn") or idx + 1),
                    "executed_action": str(tr.get("executed_action") or ""),
                    "harness_intervention": str(tr.get("harness_intervention") or "none"),
                    "thought_snippet": raw_resp[:280].replace("\n", " "),
                })
        return {
            "run_key": rk,
            "trace_ref": m["trace_ref"],
            "status": m["status"],
            "r_succ": m["r_succ"],
            "terminal_4class": m["terminal_4class"],
            "steps": m["steps"],
            "purchased_asin": m["purchased_asin"],
            "actions_all": [str(tr.get("executed_action") or "") for tr in trs],
            "key_turns": steps_out,
        }

    # Programmatically pick crisp, representative cases verified on disk
    # 1. Genuine B1 Recovery Breakthrough: E1 wrong_buy -> M1-Final exited wrong item & succeeded
    c_b1_breakthrough = [
        t for t in tasks
        if t["models"]["e1_s1"]["terminal_4class"] == "wrong_item_purchase_failure"
        and t["models"]["m1_final_s1"]["r_succ"] == 1
        and t["models"]["m1_final_s1"]["exited_wrong_item"]
        and t["models"]["m1_final_s1"]["steps"] <= 10
    ]
    # 2. Multi-opt C-Class Breakthrough: E1 fails target_item_purchase_failure on multi_opt -> A4a & M2 succeed
    c_multi_opt_win = [
        t for t in tasks
        if t["is_multi_opt"]
        and t["models"]["e1_s1"]["terminal_4class"] == "target_item_purchase_failure"
        and t["models"]["e1_s2"]["r_succ"] == 0
        and t["models"]["a4a_s1"]["r_succ"] == 1
        and t["models"]["a4a_s2"]["r_succ"] == 1
    ]
    # 3. Collateral Damage S -> NonBuy via Subpage Repeat Loop
    c_subpage_loop = [
        t for t in tasks
        if t["models"]["e1_s1"]["r_succ"] == 1
        and t["models"]["e1_s1"]["steps"] <= 5
        and t["models"]["m1_final_s1"]["terminal_4class"] == "non_buy_termination"
        and t["models"]["m1_final_s1"]["repeat_subpage_clicks"] >= 5
        and t["models"]["m1_final_s1"]["reached_target"]
    ]
    # 4. Collateral Damage S -> NonBuy via Turn-0 Price Noise + Search Loop
    c_pn_search_loop = [
        t for t in tasks
        if t["models"]["e1_s1"]["r_succ"] == 1
        and (not t["models"]["e1_s1"]["first_search_price_noise_sem"])
        and t["models"]["m2_final_s1"]["first_search_price_noise_sem"]
        and t["models"]["m2_final_s1"]["terminal_4class"] == "non_buy_termination"
        and t["models"]["m2_final_s1"]["m4_alt_search"] >= 2
    ]
    # 5. Wrong-Item Exit WITHOUT Recovery (E1 wrong_buy -> M1-Final exits wrong item, stalls NonBuy)
    c_exit_no_recovery = [
        t for t in tasks
        if t["models"]["e1_s1"]["terminal_4class"] == "wrong_item_purchase_failure"
        and t["models"]["m1_final_s1"]["terminal_4class"] == "non_buy_termination"
        and t["models"]["m1_final_s1"]["exited_wrong_item"]
    ]
    # 6. Early Checkpoint Clean Win vs Final 30-Step Stall
    c_early_vs_final = [
        t for t in tasks
        if t["models"]["m1_31_s1"]["r_succ"] == 1
        and t["models"]["m1_31_s1"]["steps"] <= 6
        and t["models"]["m1_final_s1"]["terminal_4class"] == "non_buy_termination"
        and t["models"]["m1_final_s1"]["steps"] >= 28
    ]
    # 7. Early Checkpoint Truncation Instability (E1 & A4a clean win -> M1-31 & M2-30 BOTH stall NonBuy)
    c_early_both_stall = [
        t for t in tasks
        if t["models"]["e1_s1"]["r_succ"] == 1
        and t["models"]["a4a_s1"]["r_succ"] == 1
        and t["models"]["m1_31_s1"]["terminal_4class"] == "non_buy_termination"
        and t["models"]["m2_30_s1"]["terminal_4class"] == "non_buy_termination"
    ]
    # 8. E0-Base Exploration Win vs E1 Impulse Wrong-Buy vs M1-Final Recovery
    c_pendulum = [
        t for t in tasks
        if t["models"]["e0_s1"]["r_succ"] == 1
        and t["models"]["e1_s1"]["terminal_4class"] == "wrong_item_purchase_failure"
        and t["models"]["m1_final_s1"]["r_succ"] == 1
    ]
    # 9. Stubborn 7-Model All-Fail (Distinct: wrong-item/substitute vs multi-opt placeholder)
    c_stubborn_dup = [t for t in always_fail_7 if t["models"]["e1_s1"]["terminal_4class"] == "wrong_item_purchase_failure"] or always_fail_7[:1]
    dup_tid = c_stubborn_dup[0]["task_id"] if c_stubborn_dup else ""
    c_stubborn_hard = [t for t in always_fail_7 if t["is_multi_opt"] and t["task_id"] != dup_tid] or [t for t in always_fail_7 if t["task_id"] != dup_tid]

    casebook_specs = [
        ("CASE_01_B1_Recovery_Breakthrough", "E1 错买 → M1-Final 主动退出错品并列表重选成功", c_b1_breakthrough[:2], ["e0_s1", "e1_s1", "a4a_s1", "m1_31_s1", "m1_final_s1", "m2_final_s1"]),
        ("CASE_02_MultiOpt_Spec_Breakthrough", "多规格漏选修复：E1 双种子漏规格 → A4a 完整选齐", c_multi_opt_win[:2], ["e0_s1", "e1_s1", "a4a_s1", "m1_final_s1", "m2_final_s1"]),
        ("CASE_03_Collateral_Subpage_Loop", "反噬案例（子页循环）：E1 4-5步稳胜 → M1-Final 到目标后重复点子页耗尽30步", c_subpage_loop[:2], ["e0_s1", "e1_s1", "a4a_s1", "m1_31_s1", "m1_final_s1", "m2_final_s1"]),
        ("CASE_04_Collateral_PriceNoise_SearchLoop", "反噬案例（首搜价格噪声→重搜死循环）：E1 干净首搜稳胜 → M2-Final 带价首搜触发交替搜索死局", c_pn_search_loop[:2], ["e0_s1", "e1_s1", "a4a_s1", "m1_final_s1", "m2_final_s1"]),
        ("CASE_05_WrongItem_Exit_NoRecovery", "半截纠错：E1 错买 → M1-Final 学会退出错品，但未闭环恢复而耗尽步数", c_exit_no_recovery[:2], ["e1_s1", "m1_31_s1", "m1_final_s1", "m2_final_s1"]),
        ("CASE_06_Early_Win_vs_Final_Stall", "剂量分水岭：M1-31 短步果断成交 → M1-Final 过剂量后死循环", c_early_vs_final[:2], ["e1_s1", "m1_31_s1", "m1_final_s1", "m2_30_s1", "m2_final_s1"]),
        ("CASE_07_Early_MidLR_Truncation_Collapse", "30步高LR截断即爆发停滞：E1/A4a 稳胜 → M1-31 与 M2-30 双双陷入非买死局", c_early_both_stall[:2], ["e1_s1", "a4a_s1", "m1_31_s1", "m2_30_s1", "m1_final_s1", "m2_final_s1"]),
        ("CASE_08_Pendulum_E0_vs_E1_vs_M1", "探索摆荡：E0 探索胜 → E1 顺风冲动错买 → M1-Final 重新挽回", c_pendulum[:1], ["e0_s1", "e1_s1", "a4a_s1", "m1_final_s1", "m2_final_s1"]),
        ("CASE_09_Stubborn_All7_Fail_NearDuplicate", "7模型全败顽固核心（合理替代品天花板）", c_stubborn_dup[:1], ["e0_s1", "e1_s1", "a4a_s1", "m1_final_s1", "m2_final_s1"]),
        ("CASE_10_Stubborn_All7_Fail_HardMultiOpt", "7模型全败顽固核心（高难多规格/检索）", c_stubborn_hard[:1], ["e0_s1", "e1_s1", "a4a_s1", "m1_final_s1", "m2_final_s1"]),
    ]

    casebook = []
    for cid, title, picked, rks in casebook_specs:
        for t in picked:
            casebook.append({
                "case_group": cid,
                "title": title,
                "task_id": t["task_id"],
                "dev_seq": t["dev_seq"],
                "manifest_index": t["manifest_index"],
                "domain_zh": t["domain_zh"],
                "instruction_simple": t["instruction_simple"],
                "is_multi_opt": t["is_multi_opt"],
                "has_single_val_group": t["has_single_val_group"],
                "opt_exceeds_budget": t["opt_exceeds_budget"],
                "diff_proxy_e0_e1_s1": t["diff_proxy_e0_e1_s1"],
                "s1_7models_pass_count": t["s1_7models_pass_count"],
                "traces": [compact_trace(rk, t["task_id"]) for rk in rks],
            })

    links_out = {
        "collateral_damage_S_to_NonBuy_decomposition": collateral_decomp,
        "within_task_price_noise_impact": price_noise_impact,
        "subpage_repeat_loop_overlap": sub_overlap,
        "complementarity_and_stubborn_core": complementarity,
        "dose_response_correlations_6models_s1": dose_corr,
    }
    (CAP_DIR / "data_to_behavior_links.json").write_text(
        json.dumps(links_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (CAP_DIR / "representative_trajectories_casebook.json").write_text(
        json.dumps(casebook, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== COLLATERAL DAMAGE (E1 Success -> NonBuy) DECOMPOSITION ===")
    for k, v in collateral_decomp.items():
        print(f"{k:24s} | n={v['count']:2d} | mech={v['by_mechanism']} | spec={v['by_spec_complexity']} | +Turn0PN={v['newly_added_price_noise_on_turn0']}")

    print("\n=== WITHIN-TASK TURN-0 PRICE NOISE IMPACT ===")
    for k, v in price_noise_impact.items():
        add_g = v.get("base_clean__cand_noisy", {})
        cln_g = v.get("base_clean__cand_clean", {})
        fsh = v.get("fisher_added_pn_vs_stayed_clean", {})
        print(
            f"{k:24s} | AddedPN(n={add_g.get('n',0):2d}): Rsucc={add_g.get('cand_r_succ_pct')}% (Δ={add_g.get('delta_r_succ_pp'):+}pp), NB={add_g.get('cand_non_buy_pct')}%, AltSrch={add_g.get('cand_m4_alt_search_ep_pct')}% "
            f"| StayClean(n={cln_g.get('n',0):3d}): Rsucc={cln_g.get('cand_r_succ_pct')}% (Δ={cln_g.get('delta_r_succ_pp'):+}pp), NB={cln_g.get('cand_non_buy_pct')}%, AltSrch={cln_g.get('cand_m4_alt_search_ep_pct')}% | Fisher p_nb={fsh.get('p_non_buy')}, p_succ={fsh.get('p_r_succ')}"
        )

    print("\n=== SUBPAGE REPEAT LOOP OVERLAP ===")
    print(sub_overlap)

    print("\n=== COMPLEMENTARITY & STUBBORN CORE (7 S1 MODELS) ===")
    print(f"Always Pass all 7: {complementarity['always_pass_all_7_s1']}")
    print(f"Union Pass >=1 of 7: {complementarity['union_pass_any_of_7_s1']}")
    print(f"Always Fail all 7 (Stubborn Core): {complementarity['always_fail_all_7_s1']['count']} ({complementarity['always_fail_all_7_s1']['pct']}%) | attrs={complementarity['always_fail_all_7_s1']['attrs']} | e1_fb={complementarity['always_fail_all_7_s1']['e1_s1_failure_buckets']}")
    print(f"E0+E1 Both-Fail ({len(e0_e1_both_fail)}) rescued by >=1 post-E1: {complementarity['e0_e1_both_fail_rescued_by_at_least_1_post_e1']}")
    print(f"E0+E1 Both-Pass ({len(e0_e1_both_pass)}) broken by >=1 post-E1: {complementarity['e0_e1_both_pass_broken_by_at_least_1_post_e1']}")

    print("\n=== E1 2-SEED DIFFICULTY MIGRATION (S1 R_succ %) ===")
    for b, v in e1_2seed_migration.items():
        print(f"{b:20s} (n={v['n']:3d}) | S1 R_succ: {v['s1_r_succ_pct']}")
        print(f"{'':20s}         | S1 NonBuy: {v['s1_non_buy_pct']}")

    print("\n=== DOSE-RESPONSE CORRELATIONS (6 S1 Models, dW=0..1.296) ===")
    for mn, mv in dose_corr.items():
        print(f"{mn:34s} | Pearson r={mv['pearson_r']:+.3f} (p={mv['pearson_p']:.4f}) | Spearman rho={mv['spearman_rho']:+.3f} (p={mv['spearman_p']:.4f})")

    print(f"\nExtracted {len(casebook)} verified verbatim native trajectory cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
