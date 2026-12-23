#!/usr/bin/env python3
"""WP-A4d.6 (Updated with PI-authorized A4d-Step31 Epoch-1 Supplemental Dual-Seed Eval):
Complete Multi-Model Paired Evaluation Analysis, Pre-Frozen 4-Tier Verdict,
5-Model Common-267 NLL Comparison, and Representative Verbatim Casebook for Stage A4d.

Covers all 9 models / 15 formal runs (3,840 Dev-SP-256 v1.1 trajectories, 0 infra errors):
  S1 (9 models): E0-Base, E1-SFT, E1-A4a, M1-31, M2-30, M1-Final, M2-Final*, A4d-Step31, A4d-Final
  S2 (6 models): E1-SFT, E1-A4a, M1-Final, M2-Final*, A4d-Step31, A4d-Final
  *M2-Final mixed backend explicitly disclosed (S1 0..201 MLX-8bit; S1 202..255 & S2 Colab L4 FP8),
   with strict same-backend MLX-202 subset reported side-by-side.

Pre-bound formal verdict checkpoint remains `A4d-Final` (step_062); `A4d-Step31` (step_031, Epoch 1,
delta_L2=0.281105) is evaluated under identical dual-seed rules as a PI-authorized supplemental
dose-calibration diagnostic checkpoint and checked against the same 4-tier thresholds transparently.
"""
from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
WS_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl")
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts/phase2"))

from analysis.eval_v2_report import load_catalog_task_features
from stage_a4b_wp7_analyze_4models_paired import (
    bootstrap_ci,
    exact_mcnemar_p,
    load_run_behaviors,
    parse_action,
    parse_budget_from_instr,
    read_jsonl,
    summarize_behavior,
)
from stage_a4c_analyze_6models_dose import classify_terminal_outcome, count_option_oscillations

# Dynamically import exact WP-A4d.2 corrected price-noise detector
_spec_pnd = importlib.util.spec_from_file_location(
    "a4d_pnd",
    REPO_ROOT / "experiments/phase2/stage_a4d/scripts/06_build_final_approved_view_a4d_rev1.py",
)
_mod_pnd = importlib.util.module_from_spec(_spec_pnd)
assert _spec_pnd and _spec_pnd.loader
_spec_pnd.loader.exec_module(_mod_pnd)
classify_query_price_noise = _mod_pnd.classify_query_price_noise

OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a4d/analysis"
DEV_256_JSONL = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"
DEV_256_DIAG_CSV = REPO_ROOT / "experiments/phase2/dev_sp_256/profile_v1_1/per_task_diag_dev_sp_256_v1.1.csv.gz"
SMOKE_32_JSONL = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_smoke_32_v1.1.jsonl"
REP_64_MANIFEST = REPO_ROOT / "experiments/phase2/wp6_model_validation/dev_rep_64_disjoint_v1.1_manifest.json"
CATALOG_PATH = WS_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"

RUN_REGISTRY = [
    ("e0_s1", "E0-Base", "S1", 1, "mlx_q8", WS_ROOT / "phase2-dev256-v2_2-runs/e0-base-dev256-v2_2/eval"),
    ("e1_s1", "E1-SFT", "S1", 1, "mlx_q8", WS_ROOT / "phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2/eval"),
    ("a4a_s1", "E1-A4a", "S1", 1, "mlx_q8", WS_ROOT / "phase2-stage-a4a-runs/dev256_sched1_e1_a4a_v1/eval"),
    ("m1_31_s1", "M1-31", "S1", 1, "mlx_q8", WS_ROOT / "phase2-stage-a4c-runs/dev256_sched1_m1_step031/eval"),
    ("m2_30_s1", "M2-30", "S1", 1, "mlx_q8", WS_ROOT / "phase2-stage-a4c-runs/dev256_sched1_m2_step030/eval"),
    ("m1_final_s1", "M1-Final", "S1", 1, "mlx_q8", WS_ROOT / "phase2-stage-a4b-runs/dev256_sched1_m1_primary/eval"),
    ("m2_final_s1", "M2-Final", "S1", 1, "mixed_mlx202_fp8_54", WS_ROOT / "phase2-stage-a4b-runs/dev256_sched1_m2_budget_ctrl_merged/eval"),
    ("a4d_s31_s1", "A4d-Step31", "S1", 1, "mlx_q8", WS_ROOT / "phase2-stage-a4d-runs/dev256_sched1_a4d_step031/eval"),
    ("a4d_s1", "A4d-Final", "S1", 1, "mlx_q8", WS_ROOT / "phase2-stage-a4d-runs/dev256_sched1_a4d_final/eval"),
    ("e1_s2", "E1-SFT", "S2", 1001, "mlx_q8", WS_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_orig/eval"),
    ("a4a_s2", "E1-A4a", "S2", 1001, "mlx_q8", WS_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_a4a_v1/eval"),
    ("m1_final_s2", "M1-Final", "S2", 1001, "mlx_q8", WS_ROOT / "phase2-stage-a4b-runs/dev256_sched2_m1_primary/eval"),
    ("m2_final_s2", "M2-Final", "S2", 1001, "colab_l4_fp8", WS_ROOT / "phase2-stage-a4b-runs/dev256_sched2_m2_budget_ctrl/eval"),
    ("a4d_s31_s2", "A4d-Step31", "S2", 1001, "mlx_q8", WS_ROOT / "phase2-stage-a4d-runs/dev256_sched2_a4d_step031/eval"),
    ("a4d_s2", "A4d-Final", "S2", 1001, "mlx_q8", WS_ROOT / "phase2-stage-a4d-runs/dev256_sched2_a4d_final/eval"),
]

S1_KEYS = ["e0_s1", "e1_s1", "a4a_s1", "m1_31_s1", "m2_30_s1", "m1_final_s1", "m2_final_s1", "a4d_s31_s1", "a4d_s1"]
S2_KEYS = ["e1_s2", "a4a_s2", "m1_final_s2", "m2_final_s2", "a4d_s31_s2", "a4d_s2"]
DUAL_MODELS = [
    ("E1-SFT", "e1_s1", "e1_s2"),
    ("E1-A4a", "a4a_s1", "a4a_s2"),
    ("M1-Final", "m1_final_s1", "m1_final_s2"),
    ("M2-Final*", "m2_final_s1", "m2_final_s2"),
    ("A4d-Step31", "a4d_s31_s1", "a4d_s31_s2"),
    ("A4d-Final", "a4d_s1", "a4d_s2"),
]
FOUR_CLASS_ORDER = ["success", "wrong_item_purchase_failure", "target_item_purchase_failure", "non_buy_termination"]


def load_dev_diag_features() -> dict[str, dict[str, Any]]:
    out = {}
    with gzip.open(DEV_256_DIAG_CSV, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[str(row["task_id"])] = row
    return out


def load_subslice_tags() -> dict[str, set[str]]:
    smoke_tids = {str(r["task_id"]) for r in read_jsonl(SMOKE_32_JSONL)}
    rep_data = json.loads(REP_64_MANIFEST.read_text(encoding="utf-8"))
    rep_tids = set()
    if isinstance(rep_data, dict):
        for k in ("task_ids", "selected_task_ids", "tasks"):
            if k in rep_data and isinstance(rep_data[k], list):
                for x in rep_data[k]:
                    rep_tids.add(str(x["task_id"]) if isinstance(x, dict) else str(x))
    return {"smoke32": smoke_tids, "rep64": rep_tids}


def extract_extra_turn_metrics(turns: list[dict[str, Any]], tid: str, instr: str) -> dict[str, Any]:
    first_query = ""
    queries: list[str] = []
    first_p1_recalled = False
    first_p1_target_rank: int | None = None
    any_p1_recalled = False
    rewrite_improved_recall = False
    recalled_before_rewrite = False

    cur_item: str | None = None
    distinct_items: list[str] = []
    first_clicked_asin: str | None = None
    exited_wrong_item_to_list = 0
    exited_wrong_item_to_search = 0
    target_entries = 0
    target_exits = 0
    subpage_clicks = 0
    opt_osc = 0
    seen_opt_clicks: list[str] = []
    m4_alt_search = 0
    m4_same_opt = 0
    m4_raw_invalid = 0
    m4_total = 0
    m1_norm = 0
    nav_or_sub = {"buy now", "< prev", "back to search", "next >", "description", "features", "reviews"}

    for tr in turns:
        obs_post = str(tr.get("post_step_observation_sent") or tr.get("post_step_observation_raw") or "")
        act = str(tr.get("executed_action") or "").strip()
        kind, arg = parse_action(act)
        hi = str(tr.get("harness_intervention") or "none")
        ic = str(tr.get("intervention_category") or "none")
        ir = str(tr.get("intervention_reason") or "")
        if hi not in ("none", ""):
            if ic == "m1_normalize" or hi == "normalized_action":
                m1_norm += 1
            else:
                m4_total += 1
                if hi == "blocked_repeat_search" or "alternating" in ir:
                    m4_alt_search += 1
                elif hi == "blocked_repeat_option" or "same_option" in ir:
                    m4_same_opt += 1
                elif hi == "soft_invalid_recovery":
                    m4_raw_invalid += 1

        if kind == "search":
            queries.append(arg)
            if not first_query:
                first_query = arg
            cur_item = None
            seen_opt_clicks = []
            m_btn = re.search(r"可点击的按钮:\s*(\[.*?\])\s*$", obs_post, re.DOTALL)
            asins: list[str] = []
            if m_btn:
                try:
                    btns = json.loads(m_btn.group(1))
                    asins = [str(b).strip() for b in btns if re.fullmatch(r"\d{8,16}", str(b).strip())]
                except Exception:
                    pass
            recalled_now = tid in asins
            if recalled_now:
                any_p1_recalled = True
            if len(queries) == 1:
                first_p1_recalled = recalled_now
                first_p1_target_rank = (asins.index(tid) + 1) if recalled_now else None
                recalled_before_rewrite = recalled_now
            else:
                if (not recalled_before_rewrite) and recalled_now:
                    rewrite_improved_recall = True
                elif recalled_now and first_p1_target_rank is not None:
                    new_rank = asins.index(tid) + 1
                    if new_rank < first_p1_target_rank:
                        rewrite_improved_recall = True

        elif kind == "click":
            al = arg.lower()
            if re.fullmatch(r"\d{8,16}", arg):
                pre_obs = str(tr.get("policy_observation_sent") or "")
                if "Page " in pre_obs and "Total results:" in pre_obs:
                    cur_item = arg
                    seen_opt_clicks = []
                    if arg not in distinct_items:
                        distinct_items.append(arg)
                    if first_clicked_asin is None:
                        first_clicked_asin = arg
                    if arg == tid:
                        target_entries += 1
            elif al in ("features", "description", "reviews"):
                subpage_clicks += 1
            elif al == "< prev":
                pre_obs = str(tr.get("policy_observation_sent") or "")
                is_detail = ("[商品状态]" in pre_obs) or ('"buy now"' in pre_obs.lower())
                if is_detail and cur_item is not None:
                    if cur_item == tid:
                        target_exits += 1
                    else:
                        exited_wrong_item_to_list += 1
                    cur_item = None
                    seen_opt_clicks = []
            elif al == "back to search":
                pre_obs = str(tr.get("policy_observation_sent") or "")
                is_detail = ("[商品状态]" in pre_obs) or ('"buy now"' in pre_obs.lower())
                if is_detail and cur_item is not None:
                    if cur_item == tid:
                        target_exits += 1
                    else:
                        exited_wrong_item_to_search += 1
                cur_item = None
                seen_opt_clicks = []
            elif cur_item is not None and al not in nav_or_sub:
                if len(seen_opt_clicks) >= 2 and al in seen_opt_clicks[:-1] and al != seen_opt_clicks[-1]:
                    opt_osc += 1
                seen_opt_clicks.append(al)

    unique_queries = len({re.sub(r"\s+", " ", q.lower()).strip() for q in queries})
    pn_info = classify_query_price_noise(first_query, instr)
    return {
        "first_query": first_query,
        "first_search_price_noise_legacy_regex": bool(pn_info["legacy_regex_hits"]),
        "first_search_price_noise_legacy_sem": bool(pn_info["legacy_sem_hit"]),
        "first_search_price_noise_corrected_sem": bool(pn_info["is_real_price_noise"]),
        "n_searches": len(queries),
        "query_rewrites": max(0, unique_queries - 1),
        "first_p1_recalled": first_p1_recalled,
        "any_p1_recalled": any_p1_recalled,
        "rewrite_improved_recall": rewrite_improved_recall,
        "distinct_items_visited": len(distinct_items),
        "first_clicked_asin": first_clicked_asin or "",
        "first_clicked_is_target": (first_clicked_asin == tid) if first_clicked_asin else False,
        "wrong_first_click": bool(first_clicked_asin and first_clicked_asin != tid),
        "exited_wrong_item": (exited_wrong_item_to_list + exited_wrong_item_to_search) > 0,
        "exited_wrong_item_count": exited_wrong_item_to_list + exited_wrong_item_to_search,
        "target_entries": target_entries,
        "target_exits": target_exits,
        "reached_target": target_entries > 0,
        "subpage_clicks": subpage_clicks,
        "opt_osc": opt_osc,
        "m4_total": m4_total,
        "m4_alt_search": m4_alt_search,
        "m4_same_opt": m4_same_opt,
        "m4_raw_invalid": m4_raw_invalid,
        "m1_norm": m1_norm,
    }


def task_cluster_bootstrap_ci(
    task_vals: list[float],
    *,
    n_boot: int = 10000,
    seed: int = 20261222,
) -> tuple[float, float, float]:
    """Task-clustered Bootstrap 95% CI (resamples tasks with replacement)."""
    n = len(task_vals)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean_v = sum(task_vals) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += task_vals[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return (round(mean_v * 100, 2), round(lo * 100, 2), round(hi * 100, 2))


def compute_run_stats(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = len(rows)
    assert n > 0
    succ = sum(1 for r in rows if r["terminal_4class"] == "success")
    wb = sum(1 for r in rows if r["terminal_4class"] == "wrong_item_purchase_failure")
    tbf = sum(1 for r in rows if r["terminal_4class"] == "target_item_purchase_failure")
    nb = sum(1 for r in rows if r["terminal_4class"] == "non_buy_termination")
    bought = n - nb
    reached = sum(1 for r in rows if r["reached_target"])
    reached_bought = sum(1 for r in rows if r["reached_target"] and r["terminal_4class"] != "non_buy_termination")
    reached_succ = sum(1 for r in rows if r["reached_target"] and r["terminal_4class"] == "success")
    wrong_first = sum(1 for r in rows if r["wrong_first_click"])
    exited_wrong = sum(1 for r in rows if r["exited_wrong_item"])
    exited_wrong_rec_target = sum(1 for r in rows if r["exited_wrong_item"] and r["reached_target"])
    exited_wrong_succ = sum(1 for r in rows if r["exited_wrong_item"] and r["terminal_4class"] == "success")
    target_mis_exit = sum(1 for r in rows if r["target_exits"] > 0)
    target_mis_exit_fail = sum(1 for r in rows if r["target_exits"] > 0 and r["terminal_4class"] != "success")

    return {
        "label": label,
        "n": n,
        "R_succ_pct": round(succ / n * 100, 2),
        "R_succ_count": succ,
        "WrongBuy_pct": round(wb / n * 100, 2),
        "WrongBuy_count": wb,
        "TargetBuyFail_pct": round(tbf / n * 100, 2),
        "TargetBuyFail_count": tbf,
        "NonBuy_pct": round(nb / n * 100, 2),
        "NonBuy_count": nb,
        "Buy_rate_pct": round(bought / n * 100, 2),
        "P_S_given_Buy_pct": round(succ / bought * 100, 2) if bought else 0.0,
        "P_Reach_pct": round(reached / n * 100, 2),
        "P_Buy_given_Reach_pct": round(reached_bought / reached * 100, 2) if reached else 0.0,
        "P_S_given_Reach_pct": round(reached_succ / reached * 100, 2) if reached else 0.0,
        "P_S_given_Reach_and_Buy_pct": round(reached_succ / reached_bought * 100, 2) if reached_bought else 0.0,
        "first_p1_recall_pct": round(sum(1 for r in rows if r["first_p1_recalled"]) / n * 100, 2),
        "any_p1_recall_pct": round(sum(1 for r in rows if r["any_p1_recalled"]) / n * 100, 2),
        "query_rewrite_rate_pct": round(sum(1 for r in rows if r["query_rewrites"] > 0) / n * 100, 2),
        "rewrite_improved_recall_count": sum(1 for r in rows if r["rewrite_improved_recall"]),
        "turn0_price_noise_corrected_sem_pct": round(sum(1 for r in rows if r["first_search_price_noise_corrected_sem"]) / n * 100, 2),
        "turn0_price_noise_corrected_sem_count": sum(1 for r in rows if r["first_search_price_noise_corrected_sem"]),
        "turn0_price_noise_legacy_sem_pct": round(sum(1 for r in rows if r["first_search_price_noise_legacy_sem"]) / n * 100, 2),
        "turn0_price_noise_legacy_regex_pct": round(sum(1 for r in rows if r["first_search_price_noise_legacy_regex"]) / n * 100, 2),
        "wrong_first_click_pct": round(wrong_first / n * 100, 2),
        "exited_wrong_item_pct": round(exited_wrong / n * 100, 2),
        "exited_wrong_given_wrong_first_pct": round(
            sum(1 for r in rows if r["wrong_first_click"] and r["exited_wrong_item"]) / wrong_first * 100, 2
        ) if wrong_first else 0.0,
        "exited_wrong_recovery_to_target_pct": round(exited_wrong_rec_target / exited_wrong * 100, 2) if exited_wrong else 0.0,
        "exited_wrong_recovery_to_succ_pct": round(exited_wrong_succ / exited_wrong * 100, 2) if exited_wrong else 0.0,
        "target_mis_exit_count": target_mis_exit,
        "target_mis_exit_pct": round(target_mis_exit / n * 100, 2),
        "target_mis_exit_fail_count": target_mis_exit_fail,
        "subpage_clicks_total": sum(r["subpage_clicks"] for r in rows),
        "repeat_same_subpage_clicks_total": sum(r["repeat_same_subpage_clicks"] for r in rows),
        "repeat_same_subpage_clicks_per_256": round(sum(r["repeat_same_subpage_clicks"] for r in rows) * (256.0 / n), 2),
        "opt_osc_total": sum(r["opt_osc"] for r in rows),
        "m4_interventions_total": sum(r["m4_total"] for r in rows),
        "max_steps_count": sum(1 for r in rows if r["status"] == "max_steps"),
        "loop_aborted_count": sum(1 for r in rows if r["status"] == "loop_aborted"),
        "mean_steps": round(sum(r["steps"] for r in rows) / n, 3),
        "r_strict_pct": round(sum(r["r_strict"] for r in rows) / n * 100, 2),
        "r_loose_pct": round(sum(r["r_loose"] for r in rows) / n * 100, 2),
        "r_option_pct": round(sum(r["r_option"] for r in rows) / n * 100, 2),
        "r_price_pct": round(sum(r["r_price"] for r in rows) / n * 100, 2),
    }


def build_4x4_matrix(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    mat = {ca: {cb: 0 for cb in FOUR_CLASS_ORDER} for ca in FOUR_CLASS_ORDER}
    for ra, rb in zip(rows_a, rows_b):
        mat[ra["terminal_4class"]][rb["terminal_4class"]] += 1
    n = len(rows_a)
    wb_to_s = mat["wrong_item_purchase_failure"]["success"]
    s_to_nb = mat["success"]["non_buy_termination"]
    s_to_wb = mat["success"]["wrong_item_purchase_failure"]
    s_to_tbf = mat["success"]["target_item_purchase_failure"]
    tbf_to_s = mat["target_item_purchase_failure"]["success"]
    nb_to_s = mat["non_buy_termination"]["success"]
    net_gain = (wb_to_s + tbf_to_s + nb_to_s) - (s_to_nb + s_to_wb + s_to_tbf)
    return {
        "n": n,
        "matrix": mat,
        "WB_to_S": wb_to_s,
        "TBF_to_S": tbf_to_s,
        "NB_to_S": nb_to_s,
        "S_to_NB": s_to_nb,
        "S_to_WB": s_to_wb,
        "S_to_TBF": s_to_tbf,
        "net_success_delta": net_gain,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_tasks = read_jsonl(DEV_256_JSONL)
    assert len(dev_tasks) == 256
    diag_feats = load_dev_diag_features()
    sub_tags = load_subslice_tags()

    # Load catalog for load_run_behaviors
    raw_cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    cat_by_asin = {str(item["asin"]): item for item in raw_cat if isinstance(item, dict) and item.get("asin")}
    task_budgets = {str(t["task_id"]): parse_budget_from_instr(str(t.get("instruction_text") or t.get("instruction") or "")) for t in dev_tasks}
    task_instrs = {str(t["task_id"]): str(t.get("instruction_text") or t.get("instruction") or "") for t in dev_tasks}

    # Load all 13 runs cleanly
    all_runs: dict[str, dict[str, dict[str, Any]]] = {}
    all_turns_map: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for rk, mname, sched, bseed, backend, eval_dir in RUN_REGISTRY:
        assert (eval_dir / "episodes.jsonl").is_file(), f"Missing {eval_dir}/episodes.jsonl"
        ident, beh_by_tid, _ = load_run_behaviors(eval_dir, cat_by_asin, task_budgets)
        assert ident["harness"]["harness_version"] == "v2.2-v2_default", rk
        assert ident["harness"]["harness_config_sha256"] == "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9", rk
        assert ident["task_manifest_sha256"] == "48b4ca7832826e447962824097e5f9756d4286a58be4edcd70ef28edfa50b424", rk
        eps_list = read_jsonl(eval_dir / "episodes.jsonl")
        assert len(eps_list) == 256, f"{rk}: expected 256 episodes"
        for i_ep, ep_rec in enumerate(eps_list):
            assert int(ep_rec["manifest_index"]) == i_ep and int(ep_rec["episode_seed"]) == bseed + i_ep, f"{rk} idx={i_ep}"
            assert ep_rec.get("status") != "error" and not ep_rec.get("error"), f"{rk} infra error at {i_ep}"
        eps_by_tid = {str(e["task_id"]): e for e in eps_list}
        turns_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tr in read_jsonl(eval_dir / "turns.jsonl"):
            turns_by_tid[str(tr["task_id"])].append(tr)
        all_turns_map[rk] = turns_by_tid

        run_rows: dict[str, dict[str, Any]] = {}
        for idx, t in enumerate(dev_tasks):
            tid = str(t["task_id"])
            ep = eps_by_tid[tid]
            beh = beh_by_tid[tid]
            tlist = turns_by_tid[tid]
            extra = extract_extra_turn_metrics(tlist, tid, task_instrs[tid])
            t4 = classify_terminal_outcome(ep)
            rm = ep["reward_metrics"]
            eff_backend = backend
            if rk == "m2_final_s1":
                eff_backend = "mlx_q8" if idx < 202 else "colab_l4_fp8"
            run_rows[tid] = {
                "run_key": rk,
                "model_name": mname,
                "schedule": sched,
                "manifest_index": idx,
                "task_id": tid,
                "backend": eff_backend,
                "status": str(ep.get("status") or ""),
                "terminal_4class": t4,
                "r_succ": float(rm["r_succ"]),
                "r_strict": float(rm["r_strict"]),
                "r_loose": float(rm["r_loose"]),
                "r_option": float(rm["r_option"]),
                "r_price": float(rm["r_price"]),
                "steps": int(ep["steps"]),
                # Authoritative physical repeat_same_subpage_clicks from load_run_behaviors!
                "repeat_same_subpage_clicks": int(beh["repeated_same_subpage_clicks"]),
                "repeat_same_subpage_episodes": int(beh["repeated_same_subpage_clicks"] > 0),
                "failure_behavior_bucket": str(beh.get("failure_behavior_bucket") or ""),
                "purchased_asin": str((ep.get("terminal_purchase") or {}).get("purchased_asin") or ""),
                "actions": list(ep.get("actions") or []),
                **extra,
            }
        all_runs[rk] = run_rows

    # Build per-task metadata & fixed slices
    per_task_records: list[dict[str, Any]] = []
    e1_steady_win_120: list[str] = []
    e1_one_seed_72: list[str] = []
    e1_dual_fail_64: list[str] = []
    multi_opt_tids: list[str] = []
    single_opt_tids: list[str] = []

    retro_tasks = {
        str(r["task_id"]): r
        for r in json.loads(
            (REPO_ROOT / "experiments/phase2/stage_a_retrospective/capability_analysis/per_task_alignment_dev256.json").read_text(encoding="utf-8")
        )
    }

    for idx, t in enumerate(dev_tasks):
        tid = str(t["task_id"])
        rt = retro_tasks[tid]
        is_mo = bool(rt["is_multi_opt"])
        if is_mo:
            multi_opt_tids.append(tid)
        else:
            single_opt_tids.append(tid)
        has_sv = bool(rt["has_single_val_group"])
        opt_jb = bool(rt["opt_exceeds_budget"])
        e0_p = all_runs["e0_s1"][tid]["r_succ"] == 1.0
        e1_p1 = all_runs["e1_s1"][tid]["r_succ"] == 1.0
        e1_p2 = all_runs["e1_s2"][tid]["r_succ"] == 1.0
        if e0_p and e1_p1:
            d4 = "both_pass"
        elif e1_p1 and not e0_p:
            d4 = "e1_only_pass"
        elif e0_p and not e1_p1:
            d4 = "e0_only_pass"
        else:
            d4 = "both_fail"
        if e1_p1 and e1_p2:
            d3 = "e1_both_seeds_pass"
            e1_steady_win_120.append(tid)
        elif e1_p1 or e1_p2:
            d3 = "e1_one_seed_pass"
            e1_one_seed_72.append(tid)
        else:
            d3 = "e1_both_seeds_fail"
            e1_dual_fail_64.append(tid)

        per_task_records.append({
            "manifest_index": idx,
            "dev_seq": idx + 1,
            "task_id": tid,
            "domain_zh": str(rt["domain_zh"]),
            "instruction_simple": str(rt["instruction_simple"]),
            "is_multi_opt": is_mo,
            "has_single_val_group": has_sv,
            "opt_exceeds_budget": opt_jb,
            "has_explicit_budget": bool(rt["has_explicit_budget"]),
            "blind_kw0_bucket": str(rt["blind_kw0_bucket"]),
            "diff_proxy_e0_e1_s1": d4,
            "diff_proxy_e1_2seed": d3,
            "in_smoke32": tid in sub_tags["smoke32"],
            "in_rep64": tid in sub_tags["rep64"],
            "s1_8models_pass_count": sum(1 for rk in S1_KEYS if all_runs[rk][tid]["r_succ"] == 1.0),
            "models": {rk: all_runs[rk][tid] for rk, *_ in RUN_REGISTRY},
        })

    assert len(multi_opt_tids) == 62 and len(single_opt_tids) == 194
    assert len(e1_steady_win_120) == 120 and len(e1_one_seed_72) == 72 and len(e1_dual_fail_64) == 64

    # 1. Per-run stats (13 runs)
    per_run_summary = {}
    for rk, mname, sched, *_ in RUN_REGISTRY:
        rows = [all_runs[rk][str(t["task_id"])] for t in dev_tasks]
        st = compute_run_stats(rows, f"{mname} ({sched})")
        ci_m, ci_lo, ci_hi = task_cluster_bootstrap_ci([r["r_succ"] for r in rows])
        st["R_succ_ci95_pct"] = [ci_lo, ci_hi]
        per_run_summary[rk] = st

    # 2. 2-Seed Combined Matrix (5 dual-seed models)
    dual_seed_summary = {}
    for mname, rk1, rk2 in DUAL_MODELS:
        rows1 = [all_runs[rk1][str(t["task_id"])] for t in dev_tasks]
        rows2 = [all_runs[rk2][str(t["task_id"])] for t in dev_tasks]
        comb = rows1 + rows2
        st = compute_run_stats(comb, f"{mname} (2-Seed 512)")
        task_avg_succ = [(r1["r_succ"] + r2["r_succ"]) / 2.0 for r1, r2 in zip(rows1, rows2)]
        _, ci_lo, ci_hi = task_cluster_bootstrap_ci(task_avg_succ)
        both_win = sum(1 for r1, r2 in zip(rows1, rows2) if r1["r_succ"] == 1.0 and r2["r_succ"] == 1.0)
        pass_at_2 = sum(1 for r1, r2 in zip(rows1, rows2) if r1["r_succ"] == 1.0 or r2["r_succ"] == 1.0)
        only_s1 = sum(1 for r1, r2 in zip(rows1, rows2) if r1["r_succ"] == 1.0 and r2["r_succ"] == 0.0)
        only_s2 = sum(1 for r1, r2 in zip(rows1, rows2) if r1["r_succ"] == 0.0 and r2["r_succ"] == 1.0)
        both_fail = 256 - pass_at_2
        # Slices
        mo_rows = [all_runs[rk1][tid] for tid in multi_opt_tids] + [all_runs[rk2][tid] for tid in multi_opt_tids]
        so_rows = [all_runs[rk1][tid] for tid in single_opt_tids] + [all_runs[rk2][tid] for tid in single_opt_tids]
        st.update({
            "S1_R_succ_pct": per_run_summary[rk1]["R_succ_pct"],
            "S2_R_succ_pct": per_run_summary[rk2]["R_succ_pct"],
            "S1_NonBuy_pct": per_run_summary[rk1]["NonBuy_pct"],
            "S2_NonBuy_pct": per_run_summary[rk2]["NonBuy_pct"],
            "S1_WrongBuy_pct": per_run_summary[rk1]["WrongBuy_pct"],
            "S2_WrongBuy_pct": per_run_summary[rk2]["WrongBuy_pct"],
            "seed_gap_pp": round(per_run_summary[rk1]["R_succ_pct"] - per_run_summary[rk2]["R_succ_pct"], 2),
            "R_succ_ci95_pct": [ci_lo, ci_hi],
            "BothWin_count": both_win,
            "BothWin_pct": round(both_win / 256 * 100, 2),
            "PassAt2_count": pass_at_2,
            "PassAt2_pct": round(pass_at_2 / 256 * 100, 2),
            "OnlyS1_count": only_s1,
            "OnlyS2_count": only_s2,
            "BothFail_count": both_fail,
            "multi_opt_R_succ_pct": round(sum(r["r_succ"] for r in mo_rows) / len(mo_rows) * 100, 2),
            "multi_opt_S1_pct": round(sum(all_runs[rk1][tid]["r_succ"] for tid in multi_opt_tids) / 62 * 100, 2),
            "multi_opt_S2_pct": round(sum(all_runs[rk2][tid]["r_succ"] for tid in multi_opt_tids) / 62 * 100, 2),
            "single_opt_R_succ_pct": round(sum(r["r_succ"] for r in so_rows) / len(so_rows) * 100, 2),
            "single_opt_S1_pct": round(sum(all_runs[rk1][tid]["r_succ"] for tid in single_opt_tids) / 194 * 100, 2),
            "single_opt_S2_pct": round(sum(all_runs[rk2][tid]["r_succ"] for tid in single_opt_tids) / 194 * 100, 2),
            "repeat_same_subpage_clicks_mean_per_256": round(
                (per_run_summary[rk1]["repeat_same_subpage_clicks_total"] + per_run_summary[rk2]["repeat_same_subpage_clicks_total"]) / 2.0,
                2,
            ),
            "E1_steady_win_120_S1_succ": sum(1 for tid in e1_steady_win_120 if all_runs[rk1][tid]["r_succ"] == 1.0),
            "E1_steady_win_120_S2_succ": sum(1 for tid in e1_steady_win_120 if all_runs[rk2][tid]["r_succ"] == 1.0),
            "E1_steady_win_120_BothWin": sum(1 for tid in e1_steady_win_120 if all_runs[rk1][tid]["r_succ"] == 1.0 and all_runs[rk2][tid]["r_succ"] == 1.0),
            "E1_steady_win_120_to_NonBuy_S1": sum(1 for tid in e1_steady_win_120 if all_runs[rk1][tid]["terminal_4class"] == "non_buy_termination"),
            "E1_steady_win_120_to_NonBuy_S2": sum(1 for tid in e1_steady_win_120 if all_runs[rk2][tid]["terminal_4class"] == "non_buy_termination"),
            "E1_steady_win_120_to_NonBuy_any": sum(1 for tid in e1_steady_win_120 if all_runs[rk1][tid]["terminal_4class"] == "non_buy_termination" or all_runs[rk2][tid]["terminal_4class"] == "non_buy_termination"),
            "E1_dual_fail_64_S1_succ": sum(1 for tid in e1_dual_fail_64 if all_runs[rk1][tid]["r_succ"] == 1.0),
            "E1_dual_fail_64_S2_succ": sum(1 for tid in e1_dual_fail_64 if all_runs[rk2][tid]["r_succ"] == 1.0),
            "E1_dual_fail_64_BothWin": sum(1 for tid in e1_dual_fail_64 if all_runs[rk1][tid]["r_succ"] == 1.0 and all_runs[rk2][tid]["r_succ"] == 1.0),
            "E1_dual_fail_64_PassAt2": sum(1 for tid in e1_dual_fail_64 if all_runs[rk1][tid]["r_succ"] == 1.0 or all_runs[rk2][tid]["r_succ"] == 1.0),
        })
        dual_seed_summary[mname] = st

    # 3. Strict same-backend MLX-202 subset (S1 indices 0..201) for honest M2-Final comparison
    tids_202 = [str(dev_tasks[i]["task_id"]) for i in range(202)]
    mlx202_summary = {}
    for rk in S1_KEYS:
        rows_202 = [all_runs[rk][tid] for tid in tids_202]
        st_202 = compute_run_stats(rows_202, f"{rk} (MLX-202 strict)")
        _, lo, hi = task_cluster_bootstrap_ci([r["r_succ"] for r in rows_202])
        st_202["R_succ_ci95_pct"] = [lo, hi]
        mlx202_summary[rk] = st_202

    # 4. Paired Task-Clustered Bootstrap 95% CIs (A4d vs baselines)
    def paired_dual_diff(rk_new1: str, rk_new2: str, rk_ref1: str, rk_ref2: str, metric: str, tids: list[str] | None = None) -> dict[str, Any]:
        use_tids = tids or [str(t["task_id"]) for t in dev_tasks]
        diffs = []
        for tid in use_tids:
            if metric == "r_succ":
                v_new = (all_runs[rk_new1][tid]["r_succ"] + all_runs[rk_new2][tid]["r_succ"]) / 2.0
                v_ref = (all_runs[rk_ref1][tid]["r_succ"] + all_runs[rk_ref2][tid]["r_succ"]) / 2.0
            elif metric == "non_buy":
                v_new = ((all_runs[rk_new1][tid]["terminal_4class"] == "non_buy_termination") + (all_runs[rk_new2][tid]["terminal_4class"] == "non_buy_termination")) / 2.0
                v_ref = ((all_runs[rk_ref1][tid]["terminal_4class"] == "non_buy_termination") + (all_runs[rk_ref2][tid]["terminal_4class"] == "non_buy_termination")) / 2.0
            elif metric == "wrong_buy":
                v_new = ((all_runs[rk_new1][tid]["terminal_4class"] == "wrong_item_purchase_failure") + (all_runs[rk_new2][tid]["terminal_4class"] == "wrong_item_purchase_failure")) / 2.0
                v_ref = ((all_runs[rk_ref1][tid]["terminal_4class"] == "wrong_item_purchase_failure") + (all_runs[rk_ref2][tid]["terminal_4class"] == "wrong_item_purchase_failure")) / 2.0
            else:
                raise ValueError(metric)
            diffs.append(v_new - v_ref)
        mean_pp, lo_pp, hi_pp = task_cluster_bootstrap_ci(diffs)
        return {"n_tasks": len(use_tids), "diff_pp": mean_pp, "ci95_pp": [lo_pp, hi_pp], "sig_nonzero": bool(lo_pp > 0 or hi_pp < 0)}

    def paired_s1_diff(rk_new: str, rk_ref: str, tids: list[str] | None = None) -> dict[str, Any]:
        use_tids = tids or [str(t["task_id"]) for t in dev_tasks]
        diffs = [all_runs[rk_new][tid]["r_succ"] - all_runs[rk_ref][tid]["r_succ"] for tid in use_tids]
        mean_pp, lo_pp, hi_pp = task_cluster_bootstrap_ci(diffs)
        n10 = sum(1 for tid in use_tids if all_runs[rk_new][tid]["r_succ"] == 1.0 and all_runs[rk_ref][tid]["r_succ"] == 0.0)
        n01 = sum(1 for tid in use_tids if all_runs[rk_new][tid]["r_succ"] == 0.0 and all_runs[rk_ref][tid]["r_succ"] == 1.0)
        return {
            "n_tasks": len(use_tids),
            "diff_pp": mean_pp,
            "ci95_pp": [lo_pp, hi_pp],
            "sig_nonzero": bool(lo_pp > 0 or hi_pp < 0),
            "new_win_ref_fail": n10,
            "new_fail_ref_win": n01,
            "mcnemar_exact_p": round(exact_mcnemar_p(n10, n01), 6),
        }

    paired_comparisons = {
        "dual_seed_512": {
            "A4d_vs_E1": {
                "R_succ": paired_dual_diff("a4d_s1", "a4d_s2", "e1_s1", "e1_s2", "r_succ"),
                "NonBuy": paired_dual_diff("a4d_s1", "a4d_s2", "e1_s1", "e1_s2", "non_buy"),
                "WrongBuy": paired_dual_diff("a4d_s1", "a4d_s2", "e1_s1", "e1_s2", "wrong_buy"),
                "multi_opt_R_succ": paired_dual_diff("a4d_s1", "a4d_s2", "e1_s1", "e1_s2", "r_succ", multi_opt_tids),
                "single_opt_R_succ": paired_dual_diff("a4d_s1", "a4d_s2", "e1_s1", "e1_s2", "r_succ", single_opt_tids),
            },
            "A4d_vs_A4a": {
                "R_succ": paired_dual_diff("a4d_s1", "a4d_s2", "a4a_s1", "a4a_s2", "r_succ"),
                "NonBuy": paired_dual_diff("a4d_s1", "a4d_s2", "a4a_s1", "a4a_s2", "non_buy"),
                "WrongBuy": paired_dual_diff("a4d_s1", "a4d_s2", "a4a_s1", "a4a_s2", "wrong_buy"),
                "multi_opt_R_succ": paired_dual_diff("a4d_s1", "a4d_s2", "a4a_s1", "a4a_s2", "r_succ", multi_opt_tids),
                "single_opt_R_succ": paired_dual_diff("a4d_s1", "a4d_s2", "a4a_s1", "a4a_s2", "r_succ", single_opt_tids),
            },
            "A4d_vs_M1_Final": {
                "R_succ": paired_dual_diff("a4d_s1", "a4d_s2", "m1_final_s1", "m1_final_s2", "r_succ"),
                "NonBuy": paired_dual_diff("a4d_s1", "a4d_s2", "m1_final_s1", "m1_final_s2", "non_buy"),
                "WrongBuy": paired_dual_diff("a4d_s1", "a4d_s2", "m1_final_s1", "m1_final_s2", "wrong_buy"),
                "multi_opt_R_succ": paired_dual_diff("a4d_s1", "a4d_s2", "m1_final_s1", "m1_final_s2", "r_succ", multi_opt_tids),
                "single_opt_R_succ": paired_dual_diff("a4d_s1", "a4d_s2", "m1_final_s1", "m1_final_s2", "r_succ", single_opt_tids),
            },
            "A4d_vs_M2_Final_mixed": {
                "R_succ": paired_dual_diff("a4d_s1", "a4d_s2", "m2_final_s1", "m2_final_s2", "r_succ"),
                "NonBuy": paired_dual_diff("a4d_s1", "a4d_s2", "m2_final_s1", "m2_final_s2", "non_buy"),
                "WrongBuy": paired_dual_diff("a4d_s1", "a4d_s2", "m2_final_s1", "m2_final_s2", "wrong_buy"),
            },
            "A4d_Step31_vs_E1": {
                "R_succ": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "e1_s1", "e1_s2", "r_succ"),
                "NonBuy": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "e1_s1", "e1_s2", "non_buy"),
                "WrongBuy": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "e1_s1", "e1_s2", "wrong_buy"),
                "multi_opt_R_succ": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "e1_s1", "e1_s2", "r_succ", multi_opt_tids),
                "single_opt_R_succ": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "e1_s1", "e1_s2", "r_succ", single_opt_tids),
            },
            "A4d_Step31_vs_A4d_Final": {
                "R_succ": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "a4d_s1", "a4d_s2", "r_succ"),
                "NonBuy": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "a4d_s1", "a4d_s2", "non_buy"),
                "WrongBuy": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "a4d_s1", "a4d_s2", "wrong_buy"),
                "multi_opt_R_succ": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "a4d_s1", "a4d_s2", "r_succ", multi_opt_tids),
                "single_opt_R_succ": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "a4d_s1", "a4d_s2", "r_succ", single_opt_tids),
            },
            "A4d_Step31_vs_M1_Final": {
                "R_succ": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "m1_final_s1", "m1_final_s2", "r_succ"),
                "NonBuy": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "m1_final_s1", "m1_final_s2", "non_buy"),
                "WrongBuy": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "m1_final_s1", "m1_final_s2", "wrong_buy"),
                "multi_opt_R_succ": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "m1_final_s1", "m1_final_s2", "r_succ", multi_opt_tids),
                "single_opt_R_succ": paired_dual_diff("a4d_s31_s1", "a4d_s31_s2", "m1_final_s1", "m1_final_s2", "r_succ", single_opt_tids),
            },
        },
        "s1_256": {
            "A4d_vs_E0": paired_s1_diff("a4d_s1", "e0_s1"),
            "A4d_vs_E1": paired_s1_diff("a4d_s1", "e1_s1"),
            "A4d_vs_A4a": paired_s1_diff("a4d_s1", "a4a_s1"),
            "A4d_vs_M1_31": paired_s1_diff("a4d_s1", "m1_31_s1"),
            "A4d_vs_M2_30": paired_s1_diff("a4d_s1", "m2_30_s1"),
            "A4d_vs_M1_Final": paired_s1_diff("a4d_s1", "m1_final_s1"),
            "A4d_vs_M2_Final_all256": paired_s1_diff("a4d_s1", "m2_final_s1"),
            "A4d_vs_M2_Final_strict_mlx202": paired_s1_diff("a4d_s1", "m2_final_s1", tids_202),
            "A4d_Step31_vs_E1": paired_s1_diff("a4d_s31_s1", "e1_s1"),
            "A4d_Step31_vs_A4d_Final": paired_s1_diff("a4d_s31_s1", "a4d_s1"),
            "A4d_Step31_vs_M2_Final_strict_mlx202": paired_s1_diff("a4d_s31_s1", "m2_final_s1", tids_202),
        },
    }

    # 5. Fixed Difficulty & Structure Slices across all 8 models (S1 + 2-Seed where available)
    slice_defs = {
        "all_256": [str(t["task_id"]) for t in dev_tasks],
        "single_opt_194": single_opt_tids,
        "multi_opt_62": multi_opt_tids,
        "has_single_val_group_64": [r["task_id"] for r in per_task_records if r["has_single_val_group"]],
        "opt_exceeds_budget_79": [r["task_id"] for r in per_task_records if r["opt_exceeds_budget"]],
        "e0_e1_both_pass_103": [r["task_id"] for r in per_task_records if r["diff_proxy_e0_e1_s1"] == "both_pass"],
        "e1_only_pass_52": [r["task_id"] for r in per_task_records if r["diff_proxy_e0_e1_s1"] == "e1_only_pass"],
        "e0_only_pass_29": [r["task_id"] for r in per_task_records if r["diff_proxy_e0_e1_s1"] == "e0_only_pass"],
        "e0_e1_both_fail_72": [r["task_id"] for r in per_task_records if r["diff_proxy_e0_e1_s1"] == "both_fail"],
        "e1_steady_win_120": e1_steady_win_120,
        "e1_one_seed_72": e1_one_seed_72,
        "e1_dual_fail_64": e1_dual_fail_64,
        "smoke32": [r["task_id"] for r in per_task_records if r["in_smoke32"]],
        "rep64": [r["task_id"] for r in per_task_records if r["in_rep64"]],
    }
    slice_breakdown = {}
    for sname, stids in slice_defs.items():
        entry = {"n_tasks": len(stids), "s1": {}, "dual_seed": {}}
        for rk in S1_KEYS:
            rows = [all_runs[rk][tid] for tid in stids]
            entry["s1"][rk] = {
                "R_succ_pct": round(sum(r["r_succ"] for r in rows) / len(rows) * 100, 2),
                "WrongBuy_pct": round(sum(1 for r in rows if r["terminal_4class"] == "wrong_item_purchase_failure") / len(rows) * 100, 2),
                "NonBuy_pct": round(sum(1 for r in rows if r["terminal_4class"] == "non_buy_termination") / len(rows) * 100, 2),
            }
        for mname, rk1, rk2 in DUAL_MODELS:
            rows = [all_runs[rk1][tid] for tid in stids] + [all_runs[rk2][tid] for tid in stids]
            entry["dual_seed"][mname] = {
                "R_succ_pct": round(sum(r["r_succ"] for r in rows) / len(rows) * 100, 2),
                "WrongBuy_pct": round(sum(1 for r in rows if r["terminal_4class"] == "wrong_item_purchase_failure") / len(rows) * 100, 2),
                "NonBuy_pct": round(sum(1 for r in rows if r["terminal_4class"] == "non_buy_termination") / len(rows) * 100, 2),
            }
        slice_breakdown[sname] = entry

    # 6. 4x4 Transition Matrices (both 2-seed 512-traj paired and S1 256-traj paired)
    def get_dual_rows(rk1: str, rk2: str) -> list[dict[str, Any]]:
        return [all_runs[rk1][str(t["task_id"])] for t in dev_tasks] + [all_runs[rk2][str(t["task_id"])] for t in dev_tasks]

    transitions_4x4 = {
        "dual_512": {
            "E1_to_A4d": build_4x4_matrix(get_dual_rows("e1_s1", "e1_s2"), get_dual_rows("a4d_s1", "a4d_s2")),
            "E1_to_A4d_Step31": build_4x4_matrix(get_dual_rows("e1_s1", "e1_s2"), get_dual_rows("a4d_s31_s1", "a4d_s31_s2")),
            "A4d_Step31_to_A4d_Final": build_4x4_matrix(get_dual_rows("a4d_s31_s1", "a4d_s31_s2"), get_dual_rows("a4d_s1", "a4d_s2")),
            "M1_Final_to_A4d_Step31": build_4x4_matrix(get_dual_rows("m1_final_s1", "m1_final_s2"), get_dual_rows("a4d_s31_s1", "a4d_s31_s2")),
            "A4a_to_A4d": build_4x4_matrix(get_dual_rows("a4a_s1", "a4a_s2"), get_dual_rows("a4d_s1", "a4d_s2")),
            "M1_Final_to_A4d": build_4x4_matrix(get_dual_rows("m1_final_s1", "m1_final_s2"), get_dual_rows("a4d_s1", "a4d_s2")),
            "M2_Final_to_A4d": build_4x4_matrix(get_dual_rows("m2_final_s1", "m2_final_s2"), get_dual_rows("a4d_s1", "a4d_s2")),
            "E1_to_A4a": build_4x4_matrix(get_dual_rows("e1_s1", "e1_s2"), get_dual_rows("a4a_s1", "a4a_s2")),
            "E1_to_M1_Final": build_4x4_matrix(get_dual_rows("e1_s1", "e1_s2"), get_dual_rows("m1_final_s1", "m1_final_s2")),
        },
        "s1_256": {
            "E1_to_A4d": build_4x4_matrix([all_runs["e1_s1"][str(t["task_id"])] for t in dev_tasks], [all_runs["a4d_s1"][str(t["task_id"])] for t in dev_tasks]),
            "M1_31_to_A4d": build_4x4_matrix([all_runs["m1_31_s1"][str(t["task_id"])] for t in dev_tasks], [all_runs["a4d_s1"][str(t["task_id"])] for t in dev_tasks]),
            "M2_30_to_A4d": build_4x4_matrix([all_runs["m2_30_s1"][str(t["task_id"])] for t in dev_tasks], [all_runs["a4d_s1"][str(t["task_id"])] for t in dev_tasks]),
        },
    }

    # 7. PRE-FROZEN 4-TIER VERDICT ENGINE (Priority: Tier 4 -> Tier 1 -> Tier 2 -> Tier 3)
    a4d = dual_seed_summary["A4d-Final"]
    m_r_succ = a4d["R_succ_pct"]
    m_nonbuy = a4d["NonBuy_pct"]
    m_wrongbuy = a4d["WrongBuy_pct"]
    m_mo = a4d["multi_opt_R_succ_pct"]
    m_so = a4d["single_opt_R_succ_pct"]
    m_rsp = a4d["repeat_same_subpage_clicks_mean_per_256"]
    m_t0pn = a4d["turn0_price_noise_corrected_sem_pct"]
    m_sw_nb_s1 = a4d["E1_steady_win_120_to_NonBuy_S1"]
    m_sw_nb_s2 = a4d["E1_steady_win_120_to_NonBuy_S2"]
    m_sw_nb_max = max(m_sw_nb_s1, m_sw_nb_s2)
    m_df_bw = a4d["E1_dual_fail_64_BothWin"]

    t4_checks = {
        "R_succ_lt_60.0": {"value": m_r_succ, "threshold": "< 60.0%", "triggered": m_r_succ < 60.0},
        "NonBuy_gt_10.0": {"value": m_nonbuy, "threshold": "> 10.0%", "triggered": m_nonbuy > 10.0},
        "E1_steady_win_120_to_NonBuy_ge_12": {
            "value_s1": m_sw_nb_s1,
            "value_s2": m_sw_nb_s2,
            "value_max": m_sw_nb_max,
            "threshold": ">= 12 in either schedule",
            "triggered": m_sw_nb_max >= 12,
        },
    }
    tier4_triggered = any(c["triggered"] for c in t4_checks.values())

    t1_checks = {
        "R_succ_ge_62.5": {"value": m_r_succ, "threshold": ">= 62.5%", "passed": m_r_succ >= 62.5},
        "NonBuy_le_8.5": {"value": m_nonbuy, "threshold": "<= 8.5%", "passed": m_nonbuy <= 8.5},
        "WrongBuy_le_21.5": {"value": m_wrongbuy, "threshold": "<= 21.5%", "passed": m_wrongbuy <= 21.5},
        "multi_opt_R_succ_ge_50.0": {"value": m_mo, "threshold": ">= 50.0%", "passed": m_mo >= 50.0},
        "single_opt_R_succ_ge_64.0": {"value": m_so, "threshold": ">= 64.0%", "passed": m_so >= 64.0},
        "repeat_same_subpage_clicks_mean_per_256_le_45.0": {"value": m_rsp, "threshold": "<= 45.0", "passed": m_rsp <= 45.0},
        "turn0_real_price_noise_pct_le_25.0": {"value": m_t0pn, "threshold": "<= 25.0%", "passed": m_t0pn <= 25.0},
    }
    tier1_passed = (not tier4_triggered) and all(c["passed"] for c in t1_checks.values())

    t2_core = {
        "R_succ_ge_60.5": {"value": m_r_succ, "threshold": ">= 60.5%", "passed": m_r_succ >= 60.5},
        "NonBuy_le_10.0": {"value": m_nonbuy, "threshold": "<= 10.0%", "passed": m_nonbuy <= 10.0},
    }
    t2_struct = {
        "WrongBuy_le_20.5": {"value": m_wrongbuy, "threshold": "<= 20.5%", "passed": m_wrongbuy <= 20.5},
        "E1_dual_fail_64_to_BothWin_ge_6": {"value": m_df_bw, "threshold": ">= 6", "passed": m_df_bw >= 6},
        "multi_opt_R_succ_ge_50.0": {"value": m_mo, "threshold": ">= 50.0%", "passed": m_mo >= 50.0},
    }
    tier2_passed = (not tier4_triggered) and (not tier1_passed) and all(c["passed"] for c in t2_core.values()) and any(c["passed"] for c in t2_struct.values())

    if tier4_triggered:
        verdict_tier = "Tier_4_Explicit_Reject"
        verdict_zh = "第四档：明确拒绝 A4d 升格（推荐冻结 Phase I E1 作为 Stage C RL 初始策略）"
        stage_c_primary = "Frozen Phase I E1"
        stage_c_secondary = None
    elif tier1_passed:
        verdict_tier = "Tier_1_Promote_Primary_Stage_C_Init"
        verdict_zh = "第一档：推荐 A4d 作为 Stage C RL 主初始策略（保留冻结 Phase I E1 为锚点对照）"
        stage_c_primary = "E1-A4d-SurgicalClean-LowDose (A4d-Final)"
        stage_c_secondary = "Frozen Phase I E1 (Anchor Control)"
    elif tier2_passed:
        verdict_tier = "Tier_2_Retain_Secondary_RL_Init_Primary_Remains_E1"
        verdict_zh = "第二档：保留 A4d 作为 Stage C 辅助 RL 初始策略，主起点仍推荐冻结 Phase I E1"
        stage_c_primary = "Frozen Phase I E1"
        stage_c_secondary = "E1-A4d-SurgicalClean-LowDose (A4d-Final)"
    else:
        verdict_tier = "Tier_3_Do_Not_Promote_Primary_Remains_E1"
        verdict_zh = "第三档：不推荐 A4d 升格，主起点推荐冻结 Phase I E1"
        stage_c_primary = "Frozen Phase I E1"
        stage_c_secondary = None

    verdict_obj = {
        "schema_version": "stage-a4d-formal-verdict-v1",
        "contract_ref": "experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json",
        "evaluation_completeness": "COMPLETE_VALID_512_TRAJECTORIES_ZERO_INFRA_ERRORS",
        "verdict_tier": verdict_tier,
        "verdict_zh": verdict_zh,
        "recommended_stage_c_primary_init": stage_c_primary,
        "recommended_stage_c_secondary_init": stage_c_secondary,
        "tier4_checks": t4_checks,
        "tier4_triggered": tier4_triggered,
        "tier1_checks": t1_checks,
        "tier1_passed": tier1_passed,
        "tier2_core_checks": t2_core,
        "tier2_structural_checks": t2_struct,
        "tier2_passed": tier2_passed,
        "disclaimer": "Engineering decision gate applied strictly per pre-frozen contract without post-hoc modification; NOT a statistical significance claim. Stage A offline SFT closes permanently regardless of tier.",
    }

    # 8. 5-Model Common-267 NLL Comparison (E1, A4a, M1, M2, A4d)
    nll_base = json.loads((REPO_ROOT / "experiments/phase2/stage_a4b/training/nll_baselines_e1_and_a4a.json").read_text(encoding="utf-8"))
    nll_m1 = json.loads((REPO_ROOT / "experiments/phase2/stage_a4b/training/m1/nll_m1_final.json").read_text(encoding="utf-8"))
    nll_m2 = json.loads((REPO_ROOT / "experiments/phase2/stage_a4b/training/m2/nll_m2_final.json").read_text(encoding="utf-8"))
    nll_a4d = json.loads((REPO_ROOT / "experiments/phase2/stage_a4d/training/a4d_final/nll_a4d_final.json").read_text(encoding="utf-8"))
    ts_a4d = json.loads((REPO_ROOT / "experiments/phase2/stage_a4d/training/a4d_final/sft_v2_train_summary.json").read_text(encoding="utf-8"))

    def pack_nll_entry(name: str, obj: dict[str, Any], delta_l2: float, steps: int, sup_tokens_consumed: int, sum_lr: float) -> dict[str, Any]:
        ov = obj["overall"]
        sl = obj["by_slice"]
        bk = obj["by_capability_bucket"]
        return {
            "model": name,
            "steps": steps,
            "sum_lr": sum_lr,
            "lora_delta_l2": delta_l2,
            "supervised_tokens_consumed": sup_tokens_consumed,
            "overall_nll": ov["mean_nll"],
            "thought_nll": ov["thought_mean_nll"],
            "action_nll": ov["action_mean_nll"],
            "eos_nll": ov["eos_mean_nll"],
            "view3_119_nll": sl["view3_a4a_rev1_shared_119"]["mean_nll"],
            "a32_new_129_nll": sl["a32_new_additions_129_m1_only"]["mean_nll"],
            "heldout_19_nll": sl["heldout_19_unseen_all"]["mean_nll"],
            "heldout_19_action_nll": sl["heldout_19_unseen_all"]["action_mean_nll"],
            "heldout_19_eos_nll": sl["heldout_19_unseen_all"]["eos_mean_nll"],
            "buckets": {k: {"mean_nll": v["mean_nll"], "action_nll": v["action_mean_nll"]} for k, v in bk.items()},
        }

    nll_5models = [
        pack_nll_entry("E1-SFT", nll_base["e1_orig"], 0.0, 0, 0, 0.0),
        pack_nll_entry("E1-A4a", nll_base["a4a_export"], 0.3512, 30, 86298, 0.000145),
        pack_nll_entry("A4d-Final", nll_a4d["final_nll"], ts_a4d["lora_delta_l2_norm"], 62, ts_a4d["total_supervised_tokens_consumed"], ts_a4d["observed_cumulative_lr_sum"]),
        pack_nll_entry("M1-Final", nll_m1["final_nll"], 1.278358, 93, 294066, 0.00093),
        pack_nll_entry("M2-Final", nll_m2["final_nll"], 1.296041, 93, 267522, 0.00093),
    ]

    # 9. Representative Verbatim Native Trajectories (Positive, Negative, Unchanged)
    def collect_case(tid: str, category: str, note: str) -> dict[str, Any]:
        rec = {
            "category": category,
            "task_id": tid,
            "instruction": task_instrs[tid].split("\n")[0],
            "is_multi_opt": tid in multi_opt_tids,
            "note": note,
            "models": {},
        }
        for rk in ("e1_s1", "e1_s2", "m1_final_s1", "m1_final_s2", "a4d_s1", "a4d_s2"):
            r = all_runs[rk][tid]
            rec["models"][rk] = {
                "terminal_4class": r["terminal_4class"],
                "status": r["status"],
                "steps": r["steps"],
                "first_query": r["first_query"],
                "actions": r["actions"],
                "purchased_asin": r["purchased_asin"],
                "repeat_same_subpage_clicks": r["repeat_same_subpage_clicks"],
                "exited_wrong_item": r["exited_wrong_item"],
            }
        return rec

    cases: list[dict[str, Any]] = []
    # Positive 1: E1 DualFail (both WrongBuy) -> A4d BothWin!
    pos_bw = [
        tid for tid in e1_dual_fail_64
        if all_runs["a4d_s1"][tid]["r_succ"] == 1.0 and all_runs["a4d_s2"][tid]["r_succ"] == 1.0
    ]
    for tid in pos_bw[:4]:
        cases.append(collect_case(tid, "positive_e1_dualfail_to_a4d_bothwin", "E1双种子均败 → A4d双种子均胜"))

    # Positive 2: E1 WrongBuy & M1 NonBuy -> A4d Success (clean recovery without stalling)
    pos_rec = [
        str(t["task_id"]) for t in dev_tasks
        if all_runs["e1_s1"][str(t["task_id"])]["terminal_4class"] == "wrong_item_purchase_failure"
        and all_runs["m1_final_s1"][str(t["task_id"])]["terminal_4class"] == "non_buy_termination"
        and all_runs["a4d_s1"][str(t["task_id"])]["terminal_4class"] == "success"
    ]
    for tid in pos_rec[:3]:
        if tid not in {c["task_id"] for c in cases}:
            cases.append(collect_case(tid, "positive_m1_stalled_a4d_recovered", "E1错买 / M1-Final未买停滞 → A4d成功纠偏收束"))

    # Negative 1: E1 SteadyWin -> A4d NonBuy
    neg_nb = [
        tid for tid in e1_steady_win_120
        if all_runs["a4d_s1"][tid]["terminal_4class"] == "non_buy_termination"
        or all_runs["a4d_s2"][tid]["terminal_4class"] == "non_buy_termination"
    ]
    for tid in neg_nb[:3]:
        cases.append(collect_case(tid, "negative_e1_steadywin_to_a4d_nonbuy", "E1稳胜题 → A4d转为未购买停滞"))

    # Negative 2: E1 SteadyWin -> A4d WrongBuy
    neg_wb = [
        tid for tid in e1_steady_win_120
        if (all_runs["a4d_s1"][tid]["terminal_4class"] == "wrong_item_purchase_failure"
            and all_runs["a4d_s2"][tid]["terminal_4class"] == "wrong_item_purchase_failure")
    ]
    if not neg_wb:
        neg_wb = [
            tid for tid in e1_steady_win_120
            if all_runs["a4d_s1"][tid]["terminal_4class"] == "wrong_item_purchase_failure"
        ]
    for tid in neg_wb[:2]:
        if tid not in {c["task_id"] for c in cases}:
            cases.append(collect_case(tid, "negative_e1_steadywin_to_a4d_wrongbuy", "E1稳胜题 → A4d错买"))

    # Unchanged 1: E1 BothWin -> A4d BothWin (preserved clean execution)
    unc_win = [
        tid for tid in e1_steady_win_120
        if all_runs["a4d_s1"][tid]["r_succ"] == 1.0 and all_runs["a4d_s2"][tid]["r_succ"] == 1.0
        and all_runs["m1_final_s1"][tid]["terminal_4class"] == "non_buy_termination"
    ]
    for tid in unc_win[:2]:
        cases.append(collect_case(tid, "unchanged_e1_steadywin_preserved_vs_m1_backlash", "E1稳胜保持（M1曾反噬未买，A4d双种子完好保持）"))

    # Unchanged 2: Stubborn DualFail across E1, A4a, M1, A4d
    unc_fail = [
        tid for tid in e1_dual_fail_64
        if all_runs["a4d_s1"][tid]["r_succ"] == 0.0 and all_runs["a4d_s2"][tid]["r_succ"] == 0.0
        and all_runs["a4a_s1"][tid]["r_succ"] == 0.0 and all_runs["a4a_s2"][tid]["r_succ"] == 0.0
        and all_runs["m1_final_s1"][tid]["r_succ"] == 0.0 and all_runs["m1_final_s2"][tid]["r_succ"] == 0.0
    ]
    for tid in unc_fail[:2]:
        cases.append(collect_case(tid, "unchanged_stubborn_all_fail", "跨模型顽固双败题（离线SFT均未突破）"))

    # Also compute identical 4-tier gate diagnostic for PI-authorized supplemental A4d-Step31
    def eval_4tier(m_dict: dict[str, Any], role_note: str) -> dict[str, Any]:
        r_s = m_dict["R_succ_pct"]
        nb_p = m_dict["NonBuy_pct"]
        wb_p = m_dict["WrongBuy_pct"]
        mo_p = m_dict["multi_opt_R_succ_pct"]
        so_p = m_dict["single_opt_R_succ_pct"]
        rsp_m = m_dict["repeat_same_subpage_clicks_mean_per_256"]
        pn_p = m_dict["turn0_price_noise_corrected_sem_pct"]
        sw1 = m_dict["E1_steady_win_120_to_NonBuy_S1"]
        sw2 = m_dict["E1_steady_win_120_to_NonBuy_S2"]
        dfbw = m_dict["E1_dual_fail_64_BothWin"]
        c4 = {
            "R_succ_lt_60.0": {"value": r_s, "triggered": r_s < 60.0},
            "NonBuy_gt_10.0": {"value": nb_p, "triggered": nb_p > 10.0},
            "E1_steady_win_120_to_NonBuy_ge_12": {"s1": sw1, "s2": sw2, "max": max(sw1, sw2), "triggered": max(sw1, sw2) >= 12},
        }
        trig4 = any(x["triggered"] for x in c4.values())
        c1 = {
            "R_succ_ge_62.5": {"value": r_s, "passed": r_s >= 62.5},
            "NonBuy_le_8.5": {"value": nb_p, "passed": nb_p <= 8.5},
            "WrongBuy_le_21.5": {"value": wb_p, "passed": wb_p <= 21.5},
            "multi_opt_R_succ_ge_50.0": {"value": mo_p, "passed": mo_p >= 50.0},
            "single_opt_R_succ_ge_64.0": {"value": so_p, "passed": so_p >= 64.0},
            "repeat_same_subpage_clicks_mean_per_256_le_45.0": {"value": rsp_m, "passed": rsp_m <= 45.0},
            "turn0_real_price_noise_pct_le_25.0": {"value": pn_p, "passed": pn_p <= 25.0},
        }
        pass1 = (not trig4) and all(x["passed"] for x in c1.values())
        c2_core = {"R_succ_ge_60.5": {"value": r_s, "passed": r_s >= 60.5}, "NonBuy_le_10.0": {"value": nb_p, "passed": nb_p <= 10.0}}
        c2_st = {"WrongBuy_le_20.5": {"value": wb_p, "passed": wb_p <= 20.5}, "E1_dual_fail_64_to_BothWin_ge_6": {"value": dfbw, "passed": dfbw >= 6}, "multi_opt_R_succ_ge_50.0": {"value": mo_p, "passed": mo_p >= 50.0}}
        pass2 = (not trig4) and (not pass1) and all(x["passed"] for x in c2_core.values()) and any(x["passed"] for x in c2_st.values())
        tier = "Tier_4_Explicit_Reject" if trig4 else ("Tier_1_Promote_Primary_Stage_C_Init" if pass1 else ("Tier_2_Retain_Secondary_RL_Init_Primary_Remains_E1" if pass2 else "Tier_3_Do_Not_Promote_Primary_Remains_E1"))
        return {"role": role_note, "tier": tier, "tier4_triggered": trig4, "tier4_checks": c4, "tier1_passed": pass1, "tier1_checks": c1, "tier2_passed": pass2, "tier2_core": c2_core, "tier2_struct": c2_st}

    verdict_obj["supplemental_a4d_step031_diagnostic_gate_check"] = eval_4tier(
        dual_seed_summary["A4d-Step31"],
        "PI-authorized supplemental mid-training dose-calibration checkpoint (Epoch 1, step_031, delta_L2=0.281105); does not alter pre-bound formal contract checkpoint A4d-Final (step_062).",
    )

    # Save structured outputs
    full_report = {
        "schema_version": "stage-a4d-full-analysis-v2",
        "total_models": 9,
        "total_runs": 15,
        "total_trajectories": 15 * 256,
        "verdict": verdict_obj,
        "dual_seed_summary": dual_seed_summary,
        "per_run_summary": per_run_summary,
        "strict_mlx202_summary": mlx202_summary,
        "paired_comparisons": paired_comparisons,
        "slice_breakdown": slice_breakdown,
        "transitions_4x4": transitions_4x4,
        "nll_5models_common267": nll_5models,
        "representative_cases": cases,
        "stubborn_dualfail_all_4_mlx_models_count": len(unc_fail),
    }

    (OUT_DIR / "stage_a4d_full_analysis.json").write_text(json.dumps(full_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "per_task_alignment_dev256_8models_13runs.json").write_text(json.dumps(per_task_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "stage_a4d_verdict.json").write_text(json.dumps(verdict_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Also write flat CSV matrix for easy spreadsheet inspection
    csv_cols = [
        "label", "n", "R_succ_pct", "WrongBuy_pct", "TargetBuyFail_pct", "NonBuy_pct",
        "Buy_rate_pct", "P_S_given_Buy_pct", "P_Reach_pct", "P_S_given_Reach_pct",
        "first_p1_recall_pct", "query_rewrite_rate_pct",
        "turn0_price_noise_corrected_sem_pct", "turn0_price_noise_legacy_sem_pct",
        "exited_wrong_item_pct", "exited_wrong_recovery_to_target_pct",
        "target_mis_exit_count", "repeat_same_subpage_clicks_per_256",
        "opt_osc_total", "m4_interventions_total", "mean_steps",
    ]
    with (OUT_DIR / "unified_capability_matrix_8models_13runs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for mname, *_ in DUAL_MODELS:
            w.writerow({k: dual_seed_summary[mname].get(k) for k in csv_cols})
        for rk, *_ in RUN_REGISTRY:
            w.writerow({k: per_run_summary[rk].get(k) for k in csv_cols})

    # Print executive summary to stdout
    print("=" * 80)
    print(f"PRE-FROZEN 4-TIER VERDICT: {verdict_tier}")
    print(f"  {verdict_zh}")
    print("=" * 80)
    print("\n--- 2-SEED 512-TRAJECTORY COMPARISON (6 DUAL-SEED MODELS) ---")
    for mname in ("E1-SFT", "E1-A4a", "A4d-Step31", "A4d-Final", "M1-Final", "M2-Final*"):
        d = dual_seed_summary[mname]
        print(
            f"{mname:10s} | R_succ={d['R_succ_pct']:5.2f}% (S1 {d['S1_R_succ_pct']:5.2f} / S2 {d['S2_R_succ_pct']:5.2f}, CI {d['R_succ_ci95_pct']}) "
            f"| BothWin={d['BothWin_count']:3d} Pass@2={d['PassAt2_count']:3d} "
            f"| WB={d['WrongBuy_pct']:5.2f}% TBF={d['TargetBuyFail_pct']:4.2f}% NB={d['NonBuy_pct']:5.2f}% "
            f"| MO={d['multi_opt_R_succ_pct']:5.2f}% SO={d['single_opt_R_succ_pct']:5.2f}% "
            f"| rsp/256={d['repeat_same_subpage_clicks_mean_per_256']:5.1f} T0PN={d['turn0_price_noise_corrected_sem_pct']:5.2f}% "
            f"| E1SW->NB(S1/S2)={d['E1_steady_win_120_to_NonBuy_S1']}/{d['E1_steady_win_120_to_NonBuy_S2']} E1DF->BW={d['E1_dual_fail_64_BothWin']}"
        )

    print("\n--- SUPPLEMENTAL A4d-Step31 DIAGNOSTIC 4-TIER GATE CHECK ---")
    s31_g = verdict_obj["supplemental_a4d_step031_diagnostic_gate_check"]
    print(f"  A4d-Step31 Diagnostic Tier: {s31_g['tier']}")
    for k, v in s31_g["tier1_checks"].items():
        print(f"    {k:48s}: {v['value']} -> {'PASS' if v['passed'] else 'FAIL'}")

    print("\n--- TIER 1 GATE CHECKS ---")
    for k, v in t1_checks.items():
        print(f"  {k:48s}: {v['value']} ({v['threshold']}) -> {'PASS' if v['passed'] else 'FAIL'}")
    print("\n--- TIER 4 GATE CHECKS ---")
    for k, v in t4_checks.items():
        print(f"  {k:48s}: {v} -> {'TRIGGERED' if v['triggered'] else 'CLEAR'}")
    print("\n--- PAIRED 2-SEED BOOTSTRAP 95% CIs ---")
    for comp, mets in paired_comparisons["dual_seed_512"].items():
        print(f"  {comp}:")
        for mn, mv in mets.items():
            print(f"    {mn:18s}: {mv['diff_pp']:+6.2f} pp  95% CI {mv['ci95_pp']}  sig={mv['sig_nonzero']}")
    print("\n--- 5-MODEL COMMON-267 NLL ---")
    for x in nll_5models:
        print(
            f"  {x['model']:10s} | steps={x['steps']:2d} dL2={x['lora_delta_l2']:.4f} "
            f"| All={x['overall_nll']:.4f} V3-119={x['view3_119_nll']:.4f} A32-129={x['a32_new_129_nll']:.4f} HO-19={x['heldout_19_nll']:.4f} "
            f"| Act={x['action_nll']:.4f} EOS={x['eos_nll']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
