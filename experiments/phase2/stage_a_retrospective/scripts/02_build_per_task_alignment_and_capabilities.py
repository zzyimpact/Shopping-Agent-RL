#!/usr/bin/env python3
"""WP-Retrospective.3, .5, .6: Unified Per-Task Multi-Model Alignment (7 Models / 11 Runs / 2,816 Trajectories),
4x4 Outcome Transition Matrices, Difficulty & Slice Breakdowns, and Phase I Read-Only Historical Alignment.

Strictly read-only over archived native evaluation outputs. Does NOT modify any frozen files or access holdouts.

Outputs under experiments/phase2/stage_a_retrospective/capability_analysis/:
  - per_task_alignment_dev256.csv
  - per_task_alignment_dev256.json
  - unified_capability_matrix.json
  - unified_capability_matrix.csv
  - task_flip_and_4x4_transitions.json
  - task_flip_and_4x4_transitions.csv
  - difficulty_and_slice_breakdown.json
  - difficulty_and_slice_breakdown.csv
  - per_task_alignment_phase1_test1343_summary.json
"""
from __future__ import annotations

import csv
import gzip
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

OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a_retrospective/capability_analysis"
DEV_256_JSONL = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"
DEV_256_DIAG_CSV = REPO_ROOT / "experiments/phase2/dev_sp_256/profile_v1_1/per_task_diag_dev_sp_256_v1.1.csv.gz"
SMOKE_32_JSONL = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_smoke_32_v1.1.jsonl"
REP_64_MANIFEST = REPO_ROOT / "experiments/phase2/wp6_model_validation/dev_rep_64_disjoint_v1.1_manifest.json"
CATALOG_PATH = WS_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"
PHASE1_PAIRED_GZ = REPO_ROOT / "experiments/results/phase1_final/analysis/paired_long.csv.gz"

PRICE_NOISE_RE = re.compile(
    r"(\d+\s*元|元以内|元左右|元以下|左右|以内|\d+[-~至到]\d+元?|预算|块钱|￥|¥)"
)
FALSE_POS_UNIT_RE = re.compile(
    r"\d+[-~至到]\d+\s*(kg|g|ml|l|cm|mm|m|寸|码|岁|斤|克|毫|升|米|瓦|w|v|a|hz|pcs|件|片|支|颗|粒|包|袋|盒|瓶|套)",
    re.IGNORECASE,
)

# All 11 legitimate Dev-SP-256 v1.1 runs (7 models on S1 + 4 models on S2)
RUN_REGISTRY = [
    ("e0_s1", "E0-Base", "S1", 1, "mlx_q8", WS_ROOT / "phase2-dev256-v2_2-runs/e0-base-dev256-v2_2/eval"),
    ("e1_s1", "E1-SFT", "S1", 1, "mlx_q8", WS_ROOT / "phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2/eval"),
    ("a4a_s1", "E1-A4a", "S1", 1, "mlx_q8", WS_ROOT / "phase2-stage-a4a-runs/dev256_sched1_e1_a4a_v1/eval"),
    ("m1_31_s1", "M1-31", "S1", 1, "mlx_q8", WS_ROOT / "phase2-stage-a4c-runs/dev256_sched1_m1_step031/eval"),
    ("m2_30_s1", "M2-30", "S1", 1, "mlx_q8", WS_ROOT / "phase2-stage-a4c-runs/dev256_sched1_m2_step030/eval"),
    ("m1_final_s1", "M1-Final", "S1", 1, "mlx_q8", WS_ROOT / "phase2-stage-a4b-runs/dev256_sched1_m1_primary/eval"),
    ("m2_final_s1", "M2-Final", "S1", 1, "mixed_mlx202_fp8_54", WS_ROOT / "phase2-stage-a4b-runs/dev256_sched1_m2_budget_ctrl_merged/eval"),
    ("e1_s2", "E1-SFT", "S2", 1001, "mlx_q8", WS_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_orig/eval"),
    ("a4a_s2", "E1-A4a", "S2", 1001, "mlx_q8", WS_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_a4a_v1/eval"),
    ("m1_final_s2", "M1-Final", "S2", 1001, "mlx_q8", WS_ROOT / "phase2-stage-a4b-runs/dev256_sched2_m1_primary/eval"),
    ("m2_final_s2", "M2-Final", "S2", 1001, "colab_l4_fp8", WS_ROOT / "phase2-stage-a4b-runs/dev256_sched2_m2_budget_ctrl/eval"),
]

S1_KEYS = ["e0_s1", "e1_s1", "a4a_s1", "m1_31_s1", "m2_30_s1", "m1_final_s1", "m2_final_s1"]
S2_KEYS = ["e1_s2", "a4a_s2", "m1_final_s2", "m2_final_s2"]
FOUR_CLASS_ORDER = ["success", "wrong_item_purchase_failure", "target_item_purchase_failure", "non_buy_termination"]


def sem_price_noise(q: str) -> tuple[bool, bool]:
    s = str(q or "")
    rh = bool(PRICE_NOISE_RE.search(s))
    if not rh:
        return False, False
    sh = bool(PRICE_NOISE_RE.search(FALSE_POS_UNIT_RE.sub("", s)))
    return True, sh


def load_dev_diag_features() -> dict[str, dict[str, Any]]:
    out = {}
    with gzip.open(DEV_256_DIAG_CSV, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[str(row["task_id"])] = row
    return out


def load_subslice_tags() -> dict[str, str]:
    smoke_tids = {str(r["task_id"]) for r in read_jsonl(SMOKE_32_JSONL)}
    rep_data = json.loads(REP_64_MANIFEST.read_text(encoding="utf-8"))
    rep_tids = set()
    if isinstance(rep_data, dict):
        for k in ("task_ids", "selected_task_ids", "tasks"):
            if k in rep_data and isinstance(rep_data[k], list):
                for x in rep_data[k]:
                    rep_tids.add(str(x["task_id"]) if isinstance(x, dict) else str(x))
    return {"smoke32": smoke_tids, "rep64": rep_tids}


def extract_extra_turn_metrics(
    turns: list[dict[str, Any]],
    tid: str,
) -> dict[str, Any]:
    """Compute fine-grained per-episode behavioral indicators directly from native turns.jsonl."""
    first_query = ""
    queries: list[str] = []
    first_p1_recalled = False
    first_p1_target_rank: int | None = None
    any_p1_recalled = False
    rewrite_improved_recall = False
    seen_p1_before_rewrite = False
    recalled_before_rewrite = False

    cur_item: str | None = None
    distinct_items: list[str] = []
    first_clicked_asin: str | None = None
    exited_wrong_item_to_list = 0
    exited_wrong_item_to_search = 0
    target_entries = 0
    target_exits = 0
    subpage_clicks = 0
    subpage_pairs_seen: Counter[tuple[str, str]] = Counter()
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
        if hi != "none" and hi != "":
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
            # Check post-step search list for target ASIN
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
                seen_p1_before_rewrite = True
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
                # Check if previous page was search list (using tracker or obs)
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
                if cur_item:
                    subpage_pairs_seen[(cur_item, al)] += 1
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

    repeat_subpage = sum(max(0, c - 1) for c in subpage_pairs_seen.values())
    unique_queries = len({re.sub(r"\s+", " ", q.lower()).strip() for q in queries})
    pn_reg, pn_sem = sem_price_noise(first_query)

    return {
        "first_query": first_query,
        "first_search_len_chars": len(first_query),
        "first_search_price_noise_regex": pn_reg,
        "first_search_price_noise_sem": pn_sem,
        "n_searches": len(queries),
        "n_unique_queries": unique_queries,
        "query_rewrites": max(0, unique_queries - 1),
        "first_p1_recalled": first_p1_recalled,
        "first_p1_target_rank": first_p1_target_rank,
        "any_p1_recalled": any_p1_recalled,
        "rewrite_improved_recall": rewrite_improved_recall,
        "distinct_items_visited": len(distinct_items),
        "first_clicked_asin": first_clicked_asin or "",
        "first_clicked_is_target": (first_clicked_asin == tid) if first_clicked_asin else False,
        "wrong_first_click": bool(first_clicked_asin and first_clicked_asin != tid),
        "exited_wrong_item": (exited_wrong_item_to_list + exited_wrong_item_to_search) > 0,
        "exited_wrong_item_to_list": exited_wrong_item_to_list,
        "exited_wrong_item_to_search": exited_wrong_item_to_search,
        "reached_target": tid in distinct_items,
        "target_entries": target_entries,
        "target_exits": target_exits,
        "subpage_clicks": subpage_clicks,
        "repeat_subpage_clicks": repeat_subpage,
        "opt_oscillations": opt_osc,
        "m1_norm": m1_norm,
        "m4_alt_search": m4_alt_search,
        "m4_same_opt": m4_same_opt,
        "m4_raw_invalid": m4_raw_invalid,
        "m4_total": m4_total,
    }


def classify_failure_behavior_bucket(ep: dict[str, Any], ext: dict[str, Any], term4: str) -> str:
    """Post-hoc exploratory failure behavior taxonomy (strictly mutually exclusive)."""
    if term4 == "success":
        return "0_success"
    if term4 == "target_item_purchase_failure":
        return "4_target_reached_spec_or_price_fail"
    if term4 == "non_buy_termination":
        if ext["reached_target"]:
            return "5_target_reached_abandoned_or_loop"
        if not ext["any_p1_recalled"]:
            return "1_retrieval_miss"
        return "6_no_progress_loop_or_timeout_nontarget"
    # wrong_item_purchase_failure
    if ext["reached_target"]:
        return "5_target_reached_abandoned_or_loop"
    if not ext["any_p1_recalled"]:
        return "1_retrieval_miss"
    if ext["exited_wrong_item"]:
        return "3_wrong_item_exited_no_recovery"
    return "2_list_select_wrong_no_exit"


def compute_4x4_matrix(
    eps_a: list[dict[str, Any]],
    eps_b: list[dict[str, Any]],
    indices: list[int],
) -> dict[str, Any]:
    mat = {r: {c: 0 for c in FOUR_CLASS_ORDER} for r in FOUR_CLASS_ORDER}
    bin_ss = bin_sf = bin_fs = bin_ff = 0
    diffs = []
    for i in indices:
        ta = classify_terminal_outcome(eps_a[i])
        tb = classify_terminal_outcome(eps_b[i])
        mat[ta][tb] += 1
        sa = 1 if ta == "success" else 0
        sb = 1 if tb == "success" else 0
        if sa == 1 and sb == 1:
            bin_ss += 1
        elif sa == 1 and sb == 0:
            bin_sf += 1
        elif sa == 0 and sb == 1:
            bin_fs += 1
        else:
            bin_ff += 1
        diffs.append((sb - sa) * 100.0)
    n = len(indices)
    lo, hi = bootstrap_ci(diffs, n_boot=10000, seed=20261221) if diffs else (0.0, 0.0)
    return {
        "n_tasks": n,
        "base_r_succ_pct": round(100.0 * (bin_ss + bin_sf) / n, 2),
        "cand_r_succ_pct": round(100.0 * (bin_ss + bin_fs) / n, 2),
        "delta_pp": round(100.0 * (bin_fs - bin_sf) / n, 2),
        "paired_bootstrap_95_ci_pp": [round(lo, 2), round(hi, 2)],
        "mcnemar_exact_p": round(exact_mcnemar_p(bin_sf, bin_fs), 6),
        "binary_2x2": {"S_to_S": bin_ss, "S_to_F": bin_sf, "F_to_S": bin_fs, "F_to_F": bin_ff, "net_gain": bin_fs - bin_sf, "flip_rate_pct": round(100.0 * (bin_sf + bin_fs) / n, 2)},
        "matrix_4x4": mat,
    }


def analyze_phase1_historical(dev_tids: set[str]) -> dict[str, Any]:
    """Read-only summary of Phase I Milestone-TEST-1343 archived results (strictly separated from Dev-SP-256)."""
    rows = []
    with gzip.open(PHASE1_PAIRED_GZ, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    test_tids = {str(r["task_id"]) for r in rows}
    overlap = len(dev_tids & test_tids)
    assert overlap == 0, f"GOVERNANCE VIOLATION: Dev-SP-256 overlaps Milestone-TEST-1343 by {overlap} tasks!"
    assert len(rows) == 1343, f"Expected 1343 rows in Phase I paired_long.csv.gz, got {len(rows)}"

    p1_models = ["E0", "SFT-25", "SFT-50", "E1", "E2", "E3"]
    summary = {}
    for m in p1_models:
        n = len(rows)
        succ = sum(1 for r in rows if float(r.get(f"{m}__r_succ") or 0.0) >= 1.0)
        fin = sum(1 for r in rows if float(r.get(f"{m}__r_finish") or 0.0) >= 1.0)
        strict = sum(float(r.get(f"{m}__r_strict") or 0.0) for r in rows) / n
        steps = sum(float(r.get(f"{m}__steps") or 0.0) for r in rows) / n
        clicked_tgt = sum(1 for r in rows if str(r.get(f"{m}__clicked_target") or "").lower() == "true")
        statuses = Counter(str(r.get(f"{m}__status") or "") for r in rows)
        summary[m] = {
            "n_tasks": n,
            "r_succ_count": succ,
            "r_succ_pct": round(100.0 * succ / n, 2),
            "r_strict_pct": round(100.0 * strict, 2),
            "r_finish_pct": round(100.0 * fin / n, 2),
            "clicked_target_pct": round(100.0 * clicked_tgt / n, 2),
            "mean_steps": round(steps, 2),
            "status_counts": dict(statuses),
        }

    e0_e1_quad = {
        "n_common": 1343,
        "both_win": sum(1 for r in rows if float(r["E0__r_succ"]) >= 1.0 and float(r["E1__r_succ"]) >= 1.0),
        "only_e1": sum(1 for r in rows if float(r["E0__r_succ"]) < 1.0 and float(r["E1__r_succ"]) >= 1.0),
        "only_e0": sum(1 for r in rows if float(r["E0__r_succ"]) >= 1.0 and float(r["E1__r_succ"]) < 1.0),
        "both_fail": sum(1 for r in rows if float(r["E0__r_succ"]) < 1.0 and float(r["E1__r_succ"]) < 1.0),
    }

    return {
        "note": "Read-only historical Phase I Milestone-TEST-1343 (Harness V1, CUDA/Ascend BF16). Strictly disjoint from Phase II Dev-SP-256 v1.1.",
        "unique_test_tasks": len(test_tids),
        "overlap_with_dev_sp_256": overlap,
        "models": summary,
        "e0_vs_e1_1343_quadrants": e0_e1_quad,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading Dev-SP-256 v1.1 manifest, Catalog-Fine, and diagnostic profile...")
    manifest_rows = read_jsonl(DEV_256_JSONL)
    assert len(manifest_rows) == 256
    manifest_tids = [str(r["task_id"]) for r in manifest_rows]
    dev_tids_set = set(manifest_tids)

    cat_raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    cat_by_asin = {str(x["asin"]): x for x in cat_raw} if isinstance(cat_raw, list) else {str(k): v for k, v in cat_raw.items()}
    cat_feats = load_catalog_task_features(CATALOG_PATH)
    dev_diag = load_dev_diag_features()
    subslice_tags = load_subslice_tags()

    budgets_by_tid: dict[str, tuple[float | None, bool]] = {}
    task_meta: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(manifest_rows):
        tid = str(r["task_id"])
        cf = cat_feats.get(tid) or {}
        dg = dev_diag.get(tid) or {}
        instr = str(r.get("instruction_simple") or "")
        b_val, is_hard = parse_budget_from_instr(instr)
        budgets_by_tid[tid] = (b_val, is_hard)

        kw0_rank_raw = dg.get("rank_blind_kw0")
        try:
            kw0_rank = int(float(kw0_rank_raw)) if kw0_rank_raw not in (None, "", "None", "nan") else -1
        except Exception:
            kw0_rank = -1
        if kw0_rank == 1:
            kw0_bucket = "rank_1"
        elif 2 <= kw0_rank <= 5:
            kw0_bucket = "rank_2_to_5"
        elif 6 <= kw0_rank <= 20:
            kw0_bucket = "rank_6_to_20"
        else:
            kw0_bucket = "not_in_top20"

        if tid in subslice_tags["smoke32"]:
            sub_origin = "Smoke-32"
        elif tid in subslice_tags["rep64"]:
            sub_origin = "Dev-Rep-64"
        else:
            sub_origin = "Remaining-160"

        task_meta[tid] = {
            "manifest_index": idx,
            "dev_seq": str(r.get("dev_seq") or f"D{idx+1:03d}"),
            "task_id": tid,
            "source_task_id": str(r.get("source_task_id") or tid),
            "derived_role": str(r.get("derived_role") or "dev_sp_256"),
            "dataset_version": str(r.get("dataset_version") or "dev_sp_256_v1.1"),
            "sub_slice_origin": sub_origin,
            "domain_zh": str(r.get("domain_zh") or cf.get("domain_zh") or "unknown"),
            "category": str(r.get("category") or cf.get("category") or "unknown"),
            "instruction_simple": instr,
            "n_opt_groups": int(cf.get("n_opt_groups") or 0),
            "n_goal_opts": int(cf.get("n_goal_opts") or 0),
            "is_multi_opt": int(cf.get("n_opt_groups") or 0) >= 2,
            "has_single_val_group": bool(cf.get("has_single_val_group")),
            "opt_exceeds_budget": bool(cf.get("opt_exceeds_budget")),
            "opt_exceeds_budget_p1_aligned": bool(cf.get("opt_exceeds_budget_p1_aligned")),
            "has_explicit_budget": b_val is not None,
            "is_hard_budget": bool(is_hard),
            "budget_value": b_val,
            "has_implicit_persona_opt": str(dg.get("any_persona_only_opt", "")).lower() == "true",
            "blind_kw0_rank": kw0_rank,
            "blind_kw0_bucket": kw0_bucket,
        }

    # Load all 11 runs
    run_eps: dict[str, list[dict[str, Any]]] = {}
    run_beh_maps: dict[str, dict[str, Any]] = {}
    run_extra_maps: dict[str, dict[str, dict[str, Any]]] = {}
    run_idents: dict[str, dict[str, Any]] = {}
    run_osc: dict[str, dict[str, Any]] = {}
    run_info: dict[str, dict[str, Any]] = {}

    for rkey, mlabel, sched, base_seed, backend, edir in RUN_REGISTRY:
        print(f"Loading {rkey:12s} ({mlabel:8s} {sched}) from {edir}...")
        eps = read_jsonl(edir / "episodes.jsonl")
        assert len(eps) == 256, f"{rkey}: expected 256, got {len(eps)}"
        for idx, ep in enumerate(eps):
            assert int(ep["manifest_index"]) == idx
            assert str(ep["task_id"]) == manifest_tids[idx]
            assert int(ep["episode_seed"]) == base_seed + idx
            assert ep.get("status") != "error" and not ep.get("error")
        ident, beh_map, _ = load_run_behaviors(edir, cat_by_asin, budgets_by_tid)
        # Verify harness & manifest contract
        assert ident["harness"]["harness_version"] == "v2.2-v2_default", rkey
        assert ident["harness"]["harness_config_sha256"] == "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9", rkey
        assert ident["task_manifest_sha256"] == "48b4ca7832826e447962824097e5f9756d4286a58be4edcd70ef28edfa50b424", rkey

        turns_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tr in read_jsonl(edir / "turns.jsonl"):
            turns_by_tid[str(tr["task_id"])].append(tr)

        ext_map = {tid: extract_extra_turn_metrics(turns_by_tid[tid], tid) for tid in manifest_tids}
        osc = count_option_oscillations(turns_by_tid, manifest_tids)

        run_eps[rkey] = eps
        run_beh_maps[rkey] = beh_map
        run_extra_maps[rkey] = ext_map
        run_idents[rkey] = ident
        run_osc[rkey] = osc
        run_info[rkey] = {
            "run_key": rkey,
            "model_label": mlabel,
            "schedule": sched,
            "base_seed": base_seed,
            "backend": backend,
            "eval_dir": str(edir),
        }

    # Build per-task unified alignment table (256 rows)
    per_task_records: list[dict[str, Any]] = []
    flat_csv_rows: list[dict[str, Any]] = []

    for idx, tid in enumerate(manifest_tids):
        tm = dict(task_meta[tid])
        e0_win = int(float(run_eps["e0_s1"][idx]["reward_metrics"]["r_succ"]) >= 1.0)
        e1_s1_win = int(float(run_eps["e1_s1"][idx]["reward_metrics"]["r_succ"]) >= 1.0)
        e1_s2_win = int(float(run_eps["e1_s2"][idx]["reward_metrics"]["r_succ"]) >= 1.0)

        if e0_win == 1 and e1_s1_win == 1:
            diff_e0_e1 = "both_pass"
        elif e0_win == 0 and e1_s1_win == 1:
            diff_e0_e1 = "e1_only_pass"
        elif e0_win == 1 and e1_s1_win == 0:
            diff_e0_e1 = "e0_only_pass"
        else:
            diff_e0_e1 = "both_fail"

        e1_2s_sum = e1_s1_win + e1_s2_win
        if e1_2s_sum == 2:
            diff_e1_2s = "e1_both_seeds_pass"
        elif e1_2s_sum == 1:
            diff_e1_2s = "e1_one_seed_pass"
        else:
            diff_e1_2s = "e1_both_seeds_fail"

        tm["diff_proxy_e0_e1_s1"] = diff_e0_e1
        tm["diff_proxy_e1_2seed"] = diff_e1_2s

        # Count how many of the 7 S1 models solved this task
        s1_wins = sum(int(float(run_eps[k][idx]["reward_metrics"]["r_succ"]) >= 1.0) for k in S1_KEYS)
        s1_post_e1_wins = sum(int(float(run_eps[k][idx]["reward_metrics"]["r_succ"]) >= 1.0) for k in S1_KEYS[2:])
        tm["s1_7models_pass_count"] = s1_wins
        tm["s1_5post_e1_pass_count"] = s1_post_e1_wins

        models_dict = {}
        csv_row = {k: v for k, v in tm.items() if k != "instruction_simple"}

        for rkey, mlabel, sched, base_seed, backend, edir in RUN_REGISTRY:
            ep = run_eps[rkey][idx]
            rm = ep["reward_metrics"]
            term4 = classify_terminal_outcome(ep)
            ext = run_extra_maps[rkey][tid]
            fb = classify_failure_behavior_bucket(ep, ext, term4)
            tp = ep.get("terminal_purchase") or {}
            pasin = str(tp.get("purchased_asin") or "").strip()
            actual_backend = (
                "mlx_q8"
                if (rkey == "m2_final_s1" and idx <= 201)
                else ("colab_l4_fp8" if rkey == "m2_final_s1" else backend)
            )
            rec_m = {
                "model_label": mlabel,
                "schedule": sched,
                "episode_seed": int(ep["episode_seed"]),
                "backend": actual_backend,
                "status": str(ep.get("status") or ""),
                "r_succ": int(float(rm.get("r_succ") or 0.0) >= 1.0),
                "r_strict": round(float(rm.get("r_strict") or 0.0), 4),
                "r_loose": round(float(rm.get("r_loose") or 0.0), 4),
                "r_finish": int(float(rm.get("r_finish") or 0.0) >= 1.0),
                "r_category": round(float(rm.get("r_category") or 0.0), 4),
                "r_att": round(float(rm.get("r_attribute") or 0.0), 4),
                "r_option": round(float(rm.get("r_option") or 0.0), 4),
                "r_price": round(float(rm.get("r_price") or 0.0), 4),
                "terminal_4class": term4,
                "failure_behavior_bucket": fb,
                "purchased_asin": pasin,
                "purchased_is_target": (pasin == tid) if pasin else False,
                "steps": int(ep.get("steps") or 0),
                "generation_count": int(ep.get("generation_count") or 0),
                "input_tokens": int(ep.get("input_tokens") or 0),
                "generated_tokens": int(ep.get("generated_tokens") or 0),
                "first_search_price_noise_sem": ext["first_search_price_noise_sem"],
                "first_p1_recalled": ext["first_p1_recalled"],
                "first_p1_target_rank": ext["first_p1_target_rank"],
                "query_rewrites": ext["query_rewrites"],
                "rewrite_improved_recall": ext["rewrite_improved_recall"],
                "distinct_items_visited": ext["distinct_items_visited"],
                "wrong_first_click": ext["wrong_first_click"],
                "exited_wrong_item": ext["exited_wrong_item"],
                "reached_target": ext["reached_target"],
                "abandoned_target": bool(ext["reached_target"] and (not (pasin == tid and float(rm.get("r_finish") or 0.0) >= 1.0))),
                "subpage_clicks": ext["subpage_clicks"],
                "repeat_subpage_clicks": ext["repeat_subpage_clicks"],
                "opt_oscillations": ext["opt_oscillations"],
                "m4_alt_search": ext["m4_alt_search"],
                "m4_raw_invalid": ext["m4_raw_invalid"],
                "m4_total": ext["m4_total"],
                "trace_ref": f"{edir.parent.name}/eval/episodes.jsonl#L{idx+1}",
            }
            models_dict[rkey] = rec_m
            # Flat columns for CSV
            csv_row[f"{rkey}_r_succ"] = rec_m["r_succ"]
            csv_row[f"{rkey}_term4"] = term4
            csv_row[f"{rkey}_status"] = rec_m["status"]
            csv_row[f"{rkey}_steps"] = rec_m["steps"]
            csv_row[f"{rkey}_fb"] = fb
            csv_row[f"{rkey}_backend"] = actual_backend
            csv_row[f"{rkey}_reached_target"] = int(rec_m["reached_target"])
            csv_row[f"{rkey}_subpage"] = rec_m["subpage_clicks"]
            csv_row[f"{rkey}_rep_subpage"] = rec_m["repeat_subpage_clicks"]
            csv_row[f"{rkey}_pn_sem"] = int(rec_m["first_search_price_noise_sem"])

        per_task_records.append({**tm, "models": models_dict})
        flat_csv_rows.append(csv_row)

    (OUT_DIR / "per_task_alignment_dev256.json").write_text(
        json.dumps(per_task_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (OUT_DIR / "per_task_alignment_dev256.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(flat_csv_rows)

    # Unified Capability Matrix across all 11 runs (full 256 + strict MLX-202 for S1)
    def build_run_cap_summary(rkey: str, indices: list[int]) -> dict[str, Any]:
        eps = [run_eps[rkey][i] for i in indices]
        tids_sub = [manifest_tids[i] for i in indices]
        n = len(indices)
        beh_sub = {t: run_beh_maps[rkey][t] for t in tids_sub}
        bsum = summarize_behavior(beh_sub, tids_sub, task_meta)
        c9 = bsum["abgc_state_transition_mechanisms"]
        exts = [run_extra_maps[rkey][t] for t in tids_sub]

        succ = sum(1 for e in eps if float(e["reward_metrics"]["r_succ"]) >= 1.0)
        strict = sum(float(e["reward_metrics"]["r_strict"]) for e in eps) / n
        loose = sum(float(e["reward_metrics"]["r_loose"]) for e in eps) / n
        finish = sum(float(e["reward_metrics"]["r_finish"]) for e in eps) / n
        opt = sum(float(e["reward_metrics"]["r_option"]) for e in eps) / n
        att = sum(float(e["reward_metrics"]["r_attribute"]) for e in eps) / n
        cat = sum(float(e["reward_metrics"]["r_category"]) for e in eps) / n
        price = sum(float(e["reward_metrics"]["r_price"]) for e in eps) / n
        term4 = Counter(classify_terminal_outcome(e) for e in eps)
        statuses = Counter(str(e.get("status") or "") for e in eps)
        fb_counts = Counter(classify_failure_behavior_bucket(eps[j], exts[j], classify_terminal_outcome(eps[j])) for j in range(n))
        steps_list = [int(e.get("steps") or 0) for e in eps]

        pn_reg_n = sum(1 for x in exts if x["first_search_price_noise_regex"])
        pn_sem_n = sum(1 for x in exts if x["first_search_price_noise_sem"])
        first_q_lens = [x["first_search_len_chars"] for x in exts]
        rewr_eps = sum(1 for x in exts if x["query_rewrites"] > 0)
        rewr_imp = sum(1 for x in exts if x["query_rewrites"] > 0 and x["rewrite_improved_recall"])
        multi_item_eps = sum(1 for x in exts if x["distinct_items_visited"] >= 2)
        wrong_first_n = sum(1 for x in exts if x["wrong_first_click"])
        wrong_first_exit_n = sum(1 for x in exts if x["wrong_first_click"] and x["exited_wrong_item"])
        wrong_first_succ_n = sum(1 for j in range(n) if exts[j]["wrong_first_click"] and float(eps[j]["reward_metrics"]["r_succ"]) >= 1.0)
        subpage_eps = sum(1 for x in exts if x["subpage_clicks"] > 0)
        subpage_clicks_sum = sum(x["subpage_clicks"] for x in exts)
        rep_subpage_sum = sum(x["repeat_subpage_clicks"] for x in exts)
        osc_sum = sum(x["opt_oscillations"] for x in exts)
        osc_eps = sum(1 for x in exts if x["opt_oscillations"] > 0)
        m4_alt_sum = sum(x["m4_alt_search"] for x in exts)
        m4_same_opt_sum = sum(x["m4_same_opt"] for x in exts)
        m4_inv_sum = sum(x["m4_raw_invalid"] for x in exts)
        m4_tot_sum = sum(x["m4_total"] for x in exts)
        m1_norm_sum = sum(x["m1_norm"] for x in exts)
        search_loop_eps = sum(1 for j in range(n) if exts[j]["n_searches"] >= 4 or str(eps[j].get("status")) == "loop_aborted")

        # Conditional quality given finish
        fin_eps = [e for e in eps if float(e["reward_metrics"]["r_finish"]) >= 1.0]
        cond_succ = round(100.0 * sum(1 for e in fin_eps if float(e["reward_metrics"]["r_succ"]) >= 1.0) / len(fin_eps), 2) if fin_eps else 0.0

        return {
            **run_info[rkey],
            "n_tasks": n,
            "r_succ_pct": round(100.0 * succ / n, 2),
            "r_succ_count": succ,
            "r_strict_pct": round(100.0 * strict, 2),
            "r_loose_pct": round(100.0 * loose, 2),
            "r_finish_pct": round(100.0 * finish, 2),
            "r_category_pct": round(100.0 * cat, 2),
            "r_att_pct": round(100.0 * att, 2),
            "r_option_pct": round(100.0 * opt, 2),
            "r_price_pct": round(100.0 * price, 2),
            "cond_r_succ_given_finish_pct": cond_succ,
            "terminal_4class_counts": {k: term4[k] for k in FOUR_CLASS_ORDER},
            "terminal_4class_pct": {k: round(100.0 * term4[k] / n, 2) for k in FOUR_CLASS_ORDER},
            "wrong_buy_plus_non_buy_pct": round(100.0 * (term4["wrong_item_purchase_failure"] + term4["non_buy_termination"]) / n, 2),
            "status_counts": dict(statuses),
            "failure_behavior_counts": dict(fb_counts),
            "steps_mean": round(statistics.mean(steps_list), 3),
            "steps_median": round(float(statistics.median(steps_list)), 2),
            "steps_p90": round(float(sorted(steps_list)[int(0.9 * (n - 1))]), 2),
            "steps_p95": round(float(sorted(steps_list)[int(0.95 * (n - 1))]), 2),
            # 5 Capability Axes
            "search": {
                "first_p1_recall_pct": c9["9a_first_search_p1_target_recall"]["pct"],
                "first_search_price_noise_regex_pct": round(100.0 * pn_reg_n / n, 2),
                "first_search_price_noise_sem_pct": round(100.0 * pn_sem_n / n, 2),
                "first_search_mean_chars": round(statistics.mean(first_q_lens), 2),
                "query_rewrite_episode_pct": round(100.0 * rewr_eps / n, 2),
                "query_rewrite_improved_recall_pct": round(100.0 * rewr_imp / rewr_eps, 2) if rewr_eps else 0.0,
                "a4b_rewrite_improve_pct": c9["7a_rewrite_retrieval_improved_given_rewrote"]["pct"],
                "a4b_p1_miss_rewrite_succ_pct": c9["7c_rewrite_closed_loop_success_given_p1_miss_rewrote"]["pct"],
            },
            "item_selection": {
                "a_list_wrong_first_click_given_p1_pct": c9["9b_A_error_target_visible_p1_chose_other"]["pct"],
                "target_reach_pct": c9["1_target_reach_rate"]["pct"],
                "wrong_first_click_pct": round(100.0 * wrong_first_n / n, 2),
                "wrong_item_entry_exit_pct": c9["2_wrong_item_exit_prob_entry_level"]["pct"],
                "clear_semantic_mismatch_exit_pct": c9["3_clear_semantic_mismatch_exit_prob"]["pct"],
                "plausible_nontarget_exit_pct": c9["3b_plausible_same_category_non_target_exit_prob"]["pct"],
                "final_wrong_item_buy_pct": round(100.0 * term4["wrong_item_purchase_failure"] / n, 2),
            },
            "exploration_recovery": {
                "multi_item_explore_pct": round(100.0 * multi_item_eps / n, 2),
                "wrong_first_exit_pct": round(100.0 * wrong_first_exit_n / wrong_first_n, 2) if wrong_first_n else 0.0,
                "wrong_first_recovery_succ_pct": round(100.0 * wrong_first_succ_n / wrong_first_n, 2) if wrong_first_n else 0.0,
                "exit_to_target_rereach_pct": c9["5_target_rereach_given_exited_wrong_item"]["pct"],
                "list_reselection_succ_pct": c9["6_list_reselection_success_given_exit_to_list_reselected"]["pct"],
                "search_loop_episodes": search_loop_eps,
            },
            "spec_and_closure": {
                "target_all_opts_correct_pct": c9["C_option_exact_given_reached_target"]["pct"],
                "target_decisive_buy_correct_pct": c9["C_decisive_buy_success_given_reached_target"]["pct"],
                "target_purchase_fail_pct": round(100.0 * term4["target_item_purchase_failure"] / n, 2),
            },
            "anti_side_effects": {
                "target_entry_false_exit_pct": c9["4_premature_target_exit_prob_entry_level"]["pct"],
                "target_abandoned_ep_pct": c9["4b_target_abandonment_given_reached_ep_level"]["pct"],
                "subpage_visit_ep_pct": round(100.0 * subpage_eps / n, 2),
                "subpage_total_clicks": subpage_clicks_sum,
                "repeat_subpage_clicks": rep_subpage_sum,
                "opt_osc_events": osc_sum,
                "opt_osc_episodes": osc_eps,
                "non_buy_termination_pct": round(100.0 * term4["non_buy_termination"] / n, 2),
                "max_steps_count": statuses["max_steps"],
                "loop_aborted_count": statuses["loop_aborted"],
                "context_limit_count": statuses["context_limit"],
                "invalid_exhausted_count": statuses["invalid_action_exhausted"],
                "m1_norm_count": m1_norm_sum,
                "m4_alt_search_count": m4_alt_sum,
                "m4_same_opt_count": m4_same_opt_sum,
                "m4_raw_invalid_count": m4_inv_sum,
                "m4_total_count": m4_tot_sum,
            },
            "raw_a4b_behavior_summary": bsum,
        }

    idx_all = list(range(256))
    idx_mlx202 = list(range(202))

    cap_matrix = {
        "dev256_all_11_runs": {rkey: build_run_cap_summary(rkey, idx_all) for rkey, *_ in RUN_REGISTRY},
        "dev256_s1_strict_mlx202": {rkey: build_run_cap_summary(rkey, idx_mlx202) for rkey in S1_KEYS},
    }

    # Add 2-seed task-clustered averages for the 4 dual-seed models
    two_seed_pairs = [
        ("E1-SFT", "e1_s1", "e1_s2"),
        ("E1-A4a", "a4a_s1", "a4a_s2"),
        ("M1-Final", "m1_final_s1", "m1_final_s2"),
        ("M2-Final", "m2_final_s1", "m2_final_s2"),
    ]
    two_seed_summary = {}
    for mlabel, k1, k2 in two_seed_pairs:
        s1_r = cap_matrix["dev256_all_11_runs"][k1]
        s2_r = cap_matrix["dev256_all_11_runs"][k2]
        bw = sum(1 for i in range(256) if float(run_eps[k1][i]["reward_metrics"]["r_succ"]) >= 1.0 and float(run_eps[k2][i]["reward_metrics"]["r_succ"]) >= 1.0)
        p2 = sum(1 for i in range(256) if float(run_eps[k1][i]["reward_metrics"]["r_succ"]) >= 1.0 or float(run_eps[k2][i]["reward_metrics"]["r_succ"]) >= 1.0)
        two_seed_summary[mlabel] = {
            "two_seed_avg_r_succ_pct": round(0.5 * (s1_r["r_succ_pct"] + s2_r["r_succ_pct"]), 2),
            "s1_r_succ_pct": s1_r["r_succ_pct"],
            "s2_r_succ_pct": s2_r["r_succ_pct"],
            "both_seeds_win": bw,
            "pass_at_2": p2,
            "avg_wrong_buy_pct": round(0.5 * (s1_r["terminal_4class_pct"]["wrong_item_purchase_failure"] + s2_r["terminal_4class_pct"]["wrong_item_purchase_failure"]), 2),
            "avg_target_fail_pct": round(0.5 * (s1_r["terminal_4class_pct"]["target_item_purchase_failure"] + s2_r["terminal_4class_pct"]["target_item_purchase_failure"]), 2),
            "avg_non_buy_pct": round(0.5 * (s1_r["terminal_4class_pct"]["non_buy_termination"] + s2_r["terminal_4class_pct"]["non_buy_termination"]), 2),
            "avg_steps": round(0.5 * (s1_r["steps_mean"] + s2_r["steps_mean"]), 2),
            "avg_price_noise_sem_pct": round(0.5 * (s1_r["search"]["first_search_price_noise_sem_pct"] + s2_r["search"]["first_search_price_noise_sem_pct"]), 2),
            "avg_repeat_subpage": round(0.5 * (s1_r["anti_side_effects"]["repeat_subpage_clicks"] + s2_r["anti_side_effects"]["repeat_subpage_clicks"]), 1),
        }
    cap_matrix["two_seed_4models_summary"] = two_seed_summary

    (OUT_DIR / "unified_capability_matrix.json").write_text(
        json.dumps(cap_matrix, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Flat CSV for unified capability matrix
    cap_csv_rows = []
    for rkey, *_ in RUN_REGISTRY:
        d = cap_matrix["dev256_all_11_runs"][rkey]
        cap_csv_rows.append({
            "run_key": rkey,
            "model_label": d["model_label"],
            "schedule": d["schedule"],
            "backend": d["backend"],
            "n_tasks": d["n_tasks"],
            "r_succ_pct": d["r_succ_pct"],
            "r_strict_pct": d["r_strict_pct"],
            "r_loose_pct": d["r_loose_pct"],
            "r_finish_pct": d["r_finish_pct"],
            "wrong_buy_pct": d["terminal_4class_pct"]["wrong_item_purchase_failure"],
            "target_fail_pct": d["terminal_4class_pct"]["target_item_purchase_failure"],
            "non_buy_pct": d["terminal_4class_pct"]["non_buy_termination"],
            "wrong_plus_nonbuy_pct": d["wrong_buy_plus_non_buy_pct"],
            "steps_mean": d["steps_mean"],
            "steps_p90": d["steps_p90"],
            "first_p1_recall_pct": d["search"]["first_p1_recall_pct"],
            "first_search_pn_sem_pct": d["search"]["first_search_price_noise_sem_pct"],
            "rewrite_ep_pct": d["search"]["query_rewrite_episode_pct"],
            "a_wrong_first_given_p1_pct": d["item_selection"]["a_list_wrong_first_click_given_p1_pct"],
            "target_reach_pct": d["item_selection"]["target_reach_pct"],
            "wrong_item_exit_pct": d["item_selection"]["wrong_item_entry_exit_pct"],
            "clear_mismatch_exit_pct": d["item_selection"]["clear_semantic_mismatch_exit_pct"],
            "wrong_first_recovery_succ_pct": d["exploration_recovery"]["wrong_first_recovery_succ_pct"],
            "list_reselect_succ_pct": d["exploration_recovery"]["list_reselection_succ_pct"],
            "c_target_decisive_buy_pct": d["spec_and_closure"]["target_decisive_buy_correct_pct"],
            "target_false_exit_pct": d["anti_side_effects"]["target_entry_false_exit_pct"],
            "target_abandoned_ep_pct": d["anti_side_effects"]["target_abandoned_ep_pct"],
            "subpage_clicks": d["anti_side_effects"]["subpage_total_clicks"],
            "repeat_subpage_clicks": d["anti_side_effects"]["repeat_subpage_clicks"],
            "max_steps_count": d["anti_side_effects"]["max_steps_count"],
            "loop_aborted_count": d["anti_side_effects"]["loop_aborted_count"],
            "m4_alt_search": d["anti_side_effects"]["m4_alt_search_count"],
            "m4_raw_invalid": d["anti_side_effects"]["m4_raw_invalid_count"],
        })
    with (OUT_DIR / "unified_capability_matrix.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cap_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(cap_csv_rows)

    # 4x4 Outcome Transition Matrices (WP-Retrospective.6.3!)
    transition_pairs = [
        ("e0_s1", "e1_s1", "S1_256", idx_all),
        ("e1_s1", "a4a_s1", "S1_256", idx_all),
        ("e1_s1", "m1_31_s1", "S1_256", idx_all),
        ("e1_s1", "m2_30_s1", "S1_256", idx_all),
        ("e1_s1", "m1_final_s1", "S1_256", idx_all),
        ("e1_s1", "m2_final_s1", "S1_256", idx_all),
        ("a4a_s1", "m1_final_s1", "S1_256", idx_all),
        ("a4a_s1", "m2_final_s1", "S1_256", idx_all),
        ("m1_31_s1", "m1_final_s1", "S1_256", idx_all),
        ("m2_30_s1", "m2_final_s1", "S1_256", idx_all),
        ("m2_30_s1", "m2_final_s1", "S1_MLX202", idx_mlx202),
        ("m1_31_s1", "m2_30_s1", "S1_256", idx_all),
        ("m1_final_s1", "m2_final_s1", "S1_256", idx_all),
        ("e1_s1", "e1_s2", "Seed_Noise_256", idx_all),
        ("e1_s2", "a4a_s2", "S2_256", idx_all),
        ("e1_s2", "m1_final_s2", "S2_256", idx_all),
        ("e1_s2", "m2_final_s2", "S2_256", idx_all),
        ("a4a_s2", "m1_final_s2", "S2_256", idx_all),
        ("a4a_s2", "m2_final_s2", "S2_256", idx_all),
    ]
    transitions_out = {}
    trans_csv_rows = []
    for ka, kb, scope, idxs in transition_pairs:
        pkey = f"{ka}__to__{kb}__{scope}"
        res = compute_4x4_matrix(run_eps[ka], run_eps[kb], idxs)
        transitions_out[pkey] = res
        m4 = res["matrix_4x4"]
        trans_csv_rows.append({
            "pair_key": pkey,
            "from_run": ka,
            "to_run": kb,
            "scope": scope,
            "n": res["n_tasks"],
            "from_r_succ_pct": res["base_r_succ_pct"],
            "to_r_succ_pct": res["cand_r_succ_pct"],
            "delta_pp": res["delta_pp"],
            "ci_lo": res["paired_bootstrap_95_ci_pp"][0],
            "ci_hi": res["paired_bootstrap_95_ci_pp"][1],
            "mcnemar_p": res["mcnemar_exact_p"],
            "S_to_S": res["binary_2x2"]["S_to_S"],
            "S_to_F": res["binary_2x2"]["S_to_F"],
            "F_to_S": res["binary_2x2"]["F_to_S"],
            "F_to_F": res["binary_2x2"]["F_to_F"],
            "S_to_WrongBuy": m4["success"]["wrong_item_purchase_failure"],
            "S_to_TargetFail": m4["success"]["target_item_purchase_failure"],
            "S_to_NonBuy": m4["success"]["non_buy_termination"],
            "WrongBuy_to_S": m4["wrong_item_purchase_failure"]["success"],
            "WrongBuy_to_WrongBuy": m4["wrong_item_purchase_failure"]["wrong_item_purchase_failure"],
            "WrongBuy_to_TargetFail": m4["wrong_item_purchase_failure"]["target_item_purchase_failure"],
            "WrongBuy_to_NonBuy": m4["wrong_item_purchase_failure"]["non_buy_termination"],
            "TargetFail_to_S": m4["target_item_purchase_failure"]["success"],
            "TargetFail_to_NonBuy": m4["target_item_purchase_failure"]["non_buy_termination"],
            "NonBuy_to_S": m4["non_buy_termination"]["success"],
            "NonBuy_to_NonBuy": m4["non_buy_termination"]["non_buy_termination"],
        })

    (OUT_DIR / "task_flip_and_4x4_transitions.json").write_text(
        json.dumps(transitions_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (OUT_DIR / "task_flip_and_4x4_transitions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trans_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(trans_csv_rows)

    # Difficulty & Task-Type Slice Breakdown (WP-Retrospective.5.3)
    slice_groups = [
        ("baseline_difficulty_e0_e1_s1", "Baseline Proxy (E0/E1 S1)", lambda r: r["diff_proxy_e0_e1_s1"], ["both_pass", "e1_only_pass", "e0_only_pass", "both_fail"]),
        ("baseline_difficulty_e1_2seed", "Baseline Proxy (E1 2-Seed)", lambda r: r["diff_proxy_e1_2seed"], ["e1_both_seeds_pass", "e1_one_seed_pass", "e1_both_seeds_fail"]),
        ("spec_complexity", "Spec Complexity", lambda r: "multi_opt" if r["is_multi_opt"] else "single_opt", ["single_opt", "multi_opt"]),
        ("single_val_group", "Single-Value Group", lambda r: "has_single_val_group" if r["has_single_val_group"] else "multi_val_only", ["has_single_val_group", "multi_val_only"]),
        ("budget_jump", "Price Jump Risk", lambda r: "opt_exceeds_budget" if r["opt_exceeds_budget"] else "within_budget", ["opt_exceeds_budget", "within_budget"]),
        ("budget_jump_p1", "Price Jump (P1-Aligned)", lambda r: "opt_exceeds_p1" if r["opt_exceeds_budget_p1_aligned"] else "within_budget_p1", ["opt_exceeds_p1", "within_budget_p1"]),
        ("explicit_budget", "Explicit Budget", lambda r: "has_explicit_budget" if r["has_explicit_budget"] else "no_explicit_budget", ["has_explicit_budget", "no_explicit_budget"]),
        ("persona_implicit", "Persona Implicit Opt", lambda r: "has_implicit_persona_opt" if r["has_implicit_persona_opt"] else "no_implicit_persona_opt", ["has_implicit_persona_opt", "no_implicit_persona_opt"]),
        ("bm25_difficulty", "BM25 Blind Rank", lambda r: r["blind_kw0_bucket"], ["rank_1", "rank_2_to_5", "rank_6_to_20", "not_in_top20"]),
        ("e1_s1_posthoc_behavior", "Exploratory Post-Hoc (E1 S1 Behavior)", lambda r: r["models"]["e1_s1"]["failure_behavior_bucket"], [
            "0_success", "1_retrieval_miss", "2_list_select_wrong_no_exit", "3_wrong_item_exited_no_recovery",
            "4_target_reached_spec_or_price_fail", "5_target_reached_abandoned_or_loop", "6_no_progress_loop_or_timeout_nontarget"
        ]),
        ("domain_zh", "Domain", lambda r: r["domain_zh"], sorted({r["domain_zh"] for r in per_task_records})),
    ]

    slices_out = {}
    slice_csv_rows = []
    for gkey, glabel, fn, order in slice_groups:
        grp_res = {}
        for val in order:
            sub_idx = [r["manifest_index"] for r in per_task_records if fn(r) == val]
            sn = len(sub_idx)
            if sn == 0:
                continue
            m_stats = {}
            for rkey, mlabel, sched, *_ in RUN_REGISTRY:
                c = sum(1 for i in sub_idx if float(run_eps[rkey][i]["reward_metrics"]["r_succ"]) >= 1.0)
                nb = sum(1 for i in sub_idx if classify_terminal_outcome(run_eps[rkey][i]) == "non_buy_termination")
                wb = sum(1 for i in sub_idx if classify_terminal_outcome(run_eps[rkey][i]) == "wrong_item_purchase_failure")
                m_stats[rkey] = {
                    "r_succ_count": c,
                    "r_succ_pct": round(100.0 * c / sn, 2),
                    "wrong_buy_pct": round(100.0 * wb / sn, 2),
                    "non_buy_pct": round(100.0 * nb / sn, 2),
                }
            grp_res[val] = {"n_tasks": sn, "models": m_stats}
            row_c = {"group_key": gkey, "group_label": glabel, "slice_value": val, "n_tasks": sn}
            for rkey in S1_KEYS + S2_KEYS:
                row_c[f"{rkey}_r_succ_pct"] = m_stats[rkey]["r_succ_pct"]
            slice_csv_rows.append(row_c)
        slices_out[gkey] = {"label": glabel, "slices": grp_res}

    (OUT_DIR / "difficulty_and_slice_breakdown.json").write_text(
        json.dumps(slices_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (OUT_DIR / "difficulty_and_slice_breakdown.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(slice_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(slice_csv_rows)

    # Phase I historical read-only summary
    p1_summary = analyze_phase1_historical(dev_tids_set)
    (OUT_DIR / "per_task_alignment_phase1_test1343_summary.json").write_text(
        json.dumps(p1_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Console verification summary
    print("\n=== 7-MODEL SCHEDULE 1 SUMMARY (Dev-SP-256 v1.1, N=256) ===")
    for k in S1_KEYS:
        d = cap_matrix["dev256_all_11_runs"][k]
        t4 = d["terminal_4class_pct"]
        print(
            f"{d['model_label']:9s} | Succ={d['r_succ_pct']:5.2f}% ({d['r_succ_count']:3d}) | "
            f"WrongBuy={t4['wrong_item_purchase_failure']:5.2f}% | TgtFail={t4['target_item_purchase_failure']:4.2f}% | "
            f"NonBuy={t4['non_buy_termination']:5.2f}% | WB+NB={d['wrong_buy_plus_non_buy_pct']:5.2f}% | "
            f"Steps={d['steps_mean']:4.2f} | PN={d['search']['first_search_price_noise_sem_pct']:5.2f}% | "
            f"RepSub={d['anti_side_effects']['repeat_subpage_clicks']:3d}"
        )

    print("\n=== KEY 4x4 TRANSITION CHECKS (IS IT SAME-TASK WrongBuy->NonBuy?) ===")
    for pk in ["e1_s1__to__a4a_s1__S1_256", "e1_s1__to__m1_31_s1__S1_256", "e1_s1__to__m2_30_s1__S1_256", "e1_s1__to__m1_final_s1__S1_256", "e1_s1__to__m2_final_s1__S1_256", "e1_s2__to__m1_final_s2__S2_256", "e1_s2__to__m2_final_s2__S2_256"]:
        tr = transitions_out[pk]
        m = tr["matrix_4x4"]
        print(
            f"{pk:36s} | Δ={tr['delta_pp']:+6.2f}pp | "
            f"S->NB={m['success']['non_buy_termination']:2d}, S->WB={m['success']['wrong_item_purchase_failure']:2d} | "
            f"WB->S={m['wrong_item_purchase_failure']['success']:2d}, WB->WB={m['wrong_item_purchase_failure']['wrong_item_purchase_failure']:2d}, WB->NB={m['wrong_item_purchase_failure']['non_buy_termination']:2d} | "
            f"TF->S={m['target_item_purchase_failure']['success']:2d}, NB->S={m['non_buy_termination']['success']:2d}"
        )

    print("\nDone! Outputs written to", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
