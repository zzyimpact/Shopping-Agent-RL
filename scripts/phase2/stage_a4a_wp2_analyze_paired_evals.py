#!/usr/bin/env python3
"""Phase II Stage A4a — WP-A4a.2 Paired Statistical & Behavioral Mechanism Analysis.

Reads all 4 Dev-SP-256 v1.1 native evaluation runs (2 models x 2 pre-frozen seed schedules = 1,024 trajectories):
  - E1_S1: Reused frozen E1 on Seed Schedule 1 (base_seed=1)
  - A4a_S1: E1-A4a-Continue-v1 on Seed Schedule 1 (base_seed=1)
  - E1_S2: Frozen E1 on Seed Schedule 2 (base_seed=1001)
  - A4a_S2: E1-A4a-Continue-v1 on Seed Schedule 2 (base_seed=1001)

Outputs under experiments/phase2/stage_a4a/eval_analysis/:
  - paired_stats_and_behavioral_report.json
  - dev256_paired_2models_2seeds.csv
  - eval_v2_sched1_e1_vs_a4a.json / .md
  - eval_v2_sched2_e1_vs_a4a.json / .md
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from analysis.eval_v2_report import (
    compare_eval_runs,
    load_catalog_task_features,
    load_eval_run,
    render_markdown_report,
)
from data.task_governance import extract_goal_options, is_single_valid_option
from training.sft_v2_data import sha256_file

A4A_OUT = REPO_ROOT / "experiments/phase2/stage_a4a/eval_analysis"
DEV_256_JSONL = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"
CATALOG_PATH = WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"

RUN_DIRS = {
    "e1_s1": WORKSPACE_ROOT / "phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2/eval",
    "a4a_s1": WORKSPACE_ROOT / "phase2-stage-a4a-runs/dev256_sched1_e1_a4a_v1/eval",
    "e1_s2": WORKSPACE_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_orig/eval",
    "a4a_s2": WORKSPACE_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_a4a_v1/eval",
}

PRICE_NOISE_RE = re.compile(r"(?:\d+(?:\.\d+)?\s*(?:元|块|rmb|¥|以内|以下|左右|上下|预算|起)|价格\s*\d+|\d+\s*[-~至到]\s*\d+\s*(?:元|块)?)", re.IGNORECASE)
ASIN_RE = re.compile(r"\b(\d{10,14})\b")
ACTION_RE = re.compile(r"^(search|click)\[(.*)\]$", re.IGNORECASE | re.DOTALL)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    return float(s[f]) if f == c else float(s[f] * (c - k) + s[c] * (k - f))


def dist_stats(vals: list[float], digits: int = 3) -> dict[str, float | None]:
    if not vals:
        return {"mean": None, "median": None, "p90": None, "p95": None, "min": None, "max": None}
    return {
        "mean": round(sum(vals) / len(vals), digits),
        "median": round(statistics.median(vals), digits),
        "p90": round(percentile(vals, 90.0), digits),
        "p95": round(percentile(vals, 95.0), digits),
        "min": round(min(vals), digits),
        "max": round(max(vals), digits),
    }


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 20261219) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return (round(means[int(0.025 * n_boot)], 6), round(means[int(0.975 * n_boot)], 6))


def parse_action(act: str) -> tuple[str, str]:
    m = ACTION_RE.match(act.strip())
    return (m.group(1).lower(), m.group(2).strip()) if m else ("other", act.strip())


def is_asin(s: str) -> bool:
    return bool(re.fullmatch(r"\d{8,16}", s.strip()))


def extract_page_asins(obs_text: str) -> list[str]:
    """Extract ordered product ASINs from a search result page observation."""
    if "Page " not in obs_text or "Total results:" not in obs_text:
        return []
    # ASINs appear right after [SEP] on search result pages
    parts = [p.strip() for p in obs_text.split("[SEP]")]
    asins = []
    for p in parts:
        if is_asin(p):
            asins.append(p)
    return asins


def extract_episode_behavior(
    ep: Mapping[str, Any],
    ep_turns: list[dict[str, Any]],
    ep_resps: list[dict[str, Any]],
) -> dict[str, Any]:
    tid = str(ep["task_id"])
    m = ep["reward_metrics"]
    status = str(ep.get("status") or "unknown")
    actions = [str(a) for a in (ep.get("actions") or [])]

    searches: list[str] = []
    clicked_asins: list[str] = []
    subpage_clicks: list[str] = []
    subpage_no_new_info = 0
    interventions = 0
    m1_norm = 0
    m4_repeat_search = 0
    m4_alt_search = 0
    m4_redundant_reclick = 0
    m4_soft_invalid_recovery = 0
    m4_budget_exhausted = 0
    loop_abort_reason = None
    action_valid_false_all_local_blocks = 0

    first_search_page_asins: list[str] | None = None
    first_search_target_visible = False
    first_search_target_rank: int | None = None
    first_click_asin: str | None = None
    first_click_rank_on_p1: int | None = None
    target_visible_on_first_search_but_chose_other = False
    any_rewrite_target_visible = False

    search_count_seen = 0
    current_asin: str | None = None
    seen_item_subpages: set[tuple[str | None, str]] = set()
    repeated_subpage_clicks = 0
    for idx, t in enumerate(ep_turns):
        act = str(t.get("executed_action") or "")
        kind, arg = parse_action(act)
        sent_to_env = bool(t.get("sent_to_env", True))
        obs_before = str(t.get("policy_observation_sent") or t.get("policy_observation_raw") or "")
        obs_after = str(t.get("post_step_observation_sent") or t.get("post_step_observation_raw") or "")
        post_avail = t.get("post_step_available_actions") or {}
        hi = str(t.get("harness_intervention") or "none")
        cat = str(t.get("intervention_category") or "none")
        reason = str(t.get("intervention_reason") or "")
        if hi != "none" or cat != "none":
            interventions += 1
            if cat == "m1_format_normalization":
                m1_norm += 1
            elif cat == "m4_local_invalid_recovery":
                m4_soft_invalid_recovery += 1
            elif cat == "m4_local_loop_guard":
                if hi == "blocked_redundant_reclick":
                    m4_redundant_reclick += 1
                elif "alternating" in reason:
                    m4_alt_search += 1
                else:
                    m4_repeat_search += 1
            elif cat == "m4_budget_exhausted":
                m4_budget_exhausted += 1
                if hi == "blocked_redundant_reclick_exhausted":
                    m4_redundant_reclick += 1
                    loop_abort_reason = "redundant_reclick_budget_exhausted"
                elif hi == "blocked_repeat_search_exhausted":
                    if "alternating" in reason:
                        m4_alt_search += 1
                        loop_abort_reason = "alternating_search_budget_exhausted"
                    else:
                        m4_repeat_search += 1
                        loop_abort_reason = "repeat_search_budget_exhausted"
                elif hi == "soft_invalid_recovery_exhausted":
                    m4_soft_invalid_recovery += 1
        if t.get("action_valid") is False:
            action_valid_false_all_local_blocks += 1

        if not sent_to_env:
            continue

        if kind == "search":
            searches.append(arg)
            current_asin = None
            search_count_seen += 1
            clickables = post_avail.get("clickables") if isinstance(post_avail, Mapping) else None
            if isinstance(clickables, list) and clickables:
                page_asins = [str(c).strip() for c in clickables if is_asin(str(c))]
            else:
                page_asins = extract_page_asins(obs_after)
            if search_count_seen == 1:
                first_search_page_asins = page_asins
                if tid in page_asins:
                    first_search_target_visible = True
                    first_search_target_rank = page_asins.index(tid) + 1
            else:
                if tid in page_asins:
                    any_rewrite_target_visible = True
        elif kind == "click":
            low = arg.lower()
            if is_asin(arg):
                current_asin = arg
                clicked_asins.append(arg)
                if first_click_asin is None:
                    first_click_asin = arg
                    if first_search_page_asins and arg in first_search_page_asins:
                        first_click_rank_on_p1 = first_search_page_asins.index(arg) + 1
                    if first_search_target_visible and arg != tid:
                        target_visible_on_first_search_but_chose_other = True
            elif low in ("features", "description", "reviews"):
                subpage_clicks.append(low)
                key = (current_asin, low)
                if key in seen_item_subpages:
                    repeated_subpage_clicks += 1
                seen_item_subpages.add(key)
                # Observable no-new-info heuristic: features empty, or description body already contained in preceding detail page (title-only repeat)
                after_prev = obs_after.split("< Prev [SEP]")[-1] if "< Prev [SEP]" in obs_after else obs_after
                core = after_prev.split("搜索功能是否可用")[0].strip()
                if not core or len(core) < 5:
                    subpage_no_new_info += 1
                elif low == "description" and core in obs_before:
                    subpage_no_new_info += 1

    unique_searches = list(dict.fromkeys(s.strip().lower() for s in searches))
    unique_asins = list(dict.fromkeys(clicked_asins))
    reached_target = tid in set(clicked_asins)
    first_click_wrong = first_click_asin is not None and first_click_asin != tid
    wrong_entries = sum(1 for a in clicked_asins if a != tid)
    multi_item_explore = len(unique_asins) >= 2
    backtracked_after_wrong_first = first_click_wrong and (len(unique_asins) >= 2 or len(unique_searches) >= 2)
    recovered_after_wrong_first = first_click_wrong and (float(m.get("r_succ", 0.0)) >= 1.0)
    abandoned_target = reached_target and (float(m.get("r_succ", 0.0)) < 1.0) and (
        (clicked_asins and clicked_asins[-1] != tid) or status != "terminal_unsuccessful"
    )

    first_search_has_price_noise = bool(searches and PRICE_NOISE_RE.search(searches[0]))
    rewrote_query = len(unique_searches) >= 2
    removed_price_noise_in_rewrite = (
        first_search_has_price_noise
        and rewrote_query
        and any(not PRICE_NOISE_RE.search(q) for q in searches[1:])
    )

    # Split Thought vs Action token/char length from raw responses
    thought_chars = 0
    action_chars = 0
    total_gen_tokens = 0
    for r in ep_resps:
        txt = str(r.get("visible_response") or "")
        total_gen_tokens += int(r.get("generated_tokens") or 0)
        idx_a = txt.rfind("Action:")
        if idx_a != -1:
            thought_chars += len(txt[:idx_a])
            action_chars += len(txt[idx_a:])
        else:
            thought_chars += len(txt)

    return {
        "task_id": tid,
        "status": status,
        "r_succ": float(m.get("r_succ", 0.0)),
        "r_strict": float(m.get("r_strict", 0.0)),
        "r_loose": float(m.get("r_loose", 0.0)),
        "r_finish": float(m.get("r_finish", 0.0)),
        "r_option": float(m.get("r_option", 0.0)),
        "r_attribute": float(m.get("r_attribute", 0.0)),
        "r_category": float(m.get("r_category", 0.0)),
        "r_price": float(m.get("r_price", 0.0)),
        "steps": int(ep.get("steps") or len(actions)),
        "wall_time_s": float(ep.get("wall_time_s") or 0.0),
        "generated_tokens": int(ep.get("generated_tokens") or total_gen_tokens),
        "input_tokens": int(ep.get("input_tokens") or 0),
        "thought_chars": thought_chars,
        "action_chars": action_chars,
        # Observable behavioral metrics
        "num_searches": len(searches),
        "num_unique_searches": len(unique_searches),
        "rewrote_query": rewrote_query,
        "first_search_has_price_noise": first_search_has_price_noise,
        "removed_price_noise_in_rewrite": removed_price_noise_in_rewrite,
        "num_item_clicks": len(clicked_asins),
        "num_unique_items": len(unique_asins),
        "multi_item_explore": multi_item_explore,
        "num_subpage_clicks": len(subpage_clicks),
        "subpage_features_clicks": subpage_clicks.count("features"),
        "subpage_description_clicks": subpage_clicks.count("description"),
        "subpage_reviews_clicks": subpage_clicks.count("reviews"),
        "has_any_subpage": len(subpage_clicks) > 0,
        "has_both_features_and_desc": ("features" in subpage_clicks and "description" in subpage_clicks),
        "subpage_no_new_info_clicks": subpage_no_new_info,
        "repeated_same_subpage_clicks": repeated_subpage_clicks,
        "first_click_rank_on_p1": first_click_rank_on_p1,
        "interventions": interventions,
        "m1_norm": m1_norm,
        "m4_repeat_search": m4_repeat_search,
        "m4_alt_search": m4_alt_search,
        "m4_redundant_reclick": m4_redundant_reclick,
        "m4_soft_invalid_recovery": m4_soft_invalid_recovery,
        "m4_budget_exhausted": m4_budget_exhausted,
        "loop_abort_reason": loop_abort_reason,
        "action_valid_false_all_local_blocks": action_valid_false_all_local_blocks,
        # Hidden-target / diagnostic mechanism metrics
        "first_search_target_visible": first_search_target_visible,
        "first_search_target_rank": first_search_target_rank,
        "target_visible_but_chose_other": target_visible_on_first_search_but_chose_other,
        "any_rewrite_target_visible": any_rewrite_target_visible,
        "reached_target": reached_target,
        "first_click_wrong": first_click_wrong,
        "wrong_entries": wrong_entries,
        "backtracked_after_wrong_first": backtracked_after_wrong_first,
        "recovered_after_wrong_first": recovered_after_wrong_first,
        "abandoned_target": abandoned_target,
        "option_exact_on_target": reached_target and (float(m.get("r_option", 0.0)) >= 1.0),
        "wrong_item_purchase": (status == "terminal_unsuccessful") and (not reached_target or (clicked_asins and clicked_asins[-1] != tid)),
        "right_item_wrong_option_or_price": (status == "terminal_unsuccessful") and bool(clicked_asins and clicked_asins[-1] == tid),
    }


def load_run_behaviors(eval_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    ident = json.loads((eval_dir / "eval_identity.json").read_text(encoding="utf-8"))
    summ = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    eps = read_jsonl(eval_dir / "episodes.jsonl")
    turns = read_jsonl(eval_dir / "turns.jsonl")
    resps = read_jsonl(eval_dir / "responses.jsonl")
    assert len(eps) == 256, f"Expected 256 episodes in {eval_dir}, got {len(eps)}"

    turns_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in turns:
        turns_by_tid[str(t["task_id"])].append(t)
    resps_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in resps:
        resps_by_tid[str(r["task_id"])].append(r)

    beh_by_tid = {}
    for ep in eps:
        tid = str(ep["task_id"])
        beh_by_tid[tid] = extract_episode_behavior(ep, turns_by_tid[tid], resps_by_tid[tid])
    return ident, beh_by_tid, summ


def paired_comparison(base_map: dict[str, dict[str, Any]], cand_map: dict[str, dict[str, Any]], task_ids: list[str], seed: int) -> dict[str, Any]:
    ss = sf = fs = ff = 0
    diffs = []
    metric_deltas = {}
    for mkey in ("r_succ", "r_strict", "r_loose", "r_finish", "r_option", "r_attribute", "r_category", "r_price"):
        b_vals = [base_map[t][mkey] for t in task_ids]
        c_vals = [cand_map[t][mkey] for t in task_ids]
        d_vals = [c - b for b, c in zip(b_vals, c_vals)]
        ci_lo, ci_hi = bootstrap_ci(d_vals, seed=seed)
        metric_deltas[mkey] = {
            "e1_mean": round(sum(b_vals) / len(b_vals), 6),
            "a4a_mean": round(sum(c_vals) / len(c_vals), 6),
            "delta": round(sum(d_vals) / len(d_vals), 6),
            "delta_pp": round(100.0 * sum(d_vals) / len(d_vals), 2),
            "ci_95_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        }
    for t in task_ids:
        b = base_map[t]["r_succ"] >= 1.0
        c = cand_map[t]["r_succ"] >= 1.0
        diffs.append((1.0 if c else 0.0) - (1.0 if b else 0.0))
        if b and c:
            ss += 1
        elif b and not c:
            sf += 1
        elif not b and c:
            fs += 1
        else:
            ff += 1
    ci_lo, ci_hi = bootstrap_ci(diffs, seed=seed)
    return {
        "n_tasks": len(task_ids),
        "e1_success_count": ss + sf,
        "a4a_success_count": ss + fs,
        "e1_r_succ_pct": round(100.0 * (ss + sf) / len(task_ids), 2),
        "a4a_r_succ_pct": round(100.0 * (ss + fs) / len(task_ids), 2),
        "contingency": {
            "S_to_S": ss,
            "S_to_F": sf,
            "F_to_S": fs,
            "F_to_F": ff,
        },
        "net_gain_tasks": fs - sf,
        "net_delta_pp": round(100.0 * (fs - sf) / len(task_ids), 2),
        "paired_bootstrap_95_ci_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "mcnemar_exact_p": round(exact_mcnemar_p(fs, sf), 6),
        "flip_rate_pct": round(100.0 * (fs + sf) / len(task_ids), 2),
        "all_metrics": metric_deltas,
    }


def summarize_behavior(beh_map: dict[str, dict[str, Any]], task_ids: list[str], task_attrs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [beh_map[t] for t in task_ids]
    n = len(rows)

    def rate(cond_list: list[bool]) -> dict[str, Any]:
        k = sum(1 for x in cond_list if x)
        d = len(cond_list)
        return {"count": k, "denom": d, "pct": round(100.0 * k / d, 2) if d else None}

    p1_vis = [r for r in rows if r["first_search_target_visible"]]
    p1_miss = [r for r in rows if not r["first_search_target_visible"]]
    p1_miss_rewrote = [r for r in p1_miss if r["rewrote_query"]]
    wrong_first = [r for r in rows if r["first_click_wrong"]]
    reached = [r for r in rows if r["reached_target"]]
    price_noise_first = [r for r in rows if r["first_search_has_price_noise"]]
    ranks = [r["first_click_rank_on_p1"] for r in rows if r["first_click_rank_on_p1"] is not None]

    # Fixed task attribute slices (from Catalog-Fine — NO dynamic denominator drift!)
    fixed_slices = {}
    for slice_name, pred in [
        ("single_option_group_tasks", lambda a: a["n_opt_groups"] == 1),
        ("multi_option_group_tasks", lambda a: a["n_opt_groups"] >= 2),
        ("has_single_value_option_group", lambda a: a["has_single_val_group"]),
        ("no_option_group_tasks", lambda a: a["n_opt_groups"] == 0),
        ("has_explicit_budget", lambda a: a["has_budget"]),
    ]:
        tids = [t for t in task_ids if pred(task_attrs[t])]
        sub = [beh_map[t] for t in tids]
        fixed_slices[slice_name] = {
            "n_tasks": len(sub),
            "r_succ_pct": round(100.0 * sum(r["r_succ"] for r in sub) / len(sub), 2) if sub else None,
            "r_option_pct": round(100.0 * sum(r["r_option"] for r in sub) / len(sub), 2) if sub else None,
            "r_price_pct": round(100.0 * sum(r["r_price"] for r in sub) / len(sub), 2) if sub else None,
            "mean_steps": round(sum(r["steps"] for r in sub) / len(sub), 2) if sub else None,
        }

    return {
        "observable_behavior": {
            "steps": dist_stats([float(r["steps"]) for r in rows], 2),
            "wall_time_s": dist_stats([float(r["wall_time_s"]) for r in rows], 2),
            "generated_tokens": dist_stats([float(r["generated_tokens"]) for r in rows], 1),
            "thought_chars": dist_stats([float(r["thought_chars"]) for r in rows], 1),
            "action_chars": dist_stats([float(r["action_chars"]) for r in rows], 1),
            "status_counts": dict(Counter(r["status"] for r in rows)),
            "max_steps_count": sum(1 for r in rows if r["status"] == "max_steps"),
            "loop_aborted_count": sum(1 for r in rows if r["status"] == "loop_aborted"),
            "loop_aborted_by_reason": dict(Counter(str(r["loop_abort_reason"]) for r in rows if r["status"] == "loop_aborted")),
            "context_limit_count": sum(1 for r in rows if r["status"] == "context_limit"),
            "invalid_action_exhausted_count": sum(1 for r in rows if r["status"] == "invalid_action_exhausted"),
            "total_interventions": sum(r["interventions"] for r in rows),
            "total_m1_normalizations": sum(r["m1_norm"] for r in rows),
            "total_m4_repeat_search": sum(r["m4_repeat_search"] for r in rows),
            "total_m4_alternating_search": sum(r["m4_alt_search"] for r in rows),
            "total_m4_redundant_reclick": sum(r["m4_redundant_reclick"] for r in rows),
            "episodes_with_m4_redundant_reclick": sum(1 for r in rows if r["m4_redundant_reclick"] > 0),
            "total_m4_raw_invalid_or_unmatched_turns": sum(r["m4_soft_invalid_recovery"] for r in rows),
            "total_m4_budget_exhausted_terminations": sum(r["m4_budget_exhausted"] for r in rows),
            "total_action_valid_false_turns_including_loop_guards": sum(r["action_valid_false_all_local_blocks"] for r in rows),
            "first_click_rank_on_p1": dist_stats([float(x) for x in ranks], 2),
            "multi_item_exploration_rate": rate([r["multi_item_explore"] for r in rows]),
            "mean_unique_items_clicked": round(sum(r["num_unique_items"] for r in rows) / n, 3),
            "query_rewrite_rate": rate([r["rewrote_query"] for r in rows]),
            "first_search_price_noise_rate": rate([r["first_search_has_price_noise"] for r in rows]),
            "removed_price_noise_given_noisy_first_search": rate([r["removed_price_noise_in_rewrite"] for r in price_noise_first]),
            "any_subpage_visit_rate": rate([r["has_any_subpage"] for r in rows]),
            "both_features_and_desc_rate": rate([r["has_both_features_and_desc"] for r in rows]),
            "total_subpage_clicks": sum(r["num_subpage_clicks"] for r in rows),
            "subpage_breakdown": {
                "features": sum(r["subpage_features_clicks"] for r in rows),
                "description": sum(r["subpage_description_clicks"] for r in rows),
                "reviews": sum(r["subpage_reviews_clicks"] for r in rows),
            },
            "subpage_no_new_info_clicks": sum(r["subpage_no_new_info_clicks"] for r in rows),
            "repeated_same_subpage_clicks": sum(r["repeated_same_subpage_clicks"] for r in rows),
        },
        "hidden_target_and_heuristic_mechanisms": {
            "note": "Metrics below rely on offline hidden target ASIN or conditional dynamic denominators; interpret as diagnostic mechanism indicators.",
            "A_first_search_p1_target_recall": rate([r["first_search_target_visible"] for r in rows]),
            "A_target_visible_p1_but_chose_other": rate([r["target_visible_but_chose_other"] for r in p1_vis]),
            "B_reached_target_rate": rate([r["reached_target"] for r in rows]),
            "B_wrong_first_click_rate": rate([r["first_click_wrong"] for r in rows]),
            "B_total_wrong_item_entries": sum(r["wrong_entries"] for r in rows),
            "B_backtrack_given_wrong_first_click": rate([r["backtracked_after_wrong_first"] for r in wrong_first]),
            "B_recovery_success_given_wrong_first_click": rate([r["recovered_after_wrong_first"] for r in wrong_first]),
            "B_target_abandonment_given_reached_target": rate([r["abandoned_target"] for r in reached]),
            "C_option_exact_given_reached_target": rate([r["option_exact_on_target"] for r in reached]),
            "C_wrong_item_purchase_rate": rate([r["wrong_item_purchase"] for r in rows]),
            "C_right_item_wrong_option_or_price_rate": rate([r["right_item_wrong_option_or_price"] for r in rows]),
            "G_rewrite_recall_given_p1_miss_and_rewrote": rate([r["any_rewrite_target_visible"] for r in p1_miss_rewrote]),
            "G_rewrite_rate_given_p1_miss": rate([r["rewrote_query"] for r in p1_miss]),
        },
        "fixed_task_attribute_slices": fixed_slices,
    }


def main() -> int:
    A4A_OUT.mkdir(parents=True, exist_ok=True)
    dev_rows = read_jsonl(DEV_256_JSONL)
    task_ids = [str(r["task_id"]) for r in dev_rows]
    assert len(task_ids) == 256

    # Load Catalog-Fine fixed task attributes (via canonical eval_v2_report loader)
    cat_feats = load_catalog_task_features(CATALOG_PATH)
    task_attrs = {}
    for r in dev_rows:
        tid = str(r["task_id"])
        cf = cat_feats.get(tid) or {}
        instr = str(r.get("instruction_simple") or r.get("instruction_text") or "")
        has_budget = bool(re.search(r"\d+\s*(?:元|块|以内|以下|左右|预算)", instr))
        task_attrs[tid] = {
            "n_opt_groups": int(cf.get("n_opt_groups") or 0),
            "n_goal_opts": int(cf.get("n_goal_opts") or 0),
            "has_single_val_group": bool(cf.get("has_single_val_group")),
            "has_budget": has_budget,
            "category": str(cf.get("domain_zh") or r.get("category") or cf.get("category") or "unknown"),
        }

    idents, maps, summs = {}, {}, {}
    for k, d in RUN_DIRS.items():
        idents[k], maps[k], summs[k] = load_run_behaviors(d)

    # Verify strict environment & harness identity across all 4 runs
    for k, ident in idents.items():
        assert ident["harness"]["harness_version"] == "v2.2-v2_default", k
        assert ident["harness"]["harness_config_sha256"] == "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9", k
        assert ident["env_train_rng"]["formal_eval_seed"] == 1, k
        assert ident["task_manifest_sha256"] == "48b4ca7832826e447962824097e5f9756d4286a58be4edcd70ef28edfa50b424", k
        assert ident["diagnostic_only"] is True and ident["merge_into_formal_results"] is False, k

    # Paired stats per schedule
    sched1_cmp = paired_comparison(maps["e1_s1"], maps["a4a_s1"], task_ids, seed=20261219)
    sched2_cmp = paired_comparison(maps["e1_s2"], maps["a4a_s2"], task_ids, seed=20261220)
    e1_self_cmp = paired_comparison(maps["e1_s1"], maps["e1_s2"], task_ids, seed=20261221)
    a4a_self_cmp = paired_comparison(maps["a4a_s1"], maps["a4a_s2"], task_ids, seed=20261222)

    # Joint 2-schedule task-clustered paired analysis (N=256 task clusters, preserving both seeds & both models!)
    task_avg_e1 = []
    task_avg_a4a = []
    task_avg_diffs = []
    e1_pass2 = 0
    a4a_pass2 = 0
    e1_both2 = 0
    a4a_both2 = 0
    for t in task_ids:
        e1_1 = 1.0 if maps["e1_s1"][t]["r_succ"] >= 1.0 else 0.0
        e1_2 = 1.0 if maps["e1_s2"][t]["r_succ"] >= 1.0 else 0.0
        a_1 = 1.0 if maps["a4a_s1"][t]["r_succ"] >= 1.0 else 0.0
        a_2 = 1.0 if maps["a4a_s2"][t]["r_succ"] >= 1.0 else 0.0
        m_e1 = 0.5 * (e1_1 + e1_2)
        m_a = 0.5 * (a_1 + a_2)
        task_avg_e1.append(m_e1)
        task_avg_a4a.append(m_a)
        task_avg_diffs.append(m_a - m_e1)
        if e1_1 or e1_2:
            e1_pass2 += 1
        if a_1 or a_2:
            a4a_pass2 += 1
        if e1_1 and e1_2:
            e1_both2 += 1
        if a_1 and a_2:
            a4a_both2 += 1

    joint_ci_lo, joint_ci_hi = bootstrap_ci(task_avg_diffs, n_boot=10000, seed=20261223)
    joint_delta_pp = round(100.0 * sum(task_avg_diffs) / len(task_avg_diffs), 2)

    # Also compute task-clustered bootstrap CI for secondary metrics averaged across both seeds
    joint_secondary = {}
    for mkey in ("r_strict", "r_loose", "r_finish", "r_option", "r_attribute", "r_category", "r_price"):
        e1_avg = [0.5 * (maps["e1_s1"][t][mkey] + maps["e1_s2"][t][mkey]) for t in task_ids]
        a_avg = [0.5 * (maps["a4a_s1"][t][mkey] + maps["a4a_s2"][t][mkey]) for t in task_ids]
        diffs = [a - e for a, e in zip(a_avg, e1_avg)]
        lo, hi = bootstrap_ci(diffs, n_boot=10000, seed=20261224)
        joint_secondary[mkey] = {
            "e1_2seed_mean_pct": round(100.0 * sum(e1_avg) / len(e1_avg), 2),
            "a4a_2seed_mean_pct": round(100.0 * sum(a_avg) / len(a_avg), 2),
            "delta_pp": round(100.0 * sum(diffs) / len(diffs), 2),
            "cluster_bootstrap_95_ci_pp": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        }

    # Forgetting check on fixed baseline E1-winning sets
    e1_s1_winners = [t for t in task_ids if maps["e1_s1"][t]["r_succ"] >= 1.0]
    e1_both_winners = [t for t in task_ids if maps["e1_s1"][t]["r_succ"] >= 1.0 and maps["e1_s2"][t]["r_succ"] >= 1.0]
    e1_both_losers = [t for t in task_ids if maps["e1_s1"][t]["r_succ"] < 1.0 and maps["e1_s2"][t]["r_succ"] < 1.0]

    forgetting_analysis = {
        "on_e1_sched1_winners_n155": {
            "n_tasks": len(e1_s1_winners),
            "e1_s2_retention_pct": round(100.0 * sum(maps["e1_s2"][t]["r_succ"] >= 1.0 for t in e1_s1_winners) / len(e1_s1_winners), 2),
            "a4a_s1_retention_pct": round(100.0 * sum(maps["a4a_s1"][t]["r_succ"] >= 1.0 for t in e1_s1_winners) / len(e1_s1_winners), 2),
            "a4a_s2_retention_pct": round(100.0 * sum(maps["a4a_s2"][t]["r_succ"] >= 1.0 for t in e1_s1_winners) / len(e1_s1_winners), 2),
        },
        "on_e1_both_seed_winners": {
            "n_tasks": len(e1_both_winners),
            "a4a_s1_win_pct": round(100.0 * sum(maps["a4a_s1"][t]["r_succ"] >= 1.0 for t in e1_both_winners) / len(e1_both_winners), 2),
            "a4a_s2_win_pct": round(100.0 * sum(maps["a4a_s2"][t]["r_succ"] >= 1.0 for t in e1_both_winners) / len(e1_both_winners), 2),
            "a4a_both_seeds_lost_count": sum(
                maps["a4a_s1"][t]["r_succ"] < 1.0 and maps["a4a_s2"][t]["r_succ"] < 1.0 for t in e1_both_winners
            ),
            "a4a_both_seeds_lost_task_ids": [
                t for t in e1_both_winners if maps["a4a_s1"][t]["r_succ"] < 1.0 and maps["a4a_s2"][t]["r_succ"] < 1.0
            ],
        },
        "on_e1_both_seed_losers": {
            "n_tasks": len(e1_both_losers),
            "a4a_s1_win_pct": round(100.0 * sum(maps["a4a_s1"][t]["r_succ"] >= 1.0 for t in e1_both_losers) / len(e1_both_losers), 2),
            "a4a_s2_win_pct": round(100.0 * sum(maps["a4a_s2"][t]["r_succ"] >= 1.0 for t in e1_both_losers) / len(e1_both_losers), 2),
            "a4a_both_seeds_won_count": sum(
                maps["a4a_s1"][t]["r_succ"] >= 1.0 and maps["a4a_s2"][t]["r_succ"] >= 1.0 for t in e1_both_losers
            ),
            "a4a_both_seeds_won_task_ids": [
                t for t in e1_both_losers if maps["a4a_s1"][t]["r_succ"] >= 1.0 and maps["a4a_s2"][t]["r_succ"] >= 1.0
            ],
        },
    }

    behaviors = {k: summarize_behavior(maps[k], task_ids, task_attrs) for k in RUN_DIRS}

    # Also run official Eval V2 compare_eval_runs for both schedules
    cat_feats = load_catalog_task_features(CATALOG_PATH)
    for sched_label, base_k, cand_k in [("sched1", "e1_s1", "a4a_s1"), ("sched2", "e1_s2", "a4a_s2")]:
        b_run = load_eval_run(RUN_DIRS[base_k], label=f"E1-{sched_label}")
        c_run = load_eval_run(RUN_DIRS[cand_k], label=f"E1-A4a-Continue-v1-{sched_label}")
        rep = compare_eval_runs(b_run, c_run, task_features=cat_feats)
        (A4A_OUT / f"eval_v2_{sched_label}_e1_vs_a4a.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (A4A_OUT / f"eval_v2_{sched_label}_e1_vs_a4a.md").write_text(
            render_markdown_report(rep), encoding="utf-8"
        )

    # Write 256-row paired CSV for independent statistical verification
    csv_path = A4A_OUT / "dev256_paired_2models_2seeds.csv"
    fieldnames = [
        "manifest_index", "task_id", "category", "n_opt_groups", "has_single_val_group", "has_budget",
        "e1_s1_succ", "a4a_s1_succ", "e1_s2_succ", "a4a_s2_succ",
        "e1_2seed_mean", "a4a_2seed_mean", "delta_2seed_mean",
        "e1_s1_steps", "a4a_s1_steps", "e1_s2_steps", "a4a_s2_steps",
        "e1_s1_status", "a4a_s1_status", "e1_s2_status", "a4a_s2_status",
        "e1_s1_subpages", "a4a_s1_subpages", "e1_s2_subpages", "a4a_s2_subpages",
        "e1_s1_rewrote", "a4a_s1_rewrote", "e1_s2_rewrote", "a4a_s2_rewrote",
        "e1_s1_reached", "a4a_s1_reached", "e1_s2_reached", "a4a_s2_reached",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for idx, t in enumerate(task_ids):
            e11, a11, e12, a12 = maps["e1_s1"][t], maps["a4a_s1"][t], maps["e1_s2"][t], maps["a4a_s2"][t]
            m_e1 = 0.5 * (int(e11["r_succ"] >= 1.0) + int(e12["r_succ"] >= 1.0))
            m_a = 0.5 * (int(a11["r_succ"] >= 1.0) + int(a12["r_succ"] >= 1.0))
            w.writerow({
                "manifest_index": idx,
                "task_id": t,
                "category": task_attrs[t]["category"],
                "n_opt_groups": task_attrs[t]["n_opt_groups"],
                "has_single_val_group": task_attrs[t]["has_single_val_group"],
                "has_budget": task_attrs[t]["has_budget"],
                "e1_s1_succ": int(e11["r_succ"] >= 1.0),
                "a4a_s1_succ": int(a11["r_succ"] >= 1.0),
                "e1_s2_succ": int(e12["r_succ"] >= 1.0),
                "a4a_s2_succ": int(a12["r_succ"] >= 1.0),
                "e1_2seed_mean": m_e1,
                "a4a_2seed_mean": m_a,
                "delta_2seed_mean": m_a - m_e1,
                "e1_s1_steps": e11["steps"],
                "a4a_s1_steps": a11["steps"],
                "e1_s2_steps": e12["steps"],
                "a4a_s2_steps": a12["steps"],
                "e1_s1_status": e11["status"],
                "a4a_s1_status": a11["status"],
                "e1_s2_status": e12["status"],
                "a4a_s2_status": a12["status"],
                "e1_s1_subpages": e11["num_subpage_clicks"],
                "a4a_s1_subpages": a11["num_subpage_clicks"],
                "e1_s2_subpages": e12["num_subpage_clicks"],
                "a4a_s2_subpages": a12["num_subpage_clicks"],
                "e1_s1_rewrote": int(e11["rewrote_query"]),
                "a4a_s1_rewrote": int(a11["rewrote_query"]),
                "e1_s2_rewrote": int(e12["rewrote_query"]),
                "a4a_s2_rewrote": int(a12["rewrote_query"]),
                "e1_s1_reached": int(e11["reached_target"]),
                "a4a_s1_reached": int(a11["reached_target"]),
                "e1_s2_reached": int(e12["reached_target"]),
                "a4a_s2_reached": int(a12["reached_target"]),
            })

    report = {
        "schema_version": "stage-a4a-paired-eval-analysis-v1",
        "diagnostic_only": True,
        "merge_into_formal_results": False,
        "run_references": {
            k: {
                "eval_dir": str(d),
                "base_seed": idents[k]["base_seed"],
                "env_train_seed": idents[k]["env_train_rng"]["formal_eval_seed"],
                "episodes_sha256": sha256_file(d / "episodes.jsonl"),
                "turns_sha256": sha256_file(d / "turns.jsonl"),
                "summary_sha256": sha256_file(d / "summary.json"),
                "infrastructure_errors": summs[k]["diagnostics"]["infrastructure_errors"],
                "wall_time_s": round(summs[k]["diagnostics"]["completed_episode_wall_s"], 2),
            }
            for k, d in RUN_DIRS.items()
        },
        "schedule_1_paired": sched1_cmp,
        "schedule_2_paired": sched2_cmp,
        "joint_2seed_task_clustered": {
            "clustering_unit": "task_id (N=256 clusters; 4 paired observations per cluster; NOT treated as 512 independent tasks)",
            "e1_2seed_avg_r_succ_pct": round(100.0 * sum(task_avg_e1) / len(task_avg_e1), 2),
            "a4a_2seed_avg_r_succ_pct": round(100.0 * sum(task_avg_a4a) / len(task_avg_a4a), 2),
            "paired_delta_r_succ_pp": joint_delta_pp,
            "task_clustered_bootstrap_95_ci_pp": [round(100.0 * joint_ci_lo, 2), round(100.0 * joint_ci_hi, 2)],
            "directional_consistency": {
                "sched1_delta_pp": sched1_cmp["net_delta_pp"],
                "sched2_delta_pp": sched2_cmp["net_delta_pp"],
                "same_direction_both_schedules": (sched1_cmp["net_delta_pp"] > 0 and sched2_cmp["net_delta_pp"] > 0)
                or (sched1_cmp["net_delta_pp"] < 0 and sched2_cmp["net_delta_pp"] < 0),
            },
            "supplementary_pass_at_2_and_both_seed_success": {
                "note": "Pass@2 and Both-Seed-Success are supplementary multi-seed diagnostics and MUST NOT be conflated with seed-averaged Pass@1.",
                "e1_pass_at_2_count": e1_pass2,
                "e1_pass_at_2_pct": round(100.0 * e1_pass2 / 256, 2),
                "a4a_pass_at_2_count": a4a_pass2,
                "a4a_pass_at_2_pct": round(100.0 * a4a_pass2 / 256, 2),
                "e1_both_seeds_success_count": e1_both2,
                "e1_both_seeds_success_pct": round(100.0 * e1_both2 / 256, 2),
                "a4a_both_seeds_success_count": a4a_both2,
                "a4a_both_seeds_success_pct": round(100.0 * a4a_both2 / 256, 2),
            },
            "secondary_metrics_2seed_clustered": joint_secondary,
        },
        "randomness_reference_within_model": {
            "e1_sched1_vs_sched2": e1_self_cmp,
            "a4a_sched1_vs_sched2": a4a_self_cmp,
        },
        "forgetting_and_gain_analysis": forgetting_analysis,
        "behavioral_analysis": behaviors,
    }
    out_json = A4A_OUT / "paired_stats_and_behavioral_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== STAGE A4a PAIRED EVALUATION SUMMARY ===")
    print(f"Schedule 1 (base_seed=1)   : E1={sched1_cmp['e1_success_count']}/256 ({sched1_cmp['e1_r_succ_pct']}%) vs A4a={sched1_cmp['a4a_success_count']}/256 ({sched1_cmp['a4a_r_succ_pct']}%) | delta={sched1_cmp['net_delta_pp']:+.2f} pp, 95% CI={sched1_cmp['paired_bootstrap_95_ci_pp']}, McNemar p={sched1_cmp['mcnemar_exact_p']}, S->F={sched1_cmp['contingency']['S_to_F']}, F->S={sched1_cmp['contingency']['F_to_S']}")
    print(f"Schedule 2 (base_seed=1001): E1={sched2_cmp['e1_success_count']}/256 ({sched2_cmp['e1_r_succ_pct']}%) vs A4a={sched2_cmp['a4a_success_count']}/256 ({sched2_cmp['a4a_r_succ_pct']}%) | delta={sched2_cmp['net_delta_pp']:+.2f} pp, 95% CI={sched2_cmp['paired_bootstrap_95_ci_pp']}, McNemar p={sched2_cmp['mcnemar_exact_p']}, S->F={sched2_cmp['contingency']['S_to_F']}, F->S={sched2_cmp['contingency']['F_to_S']}")
    print(f"Joint 2-Seed Clustered     : E1={report['joint_2seed_task_clustered']['e1_2seed_avg_r_succ_pct']}% vs A4a={report['joint_2seed_task_clustered']['a4a_2seed_avg_r_succ_pct']}% | delta={joint_delta_pp:+.2f} pp, cluster 95% CI={report['joint_2seed_task_clustered']['task_clustered_bootstrap_95_ci_pp']}")
    print(f"E1 Self-Variance (S1 vs S2): delta={e1_self_cmp['net_delta_pp']:+.2f} pp, flip_rate={e1_self_cmp['flip_rate_pct']}% (S->F={e1_self_cmp['contingency']['S_to_F']}, F->S={e1_self_cmp['contingency']['F_to_S']})")
    print(f"Pass@2: E1={e1_pass2}/256 ({round(100*e1_pass2/256,2)}%) vs A4a={a4a_pass2}/256 ({round(100*a4a_pass2/256,2)}%) | Both-Seeds: E1={e1_both2}/256 vs A4a={a4a_both2}/256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
