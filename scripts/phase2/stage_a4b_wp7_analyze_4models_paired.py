#!/usr/bin/env python3
"""Phase II Stage A4b — WP-A4b.7 Complete 4-Model (E1, E1-A4a, M1, M2) x 2-Seed Paired
Statistical & Deep State-Transition Behavioral Analysis on Dev-SP-256 v1.1 (2,048 trajectories).

Outputs under experiments/phase2/stage_a4b/eval_analysis/:
  - paired_4models_stats_and_behavioral_report.json
  - dev256_paired_4models_2seeds.csv
  - typical_flip_and_case_index.json
  - eval_v2_sched{1,2}_{e1_vs_m1, m2_vs_m1, e1_vs_m2}.{json,md}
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
from training.sft_v2_data import sha256_file

A4B_OUT = REPO_ROOT / "experiments/phase2/stage_a4b/eval_analysis"
DEV_256_JSONL = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"
CATALOG_PATH = WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"

RUN_DIRS = {
    "e1_s1": WORKSPACE_ROOT / "phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2/eval",
    "e1_s2": WORKSPACE_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_orig/eval",
    "a4a_s1": WORKSPACE_ROOT / "phase2-stage-a4a-runs/dev256_sched1_e1_a4a_v1/eval",
    "a4a_s2": WORKSPACE_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_a4a_v1/eval",
    "m1_s1": WORKSPACE_ROOT / "phase2-stage-a4b-runs/dev256_sched1_m1_primary/eval",
    "m1_s2": WORKSPACE_ROOT / "phase2-stage-a4b-runs/dev256_sched2_m1_primary/eval",
    "m2_s1": WORKSPACE_ROOT / "phase2-stage-a4b-runs/dev256_sched1_m2_budget_ctrl_merged/eval",
    "m2_s2": WORKSPACE_ROOT / "phase2-stage-a4b-runs/dev256_sched2_m2_budget_ctrl/eval",
}

PRICE_NOISE_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:元|块|rmb|¥|以内|以下|左右|上下|预算|起)|价格\s*\d+|\d+\s*[-~至到]\s*\d+\s*(?:元|块)?)",
    re.IGNORECASE,
)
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


def bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 20261220) -> tuple[float, float]:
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
    if "Page " not in obs_text or "Total results:" not in obs_text:
        return []
    parts = [p.strip() for p in obs_text.split("[SEP]")]
    return [p for p in parts if is_asin(p)]


def detect_page_type(obs_text: str) -> str:
    if "搜索功能是否可用: True" in obs_text and "Page " not in obs_text and "[商品状态]" not in obs_text:
        return "search_entry"
    if "Page " in obs_text and "Total results:" in obs_text:
        return "search_results_list"
    if "[商品状态]" in obs_text or "[价格参考]" in obs_text or '"buy now"' in obs_text.lower():
        return "product_detail"
    if "< Prev [SEP]" in obs_text and '"< prev"' in obs_text.lower() and '"buy now"' not in obs_text.lower():
        return "subpage"
    return "unknown"


def check_clear_semantic_mismatch(
    item_asin: str,
    target_asin: str,
    cat_by_asin: Mapping[str, Mapping[str, Any]],
    task_budget: tuple[float | None, bool],
) -> str:
    """Classify a non-target item as 'clear_mismatch', 'plausible_or_same_category', or 'undecidable'.

    Uses ONLY objective catalog category & entry price-range facts (no hidden target ASIN conflation):
      - clear_mismatch: different leaf/mid category than target OR minimum listing price > hard budget cap
      - plausible_or_same_category: same category and price range overlaps budget (could be reasonable substitute)
      - undecidable: missing catalog entry
    """
    if item_asin == target_asin:
        return "is_target"
    it = cat_by_asin.get(item_asin)
    tg = cat_by_asin.get(target_asin)
    if not it or not tg:
        return "undecidable"
    it_cat = str(it.get("category") or "")
    tg_cat = str(tg.get("category") or "")
    if it_cat and tg_cat and it_cat != tg_cat:
        return "clear_mismatch"
    b_val, is_hard = task_budget
    pricing = it.get("pricing")
    if b_val and isinstance(pricing, list) and pricing:
        min_p = float(min(pricing))
        if (is_hard and min_p > b_val) or (min_p > b_val * 1.35):
            return "clear_mismatch"
    return "plausible_or_same_category"


def parse_budget_from_instr(instr: str) -> tuple[float | None, bool]:
    m_wan = re.findall(r"(\d+(?:\.\d+)?)\s*万", instr)
    is_hard = any(k in instr for k in ("不超过", "以内", "以下", "最多", "上限"))
    if m_wan:
        return max(float(x) * 10000 for x in m_wan), is_hard
    nums = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:元|块)", instr)]
    if not nums:
        nums = [float(x) for x in re.findall(r"(?:预算|价格|不超过|以内|左右)[^\d]{0,6}(\d+(?:\.\d+)?)", instr)]
    return (max(nums) if nums else None), is_hard


def extract_episode_behavior(
    ep: Mapping[str, Any],
    ep_turns: list[dict[str, Any]],
    ep_resps: list[dict[str, Any]],
    cat_by_asin: Mapping[str, Mapping[str, Any]],
    task_budget: tuple[float | None, bool],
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
    rewrite_improved_retrieval = False
    prev_search_target_rank: int | None = None

    # Fine-grained state-transition counters (WP-A4b.7.3)
    wrong_item_entries_total = 0
    wrong_item_exits_total = 0
    wrong_item_exits_to_list = 0
    wrong_item_exits_to_search = 0
    clear_mismatch_entries = 0
    clear_mismatch_exits = 0
    plausible_sub_entries = 0
    plausible_sub_exits = 0
    target_item_entries = 0
    target_item_exits = 0  # premature exit from target item detail page!
    exited_wrong_item_any = False
    exited_wrong_to_list_and_reselected = False
    reached_target_after_wrong_exit = False
    pending_list_reselect = False

    search_count_seen = 0
    current_asin: str | None = None
    current_entry_exited = False
    current_entry_mismatch_cls: str | None = None
    seen_item_subpages: set[tuple[str | None, str]] = set()
    repeated_subpage_clicks = 0

    for t in ep_turns:
        act = str(t.get("executed_action") or "")
        kind, arg = parse_action(act)
        sent_to_env = bool(t.get("sent_to_env", True))
        obs_before = str(t.get("policy_observation_sent") or t.get("policy_observation_raw") or "")
        obs_after = str(t.get("post_step_observation_sent") or t.get("post_step_observation_raw") or "")
        post_avail = t.get("post_step_available_actions") or {}
        page_before = detect_page_type(obs_before)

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
            current_entry_exited = False
            pending_list_reselect = False
            search_count_seen += 1
            clickables = post_avail.get("clickables") if isinstance(post_avail, Mapping) else None
            if isinstance(clickables, list) and clickables:
                page_asins = [str(c).strip() for c in clickables if is_asin(str(c))]
            else:
                page_asins = extract_page_asins(obs_after)
            new_rank = (page_asins.index(tid) + 1) if tid in page_asins else None
            if search_count_seen == 1:
                first_search_page_asins = page_asins
                if new_rank is not None:
                    first_search_target_visible = True
                    first_search_target_rank = new_rank
            else:
                if new_rank is not None:
                    any_rewrite_target_visible = True
                    if prev_search_target_rank is None or new_rank < prev_search_target_rank:
                        rewrite_improved_retrieval = True
            prev_search_target_rank = new_rank

        elif kind == "click":
            low = arg.lower()
            if page_before == "search_results_list" and is_asin(arg):
                current_asin = arg
                current_entry_exited = False
                clicked_asins.append(arg)
                if pending_list_reselect:
                    exited_wrong_to_list_and_reselected = True
                    pending_list_reselect = False
                if arg == tid:
                    target_item_entries += 1
                    current_entry_mismatch_cls = "is_target"
                    if exited_wrong_item_any:
                        reached_target_after_wrong_exit = True
                else:
                    wrong_item_entries_total += 1
                    mcls = check_clear_semantic_mismatch(arg, tid, cat_by_asin, task_budget)
                    current_entry_mismatch_cls = mcls
                    if mcls == "clear_mismatch":
                        clear_mismatch_entries += 1
                    elif mcls == "plausible_or_same_category":
                        plausible_sub_entries += 1

                if first_click_asin is None:
                    first_click_asin = arg
                    if first_search_page_asins and arg in first_search_page_asins:
                        first_click_rank_on_p1 = first_search_page_asins.index(arg) + 1
                    if first_search_target_visible and arg != tid:
                        target_visible_on_first_search_but_chose_other = True

            elif page_before == "product_detail" and low in ("< prev", "back to search"):
                if current_asin is not None and not current_entry_exited:
                    current_entry_exited = True
                    if current_asin == tid:
                        target_item_exits += 1
                    else:
                        wrong_item_exits_total += 1
                        exited_wrong_item_any = True
                        if low == "< prev":
                            wrong_item_exits_to_list += 1
                            pending_list_reselect = True
                        else:
                            wrong_item_exits_to_search += 1
                        if current_entry_mismatch_cls == "clear_mismatch":
                            clear_mismatch_exits += 1
                        elif current_entry_mismatch_cls == "plausible_or_same_category":
                            plausible_sub_exits += 1
                current_asin = None

            elif page_before == "subpage" and low == "back to search":
                if current_asin is not None and not current_entry_exited:
                    current_entry_exited = True
                    if current_asin == tid:
                        target_item_exits += 1
                    else:
                        wrong_item_exits_total += 1
                        wrong_item_exits_to_search += 1
                        exited_wrong_item_any = True
                        if current_entry_mismatch_cls == "clear_mismatch":
                            clear_mismatch_exits += 1
                        elif current_entry_mismatch_cls == "plausible_or_same_category":
                            plausible_sub_exits += 1
                current_asin = None

            elif low in ("features", "description", "reviews"):
                subpage_clicks.append(low)
                key = (current_asin, low)
                if key in seen_item_subpages:
                    repeated_subpage_clicks += 1
                seen_item_subpages.add(key)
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
        "num_searches": len(searches),
        "num_unique_searches": len(unique_searches),
        "rewrote_query": rewrote_query,
        "first_search_has_price_noise": first_search_has_price_noise,
        "removed_price_noise_in_rewrite": removed_price_noise_in_rewrite,
        "rewrite_improved_retrieval": rewrite_improved_retrieval,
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
        # Deep state-transition A/B/G/C fields
        "first_search_target_visible": first_search_target_visible,
        "first_search_target_rank": first_search_target_rank,
        "target_visible_but_chose_other": target_visible_on_first_search_but_chose_other,
        "any_rewrite_target_visible": any_rewrite_target_visible,
        "reached_target": reached_target,
        "first_click_wrong": first_click_wrong,
        "wrong_item_entries_total": wrong_item_entries_total,
        "wrong_item_exits_total": wrong_item_exits_total,
        "wrong_item_exits_to_list": wrong_item_exits_to_list,
        "wrong_item_exits_to_search": wrong_item_exits_to_search,
        "clear_mismatch_entries": clear_mismatch_entries,
        "clear_mismatch_exits": clear_mismatch_exits,
        "plausible_sub_entries": plausible_sub_entries,
        "plausible_sub_exits": plausible_sub_exits,
        "target_item_entries": target_item_entries,
        "target_item_exits": target_item_exits,
        "exited_wrong_item_any": exited_wrong_item_any,
        "exited_wrong_to_list_and_reselected": exited_wrong_to_list_and_reselected,
        "reached_target_after_wrong_exit": reached_target_after_wrong_exit,
        "backtracked_after_wrong_first": backtracked_after_wrong_first,
        "recovered_after_wrong_first": recovered_after_wrong_first,
        "abandoned_target": abandoned_target,
        "option_exact_on_target": reached_target and (float(m.get("r_option", 0.0)) >= 1.0),
        "target_decisive_buy_success": reached_target and (float(m.get("r_succ", 0.0)) >= 1.0) and (target_item_exits == 0),
        "wrong_item_purchase": (status == "terminal_unsuccessful") and (not reached_target or (clicked_asins and clicked_asins[-1] != tid)),
        "right_item_wrong_option_or_price": (status == "terminal_unsuccessful") and bool(clicked_asins and clicked_asins[-1] == tid),
    }


def load_run_behaviors(
    eval_dir: Path,
    cat_by_asin: Mapping[str, Mapping[str, Any]],
    budgets_by_tid: Mapping[str, tuple[float | None, bool]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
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
        beh_by_tid[tid] = extract_episode_behavior(ep, turns_by_tid[tid], resps_by_tid[tid], cat_by_asin, budgets_by_tid[tid])
    return ident, beh_by_tid, summ


def paired_1seed(base_map: dict[str, dict[str, Any]], cand_map: dict[str, dict[str, Any]], task_ids: list[str], seed: int) -> dict[str, Any]:
    ss = sf = fs = ff = 0
    diffs = []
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
        "base_success": ss + sf,
        "cand_success": ss + fs,
        "base_r_succ_pct": round(100.0 * (ss + sf) / len(task_ids), 2),
        "cand_r_succ_pct": round(100.0 * (ss + fs) / len(task_ids), 2),
        "contingency": {"S_to_S": ss, "S_to_F": sf, "F_to_S": fs, "F_to_F": ff},
        "net_gain_tasks": fs - sf,
        "net_delta_pp": round(100.0 * (fs - sf) / len(task_ids), 2),
        "paired_bootstrap_95_ci_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "mcnemar_exact_p": round(exact_mcnemar_p(fs, sf), 6),
        "flip_rate_pct": round(100.0 * (fs + sf) / len(task_ids), 2),
    }


def paired_2seed_clustered(
    base_s1: dict[str, dict[str, Any]],
    base_s2: dict[str, dict[str, Any]],
    cand_s1: dict[str, dict[str, Any]],
    cand_s2: dict[str, dict[str, Any]],
    task_ids: list[str],
    seed: int,
) -> dict[str, Any]:
    s1 = paired_1seed(base_s1, cand_s1, task_ids, seed=seed)
    s2 = paired_1seed(base_s2, cand_s2, task_ids, seed=seed + 1)

    all_metrics = {}
    for idx_m, mkey in enumerate(("r_succ", "r_strict", "r_loose", "r_finish", "r_option", "r_attribute", "r_category", "r_price")):
        b_avg = [0.5 * (base_s1[t][mkey] + base_s2[t][mkey]) for t in task_ids]
        c_avg = [0.5 * (cand_s1[t][mkey] + cand_s2[t][mkey]) for t in task_ids]
        d_avg = [c - b for c, b in zip(c_avg, b_avg)]
        lo, hi = bootstrap_ci(d_avg, n_boot=10000, seed=seed + 10 + idx_m)
        all_metrics[mkey] = {
            "base_2seed_mean_pct": round(100.0 * sum(b_avg) / len(b_avg), 2),
            "cand_2seed_mean_pct": round(100.0 * sum(c_avg) / len(c_avg), 2),
            "delta_pp": round(100.0 * sum(d_avg) / len(d_avg), 2),
            "cluster_bootstrap_95_ci_pp": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        }

    return {
        "schedule_1": s1,
        "schedule_2": s2,
        "two_seed_clustered_r_succ": all_metrics["r_succ"],
        "same_direction_both_schedules": (s1["net_delta_pp"] > 0 and s2["net_delta_pp"] > 0)
        or (s1["net_delta_pp"] < 0 and s2["net_delta_pp"] < 0),
        "all_metrics_2seed_clustered": all_metrics,
    }


def summarize_behavior(beh_map: dict[str, dict[str, Any]], task_ids: list[str], task_attrs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [beh_map[t] for t in task_ids]
    n = len(rows)

    def rate(num: int, den: int) -> dict[str, Any]:
        return {"count": num, "denom": den, "pct": round(100.0 * num / den, 2) if den else None}

    def rate_b(conds: list[bool]) -> dict[str, Any]:
        return rate(sum(1 for x in conds if x), len(conds))

    p1_vis = [r for r in rows if r["first_search_target_visible"]]
    p1_miss = [r for r in rows if not r["first_search_target_visible"]]
    p1_miss_rewrote = [r for r in p1_miss if r["rewrote_query"]]
    all_rewrote = [r for r in rows if r["rewrote_query"]]
    wrong_first = [r for r in rows if r["first_click_wrong"]]
    exited_wrong = [r for r in rows if r["exited_wrong_item_any"]]
    reselected_list = [r for r in rows if r["exited_wrong_to_list_and_reselected"]]
    reached = [r for r in rows if r["reached_target"]]
    price_noise_first = [r for r in rows if r["first_search_has_price_noise"]]
    ranks = [r["first_click_rank_on_p1"] for r in rows if r["first_click_rank_on_p1"] is not None]

    w_ent = sum(r["wrong_item_entries_total"] for r in rows)
    w_ex = sum(r["wrong_item_exits_total"] for r in rows)
    cm_ent = sum(r["clear_mismatch_entries"] for r in rows)
    cm_ex = sum(r["clear_mismatch_exits"] for r in rows)
    ps_ent = sum(r["plausible_sub_entries"] for r in rows)
    ps_ex = sum(r["plausible_sub_exits"] for r in rows)
    t_ent = sum(r["target_item_entries"] for r in rows)
    t_ex = sum(r["target_item_exits"] for r in rows)

    return {
        "observable_and_efficiency": {
            "r_succ_pct": round(100.0 * sum(r["r_succ"] for r in rows) / n, 2),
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
            "total_m4_raw_invalid_turns": sum(r["m4_soft_invalid_recovery"] for r in rows),
            "total_m4_budget_exhausted_terminations": sum(r["m4_budget_exhausted"] for r in rows),
            "first_click_rank_on_p1": dist_stats([float(x) for x in ranks], 2),
            "multi_item_exploration_rate": rate_b([r["multi_item_explore"] for r in rows]),
            "mean_unique_items_clicked": round(sum(r["num_unique_items"] for r in rows) / n, 3),
            "query_rewrite_rate": rate_b([r["rewrote_query"] for r in rows]),
            "first_search_price_noise_rate": rate_b([r["first_search_has_price_noise"] for r in rows]),
            "removed_price_noise_given_noisy_first": rate_b([r["removed_price_noise_in_rewrite"] for r in price_noise_first]),
            "any_subpage_visit_rate": rate_b([r["has_any_subpage"] for r in rows]),
            "both_features_and_desc_rate": rate_b([r["has_both_features_and_desc"] for r in rows]),
            "total_subpage_clicks": sum(r["num_subpage_clicks"] for r in rows),
            "subpage_no_new_info_clicks": sum(r["subpage_no_new_info_clicks"] for r in rows),
            "repeated_same_subpage_clicks": sum(r["repeated_same_subpage_clicks"] for r in rows),
        },
        "abgc_state_transition_mechanisms": {
            "1_target_reach_rate": rate_b([r["reached_target"] for r in rows]),
            "2_wrong_item_exit_prob_entry_level": rate(w_ex, w_ent),
            "2b_wrong_item_exit_to_list_entries": sum(r["wrong_item_exits_to_list"] for r in rows),
            "2c_wrong_item_exit_to_search_entries": sum(r["wrong_item_exits_to_search"] for r in rows),
            "2d_backtrack_given_wrong_first_click_ep_level": rate_b([r["backtracked_after_wrong_first"] for r in wrong_first]),
            "3_clear_semantic_mismatch_exit_prob": rate(cm_ex, cm_ent),
            "3b_plausible_same_category_non_target_exit_prob": rate(ps_ex, ps_ent),
            "4_premature_target_exit_prob_entry_level": rate(t_ex, t_ent),
            "4b_target_abandonment_given_reached_ep_level": rate_b([r["abandoned_target"] for r in reached]),
            "5_target_rereach_given_exited_wrong_item": rate_b([r["reached_target_after_wrong_exit"] for r in exited_wrong]),
            "5b_recovery_success_given_wrong_first_click": rate_b([r["recovered_after_wrong_first"] for r in wrong_first]),
            "6_list_reselection_success_given_exit_to_list_reselected": rate_b([r["r_succ"] >= 1.0 for r in reselected_list]),
            "7a_rewrite_retrieval_improved_given_rewrote": rate_b([r["rewrite_improved_retrieval"] for r in all_rewrote]),
            "7b_rewrite_target_surfaced_given_p1_miss_rewrote": rate_b([r["any_rewrite_target_visible"] for r in p1_miss_rewrote]),
            "7c_rewrite_closed_loop_success_given_p1_miss_rewrote": rate_b([r["r_succ"] >= 1.0 for r in p1_miss_rewrote]),
            "7d_rewrite_rate_given_p1_miss": rate_b([r["rewrote_query"] for r in p1_miss]),
            "8_final_wrong_item_purchase_rate": rate_b([r["wrong_item_purchase"] for r in rows]),
            "9a_first_search_p1_target_recall": rate_b([r["first_search_target_visible"] for r in rows]),
            "9b_A_error_target_visible_p1_chose_other": rate_b([r["target_visible_but_chose_other"] for r in p1_vis]),
            "C_option_exact_given_reached_target": rate_b([r["option_exact_on_target"] for r in reached]),
            "C_decisive_buy_success_given_reached_target": rate_b([r["target_decisive_buy_success"] for r in reached]),
            "C_right_item_wrong_option_or_price_rate": rate_b([r["right_item_wrong_option_or_price"] for r in rows]),
        },
    }


def main() -> int:
    A4B_OUT.mkdir(parents=True, exist_ok=True)
    dev_rows = read_jsonl(DEV_256_JSONL)
    task_ids = [str(r["task_id"]) for r in dev_rows]
    assert len(task_ids) == 256

    cat_raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    cat_by_asin = {str(x["asin"]): x for x in cat_raw} if isinstance(cat_raw, list) else {str(k): v for k, v in cat_raw.items()}
    cat_feats = load_catalog_task_features(CATALOG_PATH)

    task_attrs = {}
    budgets_by_tid = {}
    for r in dev_rows:
        tid = str(r["task_id"])
        cf = cat_feats.get(tid) or {}
        instr = str(r.get("instruction_simple") or r.get("instruction_text") or "")
        b_val, is_hard = parse_budget_from_instr(instr)
        budgets_by_tid[tid] = (b_val, is_hard)
        task_attrs[tid] = {
            "n_opt_groups": int(cf.get("n_opt_groups") or 0),
            "n_goal_opts": int(cf.get("n_goal_opts") or 0),
            "has_single_val_group": bool(cf.get("has_single_val_group")),
            "opt_exceeds_budget": bool(cf.get("opt_exceeds_budget")),
            "opt_exceeds_budget_p1_aligned": bool(cf.get("opt_exceeds_budget_p1_aligned")),
            "has_budget": b_val is not None,
            "category": str(cf.get("domain_zh") or r.get("category") or cf.get("category") or "unknown"),
        }

    # Detect which models have complete 2-seed (256+256) behavioral evaluations
    has_m2 = (
        (RUN_DIRS["m2_s1"] / "episodes.jsonl").is_file()
        and (RUN_DIRS["m2_s2"] / "episodes.jsonl").is_file()
        and sum(1 for ln in (RUN_DIRS["m2_s1"] / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()) == 256
        and sum(1 for ln in (RUN_DIRS["m2_s2"] / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()) == 256
    )
    models = ("e1", "a4a", "m1", "m2") if has_m2 else ("e1", "a4a", "m1")
    active_run_dirs = {k: d for k, d in RUN_DIRS.items() if k.split("_")[0] in models}

    idents, maps, summs = {}, {}, {}
    for k, d in active_run_dirs.items():
        idents[k], maps[k], summs[k] = load_run_behaviors(d, cat_by_asin, budgets_by_tid)
        assert idents[k]["harness"]["harness_version"] == "v2.2-v2_default", k
        assert idents[k]["harness"]["harness_config_sha256"] == "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9", k
        assert idents[k]["env_train_rng"]["formal_eval_seed"] == 1, k
        assert idents[k]["task_manifest_sha256"] == "48b4ca7832826e447962824097e5f9756d4286a58be4edcd70ef28edfa50b424", k
        assert idents[k]["diagnostic_only"] is True and idents[k]["merge_into_formal_results"] is False, k

    # 1. Per-model overall summary (S1, S2, 2-seed avg, Pass@2, Both-Win, Self-Consistency)
    model_summaries = {}
    for idx_m, mk in enumerate(models):
        s1_map, s2_map = maps[f"{mk}_s1"], maps[f"{mk}_s2"]
        s1_wins = sum(1 for t in task_ids if s1_map[t]["r_succ"] >= 1.0)
        s2_wins = sum(1 for t in task_ids if s2_map[t]["r_succ"] >= 1.0)
        both_win = sum(1 for t in task_ids if s1_map[t]["r_succ"] >= 1.0 and s2_map[t]["r_succ"] >= 1.0)
        both_lose = sum(1 for t in task_ids if s1_map[t]["r_succ"] < 1.0 and s2_map[t]["r_succ"] < 1.0)
        pass2 = sum(1 for t in task_ids if s1_map[t]["r_succ"] >= 1.0 or s2_map[t]["r_succ"] >= 1.0)
        self_cmp = paired_1seed(s1_map, s2_map, task_ids, seed=20261200 + idx_m * 10)
        model_summaries[mk] = {
            "s1_r_succ_count": s1_wins,
            "s1_r_succ_pct": round(100.0 * s1_wins / 256, 2),
            "s2_r_succ_count": s2_wins,
            "s2_r_succ_pct": round(100.0 * s2_wins / 256, 2),
            "two_seed_avg_r_succ_pct": round(100.0 * (s1_wins + s2_wins) / 512, 2),
            "both_seeds_success_count": both_win,
            "both_seeds_success_pct": round(100.0 * both_win / 256, 2),
            "both_seeds_fail_count": both_lose,
            "both_seeds_fail_pct": round(100.0 * both_lose / 256, 2),
            "pass_at_2_count": pass2,
            "pass_at_2_pct": round(100.0 * pass2 / 256, 2),
            "within_model_s1_vs_s2": self_cmp,
        }

    # 2. All key pairwise comparisons (2-seed task-clustered + per-schedule)
    all_pair_specs = [
        ("m1_vs_e1", "e1", "m1", 20261220),
        ("m1_vs_a4a", "a4a", "m1", 20261240),
        ("m1_vs_m2", "m2", "m1", 20261260),
        ("m2_vs_e1", "e1", "m2", 20261280),
        ("m2_vs_a4a", "a4a", "m2", 20261300),
        ("a4a_vs_e1", "e1", "a4a", 20261320),
    ]
    pair_specs = [ps for ps in all_pair_specs if ps[1] in models and ps[2] in models]
    pairwise = {
        name: paired_2seed_clustered(maps[f"{b}_s1"], maps[f"{b}_s2"], maps[f"{c}_s1"], maps[f"{c}_s2"], task_ids, seed=sd)
        for name, b, c, sd in pair_specs
    }

    # 3. Fixed capability slices (exact same Catalog-Fine definitions as Stage A4a!)
    slice_defs = [
        ("single_option_group_tasks", lambda a: a["n_opt_groups"] == 1),
        ("multi_option_group_tasks", lambda a: a["n_opt_groups"] >= 2),
        ("has_single_value_option_group", lambda a: a["has_single_val_group"]),
        ("opt_exceeds_budget", lambda a: a["opt_exceeds_budget"]),
        ("opt_exceeds_budget_p1_aligned", lambda a: a["opt_exceeds_budget_p1_aligned"]),
        ("has_explicit_budget", lambda a: a["has_budget"]),
    ]
    slice_pairs = [
        p for p in [("m1_vs_e1", "e1", "m1"), ("m1_vs_m2", "m2", "m1"), ("m2_vs_e1", "e1", "m2"), ("m1_vs_a4a", "a4a", "m1"), ("m2_vs_a4a", "a4a", "m2"), ("a4a_vs_e1", "e1", "a4a")]
        if p[1] in models and p[2] in models
    ]
    fixed_slices = {}
    for s_idx, (sname, pred) in enumerate(slice_defs):
        sub_tids = [t for t in task_ids if pred(task_attrs[t])]
        if not sub_tids:
            continue
        s_entry: dict[str, Any] = {"n_tasks": len(sub_tids), "models": {}, "paired_deltas": {}}
        for mk in models:
            v1 = sum(1 for t in sub_tids if maps[f"{mk}_s1"][t]["r_succ"] >= 1.0)
            v2 = sum(1 for t in sub_tids if maps[f"{mk}_s2"][t]["r_succ"] >= 1.0)
            s_entry["models"][mk] = {
                "s1_pct": round(100.0 * v1 / len(sub_tids), 2),
                "s2_pct": round(100.0 * v2 / len(sub_tids), 2),
                "two_seed_avg_pct": round(100.0 * (v1 + v2) / (2 * len(sub_tids)), 2),
            }
        for p_idx, (pname, b, c) in enumerate(slice_pairs):
            b_avg = [0.5 * (maps[f"{b}_s1"][t]["r_succ"] + maps[f"{b}_s2"][t]["r_succ"]) for t in sub_tids]
            c_avg = [0.5 * (maps[f"{c}_s1"][t]["r_succ"] + maps[f"{c}_s2"][t]["r_succ"]) for t in sub_tids]
            diffs = [cv - bv for cv, bv in zip(c_avg, b_avg)]
            lo, hi = bootstrap_ci(diffs, n_boot=10000, seed=20261400 + s_idx * 20 + p_idx)
            s_entry["paired_deltas"][pname] = {
                "delta_pp": round(100.0 * sum(diffs) / len(diffs), 2),
                "cluster_95_ci_pp": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
            }
        fixed_slices[sname] = s_entry

    # 4. Forgetting / Anti-regression check on E1 both-seed winners (n=120) & E1 both-seed losers (n=64)
    e1_both_win = [t for t in task_ids if maps["e1_s1"][t]["r_succ"] >= 1.0 and maps["e1_s2"][t]["r_succ"] >= 1.0]
    e1_both_lose = [t for t in task_ids if maps["e1_s1"][t]["r_succ"] < 1.0 and maps["e1_s2"][t]["r_succ"] < 1.0]
    forgetting = {}
    non_e1_models = [mk for mk in models if mk != "e1"]
    for mk in non_e1_models:
        lost_both = [t for t in e1_both_win if maps[f"{mk}_s1"][t]["r_succ"] < 1.0 and maps[f"{mk}_s2"][t]["r_succ"] < 1.0]
        won_both = [t for t in e1_both_lose if maps[f"{mk}_s1"][t]["r_succ"] >= 1.0 and maps[f"{mk}_s2"][t]["r_succ"] >= 1.0]
        forgetting[mk] = {
            "e1_both_win_n": len(e1_both_win),
            "new_both_lose_count": len(lost_both),
            "alert_triggered_gt_8": len(lost_both) > 8,
            "new_both_lose_task_ids": lost_both,
            "e1_both_lose_n": len(e1_both_lose),
            "new_both_win_count": len(won_both),
            "new_both_win_task_ids": won_both,
        }

    # 5. Deep per-run behavioral summaries + 2-seed averaged behavioral indicators
    behaviors = {k: summarize_behavior(maps[k], task_ids, task_attrs) for k in active_run_dirs}

    # Compute research targets & side-effect alerts summary (WP-A4b.7.5)
    targets_eval = {}
    e1_reach_2s = 0.5 * (
        behaviors["e1_s1"]["abgc_state_transition_mechanisms"]["1_target_reach_rate"]["pct"]
        + behaviors["e1_s2"]["abgc_state_transition_mechanisms"]["1_target_reach_rate"]["pct"]
    )
    for mk in non_e1_models:
        reach_2s = 0.5 * (
            behaviors[f"{mk}_s1"]["abgc_state_transition_mechanisms"]["1_target_reach_rate"]["pct"]
            + behaviors[f"{mk}_s2"]["abgc_state_transition_mechanisms"]["1_target_reach_rate"]["pct"]
        )
        wp_2s = 0.5 * (
            behaviors[f"{mk}_s1"]["abgc_state_transition_mechanisms"]["8_final_wrong_item_purchase_rate"]["pct"]
            + behaviors[f"{mk}_s2"]["abgc_state_transition_mechanisms"]["8_final_wrong_item_purchase_rate"]["pct"]
        )
        targets_eval[mk] = {
            "overall_r_succ_delta_vs_e1_pp": pairwise[f"{mk}_vs_e1"]["two_seed_clustered_r_succ"]["delta_pp"],
            "target_reach_rate_2seed_pct": round(reach_2s, 2),
            "target_reach_delta_vs_e1_pp": round(reach_2s - e1_reach_2s, 2),
            "wrong_product_purchase_rate_2seed_pct": round(wp_2s, 2),
            "multi_opt_r_succ_2seed_pct": fixed_slices["multi_option_group_tasks"]["models"][mk]["two_seed_avg_pct"],
            "e1_both_win_new_both_lose_count": forgetting[mk]["new_both_lose_count"],
        }

    # 6. Run official Eval V2 compare_eval_runs for key pairs
    for sched_label, sfx in [("sched1", "s1"), ("sched2", "s2")]:
        eval_v2_pairs = [
            ("e1_vs_m1", f"e1_{sfx}", f"m1_{sfx}", f"E1-{sched_label}", f"M1-Primary-{sched_label}"),
            ("a4a_vs_m1", f"a4a_{sfx}", f"m1_{sfx}", f"A4a-{sched_label}", f"M1-Primary-{sched_label}"),
        ]
        if has_m2:
            eval_v2_pairs.extend([
                ("m2_vs_m1", f"m2_{sfx}", f"m1_{sfx}", f"M2-BudgetCtrl-{sched_label}", f"M1-Primary-{sched_label}"),
                ("e1_vs_m2", f"e1_{sfx}", f"m2_{sfx}", f"E1-{sched_label}", f"M2-BudgetCtrl-{sched_label}"),
            ])
        for cmp_name, bk, ck, blab, clab in eval_v2_pairs:
            b_run = load_eval_run(active_run_dirs[bk], label=blab)
            c_run = load_eval_run(active_run_dirs[ck], label=clab)
            rep = compare_eval_runs(b_run, c_run, task_features=cat_feats)
            (A4B_OUT / f"eval_v2_{sched_label}_{cmp_name}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            (A4B_OUT / f"eval_v2_{sched_label}_{cmp_name}.md").write_text(render_markdown_report(rep), encoding="utf-8")

    # 7. Write 256-row paired CSV (E1, A4a, M1, and M2 if evaluated)
    csv_path = A4B_OUT / "dev256_paired_models_2seeds.csv"
    fieldnames = [
        "manifest_index", "task_id", "category", "n_opt_groups", "has_single_val_group", "opt_exceeds_budget", "has_budget",
        "e1_s1_succ", "e1_s2_succ", "a4a_s1_succ", "a4a_s2_succ", "m1_s1_succ", "m1_s2_succ",
        "e1_2s_mean", "a4a_2s_mean", "m1_2s_mean", "m1_minus_e1", "m1_minus_a4a",
        "e1_s1_steps", "a4a_s1_steps", "m1_s1_steps", "e1_s2_steps", "a4a_s2_steps", "m1_s2_steps",
        "e1_s1_reached", "a4a_s1_reached", "m1_s1_reached", "e1_s2_reached", "a4a_s2_reached", "m1_s2_reached",
        "e1_s1_wrong_buy", "a4a_s1_wrong_buy", "m1_s1_wrong_buy", "e1_s2_wrong_buy", "a4a_s2_wrong_buy", "m1_s2_wrong_buy",
    ]
    if has_m2:
        fieldnames.extend([
            "m2_s1_succ", "m2_s2_succ", "m2_2s_mean", "m1_minus_m2", "m2_minus_e1",
            "m2_s1_steps", "m2_s2_steps", "m2_s1_reached", "m2_s2_reached", "m2_s1_wrong_buy", "m2_s2_wrong_buy",
        ])
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for idx, t in enumerate(task_ids):
            e1m = 0.5 * (int(maps["e1_s1"][t]["r_succ"] >= 1.0) + int(maps["e1_s2"][t]["r_succ"] >= 1.0))
            a4m = 0.5 * (int(maps["a4a_s1"][t]["r_succ"] >= 1.0) + int(maps["a4a_s2"][t]["r_succ"] >= 1.0))
            m1m = 0.5 * (int(maps["m1_s1"][t]["r_succ"] >= 1.0) + int(maps["m1_s2"][t]["r_succ"] >= 1.0))
            row_csv = {
                "manifest_index": idx,
                "task_id": t,
                "category": task_attrs[t]["category"],
                "n_opt_groups": task_attrs[t]["n_opt_groups"],
                "has_single_val_group": task_attrs[t]["has_single_val_group"],
                "opt_exceeds_budget": task_attrs[t]["opt_exceeds_budget"],
                "has_budget": task_attrs[t]["has_budget"],
                "e1_s1_succ": int(maps["e1_s1"][t]["r_succ"] >= 1.0),
                "e1_s2_succ": int(maps["e1_s2"][t]["r_succ"] >= 1.0),
                "a4a_s1_succ": int(maps["a4a_s1"][t]["r_succ"] >= 1.0),
                "a4a_s2_succ": int(maps["a4a_s2"][t]["r_succ"] >= 1.0),
                "m1_s1_succ": int(maps["m1_s1"][t]["r_succ"] >= 1.0),
                "m1_s2_succ": int(maps["m1_s2"][t]["r_succ"] >= 1.0),
                "e1_2s_mean": e1m,
                "a4a_2s_mean": a4m,
                "m1_2s_mean": m1m,
                "m1_minus_e1": m1m - e1m,
                "m1_minus_a4a": m1m - a4m,
                "e1_s1_steps": maps["e1_s1"][t]["steps"],
                "a4a_s1_steps": maps["a4a_s1"][t]["steps"],
                "m1_s1_steps": maps["m1_s1"][t]["steps"],
                "e1_s2_steps": maps["e1_s2"][t]["steps"],
                "a4a_s2_steps": maps["a4a_s2"][t]["steps"],
                "m1_s2_steps": maps["m1_s2"][t]["steps"],
                "e1_s1_reached": int(maps["e1_s1"][t]["reached_target"]),
                "a4a_s1_reached": int(maps["a4a_s1"][t]["reached_target"]),
                "m1_s1_reached": int(maps["m1_s1"][t]["reached_target"]),
                "e1_s2_reached": int(maps["e1_s2"][t]["reached_target"]),
                "a4a_s2_reached": int(maps["a4a_s2"][t]["reached_target"]),
                "m1_s2_reached": int(maps["m1_s2"][t]["reached_target"]),
                "e1_s1_wrong_buy": int(maps["e1_s1"][t]["wrong_item_purchase"]),
                "a4a_s1_wrong_buy": int(maps["a4a_s1"][t]["wrong_item_purchase"]),
                "m1_s1_wrong_buy": int(maps["m1_s1"][t]["wrong_item_purchase"]),
                "e1_s2_wrong_buy": int(maps["e1_s2"][t]["wrong_item_purchase"]),
                "a4a_s2_wrong_buy": int(maps["a4a_s2"][t]["wrong_item_purchase"]),
                "m1_s2_wrong_buy": int(maps["m1_s2"][t]["wrong_item_purchase"]),
            }
            if has_m2:
                m2m = 0.5 * (int(maps["m2_s1"][t]["r_succ"] >= 1.0) + int(maps["m2_s2"][t]["r_succ"] >= 1.0))
                row_csv.update({
                    "m2_s1_succ": int(maps["m2_s1"][t]["r_succ"] >= 1.0),
                    "m2_s2_succ": int(maps["m2_s2"][t]["r_succ"] >= 1.0),
                    "m2_2s_mean": m2m,
                    "m1_minus_m2": m1m - m2m,
                    "m2_minus_e1": m2m - e1m,
                    "m2_s1_steps": maps["m2_s1"][t]["steps"],
                    "m2_s2_steps": maps["m2_s2"][t]["steps"],
                    "m2_s1_reached": int(maps["m2_s1"][t]["reached_target"]),
                    "m2_s2_reached": int(maps["m2_s2"][t]["reached_target"]),
                    "m2_s1_wrong_buy": int(maps["m2_s1"][t]["wrong_item_purchase"]),
                    "m2_s2_wrong_buy": int(maps["m2_s2"][t]["wrong_item_purchase"]),
                })
            w.writerow(row_csv)

    # 8. Build typical improvement & regression case index
    case_index: dict[str, Any] = {
        "m1_both_win_e1_both_lose": forgetting["m1"]["new_both_win_task_ids"],
        "m1_both_lose_e1_both_win": forgetting["m1"]["new_both_lose_task_ids"],
        "m1_both_win_a4a_both_lose": [
            t for t in task_ids
            if maps["m1_s1"][t]["r_succ"] >= 1.0 and maps["m1_s2"][t]["r_succ"] >= 1.0
            and maps["a4a_s1"][t]["r_succ"] < 1.0 and maps["a4a_s2"][t]["r_succ"] < 1.0
        ],
        "a4a_both_win_m1_both_lose": [
            t for t in task_ids
            if maps["a4a_s1"][t]["r_succ"] >= 1.0 and maps["a4a_s2"][t]["r_succ"] >= 1.0
            and maps["m1_s1"][t]["r_succ"] < 1.0 and maps["m1_s2"][t]["r_succ"] < 1.0
        ],
        "m1_recovered_after_wrong_first_click_s1": [
            t for t in task_ids if maps["m1_s1"][t]["recovered_after_wrong_first"]
        ],
        "m1_recovered_after_wrong_first_click_s2": [
            t for t in task_ids if maps["m1_s2"][t]["recovered_after_wrong_first"]
        ],
    }
    if has_m2:
        case_index["m1_both_win_m2_both_lose"] = [
            t for t in task_ids
            if maps["m1_s1"][t]["r_succ"] >= 1.0 and maps["m1_s2"][t]["r_succ"] >= 1.0
            and maps["m2_s1"][t]["r_succ"] < 1.0 and maps["m2_s2"][t]["r_succ"] < 1.0
        ]
        case_index["m2_both_win_m1_both_lose"] = [
            t for t in task_ids
            if maps["m2_s1"][t]["r_succ"] >= 1.0 and maps["m2_s2"][t]["r_succ"] >= 1.0
            and maps["m1_s1"][t]["r_succ"] < 1.0 and maps["m1_s2"][t]["r_succ"] < 1.0
        ]
    (A4B_OUT / "typical_flip_and_case_index.json").write_text(json.dumps(case_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "schema_version": "stage-a4b-paired-eval-analysis-v1",
        "evaluated_models": list(models),
        "m2_behavioral_eval_status": "COMPLETED" if has_m2 else "DEFERRED_BY_PROJECT_LEAD_DIRECTIVE",
        "total_evaluated_trajectories": len(models) * 512,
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
            for k, d in active_run_dirs.items()
        },
        "model_summaries": model_summaries,
        "pairwise_comparisons": pairwise,
        "fixed_capability_slices": fixed_slices,
        "forgetting_and_gain_analysis": forgetting,
        "research_targets_and_alerts_summary": targets_eval,
        "behavioral_analysis": behaviors,
    }
    (A4B_OUT / "paired_models_stats_and_behavioral_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"=== STAGE A4b PAIRED EVALUATION SUMMARY (models={models}, M2_eval={'DONE' if has_m2 else 'DEFERRED'}) ===")
    for mk in models:
        ms = model_summaries[mk]
        print(f"  {mk.upper():4s}: S1={ms['s1_r_succ_count']}/256 ({ms['s1_r_succ_pct']}%) | S2={ms['s2_r_succ_count']}/256 ({ms['s2_r_succ_pct']}%) | 2-Seed={ms['two_seed_avg_r_succ_pct']}% | BothWin={ms['both_seeds_success_count']} | Pass@2={ms['pass_at_2_count']}")
    for pname, _, _, _ in pair_specs:
        pw = pairwise[pname]
        j = pw["two_seed_clustered_r_succ"]
        print(f"  {pname:10s}: 2-Seed delta={j['delta_pp']:+.2f} pp (cluster 95% CI {j['cluster_bootstrap_95_ci_pp']}) | S1={pw['schedule_1']['net_delta_pp']:+.2f} pp (p={pw['schedule_1']['mcnemar_exact_p']}) | S2={pw['schedule_2']['net_delta_pp']:+.2f} pp (p={pw['schedule_2']['mcnemar_exact_p']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
