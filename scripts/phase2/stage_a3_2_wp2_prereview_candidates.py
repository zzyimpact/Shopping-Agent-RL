#!/usr/bin/env python3
"""Stage A3.2 WP-A3.2.2 Offline Pre-Review Screening for Primary-360 (+ optional Reserve-90)
and the 8 A3.1 Backup Reserves.

Offline selector ONLY (uses catalog & native rollout turns to identify genuine visible-evidence
conflicts, exclude reasonable alternatives / placeholder specs / unidentifiable list ties, and
verify exact sub-bucket supply for B1-delta, B2-delta, B-Exit-alpha, A-Prevention, G-gamma, and C-Control).
NEVER exposes offline truth to Teacher decision views.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

CATALOG_PATH = ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"
PRICE_NOISE_RE = re.compile(r"(?:\d+\s*(?:元|块|以内|左右|以下|预算|块钱))|(?:预算\s*\d+)|(?:不超(?:过)?\s*\d+)")
PLACEHOLDER_OPT_RE = re.compile(r"(?:请联系客服|备注|拍下留言|联系客服改价|补差价|定金|专拍|邮费补拍)")


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_catalog() -> dict[str, dict[str, Any]]:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {str(item.get("asin") or item.get("item_id") or item.get("id")): item for item in raw}
    return {str(k): v for k, v in raw.items()}


def parse_price_bounds(text: str) -> tuple[float | None, float | None]:
    m = re.search(r"价格区间[：:]\s*([\d.]+)\s*(?:to|-|~|至)\s*([\d.]+)", text)
    if m:
        return float(m.group(1)), float(m.group(2))
    m2 = re.search(r"价格[：:]\s*([\d.]+)", text)
    if m2:
        v = float(m2.group(1))
        return v, v
    return None, None


def extract_instruction_and_budget(obs0: str) -> tuple[str, float | None, bool]:
    m = re.search(r"Instruction:\s*\[SEP\]\s*(.*?)\s*\[SEP\]", obs0, re.DOTALL)
    instr = m.group(1).strip() if m else obs0[:200]
    # Hard ceiling vs approximate budget
    hard = bool(re.search(r"(?:以内|不超过|不能超|以下|最多|封顶|内)", instr))
    nums = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:元|块)", instr)]
    budget = max(nums) if nums else None
    return instr, budget, hard


def extract_detail_price(obs: str) -> tuple[float | None, float | None]:
    m = re.search(r"(?:Price|价格)[：:]\s*([\d.]+)\s*(?:to|至|-|~)\s*([\d.]+)", obs)
    if m:
        return float(m.group(1)), float(m.group(2))
    m2 = re.search(r"(?:Price|价格)[：:]\s*([\d.]+)", obs)
    if m2:
        v = float(m2.group(1))
        return v, v
    return None, None


def check_candidate_quality(
    ep_summary: dict[str, Any],
    turns: list[dict[str, Any]],
    catalog: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    tid = str(ep_summary["task_id"])
    fm = ep_summary["fail_mechanism"]
    obs0 = str(turns[0].get("policy_observation_sent") or "") if turns else ""
    instr, budget, hard_budget = extract_instruction_and_budget(obs0)

    target_cat = catalog.get(tid, {})
    target_title = str(target_cat.get("Title") or target_cat.get("title") or "")
    wrong_asin = ep_summary.get("first_wrong_asin")
    wrong_cat = catalog.get(str(wrong_asin), {}) if wrong_asin else {}
    wrong_title = str(wrong_cat.get("Title") or wrong_cat.get("title") or "")

    # Check if target has placeholder/ambiguous options
    target_opts_flat = " ".join(
        str(v)
        for vals in (target_cat.get("options") or {}).values()
        for v in (vals if isinstance(vals, list) else [vals])
    )
    has_placeholder = bool(PLACEHOLDER_OPT_RE.search(target_opts_flat))

    # Extract wrong-item detail page observation if entered
    wrong_detail_obs = ""
    wrong_detail_turn = None
    if ep_summary.get("first_wrong_click_turn") is not None:
        wt = int(ep_summary["first_wrong_click_turn"])
        if wt < len(turns):
            wrong_detail_turn = wt + 1
            wrong_detail_obs = str(turns[wt].get("policy_observation_sent") or "")
    w_pmin, w_pmax = extract_detail_price(wrong_detail_obs)

    # Check visible price conflict on wrong item
    visible_budget_conflict = False
    if budget is not None and w_pmin is not None:
        if hard_budget and w_pmin > budget * 1.05:
            visible_budget_conflict = True
        elif (not hard_budget) and (w_pmin > budget * 1.45 or (w_pmax is not None and w_pmax < budget * 0.45)):
            visible_budget_conflict = True

    # Check if wrong item actually looks like a high-overlap reasonable alternative
    # (same category & very high title token overlap & no price conflict)
    t_cat_name = str(target_cat.get("category") or "")
    w_cat_name = str(wrong_cat.get("category") or "")
    same_leaf_cat = bool(t_cat_name and w_cat_name and t_cat_name == w_cat_name)

    # Check first search query characteristics
    first_q = ""
    for tr in turns:
        act = str(tr.get("executed_action") or "")
        if act.startswith("search[") and act.endswith("]"):
            first_q = act[7:-1].strip()
            break

    # Check all searches & repeat-search interventions
    all_qs = []
    has_repeat_search_iv = False
    for tr in turns:
        iv = str(tr.get("harness_intervention") or "")
        if "repeat_search" in iv:
            has_repeat_search_iv = True
        act = str(tr.get("executed_action") or tr.get("raw_extracted_action") or "")
        if act.startswith("search[") and act.endswith("]"):
            all_qs.append(act[7:-1].strip())

    # Check option repeat clicks on target (including blocked_redundant_reclick!)
    rep_opt_turns = []
    seen_opts = set()
    on_target = False
    for tr in turns:
        exe_a = str(tr.get("executed_action") or "")
        raw_a = str(tr.get("raw_extracted_action") or exe_a)
        iv = str(tr.get("harness_intervention") or "")
        obs_t = str(tr.get("policy_observation_sent") or "")
        tno = int(tr["turn"])
        if exe_a == f"click[{tid}]":
            on_target = True
            seen_opts.clear()
        elif exe_a in ("click[< prev]", "click[back to search]") or exe_a.startswith("search["):
            if "[商品状态]" in obs_t:
                on_target = False
                seen_opts.clear()
        elif on_target and raw_a.startswith("click[") and raw_a.endswith("]") and "[商品状态]" in obs_t:
            lbl = raw_a[6:-1].strip().lower()
            if lbl not in ("features", "description", "reviews", "buy now", "< prev", "back to search", "next >"):
                if lbl in seen_opts or iv == "blocked_redundant_reclick":
                    rep_opt_turns.append((tno, lbl, iv))
                seen_opts.add(lbl)

    # Check if student purchased wrong item with r_att == 1.0 and r_price == 1.0 and same category (reasonable alternative risk!)
    # Note: we also check episode reward metrics from ep_summary
    reasonable_alt_risk = (
        fm in ("wrong_product_target_visible_on_p1", "wrong_product_search_recall_miss")
        and same_leaf_cat
        and not visible_budget_conflict
        and ep_summary.get("r_price", 0.0) >= 1.0
        and len(set(target_title) & set(wrong_title)) / max(1, len(set(target_title))) > 0.65
    )

    # Classify G sub-problem precisely
    g_subproblem = None
    if fm in ("wrong_product_search_recall_miss", "search_recall_deficit_timeout"):
        if has_repeat_search_iv or len(all_qs) > len(set(all_qs)):
            g_subproblem = "duplicate_search_loop"
        elif PRICE_NOISE_RE.search(first_q):
            g_subproblem = "price_noise"
        elif len(first_q) >= 22 or len(first_q.split()) >= 4:
            g_subproblem = "narrow_soft_pref"
        else:
            g_subproblem = "missing_clue"

    # Classify C sub-problem precisely
    c_subproblem = None
    if fm == "reached_target_then_abandoned":
        c_subproblem = "anti_abandon_matching_item"
    elif rep_opt_turns:
        c_subproblem = "anti_redundant_option_reclick"
    elif fm == "target_reached_price_violation" or (
        fm in ("target_reached_option_error", "target_reached_other_error") and ep_summary.get("opt_exceeds_budget")
    ):
        c_subproblem = "option_price_jump_budget_check"
    elif fm in ("target_reached_option_error", "target_reached_subpage_loop_timeout", "target_reached_timeout_or_abort", "target_reached_other_error"):
        c_subproblem = "option_omission_or_wrong_opt"

    # Also check context_limit_abort: did it have a valid early branch?
    early_ctx_bucket = None
    if fm == "context_limit_abort":
        if ep_summary.get("reached_target"):
            early_ctx_bucket = "C_Control"
            c_subproblem = "anti_redundant_option_reclick" if rep_opt_turns else "anti_loop_closure"
        elif ep_summary.get("target_shown"):
            early_ctx_bucket = "B1_or_A"
        else:
            early_ctx_bucket = "G_or_B2"

    return {
        "task_id": tid,
        "source_batch": ep_summary["source_batch"],
        "probe_stratum": ep_summary["probe_stratum"],
        "domain_zh": ep_summary["domain_zh"],
        "fail_mechanism": fm,
        "steps": ep_summary["steps"],
        "instruction": instr,
        "budget": budget,
        "hard_budget": hard_budget,
        "first_query": first_q,
        "first_p1_rank": ep_summary.get("first_p1_rank"),
        "target_title": target_title[:80],
        "wrong_asin": wrong_asin,
        "wrong_title": wrong_title[:80],
        "wrong_price_range": [w_pmin, w_pmax],
        "visible_budget_conflict": visible_budget_conflict,
        "reasonable_alt_risk": reasonable_alt_risk,
        "has_placeholder_opt": has_placeholder,
        "g_subproblem": g_subproblem,
        "c_subproblem": c_subproblem,
        "repeat_opt_turns": rep_opt_turns[:3],
        "early_ctx_bucket": early_ctx_bucket,
        "opportunities": ep_summary["opportunities"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-json", required=True)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    ana = json.loads(Path(args.analysis_json).read_text(encoding="utf-8"))
    turns_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for spec in args.run_dirs:
        _, pstr = spec.split("=", 1)
        for tr in load_jsonl(Path(pstr) / "turns.jsonl"):
            turns_by_tid[str(tr["task_id"])].append(tr)
    for tid in turns_by_tid:
        turns_by_tid[tid].sort(key=lambda x: int(x["turn"]))

    catalog = load_catalog()
    screened = [check_candidate_quality(ep, turns_by_tid[str(ep["task_id"])], catalog) for ep in ana["failed_episodes"]]

    clean_ab1 = [
        x for x in screened
        if x["fail_mechanism"] in ("wrong_product_target_visible_on_p1", "recalled_but_timeout_or_loop")
        and not x["reasonable_alt_risk"]
        and not x["has_placeholder_opt"]
    ]
    clean_b2g = [
        x for x in screened
        if x["fail_mechanism"] in ("wrong_product_search_recall_miss", "search_recall_deficit_timeout")
        and not x["reasonable_alt_risk"]
        and not x["has_placeholder_opt"]
    ]
    clean_c = [
        x for x in screened
        if x["c_subproblem"] is not None
        and not x["has_placeholder_opt"]
    ]

    summary = {
        "total_failed_screened": len(screened),
        "excluded_reasonable_alt_risk": sum(1 for x in screened if x["reasonable_alt_risk"]),
        "excluded_placeholder_opt": sum(1 for x in screened if x["has_placeholder_opt"]),
        "clean_AB1_pool_count": len(clean_ab1),
        "clean_AB1_with_wrong_detail_page": sum(1 for x in clean_ab1 if any(o["bucket"] == "B1_Recovery" for o in x["opportunities"])),
        "clean_AB1_visible_budget_conflict": sum(1 for x in clean_ab1 if x["visible_budget_conflict"]),
        "clean_B2G_pool_count": len(clean_b2g),
        "clean_B2G_with_wrong_detail_page": sum(1 for x in clean_b2g if any(o["bucket"] == "B2_Recovery" for o in x["opportunities"])),
        "clean_B2G_by_g_subproblem": dict(Counter(x["g_subproblem"] for x in clean_b2g)),
        "clean_B2G_visible_budget_conflict": sum(1 for x in clean_b2g if x["visible_budget_conflict"]),
        "clean_ABG_total_excl_reserves": len(clean_ab1) + len(clean_b2g),
        "clean_ABG_total_plus_4_a31_reserves": len(clean_ab1) + len(clean_b2g) + 4,
        "clean_C_pool_count": len(clean_c),
        "clean_C_by_subproblem": dict(Counter(x["c_subproblem"] for x in clean_c)),
        "context_limit_abort_buckets": dict(Counter(x["early_ctx_bucket"] for x in screened if x["fail_mechanism"] == "context_limit_abort")),
    }
    out = {"summary": summary, "screened_candidates": screened}
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
