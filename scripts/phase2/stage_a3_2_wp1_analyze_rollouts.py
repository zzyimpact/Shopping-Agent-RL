#!/usr/bin/env python3
"""Stage A3.2 WP-A3.2.1 / WP-A3.2.2 Rollout Analyzer & Preliminary Branch Candidate Catalog.

Analyzes completed E1 MLX rollouts (Primary-360 and optionally Reserve-90), computes exact
stratum-level failure rates vs WP-A3.2.0 forecasts, evaluates Reserve-90 trigger conditions (§2.3),
and extracts structured branch candidates for B1-delta, B2-delta, B-Exit-alpha, A-Prevention,
G-gamma (with query sub-problem tags), and C-Control/Option.

Strictly uses real environment page state (`detect_page_type`) so numeric options on product detail
pages are never mistaken for ASINs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from analysis.sft_v2_action_taxonomy import detect_page_type, extract_search_list_asins

PRICE_NOISE_RE = re.compile(r"(?:\d+\s*(?:元|块|以内|左右|以下|预算|块钱))|(?:预算\s*\d+)|(?:不超(?:过)?\s*\d+)")
NAV_BUTTONS = {"back to search", "< prev", "next >", "features", "description", "reviews", "buy now", "search"}


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.is_file():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 2) if d else 0.0


def extract_list_asins_from_avail(obs: str, avail: dict[str, Any] | None) -> list[str]:
    if detect_page_type(obs) != "search_results_list":
        return []
    if avail:
        btns = [str(c).strip() for c in (avail.get("clickables") or []) if str(c).strip().isdigit() and len(str(c).strip()) >= 8]
        if btns:
            return btns
    return extract_search_list_asins(obs)


def analyze_one_episode(ep: dict[str, Any], turns: list[dict[str, Any]], source_batch: str) -> dict[str, Any]:
    tid = str(ep["task_id"])
    rm = ep.get("reward_metrics") or {}
    r_succ = float(rm.get("r_succ", 0.0))
    r_finish = float(rm.get("r_finish", 0.0))
    r_opt = float(rm.get("r_option", 0.0))
    r_price = float(rm.get("r_price", 0.0))
    r_att = float(rm.get("r_attribute", 0.0))
    tp = ep.get("terminal_purchase") or {}
    purch_asin = str(tp.get("asin") or tp.get("purchased_asin") or "")

    searches: list[dict[str, Any]] = []
    search_queries: list[str] = []
    clicked_asins: list[tuple[int, str]] = []
    subpage_turns: list[int] = []
    backtrack_turns: list[int] = []
    option_clicks: list[tuple[int, str]] = []
    repeat_option_clicks: list[tuple[int, str]] = []
    seen_opts_on_current_item: set[str] = set()
    shown_asins_any: set[str] = set()

    first_p1_rank: int | None = None
    first_target_visible_turn: int | None = None
    first_wrong_click_turn: int | None = None
    first_wrong_asin: str | None = None
    first_target_click_turn: int | None = None
    buy_turn: int | None = None
    abandoned_target_turn: int | None = None
    on_target_page = False

    for tr in turns:
        tno = int(tr["turn"])
        obs = str(tr.get("policy_observation_sent") or "")
        avail = tr.get("available_actions")
        ptype = detect_page_type(obs)
        pre_asins = extract_list_asins_from_avail(obs, avail)
        if tid in pre_asins and first_target_visible_turn is None:
            first_target_visible_turn = tno

        act = str(tr.get("executed_action") or "").strip()
        if not tr.get("sent_to_env"):
            continue
        if act.startswith("search[") and act.endswith("]"):
            q = act[7:-1].strip()
            search_queries.append(q)
            post_avail = tr.get("post_step_available_actions")
            post_asins = (
                [str(c).strip() for c in (post_avail.get("clickables") or []) if str(c).strip().isdigit() and len(str(c).strip()) >= 8]
                if (post_avail and not post_avail.get("has_search_bar"))
                else []
            )
            shown_asins_any.update(post_asins)
            rk = (post_asins.index(tid) + 1) if tid in post_asins else None
            if not searches:
                first_p1_rank = rk
            searches.append({"turn": tno, "query": q, "p1_rank": rk, "has_price_noise": bool(PRICE_NOISE_RE.search(q))})
            on_target_page = False
            seen_opts_on_current_item.clear()
        elif act == "click[next >]":
            post_avail = tr.get("post_step_available_actions")
            if post_avail:
                shown_asins_any.update(
                    str(c).strip() for c in (post_avail.get("clickables") or []) if str(c).strip().isdigit() and len(str(c).strip()) >= 8
                )
        elif act.startswith("click[") and act.endswith("]"):
            tgt = act[6:-1].strip()
            tgt_low = tgt.lower()
            if ptype == "search_results_list" and tgt in pre_asins:
                clicked_asins.append((tno, tgt))
                seen_opts_on_current_item.clear()
                if tgt == tid:
                    on_target_page = True
                    if first_target_click_turn is None:
                        first_target_click_turn = tno
                else:
                    on_target_page = False
                    if first_wrong_click_turn is None:
                        first_wrong_click_turn = tno
                        first_wrong_asin = tgt
            elif tgt_low in ("features", "description", "reviews"):
                subpage_turns.append(tno)
            elif tgt_low in ("< prev", "back to search"):
                backtrack_turns.append(tno)
                if ptype == "product_detail":
                    if on_target_page and abandoned_target_turn is None:
                        abandoned_target_turn = tno
                    on_target_page = False
                    seen_opts_on_current_item.clear()
            elif tgt_low == "buy now":
                buy_turn = tno
            elif tgt_low not in NAV_BUTTONS and ptype == "product_detail":
                option_clicks.append((tno, tgt))
                if tgt_low in seen_opts_on_current_item:
                    repeat_option_clicks.append((tno, tgt))
                seen_opts_on_current_item.add(tgt_low)

    reached_target = first_target_click_turn is not None
    target_shown = tid in shown_asins_any
    duplicate_search_count = len(search_queries) - len(set(search_queries))

    fail_mech: str | None = None
    if r_succ < 1.0:
        if purch_asin and purch_asin != tid:
            if reached_target:
                fail_mech = "reached_target_then_abandoned"
            elif target_shown:
                fail_mech = "wrong_product_target_visible_on_p1"
            else:
                fail_mech = "wrong_product_search_recall_miss"
        elif purch_asin == tid:
            if r_price == 0.0 and r_opt >= 1.0:
                fail_mech = "target_reached_price_violation"
            elif r_opt < 1.0:
                fail_mech = "target_reached_option_error"
            else:
                fail_mech = "target_reached_other_error"
        else:
            if ep["status"] == "invalid_action_exhausted":
                fail_mech = "invalid_action_exhausted"
            elif ep["status"] == "context_limit":
                fail_mech = "context_limit_abort"
            elif reached_target and len(subpage_turns) >= 3:
                fail_mech = "target_reached_subpage_loop_timeout"
            elif reached_target:
                fail_mech = "target_reached_timeout_or_abort"
            elif target_shown:
                fail_mech = "recalled_but_timeout_or_loop"
            else:
                fail_mech = "search_recall_deficit_timeout"

    # Potential branch opportunities for this failed episode (preserving 1 task -> ranked candidate opportunities)
    opportunities: list[dict[str, Any]] = []

    def _add_opp(bucket: str, turn_1based: int, sub_tag: str, note: str) -> None:
        if turn_1based < 1 or turn_1based > len(turns):
            return
        tr_at = turns[turn_1based - 1]
        opportunities.append({
            "bucket": bucket,
            "branch_turn_1based": turn_1based,
            "prefix_len": turn_1based - 1,
            "sub_tag": sub_tag,
            "student_action_at_branch": tr_at.get("executed_action") or tr_at.get("raw_extracted_action"),
            "page_type_at_branch": detect_page_type(str(tr_at.get("policy_observation_sent") or "")),
            "note": note,
        })

    if r_succ < 1.0:
        if fail_mech == "wrong_product_target_visible_on_p1":
            if first_wrong_click_turn is not None:
                pre_asins_wc = extract_list_asins_from_avail(
                    str(turns[first_wrong_click_turn - 1].get("policy_observation_sent") or ""),
                    turns[first_wrong_click_turn - 1].get("available_actions"),
                )
                if tid in pre_asins_wc:
                    _add_opp("A_Prevention", first_wrong_click_turn, "list_wrong_pick_target_visible",
                             f"Target visible on list at T{first_wrong_click_turn}, student clicked {first_wrong_asin}.")
                if first_wrong_click_turn + 1 <= len(turns):
                    _add_opp("B1_Recovery", first_wrong_click_turn + 1, "wrong_item_detail_target_on_prior_list",
                             f"Entered wrong item {first_wrong_asin} at T{first_wrong_click_turn}; target on prior list.")
        elif fail_mech == "wrong_product_search_recall_miss":
            if first_wrong_click_turn is not None and first_wrong_click_turn + 1 <= len(turns):
                _add_opp("B2_Recovery", first_wrong_click_turn + 1, "wrong_item_detail_needs_rewrite",
                         f"Entered wrong item {first_wrong_asin} after recall-miss query '{searches[0]['query'] if searches else ''}'.")
            if searches and searches[0]["turn"] + 1 <= len(turns):
                g_sub = (
                    "price_noise" if searches[0]["has_price_noise"]
                    else ("duplicate_search_loop" if duplicate_search_count >= 1 else "recall_miss_rewrite")
                )
                _add_opp("G_Rewrite", searches[0]["turn"] + 1, g_sub,
                         f"Query '{searches[0]['query']}' missed target on P1.")
        elif fail_mech == "recalled_but_timeout_or_loop":
            if first_wrong_click_turn is not None and first_wrong_click_turn + 1 <= len(turns):
                _add_opp("B1_Recovery", first_wrong_click_turn + 1, "wrong_item_then_timeout",
                         f"Target recalled, entered wrong item {first_wrong_asin}, ended in {ep['status']}.")
            if first_target_visible_turn is not None:
                _add_opp("A_Prevention", first_target_visible_turn, "recalled_but_timeout",
                         f"Target visible at T{first_target_visible_turn}, failed to converge ({ep['status']}).")
        elif fail_mech == "search_recall_deficit_timeout":
            if first_wrong_click_turn is not None and first_wrong_click_turn + 1 <= len(turns):
                _add_opp("B2_Recovery", first_wrong_click_turn + 1, "wrong_item_recall_timeout",
                         f"Recall-miss timeout after entering {first_wrong_asin}.")
            if searches and searches[0]["turn"] + 1 <= len(turns):
                g_sub = (
                    "price_noise" if searches[0]["has_price_noise"]
                    else ("duplicate_search_loop" if duplicate_search_count >= 1 else "recall_timeout_rewrite")
                )
                _add_opp("G_Rewrite", searches[0]["turn"] + 1, g_sub,
                         f"Never recalled target across {len(searches)} searches ({ep['status']}).")
        elif fail_mech == "reached_target_then_abandoned":
            bturn = abandoned_target_turn or ((first_target_click_turn + 1) if first_target_click_turn else len(turns))
            _add_opp("C_Control", min(bturn, len(turns)), "anti_abandon_matching_item",
                     f"Reached target at T{first_target_click_turn}, abandoned at T{abandoned_target_turn}.")
        elif fail_mech in ("target_reached_option_error", "target_reached_price_violation", "target_reached_other_error"):
            if repeat_option_clicks:
                sub = "anti_redundant_option_reclick"
                bturn = repeat_option_clicks[0][0]
            elif fail_mech == "target_reached_price_violation":
                sub = "option_price_jump_budget_check"
                bturn = buy_turn or len(turns)
            else:
                sub = "option_omission_or_wrong_opt"
                bturn = buy_turn or len(turns)
            _add_opp("C_Control", bturn, sub,
                     f"Reached target at T{first_target_click_turn}, {fail_mech} (r_opt={r_opt}, r_price={r_price}).")
        elif fail_mech in ("target_reached_subpage_loop_timeout", "target_reached_timeout_or_abort"):
            if repeat_option_clicks:
                sub = "anti_redundant_option_reclick"
                bturn = repeat_option_clicks[0][0]
            else:
                sub = "anti_loop_efficient_closure"
                bturn = min((first_target_click_turn or 2) + 1, len(turns))
            _add_opp("C_Control", bturn, sub,
                     f"Reached target at T{first_target_click_turn}, ended with {ep['status']}.")

    return {
        "task_id": tid,
        "source_batch": source_batch,
        "probe_stratum": ep["probe_stratum"],
        "sft_pool": ep["sft_pool"],
        "domain_zh": ep["domain_zh"],
        "is_multi_opt": bool(ep["is_multi_opt"]),
        "opt_exceeds_budget": bool(ep["opt_exceeds_budget"]),
        "blind_kw0_rank": ep.get("blind_kw0_rank"),
        "status": ep["status"],
        "steps": int(ep["steps"]),
        "r_succ": r_succ,
        "r_finish": r_finish,
        "r_opt": r_opt,
        "r_price": r_price,
        "purchased_asin": purch_asin,
        "reached_target": reached_target,
        "target_shown": target_shown,
        "first_p1_rank": first_p1_rank,
        "first_wrong_click_turn": first_wrong_click_turn,
        "first_wrong_asin": first_wrong_asin,
        "first_target_click_turn": first_target_click_turn,
        "n_searches": len(searches),
        "duplicate_search_count": duplicate_search_count,
        "first_query_has_price_noise": bool(searches[0]["has_price_noise"]) if searches else False,
        "n_subpage_clicks": len(subpage_turns),
        "n_repeat_option_clicks": len(repeat_option_clicks),
        "fail_mechanism": fail_mech,
        "opportunities": opportunities,
        "episode_wall_s": float(ep.get("episode_wall_s") or 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dirs", nargs="+", required=True, help="List of label=path pairs, e.g. primary=/path/to/e1_primary_360")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    analyzed: list[dict[str, Any]] = []
    batch_stats: dict[str, Any] = {}

    for spec in args.run_dirs:
        label, pstr = spec.split("=", 1)
        rdir = Path(pstr)
        eps = load_jsonl(rdir / "episodes.jsonl")
        turns = load_jsonl(rdir / "turns.jsonl")
        turns_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tr in turns:
            turns_by_tid[str(tr["task_id"])].append(tr)
        for tid in turns_by_tid:
            turns_by_tid[tid].sort(key=lambda x: int(x["turn"]))

        sub = [analyze_one_episode(ep, turns_by_tid[str(ep["task_id"])], label) for ep in eps]
        analyzed.extend(sub)
        n = len(sub)
        succ = sum(1 for x in sub if x["r_succ"] >= 1.0)
        batch_stats[label] = {
            "n_episodes": n,
            "r_succ_count": succ,
            "r_succ_pct": pct(succ, n),
            "n_failed": n - succ,
            "mean_steps": round(statistics.mean(x["steps"] for x in sub), 2) if n else 0.0,
            "total_wall_s": round(sum(x["episode_wall_s"] for x in sub), 1),
        }

    # Stratum breakdown
    by_stratum: dict[str, dict[str, Any]] = {}
    abg_mechs = {
        "wrong_product_target_visible_on_p1",
        "wrong_product_search_recall_miss",
        "recalled_but_timeout_or_loop",
        "search_recall_deficit_timeout",
    }
    c_mechs = {
        "target_reached_option_error",
        "target_reached_price_violation",
        "target_reached_other_error",
        "reached_target_then_abandoned",
        "target_reached_subpage_loop_timeout",
        "target_reached_timeout_or_abort",
    }
    for s in sorted({x["probe_stratum"] for x in analyzed}):
        rows = [x for x in analyzed if x["probe_stratum"] == s]
        n = len(rows)
        n_succ = sum(1 for x in rows if x["r_succ"] >= 1.0)
        n_abg = sum(1 for x in rows if x["fail_mechanism"] in abg_mechs)
        n_c = sum(1 for x in rows if x["fail_mechanism"] in c_mechs)
        by_stratum[s] = {
            "n": n,
            "succ": n_succ,
            "succ_pct": pct(n_succ, n),
            "fail": n - n_succ,
            "raw_abg": n_abg,
            "raw_abg_pct": pct(n_abg, n),
            "raw_c": n_c,
            "raw_c_pct": pct(n_c, n),
        }

    fail_mech_counts = dict(Counter(x["fail_mechanism"] for x in analyzed if x["r_succ"] < 1.0))
    failed_rows = [x for x in analyzed if x["r_succ"] < 1.0]
    raw_abg_tasks = [x for x in failed_rows if x["fail_mechanism"] in abg_mechs]
    raw_c_tasks = [x for x in failed_rows if x["fail_mechanism"] in c_mechs]

    opp_counts = Counter()
    for x in failed_rows:
        for b in {o["bucket"] for o in x["opportunities"]}:
            opp_counts[b] += 1

    # Estimate clean ABG tasks (~78% clean factor) + 4 A3.1 A/G backup reserves
    est_clean_abg_plus_4 = round(len(raw_abg_tasks) * 0.78 + 4, 1)
    reserve_trigger_reasons: list[str] = []
    if est_clean_abg_plus_4 < 116:
        reserve_trigger_reasons.append(f"est_clean_abg_plus_4 ({est_clean_abg_plus_4}) < 116")
    if opp_counts["B2_Recovery"] < 18:
        reserve_trigger_reasons.append(f"raw_B2_opp ({opp_counts['B2_Recovery']}) tight for 14 B2-delta + 22 G-gamma")
    if opp_counts["G_Rewrite"] < 28:
        reserve_trigger_reasons.append(f"raw_G_opp ({opp_counts['G_Rewrite']}) tight for 22 G-gamma + 14 B2-delta")

    out = {
        "schema_version": "stage-a3_2-wp1-rollout-analysis-v1",
        "batch_stats": batch_stats,
        "total_episodes": len(analyzed),
        "total_success": sum(1 for x in analyzed if x["r_succ"] >= 1.0),
        "total_failed": len(failed_rows),
        "raw_abg_failed_tasks": len(raw_abg_tasks),
        "raw_c_failed_tasks": len(raw_c_tasks),
        "est_clean_abg_plus_4_reserves": est_clean_abg_plus_4,
        "reserve_90_triggered": bool(reserve_trigger_reasons),
        "reserve_90_trigger_reasons": reserve_trigger_reasons,
        "by_stratum": by_stratum,
        "fail_mechanism_counts": fail_mech_counts,
        "opportunity_task_counts_non_exclusive": dict(opp_counts),
        "failed_episodes": failed_rows,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "failed_episodes"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
