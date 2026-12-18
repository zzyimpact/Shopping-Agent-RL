#!/usr/bin/env python3
"""Stage A3.1-Prep WP3: Native Trace Integrity Verification, Comprehensive Summary Stats,
Preliminary Candidate Branch-State Catalog (A/B/C/G + Rational Controls + Success Candidates +
Diagnostic Cases), Cross-Reference with Remaining 18 A1 Failed Tasks, and Optional CPU Exact
Replay Spot-Checks.

Strictly read-only on A1/A2/A3.0 assets and native rollout outputs.
Does NOT certify preliminary candidates or unaudited student successes for official SFT-V2 supervision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH, assert_sft_v2_task_ids_allowed
from env.teacher_env_client import TeacherEnvClient
from rollout.prompt import assert_no_evaluator_leakage
from training.sft_v2_replay import replay_to_branch

GOV_CSV = REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH
A1_SUMMARY_PATH = REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe/wp4_probe_summary.json"
A1_CURATED_PATH = REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe/wp4_curated_error_prefixes_for_a2.json"
A2_STORE_PATH = REPO_ROOT / "experiments/phase2/stage_a2/internal_case_store/cases.json"
EXPECTED_HARNESS_SHA = "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_thought_and_action(resp: str) -> tuple[str, str]:
    idx = resp.rfind("Action:")
    if idx == -1:
        th = re.sub(r"^Thought:\s*", "", resp.strip()).strip()
        return th, ""
    th = re.sub(r"^Thought:\s*", "", resp[:idx].strip()).strip()
    act = resp[idx + len("Action:") :].strip()
    return th, act


def extract_asins(avail: dict[str, Any] | None) -> list[str]:
    if not avail:
        return []
    return [c for c in (avail.get("clickables") or []) if isinstance(c, str) and c.isdigit() and len(c) >= 10]


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def quantile_stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "min": None, "p50": None, "mean": None, "p90": None, "p95": None, "max": None}
    s = sorted(vals)
    n = len(s)
    return {
        "count": n,
        "min": round(s[0], 3),
        "p50": round(statistics.median(s), 3),
        "mean": round(statistics.mean(s), 3),
        "p90": round(s[min(n - 1, int(0.90 * (n - 1)))], 3),
        "p95": round(s[min(n - 1, int(0.95 * (n - 1)))], 3),
        "max": round(s[-1], 3),
    }


def analyze_episode(ep: dict[str, Any], turns: list[dict[str, Any]]) -> dict[str, Any]:
    tid = str(ep["task_id"])
    rm = ep.get("reward_metrics") or {}
    r_succ = float(rm.get("r_succ", 0.0))
    r_finish = float(rm.get("r_finish", 0.0))
    r_opt = float(rm.get("r_option", 0.0))
    r_price = float(rm.get("r_price", 0.0))
    r_att = float(rm.get("r_attribute", 0.0))
    r_cat = float(rm.get("r_category", 0.0))
    tp = ep.get("terminal_purchase") or {}
    purch_asin = str(tp.get("asin") or tp.get("purchased_asin") or "")

    searches: list[dict[str, Any]] = []
    search_queries: list[str] = []
    clicked_asins: list[tuple[int, str]] = []
    subpage_turns: list[int] = []
    backtrack_turns: list[int] = []
    option_clicks: list[tuple[int, str]] = []
    shown_asins_any: set[str] = set()
    first_p1_rank: int | None = None
    first_target_visible_turn: int | None = None
    first_wrong_click_turn: int | None = None
    first_wrong_asin: str | None = None
    first_target_click_turn: int | None = None
    buy_turn: int | None = None

    thought_lens: list[int] = []
    action_lens: list[int] = []
    turn_latencies: list[float] = []
    nav_buttons = {"back to search", "< prev", "next >", "features", "description", "reviews", "buy now", "search"}

    for tr in turns:
        tno = int(tr["turn"])
        raw_resp = str(tr.get("raw_model_response") or "")
        th, act_txt = extract_thought_and_action(raw_resp)
        thought_lens.append(len(th))
        action_lens.append(len(act_txt))
        if tr.get("turn_gen_time_s") is not None:
            turn_latencies.append(float(tr["turn_gen_time_s"]))

        pre_asins = extract_asins(tr.get("available_actions"))
        if tid in pre_asins and first_target_visible_turn is None:
            first_target_visible_turn = tno

        act = str(tr.get("executed_action") or "")
        if not tr.get("sent_to_env"):
            continue
        if act.startswith("search[") and act.endswith("]"):
            q = act[7:-1].strip()
            search_queries.append(q)
            post_asins = extract_asins(tr.get("post_step_available_actions"))
            shown_asins_any.update(post_asins)
            rk = (post_asins.index(tid) + 1) if tid in post_asins else None
            if not searches:
                first_p1_rank = rk
            searches.append({"turn": tno, "query": q, "p1_rank": rk})
        elif act == "click[next >]":
            shown_asins_any.update(extract_asins(tr.get("post_step_available_actions")))
        elif act.startswith("click[") and act.endswith("]"):
            tgt = act[6:-1].strip()
            tgt_low = tgt.lower()
            if tgt.isdigit() and len(tgt) >= 10:
                clicked_asins.append((tno, tgt))
                if tgt == tid:
                    if first_target_click_turn is None:
                        first_target_click_turn = tno
                else:
                    if first_wrong_click_turn is None:
                        first_wrong_click_turn = tno
                        first_wrong_asin = tgt
            elif tgt_low in ("features", "description", "reviews"):
                subpage_turns.append(tno)
            elif tgt_low in ("< prev", "back to search"):
                backtrack_turns.append(tno)
            elif tgt_low == "buy now":
                buy_turn = tno
            elif tgt_low not in nav_buttons:
                option_clicks.append((tno, tgt))

    unique_asins = {a for _, a in clicked_asins}
    unique_searches = set(search_queries)
    repeat_search_count = len(search_queries) - len(unique_searches)
    reached_target = first_target_click_turn is not None
    target_shown = tid in shown_asins_any

    # Failure mechanism classification (posterior diagnostic, NEVER visible to model/Teacher)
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

    # Candidate branch points (can produce multiple candidates per failed task, preserving task_id!)
    branch_candidates: list[dict[str, Any]] = []
    rational_controls: list[dict[str, Any]] = []
    success_tags: list[str] = []

    def _add_branch(cat: str, turn_1based: int, sub_type: str, rec_cfg: str, note: str) -> None:
        if turn_1based < 1 or turn_1based > len(turns):
            return
        tr_at = turns[turn_1based - 1]
        branch_candidates.append({
            "candidate_id": f"a31p_{tid}_t{turn_1based}_{cat[:1]}",
            "task_id": tid,
            "batch_name": ep["batch_name"],
            "probe_stratum": ep["probe_stratum"],
            "domain_zh": ep["domain_zh"],
            "sft_pool": ep["sft_pool"],
            "in_frozen_sft": bool(ep["in_frozen_sft"]),
            "in_grpo_u50": bool(ep["in_grpo_u50"]),
            "behavior_category": cat,
            "sub_type": sub_type,
            "fail_mechanism": fail_mech,
            "branch_turn_1based": turn_1based,
            "prefix_turns_count": turn_1based - 1,
            "student_original_action_at_branch": tr_at.get("executed_action") or tr_at.get("raw_extracted_action"),
            "student_original_intervention": tr_at.get("harness_intervention"),
            "recommended_teacher_mode": rec_cfg,
            "visible_prefix_len_msgs": 2 * turn_1based,
            "is_multi_opt": bool(ep["is_multi_opt"]),
            "opt_exceeds_budget": bool(ep["opt_exceeds_budget"]),
            "blind_kw0_rank": ep["blind_kw0_rank"],
            "first_p1_rank_posterior": first_p1_rank,
            "note": note,
            "certification_status": "preliminary_candidate_unaudited",
        })

    if r_succ < 1.0:
        # Identify rational student original actions inside failed episodes (failure != all steps wrong)
        if searches and searches[0]["p1_rank"] is not None:
            rational_controls.append({
                "task_id": tid,
                "turn_1based": searches[0]["turn"],
                "student_action": f"search[{searches[0]['query']}]",
                "reason": f"Initial search cleanly recalled target at P1 rank {searches[0]['p1_rank']} before later failure ({fail_mech}).",
            })
        if first_target_click_turn is not None:
            rational_controls.append({
                "task_id": tid,
                "turn_1based": first_target_click_turn,
                "student_action": f"click[{tid}]",
                "reason": f"Student accurately clicked target item before later failure ({fail_mech}).",
            })

        if fail_mech == "wrong_product_target_visible_on_p1":
            # Branch A: on the list page where target was visible and student clicked wrong product
            if first_wrong_click_turn is not None:
                pre_asins_wc = extract_asins(turns[first_wrong_click_turn - 1].get("available_actions"))
                if tid in pre_asins_wc:
                    _add_branch(
                        "A_list_selection",
                        first_wrong_click_turn,
                        "list_wrong_item_pick_target_visible",
                        "alpha_or_delta",
                        f"Target visible at list page (turn {first_wrong_click_turn}), student clicked wrong item {first_wrong_asin}.",
                    )
                # Branch B: inside wrong item detail page right after entering it
                if first_wrong_click_turn + 1 <= len(turns):
                    _add_branch(
                        "B_item_verification_recovery",
                        first_wrong_click_turn + 1,
                        "wrong_item_page_recognize_and_backtrack",
                        "delta_or_alpha",
                        f"Inside wrong item {first_wrong_asin} detail page; target already visible on prior list page.",
                    )
        elif fail_mech == "wrong_product_search_recall_miss":
            # Branch G: search recall miss -> query rewrite needed
            if first_wrong_click_turn is not None and first_wrong_click_turn + 1 <= len(turns):
                _add_branch(
                    "B_item_verification_recovery",
                    first_wrong_click_turn + 1,
                    "wrong_item_page_reject_then_rewrite",
                    "delta",
                    f"Inside wrong item {first_wrong_asin} after recall-miss search; requires rejecting item + backtracking to rewrite.",
                )
            # Also list-level G candidate right after first recall-miss search (turn 2)
            if len(turns) >= 2 and searches:
                _add_branch(
                    "G_query_rewrite",
                    searches[0]["turn"] + 1,
                    "list_recall_miss_needs_back_to_search_or_rewrite",
                    "delta_or_alpha",
                    f"First query '{searches[0]['query']}' missed target on P1; list page has no target match.",
                )
        elif fail_mech in ("target_reached_option_error", "target_reached_price_violation", "target_reached_other_error"):
            # Branch C: right before buy_turn (or first wrong option turn inside target page)
            target_branch = buy_turn or len(turns)
            _add_branch(
                "C_pre_purchase_decision",
                target_branch,
                fail_mech,
                "alpha_or_delta",
                f"Reached target item at turn {first_target_click_turn}, failed at buy turn {target_branch} (r_opt={r_opt}, r_price={r_price}, r_att={r_att}).",
            )
        elif fail_mech == "reached_target_then_abandoned":
            # Find turn right after reaching target where student left target instead of selecting/buying
            after_t = (first_target_click_turn + 1) if first_target_click_turn is not None else len(turns)
            _add_branch(
                "C_pre_purchase_decision",
                min(after_t, len(turns)),
                "reached_target_then_abandoned",
                "delta",
                f"Student reached target at turn {first_target_click_turn} then abandoned and bought wrong item {purch_asin}.",
            )
        elif fail_mech == "target_reached_subpage_loop_timeout":
            sub_in_target = [t for t in subpage_turns if first_target_click_turn is None or t > first_target_click_turn]
            bturn = sub_in_target[1] if len(sub_in_target) >= 2 else (sub_in_target[0] if sub_in_target else min(len(turns), 4))
            _add_branch(
                "C_pre_purchase_decision",
                bturn,
                "subpage_loop_bounded_stop_or_buy",
                "alpha_or_delta",
                f"Reached target then looped on subpages ({len(subpage_turns)} subpage clicks) until {ep['status']}.",
            )
        elif fail_mech == "recalled_but_timeout_or_loop":
            bturn = first_target_visible_turn or (searches[0]["turn"] + 1 if searches else 2)
            _add_branch(
                "A_list_selection",
                min(bturn, len(turns)),
                "recalled_but_failed_to_converge",
                "delta",
                f"Target was recalled on search list, but episode ended with {ep['status']} (steps={ep['steps']}).",
            )
        elif fail_mech == "search_recall_deficit_timeout":
            bturn = (searches[0]["turn"] + 1) if searches else 1
            _add_branch(
                "G_query_rewrite",
                min(bturn, len(turns)),
                "search_recall_deficit_timeout",
                "delta",
                f"Target never recalled across {len(searches)} searches; ended with {ep['status']}.",
            )
        elif fail_mech == "target_reached_timeout_or_abort":
            bturn = min((first_target_click_turn or 2) + 1, len(turns))
            _add_branch(
                "C_pre_purchase_decision",
                bturn,
                "target_reached_timeout_or_abort",
                "delta",
                f"Reached target at turn {first_target_click_turn}, failed to converge ({ep['status']}).",
            )
        else:
            _add_branch(
                "diagnostic_unidentifiable_branch",
                min(len(turns), 2),
                fail_mech or ep["status"],
                "manual_diagnosis_first",
                f"Requires manual inspection before choosing branch point (status={ep['status']}, fail_mech={fail_mech}).",
            )
    else:
        # Successful trajectory behavior inventory (WP3 §5.3)
        is_first_screen_right = (first_target_click_turn is not None and first_wrong_click_turn is None and len(searches) == 1)
        is_direct_buy_clean = (
            len(subpage_turns) == 0
            and len(backtrack_turns) == 0
            and int(ep.get("local_intervention_count", 0)) == 0
        )
        if is_first_screen_right:
            success_tags.append("first_screen_accurate_pick")
            if first_p1_rank is not None and first_p1_rank >= 2:
                success_tags.append("first_screen_non_top1_accurate_pick")
        if len(option_clicks) >= 1 and (ep["is_multi_opt"] or ep["opt_exceeds_budget"] or ep["has_single_val_group"]):
            success_tags.append("required_option_or_price_jump_check")
        if is_direct_buy_clean and len(turns) <= 5:
            success_tags.append("decisive_direct_buy_no_overexploration")
        if len(subpage_turns) >= 1 and len(subpage_turns) <= 2:
            success_tags.append("bounded_subpage_check_and_buy")
        if len(unique_asins) >= 2 and first_wrong_click_turn is not None and reached_target:
            success_tags.append("nontrivial_wrong_pick_recovery")
        if len(unique_searches) >= 2:
            success_tags.append("nontrivial_query_rewrite_success")
        if len(unique_asins) >= 2:
            success_tags.append("multi_product_comparison_success")
        if int(ep.get("local_intervention_count", 0)) > 0:
            success_tags.append("recovered_after_harness_intervention")

    return {
        "task_id": tid,
        "batch_name": ep["batch_name"],
        "manifest_index": int(ep["manifest_index"]),
        "probe_stratum": ep["probe_stratum"],
        "domain_zh": ep["domain_zh"],
        "sft_pool": ep["sft_pool"],
        "in_frozen_sft": bool(ep["in_frozen_sft"]),
        "in_grpo_u50": bool(ep["in_grpo_u50"]),
        "in_teacher_sp_raw": bool(ep["in_teacher_sp_raw"]),
        "n_teacher_sp_attempts": int(ep["n_teacher_sp_attempts"]),
        "is_multi_opt": bool(ep["is_multi_opt"]),
        "opt_exceeds_budget": bool(ep["opt_exceeds_budget"]),
        "has_single_val_group": bool(ep["has_single_val_group"]),
        "any_persona_only_opt": bool(ep["any_persona_only_opt"]),
        "blind_kw0_rank": ep["blind_kw0_rank"],
        "status": ep["status"],
        "r_succ": r_succ,
        "r_finish": r_finish,
        "r_option": r_opt,
        "r_price": r_price,
        "r_attribute": r_att,
        "r_category": r_cat,
        "steps": int(ep["steps"]),
        "generation_turns": int(ep["generation_turns"]),
        "wall_s": float(ep["wall_s"]),
        "generation_time_s": float(ep.get("generation_time_s", 0.0)),
        "environment_wait_s": float(ep.get("environment_wait_s", 0.0)),
        "peak_metal_gb": float(ep.get("peak_metal_gb", 0.0)),
        "input_tokens": ep.get("input_tokens"),
        "generated_tokens": ep.get("generated_tokens"),
        "intervention_counts": dict(ep.get("intervention_counts") or {}),
        "local_intervention_count": int(ep.get("local_intervention_count", 0)),
        "normalized_action_count": int(ep.get("normalized_action_count", 0)),
        "invalid_action_count": int(ep.get("invalid_action_count", 0)),
        "malformed_action_count": int(ep.get("malformed_action_count", 0)),
        "n_searches": len(search_queries),
        "n_unique_searches": len(unique_searches),
        "repeat_search_count": repeat_search_count,
        "n_unique_products": len(unique_asins),
        "n_subpage_clicks": len(subpage_turns),
        "n_backtracks": len(backtrack_turns),
        "n_option_clicks": len(option_clicks),
        "first_p1_rank": first_p1_rank,
        "target_shown": target_shown,
        "reached_target": reached_target,
        "purchased_asin": purch_asin or None,
        "mean_thought_chars": round(statistics.mean(thought_lens), 1) if thought_lens else 0.0,
        "mean_action_chars": round(statistics.mean(action_lens), 1) if action_lens else 0.0,
        "thought_lens": thought_lens,
        "action_lens": action_lens,
        "turn_latencies": turn_latencies,
        "fail_mechanism": fail_mech,
        "branch_candidates": branch_candidates,
        "rational_controls": rational_controls,
        "success_tags": success_tags,
    }


def _group_rate_table(items: list[dict[str, Any]], key_fn) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        buckets[str(key_fn(it))].append(it)
    out = {}
    for k in sorted(buckets):
        rows = buckets[k]
        n = len(rows)
        succ = sum(1 for r in rows if r["r_succ"] >= 1.0)
        out[k] = {
            "n": n,
            "success": succ,
            "fail": n - succ,
            "success_rate_pct": pct(succ, n),
            "mean_steps": round(statistics.mean(r["steps"] for r in rows), 2),
            "mean_wall_s": round(statistics.mean(r["wall_s"] for r in rows), 2),
        }
    return out


def compute_a1_remaining_18_summary() -> dict[str, Any]:
    """Read-only inventory of the 18 unused A1 failed tasks not used in A2 Teacher pilot."""
    all240_path = REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe/wp4_all_240_episodes_classified.json"
    all240 = json.loads(all240_path.read_text(encoding="utf-8"))
    a1_cur_raw = json.loads(A1_CURATED_PATH.read_text(encoding="utf-8"))
    a1_cands = a1_cur_raw["candidates"] if isinstance(a1_cur_raw, dict) else a1_cur_raw
    a2_store = json.loads(A2_STORE_PATH.read_text(encoding="utf-8"))
    used_tids = {str(c["task_id"]) for c in a2_store["cases"]}

    # All A1 failed tasks across E0+E1 (38 total - 20 used in A2 = 18 remaining)
    by_tid_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for model_rows in all240.values():
        if isinstance(model_rows, list):
            for r in model_rows:
                if float(r.get("r_succ", 0.0)) < 1.0:
                    by_tid_all[str(r["task_id"])].append(r)

    by_tid_cur: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in a1_cands:
        by_tid_cur[str(c["task_id"])].append(c)

    unused_all_18 = sorted(set(by_tid_all) - used_tids)
    unused_cur_15 = sorted(set(by_tid_cur) - used_tids)
    e1_fail_unused = sorted({tid for tid, rows in by_tid_all.items() if any(r["model_label"] == "E1" for r in rows)} - used_tids)

    mech_counts = Counter()
    rec_counts = Counter()
    unused_list = []
    for tid in unused_all_18:
        cur_rows = by_tid_cur.get(tid, [])
        all_rows = by_tid_all[tid]
        rep = (
            next((x for x in cur_rows if x.get("model_label") == "E1"), None)
            or (cur_rows[0] if cur_rows else None)
            or next((x for x in all_rows if x.get("model_label") == "E1"), all_rows[0])
        )
        mech = rep.get("fail_mechanism") or rep.get("failure_mechanism") or "unknown"
        rec = rep.get("recommended_a2_config") or "manual_review"
        mech_counts[mech] += 1
        rec_counts[rec] += 1
        unused_list.append({
            "task_id": tid,
            "has_e1_failure": any(r["model_label"] == "E1" for r in all_rows),
            "has_e0_failure": any(r["model_label"] == "E0" for r in all_rows),
            "in_a1_curated_45_prefixes": tid in by_tid_cur,
            "representative_model": rep.get("model_label"),
            "fail_mechanism": mech,
            "recommended_a2_config": rec,
            "in_frozen_sft": rep.get("in_frozen_sft"),
        })
    return {
        "a1_total_failed_unique_tasks_e0_or_e1": len(by_tid_all),
        "a1_curated_45_unique_tasks": len(by_tid_cur),
        "used_in_a2_pilot_unique_tasks": len(used_tids),
        "remaining_unused_a1_failed_tasks_total": len(unused_all_18),
        "remaining_unused_a1_e1_failed_tasks": len(e1_fail_unused),
        "remaining_unused_a1_curated_prefix_tasks": len(unused_cur_15),
        "remaining_by_fail_mechanism": dict(mech_counts),
        "remaining_by_recommended_config": dict(rec_counts),
        "tasks": unused_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--spot-check-replay", type=int, default=0, help="Number of priority candidates to CPU-replay verify")
    parser.add_argument("--endpoint", default="http://127.0.0.1:56112")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen manifests
    expected_tasks: dict[str, dict[str, Any]] = {}
    manifest_hashes: dict[str, str] = {}
    for mp_str in args.manifests:
        mp = Path(mp_str)
        m = json.loads(mp.read_text(encoding="utf-8"))
        manifest_hashes[m["manifest_name"]] = sha256_file(mp)
        for t in m["tasks"]:
            expected_tasks[str(t["task_id"])] = t

    # Load & verify native runs
    all_eps: list[dict[str, Any]] = []
    all_turns_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_infra_errors: list[dict[str, Any]] = []
    native_file_hashes: dict[str, dict[str, Any]] = {}
    run_metadatas: dict[str, Any] = {}

    for rdir_str in args.run_dirs:
        rdir = Path(rdir_str)
        ep_p = rdir / "episodes.jsonl"
        tr_p = rdir / "turns.jsonl"
        err_p = rdir / "infra_errors.jsonl"
        meta_p = rdir / "run_metadata.json"
        if meta_p.is_file():
            run_metadatas[rdir.name] = json.loads(meta_p.read_text(encoding="utf-8"))
        file_rec: dict[str, Any] = {}
        for fn, fp in [("episodes.jsonl", ep_p), ("turns.jsonl", tr_p), ("infra_errors.jsonl", err_p), ("run_metadata.json", meta_p)]:
            if fp.is_file():
                file_rec[fn] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
        native_file_hashes[rdir.name] = file_rec

        eps = load_jsonl(ep_p)
        trs = load_jsonl(tr_p)
        errs = load_jsonl(err_p)
        all_eps.extend(eps)
        all_infra_errors.extend(errs)
        for tr in trs:
            all_turns_by_tid[str(tr["task_id"])].append(tr)

    for tid in all_turns_by_tid:
        all_turns_by_tid[tid].sort(key=lambda x: int(x["turn"]))

    # Strict native integrity checks
    seen_tids = [str(e["task_id"]) for e in all_eps]
    duplicate_tids = [tid for tid, c in Counter(seen_tids).items() if c > 1]
    missing_from_manifest = sorted(set(expected_tasks) - set(seen_tids))
    extra_outside_manifest = sorted(set(seen_tids) - set(expected_tasks))

    leakage_errors = 0
    harness_hash_mismatches = 0
    turn_count_mismatches = 0
    missing_turn_timings = 0

    for ep in all_eps:
        tid = str(ep["task_id"])
        if ep.get("harness_config_sha256") != EXPECTED_HARNESS_SHA:
            harness_hash_mismatches += 1
        trs = all_turns_by_tid.get(tid, [])
        if len(trs) != int(ep["generation_turns"]):
            turn_count_mismatches += 1
        for tr in trs:
            if tr.get("turn_gen_time_s") is None:
                missing_turn_timings += 1
        try:
            assert_no_evaluator_leakage(ep.get("messages") or [])
        except Exception:
            leakage_errors += 1

    gov_report = assert_sft_v2_task_ids_allowed(
        seen_tids,
        registry_path=GOV_CSV,
        allow_converted_single=False,
    )

    integrity_report = {
        "verified_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "planned_tasks": len(expected_tasks),
        "completed_episodes": len(all_eps),
        "unique_completed_tasks": len(set(seen_tids)),
        "duplicate_task_ids": duplicate_tids,
        "missing_task_ids": missing_from_manifest,
        "extra_task_ids": extra_outside_manifest,
        "infra_error_events": len(all_infra_errors),
        "unrecovered_infra_failures": len(missing_from_manifest),
        "harness_config_sha256_mismatches": harness_hash_mismatches,
        "turn_count_mismatches": turn_count_mismatches,
        "missing_turn_timings": missing_turn_timings,
        "evaluator_leakage_errors": leakage_errors,
        "governance_violation_count": gov_report["violation_count"],
        "governance_registry_sha256": gov_report["governance_registry_sha256"],
        "manifest_hashes": manifest_hashes,
        "native_file_hashes": native_file_hashes,
        "all_integrity_checks_passed": (
            not duplicate_tids
            and not missing_from_manifest
            and not extra_outside_manifest
            and harness_hash_mismatches == 0
            and turn_count_mismatches == 0
            and missing_turn_timings == 0
            and leakage_errors == 0
            and gov_report["violation_count"] == 0
        ),
    }

    # Per-episode analysis
    analyzed = [analyze_episode(ep, all_turns_by_tid[str(ep["task_id"])]) for ep in all_eps]
    analyzed.sort(key=lambda x: x["manifest_index"])

    n_total = len(analyzed)
    succs = [a for a in analyzed if a["r_succ"] >= 1.0]
    fails = [a for a in analyzed if a["r_succ"] < 1.0]

    all_thought_lens = [x for a in analyzed for x in a["thought_lens"]]
    all_action_lens = [x for a in analyzed for x in a["action_lens"]]
    all_turn_lats = [x for a in analyzed for x in a["turn_latencies"]]
    total_wall_s = sum(a["wall_s"] for a in analyzed)
    total_gen_s = sum(a["generation_time_s"] for a in analyzed)
    total_env_s = sum(a["environment_wait_s"] for a in analyzed)
    total_gen_turns = sum(a["generation_turns"] for a in analyzed)
    total_gen_tokens = sum(a["generated_tokens"] or 0 for a in analyzed)
    total_input_tokens = sum(a["input_tokens"] or 0 for a in analyzed)

    iv_counter: Counter[str] = Counter()
    for a in analyzed:
        for k, v in a["intervention_counts"].items():
            iv_counter[k] += int(v)

    step_hist = Counter(a["steps"] for a in analyzed)
    status_counts = Counter(a["status"] for a in analyzed)
    fail_mech_counts = Counter(a["fail_mechanism"] for a in fails)
    succ_tag_counts = Counter(tag for a in succs for tag in a["success_tags"])

    def _rank_bucket(a: dict[str, Any]) -> str:
        rk = a["blind_kw0_rank"]
        if rk == 1:
            return "rank_1"
        if rk is not None and 2 <= rk <= 5:
            return "rank_2_to_5"
        return "rank_ge6_or_none"

    a1_sum = json.loads(A1_SUMMARY_PATH.read_text(encoding="utf-8"))
    a1_e1_k1 = a1_sum["fixed_48_k1_paired"]
    a1_e1_all = a1_sum["model_summaries"]["E1"]

    summary_stats = {
        "schema_version": "stage-a3_1_prep-wp3-summary-v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "integrity_passed": integrity_report["all_integrity_checks_passed"],
        "overall": {
            "attempted_tasks": len(expected_tasks),
            "completed_tasks": n_total,
            "unique_independent_tasks": len({a["task_id"] for a in analyzed}),
            "infra_error_events": len(all_infra_errors),
            "unrecovered_infra_failures": len(missing_from_manifest),
            "policy_successes": len(succs),
            "policy_failures": len(fails),
            "success_rate_pct": pct(len(succs), n_total),
            "mean_r_finish": round(statistics.mean(a["r_finish"] for a in analyzed), 4) if analyzed else 0.0,
            "mean_r_option": round(statistics.mean(a["r_option"] for a in analyzed), 4) if analyzed else 0.0,
            "mean_r_price": round(statistics.mean(a["r_price"] for a in analyzed), 4) if analyzed else 0.0,
            "status_counts": dict(status_counts),
        },
        "by_batch": _group_rate_table(analyzed, lambda a: a["batch_name"]),
        "by_in_frozen_sft": _group_rate_table(analyzed, lambda a: "frozen_sft" if a["in_frozen_sft"] else "non_frozen_sft"),
        "by_sft_pool": _group_rate_table(analyzed, lambda a: a["sft_pool"]),
        "by_in_grpo_u50": _group_rate_table(analyzed, lambda a: "in_grpo_u50" if a["in_grpo_u50"] else "not_in_grpo_u50"),
        "by_probe_stratum": _group_rate_table(analyzed, lambda a: a["probe_stratum"]),
        "by_domain_zh": _group_rate_table(analyzed, lambda a: a["domain_zh"]),
        "by_multi_opt": _group_rate_table(analyzed, lambda a: "multi_opt" if a["is_multi_opt"] else "single_opt"),
        "by_opt_exceeds_budget": _group_rate_table(analyzed, lambda a: "price_jump_risk" if a["opt_exceeds_budget"] else "no_price_jump"),
        "by_blind_kw0_rank_bucket": _group_rate_table(analyzed, _rank_bucket),
        "by_persona_only_opt": _group_rate_table(analyzed, lambda a: "persona_only_opt" if a["any_persona_only_opt"] else "explicit_or_none"),
        "steps_and_turns": {
            "env_steps": quantile_stats([float(a["steps"]) for a in analyzed]),
            "generation_turns": quantile_stats([float(a["generation_turns"]) for a in analyzed]),
            "steps_histogram": {str(k): int(step_hist[k]) for k in sorted(step_hist)},
        },
        "lengths_and_latency": {
            "thought_chars_per_turn": quantile_stats([float(x) for x in all_thought_lens]),
            "action_chars_per_turn": quantile_stats([float(x) for x in all_action_lens]),
            "turn_gen_latency_s": quantile_stats(all_turn_lats),
            "episode_wall_s": quantile_stats([a["wall_s"] for a in analyzed]),
            "episode_gen_time_s": quantile_stats([a["generation_time_s"] for a in analyzed]),
            "episode_env_wait_s": quantile_stats([a["environment_wait_s"] for a in analyzed]),
            "total_generation_turns": total_gen_turns,
            "mean_generated_tokens_per_turn": round(total_gen_tokens / max(1, total_gen_turns), 2),
            "mean_input_tokens_per_episode": round(total_input_tokens / max(1, n_total), 1),
        },
        "gpu_and_resources": {
            "total_wall_s": round(total_wall_s, 2),
            "total_wall_min": round(total_wall_s / 60.0, 2),
            "total_generation_s": round(total_gen_s, 2),
            "total_env_wait_s": round(total_env_s, 2),
            "episodes_per_hour": round(n_total / (total_wall_s / 3600.0), 2) if total_wall_s > 0 else 0.0,
            "peak_metal_gb": quantile_stats([a["peak_metal_gb"] for a in analyzed]),
        },
        "interaction_and_harness": {
            "intervention_counts": dict(iv_counter),
            "episodes_with_any_local_intervention": sum(1 for a in analyzed if a["local_intervention_count"] > 0),
            "episodes_with_m1_normalization": sum(1 for a in analyzed if a["normalized_action_count"] > 0),
            "total_repeat_searches": sum(a["repeat_search_count"] for a in analyzed),
            "episodes_with_repeat_search": sum(1 for a in analyzed if a["repeat_search_count"] > 0),
            "episodes_with_multi_search_rewrite": sum(1 for a in analyzed if a["n_unique_searches"] >= 2),
            "episodes_with_backtrack": sum(1 for a in analyzed if a["n_backtracks"] > 0),
            "total_backtracks": sum(a["n_backtracks"] for a in analyzed),
            "episodes_with_subpage_visit": sum(1 for a in analyzed if a["n_subpage_clicks"] > 0),
            "total_subpage_clicks": sum(a["n_subpage_clicks"] for a in analyzed),
            "episodes_with_multi_product_visit": sum(1 for a in analyzed if a["n_unique_products"] >= 2),
        },
        "failure_mechanisms": dict(fail_mech_counts),
        "success_behavior_tags": dict(succ_tag_counts),
        "descriptive_comparison_vs_a1_e1": {
            "caveat": (
                "Descriptive comparison ONLY: task mix differs (A3.1-Prep includes reserve_52 untouched tasks and "
                "60%/40% non-SFT/SFT balance vs A1's 67%/33% heavily hard-skewed 48 tasks), and A3.1-Prep is strictly "
                "K=1 per task (CANNOT be used to estimate Pass@4)."
            ),
            "a1_e1_48_k1": {
                "n_tasks": a1_e1_k1["n_tasks"],
                "pass1_count": a1_e1_k1["e1_pass1"],
                "pass1_pct": a1_e1_k1["e1_pass1_pct"],
            },
            "a1_e1_120_k1_to_k4_episodes": {
                "total_episodes": a1_e1_all["total_episodes"],
                "overall_success_rate_pct": a1_e1_all["overall_success_rate_pct"],
                "mean_steps": a1_e1_all["mean_steps"],
                "mean_wall_s": a1_e1_all["mean_wall_s"],
                "peak_metal_gb_max": a1_e1_all["peak_metal_gb_max"],
                "mean_generated_tokens_per_turn": a1_e1_all["mean_generated_tokens_per_turn"],
                "mean_thought_chars_per_turn": a1_e1_all["mean_thought_chars_per_turn"],
            },
            "a3_1_prep_e1_k1": {
                "n_tasks": n_total,
                "pass1_count": len(succs),
                "pass1_pct": pct(len(succs), n_total),
                "mean_steps": round(statistics.mean(a["steps"] for a in analyzed), 2) if analyzed else 0.0,
                "mean_wall_s": round(statistics.mean(a["wall_s"] for a in analyzed), 2) if analyzed else 0.0,
                "peak_metal_gb_max": round(max(a["peak_metal_gb"] for a in analyzed), 3) if analyzed else 0.0,
                "mean_generated_tokens_per_turn": round(total_gen_tokens / max(1, total_gen_turns), 2),
                "mean_thought_chars_per_turn": round(statistics.mean(all_thought_lens), 1) if all_thought_lens else 0.0,
            },
        },
    }

    # Build Preliminary Candidate Branch-State Catalog (§5.2 & §5.3)
    all_branches = [b for a in fails for b in a["branch_candidates"]]
    branches_by_cat = Counter(b["behavior_category"] for b in all_branches)
    unique_tasks_by_cat: dict[str, set[str]] = defaultdict(set)
    for b in all_branches:
        unique_tasks_by_cat[b["behavior_category"]].add(b["task_id"])

    all_rational_controls = [rc for a in fails for rc in a["rational_controls"]]
    success_candidates = []
    for a in succs:
        success_candidates.append({
            "task_id": a["task_id"],
            "batch_name": a["batch_name"],
            "probe_stratum": a["probe_stratum"],
            "domain_zh": a["domain_zh"],
            "sft_pool": a["sft_pool"],
            "in_frozen_sft": a["in_frozen_sft"],
            "steps": a["steps"],
            "generation_turns": a["generation_turns"],
            "n_searches": a["n_searches"],
            "n_unique_products": a["n_unique_products"],
            "n_subpage_clicks": a["n_subpage_clicks"],
            "n_backtracks": a["n_backtracks"],
            "local_intervention_count": a["local_intervention_count"],
            "first_p1_rank": a["first_p1_rank"],
            "is_multi_opt": a["is_multi_opt"],
            "opt_exceeds_budget": a["opt_exceeds_budget"],
            "success_tags": a["success_tags"],
            "is_nontrivial_success": any(
                t in a["success_tags"]
                for t in (
                    "nontrivial_wrong_pick_recovery",
                    "nontrivial_query_rewrite_success",
                    "multi_product_comparison_success",
                    "bounded_subpage_check_and_buy",
                    "first_screen_non_top1_accurate_pick",
                )
            ),
            "certification_status": "unaudited_student_success_inventory_only",
        })

    a1_rem18 = compute_a1_remaining_18_summary()

    # Optional CPU exact replay spot-check on priority candidates across A/B/C/G
    replay_spot_checks: list[dict[str, Any]] = []
    if args.spot_check_replay > 0 and all_branches:
        # Pick balanced priority candidates across A, B, C, G (unique task_ids first)
        picked: list[dict[str, Any]] = []
        used_sp_tids: set[str] = set()
        cats_order = ["A_list_selection", "B_item_verification_recovery", "C_pre_purchase_decision", "G_query_rewrite"]
        per_cat_target = max(1, args.spot_check_replay // len(cats_order))
        for cat in cats_order:
            cat_cands = [b for b in all_branches if b["behavior_category"] == cat and b["task_id"] not in used_sp_tids]
            for c in cat_cands[:per_cat_target]:
                picked.append(c)
                used_sp_tids.add(c["task_id"])
        # Fill remaining up to args.spot_check_replay
        for b in all_branches:
            if len(picked) >= args.spot_check_replay:
                break
            if b["task_id"] not in used_sp_tids:
                picked.append(b)
                used_sp_tids.add(b["task_id"])

        client = TeacherEnvClient(args.endpoint, timeout=60.0, expected_protocol_version="v2")
        ep_by_tid = {str(e["task_id"]): e for e in all_eps}
        for c in picked:
            tid = c["task_id"]
            bturn = int(c["branch_turn_1based"])
            ep = ep_by_tid[tid]
            trs = all_turns_by_tid[tid]
            prefix_trs = trs[: bturn - 1]
            prefix_raws = [str(t["raw_model_response"]) for t in prefix_trs]
            branch_tr = trs[bturn - 1]
            # Build expected turn reference records compatible with replay_to_branch
            exp_native = [
                {
                    "turn": int(t["turn"]),
                    "raw_model_response": t["raw_model_response"],
                    "executed_action": t["executed_action"],
                    "action_valid": t["action_valid"],
                    "sent_to_env": t["sent_to_env"],
                    "harness_intervention": t["harness_intervention"],
                    "policy_observation_sent": t["policy_observation_sent"],
                    "available_actions": t["available_actions"],
                    "tracker_state_snapshot": t.get("tracker_state_snapshot"),
                }
                for t in prefix_trs
            ]
            exp_branch = {
                "policy_observation_sent": branch_tr["policy_observation_sent"],
                "available_actions": branch_tr["available_actions"],
                "env_seed": int(ep["env_seed"]),
                "turn_1based": bturn,
            }
            t0 = time.monotonic()
            ver, _ = replay_to_branch(
                client=client,
                task_id=tid,
                scenario="single_persona",
                prefix_raw_responses=prefix_raws,
                expected_native_turns=exp_native,
                expected_branch_turn_record=exp_branch,
                expected_harness_config_sha256=ep["harness_config_sha256"],
                expected_env_seed=int(ep["env_seed"]),
                harness_preset="v2_default",
                env_seed=int(ep["env_seed"]),
                keep_session_open=False,
                replay_mode="raw_responses",
            )
            replay_spot_checks.append({
                "candidate_id": c["candidate_id"],
                "task_id": tid,
                "behavior_category": c["behavior_category"],
                "fail_mechanism": c["fail_mechanism"],
                "branch_turn_1based": bturn,
                "prefix_turns": len(prefix_raws),
                "verified_exact": bool(ver.verified_exact),
                "verification_status": ver.verification_status,
                "replay_s": round(time.monotonic() - t0, 3),
                "diffs_count": len(ver.diffs),
                "error": ver.error,
            })

    candidate_catalog = {
        "schema_version": "stage-a3_1_prep-wp3-candidate-catalog-v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "certification_disclaimer": (
            "Preliminary mechanical inventory ONLY. None of these candidate branch states or unaudited "
            "student successes are certified for official SFT-V2 supervision. Offline target positions "
            "were used solely for posterior case classification and are NEVER visible to student or Teacher."
        ),
        "supply_overview": {
            "total_completed_independent_tasks": n_total,
            "independent_failed_tasks": len(fails),
            "independent_succeeded_tasks": len(succs),
            "total_candidate_branch_points": len(all_branches),
            "candidate_branch_points_by_category": dict(branches_by_cat),
            "independent_tasks_by_category": {k: len(v) for k, v in sorted(unique_tasks_by_cat.items())},
            "rational_student_original_action_controls": len(all_rational_controls),
            "unique_failed_tasks_with_rational_prefix_steps": len({r["task_id"] for r in all_rational_controls}),
            "nontrivial_success_candidates_count": sum(1 for s in success_candidates if s["is_nontrivial_success"]),
            "direct_clean_success_candidates_count": sum(
                1 for s in success_candidates if "decisive_direct_buy_no_overexploration" in s["success_tags"]
            ),
            "a1_remaining_unused_failed_tasks_total": a1_rem18["remaining_unused_a1_failed_tasks_total"],
            "a1_remaining_unused_e1_failed_tasks": a1_rem18["remaining_unused_a1_e1_failed_tasks"],
            "a1_remaining_unused_curated_prefix_tasks": a1_rem18["remaining_unused_a1_curated_prefix_tasks"],
            "combined_unused_failed_tasks_pool": len(fails) + a1_rem18["remaining_unused_a1_failed_tasks_total"],
        },
        "cpu_exact_replay_spot_checks": {
            "checked_count": len(replay_spot_checks),
            "verified_exact_count": sum(1 for r in replay_spot_checks if r["verified_exact"]),
            "results": replay_spot_checks,
        },
        "a1_remaining_18_supplement": a1_rem18,
        "branch_candidates": all_branches,
        "rational_student_controls": all_rational_controls,
        "success_candidates": success_candidates,
    }

    # Full native rollout index (compact per-episode index without huge messages)
    rollout_index = [
        {k: v for k, v in a.items() if k not in ("thought_lens", "action_lens", "turn_latencies", "branch_candidates", "rational_controls")}
        for a in analyzed
    ]

    (out_dir / "native_integrity_verification.json").write_text(
        json.dumps(integrity_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "rollout_summary_stats.json").write_text(
        json.dumps(summary_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "preliminary_candidate_state_catalog.json").write_text(
        json.dumps(candidate_catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "full_rollout_index.json").write_text(
        json.dumps(rollout_index, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("WP3 Analysis Completed!")
    print("Integrity passed:", integrity_report["all_integrity_checks_passed"])
    print("Overall:", json.dumps(summary_stats["overall"], ensure_ascii=False))
    print("Supply overview:", json.dumps(candidate_catalog["supply_overview"], ensure_ascii=False, indent=2))
    if replay_spot_checks:
        print(
            f"CPU exact replay spot-checks: {candidate_catalog['cpu_exact_replay_spot_checks']['verified_exact_count']}/"
            f"{len(replay_spot_checks)} verified_exact!"
        )


if __name__ == "__main__":
    main()
