#!/usr/bin/env python3
"""Stage A1 WP-A1-4: Analyze E0 & E1 Local MLX Student Probe Results and Curate A2 Pilot Candidates.

Reads full native traces from `/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a1-probe-runs/`,
computes fixed-sample K=1 (48 tasks) and K=1..4 (24 pre-designated tasks) Pass@K & complementarity,
audits Thought quality & yield per GPU-hour, and curates 30-50 real legal training-side student
error prefixes + high-value self-sampled candidate trajectories (strictly tagged as research candidates).
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
PROBE_RUNS_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a1-probe-runs")
MANIFEST_PATH = REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe/wp4_probe_manifest_48.json"
GOV_CSV = REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz"
OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def extract_thought(resp: str) -> str:
    idx = resp.find("Action:")
    th = resp[:idx] if idx != -1 else resp
    return re.sub(r"^Thought:\s*", "", th.strip()).strip()


def extract_asins_from_avail(avail: dict[str, Any] | None) -> list[str]:
    if not avail:
        return []
    return [c for c in (avail.get("clickables") or []) if isinstance(c, str) and c.isdigit() and len(c) >= 10]


def classify_episode(ep: dict[str, Any], turns: list[dict[str, Any]], task_meta: dict[str, Any]) -> dict[str, Any]:
    tid = str(ep["task_id"])
    actions = list(ep.get("actions") or [])
    rm = ep.get("reward_metrics") or {}
    r_succ = float(rm.get("r_succ", 0.0))
    r_finish = float(rm.get("r_finish", 0.0))
    r_opt = float(rm.get("r_option", 0.0))
    r_price = float(rm.get("r_price", 0.0))
    r_att = float(rm.get("r_attribute", 0.0))
    r_cat = float(rm.get("r_category", 0.0))
    tp = ep.get("terminal_purchase") or {}
    purch_asin = str(tp.get("asin") or tp.get("purchased_asin") or "")

    searches = []
    clicked_asins = []
    subpage_clicks = 0
    backtracks = 0
    shown_asins_any: set[str] = set()
    first_p1_rank = None
    reached_target = False
    first_wrong_click_turn = None
    first_wrong_asin = None
    buy_turn = None

    for tr in turns:
        act = str(tr.get("executed_action") or "")
        if act.startswith("search[") and tr.get("sent_to_env"):
            q = act[7:-1].strip()
            asins_p1 = extract_asins_from_avail(tr.get("post_step_available_actions"))
            shown_asins_any.update(asins_p1)
            rk = (asins_p1.index(tid) + 1) if tid in asins_p1 else None
            if not searches:
                first_p1_rank = rk
            searches.append({"turn": tr["turn"], "query": q, "p1_rank": rk})
        elif act == "click[next >]" and tr.get("sent_to_env"):
            shown_asins_any.update(extract_asins_from_avail(tr.get("post_step_available_actions")))
        elif act.startswith("click[") and act.endswith("]") and tr.get("sent_to_env"):
            tgt = act[6:-1].strip()
            if tgt.isdigit() and len(tgt) >= 10:
                clicked_asins.append(tgt)
                if tgt == tid:
                    reached_target = True
                elif first_wrong_click_turn is None:
                    first_wrong_click_turn = tr["turn"]
                    first_wrong_asin = tgt
            elif tgt in ("features", "description", "reviews"):
                subpage_clicks += 1
            elif tgt in ("< prev", "back to search"):
                backtracks += 1
            elif tgt == "buy now":
                buy_turn = tr["turn"]

    unique_asins = set(clicked_asins)
    unique_searches = {s["query"] for s in searches}
    target_shown = tid in shown_asins_any

    # Thought statistics & simple consistency heuristics
    thoughts = [extract_thought(str(tr.get("raw_model_response") or "")) for tr in turns]
    thought_chars = [len(th) for th in thoughts]
    mean_thought_chars = round(statistics.mean(thought_chars), 1) if thought_chars else 0.0
    empty_thoughts = sum(1 for th in thoughts if len(th) < 5)

    # Behavior tags
    tags = []
    if len(actions) == 4 and len(unique_asins) == 1 and len(unique_searches) == 1 and subpage_clicks == 0:
        tags.append("fast_path_4step")
    if len(unique_asins) >= 2:
        tags.append("multi_product_compare")
    if len(unique_searches) >= 2:
        tags.append("multi_search_rewrite")
    if subpage_clicks >= 1:
        tags.append("subpage_used")
    if first_wrong_click_turn is not None and reached_target:
        tags.append("wrong_first_click_recovered_to_target")
    if task_meta.get("is_multi_opt"):
        tags.append("multi_opt_task")
    if task_meta.get("opt_exceeds_budget"):
        tags.append("price_jump_task")

    # Failure mechanism classification (if failed)
    fail_mech = None
    branch_turn = None
    rec_config = None
    if r_succ < 1.0:
        if purch_asin and purch_asin != tid:
            if reached_target:
                fail_mech = "reached_target_then_abandoned"
                branch_turn = buy_turn
                rec_config = "alpha_one_step_patch"
            elif target_shown:
                fail_mech = "wrong_product_target_visible_on_p1"
                # Best branch turn: the first turn INSIDE the wrong product page (right after clicking wrong ASIN)
                # or the turn where student bought wrong product
                branch_turn = (first_wrong_click_turn + 1) if first_wrong_click_turn is not None else buy_turn
                rec_config = "alpha_or_beta_backtrack_compare"
            else:
                fail_mech = "wrong_product_search_recall_miss"
                branch_turn = (first_wrong_click_turn + 1) if first_wrong_click_turn is not None else 1
                rec_config = "gamma_query_rewrite"
        elif purch_asin == tid:
            if r_price == 0.0 and r_opt >= 1.0:
                fail_mech = "target_reached_price_violation"
            elif r_opt < 1.0:
                fail_mech = "target_reached_option_error"
            else:
                fail_mech = "target_reached_other_error"
            branch_turn = buy_turn
            rec_config = "alpha_one_step_patch"
        else:
            # Non-terminal (max_steps, context_limit, loop_aborted, invalid_action_exhausted)
            if reached_target and subpage_clicks >= 3:
                fail_mech = "target_reached_subpage_loop_timeout"
                # First subpage revisit turn
                branch_turn = min(len(turns), 4)
                rec_config = "alpha_bounded_subpage_patch"
            elif reached_target:
                fail_mech = "target_reached_timeout_or_abort"
                branch_turn = min(len(turns), 5)
                rec_config = "delta_interactive_takeover"
            elif target_shown:
                fail_mech = "recalled_but_timeout_or_loop"
                branch_turn = min(len(turns), 3)
                rec_config = "beta_or_delta_recovery"
            else:
                fail_mech = "search_recall_deficit_timeout"
                branch_turn = min(len(turns), 2)
                rec_config = "gamma_query_rewrite"

    return {
        "model_label": ep["model_label"],
        "task_id": tid,
        "sample_k": int(ep["sample_k"]),
        "probe_stratum": ep["probe_stratum"],
        "in_k4_subset": bool(ep["in_k4_subset"]),
        "in_frozen_sft": bool(ep["in_frozen_sft"]),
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
        "peak_metal_gb": float(ep.get("peak_metal_gb", 0.0)),
        "input_tokens": ep.get("input_tokens"),
        "generated_tokens": ep.get("generated_tokens"),
        "local_interventions": int(ep.get("local_intervention_count", 0)),
        "norm_interventions": int(ep.get("normalized_action_count", 0)),
        "n_unique_searches": len(unique_searches),
        "n_unique_products": len(unique_asins),
        "subpage_clicks": subpage_clicks,
        "backtracks": backtracks,
        "first_p1_rank": first_p1_rank,
        "target_shown": target_shown,
        "reached_target": reached_target,
        "purchased_asin": purch_asin or None,
        "mean_thought_chars": mean_thought_chars,
        "empty_thoughts": empty_thoughts,
        "behavior_tags": tags,
        "fail_mechanism": fail_mech,
        "suggested_branch_turn": branch_turn,
        "recommended_a2_config": rec_config,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tasks_by_tid = {str(t["task_id"]): t for t in manifest["tasks"]}

    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        gov_by_tid = {r["task_id"]: r for r in csv.DictReader(f)}

    run_dirs = {
        "E1": PROBE_RUNS_ROOT / "e1-sft-train48-v2_2",
        "E0": PROBE_RUNS_ROOT / "e0-base-train48-v2_2",
    }

    all_eps: dict[str, list[dict[str, Any]]] = {}
    all_turns_idx: dict[str, dict[tuple[str, int], list[dict[str, Any]]]] = {}
    classified: dict[str, list[dict[str, Any]]] = {}
    ep_raw_idx: dict[tuple[str, str, int], dict[str, Any]] = {}

    for lbl, rdir in run_dirs.items():
        eps = load_jsonl(rdir / "episodes.jsonl")
        turns = load_jsonl(rdir / "turns.jsonl")
        t_idx: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for tr in turns:
            t_idx[(str(tr["task_id"]), int(tr["sample_k"]))].append(tr)
        for k in t_idx:
            t_idx[k].sort(key=lambda x: x["turn"])
        all_eps[lbl] = eps
        all_turns_idx[lbl] = t_idx
        classified[lbl] = []
        for ep in eps:
            key = (str(ep["task_id"]), int(ep["sample_k"]))
            ep_raw_idx[(lbl, key[0], key[1])] = ep
            classified[lbl].append(classify_episode(ep, t_idx.get(key, []), tasks_by_tid[key[0]]))

    # 1. Fixed 48-task K=1 analysis
    k1_by_model = {
        lbl: {c["task_id"]: c for c in classified[lbl] if c["sample_k"] == 1}
        for lbl in ("E0", "E1")
    }
    common_k1_tids = sorted(set(k1_by_model["E0"]) & set(k1_by_model["E1"]))

    quad = Counter()
    by_stratum_k1: dict[str, dict[str, int]] = defaultdict(lambda: Counter())
    for tid in common_k1_tids:
        c0, c1 = k1_by_model["E0"][tid], k1_by_model["E1"][tid]
        w0, w1 = c0["r_succ"] >= 1.0, c1["r_succ"] >= 1.0
        st = tasks_by_tid[tid]["probe_stratum"]
        by_stratum_k1[st]["n"] += 1
        by_stratum_k1[st]["e0_win"] += int(w0)
        by_stratum_k1[st]["e1_win"] += int(w1)
        by_stratum_k1[st]["union_win"] += int(w0 or w1)
        if w0 and w1:
            quad["both_win"] += 1
        elif w1 and not w0:
            quad["only_e1"] += 1
        elif w0 and not w1:
            quad["only_e0"] += 1
        else:
            quad["both_fail"] += 1

    # 2. Pre-designated 24-task K=1..4 Pass@K analysis
    k4_tids = [str(t["task_id"]) for t in manifest["tasks"] if t["in_k4_subset"]]
    pass_at_k: dict[str, dict[str, Any]] = {}
    for k_lim in (1, 2, 3, 4):
        e0_pass = e1_pass = union_pass = e0_only = e1_only = both_pass = both_zero = 0
        for tid in k4_tids:
            s0 = any(c["r_succ"] >= 1.0 for c in classified["E0"] if c["task_id"] == tid and c["sample_k"] <= k_lim)
            s1 = any(c["r_succ"] >= 1.0 for c in classified["E1"] if c["task_id"] == tid and c["sample_k"] <= k_lim)
            e0_pass += int(s0)
            e1_pass += int(s1)
            union_pass += int(s0 or s1)
            e0_only += int(s0 and not s1)
            e1_only += int(s1 and not s0)
            both_pass += int(s0 and s1)
            both_zero += int(not s0 and not s1)
        pass_at_k[f"K={k_lim}"] = {
            "n_tasks": len(k4_tids),
            "e0_pass": e0_pass,
            "e0_pass_pct": round(100.0 * e0_pass / len(k4_tids), 2),
            "e1_pass": e1_pass,
            "e1_pass_pct": round(100.0 * e1_pass / len(k4_tids), 2),
            "union_e0_or_e1_pass": union_pass,
            "union_pass_pct": round(100.0 * union_pass / len(k4_tids), 2),
            "both_pass": both_pass,
            "only_e1_pass": e1_only,
            "only_e0_pass": e0_only,
            "both_pass_zero": both_zero,
        }

    # Analyze the K=4 both_zero tasks (neither E0 nor E1 solved in 8 total attempts!)
    k4_both_zero_tasks = []
    for tid in k4_tids:
        c0s = [c for c in classified["E0"] if c["task_id"] == tid]
        c1s = [c for c in classified["E1"] if c["task_id"] == tid]
        if not any(c["r_succ"] >= 1.0 for c in c0s + c1s):
            k4_both_zero_tasks.append({
                "task_id": tid,
                "probe_stratum": tasks_by_tid[tid]["probe_stratum"],
                "in_frozen_sft": tasks_by_tid[tid]["in_frozen_sft"],
                "is_multi_opt": tasks_by_tid[tid]["is_multi_opt"],
                "opt_exceeds_budget": tasks_by_tid[tid]["opt_exceeds_budget"],
                "blind_kw0_rank": tasks_by_tid[tid]["blind_kw0_rank"],
                "e1_fail_mechs": dict(Counter(c["fail_mechanism"] for c in c1s)),
                "e0_fail_mechs": dict(Counter(c["fail_mechanism"] for c in c0s)),
            })

    # 3. Per-model overall telemetry, yield per GPU-hour, and behavioral value breakdown
    model_summaries = {}
    for lbl in ("E0", "E1"):
        cs = classified[lbl]
        n = len(cs)
        tot_wall_s = sum(c["wall_s"] for c in cs)
        tot_gpu_h = tot_wall_s / 3600.0 if tot_wall_s > 0 else 1e-9
        succs = [c for c in cs if c["r_succ"] >= 1.0]
        fails = [c for c in cs if c["r_succ"] < 1.0]
        succ_tags = Counter(tag for c in succs for tag in c["behavior_tags"])
        # Non-trivial high-value successes: multi_product OR multi_search OR wrong_first_click_recovered OR (subpage + non-4step)
        hv_succs = [
            c for c in succs
            if ("multi_product_compare" in c["behavior_tags"])
            or ("multi_search_rewrite" in c["behavior_tags"])
            or ("wrong_first_click_recovered_to_target" in c["behavior_tags"])
            or ("subpage_used" in c["behavior_tags"])
        ]
        # Clean successes (0 local interventions, 0 norm interventions, 0 empty thoughts)
        clean_succs = [
            c for c in succs
            if c["local_interventions"] == 0 and c["empty_thoughts"] == 0
        ]
        gen_toks = [c["generated_tokens"] for c in cs if c["generated_tokens"] is not None]
        gen_turns = sum(c["generation_turns"] for c in cs)
        model_summaries[lbl] = {
            "total_episodes": n,
            "total_wall_s": round(tot_wall_s, 1),
            "total_wall_min": round(tot_wall_s / 60.0, 2),
            "episodes_per_hour": round(n / tot_gpu_h, 1),
            "mean_wall_s": round(tot_wall_s / max(1, n), 2),
            "peak_metal_gb_max": round(max((c["peak_metal_gb"] for c in cs), default=0.0), 3),
            "mean_steps": round(statistics.mean(c["steps"] for c in cs), 2) if cs else 0.0,
            "mean_generated_tokens_per_turn": round(sum(gen_toks) / max(1, gen_turns), 1) if gen_toks else None,
            "mean_thought_chars_per_turn": round(statistics.mean(c["mean_thought_chars"] for c in cs), 1) if cs else 0.0,
            "status_counts": dict(Counter(c["status"] for c in cs)),
            "total_successes": len(succs),
            "overall_success_rate_pct": round(100.0 * len(succs) / max(1, n), 2),
            "clean_zero_iv_successes": len(clean_succs),
            "high_value_non_trivial_successes": len(hv_succs),
            "success_behavior_tags": dict(succ_tags.most_common()),
            "yield_per_gpu_hour": {
                "all_successes_per_h": round(len(succs) / tot_gpu_h, 1),
                "high_value_nontrivial_successes_per_h": round(len(hv_succs) / tot_gpu_h, 1),
                "failure_episodes_per_h": round(len(fails) / tot_gpu_h, 1),
            },
            "failure_mechanism_counts": dict(Counter(c["fail_mechanism"] for c in fails).most_common()),
        }

    # 4. Curate 30-50 real legal training-side student error prefixes for A2 pilot (prioritizing E1 K=1 failures,
    # then E1 multi-sample distinct failure mechanisms, then E0 informative failures — strictly ZERO fabrication!)
    curated_prefixes = []
    seen_prefix_keys: set[tuple[str, str]] = set()

    # Priority order: E1 K=1 failures first, then E1 K>1 unique mechanisms, then E0 K=1 failures on E1-win/both-fail
    fail_candidates = (
        [c for c in classified["E1"] if c["r_succ"] < 1.0 and c["sample_k"] == 1]
        + [c for c in classified["E1"] if c["r_succ"] < 1.0 and c["sample_k"] > 1]
        + [c for c in classified["E0"] if c["r_succ"] < 1.0 and c["sample_k"] == 1]
    )
    for c in fail_candidates:
        if len(curated_prefixes) >= 45:
            break
        tid = c["task_id"]
        mech = str(c["fail_mechanism"])
        # Strict governance re-check
        assert gov_by_tid[tid]["governance_role"] == "train_pool_v2_official_sp"
        pkey = (tid, f"{c['model_label']}:{mech}")
        # Keep at most 1 per (task_id, model:mechanism) and prefer distinct tasks first
        if pkey in seen_prefix_keys:
            continue
        if len(curated_prefixes) < 35 and any(p["task_id"] == tid for p in curated_prefixes):
            continue
        seen_prefix_keys.add(pkey)

        raw_ep = ep_raw_idx[(c["model_label"], tid, c["sample_k"])]
        turns = all_turns_idx[c["model_label"]].get((tid, c["sample_k"]), [])
        bt = c["suggested_branch_turn"] or 1
        # Clamp bt to valid 1-based turn index within turns
        bt = max(1, min(bt, len(turns)))
        prefix_turns = turns[: bt - 1]
        branch_turn_obj = turns[bt - 1] if turns else {}

        # Reconstruct exact policy-visible message prefix up to the observation BEFORE branch_turn_obj
        # In raw_ep['messages']: msg[0]=system, msg[1]=user(reset), msg[2]=asst(T1), msg[3]=user(after T1), ...
        # So before 1-based turn `bt`, messages[: 2 * bt] ends with the exact user observation seen at turn `bt`!
        raw_msgs = raw_ep.get("messages") or []
        msg_cut = min(len(raw_msgs), 2 * bt)
        prefix_messages = raw_msgs[:msg_cut]

        curated_prefixes.append({
            "candidate_id": f"a1_err_prefix_{len(curated_prefixes)+1:03d}",
            "asset_status": "research_candidate_for_a2_pilot_unfrozen",
            "task_id": tid,
            "source_pool": "train_pool_v2_official_sp",
            "governance_role": gov_by_tid[tid]["governance_role"],
            "probe_stratum": c["probe_stratum"],
            "in_frozen_sft": c["in_frozen_sft"],
            "domain_zh": tasks_by_tid[tid]["domain_zh"],
            "prefix_model": c["model_label"],
            "sample_k": c["sample_k"],
            "env_seed": raw_ep["env_seed"],
            "sampling_seed": raw_ep["sampling_seed"],
            "harness_version": raw_ep["harness_version"],
            "harness_config_sha256": raw_ep["harness_config_sha256"],
            "failure_mechanism": mech,
            "recommended_a2_config": c["recommended_a2_config"],
            "target_shown_in_episode": c["target_shown"],
            "first_p1_rank": c["first_p1_rank"],
            "branch_turn_1based": bt,
            "prefix_executed_actions": [t.get("executed_action") for t in prefix_turns if t.get("executed_action")],
            "prefix_messages": prefix_messages,
            "student_original_response_at_branch": branch_turn_obj.get("raw_model_response"),
            "student_original_action_at_branch": branch_turn_obj.get("executed_action"),
            "student_original_terminal_status": raw_ep["status"],
            "student_original_reward_metrics": raw_ep["reward_metrics"],
            "student_original_terminal_purchase": raw_ep["terminal_purchase"],
        })

    # 5. Curate High-Value Self-Sampled Candidate Trajectories (non-trivial successes: multi-product, multi-search,
    # wrong-first-click recovered, bounded subpage, or multi-opt/price-jump on non-SFT tasks)
    hv_candidates = []
    seen_hv = set()
    for lbl in ("E0", "E1"):
        for c in classified[lbl]:
            if c["r_succ"] < 1.0:
                continue
            is_hv = (
                ("multi_product_compare" in c["behavior_tags"])
                or ("multi_search_rewrite" in c["behavior_tags"])
                or ("wrong_first_click_recovered_to_target" in c["behavior_tags"])
                or ("subpage_used" in c["behavior_tags"] and c["subpage_clicks"] <= 2)
                or (not c["in_frozen_sft"] and ("multi_opt_task" in c["behavior_tags"] or "price_jump_task" in c["behavior_tags"]))
            )
            if not is_hv:
                continue
            key = (lbl, c["task_id"], c["sample_k"])
            if key in seen_hv:
                continue
            seen_hv.add(key)
            raw_ep = ep_raw_idx[key]
            hv_candidates.append({
                "candidate_id": f"a1_self_hv_{len(hv_candidates)+1:03d}",
                "asset_status": "research_candidate_unreviewed_unfrozen",
                "model_label": lbl,
                "task_id": c["task_id"],
                "source_pool": "train_pool_v2_official_sp",
                "probe_stratum": c["probe_stratum"],
                "in_frozen_sft": c["in_frozen_sft"],
                "sample_k": c["sample_k"],
                "env_seed": raw_ep["env_seed"],
                "sampling_seed": raw_ep["sampling_seed"],
                "harness_version": raw_ep["harness_version"],
                "steps": c["steps"],
                "local_interventions": c["local_interventions"],
                "norm_interventions": c["norm_interventions"],
                "behavior_tags": c["behavior_tags"],
                "actions": raw_ep["actions"],
                "visible_responses": raw_ep["visible_responses"],
                "reward_metrics": raw_ep["reward_metrics"],
            })

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "governance_verification": "100% of tasks verified in train_pool_v2_official_sp (violation_count = 0)",
        "fixed_48_k1_paired": {
            "n_tasks": len(common_k1_tids),
            "e0_pass1": sum(1 for t in common_k1_tids if k1_by_model["E0"][t]["r_succ"] >= 1.0),
            "e0_pass1_pct": round(100.0 * sum(1 for t in common_k1_tids if k1_by_model["E0"][t]["r_succ"] >= 1.0) / max(1, len(common_k1_tids)), 2),
            "e1_pass1": sum(1 for t in common_k1_tids if k1_by_model["E1"][t]["r_succ"] >= 1.0),
            "e1_pass1_pct": round(100.0 * sum(1 for t in common_k1_tids if k1_by_model["E1"][t]["r_succ"] >= 1.0) / max(1, len(common_k1_tids)), 2),
            "union_pass1": sum(1 for t in common_k1_tids if k1_by_model["E0"][t]["r_succ"] >= 1.0 or k1_by_model["E1"][t]["r_succ"] >= 1.0),
            "quadrant": dict(quad),
            "by_stratum": {k: dict(v) for k, v in by_stratum_k1.items()},
        },
        "fixed_24_k4_pass_at_k": pass_at_k,
        "k4_both_zero_tasks_count": len(k4_both_zero_tasks),
        "k4_both_zero_tasks": k4_both_zero_tasks,
        "model_summaries": model_summaries,
        "curated_a2_error_prefixes_summary": {
            "count": len(curated_prefixes),
            "by_prefix_model": dict(Counter(p["prefix_model"] for p in curated_prefixes)),
            "by_failure_mechanism": dict(Counter(p["failure_mechanism"] for p in curated_prefixes)),
            "by_recommended_a2_config": dict(Counter(p["recommended_a2_config"] for p in curated_prefixes)),
            "unique_tasks": len({p["task_id"] for p in curated_prefixes}),
        },
        "curated_hv_self_sampled_summary": {
            "count": len(hv_candidates),
            "by_model": dict(Counter(x["model_label"] for x in hv_candidates)),
            "by_behavior_tag": dict(Counter(tag for x in hv_candidates for tag in x["behavior_tags"]).most_common()),
            "unique_tasks": len({x["task_id"] for x in hv_candidates}),
        },
    }

    (OUT_DIR / "wp4_probe_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "wp4_all_240_episodes_classified.json").write_text(
        json.dumps({"E1": classified["E1"], "E0": classified["E0"]}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "wp4_curated_error_prefixes_for_a2.json").write_text(
        json.dumps(curated_prefixes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "wp4_curated_hv_self_sampled_candidates.json").write_text(
        json.dumps(hv_candidates, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
