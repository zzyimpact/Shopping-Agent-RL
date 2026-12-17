#!/usr/bin/env python3
"""Stage A1 WP-A1-2: Historical Teacher Data V2.2 Migration & Compatibility Study.

Replays historical Teacher trajectories through the exact frozen V2 ShopSimulator
(protocol v2, train_seed=1) + ShopHarnessV2 (v2.2-v2_default, M5 off), separating:
  1. Action execution compatibility (M1/M4 interventions, execution validity)
  2. State & outcome compatibility (historical reward vs V2.2 train_seed=1 reward, price drift)
  3. Semantic compatibility (mechanical Thought-vs-Observation conflict signals + stratified sample export)

Strictly enforces phase2-task-governance-v2.1 (excludes Hard-Slice-100 + sibling, Dev, Pilot, Holdout, TEST).
Supports --mode pilot (representative small batch to validate method & timing) and --mode full.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
sys.path.insert(0, str(REPO_ROOT / "src"))

from env.teacher_env_client import TeacherEnvClient, TeacherEnvError
from harness import HarnessV2Config, make_harness_factory
from rewards.shopsim_reward import metrics_from_environment
from rollout.protocol import trace_visible_action

GOV_CSV = REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz"
FROZEN_SEL = REPO_ROOT / "data/sft_frozen/single_persona_budgeted_v1/selection_manifest.json"
SP_RAW_ROOT = REPO_ROOT / "data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151"
SINGLE_RAW_RUNS = [
    REPO_ROOT / "data/teacher_raw/single/formal-20260908T105001Z-61ae9b53",
    REPO_ROOT / "data/teacher_raw/single/formal-20260908T105913Z-4eec9efd",
]
OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a1/wp2_historical_migration"

INFRA_STATUSES = {
    "infrastructure_interrupted",
    "provider_config_error",
    "environment_fatal_error",
}

PRICE_MENTION_RE = re.compile(
    r"(?:价格|标价|售价|单价|现价|为|是|约|仅|¥|￥)\s*(\d+(?:\.\d+)?)\s*(?:元|块)?"
)
OBS_PRICE_RE = re.compile(r"价格:\s*(\d+(?:\.\d+)?)")
OBS_STATE_PRICE_RE = re.compile(r"当前显示单项标价为\s*(\d+(?:\.\d+)?)")
UNSELECTED_CLAIM_RE = re.compile(r"(?:自动选中|默认选中|无需选择|已自动选|不需要选|只有一个选项.*不(?:需要|用)选)")


def load_governance() -> dict[str, dict[str, str]]:
    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        return {r["task_id"]: r for r in csv.DictReader(f)}


def extract_thought(resp: str) -> str:
    idx = resp.find("Action:")
    th = resp[:idx] if idx != -1 else resp
    return re.sub(r"^Thought:\s*", "", th.strip()).strip()


def extract_obs_price(obs: str) -> float | None:
    m = OBS_PRICE_RE.search(obs)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def extract_thought_prices(thought: str) -> list[float]:
    vals = []
    for m in PRICE_MENTION_RE.finditer(thought):
        try:
            v = float(m.group(1))
            if v > 0:
                vals.append(v)
        except ValueError:
            pass
    return vals


def analyze_trajectory_behavior(actions: list[str]) -> dict[str, Any]:
    searches = [a for a in actions if a.startswith("search[")]
    unique_searches = set(searches)
    clicked_asins = []
    subpage_clicks = 0
    backtracks = 0
    opt_clicks = 0
    for a in actions:
        a = a.strip()
        if a.startswith("click[") and a.endswith("]"):
            tgt = a[6:-1].strip()
            if tgt.isdigit() and len(tgt) >= 10:
                clicked_asins.append(tgt)
            elif tgt in ("features", "description", "reviews"):
                subpage_clicks += 1
            elif tgt in ("< prev", "back to search"):
                backtracks += 1
            elif tgt not in ("buy now", "next >"):
                opt_clicks += 1
    unique_asins = set(clicked_asins)
    return {
        "n_steps": len(actions),
        "n_searches": len(searches),
        "n_unique_searches": len(unique_searches),
        "n_clicked_products": len(clicked_asins),
        "n_unique_products": len(unique_asins),
        "n_subpage_clicks": subpage_clicks,
        "n_backtracks": backtracks,
        "n_opt_clicks": opt_clicks,
        "is_4step_straight": (len(actions) == 4 and len(unique_asins) == 1 and len(searches) == 1 and subpage_clicks == 0),
        "is_multi_product": len(unique_asins) >= 2,
        "is_multi_search": len(unique_searches) >= 2,
        "has_subpage": subpage_clicks >= 1,
    }


def replay_record_v22(
    client: TeacherEnvClient,
    harness_factory: Any,
    record: dict[str, Any],
    scenario: str,
    *,
    capture_turns: bool = False,
) -> dict[str, Any]:
    task_id = str(record["task_id"])
    visible_responses = list(record.get("visible_responses") or [])
    if not visible_responses:
        # Fallback to assistant messages
        visible_responses = [
            m["content"] for m in (record.get("messages") or []) if m.get("role") == "assistant"
        ]
    hist_actions = list(record.get("actions") or [])
    hist_metrics = record.get("reward_metrics") or {}
    hist_r_succ = float(hist_metrics.get("r_succ", 0.0)) if hist_metrics else None
    hist_r_price = float(hist_metrics.get("r_price", 0.0)) if hist_metrics else None
    hist_r_option = float(hist_metrics.get("r_option", 0.0)) if hist_metrics else None
    hist_term = record.get("terminal_purchase") or {}
    hist_purch_price = hist_term.get("price")
    hist_purch_asin = str(hist_term.get("asin") or "") or None
    hist_policy_obs = list(record.get("policy_observations") or [])

    behavior = analyze_trajectory_behavior(hist_actions)

    harness = harness_factory()
    session_id = None
    m1_count = 0
    m4_count = 0
    m1_reasons: list[str] = []
    m4_reasons: list[str] = []
    m3_echo_turns = 0
    m3_price_ref_turns = 0
    m3_single_val_note_turns = 0
    env_error_step = None
    env_error_msg = None
    early_done_step = None
    price_drift_turns = 0
    thought_price_contradiction_turns = 0
    thought_unselected_tension_turns = 0
    v22_obs_prices: list[float] = []
    hist_obs_prices: list[float] = []
    captured_turns: list[dict[str, Any]] = []

    final_metrics: dict[str, Any] = {}
    final_done = False
    v22_purch_price = None
    v22_purch_asin = None
    v22_executed_actions: list[str] = []

    try:
        reset_payload = client.reset(scenario, task_id).payload
        session_id = reset_payload["session_id"]
        avail = reset_payload.get("available_actions")
        obs_sent = harness.on_reset(
            task_id=task_id,
            scenario=scenario,
            raw_observation=reset_payload["policy_observation"],
            available_actions=avail,
        )

        for step_idx, raw_resp in enumerate(visible_responses):
            hist_obs = hist_policy_obs[step_idx] if step_idx < len(hist_policy_obs) else ""
            hist_p = extract_obs_price(hist_obs)
            v22_p = extract_obs_price(obs_sent)
            if hist_p is not None:
                hist_obs_prices.append(hist_p)
            if v22_p is not None:
                v22_obs_prices.append(v22_p)
            if hist_p is not None and v22_p is not None and abs(hist_p - v22_p) > 1e-6:
                price_drift_turns += 1

            # Check M3 tags on obs_sent
            has_m3_state = "[商品状态]" in obs_sent
            has_m3_price_ref = "[价格参考]" in obs_sent
            has_m3_single_val = "仅1个可选项" in obs_sent
            if has_m3_state:
                m3_echo_turns += 1
            if has_m3_price_ref:
                m3_price_ref_turns += 1
            if has_m3_single_val:
                m3_single_val_note_turns += 1

            # Mechanical semantic checks: Thought vs V2.2 obs_sent
            thought = extract_thought(raw_resp)
            if hist_p is not None and v22_p is not None and abs(hist_p - v22_p) > 1e-6:
                th_prices = extract_thought_prices(thought)
                # Thought mentions old hist_p and does NOT mention new v22_p
                if any(abs(tp - hist_p) < 0.01 for tp in th_prices) and not any(abs(tp - v22_p) < 0.01 for tp in th_prices):
                    thought_price_contradiction_turns += 1
            if has_m3_single_val and UNSELECTED_CLAIM_RE.search(thought):
                thought_unselected_tension_turns += 1

            tr = trace_visible_action(raw_resp)
            decision = harness.before_step(
                raw_response=raw_resp,
                raw_extracted_action=tr["extracted_action"] or None,
                canonical=bool(tr["canonical"]),
                available_actions=avail,
                turn_index=step_idx + 1,
                max_turns=30,
            )
            m1_norm = (decision.intervention_category == "m1_normalization") or (
                decision.harness_intervention not in ("none", None) and decision.send_to_env
            )
            if m1_norm:
                m1_count += 1
                m1_reasons.append(str(decision.intervention_reason or decision.harness_intervention))
            if not decision.send_to_env:
                m4_count += 1
                m4_reasons.append(str(decision.intervention_reason or decision.harness_intervention))
                if capture_turns:
                    captured_turns.append({
                        "turn": step_idx,
                        "obs_sent": obs_sent,
                        "hist_obs": hist_obs,
                        "raw_resp": raw_resp,
                        "handled_locally": True,
                        "m4_reason": decision.intervention_reason or decision.harness_intervention,
                        "local_feedback": decision.local_feedback_observation,
                    })
                obs_sent = decision.local_feedback_observation or obs_sent
                if decision.terminate_status:
                    env_error_step = step_idx
                    env_error_msg = f"harness_terminated:{decision.terminate_status}"
                    break
                continue

            action_to_send = decision.executed_action
            if not action_to_send:
                env_error_step = step_idx
                env_error_msg = f"empty_executed_action ({decision.intervention_reason})"
                break

            step_payload = client.step(
                session_id,
                decision.env_response_payload or f"\nAction: {action_to_send}",
                expected_task_id=task_id,
                expected_scenario=scenario,
            ).payload
            v22_executed_actions.append(action_to_send)
            next_obs_raw = step_payload["policy_observation"]
            next_avail = step_payload.get("available_actions")
            action_valid = bool(step_payload.get("action_valid", True))
            done = bool(step_payload.get("done", False))

            if not action_valid:
                env_error_step = step_idx
                env_error_msg = f"invalid_action_in_v22: {action_to_send}"

            next_obs_sent = harness.after_step(
                executed_action=action_to_send,
                raw_observation=next_obs_raw,
                available_actions=next_avail,
                action_valid=action_valid,
            )
            avail = next_avail

            if capture_turns:
                captured_turns.append({
                    "turn": step_idx,
                    "obs_sent": obs_sent,
                    "hist_obs": hist_obs,
                    "raw_resp": raw_resp,
                    "executed_action": action_to_send,
                    "action_valid": action_valid,
                    "m1_normalized": m1_norm,
                    "hist_price": hist_p,
                    "v22_price": v22_p,
                })

            obs_sent = next_obs_sent
            if done:
                final_done = True
                final_metrics = metrics_from_environment(step_payload)
                term = step_payload.get("purchase") or step_payload.get("terminal_purchase") or {}
                v22_purch_price = term.get("price")
                v22_purch_asin = str(term.get("asin") or "") or None
                v22_goal = step_payload.get("goal") or {}
                v22_price_upper = v22_goal.get("price_upper")
                if step_idx < len(visible_responses) - 1:
                    early_done_step = step_idx
                break

    except TeacherEnvError as exc:
        env_error_step = len(v22_executed_actions)
        env_error_msg = f"TeacherEnvError: {exc}"
    except Exception as exc:
        env_error_step = len(v22_executed_actions)
        env_error_msg = f"{type(exc).__name__}: {exc}"
    finally:
        if session_id:
            try:
                client.release(session_id)
            except Exception:
                pass

    v22_r_succ = float(final_metrics.get("r_succ", 0.0)) if final_metrics else 0.0
    v22_r_price = float(final_metrics.get("r_price", 0.0)) if final_metrics else 0.0
    v22_r_option = float(final_metrics.get("r_option", 0.0)) if final_metrics else 0.0
    v22_r_att = float(final_metrics.get("r_attribute", 0.0)) if final_metrics else 0.0
    v22_r_cat = float(final_metrics.get("r_category", 0.0)) if final_metrics else 0.0
    v22_r_finish = float(final_metrics.get("r_finish", 0.0)) if final_metrics else 0.0

    purch_price_drifted = (
        hist_purch_price is not None
        and v22_purch_price is not None
        and abs(float(hist_purch_price) - float(v22_purch_price)) > 1e-6
    )

    # Mechanical preliminary tier assignment (explicitly noted as mechanical pre-classification
    # prior to stratified semantic inspection!)
    if env_error_msg is not None or not final_done:
        mech_tier = "Tier4_exec_or_incomplete"
    elif v22_r_succ < 1.0:
        if hist_r_succ == 1.0 and v22_r_option >= 1.0 and v22_r_att >= 1.0 and v22_r_cat >= 1.0 and v22_r_price == 0.0:
            mech_tier = "Tier3_v22_price_seed_flip_only"
        elif v22_purch_asin == task_id and v22_r_option > 0.0 and v22_r_att >= 1.0 and v22_r_price >= 1.0:
            mech_tier = "Tier3_partial_option_miss_prefix"
        else:
            mech_tier = "Tier4_v22_failed_outcome"
    else:
        # v22_r_succ == 1.0 and completed
        if m4_count > 0 or thought_price_contradiction_turns > 0 or thought_unselected_tension_turns > 0:
            mech_tier = "Tier2_needs_thought_review_or_refresh"
        elif m1_count > 0:
            mech_tier = "Tier2_m1_normalized_action_needs_check"
        else:
            mech_tier = "Tier1_direct_reproject_candidate"

    out = {
        "task_id": task_id,
        "accepted_id": record.get("accepted_id"),
        "attempt_id": record.get("attempt_id"),
        "scenario": scenario,
        "teacher_model": (record.get("teacher_config") or {}).get("model"),
        "behavior": behavior,
        "layer1_execution": {
            "n_hist_turns": len(visible_responses),
            "n_v22_executed": len(v22_executed_actions),
            "completed_done": final_done,
            "early_done_step": early_done_step,
            "env_error_step": env_error_step,
            "env_error_msg": env_error_msg,
            "m1_count": m1_count,
            "m1_reasons": m1_reasons,
            "m4_count": m4_count,
            "m4_reasons": m4_reasons,
        },
        "layer2_state_outcome": {
            "hist_r_succ": hist_r_succ,
            "hist_r_price": hist_r_price,
            "hist_r_option": hist_r_option,
            "hist_purch_price": hist_purch_price,
            "hist_purch_asin": hist_purch_asin,
            "v22_r_succ": v22_r_succ,
            "v22_r_price": v22_r_price,
            "v22_r_option": v22_r_option,
            "v22_r_att": v22_r_att,
            "v22_r_cat": v22_r_cat,
            "v22_r_finish": v22_r_finish,
            "v22_purch_price": v22_purch_price,
            "v22_purch_asin": v22_purch_asin,
            "purch_price_drifted": purch_price_drifted,
            "price_drift_turns": price_drift_turns,
            "m3_echo_turns": m3_echo_turns,
            "m3_price_ref_turns": m3_price_ref_turns,
            "m3_single_val_note_turns": m3_single_val_note_turns,
        },
        "layer3_semantic_mechanical": {
            "thought_price_contradiction_turns": thought_price_contradiction_turns,
            "thought_unselected_tension_turns": thought_unselected_tension_turns,
        },
        "mechanical_tier": mech_tier,
    }
    if capture_turns:
        out["captured_turns"] = captured_turns
    return out


def summarize_replay_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"n": 0}
    exec_ok = sum(1 for r in results if r["layer1_execution"]["env_error_msg"] is None and r["layer1_execution"]["completed_done"])
    m1_eps = sum(1 for r in results if r["layer1_execution"]["m1_count"] > 0)
    m4_eps = sum(1 for r in results if r["layer1_execution"]["m4_count"] > 0)
    v22_succ = sum(1 for r in results if r["layer2_state_outcome"]["v22_r_succ"] >= 1.0)
    hist_succ = sum(1 for r in results if (r["layer2_state_outcome"]["hist_r_succ"] or 0.0) >= 1.0)
    price_drifted = sum(1 for r in results if r["layer2_state_outcome"]["purch_price_drifted"])
    price_turn_drift = sum(1 for r in results if r["layer2_state_outcome"]["price_drift_turns"] > 0)
    th_price_contra = sum(1 for r in results if r["layer3_semantic_mechanical"]["thought_price_contradiction_turns"] > 0)
    th_unsel_tension = sum(1 for r in results if r["layer3_semantic_mechanical"]["thought_unselected_tension_turns"] > 0)
    m3_price_ref = sum(1 for r in results if r["layer2_state_outcome"]["m3_price_ref_turns"] > 0)
    m3_single_val = sum(1 for r in results if r["layer2_state_outcome"]["m3_single_val_note_turns"] > 0)

    # Outcome flip breakdown
    flips = Counter()
    for r in results:
        l2 = r["layer2_state_outcome"]
        hs = int((l2["hist_r_succ"] or 0.0) >= 1.0)
        vs = int(l2["v22_r_succ"] >= 1.0)
        if hs == 1 and vs == 0:
            if r["layer1_execution"]["env_error_msg"]:
                flips["1->0_exec_error"] += 1
            elif not r["layer1_execution"]["completed_done"]:
                flips["1->0_incomplete"] += 1
            elif l2["v22_r_price"] == 0.0 and l2["v22_r_option"] >= 1.0 and l2["v22_r_att"] >= 1.0:
                flips["1->0_price_seed_drift_only"] += 1
            elif l2["v22_r_option"] < 1.0:
                flips["1->0_option_mismatch"] += 1
            else:
                flips["1->0_other"] += 1
        else:
            flips[f"{hs}->{vs}"] += 1

    tiers = Counter(r["mechanical_tier"] for r in results)
    beh = {
        "4step_straight": sum(1 for r in results if r["behavior"]["is_4step_straight"]),
        "multi_product": sum(1 for r in results if r["behavior"]["is_multi_product"]),
        "multi_search": sum(1 for r in results if r["behavior"]["is_multi_search"]),
        "has_subpage": sum(1 for r in results if r["behavior"]["has_subpage"]),
        "has_backtrack": sum(1 for r in results if r["behavior"]["n_backtracks"] > 0),
    }
    m1_reasons = Counter()
    m4_reasons = Counter()
    err_msgs = Counter()
    for r in results:
        for m in r["layer1_execution"]["m1_reasons"]:
            m1_reasons[m] += 1
        for m in r["layer1_execution"]["m4_reasons"]:
            m4_reasons[m] += 1
        if r["layer1_execution"]["env_error_msg"]:
            err_msgs[r["layer1_execution"]["env_error_msg"][:60]] += 1

    return {
        "n": n,
        "hist_r_succ_count": hist_succ,
        "hist_r_succ_pct": round(100.0 * hist_succ / n, 2),
        "v22_exec_completed_no_error": exec_ok,
        "v22_exec_completed_pct": round(100.0 * exec_ok / n, 2),
        "v22_r_succ_count": v22_succ,
        "v22_r_succ_pct": round(100.0 * v22_succ / n, 2),
        "m1_intervened_episodes": m1_eps,
        "m4_intervened_episodes": m4_eps,
        "m1_reason_counts": dict(m1_reasons.most_common(10)),
        "m4_reason_counts": dict(m4_reasons.most_common(10)),
        "m3_price_ref_episodes": m3_price_ref,
        "m3_single_val_note_episodes": m3_single_val,
        "purch_price_drifted_episodes": price_drifted,
        "obs_price_drift_episodes": price_turn_drift,
        "thought_price_contradiction_episodes": th_price_contra,
        "thought_unselected_tension_episodes": th_unsel_tension,
        "outcome_flips": dict(flips.most_common()),
        "mechanical_tiers": dict(tiers.most_common()),
        "behavior_counts": beh,
        "top_env_errors": dict(err_msgs.most_common(10)),
    }


def load_frozen_sft_records(gov: dict[str, dict[str, str]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    sel = json.loads(FROZEN_SEL.read_text(encoding="utf-8"))
    entries = sel.get("artifacts") or []
    acc_dir = SP_RAW_ROOT / "accepted"
    records = []
    gov_counts = Counter()
    for e in entries:
        p = acc_dir / e["path"]
        rec = json.loads(p.read_text(encoding="utf-8"))
        tid = str(rec["task_id"])
        role = gov.get(tid, {}).get("governance_role", "UNKNOWN")
        gov_counts[role] += 1
        if role == "train_pool_v2_official_sp":
            records.append(rec)
    return records, dict(gov_counts)


def audit_sp_failed_attempts_and_pairs(gov: dict[str, dict[str, str]]) -> dict[str, Any]:
    con = sqlite3.connect(SP_RAW_ROOT / "state.sqlite")
    rows = con.execute(
        "SELECT attempt_id, task_id, status, artifact_path, teacher_attempt FROM attempts"
    ).fetchall()
    acc_tids = {str(r[0]) for r in con.execute("SELECT task_id FROM accepted").fetchall()}
    con.close()

    by_role = Counter()
    legal_attempts_by_status = Counter()
    legal_beh_fail_records: list[dict[str, Any]] = []
    legal_beh_fail_tids: set[str] = set()
    legal_infra_fail_tids: set[str] = set()
    legal_all_fail_only_tids: set[str] = set()
    legal_paired_beh_fail_success_tids: set[str] = set()
    legal_paired_any_fail_success_tids: set[str] = set()
    hard_slice_excluded_attempts = 0
    hard_slice_excluded_tids: set[str] = set()

    # Track per-task failure kinds
    task_fail_statuses: dict[str, list[str]] = defaultdict(list)

    for aid, tid, status, apath, t_att in rows:
        tid = str(tid)
        role = gov.get(tid, {}).get("governance_role", "UNKNOWN")
        by_role[role] += 1
        if role != "train_pool_v2_official_sp":
            if role == "hard_slice_candidate":
                hard_slice_excluded_attempts += 1
                hard_slice_excluded_tids.add(tid)
            continue
        legal_attempts_by_status[status] += 1
        if status == "accepted":
            continue
        task_fail_statuses[tid].append(status)
        if status in INFRA_STATUSES:
            legal_infra_fail_tids.add(tid)
        else:
            legal_beh_fail_tids.add(tid)
            fp = SP_RAW_ROOT / apath if not Path(apath).is_absolute() else Path(apath)
            if not fp.exists():
                fp = SP_RAW_ROOT / "attempts" / Path(apath).name
            if fp.exists():
                rec = json.loads(fp.read_text(encoding="utf-8"))
                legal_beh_fail_records.append(rec)

    for tid, sts in task_fail_statuses.items():
        if tid in acc_tids:
            legal_paired_any_fail_success_tids.add(tid)
            if any(s not in INFRA_STATUSES for s in sts):
                legal_paired_beh_fail_success_tids.add(tid)
        else:
            legal_all_fail_only_tids.add(tid)

    # Breakdown of legal behavioral failures by historical reward detail
    beh_fail_buckets = Counter()
    rescueable_single_opt_miss = []
    for rec in legal_beh_fail_records:
        tid = str(rec["task_id"])
        st = rec.get("status")
        rm = rec.get("reward_metrics") or {}
        tp = rec.get("terminal_purchase") or {}
        purch_asin = str(tp.get("asin") or "")
        if st != "terminal_unsuccessful":
            beh_fail_buckets[f"non_terminal:{st}"] += 1
        elif purch_asin == tid:
            r_opt = float(rm.get("r_option", 0.0))
            r_price = float(rm.get("r_price", 0.0))
            if r_price >= 1.0 and r_opt < 1.0:
                beh_fail_buckets["terminal:target_asin_option_miss"] += 1
                rescueable_single_opt_miss.append(rec)
            elif r_price == 0.0 and r_opt >= 1.0:
                beh_fail_buckets["terminal:target_asin_price_exceeded"] += 1
            else:
                beh_fail_buckets["terminal:target_asin_opt_and_price"] += 1
        else:
            beh_fail_buckets["terminal:wrong_product_purchase"] += 1

    return {
        "total_sp_attempts_in_sqlite": len(rows),
        "attempts_by_governance_role": dict(by_role),
        "hard_slice_excluded": {
            "attempts": hard_slice_excluded_attempts,
            "unique_tasks": len(hard_slice_excluded_tids),
        },
        "legal_sp_attempts_by_status": dict(legal_attempts_by_status),
        "legal_sp_unique_tasks": {
            "with_behavioral_failure_attempt": len(legal_beh_fail_tids),
            "with_infra_failure_attempt": len(legal_infra_fail_tids),
            "all_failed_never_accepted": len(legal_all_fail_only_tids),
            "paired_any_fail_to_success": len(legal_paired_any_fail_success_tids),
            "paired_behavioral_fail_to_success": len(legal_paired_beh_fail_success_tids),
        },
        "legal_behavioral_failure_attempts_total": len(legal_beh_fail_records),
        "legal_behavioral_failure_breakdown": dict(beh_fail_buckets.most_common()),
        "legal_beh_fail_records": legal_beh_fail_records,
        "rescueable_target_opt_miss_count": len(rescueable_single_opt_miss),
    }


def load_legal_single_accepted(gov: dict[str, dict[str, str]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = []
    role_counts = Counter()
    seen_tids = set()
    for run_dir in SINGLE_RAW_RUNS:
        acc_dir = run_dir / "accepted"
        if not acc_dir.is_dir():
            continue
        for p in sorted(acc_dir.glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            tid = str(rec["task_id"])
            role = gov.get(tid, {}).get("governance_role", "UNKNOWN")
            role_counts[role] += 1
            if role == "train_pool_v2_single_unallocated" and tid not in seen_tids:
                seen_tids.add(tid)
                records.append(rec)
    return records, {
        "total_raw_single_accepted_files": sum(role_counts.values()),
        "by_governance_role": dict(role_counts),
        "legal_unique_single_unallocated": len(records),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:56103")
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--single-sample", type=int, default=200)
    args = parser.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gov = load_governance()
    client = TeacherEnvClient(args.endpoint, timeout=30.0)
    harness_factory = make_harness_factory("v2_default")

    print("Loading historical SP frozen, SP failed attempts, and legal single accepted...", flush=True)
    frozen_records, frozen_gov = load_frozen_sft_records(gov)
    sp_fail_audit = audit_sp_failed_attempts_and_pairs(gov)
    single_records, single_gov = load_legal_single_accepted(gov)

    print(f"Loaded: frozen_sp={len(frozen_records)}, legal_sp_beh_fail_attempts={len(sp_fail_audit['legal_beh_fail_records'])}, legal_single_acc={len(single_records)}", flush=True)

    rng = random.Random(20261217)

    if args.mode == "pilot":
        # Representative pilot batch: 40 frozen SP (10 straight, 10 multi-product, 10 multi-opt, 10 subpage/multi-search)
        # + 15 legal SP behavioral failed attempts + 15 legal single accepted
        by_stratum = defaultdict(list)
        for rec in frozen_records:
            b = analyze_trajectory_behavior(list(rec.get("actions") or []))
            tid = str(rec["task_id"])
            g = gov.get(tid, {})
            if b["is_multi_product"]:
                by_stratum["multi_product"].append(rec)
            elif b["has_subpage"] or b["is_multi_search"]:
                by_stratum["subpage_or_multisearch"].append(rec)
            elif g.get("is_multi_opt") == "True":
                by_stratum["multi_opt"].append(rec)
            else:
                by_stratum["straight"].append(rec)

        pilot_frozen = []
        for k in ("straight", "multi_product", "multi_opt", "subpage_or_multisearch"):
            pool = by_stratum[k]
            pilot_frozen.extend(rng.sample(pool, min(10, len(pool))))

        pilot_fails = rng.sample(sp_fail_audit["legal_beh_fail_records"], min(15, len(sp_fail_audit["legal_beh_fail_records"])))
        pilot_single = rng.sample(single_records, min(15, len(single_records)))

        t_r0 = time.monotonic()
        res_frozen = [replay_record_v22(client, harness_factory, r, "single_persona") for r in pilot_frozen]
        t_r1 = time.monotonic()
        res_fails = [replay_record_v22(client, harness_factory, r, "single_persona") for r in pilot_fails]
        t_r2 = time.monotonic()
        res_single = [replay_record_v22(client, harness_factory, r, "single") for r in pilot_single]
        t_r3 = time.monotonic()

        pilot_out = {
            "mode": "pilot",
            "timing_s": {
                "frozen_40": round(t_r1 - t_r0, 2),
                "per_traj_frozen_ms": round(1000.0 * (t_r1 - t_r0) / max(1, len(res_frozen)), 1),
                "fails_15": round(t_r2 - t_r1, 2),
                "single_15": round(t_r3 - t_r2, 2),
                "estimated_full_2659_s": round((t_r1 - t_r0) / max(1, len(res_frozen)) * len(frozen_records), 1),
            },
            "frozen_gov_check": frozen_gov,
            "frozen_pilot_summary": summarize_replay_results(res_frozen),
            "sp_fail_pilot_summary": summarize_replay_results(res_fails),
            "single_pilot_summary": summarize_replay_results(res_single),
            "sp_fail_inventory": {k: v for k, v in sp_fail_audit.items() if k != "legal_beh_fail_records"},
            "single_inventory": single_gov,
        }
        (OUT_DIR / "wp2_pilot_summary.json").write_text(json.dumps(pilot_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(pilot_out, ensure_ascii=False, indent=2))
        return

    # FULL MODE
    print(f"Running FULL deterministic V2.2 replay on all {len(frozen_records)} frozen SP trajectories...", flush=True)
    t_f0 = time.monotonic()
    res_frozen_all = []
    for i, rec in enumerate(frozen_records):
        res_frozen_all.append(replay_record_v22(client, harness_factory, rec, "single_persona"))
        if (i + 1) % 500 == 0 or (i + 1) == len(frozen_records):
            print(f"  frozen_sp: {i+1}/{len(frozen_records)} ({time.monotonic()-t_f0:.1f}s)", flush=True)

    # Also replay ALL legal SP behavioral failure attempts
    beh_fails = sp_fail_audit["legal_beh_fail_records"]
    print(f"Running FULL deterministic V2.2 replay on all {len(beh_fails)} legal SP behavioral failure attempts...", flush=True)
    t_b0 = time.monotonic()
    res_beh_fails = []
    for i, rec in enumerate(beh_fails):
        res_beh_fails.append(replay_record_v22(client, harness_factory, rec, "single_persona"))
        if (i + 1) % 300 == 0 or (i + 1) == len(beh_fails):
            print(f"  sp_beh_fails: {i+1}/{len(beh_fails)} ({time.monotonic()-t_b0:.1f}s)", flush=True)

    # Stratified sample (or full if fast) of legal single accepted trajectories
    n_single_run = min(args.single_sample, len(single_records)) if args.single_sample > 0 else len(single_records)
    single_subset = single_records if n_single_run == len(single_records) else rng.sample(single_records, n_single_run)
    print(f"Running deterministic V2.2 replay on {len(single_subset)}/{len(single_records)} legal single accepted trajectories...", flush=True)
    t_s0 = time.monotonic()
    res_single = []
    for i, rec in enumerate(single_subset):
        res_single.append(replay_record_v22(client, harness_factory, rec, "single"))
        if (i + 1) % 500 == 0 or (i + 1) == len(single_subset):
            print(f"  single_acc: {i+1}/{len(single_subset)} ({time.monotonic()-t_s0:.1f}s)", flush=True)

    # Breakdown of frozen_sp by teacher model & behavior slice
    by_teacher: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_beh_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in res_frozen_all:
        by_teacher[str(r["teacher_model"])].append(r)
        tid = r["task_id"]
        g = gov.get(tid, {})
        if r["behavior"]["is_4step_straight"]:
            by_beh_slice["4step_straight"].append(r)
        if r["behavior"]["is_multi_product"]:
            by_beh_slice["multi_product"].append(r)
        if r["behavior"]["is_multi_search"]:
            by_beh_slice["multi_search"].append(r)
        if r["behavior"]["has_subpage"]:
            by_beh_slice["has_subpage"].append(r)
        if g.get("is_multi_opt") == "True":
            by_beh_slice["multi_opt_task"].append(r)
        if g.get("has_single_val_group") == "True":
            by_beh_slice["single_val_task"].append(r)
        if g.get("opt_exceeds_budget") == "True":
            by_beh_slice["price_jump_task"].append(r)

    # Export a 45-trajectory stratified Semantic Audit Pack with full captured turns!
    rec_by_acc = {str(r.get("accepted_id")): r for r in frozen_records}
    audit_strata: dict[str, list[dict[str, Any]]] = {
        "tier1_clean_straight": [],
        "tier1_price_drifted_no_contra": [],
        "tier1_multi_product_backtrack": [],
        "tier1_multi_opt": [],
        "tier1_subpage": [],
        "tier1_single_val_note": [],
        "tier1_other_multi_search_single_product": [],
        "tier1_other_pagination_or_option_switch_or_misc": [],
        "tier2_thought_price_contra": [],
        "tier2_m1_or_m4_intervened": [],
        "tier3_price_seed_flip": [],
    }
    for r in res_frozen_all:
        mt = r["mechanical_tier"]
        l2 = r["layer2_state_outcome"]
        l1 = r["layer1_execution"]
        l3 = r["layer3_semantic_mechanical"]
        if mt == "Tier2_needs_thought_review_or_refresh" and l3["thought_price_contradiction_turns"] > 0:
            audit_strata["tier2_thought_price_contra"].append(r)
        elif mt in ("Tier2_needs_thought_review_or_refresh", "Tier2_m1_normalized_action_needs_check") and (l1["m1_count"] > 0 or l1["m4_count"] > 0):
            audit_strata["tier2_m1_or_m4_intervened"].append(r)
        elif mt == "Tier3_v22_price_seed_flip_only":
            audit_strata["tier3_price_seed_flip"].append(r)
        elif mt == "Tier1_direct_reproject_candidate":
            if r["behavior"]["is_multi_product"]:
                audit_strata["tier1_multi_product_backtrack"].append(r)
            elif r["behavior"]["has_subpage"]:
                audit_strata["tier1_subpage"].append(r)
            elif gov.get(r["task_id"], {}).get("is_multi_opt") == "True":
                audit_strata["tier1_multi_opt"].append(r)
            elif l2["m3_single_val_note_turns"] > 0:
                audit_strata["tier1_single_val_note"].append(r)
            elif l2["price_drift_turns"] > 0:
                audit_strata["tier1_price_drifted_no_contra"].append(r)
            elif r["behavior"]["is_4step_straight"]:
                audit_strata["tier1_clean_straight"].append(r)
            elif r["behavior"]["is_multi_search"]:
                audit_strata["tier1_other_multi_search_single_product"].append(r)
            else:
                audit_strata["tier1_other_pagination_or_option_switch_or_misc"].append(r)

    semantic_audit_samples = []
    for stratum, pool in audit_strata.items():
        chosen = rng.sample(pool, min(5, len(pool)))
        for item in chosen:
            raw_rec = rec_by_acc[str(item["accepted_id"])]
            detailed = replay_record_v22(client, harness_factory, raw_rec, "single_persona", capture_turns=True)
            detailed["audit_stratum"] = stratum
            detailed["stratum_population_n"] = len(pool)
            semantic_audit_samples.append(detailed)

    full_summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "mode": "full",
        "runtime_s": round(time.monotonic() - t0, 2),
        "replay_env_contract": {
            "protocol_version": "v2",
            "train_seed": 1,
            "harness_preset": "v2_default (v2.2, M5 off)",
            "note": "Historical V1 collection had no fixed train_seed; V2.2 train_seed=1 replay checks current-environment compatibility, not exact reproduction of unseeded historical RNG.",
        },
        "frozen_sft_2659": {
            "governance_check": frozen_gov,
            "overall": summarize_replay_results(res_frozen_all),
            "by_teacher_model": {k: summarize_replay_results(v) for k, v in sorted(by_teacher.items())},
            "by_behavior_slice": {k: summarize_replay_results(v) for k, v in sorted(by_beh_slice.items())},
        },
        "legal_sp_failed_attempts": {
            "inventory": {k: v for k, v in sp_fail_audit.items() if k != "legal_beh_fail_records"},
            "behavioral_fail_replay_summary": summarize_replay_results(res_beh_fails),
        },
        "legal_single_accepted": {
            "inventory": single_gov,
            "replayed_count": len(res_single),
            "replay_summary": summarize_replay_results(res_single),
        },
        "semantic_audit_strata_populations": {k: len(v) for k, v in audit_strata.items()},
        "semantic_audit_sample_count": len(semantic_audit_samples),
    }

    (OUT_DIR / "wp2_full_summary.json").write_text(json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "wp2_frozen_sp_2659_replay.json").write_text(json.dumps(res_frozen_all, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "wp2_sp_beh_fails_replay.json").write_text(json.dumps(res_beh_fails, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "wp2_semantic_audit_sample_45.json").write_text(json.dumps(semantic_audit_samples, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(full_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
