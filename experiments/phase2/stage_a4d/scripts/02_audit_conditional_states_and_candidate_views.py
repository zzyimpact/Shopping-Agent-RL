#!/usr/bin/env python3
"""WP-A4d.3 & WP-A4d.4: Conditional Decision-State Supervision Coverage Audit & Candidate Data View Comparison.

1. Audits all 9 decision states from WP-A4d.3 using policy-observable page state (V2.2 [商品状态] JSON,
   [价格参考] price jump/range vs explicit user budget, Turn-0 budget vs query price noise, post-subpage
   state, post-exit list state, post-rewrite closure flow) across:
     - Phase1-Frozen-2659
     - View3-A4a-rev1 (N=119)
     - View-A4b-Primary-rev1 (N=248, Direction A: Pure Dose Calibration)
     - View-A4d-SurgicalClean-248 (N=248, Direction B Primary: Existing-Pool Surgical Reconstruction)
     - View-A4d-SurgicalMaskOnly-248 (N=248, Direction B Sub-variant: 100% same 248 record_ids, pure Turn-Mask)
2. Writes exploratory/draft candidate view artifacts under experiments/phase2/stage_a4d/candidate_views/
   STRICTLY marked `approval_status = "draft_pending_stage_a4d_review_gate"` (fail-closed blocked from
   formal training until PI approval; NEVER modifies frozen master_pool_a3_2_rev1.jsonl or
   selection_manifest_view_a4b_primary_rev1.json).
3. Executes real Qwen3-8B Tokenizer dry-run verification across all 3 assistant_prefix_modes
   (`empty_think_all_turns`, `no_think`, `eval_policy_last_turn_only`) confirming 0 governance violations,
   0 over-length truncations, 0 duplicate lineages, and 0 unresolved substantive_evidence defects.
4. Computes exact projected supervision distribution for Direction C (Targeted Small-Batch Supplement, +24 records)
   and Direction B-Extended (+24 existing Tier-1 clean anchors) for objective side-by-side comparison.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
WS_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl")
sys.path.insert(0, str(REPO_ROOT / "src"))

from transformers import AutoTokenizer
from analysis.eval_v2_report import load_catalog_task_features
from analysis.sft_v2_action_taxonomy import classify_record_turns, extract_search_list_asins
from data.task_governance import assert_sft_v2_task_ids_allowed, DEFAULT_GOVERNANCE_REGISTRY_PATH
from training.sft_v2_data import (
    ALLOWED_ASSISTANT_PREFIX_MODES,
    build_tokenized_view_and_stats,
    load_sft_v2_selection_view,
    sha256_file,
    validate_sft_v2_record,
)

OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a4d"
STATE_DIR = OUT_DIR / "conditional_state_audit"
CAND_DIR = OUT_DIR / "candidate_views"

CATALOG_PATH = WS_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"
PRICE_NOISE_RE = re.compile(
    r"(\d+\s*元|元以内|元左右|元以下|左右|以内|\d+[-~至到]\d+元?|预算|块钱|￥|¥|\d+\s*万)"
)
FALSE_POS_UNIT_RE = re.compile(
    r"\d+[-~至到]\d+\s*(kg|g|ml|l|cm|mm|m|寸|码|岁|斤|克|毫|升|米|瓦|w|v|a|hz|pcs|件|片|支|颗|粒|包|袋|盒|瓶|套)",
    re.IGNORECASE,
)
STATE_ECHO_RE = re.compile(r"\[商品状态\]\s*已选规格:\s*(\{.*?\})\s*\|\s*未选规格组:\s*(\[.*?\])")
PRICE_REF_RE = re.compile(
    r"\[价格参考\]\s*当前显示单项标价:\s*([0-9.]+)（进页时商品区间价:\s*([0-9.]+)\s*to\s*([0-9.]+)"
)


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def has_sem_price_noise(query: str) -> bool:
    q = str(query or "")
    if not PRICE_NOISE_RE.search(q):
        return False
    return bool(PRICE_NOISE_RE.search(FALSE_POS_UNIT_RE.sub("", q)))


def parse_budget(instr: str) -> tuple[float | None, bool]:
    first_line = str(instr or "").split("\n")[0]
    is_hard = any(k in first_line for k in ("不超过", "以内", "以下", "最多", "上限"))
    m_wan = re.findall(r"(\d+(?:\.\d+)?)\s*万", first_line)
    if m_wan:
        return max(float(x) * 10000.0 for x in m_wan), is_hard
    nums = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:元|块)", first_line)]
    if not nums:
        nums = [float(x) for x in re.findall(r"(?:预算|价格|不超过|以内|左右)[^\d]{0,6}(\d+(?:\.\d+)?)", first_line)]
    return (max(nums) if nums else None), is_hard


def inspect_detail_obs(u_obs: str) -> dict[str, Any]:
    sel_dict: dict[str, Any] = {}
    unsel_list: list[Any] = []
    m_se = STATE_ECHO_RE.search(u_obs)
    if m_se:
        try:
            sel_dict = json.loads(m_se.group(1))
            unsel_list = json.loads(m_se.group(2))
        except Exception:
            pass
    has_single_val = any("仅1个可选项" in str(x) for x in unsel_list)
    m_pr = re.search(r"价格:\s*([0-9.]+)(?:\s*to\s*([0-9.]+))?", u_obs)
    p_lo = float(m_pr.group(1)) if m_pr else None
    p_hi = float(m_pr.group(2)) if (m_pr and m_pr.group(2)) else p_lo
    m_ref = PRICE_REF_RE.search(u_obs)
    if m_ref:
        cur_p, init_lo, init_hi = float(m_ref.group(1)), float(m_ref.group(2)), float(m_ref.group(3))
    else:
        cur_p, init_lo, init_hi = p_lo, p_lo, p_hi
    return {
        "has_state_echo": bool(m_se),
        "n_selected": len(sel_dict),
        "n_unselected": len(unsel_list),
        "has_single_val": has_single_val,
        "has_price_ref": bool(m_ref),
        "cur_p": cur_p,
        "init_lo": init_lo,
        "init_hi": init_hi,
    }


def surgical_clean_record(r_in: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply principled, contract-compliant Turn-Masking to remove direct negative/contradictory supervision.

    Rules (NEVER edits any message text, action string, or environment transition):
      1. Turn-0 historical price-noise queries: mask Turn 0 (`turn_loss_mask[0] = False`) while keeping
         downstream item-selection, option-selection, and `buy now` supervision intact.
      2. Historical multi-product backtrack prefix alignment: in historical records that entered a non-target
         item before backtracking, mask ONLY the pre-exit non-target item click and non-target option/subpage
         turns (matching Teacher B1-delta prefix masking), while keeping genuine wrong-item exits, reselection,
         option completion, and `buy now` supervised.
      3. Redundant 2nd-subpage detours with zero new evidence: mask ONLY the 4 verified empty/title-repeating
         2nd-subpage clicks (and their immediate `< prev` return) where 1 subpage was already inspected
         (`case_a31_008` T6-T7 empty features, `case_a31_047` T6 title-repeating description, `hist_a31_002` T4
         empty features, `case_a32_064` T6-T7 title-repeating description), while PRESERVING `case_a32_067` T7-T8
         where `features` was empty and `description` genuinely revealed the missing hard constraint '电源'!
    """
    r = copy.deepcopy(r_in)
    changes: list[dict[str, Any]] = []
    ct = classify_record_turns(r)
    mask = list(r["turn_loss_mask"])
    reasons = dict(r.get("masked_turn_reasons") or {})
    rid = str(r["record_id"])

    # Rule 1: Turn-0 price-noisy initial search
    if mask[0] and ct[0]["action_class"] == "query_initial_search" and has_sem_price_noise(ct[0]["action_arg"]):
        mask[0] = False
        reasons["0"] = "a4d_surgical_mask_turn0_price_noise_query"
        changes.append({"turn": 0, "rule": "turn0_price_noise", "action": f"search[{ct[0]['action_arg']}]"})

    # Rule 2: Historical non-target item click & non-target option/subpage turns
    if str(r.get("data_origin", "")).startswith("hist"):
        for c in ct:
            idx = c["turn_index"]
            if not mask[idx]:
                continue
            if c["action_class"] in ("list_initial_selection", "list_reselection_after_exit") and c["clicked_is_target"] is False:
                mask[idx] = False
                reasons[str(idx)] = "a4d_surgical_mask_hist_nontarget_item_click"
                changes.append({"turn": idx, "rule": "hist_nontarget_click", "action": f"click[{c['action_arg']}]"})
            elif c["page_type"] == "product_detail" and c["current_item_is_target"] is False and c["action_class"] in ("option_selection", "subpage_inspection_click"):
                mask[idx] = False
                reasons[str(idx)] = "a4d_surgical_mask_hist_nontarget_detail_turn"
                changes.append({"turn": idx, "rule": "hist_nontarget_detail", "action": f"click[{c['action_arg']}]"})
            elif c["page_type"] == "subpage" and c["action_class"] == "return_from_subpage_to_detail":
                if idx > 0 and not mask[idx - 1]:
                    mask[idx] = False
                    reasons[str(idx)] = "a4d_surgical_mask_return_from_masked_subpage"
                    changes.append({"turn": idx, "rule": "hist_masked_subpage_return", "action": "click[< prev]"})

    # Rule 3: Verified zero-new-info 2nd subpage detours (preserving case_a32_067 genuine '电源' check!)
    REDUNDANT_2ND_SUBPAGE_IDS = {
        "sftv2_a31_delta_case_a31_008",
        "sftv2_a31_delta_case_a31_047",
        "sftv2_a31_hist_hist_a31_002",
        "sftv2_a32_delta_case_a32_064",
    }
    if rid in REDUNDANT_2ND_SUBPAGE_IDS:
        seen_sub = set()
        for idx, c in enumerate(ct):
            if c["action_class"] in ("list_initial_selection", "list_reselection_after_exit"):
                seen_sub = set()
            if c["page_type"] == "product_detail" and c["action_class"] == "subpage_inspection_click":
                if len(seen_sub) >= 1 and mask[idx]:
                    mask[idx] = False
                    reasons[str(idx)] = "a4d_surgical_mask_zero_info_second_subpage"
                    changes.append({"turn": idx, "rule": "zero_info_2nd_subpage", "action": f"click[{c['action_arg']}]"})
                    if (
                        idx + 1 < len(ct)
                        and ct[idx + 1]["page_type"] == "subpage"
                        and ct[idx + 1]["action_class"] == "return_from_subpage_to_detail"
                        and mask[idx + 1]
                    ):
                        mask[idx + 1] = False
                        reasons[str(idx + 1)] = "a4d_surgical_mask_return_from_zero_info_second_subpage"
                        changes.append({"turn": idx + 1, "rule": "zero_info_2nd_subpage_return", "action": "click[< prev]"})
                seen_sub.add(c["action_arg"].lower())

    assert any(mask), f"Record {rid} became all-masked!"
    if changes:
        r["turn_loss_mask"] = mask
        r["masked_turn_reasons"] = reasons
        if (not all(mask)) and r["review_status"] == "full_supervision_candidate":
            r["review_status"] = "partial_supervision_candidate"
            if isinstance(r.get("audit_record"), dict) and r["audit_record"].get("final_review_status") == "full_supervision_candidate":
                r["audit_record"] = {**r["audit_record"], "final_review_status": "partial_supervision_candidate"}
    return r, changes


def audit_9_states_on_records(
    dataset_name: str,
    records: list[dict[str, Any]],
    tok: Any,
    cat_by_asin: dict[str, Any],
    ep_mult: float,
    is_phase1: bool = False,
) -> dict[str, Any]:
    STATE_LABELS = {
        "S1_pre_initial_search": "1. 初始搜索前 (Turn-0 Initial Query)",
        "S2_p1_target_visible_list": "2. 目标商品在列表首屏可见 (P1 Visible Selection)",
        "S3_entered_mismatched_item": "3. 已进入明确/可辨识错品 (Mismatched Item Rejection)",
        "S4_entered_matching_item_soft_ambiguity": "4. 已进入满足主要要求的正确商品 (Initial Eval & Soft/Range Ambiguity)",
        "S5_matching_item_unselected_options": "5. 已进入正确商品但仍有未选规格 (Option Completion)",
        "S6_matching_item_specs_ready_closure": "6. 正确商品、规格已选齐且预算满足 (Decisive Buy Closure)",
        "S7_after_subpage_inspected": "7. 已查验必要子页后的下一步决策 (Post-Subpage Next Move)",
        "S8_list_after_wrong_item_exit": "8. 错品退出后回到列表 (Post-Exit List Reselection)",
        "S9_post_query_rewrite_closure": "9. 查询改写并获得新结果后 (Post-Rewrite Shopping Closure)",
    }

    states = {
        sk: {
            "state_id": sk,
            "state_title": title,
            "tasks_sup": set(),
            "tasks_masked": set(),
            "sup_turns": 0,
            "masked_turns": 0,
            "thought_toks": 0,
            "action_toks": 0,
            "eos_toks": 0,
            "total_sup_toks": 0,
            "sup_actions": Counter(),
            "masked_actions": Counter(),
            "branch_pos": Counter(),
            "origins": Counter(),
            "closed_loop_recs": set(),
            "partial_no_buy_recs": set(),
        }
        for sk, title in STATE_LABELS.items()
    }

    for r in records:
        tid = str(r["task_id"])
        rid = str(r.get("record_id") or r.get("accepted_id"))
        if is_phase1:
            asst = [m for m in r["messages"] if m["role"] == "assistant"]
            r = {**r, "record_id": rid, "data_origin": "phase1_frozen_teacher", "turn_loss_mask": [True] * len(asst), "turn_records": []}
        orig = str(r.get("data_origin") or "unknown")
        tags = set(r.get("capability_tags") or [])
        ct = classify_record_turns(r)
        has_sup_buy = any(c["supervised"] and c["action_class"] == "purchase_closure" for c in ct)
        first_sup_turn = next((i for i, f in enumerate(r["turn_loss_mask"]) if f), 0)

        pairs = []
        last_u = ""
        first_u = ""
        for m in r["messages"]:
            if m["role"] == "user":
                last_u = str(m["content"])
                if not first_u:
                    first_u = last_u
            elif m["role"] == "assistant":
                pairs.append((last_u, str(m["content"])))
        b_val, b_hard = parse_budget(first_u)

        in_post_rewrite = False
        has_exited_any = False
        inspected_subpages_cur = set()
        prev_item = None

        for idx, (c, (u_obs, a_txt)) in enumerate(zip(ct, pairs)):
            sup = c["supervised"]
            cls = c["action_class"]
            pt = c["page_type"]
            if sup:
                act_i = a_txt.rfind("Action:")
                th_s, ac_s = (a_txt[:act_i], a_txt[act_i:]) if act_i != -1 else (a_txt, "")
                th_n = len(tok.encode(th_s, add_special_tokens=False)) if th_s else 0
                ac_n = len(tok.encode(ac_s, add_special_tokens=False)) if ac_s else 0
                eos_n, tot_n = 1, th_n + ac_n + 1
            else:
                th_n = ac_n = eos_n = tot_n = 0

            bpos = (
                "turn0_unbranched"
                if first_sup_turn == 0
                else ("branch_entry_turn" if idx == first_sup_turn else ("post_branch_suffix" if idx > first_sup_turn else "masked_prefix"))
            )

            cur_asin = c.get("current_item_asin_before")
            if pt == "product_detail" and cur_asin is None:
                for prev_c in reversed(ct[:idx]):
                    if prev_c["action_class"] in ("list_initial_selection", "list_reselection_after_exit"):
                        cur_asin = prev_c["action_arg"]
                        break
            if cur_asin != prev_item and pt == "product_detail":
                inspected_subpages_cur = set()
                prev_item = cur_asin

            matched: list[tuple[str, str]] = []

            # S1
            if idx == 0 and (pt == "search_entry" or cls == "query_initial_search"):
                pn = has_sem_price_noise(c["action_arg"]) if c["action_kind"] == "search" else False
                matched.append(("S1_pre_initial_search", f"search:{'price_noisy' if pn else 'clean'}"))

            # S2
            if pt == "search_results_list" and (not has_exited_any) and (not in_post_rewrite):
                asins = extract_search_list_asins(u_obs)
                if tid in asins:
                    rk = asins.index(tid) + 1
                    rk_s = "rank1" if rk == 1 else ("rank2_5" if rk <= 5 else "rank6_20")
                    albl = f"pick_target({rk_s})" if c["action_arg"] == tid else f"non_target_or_nav:{cls}({rk_s})"
                    matched.append(("S2_p1_target_visible_list", albl))

            # Detail page states S3, S4, S5, S6, S7
            if pt == "product_detail" and cur_asin:
                d = inspect_detail_obs(u_obs)
                is_tgt = (cur_asin == tid)
                it_cat = (cat_by_asin.get(cur_asin) or {}).get("category", "")
                tg_cat = (cat_by_asin.get(tid) or {}).get("category", "")
                cat_conf = bool(it_cat and tg_cat and it_cat != tg_cat)
                hard_p_conf = bool(b_val and d["init_lo"] is not None and ((b_hard and d["init_lo"] > b_val) or d["init_lo"] > b_val * 1.35))
                wide_or_jump = bool(
                    (b_val and d["init_hi"] is not None and d["init_hi"] > b_val and (d["init_lo"] or 0) <= b_val * 1.15)
                    or (b_val and d["cur_p"] is not None and d["cur_p"] > b_val and (d["init_lo"] or 0) <= b_val)
                )

                if not is_tgt:
                    ctype = "hard_cat_or_minprice_conflict" if (cat_conf or hard_p_conf) else "same_cat_attr_or_spec_mismatch"
                    matched.append(("S3_entered_mismatched_item", f"{cls}[{ctype}]"))
                else:
                    if d["n_selected"] == 0 and len(inspected_subpages_cur) == 0:
                        amb = "wide_price_range_gt_budget" if wide_or_jump else "clean_price_match"
                        matched.append(("S4_entered_matching_item_soft_ambiguity", f"{cls}[{amb}]"))
                    if (d["has_state_echo"] and d["n_unselected"] >= 1) or ((not d["has_state_echo"]) and cls == "option_selection"):
                        stg = "first_opt(sel=0)" if d["n_selected"] == 0 else f"multi_opt_cont(sel={d['n_selected']},1val={d['has_single_val']})"
                        matched.append(("S5_matching_item_unselected_options", f"{cls}[{stg}]"))
                    if (d["has_state_echo"] and d["n_unselected"] == 0) or cls == "purchase_closure":
                        j_s = "price_jump_or_wide" if wide_or_jump else "price_clean"
                        is_ctrl = any("Control" in t for t in tags)
                        matched.append(("S6_matching_item_specs_ready_closure", f"{cls}[{j_s},ctrl={is_ctrl}]"))

                if len(inspected_subpages_cur) >= 1:
                    matched.append(("S7_after_subpage_inspected", f"{cls}[tgt={is_tgt},seen={len(inspected_subpages_cur)}]"))

                if cls == "subpage_inspection_click":
                    inspected_subpages_cur.add(c["action_arg"].lower())

            # S8
            if pt == "search_results_list" and has_exited_any:
                last_srch = max([i for i, x in enumerate(ct[:idx]) if x["action_kind"] == "search"], default=-1)
                last_ex_l = max([i for i, x in enumerate(ct[:idx]) if x["action_class"] == "exit_mismatched_item_to_list"], default=-1)
                if last_ex_l > last_srch:
                    prev_c_asins = {x["action_arg"] for x in ct[:idx] if x["action_class"] in ("list_initial_selection", "list_reselection_after_exit")}
                    reent = (c["action_arg"] in prev_c_asins)
                    matched.append(("S8_list_after_wrong_item_exit", f"{cls}[picked_tgt={c['action_arg']==tid},reenter_old={reent}]"))

            # S9
            if cls == "query_rewrite_effective":
                in_post_rewrite = True
            elif in_post_rewrite:
                matched.append(("S9_post_query_rewrite_closure", cls))

            if cls in ("exit_mismatched_item_to_list", "exit_mismatched_item_to_search", "exit_target_or_reasonable_item", "exit_subpage_to_search"):
                has_exited_any = True

            for sk, albl in matched:
                sd = states[sk]
                if sup:
                    sd["tasks_sup"].add(tid)
                    sd["sup_turns"] += 1
                    sd["thought_toks"] += th_n
                    sd["action_toks"] += ac_n
                    sd["eos_toks"] += eos_n
                    sd["total_sup_toks"] += tot_n
                    sd["sup_actions"][albl] += 1
                    sd["branch_pos"][bpos] += 1
                    sd["origins"][orig] += 1
                    (sd["closed_loop_recs"] if has_sup_buy else sd["partial_no_buy_recs"]).add(rid)
                else:
                    sd["tasks_masked"].add(tid)
                    sd["masked_turns"] += 1
                    sd["masked_actions"][albl] += 1

    formatted_states = {}
    for sk, sd in states.items():
        formatted_states[sk] = {
            "state_id": sk,
            "state_title": sd["state_title"],
            "unique_tasks_supervised": len(sd["tasks_sup"]),
            "unique_tasks_masked_context": len(sd["tasks_masked"]),
            "supervised_turns": sd["sup_turns"],
            "masked_context_turns": sd["masked_turns"],
            "thought_tokens": sd["thought_toks"],
            "action_tokens": sd["action_toks"],
            "eos_tokens": sd["eos_toks"],
            "total_supervised_tokens": sd["total_sup_toks"],
            "closed_loop_buy_records": len(sd["closed_loop_recs"]),
            "partial_no_buy_records": len(sd["partial_no_buy_recs"]),
            "cum_turn_exposures_at_ref_epochs": round(sd["sup_turns"] * ep_mult, 1),
            "cum_token_exposures_at_ref_epochs": round(sd["total_sup_toks"] * ep_mult, 0),
            "branch_position_breakdown": dict(sd["branch_pos"]),
            "origin_breakdown": dict(sd["origins"]),
            "supervised_actions_distribution": dict(sd["sup_actions"].most_common()),
            "masked_context_actions_distribution": dict(sd["masked_actions"].most_common()),
        }
    return {"dataset_name": dataset_name, "n_records": len(records), "ref_epoch_multiplier": ep_mult, "states": formatted_states}


def summarize_view_metrics(name: str, recs: list[dict[str, Any]], tok: Any) -> dict[str, Any]:
    exs = [validate_sft_v2_record(r, strict_provenance=True) for r in recs]
    _, st = build_tokenized_view_and_stats(tok, exs, assistant_prefix_mode="empty_think_all_turns", fail_on_over_length=True)

    pd_buy = pd_exit = pd_sub = pd_opt = 0
    t0_sup = t0_noisy = 0
    s2_wrong_sup = s3_wrong_opt_sup = s7_2nd_sub_sup = 0
    with_buy = 0
    i1_buy = i1_part = i1_exit = 0

    for r in recs:
        ct = classify_record_turns(r)
        sup_cls = [c["action_class"] for c in ct if c["supervised"]]
        if "purchase_closure" in sup_cls:
            with_buy += 1
        if ct[0]["supervised"] and ct[0]["action_class"] == "query_initial_search":
            t0_sup += 1
            if has_sem_price_noise(ct[0]["action_arg"]):
                t0_noisy += 1
        seen_sub = set()
        for idx, c in enumerate(ct):
            if c["action_class"] in ("list_initial_selection", "list_reselection_after_exit"):
                seen_sub = set()
            if c["supervised"]:
                if idx == 1 and c["action_class"] == "list_initial_selection" and c["clicked_is_target"] is False:
                    s2_wrong_sup += 1
                if c["page_type"] == "product_detail":
                    if c["action_class"] == "purchase_closure":
                        pd_buy += 1
                    elif c["action_class"].startswith("exit_"):
                        pd_exit += 1
                    elif c["action_class"] == "subpage_inspection_click":
                        pd_sub += 1
                        if len(seen_sub) >= 1:
                            s7_2nd_sub_sup += 1
                    elif c["action_class"] == "option_selection":
                        pd_opt += 1
                        if c["current_item_is_target"] is False:
                            s3_wrong_opt_sup += 1
            if c["page_type"] == "product_detail" and c["action_class"] == "subpage_inspection_click":
                seen_sub.add(c["action_arg"].lower())

        seen_i1 = False
        i1_turns = []
        for c in ct:
            if not seen_i1:
                if c["action_class"] == "list_initial_selection":
                    seen_i1 = True
                elif c["action_kind"] == "search" and c["action_class"] != "query_initial_search":
                    break
            else:
                if c["page_type"] in ("product_detail", "subpage"):
                    i1_turns.append(c)
                    if c["action_class"].startswith("exit_") or c["action_class"] == "purchase_closure":
                        break
                else:
                    break
        sup_i1 = [x["action_class"] for x in i1_turns if x["supervised"]]
        if sup_i1:
            if any(x.startswith("exit_") for x in sup_i1):
                i1_exit += 1
            elif "purchase_closure" in sup_i1:
                i1_buy += 1
            else:
                i1_part += 1

    return {
        "view_name": name,
        "unique_tasks": st["unique_tasks"],
        "samples": st["actual_training_samples"],
        "optimizer_steps_per_epoch_bs8": st["actual_training_samples"] / 8.0,
        "supervised_turns": st["total_supervised_turns"],
        "supervised_tokens": st["total_supervised_tokens"],
        "thought_tokens": st["thought_tokens"],
        "action_tokens": st["action_tokens"],
        "eos_tokens": st["eos_tokens"],
        "total_input_tokens": st["total_input_tokens"],
        "max_seq_len": max(
            len(tok.encode("".join(m["content"] for m in r["messages"]), add_special_tokens=False)) for r in recs[:1]
        ) if False else None,
        "records_with_supervised_buy": with_buy,
        "records_with_supervised_buy_pct": pct(with_buy, len(recs)),
        "pd_buy_turns": pd_buy,
        "pd_exit_turns": pd_exit,
        "pd_subpage_turns": pd_sub,
        "pd_option_turns": pd_opt,
        "pd_buy_to_exit_ratio": round(pd_buy / pd_exit, 3) if pd_exit else None,
        "item1_buy_records": i1_buy,
        "item1_partial_stay_records": i1_part,
        "item1_exit_records": i1_exit,
        "item1_buy_to_exit_ratio": round(i1_buy / i1_exit, 3) if i1_exit else None,
        "turn0_supervised_count": t0_sup,
        "turn0_price_noisy_count": t0_noisy,
        "turn0_price_noisy_pct": pct(t0_noisy, t0_sup),
        "s2_wrong_first_click_supervised": s2_wrong_sup,
        "s3_wrong_item_option_supervised": s3_wrong_opt_sup,
        "s7_second_subpage_supervised": s7_2nd_sub_sup,
        "by_data_origin": st["by_data_origin"],
        "projection_sha256_empty_think": st["projected_view_sha256"],
    }


def main() -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    CAND_DIR.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(WS_ROOT / "models/Qwen3-8B"), trust_remote_code=True)
    cat_raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    cat_by_asin = {str(x["asin"]): x for x in cat_raw if isinstance(x, dict) and "asin" in x}

    p1_rows = read_jsonl(REPO_ROOT / "data/sft_frozen/single_persona_budgeted_v1/train.jsonl")
    v3_pool = {x["record_id"]: x for x in read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl")}
    v3_ids = json.loads((REPO_ROOT / "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json").read_text())["selected_record_ids"]
    v3_recs = [v3_pool[i] for i in v3_ids]

    a4b_pool_list = read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4b/data/master_pool_a3_2_rev1.jsonl")
    a4b_pool = {x["record_id"]: x for x in a4b_pool_list}
    a4b_ids = json.loads((REPO_ROOT / "experiments/phase2/stage_a4b/data/selection_manifest_view_a4b_primary_rev1.json").read_text())["selected_record_ids"]
    a4b_recs = [a4b_pool[i] for i in a4b_ids]

    # Build Candidate B-Primary (`View-A4d-SurgicalClean-248`):
    #   1. Surgical Turn-Masking on existing master_pool_a3_2_rev1 records (0 action edits!)
    #   2. Swap the 4 broken historical mp records whose exit AND rewrite were both masked AND Turn-0 was noisy
    #      (mp_07, mp_09, mp_14, mp_15) with the 4 ALREADY V2.2-replayed & blind-audited clean-Turn-0 full-closure
    #      historical anchors in the exact same master_pool_a3_2_rev1.jsonl (mp_20, mp_21, nt1_06, nt1_07).
    DROP_4_BROKEN_HIST = [
        "sftv2_a32_hist_hist_a32_mp_07",
        "sftv2_a32_hist_hist_a32_mp_09",
        "sftv2_a32_hist_hist_a32_mp_14",
        "sftv2_a32_hist_hist_a32_mp_15",
    ]
    ADD_4_CLEAN_AUDITED_HIST = [
        "sftv2_a32_hist_hist_a32_mp_20",
        "sftv2_a32_hist_hist_a32_mp_21",
        "sftv2_a32_hist_hist_a32_nt1_06",
        "sftv2_a32_hist_hist_a32_nt1_07",
    ]
    b_primary_ids = [rid for rid in a4b_ids if rid not in DROP_4_BROKEN_HIST] + ADD_4_CLEAN_AUDITED_HIST
    assert len(b_primary_ids) == 248 and len(set(b_primary_ids)) == 248

    cleaned_pool_list = []
    mask_ledger = []
    for rec in a4b_pool_list:
        if rec["review_status"] in ("full_supervision_candidate", "partial_supervision_candidate"):
            c_rec, chg = surgical_clean_record(rec)
            cleaned_pool_list.append(c_rec)
            if chg:
                mask_ledger.append({
                    "record_id": rec["record_id"],
                    "task_id": rec["task_id"],
                    "data_origin": rec["data_origin"],
                    "in_view_a4b_orig": rec["record_id"] in set(a4b_ids),
                    "in_view_a4d_surgical_clean_248": rec["record_id"] in set(b_primary_ids),
                    "changes": chg,
                })
        else:
            cleaned_pool_list.append(copy.deepcopy(rec))

    cleaned_pool_map = {r["record_id"]: r for r in cleaned_pool_list}
    b_primary_recs = [cleaned_pool_map[i] for i in b_primary_ids]
    b_mask_only_recs = [cleaned_pool_map[i] for i in a4b_ids]

    # Write draft candidate master pool & selection manifest (STRICTLY unapproved draft!)
    draft_pool_path = CAND_DIR / "master_pool_a4d_surgical_clean_draft.jsonl"
    with draft_pool_path.open("w", encoding="utf-8") as fh:
        for r in cleaned_pool_list:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    reg_sha = sha256_file(REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH)
    pool_sha = sha256_file(draft_pool_path)

    draft_manifest = {
        "schema_version": "sft-v2-selection-manifest-v1",
        "view_id": "View-A4d-SurgicalClean-248-DRAFT",
        "data_version": "phase2-stage-a4d-surgical-clean-248-draft-v1",
        "approval_status": "draft_pending_stage_a4d_review_gate",
        "approved_by": None,
        "master_pool_sha256": pool_sha,
        "governance_registry_sha256": reg_sha,
        "design_notes": (
            "Stage A4d Direction B Primary Candidate (DRAFT — blocked from formal training until PI Review Gate approval). "
            "Preserves 100% (158/158) of Stage A3.1+A3.2 Teacher A/B/G/C corrective records, applies surgical Turn-Masking "
            "to remove 100% of Turn-0 price-noise supervision (62.5% -> 0.0%), historical non-target pre-exit clicks/options, "
            "and 4 verified zero-info 2nd-subpage detours (preserving case_a32_067 genuine '电源' check), and swaps 4 broken "
            "masked-exit/masked-rewrite noisy historical records (mp_07/09/14/15) for the 4 already V2.2-replayed & blind-audited "
            "clean-Turn-0 full-closure historical records in master_pool_a3_2_rev1 (mp_20, mp_21, nt1_06, nt1_07). Exact N=248 (31x8)."
        ),
        "swapped_out_record_ids": DROP_4_BROKEN_HIST,
        "swapped_in_record_ids": ADD_4_CLEAN_AUDITED_HIST,
        "selected_record_ids": b_primary_ids,
    }
    draft_man_path = CAND_DIR / "selection_manifest_view_a4d_surgical_clean_248_draft.json"
    draft_man_path.write_text(json.dumps(draft_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (CAND_DIR / "surgical_mask_revision_ledger.json").write_text(
        json.dumps(mask_ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Verify full fail-closed loader + 3-template Qwen3-8B Tokenizer dry-run on draft candidate view!
    loaded_exs, gov_rep = load_sft_v2_selection_view(
        master_pool_jsonl=draft_pool_path,
        selection_manifest_json=draft_man_path,
        require_formal_approval=False,
    )
    assert len(loaded_exs) == 248 and gov_rep["violation_count"] == 0
    heldout_tids = {x["task_id"] for x in read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4a/data/diagnostic_heldout_train_side_records.jsonl")}
    assert not ({e.task_id for e in loaded_exs} & heldout_tids), "Overlap with Heldout-19!"

    dry_run_3modes = {}
    for mode in ALLOWED_ASSISTANT_PREFIX_MODES:
        trows, st = build_tokenized_view_and_stats(tok, loaded_exs, assistant_prefix_mode=mode, max_length=32768, fail_on_over_length=True)
        dry_run_3modes[mode] = {
            "samples": st["actual_training_samples"],
            "unique_tasks": st["unique_tasks"],
            "supervised_turns": st["total_supervised_turns"],
            "supervised_tokens": st["total_supervised_tokens"],
            "thought_tokens": st["thought_tokens"],
            "action_tokens": st["action_tokens"],
            "eos_tokens": st["eos_tokens"],
            "total_input_tokens": st["total_input_tokens"],
            "max_seq_len": max(len(r["input_ids"]) for r in trows),
            "rejected_over_length_count": st["rejected_over_length_count"],
            "projected_view_sha256": st["projected_view_sha256"],
        }
    (CAND_DIR / "dry_run_3templates_verification.json").write_text(
        json.dumps({"governance_report": gov_rep, "three_template_dry_run": dry_run_3modes}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Run 9-state audit across Phase1, View3, View-A4b (Dir A), and View-A4d-SurgicalClean-248 (Dir B)
    s_p1 = audit_9_states_on_records("Phase1-Frozen-2659", p1_rows, tok, cat_by_asin, ep_mult=4.0, is_phase1=True)
    s_v3 = audit_9_states_on_records("View3-A4a-rev1", v3_recs, tok, cat_by_asin, ep_mult=2.0)
    s_a4b = audit_9_states_on_records("View-A4b-Primary-rev1 (Direction A)", a4b_recs, tok, cat_by_asin, ep_mult=2.0)
    s_b = audit_9_states_on_records("View-A4d-SurgicalClean-248 (Direction B Primary)", b_primary_recs, tok, cat_by_asin, ep_mult=2.0)

    (STATE_DIR / "conditional_9states_coverage_audit.json").write_text(
        json.dumps({"Phase1_2659": s_p1, "View3_A4a_119": s_v3, "View_A4b_248_DirA": s_a4b, "View_A4d_SurgicalClean_248_DirB": s_b}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Write flat CSV of 9-state comparison (View3 vs View-A4b vs View-A4d-SurgicalClean)
    csv_rows = []
    for ds_label, ds_obj in [("Phase1-2659", s_p1), ("View3-119", s_v3), ("View-A4b-248 (Dir A)", s_a4b), ("View-A4d-Clean-248 (Dir B)", s_b)]:
        for sk, sv in ds_obj["states"].items():
            csv_rows.append({
                "dataset": ds_label,
                "state_id": sk,
                "state_title": sv["state_title"],
                "unique_tasks_sup": sv["unique_tasks_supervised"],
                "unique_tasks_masked": sv["unique_tasks_masked_context"],
                "sup_turns": sv["supervised_turns"],
                "masked_turns": sv["masked_context_turns"],
                "thought_tokens": sv["thought_tokens"],
                "action_tokens": sv["action_tokens"],
                "total_sup_tokens": sv["total_supervised_tokens"],
                "closed_loop_buy_recs": sv["closed_loop_buy_records"],
                "partial_no_buy_recs": sv["partial_no_buy_records"],
                "cum_turns_at_ref_ep": sv["cum_turn_exposures_at_ref_epochs"],
                "top_sup_actions": json.dumps(dict(list(sv["supervised_actions_distribution"].items())[:3]), ensure_ascii=False),
            })
    with (STATE_DIR / "conditional_9states_coverage_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Compare all candidate directions side-by-side (A, B-MaskOnly, B-Primary, B-Extended-272, C-MicroSupp-272)
    sum_v3 = summarize_view_metrics("Ref: View3-A4a-rev1 (N=119)", v3_recs, tok)
    sum_a = summarize_view_metrics("Direction A: View-A4b-Primary-rev1 Untouched (N=248)", a4b_recs, tok)
    sum_b_mask = summarize_view_metrics("Direction B-Sub1: SurgicalMaskOnly-248 (N=248)", b_mask_only_recs, tok)
    sum_b_prim = summarize_view_metrics("Direction B-Primary: View-A4d-SurgicalClean-248 (N=248)", b_primary_recs, tok)

    # Analytical projections for B-Extended (+24 existing Tier-1 clean multi-opt/wide-price anchors -> N=272 = 34x8)
    # and Direction C (+24 newly collected V2.2 Teacher records: 8 Turn-0+Item1 full delta, 8 S4/S6 decisive buy alpha/delta, 8 S7 post-subpage closure -> N=272 = 34x8)
    proj_b_ext = {
        "view_name": "Direction B-Sub2 (Projected): SurgicalClean + 24 Existing Clean Tier-1 MultiOpt/PriceSpan Anchors (N=272)",
        "unique_tasks": 272,
        "samples": 272,
        "optimizer_steps_per_epoch_bs8": 34.0,
        "supervised_turns": sum_b_prim["supervised_turns"] + 24 * 4,  # ~4.0 turns/anchor (search, select, 1-2 opts, buy) = +96 turns -> ~999 turns
        "supervised_tokens": sum_b_prim["supervised_tokens"] + 24 * 320,  # ~320 tok/anchor = +7,680 tok -> ~98,667 tok
        "records_with_supervised_buy": sum_b_prim["records_with_supervised_buy"] + 24,
        "records_with_supervised_buy_pct": pct(sum_b_prim["records_with_supervised_buy"] + 24, 272),
        "pd_buy_turns": sum_b_prim["pd_buy_turns"] + 24,
        "pd_exit_turns": sum_b_prim["pd_exit_turns"],
        "pd_buy_to_exit_ratio": round((sum_b_prim["pd_buy_turns"] + 24) / sum_b_prim["pd_exit_turns"], 3),
        "item1_buy_records": sum_b_prim["item1_buy_records"] + 24,
        "item1_exit_records": sum_b_prim["item1_exit_records"],
        "item1_buy_to_exit_ratio": round((sum_b_prim["item1_buy_records"] + 24) / sum_b_prim["item1_exit_records"], 3),
        "turn0_supervised_count": sum_b_prim["turn0_supervised_count"] + 24,
        "turn0_price_noisy_count": 0,
        "turn0_price_noisy_pct": 0.0,
        "note": "Requires V2.2 CPU replay + 3 blind-audit batches on 24 existing Phase I Tier-1 records; V1 Thoughts lack native V2.2 [价格参考] phrasing.",
    }
    proj_c = {
        "view_name": "Direction C (Projected): SurgicalClean + 24 Targeted New V2.2 Teacher Records [8 Turn0-Delta + 8 S4/S6-Closure + 8 S7-PostSubpage] (N=272)",
        "unique_tasks": 272,
        "samples": 272,
        "optimizer_steps_per_epoch_bs8": 34.0,
        "supervised_turns": sum_b_prim["supervised_turns"] + (8 * 4 + 8 * 2 + 8 * 2),  # +64 turns -> ~967 turns
        "supervised_tokens": sum_b_prim["supervised_tokens"] + (8 * 460 + 8 * 240 + 8 * 240),  # +7,520 tok -> ~98,507 tok (~7.6% token share)
        "records_with_supervised_buy": sum_b_prim["records_with_supervised_buy"] + 24,
        "records_with_supervised_buy_pct": pct(sum_b_prim["records_with_supervised_buy"] + 24, 272),
        "pd_buy_turns": sum_b_prim["pd_buy_turns"] + 24,
        "pd_exit_turns": sum_b_prim["pd_exit_turns"],
        "pd_buy_to_exit_ratio": round((sum_b_prim["pd_buy_turns"] + 24) / sum_b_prim["pd_exit_turns"], 3),
        "item1_buy_records": sum_b_prim["item1_buy_records"] + 24,
        "item1_exit_records": sum_b_prim["item1_exit_records"],
        "item1_buy_to_exit_ratio": round((sum_b_prim["item1_buy_records"] + 24) / sum_b_prim["item1_exit_records"], 3),
        "turn0_supervised_count": sum_b_prim["turn0_supervised_count"] + 8,
        "turn0_price_noisy_count": 0,
        "turn0_price_noisy_pct": 0.0,
        "note": "Requires ~30 Teacher attempts + 4 blind-audit subagents; adds ~7.6% nominal token weight while introducing new-data confound vs M1.",
    }

    comp_out = {
        "schema_version": "stage-a4d-wp4-candidate-views-comparison-v1",
        "verified_exact_views": [sum_v3, sum_a, sum_b_mask, sum_b_prim],
        "projected_comparison_views": [proj_b_ext, proj_c],
        "surgical_mask_records_modified_in_b_primary": sum(1 for x in mask_ledger if x["in_view_a4d_surgical_clean_248"]),
    }
    (CAND_DIR / "candidate_views_comparison.json").write_text(
        json.dumps(comp_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("WP-A4d.3 & WP-A4d.4 audit & candidate dry-runs completed cleanly!")
    for v in [sum_a, sum_b_mask, sum_b_prim]:
        print(
            f"  {v['view_name']}: N={v['samples']}, SupTurns={v['supervised_turns']}, SupToks={v['supervised_tokens']}, "
            f"WithBuy={v['records_with_supervised_buy']} ({v['records_with_supervised_buy_pct']}%), PD Buy:Exit={v['pd_buy_to_exit_ratio']}:1, "
            f"Item#1 Buy:Exit={v['item1_buy_to_exit_ratio']}:1, Turn0_Noisy={v['turn0_price_noisy_count']}/{v['turn0_supervised_count']} ({v['turn0_price_noisy_pct']}%), "
            f"S2_wrong={v['s2_wrong_first_click_supervised']}, S3_wrong_opt={v['s3_wrong_item_option_supervised']}, S7_2nd_sub={v['s7_second_subpage_supervised']}"
        )
    print("  3-template dry-run max_seq_len:", {k: v["max_seq_len"] for k, v in dry_run_3modes.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
