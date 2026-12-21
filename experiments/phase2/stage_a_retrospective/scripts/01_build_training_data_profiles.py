#!/usr/bin/env python3
"""WP-Retrospective.2: Deep Training Data Profile, Three-Ratio Exposure & Behavior Chain Analysis.

Compares:
  1. Phase1-Frozen-2659   (data/sft_frozen/single_persona_budgeted_v1/train.jsonl)
  2. Stage-A3.1-View3     (pre-revision reference, N=119)
  3. Stage-A4a-View3-rev1 (N=119; used by E1-A4a, M2-30, M2-Final)
  4. Stage-A4b-Primary-rev1 (N=248; used by M1-31, M1-Final)

Uses real Qwen3-8B tokenizer from /Users/zzy/Desktop/Coding/shop-rl/models/Qwen3-8B
and official environment-state-aware action taxonomy (src/analysis/sft_v2_action_taxonomy.py).

Outputs under experiments/phase2/stage_a_retrospective/data_profile/:
  - training_datasets_profile.json
  - three_ratios_comparison.json
  - three_ratios_comparison.csv
  - behavior_chains_supervision.json
  - behavior_chains_supervision.csv
  - masked_vs_unmasked_context_audit.json
"""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
WS_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl")
sys.path.insert(0, str(REPO_ROOT / "src"))

from transformers import AutoTokenizer
from analysis.eval_v2_report import load_catalog_task_features
from analysis.sft_v2_action_taxonomy import (
    classify_record_turns,
    detect_page_type,
    extract_action_from_turn,
)

OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a_retrospective/data_profile"
CATALOG_PATH = WS_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"
TOKENIZER_PATH = WS_ROOT / "models/Qwen3-8B"

PHASE1_TRAIN_JSONL = REPO_ROOT / "data/sft_frozen/single_persona_budgeted_v1/train.jsonl"
PHASE1_MANIFEST = REPO_ROOT / "data/sft_frozen/single_persona_budgeted_v1/manifest.json"
PHASE1_SELECTION = REPO_ROOT / "data/sft_frozen/single_persona_budgeted_v1/selection_manifest.json"

A31_POOL = REPO_ROOT / "experiments/phase2/stage_a3_1/sft_v2_master_pool/master_pool_a3_1.jsonl"
A31_MANIFEST = REPO_ROOT / "experiments/phase2/stage_a3_1/sft_v2_master_pool/selection_manifest_view3_a31_default_union.json"

A4A_POOL = REPO_ROOT / "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl"
A4A_MANIFEST = REPO_ROOT / "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json"

A4B_POOL = REPO_ROOT / "experiments/phase2/stage_a4b/data/master_pool_a3_2_rev1.jsonl"
A4B_MANIFEST = REPO_ROOT / "experiments/phase2/stage_a4b/data/selection_manifest_view_a4b_primary_rev1.json"

# Same regex used in Stage A4b/A4c price noise audit
PRICE_NOISE_RE = re.compile(
    r"(\d+\s*元|元以内|元左右|元以下|左右|以内|\d+[-~至到]\d+元?|预算|块钱|￥|¥)"
)
FALSE_POS_UNIT_RE = re.compile(r"\d+[-~至到]\d+\s*(kg|g|ml|l|cm|mm|m|寸|码|岁|斤|克|毫|升|米|瓦|w|v|a|hz|pcs|件|片|支|颗|粒|包|袋|盒|瓶|套)", re.IGNORECASE)

LEXICAL_PATTERNS = {
    "caution_mismatch": re.compile(r"(不符合|不匹配|超出预算|高于预算|缺少|未提及|不对|不符|冲突|超预算|偏高|不是目标|非目标)"),
    "exit_intent": re.compile(r"(返回列表|返回上一页|回到搜索|返回搜索|重新搜索|换一个|切换其他|查看其他|退回)"),
    "subpage_verify_intent": re.compile(r"(查看详情|查看description|查看features|查看描述|查看特点|进一步核验|进一步确认|核实|核验)"),
    "price_epistemic_hedge": re.compile(r"(价格参考|参考标价|最终结算价|区间价|单项标价|不可见)"),
    "decisive_buy_intent": re.compile(r"(可以购买|直接购买|点击购买|确认购买|立即购买|下单|满足所有|完全符合|符合所有要求)"),
    "option_care_intent": re.compile(r"(必选|未选中|规格组|单值|显式点击|补选|还需选择)"),
}


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_selected_sft_v2(pool_path: Path, manifest_path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sel_ids = list(manifest["selected_record_ids"])
    by_id = {}
    for r in read_jsonl(pool_path):
        by_id[str(r["record_id"])] = r
    out = []
    for rid in sel_ids:
        assert rid in by_id, f"Missing record_id {rid} in {pool_path}"
        out.append(by_id[rid])
    return out


def split_thought_action(content: str) -> tuple[str, str]:
    """Split assistant content into (thought_part, action_part) preserving exact characters."""
    m = re.search(r"(\n?\s*Action:\s*(?:search|click)\[.*\]\s*)$", content, re.IGNORECASE | re.DOTALL)
    if m:
        return content[: m.start(1)], m.group(1)
    return content, ""


def count_turn_tokens(tokenizer: Any, content: str) -> dict[str, int]:
    """Exact Qwen3 token counts for assistant content (+1 for <|im_end|> EOS)."""
    thought_str, action_str = split_thought_action(content)
    full_ids = tokenizer.encode(content, add_special_tokens=False)
    th_ids = tokenizer.encode(thought_str, add_special_tokens=False) if thought_str else []
    act_ids = tokenizer.encode(action_str, add_special_tokens=False) if action_str else []
    # Align slight BPE boundary delta to exact full_ids length
    total_content = len(full_ids)
    # Use action token length as anchor; remainder is thought
    act_n = min(len(act_ids), total_content)
    th_n = total_content - act_n
    return {
        "thought_tokens": th_n,
        "action_tokens": act_n,
        "eos_tokens": 1,
        "total_sup_tokens": total_content + 1,
    }


def is_true_price_noise(query: str) -> tuple[bool, bool]:
    """Return (regex_hit, semantic_price_noise_hit) excluding clear physical unit ranges like 25-45kg."""
    q = str(query or "")
    regex_hit = bool(PRICE_NOISE_RE.search(q))
    if not regex_hit:
        return False, False
    # Strip physical unit ranges and re-check
    q_stripped = FALSE_POS_UNIT_RE.sub("", q)
    sem_hit = bool(PRICE_NOISE_RE.search(q_stripped))
    return True, sem_hit


def infer_config_bucket(rec: dict[str, Any], is_phase1: bool) -> str:
    if is_phase1:
        return "phase1_frozen_teacher"
    orig = str(rec.get("data_origin") or "")
    bm = rec.get("branch_metadata") or {}
    if orig == "historical_tier1_v22_reprojected":
        src_tag = str(bm.get("source_tag") or bm.get("stratum") or rec.get("record_id") or "")
        if "a32" in str(rec.get("record_id") or "") or "scarce" in src_tag.lower():
            return "hist_scarce_a32"
        return "hist_anchor_a31"
    # Teacher records: refine by A3.2/A3.1 decision category & sample_type
    dec = str(bm.get("decision_category") or "")
    stype = str(rec.get("sample_type") or "")
    sub = str(bm.get("branch_config") or bm.get("sub_bucket") or bm.get("branch_type") or "")
    tags = set(rec.get("capability_tags") or [])
    rid = str(rec.get("record_id") or "")
    # Detect specific A3.2 / A3.1 buckets
    if orig == "teacher_delta_gamma" or dec.startswith("G") or "G_query_rewrite" in tags:
        return "G_gamma"
    if dec.startswith("B") or "B_item_verification_recovery" in tags:
        if orig == "teacher_alpha" or stype == "single_step_patch":
            return "B_Exit_alpha"
        if "B2" in sub or "B2" in str(bm):
            return "B2_delta"
        if "B1" in sub or "B1" in str(bm):
            return "B1_delta"
        return "B_delta_a31"
    if dec.startswith("A") or "A_list_selection" in tags:
        return "A_alpha" if (orig == "teacher_alpha" or stype == "single_step_patch") else "A_delta"
    if dec.startswith("C") or "C_pre_purchase_decision" in tags:
        return "C_alpha" if (orig == "teacher_alpha" or stype == "single_step_patch") else "C_delta"
    return f"{orig}:{dec or stype}"


def infer_macro_capability(rec: dict[str, Any], is_phase1: bool) -> str:
    if is_phase1:
        return "Historical_Phase1"
    orig = str(rec.get("data_origin") or "")
    if orig == "historical_tier1_v22_reprojected":
        return "Historical_Anchor"
    bm = rec.get("branch_metadata") or {}
    dec = str(bm.get("decision_category") or "")
    tags = set(rec.get("capability_tags") or [])
    if orig == "teacher_delta_gamma" or dec.startswith("G") or "G_query_rewrite" in tags:
        return "G_QueryRewrite"
    if dec.startswith("B") or "B_item_verification_recovery" in tags:
        return "B_WrongItemRecovery"
    if dec.startswith("A") or "A_list_selection" in tags:
        return "A_ListSelection"
    if dec.startswith("C") or "C_pre_purchase_decision" in tags:
        return "C_SpecAndClosure"
    return "Other"


def analyze_dataset(
    name: str,
    records: list[dict[str, Any]],
    is_phase1: bool,
    tokenizer: Any,
    cat_feats: dict[str, Any],
    phase1_sel_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    n_records = len(records)
    unique_tasks = len({str(r["task_id"]) for r in records})

    by_origin_samples = Counter()
    by_origin_sup_turns = Counter()
    by_origin_sup_tokens = Counter()

    by_config_samples = Counter()
    by_config_sup_turns = Counter()
    by_config_sup_tokens = Counter()

    by_cap_samples = Counter()
    by_cap_sup_turns = Counter()
    by_cap_sup_tokens = Counter()

    by_review_status = Counter()
    by_sample_type = Counter()
    by_teacher_model = Counter()

    # Catalog task attributes
    attr_counts = Counter()

    # Turn & token counters
    total_asst_turns = 0
    total_sup_turns = 0
    total_masked_turns = 0
    sup_thought_toks = 0
    sup_action_toks = 0
    sup_eos_toks = 0
    sup_total_toks = 0

    traj_len_all: list[int] = []
    sup_turns_per_rec: list[int] = []
    sup_toks_per_rec: list[int] = []
    thought_toks_per_sup_turn: list[int] = []
    action_toks_per_sup_turn: list[int] = []

    sup_action_counts = Counter()
    sup_action_tokens = Counter()
    masked_action_counts = Counter()

    # Page-conditioned supervised action distributions
    page_action_sup: dict[str, Counter[str]] = defaultdict(Counter)
    detail_target_vs_nontarget_sup: dict[str, Counter[str]] = defaultdict(Counter)
    detail_target_vs_nontarget_masked: dict[str, Counter[str]] = defaultdict(Counter)

    # Search price noise
    search_stats = defaultdict(lambda: {"all_sup": 0, "all_regex": 0, "all_sem": 0, "init_sup": 0, "init_regex": 0, "init_sem": 0, "rewrite_sup": 0, "rewrite_regex": 0, "rewrite_sem": 0})

    # Behavior chains (record-level)
    chain_counts = Counter()
    records_with_sup_buy = 0
    records_without_sup_buy = 0
    records_with_sup_exit = 0
    records_with_sup_exit_and_buy = 0
    records_with_sup_exit_no_buy = 0
    records_with_sup_subpage = 0
    records_with_sup_double_subpage = 0
    records_with_sup_rewrite = 0
    records_straight_4step_all_sup = 0
    records_straight_direct_no_exit_all_sup = 0

    # Masked prefix audit
    masked_prefix_rec_count = 0
    masked_reason_counts = Counter()
    masked_has_wrong_item_entry = 0
    masked_has_search = 0
    masked_has_price_noise_search = 0
    masked_has_buy_now = 0
    masked_has_subpage = 0

    # Thought lexical cues across unmasked supervised turns
    lexical_sup_hits = Counter()
    lexical_by_origin: dict[str, Counter[str]] = defaultdict(Counter)
    sup_turns_by_origin_for_lex = Counter()

    for r in records:
        tid = str(r["task_id"])
        cf = cat_feats.get(tid) or {}
        n_opt = int(cf.get("n_opt_groups") or 0)
        if n_opt == 1:
            attr_counts["single_opt"] += 1
        elif n_opt >= 2:
            attr_counts["multi_opt"] += 1
        else:
            attr_counts["zero_or_unknown_opt"] += 1
        if cf.get("has_single_val_group"):
            attr_counts["has_single_val_group"] += 1
        if cf.get("opt_exceeds_budget"):
            attr_counts["opt_exceeds_budget"] += 1
        if cf.get("opt_exceeds_budget_p1_aligned"):
            attr_counts["opt_exceeds_budget_p1_aligned"] += 1

        if is_phase1:
            msgs = r["messages"]
            asst_msgs = [m for m in msgs if m["role"] == "assistant"]
            r_norm = {
                "record_id": r["accepted_id"],
                "task_id": tid,
                "data_origin": "phase1_frozen_teacher",
                "messages": msgs,
                "turn_loss_mask": [True] * len(asst_msgs),
                "turn_records": [],
            }
            orig = "phase1_frozen_teacher"
            by_review_status["full_frozen_phase1"] += 1
            by_sample_type["full_trajectory"] += 1
            if phase1_sel_meta and r["accepted_id"] in phase1_sel_meta:
                tm = str(phase1_sel_meta[r["accepted_id"]].get("teacher_model") or "unknown")
                by_teacher_model[tm] += 1
        else:
            r_norm = r
            orig = str(r.get("data_origin") or "unknown")
            by_review_status[str(r.get("review_status") or "unknown")] += 1
            by_sample_type[str(r.get("sample_type") or "unknown")] += 1
            for mk, mreason in (r.get("masked_turn_reasons") or {}).items():
                masked_reason_counts[str(mreason)[:60]] += 1

        cfg_bucket = infer_config_bucket(r, is_phase1)
        cap_bucket = infer_macro_capability(r, is_phase1)

        by_origin_samples[orig] += 1
        by_config_samples[cfg_bucket] += 1
        by_cap_samples[cap_bucket] += 1

        classified = classify_record_turns(r_norm)
        asst_contents = [str(m.get("content") or "") for m in r_norm["messages"] if m.get("role") == "assistant"]
        assert len(classified) == len(asst_contents)

        traj_len_all.append(len(classified))
        total_asst_turns += len(classified)

        rec_sup_turns = 0
        rec_sup_toks = 0
        rec_has_masked = False
        rec_sup_classes = []
        rec_all_classes = []
        rec_sup_subpages = set()
        rec_masked_wrong_item = False
        rec_masked_search = False
        rec_masked_price_noise = False
        rec_masked_buy = False
        rec_masked_subpage = False

        for item, a_txt in zip(classified, asst_contents):
            cls = item["action_class"]
            sup = bool(item["supervised"])
            ptype = item["page_type"]
            rec_all_classes.append(cls)

            if sup:
                rec_sup_turns += 1
                total_sup_turns += 1
                rec_sup_classes.append(cls)
                tok = count_turn_tokens(tokenizer, a_txt)
                rec_sup_toks += tok["total_sup_tokens"]
                sup_thought_toks += tok["thought_tokens"]
                sup_action_toks += tok["action_tokens"]
                sup_eos_toks += tok["eos_tokens"]
                sup_total_toks += tok["total_sup_tokens"]
                thought_toks_per_sup_turn.append(tok["thought_tokens"])
                action_toks_per_sup_turn.append(tok["action_tokens"])

                sup_action_counts[cls] += 1
                sup_action_tokens[cls] += tok["total_sup_tokens"]
                page_action_sup[ptype][cls] += 1

                if ptype == "product_detail":
                    t_key = (
                        "target_item"
                        if item["current_item_is_target"] is True
                        else ("non_target_item" if item["current_item_is_target"] is False else "unknown_item")
                    )
                    detail_target_vs_nontarget_sup[t_key][cls] += 1

                if cls == "subpage_inspection_click":
                    rec_sup_subpages.add(item["action_arg"].lower())

                # Search price noise check
                if item["action_kind"] == "search":
                    src_grp = "historical" if ("hist" in orig or is_phase1) else "teacher"
                    rh, sh = is_true_price_noise(item["action_arg"])
                    for key_grp in (src_grp, "ALL"):
                        search_stats[key_grp]["all_sup"] += 1
                        if rh:
                            search_stats[key_grp]["all_regex"] += 1
                        if sh:
                            search_stats[key_grp]["all_sem"] += 1
                        if cls == "query_initial_search":
                            search_stats[key_grp]["init_sup"] += 1
                            if rh:
                                search_stats[key_grp]["init_regex"] += 1
                            if sh:
                                search_stats[key_grp]["init_sem"] += 1
                        elif cls in ("query_rewrite_effective", "query_repeat_or_low_gain"):
                            search_stats[key_grp]["rewrite_sup"] += 1
                            if rh:
                                search_stats[key_grp]["rewrite_regex"] += 1
                            if sh:
                                search_stats[key_grp]["rewrite_sem"] += 1

                # Lexical cues in Thought
                th_str, _ = split_thought_action(a_txt)
                sup_turns_by_origin_for_lex[orig] += 1
                for lname, lpat in LEXICAL_PATTERNS.items():
                    if lpat.search(th_str):
                        lexical_sup_hits[lname] += 1
                        lexical_by_origin[orig][lname] += 1
            else:
                rec_has_masked = True
                total_masked_turns += 1
                masked_action_counts[cls] += 1
                if ptype == "product_detail":
                    t_key = (
                        "target_item"
                        if item["current_item_is_target"] is True
                        else ("non_target_item" if item["current_item_is_target"] is False else "unknown_item")
                    )
                    detail_target_vs_nontarget_masked[t_key][cls] += 1
                if cls in ("list_initial_selection", "list_reselection_after_exit") and item["clicked_is_target"] is False:
                    rec_masked_wrong_item = True
                if item["action_kind"] == "search":
                    rec_masked_search = True
                    _, sh = is_true_price_noise(item["action_arg"])
                    if sh:
                        rec_masked_price_noise = True
                if cls == "purchase_closure":
                    rec_masked_buy = True
                if cls == "subpage_inspection_click":
                    rec_masked_subpage = True

        by_origin_sup_turns[orig] += rec_sup_turns
        by_origin_sup_tokens[orig] += rec_sup_toks
        by_config_sup_turns[cfg_bucket] += rec_sup_turns
        by_config_sup_tokens[cfg_bucket] += rec_sup_toks
        by_cap_sup_turns[cap_bucket] += rec_sup_turns
        by_cap_sup_tokens[cap_bucket] += rec_sup_toks

        sup_turns_per_rec.append(rec_sup_turns)
        sup_toks_per_rec.append(rec_sup_toks)

        if rec_has_masked:
            masked_prefix_rec_count += 1
            if rec_masked_wrong_item:
                masked_has_wrong_item_entry += 1
            if rec_masked_search:
                masked_has_search += 1
            if rec_masked_price_noise:
                masked_has_price_noise_search += 1
            if rec_masked_buy:
                masked_has_buy_now += 1
            if rec_masked_subpage:
                masked_has_subpage += 1

        has_sup_buy = "purchase_closure" in rec_sup_classes
        has_sup_exit_list = "exit_mismatched_item_to_list" in rec_sup_classes
        has_sup_exit_search = ("exit_mismatched_item_to_search" in rec_sup_classes) or ("exit_subpage_to_search" in rec_sup_classes)
        has_sup_exit_any = has_sup_exit_list or has_sup_exit_search or ("exit_target_or_reasonable_item" in rec_sup_classes)
        has_sup_reselect = "list_reselection_after_exit" in rec_sup_classes
        has_sup_rewrite = "query_rewrite_effective" in rec_sup_classes
        has_sup_subpage = "subpage_inspection_click" in rec_sup_classes

        if has_sup_buy:
            records_with_sup_buy += 1
        else:
            records_without_sup_buy += 1
        if has_sup_exit_any:
            records_with_sup_exit += 1
            if has_sup_buy:
                records_with_sup_exit_and_buy += 1
            else:
                records_with_sup_exit_no_buy += 1
        if has_sup_subpage:
            records_with_sup_subpage += 1
        if len(rec_sup_subpages) >= 2:
            records_with_sup_double_subpage += 1
        if has_sup_rewrite:
            records_with_sup_rewrite += 1

        # Classify mutually exclusive record-level supervised behavior chain
        if (not rec_has_masked) and rec_sup_classes == ["query_initial_search", "list_initial_selection", "option_selection", "purchase_closure"]:
            records_straight_4step_all_sup += 1
        if (not rec_has_masked) and has_sup_buy and (not has_sup_exit_any) and (not has_sup_rewrite):
            records_straight_direct_no_exit_all_sup += 1

        if (not rec_has_masked) and has_sup_buy and (not has_sup_exit_any) and (not has_sup_rewrite) and (not has_sup_subpage):
            chain_counts["chain1_straight_direct_search_item_opt_buy"] += 1
        elif (not rec_has_masked) and has_sup_buy and (not has_sup_exit_any) and (not has_sup_rewrite) and has_sup_subpage:
            chain_counts["chain1b_straight_direct_with_bounded_subpage_buy"] += 1
        elif has_sup_exit_list and has_sup_reselect and has_sup_buy:
            chain_counts["chain2_wrong_item_exit_list_reselect_buy_closed"] += 1
        elif (has_sup_exit_search or ("list_back_to_search_for_rewrite" in rec_sup_classes)) and has_sup_rewrite and has_sup_buy:
            chain_counts["chain3_wrong_or_miss_back_rewrite_newcand_buy_closed"] += 1
        elif has_sup_exit_any and (not has_sup_buy):
            chain_counts["chain4_orphan_exit_single_step_no_buy_closure"] += 1
        elif (not has_sup_exit_any) and (not has_sup_buy):
            if "list_initial_selection" in rec_sup_classes or "list_reselection_after_exit" in rec_sup_classes:
                chain_counts["chain5a_single_step_list_selection_no_buy"] += 1
            elif "option_selection" in rec_sup_classes:
                chain_counts["chain5b_single_step_option_patch_no_buy"] += 1
            else:
                chain_counts["chain5c_other_partial_no_buy"] += 1
        elif has_sup_buy and rec_has_masked and (not has_sup_exit_any) and (not has_sup_rewrite):
            chain_counts["chain6_prefixed_correct_item_spec_or_select_to_buy"] += 1
        else:
            chain_counts["chain7_other_closed_loop_with_buy"] += 1

    # Product-detail non-option decision ratio (Buy vs Exit vs Subpage)
    pd_sup = page_action_sup["product_detail"]
    pd_buy = pd_sup["purchase_closure"]
    pd_exit_mis_list = pd_sup["exit_mismatched_item_to_list"]
    pd_exit_mis_search = pd_sup["exit_mismatched_item_to_search"]
    pd_exit_target = pd_sup["exit_target_or_reasonable_item"]
    pd_exit_all = pd_exit_mis_list + pd_exit_mis_search + pd_exit_target
    pd_subpage = pd_sup["subpage_inspection_click"]
    pd_opt = pd_sup["option_selection"]
    pd_non_opt_total = pd_buy + pd_exit_all + pd_subpage

    def pct(a: int, b: int) -> float:
        return round(100.0 * a / b, 2) if b else 0.0

    return {
        "dataset_name": name,
        "n_records": n_records,
        "unique_tasks": unique_tasks,
        "review_status_counts": dict(by_review_status),
        "sample_type_counts": dict(by_sample_type),
        "phase1_teacher_model_counts": dict(by_teacher_model) if by_teacher_model else {},
        "catalog_task_attributes": {k: {"count": v, "pct": pct(v, n_records)} for k, v in attr_counts.items()},
        "turn_and_token_summary": {
            "total_assistant_turns": total_asst_turns,
            "supervised_turns": total_sup_turns,
            "masked_turns": total_masked_turns,
            "masked_turn_ratio_pct": pct(total_masked_turns, total_asst_turns),
            "supervised_thought_tokens": sup_thought_toks,
            "supervised_action_tokens": sup_action_toks,
            "supervised_eos_tokens": sup_eos_toks,
            "supervised_total_tokens": sup_total_toks,
            "thought_token_share_pct": pct(sup_thought_toks, sup_total_toks),
            "action_token_share_pct": pct(sup_action_toks, sup_total_toks),
            "eos_token_share_pct": pct(sup_eos_toks, sup_total_toks),
            "mean_traj_len": round(statistics.mean(traj_len_all), 3),
            "median_traj_len": round(float(statistics.median(traj_len_all)), 2),
            "p90_traj_len": round(float(sorted(traj_len_all)[int(0.9 * (n_records - 1))]), 2),
            "max_traj_len": max(traj_len_all),
            "mean_sup_turns_per_record": round(statistics.mean(sup_turns_per_rec), 3),
            "mean_sup_tokens_per_record": round(statistics.mean(sup_toks_per_rec), 2),
            "mean_thought_tokens_per_sup_turn": round(statistics.mean(thought_toks_per_sup_turn), 2),
            "mean_action_tokens_per_sup_turn": round(statistics.mean(action_toks_per_sup_turn), 2),
        },
        "by_data_origin": {
            k: {
                "samples": by_origin_samples[k],
                "sample_pct": pct(by_origin_samples[k], n_records),
                "sup_turns": by_origin_sup_turns[k],
                "sup_turn_pct": pct(by_origin_sup_turns[k], total_sup_turns),
                "sup_tokens": by_origin_sup_tokens[k],
                "sup_token_pct": pct(by_origin_sup_tokens[k], sup_total_toks),
            }
            for k in sorted(by_origin_samples.keys())
        },
        "by_config_bucket": {
            k: {
                "samples": by_config_samples[k],
                "sample_pct": pct(by_config_samples[k], n_records),
                "sup_turns": by_config_sup_turns[k],
                "sup_turn_pct": pct(by_config_sup_turns[k], total_sup_turns),
                "sup_tokens": by_config_sup_tokens[k],
                "sup_token_pct": pct(by_config_sup_tokens[k], sup_total_toks),
            }
            for k in sorted(by_config_samples.keys())
        },
        "by_macro_capability": {
            k: {
                "samples": by_cap_samples[k],
                "sample_pct": pct(by_cap_samples[k], n_records),
                "sup_turns": by_cap_sup_turns[k],
                "sup_turn_pct": pct(by_cap_sup_turns[k], total_sup_turns),
                "sup_tokens": by_cap_sup_tokens[k],
                "sup_token_pct": pct(by_cap_sup_tokens[k], sup_total_toks),
            }
            for k in sorted(by_cap_samples.keys())
        },
        "supervised_action_taxonomy": {
            k: {
                "count": v,
                "turn_pct": pct(v, total_sup_turns),
                "tokens": sup_action_tokens[k],
                "token_pct": pct(sup_action_tokens[k], sup_total_toks),
            }
            for k, v in sup_action_counts.most_common()
        },
        "masked_action_taxonomy": dict(masked_action_counts.most_common()),
        "product_detail_conditional_priors": {
            "total_sup_turns_on_product_detail": sum(pd_sup.values()),
            "option_selection": {"count": pd_opt, "pct_of_detail": pct(pd_opt, sum(pd_sup.values()))},
            "purchase_closure": {"count": pd_buy, "pct_of_detail": pct(pd_buy, sum(pd_sup.values())), "pct_of_non_opt": pct(pd_buy, pd_non_opt_total)},
            "exit_all_from_detail": {"count": pd_exit_all, "pct_of_detail": pct(pd_exit_all, sum(pd_sup.values())), "pct_of_non_opt": pct(pd_exit_all, pd_non_opt_total)},
            "exit_mismatched_to_list": pd_exit_mis_list,
            "exit_mismatched_to_search": pd_exit_mis_search,
            "exit_target_or_reasonable": pd_exit_target,
            "subpage_inspection_click": {"count": pd_subpage, "pct_of_detail": pct(pd_subpage, sum(pd_sup.values())), "pct_of_non_opt": pct(pd_subpage, pd_non_opt_total)},
            "buy_to_exit_ratio": round(pd_buy / pd_exit_all, 3) if pd_exit_all else None,
            "buy_to_nonbuy_nav_ratio": round(pd_buy / (pd_exit_all + pd_subpage), 3) if (pd_exit_all + pd_subpage) else None,
            "by_target_vs_nontarget_sup": {k: dict(v) for k, v in detail_target_vs_nontarget_sup.items()},
            "by_target_vs_nontarget_masked": {k: dict(v) for k, v in detail_target_vs_nontarget_masked.items()},
        },
        "search_price_noise_audit": {
            k: {
                **v,
                "all_regex_pct": pct(v["all_regex"], v["all_sup"]),
                "all_sem_pct": pct(v["all_sem"], v["all_sup"]),
                "init_regex_pct": pct(v["init_regex"], v["init_sup"]),
                "init_sem_pct": pct(v["init_sem"], v["init_sup"]),
                "rewrite_regex_pct": pct(v["rewrite_regex"], v["rewrite_sup"]),
                "rewrite_sem_pct": pct(v["rewrite_sem"], v["rewrite_sup"]),
            }
            for k, v in search_stats.items()
        },
        "behavior_chains": {
            "mutually_exclusive_chains": {k: {"count": v, "pct": pct(v, n_records)} for k, v in sorted(chain_counts.items())},
            "records_with_sup_buy": {"count": records_with_sup_buy, "pct": pct(records_with_sup_buy, n_records)},
            "records_without_sup_buy": {"count": records_without_sup_buy, "pct": pct(records_without_sup_buy, n_records)},
            "records_with_sup_exit": {"count": records_with_sup_exit, "pct": pct(records_with_sup_exit, n_records)},
            "records_with_sup_exit_and_buy": {"count": records_with_sup_exit_and_buy, "pct": pct(records_with_sup_exit_and_buy, n_records)},
            "records_with_sup_exit_no_buy": {"count": records_with_sup_exit_no_buy, "pct": pct(records_with_sup_exit_no_buy, n_records)},
            "records_with_sup_subpage": {"count": records_with_sup_subpage, "pct": pct(records_with_sup_subpage, n_records)},
            "records_with_sup_double_subpage": {"count": records_with_sup_double_subpage, "pct": pct(records_with_sup_double_subpage, n_records)},
            "records_with_sup_rewrite": {"count": records_with_sup_rewrite, "pct": pct(records_with_sup_rewrite, n_records)},
            "records_straight_4step_all_sup": {"count": records_straight_4step_all_sup, "pct": pct(records_straight_4step_all_sup, n_records)},
            "records_straight_direct_no_exit_all_sup": {"count": records_straight_direct_no_exit_all_sup, "pct": pct(records_straight_direct_no_exit_all_sup, n_records)},
        },
        "thought_lexical_priors": {
            "overall": {k: {"count": lexical_sup_hits[k], "pct_of_sup_turns": pct(lexical_sup_hits[k], total_sup_turns)} for k in LEXICAL_PATTERNS},
            "by_origin": {
                orig_k: {
                    k: {"count": lexical_by_origin[orig_k][k], "pct_of_origin_sup_turns": pct(lexical_by_origin[orig_k][k], sup_turns_by_origin_for_lex[orig_k])}
                    for k in LEXICAL_PATTERNS
                }
                for orig_k in sorted(sup_turns_by_origin_for_lex.keys())
            },
        },
        "masked_prefix_audit": {
            "records_with_any_masked_turn": masked_prefix_rec_count,
            "records_with_any_masked_turn_pct": pct(masked_prefix_rec_count, n_records),
            "masked_has_wrong_item_entry_recs": masked_has_wrong_item_entry,
            "masked_has_search_recs": masked_has_search,
            "masked_has_price_noise_search_recs": masked_has_price_noise_search,
            "masked_has_buy_now_recs": masked_has_buy_now,
            "masked_has_subpage_recs": masked_has_subpage,
            "top_masked_turn_reasons": dict(masked_reason_counts.most_common(20)),
        },
    }


def compute_model_exposure(profiles: dict[str, Any]) -> dict[str, Any]:
    """Compute WP-Retrospective.2.2 Three Ratios + Cumulative Exposure across all 6 trained models."""
    # Exact LR sums from optimizer_steps.jsonl & Phase I contract
    a4a_steps = read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4a/training/optimizer_steps.jsonl")
    m1_steps = read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4b/training/m1/optimizer_steps.jsonl")
    m2_steps = read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4b/training/m2/optimizer_steps.jsonl")

    sum_lr_a4a = sum(float(s["learning_rate"]) for s in a4a_steps)
    sum_lr_m1_31 = sum(float(s["learning_rate"]) for s in m1_steps[:31])
    sum_lr_m2_30 = sum(float(s["learning_rate"]) for s in m2_steps[:30])
    sum_lr_m1_final = sum(float(s["learning_rate"]) for s in m1_steps)
    sum_lr_m2_final = sum(float(s["learning_rate"]) for s in m2_steps)
    # Phase I E1: 336 steps, peak 1e-5 linear decay from step 1 to 336, warmup 0 -> mean lr ~ 5.015e-6, sum ~ 0.001685
    sum_lr_e1 = sum(1e-5 * (336 - i) / 336.0 for i in range(336))

    model_specs = [
        {
            "model_id": "E1_Phase1",
            "dataset_key": "Phase1-Frozen-2659",
            "init_from": "E0_Base",
            "epochs": 4.0,
            "steps": 336,
            "eff_bs": 32,
            "peak_lr": 1e-5,
            "sum_lr": round(sum_lr_e1, 7),
            "lora_delta_l2_from_init": 1.64,
            "cum_samples_actual": 2659 * 4,
            "cum_sup_tokens_actual": profiles["Phase1-Frozen-2659"]["turn_and_token_summary"]["supervised_total_tokens"] * 4,
            "notes": "Phase I 4 epochs on 2,659 V1 frozen trajectories; linear decay to 0",
        },
        {
            "model_id": "E1-A4a",
            "dataset_key": "Stage-A4a-View3-rev1",
            "init_from": "E1_Phase1",
            "epochs": 2.0,
            "steps": 30,
            "eff_bs": 8,
            "peak_lr": 1e-5,
            "sum_lr": round(sum_lr_a4a, 7),
            "lora_delta_l2_from_init": 0.3502,
            "cum_samples_actual": int(a4a_steps[-1]["cumulative_samples"]),
            "cum_sup_tokens_actual": int(a4a_steps[-1]["cumulative_supervised_tokens"]),
            "notes": "2 full epochs (2 tail batches of 7); TRL async offload (cos=0.392) active; full linear decay to 3.3e-7",
        },
        {
            "model_id": "M1-31",
            "dataset_key": "Stage-A4b-Primary-rev1",
            "init_from": "E1_Phase1",
            "epochs": 1.0,
            "steps": 31,
            "eff_bs": 8,
            "peak_lr": 2e-5,
            "sum_lr": round(sum_lr_m1_31, 7),
            "lora_delta_l2_from_init": 0.7848,
            "cum_samples_actual": int(m1_steps[30]["cumulative_samples"]),
            "cum_sup_tokens_actual": int(m1_steps[30]["cumulative_supervised_tokens"]),
            "notes": "Lossless save_on_cpu; Epoch 1 checkpoint of 93-step schedule; truncated at lr=1.432e-5 (52.3% of sum_lr)",
        },
        {
            "model_id": "M2-30",
            "dataset_key": "Stage-A4a-View3-rev1",
            "init_from": "E1_Phase1",
            "epochs": 2.0,
            "steps": 30,
            "eff_bs": 8,
            "peak_lr": 2e-5,
            "sum_lr": round(sum_lr_m2_30, 7),
            "lora_delta_l2_from_init": 0.7647,
            "cum_samples_actual": int(m2_steps[29]["cumulative_samples"]),
            "cum_sup_tokens_actual": int(m2_steps[29]["cumulative_supervised_tokens"]),
            "notes": "Lossless save_on_cpu; Epoch 2 checkpoint of 93-step schedule; truncated at lr=1.455e-5 (50.7% of sum_lr)",
        },
        {
            "model_id": "M1-Final",
            "dataset_key": "Stage-A4b-Primary-rev1",
            "init_from": "E1_Phase1",
            "epochs": 3.0,
            "steps": 93,
            "eff_bs": 8,
            "peak_lr": 2e-5,
            "sum_lr": round(sum_lr_m1_final, 7),
            "lora_delta_l2_from_init": 1.2784,
            "cum_samples_actual": int(m1_steps[-1]["cumulative_samples"]),
            "cum_sup_tokens_actual": int(m1_steps[-1]["cumulative_supervised_tokens"]),
            "notes": "Lossless save_on_cpu; 3 full epochs, zero tail batch (248=31*8); full linear decay",
        },
        {
            "model_id": "M2-Final",
            "dataset_key": "Stage-A4a-View3-rev1",
            "init_from": "E1_Phase1",
            "epochs": 6.2017,
            "steps": 93,
            "eff_bs": 8,
            "peak_lr": 2e-5,
            "sum_lr": round(sum_lr_m2_final, 7),
            "lora_delta_l2_from_init": 1.2960,
            "cum_samples_actual": int(m2_steps[-1]["cumulative_samples"]),
            "cum_sup_tokens_actual": int(m2_steps[-1]["cumulative_supervised_tokens"]),
            "notes": "Lossless save_on_cpu; 6.20 epochs (6 tail batches of 7 + 3 steps of ep7); each View3 sample seen 6-7x",
        },
    ]

    key_actions = [
        "purchase_closure",
        "option_selection",
        "list_initial_selection",
        "list_reselection_after_exit",
        "exit_mismatched_item_to_list",
        "exit_mismatched_item_to_search",
        "exit_target_or_reasonable_item",
        "subpage_inspection_click",
        "return_from_subpage_to_detail",
        "query_initial_search",
        "query_rewrite_effective",
        "list_back_to_search_for_rewrite",
    ]

    out_models = []
    for sp in model_specs:
        prof = profiles[sp["dataset_key"]]
        ep_mult = sp["cum_samples_actual"] / prof["n_records"]
        act_exp = {}
        for a in key_actions:
            c = prof["supervised_action_taxonomy"].get(a, {}).get("count", 0)
            t = prof["supervised_action_taxonomy"].get(a, {}).get("tokens", 0)
            act_exp[a] = {
                "per_epoch_turns": c,
                "cum_turn_exposures": round(c * ep_mult, 1),
                "per_epoch_tokens": t,
                "cum_token_exposures": round(t * ep_mult, 0),
                "turn_share_pct": prof["supervised_action_taxonomy"].get(a, {}).get("turn_pct", 0.0),
                "token_share_pct": prof["supervised_action_taxonomy"].get(a, {}).get("token_pct", 0.0),
            }
        # Also price-noise initial search exposure
        pn_init_sem = prof["search_price_noise_audit"]["ALL"]["init_sem"]
        pn_all_sem = prof["search_price_noise_audit"]["ALL"]["all_sem"]
        hist_pn_init = prof["search_price_noise_audit"].get("historical", {}).get("init_sem", 0)
        cap_exp = {}
        for ck, cv in prof["by_macro_capability"].items():
            cap_exp[ck] = {
                "unique_tasks": cv["samples"],
                "sample_share_pct": cv["sample_pct"],
                "sup_turn_share_pct": cv["sup_turn_pct"],
                "sup_token_share_pct": cv["sup_token_pct"],
                "cum_sample_exposures": round(cv["samples"] * ep_mult, 1),
                "cum_sup_turn_exposures": round(cv["sup_turns"] * ep_mult, 1),
                "cum_sup_token_exposures": round(cv["sup_tokens"] * ep_mult, 0),
                "avg_repetitions_per_unique_task": round(ep_mult, 2),
            }
        out_models.append({
            **sp,
            "avg_repetitions_per_unique_task": round(ep_mult, 3),
            "per_epoch_unique_tasks": prof["n_records"],
            "per_epoch_sup_turns": prof["turn_and_token_summary"]["supervised_turns"],
            "per_epoch_sup_tokens": prof["turn_and_token_summary"]["supervised_total_tokens"],
            "cum_sup_turns_est": round(prof["turn_and_token_summary"]["supervised_turns"] * ep_mult, 1),
            "price_noise_init_search_cum_exposures": round(pn_init_sem * ep_mult, 1),
            "price_noise_all_search_cum_exposures": round(pn_all_sem * ep_mult, 1),
            "hist_price_noise_init_cum_exposures": round(hist_pn_init * ep_mult, 1),
            "capability_exposure": cap_exp,
            "action_exposure": act_exp,
        })
    return {"models": out_models}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading Qwen3-8B tokenizer and Catalog-Fine features...")
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH), trust_remote_code=True)
    cat_feats = load_catalog_task_features(CATALOG_PATH)

    p1_sel = json.loads(PHASE1_SELECTION.read_text(encoding="utf-8"))
    p1_sel_meta = {str(e["accepted_id"]): e for e in (p1_sel.get("entries") or [])}

    print("Loading datasets...")
    p1_rows = read_jsonl(PHASE1_TRAIN_JSONL)
    a31_rows = load_selected_sft_v2(A31_POOL, A31_MANIFEST)
    a4a_rows = load_selected_sft_v2(A4A_POOL, A4A_MANIFEST)
    a4b_rows = load_selected_sft_v2(A4B_POOL, A4B_MANIFEST)

    datasets = [
        ("Phase1-Frozen-2659", p1_rows, True),
        ("Stage-A3.1-View3-Orig", a31_rows, False),
        ("Stage-A4a-View3-rev1", a4a_rows, False),
        ("Stage-A4b-Primary-rev1", a4b_rows, False),
    ]

    profiles: dict[str, Any] = {}
    for dname, drows, is_p1 in datasets:
        print(f"Profiling {dname} (N={len(drows)})...")
        profiles[dname] = analyze_dataset(dname, drows, is_p1, tokenizer, cat_feats, p1_sel_meta if is_p1 else None)

    (OUT_DIR / "training_datasets_profile.json").write_text(
        json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    exposure = compute_model_exposure(profiles)
    (OUT_DIR / "three_ratios_comparison.json").write_text(
        json.dumps(exposure, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Write flat CSV for three ratios comparison
    csv_rows = []
    for m in exposure["models"]:
        for ck, cv in m["capability_exposure"].items():
            csv_rows.append({
                "model_id": m["model_id"],
                "dataset_key": m["dataset_key"],
                "steps": m["steps"],
                "epochs": m["epochs"],
                "peak_lr": m["peak_lr"],
                "sum_lr": m["sum_lr"],
                "lora_delta_l2": m["lora_delta_l2_from_init"],
                "capability_group": ck,
                "unique_tasks": cv["unique_tasks"],
                "ratio1_sample_share_pct": cv["sample_share_pct"],
                "ratio2_sup_turn_share_pct": cv["sup_turn_share_pct"],
                "ratio2_sup_token_share_pct": cv["sup_token_share_pct"],
                "ratio3_avg_repetitions": cv["avg_repetitions_per_unique_task"],
                "ratio3_cum_sample_exposures": cv["cum_sample_exposures"],
                "ratio3_cum_sup_turn_exposures": cv["cum_sup_turn_exposures"],
                "ratio3_cum_sup_token_exposures": cv["cum_sup_token_exposures"],
            })
    with (OUT_DIR / "three_ratios_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Write behavior chains & conditional priors CSV/JSON
    chain_out = {}
    chain_csv_rows = []
    for dname, prof in profiles.items():
        chain_out[dname] = {
            "n_records": prof["n_records"],
            "supervised_turns": prof["turn_and_token_summary"]["supervised_turns"],
            "product_detail_conditional_priors": prof["product_detail_conditional_priors"],
            "behavior_chains": prof["behavior_chains"],
            "search_price_noise_audit": prof["search_price_noise_audit"],
            "thought_lexical_priors": prof["thought_lexical_priors"]["overall"],
        }
        pd_p = prof["product_detail_conditional_priors"]
        bc = prof["behavior_chains"]
        chain_csv_rows.append({
            "dataset": dname,
            "n_records": prof["n_records"],
            "sup_turns": prof["turn_and_token_summary"]["supervised_turns"],
            "sup_tokens": prof["turn_and_token_summary"]["supervised_total_tokens"],
            "thought_tok_pct": prof["turn_and_token_summary"]["thought_token_share_pct"],
            "action_tok_pct": prof["turn_and_token_summary"]["action_token_share_pct"],
            "recs_with_sup_buy_pct": bc["records_with_sup_buy"]["pct"],
            "recs_without_sup_buy_pct": bc["records_without_sup_buy"]["pct"],
            "recs_straight_4step_pct": bc["records_straight_4step_all_sup"]["pct"],
            "recs_with_sup_exit_pct": bc["records_with_sup_exit"]["pct"],
            "recs_with_sup_exit_no_buy_pct": bc["records_with_sup_exit_no_buy"]["pct"],
            "pd_buy_pct_of_non_opt": pd_p["purchase_closure"]["pct_of_non_opt"],
            "pd_exit_pct_of_non_opt": pd_p["exit_all_from_detail"]["pct_of_non_opt"],
            "pd_subpage_pct_of_non_opt": pd_p["subpage_inspection_click"]["pct_of_non_opt"],
            "buy_to_exit_ratio": pd_p["buy_to_exit_ratio"],
            "buy_to_nonbuy_nav_ratio": pd_p["buy_to_nonbuy_nav_ratio"],
            "init_search_sem_price_noise_pct": prof["search_price_noise_audit"]["ALL"]["init_sem_pct"],
            "thought_caution_mismatch_pct": prof["thought_lexical_priors"]["overall"]["caution_mismatch"]["pct_of_sup_turns"],
            "thought_exit_intent_pct": prof["thought_lexical_priors"]["overall"]["exit_intent"]["pct_of_sup_turns"],
            "thought_decisive_buy_pct": prof["thought_lexical_priors"]["overall"]["decisive_buy_intent"]["pct_of_sup_turns"],
        })
    (OUT_DIR / "behavior_chains_supervision.json").write_text(
        json.dumps(chain_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (OUT_DIR / "behavior_chains_supervision.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chain_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(chain_csv_rows)

    masked_audit = {dname: prof["masked_prefix_audit"] for dname, prof in profiles.items()}
    (OUT_DIR / "masked_vs_unmasked_context_audit.json").write_text(
        json.dumps(masked_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Print executive console table
    print("\n=== SUMMARY: PRODUCT-DETAIL NON-OPTION DECISION PRIOR & BEHAVIOR CHAINS ===")
    for row in chain_csv_rows:
        print(
            f"{row['dataset']:24s} | N={row['n_records']:4d} | SupT={row['sup_turns']:5d} | "
            f"RecBuy={row['recs_with_sup_buy_pct']:5.1f}% | NoBuyRec={row['recs_without_sup_buy_pct']:4.1f}% | "
            f"PD[Buy/Exit/Sub]={row['pd_buy_pct_of_non_opt']:5.1f}/{row['pd_exit_pct_of_non_opt']:4.1f}/{row['pd_subpage_pct_of_non_opt']:4.1f}% | "
            f"Buy:Exit={str(row['buy_to_exit_ratio']):>6s} | InitPN={row['init_search_sem_price_noise_pct']:5.1f}% | "
            f"Lex[Caut/Exit/Buy]={row['thought_caution_mismatch_pct']:4.1f}/{row['thought_exit_intent_pct']:4.1f}/{row['thought_decisive_buy_pct']:4.1f}%"
        )
    print("\nDone! Outputs written to", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
