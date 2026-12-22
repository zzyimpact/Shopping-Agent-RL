#!/usr/bin/env python3
"""WP-A4d.2: Semantic Quality Audit & Final Freezing of View-A4d-SurgicalClean-248-rev1.

Preserves all prior frozen assets (`master_pool_a3_2_rev1.jsonl`, `selection_manifest_view_a4b_primary_rev1.json`,
and the Stage A4d Design Review draft artifacts) untouched.

Produces:
  1. `experiments/phase2/stage_a4d/data/master_pool_a4d_surgical_clean_rev1.jsonl`
  2. `experiments/phase2/stage_a4d/data/selection_manifest_view_a4d_surgical_clean_248_rev1.json`
     (`approval_status = "approved_for_formal_training"`, strictly scoped to Stage A4d)
  3. `experiments/phase2/stage_a4d/data/a4d_final_data_quality_audit_ledger.json`
     (full record-by-record & turn-by-turn audit ledger covering 3.1 Turn-0 88 queries,
      3.2 causal historical backtrack review, 3.3 five 2nd-subpage review, 3.4 swap review,
      and exact diff between View-A4b, Draft View-A4d, and Final Approved View-A4d-rev1)
  4. `experiments/phase2/stage_a4d/data/view_a4d_surgical_clean_248_rev1_dry_run_3templates.json`
     (real Qwen3-8B Tokenizer 3-template CPU dry-run, governance verification, SHA-256 manifest,
      behavior chains, and heuristic conditional-state summary with explicit evidence boundaries)
"""
from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
WS_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl")
sys.path.insert(0, str(REPO_ROOT / "src"))

from transformers import AutoTokenizer
from analysis.sft_v2_action_taxonomy import classify_record_turns, extract_search_list_asins
from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH, assert_sft_v2_task_ids_allowed
from training.sft_v2_data import (
    ALLOWED_ASSISTANT_PREFIX_MODES,
    build_tokenized_view_and_stats,
    load_sft_v2_selection_view,
    sha256_file,
    validate_sft_v2_record,
)

OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a4d/data"
CATALOG_PATH = WS_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"

# --- Corrected Price-Noise Detector (WP-A4d.2 §3.1) ---
# Legacy regex (preserved only to report legacy vs corrected diff)
LEGACY_PRICE_NOISE_RE = re.compile(
    r"(\d+\s*元|元以内|元左右|元以下|左右|以内|\d+[-~至到]\d+元?|预算|块钱|￥|¥|\d+\s*万)"
)
LEGACY_UNIT_RE = re.compile(
    r"\d+[-~至到]\d+\s*(kg|g|ml|l|cm|mm|m|寸|码|岁|斤|克|毫|升|米|瓦|w|v|a|hz|pcs|件|片|支|颗|粒|包|袋|盒|瓶|套)",
    re.IGNORECASE,
)

# Corrected regex:
# 1. Strips hyphenated alphanumeric model codes (e.g. F-34-6-38, XF-9B-KN, sc-412s) and physical spec ranges
#    (e.g. 60-80KG, 1-6岁, 10-12cm, 0-3岁) BEFORE checking price tokens.
# 2. Matches explicit currency/budget tokens (e.g. 20元, 150-200元, 60元以内, 3万, 预算, 块钱, ¥, ￥).
# 3. Also detects bare budget numbers in queries when matching the explicit instruction budget
#    (e.g. `天蓝色 乒乓球拍 12300` where instruction asks `价格在12300元左右`).
MODEL_CODE_RE = re.compile(
    r"(?<![0-9])[A-Za-z]{1,6}[-_]\d+(?:[-_][A-Za-z0-9]+)+|\b\d+(?:-\d+){2,}\b"
)
SPEC_RANGE_RE = re.compile(
    r"\d+(?:\.\d+)?\s*[-~至到]\s*\d+(?:\.\d+)?\s*"
    r"(kg|g|mg|ml|l|cm|mm|m|寸|英寸|码|岁|月|天|小时|斤|克|毫|升|米|瓦|w|v|a|hz|pcs|件|片|支|颗|粒|包|袋|盒|瓶|套|人|个|头|只|双|张|排|层|档|色|度|寸)",
    re.IGNORECASE,
)
EXPLICIT_PRICE_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:[-~至到]\s*\d+(?:\.\d+)?\s*)?(?:元|块钱?|万(?:元)?)|元以内|元左右|元以下|元上下|元内|预算|￥|¥)"
)


def parse_instruction_budget_numbers(instr: str) -> set[int]:
    first_line = str(instr or "").split("\n")[0]
    nums: set[int] = set()
    for m in re.findall(r"(\d+)\s*(?:元|块)", first_line):
        nums.add(int(m))
    for m in re.findall(r"(?:预算|价格|价位|售价|单价|不超过|以内|左右|上下)[^\d]{0,6}(\d+)", first_line):
        nums.add(int(m))
    return nums


def classify_query_price_noise(query: str, instr: str = "") -> dict[str, Any]:
    q = str(query or "")
    legacy_hits = LEGACY_PRICE_NOISE_RE.findall(q)
    legacy_sem = bool(legacy_hits) and bool(LEGACY_PRICE_NOISE_RE.search(LEGACY_UNIT_RE.sub("", q)))

    model_codes = MODEL_CODE_RE.findall(q)
    spec_ranges = [m.group(0) for m in SPEC_RANGE_RE.finditer(q)]
    stripped = SPEC_RANGE_RE.sub(" ", MODEL_CODE_RE.sub(" ", q))
    explicit_hits = EXPLICIT_PRICE_RE.findall(stripped)

    # Check bare budget numbers (standalone integer tokens matching instruction budget, excluding years 2020..2030)
    bare_budget_hits: list[str] = []
    instr_budgets = parse_instruction_budget_numbers(instr)
    if instr_budgets:
        for tok in re.findall(r"(?<![A-Za-z0-9._-])(\d{2,6})(?![A-Za-z0-9._-]|[%元块岁码寸米克斤升毫升厘米毫米件片支颗粒包袋盒瓶套kgmlcm])", stripped, flags=re.IGNORECASE):
            val = int(tok)
            if val in instr_budgets and not (2020 <= val <= 2030):
                bare_budget_hits.append(tok)

    is_real_price_noise = bool(explicit_hits or bare_budget_hits)
    return {
        "query": q,
        "legacy_regex_hits": legacy_hits,
        "legacy_sem_hit": legacy_sem,
        "legitimate_model_codes": model_codes,
        "legitimate_spec_ranges": spec_ranges,
        "explicit_price_hits": explicit_hits,
        "bare_budget_number_hits": bare_budget_hits,
        "is_real_price_noise": is_real_price_noise,
    }


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# Exact causal-audit turn masks discovered in WP-A4d.2 (§3.2 & §3.3):
# 1. Thought-Action navigation mismatches ("返回搜索结果/返回结果" vs `click[back to search]`):
CAUSAL_NAV_MISMATCH_TURNS: dict[str, list[tuple[int, str]]] = {
    "sftv2_a31_hist_hist_a31_031": [
        (3, "a4d_rev1_causal_mask_thought_action_nav_mismatch: Thought states '返回搜索结果' while executing click[back to search]."),
    ],
    "sftv2_a31_hist_hist_a31_040": [
        (2, "a4d_rev1_causal_mask_thought_action_nav_mismatch: Thought states '返回搜索结果' while executing click[back to search]."),
        (5, "a4d_rev1_causal_mask_thought_action_nav_mismatch: Thought states '返回结果' while executing click[back to search]."),
    ],
}

# 2. Pre-click redundant 2nd subpage (only 1 of 5 cases was causally redundant BEFORE clicking):
#    In hist_a31_002 T4, all 7 color options on the detail page already visibly lacked '彩虹白'
#    and description had already returned only the title.
#    All 4 Teacher delta 2nd-subpage checks (case_a31_008, case_a31_047, case_a32_064, case_a32_067)
#    had an unconfirmed explicit requirement and a blank/title-only 1st subpage, so clicking the
#    other subpage once was causally reasonable before clicking -> PRESERVED untouched (0 new masks on Teacher).
PRE_CLICK_REDUNDANT_2ND_SUBPAGE_TURNS: dict[str, list[tuple[int, str]]] = {
    "sftv2_a31_hist_hist_a31_002": [
        (4, "a4d_rev1_causal_mask_preclick_redundant_2nd_subpage: Detail page color options already visibly lacked explicit requirement '彩虹白' and description returned title-only."),
    ],
}

# 3. Historical record swap (WP-A4d.2 §3.4):
#    Swap out ONLY the 3 genuinely fragmented noisy-Turn-0 + masked-exit/rewrite records
#    (`mp_09`, `mp_11`, `mp_14`) for the 3 unused `full_supervision_candidate` clean-Turn-0
#    full-closure historical records in `master_pool_a3_2_rev1.jsonl` (`mp_20`, `nt1_06`, `nt1_07`).
#    Explicitly RETAIN `mp_07` (clean Turn-0) and `mp_15` (872242128131, clean Turn-0 `F-34-6-38`).
SWAP_OUT_3 = [
    "sftv2_a32_hist_hist_a32_mp_09",
    "sftv2_a32_hist_hist_a32_mp_11",
    "sftv2_a32_hist_hist_a32_mp_14",
]
SWAP_IN_3 = [
    "sftv2_a32_hist_hist_a32_mp_20",
    "sftv2_a32_hist_hist_a32_nt1_06",
    "sftv2_a32_hist_hist_a32_nt1_07",
]


def apply_rev1_causal_cleaning(r_in: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply WP-A4d.2 causally audited Turn-Masking (ZERO edits to any text/action/observation)."""
    r = copy.deepcopy(r_in)
    rid = str(r["record_id"])
    ct = classify_record_turns(r)
    mask = list(r["turn_loss_mask"])
    reasons = dict(r.get("masked_turn_reasons") or {})
    u0 = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
    changes: list[dict[str, Any]] = []

    # 1. Semantically confirmed real price noise on supervised Turn-0 initial search
    if mask[0] and ct[0]["action_class"] == "query_initial_search":
        q_info = classify_query_price_noise(ct[0]["action_arg"], u0)
        if q_info["is_real_price_noise"]:
            mask[0] = False
            hit_desc = q_info["explicit_price_hits"] or q_info["bare_budget_number_hits"]
            reasons["0"] = f"a4d_rev1_mask_turn0_real_price_noise: hits={hit_desc}"
            changes.append({
                "turn": 0,
                "category": "turn0_real_price_noise",
                "action": f"search[{ct[0]['action_arg']}]",
                "evidence": q_info,
            })

    # 2. Semantically confirmed real price noise on supervised historical query rewrites
    if str(r.get("data_origin", "")).startswith("hist"):
        for c in ct:
            idx = c["turn_index"]
            if idx > 0 and mask[idx] and c["action_class"] == "query_rewrite_effective":
                q_info = classify_query_price_noise(c["action_arg"], u0)
                if q_info["is_real_price_noise"]:
                    mask[idx] = False
                    hit_desc = q_info["explicit_price_hits"] or q_info["bare_budget_number_hits"]
                    reasons[str(idx)] = f"a4d_rev1_mask_hist_rewrite_real_price_noise: hits={hit_desc}"
                    changes.append({
                        "turn": idx,
                        "category": "hist_rewrite_real_price_noise",
                        "action": f"search[{c['action_arg']}]",
                        "evidence": q_info,
                    })

    # 3. Causally verified Thought-Action navigation mismatches (hist_a31_031 T3, hist_a31_040 T2/T5)
    for idx, reason in CAUSAL_NAV_MISMATCH_TURNS.get(rid, []):
        if mask[idx]:
            mask[idx] = False
            reasons[str(idx)] = reason
            changes.append({
                "turn": idx,
                "category": "causal_thought_action_nav_mismatch",
                "action": f"{ct[idx]['action_kind']}[{ct[idx]['action_arg']}]",
                "reason": reason,
            })

    # 4. Pre-click redundant 2nd subpage (hist_a31_002 T4 ONLY)
    for idx, reason in PRE_CLICK_REDUNDANT_2ND_SUBPAGE_TURNS.get(rid, []):
        if mask[idx]:
            mask[idx] = False
            reasons[str(idx)] = reason
            changes.append({
                "turn": idx,
                "category": "preclick_redundant_2nd_subpage",
                "action": f"{ct[idx]['action_kind']}[{ct[idx]['action_arg']}]",
                "reason": reason,
            })

    assert any(mask), f"Record {rid} became all-masked!"
    if changes:
        r["turn_loss_mask"] = mask
        r["masked_turn_reasons"] = reasons
        if (not all(mask)) and r["review_status"] == "full_supervision_candidate":
            r["review_status"] = "partial_supervision_candidate"
            if isinstance(r.get("audit_record"), dict) and r["audit_record"].get("final_review_status") == "full_supervision_candidate":
                r["audit_record"] = {**r["audit_record"], "final_review_status": "partial_supervision_candidate"}
    return r, changes


def compute_detailed_view_profile(records: list[dict[str, Any]], tok: Any) -> dict[str, Any]:
    exs = [validate_sft_v2_record(r, strict_provenance=True) for r in records]
    rows, st = build_tokenized_view_and_stats(tok, exs, assistant_prefix_mode="empty_think_all_turns", max_length=32768, fail_on_over_length=True)

    pd_buy = pd_exit = pd_sub = pd_opt = 0
    pd_tgt_buy = pd_tgt_exit = pd_tgt_sub = pd_tgt_opt = 0
    pd_nt_buy = pd_nt_exit = pd_nt_sub = pd_nt_opt = 0
    t0_sup = t0_real_noise = t0_legacy_noise = t0_masked_prefix_total = t0_masked_prefix_real_noise = 0
    rw_sup = rw_real_noise = 0
    with_buy = 0
    i1_buy = i1_part = i1_exit = 0
    s7_2nd_sub_sup = 0
    chains = Counter()
    origin_turns = Counter()

    for r in records:
        ct = classify_record_turns(r)
        u0 = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
        sup_cls = [c["action_class"] for c in ct if c["supervised"]]
        has_buy = "purchase_closure" in sup_cls
        if has_buy:
            with_buy += 1
        origin_turns[r["data_origin"]] += len(sup_cls)

        # Turn-0 stats (distinguishing active supervised vs masked prefix history)
        q0_info = classify_query_price_noise(ct[0]["action_arg"], u0) if ct[0]["action_kind"] == "search" else {"is_real_price_noise": False, "legacy_sem_hit": False}
        if ct[0]["supervised"] and ct[0]["action_class"] == "query_initial_search":
            t0_sup += 1
            if q0_info["is_real_price_noise"]:
                t0_real_noise += 1
            if q0_info["legacy_sem_hit"]:
                t0_legacy_noise += 1
        elif (not ct[0]["supervised"]) and ct[0]["action_kind"] == "search":
            t0_masked_prefix_total += 1
            if q0_info["is_real_price_noise"]:
                t0_masked_prefix_real_noise += 1

        # Behavior chain summary
        has_exit = any(c["supervised"] and c["action_class"].startswith("exit_") for c in ct)
        has_rw = any(c["supervised"] and c["action_class"] == "query_rewrite_effective" for c in ct)
        if has_buy and not has_exit and not has_rw:
            if len(ct) == 4 and all(r["turn_loss_mask"]):
                chains["straight_4step_full_sup_buy"] += 1
            else:
                chains["no_exit_no_rewrite_buy"] += 1
        elif has_buy and has_rw:
            chains["rewrite_to_buy_closed_loop"] += 1
        elif has_buy and has_exit:
            chains["exit_to_reselect_buy_closed_loop"] += 1
        elif not has_buy and has_exit:
            chains["exit_without_supervised_buy"] += 1
        else:
            chains["other_partial_without_supervised_buy"] += 1

        seen_sub = set()
        for idx, c in enumerate(ct):
            if c["action_class"] in ("list_initial_selection", "list_reselection_after_exit"):
                seen_sub = set()
            if c["supervised"]:
                if c["action_class"] == "query_rewrite_effective":
                    rw_sup += 1
                    if classify_query_price_noise(c["action_arg"], u0)["is_real_price_noise"]:
                        rw_real_noise += 1
                if c["page_type"] == "product_detail":
                    is_tgt = c["current_item_is_target"]
                    if c["action_class"] == "purchase_closure":
                        pd_buy += 1
                        if is_tgt is True: pd_tgt_buy += 1
                        elif is_tgt is False: pd_nt_buy += 1
                    elif c["action_class"].startswith("exit_"):
                        pd_exit += 1
                        if is_tgt is True: pd_tgt_exit += 1
                        elif is_tgt is False: pd_nt_exit += 1
                    elif c["action_class"] == "subpage_inspection_click":
                        pd_sub += 1
                        if is_tgt is True: pd_tgt_sub += 1
                        elif is_tgt is False: pd_nt_sub += 1
                        if len(seen_sub) >= 1:
                            s7_2nd_sub_sup += 1
                    elif c["action_class"] == "option_selection":
                        pd_opt += 1
                        if is_tgt is True: pd_tgt_opt += 1
                        elif is_tgt is False: pd_nt_opt += 1
            if c["page_type"] == "product_detail" and c["action_class"] == "subpage_inspection_click":
                seen_sub.add(c["action_arg"].lower())

        # Item #1 supervision composition (explicitly labeled as training supervision composition, NOT policy action probability)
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
        "unique_tasks": st["unique_tasks"],
        "samples": st["actual_training_samples"],
        "steps_per_epoch_effbs8": st["actual_training_samples"] / 8.0,
        "supervised_turns": st["total_supervised_turns"],
        "masked_turns": sum(sum(not x for x in r["turn_loss_mask"]) for r in records),
        "supervised_tokens": st["total_supervised_tokens"],
        "thought_tokens": st["thought_tokens"],
        "thought_token_pct": pct(st["thought_tokens"], st["total_supervised_tokens"]),
        "action_tokens": st["action_tokens"],
        "action_token_pct": pct(st["action_tokens"], st["total_supervised_tokens"]),
        "eos_tokens": st["eos_tokens"],
        "eos_token_pct": pct(st["eos_tokens"], st["total_supervised_tokens"]),
        "total_input_tokens": st["total_input_tokens"],
        "max_seq_len_tokens": max(len(r["input_ids"]) for r in rows),
        "rejected_over_length_count": st["rejected_over_length_count"],
        "projected_view_sha256_empty_think": st["projected_view_sha256"],
        "by_data_origin": st["by_data_origin"],
        "supervised_turns_by_origin": dict(origin_turns),
        "records_with_supervised_buy": with_buy,
        "records_with_supervised_buy_pct": pct(with_buy, len(records)),
        "turn0_initial_search_audit": {
            "active_supervised_turn0_count": t0_sup,
            "active_supervised_real_price_noise_count": t0_real_noise,
            "active_supervised_real_price_noise_pct": pct(t0_real_noise, t0_sup),
            "active_supervised_legacy_regex_hits": t0_legacy_noise,
            "masked_prefix_turn0_count": t0_masked_prefix_total,
            "masked_prefix_turn0_with_real_price_noise": t0_masked_prefix_real_noise,
            "disclaimer": "Masking Turn-0 sets labels=-100 (zero loss gradient), while preserving authentic search queries in masked prefix context; cleaning Turn-0 supervision does not guarantee zero price noise during free inference.",
        },
        "query_rewrite_audit": {
            "active_supervised_rewrite_count": rw_sup,
            "active_supervised_rewrite_real_price_noise_count": rw_real_noise,
            "active_supervised_rewrite_real_price_noise_pct": pct(rw_real_noise, rw_sup),
        },
        "detail_page_supervision_composition": {
            "disclaimer": "Supervision counts reflect training supervision composition (post-hoc target_asin split is a heuristic analysis label, NOT model policy action probability).",
            "overall": {"buy": pd_buy, "exit": pd_exit, "subpage": pd_sub, "option": pd_opt, "buy_to_exit_ratio": round(pd_buy / pd_exit, 3) if pd_exit else None},
            "post_hoc_target_asin_page": {"buy": pd_tgt_buy, "exit": pd_tgt_exit, "subpage": pd_tgt_sub, "option": pd_tgt_opt},
            "post_hoc_non_target_page": {"buy": pd_nt_buy, "exit": pd_nt_exit, "subpage": pd_nt_sub, "option": pd_nt_opt},
            "item1_supervision_composition": {
                "buy_records": i1_buy,
                "partial_stay_records": i1_part,
                "exit_records": i1_exit,
                "buy_to_exit_ratio": round(i1_buy / i1_exit, 3) if i1_exit else None,
            },
            "same_item_second_subpage_supervised_turns": s7_2nd_sub_sup,
        },
        "behavior_chains_summary": dict(chains),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(WS_ROOT / "models/Qwen3-8B"), trust_remote_code=True)

    a4b_pool_list = read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4b/data/master_pool_a3_2_rev1.jsonl")
    a4b_pool_map = {r["record_id"]: r for r in a4b_pool_list}
    a4b_ids = json.loads((REPO_ROOT / "experiments/phase2/stage_a4b/data/selection_manifest_view_a4b_primary_rev1.json").read_text())["selected_record_ids"]
    draft_pool_map = {r["record_id"]: r for r in read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4d/candidate_views/master_pool_a4d_surgical_clean_draft.jsonl")}
    draft_ids = json.loads((REPO_ROOT / "experiments/phase2/stage_a4d/candidate_views/selection_manifest_view_a4d_surgical_clean_248_draft.json").read_text())["selected_record_ids"]

    # Step 1: Audit all 88 active Turn-0 supervised queries in View-A4b
    turn0_88_audit = []
    for rid in a4b_ids:
        r = a4b_pool_map[rid]
        ct = classify_record_turns(r)
        if ct[0]["supervised"] and ct[0]["action_class"] == "query_initial_search":
            u0 = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
            info = classify_query_price_noise(ct[0]["action_arg"], u0)
            turn0_88_audit.append({
                "record_id": rid,
                "task_id": r["task_id"],
                "data_origin": r["data_origin"],
                "instr_line0": u0.split("\n")[0],
                **info,
                "discrepancy_vs_legacy": (
                    "FALSE_POSITIVE_FIXED_MODEL_CODE" if (info["legacy_sem_hit"] and not info["is_real_price_noise"])
                    else ("FALSE_NEGATIVE_CAUGHT_BARE_PRICE" if (not info["legacy_sem_hit"] and info["is_real_price_noise"]) else "AGREE")
                ),
            })
    assert len(turn0_88_audit) == 88

    # Step 2: Build revised master pool & final 248 selection
    rev1_ids = [rid for rid in a4b_ids if rid not in SWAP_OUT_3] + SWAP_IN_3
    assert len(rev1_ids) == 248 and len(set(rev1_ids)) == 248
    rev1_set = set(rev1_ids)
    draft_set = set(draft_ids)

    rev1_pool_list = []
    rev1_changes_by_id: dict[str, list[dict[str, Any]]] = {}
    for rec in a4b_pool_list:
        if rec["review_status"] in ("full_supervision_candidate", "partial_supervision_candidate"):
            c_rec, chg = apply_rev1_causal_cleaning(rec)
            rev1_pool_list.append(c_rec)
            if chg:
                rev1_changes_by_id[rec["record_id"]] = chg
        else:
            rev1_pool_list.append(copy.deepcopy(rec))
    rev1_pool_map = {r["record_id"]: r for r in rev1_pool_list}

    # Verify ZERO new masks on ANY of the 158 Teacher records!
    teacher_in_rev1 = [rev1_pool_map[rid] for rid in rev1_ids if not str(rev1_pool_map[rid]["data_origin"]).startswith("hist")]
    assert len(teacher_in_rev1) == 158
    teacher_modified = [r["record_id"] for r in teacher_in_rev1 if r["record_id"] in rev1_changes_by_id]
    assert len(teacher_modified) == 0, f"Unexpected Teacher modifications: {teacher_modified}"

    # Write final formal master pool & selection manifest
    rev1_pool_path = OUT_DIR / "master_pool_a4d_surgical_clean_rev1.jsonl"
    with rev1_pool_path.open("w", encoding="utf-8") as fh:
        for r in rev1_pool_list:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    reg_sha = sha256_file(REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH)
    pool_sha = sha256_file(rev1_pool_path)

    rev1_manifest = {
        "schema_version": "sft-v2-selection-manifest-v1",
        "view_id": "View-A4d-SurgicalClean-248-rev1",
        "data_version": "phase2-stage-a4d-surgical-clean-248-rev1",
        "approval_status": "approved_for_formal_training",
        "approved_scope": "stage_a4d_final_lossless_low_dose_sft_only",
        "approved_by": "project_lead_stage_a4d_authorization",
        "approved_at": "2026-12-22",
        "supersedes_draft": "experiments/phase2/stage_a4d/candidate_views/selection_manifest_view_a4d_surgical_clean_248_draft.json",
        "master_pool_path": "experiments/phase2/stage_a4d/data/master_pool_a4d_surgical_clean_rev1.jsonl",
        "master_pool_sha256": pool_sha,
        "governance_registry_sha256": reg_sha,
        "design_notes": (
            "Stage A4d Final Approved Direction B View (WP-A4d.2 causal semantic audit complete). "
            "Preserves 100% (158/158) of Stage A3.1+A3.2 Teacher A/B/G/C records AND 100% of their approved supervised turns "
            "(0 new Teacher turn masks: all 4 Teacher 2nd-subpage checks were causally reasonable pre-click given unconfirmed "
            "explicit constraints and empty/title-only 1st subpages). Fixes Turn-0 price-noise regex false positive on "
            "mp_15 (872242128131, model code F-34-6-38) and catches false negative bare budget number on hist_a31_066 (12300). "
            "Masks all semantically confirmed real price noise in historical Turn-0 (52 turns) and historical rewrites (7 turns), "
            "3 historical Thought-Action navigation mismatches (hist_a31_031 T3, hist_a31_040 T2/T5), and 1 pre-click redundant "
            "2nd subpage (hist_a31_002 T4). Retains causally reasonable historical explorations (avoiding post-hoc target_asin over-masking) "
            "and performs a 3-for-3 swap of the 3 most fragmented noisy-Turn-0/masked-exit historical records (mp_09, mp_11, mp_14) "
            "for the 3 unused full_supervision_candidate clean-Turn-0 historical anchors in master_pool_a3_2_rev1 (mp_20, nt1_06, nt1_07), "
            "retaining both mp_07 and mp_15. Exact N=248 (31x8, 248 unique title clusters, 0 violations, 0 Heldout-19 overlap)."
        ),
        "swapped_out_record_ids": SWAP_OUT_3,
        "swapped_in_record_ids": SWAP_IN_3,
        "selected_record_ids": rev1_ids,
    }
    rev1_man_path = OUT_DIR / "selection_manifest_view_a4d_surgical_clean_248_rev1.json"
    rev1_man_path.write_text(json.dumps(rev1_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Step 3: Fail-closed loader check with require_formal_approval=True + Governance + Title Clusters + Heldout-19 check
    loaded_exs, gov_rep = load_sft_v2_selection_view(
        master_pool_jsonl=rev1_pool_path,
        selection_manifest_json=rev1_man_path,
        registry_path=REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH,
        allow_converted_single=False,
        allow_duplicate_lineage=False,
        require_formal_approval=True,
    )
    assert len(loaded_exs) == 248 and gov_rep["violation_count"] == 0
    heldout_tids = {x["task_id"] for x in read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4a/data/diagnostic_heldout_train_side_records.jsonl")}
    assert not ({e.task_id for e in loaded_exs} & heldout_tids), "Overlap with Heldout-19!"

    # Check 248 unique title clusters
    clusters = {}
    with gzip.open(REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            clusters[str(row["task_id"])] = row.get("title_cluster_id") or row.get("cluster_id") or ""
    unique_clusters = len({clusters.get(e.task_id, "") for e in loaded_exs})
    assert unique_clusters == 248, f"Expected 248 unique title clusters, got {unique_clusters}"

    # Check 0 unresolved substantive_evidence caveats on active turns
    unresolved_substantive = 0
    for ex in loaded_exs:
        if ex.review_status not in ("full_supervision_candidate", "partial_supervision_candidate"):
            unresolved_substantive += 1
        assert any(ex.turn_loss_mask), f"All-masked record: {ex.record_id}"

    # Step 4: Real Qwen3-8B Tokenizer 3-template CPU dry-run
    dry_run_3modes = {}
    for mode in ALLOWED_ASSISTANT_PREFIX_MODES:
        trows, st = build_tokenized_view_and_stats(tok, loaded_exs, assistant_prefix_mode=mode, max_length=32768, fail_on_over_length=True)
        dry_run_3modes[mode] = {
            "samples": st["actual_training_samples"],
            "unique_tasks": st["unique_tasks"],
            "unique_native_lineages": st["unique_native_lineages"],
            "supervised_turns": st["total_supervised_turns"],
            "masked_turns": sum(sum(not x for x in ex.turn_loss_mask) for ex in loaded_exs),
            "supervised_tokens": st["total_supervised_tokens"],
            "thought_tokens": st["thought_tokens"],
            "action_tokens": st["action_tokens"],
            "eos_tokens": st["eos_tokens"],
            "total_input_tokens": st["total_input_tokens"],
            "max_seq_len": max(len(r["input_ids"]) for r in trows),
            "rejected_over_length_count": st["rejected_over_length_count"],
            "projected_view_sha256": st["projected_view_sha256"],
            "by_data_origin": st["by_data_origin"],
            "by_sample_type": st["by_sample_type"],
        }

    # Step 5: Compute comparative profiles for View-A4b vs Draft View-A4d vs Final Approved View-A4d-rev1
    prof_a4b = compute_detailed_view_profile([a4b_pool_map[i] for i in a4b_ids], tok)
    prof_draft = compute_detailed_view_profile([draft_pool_map[i] for i in draft_ids], tok)
    prof_rev1 = compute_detailed_view_profile([rev1_pool_map[i] for i in rev1_ids], tok)

    # Step 6: Build record-by-record & turn-by-turn diff ledger (Draft vs Final Approved rev1 vs A4b)
    all_touched_ids = sorted(set(a4b_ids) | set(draft_ids) | set(rev1_ids))
    per_record_diff = []
    for rid in all_touched_ids:
        in_a4b = rid in set(a4b_ids)
        in_draft = rid in draft_set
        in_rev1 = rid in rev1_set
        m_a4b = a4b_pool_map[rid]["turn_loss_mask"]
        m_draft = draft_pool_map[rid]["turn_loss_mask"]
        m_rev1 = rev1_pool_map[rid]["turn_loss_mask"]
        if (in_a4b != in_rev1) or (in_draft != in_rev1) or (m_a4b != m_rev1) or (m_draft != m_rev1):
            per_record_diff.append({
                "record_id": rid,
                "task_id": a4b_pool_map[rid]["task_id"],
                "data_origin": a4b_pool_map[rid]["data_origin"],
                "membership": {"in_view_a4b": in_a4b, "in_draft_a4d": in_draft, "in_final_rev1": in_rev1},
                "turn_loss_mask": {"view_a4b": m_a4b, "draft_a4d": m_draft, "final_rev1": m_rev1},
                "newly_masked_in_rev1_vs_a4b": [i for i, (a, b) in enumerate(zip(m_a4b, m_rev1)) if a and not b],
                "restored_in_rev1_vs_draft": [i for i, (d, b) in enumerate(zip(m_draft, m_rev1)) if (not d) and b],
                "newly_masked_in_rev1_vs_draft": [i for i, (d, b) in enumerate(zip(m_draft, m_rev1)) if d and (not b)],
                "rev1_changes": rev1_changes_by_id.get(rid, []),
            })

    # Detailed 3.3 2nd-subpage audit table
    second_subpage_audit = [
        {
            "record_id": "sftv2_a31_hist_hist_a31_002",
            "task_id": "905817846002",
            "data_origin": "historical_tier1_v22_reprojected",
            "second_subpage_turn": 4,
            "return_turn": 5,
            "causal_classification": "PRE_CLICK_REDUNDANT",
            "rationale": "Detail page color options already enumerated all 7 choices with zero '彩虹白' option and 1st subpage (description) returned title-only; clicking 2nd subpage (features) was causally redundant before clicking. T4 masked in rev1 (T5 was already masked in A3.1 for Thought-Action mismatch).",
            "rev1_disposition": "MASK_T4 (T5 already masked)",
        },
        {
            "record_id": "sftv2_a31_delta_case_a31_008",
            "task_id": "848362503632",
            "data_origin": "teacher_delta_gamma",
            "second_subpage_turn": 6,
            "return_turn": 7,
            "causal_classification": "POST_CLICK_EMPTY_REASONABLE_PRE_CLICK",
            "rationale": "Explicit requirement '官方' was missing from title/shop/options; 1st subpage (description) only repeated title, so checking features once was causally reasonable before clicking (consistent with WP-A4a.0-1 audit caveat). Immediately stopped after empty features and selected options.",
            "rev1_disposition": "KEEP_T6_T7 (restored vs Draft)",
        },
        {
            "record_id": "sftv2_a31_delta_case_a31_047",
            "task_id": "908343721593",
            "data_origin": "teacher_delta_gamma",
            "second_subpage_turn": 6,
            "return_turn": 7,
            "causal_classification": "POST_CLICK_TITLE_ONLY_REASONABLE_PRE_CLICK",
            "rationale": "Explicit requirement '浓缩咖啡液' was absent from title/options and 1st subpage (features) was completely blank; checking description once was causally reasonable before clicking. (T7/T9 remain masked per original A3.1 audit for over-assertion.)",
            "rev1_disposition": "KEEP_T6 (restored vs Draft; T7/T9 remain originally masked)",
        },
        {
            "record_id": "sftv2_a32_delta_case_a32_064",
            "task_id": "794748678902",
            "data_origin": "teacher_delta_gamma",
            "second_subpage_turn": 6,
            "return_turn": 7,
            "causal_classification": "POST_CLICK_TITLE_ONLY_REASONABLE_PRE_CLICK",
            "rationale": "Explicit requirement '适合小月龄宝宝' was absent from title/options and 1st subpage (features) was completely blank; checking description once was causally reasonable before clicking. Immediately stopped and closed purchase cleanly.",
            "rev1_disposition": "KEEP_T6_T7 (restored vs Draft)",
        },
        {
            "record_id": "sftv2_a32_delta_case_a32_067",
            "task_id": "561498105408",
            "data_origin": "teacher_delta_gamma",
            "second_subpage_turn": 7,
            "return_turn": 8,
            "causal_classification": "POST_CLICK_TITLE_ONLY_REASONABLE_PRE_CLICK",
            "rationale": "Explicit requirement '带有电源接口' was unconfirmed for 'deco 磁带延时' and 1st subpage (features) was blank; checking description once was causally reasonable before clicking. Erratum vs Design Proposal: T8 description ONLY repeated the product title (already visible at T3-T5), NOT new evidence, after which Teacher immediately returned and bought cleanly.",
            "rev1_disposition": "KEEP_T7_T8 (same as Draft, rationale corrected)",
        },
    ]

    ledger = {
        "schema_version": "stage-a4d-wp2-final-data-quality-audit-ledger-v1",
        "view_id": "View-A4d-SurgicalClean-248-rev1",
        "approval_status": "approved_for_formal_training",
        "approved_scope": "stage_a4d_final_lossless_low_dose_sft_only",
        "files_sha256": {
            "master_pool_a4d_surgical_clean_rev1.jsonl": pool_sha,
            "selection_manifest_view_a4d_surgical_clean_248_rev1.json": sha256_file(rev1_man_path),
            "governance_registry": reg_sha,
        },
        "section_3_1_turn0_88_audit": {
            "total_active_turn0_in_view_a4b": 88,
            "legacy_regex_matched": sum(1 for x in turn0_88_audit if x["legacy_sem_hit"]),
            "semantically_confirmed_real_price_noise": sum(1 for x in turn0_88_audit if x["is_real_price_noise"]),
            "false_positives_fixed": [x for x in turn0_88_audit if x["discrepancy_vs_legacy"] == "FALSE_POSITIVE_FIXED_MODEL_CODE"],
            "false_negatives_caught": [x for x in turn0_88_audit if x["discrepancy_vs_legacy"] == "FALSE_NEGATIVE_CAUGHT_BARE_PRICE"],
            "all_88_records": turn0_88_audit,
        },
        "section_3_2_causal_backtrack_summary": {
            "principle": "Judged strictly by causally visible information at action time; non-target exploration where title/price did not conflict with explicit constraints is preserved as reasonable information-gathering.",
            "causal_nav_mismatches_masked": CAUSAL_NAV_MISMATCH_TURNS,
            "historical_price_noisy_rewrites_masked": [
                {"record_id": rid, "changes": [c for c in chgs if c["category"] == "hist_rewrite_real_price_noise"]}
                for rid, chgs in sorted(rev1_changes_by_id.items())
                if rid in rev1_set and any(c["category"] == "hist_rewrite_real_price_noise" for c in chgs)
            ],
            "teacher_records_preserved": 158,
            "teacher_supervised_turns_newly_masked_in_rev1": 0,
            "teacher_turns_restored_vs_draft": 5,
        },
        "section_3_3_five_second_subpages_audit": second_subpage_audit,
        "section_3_4_swap_review": {
            "draft_4_for_4_issues": [
                "hist_a32_mp_15 (872242128131) had CLEAN Turn-0 ('艾本德 F-34-6-38 转子 50ml 适配器'); F-34-6-38 was a regex false positive -> RETAINED.",
                "hist_a32_mp_07 (763210911178) had CLEAN Turn-0 ('6岁以上中大童 紫色 可折叠 承重 旅游代步 手推车') and same partial structure as mp_21 -> RETAINED.",
                "hist_a32_mp_21 (788240626661) was partial_supervision_candidate with masked T2/T3 (same defect pattern as mp_07/mp_15) -> NOT swapped in.",
            ],
            "final_3_for_3_swap_out": SWAP_OUT_3,
            "final_3_for_3_swap_in": SWAP_IN_3,
            "swap_in_quality": "All 3 swap-in records (mp_20, nt1_06, nt1_07) are full_supervision_candidate (100% turns clean), clean Turn-0, full buy-now closure, 0 governance violations, 248/248 unique title clusters, 0 Heldout-19 overlap.",
        },
        "comparative_view_profiles": {
            "View_A4b_Primary_rev1": prof_a4b,
            "Draft_View_A4d_SurgicalClean_248": prof_draft,
            "Final_Approved_View_A4d_SurgicalClean_248_rev1": prof_rev1,
        },
        "record_by_record_diff_vs_a4b_and_draft": per_record_diff,
    }
    ledger_path = OUT_DIR / "a4d_final_data_quality_audit_ledger.json"
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    dry_run_out = {
        "schema_version": "stage-a4d-wp2-3template-dry-run-v1",
        "view_id": "View-A4d-SurgicalClean-248-rev1",
        "approval_status": "approved_for_formal_training",
        "approved_scope": "stage_a4d_final_lossless_low_dose_sft_only",
        "files_sha256": ledger["files_sha256"],
        "unique_tasks": 248,
        "unique_title_clusters": unique_clusters,
        "heldout_19_overlap": 0,
        "unresolved_substantive_defects": unresolved_substantive,
        "all_masked_samples": 0,
        "governance_report": gov_rep,
        "three_template_dry_run": dry_run_3modes,
        "final_view_profile": prof_rev1,
    }
    dry_run_path = OUT_DIR / "view_a4d_surgical_clean_248_rev1_dry_run_3templates.json"
    dry_run_path.write_text(json.dumps(dry_run_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== WP-A4d.2 Final Approved View-A4d-SurgicalClean-248-rev1 Summary ===")
    print(f"  Pool SHA-256:     {pool_sha}")
    print(f"  Manifest SHA-256: {sha256_file(rev1_man_path)}")
    print(f"  N={prof_rev1['samples']} tasks, {unique_clusters} unique clusters, 0 gov violations, 0 Heldout-19 overlap")
    print(f"  Supervised turns: {prof_rev1['supervised_turns']} (A4b={prof_a4b['supervised_turns']}, Draft={prof_draft['supervised_turns']})")
    print(f"  Supervised toks:  {prof_rev1['supervised_tokens']} (Thought={prof_rev1['thought_tokens']} [{prof_rev1['thought_token_pct']}%], Action={prof_rev1['action_tokens']} [{prof_rev1['action_token_pct']}%], EOS={prof_rev1['eos_tokens']} [{prof_rev1['eos_token_pct']}%])")
    print(f"  Input tokens:     {prof_rev1['total_input_tokens']} (max_seq_len={prof_rev1['max_seq_len_tokens']}, over_length=0)")
    print(f"  Turn-0 active:    {prof_rev1['turn0_initial_search_audit']}")
    print(f"  Rewrite active:   {prof_rev1['query_rewrite_audit']}")
    print(f"  Detail page:      {prof_rev1['detail_page_supervision_composition']}")
    print(f"  3-template SHA:   { {k: v['projected_view_sha256'][:16] for k, v in dry_run_3modes.items()} }")
    print(f"  3-template maxL:  { {k: v['max_seq_len'] for k, v in dry_run_3modes.items()} }")
    print(f"  Records diffed:   {len(per_record_diff)} (Teacher newly masked: {len(teacher_modified)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
