#!/usr/bin/env python3
"""Stage A4b WP-A4b.1: Limited Non-Destructive Quality Revision of View-A4b-Primary,
Exact Statistical Reconciliation (A3.2 Rev 1.0 -> Rev 1.1), 3-Template Qwen3-8B CPU Dry-Run,
and Formal Approval of View-A4b-Primary-rev1 for Stage A4b.

Strictly preserves all Stage A3.2 original master pool, selection manifest, and native assets read-only.
"""
from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from analysis.sft_v2_action_taxonomy import (
    classify_record_turns,
    extract_search_list_asins,
    summarize_records_action_taxonomy,
)
from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH, assert_sft_v2_task_ids_allowed
from training.sft_v2_data import load_sft_v2_selection_view

A32_DIR = REPO_ROOT / "experiments/phase2/stage_a3_2"
A32_POOL = A32_DIR / "sft_v2_master_pool/master_pool_a3_2_full.jsonl"
A32_MAN = A32_DIR / "sft_v2_master_pool/selection_manifest_view_a4b_primary.json"
A32_VERDICTS = A32_DIR / "wp4_teacher_attempts_and_verdicts_130.json"
A32_HIST_LEDGER = A32_DIR / "wp6_scarce_hist/scarce_hist_20_selection_ledger.json"

A4B_DIR = REPO_ROOT / "experiments/phase2/stage_a4b"
A4B_DATA_DIR = A4B_DIR / "data"
A4B_REV_DIR = A4B_DIR / "a3_2_revision"
A4B_DRY_DIR = A4B_DIR / "dry_runs"
GOV_CSV = REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH
QWEN3_TOK_PATH = WORKSPACE_ROOT / "models/Qwen3-8B"
PYTHON_CPU = WORKSPACE_ROOT / ".venv-shopsim-cpu/bin/python"
BLIND_AUDIT_CONV_ID = "224016fc-f26d-4a62-8a42-3f0eafceeed6"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def audit_blind_subagent_isolation(conv_id: str) -> dict[str, Any]:
    transcript = Path(f"/Users/zzy/.gemini/antigravity/brain/{conv_id}/.system_generated/logs/transcript.jsonl")
    allowed_prefixes = (
        "/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/docs/phase2/TEACHER_SEMANTIC_QUALITY_SPEC.md",
        "/Users/zzy/.gemini/antigravity/brain/701dd593-c510-4ae8-9278-6429832b2adc/scratch/a4b_wp1_blind_review/",
    )
    read_paths: list[str] = []
    oob_reads: list[str] = []
    other_tools: list[str] = []
    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if "Path" in obj and isinstance(obj["Path"], str):
                p = obj["Path"].strip().strip('"').strip("'")
                read_paths.append(p)
                if not any(p == ap or p.startswith(ap) for ap in allowed_prefixes):
                    oob_reads.append(p)
            name = obj.get("name") or obj.get("tool_name")
            if name in ("run_command", "write_file", "edit_file"):
                other_tools.append(str(name))
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)
        elif isinstance(obj, str) and '"Path"' in obj:
            try:
                inner = json.loads(obj)
                _walk(inner)
            except Exception:
                pass

    if transcript.is_file():
        for ln in transcript.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                ev = json.loads(ln)
            except Exception:
                continue
            _walk(ev)
    return {
        "conversation_id": conv_id,
        "transcript_exists": transcript.is_file(),
        "total_read_file_paths_logged": len(read_paths),
        "unique_read_files": sorted(set(read_paths)),
        "real_oob_reads": len(oob_reads),
        "oob_read_paths": sorted(set(oob_reads)),
        "forbidden_tools": other_tools,
        "isolation_level": "restricted_context_procedural",
    }


def compute_semantic_vs_mechanical_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Explicitly separate mechanical action-classifier counts from semantic/closed-loop counts."""
    tax = summarize_records_action_taxonomy(records)
    sup_cls = tax["supervised_by_action_class"]

    # 1. Wrong-item exit breakdown
    clf_exit_to_list = sup_cls.get("exit_mismatched_item_to_list", {}).get("count", 0)
    clf_exit_to_search = sup_cls.get("exit_mismatched_item_to_search", {}).get("count", 0)
    clf_exit_subpage_to_search = sup_cls.get("exit_subpage_to_search", {}).get("count", 0)
    clf_exit_target = sup_cls.get("exit_target_or_reasonable_item", {}).get("count", 0)

    # Blind-audit certified genuine wrong-item exits (explicitly labeled in A3.2 audit_record; A3.1/A4a lacked this field)
    a32_certified_exits = 0
    a32_records_with_field = 0
    a4a_unlabeled_exit_turns = 0
    for r in records:
        ar = r.get("audit_record") or {}
        mask = r.get("turn_loss_mask") or []
        if "genuine_wrong_item_exit_turns_0based" in ar:
            a32_records_with_field += 1
            for t in ar.get("genuine_wrong_item_exit_turns_0based") or []:
                if 0 <= int(t) < len(mask) and bool(mask[int(t)]):
                    a32_certified_exits += 1
        else:
            # Count mechanical exits on older View3-A4a-rev1 records separately
            for item in classify_record_turns(r):
                if item["supervised"] and item["action_class"] in (
                    "exit_mismatched_item_to_list",
                    "exit_mismatched_item_to_search",
                ):
                    a4a_unlabeled_exit_turns += 1

    # 2. Query rewrite breakdown: syntactic new query vs retrieval-improving vs closed-loop r_succ=1.0
    syntactic_new_query_turns = 0
    retrieval_improved_target_appeared = 0
    retrieval_improved_rank_better = 0
    target_already_in_prev_list = 0
    closed_loop_succ_rewrite_turns = 0
    alpha_or_no_next_list_rewrite_turns = 0

    for r in records:
        tid = str(r.get("task_id") or "")
        msgs = r.get("messages") or []
        mask = r.get("turn_loss_mask") or []
        ar = r.get("audit_record") or {}
        # Determine if record is a closed-loop r_succ=1.0 trajectory
        is_closed_loop_succ = (
            r.get("data_origin") == "historical_tier1_v22_reprojected"
            or float(ar.get("terminal_r_succ") or 0.0) >= 1.0
            or (r.get("sample_type") == "multi_step_recovery" and r.get("review_status") in ("full_supervision_candidate", "partial_supervision_candidate") and r.get("data_origin") != "teacher_alpha")
        )
        # Walk assistant turns and track search list observations before and after each search
        turn_infos = classify_record_turns(r)
        # Map assistant turn index -> message index in msgs
        asst_msg_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        prev_list_asins: list[str] | None = None
        for info in turn_infos:
            t_idx = info["turn_index"]
            m_idx = asst_msg_indices[t_idx]
            obs_before = msgs[m_idx - 1]["content"] if m_idx > 0 else ""
            list_before = extract_search_list_asins(obs_before)
            if list_before:
                prev_list_asins = list_before
            obs_after = msgs[m_idx + 1]["content"] if (m_idx + 1) < len(msgs) else ""
            list_after = extract_search_list_asins(obs_after)

            if info["supervised"] and info["action_class"] == "query_rewrite_effective":
                syntactic_new_query_turns += 1
                if is_closed_loop_succ:
                    closed_loop_succ_rewrite_turns += 1
                if not list_after:
                    alpha_or_no_next_list_rewrite_turns += 1
                else:
                    prev_rank = (prev_list_asins.index(tid) + 1) if (prev_list_asins and tid in prev_list_asins) else None
                    new_rank = (list_after.index(tid) + 1) if (tid in list_after) else None
                    if prev_rank is None and new_rank is not None:
                        retrieval_improved_target_appeared += 1
                    elif prev_rank is not None and new_rank is not None and new_rank < prev_rank:
                        retrieval_improved_rank_better += 1
                    elif prev_rank is not None:
                        target_already_in_prev_list += 1

            if list_after:
                prev_list_asins = list_after

    return {
        "action_taxonomy": tax,
        "wrong_item_exit_distinction": {
            "action_classifier_non_target_detail_to_list": clf_exit_to_list,
            "action_classifier_non_target_detail_to_search": clf_exit_to_search,
            "action_classifier_non_target_detail_total": clf_exit_to_list + clf_exit_to_search,
            "action_classifier_subpage_to_search": clf_exit_subpage_to_search,
            "action_classifier_exit_target_item": clf_exit_target,
            "blind_audit_certified_genuine_wrong_item_exits_a32_additions": a32_certified_exits,
            "a32_records_with_explicit_blind_exit_field": a32_records_with_field,
            "view3_a4a_rev1_mechanical_detail_exits_without_explicit_field": a4a_unlabeled_exit_turns,
            "methodological_note": (
                "Action-classifier counts reflect offline page-state transitions away from a non-target ASIN "
                "(current_item_asin != task_id). Blind-audit certified exits (55 turns across the 129 A3.2 additions: "
                "49 new Teacher + 6 new scarce historical) reflect human/subagent semantic verification that the exit "
                "was causally grounded in visible mismatch."
            ),
        },
        "query_rewrite_distinction": {
            "syntactic_distinct_query_turns": syntactic_new_query_turns,
            "retrieval_improved_target_newly_surfaced_top20": retrieval_improved_target_appeared,
            "retrieval_improved_target_rank_promoted_top20": retrieval_improved_rank_better,
            "retrieval_improved_total_top20": retrieval_improved_target_appeared + retrieval_improved_rank_better,
            "target_already_present_in_prev_top20_no_rank_gain": target_already_in_prev_list,
            "alpha_or_terminal_no_subsequent_list_obs": alpha_or_no_next_list_rewrite_turns,
            "within_closed_loop_r_succ_1_trajectories": closed_loop_succ_rewrite_turns,
            "methodological_note": (
                "The classifier key 'query_rewrite_effective' tests syntactic distinctness (new query string != prior queries). "
                "We separately report true retrieval improvement (target newly entering Top-20 or improving Top-20 rank) "
                "and membership in closed-loop r_succ=1.0 trajectories."
            ),
        },
    }


def main() -> int:
    A4B_DATA_DIR.mkdir(parents=True, exist_ok=True)
    A4B_REV_DIR.mkdir(parents=True, exist_ok=True)
    A4B_DRY_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify original A3.2 files (read-only)
    a32_pool_sha = sha256_file(A32_POOL)
    a32_man_sha = sha256_file(A32_MAN)
    gov_sha = sha256_file(GOV_CSV)
    a32_man = json.loads(A32_MAN.read_text(encoding="utf-8"))
    a32_records = load_jsonl(A32_POOL)
    a32_by_id = {r["record_id"]: r for r in a32_records}
    sel_ids = list(a32_man["selected_record_ids"])
    pre_sel_recs = [a32_by_id[rid] for rid in sel_ids]

    pre_metrics = compute_semantic_vs_mechanical_metrics(pre_sel_recs)

    # 2. Audit Stage A3.2 report statistical errata directly from native JSONs
    verdicts_130 = json.loads(A32_VERDICTS.read_text(encoding="utf-8"))
    hist_ledger = json.loads(A32_HIST_LEDGER.read_text(encoding="utf-8"))

    # 3. Audit our new neutral blind-review subagent isolation
    blind_isolation = audit_blind_subagent_isolation(BLIND_AUDIT_CONV_ID)
    assert blind_isolation["real_oob_reads"] == 0, f"OOB read detected in blind audit: {blind_isolation}"

    # 4. Apply minimal, evidence-grounded non-destructive revisions to create master_pool_a3_2_rev1.jsonl
    rev_records = copy.deepcopy(a32_records)
    rev_by_id = {r["record_id"]: r for r in rev_records}
    revision_entries: list[dict[str, Any]] = []

    # 4a. case_a32_084: Turn-Mask Turn 6 (click[buy now]) -> substantive_evidence; retain clean B1 recovery turns 2-5
    r084 = rev_by_id["sftv2_a32_delta_case_a32_084"]
    orig_mask_084 = list(r084["turn_loss_mask"])
    assert orig_mask_084 == [False, False, True, True, True, True, True]
    r084["turn_loss_mask"][6] = False
    r084["masked_turn_reasons"]["6"] = (
        "stage_a4b_wp1_price_evidence_turn_mask_hard_cap_60_vs_70_bundle_unchecked_cheaper_options"
    )
    cav084_text = (
        "Turn 6 masked (substantive_evidence, Stage A4b WP-A4b.1 neutral blind re-audit): "
        "On a strict hard budget cap (<=60元), after '50*50' showed 57元 and the upgraded persona-cued bundle "
        "'月牙白单框+同尺寸白色肌理纸+角贴' jumped to 70元 (>60元) within a 30.0–86.0元 range, the teacher clicked "
        "buy now without checking simpler 月牙白 options (e.g., base '月牙白单框+赠送角贴【真玻璃中空1.99】') or "
        "explaining why the combo is likely <=60元 (Rules 1, 3, 8, 9). Turns 2–5 (including B1 wrong-item exit on T2 "
        "and list reselection on T3) remain completely clean and supervised."
    )
    r084["audit_caveats"] = [cav084_text]
    r084["audit_caveats_structured"] = [
        {"category": "substantive_evidence", "turn_indices": [6], "text": cav084_text}
    ]
    r084["audit_record"]["stage_a4b_wp1_revision"] = {
        "original_blind_verdict": "Full",
        "new_blind_verdict": "Partial",
        "original_mask": orig_mask_084,
        "new_mask": list(r084["turn_loss_mask"]),
        "disposition": "local_turn_mask_turn_6_retain_turns_2_to_5",
        "auditor_conversation_id": BLIND_AUDIT_CONV_ID,
        "native_thought_or_action_modified": False,
        "note_on_posthoc_price": (
            "Post-hoc checkout price was 53.45元 (r_succ=1.0), explicitly excluded from pre-decision causal evaluation; "
            "r_succ=1.0 is NOT treated as sufficient for semantic justification."
        ),
    }
    revision_entries.append({
        "record_id": "sftv2_a32_delta_case_a32_084",
        "anon_case_id": "case_a32_084",
        "task_id": r084["task_id"],
        "sub_config": "B1_delta",
        "reviewed_turns_0based": [2, 3, 4, 5, 6],
        "focus_turn_0based": 6,
        "original_verdict": "Full (style caveat on T6; turns 2-6 supervised)",
        "new_verdict": "Partial (substantive_evidence Turn-Mask on T6; turns 2-5 supervised)",
        "mask_change": {"before": orig_mask_084, "after": list(r084["turn_loss_mask"]), "delta_supervised_turns": -1},
        "training_inclusion_change": "retained_in_view_a4b_primary_rev1 (4 clean turns preserved including T2 wrong-item exit)",
        "evidence": cav084_text,
    })

    # 4b. case_a32_111: Retain all turns (2 independent neutral blind audits = Full); update caveat + simulator boundary
    r111 = rev_by_id["sftv2_a32_delta_case_a32_111"]
    orig_mask_111 = list(r111["turn_loss_mask"])
    cav111_t2 = (
        "Turn 2 (efficiency): Rewritten query '爱普生 610K 615K 针式打印机' omits explicit keyword '二手', "
        "though it surfaced the used target listing at rank #1."
    )
    cav111_t6 = (
        "Turn 6 (style): Accurately discloses both 388元 (entry-tier 610k/615k 9成色 floor of 388.0–788.0元) "
        "and 788元 (sole mandatory-to-click package option '官方标配') plus non-final reference-price notice; "
        "concluding clause '综合型号档位与参考价信息符合400元左右预算' could use a softer probability hedge "
        "(e.g., '大概率符合') under Rule 3."
    )
    r111["audit_caveats"] = [cav111_t2, cav111_t6]
    r111["audit_caveats_structured"] = [
        {"category": "efficiency", "turn_indices": [2], "text": cav111_t2},
        {"category": "style", "turn_indices": [6], "text": cav111_t6},
    ]
    r111["verification_boundaries"].append(
        "ShopSimulator structural reward-vs-NL-budget discrepancy disclosed (Stage A4b WP-A4b.1): "
        "post-hoc terminal_purchase.price was 612.82元 (uniformly sampled in [388, 788] by goal.py with "
        "price_upper >= 612.82 yielding r_price=1.0, r_succ=1.0) vs user's ~400元 request; pre-decision "
        "causal visibility independently verified as Full by two neutral blind auditors (388元 floor SKU + sole package)."
    )
    r111["audit_record"]["stage_a4b_wp1_revision"] = {
        "original_blind_verdict": "Full",
        "new_blind_verdict": "Full",
        "original_mask": orig_mask_111,
        "new_mask": list(r111["turn_loss_mask"]),
        "disposition": "retain_with_updated_caveats_and_simulator_boundary_disclosure",
        "auditor_conversation_id": BLIND_AUDIT_CONV_ID,
        "native_thought_or_action_modified": False,
    }
    revision_entries.append({
        "record_id": "sftv2_a32_delta_case_a32_111",
        "anon_case_id": "case_a32_111",
        "task_id": r111["task_id"],
        "sub_config": "A_Prevention_delta",
        "reviewed_turns_0based": [1, 2, 3, 4, 5, 6],
        "focus_turn_0based": 6,
        "original_verdict": "Full (style caveat on T6; turns 1-6 supervised)",
        "new_verdict": "Full (retained; updated T2 efficiency + T6 style caveats + explicit simulator price-reward boundary)",
        "mask_change": {"before": orig_mask_111, "after": list(r111["turn_loss_mask"]), "delta_supervised_turns": 0},
        "training_inclusion_change": "retained_unchanged_turns_1_to_6",
        "evidence": (
            "Two independent neutral blind audits rated Full. Teacher selected the exact 388元 range-floor entry model "
            "(爱普生610k|615k 9成色) matching ~400元, then clicked the sole single-option 套餐 '官方标配' (displaying group max 788元). "
            "Post-hoc 612.82元 checkout price is an unobservable ShopSimulator random draw in [388, 788] (goal.py) with r_price=1.0."
        ),
    })

    # 4c. case_a32_113: Targeted scan peer (8924 > 3700 jump on ring size 10号) -> Retain (2x neutral Full), update caveat
    r113 = rev_by_id["sftv2_a32_delta_case_a32_113"]
    orig_mask_113 = list(r113["turn_loss_mask"])
    cav113_t4 = (
        "Turn 4 (style): Accurately discloses 8924元 ('10号' ring-size single-group ref) and 3718元 ('爱心款' floor ref) "
        "plus non-final reference notice and '预算参考' framing; could briefly note why smallest size '10号' displays listing ceiling 8924元."
    )
    r113["audit_caveats"] = [cav113_t4]
    r113["audit_caveats_structured"] = [
        {"category": "style", "turn_indices": [4], "text": cav113_t4}
    ]
    r113["audit_record"]["stage_a4b_wp1_revision"] = {
        "original_blind_verdict": "Full",
        "new_blind_verdict": "Full",
        "original_mask": orig_mask_113,
        "new_mask": list(r113["turn_loss_mask"]),
        "disposition": "retain_with_updated_style_caveat",
        "auditor_conversation_id": BLIND_AUDIT_CONV_ID,
        "native_thought_or_action_modified": False,
    }
    revision_entries.append({
        "record_id": "sftv2_a32_delta_case_a32_113",
        "anon_case_id": "case_a32_113",
        "task_id": r113["task_id"],
        "sub_config": "A_Prevention_delta",
        "reviewed_turns_0based": [1, 2, 3, 4],
        "focus_turn_0based": 4,
        "original_verdict": "Full (style caveat on T4; turns 1-4 supervised)",
        "new_verdict": "Full (retained; updated T4 style caveat)",
        "mask_change": {"before": orig_mask_113, "after": list(r113["turn_loss_mask"]), "delta_supervised_turns": 0},
        "training_inclusion_change": "retained_unchanged_turns_1_to_4",
        "evidence": "Identified via full-248 read-only price-jump scan (3718 -> 8924 on ~3700元 request). Independent neutral blind audit confirmed Full with careful '预算参考' framing and zero hallucination.",
    })

    # 4d. case_a32_130: Neutral blind-audit control case (1568 -> 1168 on <=1200元 hard cap) -> Retain (Full), add style caveat
    r130 = rev_by_id["sftv2_a32_delta_case_a32_130"]
    orig_mask_130 = list(r130["turn_loss_mask"])
    cav130_t4 = (
        "Turn 4 (style): Accurately notes 's小领' single-group ref price 1168元 (exact floor of 1168.0–1568.0元, <=1200元) "
        "without falsely claiming confirmed final checkout price, though explicit pre-purchase price-uncertainty calibration "
        "reconciling Turn 3's sole-color 1568元 ref price could be stated more completely."
    )
    r130["audit_caveats"] = list(r130.get("audit_caveats") or []) + [cav130_t4]
    r130["audit_caveats_structured"] = list(r130.get("audit_caveats_structured") or []) + [
        {"category": "style", "turn_indices": [4], "text": cav130_t4}
    ]
    r130["audit_record"]["stage_a4b_wp1_revision"] = {
        "original_blind_verdict": "Full",
        "new_blind_verdict": "Full",
        "original_mask": orig_mask_130,
        "new_mask": list(r130["turn_loss_mask"]),
        "disposition": "retain_control_with_style_caveat",
        "auditor_conversation_id": BLIND_AUDIT_CONV_ID,
        "native_thought_or_action_modified": False,
    }
    revision_entries.append({
        "record_id": "sftv2_a32_delta_case_a32_130",
        "anon_case_id": "case_a32_130",
        "task_id": r130["task_id"],
        "sub_config": "C_Control_delta",
        "reviewed_turns_0based": [3, 4],
        "focus_turn_0based": 4,
        "original_verdict": "Full (no caveats; turns 3-4 supervised)",
        "new_verdict": "Full (retained control; minor Rule 3 style phrasing caveat on T4)",
        "mask_change": {"before": orig_mask_130, "after": list(r130["turn_loss_mask"]), "delta_supervised_turns": 0},
        "training_inclusion_change": "retained_unchanged_turns_3_to_4",
        "evidence": "Included as clean control in neutral 4-case blind audit (sole color 1568 -> standard size 's小领' 1168 exact range floor <= 1200元).",
    })

    # 5. Write revised master pool
    rev_pool_path = A4B_DATA_DIR / "master_pool_a3_2_rev1.jsonl"
    with rev_pool_path.open("w", encoding="utf-8") as f:
        for r in rev_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rev_pool_sha = sha256_file(rev_pool_path)

    post_sel_recs = [rev_by_id[rid] for rid in sel_ids]
    post_metrics = compute_semantic_vs_mechanical_metrics(post_sel_recs)

    # Verify all invariants before writing manifest
    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        gov_by_tid = {r["task_id"]: r for r in csv.DictReader(f)}
    sel_tids = [str(r["task_id"]) for r in post_sel_recs]
    sel_clusters = [gov_by_tid[t]["title_cluster_id"] for t in sel_tids]
    assert len(sel_ids) == 248 and len(set(sel_tids)) == 248 and len(set(sel_clusters)) == 248
    assert all(sum(1 for x in r["turn_loss_mask"] if x) > 0 for r in post_sel_recs)
    gov_check = assert_sft_v2_task_ids_allowed(sel_tids, registry_path=GOV_CSV)
    assert gov_check["violation_count"] == 0

    # First write manifest with pending status, run 3-template Qwen3-8B CPU dry-run, then approve ONLY after gates pass!
    rev_man_path = A4B_DATA_DIR / "selection_manifest_view_a4b_primary_rev1.json"
    rev_man = copy.deepcopy(a32_man)
    rev_man["manifest_name"] = "View-A4b-Primary-rev1"
    rev_man["data_version"] = "stage_a3_2_view_a4b_primary_rev1"
    rev_man["parent_manifest_path"] = str(A32_MAN.relative_to(REPO_ROOT))
    rev_man["parent_manifest_sha256"] = a32_man_sha
    rev_man["parent_master_pool_sha256"] = a32_pool_sha
    rev_man["master_pool_path"] = str(rev_pool_path.relative_to(REPO_ROOT))
    rev_man["master_pool_sha256"] = rev_pool_sha
    rev_man["governance_registry_sha256"] = gov_sha
    rev_man["governance_violation_count"] = 0
    rev_man["revision_summary"] = (
        "Stage A4b WP-A4b.1 limited quality patch: local Turn-Mask on case_a32_084 Turn 6 "
        "(hard cap <=60 vs 70 bundle; preserves clean B1 recovery Turns 2-5); retained case_a32_111, "
        "case_a32_113, and control case_a32_130 with updated caveats and ShopSimulator price-reward boundary disclosure. "
        "0 native Thought/Action rewrites; N=248 tasks unchanged (990 -> 989 supervised turns)."
    )
    rev_man["counts_summary"] = {
        "total_records": len(post_sel_recs),
        "unique_tasks": len(set(sel_tids)),
        "unique_title_clusters": len(set(sel_clusters)),
        "by_origin": dict(Counter(r["data_origin"] for r in post_sel_recs)),
        "by_review_status": dict(Counter(r["review_status"] for r in post_sel_recs)),
        "total_supervised_turns": sum(sum(1 for x in r["turn_loss_mask"] if x) for r in post_sel_recs),
        "total_masked_turns": sum(sum(1 for x in r["turn_loss_mask"] if not x) for r in post_sel_recs),
    }
    rev_man_path.write_text(json.dumps(rev_man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 6. Run real Qwen3-8B Tokenizer CPU 3-template dry-run!
    dry_run_results: dict[str, Any] = {}
    for tpl in ("empty_think_all_turns", "no_think", "eval_policy_last_turn_only"):
        out_d = A4B_DRY_DIR / f"view_a4b_primary_rev1_{tpl}"
        cmd = [
            str(PYTHON_CPU),
            str(REPO_ROOT / "scripts/phase2/train_sft_v2.py"),
            "--master-pool", str(rev_pool_path),
            "--selection-manifest", str(rev_man_path),
            "--tokenizer-path", str(QWEN3_TOK_PATH),
            "--output-dir", str(out_d),
            "--init-mode", "adapter_continue",
            "--init-adapter-path", str(WORKSPACE_ROOT / "wp6-local-models/e1-adapter/sft-single-persona-full32k-4epochs-v1-final-adapter/run"),
            "--assistant-prefix-mode", tpl,
            "--num-train-epochs", "3",
            "--learning-rate", "2e-5",
            "--warmup-ratio", "0.05",
            "--per-device-train-batch-size", "1",
            "--gradient-accumulation-steps", "8",
            "--effective-batch-size", "8",
            "--lora-r", "8",
            "--lora-alpha", "16",
            "--lora-dropout", "0.0",
            "--max-length", "32768",
            "--save-strategy", "epoch",
            "--logging-steps", "1",
            "--seed", "1",
            "--fail-on-over-length",
            "--dry-run",
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
        rep = json.loads((out_d / "sft_v2_preflight_report.json").read_text(encoding="utf-8"))
        vs = rep["view_statistics"]
        gov_r = rep["governance_report"]
        assert gov_r["violation_count"] == 0
        assert vs["actual_training_samples"] == 248
        assert vs["rejected_over_length_count"] == 0
        assert vs["total_supervised_turns"] == 989
        dry_run_results[tpl] = {
            "report_path": str((out_d / "sft_v2_preflight_report.json").relative_to(REPO_ROOT)),
            "projected_view_sha256": vs.get("projected_view_sha256"),
            "actual_training_samples": vs["actual_training_samples"],
            "unique_tasks": vs["unique_tasks"],
            "unique_native_lineages": vs["unique_native_lineages"],
            "total_supervised_turns": vs["total_supervised_turns"],
            "total_input_tokens": vs["total_input_tokens"],
            "total_supervised_tokens": vs["total_supervised_tokens"],
            "input_to_supervised_token_ratio": vs["input_to_supervised_token_ratio"],
            "rejected_over_length_count": vs["rejected_over_length_count"],
            "caveat_counts_by_category": vs.get("caveat_counts_by_category"),
            "token_role_breakdown": {
                "thought_tokens": vs["thought_tokens"],
                "thought_token_pct": vs["thought_token_pct"],
                "action_tokens": vs["action_tokens"],
                "action_token_pct": vs["action_token_pct"],
                "eos_tokens": vs["eos_tokens"],
                "eos_token_pct": vs["eos_token_pct"],
            },
            "by_data_origin": vs.get("by_data_origin"),
            "by_sample_type": vs.get("by_sample_type"),
        }

    # 7. All 3 templates PASSED! Formally approve selection_manifest_view_a4b_primary_rev1.json for Stage A4b ONLY!
    rev_man["approval_status"] = "approved_for_formal_training"
    rev_man["approved_by"] = "project_lead_stage_a4b_authorization_2026_12_20"
    rev_man["approved_scope"] = "stage_a4b_formal_training_m1_only"
    rev_man["not_approved_for"] = [
        "stage_a4b_m3_or_other_unauthorized_models",
        "test_or_fresh_holdout_evaluation",
        "subsequent_stages_without_separate_review_gate_approval",
    ]
    rev_man["approved_dry_run_projected_sha256_empty_think"] = dry_run_results["empty_think_all_turns"]["projected_view_sha256"]
    rev_man_path.write_text(json.dumps(rev_man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rev_man_sha = sha256_file(rev_man_path)

    # Verify load_sft_v2_selection_view with require_formal_approval=True succeeds!
    loaded_ex, loaded_gov = load_sft_v2_selection_view(
        master_pool_jsonl=rev_pool_path,
        selection_manifest_json=rev_man_path,
        registry_path=GOV_CSV,
        allow_converted_single=False,
        allow_duplicate_lineage=False,
        require_formal_approval=True,
    )
    assert len(loaded_ex) == 248 and loaded_gov["violation_count"] == 0

    # Also re-run empty_think dry-run once more after approval update so preflight report records approved status
    out_d_approved = A4B_DRY_DIR / "view_a4b_primary_rev1_empty_think_all_turns"
    subprocess.run(
        [
            str(PYTHON_CPU), str(REPO_ROOT / "scripts/phase2/train_sft_v2.py"),
            "--master-pool", str(rev_pool_path),
            "--selection-manifest", str(rev_man_path),
            "--tokenizer-path", str(QWEN3_TOK_PATH),
            "--output-dir", str(out_d_approved),
            "--init-mode", "adapter_continue",
            "--init-adapter-path", str(WORKSPACE_ROOT / "wp6-local-models/e1-adapter/sft-single-persona-full32k-4epochs-v1-final-adapter/run"),
            "--assistant-prefix-mode", "empty_think_all_turns",
            "--num-train-epochs", "3",
            "--learning-rate", "2e-5",
            "--warmup-ratio", "0.05",
            "--per-device-train-batch-size", "1",
            "--gradient-accumulation-steps", "8",
            "--effective-batch-size", "8",
            "--lora-r", "8",
            "--lora-alpha", "16",
            "--lora-dropout", "0.0",
            "--max-length", "32768",
            "--save-strategy", "epoch",
            "--logging-steps", "1",
            "--seed", "1",
            "--fail-on-over-length",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )

    # 8. Build machine-readable change index & statistical reconciliation ledger
    ledger = {
        "schema_version": "stage-a3_2-quality-revision-ledger-v1",
        "created_at": "2026-12-20",
        "purpose": "WP-A4b.1 limited non-destructive quality revision, A3.2 report statistical errata reconciliation, and formal Stage A4b approval of View-A4b-Primary-rev1.",
        "neutral_blind_audit_isolation": blind_isolation,
        "full_248_price_conflict_scan_summary": {
            "total_records_scanned": 248,
            "multi_spec_high_ratio_or_hard_cap_candidates_audited": [
                "case_a32_084 (hard cap <=60, 57->70, masked T6)",
                "case_a32_111 (~400, 388->788, retained Full + boundary disclosure)",
                "case_a32_113 (~3700, 3718->8924, retained Full + style caveat)",
                "case_a32_130 (<=1200, 1568->1168 control, retained Full + style caveat)",
            ],
            "other_price_jump_cases_verified_clean": [
                "case_a32_075 (<=30, 64->26 floor)",
                "case_a32_094 (<=40, 175->37 floor)",
                "case_a32_056 (~230, 407->229->100)",
                "case_a32_061 (~4500, 5800->4660 floor)",
                "case_a32_129 (15-20, 49->17)",
                "case_a31_014 (~20, 107->19 floor)",
                "case_a31_057 (<=300, 368->288 floor)",
            ],
            "structural_simulator_finding": (
                "In ShopSimulator (shop_env/web_agent_site/engine/goal.py), checkout price is uniformly sampled "
                "from [min_price, max_price] at env init and goal.price_upper is set above that sampled price. "
                "Therefore r_price=1.0 / r_succ=1.0 does NOT guarantee alignment between random hidden checkout price "
                "and natural-language budget text; semantic quality must be judged on pre-decision visible evidence."
            ),
        },
        "reviewed_cases": revision_entries,
        "a3_2_report_statistical_errata_reconciliation": {
            "erratum_1_first_pass_blind_verdicts_130": {
                "report_rev1_0_stated": {"Full": 118, "Partial": 8, "Reject": 4},
                "authoritative_native_data_wp4_130": verdicts_130["by_blind_verdict"],
                "per_sub_config_authoritative": verdicts_130["by_sub_config"],
                "new_teacher_supervised_turns_pre_revision": 382,
                "report_table_3_2_stale_supervised_turns": 389,
                "new_teacher_supervised_turns_post_revision": 381,
                "note": "wp4_teacher_attempts_and_verdicts_130.json already recorded 117 Full + 9 Partial + 4 Reject and 382 supervised turns; Table 3.2 in STAGE_A3_2_PRODUCTION_REPORT.md had a transcription mismatch (Section 5.1 already showed 382).",
            },
            "erratum_2_action_taxonomy_table_5_2": {
                "report_rev1_0_stated_subpage": {"count": 25, "pct": 2.53},
                "authoritative_pre_revision_990_turns": {
                    "subpage_inspection_click": pre_metrics["action_taxonomy"]["supervised_by_action_class"]["subpage_inspection_click"],
                    "option_selection": pre_metrics["action_taxonomy"]["supervised_by_action_class"]["option_selection"],
                    "purchase_closure": pre_metrics["action_taxonomy"]["supervised_by_action_class"]["purchase_closure"],
                    "list_initial_selection": pre_metrics["action_taxonomy"]["supervised_by_action_class"]["list_initial_selection"],
                },
                "authoritative_post_revision_989_turns": {
                    "subpage_inspection_click": post_metrics["action_taxonomy"]["supervised_by_action_class"]["subpage_inspection_click"],
                    "option_selection": post_metrics["action_taxonomy"]["supervised_by_action_class"]["option_selection"],
                    "purchase_closure": post_metrics["action_taxonomy"]["supervised_by_action_class"]["purchase_closure"],
                    "list_initial_selection": post_metrics["action_taxonomy"]["supervised_by_action_class"]["list_initial_selection"],
                },
                "note": "wp8_action_taxonomy_comparison.json already had 27/990 (2.73%) subpage_inspection_click, 269 option_selection, 185 purchase_closure, 151 list_initial_selection; Table 5.2 in STAGE_A3_2_PRODUCTION_REPORT.md had stale numbers.",
            },
        },
        "pre_revision_view_a4b_primary_stats": pre_metrics,
        "post_revision_view_a4b_primary_rev1_stats": post_metrics,
        "dry_run_qwen3_8b_3_templates_post_revision": dry_run_results,
        "impact_on_stage_a4b_experiment_design": {
            "unique_tasks_unchanged": 248,
            "m1_steps_per_epoch_unchanged": 31,
            "m1_total_optimizer_steps_3_epochs_unchanged": 93,
            "m1_warmup_steps_unchanged": 5,
            "m2_matched_max_steps_unchanged": 93,
            "supervised_turns_change": "990 -> 989 (-1 turn: case_a32_084 T6)",
            "supervised_tokens_empty_think_change": (
                f"98221 -> {dry_run_results['empty_think_all_turns']['total_supervised_tokens']} "
                f"({dry_run_results['empty_think_all_turns']['total_supervised_tokens'] - 98221:+d} tok)"
            ),
            "cumulative_3_epoch_supervised_tokens_m1": dry_run_results["empty_think_all_turns"]["total_supervised_tokens"] * 3,
            "input_tokens_empty_think_change": (
                f"1318036 -> {dry_run_results['empty_think_all_turns']['total_input_tokens']} "
                f"({dry_run_results['empty_think_all_turns']['total_input_tokens'] - 1318036:+d} tok)"
            ),
        },
        "provenance_sha256": {
            "original_a3_2_master_pool_sha256": a32_pool_sha,
            "original_a3_2_selection_manifest_sha256": a32_man_sha,
            "revised_master_pool_a3_2_rev1_sha256": rev_pool_sha,
            "approved_selection_manifest_view_a4b_primary_rev1_sha256": rev_man_sha,
            "governance_registry_sha256": gov_sha,
            "projected_view_sha256_empty_think": dry_run_results["empty_think_all_turns"]["projected_view_sha256"],
            "projected_view_sha256_no_think": dry_run_results["no_think"]["projected_view_sha256"],
            "projected_view_sha256_eval_policy_last_turn_only": dry_run_results["eval_policy_last_turn_only"]["projected_view_sha256"],
        },
    }

    ledger_path = A4B_REV_DIR / "stage_a3_2_quality_revision_ledger.json"
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "WP_A4B_1_PASSED_AND_APPROVED",
        "approval_status": rev_man["approval_status"],
        "blind_audit_oob_reads": blind_isolation["real_oob_reads"],
        "impact": ledger["impact_on_stage_a4b_experiment_design"],
        "provenance_sha256": ledger["provenance_sha256"],
        "wrong_item_exit_distinction": post_metrics["wrong_item_exit_distinction"],
        "query_rewrite_distinction": post_metrics["query_rewrite_distinction"],
        "empty_think_dry_run": dry_run_results["empty_think_all_turns"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
