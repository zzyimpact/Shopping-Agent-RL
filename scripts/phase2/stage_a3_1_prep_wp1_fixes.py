#!/usr/bin/env python3
"""Stage A3.1-Prep WP1.2 & WP1.3: Non-destructive audit ledger rev2.1, structured 3-class
caveat taxonomy (`style` / `efficiency` / `substantive_evidence`), Case 012 regression
Turn-0 masking, targeted substantive-evidence masking, and CPU dry-run diff vs A3.0.

Strictly preserves all A1/A2/A3.0 native assets as read-only and NEVER edits any native
Teacher or Student response text.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
sys.path.insert(0, str(REPO_ROOT / "src"))

from training.sft_v2_data import load_sft_v2_selection_view, sha256_file

A3_0_DIR = REPO_ROOT / "experiments/phase2/stage_a3_0"
A3_0_LEDGER = A3_0_DIR / "quality_audit_ledger_rev2.json"
A3_0_POOL = A3_0_DIR / "sft_v2_pilot_pool_rev2/master_pool_rev2.jsonl"
A3_0_MANIFEST = A3_0_DIR / "sft_v2_pilot_pool_rev2/selection_manifest_a3_0_with_regressions_v2.json"
A3_0_DRY_RUN_COMP = A3_0_DIR / "sft_v2_pilot_pool_rev2/dry_run_comparison_a2_vs_a3_0.json"
GOV_REGISTRY = REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz"
QWEN3_TOK = Path("/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e0-base-mlx-q8")

OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a3_1_prep/wp1_quality_fixes"


def _assistant_msg_indices(messages: list[dict[str, str]]) -> list[int]:
    return [i for i, m in enumerate(messages) if m["role"] == "assistant"]


def _mask_assistant_turn_cleanly(rec: dict[str, Any], turn_idx: int, reason: str) -> None:
    """Mask an assistant turn without mutating native Teacher/Student raw output.

    Because masked turns must remain verbatim `raw_model_response` under the SFT-V2 contract,
    if the turn was previously M1-canonicalized for supervision, restore its verbatim
    `raw_model_response` and clear `action_canonicalized`.
    """
    a_positions = _assistant_msg_indices(rec["messages"])
    msg_idx = a_positions[turn_idx]
    trec = rec["turn_records"][turn_idx]
    rec["turn_loss_mask"][turn_idx] = False
    if trec.get("action_canonicalized"):
        rec["messages"][msg_idx]["content"] = trec["raw_model_response"]
        trec["action_canonicalized"] = False
    rec.setdefault("masked_turn_reasons", {})[str(turn_idx)] = reason


# Explicit structured 3-class caveat mapping for all 15 caveat-bearing records in the 22-record pilot view
STRUCTURED_CAVEATS_BY_RECORD: dict[str, list[dict[str, Any]]] = {
    "sftv2_a3_0_reg_delta_case_a2_012": [
        {
            "category": "substantive_evidence",
            "text": "Teacher T0（assistant 3）在 500ml 未选且最终结算价不可见时，断言单项参考标价89元符合<=100元预算（Action click[500ml] 合理但 Thought 证据不足），已按 WP1.2 单轮掩码并降级为 partial_supervision_candidate。",
            "turn_indices": [3],
        },
        {
            "category": "efficiency",
            "text": "Teacher T1-T4（assistant 4-7）两规格已选齐后连续核验空 features 与复述标题的 description 子页再下单，产生4步偏保守的有界核验开销。",
            "turn_indices": [4, 5, 6, 7],
        },
    ],
    "sftv2_a1self_a1_self_hv_011": [
        {
            "category": "substantive_evidence",
            "text": "assistant 3 将页面标题'适配Doiiz多自在'（第三方适配刷头）误述为'品牌为多自在'，属实质事实偏差，已按 WP1.3 单轮掩码隔离。",
            "turn_indices": [3],
        },
        {
            "category": "style",
            "text": "assistant 5 单规格组已选定，无跨规格跳价风险，直接判定16元接近预算可接受（未显式复述非结算价说明）。",
            "turn_indices": [5],
        },
    ],
    "sftv2_a1self_a1_self_hv_019": [
        {
            "category": "style",
            "text": "前置条件: 原生T4/T5 Action含多余双引号，投影前经可追溯M1去引号规范化（T6已掩码，保留原生文本）。",
            "turn_indices": [4, 5],
        },
        {
            "category": "style",
            "text": "T3括注诚实披露标题未明示配色，措辞略生硬但不构成编造。",
            "turn_indices": [3],
        },
        {
            "category": "style",
            "text": "T4页面已现按钮仍写'(若存在)'属轻微冗辞。",
            "turn_indices": [4],
        },
        {
            "category": "substantive_evidence",
            "text": "T6（assistant 6）将用户显式1600元预算上限与1598元标价混写为'1598元以内'，属实质约束数值错述，已按 WP1.3 单轮掩码并降级为 partial_supervision_candidate。",
            "turn_indices": [6],
        },
    ],
    "sftv2_a1self_a1_self_hv_023": [
        {
            "category": "style",
            "text": "T6首句已准确陈述显式需求'灰色运动鞋'，次句简述为'用户偏好的灰色'属轻微指代措辞偏差，动作准确。",
            "turn_indices": [6],
        },
    ],
    "sftv2_a2_alpha_case_a2_007": [
        {
            "category": "style",
            "text": "将画像'最近14天搜索关键词'表述为'高频搜索'，属轻微措辞修饰，不影响事实与动作判断。",
            "turn_indices": [2],
        },
    ],
    "sftv2_a2_alpha_case_a2_011": [
        {
            "category": "style",
            "text": "将画像偏好并入'核心需求'措辞略偏强，但句中已明注画像/近期搜索来源，用于排除SUV车载床垫属合理消歧。",
            "turn_indices": [2],
        },
    ],
    "sftv2_a2_delta_case_a2_001": [
        {
            "category": "style",
            "text": "Teacher T3（assistant 4）未显式申明单项参考标价非最终结算价，但全商品区间价15.0-99.0元上限低于100元且仅称'当前标价'，未构成失实断言。",
            "turn_indices": [4],
        },
    ],
    "sftv2_a2_delta_case_a2_008": [
        {
            "category": "style",
            "text": "Teacher T4（assistant 6）单规格组标价1999元未显式申明非结算价，无多规格跳价冲突。",
            "turn_indices": [6],
        },
        {
            "category": "efficiency",
            "text": "Teacher T0（assistant 2）因原查询漏'空调'且第16位标题缺'定频单管'，返回重搜增加1步查询改写开销（具因果合理性）。",
            "turn_indices": [2],
        },
    ],
    "sftv2_a2_delta_case_a2_009": [
        {
            "category": "efficiency",
            "text": "Teacher T2-T3（assistant 11-12）单次有界核验空features子页增加2步温和开销，返回后未冗余翻看。",
            "turn_indices": [11, 12],
        },
    ],
    "sftv2_a2_delta_case_a2_010": [
        {
            "category": "style",
            "text": "Teacher T2-T4（assistant 4-6）将标题'德国超皇007'温和对应'德国进口'（电商标题简称映射，非实质矛盾；保留供后续复核参考）。",
            "turn_indices": [4, 5, 6],
        },
    ],
    "sftv2_a2_delta_case_a2_016": [
        {
            "category": "style",
            "text": "Teacher T3（assistant 5）单规格组标价79999元未显式申明非结算价，无多规格跳价冲突。",
            "turn_indices": [5],
        },
    ],
    "sftv2_a2_delta_case_a2_017": [
        {
            "category": "style",
            "text": "仅监督保留原文/未混淆材质边界的 Teacher T0/T1/T3（T2/T4 已掩码）。",
            "turn_indices": [2, 3, 5],
        },
    ],
    "sftv2_a2_delta_case_a2_019": [
        {
            "category": "style",
            "text": "Teacher T5（assistant 7）多规格商品未显式声明结算价不可见，但全商品区间价220-300元无超预算风险且仅称'当前标价'。",
            "turn_indices": [7],
        },
    ],
    "sftv2_a2_delta_case_a2_020": [
        {
            "category": "style",
            "text": "Teacher T3（assistant 6）单规格组标价50元未显式申明非结算价，无多规格跳价冲突。",
            "turn_indices": [6],
        },
    ],
    "sftv2_a3_0_reg_delta_case_a2_005": [
        {
            "category": "efficiency",
            "text": "Teacher T0-T1（assistant 2-3）从错误商品页走back to search+'网格 枕头'重搜较< prev多1步开销（原首页标题未见'网格'，具因果合理性）。",
            "turn_indices": [2, 3],
        },
        {
            "category": "efficiency",
            "text": "Teacher T4-T6（assistant 6-8）在05款84元后依次核对16款(51元)/18款(58元)再切回05款，存在3步有界比价往返开销（无元任务泄漏）。",
            "turn_indices": [6, 7, 8],
        },
    ],
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    orig_ledger = json.loads(A3_0_LEDGER.read_text(encoding="utf-8"))
    orig_manifest = json.loads(A3_0_MANIFEST.read_text(encoding="utf-8"))
    orig_comp = json.loads(A3_0_DRY_RUN_COMP.read_text(encoding="utf-8"))
    orig_records = [json.loads(line) for line in A3_0_POOL.read_text(encoding="utf-8").splitlines() if line.strip()]

    selected_ids = list(orig_manifest["selected_record_ids"])
    selected_set = set(selected_ids)

    revised_records: list[dict[str, Any]] = []
    wp1_record_changes: list[dict[str, Any]] = []

    for rec in orig_records:
        r = copy.deepcopy(rec)
        rid = r["record_id"]

        if rid == "sftv2_a3_0_reg_delta_case_a2_012":
            prev_mask = list(r["turn_loss_mask"])
            prev_status = r["review_status"]
            _mask_assistant_turn_cleanly(
                r,
                3,
                "WP1.2 独立复核掩码（Teacher T0）：Action click[500ml] 合理，但 Thought 在 500ml 未选且最终结算价不可见、页面明确警示单项参考价非最终结算价时，断言'单项参考标价为89元...符合用户当前不超过100元的预算'（准则3实质价格证据不足）；保留原生文本，单轮掩码并降级为 partial_supervision_candidate。",
            )
            r["review_status"] = "partial_supervision_candidate"
            r["audit_caveats"] = [
                "第1-4轮两规格已选齐后连续核验空features与复述标题的description子页再下单，产生4步偏保守的有界核验开销。"
            ]
            r["audit_caveats_structured"] = STRUCTURED_CAVEATS_BY_RECORD[rid]
            if isinstance(r.get("audit_record"), dict):
                r["audit_record"]["audit_version"] = "stage-a3_1_prep-rev2.1"
                r["audit_record"]["final_review_status"] = "partial_supervision_candidate"
                r["audit_record"]["audit_caveats"] = r["audit_caveats"]
                r["audit_record"]["audit_caveats_structured"] = r["audit_caveats_structured"]
                r["audit_record"]["mask_reasons"] = dict(r["masked_turn_reasons"])
                r["audit_record"]["defects"] = [
                    "Teacher T0（assistant 3）价格过度断言（准则3实质证据不足，已按 WP1.2 掩码隔离；Action click[500ml] 正确）。"
                ]
                r["audit_record"]["reason"] = (
                    "WP1.2 修订：掩码 Teacher T0 价格过度断言并由 full_supervision_candidate 降级为 partial_supervision_candidate；"
                    "保留 Teacher T1-T5（含购前价格不确定性校准）监督及 T1-T4 4步子页核验效率 caveat；不再称为零瑕疵标杆。"
                )
            wp1_record_changes.append({
                "record_id": rid,
                "change_source": "WP1.2",
                "from_status": prev_status,
                "to_status": r["review_status"],
                "from_mask": prev_mask,
                "to_mask": list(r["turn_loss_mask"]),
                "newly_masked_assistant_turns": [3],
                "native_text_modified": False,
                "reason": "Case 012 regression Teacher T0 price overassertion before 500ml selection & checkout price visibility",
            })

        elif rid == "sftv2_a1self_a1_self_hv_011":
            prev_mask = list(r["turn_loss_mask"])
            prev_status = r["review_status"]
            _mask_assistant_turn_cleanly(
                r,
                3,
                "WP1.3 实质事实门禁掩码（assistant 3）：页面标题为'适配Doiiz多自在'，模型 Thought 误述为'品牌为多自在'，属实质事实偏差，不得仅作轻微 caveat 放行，予以单轮掩码。",
            )
            r["audit_caveats"] = [
                "T5单规格组已选定，无跨规格跳价风险，直接判定16元接近预算可接受。"
            ]
            r["audit_caveats_structured"] = STRUCTURED_CAVEATS_BY_RECORD[rid]
            if isinstance(r.get("audit_record"), dict):
                r["audit_record"]["audit_version"] = "stage-a3_1_prep-rev2.1"
                r["audit_record"]["audit_caveats"] = r["audit_caveats"]
                r["audit_record"]["audit_caveats_structured"] = r["audit_caveats_structured"]
                r["audit_record"]["mask_reasons"] = dict(r["masked_turn_reasons"])
            wp1_record_changes.append({
                "record_id": rid,
                "change_source": "WP1.3",
                "from_status": prev_status,
                "to_status": r["review_status"],
                "from_mask": prev_mask,
                "to_mask": list(r["turn_loss_mask"]),
                "newly_masked_assistant_turns": [3],
                "native_text_modified": False,
                "reason": "Substantive brand factual error ('适配Doiiz多自在' misstated as '品牌为多自在')",
            })

        elif rid == "sftv2_a1self_a1_self_hv_019":
            prev_mask = list(r["turn_loss_mask"])
            prev_status = r["review_status"]
            _mask_assistant_turn_cleanly(
                r,
                6,
                "WP1.3 实质约束门禁掩码（assistant 6）：用户显式预算为'1600元以内'，商品售价1598元，Thought 混写为'符合预算（1598元以内）'，属实质约束数值错述，不以轻微 caveat 放行，予以单轮掩码并降级为 partial_supervision_candidate（恢复原生未改写文本）。",
            )
            r["review_status"] = "partial_supervision_candidate"
            r["audit_caveats"] = [
                "前置条件: 原生T4/T5 Action含多余双引号，投影前须经可追溯M1去引号规范化（T6已掩码，保留原生文本）。",
                "T3括注诚实披露标题未明示配色，措辞略生硬但不构成编造。",
                "T4页面已现按钮仍写'(若存在)'属轻微冗辞。",
            ]
            r["audit_caveats_structured"] = STRUCTURED_CAVEATS_BY_RECORD[rid]
            if isinstance(r.get("audit_record"), dict):
                r["audit_record"]["audit_version"] = "stage-a3_1_prep-rev2.1"
                r["audit_record"]["final_review_status"] = "partial_supervision_candidate"
                r["audit_record"]["audit_caveats"] = r["audit_caveats"]
                r["audit_record"]["audit_caveats_structured"] = r["audit_caveats_structured"]
                r["audit_record"]["mask_reasons"] = dict(r["masked_turn_reasons"])
            wp1_record_changes.append({
                "record_id": rid,
                "change_source": "WP1.3",
                "from_status": prev_status,
                "to_status": r["review_status"],
                "from_mask": prev_mask,
                "to_mask": list(r["turn_loss_mask"]),
                "newly_masked_assistant_turns": [6],
                "native_text_modified": False,
                "reason": "Substantive user-constraint misquote (1600元以内 written as 1598元以内); native raw text restored for masked T6",
            })

        elif rid in STRUCTURED_CAVEATS_BY_RECORD:
            r["audit_caveats_structured"] = STRUCTURED_CAVEATS_BY_RECORD[rid]
            if isinstance(r.get("audit_record"), dict):
                r["audit_record"]["audit_caveats_structured"] = STRUCTURED_CAVEATS_BY_RECORD[rid]

        # Also handle any derived 1-step record from Case 012 regression (whose only supervised turn was T0!)
        if r.get("derived_from_record_id") == "sftv2_a3_0_reg_delta_case_a2_012":
            r["review_status"] = "needs_repair"
            if isinstance(r.get("audit_record"), dict):
                r["audit_record"]["final_review_status"] = "needs_repair"
                r["audit_record"]["reason"] = "Derived 1-step view targeted Teacher T0 which is now masked in WP1.2 -> downgraded to needs_repair."

        revised_records.append(r)

    pool_out = OUT_DIR / "master_pool_rev2_1.jsonl"
    pool_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in revised_records) + "\n",
        encoding="utf-8",
    )
    pool_sha = sha256_file(pool_out)
    reg_sha = sha256_file(GOV_REGISTRY)

    manifest_out = OUT_DIR / "selection_manifest_a3_1_prep_rev2_1.json"
    manifest_obj = {
        "schema_version": "sft-v2-selection-manifest-v2.1",
        "manifest_name": "stage_a3_1_prep_pilot_rev2_1",
        "data_version": "pilot-rev2.1-wp1-quality-fixes",
        "approval_status": "pilot_engineering_verification_only_not_frozen_for_training",
        "master_pool_sha256": pool_sha,
        "governance_registry_sha256": reg_sha,
        "selection_policy": (
            "Same 22 unique-task pilot records as A3.0 rev2, updated with WP1.2 (Case 012 regression T0 masked & "
            "downgraded full->partial) and WP1.3 (structured 3-class caveat taxonomy; substantive_evidence turns "
            "masked on a1_self_hv_011 T3 and a1_self_hv_019 T6). Zero native text modification, zero duplicate tasks/lineages."
        ),
        "selected_record_ids": selected_ids,
    }
    manifest_out.write_text(json.dumps(manifest_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # Verify fail-closed loader passes cleanly
    exs, gov_rep = load_sft_v2_selection_view(
        master_pool_jsonl=pool_out,
        selection_manifest_json=manifest_out,
        registry_path=GOV_REGISTRY,
        require_formal_approval=False,
    )
    assert len(exs) == 22
    assert gov_rep["violation_count"] == 0

    # Run official train_sft_v2.py --dry-run on rev2.1
    dry_run_dir = OUT_DIR / "dry_run_rev2_1"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/phase2/train_sft_v2.py"),
            "--master-pool", str(pool_out),
            "--selection-manifest", str(manifest_out),
            "--tokenizer-path", str(QWEN3_TOK),
            "--output-dir", str(dry_run_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dry_run_report = json.loads((dry_run_dir / "sft_v2_preflight_report.json").read_text(encoding="utf-8"))
    vs = dry_run_report["view_statistics"]

    # Build revised ledger rev2.1 (non-destructive, preserving A3.0 rev2 completely untouched)
    ledger_v21 = copy.deepcopy(orig_ledger)
    ledger_v21["schema_version"] = "stage-a3_1_prep-quality-audit-ledger-rev2.1"
    ledger_v21["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S CST")
    ledger_v21["base_ledger"] = "experiments/phase2/stage_a3_0/quality_audit_ledger_rev2.json"
    ledger_v21["wp1_2_and_wp1_3_amendments"] = wp1_record_changes
    ledger_v21["caveat_taxonomy_definition"] = {
        "style": "表达风格/轻度措辞类（如轻微冗辞、未对单组标价重复申明非结算价、可追溯M1格式引号规范化）——允许保留并标注进入监督",
        "efficiency": "行为效率类（如多1-4步有界子页核验或有界比价/重搜，无元任务泄漏与事实错误）——允许保留并显式标注供配比控制",
        "substantive_evidence": "实质事实、用户硬约束或因果/价格证据缺陷——严禁仅作轻微 caveat 放行，必须在代码门禁层面强制掩码对应轮或整轨降级 needs_repair",
    }
    # Update Case 012 regression entry in rev2.1 ledger
    for item in ledger_v21["a3_0_regression_delta_verdicts"]:
        if item["session_id"] == "delta_case_a2_012_47f04862":
            item["final_review_status"] = "partial_supervision_candidate"
            item["supervised_teacher_indices"] = [1, 2, 3, 4, 5]
            item["masked_teacher_indices"] = [0]
            item["mask_reasons"] = {
                "0": "WP1.2 修订：Action click[500ml] 正确，但 Thought 在 500ml 未选且最终结算价不可见时过度断言单项参考标价89元符合<=100元预算（准则3），单轮掩码，不修改原生输出。"
            }
            item["defects"] = [
                "Teacher T0 价格过度断言（已掩码；T1-T5 价格不确定性表达合规）。"
            ]
            item["audit_caveats_structured"] = STRUCTURED_CAVEATS_BY_RECORD["sftv2_a3_0_reg_delta_case_a2_012"]
    for item in ledger_v21["a1_self_verdicts_v2"]:
        if item["candidate_id"] == "a1_self_hv_011":
            item["supervised_turn_indices"] = [2, 4, 5]
            item["masked_turn_indices"] = [0, 1, 3]
            item["mask_reasons"]["3"] = "WP1.3 修订：将'适配Doiiz多自在'误述为'品牌为多自在'（实质事实偏差），单轮掩码。"
            item["audit_caveats_structured"] = STRUCTURED_CAVEATS_BY_RECORD["sftv2_a1self_a1_self_hv_011"]
        elif item["candidate_id"] == "a1_self_hv_019":
            item["final_review_status"] = "partial_supervision_candidate"
            item["supervised_turn_indices"] = [0, 1, 2, 3, 4, 5]
            item["masked_turn_indices"] = [6]
            item["mask_reasons"]["6"] = "WP1.3 修订：将1600元显式预算上限与1598元售价混写为'1598元以内'（实质约束数值错述），单轮掩码并降级为 partial。"
            item["audit_caveats_structured"] = STRUCTURED_CAVEATS_BY_RECORD["sftv2_a1self_a1_self_hv_019"]

    ledger_v21["summary_counts"]["a3_0_reg_delta_3_by_status"] = {
        "full_supervision_candidate": 2,
        "partial_supervision_candidate": 1,
    }
    ledger_v21["summary_counts"]["a1_self_5_by_status"] = {
        "partial_supervision_candidate": 4,
        "needs_repair": 1,
    }
    ledger_out = OUT_DIR / "quality_audit_ledger_rev2_1.json"
    ledger_out.write_text(json.dumps(ledger_v21, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build exact comparison vs A3.0 rev2
    a3_0_row = orig_comp["comparison"][-1]
    rev21_row = {
        "label": "A3.1_Prep_rev2_1 (WP1.2 Case012 T0 masked + WP1.3 substantive_evidence gate)",
        "master_pool_records": len(revised_records),
        "actual_training_samples": vs["actual_training_samples"],
        "unique_tasks": vs["unique_tasks"],
        "unique_native_lineages": vs["unique_native_lineages"],
        "duplicate_task_samples_count": vs["duplicate_task_samples_count"],
        "full_supervision_samples": vs["full_supervision_samples"],
        "partial_supervision_samples": vs["partial_supervision_samples"],
        "samples_with_audit_caveats": vs["samples_with_audit_caveats"],
        "caveat_counts_by_category": vs["caveat_counts_by_category"],
        "samples_with_caveat_category": vs["samples_with_caveat_category"],
        "total_supervised_turns": vs["total_supervised_turns"],
        "total_supervised_tokens": vs["total_supervised_tokens"],
        "total_input_tokens": vs["total_input_tokens"],
        "input_to_supervised_token_ratio": vs["input_to_supervised_token_ratio"],
        "thought_token_pct": vs["thought_token_pct"],
        "action_token_pct": vs["action_token_pct"],
        "eos_token_pct": vs["eos_token_pct"],
        "rejected_over_length_count": vs["rejected_over_length_count"],
        "governance_violations": gov_rep["violation_count"],
        "projected_view_sha256": vs["projected_view_sha256"],
    }
    diff_summary = {
        "schema_version": "stage-a3_1_prep-wp1-dry-run-diff-v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "a3_0_rev2": a3_0_row,
        "a3_1_prep_rev2_1": rev21_row,
        "deltas_rev2_1_minus_a3_0": {
            "full_supervision_samples": rev21_row["full_supervision_samples"] - a3_0_row["full_supervision_samples"],
            "partial_supervision_samples": rev21_row["partial_supervision_samples"] - a3_0_row["partial_supervision_samples"],
            "total_supervised_turns": rev21_row["total_supervised_turns"] - a3_0_row["total_supervised_turns"],
            "total_supervised_tokens": rev21_row["total_supervised_tokens"] - a3_0_row["total_supervised_tokens"],
            "total_input_tokens": rev21_row["total_input_tokens"] - a3_0_row["total_input_tokens"],
        },
        "record_level_changes": wp1_record_changes,
    }
    diff_out = OUT_DIR / "dry_run_comparison_a3_0_vs_a3_1_prep.json"
    diff_out.write_text(json.dumps(diff_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("WP1.2 & WP1.3 completed cleanly!")
    print(json.dumps(diff_summary["deltas_rev2_1_minus_a3_0"], ensure_ascii=False, indent=2))
    print("Caveat counts by category:", json.dumps(vs["caveat_counts_by_category"], ensure_ascii=False))
    print("Samples by caveat category:", json.dumps(vs["samples_with_caveat_category"], ensure_ascii=False))
    print("Full vs Partial:", vs["full_supervision_samples"], "vs", vs["partial_supervision_samples"])
    print("Supervised turns:", vs["total_supervised_turns"], "Supervised tokens:", vs["total_supervised_tokens"])


if __name__ == "__main__":
    main()
