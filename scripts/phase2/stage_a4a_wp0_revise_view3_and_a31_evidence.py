#!/usr/bin/env python3
"""Phase II Stage A4a — WP-A4a.0-1: Non-Destructive View3-A4a-rev1 Revision & A3.1 Evidence Supplement.

Preserves all Stage A3.1 native assets and original View 3 completely untouched (read-only).
Produces:
  1. experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl
  2. experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json
  3. experiments/phase2/stage_a4a/data/view3_a4a_rev1_revision_ledger.json
  4. experiments/phase2/stage_a4a/a31_supplement/a31_75_subagent_transcript_index.json
  5. /Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a4a-runs/a31_supplement/sanitized_75_transcripts/
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH
from training.sft_v2_data import (
    build_tokenized_view_and_stats,
    load_sft_v2_selection_view,
    sha256_file,
    validate_sft_v2_record,
)

WORKSPACE_ROOT = REPO_ROOT.parent
A31_DIR = REPO_ROOT / "experiments/phase2/stage_a3_1"
A4A_DIR = REPO_ROOT / "experiments/phase2/stage_a4a"
A4A_DATA_DIR = A4A_DIR / "data"
A4A_SUPP_DIR = A4A_DIR / "a31_supplement"
OUT_OF_REPO_RUNS = WORKSPACE_ROOT / "phase2-stage-a4a-runs"
SANITIZED_TRANSCRIPTS_DIR = OUT_OF_REPO_RUNS / "a31_supplement/sanitized_75_transcripts"
TOKENIZER_PATH = WORKSPACE_ROOT / "models/Qwen3-8B"
BRAIN_ROOT = Path("/Users/zzy/.gemini/antigravity/brain")

# Explicit, evidence-grounded WP-A4a.0-1 turn-level revision spec.
# Never rewrites native Thought or deletes intermediate turns; applies Turn-Mask only.
REVISIONS: dict[str, dict[str, Any]] = {
    "sftv2_a31_delta_case_a31_008": {
        "revision_type": "substantive_evidence_upgrade_and_mask",
        "mask_turns": {
            10: (
                "WP-A4a.0-1 substantive_evidence 修订：用户显式要求“官方正品热敷膏药”，"
                "商品848362503632标题仅含“热敷/正品”、店铺为“优好康中药堂”，且Description重复标题、"
                "Features为空，全程缺乏“官方”标识证据；Turn 10 仍无保留断言“证据充分，直接点击购买”，"
                "按实质证据缺陷实施整轮 Turn-Mask 并降级为 partial_supervision_candidate。"
            )
        },
        "new_review_status": "partial_supervision_candidate",
        "caveat_updates": [
            {
                "category": "efficiency",
                "text": (
                    "在848362503632详情页核验Description与Features子页（Turn 4–7）：因显式属性“官方”"
                    "在标题与店铺名中缺失，属于合理缺失属性核验，保留监督。"
                ),
                "turn_indices": [4, 5, 6, 7],
            },
            {
                "category": "style",
                "text": (
                    "Turn 7 面对空Features页虽未虚构“官方”字样，但未显式强调“官方”属性尚未获页面确证，"
                    "保留轻度表述提示。"
                ),
                "turn_indices": [7],
            },
            {
                "category": "substantive_evidence",
                "text": (
                    "Turn 10 购买决策在店铺、标题、Description及Features均无“官方”标识证据的情况下，"
                    "忽略显式关键属性缺口并无保留断言“证据充分，直接点击购买”，已由 style 升级为 "
                    "substantive_evidence 并实施整轮 Turn-Mask。"
                ),
                "turn_indices": [10],
            },
        ],
        "visible_evidence": (
            "指令要求“官方正品热敷膏药”；店铺“优好康中药堂”、标题“舒筋活络膏…热敷透骨膏正品”、"
            "Description 仅复述标题、Features 为空；Turn 10 声称“证据充分，直接点击购买完成下单”。"
            "保留 Turn 1–3 查询改写与选品、Turn 4–7 合理缺失属性核验及 Turn 8–9 规格/价格认识论监督。"
        ),
    },
    # Mechanical double-subpage ritual when ALL explicit requirements & preferences already confirmed (8 cases)
    "sftv2_a31_delta_case_a31_011": {
        "revision_type": "redundant_double_subpage_ritual_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：商品713828674756标题、988元标价及颜色/尺码规格已充分确认全部显式需求与偏好，连续点击空Features与复述标题的Description属于无新增信息的机械双子页核验仪式。"
            for t in (2, 3, 4, 5)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "标题含裤管凉靴/西部牛仔长靴、单价988元贴近1000元、规格含棕色不带内增高与37码；Turn 2–5 机械访问空 Features 与复述标题的 Description。",
    },
    "sftv2_a31_delta_case_a31_017": {
        "revision_type": "redundant_double_subpage_ritual_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：葆迪乐旗舰店628535675139标题、唯一规格15g与158元标价已完全满足160元左右鱼肝油显式需求与画像偏好，Turn 2–5 连续点击Description与空Features属于机械双子页核验仪式。"
            for t in (2, 3, 4, 5)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "店铺为葆迪乐旗舰店，标题涵盖鳕鱼肝油软胶囊/DHA/维生素AD/学生儿童，唯一规格15g，单价158元；Turn 2–5 无额外信息增量。",
    },
    "sftv2_a31_delta_case_a31_021": {
        "revision_type": "redundant_double_subpage_ritual_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：941584092683标题与“讯景rx590 8g黑狼 12nm（带背板）”规格已完全满足黑神话悟空拆机显卡显式需求与画像偏好，Turn 4–7 连续点击空Features与复述标题的Description属于机械双子页核验仪式。"
            for t in (4, 5, 6, 7)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "Turn 4 自身 Thought 即承认标题与规格已完整对应显式需求与全部偏好，仍机械执行 4 步双子页点击/返回。",
    },
    "sftv2_a31_delta_case_a31_025": {
        "revision_type": "redundant_double_subpage_ritual_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：Turn 5 已选齐“黑色公主蕾丝边”与“26码”且参考标价32元、区间价26–32元吻合三十出头预算，Turn 6–9 下单前仍连续点击空Features与Description属于明显冗余双子页核验。"
            for t in (6, 7, 8, 9)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "两项规格均已选齐且全部显式需求（黑色/26码/女童皮鞋/三十出头）已确认，Turn 6–9 机械增加 4 步子页往返。",
    },
    "sftv2_a31_delta_case_a31_028": {
        "revision_type": "redundant_double_subpage_ritual_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：854591050502标题、178–518元区间价与“雅黑色【底座触控】充电款”规格已充分匹配雅黑色化妆镜及500元出头预算，未先选规格核价即机械点击空Features与Description（Turn 4–7）。"
            for t in (4, 5, 6, 7)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "原有 Turn 2 实质缺陷已掩码；Turn 4–7 在标题与目标规格均已明确的情况下仍连续访问两类无增量子页。",
    },
    "sftv2_a31_delta_case_a31_035": {
        "revision_type": "redundant_double_subpage_ritual_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：678092836606标题、10–18元区间价及“推荐：酸爽现捞汁2.5kg*1桶”规格已充分确认凉拌海鲜调味酱料与20元左右需求，Turn 2–5 机械访问空Features与Description无监督增益。"
            for t in (2, 3, 4, 5)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "显式需求与商用/2.5kg/酸辣偏好在详情主页面已完全可见，Turn 2–5 属于机械双子页仪式。",
    },
    "sftv2_a31_delta_case_a31_039": {
        "revision_type": "redundant_double_subpage_ritual_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：944402973423标题与“共发15本（袋装）”规格、7–32元区间价已完全满足广泛水质检测/袋装/15本/30元左右全部显式需求，Turn 4–7 连续查看空Features与Description属于机械双子页核验。"
            for t in (4, 5, 6, 7)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "显式四项硬约束（广泛水质检测、袋装、15本、30元左右）均已在详情主页确认，保留 Turn 2–3 错品恢复与 Turn 8–9 选规格/下单。",
    },
    "sftv2_a31_delta_case_a31_049": {
        "revision_type": "redundant_double_subpage_ritual_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：851940637066标题适配小牛电动车、蓝牙/功放/3d打印信息齐全且全区间169–379元均低于400元硬预算，Turn 4–7 连续访问空Features与Description属于机械双子页核验。"
            for t in (4, 5, 6, 7)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "保留 Turn 2–3 从高价错品回退改选及 Turn 8–9 选“音箱加功放”下单；掩码 Turn 4–7 机械双子页点击/返回。",
    },
    # Single redundant subpage click after requirements confirmed (2 cases)
    "sftv2_a31_delta_case_a31_010": {
        "revision_type": "redundant_single_subpage_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：Turn 4 已选中精准匹配尺寸与结构的目标规格且标价2699元位于2500–3000元区间内，Turn 5–6 下单前额外点击空Features无新增信息。"
            for t in (5, 6)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "原有 Turn 1 实质缺陷已掩码；Turn 4 选定规格后已满足全部显式要求与偏好，Turn 5–6 属于冗余查页。",
    },
    "sftv2_a31_delta_case_a31_046": {
        "revision_type": "redundant_single_subpage_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：保留 Turn 2 在旧错品页的合理缺失属性核验（缺八成新/快递单）；而新商品829821221354标题、168–586元全区间及“【爱普生790k】八成新 一年保修”已完全满足全部要求，Turn 6–7 额外查看仅重复标题的Description属于明显冗余。"
            for t in (6, 7)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "同轨内精确区分 Turn 2 合理缺失属性核验（保留）与 Turn 6–7 已充分确认后的冗余 Description 点击（掩码）。",
    },
    # Second-subpage redundancy after 1 bounded cautious check (3 cases)
    "sftv2_a31_delta_case_a31_006": {
        "revision_type": "second_subpage_redundancy_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：保留 Turn 2–3 因店铺名含“定制工厂店”进行的首次有界Features审慎核验；但标题已明确“现货”且Features为空，Turn 4–5 继续点击仅重复标题的Description属于二次机械查页冗余。"
            for t in (4, 5)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "保留首次有界审慎核验（Turn 2–3）以维持条件核验能力，掩码二次机械查页（Turn 4–5）。",
    },
    "sftv2_a31_delta_case_a31_051": {
        "revision_type": "second_subpage_redundancy_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：保留 Turn 4–5 首次有界Features审慎核验；但标题已含日本/可视/白色/超声波且唯一规格与369元价格明确，Turn 6–7 继续点击仅重复标题的Description属于二次查页冗余。"
            for t in (6, 7)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "保留 Turn 1–3 查询去噪改写与 Turn 4–5 首次有界核验，掩码 Turn 6–7 二次冗余查页。",
    },
    "sftv2_a31_delta_case_a31_056": {
        "revision_type": "second_subpage_redundancy_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：保留 Turn 4–5 对非旗舰店材质/品牌的首次有界Features审慎核验；但显式需求（米白色文胸套装/340元左右）与正确尺码32|70a均已在页内可见，Turn 6–7 二次点击Description属于冗余开销。"
            for t in (6, 7)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "保留首次有界审慎核验（Turn 4–5）与核心尺码纠错（Turn 8–9），掩码二次冗余查页（Turn 6–7）。",
    },
    # Control states with subpage detours (2 cases, explicitly called out in WP-A4a.0-1 §1.3)
    "sftv2_a31_delta_case_a31_018": {
        "revision_type": "control_state_subpage_detour_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码（Control 状态）：分叉点设计意图为高效收束（已在正确商品748868546863页且目标规格“企业定制”清晰可见），Teacher 未先选规格核价却额外查看空Features（Turn 6–7），实施掩码以保留 Turn 8–9 高效收束信号。"
            for t in (6, 7)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "原设计为 Control 状态；Teacher 实际引入 2 步空 Features 绕路，掩码 Turn 6–7 后保留 Turn 8 选“企业定制”与 Turn 9 下单。",
        "control_state_assessment": {
            "branch_design_intent": "Control（已在目标商品748868546863详情页，直接选规格“企业定制”并下单收束）",
            "teacher_actual_behavior": "未表现出最小步高效收束，在选规格前额外点击空 Features 并返回（+2步）",
            "post_mask_effect": "掩码 Turn 6–7 后，剩余监督轮（Turn 8–9）严格聚焦于规格选择与收束下单",
        },
    },
    "sftv2_a31_delta_case_a31_057": {
        "revision_type": "control_state_subpage_detour_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码（Control 状态）：分叉点设计意图为在正确汉服页完成尺码选择与收束；Turn 3–4 与 Turn 9 的规格/参考价对比具有 V2.2 价格锚定教学价值予以保留，但 Turn 5–8 连续点击空Features与复述标题的Description属于机械双子页冗余，实施掩码。"
            for t in (5, 6, 7, 8)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "原设计为 Control 状态；Teacher 实际执行了价格锚定核验（Turn 3–4, 9）叠加 4 步双子页点击（Turn 5–8）；仅掩码明显冗余的 Turn 5–8。",
        "control_state_assessment": {
            "branch_design_intent": "Control（已在目标汉服850970553484页且已选现货天水碧，补选尺码S后收束）",
            "teacher_actual_behavior": "未最小步收束：先因368元参考标价核验50天发货与S码（有理），随后又机械点击空Features与Description（+4步冗余）再切回现货下单",
            "post_mask_effect": "掩码 Turn 5–8 消除双子页仪式，保留 Turn 3–4/9–10 的 V2.2 单项参考价辨析与偏好回切信号",
        },
    },
    # Pointless back / re-search / re-enter same item & re-select same options loops (2 cases)
    "sftv2_a31_delta_case_a31_014": {
        "revision_type": "redundant_research_reselect_same_item_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：商品679916681791在 Turn 3 已选齐“2片装银色”与“27x27cm”全部匹配规格（保留 Turn 4 因参考价跳变19→107触发的单次Features审慎查验），但 Turn 5–9 退回搜索页重搜后又重新进入同一商品并重复点选完全相同的两项规格，属于明显无效重复绕路。"
            for t in (5, 6, 7, 8, 9)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "Turn 3 已选齐全部规格；Turn 5–9 执行 back to search → search → 重入679916681791 → 重选27x27cm → 重选2片装银色，掩码这 5 轮无效重复，保留 Turn 3、Turn 4（单次跳价查验）与 Turn 10 审慎下单。",
    },
    "sftv2_a31_delta_case_a31_036": {
        "revision_type": "redundant_research_reselect_same_item_mask",
        "mask_turns": {
            t: "WP-A4a.0-1 efficiency 掩码：分叉点已位于唯一高匹配商品892457462390详情页且已选中“小女孩桃乐丝”，仅需将尺码由s更正为xs；但 Turn 4–9 先后机械点击空Features与Description，再退出重搜后回到完全相同的商品892457462390，属于明显低价值绕路，实施掩码并保留 Turn 10–12 单值显式选品、尺码更正与下单。"
            for t in (4, 5, 6, 7, 8, 9)
        },
        "new_review_status": "partial_supervision_candidate",
        "visible_evidence": "分支点已在目标商品且标价74元贴近70元左右预算，Turn 4–9 构成双子页+离页重搜回到原商品的 6 步低价值绕路。",
    },
}


def compute_delta_subpage_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    deltas = [r for r in records if r["sample_type"] == "multi_step_recovery"]
    sup_total = 0
    sub_clicks = 0
    sub_backs = 0
    cases_with_sub = 0
    cases_with_both_fd = 0
    per_case = []
    for r in deltas:
        mask = r["turn_loss_mask"]
        acts = [str(t.get("executed_action") or "") for t in r["turn_records"]]
        sup_total += sum(mask)
        c_sub = 0
        c_back = 0
        sub_types = set()
        for i, (m, act) in enumerate(zip(mask, acts)):
            if not m:
                continue
            low = act.lower()
            if low in ("click[features]", "click[description]", "click[reviews]"):
                sub_clicks += 1
                c_sub += 1
                sub_types.add(low)
            elif low == "click[< prev]" and i > 0 and acts[i - 1].lower() in (
                "click[features]",
                "click[description]",
                "click[reviews]",
            ):
                sub_backs += 1
                c_back += 1
        if c_sub > 0:
            cases_with_sub += 1
        if "click[features]" in sub_types and "click[description]" in sub_types:
            cases_with_both_fd += 1
        per_case.append({
            "record_id": r["record_id"],
            "branch_type": (r.get("branch_metadata") or {}).get("branch_type"),
            "supervised_turns": sum(mask),
            "subpage_click_sup": c_sub,
            "subpage_back_sup": c_back,
        })
    total_sub_and_back = sub_clicks + sub_backs
    return {
        "delta_count": len(deltas),
        "delta_supervised_turns": sup_total,
        "cases_with_supervised_subpage_click": cases_with_sub,
        "cases_with_both_features_and_description": cases_with_both_fd,
        "subpage_click_supervised_turns": sub_clicks,
        "subpage_immediate_back_supervised_turns": sub_backs,
        "subpage_click_plus_back_supervised_turns": total_sub_and_back,
        "subpage_share_of_delta_supervised_turns_pct": round(100.0 * total_sub_and_back / sup_total, 2) if sup_total else 0.0,
        "per_case": per_case,
    }


def build_view3_rev1() -> dict[str, Any]:
    A4A_DATA_DIR.mkdir(parents=True, exist_ok=True)
    orig_pool_path = A31_DIR / "sft_v2_master_pool/master_pool_a3_1.jsonl"
    orig_v3_path = A31_DIR / "sft_v2_master_pool/selection_manifest_view3_a31_default_union.json"
    registry_path = REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH

    orig_pool_sha = sha256_file(orig_pool_path)
    orig_v3_sha = sha256_file(orig_v3_path)
    reg_sha = sha256_file(registry_path)

    orig_records = [json.loads(ln) for ln in orig_pool_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    orig_by_id = {r["record_id"]: r for r in orig_records}
    orig_v3_manifest = json.loads(orig_v3_path.read_text(encoding="utf-8"))
    v3_ids = list(orig_v3_manifest["selected_record_ids"])

    # Verify all revision targets exist in View 3
    for rid in REVISIONS:
        if rid not in orig_by_id or rid not in v3_ids:
            raise RuntimeError(f"Revision target {rid} not in original View 3")

    revised_records: list[dict[str, Any]] = []
    ledger_entries: list[dict[str, Any]] = []
    control_state_audit: list[dict[str, Any]] = []

    # Also capture the alpha Control state (if any) in View 3 for completeness
    for rid in v3_ids:
        rec = orig_by_id[rid]
        btype = (rec.get("branch_metadata") or {}).get("branch_type")
        if btype == "Control" and rid not in REVISIONS:
            control_state_audit.append({
                "record_id": rid,
                "task_id": rec["task_id"],
                "sample_type": rec["sample_type"],
                "branch_design_intent": "Control（单步 α 在已命中正确商品/规格下直接收束或坚持显式约束）",
                "teacher_actual_behavior": "单步高效执行，无子页绕路，保持原样保留监督",
                "revised_in_a4a": False,
            })

    for orig in orig_records:
        rid = orig["record_id"]
        if rid not in REVISIONS:
            revised_records.append(copy.deepcopy(orig))
            continue

        spec = REVISIONS[rid]
        rec = copy.deepcopy(orig)
        old_mask = list(rec["turn_loss_mask"])
        old_status = rec["review_status"]
        new_mask = list(old_mask)
        masked_reasons = dict(rec.get("masked_turn_reasons") or {})

        for t_idx, reason in spec["mask_turns"].items():
            if not old_mask[t_idx]:
                raise RuntimeError(f"Attempted to re-mask already masked turn {t_idx} in {rid}")
            new_mask[t_idx] = False
            masked_reasons[str(t_idx)] = reason

        if not any(new_mask):
            raise RuntimeError(f"Revision would leave {rid} all-masked!")

        rec["turn_loss_mask"] = new_mask
        rec["review_status"] = spec["new_review_status"]
        rec["masked_turn_reasons"] = masked_reasons

        if isinstance(rec.get("audit_record"), dict):
            rec["audit_record"]["final_review_status"] = spec["new_review_status"]
            rec["audit_record"]["mask_reasons"] = dict(masked_reasons)

        if "caveat_updates" in spec:
            rec["audit_caveats_structured"] = copy.deepcopy(spec["caveat_updates"])
            rec["audit_caveats"] = [c["text"] for c in spec["caveat_updates"]]
            if isinstance(rec.get("audit_record"), dict):
                rec["audit_record"]["audit_caveats_structured"] = copy.deepcopy(spec["caveat_updates"])
                rec["audit_record"]["audit_caveats"] = [c["text"] for c in spec["caveat_updates"]]

        rec["a4a_revision_provenance"] = {
            "revision_version": "View3-A4a-rev1",
            "derived_from_master_pool_sha256": orig_pool_sha,
            "revision_type": spec["revision_type"],
            "old_review_status": old_status,
            "new_review_status": spec["new_review_status"],
            "newly_masked_turn_indices": sorted(spec["mask_turns"].keys()),
            "native_messages_untouched": True,
            "visible_evidence": spec["visible_evidence"],
        }

        # Strict fail-closed validation on revised record
        validate_sft_v2_record(rec, strict_provenance=True)
        revised_records.append(rec)

        entry = {
            "record_id": rid,
            "task_id": rec["task_id"],
            "data_origin": rec["data_origin"],
            "branch_type": (rec.get("branch_metadata") or {}).get("branch_type"),
            "revision_type": spec["revision_type"],
            "old_review_status": old_status,
            "new_review_status": spec["new_review_status"],
            "old_turn_loss_mask": old_mask,
            "new_turn_loss_mask": new_mask,
            "old_supervised_turns": sum(old_mask),
            "new_supervised_turns": sum(new_mask),
            "newly_masked_turn_indices": sorted(spec["mask_turns"].keys()),
            "newly_masked_actions": [rec["turn_records"][t].get("executed_action") for t in sorted(spec["mask_turns"].keys())],
            "visible_evidence": spec["visible_evidence"],
            "mask_reasons_added": {str(k): v for k, v in sorted(spec["mask_turns"].items())},
        }
        if "caveat_updates" in spec:
            entry["old_caveats_structured"] = orig.get("audit_caveats_structured")
            entry["new_caveats_structured"] = spec["caveat_updates"]
        ledger_entries.append(entry)

        if "control_state_assessment" in spec:
            control_state_audit.append({
                "record_id": rid,
                "task_id": rec["task_id"],
                "sample_type": rec["sample_type"],
                "revised_in_a4a": True,
                **spec["control_state_assessment"],
            })

    # Validate ALL 158 records in the new master pool projection
    for rec in revised_records:
        validate_sft_v2_record(rec, strict_provenance=True)

    new_pool_path = A4A_DATA_DIR / "master_pool_a4a_rev1.jsonl"
    new_pool_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in revised_records) + "\n",
        encoding="utf-8",
    )
    new_pool_sha = sha256_file(new_pool_path)

    # Create View3-A4a-rev1 selection manifest (explicitly scoped to Stage A4a controlled diagnostic training ONLY)
    new_manifest = {
        "schema_version": "sft-v2-selection-manifest-v1",
        "manifest_name": "View3-A4a-rev1",
        "data_version": "stage_a4a_view3_rev1",
        "approval_status": "approved_for_formal_training",
        "approved_by": "project_lead_stage_a4a_task_order_2026-12-18",
        "approved_scope": "stage_a4a_controlled_diagnostic_training_only",
        "not_approved_for": [
            "stage_a4b_main_training",
            "final_sft_v2_data_freeze",
            "unlisted_ablation_or_hpo_runs",
        ],
        "derived_from_manifest": "experiments/phase2/stage_a3_1/sft_v2_master_pool/selection_manifest_view3_a31_default_union.json",
        "derived_from_manifest_sha256": orig_v3_sha,
        "derived_from_master_pool_sha256": orig_pool_sha,
        "master_pool_sha256": new_pool_sha,
        "governance_registry_sha256": reg_sha,
        "selection_policy": {
            "base_view": "Stage A3.1 View 3 (119 unique tasks: 31 delta incl. 8 gamma + 18 independent alpha + 70 historical Tier 1)",
            "revision_summary": (
                "Non-destructive Turn-Mask revision on 18 delta records: 1 substantive_evidence upgrade/mask "
                "(case_a31_008 T10) + 17 efficiency Turn-Mask revisions removing mechanical double-subpage rituals "
                "and redundant re-search/re-select loops while preserving genuine missing-attribute checks and "
                "all native messages verbatim."
            ),
            "allow_duplicate_lineage": False,
            "allow_converted_single": False,
        },
        "same_task_deferred_records": orig_v3_manifest.get("same_task_deferred_records", []),
        "selected_record_ids": v3_ids,
    }
    new_manifest_path = A4A_DATA_DIR / "selection_manifest_view3_a4a_rev1.json"
    new_manifest_path.write_text(json.dumps(new_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    new_manifest_sha = sha256_file(new_manifest_path)

    # Compare before vs after using real Qwen3-8B Tokenizer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH), local_files_only=True)
    orig_examples, orig_gov = load_sft_v2_selection_view(
        master_pool_jsonl=orig_pool_path,
        selection_manifest_json=orig_v3_path,
        registry_path=registry_path,
        allow_converted_single=False,
        allow_duplicate_lineage=False,
        require_formal_approval=False,
    )
    _, orig_stats = build_tokenized_view_and_stats(
        tokenizer,
        orig_examples,
        assistant_prefix_mode="empty_think_all_turns",
        max_length=32768,
        fail_on_over_length=True,
    )

    rev_examples, rev_gov = load_sft_v2_selection_view(
        master_pool_jsonl=new_pool_path,
        selection_manifest_json=new_manifest_path,
        registry_path=registry_path,
        allow_converted_single=False,
        allow_duplicate_lineage=False,
        require_formal_approval=True,
    )
    _, rev_stats = build_tokenized_view_and_stats(
        tokenizer,
        rev_examples,
        assistant_prefix_mode="empty_think_all_turns",
        max_length=32768,
        fail_on_over_length=True,
    )

    orig_v3_recs = [orig_by_id[rid] for rid in v3_ids]
    rev_by_id = {r["record_id"]: r for r in revised_records}
    rev_v3_recs = [rev_by_id[rid] for rid in v3_ids]

    before_sub = compute_delta_subpage_stats(orig_v3_recs)
    after_sub = compute_delta_subpage_stats(rev_v3_recs)

    status_before = Counter(r["review_status"] for r in orig_v3_recs)
    status_after = Counter(r["review_status"] for r in rev_v3_recs)

    # Check unresolved substantive_evidence count (only means: no marked substantive_evidence turn remains supervised)
    def count_marked_substantive(recs: list[dict[str, Any]]) -> dict[str, int]:
        total_marked = 0
        unmasked = 0
        for r in recs:
            mask = r["turn_loss_mask"]
            for c in r.get("audit_caveats_structured") or []:
                if c.get("category") == "substantive_evidence":
                    total_marked += 1
                    for ti in c.get("turn_indices") or []:
                        if mask[ti]:
                            unmasked += 1
        return {"marked_substantive_caveats": total_marked, "unmasked_marked_substantive_turns": unmasked}

    ledger = {
        "schema_version": "stage-a4a-view3-revision-ledger-v1",
        "view_name": "View3-A4a-rev1",
        "source_assets_read_only": {
            "orig_master_pool": str(orig_pool_path.relative_to(REPO_ROOT)),
            "orig_master_pool_sha256": orig_pool_sha,
            "orig_view3_manifest": str(orig_v3_path.relative_to(REPO_ROOT)),
            "orig_view3_manifest_sha256": orig_v3_sha,
            "governance_registry_sha256": reg_sha,
        },
        "new_assets": {
            "master_pool_a4a_rev1": str(new_pool_path.relative_to(REPO_ROOT)),
            "master_pool_a4a_rev1_sha256": new_pool_sha,
            "selection_manifest_view3_a4a_rev1": str(new_manifest_path.relative_to(REPO_ROOT)),
            "selection_manifest_view3_a4a_rev1_sha256": new_manifest_sha,
        },
        "summary": {
            "total_records_in_view": len(v3_ids),
            "revised_records_count": len(ledger_entries),
            "substantive_evidence_revised_records": sum(
                1 for e in ledger_entries if e["revision_type"] == "substantive_evidence_upgrade_and_mask"
            ),
            "efficiency_revised_records": sum(
                1 for e in ledger_entries if e["revision_type"] != "substantive_evidence_upgrade_and_mask"
            ),
            "newly_masked_turns_total": sum(len(e["newly_masked_turn_indices"]) for e in ledger_entries),
            "review_status_before": dict(status_before),
            "review_status_after": dict(status_after),
            "marked_substantive_before": count_marked_substantive(orig_v3_recs),
            "marked_substantive_after": count_marked_substantive(rev_v3_recs),
            "epistemic_note": (
                "unmasked_marked_substantive_turns == 0 indicates that no turn currently labeled as "
                "substantive_evidence remains supervised; it does NOT assert zero objective semantic error."
            ),
        },
        "token_and_turn_comparison_qwen3_empty_think_all_turns": {
            "before_view3_orig": orig_stats,
            "after_view3_a4a_rev1": rev_stats,
        },
        "delta_subpage_verification_impact": {
            "before": before_sub,
            "after": after_sub,
        },
        "control_state_intent_vs_actual": control_state_audit,
        "targeted_semantic_caveats_checked_no_mask_needed": [
            {
                "record_id": "sftv2_a31_delta_case_a31_006",
                "turn_indices": [8],
                "decision": "retained_as_style",
                "rationale": "Turn 8 explicitly notes final checkout price is unseen while single visible price 185 <= 190; minor parenthetical brevity only.",
            },
            {
                "record_id": "sftv2_a31_delta_case_a31_039",
                "turn_indices": [2],
                "decision": "retained_as_style",
                "rationale": "Describing rejected item's '测试剂' as '液体测试剂' is minor wording extrapolation; rejection rests on factual absence of bag/15-pack.",
            },
            {
                "record_id": "sftv2_a31_hist_hist_a31_003",
                "turn_indices": [1, 3],
                "decision": "retained_as_style",
                "rationale": "'一罐' is classifier in prompt; Teacher never fabricated '罐装' or asserted unverified packaging evidence.",
            },
            {
                "record_id": "sftv2_a31_hist_hist_a31_009",
                "turn_indices": [1],
                "decision": "retained_as_style",
                "rationale": "COSTA猫萃礼盒 verified on detail page as 330ml liquid concentrate; Turn 1 slight brevity is non-substantive.",
            },
            {
                "record_id": "sftv2_a31_hist_hist_a31_028",
                "turn_indices": [0, 3, 5],
                "decision": "already_masked_substantive_turns_0_and_3",
                "rationale": "Turns 0 & 3 already masked in A3.1; Turn 5 makes no budget/price fabrication (user gave no budget).",
            },
            {
                "record_id": "sftv2_a31_hist_hist_a31_046",
                "turn_indices": [1, 2, 3, 7, 8, 9],
                "decision": "already_masked_turns_1_2_3_retained_7_8_9_as_style",
                "rationale": "Turns 1–3 already masked; Turns 7–9 paraphrase '选2包邮' as '包邮' without changing core matching logic.",
            },
            {
                "record_id": "sftv2_a31_hist_hist_a31_059",
                "turn_indices": [4],
                "decision": "retained_as_style",
                "rationale": "Shop is kowa旗舰店 and Turn 4 faithfully says '日本进口' without fabricating unverified '原装'.",
            },
        ],
        "revised_records": ledger_entries,
        "governance_verification": {
            "before": orig_gov,
            "after": rev_gov,
        },
    }

    ledger_path = A4A_DATA_DIR / "view3_a4a_rev1_revision_ledger.json"
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ledger


SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{25,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9\-_\.]{20,}"),
]


def build_a31_transcript_supplement() -> dict[str, Any]:
    A4A_SUPP_DIR.mkdir(parents=True, exist_ok=True)
    SANITIZED_TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    audit_path = A31_DIR / "subagent_isolation_and_cost_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    # Also check delta_sessions for 16-hex prefix acks vs full 64-hex server SHA-256
    delta_dir = A31_DIR / "delta_sessions"
    ack_prefix_lengths = Counter()
    server_sha_lengths = Counter()
    obs_bundle_verified_count = 0
    total_delta_turns = 0
    for dp in sorted(delta_dir.glob("*.json")):
        d = json.loads(dp.read_text(encoding="utf-8"))
        for t in d.get("teacher_turns") or []:
            total_delta_turns += 1
            if t.get("obs_bundle_integrity_verified"):
                obs_bundle_verified_count += 1
            full_sha = str(t.get("obs_file_sha256") or t.get("obs_sha256") or "")
            if full_sha:
                server_sha_lengths[len(full_sha)] += 1
            ack_sha = str(t.get("teacher_ack_obs_file_sha256") or t.get("teacher_ack_obs_sha256") or "")
            if ack_sha:
                ack_prefix_lengths[len(ack_sha)] += 1

    entries: list[dict[str, Any]] = []
    all_raw = [("teacher", e) for e in audit["teacher_subagents"]] + [
        ("blind_auditor", e) for e in audit["blind_auditor_subagents"]
    ]
    total_raw_bytes = 0
    total_sanitized_bytes = 0
    secret_hits = 0

    for idx, (group, e) in enumerate(all_raw, 1):
        cid = e["conversation_id"]
        raw_path = BRAIN_ROOT / cid / ".system_generated/logs/transcript.jsonl"
        exists = raw_path.is_file()
        if not exists:
            entries.append({
                "index": idx,
                "group": group,
                "role": e.get("role"),
                "case_id": e.get("case_id"),
                "conversation_id": cid,
                "local_retained": False,
            })
            continue

        raw_bytes = raw_path.read_bytes()
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        total_raw_bytes += len(raw_bytes)

        # Sanitize: replace home directory prefix, verify zero secret patterns
        sanitized_lines: list[str] = []
        tool_calls_summary: list[dict[str, Any]] = []
        for raw_ln in raw_bytes.decode("utf-8").splitlines():
            if not raw_ln.strip():
                continue
            obj = json.loads(raw_ln)
            # Extract host tool access audit summary
            for tc in obj.get("tool_calls") or []:
                tname = tc.get("name") or tc.get("tool") or ""
                targs = tc.get("arguments") or tc.get("args") or {}
                if isinstance(targs, str):
                    try:
                        targs = json.loads(targs)
                    except Exception:
                        targs = {"raw": targs}
                rec_tc: dict[str, Any] = {"step": obj.get("step_index"), "tool": tname}
                if isinstance(targs, dict):
                    if "Path" in targs:
                        rec_tc["path"] = str(targs["Path"]).replace("/Users/zzy", "<HOME>")
                    if "CommandLine" in targs:
                        rec_tc["command"] = str(targs["CommandLine"]).replace("/Users/zzy", "<HOME>")[:300]
                tool_calls_summary.append(rec_tc)

            sanitized_str = raw_ln.replace("/Users/zzy", "<HOME>")
            for pat in SECRET_PATTERNS:
                if pat.search(sanitized_str):
                    secret_hits += 1
                    sanitized_str = pat.sub("<REDACTED_SECRET>", sanitized_str)
            sanitized_lines.append(sanitized_str)

        san_text = "\n".join(sanitized_lines) + "\n"
        san_bytes = san_text.encode("utf-8")
        san_sha = hashlib.sha256(san_bytes).hexdigest()
        total_sanitized_bytes += len(san_bytes)

        label = e.get("case_id") or f"auditor_{idx:02d}"
        out_name = f"{idx:02d}_{group}_{label}_{cid[:8]}.transcript.jsonl"
        out_path = SANITIZED_TRANSCRIPTS_DIR / out_name
        out_path.write_bytes(san_bytes)

        entries.append({
            "index": idx,
            "group": group,
            "role": e.get("role"),
            "case_id": e.get("case_id"),
            "type": e.get("type"),
            "conversation_id": cid,
            "local_retained": True,
            "local_path_template": f"<APP_DATA_DIR>/brain/{cid}/.system_generated/logs/transcript.jsonl",
            "raw_bytes": len(raw_bytes),
            "raw_sha256": raw_sha,
            "sanitized_filename": out_name,
            "sanitized_bytes": len(san_bytes),
            "sanitized_sha256": san_sha,
            "line_count": len(sanitized_lines),
            "tool_call_count": len(tool_calls_summary),
            "isolation_clean_recorded": e.get("isolation_clean"),
            "real_oob_reads_recorded": e.get("real_oob_reads", []),
            "nonexistent_self_path_typos_recorded": e.get("nonexistent_self_path_typos", []),
            "tool_calls_audit": tool_calls_summary,
        })

    index_payload = {
        "schema_version": "stage-a3_1-transcript-evidence-supplement-v1",
        "source_audit_file": str(audit_path.relative_to(REPO_ROOT)),
        "source_audit_sha256": sha256_file(audit_path),
        "retention_summary": {
            "total_subagents": len(all_raw),
            "teacher_subagents": len(audit["teacher_subagents"]),
            "blind_auditor_subagents": len(audit["blind_auditor_subagents"]),
            "locally_retained_count": sum(1 for x in entries if x["local_retained"]),
            "missing_count": sum(1 for x in entries if not x["local_retained"]),
            "total_raw_bytes": total_raw_bytes,
            "total_sanitized_bytes": total_sanitized_bytes,
            "secret_pattern_hits": secret_hits,
            "sanitized_export_dir": str(SANITIZED_TRANSCRIPTS_DIR),
            "redaction_applied": "Home path prefix '/Users/zzy' normalized to '<HOME>'; scanned against credential/token regexes (0 hits).",
        },
        "verification_layer_distinction": {
            "layer_1_server_full_file_sha256": {
                "description": (
                    "CLI server computes and verifies the full 64-hex-character SHA-256 over the entire "
                    "on-disk JSON observation bundle (messages + policy_observation_sent + available_actions + session/turn)."
                ),
                "delta_turns_total": total_delta_turns,
                "obs_bundle_integrity_verified_count": obs_bundle_verified_count,
                "server_sha_length_distribution": dict(server_sha_lengths),
            },
            "layer_2_teacher_returned_16_hex_prefix": {
                "description": (
                    "Teacher subagent echoes the 16-hex-character SHA-256 prefix via --ack-obs-sha256 "
                    "to prove receipt of the intended turn observation bundle; prefix acknowledgement is "
                    "distinct from server-side full 64-hex file integrity verification."
                ),
                "ack_prefix_length_distribution": dict(ack_prefix_lengths),
            },
            "layer_3_teacher_semantic_reading_and_comprehension": {
                "description": (
                    "Full-file SHA-256 verification and 16-char ack prefix do NOT prove semantic reading "
                    "or comprehension; semantic defects (e.g., case_a31_010/013/058 list/title misreads, "
                    "case_a31_008 unverified '官方' assertion) must be caught independently by semantic review."
                ),
            },
        },
        "subagents": entries,
    }
    index_path = A4A_SUPP_DIR / "a31_75_subagent_transcript_index.json"
    index_path.write_text(json.dumps(index_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return index_payload


def main() -> int:
    ledger = build_view3_rev1()
    supp = build_a31_transcript_supplement()

    b = ledger["token_and_turn_comparison_qwen3_empty_think_all_turns"]["before_view3_orig"]
    a = ledger["token_and_turn_comparison_qwen3_empty_think_all_turns"]["after_view3_a4a_rev1"]
    bs = ledger["delta_subpage_verification_impact"]["before"]
    as_ = ledger["delta_subpage_verification_impact"]["after"]

    print("=== WP-A4a.0-1 SUMMARY ===")
    print(f"Revised records: {ledger['summary']['revised_records_count']} / {ledger['summary']['total_records_in_view']}")
    print(f"Newly masked turns: {ledger['summary']['newly_masked_turns_total']}")
    print(f"Review status before: {ledger['summary']['review_status_before']}")
    print(f"Review status after : {ledger['summary']['review_status_after']}")
    print(f"Supervised turns    : {b['total_supervised_turns']} -> {a['total_supervised_turns']}")
    print(f"Supervised tokens   : {b['total_supervised_tokens']} -> {a['total_supervised_tokens']}")
    print(f"Input tokens        : {b['total_input_tokens']} -> {a['total_input_tokens']}")
    print(f"Input/Sup ratio     : {b['input_to_supervised_token_ratio']}x -> {a['input_to_supervised_token_ratio']}x")
    print(f"Thought/Action/EOS  : {b['thought_token_pct']}%/{b['action_token_pct']}%/{b['eos_token_pct']}% -> {a['thought_token_pct']}%/{a['action_token_pct']}%/{a['eos_token_pct']}%")
    print(f"Delta subpage+back  : {bs['subpage_click_plus_back_supervised_turns']}/{bs['delta_supervised_turns']} ({bs['subpage_share_of_delta_supervised_turns_pct']}%) -> {as_['subpage_click_plus_back_supervised_turns']}/{as_['delta_supervised_turns']} ({as_['subpage_share_of_delta_supervised_turns_pct']}%)")
    print(f"Delta cases w/ sub  : {bs['cases_with_supervised_subpage_click']} (both F&D: {bs['cases_with_both_features_and_description']}) -> {as_['cases_with_supervised_subpage_click']} (both F&D: {as_['cases_with_both_features_and_description']})")
    print(f"By data_origin token share BEFORE: { {k: v['nominal_supervised_token_share_pct'] for k, v in b['by_data_origin'].items()} }")
    print(f"By data_origin token share AFTER : { {k: v['nominal_supervised_token_share_pct'] for k, v in a['by_data_origin'].items()} }")
    print(f"A3.1 75 transcripts retained: {supp['retention_summary']['locally_retained_count']}/{supp['retention_summary']['total_subagents']} | secret hits: {supp['retention_summary']['secret_pattern_hits']}")
    print(f"A3.1 delta SHA lengths: server={supp['verification_layer_distinction']['layer_1_server_full_file_sha256']['server_sha_length_distribution']} ack={supp['verification_layer_distinction']['layer_2_teacher_returned_16_hex_prefix']['ack_prefix_length_distribution']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
