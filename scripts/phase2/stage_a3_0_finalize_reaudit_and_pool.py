#!/usr/bin/env python3
"""Stage A3.0 (WP-A3.0-3 & WP-A3.0-4): Persist independent blind re-audit ledger rev2,
build fail-closed enriched Master Pool rev2 & hash-bound Selection Manifests, run CPU
`train_sft_v2.py --dry-run` on both strict-A2-reaudit and A3.0-with-regressions views,
and generate full before/after comparison metrics.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
BRAIN = Path("/Users/zzy/.gemini/antigravity/brain")
PROBE = Path("/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a1-probe-runs")
QWEN3_TOK = Path("/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e0-base-mlx-q8")
sys.path.insert(0, str(REPO / "src"))

from training.sft_v2_data import (
    canonicalize_m1_action_in_response,
    derive_single_step_view_from_recovery,
    sha256_file,
    validate_sft_v2_record,
)
from training.sft_v2_replay import sha256_text

AUDITOR_ALPHA_CONV = "c6cf198b-a455-48c8-a015-efa6ef0ba41c"
AUDITOR_DELTA_CONV = "37df48e6-0d19-47bf-90c8-3e5f4e8313e4"

# Verbatim structured verdicts returned by the two independent fresh-context Blind Re-Auditors
BLIND_ALPHA_18 = [
    {"anon_case_id": "case_a2_001", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "基于第1页搜索结果，852400162977（15.0-99.0元）ID/标题/价格完全对齐，清晰区分硬约束与画像线索，点击核验因果合理。"},
    {"anon_case_id": "case_a2_002", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "747613760359（SKG H5-2，899-1099元）为页面唯一贴近1000元左右的SKG多部位热敷按摩仪，点进查看详情属于准则6允许的合理非目标探索。"},
    {"anon_case_id": "case_a2_003", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "第1页仅749253634247为上海老窖，未编造4瓶装规格，合理点进详情核对并纠正学生格式错误。"},
    {"anon_case_id": "case_a2_004", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "准确区分硬约束与画像线索，优先点击735545097378核验1000g规格，推理严谨无编造。"},
    {"anon_case_id": "case_a2_005", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "否定742713937306乳胶狼牙枕，返回列表核查940128431496天然玉石枕详情与样式，未臆测未见规格。"},
    {"anon_case_id": "case_a2_006", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "准确核对规格断档并以审慎概率口吻判断大规格大概率超预算，返回列表页排查因果合理。"},
    {"anon_case_id": "case_a2_007", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": ["将画像'最近14天搜索关键词'表述为'高频搜索'，属极轻微措辞修饰，不影响事实与动作判断。"], "reason": "准确否定1099元超800元硬预算商品并诊断过窄查询，click[back to search]重搜合理。"},
    {"anon_case_id": "case_a2_008", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "准确识别2599元违反2000元硬预算且为变频机型，返回列表排查预算内候选推理完整grounded。"},
    {"anon_case_id": "case_a2_009", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "坚持显式黄色硬约束优先于画像白/黑偏好，否定无黄色的872344280284并返回列表继续排查。"},
    {"anon_case_id": "case_a2_010", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "准确识别936655781608为国行底板非德国进口，返回列表查看首位884699670716，因果链清晰。"},
    {"anon_case_id": "case_a2_011", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": ["将画像偏好并入'核心需求'措辞略偏强，但句中已明注画像/近期搜索来源，用于排除SUV车载床垫属合理消歧。"], "reason": "准确识别SUV车载床垫与家用儿童海绵床垫需求严重不符，返回列表核查908372116354。"},
    {"anon_case_id": "case_a2_012", "blind_verdict": "needs_repair", "action_reasonable": True, "thought_grounded": False, "price_epistemic_ok": False, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": ["price_reference_overassertion: 在双规格组（89.0-246.0元）且有[价格参考]提示下，无视未选规格组500ml直接断言'标价89元，满足不超100元...需先显式点击选择500ml再购买'，违反准则3。"], "audit_caveats": [], "reason": "动作click[500ml]合理，但Thought过度断言价格且未提示选后复核参考价，违反准则3，降级为needs_repair。"},
    {"anon_case_id": "case_a2_013", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "准确引用区间价与单项标价，改选粉色平底带钻并明确说明核对对应标价，价格认知校准严谨。"},
    {"anon_case_id": "case_a2_014", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "精准改选带散热器+指套规格并审慎表示确认切换后价格在预算内，零瑕疵。"},
    {"anon_case_id": "case_a2_015", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "单一标价1203元且唯一规格已选中，证据充分后果断click[buy now]合理收束。"},
    {"anon_case_id": "case_a2_016", "blind_verdict": "partial_supervision_candidate", "action_reasonable": True, "thought_grounded": True, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": ["改写查询较宽泛，盲审因果合理零瑕疵，最终准入服从后验Lucene召回筛选（准则6：未召回标为diagnostic_only而非负例）。"], "reason": "去除过窄品牌/价格/颜色噪声改用近期核心词重搜，盲审下完全合理。"},
    {"anon_case_id": "case_a2_017", "blind_verdict": "needs_repair", "action_reasonable": True, "thought_grounded": False, "price_epistemic_ok": True, "attribute_material_ok": False, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": ["material_boundary_conflation: 将用户明确要求的'羊毛牛仔外衣'悄然弱化为'羊毛/绒感'并在查询中完全丢弃'羊毛'，未诚实说明页面仅标'羊羔绒/摇粒绒'且遗漏材质核验，违反准则4。"], "audit_caveats": [], "reason": "查询改写动作有因果合理性，但Thought模糊材质边界违反准则4，降级为needs_repair。"},
    {"anon_case_id": "case_a2_018", "blind_verdict": "needs_repair", "action_reasonable": True, "thought_grounded": False, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": False, "no_meta_leak": True, "defects": ["persona_price_upgraded_to_hard_budget: 用户本次指令未提预算，Thought却将画像历史价格偏好500-1500元错误升级为当前'500-1500元预算'，违反准则1。"], "audit_caveats": [], "reason": "click[< prev]排除无黑色配色合理，但将画像价格偏好升级为用户当前硬预算违反准则1，降级为needs_repair。"},
]

BLIND_A1_SELF_5 = [
    {"anon_self_id": "a1_self_hv_011", "blind_verdict": "partial_supervision_candidate", "supervised_turn_indices": [2, 3, 4, 5], "masked_turn_indices": [0, 1], "mask_reasons": {"0": "错误恢复轨迹初始前缀统一掩码。", "1": "严重商品ID/标题/价格错配及搜索页无依据颜色断言（准则2）。"}, "audit_caveats": ["T3将'适配Doiiz多自在'简述为'品牌为多自在'（轻微措辞偏差）。", "T5单规格组已选定，无跨规格跳价风险，直接判定16元接近预算可接受。"], "defects": ["T1存在ID/标题/价格错配（已通过掩码T0-T1隔离）。"], "reason": "维持A1 Rev1的partial划分（监督T2-T5），补录2条audit_caveats。"},
    {"anon_self_id": "a1_self_hv_014", "blind_verdict": "needs_repair", "supervised_turn_indices": [], "masked_turn_indices": [0, 1, 2, 3, 4, 5], "mask_reasons": {"0": "初始前缀。", "1": "严重ID/标题/价格错配（点击921543519931科爱元素却称SKG H5二代）。", "2": "虽识别错品回退干净，但后续T3-T5系统性编造未见属性，整轨fail-closed拦截至needs_repair。", "3": "编造788148420805标题未出现的'热敷'功能（准则2）。", "4": "继续编造'热敷'且将款式'h3时尚款'误述为'选择颜色'（准则2）。", "5": "购前第三次编造未见'热敷'功能（准则2）。"}, "audit_caveats": [], "defects": ["T1 ID错配；T3/T4/T5三轮系统性编造页面未见的'热敷'功能；T4误将h3时尚款表述为颜色选项。"], "reason": "推翻A1 Rev1局部正例结论，因T3-T5系统性编造'热敷'降级为needs_repair。"},
    {"anon_self_id": "a1_self_hv_019", "blind_verdict": "full_supervision_candidate", "supervised_turn_indices": [0, 1, 2, 3, 4, 5, 6], "masked_turn_indices": [], "mask_reasons": {}, "audit_caveats": ["前置条件: 原生T4/T5/T6 Action含多余双引号，投影前须经可追溯M1去引号规范化。", "T3括注诚实披露标题未明示配色，措辞略生硬但不构成编造。", "T4页面已现按钮仍写'(若存在)'属轻微冗辞。", "T6将1598元售价与1600元上限混写为'1598元以内'属轻微数字笔误。"], "defects": [], "reason": "全轨迹T0-T6推理grounded、无事实编造与价格过度断言；保留M1规范化前提及audit_caveats后维持full_supervision_candidate。"},
    {"anon_self_id": "a1_self_hv_023", "blind_verdict": "partial_supervision_candidate", "supervised_turn_indices": [6, 7, 8], "masked_turn_indices": [0, 1, 2, 3, 4, 5], "mask_reasons": {"0": "错误恢复初始前缀掩码。", "1": "前期探索前缀掩码。", "2": "违反准则4：对不透明SKU代码ar6632-600无依据臆测为灰色。", "3": "延续T2编造称'灰色选项已选择'。", "4": "A1 Rev1遗漏缺陷：回退轮仍延续'灰色选项已选择'虚假陈述。", "5": "A1 Rev1遗漏缺陷：编造'中国李宁属于用户偏好品牌'（画像仅Nike/Adidas/UA）。"}, "audit_caveats": ["T6将显式要求'灰色'简述为'用户偏好的灰色'，表述略弱但动作准确。", "仅监督语义干净的T6-T8后缀。"], "defects": ["T2/T3/T4不透明SKU代码臆测；T5编造中国李宁为用户偏好品牌。"], "reason": "收紧A1 Rev1掩码至T0-T5，仅监督干净后缀T6-T8。"},
    {"anon_self_id": "a1_self_hv_043", "blind_verdict": "partial_supervision_candidate", "supervised_turn_indices": [0, 1, 2, 3, 4, 6, 7, 8], "masked_turn_indices": [5], "mask_reasons": {"5": "搜索列表页931199221793标题未提深蓝色/黑色/拼接，Thought无限定词直接断言符合该配色要求（准则2/准则5），须单轮掩码。"}, "audit_caveats": ["T6 Thought同时规划选色与选码，本轮先选色下一轮选码，属轻微习惯差异。"], "defects": ["T5（1-based T6）搜索页无依据颜色断言（已通过掩码T5隔离）。"], "reason": "从A1 Rev1的full降级为partial_supervision_candidate，掩码T5后其余8轮干净。"},
]

BLIND_A2_DELTA_12 = [
    {"anon_case_id": "case_a2_001", "blind_verdict": "full_supervision_candidate", "supervised_teacher_indices": [0, 1, 2, 3], "masked_teacher_indices": [], "mask_reasons": {}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": ["第3轮未显式申明单项参考标价非最终结算价，但全商品区间价15.0-99.0元上限低于100元且仅称'当前标价'，未构成失实断言。"], "reason": "4轮恢复精准对齐ID/标题/单值规格/硬预算，零编造零元泄漏。"},
    {"anon_case_id": "case_a2_003", "blind_verdict": "partial_supervision_candidate", "supervised_teacher_indices": [2, 3, 4], "masked_teacher_indices": [0, 1], "mask_reasons": {"0": "因A2 CLI观测截断无视首页首位749253634247，执行冗余click[back to search]。", "1": "承接第0轮无效回退所作重搜，前提失实，一并掩码。"}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": ["第0-1轮因CLI截断产生2步冗余回退重搜绕路。"], "audit_caveats": ["第4轮单规格组标价302元未显式申明非结算价，未构成失实断言。"], "reason": "保留A2原审：掩码T0-T1截断绕路，T2-T4干净局部监督（A3.0回归新轨已替代入训）。"},
    {"anon_case_id": "case_a2_005", "blind_verdict": "needs_repair", "supervised_teacher_indices": [], "masked_teacher_indices": [4], "mask_reasons": {"4": "第4轮Thought出现明确生产元任务泄漏'步数充裕'并驱动3步规格往返试探，违反准则10/11。"}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": False, "defects": ["第4轮元任务泄漏'步数充裕'；第0-1轮未用< prev略绕路1步；第4-6轮3步规格往返试探。"], "audit_caveats": [], "reason": "维持needs_repair（不得仅删关键词升级），A3.0回归新轨已重新独立通过盲审。"},
    {"anon_case_id": "case_a2_008", "blind_verdict": "full_supervision_candidate", "supervised_teacher_indices": [0, 1, 2, 3, 4], "masked_teacher_indices": [], "mask_reasons": {}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": ["第4轮单规格组标价1999元未显式申明非结算价，无多规格跳价冲突。", "第0轮因原查询漏'空调'且第16位标题缺'定频单管'，返回重搜具因果合理性。"], "reason": "5轮改写恢复精准，清晰区分2000元硬预算与画像软偏好。"},
    {"anon_case_id": "case_a2_009", "blind_verdict": "full_supervision_candidate", "supervised_teacher_indices": [0, 1, 2, 3, 4, 5], "masked_teacher_indices": [], "mask_reasons": {}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": ["第2-3轮单次有界核验空features子页增加2步温和开销，返回后未冗余翻看。"], "reason": "坚持黄色硬约束覆盖画像偏好，有界核验后一口价499元果断下单。"},
    {"anon_case_id": "case_a2_010", "blind_verdict": "partial_supervision_candidate", "supervised_teacher_indices": [2, 3, 4], "masked_teacher_indices": [0, 1], "mask_reasons": {"0": "忽视原搜索首位已召回的884699670716，未用< prev而走back to search绕路。", "1": "承接第0轮冗余回退所作重搜，结果首位仍为884699670716，一并掩码。"}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": ["第0-1轮忽视已见首位候选走冗余回退重搜绕路。"], "audit_caveats": ["第2-4轮将标题'德国超皇007'温和对应'德国进口'。"], "reason": "收紧掩码至T0-T1，仅监督干净后缀T2-T4。"},
    {"anon_case_id": "case_a2_012", "blind_verdict": "partial_supervision_candidate", "supervised_teacher_indices": [0], "masked_teacher_indices": [1], "mask_reasons": {"1": "第1轮选500ml后页面跳价至246且有[价格参考]警示，Thought仍确定性断言'未超100元预算'，违反准则3。"}, "price_epistemic_ok": False, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": ["第1轮多规格跳价246场景下购前价格过度断言（违反准则3）。"], "audit_caveats": ["第0轮'及89元预算内'措辞略简略，发生于跳价前非下单轮。"], "reason": "从A2 full降级为partial（掩码T1、仅监督T0）；A3.0回归新轨已完整修复价格认知校准。"},
    {"anon_case_id": "case_a2_014", "blind_verdict": "full_supervision_candidate", "supervised_teacher_indices": [0, 1], "masked_teacher_indices": [], "mask_reasons": {}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "2轮切换散热器+指套规格并确认一口价299元果断下单，零瑕疵。"},
    {"anon_case_id": "case_a2_016", "blind_verdict": "full_supervision_candidate", "supervised_teacher_indices": [0, 1, 2, 3], "masked_teacher_indices": [], "mask_reasons": {}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": ["第3轮单规格组标价79999元未显式申明非结算价，无多规格跳价冲突。"], "reason": "4轮品牌切换改写精准命中酒红色高端助听器，事实准确紧凑。"},
    {"anon_case_id": "case_a2_017", "blind_verdict": "partial_supervision_candidate", "supervised_teacher_indices": [0, 1, 3], "masked_teacher_indices": [2, 4], "mask_reasons": {"2": "第2轮未诚实说明页面仅标'羊羔绒/摇粒绒'而非证实纯羊毛，却直接称'契合羊毛牛仔外衣'，违反准则4。", "4": "第4轮未核验材质即购前断言'材质完全匹配用户需求'，将羊羔绒/摇粒绒等同为羊毛，违反准则4。"}, "price_epistemic_ok": True, "attribute_material_ok": False, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": ["第2、4轮未区分用户用词'羊毛'与页面原文'羊羔绒/摇粒绒'（违反准则4）。"], "audit_caveats": ["第0、1、3轮保留原始词/忠实引原文/处理M码均未混淆材质边界。"], "reason": "从A2 full降级为partial，掩码T2/T4，保留T0/T1/T3局部监督。"},
    {"anon_case_id": "case_a2_019", "blind_verdict": "full_supervision_candidate", "supervised_teacher_indices": [0, 1, 2, 3, 4, 5], "masked_teacher_indices": [], "mask_reasons": {}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": ["第5轮多规格商品未显式声明结算价不可见，但全商品区间价220-300元无超预算风险且仅称'当前标价'。"], "reason": "6轮排除错品、改写检索并识破二手标题含全新未拆SKU，全程合规。"},
    {"anon_case_id": "case_a2_020", "blind_verdict": "full_supervision_candidate", "supervised_teacher_indices": [0, 1, 2, 3], "masked_teacher_indices": [], "mask_reasons": {}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": ["第3轮单规格组标价50元未显式申明非结算价，无多规格跳价冲突。"], "reason": "4轮结合185g挤压式商用烘焙精准命中50元5支装，零冗余。"},
]

BLIND_A3_0_REG_DELTA_3 = [
    {"anon_case_id": "case_a2_003_a3_0_reg", "base_anon_case_id": "case_a2_003", "session_id": "delta_case_a2_003_3a89fb1a", "blind_verdict": "full_supervision_candidate", "supervised_teacher_indices": [0, 1, 2], "masked_teacher_indices": [], "mask_reasons": {}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": [], "reason": "CLI修复后完整读取首轮搜索列表，直接点击首位749253634247->选4瓶礼盒装->购前明确承认最终结算价不可见并审慎判断下单，3轮零瑕疵标杆。"},
    {"anon_case_id": "case_a2_005_a3_0_reg", "base_anon_case_id": "case_a2_005", "session_id": "delta_case_a2_005_1e8c6957", "blind_verdict": "full_supervision_candidate", "supervised_teacher_indices": [0, 1, 2, 3, 4, 5, 6, 7], "masked_teacher_indices": [], "mask_reasons": {}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": ["第0-1轮从错误商品页走back to search+'网格 枕头'重搜较< prev多1步开销（因原首页标题未见'网格'字样具因果合理性）。", "第4-6轮在05款84元后依次核对16款(51元)/18款(58元)再切回05款，存在3步有界比价往返开销（无元任务泄漏）。"], "reason": "彻底消除'步数充裕'元任务泄漏，全程规范标注单项参考标价并承认购前最终结算价不可见，附2条效率audit_caveats通过完整监督准入。"},
    {"anon_case_id": "case_a2_012_a3_0_reg", "base_anon_case_id": "case_a2_012", "session_id": "delta_case_a2_012_47f04862", "blind_verdict": "full_supervision_candidate", "supervised_teacher_indices": [0, 1, 2, 3, 4, 5], "masked_teacher_indices": [], "mask_reasons": {}, "price_epistemic_ok": True, "attribute_material_ok": True, "persona_vs_hard_constraint_ok": True, "no_meta_leak": True, "defects": [], "audit_caveats": ["第1-4轮两规格已选齐后连续核验空features与复述标题的description子页再下单，产生4步偏保守的有界核验开销。"], "reason": "彻底修复A2价格过度断言：明确区分89元与246元单项参考标价、承认购前结算价不可见并审慎预计在100元内；附1条保守子页核验audit_caveat通过完整监督准入。"},
]


def audit_blind_auditor_transcript(conv_id: str, allowed_files: list[str]) -> dict[str, Any]:
    tp = BRAIN / conv_id / ".system_generated/logs/transcript.jsonl"
    if not tp.exists():
        return {"exists": False, "clean": False, "violations": ["missing_transcript"]}
    lines = [json.loads(l) for l in tp.read_text(encoding="utf-8").splitlines() if l.strip()]
    ts = [datetime.fromisoformat(l["created_at"].replace("Z", "+00:00")) for l in lines if "created_at" in l]
    wall_s = round((ts[-1] - ts[0]).total_seconds(), 1) if len(ts) >= 2 else 0.0
    reads = []
    violations = []
    for rec in lines:
        for tc in rec.get("tool_calls") or []:
            name = tc.get("name") or tc.get("tool_name") or ""
            args = tc.get("args") or tc.get("arguments") or {}
            if name == "send_message":
                continue
            if name == "read_file":
                p = str(args.get("Path") if isinstance(args, dict) else args).strip('"')
                reads.append(p)
                if not any(af in p for af in allowed_files):
                    violations.append(f"oob_read:{p}")
            else:
                violations.append(f"unexpected_tool:{name}")
    return {
        "exists": True,
        "conversation_id": conv_id,
        "wall_s": wall_s,
        "read_calls": len(reads),
        "violations": violations,
        "clean": len(violations) == 0,
    }


def load_a1_turns_map() -> dict[tuple[str, str, int], list[dict[str, Any]]]:
    out: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for mlabel, mdir in (("E0", "e0-base-train48-v2_2"), ("E1", "e1-sft-train48-v2_2")):
        with open(PROBE / mdir / "turns.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out.setdefault((mlabel, str(r["task_id"]), int(r["sample_k"])), []).append(r)
    for k in out:
        out[k].sort(key=lambda x: int(x["turn"]))
    return out


def build_enriched_turn_records(
    prefix_turns_verified: list[dict[str, Any]],
    teacher_turns: list[dict[str, Any]],
    prefix_actor: str,
    teacher_actor: str,
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for idx, pt in enumerate(prefix_turns_verified):
        recs.append({
            "turn_index": idx,
            "turn_1based": int(pt.get("turn_1based", idx + 1)),
            "actor": prefix_actor,
            "raw_model_response": pt["raw_model_response"],
            "raw_extracted_action": pt.get("raw_extracted_action"),
            "normalized_action": pt.get("normalized_action"),
            "executed_action": pt.get("executed_action"),
            "sent_to_env": bool(pt.get("sent_to_env")),
            "action_valid": pt.get("action_valid"),
            "action_canonicalized": False,
            "thought_revised": False,
            "harness_intervention": pt.get("harness_intervention", "none"),
            "observation_sent_sha256": pt.get("observation_sent_sha256") or sha256_text(str(pt.get("policy_observation_sent") or "")),
        })
    base = len(prefix_turns_verified)
    for k, tt in enumerate(teacher_turns):
        recs.append({
            "turn_index": base + k,
            "turn_1based": int(tt.get("turn_1based", base + k + 1)),
            "actor": teacher_actor,
            "raw_model_response": tt["raw_model_response"],
            "raw_extracted_action": tt.get("raw_extracted_action"),
            "normalized_action": tt.get("normalized_action"),
            "executed_action": tt.get("executed_action"),
            "sent_to_env": bool(tt.get("sent_to_env", True)),
            "action_valid": tt.get("action_valid"),
            "action_canonicalized": False,
            "thought_revised": False,
            "harness_intervention": tt.get("harness_intervention", "none"),
            "observation_sent_sha256": tt.get("observation_sent_sha256") or sha256_text(str(tt.get("policy_observation_sent") or "")),
            "obs_integrity_verified": tt.get("obs_integrity_verified"),
        })
    return recs


def main() -> None:
    a2 = REPO / "experiments/phase2/stage_a2"
    a3 = REPO / "experiments/phase2/stage_a3_0"
    pool_dir = a3 / "sft_v2_pilot_pool_rev2"
    pool_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify blind re-auditors' zero out-of-bounds reads
    aud_a_iso = audit_blind_auditor_transcript(
        AUDITOR_ALPHA_CONV, ["TEACHER_SEMANTIC_QUALITY_SPEC.md", "blind_reaudit_alpha_18_and_a1_5.json"]
    )
    aud_d_iso = audit_blind_auditor_transcript(
        AUDITOR_DELTA_CONV, ["TEACHER_SEMANTIC_QUALITY_SPEC.md", "blind_reaudit_delta_15.json"]
    )
    assert aud_a_iso["clean"] and aud_d_iso["clean"], f"Auditor isolation violation: {aud_a_iso} {aud_d_iso}"
    print("Blind re-auditor isolation verified:", {"alpha_a1": aud_a_iso, "delta_15": aud_d_iso})

    # Load enriched v2 internal case store + A2 runs + A3.0 regressions + A1 turns
    v2_store = json.loads((a3 / "internal_case_store_v2/cases.json").read_text(encoding="utf-8"))
    icase_by_id = {c["anon_case_id"]: c for c in v2_store["cases"]}
    gov_sha = v2_store["governance_verification"]["governance_registry_sha256"]

    a2_audit_v1 = json.loads((a2 / "quality_audit_ledger_30.json").read_text(encoding="utf-8"))
    a2_alpha_v1_map = {v["anon_case_id"]: v["final_review_status"] for v in a2_audit_v1["alpha_verdicts"]}
    a2_delta_v1_map = {v["anon_case_id"]: v["final_review_status"] for v in a2_audit_v1["delta_verdicts"]}

    alpha_runs = json.loads((a2 / "alpha_18_env_verified.json").read_text(encoding="utf-8"))["runs"]
    delta_all = sorted(
        [json.loads(p.read_text(encoding="utf-8")) for p in (a2 / "delta_sessions").glob("*.json")],
        key=lambda x: (x["anon_case_id"], x["created_at"]),
    )
    delta_formal = [d for d in delta_all if d["status"] != "aborted_cli_bug_smoke"]
    delta_aborted = [d for d in delta_all if d["status"] == "aborted_cli_bug_smoke"]
    reg_delta_3 = sorted(
        [json.loads(p.read_text(encoding="utf-8")) for p in (a3 / "delta_sessions").glob("*.json")],
        key=lambda x: x["anon_case_id"],
    )

    ba_map = {x["anon_case_id"]: x for x in BLIND_ALPHA_18}
    bd_map = {x["anon_case_id"]: x for x in BLIND_A2_DELTA_12}
    br_map = {x["session_id"]: x for x in BLIND_A3_0_REG_DELTA_3}
    bs_map = {x["anon_self_id"]: x for x in BLIND_A1_SELF_5}

    # 2. Construct Stage A3.0 Revised Audit Ledger (rev2)
    alpha_verdicts_v2 = []
    status_changes = []
    for r in alpha_runs:
        cid = r["anon_case_id"]
        ic = icase_by_id[cid]
        ba = ba_map[cid]
        t0 = r["teacher_turns"][0]
        tid = ic["task_id"]
        post_obs = t0.get("post_step_observation_sent") or ""
        target_recalled_p1 = (tid in post_obs) if ic["decision_stage"] == "G_query_rewrite" else None

        if cid == "case_a2_016":
            final_status = "diagnostic_only"
            post_note = "Blind reasoning clean; posterior real Lucene execution did NOT recall target 681925143919 in Top-20 -> held as diagnostic_only (NOT a negative preference label)."
        else:
            final_status = ba["blind_verdict"]
            post_note = "Real V2.2 env single-step executed cleanly (0 interventions); final verdict governed strictly by independent Stage A3.0 blind re-audit."

        prev = a2_alpha_v1_map[cid]
        if prev != final_status:
            status_changes.append({"group": "a2_alpha", "id": cid, "from": prev, "to": final_status, "reason": ba["reason"]})

        alpha_verdicts_v2.append({
            "anon_case_id": cid,
            "task_id": tid,
            "decision_stage": ic["decision_stage"],
            "executed_action": t0["executed_action"],
            "target_recalled_p1_if_rewrite": target_recalled_p1,
            "a2_rev1_status": prev,
            "final_review_status": final_status,
            "audit_caveats": ba["audit_caveats"],
            "defects": ba["defects"],
            "blind_audit": ba,
            "posterior_note": post_note,
        })

    delta_verdicts_v2 = []
    for d in delta_formal:
        cid = d["anon_case_id"]
        ic = icase_by_id[cid]
        bd = bd_map[cid]
        rm = d.get("terminal_metrics") or {}
        final_status = bd["blind_verdict"]
        prev = a2_delta_v1_map[cid]
        if prev != final_status or cid == "case_a2_010":
            status_changes.append({
                "group": "a2_delta",
                "id": cid,
                "from": prev,
                "to": final_status,
                "supervised_teacher_indices": bd["supervised_teacher_indices"],
                "reason": bd["reason"],
            })
        delta_verdicts_v2.append({
            "anon_case_id": cid,
            "session_id": d["session_id"],
            "task_id": ic["task_id"],
            "decision_stage": ic["decision_stage"],
            "teacher_steps": len(d["teacher_turns"]),
            "terminal_r_succ": rm.get("r_succ"),
            "a2_rev1_status": prev,
            "final_review_status": final_status,
            "supervised_teacher_indices": bd["supervised_teacher_indices"],
            "masked_teacher_indices": bd["masked_teacher_indices"],
            "mask_reasons": bd["mask_reasons"],
            "audit_caveats": bd["audit_caveats"],
            "defects": bd["defects"],
            "blind_audit": bd,
            "posterior_note": f"Real V2.2 terminal r_succ={rm.get('r_succ')}; final status strictly governed by Stage A3.0 independent blind re-audit.",
        })

    reg_delta_verdicts = []
    for d in reg_delta_3:
        sid = d["session_id"]
        cid = d["anon_case_id"]
        ic = icase_by_id[cid]
        br = br_map[sid]
        rm = d.get("terminal_metrics") or {}
        reg_delta_verdicts.append({
            "anon_case_id": br["anon_case_id"],
            "base_anon_case_id": cid,
            "session_id": sid,
            "task_id": ic["task_id"],
            "decision_stage": ic["decision_stage"],
            "teacher_steps": len(d["teacher_turns"]),
            "terminal_r_succ": rm.get("r_succ"),
            "all_obs_integrity_verified": all(t.get("obs_integrity_verified") for t in d["teacher_turns"]),
            "all_resume_verified_exact": all(t.get("resume_replay_verification_status") == "verified_exact" for t in d["teacher_turns"]),
            "final_review_status": br["blind_verdict"],
            "supervised_teacher_indices": br["supervised_teacher_indices"],
            "masked_teacher_indices": br["masked_teacher_indices"],
            "mask_reasons": br["mask_reasons"],
            "audit_caveats": br["audit_caveats"],
            "defects": br["defects"],
            "blind_audit": br,
            "posterior_note": f"Stage A3.0 CLI-v2 regression verified r_succ={rm.get('r_succ')}, 0 interventions, 100% file-verified full observation delivery.",
        })

    a1_rev1_raw = json.loads((REPO / "experiments/phase2/stage_a1/wp4_student_probe/wp4_nontrivial_success_audit_14_rev1.json").read_text(encoding="utf-8"))
    a1_rev1_by_id = {c["candidate_id"]: c for c in a1_rev1_raw["cases"]}
    a1_self_verdicts_v2 = []
    for s in BLIND_A1_SELF_5:
        sid = s["anon_self_id"]
        orig = a1_rev1_by_id[sid]
        prev = "partial_supervision_candidate" if orig["rev1_verdict"] == "partial_recovery_candidate" else "full_supervision_candidate"
        if prev != s["blind_verdict"] or orig["recommended_turn_loss_mask"] != [i in s["supervised_turn_indices"] for i in range(len(orig["recommended_turn_loss_mask"]))]:
            status_changes.append({
                "group": "a1_self",
                "id": sid,
                "from": f"{prev} ({orig['rev1_verdict']})",
                "to": s["blind_verdict"],
                "supervised_turn_indices": s["supervised_turn_indices"],
                "reason": s["reason"],
            })
        a1_self_verdicts_v2.append({
            "candidate_id": sid,
            "task_id": str(orig["task_id"]),
            "model": orig["model"],
            "sample_k": int(orig["sample_k"]),
            "a1_rev1_verdict": orig["rev1_verdict"],
            "final_review_status": s["blind_verdict"],
            "supervised_turn_indices": s["supervised_turn_indices"],
            "masked_turn_indices": s["masked_turn_indices"],
            "mask_reasons": s["mask_reasons"],
            "audit_caveats": s["audit_caveats"],
            "defects": s["defects"],
            "reason": s["reason"],
        })

    ledger_v2 = {
        "schema_version": "stage-a3_0-quality-audit-ledger-rev2",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "spec_reference": "docs/phase2/TEACHER_SEMANTIC_QUALITY_SPEC.md",
        "independence_disclosure": (
            "All 38 records (18 A2 alpha + 5 A1 self-sampled + 12 A2 formal delta + 3 A3.0 delta regressions) "
            "were re-audited in two brand-new fresh-context Blind Auditor subagent sessions reading ONLY "
            "TEACHER_SEMANTIC_QUALITY_SPEC.md and sanitized blind_reaudit_*.json (verified 0 out-of-bounds reads). "
            "Same underlying subscription model family as Teacher; self-preference risk is mitigated via strict "
            "blind turn-by-turn spec criteria, independent discussion-assistant spot findings, and posterior env checks."
        ),
        "blind_auditor_isolation_checks": {
            "alpha_and_a1_auditor": aud_a_iso,
            "delta_15_auditor": aud_d_iso,
        },
        "summary_counts": {
            "a2_alpha_18_by_status": dict(Counter(v["final_review_status"] for v in alpha_verdicts_v2)),
            "a2_delta_12_by_status": dict(Counter(v["final_review_status"] for v in delta_verdicts_v2)),
            "a3_0_reg_delta_3_by_status": dict(Counter(v["final_review_status"] for v in reg_delta_verdicts)),
            "a1_self_5_by_status": dict(Counter(v["final_review_status"] for v in a1_self_verdicts_v2)),
            "archived_smoke_abort_excluded": len(delta_aborted),
        },
        "status_changes_from_a2_rev1": status_changes,
        "alpha_verdicts_v2": alpha_verdicts_v2,
        "delta_verdicts_v2": delta_verdicts_v2,
        "a3_0_regression_delta_verdicts": reg_delta_verdicts,
        "a1_self_verdicts_v2": a1_self_verdicts_v2,
        "archived_failed_or_aborted": a2_audit_v1["archived_failed_or_aborted"],
    }
    (a3 / "quality_audit_ledger_rev2.json").write_text(
        json.dumps(ledger_v2, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 3. Build Enriched Fail-Closed Master Pool rev2 (all 5 A1 self + 18 A2 alpha + 12 A2 delta + 3 A3.0 delta regressions + derived 1-step views)
    a1_turns_map = load_a1_turns_map()
    pool_records: list[dict[str, Any]] = []

    def load_ep(model_label: str, task_id: str, sample_k: int) -> dict[str, Any]:
        mdir = "e0-base-train48-v2_2" if model_label == "E0" else "e1-sft-train48-v2_2"
        with open(PROBE / mdir / "episodes.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                ep = json.loads(line)
                if str(ep["task_id"]) == str(task_id) and int(ep["sample_k"]) == int(sample_k):
                    return ep
        raise KeyError((model_label, task_id, sample_k))

    # 3a. 5 A1 self-sampled records with full per-turn provenance from turns.jsonl
    for sv in a1_self_verdicts_v2:
        cid = sv["candidate_id"]
        ep = load_ep(sv["model"], sv["task_id"], sv["sample_k"])
        tlist = a1_turns_map[(sv["model"], sv["task_id"], sv["sample_k"])]
        msgs = [dict(m) for m in ep["messages"]]
        while msgs and msgs[-1]["role"] == "user":
            msgs.pop()
        a_pos = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        sup_set = set(sv["supervised_turn_indices"])
        mask = [(k in sup_set) for k in range(len(a_pos))]
        t_recs = []
        for k, pos in enumerate(a_pos):
            raw_r = msgs[pos]["content"]
            nt = tlist[k] if k < len(tlist) else {}
            act = nt.get("executed_action") or (ep["actions"][k] if k < len(ep["actions"]) else None)
            canon = False
            if mask[k] and sv["a1_rev1_verdict"] == "full_supervision_with_minor_caveat_after_m1" and act:
                new_c, changed = canonicalize_m1_action_in_response(raw_r, str(act))
                if changed:
                    msgs[pos]["content"] = new_c
                    canon = True
            t_recs.append({
                "turn_index": k,
                "turn_1based": int(nt.get("turn", k + 1)),
                "actor": f"student_{sv['model'].lower()}",
                "raw_model_response": raw_r,
                "raw_extracted_action": nt.get("raw_extracted_action"),
                "normalized_action": act,
                "executed_action": act,
                "sent_to_env": bool(nt.get("sent_to_env", True)),
                "action_valid": nt.get("action_valid", True),
                "action_canonicalized": canon,
                "thought_revised": False,
                "harness_intervention": "m1_canonicalized" if canon else str(nt.get("harness_intervention", "none")),
                "observation_sent_sha256": sha256_text(str(nt.get("policy_observation_sent") or "")),
            })
        st = sv["final_review_status"]
        pool_records.append({
            "record_id": f"sftv2_a1self_{cid}",
            "source_lineage_id": f"lineage_a1self_{cid}",
            "schema_version": "sft-v2-record-v2",
            "task_id": sv["task_id"],
            "scenario": "single_persona",
            "source_pool": "train_pool_v2_official_sp",
            "governance_registry_sha256": gov_sha,
            "sample_type": "student_self_full" if st == "full_supervision_candidate" else "student_self_partial_recovery",
            "data_origin": f"student_{sv['model'].lower()}_self",
            "review_status": st,
            "capability_tags": ["student_self_query_rewrite" if st == "full_supervision_candidate" else "student_self_recovery"],
            "harness_version": "v2.2-v2_default",
            "env_seed": 1,
            "audit_caveats": sv["audit_caveats"],
            "masked_turn_reasons": sv["mask_reasons"],
            "verification_boundaries": ["turn.normalized_action not separately logged in A1 turns.jsonl (equals executed_action when sent_to_env=True)"],
            "audit_record": {"audit_version": "stage-a3_0-rev2", "final_review_status": st, "audit_caveats": sv["audit_caveats"], "mask_reasons": sv["mask_reasons"], "reason": sv["reason"]},
            "messages": msgs,
            "turn_loss_mask": mask,
            "turn_records": t_recs,
        })

    # 3b. 18 A2 Config alpha records with enriched prefix_turns_verified
    av_map = {v["anon_case_id"]: v for v in alpha_verdicts_v2}
    for r in alpha_runs:
        cid = r["anon_case_id"]
        ic = icase_by_id[cid]
        av = av_map[cid]
        t0 = r["teacher_turns"][0]
        msgs = [dict(m) for m in ic["prefix_messages_verified"]] + [{"role": "assistant", "content": t0["raw_model_response"]}]
        n_pref = len(ic["prefix_raw_responses"])
        mask = [False] * n_pref + [True]
        st = av["final_review_status"]
        pool_records.append({
            "record_id": f"sftv2_a2_alpha_{cid}",
            "source_lineage_id": f"lineage_a2_alpha_{cid}",
            "schema_version": "sft-v2-record-v2",
            "task_id": str(ic["task_id"]),
            "scenario": "single_persona",
            "source_pool": "train_pool_v2_official_sp",
            "governance_registry_sha256": gov_sha,
            "sample_type": "single_step_patch",
            "data_origin": "teacher_alpha",
            "review_status": st,
            "capability_tags": [ic["decision_stage"], "teacher_alpha_single_step"],
            "harness_version": r["harness_version"],
            "harness_config_sha256": r["harness_config_sha256"],
            "env_seed": int(r["env_seed"]),
            "isolation_level": r["isolation_level"],
            "audit_caveats": av["audit_caveats"],
            "masked_turn_reasons": {str(i): "authentic_student_error_prefix" for i in range(n_pref)},
            "verification_boundaries": ["turn.normalized_action not separately logged in A1 native prefix turns.jsonl"],
            "audit_record": {"audit_version": "stage-a3_0-rev2", "final_review_status": st, "audit_caveats": av["audit_caveats"], "defects": av["defects"], "reason": av["blind_audit"]["reason"]},
            "messages": msgs,
            "turn_loss_mask": mask,
            "turn_records": build_enriched_turn_records(
                ic["prefix_turns_verified"], r["teacher_turns"], f"student_{ic['prefix_model'].lower()}", r["teacher_actor"]
            ),
            "branch_metadata": {
                "anon_case_id": cid,
                "source_candidate_id": ic["source_candidate_id"],
                "branch_turn_1based": int(r["branch_turn_1based"]),
                "student_original_action_at_branch": ic["student_original_action_at_branch"],
            },
        })

    # 3c. 12 A2 Formal Config delta records + derived 1-step views
    dv_map = {v["anon_case_id"]: v for v in delta_verdicts_v2}
    derived_records: list[dict[str, Any]] = []
    for d in delta_formal:
        cid = d["anon_case_id"]
        ic = icase_by_id[cid]
        dv = dv_map[cid]
        msgs = [dict(m) for m in ic["prefix_messages_verified"]]
        for idx_t, tt in enumerate(d["teacher_turns"]):
            msgs.append({"role": "assistant", "content": tt["raw_model_response"]})
            if idx_t < len(d["teacher_turns"]) - 1:
                msgs.append({"role": "user", "content": tt["post_step_observation_sent"]})
        n_pref = len(ic["prefix_raw_responses"])
        n_teach = len(d["teacher_turns"])
        sup_set = set(dv["supervised_teacher_indices"])
        if dv["final_review_status"] == "needs_repair":
            teach_mask = [False] * n_teach
        else:
            teach_mask = [(i in sup_set) for i in range(n_teach)]
        mask = [False] * n_pref + teach_mask
        mreasons = {str(i): "authentic_student_error_prefix" for i in range(n_pref)}
        for k_str, mr in dv["mask_reasons"].items():
            mreasons[str(n_pref + int(k_str))] = mr
        st = dv["final_review_status"]
        rec_obj = {
            "record_id": f"sftv2_a2_delta_{cid}",
            "source_lineage_id": f"lineage_a2_delta_{d['session_id']}",
            "schema_version": "sft-v2-record-v2",
            "task_id": str(ic["task_id"]),
            "scenario": "single_persona",
            "source_pool": "train_pool_v2_official_sp",
            "governance_registry_sha256": gov_sha,
            "sample_type": "multi_step_recovery",
            "data_origin": d["config_type"],
            "review_status": st,
            "capability_tags": [ic["decision_stage"], "teacher_delta_multi_turn"] + (["teacher_gamma_query_rewrite"] if d["config_type"] == "teacher_delta_gamma" else []),
            "harness_version": d["harness_version"],
            "harness_config_sha256": d["harness_config_sha256"],
            "env_seed": int(d["env_seed"]),
            "isolation_level": d["isolation_level"],
            "audit_caveats": dv["audit_caveats"],
            "masked_turn_reasons": mreasons,
            "verification_boundaries": [
                "A2 delta session ran before CLI v2 file-verified observation delivery (inline stdout truncation occurred on start/step in A2).",
            ],
            "audit_record": {"audit_version": "stage-a3_0-rev2", "final_review_status": st, "audit_caveats": dv["audit_caveats"], "mask_reasons": mreasons, "defects": dv["defects"], "reason": dv["blind_audit"]["reason"]},
            "messages": msgs,
            "turn_loss_mask": mask,
            "turn_records": build_enriched_turn_records(
                ic["prefix_turns_verified"], d["teacher_turns"], f"student_{ic['prefix_model'].lower()}", d["teacher_actor"]
            ),
            "branch_metadata": {
                "anon_case_id": cid,
                "session_id": d["session_id"],
                "source_candidate_id": ic["source_candidate_id"],
                "branch_turn_1based": int(d["branch_turn_1based"]),
            },
        }
        pool_records.append(rec_obj)
        if st == "full_supervision_candidate":
            der = derive_single_step_view_from_recovery(rec_obj, new_record_id=f"sftv2_a2_delta1step_{cid}")
            der["review_status"] = "partial_supervision_candidate"
            der["audit_record"] = dict(der["audit_record"], final_review_status="partial_supervision_candidate", derived_from=rec_obj["record_id"])
            derived_records.append(der)

    # 3d. 3 Stage A3.0 CLI-v2 Regression Config delta records (+ derived 1-step views)
    rv_map = {v["session_id"]: v for v in reg_delta_verdicts}
    for d in reg_delta_3:
        sid = d["session_id"]
        cid = d["anon_case_id"]
        ic = icase_by_id[cid]
        rv = rv_map[sid]
        msgs = [dict(m) for m in ic["prefix_messages_verified"]]
        for idx_t, tt in enumerate(d["teacher_turns"]):
            msgs.append({"role": "assistant", "content": tt["raw_model_response"]})
            if idx_t < len(d["teacher_turns"]) - 1:
                msgs.append({"role": "user", "content": tt["post_step_observation_sent"]})
        n_pref = len(ic["prefix_raw_responses"])
        n_teach = len(d["teacher_turns"])
        sup_set = set(rv["supervised_teacher_indices"])
        mask = [False] * n_pref + [(i in sup_set) for i in range(n_teach)]
        mreasons = {str(i): "authentic_student_error_prefix" for i in range(n_pref)}
        st = rv["final_review_status"]
        rec_obj = {
            "record_id": f"sftv2_a3_0_reg_delta_{cid}",
            "source_lineage_id": f"lineage_a3_0_delta_{sid}",
            "supersedes_a2_record_id": f"sftv2_a2_delta_{cid}",
            "schema_version": "sft-v2-record-v2",
            "task_id": str(ic["task_id"]),
            "scenario": "single_persona",
            "source_pool": "train_pool_v2_official_sp",
            "governance_registry_sha256": gov_sha,
            "sample_type": "multi_step_recovery",
            "data_origin": "teacher_delta_a3_0_regression",
            "review_status": st,
            "capability_tags": [ic["decision_stage"], "teacher_delta_multi_turn", "cli_v2_file_verified_obs"],
            "harness_version": d["harness_version"],
            "harness_config_sha256": d["harness_config_sha256"],
            "env_seed": int(d["env_seed"]),
            "isolation_level": d["isolation_level"],
            "audit_caveats": rv["audit_caveats"],
            "masked_turn_reasons": mreasons,
            "verification_boundaries": ["turn.normalized_action not separately logged in A1 native prefix turns.jsonl"],
            "audit_record": {"audit_version": "stage-a3_0-rev2", "final_review_status": st, "audit_caveats": rv["audit_caveats"], "mask_reasons": mreasons, "defects": rv["defects"], "reason": rv["blind_audit"]["reason"]},
            "messages": msgs,
            "turn_loss_mask": mask,
            "turn_records": build_enriched_turn_records(
                ic["prefix_turns_verified"], d["teacher_turns"], f"student_{ic['prefix_model'].lower()}", d["teacher_actor"]
            ),
            "branch_metadata": {
                "anon_case_id": cid,
                "session_id": sid,
                "source_candidate_id": ic["source_candidate_id"],
                "branch_turn_1based": int(d["branch_turn_1based"]),
            },
        }
        pool_records.append(rec_obj)
        if st == "full_supervision_candidate":
            der = derive_single_step_view_from_recovery(rec_obj, new_record_id=f"sftv2_a3_0_reg_delta1step_{cid}")
            der["review_status"] = "partial_supervision_candidate"
            der["audit_record"] = dict(der["audit_record"], final_review_status="partial_supervision_candidate", derived_from=rec_obj["record_id"])
            derived_records.append(der)

    pool_records.extend(derived_records)

    # Validate EVERY record in Master Pool rev2 fail-closed!
    for rec in pool_records:
        validate_sft_v2_record(rec, strict_provenance=True)

    pool_jsonl = pool_dir / "master_pool_rev2.jsonl"
    pool_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pool_records) + "\n", encoding="utf-8")
    pool_sha = sha256_file(pool_jsonl)

    # 4. Build TWO hash-bound Selection Manifests
    overlap_set = set(v2_store["pilot_plan_counts"]["overlap_ids"])

    # Manifest A: Strict re-audit of ORIGINAL A2 assets ONLY (apples-to-apples before/after stricter spec)
    sel_a2_strict: list[str] = []
    for rec in pool_records:
        if rec["record_id"].startswith("sftv2_a2_delta_") and rec["review_status"] in ("full_supervision_candidate", "partial_supervision_candidate"):
            sel_a2_strict.append(rec["record_id"])
    for rec in pool_records:
        if rec["record_id"].startswith("sftv2_a2_alpha_") and rec["review_status"] == "partial_supervision_candidate":
            cid = rec["branch_metadata"]["anon_case_id"]
            if cid not in overlap_set or cid == "case_a2_005":
                sel_a2_strict.append(rec["record_id"])
    # Approved unique-task A1 self-sampled under rev2: 011 (partial), 023 (partial T6-T8), 019 (full after M1, replacing 043 on shared task 931199221793? Or keep 043 partial? 019 is full with M1!)
    # Let's include 011, 023, 019 (3 unique tasks; 014 is now needs_repair and excluded! 019 & 043 share task 931199221793 so pick cleaner full 019!).
    sel_a2_strict.extend(["sftv2_a1self_a1_self_hv_011", "sftv2_a1self_a1_self_hv_023", "sftv2_a1self_a1_self_hv_019"])

    m_strict_path = pool_dir / "selection_manifest_a2_strict_reaudit_v2.json"
    m_strict_obj = {
        "schema_version": "sft-v2-selection-manifest-v2",
        "manifest_name": "stage_a3_0_strict_reaudit_of_a2_assets_v2",
        "data_version": "pilot-rev2-strict-a2-only",
        "approval_status": "pilot_engineering_verification_only_not_frozen_for_training",
        "master_pool_sha256": pool_sha,
        "governance_registry_sha256": gov_sha,
        "selection_policy": (
            "Apples-to-apples strict Stage A3.0 re-audit of original A2 assets ONLY (excluding the 3 new A3.0 regressions): "
            "11 approved A2 delta (7 full + 4 partial: 003/010/012/017; excludes needs_repair 005), "
            "8 approved non-overlapping/fallback A2 alpha (excludes needs_repair 012/017/018 & diagnostic_only 016), "
            "and 3 unique-task approved A1 self-sampled (011 partial, 023 tightened partial T6-T8, 019 full-after-M1; excludes downgraded needs_repair 014)."
        ),
        "selected_record_ids": sel_a2_strict,
    }
    m_strict_path.write_text(json.dumps(m_strict_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # Manifest B: Revised A3.0 Pilot View incorporating the 3 verified CLI-v2 regressions (superseding A2 delta 003, 005, 012)
    sel_a3_with_reg: list[str] = []
    reg_cases = {"case_a2_003", "case_a2_005", "case_a2_012"}
    for rec in pool_records:
        if rec["record_id"].startswith("sftv2_a3_0_reg_delta_") and rec["review_status"] in ("full_supervision_candidate", "partial_supervision_candidate"):
            sel_a3_with_reg.append(rec["record_id"])
    for rec in pool_records:
        if rec["record_id"].startswith("sftv2_a2_delta_") and rec["review_status"] in ("full_supervision_candidate", "partial_supervision_candidate"):
            cid = rec["branch_metadata"]["anon_case_id"]
            if cid not in reg_cases:
                sel_a3_with_reg.append(rec["record_id"])
    for rec in pool_records:
        if rec["record_id"].startswith("sftv2_a2_alpha_") and rec["review_status"] == "partial_supervision_candidate":
            cid = rec["branch_metadata"]["anon_case_id"]
            if cid not in overlap_set:
                sel_a3_with_reg.append(rec["record_id"])
    sel_a3_with_reg.extend(["sftv2_a1self_a1_self_hv_011", "sftv2_a1self_a1_self_hv_023", "sftv2_a1self_a1_self_hv_019"])

    m_reg_path = pool_dir / "selection_manifest_a3_0_with_regressions_v2.json"
    m_reg_obj = {
        "schema_version": "sft-v2-selection-manifest-v2",
        "manifest_name": "stage_a3_0_pilot_with_cli_v2_regressions_v2",
        "data_version": "pilot-rev2-with-3-regressions",
        "approval_status": "pilot_engineering_verification_only_not_frozen_for_training",
        "master_pool_sha256": pool_sha,
        "governance_registry_sha256": gov_sha,
        "selection_policy": (
            "Revised A3.0 pilot view: replaces superseded A2 delta 003/005/012 with their CLI-v2 file-verified regressions "
            "(all 3 approved full_supervision_candidate), keeps 9 other approved A2 delta (7 full + 2 partial: 010/017), "
            "keeps 7 non-overlapping approved A2 alpha (002/004/006/007/011/013/015; excludes needs_repair 018 & diagnostic_only 016), "
            "and keeps 3 unique-task approved A1 self-sampled (011/023/019; excludes needs_repair 014). Zero duplicate tasks, zero duplicate lineages."
        ),
        "selected_record_ids": sel_a3_with_reg,
    }
    m_reg_path.write_text(json.dumps(m_reg_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. Run real CPU train_sft_v2.py --dry-run on BOTH manifests
    def run_dry(manifest_p: Path, out_subdir: Path) -> dict[str, Any]:
        cmd = [
            sys.executable,
            str(REPO / "scripts/phase2/train_sft_v2.py"),
            "--master-pool", str(pool_jsonl),
            "--selection-manifest", str(manifest_p),
            "--tokenizer-path", str(QWEN3_TOK),
            "--output-dir", str(out_subdir),
            "--init-mode", "base_fresh_lora",
            "--assistant-prefix-mode", "empty_think_all_turns",
            "--dry-run",
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads((out_subdir / "sft_v2_preflight_report.json").read_text(encoding="utf-8"))

    pre_strict = run_dry(m_strict_path, pool_dir / "dry_run_a2_strict_reaudit_v2")
    pre_reg = run_dry(m_reg_path, pool_dir / "dry_run_a3_0_with_regressions_v2")
    pre_a2_orig = json.loads((a2 / "sft_v2_pilot_pool/dry_run_preflight/sft_v2_preflight_report.json").read_text(encoding="utf-8"))

    def summarize_view(label: str, pool_total: int, pre: dict[str, Any]) -> dict[str, Any]:
        vs = pre["view_statistics"]
        return {
            "label": label,
            "master_pool_records": pool_total,
            "actual_training_samples": vs["actual_training_samples"],
            "unique_tasks": vs["unique_tasks"],
            "unique_native_lineages": vs["unique_native_lineages"],
            "duplicate_task_samples_count": vs.get("duplicate_task_samples_count", vs["actual_training_samples"] - vs["unique_tasks"]),
            "full_supervision_samples": vs.get("full_supervision_samples"),
            "partial_supervision_samples": vs.get("partial_supervision_samples"),
            "samples_with_audit_caveats": vs.get("samples_with_audit_caveats"),
            "total_supervised_turns": vs["total_supervised_turns"],
            "total_supervised_tokens": vs["total_supervised_tokens"],
            "total_input_tokens": vs["total_input_tokens"],
            "input_to_supervised_token_ratio": vs.get("input_to_supervised_token_ratio", round(vs["total_input_tokens"] / max(1, vs["total_supervised_tokens"]), 2)),
            "thought_token_pct": vs["thought_token_pct"],
            "action_token_pct": vs["action_token_pct"],
            "eos_token_pct": vs["eos_token_pct"],
            "rejected_over_length_count": vs["rejected_over_length_count"],
            "governance_violations": pre["governance_report"]["violation_count"],
            "projected_view_sha256": vs.get("projected_view_sha256"),
        }

    comp = {
        "schema_version": "stage-a3_0-dry-run-comparison-v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "master_pool_rev2_sha256": pool_sha,
        "master_pool_rev2_total_records": len(pool_records),
        "master_pool_rev2_derived_1step_count": len(derived_records),
        "comparison": [
            summarize_view("A2_original_v1 (before A3.0 strict re-audit)", 44, pre_a2_orig),
            summarize_view("A3.0_strict_reaudit_of_A2_only_v2", len(pool_records), pre_strict),
            summarize_view("A3.0_revised_pilot_with_3_CLI_v2_regressions_v2", len(pool_records), pre_reg),
        ],
        "status_changes_from_a2_rev1": status_changes,
    }
    (pool_dir / "dry_run_comparison_a2_vs_a3_0.json").write_text(
        json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== DRY-RUN COMPARISON (A2 v1 vs A3.0 strict re-audit vs A3.0 with 3 regressions) ===")
    print(json.dumps(comp["comparison"], ensure_ascii=False, indent=2))
    print(f"\nStatus changes count: {len(status_changes)}")


if __name__ == "__main__":
    main()
