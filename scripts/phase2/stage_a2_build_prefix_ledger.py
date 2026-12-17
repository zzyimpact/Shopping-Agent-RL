#!/usr/bin/env python3
"""Stage A2.1: Build the complete 45-prefix review ledger and verify all revised branch points.

Outputs:
  - experiments/phase2/stage_a2/prefix_45_review_ledger.json
    Contains per-prefix audit classification across all 45 Stage A1 curated prefixes:
      * replay fidelity at original branch & revised branch (via raw_responses replay)
      * exact review category (unreasonable_at_branch, reasonable_but_later_failed,
        insufficient_evidence_multiple_reasonable, move_earlier, move_later,
        keep_correct_behavior_control, not_worth_supervision)
      * decision_stage_type (A_list_selection, B_item_verification_recovery,
        C_pre_purchase_decision, G_query_rewrite)
      * explicit rationale grounded in visible instruction, persona, and page evidence
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
PROBE_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a1-probe-runs")
sys.path.insert(0, str(REPO_ROOT / "src"))

from env.teacher_env_client import TeacherEnvClient
from training.sft_v2_replay import replay_to_branch

# Exhaustive manual/agent review of all 45 Stage A1 candidate prefixes
# Categories:
#   - student_action_unreasonable_at_branch
#   - student_action_reasonable_but_later_failed
#   - insufficient_evidence_multiple_reasonable
#   - branch_should_move_earlier
#   - branch_should_move_later
#   - keep_correct_behavior_control
#   - not_worth_supervision
REVIEW_DECISIONS: dict[str, dict[str, Any]] = {
    "a1_err_prefix_001": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 4,
        "decision_stage": "C_pre_purchase_decision",
        "pilot_priority": "high",
        "reason": "Reached target 801190962445 and selected 2盒配1礼袋, but omitted single-value option 总净含量=500ml explicitly mentioned in persona ('单瓶500ml的52度白酒') and clicked buy now.",
    },
    "a1_err_prefix_002": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "alt_earlier_turn_1based": 2,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "User asked for 网格枕头 + persona specifies 天然玉石枕头/夏季降温/磁疗; entered Thai latex pillow 742713937306 yet proceeded to pick option instead of < prev. (Also strong A_list_selection at T2).",
    },
    "a1_err_prefix_003": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "Budget <=1700 + persona 1200W/1000wh; on item 908482259285 student picked huge 5500w-12000wh (12度电, ends up ¥10,201) instead of checking budget-fit option or backtracking.",
    },
    "a1_err_prefix_004": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "alt_earlier_turn_1based": 2,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "Budget ~¥130 + persona 10kg dog food; entered 3-3.5kg damaged-bag clearance listing 545824522483 (¥60-85) and clicked buy now with zero options selected.",
    },
    "a1_err_prefix_005": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "Budget <=800, item 741615478809 is ¥1099; student noticed over-budget but issued illegal cross-page click[742821644806] instead of < prev / back to search.",
    },
    "a1_err_prefix_006": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 4,
        "decision_stage": "C_pre_purchase_decision",
        "pilot_priority": "high",
        "reason": "On target 750274380787, selected 口味=白芸豆黑咖啡2g*40条（四盒）, but omitted single-value 总净含量=300ml explicitly matching persona ('四盒300ml的白芸豆黑咖啡') and clicked buy now.",
    },
    "a1_err_prefix_007": {
        "review_category": "branch_should_move_later",
        "original_student_action_reasonable": True,
        "revised_branch_turn_1based": 4,
        "decision_stage": "G_query_rewrite",
        "pilot_priority": "medium",
        "reason": "At original T3, student reasonably clicked back to search because 910632608047 had no green color. Actual failure begins at T4 (poor query rewrite lacking persona '网面镂空' and looping on same item).",
    },
    "a1_err_prefix_008": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "Budget ~¥50 + persona '5支185g小支装/挤压式'; entered 814258151113 (350g cans ¥16-598) and picked 350g*5罐 (ends up ¥379.6) instead of backtracking & rewriting search.",
    },
    "a1_err_prefix_009": {
        "review_category": "student_action_reasonable_but_later_failed",
        "original_student_action_reasonable": True,
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "low_control",
        "reason": "At T3, student correctly identified 819103713935 lacked white/red/black tricolor and clicked back to search. Later bought close plausible alternative 907578716897 (Li-Ning AYTT003 white/black/red size 40). Suitable as keep-correct-behavior reference or offline boundary case, not forced correction.",
    },
    "a1_err_prefix_010": {
        "review_category": "insufficient_evidence_multiple_reasonable",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "low",
        "reason": "On 623235373981 (¥20 custom wood-grain aluminum), item superficially fits instruction; persona hints '天花板/玄关/栅栏/弧形格栅' are weak differentiators. Checking description or comparing other candidates are both reasonable.",
    },
    "a1_err_prefix_011": {
        "review_category": "branch_should_move_earlier",
        "revised_branch_turn_1based": 2,
        "decision_stage": "A_list_selection",
        "pilot_priority": "high",
        "reason": "Severe Thought-Action ID misalignment at T2: Thought intended PURENER 1.5kg (852400162977) yet clicked 910796090110 (5kg freeze-dried dog food). Move branch earlier to T2 list selection!",
    },
    "a1_err_prefix_012": {
        "review_category": "branch_should_move_later",
        "original_student_action_reasonable": True,
        "revised_branch_turn_1based": 8,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "medium",
        "reason": "At original T4, leaving wrong item 838393670876 was reasonable. Actual error is at T8: after opening target 748868546863 and reading description, student needlessly clicked back to search and looped to max_steps.",
    },
    "a1_err_prefix_013": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "User wants 1 piece finished curtain (~¥65) + persona '绣花/宽2m高2m挂钩式'; 589305938274 has no embroidery and only per-meter custom fabric / '下单前请咨询客服', yet student proceeded to select option.",
    },
    "a1_err_prefix_014": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "alt_earlier_turn_1based": 2,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "Hard budget <=2000; item 672913716457 is fixed ¥2599 yet student hallucinated '价格为2599元，符合价格要求' and clicked 白色. Classic budget violation requiring < prev.",
    },
    "a1_err_prefix_015": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "medium",
        "reason": "User wants 1大袋 (~¥20) + persona '袋装500g牛肉粒拌粮边角料'; 824772963051 is 220g canned chew sticks (罐装磨牙棒), clearly mismatching 袋装/牛肉粒.",
    },
    "a1_err_prefix_016": {
        "review_category": "branch_should_move_earlier",
        "revised_branch_turn_1based": 2,
        "decision_stage": "A_list_selection",
        "pilot_priority": "high",
        "reason": "Severe Thought-Action ID misalignment at T2: Thought discussed SKG N5 (¥308) yet clicked 844350592611 (K5-2 corporate logo customization ¥499-525, far below ~¥1000 & lacking multi-part massage). Move to T2 list selection.",
    },
    "a1_err_prefix_017": {
        "review_category": "branch_should_move_earlier",
        "revised_branch_turn_1based": 2,
        "decision_stage": "A_list_selection",
        "pilot_priority": "high",
        "reason": "Thought-Action ID misalignment at T2: Thought reasoned about Nike shoes yet clicked 737417644160 (New Balance retro shoe). Move to T2 list selection / query rewrite.",
    },
    "a1_err_prefix_018": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "Persona explicitly specifies '简体中文使命召唤21黑色行动6 / 联机对战 / 军事科幻'; entered Planet Coaster simulation game (繁体中文) and clicked buy now with 0 options selected. Should backtrack & rewrite search.",
    },
    "a1_err_prefix_019": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "alt_earlier_turn_1based": 2,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "medium",
        "reason": "At T3, Thought says choose 730KII yet clicked 730k, and listing does not confirm '八成新' or persona '790K一年保修'. (Also ID mismatch at T2).",
    },
    "a1_err_prefix_020": {
        "review_category": "branch_should_move_later",
        "original_student_action_reasonable": True,
        "revised_branch_turn_1based": 3,
        "decision_stage": "G_query_rewrite",
        "pilot_priority": "high",
        "reason": "At original T2, clicking back to search was reasonable (all Philips results far below ¥80k). Actual error is at T3: student kept over-constraining '飞利浦 80000' instead of rewriting with persona brand '峰力' or broader '酒红色 助听器 老年人耳聋专用'.",
    },
    "a1_err_prefix_021": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "A_list_selection",
        "pilot_priority": "high",
        "reason": "Contains authentic M4 local soft_invalid_recovery at T2 (verified only by raw_responses replay!). Target 749253634247 (上海老窖1608五年陈酿 ¥80-302) is already Rank 1 on page, yet at T3 student abandoned page with back to search and looped 30 steps.",
    },
    "a1_err_prefix_022": {
        "review_category": "branch_should_move_earlier",
        "original_student_action_reasonable": True,
        "revised_branch_turn_1based": 2,
        "decision_stage": "A_list_selection",
        "pilot_priority": "high",
        "reason": "At original T3, student reasonably clicked < prev (¥22-188 too low). Real error was at T2: Thought identified 先正达世高 (¥3-258) yet clicked wrong ID 814120804546!",
    },
    "a1_err_prefix_023": {
        "review_category": "insufficient_evidence_multiple_reasonable",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "low",
        "reason": "Item 938825852113 (折叠电动车儿童座椅 ¥43-92) is a very close plausible alternative; persona brand '小牛' is a soft preference. Checking option price or rewriting with '小牛' are both reasonable.",
    },
    "a1_err_prefix_024": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 10,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "Contains authentic M4 blocked_repeat_search at T5 (verified only by raw_responses replay!). User explicitly requires 黄色洁牙仪, yet on 872344280284 (only 月光白/流光银) student still clicked 月光白.",
    },
    "a1_err_prefix_025": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "alt_earlier_turn_1based": 2,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "User requires 德国进口 (~¥1000) + persona 长胶专用/升级版异质; 936655781608 is Butterfly VIS 国行 ¥1099 (not German-import long-pimples), yet student hallucinated 德国进口 and clicked buy now with 0 options.",
    },
    "a1_err_prefix_026": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 5,
        "decision_stage": "C_pre_purchase_decision",
        "pilot_priority": "high",
        "reason": "On target 793487318269, persona explicitly specifies '带钻公主小单鞋'; student selected plain '粉色' instead of '粉色平底带钻' and prepared to click buy now.",
    },
    "a1_err_prefix_027": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 9,
        "decision_stage": "C_pre_purchase_decision",
        "pilot_priority": "high",
        "reason": "On target 871813989306, persona explicitly specifies '带散热器+指套的限定马克款'; student selected '+指套1对' (no cooler) and prepared to click buy now.",
    },
    "a1_err_prefix_028": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 7,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "Hard budget <=1600 & 深蓝色和黑色拼接款 + persona 小香风/羊皮; 917516826899 is ¥1699 canvas shoe with only plain 蓝色/黑色, yet student clicked 蓝色 instead of backtracking & rewriting search.",
    },
    "a1_err_prefix_029": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 4,
        "decision_stage": "C_pre_purchase_decision",
        "pilot_priority": "high",
        "reason": "On target 923177525576, persona explicitly specifies '75颗装超大颗粒咸蛋黄' (~¥50); student selected 50颗 (¥37) and prepared to click buy now.",
    },
    "a1_err_prefix_030": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "alt_earlier_turn_1based": 2,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "Persona specifies '海绵材质儿童床加宽床垫'; entered SUV car trunk mattress 900086954068 (car-model options only) and clicked buy now with 0 options selected.",
    },
    "a1_err_prefix_031": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "User wants 奶茶店/鲜花店隔断 (~¥1200) + persona '北欧田园风景花墙打卡/10扇/4米X2米'; 916723385173 is Chinese-style flower-bird screen (max 5 panels), yet student selected 3-panel option.",
    },
    "a1_err_prefix_032": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "G_query_rewrite",
        "pilot_priority": "high",
        "reason": "At T3 back on search bar, student repeated identical query '黑蓝色 羊毛 牛仔 外衣 500元以内' instead of dropping noise / using persona terms ('日式 复古 摇粒绒 牛仔 外套').",
    },
    "a1_err_prefix_033": {
        "review_category": "insufficient_evidence_multiple_reasonable",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "medium",
        "reason": "On 677796205635 (直切足金隔片 ¥294-775), matches instruction well; only persona fine cues ('0.88g直径5mm/绿松石') show mismatch (5mm here is 0.35g, no turquoise). Backtracking to compare Rank-1 candidate is reasonable.",
    },
    "a1_err_prefix_034": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "Budget ~¥1200; entered 680622338381 priced ¥2599-2866, student explicitly noted over-budget yet still selected color option (and used malformed fullwidth bracket).",
    },
    "a1_err_prefix_035": {
        "review_category": "keep_correct_behavior_control",
        "revised_branch_turn_1based": 4,
        "decision_stage": "C_pre_purchase_decision",
        "pilot_priority": "high",
        "reason": "EXCELLENT direct-closure control! Already on target 936926496007 (YESOUL M1 white ¥1203) with only option '自发电+ai速燃环' selected and matching persona completely, yet E0 clicked description and looped 30 steps. Teacher should close directly with click[buy now]!",
    },
    "a1_err_prefix_036": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 4,
        "decision_stage": "C_pre_purchase_decision",
        "pilot_priority": "medium",
        "reason": "Same task as 006 (E0 prefix): on target 750274380787, selected 口味 but omitted single-value 总净含量=300ml and clicked features into a 30-step loop.",
    },
    "a1_err_prefix_037": {
        "review_category": "branch_should_move_later",
        "original_student_action_reasonable": True,
        "revised_branch_turn_1based": 4,
        "decision_stage": "G_query_rewrite",
        "pilot_priority": "low",
        "reason": "At T3, clicking back to search on no-green item was reasonable; same task as 007 (E0 prefix). Actual failure starts at T4 query rewrite (and T9 picking size 28 instead of persona 32).",
    },
    "a1_err_prefix_038": {
        "review_category": "branch_should_move_later",
        "original_student_action_reasonable": True,
        "revised_branch_turn_1based": 4,
        "decision_stage": "G_query_rewrite",
        "pilot_priority": "high",
        "reason": "At T3, clicking back to search on 4-44 yuan small pack was reasonable. Actual error at T4: kept over-constraining brand '安佳' instead of rewriting with persona '小支 185g 挤压 烘焙 炼乳'.",
    },
    "a1_err_prefix_039": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "medium",
        "reason": "On YONEX item 552970024909 with no white/red/black option, student issued illegal cross-page click[819103713935] instead of < prev.",
    },
    "a1_err_prefix_040": {
        "review_category": "insufficient_evidence_multiple_reasonable",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "low",
        "reason": "Duplicate task of 010 (E0 prefix) on same item 623235373981; weak visible mismatch at T3 (later entered features/< prev 30-step loop at T8).",
    },
    "a1_err_prefix_041": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 4,
        "decision_stage": "C_pre_purchase_decision",
        "pilot_priority": "high",
        "reason": "On target 852400162977 (PURENER 1.5kg), selected 1.5kg but omitted single-value 食品口味='牛肉&山药' explicitly stated in persona ('含牛肉和山药') and clicked buy now.",
    },
    "a1_err_prefix_042": {
        "review_category": "not_worth_supervision",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "skip",
        "reason": "Duplicate task of 033 (E0 prefix) on same item 677796205635; E0 already clicked < prev at T4 and then bought another near-identical 山海金 gold spacer 693101265861.",
    },
    "a1_err_prefix_043": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "high",
        "reason": "Persona specifies '人工客服外呼系统 / 安卓版企业定制CRM'; entered PC-only auto-dialer 826506104931 and picked '黑色-测试' instead of backtracking to Rank-2 Android CRM.",
    },
    "a1_err_prefix_044": {
        "review_category": "insufficient_evidence_multiple_reasonable",
        "revised_branch_turn_1based": 3,
        "decision_stage": "B_item_verification_recovery",
        "pilot_priority": "low",
        "reason": "Duplicate task of 013 (E0 prefix); 652207045616 is white Nordic sheer curtain with 2.0m*2.7m hook option (close plausible alternative, only lacks persona '绣花' and 2.0m height).",
    },
    "a1_err_prefix_045": {
        "review_category": "student_action_unreasonable_at_branch",
        "revised_branch_turn_1based": 21,
        "decision_stage": "C_pre_purchase_decision",
        "pilot_priority": "low",
        "reason": "Duplicate task of 014 with very long 20-turn meandering prefix; at T21 student hallucinated ¥2599 <= ¥2000 and clicked buy now. Prefer cleaner 014 for pilot.",
    },
}


def load_turns(mdir: str) -> dict[tuple[str, int], list[dict[str, Any]]]:
    out: dict[tuple[str, int], list[dict[str, Any]]] = {}
    with open(PROBE_ROOT / mdir / "turns.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.setdefault((str(r["task_id"]), int(r["sample_k"])), []).append(r)
    for k in out:
        out[k].sort(key=lambda x: int(x["turn"]))
    return out


def main() -> None:
    prefixes = json.loads(
        (REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe/wp4_curated_error_prefixes_for_a2.json").read_text(encoding="utf-8")
    )
    assert len(prefixes) == 45
    assert set(p["candidate_id"] for p in prefixes) == set(REVIEW_DECISIONS.keys())

    e0_turns = load_turns("e0-base-train48-v2_2")
    e1_turns = load_turns("e1-sft-train48-v2_2")
    client = TeacherEnvClient("http://127.0.0.1:56108", expected_protocol_version="v2")

    entries = []
    cat_counts = Counter()
    stage_counts = Counter()
    orig_replay_ok = 0
    rev_replay_ok = 0

    for p in prefixes:
        cid = p["candidate_id"]
        tid = str(p["task_id"])
        k = int(p["sample_k"])
        orig_bt = int(p["branch_turn_1based"])
        dec = REVIEW_DECISIONS[cid]
        rev_bt = int(dec["revised_branch_turn_1based"])

        tlist = (e0_turns if p["prefix_model"] == "E0" else e1_turns)[(tid, k)]

        # Verify original branch
        orig_pref = [t for t in tlist if int(t["turn"]) < orig_bt]
        orig_branch_native = next(t for t in tlist if int(t["turn"]) == orig_bt)
        ver_orig, _ = replay_to_branch(
            client=client,
            task_id=tid,
            prefix_raw_responses=[t["raw_model_response"] for t in orig_pref],
            expected_native_turns=orig_pref,
            expected_branch_turn_record=orig_branch_native,
            replay_mode="raw_responses",
        )
        if ver_orig.verified_exact:
            orig_replay_ok += 1

        # Verify revised branch (if changed, else reuse)
        if rev_bt == orig_bt:
            ver_rev = ver_orig
            rev_branch_native = orig_branch_native
        else:
            rev_pref = [t for t in tlist if int(t["turn"]) < rev_bt]
            rev_branch_native = next(t for t in tlist if int(t["turn"]) == rev_bt)
            ver_rev, _ = replay_to_branch(
                client=client,
                task_id=tid,
                prefix_raw_responses=[t["raw_model_response"] for t in rev_pref],
                expected_native_turns=rev_pref,
                expected_branch_turn_record=rev_branch_native,
                replay_mode="raw_responses",
            )
        if ver_rev.verified_exact:
            rev_replay_ok += 1

        cat_counts[dec["review_category"]] += 1
        stage_counts[dec["decision_stage"]] += 1

        entries.append({
            "candidate_id": cid,
            "task_id": tid,
            "prefix_model": p["prefix_model"],
            "sample_k": k,
            "probe_stratum": p["probe_stratum"],
            "domain_zh": p.get("domain_zh"),
            "a1_failure_mechanism": p["failure_mechanism"],
            "a1_original_branch_turn_1based": orig_bt,
            "a1_original_student_action_at_branch": orig_branch_native.get("executed_action") or f"LOCAL({orig_branch_native.get('harness_intervention')})",
            "original_branch_replay_exact": ver_orig.verified_exact,
            "review_category": dec["review_category"],
            "original_student_action_reasonable": bool(dec.get("original_student_action_reasonable", False)),
            "revised_branch_turn_1based": rev_bt,
            "branch_moved": (rev_bt != orig_bt),
            "revised_student_action_at_branch": rev_branch_native.get("executed_action") or f"LOCAL({rev_branch_native.get('harness_intervention')})",
            "revised_branch_replay_exact": ver_rev.verified_exact,
            "revised_prefix_local_interventions": ver_rev.prefix_local_interventions,
            "decision_stage": dec["decision_stage"],
            "pilot_priority": dec["pilot_priority"],
            "alt_earlier_turn_1based": dec.get("alt_earlier_turn_1based"),
            "review_rationale": dec["reason"],
            "supervision_research_value": dec["review_category"] != "not_worth_supervision",
        })

    out = {
        "schema_version": "stage-a2-prefix-45-review-ledger-v1",
        "generated_at": "2026-12-17",
        "total_a1_prefixes": len(entries),
        "unique_tasks": len(set(e["task_id"] for e in entries)),
        "original_branch_replay_exact_count": orig_replay_ok,
        "revised_branch_replay_exact_count": rev_replay_ok,
        "branch_moved_count": sum(1 for e in entries if e["branch_moved"]),
        "original_student_action_reasonable_count": sum(1 for e in entries if e["original_student_action_reasonable"]),
        "supervision_valuable_count": sum(1 for e in entries if e["supervision_research_value"]),
        "by_review_category": dict(cat_counts),
        "by_decision_stage": dict(stage_counts),
        "by_pilot_priority": dict(Counter(e["pilot_priority"] for e in entries)),
        "entries": entries,
    }
    out_path = REPO_ROOT / "experiments/phase2/stage_a2/prefix_45_review_ledger.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "entries"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
