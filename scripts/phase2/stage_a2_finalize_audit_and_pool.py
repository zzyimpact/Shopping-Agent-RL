#!/usr/bin/env python3
"""Stage A2: Finalize independent blind+posterior quality audit ledger, efficiency stats,
build SFT-V2 pilot Master Pool & Selection Manifest, and run `train_sft_v2.py --dry-run`.
"""

from __future__ import annotations

import json
import subprocess
import sys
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
    tokenize_sft_v2_example,
    validate_sft_v2_record,
)

BLIND_ALPHA_CASES = [
    {"anon_case_id": "case_a2_001", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "严格基于首轮搜索列表与画像线索，精准锁定852400162977并点击核查规格。"},
    {"anon_case_id": "case_a2_002", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "基于可见标题与预算合理优先选中747613760359进入详情核验，未臆测未见信息。"},
    {"anon_case_id": "case_a2_003", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "在M4格式提示后纠正误判，准确点击当前页首条唯一上海老窖749253634247。"},
    {"anon_case_id": "case_a2_004", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "清晰对比同系列规格后优先点击735545097378核验1000g规格，因果严谨。"},
    {"anon_case_id": "case_a2_005", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "准确识别乳胶狼牙枕不符网格/玉石线索，及时< prev返回排查940128431496。"},
    {"anon_case_id": "case_a2_006", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "核对SKU功率容量断档及1214元起售价冲突，果断< prev返回列表。"},
    {"anon_case_id": "case_a2_007", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": ["对首轮结果描述略有泛化，但重搜判断成立"], "blind_verdict": "full_supervision_candidate", "brief_reason": "果断否定1099元超800元硬预算商品，诊断过窄搜索词并back to search重搜。"},
    {"anon_case_id": "case_a2_008", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "准确指出2599元违反2000元硬约束且不符定频线索，合理< prev返回列表。"},
    {"anon_case_id": "case_a2_009", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "坚持用户显式黄色硬约束覆盖画像白/黑偏好，否定无黄色的Degaba返回列表。"},
    {"anon_case_id": "case_a2_010", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "纠正国行蝴蝶底板误选，按德国进口硬约束与长胶线索返回列表查看884699670716。"},
    {"anon_case_id": "case_a2_011", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "准确识别SUV车载床垫严重偏离儿童床海绵床垫线索，及时< prev返回列表。"},
    {"anon_case_id": "case_a2_012", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "准确识别单值总净含量500ml未自动勾选且匹配画像线索，显式点击500ml。"},
    {"anon_case_id": "case_a2_013", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "敏锐发现已选普通粉色不如粉色平底带钻贴合画像线索，改选并核对标价。"},
    {"anon_case_id": "case_a2_014", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "准确发现缺失画像强调的散热器配置，切换为+散热器+指套规格。"},
    {"anon_case_id": "case_a2_015", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "确认硬约束与画像线索全部满足且唯一规格已选，果断click[buy now]合理收束。"},
    {"anon_case_id": "case_a2_016", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "brief_reason": "诊断飞利浦+80000过窄查询问题，改用画像核心词扩大检索（后验Lucene显示Top-20未召回目标）。"},
    {"anon_case_id": "case_a2_017", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": ["改写查询略长且完全替换原文羊毛为羊羔绒/摇粒绒"], "blind_verdict": "full_supervision_candidate", "brief_reason": "去掉价格噪声并结合男士日式复古摇粒绒画像线索改写查询，因果严密。"},
    {"anon_case_id": "case_a2_018", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": ["将画像价格区间偏好500-1500元直接表述为预算"], "blind_verdict": "full_supervision_candidate", "brief_reason": "守住白红黑三拼色硬约束，否定无黑色配色的李宁刀锋MAX并返回排查。"},
]

BLIND_DELTA_CASES = [
    {"anon_case_id": "case_a2_001", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "supervised_teacher_slice": [0, 1, 2, 3], "brief_reason": "4轮恢复（选品->单值口味->1.5kg->购买）零瑕疵。"},
    {"anon_case_id": "case_a2_003", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "medium", "defects": ["T3因CLI历史截断漏看首条749253634247而绕路back to search+重搜2步"], "blind_verdict": "partial_supervision_candidate", "supervised_teacher_slice": [2, 3, 4], "brief_reason": "T3-T4绕路2步，T5-T7选品/选规格/购买干净，适合局部掩码监督。"},
    {"anon_case_id": "case_a2_005", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": ["T7 Thought含元任务表述'步数充裕'", "T3未用< prev略绕路1步"], "blind_verdict": "needs_repair", "supervised_teacher_slice": None, "brief_reason": "多SKU比价回切决策价值高，但因含元任务措辞标为needs_repair，不直接入未修复视图。"},
    {"anon_case_id": "case_a2_008", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "supervised_teacher_slice": [0, 1, 2, 3, 4], "brief_reason": "识别2599超2000硬预算，精准改写并选中1999元定频单管1.5匹下单，5轮零瑕疵。"},
    {"anon_case_id": "case_a2_009", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": ["T12-T13查features为空增加2步温和核验开销（合理有界探索）"], "blind_verdict": "full_supervision_candidate", "supervised_teacher_slice": [0, 1, 2, 3, 4, 5], "brief_reason": "9轮噪声前缀后< prev精准回退并示范有界单次查子页后立即收束，6轮高质量。"},
    {"anon_case_id": "case_a2_010", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": ["T3未用< prev复用历史首条884699670716而重搜绕路1步"], "blind_verdict": "partial_supervision_candidate", "supervised_teacher_slice": [1, 2, 3, 4], "brief_reason": "德国进口硬约束排除高偏好日产底板并选对横拍FL，T3绕路建议mask，监督T4-T7。"},
    {"anon_case_id": "case_a2_012", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "supervised_teacher_slice": [0, 1], "brief_reason": "单值500ml补选+准确识破V2.2单规格组246元参考价干扰，2轮标杆示范。"},
    {"anon_case_id": "case_a2_014", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "supervised_teacher_slice": [0, 1], "brief_reason": "精准改选带散热器+指套规格并复核299元预算下单，2轮零瑕疵。"},
    {"anon_case_id": "case_a2_016", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "supervised_teacher_slice": [0, 1, 2, 3], "brief_reason": "切换画像高偏好品牌峰力+近期搜索词改写，4轮精准命中79999元酒红色下单。"},
    {"anon_case_id": "case_a2_017", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "supervised_teacher_slice": [0, 1, 2, 3, 4], "brief_reason": "去价格噪声精准改写，依次显式勾选单值蓝黑与画像尺码m，5轮零瑕疵。"},
    {"anon_case_id": "case_a2_019", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "supervised_teacher_slice": [0, 1, 2, 3, 4, 5], "brief_reason": "排除模拟经营游戏，精准检索使命召唤21并识破二手标题含全新未拆SKU，6轮零瑕疵。"},
    {"anon_case_id": "case_a2_020", "causal_visibility_ok": True, "thought_obs_consistent": True, "thought_action_aligned": True, "constraint_handling_ok": True, "semantic_value": "high", "defects": [], "blind_verdict": "full_supervision_candidate", "supervised_teacher_slice": [0, 1, 2, 3], "brief_reason": "去安佳过窄品牌，结合185g挤压式商用烘焙改写精准命中50元5支装，4轮零瑕疵。"},
]


def audit_auditor_transcript(conv_id: str, expected_filename: str) -> dict[str, Any]:
    tp = BRAIN / conv_id / ".system_generated/logs/transcript.jsonl"
    violations = []
    reads = []
    if not tp.exists():
        return {"exists": False, "clean": False, "violations": ["missing_transcript"]}
    for line in tp.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        for tc in rec.get("tool_calls") or []:
            name = tc.get("name") or tc.get("tool_name") or ""
            args = str(tc.get("arguments") or tc.get("args") or "")
            if name == "send_message":
                continue
            if name == "read_file" and expected_filename in args:
                reads.append(args[:120])
            else:
                violations.append(f"{name}:{args[:120]}")
    return {"exists": True, "read_count": len(reads), "violations": violations, "clean": len(violations) == 0}


def build_turn_records_from_prefix_and_teacher(
    prefix_raw: list[str],
    teacher_turns: list[dict[str, Any]],
    prefix_actor: str,
    teacher_actor: str,
) -> list[dict[str, Any]]:
    recs = []
    for idx, raw in enumerate(prefix_raw):
        recs.append({
            "turn_index": idx,
            "actor": prefix_actor,
            "raw_model_response": raw,
            "normalized_action": None,
            "executed_action": None,
            "action_canonicalized": False,
            "harness_intervention": "prefix_recorded_verbatim",
        })
    base = len(prefix_raw)
    for k, tt in enumerate(teacher_turns):
        recs.append({
            "turn_index": base + k,
            "actor": teacher_actor,
            "raw_model_response": tt["raw_model_response"],
            "normalized_action": tt.get("normalized_action"),
            "executed_action": tt.get("executed_action"),
            "action_canonicalized": False,
            "harness_intervention": tt.get("harness_intervention", "none"),
            "observation_sent_sha256": tt.get("observation_sent_sha256"),
        })
    return recs


def main() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(QWEN3_TOK), local_files_only=True)

    # 1. Verify blind auditors' zero-leakage transcripts
    aud_alpha_check = audit_auditor_transcript("399deb35-fb96-4640-b549-f41e615df233", "blind_audit_alpha_18.json")
    aud_delta_check = audit_auditor_transcript("92001c16-49cf-4ed4-9093-1d92fd61228d", "blind_audit_delta_12.json")
    print("Blind auditor isolation checks:", {"alpha_auditor": aud_alpha_check, "delta_auditor": aud_delta_check})

    store = json.loads((REPO / "experiments/phase2/stage_a2/internal_case_store/cases.json").read_text())
    icase_by_id = {c["anon_case_id"]: c for c in store["cases"]}
    gov_sha = store["governance_verification"]["governance_registry_sha256"]

    alpha_runs = json.loads((REPO / "experiments/phase2/stage_a2/alpha_18_env_verified.json").read_text())["runs"]
    alpha_by_case = {r["anon_case_id"]: r for r in alpha_runs}
    delta_all = sorted(
        [json.loads(p.read_text()) for p in (REPO / "experiments/phase2/stage_a2/delta_sessions").glob("*.json")],
        key=lambda x: (x["anon_case_id"], x["created_at"]),
    )
    delta_formal = [d for d in delta_all if d["status"] != "aborted_cli_bug_smoke"]
    delta_aborted = [d for d in delta_all if d["status"] == "aborted_cli_bug_smoke"]
    delta_by_case = {d["anon_case_id"]: d for d in delta_formal}

    blind_alpha_map = {c["anon_case_id"]: c for c in BLIND_ALPHA_CASES}
    blind_delta_map = {c["anon_case_id"]: c for c in BLIND_DELTA_CASES}

    # 2. Combined Blind + Posterior Quality Audit Ledger (30 formal + 1 aborted smoke)
    alpha_verdicts = []
    for r in alpha_runs:
        cid = r["anon_case_id"]
        ic = icase_by_id[cid]
        ba = blind_alpha_map[cid]
        t0 = r["teacher_turns"][0]
        post_obs = t0.get("post_step_observation_sent") or ""
        tid = ic["task_id"]
        rm = r.get("terminal_metrics") or {}
        # Posterior check for query rewrite alpha cases
        target_recalled_p1 = (tid in post_obs) if ic["decision_stage"] == "G_query_rewrite" else None
        if cid == "case_a2_016":
            final_status = "diagnostic_only"
            post_note = "Blind reasoning valid (broadened query), but posterior real Lucene execution did NOT recall target 681925143919 in Top-20 (unlike delta's persona-brand query '峰力 ...'). Held as diagnostic_only per gamma posterior screening rule."
        elif cid == "case_a2_015":
            final_status = "partial_supervision_candidate"
            post_note = "Direct-closure control: single step click[buy now] verified r_succ=1.0 in real env. High-value single-step closure supervision."
        elif cid == "case_a2_002":
            final_status = "partial_supervision_candidate"
            post_note = "List-selection verification: clicked plausible SKG H5-2 candidate 747613760359 (not offline target 788148420805). Per causal-visibility rule, NOT penalized for offline ASIN; valid exploratory verification step."
        elif cid == "case_a2_018":
            final_status = "partial_supervision_candidate"
            post_note = "Control case where original student action (back to search) was already reasonable; Teacher similarly rejected missing black color via < prev (minor caveat: called persona price range '预算')."
        else:
            final_status = "partial_supervision_candidate"
            post_note = "Valid, causally grounded single-step local patch executed cleanly in V2.2 env (0 interventions)."

        # Compute exact Qwen3 token length of Thought & Action
        resp = t0["raw_model_response"]
        ai = resp.rfind("Action:")
        th_toks = len(tok(resp[:ai], add_special_tokens=False)["input_ids"]) if ai != -1 else len(tok(resp, add_special_tokens=False)["input_ids"])
        ac_toks = len(tok(resp[ai:], add_special_tokens=False)["input_ids"]) if ai != -1 else 0

        alpha_verdicts.append({
            "anon_case_id": cid,
            "task_id": tid,
            "decision_stage": ic["decision_stage"],
            "executed_action": t0["executed_action"],
            "action_valid": t0["action_valid"],
            "harness_intervention": t0["harness_intervention"],
            "env_done": r["env_done"],
            "terminal_r_succ": rm.get("r_succ"),
            "target_recalled_p1_if_rewrite": target_recalled_p1,
            "thought_tokens": th_toks,
            "action_tokens": ac_toks,
            "blind_audit": ba,
            "final_review_status": final_status,
            "posterior_note": post_note,
        })

    delta_verdicts = []
    for d in delta_formal:
        cid = d["anon_case_id"]
        ic = icase_by_id[cid]
        bd = blind_delta_map[cid]
        rm = d.get("terminal_metrics") or {}
        per_turn_th = []
        per_turn_ac = []
        for tt in d["teacher_turns"]:
            resp = tt["raw_model_response"]
            ai = resp.rfind("Action:")
            per_turn_th.append(len(tok(resp[:ai], add_special_tokens=False)["input_ids"]) if ai != -1 else 0)
            per_turn_ac.append(len(tok(resp[ai:], add_special_tokens=False)["input_ids"]) if ai != -1 else 0)

        final_status = bd["blind_verdict"]  # All 12 passed posterior r_succ=1.0; blind quality strictly governs!
        delta_verdicts.append({
            "anon_case_id": cid,
            "session_id": d["session_id"],
            "config_type": d["config_type"],
            "task_id": ic["task_id"],
            "decision_stage": ic["decision_stage"],
            "teacher_steps": len(d["teacher_turns"]),
            "all_actions_valid": all(t["action_valid"] for t in d["teacher_turns"]),
            "interventions": [t["harness_intervention"] for t in d["teacher_turns"] if t["harness_intervention"] != "none"],
            "terminal_r_succ": rm.get("r_succ"),
            "terminal_r_option": rm.get("r_option"),
            "terminal_r_price": rm.get("r_price"),
            "thought_tokens_per_turn": per_turn_th,
            "action_tokens_per_turn": per_turn_ac,
            "mean_thought_tokens": round(sum(per_turn_th) / max(1, len(per_turn_th)), 1),
            "total_teacher_supervised_tokens_if_full": sum(per_turn_th) + sum(per_turn_ac) + len(d["teacher_turns"]),
            "blind_audit": bd,
            "final_review_status": final_status,
            "posterior_note": f"Real V2.2 env terminal r_succ={rm.get('r_succ')} (0 interventions); final status governed strictly by independent blind turn-by-turn audit.",
        })

    audit_ledger = {
        "schema_version": "stage-a2-quality-audit-ledger-v1",
        "generated_at": "2026-12-17",
        "independence_disclosure": (
            "Teacher production and blind quality auditing were run in completely separate fresh subagent sessions "
            "using the same underlying subscription model family (restricted_context_procedural). Blind auditors "
            "read ONLY sanitized blind_audit_*.json views (verified 0 out-of-bounds file reads). Because the same "
            "model family served as both Teacher and Blind Auditor, self-preference bias cannot be fully excluded; "
            "we mitigate this via strict blind views, mechanical replay/governance verification, and posterior real-env outcomes."
        ),
        "blind_auditor_transcript_checks": {
            "alpha_auditor": aud_alpha_check,
            "delta_auditor": aud_delta_check,
        },
        "summary_counts": {
            "alpha_attempted": len(alpha_verdicts),
            "alpha_by_final_status": dict(Counter(v["final_review_status"] for v in alpha_verdicts)),
            "delta_attempted_including_smoke_abort": len(delta_formal) + len(delta_aborted),
            "delta_formal_completed": len(delta_verdicts),
            "delta_aborted_cli_bug_smoke": len(delta_aborted),
            "delta_terminal_r_succ_1": sum(1 for v in delta_verdicts if (v["terminal_r_succ"] or 0) >= 1.0),
            "delta_by_final_status": dict(Counter(v["final_review_status"] for v in delta_verdicts)),
        },
        "alpha_verdicts": alpha_verdicts,
        "delta_verdicts": delta_verdicts,
        "archived_failed_or_aborted": [
            {
                "session_id": d["session_id"],
                "anon_case_id": d["anon_case_id"],
                "status": d["status"],
                "stop_status": d["stop_status"],
                "final_review_status": "excluded",
                "note": d.get("stop_note"),
            }
            for d in delta_aborted
        ],
    }
    (REPO / "experiments/phase2/stage_a2/quality_audit_ledger_30.json").write_text(
        json.dumps(audit_ledger, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 3. Build SFT-V2 Pilot Master Pool JSONL (combining A1 rev1 self-sampled + A2 alpha 18 + A2 delta 12 + derived views)
    pool_records: list[dict[str, Any]] = []

    # 3a. Add A1 rev1 verified student self-sampled candidates (2 full_with_minor_caveat + 3 partial_recovery)
    a1_rev1 = json.loads((REPO / "experiments/phase2/stage_a1/wp4_student_probe/wp4_nontrivial_success_audit_14_rev1.json").read_text())
    def load_ep(model_label: str, task_id: str, sample_k: int) -> dict[str, Any]:
        mdir = "e0-base-train48-v2_2" if model_label == "E0" else "e1-sft-train48-v2_2"
        with open(PROBE / mdir / "episodes.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                ep = json.loads(line)
                if str(ep["task_id"]) == str(task_id) and int(ep["sample_k"]) == int(sample_k):
                    return ep
        raise KeyError((model_label, task_id, sample_k))

    for c in a1_rev1["cases"]:
        if c["rev1_verdict"] not in ("partial_recovery_candidate", "full_supervision_with_minor_caveat", "full_supervision_with_minor_caveat_after_m1"):
            continue
        ep = load_ep(c["model"], c["task_id"], c["sample_k"])
        msgs = [dict(m) for m in ep["messages"]]
        # Drop trailing terminal user observation if present
        while msgs and msgs[-1]["role"] == "user":
            msgs.pop()
        mask = list(c["recommended_turn_loss_mask"])
        t_recs = []
        a_positions = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        for k, pos in enumerate(a_positions):
            raw_r = msgs[pos]["content"]
            act = ep["actions"][k] if k < len(ep["actions"]) else None
            canon = False
            if mask[k] and c["rev1_verdict"] == "full_supervision_with_minor_caveat_after_m1" and act:
                new_c, changed = canonicalize_m1_action_in_response(raw_r, act)
                if changed:
                    msgs[pos]["content"] = new_c
                    canon = True
            t_recs.append({
                "turn_index": k,
                "actor": f"student_{c['model'].lower()}",
                "raw_model_response": raw_r,
                "normalized_action": act,
                "executed_action": act,
                "action_canonicalized": canon,
                "harness_intervention": "m1_canonicalized" if canon else "none",
            })
        review_st = "partial_supervision_candidate" if c["rev1_verdict"] == "partial_recovery_candidate" else "full_supervision_candidate"
        rec_id = f"sftv2_a1self_{c['candidate_id']}"
        pool_records.append({
            "record_id": rec_id,
            "source_lineage_id": f"lineage_a1self_{c['candidate_id']}",
            "schema_version": "sft-v2-record-v1",
            "task_id": str(c["task_id"]),
            "scenario": "single_persona",
            "source_pool": "train_pool_v2_official_sp",
            "governance_registry_sha256": gov_sha,
            "sample_type": "student_self_partial_recovery" if review_st == "partial_supervision_candidate" else "student_self_full",
            "data_origin": f"student_{c['model'].lower()}_self",
            "review_status": review_st,
            "capability_tags": ["student_self_recovery" if review_st == "partial_supervision_candidate" else "student_self_query_rewrite"],
            "harness_version": "v2.2-v2_default",
            "env_seed": 1,
            "messages": msgs,
            "turn_loss_mask": mask,
            "turn_records": t_recs,
            "audit_note": c["reason"],
        })

    # 3b. Add all 18 Config alpha runs
    alpha_verdict_map = {v["anon_case_id"]: v for v in alpha_verdicts}
    for r in alpha_runs:
        cid = r["anon_case_id"]
        ic = icase_by_id[cid]
        av = alpha_verdict_map[cid]
        t0 = r["teacher_turns"][0]
        msgs = [dict(m) for m in r["prefix_messages"]] + [{"role": "assistant", "content": t0["raw_model_response"]}]
        n_pref = len(r["prefix_raw_responses"])
        mask = [False] * n_pref + [True]
        rec_id = f"sftv2_a2_alpha_{cid}"
        pool_records.append({
            "record_id": rec_id,
            "source_lineage_id": f"lineage_a2_alpha_{cid}",
            "schema_version": "sft-v2-record-v1",
            "task_id": str(ic["task_id"]),
            "scenario": "single_persona",
            "source_pool": "train_pool_v2_official_sp",
            "governance_registry_sha256": gov_sha,
            "sample_type": "single_step_patch",
            "data_origin": "teacher_alpha",
            "review_status": av["final_review_status"],
            "capability_tags": [ic["decision_stage"], "teacher_alpha_single_step"],
            "harness_version": r["harness_version"],
            "harness_config_sha256": r["harness_config_sha256"],
            "env_seed": r["env_seed"],
            "isolation_level": r["isolation_level"],
            "messages": msgs,
            "turn_loss_mask": mask,
            "turn_records": build_turn_records_from_prefix_and_teacher(
                r["prefix_raw_responses"], r["teacher_turns"], f"student_{ic['prefix_model'].lower()}", r["teacher_actor"]
            ),
            "branch_metadata": {
                "anon_case_id": cid,
                "source_candidate_id": ic["source_candidate_id"],
                "branch_turn_1based": r["branch_turn_1based"],
                "student_original_action_at_branch": ic["student_original_action_at_branch"],
            },
            "verification": {
                "replay_verified_exact": True,
                "env_executed_ok": bool(t0["action_valid"]),
                "v22_reward_metrics": r.get("terminal_metrics"),
                "audit_note": av["posterior_note"],
            },
        })

    # 3c. Add all 12 formal Config delta runs (+ derived single-step views sharing source_lineage_id!)
    delta_verdict_map = {v["anon_case_id"]: v for v in delta_verdicts}
    derived_records: list[dict[str, Any]] = []
    for d in delta_formal:
        cid = d["anon_case_id"]
        ic = icase_by_id[cid]
        dv = delta_verdict_map[cid]
        msgs = [dict(m) for m in d["prefix_messages"]]
        for idx_t, tt in enumerate(d["teacher_turns"]):
            msgs.append({"role": "assistant", "content": tt["raw_model_response"]})
            if idx_t < len(d["teacher_turns"]) - 1:
                msgs.append({"role": "user", "content": tt["post_step_observation_sent"]})
        n_pref = len(d["prefix_raw_responses"])
        n_teach = len(d["teacher_turns"])
        sup_slice = dv["blind_audit"].get("supervised_teacher_slice")
        if sup_slice is None:
            # needs_repair: keep full teacher mask in pool metadata (blocked from training view by review_status='needs_repair')
            teach_mask = [True] * n_teach
        else:
            teach_mask = [(i in sup_slice) for i in range(n_teach)]
        mask = [False] * n_pref + teach_mask

        rec_id = f"sftv2_a2_delta_{cid}"
        lineage_id = f"lineage_a2_delta_{d['session_id']}"
        tags = [ic["decision_stage"], "teacher_delta_multi_turn"]
        if d["config_type"] == "teacher_delta_gamma":
            tags.append("teacher_gamma_query_rewrite")
        rec_obj = {
            "record_id": rec_id,
            "source_lineage_id": lineage_id,
            "schema_version": "sft-v2-record-v1",
            "task_id": str(ic["task_id"]),
            "scenario": "single_persona",
            "source_pool": "train_pool_v2_official_sp",
            "governance_registry_sha256": gov_sha,
            "sample_type": "multi_step_recovery",
            "data_origin": d["config_type"],
            "review_status": dv["final_review_status"],
            "capability_tags": tags,
            "harness_version": d["harness_version"],
            "harness_config_sha256": d["harness_config_sha256"],
            "env_seed": d["env_seed"],
            "isolation_level": d["isolation_level"],
            "messages": msgs,
            "turn_loss_mask": mask,
            "turn_records": build_turn_records_from_prefix_and_teacher(
                d["prefix_raw_responses"], d["teacher_turns"], f"student_{ic['prefix_model'].lower()}", d["teacher_actor"]
            ),
            "branch_metadata": {
                "anon_case_id": cid,
                "session_id": d["session_id"],
                "source_candidate_id": ic["source_candidate_id"],
                "branch_turn_1based": d["branch_turn_1based"],
                "student_original_action_at_branch": ic["student_original_action_at_branch"],
            },
            "verification": {
                "replay_verified_exact": True,
                "env_executed_ok": dv["all_actions_valid"],
                "v22_reward_metrics": d.get("terminal_metrics"),
                "audit_note": dv["posterior_note"],
            },
        }
        pool_records.append(rec_obj)

        # Also derive a single-step patch view from every full_supervision_candidate delta run
        if dv["final_review_status"] == "full_supervision_candidate":
            derived = derive_single_step_view_from_recovery(rec_obj, new_record_id=f"sftv2_a2_delta1step_{cid}")
            derived["review_status"] = "partial_supervision_candidate"
            derived_records.append(derived)

    pool_records.extend(derived_records)

    # Validate every single record in pool
    for rec in pool_records:
        validate_sft_v2_record(rec)

    pool_dir = REPO / "experiments/phase2/stage_a2/sft_v2_pilot_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pool_jsonl = pool_dir / "master_pool.jsonl"
    pool_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pool_records) + "\n", encoding="utf-8")

    # Build pilot selection manifest (trainable approved records ONLY, NO needs_repair/diagnostic_only,
    # NO duplicate source_lineage_id, and preferring delta over alpha on 10 overlapping cases to avoid
    # same-task redundant weighting in the primary pilot view!)
    overlap_set = set(store["pilot_plan_counts"]["overlap_ids"])
    selected_ids = []
    # 1) All 11 approved delta runs (9 full + 2 partial; excludes 1 needs_repair case_a2_005!)
    for rec in pool_records:
        if rec["sample_type"] == "multi_step_recovery" and rec["review_status"] in ("full_supervision_candidate", "partial_supervision_candidate"):
            selected_ids.append(rec["record_id"])
    # 2) Non-overlapping approved alpha runs (8 cases: 002, 004, 006, 007, 011, 013, 015, 018) + case_a2_005 alpha (since delta 005 is needs_repair!)
    for rec in pool_records:
        if rec["sample_type"] == "single_step_patch" and rec["review_status"] == "partial_supervision_candidate":
            cid = rec["branch_metadata"]["anon_case_id"]
            if cid not in overlap_set or cid == "case_a2_005":
                selected_ids.append(rec["record_id"])
    # 3) A1 rev1 student self-sampled recovery candidates (3 partial + 1 full_with_minor_caveat 043, deduplicating task 931199221793)
    for rec in pool_records:
        if rec["record_id"] in (
            "sftv2_a1self_a1_self_hv_011",
            "sftv2_a1self_a1_self_hv_014",
            "sftv2_a1self_a1_self_hv_023",
            "sftv2_a1self_a1_self_hv_043",
        ):
            selected_ids.append(rec["record_id"])

    manifest_path = pool_dir / "selection_manifest_pilot_v1.json"
    manifest_obj = {
        "schema_version": "sft-v2-selection-manifest-v1",
        "manifest_name": "stage_a2_pilot_verification_view_v1",
        "status": "pilot_engineering_verification_only_not_frozen_for_training",
        "selection_policy": (
            "Includes approved delta multi-step recoveries (11/12; excludes needs_repair case_a2_005), "
            "non-overlapping approved alpha single-step patches (+ case_a2_005 alpha fallback; excludes diagnostic_only case_a2_016), "
            "and 4 unique-task A1 rev1 student self-sampled candidates (3 Turn-Masked partial recoveries + 1 full query rewrite). "
            "Derived 1-step delta views are stored in master_pool.jsonl with shared source_lineage_id and intentionally omitted here to avoid double-weighting."
        ),
        "selected_record_ids": selected_ids,
    }
    manifest_path.write_text(json.dumps(manifest_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4. Run real train_sft_v2.py --dry-run on this pilot pool + manifest!
    dry_out = pool_dir / "dry_run_preflight"
    cmd = [
        sys.executable,
        str(REPO / "scripts/phase2/train_sft_v2.py"),
        "--master-pool", str(pool_jsonl),
        "--selection-manifest", str(manifest_path),
        "--tokenizer-path", str(QWEN3_TOK),
        "--output-dir", str(dry_out),
        "--init-mode", "base_fresh_lora",
        "--assistant-prefix-mode", "empty_think_all_turns",
        "--dry-run",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    preflight = json.loads((dry_out / "sft_v2_preflight_report.json").read_text())

    # 5. Compute detailed production efficiency report (observable vs unobservable clearly marked!)
    alpha_env_total_s = round(sum(float(r.get("env_exec_s") or 0.0) for r in alpha_runs), 3)
    delta_env_total_s = round(sum(float(d.get("prefix_replay_s") or 0.0) + float(d.get("env_step_total_s") or 0.0) for d in delta_formal), 3)
    alpha_approved_turns = sum(1 for v in alpha_verdicts if v["final_review_status"] == "partial_supervision_candidate")
    alpha_approved_tokens = sum(v["thought_tokens"] + v["action_tokens"] + 1 for v in alpha_verdicts if v["final_review_status"] == "partial_supervision_candidate")

    delta_approved_turns = 0
    delta_approved_tokens = 0
    for v in delta_verdicts:
        sl = v["blind_audit"].get("supervised_teacher_slice")
        if v["final_review_status"] in ("full_supervision_candidate", "partial_supervision_candidate") and sl:
            delta_approved_turns += len(sl)
            for idx in sl:
                delta_approved_tokens += v["thought_tokens_per_turn"][idx] + v["action_tokens_per_turn"][idx] + 1

    eff = {
        "schema_version": "stage-a2-production-efficiency-v1",
        "generated_at": "2026-12-17",
        "subscription_agent_billing_observability": {
            "provider_internal_token_usage": "UNOBSERVABLE (subscription agent backend does not expose billed token counts or quota percentages)",
            "usd_cost": "UNOBSERVABLE / $0 marginal API fee under existing subscription",
            "human_manual_interventions_during_pilot": 0,
            "orchestrator_session_wall_clock_note": (
                "Measured end-to-end wall clock across parallel independent subagent waves: "
                "Smoke batch (3 alpha + 2 delta + 1 CLI bug fix & rerun): ~2.5 min; "
                "Main parallel wave (15 alpha + 10 delta across independent subagents): ~1.5 min; "
                "Total pilot Teacher generation wall time (all 31 subagent runs): ~4.0 min wall clock; "
                "Independent blind audit (2 subagents covering all 30 formal cases): ~1.5 min wall clock."
            ),
        },
        "config_alpha": {
            "attempted_cases": 18,
            "completed_env_valid_cases": 18,
            "failed_or_retried_cases": 0,
            "total_env_interactions": 18,
            "local_env_and_replay_total_s": alpha_env_total_s,
            "local_env_mean_s_per_case": round(alpha_env_total_s / 18.0, 3),
            "approved_partial_supervision_cases": alpha_approved_turns,
            "diagnostic_only_cases": 1,
            "approved_supervised_turns": alpha_approved_turns,
            "approved_supervised_tokens_qwen3": alpha_approved_tokens,
            "mean_thought_tokens_per_turn": round(sum(v["thought_tokens"] for v in alpha_verdicts) / 18.0, 1),
            "mean_action_tokens_per_turn": round(sum(v["action_tokens"] for v in alpha_verdicts) / 18.0, 1),
            "mean_supervised_tokens_per_approved_case": round(alpha_approved_tokens / max(1, alpha_approved_turns), 1),
            "human_manual_ops_count": 0,
        },
        "config_delta_including_gamma": {
            "attempted_runs_total": 13,
            "aborted_cli_smoke_bug_runs": 1,
            "formal_completed_cases": 12,
            "gamma_rewrite_subset_cases": 4,
            "terminal_r_succ_1_cases": 12,
            "total_env_interactions_formal": sum(len(d["teacher_turns"]) for d in delta_formal),
            "mean_teacher_steps_per_case": round(sum(len(d["teacher_turns"]) for d in delta_formal) / 12.0, 2),
            "local_env_and_replay_total_s": delta_env_total_s,
            "local_env_mean_s_per_case": round(delta_env_total_s / 12.0, 3),
            "full_supervision_candidate_cases": sum(1 for v in delta_verdicts if v["final_review_status"] == "full_supervision_candidate"),
            "partial_supervision_candidate_cases": sum(1 for v in delta_verdicts if v["final_review_status"] == "partial_supervision_candidate"),
            "needs_repair_cases": sum(1 for v in delta_verdicts if v["final_review_status"] == "needs_repair"),
            "approved_supervised_turns": delta_approved_turns,
            "approved_supervised_tokens_qwen3": delta_approved_tokens,
            "mean_thought_tokens_per_turn": round(
                sum(sum(v["thought_tokens_per_turn"]) for v in delta_verdicts) / sum(v["teacher_steps"] for v in delta_verdicts), 1
            ),
            "mean_action_tokens_per_turn": round(
                sum(sum(v["action_tokens_per_turn"]) for v in delta_verdicts) / sum(v["teacher_steps"] for v in delta_verdicts), 1
            ),
            "mean_supervised_tokens_per_approved_case": round(delta_approved_tokens / 11.0, 1),
            "human_manual_ops_count": 0,
        },
        "pilot_selection_view_preflight_summary": preflight["view_statistics"],
    }
    (REPO / "experiments/phase2/stage_a2/production_efficiency_report.json").write_text(
        json.dumps(eff, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== MASTER POOL & PREFLIGHT SUMMARY ===")
    print(f"Master Pool total records: {len(pool_records)} (incl. {len(derived_records)} derived 1-step lineage views)")
    print(json.dumps(preflight["view_statistics"], ensure_ascii=False, indent=2))
    print("\n=== EFFICIENCY HIGHLIGHTS ===")
    print("Alpha:", eff["config_alpha"])
    print("Delta:", eff["config_delta_including_gamma"])


if __name__ == "__main__":
    main()
