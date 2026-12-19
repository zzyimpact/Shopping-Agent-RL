#!/usr/bin/env python3
"""Stage A3.2 WP-A3.2.2: Exclusive 130-Case Production Manifest Builder,
130/130 Live V2.2 CPU `raw_responses` Exact Prefix Replay Verification (`verified_exact == True`),
Internal Case Store, Strictly Whitelist-Validated Decision Views, and Complete Exclusion/Reserve Ledger.

Enforces:
  - 1 task = 1 primary branch = 1 primary Teacher attempt (130 unique task_ids, 130 unique title_clusters).
  - Exact approved quota: 60 B (38 B1-delta, 14 B2-delta, 8 B-Exit-alpha), 34 A (24 alpha, 10 delta),
    22 G (22 gamma), 14 C (9 alpha, 5 delta) = 130 total (41 alpha + 89 delta incl. 22 gamma).
  - Exact approved 3-batch schedule: Batch-0 (20) + Batch-1 (55) + Batch-2 (55).
  - Zero governance violations (`assert_sft_v2_task_ids_allowed`), zero overlap with View3-A4a-rev1 /
    Heldout-19 / Scarce-Hist-30.
  - 130/130 `replay_to_branch(..., replay_mode='raw_responses')` `verified_exact == True`.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH, assert_sft_v2_task_ids_allowed
from env.teacher_env_client import TeacherEnvClient
from training.sft_v2_replay import replay_to_branch
from training.sft_v2_teacher_views import build_decision_view, build_internal_case_record

GOV_CSV = REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH
CATALOG_PATH = ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"
OUT_ROOT = REPO_ROOT / "experiments/phase2/stage_a3_2"
ENDPOINT = "http://127.0.0.1:56116"
EXPECTED_HARNESS_SHA = "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9"

RUN_DIRS = {
    "primary": ROOT / "phase2-stage-a3_2-runs/e1_primary_360",
    "reserve": ROOT / "phase2-stage-a3_2-runs/e1_reserve_90",
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_catalog() -> dict[str, dict[str, Any]]:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {str(item.get("asin") or item.get("item_id") or item.get("id")): item for item in raw}
    return {str(k): v for k, v in raw.items()}


def title_dissimilarity(a: str, b: str) -> float:
    sa = set(a.replace(" ", ""))
    sb = set(b.replace(" ", ""))
    if not sa or not sb:
        return 0.5
    return 1.0 - (len(sa & sb) / max(1, len(sa | sb)))


def find_target_reclick_branch_turn(tid: str, turns: list[dict[str, Any]]) -> int | None:
    """Find the earliest 1-based turn on the target product detail page where the student
    was about to re-click an already-selected option or enter a target-page loop."""
    on_target = False
    seen_any = set()
    first_target_t = None
    for tr in turns:
        tno = int(tr["turn"])
        exe = str(tr.get("executed_action") or "")
        raw = str(tr.get("raw_extracted_action") or exe)
        iv = str(tr.get("harness_intervention") or "")
        obs = str(tr.get("policy_observation_sent") or "")
        if exe == f"click[{tid}]":
            on_target = True
            if first_target_t is None:
                first_target_t = tno
        elif exe.startswith("search["):
            on_target = False
        elif on_target and "[商品状态]" in obs and raw.startswith("click[") and raw.endswith("]"):
            lbl = raw[6:-1].strip().lower()
            if lbl in ("< prev", "back to search"):
                on_target = False
                continue
            if lbl not in ("features", "description", "reviews", "buy now", "next >"):
                if lbl in seen_any or iv == "blocked_redundant_reclick":
                    return tno
                seen_any.add(lbl)
    # Fallback: if reached target and looped to max_steps / context_limit, branch right after first option or target entry
    if first_target_t is not None and first_target_t + 2 <= len(turns):
        return first_target_t + 2
    return None


def main() -> None:
    t_start = time.monotonic()
    (OUT_ROOT / "wp2_manifest").mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "internal_case_store").mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "decision_views").mkdir(parents=True, exist_ok=True)

    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        gov_by_tid = {r["task_id"]: r for r in csv.DictReader(f)}
    gov_sha = sha256_file(GOV_CSV)
    catalog = load_catalog()

    # Load native episodes & turns for Primary-360 + Reserve-90
    eps_by_tid: dict[str, tuple[str, dict[str, Any]]] = {}
    turns_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_prov: dict[str, dict[str, str]] = {}
    for label, rdir in RUN_DIRS.items():
        ep_p = rdir / "episodes.jsonl"
        tr_p = rdir / "turns.jsonl"
        source_prov[label] = {
            "episodes_jsonl": str(ep_p),
            "episodes_sha256": sha256_file(ep_p),
            "turns_jsonl": str(tr_p),
            "turns_sha256": sha256_file(tr_p),
        }
        for ep in load_jsonl(ep_p):
            eps_by_tid[str(ep["task_id"])] = (label, ep)
        for tr in load_jsonl(tr_p):
            turns_by_tid[str(tr["task_id"])].append(tr)
    for tid in turns_by_tid:
        turns_by_tid[tid].sort(key=lambda x: int(x["turn"]))

    pre = json.loads((OUT_ROOT / "wp2_prereview_all_450.json").read_text(encoding="utf-8"))
    screened = pre["screened_candidates"]
    ana = json.loads((OUT_ROOT / "wp1_rollout_analysis_all_450.json").read_text(encoding="utf-8"))
    ana_by_tid = {str(x["task_id"]): x for x in ana["failed_episodes"]}

    # Enrich each screened candidate with visibility score & exact branch turns
    enriched: list[dict[str, Any]] = []
    for s in screened:
        tid = str(s["task_id"])
        src_label, ep = eps_by_tid[tid]
        trs = turns_by_tid[tid]
        a = ana_by_tid[tid]
        dissim = title_dissimilarity(s["target_title"], s["wrong_title"])
        # Quality score for wrong-item clarity (higher = sharper visible conflict!)
        clarity_score = (
            (3.0 if s["visible_budget_conflict"] else 0.0)
            + 2.0 * dissim
            + (0.5 if s["first_p1_rank"] is not None and s["first_p1_rank"] <= 6 else 0.0)
            + (0.3 if s["steps"] <= 8 else 0.0)
        )
        # Check if candidate has target-page repeat option click / oscillation
        reclick_t = find_target_reclick_branch_turn(tid, trs) if a["reached_target"] and (
            ep["status"] in ("max_steps", "context_limit")
            or any(tr.get("harness_intervention") == "blocked_redundant_reclick" for tr in trs)
        ) else None

        s2 = dict(s)
        s2["clarity_score"] = round(clarity_score, 4)
        s2["title_dissimilarity"] = round(dissim, 4)
        s2["is_multi_opt"] = bool(a["is_multi_opt"])
        s2["reclick_branch_turn"] = reclick_t
        s2["first_wrong_click_turn"] = a["first_wrong_click_turn"]
        s2["first_target_click_turn"] = a["first_target_click_turn"]
        s2["reached_target"] = bool(a["reached_target"])
        s2["target_shown"] = bool(a["target_shown"])
        enriched.append(s2)

    used_tids: set[str] = set()
    used_clusters: set[str] = set()
    selected: list[dict[str, Any]] = []

    def can_take(c: dict[str, Any]) -> bool:
        tid = c["task_id"]
        cid = gov_by_tid[tid]["title_cluster_id"]
        return tid not in used_tids and cid not in used_clusters

    def take(
        c: dict[str, Any],
        *,
        sub_config: str,
        config_type: str,
        decision_category: str,
        branch_type: str,
        branch_turn_1based: int,
        sub_bucket: str,
        rationale: str,
    ) -> None:
        tid = c["task_id"]
        cid = gov_by_tid[tid]["title_cluster_id"]
        assert can_take(c), f"Duplicate task or cluster: {tid} / {cid}"
        used_tids.add(tid)
        used_clusters.add(cid)
        selected.append({
            "task_id": tid,
            "source_batch": c["source_batch"],
            "sub_config": sub_config,
            "config_type": config_type,
            "decision_category": decision_category,
            "branch_type": branch_type,
            "branch_turn_1based": int(branch_turn_1based),
            "sub_bucket": sub_bucket,
            "review_rationale": rationale,
            "clarity_score": c["clarity_score"],
            "fail_mechanism": c["fail_mechanism"],
            "domain_zh": c["domain_zh"],
            "sft_pool": gov_by_tid[tid]["sft_pool"],
        })

    # Pools
    clean_ab1 = [
        c for c in enriched
        if c["fail_mechanism"] in ("wrong_product_target_visible_on_p1", "recalled_but_timeout_or_loop")
        and not c["reasonable_alt_risk"]
        and not c["has_placeholder_opt"]
    ]
    clean_b2g = [
        c for c in enriched
        if c["fail_mechanism"] in ("wrong_product_search_recall_miss", "search_recall_deficit_timeout")
        and not c["reasonable_alt_risk"]
        and not c["has_placeholder_opt"]
    ]
    clean_c = [
        c for c in enriched
        if c["reached_target"]
        and not c["has_placeholder_opt"]
    ]

    # Helper: pick k items with domain diversity bias from sorted candidates
    def pick_diverse(pool: list[dict[str, Any]], k: int, key_fn) -> list[dict[str, Any]]:
        cands = [c for c in pool if can_take(c)]
        cands.sort(key=key_fn, reverse=True)
        # Take top 1.5*k quality band, then prefer balanced domains inside that band
        band = cands[: max(k, int(k * 1.35))]
        chosen: list[dict[str, Any]] = []
        dom_c = Counter()
        while len(chosen) < k and band:
            # Score = quality rank penalty + domain balance bonus
            best_idx = min(
                range(len(band)),
                key=lambda i: (dom_c[band[i]["domain_zh"]] * 0.35 + i * 0.08),
            )
            item = band.pop(best_idx)
            if not can_take(item):
                continue
            chosen.append(item)
            dom_c[item["domain_zh"]] += 1
        return chosen

    # 1. B-Exit-alpha (8): sharpest unmistakable wrong-item detail-page mismatches (5 from AB1 + 3 from B2G)
    b_exit_ab1 = [
        c for c in clean_ab1
        if any(o["bucket"] == "B1_Recovery" for o in c["opportunities"])
        and c["first_wrong_click_turn"] is not None
        and c["first_wrong_click_turn"] <= 4
    ]
    b_exit_b2g = [
        c for c in clean_b2g
        if any(o["bucket"] == "B2_Recovery" for o in c["opportunities"])
        and c["first_wrong_click_turn"] is not None
        and c["first_wrong_click_turn"] <= 4
    ]
    for c in pick_diverse(b_exit_ab1, 5, lambda x: (x["visible_budget_conflict"], x["clarity_score"], x["task_id"])):
        bt = [o["branch_turn_1based"] for o in c["opportunities"] if o["bucket"] == "B1_Recovery"][0]
        take(
            c,
            sub_config="B_Exit_alpha",
            config_type="teacher_alpha",
            decision_category="B_item_verification_recovery",
            branch_type="Recovery",
            branch_turn_1based=bt,
            sub_bucket="B_Exit_to_list",
            rationale=f"错品详情页存在明确可见冲突({'预算冲突' if c['visible_budget_conflict'] else '品类/属性显著不符'})，单步退出返回列表。",
        )
    for c in pick_diverse(b_exit_b2g, 3, lambda x: (x["visible_budget_conflict"], x["clarity_score"], x["task_id"])):
        bt = [o["branch_turn_1based"] for o in c["opportunities"] if o["bucket"] == "B2_Recovery"][0]
        take(
            c,
            sub_config="B_Exit_alpha",
            config_type="teacher_alpha",
            decision_category="B_item_verification_recovery",
            branch_type="Recovery",
            branch_turn_1based=bt,
            sub_bucket="B_Exit_to_search",
            rationale=f"错品详情页存在明确可见冲突({'预算冲突' if c['visible_budget_conflict'] else '品类/属性显著不符'})且原列表召回不足，单步果断退出。",
        )

    # 2. B1-delta (38): wrong-item detail page -> exit via < prev -> reselect on prior list -> buy
    b1_pool = [
        c for c in clean_ab1
        if can_take(c)
        and any(o["bucket"] == "B1_Recovery" for o in c["opportunities"])
        and c["first_wrong_click_turn"] is not None
        and c["first_wrong_click_turn"] <= 6
    ]
    for c in pick_diverse(b1_pool, 38, lambda x: (x["visible_budget_conflict"], x["clarity_score"], x["task_id"])):
        bt = [o["branch_turn_1based"] for o in c["opportunities"] if o["bucket"] == "B1_Recovery"][0]
        take(
            c,
            sub_config="B1_delta",
            config_type="teacher_delta",
            decision_category="B_item_verification_recovery",
            branch_type="Recovery",
            branch_turn_1based=bt,
            sub_bucket="B1_exit_return_list_reselect",
            rationale=f"学生误入不匹配商品页(T{bt})而原搜索列表已有合理候选，接管识别不匹配、退出回列表重选并完成闭环购买。",
        )

    # 3. A-Prevention-delta (10) & A-Prevention-alpha (24) from remaining clean_AB1
    a_pool = [
        c for c in clean_ab1
        if can_take(c)
        and any(o["bucket"] == "A_Prevention" for o in c["opportunities"])
    ]
    # Prefer multi-option or higher-rank cases for A-Prevention-delta (10), remaining clearest for A-Prevention-alpha (24)
    a_delta_picks = pick_diverse(
        a_pool,
        10,
        lambda x: (x["is_multi_opt"], x["clarity_score"], x["task_id"]),
    )
    for c in a_delta_picks:
        bt = [o["branch_turn_1based"] for o in c["opportunities"] if o["bucket"] == "A_Prevention"][0]
        take(
            c,
            sub_config="A_Prevention_delta",
            config_type="teacher_delta",
            decision_category="A_list_selection",
            branch_type="Prevention",
            branch_turn_1based=bt,
            sub_bucket="A_list_prevent_multi_turn",
            rationale=f"搜索列表页(T{bt})目标与错选品存在可见区分证据，接管预防错选并完成后续规格核验与下单闭环。",
        )
    a_alpha_pool = [c for c in a_pool if can_take(c)]
    for c in pick_diverse(a_alpha_pool, 24, lambda x: (x["clarity_score"], not x["is_multi_opt"], x["task_id"])):
        bt = [o["branch_turn_1based"] for o in c["opportunities"] if o["bucket"] == "A_Prevention"][0]
        take(
            c,
            sub_config="A_Prevention_alpha",
            config_type="teacher_alpha",
            decision_category="A_list_selection",
            branch_type="Prevention",
            branch_turn_1based=bt,
            sub_bucket="A_list_prevent_single_step",
            rationale=f"搜索列表页(T{bt})可见标题/价格/画像线索足以区分合理候选，单步示范正确选品预防错点。",
        )

    # 4. B2-delta (14): wrong-item detail page after recall miss -> exit + rewrite search + buy
    b2_pool = [
        c for c in clean_b2g
        if can_take(c)
        and any(o["bucket"] == "B2_Recovery" for o in c["opportunities"])
        and c["first_wrong_click_turn"] is not None
        and c["first_wrong_click_turn"] <= 6
    ]
    for c in pick_diverse(b2_pool, 14, lambda x: (x["visible_budget_conflict"], x["clarity_score"], x["task_id"])):
        bt = [o["branch_turn_1based"] for o in c["opportunities"] if o["bucket"] == "B2_Recovery"][0]
        take(
            c,
            sub_config="B2_delta",
            config_type="teacher_delta",
            decision_category="B_item_verification_recovery",
            branch_type="Recovery",
            branch_turn_1based=bt,
            sub_bucket="B2_exit_and_rewrite_search",
            rationale=f"首搜未召回合适候选且学生误入错品详情页(T{bt})，接管识别不匹配、退出重搜并完成购买闭环。",
        )

    # 5. G-gamma (22): recall-miss list page -> back to search + effective rewrite + buy
    # Follow §4.4 soft sub-quotas: price_noise=8, narrow_soft_pref=up to 6, missing_clue=up to 7, duplicate_search_loop=3
    g_pool = [
        c for c in clean_b2g
        if can_take(c)
        and any(o["bucket"] == "G_Rewrite" for o in c["opportunities"])
    ]
    g_picked: list[tuple[dict[str, Any], str]] = []
    g_soft_plan = [
        ("duplicate_search_loop", 3),
        ("narrow_soft_pref", 6),
        ("missing_clue", 5),
        ("price_noise", 8),
    ]
    for gsub, q in g_soft_plan:
        sub_p = [c for c in g_pool if can_take(c) and c["g_subproblem"] == gsub]
        for c in pick_diverse(sub_p, min(q, len(sub_p)), lambda x: (x["clarity_score"], x["task_id"])):
            bt = [o["branch_turn_1based"] for o in c["opportunities"] if o["bucket"] == "G_Rewrite"][0]
            take(
                c,
                sub_config="G_gamma",
                config_type="teacher_delta",
                decision_category="G_query_rewrite",
                branch_type="Recovery",
                branch_turn_1based=bt,
                sub_bucket=f"G_{gsub}",
                rationale=f"首搜({gsub})未召回匹配商品，在列表页(T{bt})接管执行有效检索改写并完成闭环购买。",
            )
            g_picked.append((c, gsub))
    # Fill remaining G slots (if narrow_soft_pref < 6) from missing_clue / price_noise
    rem_g = 22 - len(g_picked)
    if rem_g > 0:
        g_rem_pool = [c for c in g_pool if can_take(c)]
        for c in pick_diverse(g_rem_pool, rem_g, lambda x: (x["g_subproblem"] == "missing_clue", x["clarity_score"], x["task_id"])):
            bt = [o["branch_turn_1based"] for o in c["opportunities"] if o["bucket"] == "G_Rewrite"][0]
            gsub = c["g_subproblem"] or "recall_miss_rewrite"
            take(
                c,
                sub_config="G_gamma",
                config_type="teacher_delta",
                decision_category="G_query_rewrite",
                branch_type="Recovery",
                branch_turn_1based=bt,
                sub_bucket=f"G_{gsub}",
                rationale=f"首搜({gsub})未召回匹配商品，在列表页(T{bt})接管执行有效检索改写并完成闭环购买。",
            )

    # 6. C-Control (14 = 9 alpha + 5 delta):
    # §4.5 soft sub-quotas: 5 anti-redundant-reclick/oscillation, 4 anti-abandon, 3 option_omission, 2 price_jump_budget_check
    c_reclick_pool = [c for c in clean_c if can_take(c) and c["reclick_branch_turn"] is not None]
    c_abandon_pool = [c for c in clean_c if can_take(c) and c["fail_mechanism"] == "reached_target_then_abandoned"]
    c_omission_pool = [c for c in clean_c if can_take(c) and c["c_subproblem"] == "option_omission_or_wrong_opt"]
    c_price_pool = [c for c in clean_c if can_take(c) and c["c_subproblem"] == "option_price_jump_budget_check"]

    # 5 anti-redundant-reclick/oscillation -> 3 alpha + 2 delta
    rc_picks = pick_diverse(c_reclick_pool, 5, lambda x: (x["steps"] <= 15, x["clarity_score"], x["task_id"]))
    for idx, c in enumerate(rc_picks):
        is_d = idx < 2
        bt = int(c["reclick_branch_turn"])
        take(
            c,
            sub_config="C_Control_delta" if is_d else "C_Control_alpha",
            config_type="teacher_delta" if is_d else "teacher_alpha",
            decision_category="C_pre_purchase_decision",
            branch_type="Control",
            branch_turn_1based=bt,
            sub_bucket="C_anti_redundant_option_reclick",
            rationale=f"学生已到达目标页并陷入已选规格重复点击/震荡(T{bt})，示范识别已选规格状态并直接推进收束。",
        )

    # 4 anti-abandon -> 2 alpha + 2 delta
    ab_picks = pick_diverse(c_abandon_pool, 4, lambda x: (x["steps"] <= 12, x["clarity_score"], x["task_id"]))
    for idx, c in enumerate(ab_picks):
        is_d = idx < 2
        bt = [o["branch_turn_1based"] for o in c["opportunities"] if o["bucket"] == "C_Control"][0]
        take(
            c,
            sub_config="C_Control_delta" if is_d else "C_Control_alpha",
            config_type="teacher_delta" if is_d else "teacher_alpha",
            decision_category="C_pre_purchase_decision",
            branch_type="Control",
            branch_turn_1based=bt,
            sub_bucket="C_anti_abandon_matching_item",
            rationale=f"学生已到达匹配商品页但在T{bt}误放弃商品，Control对照示范在证据充分时留页选规格/收束。",
        )

    # 3 option_omission -> 2 alpha + 1 delta
    om_picks = pick_diverse(c_omission_pool, 3, lambda x: (x["is_multi_opt"], x["steps"] <= 8, x["task_id"]))
    for idx, c in enumerate(om_picks):
        is_d = idx == 0
        bt = [o["branch_turn_1based"] for o in c["opportunities"] if o["bucket"] == "C_Control"][0]
        take(
            c,
            sub_config="C_Control_delta" if is_d else "C_Control_alpha",
            config_type="teacher_delta" if is_d else "teacher_alpha",
            decision_category="C_pre_purchase_decision",
            branch_type="Recovery",
            branch_turn_1based=bt,
            sub_bucket="C_option_omission_or_wrong_opt",
            rationale=f"目标页漏选单值/多规格或错选规格(T{bt})，示范补选/纠正关键规格。",
        )

    # 2 price_jump_budget_check -> 2 alpha (so total C = 9 alpha + 5 delta!)
    pj_picks = pick_diverse(c_price_pool, 2, lambda x: (x["steps"] <= 8, x["task_id"]))
    for c in pj_picks:
        bt = [o["branch_turn_1based"] for o in c["opportunities"] if o["bucket"] == "C_Control"][0]
        take(
            c,
            sub_config="C_Control_alpha",
            config_type="teacher_alpha",
            decision_category="C_pre_purchase_decision",
            branch_type="Recovery",
            branch_turn_1based=bt,
            sub_bucket="C_option_price_jump_budget_check",
            rationale=f"目标页存在规格跳价与预算核验(T{bt})，单步示范准确规格与价格核验决策。",
        )

    # Verify exact 130 quota!
    assert len(selected) == 130, f"Expected 130 selected, got {len(selected)}: {Counter(x['sub_config'] for x in selected)}"
    sub_counts = Counter(x["sub_config"] for x in selected)
    expected_sub = {
        "B1_delta": 38,
        "B2_delta": 14,
        "B_Exit_alpha": 8,
        "A_Prevention_alpha": 24,
        "A_Prevention_delta": 10,
        "G_gamma": 22,
        "C_Control_alpha": 9,
        "C_Control_delta": 5,
    }
    assert dict(sub_counts) == expected_sub, f"Sub-config mismatch: {dict(sub_counts)} vs {expected_sub}"

    # Fail-closed governance check
    gov_report = assert_sft_v2_task_ids_allowed([x["task_id"] for x in selected], registry_path=GOV_CSV)
    assert gov_report["violation_count"] == 0

    # Assign Batch-0 (20), Batch-1 (55), Batch-2 (55) with exact approved sub-config quotas
    batch_quotas = {
        0: {"B1_delta": 6, "B2_delta": 2, "B_Exit_alpha": 2, "A_Prevention_alpha": 4, "A_Prevention_delta": 1, "G_gamma": 3, "C_Control_alpha": 1, "C_Control_delta": 1},
        1: {"B1_delta": 16, "B2_delta": 6, "B_Exit_alpha": 3, "A_Prevention_alpha": 10, "A_Prevention_delta": 5, "G_gamma": 9, "C_Control_alpha": 4, "C_Control_delta": 2},
        2: {"B1_delta": 16, "B2_delta": 6, "B_Exit_alpha": 3, "A_Prevention_alpha": 10, "A_Prevention_delta": 4, "G_gamma": 10, "C_Control_alpha": 4, "C_Control_delta": 2},
    }
    rng = random.Random(20261220)
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in selected:
        by_sub[item["sub_config"]].append(item)
    for sc in by_sub:
        by_sub[sc].sort(key=lambda x: (-x["clarity_score"], x["task_id"]))
        # Put highest-clarity diverse items in Batch-0, shuffle Batch-1/2 deterministically
        b0_n = batch_quotas[0][sc]
        rest = by_sub[sc][b0_n:]
        rng.shuffle(rest)
        by_sub[sc] = by_sub[sc][:b0_n] + rest

    ordered_130: list[dict[str, Any]] = []
    for bno in (0, 1, 2):
        for sc in ("B1_delta", "B2_delta", "B_Exit_alpha", "A_Prevention_alpha", "A_Prevention_delta", "G_gamma", "C_Control_alpha", "C_Control_delta"):
            q = batch_quotas[bno][sc]
            for _ in range(q):
                it = by_sub[sc].pop(0)
                it["batch_no"] = bno
                ordered_130.append(it)

    # Run 130/130 LIVE V2.2 CPU `raw_responses` Exact Prefix Replay!
    client = TeacherEnvClient(ENDPOINT, expected_protocol_version="v2", timeout=60.0)
    internal_cases: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []
    replay_records: list[dict[str, Any]] = []

    for idx, item in enumerate(ordered_130, 1):
        anon_id = f"case_a32_{idx:03d}"
        tid = item["task_id"]
        src_label, ep = eps_by_tid[tid]
        trs = turns_by_tid[tid]
        bturn = int(item["branch_turn_1based"])
        prefix_trs = [t for t in trs if int(t["turn"]) < bturn]
        branch_tr = [t for t in trs if int(t["turn"]) == bturn][0]
        prefix_raws = [str(t["raw_model_response"]) for t in prefix_trs]

        exp_native = [
            {
                "turn_1based": int(t["turn"]),
                "policy_observation_sent": t["policy_observation_sent"],
                "available_actions": t["available_actions"],
                "raw_model_response": t["raw_model_response"],
                "executed_action": t["executed_action"],
                "sent_to_env": bool(t["sent_to_env"]),
                "action_valid": t.get("action_valid"),
                "harness_intervention": t.get("harness_intervention"),
            }
            for t in prefix_trs
        ]
        exp_branch = {
            "turn_1based": bturn,
            "policy_observation_sent": branch_tr["policy_observation_sent"],
            "available_actions": branch_tr["available_actions"],
            "env_seed": int(ep["env_seed"]),
        }

        t0 = time.monotonic()
        ver, _ = replay_to_branch(
            client=client,
            task_id=tid,
            scenario="single_persona",
            prefix_raw_responses=prefix_raws,
            expected_native_turns=exp_native,
            expected_branch_turn_record=exp_branch,
            expected_harness_config_sha256=EXPECTED_HARNESS_SHA,
            expected_env_seed=int(ep["env_seed"]),
            harness_preset="v2_default",
            env_seed=int(ep["env_seed"]),
            keep_session_open=False,
            replay_mode="raw_responses",
        )
        replay_s = round(time.monotonic() - t0, 3)
        replay_records.append({
            "anon_case_id": anon_id,
            "task_id": tid,
            "batch_no": item["batch_no"],
            "sub_config": item["sub_config"],
            "branch_turn_1based": bturn,
            "verified_exact": bool(ver.verified_exact),
            "verification_status": ver.verification_status,
            "diffs_count": len(ver.diffs),
            "error": ver.error,
            "replay_s": replay_s,
        })
        if not ver.verified_exact or ver.verification_status != "verified_exact":
            raise RuntimeError(f"FAIL-CLOSED: Replay mismatch on {anon_id} (tid={tid}, turn={bturn}): {ver.to_summary_dict()}")

        g = gov_by_tid[tid]
        prod = catalog.get(tid, {})
        sp = source_prov[src_label]
        cfg_type = item["config_type"]
        cat = item["decision_category"]
        btype = item["branch_type"]
        source_cand_id = f"a32_{tid}_t{bturn}_{item['sub_config']}"
        lineage_id = f"lin_a32_{anon_id}_{tid}_t{bturn}"

        icase = build_internal_case_record(
            anon_case_id=anon_id,
            source_candidate_id=source_cand_id,
            task_id=tid,
            scenario="single_persona",
            governance_role=g["governance_role"],
            governance_registry_sha256=gov_sha,
            prefix_model=str(ep.get("model_label", "E1")),
            sample_k=int(ep.get("sample_k", 1)),
            env_seed=int(ep["env_seed"]),
            sampling_seed=int(ep["sampling_seed"]),
            harness_version=ver.harness_version,
            harness_config_sha256=ver.harness_config_sha256,
            branch_turn_1based=bturn,
            decision_stage=cat,
            review_category=btype,
            review_rationale=item["review_rationale"],
            prefix_raw_responses=prefix_raws,
            prefix_messages_verified=ver.messages_at_branch,
            current_observation_sent=ver.branch_observation_sent,
            current_available_actions=ver.branch_available_actions,
            student_original_response_at_branch=str(branch_tr["raw_model_response"]),
            student_original_action_at_branch=branch_tr.get("executed_action") or branch_tr.get("raw_extracted_action"),
            student_original_terminal_status=ep.get("status"),
            student_original_terminal_purchase=ep.get("terminal_purchase"),
            student_original_reward_metrics=ep.get("reward_metrics"),
            target_catalog_info={
                "asin": tid,
                "title": prod.get("Title") or prod.get("name") or prod.get("title"),
                "pricing": prod.get("pricing") or prod.get("price"),
                "domain_zh": g["domain_zh"],
                "category": g["category"],
            },
            prefix_local_interventions=sum(1 for t in prefix_trs if not t.get("sent_to_env")),
            planned_configs=[cfg_type],
            prefix_turns_verified=[t.to_dict() for t in ver.replayed_turns],
            branch_tracker_snapshot=ver.branch_tracker_snapshot,
        )
        icase["source_tag"] = f"a32_{src_label}"
        icase["sub_config"] = item["sub_config"]
        icase["sub_bucket"] = item["sub_bucket"]
        icase["sft_pool"] = g["sft_pool"]
        icase["title_cluster_id"] = g["title_cluster_id"]
        icase["batch_no"] = item["batch_no"]
        icase["source_lineage_id"] = lineage_id
        internal_cases.append(icase)

        max_t_steps = 1 if cfg_type == "teacher_alpha" else 12
        dec_mode = "alpha_single_step" if cfg_type == "teacher_alpha" else "delta_multi_turn"
        dview = build_decision_view(
            icase,
            decision_mode=dec_mode,
            max_teacher_steps=max_t_steps,
            max_total_turns=30,
        )
        dview_path = OUT_ROOT / "decision_views" / f"{anon_id}.json"
        dview_path.write_text(json.dumps(dview, ensure_ascii=False, indent=2), encoding="utf-8")

        manifest_entries.append({
            "anon_case_id": anon_id,
            "batch_no": item["batch_no"],
            "sub_config": item["sub_config"],
            "sub_bucket": item["sub_bucket"],
            "config_type": cfg_type,
            "decision_category": cat,
            "branch_type": btype,
            "task_id": tid,
            "governance_role": g["governance_role"],
            "sft_pool": g["sft_pool"],
            "in_frozen_sft": g["in_frozen_sft"] == "True",
            "domain_zh": g["domain_zh"],
            "title_cluster_id": g["title_cluster_id"],
            "source_batch": src_label,
            "source_episodes_jsonl": sp["episodes_jsonl"],
            "source_episodes_sha256": sp["episodes_sha256"],
            "source_turns_jsonl": sp["turns_jsonl"],
            "source_turns_sha256": sp["turns_sha256"],
            "branch_turn_1based": bturn,
            "prefix_turns_count": len(prefix_raws),
            "student_original_action_at_branch": branch_tr.get("executed_action") or branch_tr.get("raw_extracted_action"),
            "review_rationale": item["review_rationale"],
            "source_lineage_id": lineage_id,
            "env_seed": int(ep["env_seed"]),
            "sampling_seed": int(ep["sampling_seed"]),
            "harness_version": ver.harness_version,
            "harness_config_sha256": ver.harness_config_sha256,
            "env_protocol_version": "v2",
            "max_teacher_steps": max_t_steps,
            "replay_verified_exact": True,
            "decision_view_path": str(dview_path.relative_to(REPO_ROOT)),
            "decision_view_sha256": sha256_file(dview_path),
        })

    # Write Internal Case Store (strictly off-limits to Teachers)
    store_path = OUT_ROOT / "internal_case_store/cases.json"
    store_path.write_text(
        json.dumps(
            {
                "schema_version": "stage-a3_2-internal-case-store-v1",
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
                "governance_registry_sha256": gov_sha,
                "total_cases": len(internal_cases),
                "cases": internal_cases,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Write Production Manifest 130
    manifest_obj = {
        "schema_version": "stage-a3_2-production-manifest-130-v1",
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "governance_registry_sha256": gov_sha,
        "governance_violation_count": gov_report["violation_count"],
        "total_cases": len(manifest_entries),
        "unique_tasks": len({e["task_id"] for e in manifest_entries}),
        "unique_title_clusters": len({e["title_cluster_id"] for e in manifest_entries}),
        "counts_by_sub_config": dict(Counter(e["sub_config"] for e in manifest_entries)),
        "counts_by_config_type": dict(Counter(e["config_type"] for e in manifest_entries)),
        "counts_by_decision_category": dict(Counter(e["decision_category"] for e in manifest_entries)),
        "counts_by_sub_bucket": dict(Counter(e["sub_bucket"] for e in manifest_entries)),
        "counts_by_batch": {
            f"batch_{b}": dict(Counter(e["sub_config"] for e in manifest_entries if e["batch_no"] == b))
            for b in (0, 1, 2)
        },
        "counts_by_source_batch": dict(Counter(e["source_batch"] for e in manifest_entries)),
        "all_130_replay_verified_exact": all(r["verified_exact"] for r in replay_records),
        "replay_total_elapsed_s": round(time.monotonic() - t_start, 2),
        "cases": manifest_entries,
    }
    (OUT_ROOT / "wp2_manifest/production_manifest_130.json").write_text(
        json.dumps(manifest_obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_ROOT / "wp2_manifest/exact_replay_verification_130.json").write_text(
        json.dumps(
            {
                "total": len(replay_records),
                "verified_exact": sum(1 for r in replay_records if r["verified_exact"]),
                "records": replay_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Write Candidate Exclusion & Unused Reserve Ledger (all 283 failed tasks)
    sel_by_tid = {e["task_id"]: e for e in manifest_entries}
    ledger_rows = []
    unused_clean_b_reserves = []
    for c in enriched:
        tid = c["task_id"]
        if tid in sel_by_tid:
            disp = "selected_primary_130"
            reason = f"Assigned to {sel_by_tid[tid]['anon_case_id']} ({sel_by_tid[tid]['sub_config']}, batch {sel_by_tid[tid]['batch_no']})"
        elif c["reasonable_alt_risk"]:
            disp = "excluded_reasonable_alternative_risk"
            reason = "Same leaf category, high title overlap, no budget conflict (reasonable alternative risk)."
        elif c["has_placeholder_opt"]:
            disp = "excluded_placeholder_option"
            reason = "Target catalog contains placeholder/contact-customer-service option."
        elif c["fail_mechanism"] == "context_limit_abort" and not c["reached_target"]:
            disp = "excluded_context_limit_unbranched"
            reason = "Context limit abort outside primary quotas."
        else:
            disp = "clean_unused_reserve"
            reason = f"Clean unused candidate ({c['fail_mechanism']}); retained for §8.2 conditional δ-B reserve if eligible."
            if any(o["bucket"] in ("B1_Recovery", "B2_Recovery") for o in c["opportunities"]) and c["first_wrong_click_turn"] is not None:
                unused_clean_b_reserves.append({
                    "task_id": tid,
                    "source_batch": c["source_batch"],
                    "fail_mechanism": c["fail_mechanism"],
                    "clarity_score": c["clarity_score"],
                    "opportunities": c["opportunities"],
                })
        ledger_rows.append({
            "task_id": tid,
            "source_batch": c["source_batch"],
            "fail_mechanism": c["fail_mechanism"],
            "disposition": disp,
            "reason": reason,
        })

    (OUT_ROOT / "wp2_manifest/candidate_exclusion_and_reserve_ledger.json").write_text(
        json.dumps(
            {
                "schema_version": "stage-a3_2-candidate-exclusion-ledger-v1",
                "total_failed_tasks_reviewed": len(ledger_rows),
                "disposition_counts": dict(Counter(r["disposition"] for r in ledger_rows)),
                "unused_clean_b_reserves_count": len(unused_clean_b_reserves),
                "unused_clean_b_reserves": unused_clean_b_reserves,
                "ledger": ledger_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "total_cases": manifest_obj["total_cases"],
                "unique_tasks": manifest_obj["unique_tasks"],
                "unique_title_clusters": manifest_obj["unique_title_clusters"],
                "all_130_replay_verified_exact": manifest_obj["all_130_replay_verified_exact"],
                "counts_by_sub_config": manifest_obj["counts_by_sub_config"],
                "counts_by_sub_bucket": manifest_obj["counts_by_sub_bucket"],
                "counts_by_batch": manifest_obj["counts_by_batch"],
                "counts_by_source_batch": manifest_obj["counts_by_source_batch"],
                "unused_clean_b_reserves_count": len(unused_clean_b_reserves),
                "replay_total_elapsed_s": manifest_obj["replay_total_elapsed_s"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
