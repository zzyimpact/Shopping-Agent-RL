#!/usr/bin/env python3
"""Stage A3.2 WP-A3.2.0: Statistical Forecast Revision, Cluster-Unique Pool Audit,
Pre-Frozen Primary-360 / Reserve-90 / Scarce-Historical-30 Manifests, and A4a Fine Action Baseline.

Hard invariants enforced BEFORE any GPU rollout or Teacher production:
  1. Zero overlap (task_id AND title_cluster_id) with:
       - Stage A1 48 probe tasks
       - Stage A3.1-Prep 150 probe tasks
       - Stage A2 / A3.0 / A3.1 / A4a master pools (incl. View3-A4a-rev1 119 tasks)
       - Stage A4a Heldout-19 legal diagnostic records
       - Stage A3.1 8 backup reserve tasks
  2. Strict pairwise title_cluster_id uniqueness across ALL 450 rollout tasks (Primary-360 + Reserve-90)
     AND across ALL 30 pre-frozen scarce historical Tier-1 candidates (22 multi-product + 8 rank>=2 straight).
  3. Zero governance violations via `assert_sft_v2_task_ids_allowed`.
  4. Re-verifies the 8 A3.1 backup reserve tasks for governance, lineage, cluster & Heldout-19 isolation.
  5. Runs environment-state-aware fine action taxonomy on View3-A4a-rev1 (484 supervised turns).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts/phase2"))

from analysis.sft_v2_action_taxonomy import summarize_records_action_taxonomy
from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH, assert_sft_v2_task_ids_allowed
from stage_a3_1_wp3_select_hist_70 import assign_mutually_exclusive_stratum, load_raw_records_by_accepted_id

GOV_CSV = REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH
DIAG_CSV = REPO_ROOT / "experiments/phase2/train_sp_profile/per_task_diag_official_train_sp_3323.csv.gz"
WP2_REPLAY = REPO_ROOT / "experiments/phase2/stage_a1/wp2_historical_migration/wp2_frozen_sp_2659_replay.json"

OUT_ROOT = REPO_ROOT / "experiments/phase2/stage_a3_2"
WP0_DIR = OUT_ROOT / "wp0_prep"
MAN_DIR = OUT_ROOT / "manifests"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _interleave_by_stratum(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_s: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for t in tasks:
        s = t["probe_stratum"]
        if s not in by_s:
            by_s[s] = []
            order.append(s)
        by_s[s].append(t)
    out: list[dict[str, Any]] = []
    while any(by_s.values()):
        for s in order:
            if by_s[s]:
                out.append(by_s[s].pop(0))
    return out


def _summarize_tasks(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "total_tasks": len(tasks),
        "unique_task_ids": len({t["task_id"] for t in tasks}),
        "unique_title_clusters": len({t["title_cluster_id"] for t in tasks}),
        "strata_counts": dict(Counter(t["probe_stratum"] for t in tasks)),
        "domain_counts": dict(Counter(t["domain_zh"] for t in tasks)),
        "sft_pool_counts": dict(Counter(t["sft_pool"] for t in tasks)),
        "feature_summary": {
            "in_frozen_sft": sum(1 for t in tasks if t["in_frozen_sft"]),
            "not_in_frozen_sft": sum(1 for t in tasks if not t["in_frozen_sft"]),
            "in_grpo_u50": sum(1 for t in tasks if t["in_grpo_u50"]),
            "is_multi_opt": sum(1 for t in tasks if t["is_multi_opt"]),
            "opt_exceeds_budget": sum(1 for t in tasks if t["opt_exceeds_budget"]),
            "has_single_val_group": sum(1 for t in tasks if t["has_single_val_group"]),
            "any_persona_only_opt": sum(1 for t in tasks if t["any_persona_only_opt"]),
            "blind_kw0_rank_1": sum(1 for t in tasks if t["blind_kw0_rank"] == 1),
            "blind_kw0_rank_2_to_5": sum(1 for t in tasks if t["blind_kw0_rank"] is not None and 2 <= t["blind_kw0_rank"] <= 5),
            "blind_kw0_rank_ge6_or_none": sum(1 for t in tasks if t["blind_kw0_rank"] is None or t["blind_kw0_rank"] >= 6),
        },
    }


def main() -> int:
    WP0_DIR.mkdir(parents=True, exist_ok=True)
    MAN_DIR.mkdir(parents=True, exist_ok=True)
    gov_sha = sha256_file(GOV_CSV)

    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        gov_rows = list(csv.DictReader(f))
    gov_by_tid = {str(r["task_id"]): r for r in gov_rows}
    with gzip.open(DIAG_CSV, "rt", encoding="utf-8") as f:
        diag_by_tid = {str(r["task_id"]): r for r in csv.DictReader(f)}

    # 1. Collect EVERY previously used / protected task_id and title_cluster_id
    a1_tids = {str(t["task_id"]) for t in json.loads((REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe/wp4_probe_manifest_48.json").read_text())["tasks"]}
    b120_tids = {str(t["task_id"]) for t in json.loads((REPO_ROOT / "experiments/phase2/stage_a3_1_prep/wp2_manifests/batch1_manifest_120.json").read_text())["tasks"]}
    r30_tids = {str(t["task_id"]) for t in json.loads((REPO_ROOT / "experiments/phase2/stage_a3_1_prep/wp2_manifests/reserve_manifest_30.json").read_text())["tasks"]}
    mp_plus_tids = {str(r["task_id"]) for r in read_jsonl(REPO_ROOT / "experiments/phase2/stage_a3_1/sft_v2_master_pool/master_pool_a3_1_plus_pilot_rev2_2.jsonl")}
    mp_a4a_tids = {str(r["task_id"]) for r in read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl")}
    heldout19_recs = read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4a/data/diagnostic_heldout_train_side_records.jsonl")
    heldout19_tids = {str(r["task_id"]) for r in heldout19_recs}
    heldout19_clusters = {str(gov_by_tid[t]["title_cluster_id"]) for t in heldout19_tids if t in gov_by_tid}

    # Verify A3.1 8 backup reserve tasks
    ledger85 = json.loads((REPO_ROOT / "experiments/phase2/stage_a3_1/wp1_manifest/branch_review_ledger_85.json").read_text())
    reserves8_rows = [r for r in ledger85["rows"] if "backup" in str(r.get("review_disposition") or "").lower()]
    reserves8_tids = {str(r["task_id"]) for r in reserves8_rows}
    reserves8_gov = assert_sft_v2_task_ids_allowed(sorted(reserves8_tids), registry_path=GOV_CSV, allow_converted_single=False)
    v3_a4a_sel = set(json.loads((REPO_ROOT / "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json").read_text())["selected_record_ids"])
    mp_a4a_map = {r["record_id"]: r for r in read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl")}
    v3_a4a_tids = {str(mp_a4a_map[rid]["task_id"]) for rid in v3_a4a_sel}
    v3_a4a_clusters = {str(gov_by_tid[t]["title_cluster_id"]) for t in v3_a4a_tids if t in gov_by_tid}

    reserves8_audit = []
    for r in reserves8_rows:
        tid = str(r["task_id"])
        g = gov_by_tid[tid]
        cid = str(g["title_cluster_id"])
        reserves8_audit.append({
            "task_id": tid,
            "source": r["source"],
            "fail_mechanism": r["fail_mechanism"],
            "review_disposition": r["review_disposition"],
            "reason": r.get("reason", ""),
            "sft_pool": g["sft_pool"],
            "title_cluster_id": cid,
            "overlap_with_view3_a4a_task": tid in v3_a4a_tids,
            "overlap_with_view3_a4a_cluster": cid in v3_a4a_clusters,
            "overlap_with_heldout19_task": tid in heldout19_tids,
            "overlap_with_heldout19_cluster": cid in heldout19_clusters,
        })

    # All historically touched tasks & clusters excluded from new rollout sampling
    hist_excluded_tids = a1_tids | b120_tids | r30_tids | mp_plus_tids | mp_a4a_tids | heldout19_tids | reserves8_tids
    hist_excluded_clusters = {str(gov_by_tid[t]["title_cluster_id"]) for t in hist_excluded_tids if t in gov_by_tid and gov_by_tid[t].get("title_cluster_id")}

    # 2. Build clean unprobed SP candidate pool AND audit cluster uniqueness per stratum
    raw_clean_candidates: list[dict[str, Any]] = []
    excl_counts = Counter()
    for r in gov_rows:
        if r["governance_role"] != "train_pool_v2_official_sp" or r["role_status"] != "available_train_pool":
            continue
        tid = str(r["task_id"])
        if tid in hist_excluded_tids:
            excl_counts["already_probed_or_in_pool_or_heldout19_or_reserve8"] += 1
            continue
        if r["v1_structurally_clean"] != "True":
            excl_counts["not_v1_structurally_clean"] += 1
            continue
        if (r.get("quality_flags") or "").strip():
            excl_counts[f"quality_flag:{r['quality_flags']}"] += 1
            continue
        cid = str(r["title_cluster_id"])
        if cid in hist_excluded_clusters:
            excl_counts["shares_excluded_title_cluster"] += 1
            continue
        d = diag_by_tid.get(tid, {})
        if d.get("any_underspecified") == "True":
            excl_counts["any_underspecified"] += 1
            continue
        rk_raw = d.get("rank_blind_kw0", "")
        rk = int(rk_raw) if rk_raw not in ("", "None", None) else None
        raw_clean_candidates.append({
            "task_id": tid,
            "domain_zh": r["domain_zh"],
            "category": r["category"],
            "sft_pool": r["sft_pool"],
            "in_frozen_sft": r["in_frozen_sft"] == "True",
            "in_grpo_u50": r["in_grpo_u50"] == "True",
            "in_teacher_sp_raw": r["in_teacher_sp_raw"] == "True",
            "n_teacher_sp_attempts": int(r["n_teacher_sp_attempts"] or 0),
            "is_multi_opt": r["is_multi_opt"] == "True",
            "has_single_val_group": r["has_single_val_group"] == "True",
            "opt_exceeds_budget": r["opt_exceeds_budget"] == "True",
            "any_persona_only_opt": d.get("any_persona_only_opt") == "True",
            "n_goal_opts": int(r["n_goal_opts"]),
            "n_opt_groups": int(r["n_opt_groups"]),
            "n_goal_attrs": int(r["n_goal_attrs"]),
            "blind_kw0_rank": rk,
            "title_cluster_id": cid,
        })

    # Audit per-stratum counts (raw tasks vs unique title clusters!)
    def stratum_pred_map() -> dict[str, Any]:
        return {
            "tf598_le5_single_opt": lambda c: c["sft_pool"] == "teacher_failed_598" and c["n_teacher_sp_attempts"] <= 5 and not c["is_multi_opt"],
            "tf598_le5_multi_opt": lambda c: c["sft_pool"] == "teacher_failed_598" and c["n_teacher_sp_attempts"] <= 5 and c["is_multi_opt"],
            "reserve52_and_gate14": lambda c: c["sft_pool"] in ("reserve_52", "gate_rejected_14"),
            "frozen_sft_single_opt": lambda c: c["sft_pool"] == "frozen_sft_2659" and not c["is_multi_opt"],
            "frozen_sft_multi_opt": lambda c: c["sft_pool"] == "frozen_sft_2659" and c["is_multi_opt"],
        }

    stratum_availability = {}
    for sname, pred in stratum_pred_map().items():
        sub = [c for c in raw_clean_candidates if pred(c)]
        stratum_availability[sname] = {
            "raw_clean_tasks": len(sub),
            "unique_title_clusters": len({c["title_cluster_id"] for c in sub}),
            "kw0_ge2_or_none_tasks": sum(1 for c in sub if c["blind_kw0_rank"] is None or c["blind_kw0_rank"] >= 2),
        }

    # 3. FIRST reserve 30 ordered scarce historical Tier-1 candidates (22 multi-product backtrack + 8 non-top-1 straight direct)
    #    so they are 100% cluster-disjoint from Primary-360 and Reserve-90!
    wp2_raw = json.loads(WP2_REPLAY.read_text(encoding="utf-8"))
    wp2_rows = wp2_raw["results"] if isinstance(wp2_raw, dict) else wp2_raw
    raw_by_acc = load_raw_records_by_accepted_id()
    hist_multi_strict: list[dict[str, Any]] = []
    hist_multi_zero_thought_contradiction: list[dict[str, Any]] = []
    hist_non_top1_straight_cands: list[dict[str, Any]] = []

    for w in wp2_rows:
        tid = str(w["task_id"])
        if tid in hist_excluded_tids:
            continue
        g = gov_by_tid.get(tid)
        if not g or g["governance_role"] != "train_pool_v2_official_sp" or g["role_status"] != "available_train_pool":
            continue
        if g["v1_structurally_clean"] != "True" or (g.get("quality_flags") or "").strip():
            continue
        cid = str(g["title_cluster_id"])
        if cid in hist_excluded_clusters:
            continue
        d = diag_by_tid.get(tid, {})
        if d.get("any_underspecified") == "True":
            continue
        acc_id = str(w["accepted_id"])
        if acc_id not in raw_by_acc:
            continue
        raw_rec, raw_rel = raw_by_acc[acc_id]
        if w.get("mechanical_tier") != "Tier1_direct_reproject_candidate":
            continue
        if w["layer2_state_outcome"].get("v22_r_succ", 0.0) < 1.0:
            continue
        l1 = w["layer1_execution"]
        l2 = w["layer2_state_outcome"]
        l3 = w["layer3_semantic_mechanical"]
        beh = w["behavior"]
        if l1["m1_count"] > 0 or l1["m4_count"] > 0:
            continue
        stratum, sub_stratum, tags = assign_mutually_exclusive_stratum(w, raw_rec)
        rk_raw = d.get("rank_blind_kw0", "")
        rk = int(rk_raw) if rk_raw not in ("", "None", None) else None
        pdrift = bool(l2.get("purch_price_drifted") or int(l2.get("price_drift_turns") or 0) > 0)
        cand_obj = {
            "task_id": tid,
            "accepted_id": acc_id,
            "raw_file_rel": raw_rel,
            "domain_zh": g["domain_zh"],
            "title_cluster_id": cid,
            "blind_kw0_rank": rk,
            "n_steps": int(beh["n_steps"]),
            "n_unique_products": int(beh["n_unique_products"]),
            "n_searches": int(beh["n_searches"]),
            "teacher_model": str(raw_rec.get("teacher_model") or raw_rec.get("model") or "unknown"),
            "stratum": stratum,
            "sub_stratum": sub_stratum,
            "price_drifted_in_v22_obs": pdrift,
            "thought_price_contradiction_turns": int(l3.get("thought_price_contradiction_turns", 0)),
            "tags": tags,
        }
        if sub_stratum == "complex_multi_product_backtrack":
            cand_obj["priority_tier"] = "tier_a_zero_price_drift"
            hist_multi_strict.append(cand_obj)
        elif (
            beh["n_unique_products"] >= 2
            and beh["n_steps"] <= 10
            and beh["n_searches"] == beh["n_unique_searches"]
            and int(l3.get("thought_price_contradiction_turns", 0)) == 0
            and int(l3.get("thought_unselected_tension_turns", 0)) == 0
        ):
            cand_obj["priority_tier"] = "tier_b_zero_thought_price_contradiction"
            hist_multi_zero_thought_contradiction.append(cand_obj)
        elif stratum == "straight_direct" and (rk is None or rk >= 2):
            cand_obj["priority_tier"] = "tier_a_zero_price_drift"
            hist_non_top1_straight_cands.append(cand_obj)

    rng_hist = random.Random(20261220)
    used_tids: set[str] = set()
    used_clusters: set[str] = set()

    def pick_unique_cluster(pool: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
        elig = [c for c in pool if c["task_id"] not in used_tids and c["title_cluster_id"] not in used_clusters]
        elig.sort(key=lambda x: x["task_id"])
        rng.shuffle(elig)
        chosen: list[dict[str, Any]] = []
        dom_counts: Counter[str] = Counter()
        while len(chosen) < k and elig:
            elig.sort(key=lambda x: (dom_counts[x["domain_zh"]], x["task_id"]))
            best_d = dom_counts[elig[0]["domain_zh"]]
            tier = [x for x in elig if dom_counts[x["domain_zh"]] == best_d]
            item = rng.choice(tier)
            elig.remove(item)
            if item["title_cluster_id"] in used_clusters:
                continue
            used_tids.add(item["task_id"])
            used_clusters.add(item["title_cluster_id"])
            dom_counts[item["domain_zh"]] += 1
            chosen.append(item)
        return chosen

    scarce_hist_mp_tier_a = pick_unique_cluster(hist_multi_strict, 22, rng_hist)
    rem_mp = max(0, 22 - len(scarce_hist_mp_tier_a))
    scarce_hist_mp_tier_b = pick_unique_cluster(hist_multi_zero_thought_contradiction, rem_mp, rng_hist)
    scarce_hist_22_multi = scarce_hist_mp_tier_a + scarce_hist_mp_tier_b
    scarce_hist_8_straight = pick_unique_cluster(hist_non_top1_straight_cands, 8, rng_hist)
    for idx, c in enumerate(scarce_hist_22_multi, 1):
        c["hist_candidate_id"] = f"hist_a32_mp_{idx:02d}"
        c["target_bucket"] = "multi_product_backtrack"
    for idx, c in enumerate(scarce_hist_8_straight, 1):
        c["hist_candidate_id"] = f"hist_a32_nt1_{idx:02d}"
        c["target_bucket"] = "non_top1_straight_direct"

    # 4. Now select Primary-360 and Reserve-90 strictly disjoint from scarce_hist_30 and pairwise cluster-unique!
    rng_roll = random.Random(20261220)

    def pick_rollout_stratum(
        pool: list[dict[str, Any]],
        n_primary: int,
        n_reserve: int,
        stratum_name: str,
        *,
        prioritize_hard_retrieval: bool = False,
        prefer_not_grpo: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        total = n_primary + n_reserve
        elig = [c for c in pool if c["task_id"] not in used_tids and c["title_cluster_id"] not in used_clusters]
        elig.sort(key=lambda x: x["task_id"])
        rng_roll.shuffle(elig)
        chosen: list[dict[str, Any]] = []
        dom_counts: Counter[str] = Counter()

        def rank_key(x: dict[str, Any]) -> tuple[int, int, int, str]:
            # Priority for frozen_sft_single_opt: kw0>=2 or None (0) before kw0==1 (1)
            ret_tier = 0 if (not prioritize_hard_retrieval or x["blind_kw0_rank"] is None or x["blind_kw0_rank"] >= 2) else 1
            grpo_tier = 1 if (prefer_not_grpo and x["in_grpo_u50"]) else 0
            return (ret_tier, dom_counts[x["domain_zh"]], grpo_tier, x["task_id"])

        while len(chosen) < total and elig:
            elig.sort(key=rank_key)
            best_prefix = rank_key(elig[0])[:3]
            tier = [x for x in elig if rank_key(x)[:3] == best_prefix]
            item = rng_roll.choice(tier)
            elig.remove(item)
            if item["title_cluster_id"] in used_clusters:
                continue
            used_tids.add(item["task_id"])
            used_clusters.add(item["title_cluster_id"])
            dom_counts[item["domain_zh"]] += 1
            rec = dict(item)
            rec["probe_stratum"] = stratum_name
            chosen.append(rec)

        shortfall = total - len(chosen)
        actual_p = min(n_primary, len(chosen))
        return chosen[:actual_p], chosen[actual_p:], shortfall

    preds = stratum_pred_map()
    plan_quotas = [
        ("tf598_le5_single_opt", 160, 25, False),
        ("tf598_le5_multi_opt", 50, 15, False),
        ("reserve52_and_gate14", 20, 0, False),
        ("frozen_sft_single_opt", 110, 40, True),
        ("frozen_sft_multi_opt", 20, 10, False),
    ]

    primary_list: list[dict[str, Any]] = []
    reserve_list: list[dict[str, Any]] = []
    backfill_notes: list[str] = []

    for sname, np_q, nr_q, hard_ret in plan_quotas:
        sub_pool = [c for c in raw_clean_candidates if preds[sname](c)]
        p_got, r_got, sf = pick_rollout_stratum(sub_pool, np_q, nr_q, sname, prioritize_hard_retrieval=hard_ret)
        primary_list.extend(p_got)
        reserve_list.extend(r_got)
        if sf > 0:
            # Backfill from same-class legal stratum per WP-A3.2.0 §1.2
            p_short = np_q - len(p_got)
            r_short = nr_q - len(r_got)
            backfill_pool = [
                c for c in raw_clean_candidates
                if c["sft_pool"] == "frozen_sft_2659" and not c["is_multi_opt"]
            ]
            bp, br, bsf = pick_rollout_stratum(
                backfill_pool, p_short, r_short, f"{sname}_backfill_frozen_sft_single_hard_ret", prioritize_hard_retrieval=True
            )
            assert bsf == 0
            primary_list.extend(bp)
            reserve_list.extend(br)
            backfill_notes.append(
                f"Stratum '{sname}' had {len(p_got)+len(r_got)} cluster-unique clean tasks (needed {np_q}+{nr_q}); "
                f"backfilled {p_short} primary + {r_short} reserve from legal frozen_sft_single_opt (kw0>=2 prioritized)."
            )

    assert len(primary_list) == 360, f"Expected 360 primary, got {len(primary_list)}"
    assert len(reserve_list) == 90, f"Expected 90 reserve, got {len(reserve_list)}"

    primary_ordered = _interleave_by_stratum(primary_list)
    reserve_ordered = _interleave_by_stratum(reserve_list)
    for idx, t in enumerate(primary_ordered):
        t["manifest_index"] = idx
        t["sampling_seed"] = 3001 + idx
    for idx, t in enumerate(reserve_ordered):
        t["manifest_index"] = idx
        t["sampling_seed"] = 3501 + idx

    # Verify strict governance & disjointness across all 450 rollout + 30 scarce hist + 8 reserves + View3 + Heldout19
    all_450_tids = [t["task_id"] for t in primary_ordered + reserve_ordered]
    all_450_clusters = [t["title_cluster_id"] for t in primary_ordered + reserve_ordered]
    all_30_hist_tids = [c["task_id"] for c in scarce_hist_22_multi + scarce_hist_8_straight]
    all_30_hist_clusters = [c["title_cluster_id"] for c in scarce_hist_22_multi + scarce_hist_8_straight]

    assert len(set(all_450_tids)) == 450
    assert len(set(all_450_clusters)) == 450
    assert len(set(all_30_hist_tids)) == len(all_30_hist_tids)
    assert len(set(all_30_hist_clusters)) == len(all_30_hist_clusters)
    assert not (set(all_450_tids) & set(all_30_hist_tids))
    assert not (set(all_450_clusters) & set(all_30_hist_clusters))
    assert not (set(all_450_tids) & hist_excluded_tids)
    assert not (set(all_450_clusters) & hist_excluded_clusters)
    assert not (set(all_30_hist_tids) & hist_excluded_tids)
    assert not (set(all_30_hist_clusters) & hist_excluded_clusters)

    gov_450 = assert_sft_v2_task_ids_allowed(all_450_tids, registry_path=GOV_CSV, allow_converted_single=False)
    gov_30_hist = assert_sft_v2_task_ids_allowed(all_30_hist_tids, registry_path=GOV_CSV, allow_converted_single=False)
    assert gov_450["violation_count"] == 0
    assert gov_30_hist["violation_count"] == 0

    # Write pre-frozen manifests
    p360_path = MAN_DIR / "a32_primary_360_manifest.json"
    r90_path = MAN_DIR / "a32_reserve_90_manifest.json"
    h30_path = MAN_DIR / "a32_scarce_hist_30_candidates.json"

    p360_payload = {
        "schema_version": "stage-a3_2-rollout-manifest-v1",
        "manifest_name": "stage_a3_2_primary_360",
        "selection_seed": 20261220,
        "base_sampling_seed": 3001,
        "env_seed": 1,
        "governance_registry_sha256": gov_sha,
        "governance_violation_count": gov_450["violation_count"],
        "backfill_notes": backfill_notes,
        "summary": _summarize_tasks(primary_ordered),
        "tasks": primary_ordered,
    }
    r90_payload = {
        "schema_version": "stage-a3_2-rollout-manifest-v1",
        "manifest_name": "stage_a3_2_reserve_90",
        "selection_seed": 20261220,
        "base_sampling_seed": 3501,
        "env_seed": 1,
        "governance_registry_sha256": gov_sha,
        "governance_violation_count": gov_450["violation_count"],
        "backfill_notes": backfill_notes,
        "summary": _summarize_tasks(reserve_ordered),
        "tasks": reserve_ordered,
    }
    h30_payload = {
        "schema_version": "stage-a3_2-scarce-hist-30-manifest-v1",
        "selection_seed": 20261220,
        "governance_registry_sha256": gov_sha,
        "governance_violation_count": gov_30_hist["violation_count"],
        "target_select_caps": {"multi_product_backtrack": 15, "non_top1_straight_direct": 5, "total_max": 20},
        "available_clean_cluster_disjoint_pool": {
            "multi_product_backtrack_strict_zero_drift_total": len(hist_multi_strict),
        "multi_product_backtrack_zero_thought_contradiction_total": len(hist_multi_zero_thought_contradiction),
        "multi_product_backtrack_candidates_total": len(hist_multi_strict) + len(hist_multi_zero_thought_contradiction),
        "multi_product_selected_tier_a": len(scarce_hist_mp_tier_a),
        "multi_product_selected_tier_b": len(scarce_hist_mp_tier_b),
            "non_top1_straight_direct_candidates_total": len(hist_non_top1_straight_cands),
        },
        "ordered_candidates_multi_product_22": scarce_hist_22_multi,
        "ordered_candidates_non_top1_straight_8": scarce_hist_8_straight,
    }
    p360_path.write_text(json.dumps(p360_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    r90_path.write_text(json.dumps(r90_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    h30_path.write_text(json.dumps(h30_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 5. Run WP-A3.2.0 §1.3 fine-grained environment-state-aware action taxonomy on View3-A4a-rev1
    v3_records = [mp_a4a_map[rid] for rid in json.loads((REPO_ROOT / "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json").read_text())["selected_record_ids"]]
    a4a_fine_taxonomy = summarize_records_action_taxonomy(v3_records)

    # 6. Recompute exact §1.1 revised supply forecast (historical observed rates vs hard-retrieval stratified rates)
    p_counts = Counter(t["probe_stratum"] for t in primary_ordered)
    r_counts = Counter(t["probe_stratum"] for t in reserve_ordered)

    def forecast_table(rate_map: dict[str, tuple[float, float]]) -> dict[str, Any]:
        p_abg = p_c = r_abg = r_c = 0.0
        rows = []
        for s in sorted(set(p_counts) | set(r_counts)):
            np_n, nr_n = p_counts[s], r_counts[s]
            base_s = s.split("_backfill_")[0] if "_backfill_" in s else s
            r_abg_rate, r_c_rate = rate_map.get(s, rate_map.get(base_s, (0.225, 0.025)))
            p_abg += np_n * r_abg_rate
            p_c += np_n * r_c_rate
            r_abg += nr_n * r_abg_rate
            r_c += nr_n * r_c_rate
            rows.append({
                "stratum": s,
                "primary_n": np_n,
                "reserve_n": nr_n,
                "abg_rate": r_abg_rate,
                "c_rate": r_c_rate,
                "primary_exp_abg": round(np_n * r_abg_rate, 2),
                "reserve_exp_abg": round(nr_n * r_abg_rate, 2),
            })
        return {
            "by_stratum": rows,
            "primary_360_raw_abg": round(p_abg, 2),
            "primary_360_raw_c": round(p_c, 2),
            "primary_360_clean_abg_plus_4_reserves_at_78pct": round(p_abg * 0.78 + 4.0, 2),
            "reserve_90_raw_abg": round(r_abg, 2),
            "reserve_90_raw_c": round(r_c, 2),
            "full_450_raw_abg": round(p_abg + r_abg, 2),
            "full_450_clean_abg_plus_4_reserves_at_77_6pct": round((p_abg + r_abg) * 0.776 + 4.0, 2),
            "full_450_clean_abg_plus_4_reserves_at_78pct": round((p_abg + r_abg) * 0.78 + 4.0, 2),
            "full_450_clean_c_plus_4_reserves_at_78pct": round((p_c + r_c) * 0.78 + 4.0, 2),
        }

    # Historical observed rates (strictly from A3.1-Prep 150)
    hist_obs_rates = {
        "tf598_le5_single_opt": (0.444, 0.167),
        "tf598_le5_multi_opt": (0.318, 0.455),
        "reserve52_and_gate14": (0.250, 0.083),
        "frozen_sft_single_opt": (0.225, 0.025),
        "frozen_sft_multi_opt": (0.150, 0.300),
    }
    # Stratified hard-retrieval assumption (frozen_sft_single_opt prioritized toward blind_kw0_rank>=2)
    strat_hard_ret_rates = {
        **hist_obs_rates,
        "frozen_sft_single_opt": (0.280, 0.030),
        "tf598_le5_single_opt_backfill_frozen_sft_single_hard_ret": (0.280, 0.030),
    }

    wp0_report = {
        "schema_version": "stage-a3_2-wp0-audit-and-revised-forecast-v1",
        "governance_registry_sha256": gov_sha,
        "excluded_history_summary": {
            "total_excluded_task_ids": len(hist_excluded_tids),
            "total_excluded_title_clusters": len(hist_excluded_clusters),
            "heldout19_task_count": len(heldout19_tids),
            "heldout19_cluster_count": len(heldout19_clusters),
            "exclusion_filter_counts": dict(excl_counts),
        },
        "a31_8_backup_reserves_reverification": {
            "governance_violation_count": reserves8_gov["violation_count"],
            "any_overlap_with_view3_a4a": any(x["overlap_with_view3_a4a_task"] or x["overlap_with_view3_a4a_cluster"] for x in reserves8_audit),
            "any_overlap_with_heldout19": any(x["overlap_with_heldout19_task"] or x["overlap_with_heldout19_cluster"] for x in reserves8_audit),
            "entries": reserves8_audit,
        },
        "clean_unprobed_pool_before_selection": {
            "total_raw_clean_tasks": len(raw_clean_candidates),
            "total_unique_title_clusters": len({c["title_cluster_id"] for c in raw_clean_candidates}),
            "by_stratum": stratum_availability,
        },
        "backfill_notes": backfill_notes,
        "frozen_manifests": {
            "primary_360": {"path": str(p360_path.relative_to(REPO_ROOT)), "sha256": sha256_file(p360_path), "summary": p360_payload["summary"]},
            "reserve_90": {"path": str(r90_path.relative_to(REPO_ROOT)), "sha256": sha256_file(r90_path), "summary": r90_payload["summary"]},
            "scarce_hist_30": {
                "path": str(h30_path.relative_to(REPO_ROOT)),
                "sha256": sha256_file(h30_path),
                "multi_product_22_count": len(scarce_hist_22_multi),
                "non_top1_straight_8_count": len(scarce_hist_8_straight),
            },
        },
        "revised_supply_forecasts_wp0_sec1_1": {
            "note": "Forecasts ONLY — NOT obtained candidate counts. Explicitly separates pure historical observed A3.1-Prep rates vs hard-retrieval stratified assumptions.",
            "forecast_A_pure_historical_observed_rates": forecast_table(hist_obs_rates),
            "forecast_B_hard_retrieval_stratified_assumption": forecast_table(strat_hard_ret_rates),
        },
        "view3_a4a_rev1_fine_action_taxonomy_wp0_sec1_3": a4a_fine_taxonomy,
    }
    (WP0_DIR / "wp0_audit_and_revised_forecast.json").write_text(
        json.dumps(wp0_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("=== WP-A3.2.0 SUMMARY ===")
    print("Clean unprobed pool:", len(raw_clean_candidates), "unique clusters:", len({c["title_cluster_id"] for c in raw_clean_candidates}))
    print("Stratum availability:", json.dumps(stratum_availability, indent=2))
    print("Backfill notes:", backfill_notes)
    print("Scarce hist 30:", len(scarce_hist_22_multi), "multi-product +", len(scarce_hist_8_straight), "non-top1-straight")
    print("A3.1 8 reserves overlaps:", wp0_report["a31_8_backup_reserves_reverification"]["any_overlap_with_view3_a4a"], wp0_report["a31_8_backup_reserves_reverification"]["any_overlap_with_heldout19"])
    print("Forecast A (pure historical):", wp0_report["revised_supply_forecasts_wp0_sec1_1"]["forecast_A_pure_historical_observed_rates"]["primary_360_clean_abg_plus_4_reserves_at_78pct"], "-> 450:", wp0_report["revised_supply_forecasts_wp0_sec1_1"]["forecast_A_pure_historical_observed_rates"]["full_450_clean_abg_plus_4_reserves_at_78pct"])
    print("Forecast B (hard-ret strat):", wp0_report["revised_supply_forecasts_wp0_sec1_1"]["forecast_B_hard_retrieval_stratified_assumption"]["primary_360_clean_abg_plus_4_reserves_at_78pct"], "-> 450:", wp0_report["revised_supply_forecasts_wp0_sec1_1"]["forecast_B_hard_retrieval_stratified_assumption"]["full_450_clean_abg_plus_4_reserves_at_78pct"])
    print("\n=== View3-A4a-rev1 Fine-Grained Supervised Action Taxonomy (484 turns) ===")
    for k, v in a4a_fine_taxonomy["supervised_by_action_class"].items():
        print(f"  {k:34s}: {v['count']:4d} ({v['pct']:5.2f}%)")
    print("\n=== Supervised Item-Exit Turn Details in View3-A4a-rev1 ===")
    for d in a4a_fine_taxonomy["supervised_item_exit_turn_details"]:
        print(" ", d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
