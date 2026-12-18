#!/usr/bin/env python3
"""Stage A3.1 WP-A3.1-3: Stratified selection & V2.2 CPU replay of 70 historical mechanical Tier 1 candidates.

Strictly enforces:
- Mechanical Tier 1 from Stage A1 WP2 (v2.2 r_succ=1.0, 0 M1/M4 interventions, 0 price drift)
- Phase II task governance (`assert_sft_v2_task_ids_allowed`, `governance_role == train_pool_v2_official_sp`)
- Zero overlap with Stage A3.1 60-case Teacher manifest (58 tasks), Stage A2 20 tasks, and Stage A3.0/rev2.1 pilot pool
- Zero title_cluster_id overlap with excluded tasks (prevents near-duplicate task leakage)
- Excludes severe loops / duplicate searches / extreme pagination (>3 next>) / extreme option trial (>5 opt clicks)
- Exact target strata (total=70):
    1. straight_direct (顺风直达): 25
    2. multi_opt (多规格): 20
    3. single_opt (单规格): 10
    4. bounded_subpage (有界子页核验): 5
    5. complex_multi_product_rewrite_pagination (多商品/检索改写/翻页): 10
       (4 multi_product_backtrack + 4 multi_search_rewrite + 2 bounded_pagination)
- Replays all 70 through live V2.2 CPU ShopSimulator (protocol v2, train_seed=1, v2.2-v2_default) to obtain exact
  V2.2-adapted policy observations while keeping native historical raw files 100% read-only.
- Exports 7 strictly sanitized blind semantic audit batches (10 trajectories each, NO target_asin/reward/goal).
"""
from __future__ import annotations

import argparse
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

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts/phase2"))

from env.teacher_env_client import TeacherEnvClient
from harness import HarnessV2Config, make_harness_factory
from data.task_governance import assert_sft_v2_task_ids_allowed
from stage_a1_wp2_historical_v22_replay import (
    FROZEN_SEL,
    GOV_CSV,
    SP_RAW_ROOT,
    replay_record_v22,
)

WP2_REPLAY = REPO_ROOT / "experiments/phase2/stage_a1/wp2_historical_migration/wp2_frozen_sp_2659_replay.json"
A31_MANIFEST = REPO_ROOT / "experiments/phase2/stage_a3_1/wp1_manifest/production_manifest_60.json"
A2_STORE = REPO_ROOT / "experiments/phase2/stage_a2/internal_case_store/cases.json"
REV21_POOL = REPO_ROOT / "experiments/phase2/stage_a3_1_prep/wp1_quality_fixes/master_pool_rev2_1.jsonl"
OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a3_1/wp3_historical_70"


def load_governance() -> dict[str, dict[str, str]]:
    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        return {r["task_id"]: r for r in csv.DictReader(f)}


def load_excluded_task_ids() -> tuple[set[str], dict[str, int]]:
    excluded: set[str] = set()
    counts: dict[str, int] = {}

    a31 = json.loads(A31_MANIFEST.read_text(encoding="utf-8"))
    a31_tids = {str(c["task_id"]) for c in a31["cases"]}
    excluded |= a31_tids
    counts["stage_a3_1_manifest_tasks"] = len(a31_tids)

    if A2_STORE.exists():
        a2 = json.loads(A2_STORE.read_text(encoding="utf-8"))
        a2_list = a2 if isinstance(a2, list) else (a2.get("cases") or list(a2.values()))
        a2_tids = {str(c["task_id"]) for c in a2_list if isinstance(c, dict) and c.get("task_id")}
        excluded |= a2_tids
        counts["stage_a2_tasks"] = len(a2_tids)

    if REV21_POOL.exists():
        rev21_tids = set()
        for line in REV21_POOL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("task_id"):
                rev21_tids.add(str(obj["task_id"]))
        excluded |= rev21_tids
        counts["rev2_1_pilot_tasks"] = len(rev21_tids)

    counts["total_unique_excluded"] = len(excluded)
    return excluded, counts


def load_raw_records_by_accepted_id() -> dict[str, tuple[dict[str, Any], str]]:
    sel = json.loads(FROZEN_SEL.read_text(encoding="utf-8"))
    acc_dir = SP_RAW_ROOT / "accepted"
    out: dict[str, tuple[dict[str, Any], str]] = {}
    for e in sel.get("artifacts") or []:
        p = acc_dir / e["path"]
        rec = json.loads(p.read_text(encoding="utf-8"))
        out[str(rec["accepted_id"])] = (rec, str(p.relative_to(REPO_ROOT)))
    return out


def assign_mutually_exclusive_stratum(wp2_row: dict[str, Any], raw_rec: dict[str, Any]) -> tuple[str | None, str | None, list[str]]:
    """Assign mutually exclusive WP-A3.1-3 stratum, sub-stratum, and non-exclusive behavior tags."""
    beh = wp2_row["behavior"]
    l1 = wp2_row["layer1_execution"]
    l2 = wp2_row["layer2_state_outcome"]
    actions = [str(a).strip() for a in (raw_rec.get("actions") or [])]

    next_clicks = sum(1 for a in actions if a == "click[next >]")
    back_clicks = sum(1 for a in actions if a == "click[back to search]")
    prev_clicks = sum(1 for a in actions if a == "click[< prev]")
    n_steps = int(beh["n_steps"])
    n_searches = int(beh["n_searches"])
    n_unique_searches = int(beh["n_unique_searches"])
    n_unique_products = int(beh["n_unique_products"])
    n_subpage = int(beh["n_subpage_clicks"])
    n_opt = int(beh["n_opt_clicks"])
    m3_single_val = int(l2.get("m3_single_val_note_turns") or 0)
    m3_price_ref = int(l2.get("m3_price_ref_turns") or 0)

    tags: list[str] = []
    if beh["is_4step_straight"]:
        tags.append("4step_straight")
    if n_opt >= 2:
        tags.append("multi_opt_clicks")
    if m3_single_val >= 1:
        tags.append("single_val_option_group")
    if m3_price_ref >= 1:
        tags.append("price_ref_echo_present")
    if n_subpage >= 1:
        tags.append("subpage_inspection")
    if n_unique_products >= 2:
        tags.append("multi_product_backtrack")
    if n_unique_searches >= 2:
        tags.append("query_rewrite")
    if next_clicks >= 1:
        tags.append("pagination_next")
    if back_clicks >= 1 or prev_clicks >= 1:
        tags.append("navigation_backtrack")

    # Hard quality pre-filters (mechanical anti-loop / anti-drift)
    if l1["m1_count"] > 0 or l1["m4_count"] > 0:
        return None, "filtered_m1_m4", tags
    if l2.get("purch_price_drifted") or int(l2.get("price_drift_turns") or 0) > 0:
        return None, "filtered_price_drift", tags
    if n_searches > n_unique_searches:
        return None, "filtered_duplicate_search", tags
    if n_steps > 10:
        return None, "filtered_long_steps_gt10", tags
    if next_clicks > 3:
        return None, "filtered_excessive_pagination_gt3", tags
    if n_opt > 5:
        return None, "filtered_excessive_opt_clicks_gt5", tags
    if n_subpage > 2:
        return None, "filtered_excessive_subpage_gt2", tags

    # Strict mutually exclusive assignment matching WP-A3.1-3 table
    # Priority: complex (multi-product / multi-search / pagination) -> bounded_subpage -> multi_opt -> single_opt -> straight_direct
    if n_unique_products >= 2:
        return "complex_multi_product_rewrite_pagination", "complex_multi_product_backtrack", tags
    if n_unique_searches >= 2:
        return "complex_multi_product_rewrite_pagination", "complex_query_rewrite", tags
    if next_clicks >= 1:
        return "complex_multi_product_rewrite_pagination", "complex_pagination_next", tags
    if n_subpage >= 1:
        if n_steps <= 8:
            return "bounded_subpage", "bounded_subpage_1_2", tags
        return None, "filtered_subpage_steps_gt8", tags
    if n_opt >= 2:
        if n_steps <= 8:
            return "multi_opt", "multi_opt_2_5", tags
        return None, "filtered_multi_opt_steps_gt8", tags
    if m3_single_val >= 1:
        if n_steps <= 6:
            return "single_opt", "single_opt_explicit_click", tags
        return None, "filtered_single_opt_steps_gt6", tags
    if beh["is_4step_straight"] and n_steps == 4 and n_opt == 1:
        return "straight_direct", "straight_direct_4step", tags
    return None, "filtered_other_uncategorized", tags


def balanced_sample(
    candidates: list[dict[str, Any]],
    k: int,
    rng: random.Random,
    used_task_ids: set[str],
    used_clusters: set[str],
) -> list[dict[str, Any]]:
    """Domain- and teacher-model-balanced deterministic sampling without task or cluster duplication."""
    eligible = [
        c for c in candidates
        if c["task_id"] not in used_task_ids and c["title_cluster_id"] not in used_clusters
    ]
    if len(eligible) < k:
        raise RuntimeError(f"Insufficient eligible candidates: need {k}, have {len(eligible)}")

    # Group by domain_zh, shuffle inside each domain (sorted deterministically first)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in sorted(eligible, key=lambda x: (x["domain_zh"], x["teacher_model"], x["task_id"])):
        by_domain[c["domain_zh"]].append(c)

    domains = sorted(by_domain.keys())
    rng.shuffle(domains)
    for d in domains:
        rng.shuffle(by_domain[d])

    selected: list[dict[str, Any]] = []
    model_counts = Counter()

    # Round-robin across domains, preferring under-represented teacher_model when available
    while len(selected) < k:
        progressed = False
        for d in domains:
            if len(selected) >= k:
                break
            bucket = by_domain[d]
            # Drop any whose cluster got taken
            bucket[:] = [
                c for c in bucket
                if c["task_id"] not in used_task_ids and c["title_cluster_id"] not in used_clusters
            ]
            if not bucket:
                continue
            # Prefer candidate whose teacher_model currently has smallest count in selected
            bucket.sort(key=lambda c: model_counts[c["teacher_model"]])
            pick = bucket.pop(0)
            selected.append(pick)
            used_task_ids.add(pick["task_id"])
            used_clusters.add(pick["title_cluster_id"])
            model_counts[pick["teacher_model"]] += 1
            progressed = True
        if not progressed:
            break

    if len(selected) != k:
        raise RuntimeError(f"Could only select {len(selected)}/{k} unique-cluster candidates")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:56114")
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    batches_dir = OUT_DIR / "blind_audit_batches"
    batches_dir.mkdir(parents=True, exist_ok=True)

    gov = load_governance()
    excluded_tids, excl_counts = load_excluded_task_ids()
    excluded_clusters = {
        gov[tid]["title_cluster_id"]
        for tid in excluded_tids
        if tid in gov and gov[tid].get("title_cluster_id")
    }

    wp2 = json.loads(WP2_REPLAY.read_text(encoding="utf-8"))
    raw_by_acc = load_raw_records_by_accepted_id()

    filter_stats = Counter()
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in wp2:
        if row["mechanical_tier"] != "Tier1_direct_reproject_candidate":
            filter_stats["not_mech_tier1"] += 1
            continue
        tid = str(row["task_id"])
        acc_id = str(row["accepted_id"])
        g = gov.get(tid)
        if not g or g.get("governance_role") != "train_pool_v2_official_sp":
            filter_stats["governance_excluded"] += 1
            continue
        if tid in excluded_tids:
            filter_stats["overlap_with_a31_or_pilot_task"] += 1
            continue
        cluster_id = g.get("title_cluster_id") or f"singleton_{tid}"
        if cluster_id in excluded_clusters:
            filter_stats["overlap_with_a31_or_pilot_cluster"] += 1
            continue
        if g.get("v1_structurally_clean") != "True":
            filter_stats["not_v1_structurally_clean"] += 1
            continue
        if acc_id not in raw_by_acc:
            filter_stats["missing_raw_record"] += 1
            continue

        raw_rec, raw_rel_path = raw_by_acc[acc_id]
        stratum, sub_stratum, tags = assign_mutually_exclusive_stratum(row, raw_rec)
        if stratum is None:
            filter_stats[sub_stratum or "filtered_unknown"] += 1
            continue

        entry = {
            "task_id": tid,
            "accepted_id": acc_id,
            "attempt_id": row["attempt_id"],
            "teacher_model": row["teacher_model"],
            "raw_rel_path": raw_rel_path,
            "domain_zh": g.get("domain_zh") or "未知",
            "category": g.get("category") or "",
            "title_cluster_id": cluster_id,
            "stratum": stratum,
            "sub_stratum": sub_stratum,
            "behavior_tags": tags,
            "behavior": row["behavior"],
            "n_goal_opts": int(g.get("n_goal_opts") or 0),
            "n_opt_groups": int(g.get("n_opt_groups") or 0),
            "opt_exceeds_budget": g.get("opt_exceeds_budget") == "True",
        }
        buckets[sub_stratum].append(entry)
        filter_stats[f"eligible_{sub_stratum}"] += 1

    rng = random.Random(args.seed)
    used_tids = set(excluded_tids)
    used_clusters = set(excluded_clusters)

    plan = [
        ("straight_direct_4step", 25),
        ("multi_opt_2_5", 20),
        ("single_opt_explicit_click", 10),
        ("bounded_subpage_1_2", 5),
        ("complex_multi_product_backtrack", 4),
        ("complex_query_rewrite", 4),
        ("complex_pagination_next", 2),
    ]

    selected_entries: list[dict[str, Any]] = []
    for sub_stratum, quota in plan:
        picked = balanced_sample(buckets[sub_stratum], quota, rng, used_tids, used_clusters)
        selected_entries.extend(picked)

    assert len(selected_entries) == 70, f"Expected 70, got {len(selected_entries)}"

    # Governance fail-closed check on all 70
    assert_sft_v2_task_ids_allowed([e["task_id"] for e in selected_entries], registry_path=GOV_CSV)

    # Deterministic shuffle for blind audit ordering, assign hist_a31_001..070
    rng_order = random.Random(args.seed + 1)
    rng_order.shuffle(selected_entries)
    for idx, e in enumerate(selected_entries, start=1):
        e["hist_case_id"] = f"hist_a31_{idx:03d}"

    # Replay all 70 live against V2.2 CPU env to capture exact V2.2-adapted observations
    client = TeacherEnvClient(
        args.endpoint,
        expected_protocol_version="v2",
        timeout=60.0,
    )
    hfactory = make_harness_factory("v2_default")

    replayed_records: list[dict[str, Any]] = []
    manifest_items: list[dict[str, Any]] = []
    replay_t0 = time.monotonic()

    for e in selected_entries:
        raw_rec, raw_rel_path = raw_by_acc[e["accepted_id"]]
        raw_bytes = (REPO_ROOT / raw_rel_path).read_bytes()
        raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        rep = replay_record_v22(client, hfactory, raw_rec, "single_persona", capture_turns=True)
        assert rep["mechanical_tier"] == "Tier1_direct_reproject_candidate", (
            f"{e['hist_case_id']} ({e['task_id']}) failed Tier1 verification: {rep['mechanical_tier']}"
        )
        assert rep["layer1_execution"]["completed_done"] is True
        assert rep["layer1_execution"]["m1_count"] == 0 and rep["layer1_execution"]["m4_count"] == 0
        assert rep["layer2_state_outcome"]["v22_r_succ"] == 1.0

        # Extract read-only system prompt (with persona) from native messages
        sys_msg = ""
        for m in raw_rec.get("messages") or []:
            if m.get("role") == "system":
                sys_msg = m.get("content") or ""
                break
        assert sys_msg, f"Missing system prompt in {e['accepted_id']}"

        # Construct V2.2 reprojected messages list (system + alternating user/assistant)
        v22_messages: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
        turns_out = []
        for t in rep["captured_turns"]:
            v22_messages.append({"role": "user", "content": t["obs_sent"]})
            v22_messages.append({"role": "assistant", "content": t["raw_resp"]})
            turns_out.append({
                "turn_0based": t["turn"],
                "policy_observation_sent_v22": t["obs_sent"],
                "raw_model_response": t["raw_resp"],
                "executed_action": t["executed_action"],
                "action_valid": t["action_valid"],
                "v22_price": t["v22_price"],
                "hist_price": t["hist_price"],
            })

        rec_full = {
            "schema_version": "stage-a3-1-hist-v22-replayed-v1",
            "hist_case_id": e["hist_case_id"],
            "task_id": e["task_id"],
            "accepted_id": e["accepted_id"],
            "attempt_id": e["attempt_id"],
            "source_lineage_id": f"hist_sp_frozen_{e['accepted_id']}",
            "source_raw_path": raw_rel_path,
            "source_raw_sha256": raw_sha256,
            "teacher_model": e["teacher_model"],
            "domain_zh": e["domain_zh"],
            "category": e["category"],
            "title_cluster_id": e["title_cluster_id"],
            "mutually_exclusive_stratum": e["stratum"],
            "mutually_exclusive_sub_stratum": e["sub_stratum"],
            "behavior_tags": e["behavior_tags"],
            "n_steps": len(turns_out),
            "v22_replay_verified": True,
            "v22_r_succ": rep["layer2_state_outcome"]["v22_r_succ"],
            "v22_terminal_metrics": {
                "r_succ": rep["layer2_state_outcome"]["v22_r_succ"],
                "r_price": rep["layer2_state_outcome"]["v22_r_price"],
                "r_option": rep["layer2_state_outcome"]["v22_r_option"],
            },
            "v22_purchased_asin": rep["layer2_state_outcome"]["v22_purch_asin"],
            "v22_purchased_price": rep["layer2_state_outcome"]["v22_purch_price"],
            "m1_count": rep["layer1_execution"]["m1_count"],
            "m4_count": rep["layer1_execution"]["m4_count"],
            "messages_v22": v22_messages,
            "turns_v22": turns_out,
        }
        replayed_records.append(rec_full)

        manifest_items.append({
            "hist_case_id": e["hist_case_id"],
            "task_id": e["task_id"],
            "accepted_id": e["accepted_id"],
            "source_lineage_id": rec_full["source_lineage_id"],
            "source_raw_path": raw_rel_path,
            "source_raw_sha256": raw_sha256,
            "teacher_model": e["teacher_model"],
            "domain_zh": e["domain_zh"],
            "category": e["category"],
            "title_cluster_id": e["title_cluster_id"],
            "mutually_exclusive_stratum": e["stratum"],
            "mutually_exclusive_sub_stratum": e["sub_stratum"],
            "behavior_tags": e["behavior_tags"],
            "n_steps": len(turns_out),
            "v22_replay_verified": True,
            "v22_r_succ": 1.0,
        })

    replay_elapsed = time.monotonic() - replay_t0

    # Write JSONL of all 70 replayed native V2.2 records
    replayed_jsonl = OUT_DIR / "hist_70_v22_replayed_records.jsonl"
    with replayed_jsonl.open("w", encoding="utf-8") as f:
        for r in replayed_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Export 7 strictly sanitized blind audit batches (10 cases each, NO task_id/target/reward!)
    batch_paths: list[str] = []
    for b_idx in range(7):
        chunk = replayed_records[b_idx * 10 : (b_idx + 1) * 10]
        sanitized_cases = []
        for r in chunk:
            sys_content = r["messages_v22"][0]["content"]
            persona_marker = "用户的个人文档是："
            persona_str = sys_content.split(persona_marker, 1)[1].strip() if persona_marker in sys_content else sys_content
            sanitized_cases.append({
                "hist_case_id": r["hist_case_id"],
                "mutually_exclusive_stratum": r["mutually_exclusive_stratum"],
                "mutually_exclusive_sub_stratum": r["mutually_exclusive_sub_stratum"],
                "behavior_tags": r["behavior_tags"],
                "n_steps": r["n_steps"],
                "user_persona": persona_str,
                "turns": [
                    {
                        "assistant_turn_0based": t["turn_0based"],
                        "policy_observation_sent_v22": t["policy_observation_sent_v22"],
                        "raw_model_response": t["raw_model_response"],
                        "executed_action": t["executed_action"],
                    }
                    for t in r["turns_v22"]
                ],
            })
        bp = batches_dir / f"hist_batch_{b_idx + 1:02d}.json"
        bp.write_text(
            json.dumps(
                {
                    "schema_version": "stage-a3-1-hist-blind-audit-batch-v1",
                    "batch_id": f"hist_batch_{b_idx + 1:02d}",
                    "n_cases": len(sanitized_cases),
                    "isolation_note": "Strictly visible-evidence-only V2.2 reprojected observations and historical assistant responses. No task_id, no target_asin, no offline rewards.",
                    "cases": sanitized_cases,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        batch_paths.append(str(bp.relative_to(REPO_ROOT)))

    # Write selection manifest
    manifest = {
        "schema_version": "stage-a3-1-hist-70-selection-manifest-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "harness_version": "v2.2-v2_default",
        "env_protocol": "v2",
        "train_seed": 1,
        "source_pool": "wp2_frozen_sp_2659_replay.json (2,613 mechanical Tier 1)",
        "governance_violations": 0,
        "excluded_overlap_summary": excl_counts,
        "filter_stats": dict(filter_stats),
        "target_strata_counts": {
            "straight_direct": 25,
            "multi_opt": 20,
            "single_opt": 10,
            "bounded_subpage": 5,
            "complex_multi_product_rewrite_pagination": 10,
        },
        "actual_strata_counts": dict(Counter(m["mutually_exclusive_stratum"] for m in manifest_items)),
        "actual_sub_strata_counts": dict(Counter(m["mutually_exclusive_sub_stratum"] for m in manifest_items)),
        "actual_teacher_model_counts": dict(Counter(m["teacher_model"] for m in manifest_items)),
        "actual_domain_counts": dict(Counter(m["domain_zh"] for m in manifest_items)),
        "actual_behavior_tag_counts_non_exclusive": dict(
            Counter(tag for m in manifest_items for tag in m["behavior_tags"])
        ),
        "v22_replay_verified_count": len(replayed_records),
        "v22_replay_elapsed_s": round(replay_elapsed, 3),
        "total_elapsed_s": round(time.monotonic() - t0, 3),
        "blind_audit_batches": batch_paths,
        "candidates": manifest_items,
    }
    (OUT_DIR / "hist_70_selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "selected": len(manifest_items),
                "v22_replay_verified": len(replayed_records),
                "v22_replay_elapsed_s": round(replay_elapsed, 3),
                "strata": manifest["actual_strata_counts"],
                "sub_strata": manifest["actual_sub_strata_counts"],
                "teacher_models": manifest["actual_teacher_model_counts"],
                "unique_domains": len(manifest["actual_domain_counts"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
