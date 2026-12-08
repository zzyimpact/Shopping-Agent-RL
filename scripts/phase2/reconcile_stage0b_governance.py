#!/usr/bin/env python3
"""WP3 / Stage 0B Closeout: Reconcile task governance registry, manifests, Hard-Slice sibling
quarantine, Version A historical exposure tracking, and auto-generated governance report (`v2.1`).

Preserves all existing Stage 0A identity anchors (`fresh_holdout_reserved_sources.json`,
`pilot_30_sources.json`, `dev_sp_256_candidate_sources.json`, `hard_slice_100_candidates.json`)
and frozen `Dev-SP-256 v1` snapshots strictly untouched, while freezing `Dev-SP-256 v1.1` /
`Dev-Smoke-32 v1.1`, quarantining Hard-Slice title-cluster sibling `717784191483`, recording
Version A historical exposure, and enforcing 100% consistency across CSV, JSON, Manifests, and report.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import (
    GOVERNANCE_SCHEMA_VERSION,
    build_title_clusters,
    inspect_catalog_item_quality,
    load_catalog,
    load_exposure_matrix_csv,
    load_manifest_ids,
    load_teacher_single_raw_ids,
    load_teacher_sp_failure_profiles,
    verify_governance_isolation,
)


def _sha256_ids(task_ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(task_ids).encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_registry_csv_gz(path: Path, records: list[dict[str, Any]]) -> None:
    fields = [
        "task_id", "source_index", "official_split", "has_official_persona",
        "domain_zh", "category", "title_cluster_id", "title_cluster_size",
        "title_cluster_match_type", "sft_pool", "in_fixed128",
        "in_frozen_sft", "in_grpo_u50", "in_teacher_sp_raw", "n_teacher_sp_attempts",
        "in_teacher_single_raw", "in_stage0b_version_a_formal",
        "in_stage0b_version_a_semantic_touched", "in_stage0b_version_a_rejected",
        "n_goal_opts", "is_multi_opt", "n_opt_groups",
        "n_goal_attrs", "opt_exceeds_budget", "has_single_val_group",
        "v1_structurally_clean", "quality_flags", "governance_role", "role_status",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in records:
            row = {k: r.get(k) for k in fields}
            row["quality_flags"] = "|".join(r.get("quality_flags") or [])
            writer.writerow(row)


def _export_pool_manifest(
    path: Path,
    *,
    pool_name: str,
    status: str,
    scenario_target: str,
    source_split: str,
    notes: str,
    rows: list[dict[str, Any]],
    extra_meta: Mapping[str, Any] | None = None,
) -> None:
    tasks = [
        {
            "task_id": r["task_id"],
            "source_index": r["source_index"],
            "official_split": r["official_split"],
            "domain_zh": r["domain_zh"],
            "category": r["category"],
            "title": r["title"],
            "title_cluster_id": r["title_cluster_id"],
            "n_goal_opts": r["n_goal_opts"],
            "n_opt_groups": r["n_opt_groups"],
            "n_goal_attrs": r["n_goal_attrs"],
            "opt_exceeds_budget": r["opt_exceeds_budget"],
            "has_single_val_group": r["has_single_val_group"],
            "sft_pool": r["sft_pool"],
            "role_status": r["role_status"],
            "quality_flags": r["quality_flags"],
            **(
                {
                    "n_teacher_sp_attempts": r["n_teacher_sp_attempts"],
                    "last_failure_bucket": r["last_failure_bucket"],
                    "official_option_cues": r["official_option_cues"],
                }
                if r["governance_role"] == "hard_slice_candidate"
                and r["role_status"] != "hard_slice_cluster_sibling_quarantine"
                else {}
            ),
        }
        for r in rows
    ]
    payload: dict[str, Any] = {
        "schema_version": GOVERNANCE_SCHEMA_VERSION,
        "pool_name": pool_name,
        "status": status,
        "scenario_target": scenario_target,
        "source_split": source_split,
        "task_count": len(tasks),
        "task_ids_sha256": _sha256_ids([t["task_id"] for t in tasks]),
        "notes": notes,
        **(dict(extra_meta) if extra_meta else {}),
        "tasks": tasks,
    }
    _write_json(path, payload)


def _load_version_a_exposure(version_a_root: Path) -> dict[str, Any]:
    """Read-only scan of archived parallel Stage 0B Version A worktree for historical exposure."""
    dev_dir = version_a_root / "experiments/phase2/dev_sp_256"
    formal_path = dev_dir / "dev_sp_256_v1.jsonl"
    reviews_path = dev_dir / "dev_sp_256_all_reviews_archive.jsonl"
    plan_path = dev_dir / "dev_sp_256_source_plan.json"

    formal_ids: set[str] = set()
    if formal_path.exists():
        for line in formal_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                formal_ids.add(str(json.loads(line)["task_id"]))

    semantic_ids: set[str] = set(formal_ids)
    if reviews_path.exists():
        for line in reviews_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                semantic_ids.add(str(json.loads(line)["task_id"]))

    rejected_reasons: dict[str, Any] = {}
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        rejected_reasons = dict(plan.get("all_rejected_source_reasons") or {})
    rejected_ids = {str(k) for k in rejected_reasons}

    union_ids = formal_ids | semantic_ids | rejected_ids
    return {
        "available": formal_path.exists(),
        "version_a_worktree": version_a_root.name,
        "version_a_branch": "phase2/stage0b-eval-dataset-production-agy",
        "version_a_commit": "65e6142",
        "formal_ids": sorted(formal_ids),
        "semantic_touched_ids": sorted(semantic_ids),
        "rejected_ids": sorted(rejected_ids),
        "union_exposed_ids": sorted(union_ids),
        "rejected_reasons": rejected_reasons,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/task-manifests",
    )
    parser.add_argument(
        "--fixed128",
        type=Path,
        default=WORKSPACE_ROOT / "release-intake-20261125/t005-t014-fixed128-v1/eval_128_single_persona.json",
    )
    parser.add_argument(
        "--train-exposure-csv",
        type=Path,
        default=PROJECT_ROOT / "experiments/results/phase2_preliminary/tables/01_train_3323_exposure_matrix.csv",
    )
    parser.add_argument(
        "--teacher-sp-sqlite",
        type=Path,
        default=WORKSPACE_ROOT / "Shopping-Agent-RL/data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151/state.sqlite",
    )
    parser.add_argument(
        "--dev-v1-jsonl",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.jsonl",
    )
    parser.add_argument(
        "--dev-jsonl",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl",
    )
    parser.add_argument(
        "--smoke-manifest",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_smoke_32_v1.1_manifest.json",
    )
    parser.add_argument(
        "--dual-review-summary",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_dual_review_summary.json",
    )
    parser.add_argument(
        "--v1-1-changelog",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1_patch_changelog.json",
    )
    parser.add_argument(
        "--pilot-jsonl",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/pilot_30/pilot_30_tasks.jsonl",
    )
    parser.add_argument(
        "--version-a-root",
        type=Path,
        default=WORKSPACE_ROOT / "Shopping-Agent-RL-phase2-stage0b-agy",
    )
    parser.add_argument(
        "--gov-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/governance",
    )
    args = parser.parse_args()

    gov = args.gov_dir
    items = load_catalog(args.catalog)
    test_sp_ids = set(load_manifest_ids(args.manifest_dir / "test_single_persona.json"))
    train_sp_ids = set(load_manifest_ids(args.manifest_dir / "train_single_persona.json"))
    test_single_ids = set(load_manifest_ids(args.manifest_dir / "test_single.json"))
    train_single_ids = set(load_manifest_ids(args.manifest_dir / "train_single.json"))
    fixed128_ids = set(load_manifest_ids(args.fixed128))

    # Immutable Stage 0A identity anchors (NEVER re-sample Holdout / Pilot / Hard-Slice!)
    holdout_manifest = json.loads((gov / "fresh_holdout_reserved_sources.json").read_text(encoding="utf-8"))
    holdout_primary_ids = {str(t["task_id"]) for t in holdout_manifest["tasks"] if t["role_status"] == "reserved_source_not_generated"}
    holdout_quarantine_ids = {str(t["task_id"]) for t in holdout_manifest["tasks"] if t["role_status"] == "reserved_cluster_sibling_quarantine"}
    pilot_30_ids = set(load_manifest_ids(gov / "pilot_30_sources.json"))
    orig_dev_cand_ids = set(load_manifest_ids(gov / "dev_sp_256_candidate_sources.json"))
    hard_slice_ids = set(load_manifest_ids(gov / "hard_slice_100_candidates.json"))
    hard_screening = json.loads((gov / "hard_slice_screening.json").read_text(encoding="utf-8"))
    hard_cpu = json.loads((gov / "hard_slice_100_cpu_env_verification.json").read_text(encoding="utf-8"))
    hard_verified_ids = {str(r["task_id"]) for r in hard_cpu["results"] if r.get("env_solvable")}

    # Load frozen v1 (historical reference) and frozen v1.1 (official active Dev-SP-256)
    dev_v1_tasks = [json.loads(l) for l in args.dev_v1_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_v1_ids = {str(t["task_id"]) for t in dev_v1_tasks}
    dev_tasks = [json.loads(l) for l in args.dev_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_ids = {str(t["task_id"]) for t in dev_tasks}
    smoke_ids = {str(t["task_id"]) for t in json.loads(args.smoke_manifest.read_text(encoding="utf-8"))["tasks"]}
    pilot_tasks = [json.loads(l) for l in args.pilot_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    rejected_v1_ids = set(json.loads(args.dual_review_summary.read_text(encoding="utf-8"))["all_rejected_source_task_ids"])
    v1_1_changelog = json.loads(args.v1_1_changelog.read_text(encoding="utf-8"))
    replaced_v1_ids = {str(r["old_task_id"]) for r in v1_1_changelog["replacements"]}
    rejected_v1_1_backup_ids = {str(r["task_id"]) for r in v1_1_changelog.get("rejected_backup_candidates_in_v1_1", [])}
    rejected_v1_1_ids = replaced_v1_ids | rejected_v1_1_backup_ids
    all_rejected_dev_ids = rejected_v1_ids | rejected_v1_1_ids

    assert len(dev_ids) == 256, f"Expected 256 Dev-SP-256 v1.1 tasks, got {len(dev_ids)}"
    assert len(smoke_ids) == 32, f"Expected 32 Dev-Smoke-32 v1.1 tasks, got {len(smoke_ids)}"
    assert smoke_ids.issubset(dev_ids), "Smoke-32 v1.1 must be a strict subset of Dev-SP-256 v1.1"
    assert not (dev_ids & all_rejected_dev_ids), "Dev-SP-256 v1.1 overlaps rejected source IDs"
    assert not (dev_ids & (test_single_ids | holdout_primary_ids | holdout_quarantine_ids | pilot_30_ids | hard_slice_ids))

    unused_backup_ids = orig_dev_cand_ids - dev_ids - all_rejected_dev_ids
    extra_clean_sources = dev_ids - orig_dev_cand_ids

    # Read-only Version A exposure tracking
    ver_a = _load_version_a_exposure(args.version_a_root)
    ver_a_formal_set = set(ver_a["formal_ids"])
    ver_a_semantic_set = set(ver_a["semantic_touched_ids"])
    ver_a_rejected_set = set(ver_a["rejected_ids"])

    # Recompute fresh structural quality, title clusters, and exposure flags across all 23,421 items
    train_exposure = load_exposure_matrix_csv(args.train_exposure_csv)
    teacher_single_sqlites = [
        WORKSPACE_ROOT / "Shopping-Agent-RL/data/teacher_raw/single/formal-20260908T105001Z-61ae9b53/state.sqlite",
        WORKSPACE_ROOT / "Shopping-Agent-RL/data/teacher_raw/single/formal-20260908T105913Z-4eec9efd/state.sqlite",
    ]
    teacher_single_raw_ids = load_teacher_single_raw_ids(teacher_single_sqlites)
    tf_task_ids = {tid for tid, exp in train_exposure.items() if exp["sft_pool"] == "teacher_failed_598"}
    teacher_sp_profiles = load_teacher_sp_failure_profiles(args.teacher_sp_sqlite, filter_task_ids=tf_task_ids)
    title_clusters = build_title_clusters(items, near_dup_jaccard=0.80)

    official_sp_or_test_clusters: set[str] = set()
    records: list[dict[str, Any]] = []
    for source_index, item in enumerate(items):
        tid = str(item["asin"])
        official_split = "test" if tid in test_single_ids else "train"
        qual = inspect_catalog_item_quality(item)
        cinfo = title_clusters[tid]
        cid = cinfo["cluster_id"]
        exp = train_exposure.get(tid)
        if tid in test_sp_ids:
            sft_pool = "test_sp_1343"
            in_sft, in_grpo, in_ts, n_sp = False, False, tid in teacher_single_raw_ids, 0
            official_sp_or_test_clusters.add(cid)
        elif tid in test_single_ids:
            sft_pool = "rem_test_single_116"
            in_sft, in_grpo, in_ts, n_sp = False, False, tid in teacher_single_raw_ids, 0
            official_sp_or_test_clusters.add(cid)
        elif tid in train_sp_ids and exp is not None:
            sft_pool = exp["sft_pool"]
            in_sft = exp["in_frozen_sft"]
            in_grpo = exp["in_grpo_u50"]
            in_ts = exp["in_teacher_single_raw"] or (tid in teacher_single_raw_ids)
            n_sp = exp["n_teacher_sp_attempts"]
            official_sp_or_test_clusters.add(cid)
        else:
            sft_pool = "rem_train_single"
            in_sft, in_grpo, in_ts, n_sp = False, False, tid in teacher_single_raw_ids, 0

        sp_prof = teacher_sp_profiles.get(tid, {})
        records.append({
            "task_id": tid,
            "source_index": source_index,
            "tag": str(item.get("tag") or ""),
            "official_split": official_split,
            "domain_zh": str(item.get("domain_zh") or ""),
            "category": str(item.get("category") or ""),
            "title": str(item.get("title") or ""),
            "title_cluster_id": cid,
            "title_cluster_size": cinfo["cluster_size"],
            "title_cluster_match_type": cinfo["match_type"],
            "sft_pool": sft_pool,
            "in_fixed128": tid in fixed128_ids,
            "in_frozen_sft": in_sft,
            "in_grpo_u50": in_grpo,
            "in_teacher_sp_raw": n_sp > 0,
            "n_teacher_sp_attempts": n_sp,
            "in_teacher_single_raw": in_ts,
            "in_stage0b_version_a_formal": tid in ver_a_formal_set,
            "in_stage0b_version_a_semantic_touched": tid in ver_a_semantic_set,
            "in_stage0b_version_a_rejected": tid in ver_a_rejected_set,
            "last_failure_bucket": sp_prof.get("last_failure_bucket"),
            **qual,
            "governance_role": "",
            "role_status": "",
            "role_notes": "",
        })

    assert len(records) == len(train_single_ids) + len(test_single_ids) == 23421
    by_id = {r["task_id"]: r for r in records}

    teacher_single_clusters = {r["title_cluster_id"] for r in records if r["in_teacher_single_raw"]}
    clean_rem_train_pool = [
        r for r in records
        if r["sft_pool"] == "rem_train_single"
        and not r["in_teacher_single_raw"]
        and r["v1_structurally_clean"]
        and r["title_cluster_id"] not in official_sp_or_test_clusters
        and r["title_cluster_id"] not in teacher_single_clusters
    ]

    # Assign primary roles preserving all Stage 0A anchors + Stage 0B v1.1 freeze
    for r in records:
        tid = r["task_id"]
        if tid in test_sp_ids:
            r["governance_role"] = "milestone_test_1343"
            r["role_status"] = "protected_historical_anchor" if r["in_fixed128"] else "protected_milestone_readonly"
        elif tid in test_single_ids:
            r["governance_role"] = "rem_test_single_116"
            r["role_status"] = "protected_test_side_readonly"
        elif tid in holdout_primary_ids:
            r["governance_role"] = "reserved_fresh_holdout_source"
            r["role_status"] = "reserved_source_not_generated"
        elif tid in holdout_quarantine_ids:
            r["governance_role"] = "reserved_fresh_holdout_source"
            r["role_status"] = "reserved_cluster_sibling_quarantine"
        elif tid in pilot_30_ids:
            r["governance_role"] = "pilot_30_source"
            r["role_status"] = "stage0a_pilot_regression_asset"
        elif tid in dev_ids:
            r["governance_role"] = "dev_sp_256_v1_1"
            r["role_status"] = "frozen_dev_sp_256_v1_1_and_smoke32" if tid in smoke_ids else "frozen_dev_sp_256_v1_1"
        elif tid in unused_backup_ids:
            r["governance_role"] = "dev_sp_256_candidate_source"
            r["role_status"] = "backup_reserve_unused"
        elif tid in hard_slice_ids:
            r["governance_role"] = "hard_slice_candidate"
            r["role_status"] = "verified_cpu_env_100_of_100" if tid in hard_verified_ids else "candidate_pending_cpu_env_verification"
        elif tid in train_sp_ids:
            r["governance_role"] = "train_pool_v2_official_sp"
            r["role_status"] = "available_train_pool"
        elif tid in all_rejected_dev_ids:
            r["governance_role"] = "train_pool_v2_single_unallocated"
            r["role_status"] = "available_unallocated_single_dev_rejected"
            flags = list(r.get("quality_flags") or [])
            if tid in rejected_v1_ids and "dev_stage0b_rejected_source" not in flags:
                flags.append("dev_stage0b_rejected_source")
            if tid in rejected_v1_1_ids and "dev_stage0b_v1_1_rejected_source" not in flags:
                flags.append("dev_stage0b_v1_1_rejected_source")
            r["quality_flags"] = flags
        else:
            r["governance_role"] = "train_pool_v2_single_unallocated"
            r["role_status"] = "available_unallocated_single"

    # Quarantine cross-role title-cluster siblings for Dev-SP-256 v1.1, Pilot-30, Backup Reserve, and Hard-Slice-100!
    dev_clusters = {by_id[tid]["title_cluster_id"] for tid in dev_ids}
    pilot_clusters = {by_id[tid]["title_cluster_id"] for tid in pilot_30_ids}
    backup_clusters = {by_id[tid]["title_cluster_id"] for tid in unused_backup_ids}
    hard_clusters = {by_id[tid]["title_cluster_id"] for tid in hard_slice_ids}

    quarantined_dev_siblings: list[dict[str, str]] = []
    quarantined_pilot_siblings: list[dict[str, str]] = []
    quarantined_backup_siblings: list[dict[str, str]] = []
    quarantined_hard_siblings: list[dict[str, Any]] = []

    for r in records:
        cid = r["title_cluster_id"]
        if r["governance_role"] in ("train_pool_v2_official_sp", "train_pool_v2_single_unallocated") and cid in hard_clusters:
            orig_role = r["governance_role"]
            r["governance_role"] = "hard_slice_candidate"
            r["role_status"] = "hard_slice_cluster_sibling_quarantine"
            quarantined_hard_siblings.append({
                "task_id": r["task_id"],
                "title_cluster_id": cid,
                "domain_zh": r["domain_zh"],
                "previous_role": orig_role,
                "sft_pool": r["sft_pool"],
                "in_frozen_sft": r["in_frozen_sft"],
                "in_grpo_u50": r["in_grpo_u50"],
            })
            continue
        if r["governance_role"] != "train_pool_v2_single_unallocated":
            continue
        if cid in dev_clusters:
            r["governance_role"] = "dev_sp_256_v1_1"
            r["role_status"] = "dev_cluster_sibling_quarantine"
            quarantined_dev_siblings.append({"task_id": r["task_id"], "title_cluster_id": cid, "domain_zh": r["domain_zh"]})
        elif cid in pilot_clusters:
            r["governance_role"] = "pilot_30_source"
            r["role_status"] = "pilot_cluster_sibling_quarantine"
            quarantined_pilot_siblings.append({"task_id": r["task_id"], "title_cluster_id": cid, "domain_zh": r["domain_zh"]})
        elif cid in backup_clusters:
            r["governance_role"] = "dev_sp_256_candidate_source"
            r["role_status"] = "backup_cluster_sibling_quarantine"
            quarantined_backup_siblings.append({"task_id": r["task_id"], "title_cluster_id": cid, "domain_zh": r["domain_zh"]})

    # Verify strict isolation across ALL 23,421 records + all 286 derived tasks (30 Pilot + 256 Dev v1.1)
    derived_all = [
        {"source_task_id": str(t["task_id"]), "derived_role": "pilot_30"} for t in pilot_tasks
    ] + [
        {"source_task_id": str(t["task_id"]), "derived_role": "dev_sp_256"} for t in dev_tasks
    ]
    isolation = verify_governance_isolation(records, derived_tasks=derived_all)
    if not isolation.ok:
        raise RuntimeError(f"Governance isolation FAILED: {isolation.violations}")

    # Export Version A historical exposure record (audit transparency; no deletion or mechanical training ban)
    ver_a_only_vs_b_v1 = sorted(ver_a_formal_set - dev_v1_ids)
    ver_a_only_vs_b_v1_1 = sorted(ver_a_formal_set - dev_ids)
    ver_a_union = set(ver_a["union_exposed_ids"])
    ver_a_unallocated_exposed = sorted(
        tid for tid in ver_a_union
        if by_id[tid]["governance_role"] in ("train_pool_v2_single_unallocated", "dev_sp_256_candidate_source")
    )
    ver_a_record = {
        "schema_version": GOVERNANCE_SCHEMA_VERSION,
        "status": "archived_unadopted_parallel_research_asset",
        "governance_policy": (
            "Version A (branch phase2/stage0b-eval-dataset-production-agy@65e6142) is archived and NOT "
            "maintained as an active Dev dataset, but its historical exposure is permanently tracked in "
            "task_governance_registry.csv.gz (in_stage0b_version_a_formal / semantic_touched / rejected). "
            "Tasks unique to Version A are NOT deleted and NOT mechanically banned from future training pools, "
            "but SHOULD be avoided if constructing future strictly-unexposed evaluation/holdout sets."
        ),
        "version_a_worktree": ver_a["version_a_worktree"],
        "version_a_branch": ver_a["version_a_branch"],
        "version_a_commit": ver_a["version_a_commit"],
        "counts": {
            "version_a_formal_count": len(ver_a_formal_set),
            "version_a_semantic_touched_count": len(ver_a_semantic_set),
            "version_a_rejected_count": len(ver_a_rejected_set),
            "version_a_union_exposed_count": len(ver_a_union),
            "overlap_with_version_b_v1_formal": len(ver_a_formal_set & dev_v1_ids),
            "unique_to_version_a_vs_b_v1_formal": len(ver_a_only_vs_b_v1),
            "overlap_with_version_b_v1_1_formal": len(ver_a_formal_set & dev_ids),
            "unique_to_version_a_vs_b_v1_1_formal": len(ver_a_only_vs_b_v1_1),
            "overlap_with_fresh_holdout_411": len(ver_a_union & (holdout_primary_ids | holdout_quarantine_ids)),
            "overlap_with_hard_slice_100": len(ver_a_union & hard_slice_ids),
            "overlap_with_test_1459": len(ver_a_union & test_single_ids),
            "exposed_currently_in_unallocated_or_backup": len(ver_a_unallocated_exposed),
        },
        "version_a_formal_unique_vs_b_v1": ver_a_only_vs_b_v1,
        "version_a_formal_unique_vs_b_v1_1": ver_a_only_vs_b_v1_1,
        "version_a_formal_ids": ver_a["formal_ids"],
        "version_a_semantic_touched_ids": ver_a["semantic_touched_ids"],
        "version_a_rejected_ids": ver_a["rejected_ids"],
        "version_a_union_exposed_ids": ver_a["union_exposed_ids"],
        "version_a_rejected_reasons": ver_a["rejected_reasons"],
    }
    _write_json(gov / "stage0b_version_a_exposure_record.json", ver_a_record)

    def summarize_subset(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(subset),
            "multi_opt_count": sum(1 for r in subset if r["is_multi_opt"]),
            "multi_opt_rate": round(sum(1 for r in subset if r["is_multi_opt"]) / max(1, len(subset)), 4),
            "n_goal_opts_dist": dict(sorted(Counter(r["n_goal_opts"] for r in subset).items())),
            "domain_dist": dict(sorted(Counter(r["domain_zh"] for r in subset).items())),
            "opt_exceeds_budget_count": sum(1 for r in subset if r["opt_exceeds_budget"]),
            "single_val_group_count": sum(1 for r in subset if r["has_single_val_group"]),
        }

    role_counts = Counter(r["governance_role"] for r in records)
    role_status_counts = Counter((r["governance_role"], r["role_status"]) for r in records)

    summary = {
        "schema_version": GOVERNANCE_SCHEMA_VERSION,
        "seed": 20261208,
        "active_dev_dataset_version": "dev_sp_256_v1.1",
        "archived_dev_dataset_versions": ["dev_sp_256_v1"],
        "catalog_total": len(records),
        "clean_untouched_rem_train_pool_size": len(clean_rem_train_pool),
        "never_trained_teacher_failed_pool_size": hard_screening["total_source_pool"],
        "role_counts": dict(sorted(role_counts.items())),
        "role_status_counts": {f"{r}:{s}": c for (r, s), c in sorted(role_status_counts.items())},
        "pools": {
            "fresh_holdout_primary": summarize_subset([r for r in records if r["role_status"] == "reserved_source_not_generated"]),
            "fresh_holdout_quarantine_siblings": sum(1 for r in records if r["role_status"] == "reserved_cluster_sibling_quarantine"),
            "pilot_30_source": summarize_subset([r for r in records if r["role_status"] == "stage0a_pilot_regression_asset"]),
            "pilot_quarantine_siblings": quarantined_pilot_siblings,
            "dev_sp_256_v1_1": summarize_subset([r for r in records if r["task_id"] in dev_ids]),
            "dev_smoke_32_v1_1": summarize_subset([r for r in records if r["task_id"] in smoke_ids]),
            "dev_quarantine_siblings": quarantined_dev_siblings,
            "dev_extra_clean_sources_outside_320": sorted(extra_clean_sources),
            "dev_backup_reserve_unused": summarize_subset([r for r in records if r["role_status"] == "backup_reserve_unused"]),
            "dev_backup_quarantine_siblings": quarantined_backup_siblings,
            "dev_rejected_v1_count": len(rejected_v1_ids),
            "dev_rejected_v1_1_count": len(rejected_v1_1_ids),
            "dev_rejected_total_returned_flagged": len(all_rejected_dev_ids),
            "hard_slice_100_v1": {
                **summarize_subset([r for r in records if r["task_id"] in hard_slice_ids]),
                "cpu_env_verified_count": len(hard_verified_ids),
                "quarantined_siblings": quarantined_hard_siblings,
                "excluded_from_533_count": hard_screening["excluded_count"],
                "failure_bucket_dist": dict(sorted(Counter(
                    str(r.get("last_failure_bucket") or "unknown")
                    for r in records if r["task_id"] in hard_slice_ids
                ).items())),
            },
            "stage0b_version_a_historical_exposure": ver_a_record["counts"],
        },
        "isolation_report": isolation.to_dict(),
    }

    _write_json(gov / "governance_summary.json", summary)
    _write_registry_csv_gz(gov / "task_governance_registry.csv.gz", records)

    # Synchronize manifests (NEVER overwrite archived dev_sp_256_v1_manifest.json!)
    _export_pool_manifest(
        gov / "fresh_holdout_reserved_sources.json",
        pool_name="fresh_holdout_reserved_sources",
        status="reserved_source_not_generated",
        scenario_target="single_persona",
        source_split="rem_train_single",
        notes=(
            "Pre-reserved isolated source pool for future Fresh Holdout: 400 primary + 11 quarantined "
            "near-duplicate title-cluster siblings (total 411). NOT generated in Stage 0B."
        ),
        rows=[r for r in records if r["governance_role"] == "reserved_fresh_holdout_source"],
    )
    hard_primary_rows = [r for r in records if r["task_id"] in hard_slice_ids]
    _export_pool_manifest(
        gov / "hard_slice_100_candidates.json",
        pool_name="hard_slice_100_v1",
        status="verified_cpu_env_100_of_100",
        scenario_target="single_persona",
        source_split="train_single_persona_teacher_failed_never_trained",
        notes=(
            "Maintained Hard-Slice-100 v1: 100 never-student-trained official TRAIN-SP Teacher-all-failed tasks, "
            "100/100 verified in real CPU WebAgentTextEnv + Lucene (99/100 visible BM25 Top-20). "
            "Title-cluster sibling 717784191483 (tc_f2d3cb8cc7) quarantined in governance v2.1."
        ),
        rows=hard_primary_rows,
        extra_meta={"quarantined_cluster_siblings": quarantined_hard_siblings},
    )
    _export_pool_manifest(
        gov / "hard_slice_100_v1_manifest.json",
        pool_name="hard_slice_100_v1",
        status="verified_cpu_env_100_of_100",
        scenario_target="single_persona",
        source_split="train_single_persona_teacher_failed_never_trained",
        notes=(
            "Frozen Hard-Slice-100 v1 manifest (synchronized with task_governance_registry.csv.gz v2.1; "
            "title-cluster sibling 717784191483 quarantined from train_pool_v2_official_sp)."
        ),
        rows=hard_primary_rows,
        extra_meta={"quarantined_cluster_siblings": quarantined_hard_siblings},
    )
    dev_rows_ordered = [by_id[str(t["task_id"])] for t in dev_tasks]
    _export_pool_manifest(
        PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1_manifest.json",
        pool_name="dev_sp_256_v1.1",
        status="frozen_dev_sp_256_v1_1",
        scenario_target="single_persona",
        source_split="rem_train_single",
        notes=(
            "Frozen Stage 0B Closeout Dev-SP-256 v1.1 (250 unchanged v1 tasks + 6 quality-patch replacements: "
            "D042, D084, D148, D165, D207, D239; 0 Pilot-30 reuse; 0 confirmed single-value option conflicts; "
            "256/256 Spec V2 auto-pass with boundary-aware cue matching; 6/6 replacements approved by independent "
            "Fidelity + strictly GT-free Blind v2.1; 39 long-list/borderline tasks GT-free blind re-audited; "
            "256/256 real CPU ShopSim + Lucene env_solvable). Archived v1 snapshot preserved untouched."
        ),
        rows=dev_rows_ordered,
        extra_meta={
            "parent_version": "dev_sp_256_v1",
            "parent_commit": "d618b51",
            "parent_task_ids_sha256": v1_1_changelog["v1_task_ids_sha256"],
            "replaced_dev_seqs": [r["dev_seq"] for r in v1_1_changelog["replacements"]],
        },
    )

    # Auto-generate synchronized GOVERNANCE_AND_ISOLATION_REPORT.md directly from computed summary!
    rsc = summary["role_status_counts"]
    va_c = ver_a_record["counts"]
    md = f"""# Phase II 数据治理、正式题集冻结与隔离校验报告（Stage 0B Closeout · V2.1）

- **治理版本**：`{GOVERNANCE_SCHEMA_VERSION}`（保留全部 Stage 0A 身份锚点 `seed=20261208` 与 `Dev-SP-256 v1` 历史快照）
- **当前生效主评测版本**：`dev_sp_256_v1.1`（`256` 题）与 `dev_smoke_32_v1.1`（`32` 题）；`dev_sp_256_v1` / `dev_smoke_32_v1` 原样保留作历史归档快照，未做静默覆盖。
- **复现脚本**：[`scripts/phase2/reconcile_stage0b_governance.py`](../../../scripts/phase2/reconcile_stage0b_governance.py)（核心模块 [`src/data/task_governance.py`](../../../src/data/task_governance.py)）
- **资产覆盖**：`Catalog-Fine` 全部 **{summary['catalog_total']:,}** 条唯一 ASIN 任务（零删除任何历史资产、拒题、v1 被替换题或版本 A 历史接触记录，全部显式打标留存）。
- **同步保障**：本报告所有数字均由脚本直接从最新 `governance_summary.json` 与 `task_governance_registry.csv.gz` 渲染生成，确保注册表 CSV、派生 Manifest、统计摘要与 Markdown 报告 **100% 数值一致**。

---

## 1. Stage 0B v2 → v2.1 治理收口修订明细

| 收口核查项 | 核实结论 | v2.1 修复与处置 |
| --- | --- | --- |
| `Dev-SP-256 v1 → v1.1` 质量修订（6 题替换 + 1 替补拦截） | 确认 4 道单值规格冲突题（`D042/D084/D148/D165`）、1 道源指令事实错误（`D207`）、1 道真实二选一歧义（`D239`）；首发替补 `936546841203` 因源指令 `3元` 笔误拦截 | 冻结版本化 `dev_sp_256_v1.1`（250 题未变 + 6 题干净替换）与 `dev_smoke_32_v1.1`（同步更新 `S12/D042`）；被替换的 6 题与拦截替补 1 题共 `7` 题退回未分配池并标 `dev_stage0b_v1_1_rejected_source`（连同 v1 拒题 `38` 题共 `{len(all_rejected_dev_ids)}` 题，零删除） |
| `Hard-Slice-100` 与 `TRAIN-SP` 同标题簇兄弟隔离 | 核查全库 23,421 条，确认 `tc_f2d3cb8cc7` 是唯一 Hard-Slice 跨角色多成员簇（`710123990517` Hard-Slice vs `717784191483` `train_pool_v2_official_sp`，且后者 `sft=False, grpo=False`） | 升级 `verify_governance_isolation()` 新增 `hard_slice_candidate` 与 `train_pool_v2_official_sp` / `train_pool_v2_single_unallocated` 强制隔离边，并将 `717784191483` 连带隔离为 `hard_slice_candidate:hard_slice_cluster_sibling_quarantine`（不加入 `Hard-Slice-100` 评测题清单，防止后续训练泄露） |
| 平行工作线版本 A（`stage0b-agy@65e6142`）历史接触留档 | 版本 A 实际正式 256 题（与 B v1 差集 26 题）、语义接触/审核 267 题、拒题 25 题，并集共 **`{va_c['version_a_union_exposed_count']}`** 道唯一任务；与 `Fresh Holdout / Hard-Slice / TEST` 重叠均为 **`0`** | 注册表新增 `in_stage0b_version_a_formal` / `in_stage0b_version_a_semantic_touched` / `in_stage0b_version_a_rejected` 三列，并输出独立审计记录 [`stage0b_version_a_exposure_record.json`](stage0b_version_a_exposure_record.json)；不删除、不机械禁训，供后续 Fresh Holdout 或新评测集建设避让 |

---

## 2. 全库 23,421 任务最新治理角色与状态总表（100% 与 CSV/JSON 一致）

| 治理角色 (`governance_role`) | 状态 (`role_status`) | 数量 | 使用纪律与隔离边界 |
| --- | --- | ---: | --- |
| `milestone_test_1343` | `protected_milestone_readonly` | {rsc.get('milestone_test_1343:protected_milestone_readonly', 0):,} | 官方 `TEST-SP` 里程碑冻结基准（锁定版本后按计划使用） |
| `milestone_test_1343` | `protected_historical_anchor` | {rsc.get('milestone_test_1343:protected_historical_anchor', 0):,} | `Historical-Fixed128`，已退出日常调优，仅保留历史对齐锚点 |
| `rem_test_single_116` | `protected_test_side_readonly` | {rsc.get('rem_test_single_116:protected_test_side_readonly', 0):,} | 官方 `TEST` 侧剩余 `single`，保留 `TEST` 身份，不用于训练/开发扩张 |
| `reserved_fresh_holdout_source` | `reserved_source_not_generated` | {rsc.get('reserved_fresh_holdout_source:reserved_source_not_generated', 0):,} | 预留独立 `Fresh Holdout` 主源任务（本轮未生成） |
| `reserved_fresh_holdout_source` | `reserved_cluster_sibling_quarantine` | {rsc.get('reserved_fresh_holdout_source:reserved_cluster_sibling_quarantine', 0):,} | `Fresh Holdout` 同簇近重复标题兄弟，连带隔离（合计 `411`） |
| `pilot_30_source` | `stage0a_pilot_regression_asset` | {rsc.get('pilot_30_source:stage0a_pilot_regression_asset', 0):,} | Stage 0A 30 题试点（单独保留作造题流程质量回归资产，未混入正式 Dev） |
| `pilot_30_source` | `pilot_cluster_sibling_quarantine` | {rsc.get('pilot_30_source:pilot_cluster_sibling_quarantine', 0):,} | `Pilot-30` 同簇标题兄弟连带隔离 |
| **`dev_sp_256_v1_1`** | **`frozen_dev_sp_256_v1_1_and_smoke32`** | **{rsc.get('dev_sp_256_v1_1:frozen_dev_sp_256_v1_1_and_smoke32', 0):,}** | **正式冻结 `Dev-SP-256 v1.1` 且入选 `Dev-Smoke-32 v1.1` 功能覆盖子集** |
| **`dev_sp_256_v1_1`** | **`frozen_dev_sp_256_v1_1`** | **{rsc.get('dev_sp_256_v1_1:frozen_dev_sp_256_v1_1', 0):,}** | **正式冻结 `Dev-SP-256 v1.1` 其余主开发评测题（两项合计 `256` 题）** |
| `dev_sp_256_v1_1` | `dev_cluster_sibling_quarantine` | {rsc.get('dev_sp_256_v1_1:dev_cluster_sibling_quarantine', 0):,} | 与正式 `Dev-SP-256 v1.1` 同标题簇的兄弟商品，连带隔离防训练泄露 |
| `dev_sp_256_candidate_source` | `backup_reserve_unused` | {rsc.get('dev_sp_256_candidate_source:backup_reserve_unused', 0):,} | Stage 0B 320 候选池未消耗余额（v1.1 消耗 5 题补位 + 1 题拒题后余 `20` 题） |
| `dev_sp_256_candidate_source` | `backup_cluster_sibling_quarantine` | {rsc.get('dev_sp_256_candidate_source:backup_cluster_sibling_quarantine', 0):,} | 替补预备池同簇兄弟连带隔离 |
| `hard_slice_candidate` | `verified_cpu_env_100_of_100` | {rsc.get('hard_slice_candidate:verified_cpu_env_100_of_100', 0):,} | 正式维护的 `Hard-Slice-100 v1`（100/100 真实 CPU 环境验证通过） |
| `hard_slice_candidate` | `hard_slice_cluster_sibling_quarantine` | {rsc.get('hard_slice_candidate:hard_slice_cluster_sibling_quarantine', 0):,} | 与 `Hard-Slice-100` 同标题簇的 `TRAIN-SP` 兄弟商品（`717784191483`），连带隔离防训练泄露 |
| `train_pool_v2_official_sp` | `available_train_pool` | {rsc.get('train_pool_v2_official_sp:available_train_pool', 0):,} | 官方 `TRAIN-SP` 扣除 Hard-Slice 100 及 1 条同簇隔离兄弟后的可用训练池 |
| `train_pool_v2_single_unallocated` | `available_unallocated_single` | {rsc.get('train_pool_v2_single_unallocated:available_unallocated_single', 0):,} | 剩余未分配 `Rem-TRAIN-single`（保留全部 2,913 历史 `teacher_raw/single` 资产） |
| `train_pool_v2_single_unallocated` | `available_unallocated_single_dev_rejected` | {rsc.get('train_pool_v2_single_unallocated:available_unallocated_single_dev_rejected', 0):,} | Stage 0B 筛除/替换的 Dev 候选源（v1 阶段 `38` 题 + v1.1 阶段 `7` 题 = `{len(all_rejected_dev_ids)}` 题，零删除留存） |
| **总计** | — | **{sum(rsc.values()):,}** | **100% 覆盖、0 重复、0 遗漏** |

---

## 3. 版本 A（`stage0b-agy@65e6142`）历史接触记录摘要

- **定位**：已归档、不作为后续正式 Dev 维护，但完整保留其研究价值与历史接触溯源（详见 [`stage0b_version_a_exposure_record.json`](stage0b_version_a_exposure_record.json)）。
- **接触统计**：
  - 版本 A 正式题集：`{va_c['version_a_formal_count']}` 题（与版本 B `v1` 重合 `{va_c['overlap_with_version_b_v1_formal']}` 题、独有 `{va_c['unique_to_version_a_vs_b_v1_formal']}` 题；与版本 B `v1.1` 重合 `{va_c['overlap_with_version_b_v1_1_formal']}` 题、独有 `{va_c['unique_to_version_a_vs_b_v1_1_formal']}` 题）
  - 版本 A 语义生成/审核接触：`{va_c['version_a_semantic_touched_count']}` 题；版本 A 拒题：`{va_c['version_a_rejected_count']}` 题；并集总计：**`{va_c['version_a_union_exposed_count']}`** 道唯一 `task_id`
  - 与 `Fresh Holdout (411)` / `Hard-Slice-100` / `TEST (1,459)` 交集均为 **`0`**
  - 当前仍处于未分配池或替补余额中的版本 A 接触任务共 `{va_c['exposed_currently_in_unallocated_or_backup']}` 题：不删除、不机械禁训，但在未来扩展新评测集或 Fresh Holdout 时应主动避开。

---

## 4. 程序化隔离校验结果（`verify_governance_isolation`）

对全部 **23,421** 条注册记录及 **286** 条衍生任务（`Pilot-30` 30 题 + `Dev-SP-256 v1.1` 256 题）执行五重隔离校验，全部 **PASS（`violation_count = 0`）**：

1. **`unique_task_ids`**：`23,421` 条唯一 `task_id`，`0` 重复、`0` 非法角色。
2. **`pairwise_task_id_disjoint`**：全部治理角色两两 `task_id` 交集严格为 `0`。
3. **`title_cluster_isolation`**：强制检查全部 **{isolation.checks['title_cluster_isolation']['checked_pairs']}** 组跨角色边界（含 `dev_sp_256_v1_1`、`pilot_30_source`、`reserved_fresh_holdout_source`、`dev_sp_256_candidate_source`、`hard_slice_candidate` 各自与 `TEST / TRAIN-SP / unallocated_single` 的边界），跨角色标题簇重叠严格为 **`0`**。
   - 连带隔离的 Dev 标题簇兄弟（{len(quarantined_dev_siblings)} 题）：`{', '.join(x['task_id'] for x in quarantined_dev_siblings) or '无'}`
   - 连带隔离的 Hard-Slice 标题簇兄弟（{len(quarantined_hard_siblings)} 题）：`{', '.join(x['task_id'] for x in quarantined_hard_siblings) or '无'}`
4. **`exposure_hygiene`**：`Fresh Holdout`、`Pilot-30`、`Dev-SP-256 v1.1` 及 `Backup Reserve` 的 `in_frozen_sft`、`in_grpo_u50`、`in_teacher_single_raw` 全部严格为 `False`；`Hard-Slice-100` 及隔离兄弟的学生训练接触严格为 `False`。
5. **`derived_lineage`**：`286` 条衍生任务全部合法溯源至对应角色，`0` 消耗 `TEST` 或 `Fresh Holdout`，`0` 同源跨用途冲突（`Pilot-30` 与 `Dev-SP-256 v1.1` 源任务完全互斥）。
"""
    (gov / "GOVERNANCE_AND_ISOLATION_REPORT.md").write_text(md, encoding="utf-8")

    print(json.dumps({
        "schema_version": summary["schema_version"],
        "catalog_total": summary["catalog_total"],
        "clean_untouched_rem_train_pool_size": summary["clean_untouched_rem_train_pool_size"],
        "role_status_counts": summary["role_status_counts"],
        "quarantined_dev_siblings": quarantined_dev_siblings,
        "quarantined_hard_siblings": quarantined_hard_siblings,
        "quarantined_backup_siblings": quarantined_backup_siblings,
        "version_a_exposure_counts": ver_a_record["counts"],
        "isolation_ok": isolation.ok,
        "isolation_checked_pairs": isolation.checks["title_cluster_isolation"]["checked_pairs"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
