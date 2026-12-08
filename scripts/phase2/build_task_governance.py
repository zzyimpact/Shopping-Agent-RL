#!/usr/bin/env python3
"""Build Phase II Stage 0A lightweight task governance registry, candidate pools, and isolation report.

Outputs under ``experiments/phase2/governance/``:
  - ``governance_summary.json``          Full summary statistics + isolation verification report
  - ``task_governance_registry.csv.gz``  All 23,421 Catalog-Fine tasks with role, exposure, cluster & quality flags
  - ``fresh_holdout_reserved_sources.json``   Reserved Fresh Holdout source IDs (NOT generated)
  - ``pilot_30_sources.json``            Selected 30 Rem-TRAIN-single source tasks for WP3 pilot
  - ``dev_sp_256_candidate_sources.json`` Reserved primary (256) + backup (64) Dev candidates (NOT generated/frozen)
  - ``hard_slice_100_candidates.json``   Screened 100 never-trained official TRAIN-SP Teacher-all-failed tasks
  - ``hard_slice_screening.json``        Excluded tasks from the 533 pool with exact reasons
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import (
    GOVERNANCE_SCHEMA_VERSION,
    build_governance_state,
)

WORKSPACE_ROOT = PROJECT_ROOT.parent


def _sha256_ids(task_ids: list[str]) -> str:
    return hashlib.sha256("\n".join(task_ids).encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _export_pool_manifest(
    path: Path,
    *,
    pool_name: str,
    status: str,
    scenario_target: str,
    source_split: str,
    notes: str,
    rows: list[dict[str, Any]],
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
                else {}
            ),
        }
        for r in rows
    ]
    task_ids = [t["task_id"] for t in tasks]
    _write_json(
        path,
        {
            "schema_version": GOVERNANCE_SCHEMA_VERSION,
            "pool_name": pool_name,
            "status": status,
            "scenario_target": scenario_target,
            "source_split": source_split,
            "task_count": len(tasks),
            "task_ids_sha256": _sha256_ids(task_ids),
            "notes": notes,
            "tasks": tasks,
        },
    )


def _write_registry_csv_gz(path: Path, records: list[dict[str, Any]]) -> None:
    fields = [
        "task_id", "source_index", "official_split", "has_official_persona",
        "domain_zh", "category", "title_cluster_id", "title_cluster_size",
        "title_cluster_match_type", "sft_pool", "in_fixed128",
        "in_frozen_sft", "in_grpo_u50", "in_teacher_sp_raw", "n_teacher_sp_attempts",
        "in_teacher_single_raw", "n_goal_opts", "is_multi_opt", "n_opt_groups",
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


def main(argv: list[str] | None = None) -> int:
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
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/governance",
    )
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args(argv)

    teacher_single_sqlites = [
        WORKSPACE_ROOT / "Shopping-Agent-RL/data/teacher_raw/single/formal-20260908T105001Z-61ae9b53/state.sqlite",
        WORKSPACE_ROOT / "Shopping-Agent-RL/data/teacher_raw/single/formal-20260908T105913Z-4eec9efd/state.sqlite",
    ]

    state = build_governance_state(
        catalog_path=args.catalog,
        manifest_dir=args.manifest_dir,
        fixed128_path=args.fixed128,
        train_exposure_csv=args.train_exposure_csv,
        teacher_single_sqlite_paths=teacher_single_sqlites,
        teacher_sp_sqlite_path=args.teacher_sp_sqlite,
        seed=args.seed,
    )

    records = state["records"]
    summary = state["summary"]
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    _write_json(out / "governance_summary.json", summary)
    _write_registry_csv_gz(out / "task_governance_registry.csv.gz", records)

    _export_pool_manifest(
        out / "fresh_holdout_reserved_sources.json",
        pool_name="fresh_holdout_reserved_sources",
        status="reserved_source_not_generated",
        scenario_target="single_persona",
        source_split="rem_train_single",
        notes=(
            "Pre-reserved isolated source pool for future Fresh Holdout. "
            "NOT generated yet; final holdout size, generation timing, and eval schedule TBD. "
            "Includes quarantined title-cluster siblings so train/dev cannot touch them."
        ),
        rows=[r for r in records if r["governance_role"] == "reserved_fresh_holdout_source"],
    )
    _export_pool_manifest(
        out / "pilot_30_sources.json",
        pool_name="pilot_30_sources",
        status="stage0a_pilot_selected",
        scenario_target="single_persona",
        source_split="rem_train_single",
        notes="30 diverse Rem-TRAIN-single source tasks selected for WP3 single->single_persona pilot.",
        rows=[r for r in records if r["governance_role"] == "pilot_30_source"],
    )
    _export_pool_manifest(
        out / "dev_sp_256_candidate_sources.json",
        pool_name="dev_sp_256_candidate_sources",
        status="candidate_reserved_not_generated",
        scenario_target="single_persona",
        source_split="rem_train_single",
        notes=(
            "Reserved 256 primary + 64 backup Rem-TRAIN-single candidate sources for Stage 0B Dev-SP-256. "
            "NOT generated or frozen yet — strictly awaits project owner review of Pilot-30."
        ),
        rows=[r for r in records if r["governance_role"] == "dev_sp_256_candidate_source"],
    )
    _export_pool_manifest(
        out / "hard_slice_100_candidates.json",
        pool_name="hard_slice_100_candidates",
        status="candidate_pending_cpu_env_verification",
        scenario_target="single_persona",
        source_split="train_single_persona_teacher_failed_never_trained",
        notes=(
            "100 stratified Hard-Slice tasks from never-student-trained official TRAIN-SP Teacher-all-failed (533 pool), "
            "excluding V1 bracket-blocked, unmatched-option/attr, and truly underspecified items."
        ),
        rows=[r for r in records if r["governance_role"] == "hard_slice_candidate"],
    )
    _write_json(
        out / "hard_slice_screening.json",
        {
            "schema_version": GOVERNANCE_SCHEMA_VERSION,
            "source_pool": "official TRAIN-SP teacher_failed_598 & never_trained_any_model (533 tasks)",
            "total_source_pool": summary["never_trained_teacher_failed_pool_size"],
            "excluded_count": len(state["hard_slice_excluded"]),
            "selected_count": summary["pools"]["hard_slice_candidate"]["count"],
            "excluded_tasks": state["hard_slice_excluded"],
        },
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not state["isolation"].ok:
        print("ISOLATION VIOLATIONS:", state["isolation"].violations, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
