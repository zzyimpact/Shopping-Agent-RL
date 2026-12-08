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
    parser.add_argument(
        "--hard-slice-cpu-ver",
        type=Path,
        default=None,
        help="Optional hard_slice_100_cpu_env_verification.json to sync verified_cpu_env_100_of_100 status",
    )
    parser.add_argument(
        "--dev-sp-256-manifest",
        type=Path,
        default=None,
        help="Optional frozen dev_sp_256_manifest.json (Stage 0B)",
    )
    parser.add_argument(
        "--dev-smoke-32-manifest",
        type=Path,
        default=None,
        help="Optional frozen dev_smoke_32_manifest.json (Stage 0B)",
    )
    parser.add_argument(
        "--dev-source-plan",
        type=Path,
        default=None,
        help="Optional dev_sp_256_source_plan.json with rejected source defect reasons",
    )
    parser.add_argument(
        "--pilot-jsonl",
        type=Path,
        default=None,
        help="Optional pilot_30_tasks.jsonl for derived lineage verification",
    )
    parser.add_argument(
        "--dev-jsonl",
        type=Path,
        default=None,
        help="Optional dev_sp_256_v1.jsonl for derived lineage verification",
    )
    args = parser.parse_args(argv)

    teacher_single_sqlites = [
        WORKSPACE_ROOT / "Shopping-Agent-RL/data/teacher_raw/single/formal-20260908T105001Z-61ae9b53/state.sqlite",
        WORKSPACE_ROOT / "Shopping-Agent-RL/data/teacher_raw/single/formal-20260908T105913Z-4eec9efd/state.sqlite",
    ]

    hard_verified_ids: set[str] | None = None
    if args.hard_slice_cpu_ver and args.hard_slice_cpu_ver.is_file():
        hv = json.loads(args.hard_slice_cpu_ver.read_text(encoding="utf-8"))
        hard_verified_ids = {str(r["task_id"]) for r in hv.get("results", []) if r.get("env_solvable")}

    dev_frozen_ids: set[str] | None = None
    if args.dev_sp_256_manifest and args.dev_sp_256_manifest.is_file():
        dm = json.loads(args.dev_sp_256_manifest.read_text(encoding="utf-8"))
        dev_frozen_ids = {str(t["task_id"]) for t in dm.get("tasks", [])}

    dev_smoke_ids: set[str] | None = None
    if args.dev_smoke_32_manifest and args.dev_smoke_32_manifest.is_file():
        sm = json.loads(args.dev_smoke_32_manifest.read_text(encoding="utf-8"))
        dev_smoke_ids = {str(t["task_id"]) for t in sm.get("tasks", [])}

    dev_rejected_map: dict[str, str] | None = None
    if args.dev_source_plan and args.dev_source_plan.is_file():
        sp = json.loads(args.dev_source_plan.read_text(encoding="utf-8"))
        dev_rejected_map = dict(sp.get("all_rejected_source_reasons") or {})

    state = build_governance_state(
        catalog_path=args.catalog,
        manifest_dir=args.manifest_dir,
        fixed128_path=args.fixed128,
        train_exposure_csv=args.train_exposure_csv,
        teacher_single_sqlite_paths=teacher_single_sqlites,
        teacher_sp_sqlite_path=args.teacher_sp_sqlite,
        seed=args.seed,
        hard_slice_verified_ids=hard_verified_ids,
        dev_frozen_ids=dev_frozen_ids,
        dev_smoke_32_ids=dev_smoke_ids,
        dev_rejected_source_reasons=dev_rejected_map,
        quarantine_eval_cluster_siblings=True,
    )

    # Also verify derived lineage if pilot_30 / dev_sp_256 JSONLs are provided
    from data.task_governance import verify_governance_isolation
    derived_tasks: list[dict[str, Any]] = []
    if args.pilot_jsonl and args.pilot_jsonl.is_file():
        for line in args.pilot_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                derived_tasks.append({"source_task_id": str(rec["source_task_id"]), "derived_role": "pilot_30"})
    if args.dev_jsonl and args.dev_jsonl.is_file():
        for line in args.dev_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                derived_tasks.append({"source_task_id": str(rec["source_task_id"]), "derived_role": "dev_sp_256"})
    if derived_tasks:
        iso_full = verify_governance_isolation(state["records"], derived_tasks=derived_tasks)
        state["isolation"] = iso_full
        state["summary"]["isolation_report"] = iso_full.to_dict()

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
    dev_status = "frozen_dev_sp_256_v1_with_unused_backups_and_quarantine" if dev_frozen_ids else "candidate_reserved_not_generated"
    _export_pool_manifest(
        out / "dev_sp_256_candidate_sources.json",
        pool_name="dev_sp_256_sources_and_quarantine",
        status=dev_status,
        scenario_target="single_persona",
        source_split="rem_train_single",
        notes=(
            "Stage 0B synchronized Dev-SP-256 governance pool: 256 frozen Dev-SP-256 v1 sources (incl. 32 Dev-Smoke-32), "
            "remaining unused backup reservations, and quarantined near-duplicate title siblings so train pools stay strictly cluster-disjoint."
        ),
        rows=[r for r in records if r["governance_role"] == "dev_sp_256_candidate_source"],
    )
    hs_status = "verified_cpu_env_100_of_100" if (hard_verified_ids and len(hard_verified_ids) == 100) else "candidate_pending_cpu_env_verification"
    _export_pool_manifest(
        out / "hard_slice_100_candidates.json",
        pool_name="hard_slice_100_candidates",
        status=hs_status,
        scenario_target="single_persona",
        source_split="train_single_persona_teacher_failed_never_trained",
        notes=(
            "100 stratified Hard-Slice tasks from never-student-trained official TRAIN-SP Teacher-all-failed (533 pool), "
            "100/100 verified in real CPU WebAgentTextEnv + Lucene. Cluster sibling(s) quarantined separately in registry."
        ),
        rows=[
            r for r in records
            if r["governance_role"] == "hard_slice_candidate"
            and r["role_status"] != "hard_slice_cluster_sibling_quarantine"
        ],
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
