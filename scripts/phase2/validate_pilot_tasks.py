#!/usr/bin/env python3
"""Assemble & validate `single -> single_persona` pilot tasks against automated 5-gate checks."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import verify_governance_isolation
from data.task_synthesis import (
    SYNTHESIS_SCHEMA_VERSION,
    assemble_persona,
    build_synthesized_catalog_item,
    validate_synthesized_task,
)


def _load_catalog_subset(catalog_path: Path, target_ids: set[str]) -> dict[str, dict[str, Any]]:
    opener = gzip.open if str(catalog_path).endswith(".gz") else open
    with opener(catalog_path, "rt", encoding="utf-8") as fh:
        items = json.load(fh)
    return {str(it["asin"]): it for it in items if str(it["asin"]) in target_ids}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path,
                        help="One or more JSON/JSONL candidate files with task_id, instruction_simple, semantic_persona")
    parser.add_argument("--out-jsonl", required=True, type=Path,
                        help="Output JSONL of assembled + validated tasks")
    parser.add_argument("--report-json", required=True, type=Path,
                        help="Output JSON validation summary report")
    parser.add_argument("--catalog", type=Path,
                        default=WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz")
    parser.add_argument("--governance-dir", type=Path,
                        default=PROJECT_ROOT / "experiments/phase2/governance")
    parser.add_argument("--round-label", default="round1")
    args = parser.parse_args(argv)

    candidates: list[dict[str, Any]] = []
    for p in args.inputs:
        raw = p.read_text(encoding="utf-8").strip()
        if p.suffix == ".jsonl":
            candidates.extend(json.loads(line) for line in raw.splitlines() if line.strip())
        else:
            parsed = json.loads(raw)
            candidates.extend(parsed if isinstance(parsed, list) else parsed["tasks"])

    pilot_manifest = json.loads((args.governance_dir / "pilot_30_sources.json").read_text(encoding="utf-8"))
    allowed_ids = {str(t["task_id"]) for t in pilot_manifest["tasks"]}
    holdout_manifest = json.loads((args.governance_dir / "fresh_holdout_reserved_sources.json").read_text(encoding="utf-8"))
    forbidden_ids = {str(t["task_id"]) for t in holdout_manifest["tasks"]}

    target_ids = {str(c["task_id"]) for c in candidates}
    catalog_by_id = _load_catalog_subset(args.catalog, target_ids)

    assembled_rows: list[dict[str, Any]] = []
    val_results: list[dict[str, Any]] = []

    for cand in candidates:
        tid = str(cand["task_id"])
        src = catalog_by_id[tid]
        persona = cand.get("user_persona") or assemble_persona(src, cand["semantic_persona"])
        inst_simple = str(cand["instruction_simple"]).strip()
        val = validate_synthesized_task(
            src,
            instruction_simple=inst_simple,
            persona=persona,
            allowed_source_ids=allowed_ids,
            forbidden_source_ids=forbidden_ids,
        )
        assembled = build_synthesized_catalog_item(
            src, instruction_simple=inst_simple, persona=persona
        )
        ins = src["instructions"][0]
        record = {
            "schema_version": SYNTHESIS_SCHEMA_VERSION,
            "round": args.round_label,
            "pilot_seq": cand.get("pilot_seq"),
            "task_id": tid,
            "source_task_id": tid,
            "derived_role": "pilot_30",
            "domain_zh": src["domain_zh"],
            "category": src["category"],
            "title": src["title"],
            "pricing": src.get("pricing"),
            "original_instruction": ins.get("instruction"),
            "instruction_simple": inst_simple,
            "split_rationale": cand.get("split_rationale", ""),
            "goal_attributes": ins.get("attributes") or [],
            "goal_options": ins.get("instruction_options") or [],
            "user_persona": persona,
            "ground_truth_sha256": val["ground_truth_sha256"],
            "auto_validation": val,
        }
        assembled_rows.append(record)
        val_results.append({
            "pilot_seq": cand.get("pilot_seq"),
            **val,
        })

    # Verify derived lineage against full 23,421 governance registry
    import csv
    reg_records = []
    with gzip.open(args.governance_dir / "task_governance_registry.csv.gz", "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            row["has_official_persona"] = row["has_official_persona"] == "True"
            row["in_frozen_sft"] = row["in_frozen_sft"] == "True"
            row["in_grpo_u50"] = row["in_grpo_u50"] == "True"
            row["in_teacher_single_raw"] = row["in_teacher_single_raw"] == "True"
            reg_records.append(row)
    iso = verify_governance_isolation(
        reg_records,
        derived_tasks=[
            {"source_task_id": r["source_task_id"], "derived_role": r["derived_role"]}
            for r in assembled_rows
        ],
    )

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in assembled_rows) + "\n",
        encoding="utf-8",
    )

    n_passed = sum(1 for v in val_results if v["passed"])
    n_warned = sum(1 for v in val_results if v["warnings"])
    summary = {
        "schema_version": SYNTHESIS_SCHEMA_VERSION,
        "round": args.round_label,
        "total_candidates": len(val_results),
        "auto_passed_count": n_passed,
        "auto_failed_count": len(val_results) - n_passed,
        "auto_warned_count": n_warned,
        "mean_compression_ratio": round(
            sum(v["compression_ratio"] for v in val_results) / max(1, len(val_results)), 3
        ),
        "mean_policy_input_chars": round(
            sum(v["policy_input_chars"] for v in val_results) / max(1, len(val_results)), 1
        ),
        "governance_isolation_ok": iso.ok,
        "governance_isolation_violations": iso.violations,
        "failed_items": [
            {"pilot_seq": v["pilot_seq"], "task_id": v["task_id"], "errors": v["errors"]}
            for v in val_results if not v["passed"]
        ],
        "warned_items": [
            {"pilot_seq": v["pilot_seq"], "task_id": v["task_id"], "warnings": v["warnings"]}
            for v in val_results if v["warnings"]
        ],
        "per_item": val_results,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_item"}, ensure_ascii=False, indent=2))
    return 0 if (n_passed == len(val_results) and iso.ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
