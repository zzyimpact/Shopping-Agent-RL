#!/usr/bin/env python3
"""Assemble & validate one or all Dev-SP-256 Spec V2 semantic generation batches.

Reads raw semantic_core JSON (`batch_XX_raw.json`), maps `seq_id -> task_id`,
assembles deterministic 9-block `user_persona`, runs Spec V2 automated gates
(`validate_synthesized_task(..., spec_version='v2')`), and reports pass/fail/warnings
and any `source_issue_flag` entries reported by the generator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import load_catalog
from data.task_synthesis import (
    SYNTHESIS_SCHEMA_VERSION_V2,
    assemble_persona,
    validate_synthesized_task,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-json", required=True, type=Path)
    parser.add_argument("--seq-map", required=True, type=Path)
    parser.add_argument("--out-jsonl", required=True, type=Path)
    parser.add_argument("--report-json", required=True, type=Path)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz",
    )
    parser.add_argument(
        "--candidates-json",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/governance/dev_sp_256_candidate_sources.json",
    )
    args = parser.parse_args()

    items = load_catalog(args.catalog)
    by_asin = {str(it["asin"]): it for it in items}
    seq_map: dict[str, str] = json.loads(args.seq_map.read_text(encoding="utf-8"))
    allowed_ids = {
        str(t["task_id"])
        for t in json.loads(args.candidates_json.read_text(encoding="utf-8"))["tasks"]
    }

    raw_data = json.loads(args.raw_json.read_text(encoding="utf-8"))
    entries = raw_data["tasks"] if isinstance(raw_data, dict) and "tasks" in raw_data else raw_data

    assembled_records: list[dict[str, Any]] = []
    validations: list[dict[str, Any]] = []
    source_issues: list[dict[str, Any]] = []

    for row in entries:
        seq_id = str(row["seq_id"])
        tid = seq_map[seq_id]
        src = by_asin[tid]
        ins = src["instructions"][0]

        src_flag = row.get("source_issue_flag")
        if src_flag:
            source_issues.append({"seq_id": seq_id, "task_id": tid, "source_issue_flag": src_flag})

        inst_simple = str(row["instruction_simple"]).strip()
        sem_core = row["semantic_persona"]
        persona = assemble_persona(src, sem_core)
        val = validate_synthesized_task(
            src,
            instruction_simple=inst_simple,
            persona=persona,
            allowed_source_ids=allowed_ids,
            spec_version="v2",
        )
        val["seq_id"] = seq_id
        validations.append(val)

        assembled_records.append({
            "schema_version": SYNTHESIS_SCHEMA_VERSION_V2,
            "dev_seq": seq_id,
            "task_id": tid,
            "source_task_id": tid,
            "derived_role": "dev_sp_256",
            "domain_zh": src["domain_zh"],
            "category": src["category"],
            "original_instruction": ins["instruction"],
            "goal_attributes": ins.get("attributes") or [],
            "goal_options": ins.get("instruction_options") or [],
            "instruction_simple": inst_simple,
            "split_rationale": str(row.get("split_rationale") or ""),
            "source_issue_flag": src_flag or None,
            "semantic_persona": sem_core,
            "user_persona": persona,
            "ground_truth_sha256": val["ground_truth_sha256"],
            "auto_validation": {
                "passed": val["passed"],
                "errors": val["errors"],
                "warnings": val["warnings"],
                "compression_ratio": val["compression_ratio"],
                "policy_input_chars": val["policy_input_chars"],
                "budget_check_status": val["budget_check_status"],
                "n_opts_implicit_in_persona": val["n_opts_implicit_in_persona"],
                "n_attrs_in_persona_only": val["n_attrs_in_persona_only"],
                "option_cues": val["option_cues"],
            },
        })

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in assembled_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    failed = [v for v in validations if not v["passed"]]
    warned = [v for v in validations if v["warnings"]]
    summary = {
        "raw_json": str(args.raw_json),
        "total": len(validations),
        "passed": len(validations) - len(failed),
        "failed": len(failed),
        "warned": len(warned),
        "source_issue_flags": source_issues,
        "failed_details": [
            {"seq_id": v["seq_id"], "task_id": v["task_id"], "errors": v["errors"], "warnings": v["warnings"]}
            for v in failed
        ],
        "warned_details": [
            {"seq_id": v["seq_id"], "task_id": v["task_id"], "warnings": v["warnings"]}
            for v in warned
        ],
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
