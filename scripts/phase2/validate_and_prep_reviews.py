#!/usr/bin/env python3
"""Assemble synthesized Dev-SP-256 batches, run V2 automated gates, and export Blind & Fidelity review packets."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import extract_goal_options, normalize_option_val
from data.task_synthesis import (
    SYNTHESIS_SCHEMA_VERSION,
    assemble_persona,
    build_synthesized_catalog_item,
    validate_synthesized_task,
)
from rollout.prompt import sanitize_persona


def _load_catalog(catalog_path: Path, target_ids: set[str]) -> dict[str, dict[str, Any]]:
    with gzip.open(catalog_path, "rt", encoding="utf-8") as fh:
        items = json.load(fh)
    return {str(it["asin"]): it for it in items if str(it["asin"]) in target_ids}


def _build_shuffled_blind_options(item: dict[str, Any], task_id: str) -> list[dict[str, Any]]:
    """Build shuffled, unlabeled option groups for strict Blind Solvability Review."""
    cust = item.get("customization_options") or {}
    seed = int(hashlib.sha256(f"blind-opt:{task_id}".encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed)
    groups = []
    for gname, vals in cust.items():
        if not isinstance(vals, list):
            continue
        entries = []
        for v in vals:
            if isinstance(v, dict) and v.get("value") is not None:
                val_s = str(v["value"]).strip()
                if "勿拍" in val_s or "测试" in val_s:
                    continue
                entries.append({"value": val_s, "price": v.get("price")})
        rng.shuffle(entries)
        # Keep up to 20 options; if >20, ensure the true goal option is kept among a deterministic sample of 20
        if len(entries) > 20:
            ins = item["instructions"][0]
            g_norms = {normalize_option_val(o) for o in extract_goal_options(ins)}
            kept = [e for e in entries if normalize_option_val(e["value"]) in g_norms]
            others = [e for e in entries if normalize_option_val(e["value"]) not in g_norms]
            entries = kept + others[: max(0, 20 - len(kept))]
            rng.shuffle(entries)
        groups.append({
            "group_name": str(gname),
            "n_options": len(entries),
            "options": entries,
        })
    return groups


def score_blind_predictions(
    assembled_rows: list[dict[str, Any]],
    blind_reviews: list[dict[str, Any]],
    catalog_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Programmatically score blind reviewer's option predictions against true goal_options."""
    rev_by_id = {str(r["task_id"]): r for r in blind_reviews}
    per_item = []
    exact_match = 0
    partial_or_ambiguous = 0
    missed = 0
    missing_review = 0

    for row in assembled_rows:
        tid = str(row["task_id"])
        rev = rev_by_id.get(tid)
        if rev is None:
            missing_review += 1
            continue
        goal_opts = [str(o) for o in row["goal_options"]]
        pred_opts = [str(o) for o in (rev.get("predicted_options") or [])]
        goal_norms = [normalize_option_val(o) for o in goal_opts]
        pred_norms = [normalize_option_val(o) for o in pred_opts]

        matched_count = 0
        for gn in goal_norms:
            if any(pn == gn or gn in pn or pn in gn for pn in pred_norms):
                matched_count += 1
        all_matched = (matched_count == len(goal_norms))
        conf = str(rev.get("confidence") or "medium").lower()
        solvable_flag = bool(rev.get("blind_solvable", True))

        if all_matched and solvable_flag and conf != "low":
            status = "blind_pass"
            exact_match += 1
        elif all_matched:
            status = "blind_pass_low_conf_check"
            partial_or_ambiguous += 1
        else:
            status = "blind_miss"
            missed += 1

        per_item.append({
            "dev_seq": row["dev_seq"],
            "task_id": tid,
            "status": status,
            "goal_options": goal_opts,
            "predicted_options": pred_opts,
            "blind_solvable": solvable_flag,
            "confidence": conf,
            "blind_extracted_requirements": rev.get("extracted_requirements", ""),
            "blind_notes": rev.get("notes", ""),
        })

    return {
        "total": len(assembled_rows),
        "reviewed": len(per_item),
        "missing_review": missing_review,
        "blind_pass_count": exact_match,
        "blind_low_conf_count": partial_or_ambiguous,
        "blind_miss_count": missed,
        "failed_or_flagged_ids": [p["task_id"] for p in per_item if p["status"] != "blind_pass"],
        "per_item": per_item,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Assemble & validate generated batch JSON and export review inputs")
    p_val.add_argument("--gen-json", required=True, type=Path)
    p_val.add_argument("--batch-dir", required=True, type=Path)
    p_val.add_argument("--batch-id", required=True)
    p_val.add_argument("--round-label", default="r1")

    p_score = sub.add_parser("score", help="Score completed Blind + Fidelity reviews for a batch")
    p_score.add_argument("--batch-dir", required=True, type=Path)
    p_score.add_argument("--batch-id", required=True)
    p_score.add_argument("--round-label", default="r1")

    args = parser.parse_args(argv)
    catalog_path = WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz"
    plan_path = PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_source_plan.json"
    gov_dir = PROJECT_ROOT / "experiments/phase2/governance"

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    allowed_ids = {str(t["task_id"]) for t in plan["tasks"]}
    seq_by_id = {str(t["task_id"]): t["dev_seq"] for t in plan["tasks"]}
    holdout_ids = {str(t["task_id"]) for t in json.loads((gov_dir / "fresh_holdout_reserved_sources.json").read_text())["tasks"]}
    pilot_ids = {str(t["task_id"]) for t in json.loads((gov_dir / "pilot_30_sources.json").read_text())["tasks"]}
    forbidden_ids = holdout_ids | pilot_ids

    if args.cmd == "validate":
        raw = args.gen_json.read_text(encoding="utf-8").strip()
        if args.gen_json.suffix == ".jsonl":
            cands = [json.loads(l) for l in raw.splitlines() if l.strip()]
        else:
            parsed = json.loads(raw)
            cands = parsed if isinstance(parsed, list) else parsed["tasks"]

        target_ids = {str(c["task_id"]) for c in cands}
        catalog_by_id = _load_catalog(catalog_path, target_ids)

        assembled_rows = []
        blind_items = []
        fidelity_items = []
        val_results = []

        for c in cands:
            tid = str(c["task_id"])
            src = catalog_by_id[tid]
            persona = c.get("user_persona") or assemble_persona(src, c["semantic_persona"])
            inst_simple = str(c["instruction_simple"]).strip()
            val = validate_synthesized_task(
                src,
                instruction_simple=inst_simple,
                persona=persona,
                allowed_source_ids=allowed_ids,
                forbidden_source_ids=forbidden_ids,
            )
            build_synthesized_catalog_item(src, instruction_simple=inst_simple, persona=persona)
            ins = src["instructions"][0]
            dseq = c.get("dev_seq") or seq_by_id.get(tid)
            rec = {
                "schema_version": SYNTHESIS_SCHEMA_VERSION,
                "batch_id": args.batch_id,
                "round": args.round_label,
                "dev_seq": dseq,
                "task_id": tid,
                "source_task_id": tid,
                "derived_role": "dev_sp_256",
                "domain_zh": src["domain_zh"],
                "category": src["category"],
                "title": src["title"],
                "pricing": src.get("pricing"),
                "original_instruction": ins.get("instruction"),
                "instruction_simple": inst_simple,
                "split_rationale": c.get("split_rationale", ""),
                "goal_attributes": ins.get("attributes") or [],
                "goal_options": extract_goal_options(ins),
                "user_persona": persona,
                "ground_truth_sha256": val["ground_truth_sha256"],
                "auto_validation": val,
            }
            assembled_rows.append(rec)
            val_results.append({"dev_seq": dseq, **val})

            # STRICT BLIND PACKET: zero original_instruction, zero title, zero goal_options, zero goal_attributes!
            blind_items.append({
                "dev_seq": dseq,
                "task_id": tid,
                "domain_zh": src["domain_zh"],
                "category": src["category"],
                "instruction_simple": inst_simple,
                "user_persona": sanitize_persona(persona),
                "candidate_option_groups": _build_shuffled_blind_options(src, tid),
            })

            # FIDELITY PACKET: full offline audit context
            fidelity_items.append({
                "dev_seq": dseq,
                "task_id": tid,
                "domain_zh": src["domain_zh"],
                "category": src["category"],
                "title": src["title"],
                "pricing": src.get("pricing"),
                "original_instruction": ins.get("instruction"),
                "goal_attributes": ins.get("attributes") or [],
                "goal_options": extract_goal_options(ins),
                "instruction_simple": inst_simple,
                "split_rationale": c.get("split_rationale", ""),
                "user_persona": persona,
                "auto_warnings": val["warnings"],
                "budget_check_status": val["budget_check_status"],
            })

        out_assembled = args.batch_dir / f"{args.batch_id}_{args.round_label}_assembled.jsonl"
        out_assembled.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in assembled_rows) + "\n", encoding="utf-8")
        (args.batch_dir / f"{args.batch_id}_{args.round_label}_blind_input.json").write_text(
            json.dumps(blind_items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.batch_dir / f"{args.batch_id}_{args.round_label}_fidelity_input.json").write_text(
            json.dumps(fidelity_items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        # Quick allocation check on this batch
        all_opt_cues = Counter(c["cue"] for v in val_results for c in v["option_cues"])
        n_opts = sum(all_opt_cues.values())
        n_imp = sum(cnt for k, cnt in all_opt_cues.items() if k.startswith("implicit_in_persona_"))
        summary = {
            "batch_id": args.batch_id,
            "round": args.round_label,
            "total": len(val_results),
            "auto_passed": sum(1 for v in val_results if v["passed"]),
            "auto_failed": sum(1 for v in val_results if not v["passed"]),
            "mean_compression_ratio": round(sum(v["compression_ratio"] for v in val_results) / max(1, len(val_results)), 3),
            "opt_exclusive_persona_pct": round(100.0 * n_imp / max(1, n_opts), 2),
            "option_cue_dist": dict(sorted(all_opt_cues.items())),
            "budget_status_dist": dict(sorted(Counter(v["budget_check_status"] for v in val_results).items())),
            "failed_items": [
                {"dev_seq": v["dev_seq"], "task_id": v["task_id"], "errors": v["errors"]}
                for v in val_results if not v["passed"]
            ],
            "warned_items": [
                {"dev_seq": v["dev_seq"], "task_id": v["task_id"], "warnings": v["warnings"]}
                for v in val_results if v["warnings"]
            ],
        }
        (args.batch_dir / f"{args.batch_id}_{args.round_label}_auto_report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["auto_failed"] == 0 else 1

    if args.cmd == "score":
        assembled_path = args.batch_dir / f"{args.batch_id}_{args.round_label}_assembled.jsonl"
        blind_out_path = args.batch_dir / f"{args.batch_id}_{args.round_label}_blind_review.json"
        fidelity_out_path = args.batch_dir / f"{args.batch_id}_{args.round_label}_fidelity_review.json"
        assembled_rows = [json.loads(l) for l in assembled_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        blind_raw = json.loads(blind_out_path.read_text(encoding="utf-8"))
        blind_reviews = blind_raw if isinstance(blind_raw, list) else blind_raw["reviews"]
        fid_raw = json.loads(fidelity_out_path.read_text(encoding="utf-8"))
        fid_reviews = fid_raw if isinstance(fid_raw, list) else fid_raw["reviews"]

        catalog_by_id = _load_catalog(catalog_path, {str(r["task_id"]) for r in assembled_rows})
        blind_score = score_blind_predictions(assembled_rows, blind_reviews, catalog_by_id)
        fid_by_id = {str(r["task_id"]): r for r in fid_reviews}

        rework_needed = []
        for row in assembled_rows:
            tid = str(row["task_id"])
            f = fid_by_id.get(tid, {})
            b = next((x for x in blind_score["per_item"] if x["task_id"] == tid), {})
            f_pass = bool(f.get("fidelity_pass", False))
            b_pass = (b.get("status") == "blind_pass")
            a_pass = bool(row["auto_validation"]["passed"])
            if not (f_pass and b_pass and a_pass):
                rework_needed.append({
                    "dev_seq": row["dev_seq"],
                    "task_id": tid,
                    "auto_passed": a_pass,
                    "auto_errors": row["auto_validation"]["errors"],
                    "fidelity_pass": f_pass,
                    "fidelity_issues": f.get("issues", []),
                    "fidelity_suggestion": f.get("fix_suggestion", ""),
                    "blind_status": b.get("status"),
                    "goal_options": b.get("goal_options"),
                    "blind_predicted": b.get("predicted_options"),
                    "blind_notes": b.get("blind_notes", ""),
                })

        combined = {
            "batch_id": args.batch_id,
            "round": args.round_label,
            "total": len(assembled_rows),
            "auto_pass": sum(1 for r in assembled_rows if r["auto_validation"]["passed"]),
            "fidelity_pass": sum(1 for r in assembled_rows if fid_by_id.get(str(r["task_id"]), {}).get("fidelity_pass")),
            "blind_exact_pass": blind_score["blind_pass_count"],
            "blind_low_conf": blind_score["blind_low_conf_count"],
            "blind_miss": blind_score["blind_miss_count"],
            "all_three_pass": len(assembled_rows) - len(rework_needed),
            "rework_needed_count": len(rework_needed),
            "rework_needed": rework_needed,
            "blind_details": blind_score["per_item"],
        }
        (args.batch_dir / f"{args.batch_id}_{args.round_label}_combined_review.json").write_text(
            json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({k: v for k, v in combined.items() if k != "blind_details"}, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
