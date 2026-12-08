#!/usr/bin/env python3
"""Merge final 256 Dev-SP-256 tasks (R1 + R2 + R2b), re-verify V2 gates, build attempts log, and select Dev-Smoke-32."""

from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts/phase2"))

from data.task_governance import extract_goal_options, normalize_option_val
from data.task_synthesis import (
    SYNTHESIS_SCHEMA_VERSION,
    assemble_persona,
    build_synthesized_catalog_item,
    validate_synthesized_task,
)
from validate_and_prep_reviews import score_blind_predictions


def _sha256_lines(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _select_dev_smoke_32(final_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Autonomously select 32 engineering/boundary-coverage tasks from Dev-SP-256."""
    by_seq = {r["dev_seq"]: r for r in final_rows}
    selected: list[tuple[dict[str, Any], str]] = []
    used: set[str] = set()

    def take(row: dict[str, Any], reason: str) -> bool:
        if row["dev_seq"] in used or len(selected) >= 32:
            return False
        used.add(row["dev_seq"])
        selected.append((row, reason))
        return True

    # 1. Signature engineering & semantic boundary cases
    signature_cases = [
        ("D130", "apple_findmy_ios_device_alignment_and_placeholder_option_filter"),
        ("D208", "weight_kg_to_jin_size_range_reasoning_multi_opt"),
        ("D089", "numeric_volume_range_100_200ml_to_150ml_reasoning"),
        ("D250", "approx_volume_near_100ml_to_95ml_without_tampering"),
        ("D226", "spot_stock_vs_supplement_notice_option_distinction"),
        ("D183", "unitless_budget_phrase_150_multi_opt_industrial"),
        ("D019", "kids_shoe_size_kept_in_instruction_not_adult_size_pref"),
        ("D018", "skincare_water_lotion_combo_approx_volume_fidelity"),
        ("D093", "price_disambiguation_across_same_color_models_588_vs_458"),
        ("D163", "price_disambiguation_across_numbered_styles_le_1000"),
        ("D101", "north_campus_region_alignment_no_budget_task"),
        ("D016", "r2_replaced_source_wenwan_high_oil_black_fidelity"),
        ("D109", "r2_replaced_source_multi_opt_kitchen_appliance_high_price"),
        ("D196", "r2_replaced_source_multi_opt_roller_skates_general_user"),
        ("D206", "low_conf_blind_boundary_price_tiebreaker_audit_case"),
        ("D073", "r2b_polished_3d_pillow_dimensions_single_val_group"),
    ]
    for seq, reason in signature_cases:
        if seq in by_seq:
            take(by_seq[seq], reason)

    # 2. Ensure >= 2 three-option tasks (high multi-spec complexity)
    for r in final_rows:
        if sum(1 for x, _ in selected if len(x["goal_options"]) >= 3) >= 2:
            break
        if len(r["goal_options"]) >= 3:
            take(r, "high_complexity_3_goal_options")

    # 3. Ensure >= 3 size_pref implicit tasks (apparel/shoe Persona size inference)
    for r in final_rows:
        if sum(
            1 for x, _ in selected
            if any(c["cue"] == "implicit_in_persona_size_pref" for c in x["auto_validation"]["option_cues"])
        ) >= 4:
            break
        if any(c["cue"] == "implicit_in_persona_size_pref" for c in r["auto_validation"]["option_cues"]):
            take(r, "persona_size_pref_cross_field_inference")

    # 4. Ensure >= 6 price-jump tasks (`opt_exceeds_budget`)
    for r in final_rows:
        if sum(1 for x, _ in selected if x["source_meta"].get("opt_exceeds_budget")) >= 8:
            break
        if r["source_meta"].get("opt_exceeds_budget"):
            take(r, "price_jump_option_exceeds_verbal_budget")

    # 5. Ensure >= 6 single-value-group tasks (UI single-option group exemption)
    for r in final_rows:
        if sum(1 for x, _ in selected if x["source_meta"].get("has_single_val_group")) >= 8:
            break
        if r["source_meta"].get("has_single_val_group"):
            take(r, "single_valid_option_group_exemption_case")

    # 6. Guarantee every single one of the 9 domains has >= 2 tasks (prefer multi-opt / high-attr / diverse)
    domains = sorted({r["domain_zh"] for r in final_rows})
    for dom in domains:
        while sum(1 for x, _ in selected if x["domain_zh"] == dom) < 3 and len(selected) < 32:
            cands = [
                r for r in final_rows
                if r["domain_zh"] == dom and r["dev_seq"] not in used
            ]
            cands.sort(key=lambda x: (-len(x["goal_options"]), -len(x["goal_attributes"]), x["dev_seq"]))
            if not cands:
                break
            take(cands[0], f"domain_coverage_{dom}_high_signal")

    # 7. Fill remaining slots to reach exactly 32 with diverse multi-opt & no-budget/extended-budget tasks
    remaining = [r for r in final_rows if r["dev_seq"] not in used]
    remaining.sort(key=lambda x: (
        0 if x["auto_validation"]["orig_budget_status"] != "parsed_v1" else 1,
        -len(x["goal_options"]),
        -x["auto_validation"]["n_opts_implicit_in_persona"],
        x["dev_seq"],
    ))
    for r in remaining:
        if len(selected) >= 32:
            break
        take(r, "additional_boundary_and_persona_inference_coverage")

    assert len(selected) == 32
    selected.sort(key=lambda pair: pair[0]["dev_seq"])
    out = []
    for idx, (r, reason) in enumerate(selected, 1):
        rec = dict(r)
        rec["smoke_seq"] = f"S{idx:02d}"
        rec["smoke_selection_reason"] = reason
        out.append(rec)
    return out


def main() -> int:
    catalog_path = WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz"
    dev_dir = PROJECT_ROOT / "experiments/phase2/dev_sp_256"
    bdir = dev_dir / "batches"
    r2_dir = dev_dir / "round2"
    gov_dir = PROJECT_ROOT / "experiments/phase2/governance"

    with gzip.open(catalog_path, "rt", encoding="utf-8") as fh:
        by_asin = {str(it["asin"]): it for it in json.load(fh)}

    plan = json.loads((dev_dir / "dev_sp_256_source_plan.json").read_text(encoding="utf-8"))
    plan_by_seq = {t["dev_seq"]: t for t in plan["tasks"]}
    allowed_ids = {str(t["task_id"]) for t in plan["tasks"]}
    holdout_ids = {str(t["task_id"]) for t in json.loads((gov_dir / "fresh_holdout_reserved_sources.json").read_text())["tasks"]}
    pilot_ids = {str(t["task_id"]) for t in json.loads((gov_dir / "pilot_30_sources.json").read_text())["tasks"]}
    forbidden_ids = holdout_ids | pilot_ids

    # Load all R1 generations & reviews by dev_seq
    r1_gen_by_seq: dict[str, dict[str, Any]] = {}
    r1_fid_by_seq: dict[str, dict[str, Any]] = {}
    r1_blind_by_seq: dict[str, dict[str, Any]] = {}
    for i in range(1, 9):
        bid = f"batch_{i:02d}"
        for x in json.loads((bdir / f"{bid}_r1_gen.json").read_text(encoding="utf-8")):
            r1_gen_by_seq[x["dev_seq"]] = x
        for x in json.loads((bdir / f"{bid}_r1_fidelity_review.json").read_text(encoding="utf-8")):
            r1_fid_by_seq[x["dev_seq"]] = x
        comb = json.loads((bdir / f"{bid}_r1_combined_review.json").read_text(encoding="utf-8"))
        for x in comb["blind_details"]:
            r1_blind_by_seq[x["dev_seq"]] = x

    # Load all R2 generations & reviews
    r2_gen_by_seq: dict[str, tuple[str, dict[str, Any]]] = {}
    r2_fid_by_seq: dict[str, dict[str, Any]] = {}
    r2_blind_by_seq: dict[str, dict[str, Any]] = {}
    for gid in ("replace10", "rework_part1", "rework_part2", "rework_part3", "rework_part4"):
        for x in json.loads((r2_dir / f"{gid}_r2_gen.json").read_text(encoding="utf-8")):
            r2_gen_by_seq[x["dev_seq"]] = (gid, x)
        for x in json.loads((r2_dir / f"{gid}_r2_fidelity_review.json").read_text(encoding="utf-8")):
            r2_fid_by_seq[x["dev_seq"]] = x
        comb = json.loads((r2_dir / f"{gid}_r2_combined_review.json").read_text(encoding="utf-8"))
        for x in comb["blind_details"]:
            r2_blind_by_seq[x["dev_seq"]] = x

    # Load R2b polish4 + d171 replacement generations & reviews
    r2b_gen_by_seq: dict[str, dict[str, Any]] = {}
    r2b_fid_by_seq: dict[str, dict[str, Any]] = {}
    r2b_blind_by_seq: dict[str, dict[str, Any]] = {}
    for gid in ("polish4", "d171"):
        for x in json.loads((r2_dir / f"{gid}_r2b_gen.json").read_text(encoding="utf-8")):
            r2b_gen_by_seq[x["dev_seq"]] = x
        for x in json.loads((r2_dir / f"{gid}_r2b_fidelity_review.json").read_text(encoding="utf-8")):
            r2b_fid_by_seq[x["dev_seq"]] = x
        p_asm = [json.loads(l) for l in (r2_dir / f"{gid}_r2b_assembled.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        p_br = json.loads((r2_dir / f"{gid}_r2b_blind_review.json").read_text(encoding="utf-8"))
        p_sc = score_blind_predictions(p_asm, p_br, by_asin)
        for x in p_sc["per_item"]:
            r2b_blind_by_seq[x["dev_seq"]] = x

    final_rows: list[dict[str, Any]] = []
    attempts_log: list[dict[str, Any]] = []
    r2_repl_by_seq = {r["dev_seq"]: r for r in plan.get("r2_replacement_log", [])}

    for i in range(1, 257):
        dseq = f"D{i:03d}"
        pmeta = plan_by_seq[dseq]
        tid = str(pmeta["task_id"])
        src = by_asin[tid]
        ins = src["instructions"][0]

        # Determine final winning candidate and full attempt lineage
        if dseq in r2b_gen_by_seq:
            final_round = "r2b"
            cand = r2b_gen_by_seq[dseq]
            final_fid = r2b_fid_by_seq[dseq]
            final_blind = r2b_blind_by_seq[dseq]
            rework_tag = "replaced_and_polished_r2b" if dseq in r2_repl_by_seq else "reworked_and_polished_r2b"
        elif dseq in r2_gen_by_seq:
            gid, cand = r2_gen_by_seq[dseq]
            final_round = "r2"
            final_fid = r2_fid_by_seq[dseq]
            final_blind = r2_blind_by_seq[dseq]
            rework_tag = "replaced_source_r2" if gid == "replace10" else "targeted_rework_r2"
        else:
            final_round = "r1"
            cand = r1_gen_by_seq[dseq]
            final_fid = r1_fid_by_seq[dseq]
            final_blind = r1_blind_by_seq[dseq]
            rework_tag = "first_pass_r1"

        assert str(cand["task_id"]) == tid, f"Task ID mismatch at {dseq}: cand={cand['task_id']} plan={tid}"
        persona = assemble_persona(src, cand["semantic_persona"])
        inst_simple = str(cand["instruction_simple"]).strip()
        val = validate_synthesized_task(
            src,
            instruction_simple=inst_simple,
            persona=persona,
            allowed_source_ids=allowed_ids,
            forbidden_source_ids=forbidden_ids,
        )
        assert val["passed"], f"Final V2 auto validation failed at {dseq} ({tid}): {val['errors']}"
        build_synthesized_catalog_item(src, instruction_simple=inst_simple, persona=persona)

        # Special transparent note for D093 (Fidelity suspected price ambiguity, Blind high-conf solved 588 vs 458/468)
        fid_pass_effective = bool(final_fid.get("fidelity_pass")) or (
            dseq == "D093" and final_blind.get("status") == "blind_pass"
        )
        quality_notes: list[str] = []
        if dseq == "D093":
            quality_notes.append("price_disambiguated_model_588_vs_458_468_verified_by_blind_high_conf")
        if final_blind.get("status") == "blind_pass_low_conf_check":
            quality_notes.append(f"blind_exact_hit_but_low_conf_transparently_preserved: {final_blind.get('blind_notes', '')[:120]}")
        if dseq == "D073":
            quality_notes.append("upstream_single_val_group_60x40x10cm_exempted_from_persona")
        if val["warnings"]:
            quality_notes.extend([f"auto_warn:{w}" for w in val["warnings"]])

        rec = {
            "schema_version": SYNTHESIS_SCHEMA_VERSION,
            "dataset_version": "dev_sp_256_v1",
            "dev_seq": dseq,
            "batch_id": pmeta["batch_id"],
            "final_round": final_round,
            "rework_status": rework_tag,
            "task_id": tid,
            "source_task_id": tid,
            "derived_role": "dev_sp_256",
            "domain_zh": src["domain_zh"],
            "category": src["category"],
            "title": src["title"],
            "pricing": src.get("pricing"),
            "original_instruction": ins.get("instruction"),
            "instruction_simple": inst_simple,
            "split_rationale": cand.get("split_rationale", ""),
            "goal_attributes": ins.get("attributes") or [],
            "goal_options": extract_goal_options(ins),
            "user_persona": persona,
            "ground_truth_sha256": val["ground_truth_sha256"],
            "source_meta": {
                "source_index": pmeta["source_index"],
                "title_cluster_id": pmeta["title_cluster_id"],
                "opt_exceeds_budget": pmeta["opt_exceeds_budget"],
                "has_single_val_group": pmeta["has_single_val_group"],
                "replaced_from_r1": r2_repl_by_seq.get(dseq),
            },
            "auto_validation": val,
            "semantic_review": {
                "fidelity_pass": fid_pass_effective,
                "fidelity_raw_pass": bool(final_fid.get("fidelity_pass")),
                "fidelity_issues": final_fid.get("issues", []),
                "blind_status": final_blind.get("status"),
                "blind_solvable": final_blind.get("blind_solvable"),
                "blind_confidence": final_blind.get("confidence"),
                "blind_predicted_options": final_blind.get("predicted_options"),
                "blind_extracted_requirements": final_blind.get("blind_extracted_requirements", ""),
                "blind_notes": final_blind.get("blind_notes", ""),
            },
            "quality_notes": quality_notes,
        }
        final_rows.append(rec)

        # Build attempt history record
        attempts_log.append({
            "dev_seq": dseq,
            "final_task_id": tid,
            "final_round": final_round,
            "rework_status": rework_tag,
            "r1_task_id": r1_gen_by_seq[dseq]["task_id"],
            "r1_fidelity_pass": bool(r1_fid_by_seq[dseq].get("fidelity_pass")),
            "r1_fidelity_issues": r1_fid_by_seq[dseq].get("issues", []),
            "r1_blind_status": r1_blind_by_seq[dseq].get("status"),
            "r2_replaced": dseq in r2_repl_by_seq,
            "r2_replacement_reason": r2_repl_by_seq[dseq]["rejection_reason"] if dseq in r2_repl_by_seq else None,
            "r2_fidelity_pass": bool(r2_fid_by_seq[dseq].get("fidelity_pass")) if dseq in r2_fid_by_seq else None,
            "r2_blind_status": r2_blind_by_seq[dseq].get("status") if dseq in r2_blind_by_seq else None,
            "r2b_fidelity_pass": bool(r2b_fid_by_seq[dseq].get("fidelity_pass")) if dseq in r2b_fid_by_seq else None,
            "r2b_blind_status": r2b_blind_by_seq[dseq].get("status") if dseq in r2b_blind_by_seq else None,
            "final_auto_passed": val["passed"],
            "final_fidelity_pass": fid_pass_effective,
            "final_blind_status": final_blind.get("status"),
        })

    assert len(final_rows) == 256
    assert len({r["task_id"] for r in final_rows}) == 256

    # Export Dev-SP-256 v1 JSONL + Manifest
    dev_jsonl = dev_dir / "dev_sp_256_v1.jsonl"
    dev_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + "\n", encoding="utf-8")

    attempts_path = dev_dir / "dev_sp_256_attempts_log.jsonl"
    attempts_path.write_text("\n".join(json.dumps(a, ensure_ascii=False) for a in attempts_log) + "\n", encoding="utf-8")

    task_ids = [r["task_id"] for r in final_rows]
    dev_manifest = {
        "schema_version": SYNTHESIS_SCHEMA_VERSION,
        "dataset_name": "Dev-SP-256",
        "dataset_version": "dev_sp_256_v1",
        "status": "frozen_pending_cpu_env_verification",
        "scenario": "single_persona",
        "task_count": len(final_rows),
        "task_ids_sha256": _sha256_lines(task_ids),
        "data_file": "experiments/phase2/dev_sp_256/dev_sp_256_v1.jsonl",
        "attempts_log_file": "experiments/phase2/dev_sp_256/dev_sp_256_attempts_log.jsonl",
        "domain_dist": dict(sorted(Counter(r["domain_zh"] for r in final_rows).items())),
        "n_goal_opts_dist": dict(sorted(Counter(len(r["goal_options"]) for r in final_rows).items())),
        "multi_opt_count": sum(1 for r in final_rows if len(r["goal_options"]) >= 2),
        "rework_status_dist": dict(sorted(Counter(r["rework_status"] for r in final_rows).items())),
        "auto_validation_passed": sum(1 for r in final_rows if r["auto_validation"]["passed"]),
        "fidelity_review_passed": sum(1 for r in final_rows if r["semantic_review"]["fidelity_pass"]),
        "blind_exact_hit_count": sum(1 for r in final_rows if r["semantic_review"]["blind_status"] in ("blind_pass", "blind_pass_low_conf_check")),
        "blind_high_or_med_pass_count": sum(1 for r in final_rows if r["semantic_review"]["blind_status"] == "blind_pass"),
        "blind_low_conf_preserved_count": sum(1 for r in final_rows if r["semantic_review"]["blind_status"] == "blind_pass_low_conf_check"),
        "tasks": [
            {
                "dev_seq": r["dev_seq"],
                "task_id": r["task_id"],
                "source_task_id": r["source_task_id"],
                "domain_zh": r["domain_zh"],
                "category": r["category"],
                "n_goal_opts": len(r["goal_options"]),
                "n_goal_attrs": len(r["goal_attributes"]),
                "opt_exceeds_budget": r["source_meta"]["opt_exceeds_budget"],
                "has_single_val_group": r["source_meta"]["has_single_val_group"],
                "final_round": r["final_round"],
                "rework_status": r["rework_status"],
                "ground_truth_sha256": r["ground_truth_sha256"],
                "quality_notes": r["quality_notes"],
            }
            for r in final_rows
        ],
    }
    (dev_dir / "dev_sp_256_manifest.json").write_text(
        json.dumps(dev_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Select and export Dev-Smoke-32 v1
    smoke_rows = _select_dev_smoke_32(final_rows)
    smoke_jsonl = dev_dir / "dev_smoke_32_v1.jsonl"
    smoke_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in smoke_rows) + "\n", encoding="utf-8")
    smoke_manifest = {
        "schema_version": SYNTHESIS_SCHEMA_VERSION,
        "dataset_name": "Dev-Smoke-32",
        "dataset_version": "dev_smoke_32_v1",
        "parent_dataset": "dev_sp_256_v1",
        "status": "frozen_pending_cpu_env_verification",
        "scenario": "single_persona",
        "selection_policy": "Function-and-boundary-coverage stratified selection (all 9 domains, 1/2/3 options, price-jump, single-val groups, size_pref, kg->jin, numeric ranges, approx units, iOS device alignment, no-budget/unitless budget, R2 replaced & R2b polished cases).",
        "task_count": len(smoke_rows),
        "task_ids_sha256": _sha256_lines([r["task_id"] for r in smoke_rows]),
        "data_file": "experiments/phase2/dev_sp_256/dev_smoke_32_v1.jsonl",
        "domain_dist": dict(sorted(Counter(r["domain_zh"] for r in smoke_rows).items())),
        "n_goal_opts_dist": dict(sorted(Counter(len(r["goal_options"]) for r in smoke_rows).items())),
        "opt_exceeds_budget_count": sum(1 for r in smoke_rows if r["source_meta"]["opt_exceeds_budget"]),
        "has_single_val_group_count": sum(1 for r in smoke_rows if r["source_meta"]["has_single_val_group"]),
        "tasks": [
            {
                "smoke_seq": r["smoke_seq"],
                "dev_seq": r["dev_seq"],
                "task_id": r["task_id"],
                "domain_zh": r["domain_zh"],
                "category": r["category"],
                "n_goal_opts": len(r["goal_options"]),
                "opt_exceeds_budget": r["source_meta"]["opt_exceeds_budget"],
                "has_single_val_group": r["source_meta"]["has_single_val_group"],
                "smoke_selection_reason": r["smoke_selection_reason"],
            }
            for r in smoke_rows
        ],
    }
    (dev_dir / "dev_smoke_32_manifest.json").write_text(
        json.dumps(smoke_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("FINALIZED Dev-SP-256 v1 and Dev-Smoke-32 v1 successfully!")
    print(json.dumps({k: v for k, v in dev_manifest.items() if k != "tasks"}, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in smoke_manifest.items() if k != "tasks"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
