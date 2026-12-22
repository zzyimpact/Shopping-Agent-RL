#!/usr/bin/env python3
"""WP-A4d.9: Verify Fail-Closed Guardrails, Partition Isolation, Secret Scan, and Build Dual Delivery ZIPs."""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import hashlib
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
WS_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from training.sft_v2_data import load_sft_v2_selection_view

A4D_DIR = REPO_ROOT / "experiments/phase2/stage_a4d"

SECRET_RE = re.compile(
    r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_\-]{16,}|sk-ant-[A-Za-z0-9_\-]{16,}"
    r"|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_guardrails_and_isolation() -> dict[str, object]:
    draft_pool = A4D_DIR / "candidate_views/master_pool_a4d_surgical_clean_draft.jsonl"
    draft_man = A4D_DIR / "candidate_views/selection_manifest_view_a4d_surgical_clean_248_draft.json"

    # 1. Fail-closed check: require_formal_approval=True MUST block draft manifest!
    blocked_as_expected = False
    block_msg = ""
    try:
        load_sft_v2_selection_view(
            master_pool_jsonl=draft_pool,
            selection_manifest_json=draft_man,
            require_formal_approval=True,
        )
    except ValueError as exc:
        blocked_as_expected = True
        block_msg = str(exc)
    if not blocked_as_expected:
        raise AssertionError("FAIL-CLOSED VIOLATION: draft candidate manifest did not block require_formal_approval=True!")

    # 2. Dry-run read with require_formal_approval=False must load 248 clean tasks with 0 governance violations
    exs, gov = load_sft_v2_selection_view(
        master_pool_jsonl=draft_pool,
        selection_manifest_json=draft_man,
        require_formal_approval=False,
    )
    assert len(exs) == 248 and gov["violation_count"] == 0

    # 3. Partition isolation check against Dev-SP-256, Milestone-TEST-1343, Fresh Holdout, and Heldout-19
    cand_tids = {e.task_id for e in exs}
    heldout19_tids = {
        json.loads(line)["task_id"]
        for line in (REPO_ROOT / "experiments/phase2/stage_a4a/data/diagnostic_heldout_train_side_records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    }
    import csv
    forbidden_roles = {"dev_diagnostic", "milestone_test", "fresh_holdout"}
    forbidden_tids: dict[str, set[str]] = {k: set() for k in forbidden_roles}
    with gzip.open(REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz", "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            role = row.get("governance_role", "")
            if role in forbidden_roles:
                forbidden_tids[role].add(str(row["task_id"]))

    overlaps = {
        "heldout_19_overlap": len(cand_tids & heldout19_tids),
        "dev_sp_256_overlap": len(cand_tids & forbidden_tids["dev_diagnostic"]),
        "milestone_test_1343_overlap": len(cand_tids & forbidden_tids["milestone_test"]),
        "fresh_holdout_overlap": len(cand_tids & forbidden_tids["fresh_holdout"]),
    }
    if any(v != 0 for v in overlaps.values()):
        raise AssertionError(f"Partition isolation failure: {overlaps}")

    return {
        "fail_closed_draft_block_verified": True,
        "fail_closed_error_message": block_msg,
        "candidate_unique_tasks": len(cand_tids),
        "governance_violation_count": gov["violation_count"],
        "partition_overlaps": overlaps,
    }


def build_and_verify_zip(zip_path: Path, rel_paths: list[str]) -> dict[str, object]:
    unique_rels = list(dict.fromkeys(rel_paths))
    secret_hits = 0
    for rel in unique_rels:
        abs_p = REPO_ROOT / rel
        if not abs_p.is_file():
            raise FileNotFoundError(f"Missing required archive member: {abs_p}")
        if abs_p.suffix.lower() in {".md", ".json", ".jsonl", ".csv", ".py", ".svg"}:
            txt = abs_p.read_text(encoding="utf-8", errors="replace")
            hits = SECRET_RE.findall(txt)
            if hits:
                raise AssertionError(f"Secret pattern detected in {rel}: {hits[:2]}")

    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in unique_rels:
            zf.write(REPO_ROOT / rel, arcname=rel)

    # 1. CRC testzip check
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise AssertionError(f"CRC failure in {zip_path.name} on member {bad_member}")
        names_in_zip = zf.namelist()
        if names_in_zip != unique_rels:
            raise AssertionError(f"Archive member list mismatch in {zip_path.name}")

    # 2. Full extraction & byte-exact SHA-256 verification
    member_hashes: dict[str, dict[str, object]] = {}
    with tempfile.TemporaryDirectory(prefix="verify_a4d_zip_") as tmpd:
        tmp_root = Path(tmpd)
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            zf.extractall(tmp_root)
        for rel in unique_rels:
            orig_p = REPO_ROOT / rel
            ext_p = tmp_root / rel
            if not ext_p.is_file():
                raise AssertionError(f"Extracted file missing: {rel}")
            h_orig = sha256_file(orig_p)
            h_ext = sha256_file(ext_p)
            sz_orig = orig_p.stat().st_size
            sz_ext = ext_p.stat().st_size
            if h_orig != h_ext or sz_orig != sz_ext:
                raise AssertionError(f"SHA256/size mismatch after extraction for {rel}")
            member_hashes[rel] = {"size_bytes": sz_orig, "sha256": h_orig}

    return {
        "zip_path": str(zip_path),
        "size_bytes": zip_path.stat().st_size,
        "sha256": sha256_file(zip_path),
        "file_count": len(unique_rels),
        "crc_testzip": "PASS",
        "full_extract_sha256_verify": "PASS",
        "secret_scan_hits": secret_hits,
        "members": member_hashes,
    }


def main() -> int:
    guard_report = verify_guardrails_and_isolation()

    review_members = [
        "docs/phase2/STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md",
        "experiments/phase2/stage_a4d/STAGE_A4D_PI_DECISION_MEMO.md",
        "docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md",
        "docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md",
        "STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md",
        "experiments/phase2/stage_a_retrospective/STAGE_A_NEXT_STEP_ROADMAP_MEMO.md",
        "experiments/phase2/stage_a_retrospective/evidence_index.md",
        "experiments/phase2/stage_a_retrospective/evidence_index.json",
        "docs/phase2/README.md",
        "collab/phase2/STATUS.md",
        "experiments/phase2/stage_a4d/README.md",
        "experiments/phase2/stage_a4d/contracts/A4D_TRAINING_EXPERIMENT_CONTRACT_DRAFT.json",
        "experiments/phase2/stage_a4d/contracts/A4D_EVALUATION_AND_STOPPING_CONTRACT_DRAFT.json",
        "experiments/phase2/stage_a4d/candidate_views/candidate_views_comparison.json",
        "experiments/phase2/stage_a4d/conditional_state_audit/conditional_9states_coverage_summary.csv",
        "experiments/phase2/stage_a4d/training_dose_and_budget/low_dose_schedule_comparison.csv",
        "experiments/phase2/stage_a4d/training_dose_and_budget/colab_l4_resource_budget.json",
        "experiments/phase2/stage_a4d/errata_and_cross_review/purchase_and_reach_funnel.csv",
        "experiments/phase2/stage_a4d/figures/fig01_a4d_conditional_states_and_item1_prior.png",
        "experiments/phase2/stage_a4d/figures/fig01_a4d_conditional_states_and_item1_prior.svg",
        "experiments/phase2/stage_a4d/figures/fig01_a4d_conditional_states_and_item1_prior.pdf",
        "experiments/phase2/stage_a4d/figures/fig02_a4d_low_dose_schedule_and_dose_gap.png",
        "experiments/phase2/stage_a4d/figures/fig02_a4d_low_dose_schedule_and_dose_gap.svg",
        "experiments/phase2/stage_a4d/figures/fig02_a4d_low_dose_schedule_and_dose_gap.pdf",
    ]

    evidence_members = [
        "experiments/phase2/stage_a4d/README.md",
        "experiments/phase2/stage_a4d/evidence_citations_index.json",
        "experiments/phase2/stage_a4d/scripts/01_verify_retrospective_errata_and_cross_review.py",
        "experiments/phase2/stage_a4d/scripts/02_audit_conditional_states_and_candidate_views.py",
        "experiments/phase2/stage_a4d/scripts/03_derive_low_dose_sft_configs_and_budget.py",
        "experiments/phase2/stage_a4d/scripts/04_generate_a4d_figures.py",
        "experiments/phase2/stage_a4d/scripts/05_build_and_verify_a4d_delivery_zips.py",
        "experiments/phase2/stage_a4d/errata_and_cross_review/wp_a4d_1_verification_results.json",
        "experiments/phase2/stage_a4d/errata_and_cross_review/purchase_and_reach_funnel.csv",
        "experiments/phase2/stage_a4d/conditional_state_audit/conditional_9states_coverage_audit.json",
        "experiments/phase2/stage_a4d/conditional_state_audit/conditional_9states_coverage_summary.csv",
        "experiments/phase2/stage_a4d/candidate_views/candidate_views_comparison.json",
        "experiments/phase2/stage_a4d/candidate_views/dry_run_3templates_verification.json",
        "experiments/phase2/stage_a4d/candidate_views/surgical_mask_revision_ledger.json",
        "experiments/phase2/stage_a4d/candidate_views/selection_manifest_view_a4d_surgical_clean_248_draft.json",
        "experiments/phase2/stage_a4d/candidate_views/master_pool_a4d_surgical_clean_draft.jsonl",
        "experiments/phase2/stage_a4d/training_dose_and_budget/low_dose_schedule_comparison.json",
        "experiments/phase2/stage_a4d/training_dose_and_budget/low_dose_schedule_comparison.csv",
        "experiments/phase2/stage_a4d/training_dose_and_budget/colab_l4_resource_budget.json",
        "experiments/phase2/stage_a4d/contracts/A4D_TRAINING_EXPERIMENT_CONTRACT_DRAFT.json",
        "experiments/phase2/stage_a4d/contracts/A4D_EVALUATION_AND_STOPPING_CONTRACT_DRAFT.json",
        "experiments/phase2/stage_a_retrospective/evidence_index.json",
    ]

    rev_zip_info = build_and_verify_zip(WS_ROOT / "Phase2-StageA4d-Design-Review.zip", review_members)
    evi_zip_info = build_and_verify_zip(WS_ROOT / "Phase2-StageA4d-Design-Evidence.zip", evidence_members)

    manifest = {
        "schema_version": "stage_a4d_delivery_zips_manifest_v1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "guardrail_and_isolation_checks": guard_report,
        "design_review_zip": rev_zip_info,
        "design_evidence_zip": evi_zip_info,
    }
    (A4D_DIR / "DELIVERY_ZIPS_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("WP-A4d.9 verification & dual ZIP packaging PASSED!")
    print(f"  Review ZIP  : {rev_zip_info['zip_path']} ({rev_zip_info['file_count']} files, {rev_zip_info['size_bytes']} B, sha256={rev_zip_info['sha256']})")
    print(f"  Evidence ZIP: {evi_zip_info['zip_path']} ({evi_zip_info['file_count']} files, {evi_zip_info['size_bytes']} B, sha256={evi_zip_info['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
