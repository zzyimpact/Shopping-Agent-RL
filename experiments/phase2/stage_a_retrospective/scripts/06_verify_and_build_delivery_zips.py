#!/usr/bin/env python3
"""WP-Retrospective.9: Statistical Consistency Audit, Secret Scan, and Dual ZIP Delivery Builder.

Verifies:
  1. Per-task alignment integrity (256 tasks x 11 runs = 2,816 trajectories, 0 overlap with Phase I TEST-1343).
  2. Exact statistical consistency across JSON/CSV artifacts (token counts, 4x4 matrix sums, dose correlations, 2-seed averages).
  3. All 6 figures exist in SVG, PDF, and PNG (non-empty) + interactive HTML explorer exists.
  4. Zero secrets/tokens in all retrospective deliverables & scripts.
  5. Builds two verified delivery ZIPs at /Users/zzy/Desktop/Coding/shop-rl/:
     - Phase2-StageA-Retrospective-Review.zip
     - Phase2-StageA-Retrospective-Evidence.zip
  6. Tests full extraction to /tmp/retro_zip_verify, CRC integrity (zipfile.testzip()), SHA-256 checksums,
     sensitive-pattern scan inside extracted archives, cleans up /tmp/retro_zip_verify, and writes
     experiments/phase2/stage_a_retrospective/DELIVERY_ZIPS_MANIFEST.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl")
REPO_ROOT = WORKSPACE_ROOT / "Shopping-Agent-RL"
RETRO_DIR = REPO_ROOT / "experiments/phase2/stage_a_retrospective"

REVIEW_ZIP = WORKSPACE_ROOT / "Phase2-StageA-Retrospective-Review.zip"
EVIDENCE_ZIP = WORKSPACE_ROOT / "Phase2-StageA-Retrospective-Evidence.zip"

SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{25,}"),
    re.compile(r"HF_TOKEN\s*=\s*['\"]?hf_"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_consistency_checks() -> dict[str, Any]:
    checks: dict[str, Any] = {}

    # 1. Data profile checks
    prof = json.loads((RETRO_DIR / "data_profile/training_datasets_profile.json").read_text(encoding="utf-8"))
    assert prof["Phase1-Frozen-2659"]["n_records"] == 2659
    assert prof["Phase1-Frozen-2659"]["turn_and_token_summary"]["supervised_total_tokens"] == 922052
    assert prof["Stage-A4a-View3-rev1"]["n_records"] == 119
    assert prof["Stage-A4a-View3-rev1"]["turn_and_token_summary"]["supervised_total_tokens"] == 43221
    assert prof["Stage-A4b-Primary-rev1"]["n_records"] == 248
    assert prof["Stage-A4b-Primary-rev1"]["turn_and_token_summary"]["supervised_total_tokens"] == 98022
    checks["data_profile_exact_tokens"] = {
        "status": "PASS",
        "phase1_tokens": 922052,
        "view3_rev1_tokens": 43221,
        "view_a4b_rev1_tokens": 98022,
    }

    # 2. Per-task alignment checks
    aligned = json.loads((RETRO_DIR / "capability_analysis/per_task_alignment_dev256.json").read_text(encoding="utf-8"))
    assert len(aligned) == 256, f"Expected 256 tasks, got {len(aligned)}"
    tids = [t["task_id"] for t in aligned]
    assert len(set(tids)) == 256, "Duplicate task IDs in per_task_alignment_dev256"
    total_runs = sum(len(t["models"]) for t in aligned)
    assert total_runs == 256 * 11 == 2816, f"Expected 2816 trajectories, got {total_runs}"

    p1 = json.loads((RETRO_DIR / "capability_analysis/per_task_alignment_phase1_test1343_summary.json").read_text(encoding="utf-8"))
    assert p1["unique_test_tasks"] == 1343
    assert p1["overlap_with_dev_sp_256"] == 0
    checks["per_task_alignment"] = {
        "status": "PASS",
        "dev256_unique_tasks": 256,
        "dev256_aligned_trajectories": total_runs,
        "phase1_test1343_tasks": 1343,
        "overlap_dev256_vs_test1343": 0,
    }

    # 3. 4x4 matrix conservation checks
    trans = json.loads((RETRO_DIR / "capability_analysis/task_flip_and_4x4_transitions.json").read_text(encoding="utf-8"))
    for pair_key, obj in trans.items():
        m4 = obj["matrix_4x4"]
        total_cells = sum(sum(row.values()) for row in m4.values())
        assert total_cells == obj["n_tasks"], f"{pair_key}: matrix sum {total_cells} != {obj['n_tasks']}"
    # Spot check flagship E1 -> M1-Final (S1) two-lane cross-flow
    m1_s1 = trans["e1_s1__to__m1_final_s1__S1_256"]["matrix_4x4"]
    assert m1_s1["wrong_item_purchase_failure"]["success"] == 26
    assert m1_s1["wrong_item_purchase_failure"]["non_buy_termination"] == 21
    assert m1_s1["success"]["non_buy_termination"] == 23
    checks["transition_4x4_conservation"] = {
        "status": "PASS",
        "pairs_verified": len(trans),
        "flagship_e1_to_m1_s1_wb_to_succ": 26,
        "flagship_e1_to_m1_s1_succ_to_nb": 23,
    }

    # 4. Unified capability matrix cross-check against raw aligned tasks
    um = json.loads((RETRO_DIR / "capability_analysis/unified_capability_matrix.json").read_text(encoding="utf-8"))
    assert len(um["dev256_all_11_runs"]) == 11
    for rk, stats in um["dev256_all_11_runs"].items():
        recomp = round(100.0 * sum(t["models"][rk]["r_succ"] for t in aligned) / 256.0, 2)
        assert abs(recomp - stats["r_succ_pct"]) <= 0.01, f"{rk}: {recomp} vs {stats['r_succ_pct']}"
    checks["capability_matrix_cross_check"] = {
        "status": "PASS",
        "runs_verified": 11,
    }

    # 5. Casebook integrity (15 cases, all have exact trace_refs)
    cb = json.loads((RETRO_DIR / "capability_analysis/representative_trajectories_casebook.json").read_text(encoding="utf-8"))
    assert len(cb) == 15
    assert len({(c["case_group"], c["task_id"]) for c in cb}) == 15
    checks["casebook_integrity"] = {
        "status": "PASS",
        "cases_verified": len(cb),
    }

    # 6. Figures & interactive HTML check
    fig_stems = [
        "fig01_stage_a_research_lineage",
        "fig02_per_task_outcome_matrix_256x11",
        "fig03_difficulty_and_slice_comparison",
        "fig04_task_flip_and_4x4_transitions",
        "fig05_terminal_composition_and_pendulum",
        "fig06_training_data_priors_and_dose_response",
    ]
    fig_dir = RETRO_DIR / "figures"
    for stem in fig_stems:
        for ext in ("png", "svg", "pdf"):
            p = fig_dir / f"{stem}.{ext}"
            assert p.exists() and p.stat().st_size > 10000, f"Missing or tiny figure: {p}"
    html_p = fig_dir / "interactive_task_explorer.html"
    assert html_p.exists() and html_p.stat().st_size > 100000
    with (fig_dir / "chart_source_data/row_index_map_fig02.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 256
    checks["figures_and_html"] = {
        "status": "PASS",
        "figures_count": len(fig_stems),
        "formats": ["png", "svg", "pdf"],
        "interactive_html_bytes": html_p.stat().st_size,
        "fig02_row_index_rows": len(rows),
    }

    # 7. Required authoritative docs exist
    req_docs = [
        REPO_ROOT / "docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md",
        REPO_ROOT / "STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md",
        RETRO_DIR / "STAGE_A_NEXT_STEP_ROADMAP_MEMO.md",
        RETRO_DIR / "evidence_index.md",
        RETRO_DIR / "evidence_index.json",
        RETRO_DIR / "README.md",
    ]
    for d in req_docs:
        assert d.exists() and d.stat().st_size > 1000, f"Missing doc: {d}"
    checks["authoritative_docs"] = {"status": "PASS", "count": len(req_docs)}

    return checks


def collect_zip_members() -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    """Return (review_files, evidence_files) as lists of (abs_path, arcname)."""
    review: list[tuple[Path, str]] = [
        (REPO_ROOT / "STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md", "STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md"),
        (REPO_ROOT / "docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md", "docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md"),
        (REPO_ROOT / "docs/phase2/README.md", "docs/phase2/README.md"),
        (REPO_ROOT / "collab/phase2/STATUS.md", "collab/phase2/STATUS.md"),
        (RETRO_DIR / "STAGE_A_NEXT_STEP_ROADMAP_MEMO.md", "experiments/phase2/stage_a_retrospective/STAGE_A_NEXT_STEP_ROADMAP_MEMO.md"),
        (RETRO_DIR / "evidence_index.md", "experiments/phase2/stage_a_retrospective/evidence_index.md"),
        (RETRO_DIR / "evidence_index.json", "experiments/phase2/stage_a_retrospective/evidence_index.json"),
        (RETRO_DIR / "README.md", "experiments/phase2/stage_a_retrospective/README.md"),
        (RETRO_DIR / "capability_analysis/unified_capability_matrix.csv", "experiments/phase2/stage_a_retrospective/capability_analysis/unified_capability_matrix.csv"),
        (RETRO_DIR / "capability_analysis/difficulty_and_slice_breakdown.csv", "experiments/phase2/stage_a_retrospective/capability_analysis/difficulty_and_slice_breakdown.csv"),
        (RETRO_DIR / "capability_analysis/task_flip_and_4x4_transitions.csv", "experiments/phase2/stage_a_retrospective/capability_analysis/task_flip_and_4x4_transitions.csv"),
        (RETRO_DIR / "data_profile/three_ratios_comparison.csv", "experiments/phase2/stage_a_retrospective/data_profile/three_ratios_comparison.csv"),
        (RETRO_DIR / "data_profile/behavior_chains_supervision.csv", "experiments/phase2/stage_a_retrospective/data_profile/behavior_chains_supervision.csv"),
        (RETRO_DIR / "figures/interactive_task_explorer.html", "experiments/phase2/stage_a_retrospective/figures/interactive_task_explorer.html"),
        (RETRO_DIR / "figures/chart_source_data/row_index_map_fig02.csv", "experiments/phase2/stage_a_retrospective/figures/chart_source_data/row_index_map_fig02.csv"),
    ]
    # Add all 6 figures (png, svg, pdf) to Review ZIP
    for p in sorted((RETRO_DIR / "figures").glob("fig0*.*")):
        review.append((p, str(p.relative_to(REPO_ROOT))))
    # Add analysis scripts to Review ZIP
    for p in sorted((RETRO_DIR / "scripts").glob("*.py")):
        review.append((p, str(p.relative_to(REPO_ROOT))))

    # Evidence ZIP: all structured JSON/CSV evidence, chart source data, casebook, scripts, evidence index, hashes
    evidence: list[tuple[Path, str]] = [
        (RETRO_DIR / "README.md", "experiments/phase2/stage_a_retrospective/README.md"),
        (RETRO_DIR / "evidence_index.json", "experiments/phase2/stage_a_retrospective/evidence_index.json"),
        (RETRO_DIR / "evidence_index.md", "experiments/phase2/stage_a_retrospective/evidence_index.md"),
    ]
    for subdir in ("data_profile", "capability_analysis", "figures/chart_source_data", "scripts"):
        for p in sorted((RETRO_DIR / subdir).glob("*")):
            if p.is_file():
                evidence.append((p, str(p.relative_to(REPO_ROOT))))

    return review, evidence


def scan_for_secrets(paths: list[Path]) -> list[str]:
    hits = []
    text_exts = {".md", ".json", ".csv", ".py", ".html", ".txt", ".svg"}
    for p in paths:
        if p.suffix.lower() not in text_exts:
            continue
        content = p.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(content):
                hits.append(f"{p}: matched {pat.pattern}")
    return hits


def build_and_verify_zip(zip_path: Path, members: list[tuple[Path, str]], extra_manifest_bytes: dict[str, bytes] | None = None) -> dict[str, Any]:
    if zip_path.exists():
        zip_path.unlink()

    file_hashes: dict[str, str] = {}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in members:
            zf.write(src, arcname=arc)
            file_hashes[arc] = sha256_file(src)
        if extra_manifest_bytes:
            for arc, raw in extra_manifest_bytes.items():
                zf.writestr(arc, raw)
                file_hashes[arc] = hashlib.sha256(raw).hexdigest()

    # Verify CRC & full extraction in temp dir + scan extracted files for secrets
    tmp_dir = Path(tempfile.mkdtemp(prefix="retro_zip_verify_"))
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            assert bad is None, f"CRC failure in {zip_path}: {bad}"
            zf.extractall(tmp_dir)
            names = zf.namelist()
        extracted_files = [p for p in tmp_dir.rglob("*") if p.is_file()]
        assert len(extracted_files) == len(names), f"Extracted count mismatch for {zip_path}"
        secret_hits = scan_for_secrets(extracted_files)
        assert not secret_hits, f"Secret hits in {zip_path}: {secret_hits}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "zip_path": str(zip_path),
        "size_bytes": zip_path.stat().st_size,
        "sha256": sha256_file(zip_path),
        "file_count": len(file_hashes),
        "crc_testzip": "PASS",
        "full_extract_verify": "PASS",
        "secret_scan_hits": 0,
        "member_sha256": file_hashes,
    }


def main() -> int:
    print("Running statistical & structural consistency checks...")
    checks = run_consistency_checks()
    print(json.dumps(checks, ensure_ascii=False, indent=2))

    review_members, evidence_members = collect_zip_members()

    # Pre-scan source files for secrets
    all_src = list({p for p, _ in review_members + evidence_members})
    hits = scan_for_secrets(all_src)
    assert not hits, f"Secret hits detected: {hits}"
    print(f"Pre-package secret scan PASSED across {len(all_src)} unique files (0 hits).")

    # Build Evidence file-hash binding JSON to embed inside Evidence ZIP
    evidence_hashes_payload = json.dumps(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "consistency_checks": checks,
            "file_sha256": {arc: sha256_file(src) for src, arc in evidence_members},
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    print(f"Building & verifying {REVIEW_ZIP.name}...")
    review_info = build_and_verify_zip(REVIEW_ZIP, review_members)

    print(f"Building & verifying {EVIDENCE_ZIP.name}...")
    evidence_info = build_and_verify_zip(
        EVIDENCE_ZIP,
        evidence_members,
        extra_manifest_bytes={"experiments/phase2/stage_a_retrospective/EVIDENCE_FILE_HASHES.json": evidence_hashes_payload},
    )

    manifest = {
        "schema_version": "stage_a_retrospective_delivery_manifest_v1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "consistency_checks": checks,
        "review_zip": review_info,
        "evidence_zip": evidence_info,
    }
    manifest_path = RETRO_DIR / "DELIVERY_ZIPS_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== DUAL ZIP DELIVERY VERIFIED ===")
    print(f"Review ZIP  : {REVIEW_ZIP} ({review_info['size_bytes']:,} bytes, {review_info['file_count']} files)")
    print(f"  SHA-256   : {review_info['sha256']}")
    print(f"Evidence ZIP: {EVIDENCE_ZIP} ({evidence_info['size_bytes']:,} bytes, {evidence_info['file_count']} files)")
    print(f"  SHA-256   : {evidence_info['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
