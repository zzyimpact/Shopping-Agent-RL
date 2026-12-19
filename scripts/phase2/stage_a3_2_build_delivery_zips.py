#!/usr/bin/env python3
"""Stage A3.2 Mandatory Dual Delivery ZIP Builder & Verifier:
  1. /Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA3.2-Review.zip
  2. /Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA3.2-Native-Traces.zip

Performs:
  - Strict exclusion of model weights, credentials, keys, and unrelated large assets.
  - Zip CRC test (`testzip()`), full extraction verification, and full regex secret scan.
  - Emits exact absolute paths, filenames, byte sizes, file counts, and SHA-256 checksums.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable

REPO = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
ROOT = REPO.parent
STAGE_DIR = REPO / "experiments/phase2/stage_a3_2"
RUNS_DIR = ROOT / "phase2-stage-a3_2-runs"

REVIEW_ZIP = ROOT / "Phase2-StageA3.2-Review.zip"
NATIVE_ZIP = ROOT / "Phase2-StageA3.2-Native-Traces.zip"

FORBIDDEN_EXTS = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".npz", ".env"}
SECRET_RE = re.compile(
    r"(?:hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|ghp_[A-Za-z0-9]{30,})"
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files(items: list[tuple[Path, str]]) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    seen_arc: set[str] = set()
    for src, arc_prefix in items:
        if not src.exists():
            raise FileNotFoundError(f"Missing required delivery artifact: {src}")
        if src.is_file():
            if src.suffix.lower() in FORBIDDEN_EXTS:
                raise RuntimeError(f"Forbidden extension in ZIP: {src}")
            if arc_prefix not in seen_arc:
                seen_arc.add(arc_prefix)
                out.append((src, arc_prefix))
        else:
            for p in sorted(src.rglob("*")):
                if not p.is_file():
                    continue
                if p.name in (".DS_Store",) or "__pycache__" in p.parts:
                    continue
                if p.suffix.lower() in FORBIDDEN_EXTS:
                    raise RuntimeError(f"Forbidden extension in ZIP: {p}")
                arc = str(Path(arc_prefix) / p.relative_to(src))
                if arc not in seen_arc:
                    seen_arc.add(arc)
                    out.append((p, arc))
    return out


def build_and_verify_zip(zip_path: Path, entries: list[tuple[Path, str]]) -> dict:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in entries:
            zf.write(src, arcname=arc)

    # 1. CRC check
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC failure in {zip_path}: {bad}")
        names = zf.namelist()

    # 2. Full extraction + secret scan
    secret_hits = []
    extracted_count = 0
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tdir)
        for p in tdir.rglob("*"):
            if not p.is_file():
                continue
            extracted_count += 1
            if p.suffix.lower() in FORBIDDEN_EXTS:
                raise RuntimeError(f"Forbidden file extracted: {p}")
            if p.suffix.lower() in (".json", ".jsonl", ".md", ".py", ".txt", ".yaml", ".yml", ".csv"):
                txt = p.read_text(encoding="utf-8", errors="ignore")
                m = SECRET_RE.search(txt)
                if m:
                    secret_hits.append((str(p.relative_to(tdir)), m.group(0)[:12] + "..."))

    if extracted_count != len(names):
        raise RuntimeError(f"Extraction count mismatch: {extracted_count} vs {len(names)}")
    if secret_hits:
        raise RuntimeError(f"Secret scan failed on {zip_path}: {secret_hits[:5]}")

    size_bytes = zip_path.stat().st_size
    return {
        "absolute_path": str(zip_path.resolve()),
        "filename": zip_path.name,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / (1024 * 1024), 3),
        "file_count": len(names),
        "crc_ok": True,
        "full_extract_verified": True,
        "secret_hits": 0,
        "sha256": sha256_file(zip_path),
    }


def main() -> None:
    review_items: list[tuple[Path, str]] = [
        (REPO / "docs/phase2/STAGE_A3_2_APPROVED_PRODUCTION_PLAN.md", "docs/phase2/STAGE_A3_2_APPROVED_PRODUCTION_PLAN.md"),
        (REPO / "docs/phase2/STAGE_A3_2_PRODUCTION_REPORT.md", "docs/phase2/STAGE_A3_2_PRODUCTION_REPORT.md"),
        (REPO / "docs/phase2/STAGE_A3_2_AND_A4B_RESEARCH_DESIGN_PROPOSAL.md", "docs/phase2/STAGE_A3_2_AND_A4B_RESEARCH_DESIGN_PROPOSAL.md"),
        (REPO / "docs/phase2/STAGE_A_IMPROVED_SFT_PLAN.md", "docs/phase2/STAGE_A_IMPROVED_SFT_PLAN.md"),
        (REPO / "docs/phase2/README.md", "docs/phase2/README.md"),
        (REPO / "collab/phase2/STATUS.md", "collab/phase2/STATUS.md"),
        (STAGE_DIR / "README.md", "experiments/phase2/stage_a3_2/README.md"),
        (STAGE_DIR / "PRODUCTION_CONTRACT.json", "experiments/phase2/stage_a3_2/PRODUCTION_CONTRACT.json"),
        (STAGE_DIR / "A4B_EXPERIMENT_CONTRACT_DRAFT.json", "experiments/phase2/stage_a3_2/A4B_EXPERIMENT_CONTRACT_DRAFT.json"),
        (STAGE_DIR / "A3_2_REVIEW_GATE_DECISION_MEMO.md", "experiments/phase2/stage_a3_2/A3_2_REVIEW_GATE_DECISION_MEMO.md"),
        (STAGE_DIR / "wp0_prep/wp0_audit_and_revised_forecast.json", "experiments/phase2/stage_a3_2/wp0_prep/wp0_audit_and_revised_forecast.json"),
        (STAGE_DIR / "wp1_rollout_analysis_primary_360.json", "experiments/phase2/stage_a3_2/wp1_rollout_analysis_primary_360.json"),
        (STAGE_DIR / "wp1_rollout_analysis_all_450.json", "experiments/phase2/stage_a3_2/wp1_rollout_analysis_all_450.json"),
        (STAGE_DIR / "wp2_prereview_all_450.json", "experiments/phase2/stage_a3_2/wp2_prereview_all_450.json"),
        (STAGE_DIR / "wp2_manifest/production_manifest_130.json", "experiments/phase2/stage_a3_2/wp2_manifest/production_manifest_130.json"),
        (STAGE_DIR / "wp2_manifest/exact_replay_verification_130.json", "experiments/phase2/stage_a3_2/wp2_manifest/exact_replay_verification_130.json"),
        (STAGE_DIR / "wp2_manifest/candidate_exclusion_and_reserve_ledger.json", "experiments/phase2/stage_a3_2/wp2_manifest/candidate_exclusion_and_reserve_ledger.json"),
        (STAGE_DIR / "wp4_batch0/batch0_calibration_report.json", "experiments/phase2/stage_a3_2/wp4_batch0/batch0_calibration_report.json"),
        (STAGE_DIR / "wp4_batch0/batch0_telemetry_and_isolation.json", "experiments/phase2/stage_a3_2/wp4_batch0/batch0_telemetry_and_isolation.json"),
        (STAGE_DIR / "wp4_batch1/batch1_telemetry_and_isolation.json", "experiments/phase2/stage_a3_2/wp4_batch1/batch1_telemetry_and_isolation.json"),
        (STAGE_DIR / "wp4_batch2/batch2_telemetry_and_isolation.json", "experiments/phase2/stage_a3_2/wp4_batch2/batch2_telemetry_and_isolation.json"),
        (STAGE_DIR / "wp4_teacher_attempts_and_verdicts_130.json", "experiments/phase2/stage_a3_2/wp4_teacher_attempts_and_verdicts_130.json"),
        (STAGE_DIR / "wp4_turn_mask_ledger.json", "experiments/phase2/stage_a3_2/wp4_turn_mask_ledger.json"),
        (STAGE_DIR / "wp5_consistency_reaudit/consistency_reaudit_16_report.json", "experiments/phase2/stage_a3_2/wp5_consistency_reaudit/consistency_reaudit_16_report.json"),
        (STAGE_DIR / "wp5_subagent_isolation_and_transcript_index.json", "experiments/phase2/stage_a3_2/wp5_subagent_isolation_and_transcript_index.json"),
        (STAGE_DIR / "wp6_scarce_hist/hist_30_replay_summary.json", "experiments/phase2/stage_a3_2/wp6_scarce_hist/hist_30_replay_summary.json"),
        (STAGE_DIR / "wp6_scarce_hist/scarce_hist_20_selection_ledger.json", "experiments/phase2/stage_a3_2/wp6_scarce_hist/scarce_hist_20_selection_ledger.json"),
        (STAGE_DIR / "sft_v2_master_pool/selection_manifest_view_a4b_primary.json", "experiments/phase2/stage_a3_2/sft_v2_master_pool/selection_manifest_view_a4b_primary.json"),
        (STAGE_DIR / "wp8_action_taxonomy_comparison.json", "experiments/phase2/stage_a3_2/wp8_action_taxonomy_comparison.json"),
        (STAGE_DIR / "dry_runs", "experiments/phase2/stage_a3_2/dry_runs"),
        # Necessary code & tests
        (REPO / "src/training/sft_v2.py", "src/training/sft_v2.py"),
        (REPO / "src/analysis/sft_v2_action_taxonomy.py", "src/analysis/sft_v2_action_taxonomy.py"),
        (REPO / "scripts/phase2/train_sft_v2.py", "scripts/phase2/train_sft_v2.py"),
        (REPO / "tests/phase2/test_stage_a3_2_wp0_tooling.py", "tests/phase2/test_stage_a3_2_wp0_tooling.py"),
    ]
    for sp in sorted((REPO / "scripts/phase2").glob("stage_a3_2_*.py")):
        review_items.append((sp, f"scripts/phase2/{sp.name}"))

    native_items: list[tuple[Path, str]] = [
        # All 450 student rollouts (Primary-360 + Reserve-90)
        (RUNS_DIR / "e1_primary_360", "native_student_rollouts/e1_primary_360"),
        (RUNS_DIR / "e1_reserve_90", "native_student_rollouts/e1_reserve_90"),
        # All 130 Teacher sessions, obs bundles, and alpha exec outputs
        (RUNS_DIR / "teacher_sessions", "native_teacher_execution/teacher_sessions"),
        (RUNS_DIR / "teacher_obs", "native_teacher_execution/teacher_obs"),
        (RUNS_DIR / "alpha_exec_batch0.json", "native_teacher_execution/alpha_exec_batch0.json"),
        (RUNS_DIR / "alpha_exec_batch1.json", "native_teacher_execution/alpha_exec_batch1.json"),
        (RUNS_DIR / "alpha_exec_batch2.json", "native_teacher_execution/alpha_exec_batch2.json"),
        # Complete stage_a3_2 structured evidence, manifests, decision views, blind batches, verdicts, hist-30, master pool & dry-runs
        (STAGE_DIR, "experiments/phase2/stage_a3_2"),
    ]

    review_entries = collect_files(review_items)
    native_entries = collect_files(native_items)

    res_review = build_and_verify_zip(REVIEW_ZIP, review_entries)
    res_native = build_and_verify_zip(NATIVE_ZIP, native_entries)

    summary = {
        "schema_version": "stage-a3_2-delivery-zips-manifest-v1",
        "review_zip": res_review,
        "native_traces_zip": res_native,
    }
    (STAGE_DIR / "delivery_zips_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
