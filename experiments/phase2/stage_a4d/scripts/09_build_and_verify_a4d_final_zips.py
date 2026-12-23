#!/usr/bin/env python3
"""WP-A4d.7: Build, Secret-Scan, CRC-Test, Extract-Verify, and SHA-256 Certify
the two Stage A4d Final Closeout Delivery ZIP Archives:
  1. /Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4d-Review.zip
  2. /Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4d-Native-Traces.zip

Writes verified manifest to:
  experiments/phase2/stage_a4d/DELIVERY_ZIPS_MANIFEST_FINAL.json
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

WS_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl")
REPO_ROOT = WS_ROOT / "Shopping-Agent-RL"
RUNS_DIR = WS_ROOT / "phase2-stage-a4d-runs"

REVIEW_ZIP = WS_ROOT / "Phase2-StageA4d-Review.zip"
TRACES_ZIP = WS_ROOT / "Phase2-StageA4d-Native-Traces.zip"
MANIFEST_OUT = REPO_ROOT / "experiments/phase2/stage_a4d/DELIVERY_ZIPS_MANIFEST_FINAL.json"

SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_file_for_secrets(path: Path) -> list[str]:
    if path.suffix.lower() in {".png", ".pdf", ".gz", ".zip", ".safetensors", ".pt", ".bin"}:
        return []
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    hits = []
    for pat in SECRET_PATTERNS:
        if pat.search(txt):
            hits.append(f"{path}: matched {pat.pattern}")
    return hits


def collect_review_entries() -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []

    def add(src: Path, arc: str | None = None) -> None:
        assert src.is_file(), f"Missing review file: {src}"
        rel = arc or str(src.relative_to(REPO_ROOT))
        entries.append((src, rel))

    # Core closeout reports & decision memos
    for rel in [
        "docs/phase2/STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md",
        "docs/phase2/STAGE_A_FINAL_RESEARCH_SUMMARY.md",
        "docs/phase2/STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md",
        "docs/phase2/STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md",
        "docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md",
        "docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md",
        "docs/phase2/README.md",
        "STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md",
        "experiments/phase2/stage_a_retrospective/STAGE_A_NEXT_STEP_ROADMAP_MEMO.md",
        "experiments/phase2/stage_a4d/STAGE_A_CLOSEOUT_AND_STAGE_C_INIT_DECISION_MEMO.md",
        "experiments/phase2/stage_a4d/STAGE_A4D_PI_DECISION_MEMO.md",
        "experiments/phase2/stage_a4d/README.md",
        "experiments/phase2/stage_a4d/evidence_citations_index.json",
        "collab/phase2/STATUS.md",
        "collab/HANDOFF.md",
        # Formal & preserved draft contracts
        "experiments/phase2/stage_a4d/contracts/A4D_APPROVED_TRAINING_CONTRACT.json",
        "experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json",
        "experiments/phase2/stage_a4d/contracts/A4D_TRAINING_EXPERIMENT_CONTRACT_DRAFT.json",
        "experiments/phase2/stage_a4d/contracts/A4D_EVALUATION_AND_STOPPING_CONTRACT_DRAFT.json",
        # Quality audit ledger & data dry-run summaries
        "experiments/phase2/stage_a4d/data/a4d_final_data_quality_audit_ledger.json",
        "experiments/phase2/stage_a4d/data/selection_manifest_view_a4d_surgical_clean_248_rev1.json",
        "experiments/phase2/stage_a4d/data/view_a4d_surgical_clean_248_rev1_dry_run_3templates.json",
        "experiments/phase2/stage_a4d/data/official_cli_dry_run_empty_think/sft_v2_preflight_report.json",
        # Training & persistence & NLL summaries
        "experiments/phase2/stage_a4d/training/a4d_final/sft_v2_train_summary.json",
        "experiments/phase2/stage_a4d/training/a4d_final/resolved_runtime_config.json",
        "experiments/phase2/stage_a4d/training/a4d_final/persistence_verification.json",
        "experiments/phase2/stage_a4d/training/a4d_final/provenance_binding.json",
        "experiments/phase2/stage_a4d/training/a4d_final/nll_a4d_final.json",
        "experiments/phase2/stage_a4d/training/a4d_step031/provenance_binding.json",
        "experiments/phase2/stage_a4d/training/a4d_step031/mlx_conversion_identity.json",
        # Structured evaluation & verdict outputs
        "experiments/phase2/stage_a4d/analysis/stage_a4d_verdict.json",
        "experiments/phase2/stage_a4d/analysis/stage_a4d_full_analysis.json",
        "experiments/phase2/stage_a4d/analysis/unified_capability_matrix_8models_13runs.csv",
    ]:
        add(REPO_ROOT / rel)

    # All Stage A4d figures + interactive HTML explorer
    fig_dir = REPO_ROOT / "experiments/phase2/stage_a4d/figures"
    for fp in sorted(fig_dir.iterdir()):
        if fp.is_file() and fp.suffix.lower() in {".png", ".svg", ".html"}:
            add(fp)

    # Eval summaries & thermal summaries (small JSONs useful directly in Review)
    for sched in (
        "dev256_sched1_a4d_final",
        "dev256_sched2_a4d_final",
        "dev256_sched1_a4d_step031",
        "dev256_sched2_a4d_step031",
    ):
        for fn in ("summary.json", "eval_identity.json", "thermal_rest_summary.json"):
            add(RUNS_DIR / sched / "eval" / fn, f"eval_summaries/{sched}/{fn}")

    return entries


def collect_native_traces_entries() -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []

    def add(src: Path, arc: str) -> None:
        assert src.is_file(), f"Missing native trace file: {src}"
        entries.append((src, arc))

    # 1. All new dual-seed native evaluation traces, logs, configs & thermal logs (A4d-Final + A4d-Step31 = 1,024 traj)
    for sched in (
        "dev256_sched1_a4d_final",
        "dev256_sched2_a4d_final",
        "dev256_sched1_a4d_step031",
        "dev256_sched2_a4d_step031",
    ):
        base = RUNS_DIR / sched
        for fp in sorted(base.rglob("*")):
            if fp.is_file():
                add(fp, f"native_eval/{sched}/{fp.relative_to(base)}")
        eval_log = RUNS_DIR / f"{sched}_eval.log"
        if eval_log.is_file():
            add(eval_log, f"native_eval/{eval_log.name}")

    for extra_log in (
        "shopsim_v22_56118.log",
        "shopsim_v22_step031_56118.log",
        "a4d_cpu_smoke.log",
        "a4d_formal_train.log",
        "hf_inputs_manifest.json",
    ):
        p = RUNS_DIR / extra_log
        if p.is_file():
            add(p, f"runtime_logs/{extra_log}")

    # 2. Complete training provenance, optimizer steps, NLL & persistence files
    for sub in ("a4d_final", "a4d_step031"):
        tr_dir = REPO_ROOT / f"experiments/phase2/stage_a4d/training/{sub}"
        if tr_dir.is_dir():
            for fp in sorted(tr_dir.rglob("*")):
                if fp.is_file():
                    add(fp, f"training_provenance/{sub}/{fp.relative_to(tr_dir)}")

    # 3. Final frozen training dataset, manifests, audit ledger & dry-run reports
    data_dir = REPO_ROOT / "experiments/phase2/stage_a4d/data"
    for fp in sorted(data_dir.rglob("*")):
        if fp.is_file():
            add(fp, f"frozen_training_data/{fp.relative_to(data_dir)}")

    # 4. Analysis alignment JSON + formal contracts + reproducible scripts & unit test
    for rel in [
        "experiments/phase2/stage_a4d/contracts/A4D_APPROVED_TRAINING_CONTRACT.json",
        "experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json",
        "experiments/phase2/stage_a4d/analysis/stage_a4d_verdict.json",
        "experiments/phase2/stage_a4d/analysis/stage_a4d_full_analysis.json",
        "experiments/phase2/stage_a4d/analysis/per_task_alignment_dev256_8models_13runs.json",
        "experiments/phase2/stage_a4d/analysis/unified_capability_matrix_8models_13runs.csv",
        "experiments/phase2/stage_a4d/scripts/06_build_final_approved_view_a4d_rev1.py",
        "experiments/phase2/stage_a4d/scripts/07_analyze_a4d_full_comparison.py",
        "experiments/phase2/stage_a4d/scripts/08_generate_a4d_visualizations_and_explorer.py",
        "experiments/phase2/stage_a4d/scripts/09_build_and_verify_a4d_final_zips.py",
        "scripts/phase2/colab_a4d_sft_v2_runner.py",
        "scripts/phase2/stage_a4d_pack_and_upload_inputs.py",
        "scripts/phase2/stage_a4d_pull_and_convert_mlx.py",
        "scripts/phase2/stage_a4d_convert_step031_mlx.py",
        "tests/phase2/test_stage_a4d_contracts_and_data.py",
    ]:
        add(REPO_ROOT / rel, f"reproducible_code_and_analysis/{rel}")

    return entries


def build_and_verify_zip(zip_path: Path, entries: list[tuple[Path, str]]) -> dict[str, Any]:
    # Deduplicate arc names while checking for secrets
    seen: set[str] = set()
    secret_hits: list[str] = []
    clean_entries: list[tuple[Path, str]] = []
    for src, arc in entries:
        assert arc not in seen, f"Duplicate archive member: {arc}"
        seen.add(arc)
        secret_hits.extend(scan_file_for_secrets(src))
        clean_entries.append((src, arc))
    if secret_hits:
        raise RuntimeError(f"SECRET SCAN FAILED for {zip_path.name}: {secret_hits}")

    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in clean_entries:
            zf.write(src, arcname=arc)

    # Full CRC + full temp extraction + file-count & byte verification
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"CRC failure in {zip_path}: {bad}"
        names = zf.namelist()
        assert len(names) == len(clean_entries)
        with tempfile.TemporaryDirectory(prefix="a4d_zip_verify_") as td:
            zf.extractall(td)
            td_p = Path(td)
            for src, arc in clean_entries:
                ext = td_p / arc
                assert ext.is_file(), f"Missing extracted file: {arc}"
                assert ext.stat().st_size == src.stat().st_size, f"Size mismatch on {arc}"

    size_bytes = zip_path.stat().st_size
    digest = sha256_file(zip_path)
    return {
        "zip_path": str(zip_path),
        "bytes": size_bytes,
        "mib": round(size_bytes / (1024 * 1024), 3),
        "file_count": len(clean_entries),
        "sha256": digest,
        "crc_verified": True,
        "full_extract_verified": True,
        "secret_scan_hits": 0,
        "members": [{"arcname": arc, "bytes": src.stat().st_size} for src, arc in clean_entries],
    }


def main() -> int:
    rev_entries = collect_review_entries()
    trc_entries = collect_native_traces_entries()
    rev_info = build_and_verify_zip(REVIEW_ZIP, rev_entries)
    trc_info = build_and_verify_zip(TRACES_ZIP, trc_entries)

    manifest = {
        "schema_version": "stage-a4d-final-delivery-zips-manifest-v1",
        "stage": "Phase II — Stage A4d Final Lossless Low-Dose SFT & Stage A Closeout",
        "review_zip": rev_info,
        "native_traces_zip": trc_info,
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for k in ("review_zip", "native_traces_zip"):
        info = manifest[k]
        print(
            f"[VERIFIED] {info['zip_path']} | {info['bytes']:,} bytes ({info['mib']} MiB) "
            f"| files={info['file_count']} | sha256={info['sha256']} | CRC=OK Extract=OK Secrets=0"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
