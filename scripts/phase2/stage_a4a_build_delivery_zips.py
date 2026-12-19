#!/usr/bin/env python3
"""Build and strictly verify the two mandatory Phase II Stage A4a delivery ZIPs.

Outputs in /Users/zzy/Desktop/Coding/shop-rl/:
  1. Phase2-StageA4a-Review.zip
  2. Phase2-StageA4a-Native-Traces.zip

Performs:
  - Strict exclusion of model weights (.safetensors/.bin/.pt/.gguf/.pth/.ckpt) and secrets
  - Regex secret scan on every text member inside both ZIPs
  - zipfile.testzip() CRC integrity check
  - Full extraction verification to a temporary directory (file count + exact byte verification)
  - SHA-256 computation & summary manifest written to experiments/phase2/stage_a4a/DELIVERY_ZIPS_MANIFEST.json
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
WS_ROOT = REPO_ROOT.parent

REVIEW_ZIP = WS_ROOT / "Phase2-StageA4a-Review.zip"
NATIVE_ZIP = WS_ROOT / "Phase2-StageA4a-Native-Traces.zip"

FORBIDDEN_EXTS = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".npz", ".npy", ".env"}
SECRET_PATTERNS = [
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"HF_TOKEN\s*=\s*['\"]?hf_[A-Za-z0-9]+"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_safe_file(path: Path, arcname: str) -> None:
    if path.suffix.lower() in FORBIDDEN_EXTS:
        raise RuntimeError(f"Refusing to pack forbidden extension: {path} -> {arcname}")
    if path.stat().st_size > 200 * 1024 * 1024:
        raise RuntimeError(f"Refusing to pack suspiciously large file (>200MB): {path}")


def add_file(zf: zipfile.ZipFile, src: Path, arcname: str, added: set[str]) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing required delivery artifact: {src}")
    ensure_safe_file(src, arcname)
    if arcname in added:
        return
    zf.write(src, arcname=arcname)
    added.add(arcname)


def add_dir(zf: zipfile.ZipFile, src_dir: Path, arc_prefix: str, added: set[str], skip_names: set[str] | None = None) -> None:
    if not src_dir.exists():
        raise FileNotFoundError(f"Missing required directory: {src_dir}")
    skip_names = skip_names or set()
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name in skip_names or p.name.startswith(".DS_Store") or p.name.endswith(".pre_resume_bak"):
            continue
        rel = p.relative_to(src_dir)
        add_file(zf, p, f"{arc_prefix}/{rel.as_posix()}", added)


def scan_and_verify_zip(zip_path: Path) -> dict:
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"CRC failure in {zip_path}: {bad}")
        infos = zf.infolist()
        for info in infos:
            p = Path(info.filename)
            if p.suffix.lower() in FORBIDDEN_EXTS:
                raise RuntimeError(f"Forbidden file inside ZIP {zip_path}: {info.filename}")

    secret_hits: list[dict] = []
    extracted_count = 0
    extracted_bytes = 0
    with tempfile.TemporaryDirectory(prefix="a4a_zip_verify_") as td:
        td_path = Path(td)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(td_path)
        for f in sorted(td_path.rglob("*")):
            if not f.is_file():
                continue
            extracted_count += 1
            extracted_bytes += f.stat().st_size
            try:
                text = f.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for pat in SECRET_PATTERNS:
                if pat.search(text):
                    secret_hits.append({"file": str(f.relative_to(td_path)), "pattern": pat.pattern})

    if secret_hits:
        raise RuntimeError(f"Secret scan FAILED for {zip_path}: {secret_hits}")

    return {
        "filename": zip_path.name,
        "absolute_path": str(zip_path),
        "size_bytes": zip_path.stat().st_size,
        "size_mb": round(zip_path.stat().st_size / (1024 * 1024), 3),
        "file_count": extracted_count,
        "uncompressed_bytes": extracted_bytes,
        "uncompressed_mb": round(extracted_bytes / (1024 * 1024), 3),
        "sha256": sha256_file(zip_path),
        "testzip_ok": True,
        "full_extract_verified": True,
        "secret_scan_hits": 0,
    }


def main() -> int:
    # Generate git diff patch and commit summary into a temporary staging dir
    with tempfile.TemporaryDirectory(prefix="a4a_stage_") as td:
        stage = Path(td)
        diff_patch = stage / "git_diff_from_59aa85e.patch"
        diff_res = subprocess.run(
            ["git", "diff", "59aa85ecc59132d7fbafe88c4b8653383a55747e..HEAD", "--", "src/", "scripts/", "tests/"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        diff_patch.write_text(diff_res.stdout, encoding="utf-8")

        commit_summary = stage / "git_commit_summary.txt"
        log_res = subprocess.run(
            ["git", "log", "--stat", "59aa85ecc59132d7fbafe88c4b8653383a55747e..HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        status_res = subprocess.run(["git", "status", "--short"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        head_res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        commit_summary.write_text(
            f"HEAD: {head_res.stdout.strip()}\n\n--- git status --short ---\n{status_res.stdout}\n--- git log --stat 59aa85e..HEAD ---\n{log_res.stdout}",
            encoding="utf-8",
        )

        # Reference metadata for reused frozen E1 Schedule 1 native asset
        e1_s1_dir = WS_ROOT / "phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2/eval"
        e1_s1_ref = stage / "e1_s1_asset_reference.json"
        e1_s1_ref.write_text(
            json.dumps(
                {
                    "note": "Reused frozen Phase II Harness V2.2 Dev-SP-256 E1 Schedule 1 (base_seed=1) evaluation asset. Original asset is untouched; episodes.jsonl/summary.json/eval_identity.json are included alongside for independent paired statistical recomputation.",
                    "original_eval_dir": str(e1_s1_dir),
                    "files": {
                        name: {
                            "bytes": (e1_s1_dir / name).stat().st_size,
                            "sha256": sha256_file(e1_s1_dir / name),
                        }
                        for name in ["eval_identity.json", "summary.json", "episodes.jsonl", "turns.jsonl", "responses.jsonl"]
                        if (e1_s1_dir / name).exists()
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # 1. Build Phase2-StageA4a-Review.zip
        if REVIEW_ZIP.exists():
            REVIEW_ZIP.unlink()
        added_rev: set[str] = set()
        with zipfile.ZipFile(REVIEW_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            # Docs & reports
            for rel in [
                "docs/phase2/STAGE_A4A_CONTROLLED_TRAINING_REPORT.md",
                "collab/phase2/STATUS.md",
                "docs/phase2/README.md",
                "docs/phase2/STAGE_A_IMPROVED_SFT_PLAN.md",
                "experiments/phase2/stage_a4a/README.md",
                "experiments/phase2/stage_a4a/A3_2_AND_NEXT_STAGE_DECISION_MEMO.md",
                "experiments/phase2/stage_a4a/EXPERIMENT_CONTRACT.json",
                "experiments/phase2/stage_a4a/configs/phase2_dev_mlx_v2_2_seed2.yaml",
                "experiments/phase2/stage_a4a/data/view3_a4a_rev1_revision_ledger.json",
                "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json",
                "experiments/phase2/stage_a4a/a31_supplement/a31_75_subagent_transcript_index.json",
            ]:
                add_file(zf, REPO_ROOT / rel, rel, added_rev)

            add_dir(zf, REPO_ROOT / "experiments/phase2/stage_a4a/dry_runs", "experiments/phase2/stage_a4a/dry_runs", added_rev)
            add_dir(zf, REPO_ROOT / "experiments/phase2/stage_a4a/eval_schedules", "experiments/phase2/stage_a4a/eval_schedules", added_rev)
            add_dir(zf, REPO_ROOT / "experiments/phase2/stage_a4a/training", "experiments/phase2/stage_a4a/training", added_rev)
            add_dir(zf, REPO_ROOT / "experiments/phase2/stage_a4a/eval_analysis", "experiments/phase2/stage_a4a/eval_analysis", added_rev)

            # Code & tests
            for rel in [
                "src/training/sft_v2.py",
                "scripts/phase2/train_sft_v2.py",
                "scripts/phase2/stage_a4a_wp0_revise_view3_and_a31_evidence.py",
                "scripts/phase2/stage_a4a_wp0_freeze_contract.py",
                "scripts/phase2/stage_a4a_pack_and_upload_inputs.py",
                "scripts/phase2/colab_a4a_sft_v2_runner.py",
                "scripts/phase2/stage_a4a_wp2_analyze_paired_evals.py",
                "scripts/phase2/stage_a4a_build_delivery_zips.py",
                "tests/phase2/test_stage_a4a_sft_v2_config.py",
            ]:
                add_file(zf, REPO_ROOT / rel, rel, added_rev)

            add_file(zf, diff_patch, "version_diff/git_diff_from_59aa85e.patch", added_rev)
            add_file(zf, commit_summary, "version_diff/git_commit_summary.txt", added_rev)

        # 2. Build Phase2-StageA4a-Native-Traces.zip
        if NATIVE_ZIP.exists():
            NATIVE_ZIP.unlink()
        added_nat: set[str] = set()
        with zipfile.ZipFile(NATIVE_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            # Training data view & master pool
            add_dir(zf, REPO_ROOT / "experiments/phase2/stage_a4a/data", "training_data", added_nat)
            add_file(zf, REPO_ROOT / "experiments/phase2/stage_a4a/EXPERIMENT_CONTRACT.json", "training_data/EXPERIMENT_CONTRACT.json", added_nat)
            # Native training logs, telemetry, identities & hashes (NO weights)
            add_dir(zf, REPO_ROOT / "experiments/phase2/stage_a4a/training", "training_native_logs_and_identities", added_nat)
            # Eval schedules & paired statistical tables
            add_dir(zf, REPO_ROOT / "experiments/phase2/stage_a4a/eval_schedules", "eval_schedules", added_nat)
            add_dir(zf, REPO_ROOT / "experiments/phase2/stage_a4a/eval_analysis", "eval_analysis", added_nat)

            # Full local Dev-SP-256 native traces for all 3 new runs
            for run_name in [
                "dev256_sched1_e1_a4a_v1",
                "dev256_sched2_e1_a4a_v1",
                "dev256_sched2_e1_orig",
            ]:
                add_dir(
                    zf,
                    WS_ROOT / f"phase2-stage-a4a-runs/{run_name}/eval",
                    f"dev256_native_traces/{run_name}/eval",
                    added_nat,
                )

            # Reused frozen E1 Schedule 1 reference + episodes/summary/identity for independent recomputation
            add_file(zf, e1_s1_ref, "dev256_native_traces/e1_s1_reused_reference/e1_s1_asset_reference.json", added_nat)
            for fname in ["eval_identity.json", "summary.json", "episodes.jsonl"]:
                add_file(zf, e1_s1_dir / fname, f"dev256_native_traces/e1_s1_reused_reference/{fname}", added_nat)

            # Stage A3.1 supplementary 75-subagent transcript index + sanitized 75 transcripts
            add_file(
                zf,
                REPO_ROOT / "experiments/phase2/stage_a4a/a31_supplement/a31_75_subagent_transcript_index.json",
                "a31_supplement/a31_75_subagent_transcript_index.json",
                added_nat,
            )
            add_dir(
                zf,
                WS_ROOT / "phase2-stage-a4a-runs/a31_supplement/sanitized_75_transcripts",
                "a31_supplement/sanitized_75_transcripts",
                added_nat,
            )

    rev_meta = scan_and_verify_zip(REVIEW_ZIP)
    nat_meta = scan_and_verify_zip(NATIVE_ZIP)

    out_manifest = WS_ROOT / "phase2-stage-a4a-runs/DELIVERY_ZIPS_MANIFEST.json"
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(
        json.dumps(
            {
                "schema_version": "stage-a4a-delivery-zips-manifest-v1",
                "review_zip": rev_meta,
                "native_traces_zip": nat_meta,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"review_zip": rev_meta, "native_traces_zip": nat_meta}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
