#!/usr/bin/env python3
"""Build and strictly verify the two mandatory Phase II Stage A4b delivery ZIPs.

Outputs in /Users/zzy/Desktop/Coding/shop-rl/:
  1. Phase2-StageA4b-Review.zip
  2. Phase2-StageA4b-Native-Traces.zip

Performs:
  - Strict exclusion of model weights (.safetensors/.bin/.pt/.gguf/.pth/.ckpt) and secrets (.env)
  - Regex secret scan on every text member inside both ZIPs
  - zipfile.testzip() CRC integrity check
  - Full extraction verification to a temporary directory
  - SHA-256 computation & summary manifest written to experiments/phase2/stage_a4b/DELIVERY_ZIPS_MANIFEST.json
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WS_ROOT = REPO_ROOT.parent
RUNS_ROOT = WS_ROOT / "phase2-stage-a4b-runs"
STAGE_DIR = REPO_ROOT / "experiments/phase2/stage_a4b"

REVIEW_ZIP = WS_ROOT / "Phase2-StageA4b-Review.zip"
NATIVE_ZIP = WS_ROOT / "Phase2-StageA4b-Native-Traces.zip"
BASE_COMMIT = "653ab5ba9116163d0e3271432621433672035ae6"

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
        for chunk in iter(lambda: fh.read(1 << 20), b""):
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
        if p.suffix.lower() in FORBIDDEN_EXTS:
            continue
        rel = p.relative_to(src_dir)
        add_file(zf, p, f"{arc_prefix}/{rel.as_posix()}", added)


def scan_and_verify_zip(zip_path: Path) -> dict:
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"CRC failure in {zip_path}: {bad}")
        for info in zf.infolist():
            if Path(info.filename).suffix.lower() in FORBIDDEN_EXTS:
                raise RuntimeError(f"Forbidden file inside ZIP {zip_path}: {info.filename}")

    secret_hits: list[dict] = []
    extracted_count = 0
    extracted_bytes = 0
    with tempfile.TemporaryDirectory(prefix="a4b_zip_verify_") as td:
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
    with tempfile.TemporaryDirectory(prefix="a4b_stage_") as td:
        stage = Path(td)
        diff_patch = stage / "git_diff_from_653ab5b.patch"
        diff_res = subprocess.run(
            ["git", "diff", f"{BASE_COMMIT}..HEAD", "--", "src/", "scripts/", "tests/"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        diff_patch.write_text(diff_res.stdout, encoding="utf-8")

        commit_summary = stage / "git_commit_summary.txt"
        log_res = subprocess.run(
            ["git", "log", "--stat", f"{BASE_COMMIT}..HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        status_res = subprocess.run(["git", "status", "--short"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        head_res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        commit_summary.write_text(
            f"HEAD: {head_res.stdout.strip()}\n\n--- git status --short ---\n{status_res.stdout}\n--- git log --stat {BASE_COMMIT[:7]}..HEAD ---\n{log_res.stdout}",
            encoding="utf-8",
        )

        # =====================================================================
        # 1. Phase2-StageA4b-Review.zip
        # =====================================================================
        if REVIEW_ZIP.exists():
            REVIEW_ZIP.unlink()
        rev_added: set[str] = set()
        with zipfile.ZipFile(REVIEW_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            # Authoritative docs & memos
            for rel in (
                "docs/phase2/STAGE_A4B_CONTROLLED_TRAINING_REPORT.md",
                "docs/phase2/STAGE_A4B_APPROVED_EXPERIMENT_PLAN.md",
                "docs/phase2/STAGE_A3_2_QUALITY_REVISION_AND_GATE_CLOSEOUT.md",
                "docs/phase2/STAGE_A3_2_PRODUCTION_REPORT.md",
                "docs/phase2/README.md",
                "collab/phase2/STATUS.md",
                "experiments/phase2/stage_a4b/README.md",
                "experiments/phase2/stage_a4b/STAGE_A4B_REVIEW_GATE_DECISION_MEMO.md",
                "experiments/phase2/stage_a4b/A4B_APPROVED_EXPERIMENT_CONTRACT.json",
                "experiments/phase2/stage_a4b/data/selection_manifest_view_a4b_primary_rev1.json",
            ):
                add_file(zf, REPO_ROOT / rel, rel, rev_added)

            # Revision ledger, dry-runs, training summaries, provenance, incident audit, eval analysis
            add_dir(zf, STAGE_DIR / "a3_2_revision", "experiments/phase2/stage_a4b/a3_2_revision", rev_added)
            add_dir(zf, STAGE_DIR / "dry_runs", "experiments/phase2/stage_a4b/dry_runs", rev_added)
            add_dir(zf, STAGE_DIR / "training", "experiments/phase2/stage_a4b/training", rev_added)
            add_dir(zf, STAGE_DIR / "eval_analysis", "experiments/phase2/stage_a4b/eval_analysis", rev_added)

            # Key scripts & unit tests
            for rel in (
                "src/training/sft_v2.py",
                "scripts/phase2/train_sft_v2.py",
                "scripts/phase2/stage_a4b_wp1_revise_view_and_audit_stats.py",
                "scripts/phase2/stage_a4b_pack_and_upload_inputs.py",
                "scripts/phase2/colab_a4b_sft_v2_runner.py",
                "scripts/phase2/stage_a4b_pull_and_convert_mlx.py",
                "scripts/phase2/stage_a4b_wp6_summarize_training_and_nll.py",
                "scripts/phase2/stage_a4b_wp7_analyze_4models_paired.py",
                "scripts/phase2/stage_a4b_pack_colab_eval_bundle.py",
                "scripts/phase2/colab_a4b_m2_eval_runner.py",
                "scripts/phase2/colab_a4b_m2_fp8_eval_runner.py",
                "scripts/phase2/stage_a4b_merge_m2_evals.py",
                "scripts/phase2/stage_a4b_build_delivery_zips.py",
                "tests/phase2/test_stage_a4b_runtime_contract.py",
            ):
                add_file(zf, REPO_ROOT / rel, rel, rev_added)

            add_file(zf, diff_patch, "git_audit/git_diff_from_653ab5b.patch", rev_added)
            add_file(zf, commit_summary, "git_audit/git_commit_summary.txt", rev_added)

        # =====================================================================
        # 2. Phase2-StageA4b-Native-Traces.zip
        # =====================================================================
        if NATIVE_ZIP.exists():
            NATIVE_ZIP.unlink()
        nat_added: set[str] = set()
        with zipfile.ZipFile(NATIVE_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            # 1,024 new native M1 + M2 trajectories (Schedule 1 + Schedule 2 each)
            # Note: For M2 Schedule 1, include BOTH raw native shards (0..201 local MLX 8-bit + 202..255 Colab L4 FP8 8-bit)
            # AND the deterministic merged 256/256 directory for full audit transparency.
            add_dir(zf, RUNS_ROOT / "dev256_sched1_m1_primary", "native_eval_runs/dev256_sched1_m1_primary", nat_added)
            add_dir(zf, RUNS_ROOT / "dev256_sched2_m1_primary", "native_eval_runs/dev256_sched2_m1_primary", nat_added)
            add_dir(zf, RUNS_ROOT / "dev256_sched1_m2_budget_ctrl_merged", "native_eval_runs/dev256_sched1_m2_budget_ctrl_merged", nat_added)
            add_dir(zf, RUNS_ROOT / "dev256_sched1_m2_budget_ctrl", "native_eval_runs/m2_sched1_raw_shards/shard0_mlx8bit_0_201", nat_added)
            add_dir(
                zf,
                RUNS_ROOT / "colab_fp8_m2/stage_a4b/m2_eval_colab_fp8/dev256_sched1_m2_colab_fp8_shard202",
                "native_eval_runs/m2_sched1_raw_shards/shard1_colab_l4_fp8_202_255",
                nat_added,
            )
            add_dir(zf, RUNS_ROOT / "dev256_sched2_m2_budget_ctrl", "native_eval_runs/dev256_sched2_m2_budget_ctrl", nat_added)

            # Task manifest & evaluation configs
            for rel in (
                "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl",
                "configs/experiments/phase2_dev_mlx_v2_2.yaml",
                "experiments/phase2/stage_a4a/configs/phase2_dev_mlx_v2_2_seed2.yaml",
                "experiments/phase2/stage_a4b/A4B_APPROVED_EXPERIMENT_CONTRACT.json",
                "experiments/phase2/stage_a4b/data/selection_manifest_view_a4b_primary_rev1.json",
                "experiments/phase2/stage_a4b/data/master_pool_a3_2_rev1.jsonl",
            ):
                add_file(zf, REPO_ROOT / rel, f"contracts_and_manifests/{Path(rel).name}", nat_added)

            # Complete native training logs, step telemetry, NLL JSONs, persistence verifications, provenance bindings
            add_dir(zf, STAGE_DIR / "training", "native_training_and_nll", nat_added)
            add_dir(zf, STAGE_DIR / "eval_analysis", "paired_analysis_evidence", nat_added)
            add_dir(zf, STAGE_DIR / "a3_2_revision", "a3_2_quality_revision", nat_added)

            # Remote Colab session logs (smoke, invalidated M1, lossless M1/M2, aborted M2 BF16 L4 attempt, M2 L4 FP8 eval)
            for log_name in (
                "smoke_v2_cpu.log",
                "m1_l4_lossless_train.log",
                "m2_l4_lossless_train.log",
                "m2_eval_cpu_smoke4.log",
                "m2_eval_l4_s1.log",
                "m2_eval_l4_fp8_v3.log",
                "m2_colab_fp8_eval_meta.json",
            ):
                lp = RUNS_ROOT / log_name
                if lp.is_file():
                    add_file(zf, lp, f"colab_session_logs/{log_name}", nat_added)

            # Reference summaries & identities of reused E1 / A4a local MLX runs (for complete paired audit)
            reused_refs = [
                ("e1_s1", WS_ROOT / "phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2/eval"),
                ("e1_s2", WS_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_orig/eval"),
                ("a4a_s1", WS_ROOT / "phase2-stage-a4a-runs/dev256_sched1_e1_a4a_v1/eval"),
                ("a4a_s2", WS_ROOT / "phase2-stage-a4a-runs/dev256_sched2_e1_a4a_v1/eval"),
            ]
            for tag, rdir in reused_refs:
                for fn in ("eval_identity.json", "summary.json"):
                    fp = rdir / fn
                    if fp.is_file():
                        add_file(zf, fp, f"reused_baseline_refs/{tag}/{fn}", nat_added)

    rev_meta = scan_and_verify_zip(REVIEW_ZIP)
    nat_meta = scan_and_verify_zip(NATIVE_ZIP)
    manifest = {
        "schema_version": "stage-a4b-delivery-zips-manifest-v1",
        "review_zip": rev_meta,
        "native_traces_zip": nat_meta,
    }
    out_p = STAGE_DIR / "DELIVERY_ZIPS_MANIFEST.json"
    out_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
