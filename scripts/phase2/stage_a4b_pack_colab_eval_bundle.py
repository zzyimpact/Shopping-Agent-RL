#!/usr/bin/env python3
"""Pack ShopSimulator V2.2 environment + repo eval code + Dev-SP-256 manifest for remote Colab M2 eval
and upload to private HF repo (`stage_a4b/inputs/a4b_colab_eval_bundle.tar.gz`)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
ENV_ROOT = WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment"
sys.path.insert(0, str(WORKSPACE_ROOT / "colab_ops"))

from hf_checkpoint import HFCheckpointStore


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_filtered_dir(tf: tarfile.TarFile, src_dir: Path, arc_prefix: str) -> int:
    count = 0
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in sorted(dirs) if d not in (".git", "__pycache__", ".pytest_cache", ".mypy_cache")]
        root_p = Path(root)
        for fn in sorted(files):
            if fn.endswith((".pyc", ".pyo", ".DS_Store")):
                continue
            full_p = root_p / fn
            rel = full_p.relative_to(src_dir)
            tf.add(full_p, arcname=f"{arc_prefix}/{rel.as_posix()}")
            count += 1
    return count


def main() -> int:
    out_dir = WORKSPACE_ROOT / "phase2-stage-a4b-runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / "a4b_colab_eval_bundle.tar.gz"

    n_files = 0
    with tarfile.open(tar_path, "w:gz", compresslevel=5) as tf:
        # 1. Repo source, scripts, configs, and Dev-SP-256 v1.1 manifest + Schedule 2 config
        n_files += add_filtered_dir(tf, REPO_ROOT / "src", "repo/src")
        n_files += add_filtered_dir(tf, REPO_ROOT / "scripts", "repo/scripts")
        n_files += add_filtered_dir(tf, REPO_ROOT / "configs", "repo/configs")
        for rel in (
            "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl",
            "experiments/phase2/stage_a4a/configs/phase2_dev_mlx_v2_2_seed2.yaml",
        ):
            p = REPO_ROOT / rel
            assert p.is_file(), f"Missing {p}"
            tf.add(p, arcname=f"repo/{rel}")
            n_files += 1

        # 2. ShopSimulator V2.2 environment assets
        n_files += add_filtered_dir(tf, ENV_ROOT / "environment-data/ShopSimulator", "env/ShopSimulator")
        n_files += add_filtered_dir(tf, ENV_ROOT / "environment-data/indexes", "env/indexes")
        n_files += add_filtered_dir(tf, ENV_ROOT / "task-manifests", "env/task-manifests")
        cat_p = ENV_ROOT / "environment-data/catalog-fine-runtime.json"
        assert cat_p.is_file(), f"Missing {cat_p}"
        tf.add(cat_p, arcname="env/catalog-fine-runtime.json")
        n_files += 1

    tar_sha = sha256_file(tar_path)
    tar_mb = tar_path.stat().st_size / (1024 * 1024)
    print(f"Packed {n_files} files -> {tar_path} ({tar_mb:.2f} MiB, sha256={tar_sha})", flush=True)

    store = HFCheckpointStore(run_prefix="stage_a4b")
    oid = store.upload_file(
        tar_path,
        "inputs/a4b_colab_eval_bundle.tar.gz",
        commit_message="Upload Stage A4b Colab M2 evaluation bundle (ShopSim V2.2 + repo + Dev-SP-256)",
    )
    meta = {
        "schema_version": "stage-a4b-colab-eval-bundle-v1",
        "bundle_files": n_files,
        "bundle_bytes": tar_path.stat().st_size,
        "bundle_sha256": tar_sha,
        "hf_path": "stage_a4b/inputs/a4b_colab_eval_bundle.tar.gz",
        "hf_commit_oid": oid,
    }
    print(json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
