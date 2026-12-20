#!/usr/bin/env python3
"""Pack Stage A4b code, approved View-A4b-Primary-rev1, frozen View3-A4a-rev1,
Heldout-19 diagnostic set, governance registry, and untouched Phase I E1 adapter,
then upload to private Hugging Face repo `stage_a4b/inputs/` with full SHA-256 manifest.
"""
from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT / "colab_ops"))

from hf_checkpoint import HFCheckpointStore
from training.sft_v2_data import sha256_file

OUT_OF_REPO_RUNS = WORKSPACE_ROOT / "phase2-stage-a4b-runs"
E1_ADAPTER_DIR = WORKSPACE_ROOT / "wp6-local-models/e1-adapter/sft-single-persona-full32k-4epochs-v1-final-adapter/run"


def main() -> int:
    bundle_files = [
        "src/data/__init__.py",
        "src/data/task_governance.py",
        "src/rollout/__init__.py",
        "src/rollout/prompt.py",
        "src/training/__init__.py",
        "src/training/sft_runtime_contract.py",
        "src/training/sft_v2_data.py",
        "src/training/sft_v2.py",
        "scripts/phase2/train_sft_v2.py",
        "experiments/phase2/governance/task_governance_registry.csv.gz",
        "experiments/phase2/stage_a4b/data/master_pool_a3_2_rev1.jsonl",
        "experiments/phase2/stage_a4b/data/selection_manifest_view_a4b_primary_rev1.json",
        "experiments/phase2/stage_a4b/A4B_APPROVED_EXPERIMENT_CONTRACT.json",
        "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl",
        "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json",
        "experiments/phase2/stage_a4a/data/diagnostic_heldout_train_side_records.jsonl",
    ]
    for rel in bundle_files:
        p = REPO_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing bundle file: {p}")

    OUT_OF_REPO_RUNS.mkdir(parents=True, exist_ok=True)
    tar_path = OUT_OF_REPO_RUNS / "a4b_code_and_data.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in bundle_files:
            tf.add(REPO_ROOT / rel, arcname=rel)

    tar_sha = sha256_file(tar_path)
    print(f"Packed {len(bundle_files)} files into {tar_path} ({tar_path.stat().st_size:,} bytes, sha256={tar_sha})")

    store = HFCheckpointStore(run_prefix="stage_a4b")
    store.upload_file(
        tar_path,
        "inputs/a4b_code_and_data.tar.gz",
        commit_message="Upload Stage A4b code, View-A4b-Primary-rev1, View3-A4a-rev1, and Heldout-19 bundle",
    )
    store.upload_file(
        E1_ADAPTER_DIR / "adapter_model.safetensors",
        "inputs/e1_adapter/adapter_model.safetensors",
        commit_message="Upload untouched Phase I E1 adapter weights for Stage A4b",
    )
    store.upload_file(
        E1_ADAPTER_DIR / "adapter_config.json",
        "inputs/e1_adapter/adapter_config.json",
        commit_message="Upload untouched Phase I E1 adapter config for Stage A4b",
    )

    # Verify A4a formal exported adapter exists on HF for exact 4-model NLL baseline comparison
    a4a_store = HFCheckpointStore(run_prefix="stage_a4a")
    a4a_files = a4a_store.list_files("formal_run_export/checkpoints/final")
    has_a4a_final = any(f.endswith("adapter_model.safetensors") for f in a4a_files)
    assert has_a4a_final, f"Missing A4a exported final adapter in HF repo: {a4a_files}"

    manifest = {
        "schema_version": "stage-a4b-hf-inputs-manifest-v1",
        "hf_repo_id": store.repo_id,
        "run_prefix": "stage_a4b",
        "bundle_tar_sha256": tar_sha,
        "bundle_bytes": tar_path.stat().st_size,
        "bundle_files": bundle_files,
        "e1_adapter_model_sha256": sha256_file(E1_ADAPTER_DIR / "adapter_model.safetensors"),
        "e1_adapter_config_sha256": sha256_file(E1_ADAPTER_DIR / "adapter_config.json"),
        "a4a_formal_export_adapter_present_on_hf": has_a4a_final,
    }
    (OUT_OF_REPO_RUNS / "hf_inputs_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
