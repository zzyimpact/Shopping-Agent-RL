#!/usr/bin/env python3
"""Pack Stage A4a minimal code/data bundle + untouched E1 adapter and upload to private HF repo."""

from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT / "colab_ops"))

from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH, assert_sft_v2_task_ids_allowed
from hf_checkpoint import HFCheckpointStore
from training.sft_v2_data import sha256_file, validate_sft_v2_record

A4A_DIR = REPO_ROOT / "experiments/phase2/stage_a4a"
A31_DIR = REPO_ROOT / "experiments/phase2/stage_a3_1"
OUT_OF_REPO_RUNS = WORKSPACE_ROOT / "phase2-stage-a4a-runs"
E1_ADAPTER_DIR = WORKSPACE_ROOT / "wp6-local-models/e1-adapter/sft-single-persona-full32k-4epochs-v1-final-adapter/run"


def build_heldout_diagnostic_records() -> Path:
    """Select clean legal non-View3 training-side records (from A2 rev2.2 pilot) for §3.3 diagnostic NLL only."""
    v3_man = json.loads((A4A_DIR / "data/selection_manifest_view3_a4a_rev1.json").read_text(encoding="utf-8"))
    v3_pool = {
        json.loads(ln)["record_id"]: json.loads(ln)
        for ln in (A4A_DIR / "data/master_pool_a4a_rev1.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    v3_tasks = {v3_pool[rid]["task_id"] for rid in v3_man["selected_record_ids"]}

    union_pool_path = A31_DIR / "sft_v2_master_pool/master_pool_a3_1_plus_pilot_rev2_2.jsonl"
    candidates = []
    seen_tasks = set()
    for ln in union_pool_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec["record_id"] in v3_pool:
            continue
        if rec["task_id"] in v3_tasks or rec["task_id"] in seen_tasks:
            continue
        if rec.get("review_status") not in ("full_supervision_candidate", "partial_supervision_candidate"):
            continue
        if rec.get("data_origin") not in ("teacher_delta", "teacher_delta_gamma", "teacher_alpha"):
            continue
        validate_sft_v2_record(rec, strict_provenance=True)
        candidates.append(rec)
        seen_tasks.add(rec["task_id"])

    # Verify strict Phase II governance gate (0 Dev/TEST/protected leakage!)
    gov = assert_sft_v2_task_ids_allowed(
        [r["task_id"] for r in candidates],
        registry_path=REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH,
    )
    assert gov["violation_count"] == 0

    out_path = A4A_DIR / "data/diagnostic_heldout_train_side_records.jsonl"
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in candidates) + "\n",
        encoding="utf-8",
    )
    print(f"Held-out legal train-side diagnostic records: {len(candidates)} tasks (0 violations, 0 overlap with View3-A4a-rev1)")
    return out_path


def main() -> int:
    diag_path = build_heldout_diagnostic_records()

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
        "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl",
        "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json",
        "experiments/phase2/stage_a4a/data/diagnostic_heldout_train_side_records.jsonl",
        "experiments/phase2/stage_a4a/EXPERIMENT_CONTRACT.json",
    ]
    for rel in bundle_files:
        p = REPO_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing bundle file: {p}")

    OUT_OF_REPO_RUNS.mkdir(parents=True, exist_ok=True)
    tar_path = OUT_OF_REPO_RUNS / "a4a_code_and_data.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in bundle_files:
            tf.add(REPO_ROOT / rel, arcname=rel)

    tar_sha = sha256_file(tar_path)
    print(f"Packed {len(bundle_files)} files into {tar_path} ({tar_path.stat().st_size:,} bytes, sha256={tar_sha})")

    store = HFCheckpointStore(run_prefix="stage_a4a")
    store.upload_file(tar_path, "inputs/a4a_code_and_data.tar.gz", commit_message="Upload Stage A4a code & View3-A4a-rev1 bundle")
    store.upload_file(
        E1_ADAPTER_DIR / "adapter_model.safetensors",
        "inputs/e1_adapter/adapter_model.safetensors",
        commit_message="Upload untouched Phase I E1 adapter weights",
    )
    store.upload_file(
        E1_ADAPTER_DIR / "adapter_config.json",
        "inputs/e1_adapter/adapter_config.json",
        commit_message="Upload untouched Phase I E1 adapter config",
    )
    manifest = {
        "hf_repo_id": store.repo_id,
        "run_prefix": "stage_a4a",
        "bundle_tar_sha256": tar_sha,
        "bundle_files": bundle_files,
        "e1_adapter_model_sha256": sha256_file(E1_ADAPTER_DIR / "adapter_model.safetensors"),
        "e1_adapter_config_sha256": sha256_file(E1_ADAPTER_DIR / "adapter_config.json"),
    }
    (OUT_OF_REPO_RUNS / "hf_inputs_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Uploaded Stage A4a inputs to private HF repo successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
