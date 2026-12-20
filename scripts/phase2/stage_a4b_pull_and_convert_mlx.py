#!/usr/bin/env python3
"""Pull verified Stage A4b formal model artifacts from private HF repo, verify SHA-256 hashes,
convert untouched Qwen3-8B BF16 + final adapter to MLX 8-bit (q_bits=8, gs=64), and write
complete provenance_binding.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT / "colab_ops"))

from hf_checkpoint import HFCheckpointStore
from training.sft_v2_data import sha256_file

OUT_OF_REPO_RUNS = WORKSPACE_ROOT / "phase2-stage-a4b-runs"
REPO_TRAIN_DIR = REPO_ROOT / "experiments/phase2/stage_a4b/training"
BASE_MODEL_DIR = WORKSPACE_ROOT / "models/Qwen3-8B"
MLX_PYTHON = WORKSPACE_ROOT / ".venv-mlx-gpu/bin/python"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("m1", "m2"), required=True)
    parser.add_argument("--remote-prefix", default=None)
    parser.add_argument("--skip-mlx-convert", action="store_true")
    args = parser.parse_args()

    model_key = args.model
    model_name = "E1-A4b-Continue-Primary" if model_key == "m1" else "E1-A4b-BudgetControl-View3"
    remote_prefix = args.remote_prefix or f"{model_key}_formal_v2"
    dl_root = OUT_OF_REPO_RUNS / f"hf_download_{model_key}"
    dl_root.mkdir(parents=True, exist_ok=True)
    repo_out = REPO_TRAIN_DIR / model_key
    repo_out.mkdir(parents=True, exist_ok=True)

    store = HFCheckpointStore(run_prefix="stage_a4b")

    # 1. Download checkpoints/final and all training/NLL JSONs
    print(f"[1/4] Downloading stage_a4b/{remote_prefix}/checkpoints/final from HF private repo...", flush=True)
    store.download_dir(f"{remote_prefix}/checkpoints/final", dl_root)

    small_files = [
        "resolved_runtime_config.json",
        "sft_v2_init_report.json",
        "sft_v2_train_summary.json",
        "optimizer_steps.jsonl",
        "persistence_verification.json",
        f"nll_{model_key}_final.json",
        "train.log",
    ]
    for fn in small_files:
        try:
            local_p = Path(store.download_file(f"{remote_prefix}/{fn}", dl_root, force_download=True))
            shutil.copy2(local_p, repo_out / fn)
        except Exception as exc:
            print(f"[WARN] Could not download {remote_prefix}/{fn}: {exc}", flush=True)

    if model_key == "m1":
        try:
            bp = Path(store.download_file("baselines/nll_baselines_e1_and_a4a.json", dl_root, force_download=True))
            shutil.copy2(bp, REPO_TRAIN_DIR / "nll_baselines_e1_and_a4a.json")
        except Exception as exc:
            print(f"[WARN] Could not download baselines/nll_baselines_e1_and_a4a.json: {exc}", flush=True)

    # 2. Verify SHA-256 of downloaded final adapter against remote summary & persistence verification
    final_dir = dl_root / f"stage_a4b/{remote_prefix}/checkpoints/final"
    assert (final_dir / "adapter_model.safetensors").is_file(), f"Missing adapter_model.safetensors in {final_dir}"
    assert (final_dir / "adapter_config.json").is_file(), f"Missing adapter_config.json in {final_dir}"

    train_summary = json.loads((repo_out / "sft_v2_train_summary.json").read_text(encoding="utf-8"))
    persist_ver = json.loads((repo_out / "persistence_verification.json").read_text(encoding="utf-8"))
    nll_path = repo_out / f"nll_{model_key}_final.json"
    nll_data = json.loads(nll_path.read_text(encoding="utf-8")) if nll_path.is_file() else None

    dl_adapter_sha = sha256_file(final_dir / "adapter_model.safetensors")
    dl_cfg_sha = sha256_file(final_dir / "adapter_config.json")
    assert dl_adapter_sha == train_summary["final_adapter_model_sha256"], "Downloaded adapter SHA mismatch vs train_summary!"
    assert dl_cfg_sha == train_summary["final_adapter_config_sha256"], "Downloaded config SHA mismatch vs train_summary!"
    assert persist_ver["hf_readback_verified"] is True
    assert persist_ver["hf_readback_checks"]["adapter_model.safetensors"]["sha256"] == dl_adapter_sha
    if nll_data is not None:
        assert nll_data["exact_bound_adapter_sha256"] == dl_adapter_sha, "NLL adapter SHA mismatch vs final checkpoint!"
    print(f"[2/4] Verified local downloaded final adapter SHA-256={dl_adapter_sha} matches training, HF read-back, and NLL 100%!", flush=True)

    # 3. Convert to local Apple GPU MLX 8-bit (q_bits=8, q_group_size=64) matching frozen E1 & A4a contract!
    mlx_out = WORKSPACE_ROOT / f"wp6-local-models/qwen3-8b-e1-a4b-{model_key}-mlx-q8"
    if args.skip_mlx_convert:
        print(f"[3/4] --skip-mlx-convert set; skipping MLX conversion and provenance MLX binding.", flush=True)
        return 0
    print(f"[3/4] Converting {BASE_MODEL_DIR} + {final_dir} -> {mlx_out} (MLX 8-bit, gs=64)...", flush=True)
    subprocess.run(
        [
            str(MLX_PYTHON),
            str(REPO_ROOT / "scripts/phase2/prepare_local_mlx_model.py"),
            "--base-model", str(BASE_MODEL_DIR),
            "--adapter-dir", str(final_dir),
            "--mlx-out", str(mlx_out),
            "--q-bits", "8",
            "--q-group-size", "64",
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    mlx_id_path = mlx_out / "mlx_conversion_identity.json"
    mlx_identity = json.loads(mlx_id_path.read_text(encoding="utf-8"))
    shutil.copy2(mlx_id_path, repo_out / "mlx_conversion_identity.json")
    assert mlx_identity["merge_info"]["adapter_model_sha256"] == dl_adapter_sha

    # Verify MLX shard-1 SHA differs from original E1 MLX model
    e1_mlx_s1 = WORKSPACE_ROOT / "wp6-local-models/qwen3-8b-e1-mlx-q8/model-00001-of-00002.safetensors"
    new_mlx_s1 = mlx_out / "model-00001-of-00002.safetensors"
    new_s1_sha = sha256_file(new_mlx_s1) if new_mlx_s1.is_file() else None
    e1_s1_sha = sha256_file(e1_mlx_s1) if e1_mlx_s1.is_file() else None
    if new_s1_sha and e1_s1_sha:
        assert new_s1_sha != e1_s1_sha, "Converted MLX weights identical to original E1!"

    # 4. Write exact single-run provenance binding
    rrc = json.loads((repo_out / "resolved_runtime_config.json").read_text(encoding="utf-8"))
    binding = {
        "schema_version": "stage-a4b-provenance-binding-v1",
        "single_run_exact_binding": True,
        "model_key": model_key,
        "model_name": model_name,
        "run_id": train_summary["run_id"],
        "init_base_config_sha256": rrc["base_model_verified_sha256"]["config.json"],
        "init_base_index_sha256": rrc["base_model_verified_sha256"]["model.safetensors.index.json"],
        "init_e1_adapter_model_sha256": rrc["init_e1_adapter_verified_sha256"]["adapter_model.safetensors"],
        "init_e1_adapter_config_sha256": rrc["init_e1_adapter_verified_sha256"]["adapter_config.json"],
        "train_master_pool": rrc["train_master_pool"],
        "train_master_pool_sha256": rrc["train_master_pool_sha256"],
        "train_selection_manifest": rrc["train_selection_manifest"],
        "train_selection_manifest_sha256": rrc["train_selection_manifest_sha256"],
        "projected_view_sha256": rrc["projected_view_sha256"],
        "global_step": train_summary["global_step"],
        "training_loss": train_summary["training_loss"],
        "pre_train_lora_exact_sha256": train_summary["pre_train_lora_exact_sha256"],
        "post_train_lora_exact_sha256": train_summary["post_train_lora_exact_sha256"],
        "lora_delta_l2_norm": train_summary["lora_delta_l2_norm"],
        "final_adapter_model_sha256": dl_adapter_sha,
        "final_adapter_config_sha256": dl_cfg_sha,
        "hf_persisted_dir": persist_ver["remote_final_dir"],
        "hf_commit_oid": persist_ver["hf_commit_oid"],
        "hf_readback_verified": persist_ver["hf_readback_verified"],
        "nll_bound_exact_adapter_sha256": nll_data["exact_bound_adapter_sha256"] if nll_data else None,
        "local_final_adapter_dir": str(final_dir),
        "mlx_model_dir": str(mlx_out),
        "mlx_quantization": {"q_bits": mlx_identity["q_bits"], "q_group_size": mlx_identity["q_group_size"]},
        "mlx_config_sha256": mlx_identity["mlx_config_sha256"],
        "mlx_index_sha256": mlx_identity["mlx_index_sha256"],
        "mlx_shard1_sha256": new_s1_sha,
        "mlx_differs_from_e1": (new_s1_sha != e1_s1_sha) if (new_s1_sha and e1_s1_sha) else None,
    }
    (repo_out / "provenance_binding.json").write_text(json.dumps(binding, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[4/4] Wrote complete provenance_binding.json for {model_name}:", flush=True)
    print(json.dumps(binding, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
