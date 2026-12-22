#!/usr/bin/env python3
"""Pull verified Stage A4d formal model artifacts from private HF repo, verify SHA-256 hashes,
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

OUT_OF_REPO_RUNS = WORKSPACE_ROOT / "phase2-stage-a4d-runs"
REPO_TRAIN_DIR = REPO_ROOT / "experiments/phase2/stage_a4d/training"
BASE_MODEL_DIR = WORKSPACE_ROOT / "models/Qwen3-8B"
MLX_PYTHON = WORKSPACE_ROOT / ".venv-mlx-gpu/bin/python"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote-prefix", default="a4d_final_v1")
    parser.add_argument("--skip-mlx-convert", action="store_true")
    args = parser.parse_args()

    model_name = "E1-A4d-SurgicalClean-LowDose"
    remote_prefix = args.remote_prefix
    dl_root = OUT_OF_REPO_RUNS / "hf_download_a4d"
    dl_root.mkdir(parents=True, exist_ok=True)
    repo_out = REPO_TRAIN_DIR / "a4d_final"
    repo_out.mkdir(parents=True, exist_ok=True)

    store = HFCheckpointStore(run_prefix="stage_a4d")

    print(f"[1/4] Downloading stage_a4d/{remote_prefix}/checkpoints/final and step_031 from HF private repo...", flush=True)
    store.download_dir(f"{remote_prefix}/checkpoints/final", dl_root)
    try:
        store.download_dir(f"{remote_prefix}/checkpoints/step_031", dl_root)
    except Exception as exc:
        print(f"[WARN] Could not download step_031 backup: {exc}", flush=True)

    small_files = [
        "resolved_runtime_config.json",
        "sft_v2_init_report.json",
        "sft_v2_train_summary.json",
        "optimizer_steps.jsonl",
        "persistence_verification.json",
        "nll_a4d_final.json",
        "train.log",
    ]
    for fn in small_files:
        local_p = Path(store.download_file(f"{remote_prefix}/{fn}", dl_root, force_download=True))
        shutil.copy2(local_p, repo_out / fn)

    # Also pull CPU smoke report for archival completeness
    try:
        smoke_p = Path(store.download_file("smoke_cpu/cpu_smoke_report.json", dl_root, force_download=True))
        shutil.copy2(smoke_p, repo_out / "cpu_smoke_report.json")
    except Exception as exc:
        print(f"[WARN] Could not download cpu_smoke_report.json: {exc}", flush=True)

    final_dir = dl_root / f"stage_a4d/{remote_prefix}/checkpoints/final"
    assert (final_dir / "adapter_model.safetensors").is_file()
    assert (final_dir / "adapter_config.json").is_file()

    train_summary = json.loads((repo_out / "sft_v2_train_summary.json").read_text(encoding="utf-8"))
    persist_ver = json.loads((repo_out / "persistence_verification.json").read_text(encoding="utf-8"))
    nll_data = json.loads((repo_out / "nll_a4d_final.json").read_text(encoding="utf-8"))

    dl_adapter_sha = sha256_file(final_dir / "adapter_model.safetensors")
    dl_cfg_sha = sha256_file(final_dir / "adapter_config.json")
    assert dl_adapter_sha == train_summary["final_adapter_model_sha256"], "Downloaded adapter SHA mismatch!"
    assert dl_cfg_sha == train_summary["final_adapter_config_sha256"], "Downloaded config SHA mismatch!"
    assert persist_ver["hf_readback_verified"] is True
    assert persist_ver["hf_readback_checks"]["adapter_model.safetensors"]["sha256"] == dl_adapter_sha
    assert nll_data["exact_bound_adapter_sha256"] == dl_adapter_sha, "NLL adapter SHA mismatch!"
    print(f"[2/4] Verified local downloaded final adapter SHA-256={dl_adapter_sha} matches training, HF read-back, and NLL 100%!", flush=True)

    mlx_out = WORKSPACE_ROOT / "wp6-local-models/qwen3-8b-e1-a4d-final-mlx-q8"
    if args.skip_mlx_convert:
        print("[3/4] --skip-mlx-convert set; skipping MLX conversion.", flush=True)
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

    e1_mlx_s1 = WORKSPACE_ROOT / "wp6-local-models/qwen3-8b-e1-mlx-q8/model-00001-of-00002.safetensors"
    new_mlx_s1 = mlx_out / "model-00001-of-00002.safetensors"
    new_s1_sha = sha256_file(new_mlx_s1) if new_mlx_s1.is_file() else None
    e1_s1_sha = sha256_file(e1_mlx_s1) if e1_mlx_s1.is_file() else None
    if new_s1_sha and e1_s1_sha:
        assert new_s1_sha != e1_s1_sha, "Converted MLX weights identical to original E1!"

    rrc = json.loads((repo_out / "resolved_runtime_config.json").read_text(encoding="utf-8"))
    binding = {
        "schema_version": "stage-a4d-provenance-binding-v1",
        "single_run_exact_binding": True,
        "model_name": model_name,
        "run_id": train_summary["run_id"],
        "seed": rrc["trainer_args_resolved"]["seed"],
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
        "observed_cumulative_lr_sum": train_summary["observed_cumulative_lr_sum"],
        "pre_train_lora_exact_sha256": train_summary["pre_train_lora_exact_sha256"],
        "post_train_lora_exact_sha256": train_summary["post_train_lora_exact_sha256"],
        "lora_delta_l2_norm": train_summary["lora_delta_l2_norm"],
        "final_adapter_model_sha256": dl_adapter_sha,
        "final_adapter_config_sha256": dl_cfg_sha,
        "hf_persisted_dir": persist_ver["remote_final_dir"],
        "hf_commit_oid": persist_ver["hf_commit_oid"],
        "hf_readback_verified": persist_ver["hf_readback_verified"],
        "nll_bound_exact_adapter_sha256": nll_data["exact_bound_adapter_sha256"],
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
