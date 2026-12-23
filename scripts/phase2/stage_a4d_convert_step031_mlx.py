#!/usr/bin/env python3
"""Verify Stage A4d Epoch-1 (step_031) checkpoint SHA-256 and convert to local MLX 8-bit.

Strictly preserves pre-bound formal checkpoint (`A4d-Final` step_062) untouched and tags
`A4d-Step31` (`step_031`, epoch=1.0, delta_L2=0.281105) as PI-authorized supplemental
mid-training dose-calibration evaluation.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

WORKSPACE_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl")
REPO_ROOT = WORKSPACE_ROOT / "Shopping-Agent-RL"
MLX_PYTHON = WORKSPACE_ROOT / ".venv-mlx-gpu/bin/python"
BASE_MODEL_DIR = WORKSPACE_ROOT / "models/Qwen3-8B"
STEP31_DIR = WORKSPACE_ROOT / "phase2-stage-a4d-runs/hf_download_a4d/stage_a4d/a4d_final_v1/checkpoints/step_031"
MLX_OUT = WORKSPACE_ROOT / "wp6-local-models/qwen3-8b-e1-a4d-step031-mlx-q8"
REPO_OUT = REPO_ROOT / "experiments/phase2/stage_a4d/training/a4d_step031"

EXPECTED_STEP31_SHA256 = "b1ca213107a7a6917f4f2b08c523d1af6d934cc97c4e2ebe5bb85ff73800c345"
EXPECTED_CFG_SHA256 = "7aed4fb9962d6fe8882ae529286d2630f070735bfc81def2e26a1c34c2542966"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    REPO_OUT.mkdir(parents=True, exist_ok=True)
    assert (STEP31_DIR / "adapter_model.safetensors").is_file()
    assert (STEP31_DIR / "adapter_config.json").is_file()

    dl_sha = sha256_file(STEP31_DIR / "adapter_model.safetensors")
    cfg_sha = sha256_file(STEP31_DIR / "adapter_config.json")
    assert dl_sha == EXPECTED_STEP31_SHA256, f"step_031 SHA mismatch: {dl_sha}"
    assert cfg_sha == EXPECTED_CFG_SHA256, f"step_031 config SHA mismatch: {cfg_sha}"

    # Verify against training summary's epoch_backups[0]
    ts = json.loads((REPO_ROOT / "experiments/phase2/stage_a4d/training/a4d_final/sft_v2_train_summary.json").read_text(encoding="utf-8"))
    ep1_bak = [b for b in ts["epoch_backups"] if int(b["global_step"]) == 31][0]
    assert ep1_bak["adapter_sha256"] == dl_sha

    steps = [
        json.loads(l)
        for l in (REPO_ROOT / "experiments/phase2/stage_a4d/training/a4d_final/optimizer_steps.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    lr_sum_31 = round(sum(float(s["learning_rate"]) for s in steps[:31]), 10)
    sup_tok_31 = sum(int(s["supervised_tokens_in_step"]) for s in steps[:31])
    samp_31 = sum(int(s["samples_in_step"]) for s in steps[:31])

    subprocess.run(
        [
            str(MLX_PYTHON),
            str(REPO_ROOT / "scripts/phase2/prepare_local_mlx_model.py"),
            "--base-model", str(BASE_MODEL_DIR),
            "--adapter-dir", str(STEP31_DIR),
            "--mlx-out", str(MLX_OUT),
            "--q-bits", "8",
            "--q-group-size", "64",
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )

    mlx_id_path = MLX_OUT / "mlx_conversion_identity.json"
    mlx_identity = json.loads(mlx_id_path.read_text(encoding="utf-8"))
    shutil.copy2(mlx_id_path, REPO_OUT / "mlx_conversion_identity.json")
    assert mlx_identity["merge_info"]["adapter_model_sha256"] == dl_sha

    e1_s1_sha = sha256_file(WORKSPACE_ROOT / "wp6-local-models/qwen3-8b-e1-mlx-q8/model-00001-of-00002.safetensors")
    a4d_final_s1_sha = sha256_file(WORKSPACE_ROOT / "wp6-local-models/qwen3-8b-e1-a4d-final-mlx-q8/model-00001-of-00002.safetensors")
    step31_s1_sha = sha256_file(MLX_OUT / "model-00001-of-00002.safetensors")
    assert step31_s1_sha != e1_s1_sha, "step_031 MLX weights identical to E1!"
    assert step31_s1_sha != a4d_final_s1_sha, "step_031 MLX weights identical to A4d-Final!"

    binding = {
        "schema_version": "stage-a4d-step031-provenance-binding-v1",
        "evaluation_role": "pi_authorized_supplemental_mid_training_dose_calibration_checkpoint",
        "pre_bound_formal_verdict_checkpoint": "checkpoints/final (A4d-Final, step_062)",
        "model_name": "E1-A4d-SurgicalClean-LowDose-Step031",
        "run_id": ts["run_id"],
        "seed": 20261222,
        "global_step": 31,
        "epoch": 1.0,
        "samples_consumed": samp_31,
        "supervised_tokens_consumed": sup_tok_31,
        "lr_at_step_31": steps[30]["learning_rate"],
        "cumulative_lr_sum": lr_sum_31,
        "lr_fraction_of_final": round(lr_sum_31 / 0.0002015, 4),
        "lora_delta_l2_from_e1": 0.281105,
        "step_031_adapter_model_sha256": dl_sha,
        "step_031_adapter_config_sha256": cfg_sha,
        "hf_persisted_dir": ep1_bak["remote_dir"],
        "hf_commit_oid": ep1_bak["hf_commit_oid"],
        "local_step031_adapter_dir": str(STEP31_DIR),
        "mlx_model_dir": str(MLX_OUT),
        "mlx_quantization": {"q_bits": 8, "q_group_size": 64},
        "mlx_config_sha256": mlx_identity["mlx_config_sha256"],
        "mlx_index_sha256": mlx_identity["mlx_index_sha256"],
        "mlx_shard1_sha256": step31_s1_sha,
        "mlx_differs_from_e1": True,
        "mlx_differs_from_a4d_final": True,
    }
    (REPO_OUT / "provenance_binding.json").write_text(json.dumps(binding, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(binding, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
