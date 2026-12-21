#!/usr/bin/env python3
"""WP-A4c.2: Pull persisted lossless intermediate checkpoints M1 step_031 & M2 step_030
from private HF repo, strictly verify full SHA-256 + trainer_state + LoRA delta vs E1
+ exact cumulative dose from optimizer_steps.jsonl, convert to local Apple GPU MLX 8-bit
(q_bits=8, group_size=64), smoke-test inference, and archive provenance_binding.json.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
WS_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(WS_ROOT / "colab_ops"))

from hf_checkpoint import HFCheckpointStore
from training.sft_v2_data import sha256_file

BASE_MODEL_DIR = WS_ROOT / "models/Qwen3-8B"
E1_ADAPTER_FILE = REPO_ROOT / "experiments/phase1_final/e1_adapter/adapter_model.safetensors"
MLX_PYTHON = WS_ROOT / ".venv-mlx-gpu/bin/python"
A4C_RUNS = WS_ROOT / "phase2-stage-a4c-runs"
A4C_REPO = REPO_ROOT / "experiments/phase2/stage_a4c"
A4B_TRAIN = REPO_ROOT / "experiments/phase2/stage_a4b/training"

TARGETS = [
    {
        "key": "m1_step031",
        "model_name": "E1-A4c-M1-Step031",
        "source_model_key": "m1",
        "source_run_id": "a4b_m1_formal_l4_lossless_v2",
        "remote_rel_dir": "m1_formal_v2/checkpoints/step_031",
        "expected_step": 31,
        "expected_epoch": 1.0,
        "expected_adapter_sha256": "f63efa7f96077484d298b1a2828662cfa8223e645c056335f54f986608d634f5",
        "expected_hf_commit_oid": "65a9bb81b6c3ddf479b04892dc78a6452a0a8ced",
        "mlx_dirname": "qwen3-8b-e1-a4c-m1-step031-mlx-q8",
        "dataset_view": "View-A4b-Primary-rev1",
        "unique_tasks": 248,
    },
    {
        "key": "m2_step030",
        "model_name": "E1-A4c-M2-Step030",
        "source_model_key": "m2",
        "source_run_id": "a4b_m2_formal_l4_lossless_v2",
        "remote_rel_dir": "m2_formal_v2/checkpoints/step_030",
        "expected_step": 30,
        "expected_epoch": 2.0,
        "expected_adapter_sha256": "1d2c9abcc4ce1e0aa3fea3a3e75dfd5c1e8982b24aa3b6cc398cb8ebdd8a3c20",
        "expected_hf_commit_oid": "6bba5823752df1021324afecd15907b20a77ba5d",
        "mlx_dirname": "qwen3-8b-e1-a4c-m2-step030-mlx-q8",
        "dataset_view": "View3-A4a-rev1",
        "unique_tasks": 119,
        "hash_errata_note": (
            "Stage A4b Rev 1.4 report text contained a transcription typo ('598c4435...') for M2 step_030; "
            "authoritative m2/sft_v2_train_summary.json (epoch_backups[1]) and HF commit 6bba582375 both record "
            "the exact verified SHA-256 1d2c9abcc4ce1e0aa3fea3a3e75dfd5c1e8982b24aa3b6cc398cb8ebdd8a3c20."
        ),
    },
]


def find_e1_adapter_path() -> Path:
    candidates = [
        WS_ROOT / "models/e1-sft-adapter/adapter_model.safetensors",
        WS_ROOT / "phase2-stage-a4b-runs/hf_download_e1/adapter_model.safetensors",
        REPO_ROOT / "experiments/phase1_final/e1_adapter/adapter_model.safetensors",
    ]
    for p in candidates:
        if p.is_file():
            return p
    # Search workspace for exact E1 SHA-256
    for p in WS_ROOT.glob("**/adapter_model.safetensors"):
        try:
            if sha256_file(p) == "7669546df261ca3bb1012ba466c746c133580f29d7ca8e2d5cde7c960944f0fe":
                return p
        except Exception:
            continue
    raise FileNotFoundError("Could not locate frozen Phase I E1 adapter_model.safetensors (sha256=7669546d...)")


def compute_lora_delta_vs_e1(e1_path: Path, ckpt_path: Path) -> dict[str, Any]:
    """Compute exact L2 / MaxAbs parameter shift relative to frozen Phase I E1 using MLX python (has safetensors+numpy)."""
    code = f"""
import json, math
import numpy as np
from safetensors import safe_open
e1_p = {str(e1_path)!r}
ck_p = {str(ckpt_path)!r}
with safe_open(e1_p, framework="numpy") as fa, safe_open(ck_p, framework="numpy") as fb:
    ka, kb = sorted(fa.keys()), sorted(fb.keys())
    assert ka == kb, f"Key mismatch: {{len(ka)}} vs {{len(kb)}}"
    sq_diff = 0.0
    sq_e1 = 0.0
    sq_ck = 0.0
    max_abs = 0.0
    changed = 0
    for k in ka:
        ta = fa.get_tensor(k).astype(np.float64)
        tb = fb.get_tensor(k).astype(np.float64)
        d = tb - ta
        n2 = float(np.sum(d * d))
        sq_diff += n2
        sq_e1 += float(np.sum(ta * ta))
        sq_ck += float(np.sum(tb * tb))
        ma = float(np.max(np.abs(d)))
        if ma > max_abs:
            max_abs = ma
        if ma > 0.0:
            changed += 1
print(json.dumps({{
    "lora_tensors_total": len(ka),
    "lora_tensors_changed": changed,
    "e1_lora_l2_norm": round(math.sqrt(sq_e1), 6),
    "ckpt_lora_l2_norm": round(math.sqrt(sq_ck), 6),
    "delta_l2_vs_e1": round(math.sqrt(sq_diff), 6),
    "delta_max_abs_vs_e1": round(max_abs, 8),
}}))
"""
    res = subprocess.run([str(MLX_PYTHON), "-c", code], capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip())


def compute_dose_from_steps(source_model_key: str, target_step: int) -> dict[str, Any]:
    steps_file = A4B_TRAIN / source_model_key / "optimizer_steps.jsonl"
    rows = [json.loads(ln) for ln in steps_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sub = [r for r in rows if int(r["global_step"]) <= target_step]
    assert len(sub) == target_step, f"Expected {target_step} step rows, got {len(sub)}"
    last = sub[-1]
    lrs = [float(r["learning_rate"]) for r in sub if "learning_rate" in r and r["learning_rate"] is not None]
    all_lrs = [float(r["learning_rate"]) for r in rows if "learning_rate" in r and r["learning_rate"] is not None]
    losses = [float(r["loss"]) for r in sub if "loss" in r and r["loss"] is not None]
    gnorms = [float(r["grad_norm"]) for r in sub if "grad_norm" in r and r["grad_norm"] is not None]
    return {
        "completed_optimizer_steps": target_step,
        "total_planned_steps": len(rows),
        "fraction_of_planned_steps": round(target_step / len(rows), 4),
        "epoch_at_checkpoint": round(float(last["epoch"]), 6),
        "cumulative_samples": int(last["cumulative_samples"]),
        "cumulative_supervised_tokens": int(last["cumulative_supervised_tokens"]),
        "cumulative_input_tokens": int(last["cumulative_input_tokens"]),
        "lr_step1": lrs[0] if lrs else None,
        "lr_peak_observed": max(lrs) if lrs else None,
        "lr_at_checkpoint_step": lrs[-1] if lrs else None,
        "cumulative_lr_sum": round(sum(lrs), 10) if lrs else None,
        "cumulative_lr_sum_full_93": round(sum(all_lrs), 10) if all_lrs else None,
        "cumulative_lr_fraction_of_93": round(sum(lrs) / sum(all_lrs), 4) if (lrs and all_lrs) else None,
        "mean_step_loss_up_to_ckpt": round(sum(losses) / len(losses), 6) if losses else None,
        "step_loss_at_ckpt": round(losses[-1], 6) if losses else None,
        "mean_grad_norm_up_to_ckpt": round(sum(gnorms) / len(gnorms), 6) if gnorms else None,
        "wall_time_s_at_ckpt": round(float(last.get("wall_time_s", 0.0)), 3),
    }


def smoke_test_mlx_model(mlx_dir: Path) -> dict[str, Any]:
    code = f"""
import json, time
import mlx.core as mx
from mlx_lm import load, generate
t0 = time.monotonic()
model, tokenizer = load({str(mlx_dir)!r})
load_s = time.monotonic() - t0
msgs = [
    {{"role": "system", "content": "You are a helpful shopping agent."}},
    {{"role": "user", "content": "我想买一双黑色运动鞋，预算200元以内。"}},
]
prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
t1 = time.monotonic()
out = generate(model, tokenizer, prompt=prompt, max_tokens=24, verbose=False)
gen_s = time.monotonic() - t1
mx.clear_cache()
print(json.dumps({{
    "smoke_passed": True,
    "load_s": round(load_s, 3),
    "gen_s": round(gen_s, 3),
    "sample_output_prefix": out[:120],
}}, ensure_ascii=False))
"""
    res = subprocess.run([str(MLX_PYTHON), "-c", code], capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip())


def main() -> int:
    e1_adapter_path = find_e1_adapter_path()
    e1_adapter_sha = sha256_file(e1_adapter_path)
    assert e1_adapter_sha == "7669546df261ca3bb1012ba466c746c133580f29d7ca8e2d5cde7c960944f0fe"
    print(f"[INIT] Verified frozen Phase I E1 adapter at {e1_adapter_path} (sha256={e1_adapter_sha})", flush=True)

    e1_mlx_s1 = WS_ROOT / "wp6-local-models/qwen3-8b-e1-mlx-q8/model-00001-of-00002.safetensors"
    e1_mlx_s1_sha = sha256_file(e1_mlx_s1)

    store = HFCheckpointStore(run_prefix="stage_a4b")
    summary_all: dict[str, Any] = {}

    for spec in TARGETS:
        key = spec["key"]
        src_key = spec["source_model_key"]
        dl_root = A4C_RUNS / "hf_checkpoints" / key
        dl_root.mkdir(parents=True, exist_ok=True)
        out_repo = A4C_REPO / "checkpoints" / key
        out_repo.mkdir(parents=True, exist_ok=True)

        print(f"\n=== [{spec['model_name']}] Pulling stage_a4b/{spec['remote_rel_dir']} from HF ===", flush=True)
        store.download_dir(spec["remote_rel_dir"], dl_root)
        ckpt_dir = dl_root / "stage_a4b" / spec["remote_rel_dir"]
        adapter_file = ckpt_dir / "adapter_model.safetensors"
        cfg_file = ckpt_dir / "adapter_config.json"
        ts_file = ckpt_dir / "trainer_state.json"
        assert adapter_file.is_file() and cfg_file.is_file() and ts_file.is_file()

        # Verify against A4b authoritative sft_v2_train_summary.json
        a4b_sum = json.loads((A4B_TRAIN / src_key / "sft_v2_train_summary.json").read_text(encoding="utf-8"))
        a4b_rrc = json.loads((A4B_TRAIN / src_key / "resolved_runtime_config.json").read_text(encoding="utf-8"))
        assert a4b_sum["run_id"] == spec["source_run_id"]
        assert a4b_sum["grad_parity_check"]["passed"] is True
        assert a4b_sum["grad_parity_check"]["activation_offloading_backend"] == "pytorch_sync_save_on_cpu"

        backup_rec = [b for b in a4b_sum["epoch_backups"] if int(b["global_step"]) == spec["expected_step"]]
        assert len(backup_rec) == 1
        backup_rec = backup_rec[0]

        dl_sha = sha256_file(adapter_file)
        dl_cfg_sha = sha256_file(cfg_file)
        assert dl_sha == spec["expected_adapter_sha256"] == backup_rec["adapter_sha256"], (
            f"SHA mismatch for {key}: dl={dl_sha} vs summary={backup_rec['adapter_sha256']}"
        )
        assert dl_sha != a4b_sum["final_adapter_model_sha256"], "Accidentally pulled final checkpoint!"
        assert dl_sha != "0635108586aa04a89d9b7c68f07e44e2396a2bf8c9a80ab0f5c41f755674f304", "Invalidated M1!"

        ts = json.loads(ts_file.read_text(encoding="utf-8"))
        assert int(ts["global_step"]) == spec["expected_step"], f"global_step mismatch: {ts['global_step']}"
        assert abs(float(ts["epoch"]) - spec["expected_epoch"]) < 1e-4, f"epoch mismatch: {ts['epoch']}"
        print(f"[VERIFIED] {spec['model_name']} global_step={ts['global_step']} epoch={ts['epoch']} sha256={dl_sha}", flush=True)

        # Compute exact LoRA parameter shift vs E1 & exact dose from optimizer_steps.jsonl
        lora_shift = compute_lora_delta_vs_e1(e1_adapter_path, adapter_file)
        dose = compute_dose_from_steps(src_key, spec["expected_step"])
        print(f"[DOSE] delta_l2_vs_e1={lora_shift['delta_l2_vs_e1']} | samples={dose['cumulative_samples']} | sup_tok={dose['cumulative_supervised_tokens']} | lr_end={dose['lr_at_checkpoint_step']}", flush=True)

        # Convert to MLX 8-bit (q_bits=8, group_size=64)
        mlx_out = WS_ROOT / "wp6-local-models" / spec["mlx_dirname"]
        if (mlx_out / "mlx_conversion_identity.json").is_file():
            existing_id = json.loads((mlx_out / "mlx_conversion_identity.json").read_text(encoding="utf-8"))
            if existing_id.get("merge_info", {}).get("adapter_model_sha256") == dl_sha:
                print(f"[MLX] Existing verified MLX dir matches exact SHA-256 -> reusing {mlx_out}", flush=True)
            else:
                shutil.rmtree(mlx_out)
        if not (mlx_out / "mlx_conversion_identity.json").is_file():
            print(f"[MLX] Converting {BASE_MODEL_DIR} + {ckpt_dir} -> {mlx_out} ...", flush=True)
            subprocess.run(
                [
                    str(MLX_PYTHON),
                    str(REPO_ROOT / "scripts/phase2/prepare_local_mlx_model.py"),
                    "--base-model", str(BASE_MODEL_DIR),
                    "--adapter-dir", str(ckpt_dir),
                    "--mlx-out", str(mlx_out),
                    "--q-bits", "8",
                    "--q-group-size", "64",
                ],
                cwd=str(REPO_ROOT),
                check=True,
            )

        mlx_id = json.loads((mlx_out / "mlx_conversion_identity.json").read_text(encoding="utf-8"))
        assert mlx_id["merge_info"]["adapter_model_sha256"] == dl_sha
        shutil.copy2(mlx_out / "mlx_conversion_identity.json", out_repo / "mlx_conversion_identity.json")
        shutil.copy2(ts_file, out_repo / "trainer_state.json")

        mlx_s1_sha = sha256_file(mlx_out / "model-00001-of-00002.safetensors")
        mlx_s2_sha = sha256_file(mlx_out / "model-00002-of-00002.safetensors")
        assert mlx_s1_sha != e1_mlx_s1_sha, "Converted MLX weights identical to frozen E1!"

        # Check differs from corresponding Final MLX weights too
        final_mlx_s1 = WS_ROOT / f"wp6-local-models/qwen3-8b-e1-a4b-{src_key}-mlx-q8/model-00001-of-00002.safetensors"
        final_s1_sha = sha256_file(final_mlx_s1) if final_mlx_s1.is_file() else None
        if final_s1_sha:
            assert mlx_s1_sha != final_s1_sha, "Intermediate MLX weights identical to Final!"

        # Quick MLX load & inference smoke test
        smoke = smoke_test_mlx_model(mlx_out)
        assert smoke["smoke_passed"] is True
        print(f"[SMOKE] {spec['model_name']} loaded in {smoke['load_s']}s, sample: {smoke['sample_output_prefix']!r}", flush=True)

        binding = {
            "schema_version": "stage-a4c-provenance-binding-v1",
            "model_key": key,
            "model_name": spec["model_name"],
            "source_stage": "Phase II Stage A4b (Lossless SFT-V2)",
            "source_run_id": spec["source_run_id"],
            "source_is_lossless_verified": True,
            "source_grad_parity_backend": a4b_sum["grad_parity_check"]["activation_offloading_backend"],
            "source_grad_parity_passed": True,
            "source_dataset_view": spec["dataset_view"],
            "source_unique_tasks": spec["unique_tasks"],
            "init_base_config_sha256": a4b_rrc["base_model_verified_sha256"]["config.json"],
            "init_base_index_sha256": a4b_rrc["base_model_verified_sha256"]["model.safetensors.index.json"],
            "init_e1_adapter_model_sha256": e1_adapter_sha,
            "checkpoint_global_step": int(ts["global_step"]),
            "checkpoint_epoch": float(ts["epoch"]),
            "hf_persisted_dir": f"stage_a4b/{spec['remote_rel_dir']}",
            "hf_commit_oid": backup_rec["hf_commit_oid"],
            "adapter_model_sha256": dl_sha,
            "adapter_config_sha256": dl_cfg_sha,
            "local_adapter_dir": str(ckpt_dir),
            "lora_shift_vs_frozen_e1": lora_shift,
            "training_dose_at_checkpoint": dose,
            "mlx_model_dir": str(mlx_out),
            "mlx_quantization": {"q_bits": mlx_id["q_bits"], "q_group_size": mlx_id["q_group_size"]},
            "mlx_config_sha256": mlx_id["mlx_config_sha256"],
            "mlx_index_sha256": mlx_id["mlx_index_sha256"],
            "mlx_shard1_sha256": mlx_s1_sha,
            "mlx_shard2_sha256": mlx_s2_sha,
            "mlx_differs_from_e1": True,
            "mlx_differs_from_final": (mlx_s1_sha != final_s1_sha) if final_s1_sha else None,
            "mlx_inference_smoke": smoke,
        }
        if "hash_errata_note" in spec:
            binding["hash_errata_note"] = spec["hash_errata_note"]
        (out_repo / "provenance_binding.json").write_text(
            json.dumps(binding, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        summary_all[key] = binding

    print("\n=== ALL STAGE A4c CHECKPOINTS VERIFIED & CONVERTED ===")
    for k, b in summary_all.items():
        print(
            f"  {b['model_name']}: step={b['checkpoint_global_step']} ep={b['checkpoint_epoch']} "
            f"adapter_sha={b['adapter_model_sha256'][:16]}... delta_l2={b['lora_shift_vs_frozen_e1']['delta_l2_vs_e1']} "
            f"mlx_s1={b['mlx_shard1_sha256'][:16]}..."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
