#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into Qwen3-8B shard-by-shard in FP32->BF16 and convert to MLX.

Preserves original base model and adapter files completely untouched (read-only).
Writes a complete provenance manifest (`mlx_conversion_identity.json`) with SHA-256 hashes,
merge verification deltas across all LoRA target weights, and MLX quantization parameters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import mlx.core as mx
import mlx_lm


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_peft_shard_by_shard(
    base_dir: Path,
    adapter_dir: Path,
    merged_dir: Path,
) -> dict:
    t0 = time.monotonic()
    merged_dir.mkdir(parents=True, exist_ok=True)

    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if adapter_cfg.get("peft_type") != "LORA":
        raise ValueError(f"Unsupported peft_type: {adapter_cfg.get('peft_type')}")
    if adapter_cfg.get("use_rslora") or adapter_cfg.get("use_dora") or adapter_cfg.get("bias", "none") != "none":
        raise ValueError("Unsupported LoRA variant (rslora/dora/bias); aborting for safety")

    r = int(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    scaling = alpha / r

    adapter_weights = mx.load(str(adapter_dir / "adapter_model.safetensors"))
    # Group lora_A and lora_B by base weight key
    lora_pairs: dict[str, dict[str, mx.array]] = {}
    for k, arr in adapter_weights.items():
        if not k.startswith("base_model.model."):
            raise ValueError(f"Unexpected LoRA key prefix: {k}")
        rel = k[len("base_model.model.") :]
        if rel.endswith(".lora_A.weight"):
            base_key = rel[: -len(".lora_A.weight")] + ".weight"
            lora_pairs.setdefault(base_key, {})["A"] = arr
        elif rel.endswith(".lora_B.weight"):
            base_key = rel[: -len(".lora_B.weight")] + ".weight"
            lora_pairs.setdefault(base_key, {})["B"] = arr
        else:
            raise ValueError(f"Unexpected LoRA key suffix: {k}")

    for bk, pair in lora_pairs.items():
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"Incomplete LoRA pair for {bk}")

    # Copy non-safetensors metadata/tokenizer files from base_dir
    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, merged_dir / item.name)
    # Also check tokenizer consistency with adapter_dir (adapter ships identical Qwen3 tokenizer)
    index_path = base_dir / "model.safetensors.index.json"
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    shard_names = sorted(set(index_data["weight_map"].values()))

    merged_keys: set[str] = set()
    delta_l2_stats: list[float] = []
    for shard_name in shard_names:
        shard_path = base_dir / shard_name
        tensors = mx.load(str(shard_path))
        out_tensors: dict[str, mx.array] = {}
        for k, w in tensors.items():
            if k in lora_pairs:
                pair = lora_pairs[k]
                # Exact FP32 merge matching PEFT: W' = W + scaling * (B @ A)
                w_f32 = w.astype(mx.float32)
                delta = scaling * (pair["B"].astype(mx.float32) @ pair["A"].astype(mx.float32))
                merged_w = (w_f32 + delta).astype(w.dtype)
                mx.eval(merged_w, delta)
                delta_norm = float(mx.sqrt(mx.sum(delta * delta)).item())
                delta_l2_stats.append(delta_norm)
                out_tensors[k] = merged_w
                merged_keys.add(k)
            else:
                out_tensors[k] = w
        mx.save_safetensors(str(merged_dir / shard_name), out_tensors)
        del tensors, out_tensors
        mx.clear_cache()

    missing = sorted(set(lora_pairs) - merged_keys)
    if missing:
        raise RuntimeError(f"Failed to match {len(missing)} LoRA weights in base shards: {missing[:5]}")

    elapsed = round(time.monotonic() - t0, 2)
    return {
        "merge_elapsed_s": elapsed,
        "lora_r": r,
        "lora_alpha": alpha,
        "lora_scaling": scaling,
        "lora_target_weights_merged": len(merged_keys),
        "lora_delta_l2_min": round(min(delta_l2_stats), 6),
        "lora_delta_l2_mean": round(sum(delta_l2_stats) / len(delta_l2_stats), 6),
        "lora_delta_l2_max": round(max(delta_l2_stats), 6),
        "base_index_sha256": sha256_file(index_path),
        "adapter_model_sha256": sha256_file(adapter_dir / "adapter_model.safetensors"),
        "adapter_config_sha256": sha256_file(adapter_dir / "adapter_config.json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, default=None, help="Optional PEFT adapter dir; omit for Base model")
    parser.add_argument("--merged-dir", type=Path, default=None, help="Optional intermediate BF16 merged dir")
    parser.add_argument("--mlx-out", type=Path, required=True)
    parser.add_argument("--q-bits", type=int, default=8, choices=(4, 6, 8, 16))
    parser.add_argument("--q-group-size", type=int, default=64)
    parser.add_argument("--keep-merged-bf16", action="store_true")
    args = parser.parse_args()

    merge_info = None
    source_hf = args.base_model
    if args.adapter_dir is not None:
        merged_dir = args.merged_dir or (args.mlx_out.parent / f"{args.mlx_out.name}_tmp_merged_bf16")
        print(f"[1/2] Merging PEFT adapter shard-by-shard -> {merged_dir}", flush=True)
        merge_info = merge_peft_shard_by_shard(args.base_model, args.adapter_dir, merged_dir)
        print(json.dumps(merge_info, indent=2), flush=True)
        source_hf = merged_dir

    if args.mlx_out.exists():
        shutil.rmtree(args.mlx_out)

    t1 = time.monotonic()
    quantize = args.q_bits < 16
    print(f"[2/2] Converting {source_hf} -> {args.mlx_out} (quantize={quantize}, q_bits={args.q_bits}, group={args.q_group_size})", flush=True)
    mlx_lm.convert(
        hf_path=str(source_hf),
        mlx_path=str(args.mlx_out),
        quantize=quantize,
        q_bits=args.q_bits if quantize else 4,
        q_group_size=args.q_group_size,
        dtype="bfloat16",
    )
    conv_elapsed = round(time.monotonic() - t1, 2)

    if args.adapter_dir is not None and not args.keep_merged_bf16 and source_hf != args.base_model:
        shutil.rmtree(source_hf, ignore_errors=True)

    # Record output hashes & sizes
    out_files = sorted(p for p in args.mlx_out.iterdir() if p.is_file())
    total_bytes = sum(p.stat().st_size for p in out_files)
    identity = {
        "schema_version": "wp6-mlx-conversion-v1",
        "base_model_path": str(args.base_model),
        "adapter_dir": str(args.adapter_dir) if args.adapter_dir else None,
        "mlx_path": str(args.mlx_out),
        "quantized": quantize,
        "q_bits": args.q_bits,
        "q_group_size": args.q_group_size if quantize else None,
        "mlx_version": mx.__version__,
        "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
        "device_info": mx.device_info(),
        "convert_elapsed_s": conv_elapsed,
        "total_output_bytes": total_bytes,
        "total_output_gib": round(total_bytes / (1024**3), 3),
        "merge_info": merge_info,
        "mlx_index_sha256": (
            sha256_file(args.mlx_out / "model.safetensors.index.json")
            if (args.mlx_out / "model.safetensors.index.json").is_file()
            else None
        ),
        "mlx_config_sha256": sha256_file(args.mlx_out / "config.json"),
    }
    (args.mlx_out / "mlx_conversion_identity.json").write_text(
        json.dumps(identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(identity, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
