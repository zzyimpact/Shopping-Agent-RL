#!/usr/bin/env python3
"""Stage A4b WP-A4b.6: Summarize M1 & M2 training dynamics, LR/warmup/grad_norm/loss curves,
LoRA displacement, and 4-model (E1, A4a, M1, M2) Thought/Action/EOS NLL diagnostics across
common frozen slices (View3-A4a-rev1 119, A3.2-New 129 [M1-seen / M2-unseen], Heldout-19 [unseen all]).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = REPO_ROOT / "experiments/phase2/stage_a4b/training"


def summarize_steps(steps_path: Path) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in steps_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    losses = [float(r["loss"]) for r in rows]
    gnorms = [float(r["grad_norm"]) for r in rows if r.get("grad_norm") is not None]
    lrs = [float(r["learning_rate"]) for r in rows]
    samples = [int(r["samples_in_step"]) for r in rows]
    sup_toks = [int(r["supervised_tokens_in_step"]) for r in rows]
    inp_toks = [int(r["input_tokens_in_step"]) for r in rows]

    # Identify tail partial batches (samples_in_step < 8)
    partial_steps = [(r["global_step"], r["epoch"], r["samples_in_step"]) for r in rows if r["samples_in_step"] < 8]
    # Epoch-level averages
    by_ep: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        ep_idx = max(1, int(math.ceil(r["epoch"]))) if r["epoch"] > 0 else 1
        by_ep.setdefault(ep_idx, []).append(r)

    return {
        "total_steps": len(rows),
        "total_samples": sum(samples),
        "total_supervised_tokens": sum(sup_toks),
        "total_input_tokens": sum(inp_toks),
        "partial_batch_count": len(partial_steps),
        "partial_batches": partial_steps,
        "loss": {
            "step_1": losses[0],
            "step_5_end_warmup": losses[4] if len(losses) >= 5 else None,
            "step_31": losses[30] if len(losses) >= 31 else None,
            "step_62": losses[61] if len(losses) >= 62 else None,
            "step_93_final": losses[-1],
            "mean_all": round(sum(losses) / len(losses), 6),
            "mean_first_10": round(sum(losses[:10]) / min(10, len(losses)), 6),
            "mean_last_10": round(sum(losses[-10:]) / min(10, len(losses)), 6),
            "min": min(losses),
            "max": max(losses),
        },
        "grad_norm": {
            "min": round(min(gnorms), 4),
            "median": round(statistics.median(gnorms), 4),
            "mean": round(sum(gnorms) / len(gnorms), 4),
            "max": round(max(gnorms), 4),
        },
        "lr_schedule": {
            "step_1": lrs[0],
            "step_5": lrs[4] if len(lrs) >= 5 else None,
            "step_6": lrs[5] if len(lrs) >= 6 else None,
            "peak_lr": max(lrs),
            "peak_step": lrs.index(max(lrs)) + 1,
            "final_lr": lrs[-1],
        },
    }


import math


def main() -> int:
    baselines = json.loads((TRAIN_DIR / "nll_baselines_e1_and_a4a.json").read_text(encoding="utf-8"))
    m1_nll_wrap = json.loads((TRAIN_DIR / "m1/nll_m1_final.json").read_text(encoding="utf-8"))
    m2_nll_wrap = json.loads((TRAIN_DIR / "m2/nll_m2_final.json").read_text(encoding="utf-8"))

    m1_sum = json.loads((TRAIN_DIR / "m1/sft_v2_train_summary.json").read_text(encoding="utf-8"))
    m2_sum = json.loads((TRAIN_DIR / "m2/sft_v2_train_summary.json").read_text(encoding="utf-8"))
    m1_steps = summarize_steps(TRAIN_DIR / "m1/optimizer_steps.jsonl")
    m2_steps = summarize_steps(TRAIN_DIR / "m2/optimizer_steps.jsonl")

    nll_models = {
        "e1": baselines["e1_orig"],
        "a4a": baselines["a4a_export"],
        "m1": m1_nll_wrap["final_nll"],
        "m2": m2_nll_wrap["final_nll"],
    }

    def _compare_dict(section: str) -> dict[str, Any]:
        keys = sorted(set().union(*(m[section].keys() for m in nll_models.values())))
        out = {}
        for k in keys:
            entry: dict[str, Any] = {}
            for mk, mdata in nll_models.items():
                if k in mdata[section]:
                    entry[mk] = mdata[section][k]
            if "e1" in entry and "m1" in entry and "m2" in entry:
                for metric in ("mean_nll", "thought_mean_nll", "action_mean_nll"):
                    if entry["e1"].get(metric) is not None and entry["m1"].get(metric) is not None:
                        entry[f"delta_m1_vs_e1_{metric}"] = round(entry["m1"][metric] - entry["e1"][metric], 6)
                    if entry["e1"].get(metric) is not None and entry["m2"].get(metric) is not None:
                        entry[f"delta_m2_vs_e1_{metric}"] = round(entry["m2"][metric] - entry["e1"][metric], 6)
                    if entry["m2"].get(metric) is not None and entry["m1"].get(metric) is not None:
                        entry[f"delta_m1_vs_m2_{metric}"] = round(entry["m1"][metric] - entry["m2"][metric], 6)
                    if "a4a" in entry and entry["a4a"].get(metric) is not None and entry["m2"].get(metric) is not None:
                        entry[f"delta_m2_vs_a4a_{metric}"] = round(entry["m2"][metric] - entry["a4a"][metric], 6)
            out[k] = entry
        return out

    summary = {
        "schema_version": "stage-a4b-training-and-nll-summary-v1",
        "training_comparison": {
            "m1": {
                "run_id": m1_sum["run_id"],
                "global_step": m1_sum["global_step"],
                "training_loss": m1_sum["training_loss"],
                "train_wall_time_s": m1_sum["train_wall_time_s"],
                "cuda_max_memory_allocated_mb": m1_sum["cuda_max_memory_allocated_mb"],
                "lora_delta_l2_norm": m1_sum["lora_delta_l2_norm"],
                "lora_delta_max_abs": m1_sum["lora_delta_max_abs"],
                "pre_train_lora_l2_norm": m1_sum["pre_train_lora_l2_norm"],
                "post_train_lora_l2_norm": m1_sum["post_train_lora_l2_norm"],
                "final_adapter_model_sha256": m1_sum["final_adapter_model_sha256"],
                "step_dynamics": m1_steps,
            },
            "m2": {
                "run_id": m2_sum["run_id"],
                "global_step": m2_sum["global_step"],
                "training_loss": m2_sum["training_loss"],
                "train_wall_time_s": m2_sum["train_wall_time_s"],
                "cuda_max_memory_allocated_mb": m2_sum["cuda_max_memory_allocated_mb"],
                "lora_delta_l2_norm": m2_sum["lora_delta_l2_norm"],
                "lora_delta_max_abs": m2_sum["lora_delta_max_abs"],
                "pre_train_lora_l2_norm": m2_sum["pre_train_lora_l2_norm"],
                "post_train_lora_l2_norm": m2_sum["post_train_lora_l2_norm"],
                "final_adapter_model_sha256": m2_sum["final_adapter_model_sha256"],
                "step_dynamics": m2_steps,
            },
            "step_count_exact_match": m1_sum["global_step"] == m2_sum["global_step"] == 93,
            "lr_schedule_exact_match": m1_steps["lr_schedule"] == m2_steps["lr_schedule"],
            "m2_minus_m1_supervised_tokens": m2_steps["total_supervised_tokens"] - m1_steps["total_supervised_tokens"],
            "m2_minus_m1_input_tokens": m2_steps["total_input_tokens"] - m1_steps["total_input_tokens"],
        },
        "nll_4models_comparison": {
            "provenance": {
                "e1_adapter_sha256": baselines["e1_adapter_sha256"],
                "a4a_adapter_sha256": baselines["a4a_adapter_sha256"],
                "m1_adapter_sha256": m1_nll_wrap["exact_bound_adapter_sha256"],
                "m2_adapter_sha256": m2_nll_wrap["exact_bound_adapter_sha256"],
            },
            "by_slice": _compare_dict("by_slice"),
            "by_data_origin": _compare_dict("by_data_origin"),
            "by_capability_bucket": _compare_dict("by_capability_bucket"),
            "by_fine_bucket": _compare_dict("by_fine_bucket"),
            "by_slice_and_fine_bucket": _compare_dict("by_slice_and_fine_bucket"),
        },
    }
    out_p = TRAIN_DIR / "training_and_nll_4models_summary.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Wrote", out_p)
    for sl, d in summary["nll_4models_comparison"]["by_slice"].items():
        print(f"\nSlice {sl} (n={d['e1']['samples']}, tok={d['e1']['tokens']}):")
        for mk in ("e1", "a4a", "m1", "m2"):
            v = d[mk]
            print(f"  {mk:4s}: total={v['mean_nll']:.4f} | thought={v['thought_mean_nll']:.4f} | action={v['action_mean_nll']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
