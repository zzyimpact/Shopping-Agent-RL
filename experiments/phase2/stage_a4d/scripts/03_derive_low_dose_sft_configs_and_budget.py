#!/usr/bin/env python3
"""WP-A4d.5 & WP-A4d.6: Derive Lossless Low-Dose SFT Training Configurations, Resource Budget & Draft Contracts.

Strictly read-only CPU derivation grounded in actual Stage A4a / A4b / A4c optimizer logs,
VRAM telemetry, Qwen3-8B tokenized candidate view projections, and HF Transformers linear warmup math.
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
A4D_DIR = REPO_ROOT / "experiments/phase2/stage_a4d"
DOSE_DIR = A4D_DIR / "training_dose_and_budget"
CONTRACT_DIR = A4D_DIR / "contracts"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def hf_linear_lr_schedule(total_steps: int, peak_lr: float, warmup_ratio: float) -> tuple[int, list[float]]:
    """Exact HuggingFace get_linear_schedule_with_warmup step LR sequence.

    Note verified against transformers==4.57.6 logs in A4a & A4b:
    Trainer logs the LR used for optimizer step s in {1..total_steps} BEFORE scheduler.step()
    at step s=1 (i.e., step_idx = s - 1 = 0 -> factor 0 / warmup_steps = 0.0!).
    Peak LR is reached at step s = warmup_steps + 1, and decays linearly to
    peak_lr * 1 / (total_steps - warmup_steps) at step s = total_steps (and 0.0 after).
    """
    warmup_steps = math.ceil(total_steps * warmup_ratio)
    lrs: list[float] = []
    for s in range(1, total_steps + 1):
        idx = s - 1
        if warmup_steps > 0 and idx < warmup_steps:
            lr = peak_lr * (idx / float(warmup_steps))
        else:
            denom = max(1, total_steps - warmup_steps)
            lr = peak_lr * max(0.0, float(total_steps - idx) / float(denom))
        lrs.append(lr)
    return warmup_steps, lrs


def monte_carlo_task_lr_distribution(
    n_tasks: int,
    batch_size: int,
    epochs: int,
    step_lrs: list[float],
    n_trials: int = 5000,
    seed: int = 20260410,
) -> dict[str, Any]:
    """Simulate per-task cumulative LR exposure across independent epoch shuffles."""
    assert n_tasks % batch_size == 0, "Assumes exact batch divisibility (248 = 31 * 8)"
    steps_per_ep = n_tasks // batch_size
    assert len(step_lrs) == epochs * steps_per_ep
    rng = random.Random(seed)
    all_cvs: list[float] = []
    zero_task_counts: list[int] = []
    under_25pct_median_counts: list[int] = []
    pooled_norm_exposures: list[float] = []

    mean_task_lr = sum(step_lrs) / float(steps_per_ep)
    for _ in range(n_trials):
        acc = [0.0] * n_tasks
        for ep in range(epochs):
            perm = list(range(n_tasks))
            rng.shuffle(perm)
            for b in range(steps_per_ep):
                lr_val = step_lrs[ep * steps_per_ep + b]
                for tid in perm[b * batch_size : (b + 1) * batch_size]:
                    acc[tid] += lr_val
        med = statistics.median(acc)
        sd = statistics.pstdev(acc)
        all_cvs.append(sd / mean_task_lr if mean_task_lr > 0 else 0.0)
        zero_task_counts.append(sum(1 for x in acc if x == 0.0))
        under_25pct_median_counts.append(sum(1 for x in acc if x < 0.25 * med))
        if len(pooled_norm_exposures) < 50000:
            pooled_norm_exposures.extend(x / mean_task_lr for x in acc)

    pooled_sorted = sorted(pooled_norm_exposures)
    m = len(pooled_sorted)
    return {
        "n_tasks": n_tasks,
        "epochs": epochs,
        "total_steps": len(step_lrs),
        "mean_task_cum_lr": round(mean_task_lr, 10),
        "zero_lr_tasks_per_run_mean": round(statistics.mean(zero_task_counts), 3),
        "under_25pct_median_tasks_per_run_mean": round(statistics.mean(under_25pct_median_counts), 3),
        "per_task_lr_cv_mean": round(statistics.mean(all_cvs), 4),
        "normalized_task_lr_quantiles": {
            "min": round(pooled_sorted[0], 4),
            "p05": round(pooled_sorted[int(0.05 * m)], 4),
            "p25": round(pooled_sorted[int(0.25 * m)], 4),
            "p50": round(pooled_sorted[int(0.50 * m)], 4),
            "p75": round(pooled_sorted[int(0.75 * m)], 4),
            "p95": round(pooled_sorted[int(0.95 * m)], 4),
            "max": round(pooled_sorted[-1], 4),
        },
    }


def main() -> int:
    DOSE_DIR.mkdir(parents=True, exist_ok=True)
    CONTRACT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load historical optimizer logs & verify exact HF LR formula (0.0 error check)
    a4a_steps = read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4a/training/optimizer_steps.jsonl")
    a4a_sum = json.loads((REPO_ROOT / "experiments/phase2/stage_a4a/training/sft_v2_train_summary.json").read_text())
    m1_steps = read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4b/training/m1/optimizer_steps.jsonl")
    m1_sum = json.loads((REPO_ROOT / "experiments/phase2/stage_a4b/training/m1/sft_v2_train_summary.json").read_text())
    m2_steps = read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4b/training/m2/optimizer_steps.jsonl")
    m2_sum = json.loads((REPO_ROOT / "experiments/phase2/stage_a4b/training/m2/sft_v2_train_summary.json").read_text())

    _, sim_a4a_lrs = hf_linear_lr_schedule(30, 1.0e-5, 0.0)
    _, sim_m1_lrs = hf_linear_lr_schedule(93, 2.0e-5, 0.05)
    max_err_a4a = max(abs(a - b["learning_rate"]) for a, b in zip(sim_a4a_lrs, a4a_steps))
    max_err_m1 = max(abs(a - b["learning_rate"]) for a, b in zip(sim_m1_lrs, m1_steps))
    assert max_err_a4a < 1e-14 and max_err_m1 < 1e-14, f"LR formula mismatch: {max_err_a4a}, {max_err_m1}"

    historical_checkpoints = [
        {
            "checkpoint_id": "E1 (Frozen Anchor)",
            "data_view": "Phase1-Frozen-2659",
            "lossless_gradient": True,
            "steps": 0,
            "epochs": 0.0,
            "peak_lr": 0.0,
            "warmup_ratio": 0.0,
            "sum_lr": 0.0,
            "cum_samples": 0,
            "cum_supervised_tokens": 0,
            "lora_delta_l2": 0.0,
            "displacement_per_sum_lr": None,
            "schedule_completed": True,
            "dev256_s1_r_succ_pct": 60.55,
            "dev256_2seed_r_succ_pct": 60.94,
            "dev256_s1_non_buy_pct": 6.25,
            "dev256_2seed_non_buy_pct": 6.05,
        },
        {
            "checkpoint_id": "E1-A4a (Async Offload Bug)",
            "data_view": "View3-A4a-rev1 (N=119)",
            "lossless_gradient": False,
            "steps": 30,
            "epochs": 2.0,
            "peak_lr": 1.0e-5,
            "warmup_ratio": 0.0,
            "sum_lr": round(sum(x["learning_rate"] for x in a4a_steps), 10),
            "cum_samples": a4a_sum["total_samples_consumed"],
            "cum_supervised_tokens": a4a_sum["total_supervised_tokens_consumed"],
            "lora_delta_l2": a4a_sum["lora_delta_l2_norm"],
            "displacement_per_sum_lr": round(a4a_sum["lora_delta_l2_norm"] / sum(x["learning_rate"] for x in a4a_steps), 2),
            "schedule_completed": True,
            "dev256_s1_r_succ_pct": 60.94,
            "dev256_2seed_r_succ_pct": 62.50,
            "dev256_s1_non_buy_pct": 4.69,
            "dev256_2seed_non_buy_pct": 5.27,
        },
        {
            "checkpoint_id": "M2-30 (Mid-Schedule Truncated)",
            "data_view": "View3-A4a-rev1 (N=119)",
            "lossless_gradient": True,
            "steps": 30,
            "epochs": 2.0,
            "peak_lr": 2.0e-5,
            "warmup_ratio": 0.05,
            "sum_lr": round(sum(x["learning_rate"] for x in m2_steps[:30]), 10),
            "cum_samples": m2_steps[29]["cumulative_samples"],
            "cum_supervised_tokens": m2_steps[29]["cumulative_supervised_tokens"],
            "lora_delta_l2": 0.764731,
            "displacement_per_sum_lr": round(0.764731 / sum(x["learning_rate"] for x in m2_steps[:30]), 2),
            "schedule_completed": False,
            "lr_at_stop": round(m2_steps[29]["learning_rate"], 10),
            "dev256_s1_r_succ_pct": 59.38,
            "dev256_2seed_r_succ_pct": None,
            "dev256_s1_non_buy_pct": 16.80,
            "dev256_2seed_non_buy_pct": None,
        },
        {
            "checkpoint_id": "M1-31 (Mid-Schedule Truncated)",
            "data_view": "View-A4b-Primary-rev1 (N=248)",
            "lossless_gradient": True,
            "steps": 31,
            "epochs": 1.0,
            "peak_lr": 2.0e-5,
            "warmup_ratio": 0.05,
            "sum_lr": round(sum(x["learning_rate"] for x in m1_steps[:31]), 10),
            "cum_samples": m1_steps[30]["cumulative_samples"],
            "cum_supervised_tokens": m1_steps[30]["cumulative_supervised_tokens"],
            "lora_delta_l2": 0.784819,
            "displacement_per_sum_lr": round(0.784819 / sum(x["learning_rate"] for x in m1_steps[:31]), 2),
            "schedule_completed": False,
            "lr_at_stop": round(m1_steps[30]["learning_rate"], 10),
            "dev256_s1_r_succ_pct": 57.42,
            "dev256_2seed_r_succ_pct": None,
            "dev256_s1_non_buy_pct": 16.41,
            "dev256_2seed_non_buy_pct": None,
        },
        {
            "checkpoint_id": "M1-Final (High-Dose Lossless)",
            "data_view": "View-A4b-Primary-rev1 (N=248)",
            "lossless_gradient": True,
            "steps": 93,
            "epochs": 3.0,
            "peak_lr": 2.0e-5,
            "warmup_ratio": 0.05,
            "sum_lr": round(sum(x["learning_rate"] for x in m1_steps), 10),
            "cum_samples": m1_sum["total_samples_consumed"],
            "cum_supervised_tokens": m1_sum["total_supervised_tokens_consumed"],
            "lora_delta_l2": m1_sum["lora_delta_l2_norm"],
            "displacement_per_sum_lr": round(m1_sum["lora_delta_l2_norm"] / sum(x["learning_rate"] for x in m1_steps), 2),
            "schedule_completed": True,
            "dev256_s1_r_succ_pct": 60.55,
            "dev256_2seed_r_succ_pct": 58.01,
            "dev256_s1_non_buy_pct": 21.09,
            "dev256_2seed_non_buy_pct": 21.09,
        },
        {
            "checkpoint_id": "M2-Final* (High-Dose Lossless)",
            "data_view": "View3-A4a-rev1 (N=119)",
            "lossless_gradient": True,
            "steps": 93,
            "epochs": round(m2_sum["metrics"]["epoch"], 4),
            "peak_lr": 2.0e-5,
            "warmup_ratio": 0.05,
            "sum_lr": round(sum(x["learning_rate"] for x in m2_steps), 10),
            "cum_samples": m2_sum["total_samples_consumed"],
            "cum_supervised_tokens": m2_sum["total_supervised_tokens_consumed"],
            "lora_delta_l2": m2_sum["lora_delta_l2_norm"],
            "displacement_per_sum_lr": round(m2_sum["lora_delta_l2_norm"] / sum(x["learning_rate"] for x in m2_steps), 2),
            "schedule_completed": True,
            "dev256_s1_r_succ_pct": 56.64,
            "dev256_2seed_r_succ_pct": 58.40,
            "dev256_s1_non_buy_pct": 21.09,
            "dev256_2seed_non_buy_pct": 22.66,
        },
    ]

    # Empirical lossless displacement scaling calibration:
    # Across the 4 lossless points, k_eff = ||dW||_2 / sum(lr) is ~1614-1621 at 30-31 steps (1-2 epochs)
    # and ~1375-1394 at 93 steps (3-6.2 epochs, slight multi-epoch cancellation + weight_decay=0.01).
    # Power-law fit through lossless points: log(dW) = log(a) + b * log(sum_lr)
    lossless_pts = [c for c in historical_checkpoints if c["lossless_gradient"] and c["steps"] > 0]
    xs = [math.log(c["sum_lr"]) for c in lossless_pts]
    ys = [math.log(c["lora_delta_l2"]) for c in lossless_pts]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    b_pow = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a_pow = math.exp(my - b_pow * mx)

    def project_lossless_displacement(sum_lr: float, epochs: int) -> dict[str, float]:
        # Conservative empirical interval: linear early-epoch slope [1375, 1680] & power-law point estimate
        # Note: for 2-epoch full decay (62 steps), cancellation is slightly greater than 1-ep 31-step
        # but less than 3-ep 93-step -> k_eff expected in [1400, 1680] (power-law exponent ~0.77 gives upper bound if sublinear).
        lin_low = 1380.0 * sum_lr
        lin_mid = (1560.0 if epochs <= 2 else 1450.0) * sum_lr
        pow_est = a_pow * (sum_lr ** b_pow)
        hi = max(1680.0 * sum_lr, min(pow_est, 1820.0 * sum_lr))
        return {
            "linear_low_k1380": round(lin_low, 4),
            "empirical_point_est": round(0.5 * (lin_mid + min(pow_est, 1750.0 * sum_lr)), 4),
            "upper_bound": round(hi, 4),
            "power_law_raw": round(pow_est, 4),
        }

    # Load candidate view exact token counts from script 02 output
    cand_comp = json.loads((A4D_DIR / "candidate_views/candidate_views_comparison.json").read_text())
    view_b = next(v for v in cand_comp["verified_exact_views"] if "Direction B-Primary" in v["view_name"])
    view_a = next(v for v in cand_comp["verified_exact_views"] if "Direction A:" in v["view_name"])

    # 2. Evaluate 5 candidate low-dose schedules on N=248 (EffBS=8 -> 31 steps/epoch, 0 tail batch)
    raw_schedules = [
        ("S1_1Ep_31steps_lr1.1e-5", "1.0 Ep / 31 Steps / Peak 1.1e-5 (Single-Pass Decay)", 1, 31, 1.1e-5, 0.05, False),
        ("S2_2Ep_62steps_lr5.0e-6", "2.0 Ep / 62 Steps / Peak 5.0e-6 (Exact A4a sum_lr Match)", 2, 62, 5.0e-6, 0.032, False),
        ("S3_2Ep_62steps_lr6.5e-6_PRIMARY", "2.0 Ep / 62 Steps / Peak 6.5e-6 (RECOMMENDED PRIMARY)", 2, 62, 6.5e-6, 0.032, True),
        ("S4_2Ep_62steps_lr8.0e-6", "2.0 Ep / 62 Steps / Peak 8.0e-6 (Upper Low-Dose Bound)", 2, 62, 8.0e-6, 0.032, False),
        ("S5_3Ep_93steps_lr4.5e-6", "3.0 Ep / 93 Steps / Peak 4.5e-6 (3-Pass Ultra-Low LR)", 3, 93, 4.5e-6, 0.032, False),
    ]

    schedule_rows: list[dict[str, Any]] = []
    step_curves: dict[str, list[float]] = {
        "M1_M2_93s_2e-5": sim_m1_lrs,
        "A4a_30s_1e-5": sim_a4a_lrs,
    }
    mc_distributions: dict[str, Any] = {}

    # Measured L4 step wall-clock from M1 lossless (6196.6s / 93 steps = 66.63s/step for 1317k input tok/ep;
    # View-A4d-SurgicalClean-248 has 1311k input tok/ep -> ~66.33s/step)
    m1_sec_per_step = m1_sum["train_wall_time_s"] / 93.0
    l4_cu_per_hour = 2.70  # Empirical Stage A4a/A4b Colab L4 burn rate (~2.25-2.75 CU/hr; use conservative 2.70)

    for sid, label, eps, steps, peak_lr, wratio, is_prim in raw_schedules:
        wsteps, lrs = hf_linear_lr_schedule(steps, peak_lr, wratio)
        step_curves[sid] = lrs
        sum_lr = sum(lrs)
        mc = monte_carlo_task_lr_distribution(248, 8, eps, lrs)
        mc_distributions[sid] = mc
        proj = project_lossless_displacement(sum_lr, eps)
        train_min = (steps * m1_sec_per_step) / 60.0
        total_gpu_min = 3.5 + train_min + 1.0 + 10.3  # cold-start/parity + train + HF readback + 267-task NLL
        est_cu = (total_gpu_min / 60.0) * l4_cu_per_hour
        ep1_sum_lr = sum(lrs[:31])

        schedule_rows.append({
            "schedule_id": sid,
            "label": label,
            "recommended_primary": is_prim,
            "epochs": eps,
            "optimizer_steps": steps,
            "peak_lr": peak_lr,
            "warmup_ratio": wratio,
            "warmup_steps": wsteps,
            "step1_lr": round(lrs[0], 10),
            "peak_step_index": wsteps + 1,
            "final_step_lr": round(lrs[-1], 10),
            "sum_lr": round(sum_lr, 10),
            "sum_lr_ratio_vs_m1_final": round(sum_lr / 9.30e-4, 4),
            "sum_lr_ratio_vs_m1_31": round(sum_lr / sum(x["learning_rate"] for x in m1_steps[:31]), 4),
            "sum_lr_ratio_vs_a4a": round(sum_lr / sum(x["learning_rate"] for x in a4a_steps), 4),
            "ep1_step31_forensic_sum_lr": round(ep1_sum_lr, 10),
            "cum_samples": 248 * eps,
            "cum_sup_tokens_dir_b": view_b["supervised_tokens"] * eps,
            "cum_input_tokens_dir_b": view_b["total_input_tokens"] * eps,
            "cum_sup_tokens_dir_a": view_a["supervised_tokens"] * eps,
            "cum_input_tokens_dir_a": view_a["total_input_tokens"] * eps,
            "zero_lr_tasks_per_run": mc["zero_lr_tasks_per_run_mean"],
            "under_25pct_median_tasks": mc["under_25pct_median_tasks_per_run_mean"],
            "per_task_lr_cv": mc["per_task_lr_cv_mean"],
            "projected_delta_l2_low": proj["linear_low_k1380"],
            "projected_delta_l2_mid": proj["empirical_point_est"],
            "projected_delta_l2_high": proj["upper_bound"],
            "est_train_Loop_min_l4": round(train_min, 1),
            "est_total_l4_session_min": round(total_gpu_min, 1),
            "est_colab_l4_cu": round(est_cu, 2),
        })

    # 3. Hardware & CU Reality Audit (proving why T4 is infeasible and L4 budget is ~3.8 CU, ceiling <= 4.5 CU)
    m1_step_times = [
        m1_steps[0]["wall_time_s"]
    ] + [m1_steps[i]["wall_time_s"] - m1_steps[i - 1]["wall_time_s"] for i in range(1, len(m1_steps))]
    resource_budget = {
        "why_t4_is_infeasible": {
            "colab_t4_total_vram_gib": 15.0,
            "colab_t4_bf16_tensor_cores": False,
            "m1_measured_peak_vram_mb": m1_sum["cuda_max_memory_allocated_mb"],
            "m1_measured_peak_vram_gib": round(m1_sum["cuda_max_memory_allocated_mb"] / 1024.0, 2),
            "m2_measured_peak_vram_gib": round(m2_sum["cuda_max_memory_allocated_mb"] / 1024.0, 2),
            "a4a_measured_peak_vram_gib": round(a4a_sum["cuda_max_memory_allocated_mb"] / 1024.0, 2),
            "max_seq_len_tokens": 18767,
            "verdict": (
                "REJECT T4 ASSUMPTION: Qwen3-8B BF16 + LoRA r=16 + PyTorch sync save_on_cpu activation offloading "
                "at max_seq_len=18,767 allocates 20.40 GiB VRAM (20,890 MB on M1), exceeding T4's 15.0 GiB by +5.4 GiB "
                "and lacking native Ada/Ampere BF16 Tensor Cores. NVIDIA L4 (22.03 GiB usable VRAM) is the minimum "
                "validated lossless GPU tier, with A100-40GB reserved only as fallback if L4 quota is unavailable."
            ),
        },
        "recommended_colab_l4_budget_breakdown": {
            "target_gpu": "NVIDIA L4 (22.03 GiB VRAM, native BF16)",
            "cpu_preflight_1step_smoke": {"colab_mode": "cpu (or local Mac CPU)", "gpu_cu": 0.0, "purpose": "Verify projection SHA-256, 1-step forward/backward, HF secret injection & readback before requesting L4"},
            "phase_1_cold_start_and_install_min": 2.0,
            "phase_2_grad_parity_and_vram_gate_min": 1.5,
            "phase_3_62step_lossless_train_min": round((62 * m1_sec_per_step) / 60.0, 1),
            "phase_4_hf_checkpoint_upload_and_sha256_readback_min": 1.0,
            "phase_5_common_267_nll_diagnostic_min": 10.3,
            "expected_total_l4_wall_min": round(2.0 + 1.5 + (62 * m1_sec_per_step) / 60.0 + 1.0 + 10.3, 1),
            "expected_total_l4_hours": round((2.0 + 1.5 + (62 * m1_sec_per_step) / 60.0 + 1.0 + 10.3) / 60.0, 3),
            "l4_burn_rate_cu_per_hr": l4_cu_per_hour,
            "expected_cu_consumption": round(((2.0 + 1.5 + (62 * m1_sec_per_step) / 60.0 + 1.0 + 10.3) / 60.0) * l4_cu_per_hour, 2),
            "hard_budget_cap_cu": 5.0,
            "m1_step_wall_stats_sec": {
                "mean": round(m1_sec_per_step, 2),
                "logged_step_count": len(m1_steps),
                "step_wall_logged_min": round(min(m1_step_times), 2) if m1_step_times else None,
                "step_wall_logged_max": round(max(m1_step_times), 2) if m1_step_times else None,
            },
        },
        "local_apple_mlx_eval_budget": {
            "backend": "Local Apple Silicon GPU MLX 8-bit (q8_0 fused from frozen Qwen3-8B + A4d adapter)",
            "colab_cu_cost": 0.0,
            "thermal_rest_rule": "Mandatory 5-minute rest after every ~30 minutes of active GPU inference, triggered only after current episode finishes and writes to disk",
            "single_schedule_256_est_hours_with_rest": "2.0 - 2.3 hours (~105 min active + 3x5 min rest)",
            "dual_schedule_512_est_hours_with_rest": "4.0 - 4.6 hours (~210 min active + 7x5 min rest)",
        },
    }

    # Save structured outputs
    (DOSE_DIR / "low_dose_schedule_comparison.json").write_text(
        json.dumps(
            {
                "schema_version": "stage-a4d-wp5-schedule-comparison-v1",
                "hf_linear_warmup_exact_verification": {"max_abs_err_vs_a4a": max_err_a4a, "max_abs_err_vs_m1": max_err_m1},
                "historical_reference_checkpoints": historical_checkpoints,
                "power_law_lossless_fit": {"a": round(a_pow, 4), "b": round(b_pow, 4), "note": "Empirical fit across M2-30, M1-31, M1-Final, M2-Final; used for range projection only, NOT hard norm targeting."},
                "candidate_low_dose_schedules": schedule_rows,
                "step_lr_curves": step_curves,
                "monte_carlo_task_lr_equality": mc_distributions,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    with (DOSE_DIR / "low_dose_schedule_comparison.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(schedule_rows[0].keys()))
        w.writeheader()
        w.writerows(schedule_rows)

    (DOSE_DIR / "colab_l4_resource_budget.json").write_text(
        json.dumps(resource_budget, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Write Draft Training Experiment Contract (Fail-Closed Draft Status)
    prim_sched = next(r for r in schedule_rows if r["recommended_primary"])
    draft_train_contract = {
        "contract_id": "STAGE_A4D_FINAL_LOW_DOSE_SFT_TRAINING_CONTRACT_DRAFT_V1",
        "approval_status": "draft_pending_stage_a4d_review_gate",
        "formal_execution_authorized": False,
        "research_model_name": "E1-A4d-SurgicalClean-LowDose",
        "alternative_single_variable_model_name": "E1-A4d-RawA4bView-LowDose (if PI selects Direction A)",
        "starting_checkpoint": {
            "model_name": "Frozen Phase I E1 (Qwen3-8B BF16 + Phase I SFT LoRA adapter)",
            "base_sample_sha256": "8ca1a7b2f4b57d714a426bbc2804405273f840c68b7ba8831ceb7a3896d313ea",
            "pre_train_lora_exact_sha256": "73188e527bc27c24b956423f2724d51d3df5640e80560713031fa328974eb9d9",
            "pre_train_lora_l2_norm": 19.852876,
            "stacking_on_a4a_m1_m2_prohibited": True,
        },
        "data_view_primary": {
            "view_id": "view_a4d_surgical_clean_248",
            "draft_pool_jsonl": "experiments/phase2/stage_a4d/candidate_views/master_pool_a4d_surgical_clean_draft.jsonl",
            "draft_manifest_json": "experiments/phase2/stage_a4d/candidate_views/selection_manifest_view_a4d_surgical_clean_248_draft.json",
            "projected_view_sha256_empty_think": view_b["projection_sha256_empty_think"],
            "unique_tasks": 248,
            "samples": 248,
            "supervised_turns_per_epoch": view_b["supervised_turns"],
            "supervised_tokens_per_epoch": view_b["supervised_tokens"],
            "thought_tokens_per_epoch": view_b["thought_tokens"],
            "action_tokens_per_epoch": view_b["action_tokens"],
            "eos_tokens_per_epoch": view_b["eos_tokens"],
            "total_input_tokens_per_epoch": view_b["total_input_tokens"],
            "max_seq_len_tokens": 18767,
        },
        "sft_v2_frozen_architecture_and_loss": {
            "assistant_prefix_mode": "empty_think_all_turns",
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "trainable_lora_tensors": 288,
            "precision": "bf16",
            "max_length": 32768,
            "loss_normalization": "TRL global-active-token-mean cross-entropy over assistant Thought + Action + <|im_end|>, zero special token reweighting",
            "activation_offloading_backend": "pytorch_sync_save_on_cpu (torch.autograd.graph.save_on_cpu(pin_memory=True)); TRL async offload_activations=False strictly enforced",
        },
        "low_dose_optimizer_and_schedule": {
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "effective_batch_size": 8,
            "num_train_epochs": 2.0,
            "exact_optimizer_steps": 62,
            "tail_partial_batch_steps": 0,
            "cumulative_sample_exposures": 496,
            "cumulative_supervised_tokens": prim_sched["cum_sup_tokens_dir_b"],
            "cumulative_input_tokens": prim_sched["cum_input_tokens_dir_b"],
            "peak_learning_rate": 6.5e-6,
            "lr_scheduler_type": "linear",
            "warmup_ratio": 0.032,
            "exact_warmup_steps": 2,
            "exact_cumulative_lr_sum": prim_sched["sum_lr"],
            "weight_decay": 0.01,
            "adam_betas": [0.9, 0.999],
            "adam_epsilon": 1.0e-8,
            "max_grad_norm": 1.0,
            "seed": 42,
        },
        "pre_train_and_runtime_gates": {
            "cpu_1step_smoke_required_before_gpu": True,
            "grad_parity_gate": "1-sample exact CUDA vs sync save_on_cpu gradient check: cosine_similarity >= 0.9999 and abs_loss_diff <= 1e-4 before step 1",
            "vram_ceiling_gate_mb": 21800,
            "intermediate_checkpoint_persistence": "Save & push step_031 (1.0 Ep) and step_062 (2.0 Ep Final) to private HF repo with immediate SHA-256 readback verification before releasing runtime; step_031 is forensic-only and NOT eligible for Dev-SP-256 cherry-picking",
            "expected_lora_delta_l2_interval": [prim_sched["projected_delta_l2_low"], prim_sched["projected_delta_l2_high"]],
            "no_post_hoc_lr_tuning_for_norm_targeting": True,
        },
    }
    (CONTRACT_DIR / "A4D_TRAINING_EXPERIMENT_CONTRACT_DRAFT.json").write_text(
        json.dumps(draft_train_contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 5. Write Draft Evaluation, Attribution & Pre-Frozen Stopping Contract
    draft_eval_contract = {
        "contract_id": "STAGE_A4D_EVALUATION_AND_STOPPING_CONTRACT_DRAFT_V1",
        "approval_status": "draft_pending_stage_a4d_review_gate",
        "formal_execution_authorized": False,
        "dataset": "Dev-SP-256 v1.1 (256 tasks; diagnostic_only=true, merge_into_formal_results=false)",
        "prohibited_splits": ["Milestone-TEST-1343", "Fresh Holdout"],
        "harness_contract": "Harness V2.2 (v2.2-v2_default, M5=off; Harness V2.3 anti-loop guard strictly excluded to avoid environment confounding)",
        "inference_backend": "Local Apple Silicon GPU MLX 8-bit (q8_0), temperature=0.7, top_p=0.95, max_steps=30",
        "schedule_design": {
            "mode": "Direct Dual-Schedule Paired Evaluation (Schedule 1 base_seed=1 + Schedule 2 base_seed=2 = 512 trajectories)",
            "rationale": "Single-seed S1->S2 conditional gating suffers +/-2.5 pp T=0.7 sampling noise (e.g., M1-Final scored 60.55% on S1 vs 55.47% on S2, while A4a scored 60.94% on S1 vs 64.06% on S2) and induces asymmetric winner's-curse selection bias at zero Colab CU savings.",
            "catastrophic_s1_circuit_breaker_only": "Abort S2 ONLY if S1 exhibits catastrophic runtime/training failure: R_succ < 55.0% OR NonBuy > 14.0% OR invalid_action_exhausted > 5 episodes.",
            "local_gpu_thermal_discipline": "5-minute rest after every ~30 minutes of active GPU work, strictly at episode completion boundary after disk flush.",
        },
        "reused_paired_baselines": [
            "E1 (Frozen Phase I Anchor, 512 MLX Q8 traj: R_succ=60.94%, WB=24.41%, TF=8.59%, NB=6.05%, multi_opt=41.94%, single_opt=67.01%)",
            "E1-A4a (Async-Bug Low-Dose Reference, 512 MLX Q8 traj: R_succ=62.50%, WB=23.83%, TF=8.40%, NB=5.27%, multi_opt=55.65%, single_opt=64.69%)",
            "M1-Final (High-Dose Same-Pool Lossless Reference, 512 MLX Q8 traj: R_succ=58.01%, WB=12.30%, TF=8.59%, NB=21.09%, multi_opt=48.39%, single_opt=61.08%)",
            "M1-31 & M2-30 (Schedule 1 Mid-Schedule Dose Curve References: 57.42% / 59.38%, NB=16.41% / 16.80%)",
        ],
        "pre_frozen_4tier_outcome_and_stopping_rules": {
            "Outcome_1_Full_Low_Dose_Success_Promote_to_Primary_Stage_C_Init": {
                "criteria_2seed_512": [
                    "2-Seed R_succ >= 62.50% (at least matching E1-A4a and >= +1.56 pp over E1 60.94%)",
                    "NonBuy <= 8.50% (<= +2.45 pp over E1 6.05%, avoiding the 16%-21% M1-31/M1-Final surge)",
                    "WrongBuy <= 21.50% (at least -2.9 pp reduction vs E1 24.41%)",
                    "multi_opt R_succ >= 50.00% (>= +8.0 pp over E1 41.94%)",
                    "single_opt R_succ >= 64.00% (limiting single_opt loss to <= 3.0 pp vs E1 67.01%)",
                    "Repeat same-subpage clicks <= 45 per 256-task seed (vs E1 16.5, M1-Final 154.5) & Turn-0 price noise <= 25.0%",
                ],
                "decision": "Close Stage A; promote E1-A4d as the Primary Stage C On-Policy GRPO initial policy pi_0 (keeping frozen E1 as clean anchor control).",
            },
            "Outcome_2_Controlled_Tradeoff_Valuable_RL_Secondary_Seed_Candidate": {
                "criteria_2seed_512": [
                    "2-Seed R_succ in [60.50%, 62.50%) (statistically tied with E1/A4a)",
                    "NonBuy <= 10.00% (hesitation bounded to < half of M1-Final's 21.09%)",
                    "Genuine capability shift: WrongBuy <= 20.50% OR E1-dual-fail hard-task rescues >= +6 tasks over E1 OR multi_opt >= 50.0%",
                ],
                "decision": "Close Stage A; keep Frozen E1 as Primary Stage C GRPO pi_0, and retain E1-A4d as Secondary Comparison Seed for small-scale Stage C G=8 reward-variance probe (testing whether higher corrective exploration diversity increases non-zero GRPO group variance on E1-all-fail tasks).",
            },
            "Outcome_3_Tie_Without_Structural_Gain": {
                "criteria_2seed_512": [
                    "2-Seed R_succ in [60.00%, 62.50%) AND WrongBuy > 21.50% (low dose simply leaves model too close to E1 without meaningful B-class wrong-item rejection)",
                ],
                "decision": "Close Stage A; confirms low-dose lossless SFT preserves normal closure (and C-class options if multi_opt improves) but cannot instill discriminative wrong-item exit without trajectory-level outcome feedback. Enter Stage C with Frozen E1 as sole clean lossless pi_0.",
            },
            "Outcome_4_Early_Hesitation_Even_at_Low_Dose": {
                "criteria_2seed_512": [
                    "NonBuy > 10.00% OR 2-Seed R_succ < 60.00% OR E1-steady-win -> NonBuy regressions >= 12 tasks/seed",
                ],
                "decision": "Close Stage A immediately with zero further SFT retries; falsifies the hypothesis that dose reduction alone prevents Item-#1 exit over-generalization under offline token-level CE, and enter Stage C directly from Frozen E1.",
            },
            "absolute_stage_a_termination_rule": "Regardless of Outcome 1/2/3/4, Stage A offline SFT closes permanently after this single experiment. Zero post-hoc LR grid search, zero checkpoint shopping, and zero extra SFT data rounds.",
        },
    }
    (CONTRACT_DIR / "A4D_EVALUATION_AND_STOPPING_CONTRACT_DRAFT.json").write_text(
        json.dumps(draft_eval_contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("WP-A4d.5 & WP-A4d.6 dose derivations & draft contracts completed cleanly!")
    for r in schedule_rows:
        mark = " [PRIMARY]" if r["recommended_primary"] else ""
        print(
            f"  {r['schedule_id']}{mark}: steps={r['optimizer_steps']}, peak={r['peak_lr']:.1e}, sum_lr={r['sum_lr']:.6f}, "
            f"proj_dW=[{r['projected_delta_l2_low']:.3f}, {r['projected_delta_l2_high']:.3f}] (mid {r['projected_delta_l2_mid']:.3f}), "
            f"zero_lr_tasks={r['zero_lr_tasks_per_run']}, CV={r['per_task_lr_cv']:.3f}, L4_CU~{r['est_colab_l4_cu']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
