#!/usr/bin/env python3
"""01_experimental_matrix_and_sensitivity.py

Layer 2 targeted verification & stage-level statistical integration:
1. Reconciles Teacher-side server progress vs Locally owned & verified evaluation rows,
   explicitly integrating Direct GRPO's newly received NVIDIA [506, 542) 36 episodes
   with Ascend [0, 506) -> n=542 mixed-backend partial evaluation.
2. Computes common-task paired intersections across all available models:
   - Full 1343 tasks: E0, E1, E3
   - Common 542 tasks [0, 542): E0, SFT-25%, SFT-50%, E1, E2 (Direct 542), E3
   - Common 893 tasks ([0,863) U [1090,1120)): E0, SFT-25%, SFT-50%, E1, E3
   - Common 1164 tasks [0, 1164): E0, SFT-50%, E1, E3
   - Fixed-128 tasks: E0, SFT-25%, SFT-50%, E1, Direct-ckpt14, SFT-init-ckpt26, 27B-512, 27B-1024diag
3. Performs controlled Common-Finish decomposition (separating termination survival gain
   from conditional product/option decision quality on identical finished tasks).
4. Runs tipping-point & prefix-bias sensitivity analysis for the remaining 1,302 tasks.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parents[4]
SHOP_RL_ROOT = REPO_ROOT.parent
PHASE1_FINAL = REPO_ROOT / "experiments/results/phase1_final"
OUT_TABLES = REPO_ROOT / "experiments/results/phase1_retrospective/tables"

DIRECT_36_EPISODES = (
    SHOP_RL_ROOT
    / "phase1-assets-intake/phase1-closeout-interim-v1/x/direct-grpo-from506-partial36"
    / "autodl-root/root/autodl-tmp/shop-rl-eval/runs"
    / "sulab-grpo-direct-final-full-single_persona-seed1-from506/eval/episodes.jsonl"
)

METRICS = [
    "r_succ",
    "r_strict",
    "r_loose",
    "r_finish",
    "r_category",
    "r_attribute",
    "r_option",
    "r_price",
]


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_exact_p(a_bin: np.ndarray, b_bin: np.ndarray) -> tuple[int, int, int, int, float]:
    # a -> b: wins = (a==0 & b==1), losses = (a==1 & b==0)
    wins = int(np.sum((a_bin == 0) & (b_bin == 1)))
    losses = int(np.sum((a_bin == 1) & (b_bin == 0)))
    both_1 = int(np.sum((a_bin == 1) & (b_bin == 1)))
    both_0 = int(np.sum((a_bin == 0) & (b_bin == 0)))
    n_disc = wins + losses
    p = float(binomtest(wins, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return wins, losses, both_1, both_0, p


def load_direct_36() -> pd.DataFrame:
    rows = []
    with open(DIRECT_36_EPISODES, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            rm = d["reward_metrics"]
            rows.append(
                {
                    "run_id": "sulab-grpo-direct-final-full-single_persona-seed1-from506",
                    "manifest_index": int(d["manifest_index"]),
                    "task_id": str(d["task_id"]),
                    "episode_seed": int(d["episode_seed"]),
                    "status": d["status"],
                    "steps": int(d["steps"]),
                    "generated_tokens": int(d["generated_tokens"]),
                    "invalid_action_count": int(d["invalid_action_count"]),
                    "malformed_action_count": int(d["malformed_action_count"]),
                    "device": "NVIDIA RTX 4090 D (sulab)",
                    **{m: float(rm[m]) for m in METRICS},
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    ep = pd.read_csv(PHASE1_FINAL / "eval_audit/episodes_long.csv.gz")
    ep["task_id"] = ep["task_id"].astype(str)

    # Extract canonical full-test / partial-full-test runs
    e0 = ep[ep["run_id"] == "sulab-base-full-single_persona-seed1-merged"].copy()
    e1 = ep[ep["run_id"] == "sulab-sft-full-single_persona-seed1-merged"].copy()
    e3 = ep[ep["run_id"] == "sulab-grpo-sft-init-final-full-single_persona-seed1-merged"].copy()
    e2_asc = ep[ep["run_id"] == "direct-grpo-final-fulltest-ascend-partial"].copy()
    e2_asc["device"] = "Ascend 910B4"
    e2_nv36 = load_direct_36()

    keep_cols = [
        "manifest_index",
        "task_id",
        "episode_seed",
        "status",
        "steps",
        "generated_tokens",
        "device",
        *METRICS,
    ]
    e2_542 = (
        pd.concat([e2_asc[keep_cols], e2_nv36[keep_cols]], ignore_index=True)
        .sort_values("manifest_index")
        .reset_index(drop=True)
    )
    assert len(e2_542) == 542 and e2_542["manifest_index"].tolist() == list(range(542))

    sft25 = pd.concat(
        [
            ep[ep["run_id"] == "sulab-sft025-full-single_persona-seed1"],
            ep[ep["run_id"] == "sulab-sft025-full-single_persona-seed1-from1090"],
        ],
        ignore_index=True,
    ).sort_values("manifest_index")
    sft50 = ep[ep["run_id"] == "sulab-sft050-full-single_persona-seed1"].sort_values("manifest_index")

    # 1. Coverage & Reconciliation Table (Teacher Server vs Local Analyzable)
    reconciliation_rows = []
    specs = [
        ("E0 Base", e0, 1343, "1343 ([0,1343))", "1343 ([0,1343))", "sulab RTX 4090 D", "complete_formal"),
        ("SFT-25% (665 ex, 84 steps)", sft25, 979, "979 ([0,903) U [1090,1166))", "893 ([0,863) U [1090,1120))", "sulab RTX 4090 D", "partial_unmerged_86_on_sulab"),
        ("SFT-50% (1330 ex, 168 steps)", sft50, 1206, "1206 ([0,1206))", "1164 ([0,1164))", "sulab RTX 4090 D", "partial_unmerged_42_on_sulab"),
        ("E1 SFT-100% (2659 ex, 336 steps)", e1, 1343, "1343 ([0,1343))", "1343 ([0,1343))", "sulab RTX 4090 D", "complete_formal"),
        ("E2 Direct GRPO (50 updates)", e2_542, 542, "542 ([0,506) Ascend + [506,542) NV)", "542 ([0,506) Ascend + [506,542) NV)", "Mixed: Ascend 910B4 + RTX 4090 D", "partial_mixed_backend_integrated_locally"),
        ("  └─ E2 Ascend segment", e2_asc, 506, "506 ([0,506))", "506 ([0,506))", "Ascend 910B4", "segment_only"),
        ("  └─ E2 NVIDIA segment", e2_nv36, 36, "36 ([506,542))", "36 ([506,542))", "sulab RTX 4090 D", "segment_only_with_raw_obs"),
        ("E3 SFT-init GRPO (50 updates)", e3, 1343, "1343 ([0,1343))", "1343 ([0,1343))", "sulab RTX 4090 D", "complete_formal"),
    ]
    for label, df, teacher_n, teacher_range, local_range, backend, status_tag in specs:
        lo, hi = bootstrap_mean_ci(df["r_succ"].to_numpy())
        status_vc = df["status"].value_counts().to_dict()
        reconciliation_rows.append(
            {
                "experiment": label,
                "total_test_tasks": 1343,
                "teacher_completed_n": teacher_n,
                "local_analyzable_n": len(df),
                "remaining_to_1343_from_teacher": 1343 - teacher_n if "segment" not in status_tag else None,
                "teacher_known_range": teacher_range,
                "local_analyzable_range": local_range,
                "backend": backend,
                "completeness_status": status_tag,
                "r_succ": round(float(df["r_succ"].mean()), 4),
                "r_succ_ci95_lo": round(lo, 4),
                "r_succ_ci95_hi": round(hi, 4),
                "r_strict": round(float(df["r_strict"].mean()), 4),
                "r_loose": round(float(df["r_loose"].mean()), 4),
                "r_finish": round(float(df["r_finish"].mean()), 4),
                "r_category": round(float(df["r_category"].mean()), 4),
                "r_attribute": round(float(df["r_attribute"].mean()), 4),
                "r_option": round(float(df["r_option"].mean()), 4),
                "r_price": round(float(df["r_price"].mean()), 4),
                "mean_steps": round(float(df["steps"].mean()), 2),
                "mean_gen_tokens": round(float(df["generated_tokens"].mean()), 1),
                "n_success": int(status_vc.get("success", 0)),
                "n_terminal_unsuccessful": int(status_vc.get("terminal_unsuccessful", 0)),
                "n_invalid_action": int(status_vc.get("invalid_action", 0)),
                "n_malformed_action": int(status_vc.get("malformed_action", 0)),
                "n_max_steps": int(status_vc.get("max_steps", 0)),
                "n_context_limit": int(status_vc.get("context_limit", 0)),
            }
        )
    df_rec = pd.DataFrame(reconciliation_rows)
    df_rec.to_csv(OUT_TABLES / "01_reconciled_experiment_matrix.csv", index=False)

    # 2. Common-542 6-Way Aligned Comparison & Common-893 Dose Comparison
    models_map = {
        "E0_Base": e0.set_index("manifest_index"),
        "SFT_25": sft25.set_index("manifest_index"),
        "SFT_50": sft50.set_index("manifest_index"),
        "E1_SFT100": e1.set_index("manifest_index"),
        "E2_DirectGRPO": e2_542.set_index("manifest_index"),
        "E3_SFTinitGRPO": e3.set_index("manifest_index"),
    }

    idx_542 = list(range(542))
    idx_506 = list(range(506))
    idx_36 = list(range(506, 542))
    idx_893 = sorted(sft25["manifest_index"].tolist())
    assert set(idx_893).issubset(set(sft50["manifest_index"].tolist()))

    aligned_rows = []
    for subset_name, indices, model_keys in [
        ("common_542_[0,542)", idx_542, ["E0_Base", "SFT_25", "SFT_50", "E1_SFT100", "E2_DirectGRPO", "E3_SFTinitGRPO"]),
        ("direct_ascend_506_[0,506)", idx_506, ["E0_Base", "E1_SFT100", "E2_DirectGRPO", "E3_SFTinitGRPO"]),
        ("direct_nvidia_36_[506,542)", idx_36, ["E0_Base", "E1_SFT100", "E2_DirectGRPO", "E3_SFTinitGRPO"]),
        ("common_893_sft_dose", idx_893, ["E0_Base", "SFT_25", "SFT_50", "E1_SFT100", "E3_SFTinitGRPO"]),
        ("full_1343", list(range(1343)), ["E0_Base", "E1_SFT100", "E3_SFTinitGRPO"]),
    ]:
        for mk in model_keys:
            sub = models_map[mk].loc[indices]
            lo, hi = bootstrap_mean_ci(sub["r_succ"].to_numpy())
            aligned_rows.append(
                {
                    "subset": subset_name,
                    "n_tasks": len(indices),
                    "model": mk,
                    **{m: round(float(sub[m].mean()), 4) for m in METRICS},
                    "r_succ_ci95_lo": round(lo, 4),
                    "r_succ_ci95_hi": round(hi, 4),
                    "invalid_or_malformed_rate": round(
                        float(sub["status"].isin(["invalid_action", "malformed_action"]).mean()), 4
                    ),
                    "max_steps_rate": round(float((sub["status"] == "max_steps").mean()), 4),
                    "cond_succ_given_finish": round(
                        float(sub["r_succ"].sum() / max(1, sub["r_finish"].sum())), 4
                    ),
                }
            )
    pd.DataFrame(aligned_rows).to_csv(OUT_TABLES / "01_common_subset_aligned_metrics.csv", index=False)

    # Paired statistical tests across key comparisons (including updated E2 n=542!)
    paired_tests = [
        ("Full_1343: E0_Base -> E1_SFT100", list(range(1343)), "E0_Base", "E1_SFT100"),
        ("Full_1343: E1_SFT100 -> E3_SFTinitGRPO", list(range(1343)), "E1_SFT100", "E3_SFTinitGRPO"),
        ("Partial_542: E0_Base -> E2_DirectGRPO", idx_542, "E0_Base", "E2_DirectGRPO"),
        ("Segment_506_Ascend: E0_Base -> E2_DirectGRPO", idx_506, "E0_Base", "E2_DirectGRPO"),
        ("Segment_36_NVIDIA: E0_Base -> E2_DirectGRPO", idx_36, "E0_Base", "E2_DirectGRPO"),
        ("Partial_542: E2_DirectGRPO -> E1_SFT100", idx_542, "E2_DirectGRPO", "E1_SFT100"),
        ("Partial_542: E2_DirectGRPO -> E3_SFTinitGRPO", idx_542, "E2_DirectGRPO", "E3_SFTinitGRPO"),
        ("Common_893: E0_Base -> SFT_25", idx_893, "E0_Base", "SFT_25"),
        ("Common_893: SFT_25 -> SFT_50", idx_893, "SFT_25", "SFT_50"),
        ("Common_893: SFT_50 -> E1_SFT100", idx_893, "SFT_50", "E1_SFT100"),
        ("Common_1164: SFT_50 -> E1_SFT100", list(range(1164)), "SFT_50", "E1_SFT100"),
    ]
    pair_rows = []
    for label, idxs, ma, mb in paired_tests:
        da = models_map[ma].loc[idxs]
        db = models_map[mb].loc[idxs]
        a_succ = da["r_succ"].to_numpy()
        b_succ = db["r_succ"].to_numpy()
        diff_succ = b_succ - a_succ
        lo, hi = paired_bootstrap_ci(diff_succ)
        wins, losses, both_1, both_0, p_mcn = mcnemar_exact_p(a_succ.astype(int), b_succ.astype(int))
        pair_rows.append(
            {
                "comparison": label,
                "n_paired": len(idxs),
                "a_r_succ": round(float(a_succ.mean()), 4),
                "b_r_succ": round(float(b_succ.mean()), 4),
                "delta_r_succ_pp": round(float(diff_succ.mean() * 100), 2),
                "ci95_lo_pp": round(lo * 100, 2),
                "ci95_hi_pp": round(hi * 100, 2),
                "b_wins_a_fails": wins,
                "a_wins_b_fails": losses,
                "both_succeed": both_1,
                "both_fail": both_0,
                "mcnemar_p": float(f"{p_mcn:.4g}"),
                "delta_r_strict_pp": round(float((db["r_strict"] - da["r_strict"]).mean() * 100), 2),
                "delta_r_finish_pp": round(float((db["r_finish"] - da["r_finish"]).mean() * 100), 2),
                "delta_r_option_pp": round(float((db["r_option"] - da["r_option"]).mean() * 100), 2),
            }
        )
    pd.DataFrame(pair_rows).to_csv(OUT_TABLES / "01_paired_comparisons_integrated.csv", index=False)

    # 3. Controlled Common-Finish Decomposition (Eliminating Rfinish = 0 Confound!)
    e0_128 = ep[ep["run_id"] == "base-single-persona-fixed128-sanitized-post32k-v1"].set_index("task_id")
    e1_128 = ep[ep["run_id"] == "sft-single-persona-fixed128-sanitized-v1"].set_index("task_id")
    m27_512 = ep[ep["run_id"] == "sulab-qwen38-27b-fp8-128-single_persona-seed1"].set_index("task_id")
    m27_1024 = ep[ep["run_id"] == "sulab-qwen38-27b-fp8-128-tokens1024-diagnostic"].set_index("task_id")

    cf_rows = []
    for pair_name, d1, d2, n1, n2 in [
        ("Full1343: E0_Base vs E1_SFT100", models_map["E0_Base"], models_map["E1_SFT100"], "E0_Base", "E1_SFT100"),
        ("Full1343: E1_SFT100 vs E3_SFTinit", models_map["E1_SFT100"], models_map["E3_SFTinitGRPO"], "E1_SFT100", "E3_SFTinit"),
        ("Partial542: E0_Base vs E2_Direct", models_map["E0_Base"].loc[idx_542], models_map["E2_DirectGRPO"], "E0_Base", "E2_Direct"),
        ("Fixed128: E1_SFT100 vs 27B_512", e1_128, m27_512.loc[e1_128.index], "E1_SFT100@128", "27B_512@128"),
        ("Fixed128: E1_SFT100 vs 27B_1024diag", e1_128, m27_1024.loc[e1_128.index], "E1_SFT100@128", "27B_1024@128"),
        ("Fixed128: 27B_512 vs 27B_1024diag", m27_512, m27_1024.loc[m27_512.index], "27B_512@128", "27B_1024@128"),
    ]:
        both_fin = (d1["r_finish"] == 1.0) & (d2["r_finish"] == 1.0)
        s1 = d1[both_fin]
        s2 = d2[both_fin]
        for label_m, s in [(n1, s1), (n2, s2)]:
            cf_rows.append(
                {
                    "pair_group": pair_name,
                    "common_finished_n": int(both_fin.sum()),
                    "total_pair_n": len(d1),
                    "model": label_m,
                    "cond_r_succ": round(float(s["r_succ"].mean()), 4),
                    "cond_r_strict": round(float(s["r_strict"].mean()), 4),
                    "cond_r_loose": round(float(s["r_loose"].mean()), 4),
                    "cond_r_category": round(float(s["r_category"].mean()), 4),
                    "cond_r_attribute": round(float(s["r_attribute"].mean()), 4),
                    "cond_r_option": round(float(s["r_option"].mean()), 4),
                    "cond_r_price": round(float(s["r_price"].mean()), 4),
                }
            )
    pd.DataFrame(cf_rows).to_csv(OUT_TABLES / "01_common_finish_controlled_quality.csv", index=False)

    # 4. Prefix vs Unmeasured Tail Difficulty & Tipping-Point Sensitivity Analysis
    sens_rows = []
    for name, df_obs, all_indices in [
        ("E2_DirectGRPO_local542", e2_542, set(idx_542)),
        ("SFT_25_local893", sft25, set(idx_893)),
        ("SFT_50_local1164", sft50, set(range(1164))),
    ]:
        obs_idx = sorted(all_indices)
        rem_idx = sorted(set(range(1343)) - all_indices)
        n_obs = len(obs_idx)
        n_rem = len(rem_idx)
        succ_obs = int(df_obs["r_succ"].sum())
        p_obs = succ_obs / n_obs

        # Compare E0 and E1 difficulty on observed vs remaining tasks
        e0_obs = float(models_map["E0_Base"].loc[obs_idx, "r_succ"].mean())
        e0_rem = float(models_map["E0_Base"].loc[rem_idx, "r_succ"].mean())
        e1_obs = float(models_map["E1_SFT100"].loc[obs_idx, "r_succ"].mean())
        e1_rem = float(models_map["E1_SFT100"].loc[rem_idx, "r_succ"].mean())

        # Difficulty-adjusted projection (scaling by E1_rem / E1_obs or E0_rem / E0_obs)
        ratio_e1 = e1_rem / e1_obs if e1_obs > 0 else 1.0
        proj_rate_rem = min(1.0, max(0.0, p_obs * ratio_e1))
        proj_full_succ = (succ_obs + proj_rate_rem * n_rem) / 1343.0

        # Required Rsucc on remaining tasks to tie E1 (364/1343 = 0.2710) or tie E0 (138/1343 = 0.1028)
        req_rem_to_tie_e1 = (364 - succ_obs) / n_rem
        req_rem_to_tie_e0 = (138 - succ_obs) / n_rem
        # Extreme 99% binomial upper/lower plausible realization if true rate on rem equals proj_rate_rem
        sd_rem = np.sqrt(proj_rate_rem * (1 - proj_rate_rem) / n_rem)
        plausible_lo = (succ_obs + max(0.0, proj_rate_rem - 2.58 * sd_rem) * n_rem) / 1343.0
        plausible_hi = (succ_obs + min(1.0, proj_rate_rem + 2.58 * sd_rem) * n_rem) / 1343.0

        sens_rows.append(
            {
                "partial_experiment": name,
                "n_observed": n_obs,
                "n_remaining": n_rem,
                "observed_r_succ": round(p_obs, 4),
                "e0_r_succ_on_observed": round(e0_obs, 4),
                "e0_r_succ_on_remaining": round(e0_rem, 4),
                "e1_r_succ_on_observed": round(e1_obs, 4),
                "e1_r_succ_on_remaining": round(e1_rem, 4),
                "difficulty_adjusted_full_r_succ": round(proj_full_succ, 4),
                "plausible_99pct_full_lo": round(float(plausible_lo), 4),
                "plausible_99pct_full_hi": round(float(plausible_hi), 4),
                "required_rem_r_succ_to_tie_E0_10_28pct": round(req_rem_to_tie_e0, 4),
                "required_rem_r_succ_to_tie_E1_27_10pct": round(req_rem_to_tie_e1, 4),
            }
        )
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT_TABLES / "01_partial_eval_sensitivity_bounds.csv", index=False)

    print("=== 01 Reconciled Matrix ===")
    print(df_rec[["experiment", "teacher_completed_n", "local_analyzable_n", "r_succ", "r_strict", "r_finish", "r_option"]].to_string(index=False))
    print("\n=== 01 Key Paired Comparisons ===")
    print(pd.DataFrame(pair_rows)[["comparison", "n_paired", "a_r_succ", "b_r_succ", "delta_r_succ_pp", "ci95_lo_pp", "ci95_hi_pp", "mcnemar_p"]].to_string(index=False))
    print("\n=== 01 Controlled Common-Finish ===")
    print(pd.DataFrame(cf_rows).to_string(index=False))
    print("\n=== 01 Sensitivity Bounds ===")
    print(df_sens.to_string(index=False))


if __name__ == "__main__":
    main()
