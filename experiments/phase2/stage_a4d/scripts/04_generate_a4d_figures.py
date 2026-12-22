#!/usr/bin/env python3
"""Generate publication-grade vector/raster figures (.png, .svg, .pdf) for Stage A4d Design Review."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
A4D_DIR = REPO_ROOT / "experiments/phase2/stage_a4d"
FIG_DIR = A4D_DIR / "figures"


def setup_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.color": "#94a3b8",
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#f8fafc",
        "savefig.facecolor": "white",
    })


def save_all_formats(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=240 if ext == "png" else None, bbox_inches="tight")


def build_fig01() -> None:
    wp1 = json.loads((A4D_DIR / "errata_and_cross_review/wp_a4d_1_verification_results.json").read_text())
    cand = json.loads((A4D_DIR / "candidate_views/candidate_views_comparison.json").read_text())
    st9 = json.loads((A4D_DIR / "conditional_state_audit/conditional_9states_coverage_audit.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.6))
    fig.suptitle(
        "Stage A4d Supervision Forensics: Behavioral Funnel, Positional Item-#1 Prior & Surgical View Cleaning",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )

    # Panel A: 2-Seed Behavioral Funnel P(Buy), P(S|Buy), P(Reach), P(S)
    ax = axes[0, 0]
    frows = wp1["cross_review_3_1_purchase_and_reach_funnel"]["funnel_rows"][:4]
    models = ["E1\n(Anchor)", "E1-A4a\n(Low/Bug)", "M1-Final\n(High/A4b)", "M2-Final*\n(High/View3)"]
    x = np.arange(len(models))
    w = 0.20
    vals_buy = [r["p_buy_pct"] for r in frows]
    vals_reach = [r["p_reach_target_pct"] for r in frows]
    vals_sgb = [r["p_success_given_buy_pct"] for r in frows]
    vals_succ = [r["p_success_pct"] for r in frows]

    b1 = ax.bar(x - 1.5 * w, vals_buy, w, label="P(Buy)", color="#3b82f6")
    b2 = ax.bar(x - 0.5 * w, vals_reach, w, label="P(Reach Target)", color="#6366f1")
    b3 = ax.bar(x + 0.5 * w, vals_sgb, w, label="P(Succ | Buy)*", color="#f59e0b")
    b4 = ax.bar(x + 1.5 * w, vals_succ, w, label="Overall P(Success)", color="#10b981")
    for bars in (b1, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.8)
    ax.set_ylim(45, 106)
    ax.set_ylabel("Percentage of 512 Trajectories (%)", fontsize=9)
    ax.set_title("A. Cross-Review Funnel: P(Succ) = P(Buy) x P(Succ | Buy)\n(*P(Succ|Buy) rise partially reflects endogenous abstention selection)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.8, ncol=2, framealpha=0.92)

    # Panel B: Overall Detail-Page vs First-Entered Item (#1) Buy:Exit Collapse (Log Scale)
    ax = axes[0, 1]
    ds_names = ["Phase I\nFrozen-2659", "View3-A4a\n(N=119)", "View-A4b\nDir A (N=248)", "View-A4d-Clean\nDir B (N=248)"]
    pd_ratios = [32.43, 8.73, 2.56, 2.52]
    i1_ratios = [36.75, 6.80, 1.24, 1.25]
    xb = np.arange(len(ds_names))
    wb = 0.33
    r1 = ax.bar(xb - wb / 2, pd_ratios, wb, label="All Product-Detail Turns (Buy : Exit)", color="#0ea5e9")
    r2 = ax.bar(xb + wb / 2, i1_ratios, wb, label="First Visited Item #1 (Buy : Exit)", color="#ef4444")
    ax.set_yscale("log")
    ax.set_ylim(0.7, 80)
    ax.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.0)
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.09, f"{h:.2f}:1", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(ds_names, fontsize=8.8)
    ax.set_ylabel("Supervised Buy : Exit Ratio (log scale)", fontsize=9)
    ax.set_title("B. Why Correct-Item False Exit Surges Despite 0 Target-Page Exits:\nPositional Item-#1 Buy:Exit Collapsed 30x (36.75:1 -> 1.24:1)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Panel C: Turn-Level Supervision Defects Eliminated in View-A4d-SurgicalClean-248 (Direction B)
    ax = axes[1, 0]
    va = next(v for v in cand["verified_exact_views"] if "Direction A:" in v["view_name"])
    vb = next(v for v in cand["verified_exact_views"] if "Direction B-Primary" in v["view_name"])
    defect_labels = [
        "S1: Noisy Turn-0\nInitial Queries",
        "S2: Supervised Non-Target\nInitial List Clicks",
        "S3: Supervised Option\nClicks on Wrong Item",
        "S7: Supervised 2nd\nSubpage on Same Item",
    ]
    a_counts = [va["turn0_price_noisy_count"], va["s2_wrong_first_click_supervised"], va["s3_wrong_item_option_supervised"], va["s7_second_subpage_supervised"]]
    b_counts = [vb["turn0_price_noisy_count"], vb["s2_wrong_first_click_supervised"], vb["s3_wrong_item_option_supervised"], vb["s7_second_subpage_supervised"]]
    xc = np.arange(len(defect_labels))
    wc = 0.34
    c1 = ax.bar(xc - wc / 2, a_counts, wc, label="Dir A: View-A4b-Primary-rev1 (Untouched)", color="#f97316")
    c2 = ax.bar(xc + wc / 2, b_counts, wc, label="Dir B: View-A4d-SurgicalClean-248 (Primary)", color="#059669")
    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{int(h)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(defect_labels, fontsize=8.4)
    ax.set_ylim(0, 65)
    ax.set_ylabel("Supervised Turn Count (per Epoch)", fontsize=9)
    ax.set_title("C. Surgical Turn-Mask & 4-Anchor Swap (0 New Teacher Runs):\nRemoves Contradictory Historical Noise While Keeping 100% Teacher Turns", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Panel D: 9-State Supervised Token Coverage (Dir A vs Dir B)
    ax = axes[1, 1]
    s_keys = [
        ("S1_pre_initial_search", "S1 Turn-0\nClean/Init"),
        ("S2_p1_target_visible_list", "S2 P1 List\nSelect"),
        ("S3_entered_mismatched_item", "S3 Wrong\nItem Exit"),
        ("S4_entered_matching_item_soft_ambiguity", "S4 Target\nEntry"),
        ("S5_matching_item_unselected_options", "S5 Multi-Opt\nFill"),
        ("S6_matching_item_specs_ready_closure", "S6 Ready\nBuy Now"),
        ("S7_after_subpage_inspected", "S7 Post-\nSubpage"),
        ("S8_list_after_wrong_item_exit", "S8 Post-Exit\nReselect"),
        ("S9_post_query_rewrite_closure", "S9 Post-\nRewrite"),
    ]
    a_toks = [st9["View_A4b_248_DirA"]["states"][k]["total_supervised_tokens"] / 1000.0 for k, _ in s_keys]
    b_toks = [st9["View_A4d_SurgicalClean_248_DirB"]["states"][k]["total_supervised_tokens"] / 1000.0 for k, _ in s_keys]
    xd = np.arange(len(s_keys))
    wd = 0.36
    ax.bar(xd - wd / 2, a_toks, wd, label="Dir A: View-A4b (98.0k total tok)", color="#94a3b8")
    ax.bar(xd + wd / 2, b_toks, wd, label="Dir B: View-A4d-Clean (91.3k total tok)", color="#2563eb")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in s_keys], fontsize=7.6)
    ax.set_ylabel("Supervised Qwen3-8B Tokens (x 1,000 / Epoch)", fontsize=9)
    ax.set_title("D. 9-State Conditional Supervision Preservation:\nA/B/G/C Core Capabilities (S3-S9) Fully Intact; Only S1/S2 Noise Trimmed", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_all_formats(fig, "fig01_a4d_conditional_states_and_item1_prior")
    plt.close(fig)


def build_fig02() -> None:
    dose = json.loads((A4D_DIR / "training_dose_and_budget/low_dose_schedule_comparison.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.suptitle(
        "Stage A4d Lossless Low-Dose Training Calibration: Filling the Empirical Gap & Preventing 1-Epoch Task Inequality",
        fontsize=13.0,
        fontweight="bold",
        color="#0f172a",
        y=1.02,
    )

    # Panel A: Cumulative LR vs LoRA Displacement ||dW||_2 & Untested Lossless Low-Dose Target Zone
    ax = axes[0]
    hist = dose["historical_reference_checkpoints"]
    for c in hist:
        x_val = c["sum_lr"] * 1e4
        y_val = c["lora_delta_l2"]
        if c["steps"] == 0:
            ax.scatter([x_val], [y_val], s=85, color="#475569", zorder=5)
            ax.annotate("E1 (0.0)", (x_val + 0.15, y_val + 0.03), fontsize=8.2, fontweight="bold")
        elif not c["lossless_gradient"]:
            ax.scatter([x_val], [y_val], s=105, marker="^", color="#f59e0b", edgecolor="#78350f", zorder=6, label="Async Offload Bug (A4a)")
            ax.annotate(
                "E1-A4a (Async Bug)\n||dW||=0.350, 2S=62.50%",
                xy=(x_val, y_val),
                xytext=(0.15, 0.56),
                arrowprops={"arrowstyle": "->", "color": "#92400e", "lw": 1.0},
                fontsize=7.6,
                color="#92400e",
                fontweight="bold",
            )
        elif not c["schedule_completed"]:
            ax.scatter([x_val], [y_val], s=95, marker="s", color="#ef4444", zorder=5)
            lbl = "M2-30 (0.765)" if "M2-30" in c["checkpoint_id"] else "M1-31 (0.785)"
            dy = -0.10 if "M2-30" in c["checkpoint_id"] else 0.05
            ax.annotate(lbl, (x_val - 0.7, y_val + dy), fontsize=7.8, color="#b91c1c", fontweight="bold")
        else:
            ax.scatter([x_val], [y_val], s=95, marker="o", color="#991b1b", zorder=5)
            if "M1-Final" in c["checkpoint_id"]:
                ax.annotate("M1/M2-Final\n(||dW||=1.28-1.30,\nNB=21-23%)", (x_val - 2.9, y_val - 0.17), fontsize=7.8, color="#7f1d1d", fontweight="bold")

    # Plot empirical scaling fan [1380*sum_lr, 1680*sum_lr]
    grid_lr = np.linspace(0, 9.6e-4, 100)
    ax.fill_between(grid_lr * 1e4, 1380 * grid_lr, 1680 * grid_lr, color="#cbd5e1", alpha=0.35, label="Lossless Slope Band [1380, 1680]")
    ax.axhspan(0.278, 0.367, color="#dcfce7", alpha=0.65, zorder=1, label="Target Low-Dose Zone [0.28, 0.37]")

    prim = next(s for s in dose["candidate_low_dose_schedules"] if s["recommended_primary"])
    px = prim["sum_lr"] * 1e4
    py = prim["projected_delta_l2_mid"]
    ax.errorbar(
        [px],
        [py],
        yerr=[[py - prim["projected_delta_l2_low"]], [prim["projected_delta_l2_high"] - py]],
        fmt="*",
        markersize=15,
        color="#059669",
        ecolor="#047857",
        elinewidth=2.0,
        capsize=4,
        zorder=8,
        label="A4d Primary (62s, 6.5e-6)",
    )
    ax.annotate(
        "A4d Primary (Lossless)\n62s, lr=6.5e-6, full decay\nproj ||dW|| ~ 0.28-0.37",
        xy=(px, py),
        xytext=(3.25, 0.13),
        arrowprops={"arrowstyle": "->", "color": "#065f46", "lw": 1.1},
        fontsize=7.8,
        color="#065f46",
        fontweight="bold",
    )
    ax.set_xlabel("Cumulative Learning Rate sum(lr)  [x 1e-4]", fontsize=9)
    ax.set_ylabel("LoRA Weight Displacement ||dW||_2 vs E1", fontsize=9)
    ax.set_xlim(-0.3, 10.0)
    ax.set_ylim(-0.04, 1.45)
    ax.set_title("A. Filling the Untested Lossless Low-Dose Gap", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.92)

    # Panel B: Step-by-Step LR Curves
    ax = axes[1]
    curves = dose["step_lr_curves"]
    m1_c = np.array(curves["M1_M2_93s_2e-5"]) * 1e5
    a4a_c = np.array(curves["A4a_30s_1e-5"]) * 1e5
    s1_c = np.array(curves["S1_1Ep_31steps_lr1.1e-5"]) * 1e5
    s3_c = np.array(curves["S3_2Ep_62steps_lr6.5e-6_PRIMARY"]) * 1e5

    ax.plot(np.arange(1, 94), m1_c, color="#dc2626", linestyle="--", linewidth=1.6, label="M1/M2 (93s, peak 2.0e-5)")
    ax.scatter([31], [m1_c[30]], color="#dc2626", s=55, zorder=6)
    ax.annotate("M1-31 cut\n(lr=1.44e-5!)", (32.5, m1_c[30] + 0.05), fontsize=7.6, color="#b91c1c", fontweight="bold")
    ax.plot(np.arange(1, 31), a4a_c, color="#f59e0b", linewidth=1.6, label="A4a (30s, peak 1.0e-5, bug)")
    ax.plot(np.arange(1, 32), s1_c, color="#6366f1", linestyle=":", linewidth=1.7, label="Cand S1: 1-Ep (31s, 1.1e-5)")
    ax.plot(np.arange(1, 63), s3_c, color="#059669", linewidth=2.5, label="A4d Primary: 2-Ep (62s, 6.5e-6)")

    ax.set_xlabel("Optimizer Step (Effective Batch Size = 8)", fontsize=9)
    ax.set_ylabel("Step Learning Rate  [x 1e-5]", fontsize=9)
    ax.set_xlim(0, 96)
    ax.set_ylim(-0.08, 2.18)
    ax.set_title("B. Complete Linear Decay vs M1-31 High-LR Truncation", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    # Panel C: Per-Task Cumulative LR Exposure Inequality (1-Epoch 31s vs 2-Epoch 62s)
    ax = axes[2]
    mc1 = dose["monte_carlo_task_lr_equality"]["S1_1Ep_31steps_lr1.1e-5"]
    mc3 = dose["monte_carlo_task_lr_equality"]["S3_2Ep_62steps_lr6.5e-6_PRIMARY"]
    q_keys = ["min", "p05", "p25", "p50", "p75", "p95", "max"]
    q_labels = ["Min\n(Worst 8)", "P05", "P25", "Median", "P75", "P95", "Max"]
    y1 = [mc1["normalized_task_lr_quantiles"][k] for k in q_keys]
    y3 = [mc3["normalized_task_lr_quantiles"][k] for k in q_keys]
    xq = np.arange(len(q_keys))
    wq = 0.35
    ax.bar(xq - wq / 2, y1, wq, color="#818cf8", label=f"1.0 Ep / 31s (8 tasks get 0 LR! CV={mc1['per_task_lr_cv_mean']:.2f})")
    ax.bar(xq + wq / 2, y3, wq, color="#10b981", label=f"2.0 Ep / 62s (0 zero-LR tasks, CV={mc3['per_task_lr_cv_mean']:.2f})")
    ax.axhline(1.0, color="#334155", linestyle="--", linewidth=1.0)
    ax.annotate("8/248 tasks\nget lr = 0.0!", (0 - wq / 2, 0.06), ha="center", fontsize=7.5, color="#4338ca", fontweight="bold")
    ax.set_xticks(xq)
    ax.set_xticklabels(q_labels, fontsize=8.0)
    ax.set_ylabel("Task Cum-LR / Mean Task Cum-LR", fontsize=9)
    ax.set_ylim(0, 2.25)
    ax.set_title("C. Why 2 Epochs Beat 1 Epoch at Same Total Dose:\nEliminates HF Step-1 Zero-LR Blindness & Halves Variance", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    fig.tight_layout()
    save_all_formats(fig, "fig02_a4d_low_dose_schedule_and_dose_gap")
    plt.close(fig)


def main() -> int:
    setup_style()
    build_fig01()
    build_fig02()
    print("Stage A4d figures generated cleanly ->", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
