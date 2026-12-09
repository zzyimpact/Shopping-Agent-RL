#!/usr/bin/env python3
"""Generate clean, publication-grade WP6 research figures from `wp6_master_analysis.json`."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = PROJECT_ROOT / "experiments/phase2/wp6_model_validation"
FIG_DIR = OUT_ROOT / "figures"

# Use PingFang / Heiti / Arial Unicode MS on macOS for clean Chinese glyphs
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    master = json.loads((OUT_ROOT / "wp6_master_analysis.json").read_text(encoding="utf-8"))
    tel = master["telemetry"]
    fine = master["fine_failure_counts"]
    slices = master["capability_slices"]

    # Figure 1: 4-Arm Smoke-32 Module Ablation + 2x2 Policy x Harness Factorization
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    # Panel A: E1 4-arm Smoke-32 ablation
    ax = axes[0]
    arms = [
        ("V1\n(NoOp)", "WP6-A_E1_V1_Smoke32", "#7f8c8d"),
        ("v2_minimal\n(M1+M2+M4)", "WP6-D_E1_v2_minimal_guard_Smoke32", "#3498db"),
        ("v2_default\n(+M3 Echo)", "WP6-B_E1_v2_default_Smoke32", "#2ecc71"),
        ("v2_buy_remind\n(+M5 v2.1)", "WP6-C_E1_v2_with_buy_remind_Smoke32", "#f39c12"),
    ]
    x = np.arange(len(arms))
    w = 0.25
    succ = [tel[k]["metrics"]["r_succ"] * 100 for _, k, _ in arms]
    opt = [tel[k]["metrics"]["r_option"] * 100 for _, k, _ in arms]
    fin = [tel[k]["metrics"]["r_finish"] * 100 for _, k, _ in arms]

    b1 = ax.bar(x - w, succ, w, label="R_succ", color="#27ae60", edgecolor="#1e8449")
    b2 = ax.bar(x, opt, w, label="R_option", color="#2980b9", edgecolor="#1f618d")
    b3 = ax.bar(x + w, fin, w, label="R_finish", color="#95a5a6", edgecolor="#7f8c8d")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _, _ in arms], fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Metric (%)")
    ax.set_title("A. E1 模块级消融（Dev-Smoke-32 v1.1, n=32）", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: 2x2 Policy (E0 Base vs E1 SFT) x Harness (V1 vs v2_default)
    ax = axes[1]
    groups = ["E0 Base\n(Qwen3-8B)", "E1 SFT\n(Phase I)"]
    v1_vals = [tel["WP6-E1_E0_V1_Smoke32"]["metrics"]["r_succ"] * 100, tel["WP6-A_E1_V1_Smoke32"]["metrics"]["r_succ"] * 100]
    v2_vals = [tel["WP6-E2_E0_v2_default_Smoke32"]["metrics"]["r_succ"] * 100, tel["WP6-B_E1_v2_default_Smoke32"]["metrics"]["r_succ"] * 100]
    v1_fin = [tel["WP6-E1_E0_V1_Smoke32"]["metrics"]["r_finish"] * 100, tel["WP6-A_E1_V1_Smoke32"]["metrics"]["r_finish"] * 100]
    v2_fin = [tel["WP6-E2_E0_v2_default_Smoke32"]["metrics"]["r_finish"] * 100, tel["WP6-B_E1_v2_default_Smoke32"]["metrics"]["r_finish"] * 100]

    gx = np.arange(len(groups))
    gw = 0.30
    r1 = ax.bar(gx - gw / 2, v1_vals, gw, label="V1 (NoOp) R_succ", color="#e74c3c", alpha=0.85)
    r2 = ax.bar(gx + gw / 2, v2_vals, gw, label="V2.1 (v2_default) R_succ", color="#27ae60", alpha=0.90)
    ax.plot(gx - gw / 2, v1_fin, "o--", color="#922b21", label="V1 R_finish", linewidth=1.6)
    ax.plot(gx + gw / 2, v2_fin, "s-", color="#145a32", label="V2.1 R_finish", linewidth=1.6)
    for i, (bar, v) in enumerate(zip(r1, v1_vals)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold", color="#922b21")
    for i, (bar, v) in enumerate(zip(r2, v2_vals)):
        delta = v2_vals[i] - v1_vals[i]
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%\n(+{delta:.1f}pp)", ha="center", fontsize=9, fontweight="bold", color="#145a32")
    ax.set_xticks(gx)
    ax.set_xticklabels(groups, fontsize=10)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Metric (%)")
    ax.set_title("B. 2×2 能力与系统解耦（E0 Base vs E1 SFT × V1/V2.1）", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_smoke32_ablation_and_2x2.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Generalization on Dev-Rep-64 + Capability Slices (Smoke-32 vs Rep-64)
    if "WP6-F1_E1_V1_Rep64" in tel and "WP6-F2_E1_v2_default_Rep64" in tel:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
        # Panel A: Smoke-32 vs Rep-64 overall & multi-opt vs single-opt
        ax = axes[0]
        cats = [
            "Smoke-32\n全集 (n=32)",
            "Smoke-32\n多规格 (n=20)",
            "Dev-Rep-64\n全集 (n=64)",
            "Dev-Rep-64\n单规格 (n=49)",
            "Dev-Rep-64\n多规格 (n=15)",
        ]
        v1_s = [
            tel["WP6-A_E1_V1_Smoke32"]["metrics"]["r_succ"] * 100,
            slices["WP6-A_E1_V1_Smoke32"]["option_complexity"]["multi_opt"]["r_succ"] * 100,
            tel["WP6-F1_E1_V1_Rep64"]["metrics"]["r_succ"] * 100,
            slices["WP6-F1_E1_V1_Rep64"]["option_complexity"]["single_opt"]["r_succ"] * 100,
            slices["WP6-F1_E1_V1_Rep64"]["option_complexity"]["multi_opt"]["r_succ"] * 100,
        ]
        v2_s = [
            tel["WP6-B_E1_v2_default_Smoke32"]["metrics"]["r_succ"] * 100,
            slices["WP6-B_E1_v2_default_Smoke32"]["option_complexity"]["multi_opt"]["r_succ"] * 100,
            tel["WP6-F2_E1_v2_default_Rep64"]["metrics"]["r_succ"] * 100,
            slices["WP6-F2_E1_v2_default_Rep64"]["option_complexity"]["single_opt"]["r_succ"] * 100,
            slices["WP6-F2_E1_v2_default_Rep64"]["option_complexity"]["multi_opt"]["r_succ"] * 100,
        ]
        cx = np.arange(len(cats))
        cw = 0.34
        b1 = ax.bar(cx - cw / 2, v1_s, cw, label="E1 + V1", color="#95a5a6")
        b2 = ax.bar(cx + cw / 2, v2_s, cw, label="E1 + v2_default", color="#27ae60")
        for bar in b1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8)
        for bar in b2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#145a32")
        ax.set_xticks(cx)
        ax.set_xticklabels(cats, fontsize=8.5)
        ax.set_ylim(0, 92)
        ax.set_ylabel("R_succ (%)")
        ax.set_title("A. E1 在 Smoke-32 与互斥代表集 Dev-Rep-64 上的泛化表现", fontsize=10.5, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        # Panel B: Failure mode decomposition across key runs (stacked horizontal bars)
        ax = axes[1]
        run_order = [
            ("E0+V1 (Smoke-32)", "WP6-E1_E0_V1_Smoke32"),
            ("E0+V2 (Smoke-32)", "WP6-E2_E0_v2_default_Smoke32"),
            ("E1+V1 (Smoke-32)", "WP6-A_E1_V1_Smoke32"),
            ("E1+V2 (Smoke-32)", "WP6-B_E1_v2_default_Smoke32"),
            ("E1+V1 (Rep-64)", "WP6-F1_E1_V1_Rep64"),
            ("E1+V2 (Rep-64)", "WP6-F2_E1_v2_default_Rep64"),
        ]
        bucket_defs = [
            ("成功 (R_succ=1)", ["success"], "#2ecc71"),
            ("找对商品但漏选单值规格", ["target_premature_buy_omitted_single_val_opt"], "#f1c40f"),
            ("找对商品但漏选多值规格", ["target_premature_buy_omitted_multi_val_opt"], "#e67e22"),
            ("找对商品但选错规格值", ["target_wrong_option_value_chosen"], "#d35400"),
            ("买错商品 (检索/比较失误)", ["wrong_product_purchased", "wrong_product_same_cat_attr"], "#e74c3c"),
            ("超时/死循环/上下文超限", ["timeout_or_loop_after_reaching_target", "timeout_or_loop_retrieval_miss", "context_limit_termination"], "#8e44ad"),
            ("非法/格式错误终止", ["invalid_subpage_buy_death", "invalid_other_termination", "malformed_termination"], "#34495e"),
        ]
        y_pos = np.arange(len(run_order))
        left = np.zeros(len(run_order))
        for b_lbl, keys, color in bucket_defs:
            vals = []
            for _, rk in run_order:
                tot = tel[rk]["episodes"]
                c = sum(fine[rk].get(k, 0) for k in keys)
                vals.append(c / tot * 100.0)
            vals_arr = np.array(vals)
            ax.barh(y_pos, vals_arr, left=left, label=b_lbl, color=color, height=0.58)
            left += vals_arr
        ax.set_yticks(y_pos)
        ax.set_yticklabels([lbl for lbl, _ in run_order], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("占该组总任务比例 (%)")
        ax.set_title("B. 精细化失败归因构成（96 题真实模型交互轨迹）", fontsize=10.5, fontweight="bold")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, fontsize=7.8, frameon=True)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

        plt.tight_layout()
        fig.savefig(FIG_DIR / "fig2_rep64_generalization_and_failure_decomp.png", bbox_inches="tight")
        plt.close(fig)

    print("Saved figures to", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
