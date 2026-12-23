#!/usr/bin/env python3
"""WP-A4d.6: Generate Publication-Grade Visualizations (PNG 300-DPI + SVG) and
Updated Self-Contained Interactive 256-Task × 13-Run HTML Explorer for Stage A Final Closeout.

Outputs under `experiments/phase2/stage_a4d/figures/`:
  - fig01_dev256_per_task_heatmap_8models.{png,svg}
  - fig02_4x4_transitions_and_dual_channels_a4d.{png,svg}
  - fig03_dose_behavior_frontier_stage_a_final.{png,svg}
  - fig04_data_cleaning_and_5model_nll.{png,svg}
  - fig05_capability_slices_and_verdict_dashboard.{png,svg}
  - interactive_task_explorer_stage_a_final.html
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import numpy as np

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
AN_DIR = REPO_ROOT / "experiments/phase2/stage_a4d/analysis"
FIG_DIR = REPO_ROOT / "experiments/phase2/stage_a4d/figures"

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "PingFang SC", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["grid.linewidth"] = 0.6
plt.rcParams["text.color"] = "#1E293B"
plt.rcParams["axes.labelcolor"] = "#1E293B"
plt.rcParams["xtick.color"] = "#334155"
plt.rcParams["ytick.color"] = "#334155"

COL_SUCC = "#2A9D8F"
COL_TGTF = "#E9A825"
COL_WRGB = "#D64550"
COL_NONB = "#4A3B6B"

MODEL_COLS = [
    ("e0_s1", "E0 (S1)"),
    ("e1_s1", "E1 (S1)"),
    ("a4a_s1", "A4a (S1)"),
    ("m1_31_s1", "M1-31 (S1)"),
    ("m2_30_s1", "M2-30 (S1)"),
    ("m1_final_s1", "M1-F (S1)"),
    ("m2_final_s1", "M2-F* (S1)"),
    ("a4d_s31_s1", "A4d-31 (S1)"),
    ("a4d_s1", "A4d-F (S1)"),
    ("e1_s2", "E1 (S2)"),
    ("a4a_s2", "A4a (S2)"),
    ("m1_final_s2", "M1-F (S2)"),
    ("m2_final_s2", "M2-F* (S2)"),
    ("a4d_s31_s2", "A4d-31 (S2)"),
    ("a4d_s2", "A4d-F (S2)"),
]
T4_TO_INT = {
    "success": 0,
    "target_item_purchase_failure": 1,
    "wrong_item_purchase_failure": 2,
    "non_buy_termination": 3,
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig01_heatmap(tasks: list[dict[str, Any]]) -> None:
    d3_ord = {"e1_both_seeds_pass": 0, "e1_one_seed_pass": 1, "e1_both_seeds_fail": 2}
    ordered = sorted(
        tasks,
        key=lambda t: (
            d3_ord[t["diff_proxy_e1_2seed"]],
            -t["s1_8models_pass_count"],
            -(t["models"]["a4d_s1"]["r_succ"] + t["models"]["a4d_s2"]["r_succ"]),
            t["manifest_index"],
        ),
    )
    mat = np.zeros((len(ordered), len(MODEL_COLS)), dtype=int)
    for i, t in enumerate(ordered):
        for j, (rk, _) in enumerate(MODEL_COLS):
            mat[i, j] = T4_TO_INT[t["models"][rk]["terminal_4class"]]

    cmap = ListedColormap([COL_SUCC, COL_TGTF, COL_WRGB, COL_NONB])
    fig, ax = plt.subplots(figsize=(13.5, 9.5))
    ax.imshow(mat, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=3)

    ax.set_xticks(range(len(MODEL_COLS)))
    ax.set_xticklabels([lbl for _, lbl in MODEL_COLS], fontsize=9.5, fontweight="bold", rotation=25, ha="right")
    ax.axvline(8.5, color="#FFFFFF", linewidth=2.5)
    ax.axvline(6.5, color="#FEF08A", linewidth=1.2, linestyle="--")
    ax.axvline(12.5, color="#FEF08A", linewidth=1.2, linestyle="--")

    # Group separators for E1 2-seed proxy (120 / 72 / 64)
    ax.axhline(119.5, color="#FFFFFF", linewidth=2.0)
    ax.axhline(191.5, color="#FFFFFF", linewidth=2.0)
    ax.set_yticks([60, 156, 224])
    ax.set_yticklabels(["E1 双种子稳胜\n(120题)", "E1 单种子波动\n(72题)", "E1 双种子均败\n(64题)"], fontsize=10, fontweight="bold")

    ax.set_title(
        "Stage A 收官全景：Dev-SP-256 v1.1 逐题 9 模型 × 15 正式运行（3,840 轨）四类终局热图",
        fontsize=13, fontweight="bold", pad=14,
    )
    ax.set_xlabel("左侧：Schedule 1 (base_seed=1，9 模型) | 右侧：Schedule 2 (base_seed=1001，6 模型)；黄虚线标出 A4d-Step31 与 A4d-Final；*M2-F 含 Colab L4 FP8 分片", fontsize=8.8, labelpad=8)

    patches = [
        mpatches.Patch(color=COL_SUCC, label="成功购买 (Success)"),
        mpatches.Patch(color=COL_TGTF, label="目标品购买失败 (TargetBuyFail)"),
        mpatches.Patch(color=COL_WRGB, label="错品购买失败 (WrongBuy)"),
        mpatches.Patch(color=COL_NONB, label="未购买终止 (NonBuy)"),
    ]
    ax.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, frameon=True, fontsize=9.5)
    save_fig(fig, "fig01_dev256_per_task_heatmap_8models")


def make_fig02_transitions(report: dict[str, Any]) -> None:
    tr = report["transitions_4x4"]["dual_512"]
    order = ["success", "wrong_item_purchase_failure", "target_item_purchase_failure", "non_buy_termination"]
    short = ["成功", "错买", "目标失败", "未购买"]

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.7), gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})
    pairs = [
        ("E1_to_A4d", "E1 → A4d-Final (512轨)\n净胜 +14 轨 (+2.73 pp)"),
        ("E1_to_A4a", "E1 → E1-A4a (512轨)\n净胜 +8 轨 (+1.56 pp)"),
        ("E1_to_M1_Final", "E1 → M1-Final (512轨)\n净败 -15 轨 (-2.93 pp)"),
    ]
    for ax, (key, title) in zip(axes[:3], pairs):
        m = np.array([[tr[key]["matrix"][r][c] for c in order] for r in order], dtype=int)
        im = ax.imshow(m, cmap="YlGnBu", vmin=0, vmax=275)
        ax.set_xticks(range(4))
        ax.set_xticklabels(short, fontsize=9)
        ax.set_yticks(range(4))
        ax.set_yticklabels(short, fontsize=9)
        ax.set_xlabel("目标模型终局", fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel("基线 E1 终局", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        for i in range(4):
            for j in range(4):
                val = m[i, j]
                color = "white" if val > 140 else "#0F172A"
                weight = "bold" if (i == 1 and j == 0) or (i == 0 and j == 3) or i == j else "normal"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=10, fontweight=weight)
        # Highlight WB->S (1,0) in green and S->NB (0,3) in red
        ax.add_patch(mpatches.Rectangle((-0.48, 0.52), 0.96, 0.96, fill=False, edgecolor="#16A34A", linewidth=2.2))
        ax.add_patch(mpatches.Rectangle((2.52, -0.48), 0.96, 0.96, fill=False, edgecolor="#DC2626", linewidth=2.2))

    # Panel 4: Dual-channel bar chart (WB->S vs S->NB vs Net)
    ax4 = axes[3]
    names = ["E1→A4a", "E1→A4d\nStep31", "E1→A4d\nFinal", "E1→M1-F", "M1→A4d\nStep31"]
    keys4 = ["E1_to_A4a", "E1_to_A4d_Step31", "E1_to_A4d", "E1_to_M1_Final", "M1_Final_to_A4d_Step31"]
    wb_s = [tr[k]["WB_to_S"] for k in keys4]
    nb_s = [tr[k]["NB_to_S"] for k in keys4]
    s_nb = [-tr[k]["S_to_NB"] for k in keys4]
    nets = [tr[k]["net_success_delta"] for k in keys4]
    x = np.arange(len(names))
    w = 0.28
    ax4.bar(x - w, wb_s, width=w, color="#2A9D8F", label="错买→成功 (WB→S)")
    ax4.bar(x, nb_s, width=w, color="#0284C7", label="未买→成功 (NB→S)")
    ax4.bar(x + w, s_nb, width=w, color="#DC2626", label="成功→未买反噬 (-S→NB)")
    ax4.axhline(0, color="#334155", linewidth=0.9)
    for xi, nval in zip(x, nets):
        y_pos = max(wb_s[xi], nb_s[xi]) + 4
        ax4.text(xi, y_pos, f"净值 {nval:+d}", ha="center", va="bottom", fontsize=9, fontweight="bold",
                 color="#0F766E" if nval > 0 else "#B91C1C")
    ax4.set_xticks(x)
    ax4.set_xticklabels(names, fontsize=9)
    ax4.set_ylabel("轨迹数 (512轨双种子配对)", fontsize=9)
    ax4.set_title("双通道翻转净效应对比", fontsize=10.5, fontweight="bold", pad=8)
    ax4.set_ylim(-55, 62)
    ax4.grid(axis="y", alpha=0.5)
    ax4.legend(fontsize=8, loc="lower left")

    fig.suptitle("Stage A 4×4 终局翻转矩阵与「错买挽回 vs 稳胜反噬」双通道分解（Dev-SP-256 双种子 512 轨）", fontsize=12.5, fontweight="bold", y=1.03)
    save_fig(fig, "fig02_4x4_transitions_and_dual_channels_a4d")


def make_fig03_dose_frontier(report: dict[str, Any]) -> None:
    ds = report["dual_seed_summary"]
    pr = report["per_run_summary"]

    # Dose points (dL2, label, R_succ, NonBuy, WrongBuy, rep_sub, t0_pn, is_dual)
    pts = [
        (0.000, "E1-SFT", ds["E1-SFT"]["R_succ_pct"], ds["E1-SFT"]["NonBuy_pct"], ds["E1-SFT"]["WrongBuy_pct"],
         ds["E1-SFT"]["repeat_same_subpage_clicks_mean_per_256"], ds["E1-SFT"]["turn0_price_noise_corrected_sem_pct"], True, "#1D4ED8"),
        (0.281, "A4d-Step31\n(Ep1)", ds["A4d-Step31"]["R_succ_pct"], ds["A4d-Step31"]["NonBuy_pct"], ds["A4d-Step31"]["WrongBuy_pct"],
         ds["A4d-Step31"]["repeat_same_subpage_clicks_mean_per_256"], ds["A4d-Step31"]["turn0_price_noise_corrected_sem_pct"], True, "#0284C7"),
        (0.351, "E1-A4a", ds["E1-A4a"]["R_succ_pct"], ds["E1-A4a"]["NonBuy_pct"], ds["E1-A4a"]["WrongBuy_pct"],
         ds["E1-A4a"]["repeat_same_subpage_clicks_mean_per_256"], ds["E1-A4a"]["turn0_price_noise_corrected_sem_pct"], True, "#0D9488"),
        (0.365, "A4d-Final\n(Ep2)", ds["A4d-Final"]["R_succ_pct"], ds["A4d-Final"]["NonBuy_pct"], ds["A4d-Final"]["WrongBuy_pct"],
         ds["A4d-Final"]["repeat_same_subpage_clicks_mean_per_256"], ds["A4d-Final"]["turn0_price_noise_corrected_sem_pct"], True, "#15803D"),
        (0.840, "M1-31 (S1)", pr["m1_31_s1"]["R_succ_pct"], pr["m1_31_s1"]["NonBuy_pct"], pr["m1_31_s1"]["WrongBuy_pct"],
         pr["m1_31_s1"]["repeat_same_subpage_clicks_per_256"], pr["m1_31_s1"]["turn0_price_noise_corrected_sem_pct"], False, "#F59E0B"),
        (0.858, "M2-30 (S1)", pr["m2_30_s1"]["R_succ_pct"], pr["m2_30_s1"]["NonBuy_pct"], pr["m2_30_s1"]["WrongBuy_pct"],
         pr["m2_30_s1"]["repeat_same_subpage_clicks_per_256"], pr["m2_30_s1"]["turn0_price_noise_corrected_sem_pct"], False, "#EC4899"),
        (1.278, "M1-Final", ds["M1-Final"]["R_succ_pct"], ds["M1-Final"]["NonBuy_pct"], ds["M1-Final"]["WrongBuy_pct"],
         ds["M1-Final"]["repeat_same_subpage_clicks_mean_per_256"], ds["M1-Final"]["turn0_price_noise_corrected_sem_pct"], True, "#DC2626"),
        (1.296, "M2-Final*", ds["M2-Final*"]["R_succ_pct"], ds["M2-Final*"]["NonBuy_pct"], ds["M2-Final*"]["WrongBuy_pct"],
         ds["M2-Final*"]["repeat_same_subpage_clicks_mean_per_256"], ds["M2-Final*"]["turn0_price_noise_corrected_sem_pct"], True, "#7C3AED"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))

    # Panel 1: dL2 vs R_succ
    ax = axes[0]
    for dl2, lbl, rs, nb, wb, rsp, pn, is_d, col in pts:
        mk = "o" if is_d else "s"
        sz = 140 if "A4d" in lbl else 90
        ax.scatter(dl2, rs, s=sz, c=col, marker=mk, zorder=5, edgecolor="#0F172A", linewidth=1.2 if "A4d" in lbl else 0.7)
        dy = 0.65 if lbl not in ("E1-A4a", "M1-31 (S1)") else -1.15
        dx = 0.03 if dl2 < 1.1 else -0.05
        ha = "left" if dl2 < 1.1 else "right"
        ax.text(dl2 + dx, rs + dy, f"{lbl}\n({rs:.2f}%)", fontsize=8.5, fontweight="bold" if "A4d" in lbl else "normal", color=col, ha=ha)
    ax.axhline(62.5, color="#15803D", linestyle="--", linewidth=1.0, alpha=0.7, label="Tier 1 门槛 (62.5%)")
    ax.axhline(60.0, color="#DC2626", linestyle=":", linewidth=1.0, alpha=0.7, label="Tier 4 否决线 (60.0%)")
    ax.set_xlabel("相对 E1 的 LoRA 参数位移 ‖ΔW‖ (L2)", fontsize=9.5)
    ax.set_ylabel("严格成功率 R_succ (%)", fontsize=9.5)
    ax.set_title("A. 参数位移 vs 端到端成功率", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-0.08, 1.42)
    ax.set_ylim(54.5, 67.0)
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=8, loc="lower left")

    # Panel 2: WrongBuy vs NonBuy Pareto frontier
    ax = axes[1]
    for dl2, lbl, rs, nb, wb, rsp, pn, is_d, col in pts:
        mk = "o" if is_d else "s"
        sz = 140 if "A4d" in lbl else 90
        ax.scatter(wb, nb, s=sz, c=col, marker=mk, zorder=5, edgecolor="#0F172A", linewidth=1.2 if "A4d" in lbl else 0.7)
        off_y = 0.9 if lbl != "E1-A4a" else -1.8
        ax.text(wb + 0.3, nb + off_y, f"{lbl.replace(chr(10), ' ')}", fontsize=8.3, fontweight="bold" if "A4d" in lbl else "normal", color=col)
    ax.axvline(21.5, color="#15803D", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.axhline(8.5, color="#15803D", linestyle="--", linewidth=0.9, alpha=0.6, label="Tier 1 安全区 (WB≤21.5, NB≤8.5)")
    ax.add_patch(mpatches.Rectangle((8, 0), 13.5, 8.5, color="#DCFCE7", alpha=0.35, zorder=1))
    ax.set_xlabel("错品购买失败率 WrongBuy (%)", fontsize=9.5)
    ax.set_ylabel("未购买终止率 NonBuy (%)", fontsize=9.5)
    ax.set_title("B. 错买 vs 未买帕累托前沿（左下更优）", fontsize=10.5, fontweight="bold")
    ax.set_xlim(9.5, 28.5)
    ax.set_ylim(2.5, 26.0)
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 3: Side effects (Repeat Subpage & Turn-0 Price Noise)
    ax = axes[2]
    for dl2, lbl, rs, nb, wb, rsp, pn, is_d, col in pts:
        mk = "o" if is_d else "s"
        sz = 140 if "A4d" in lbl else 90
        ax.scatter(pn, rsp, s=sz, c=col, marker=mk, zorder=5, edgecolor="#0F172A", linewidth=1.2 if "A4d" in lbl else 0.7)
        off_y = 6 if lbl not in ("E1-A4a", "M2-Final*") else -13
        ax.text(pn + 0.5, rsp + off_y, lbl.replace("\n", " "), fontsize=8.3, fontweight="bold" if "A4d" in lbl else "normal", color=col)
    ax.axvline(25.0, color="#15803D", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.axhline(45.0, color="#15803D", linestyle="--", linewidth=0.9, alpha=0.6, label="Tier 1 安全区 (T0PN≤25%, RepSub≤45)")
    ax.add_patch(mpatches.Rectangle((18, 0), 7.0, 45.0, color="#DCFCE7", alpha=0.35, zorder=1))
    ax.set_xlabel("首搜语义价格噪声率 Turn-0 Price Noise (%)", fontsize=9.5)
    ax.set_ylabel("同品重复子页点击均次 / 256 轨", fontsize=9.5)
    ax.set_title("C. 两大离线副作用遏制效果（左下更优）", fontsize=10.5, fontweight="bold")
    ax.set_xlim(20.0, 46.0)
    ax.set_ylim(0, 175)
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Stage A 剂量—行为前沿：无损低剂量 + 精准清洗（A4d）在 ‖ΔW‖=0.365 处实现帕累托突破（圆点=512轨双种子，方点=256轨S1）",
                 fontsize=12, fontweight="bold", y=1.03)
    save_fig(fig, "fig03_dose_behavior_frontier_stage_a_final")


def make_fig04_data_and_nll(report: dict[str, Any]) -> None:
    nll = report["nll_5models_common267"]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.9))

    # Panel 1: View-A4b-248 vs View-A4d-rev1 cleaning comparison
    ax = axes[0]
    cats = ["首搜真实\n价格噪声", "改写真实\n价格噪声", "有监督轮\n(×0.1)", "历史纠错\n掩码轮数"]
    v_a4b = [46, 7, 98.1, 453]
    v_a4d = [0, 0, 92.4, 512]
    # Better: show clean percentage bars for hygiene + supervision retention
    cats_p = ["首搜真实价格噪声率\n(有效Turn-0)", "改写真实价格噪声率\n(有效改写轮)", "Teacher记录\n完整保留率", "历史有效监督轮\n保留率"]
    a4b_vals = [52.27, 11.48, 100.0, 100.0]
    a4d_vals = [0.0, 0.0, 100.0, 94.19]
    y = np.arange(len(cats_p))
    h = 0.34
    ax.barh(y + h / 2, a4b_vals, height=h, color="#94A3B8", label="原 View-A4b-248 (M1)")
    ax.barh(y - h / 2, a4d_vals, height=h, color="#2A9D8F", label="正式 View-A4d-rev1 (A4d)")
    for yi, va, vd in zip(y, a4b_vals, a4d_vals):
        ax.text(va + 1.5, yi + h / 2, f"{va:.1f}%", va="center", fontsize=8.5, color="#475569")
        ax.text(vd + 1.5, yi - h / 2, f"{vd:.1f}%", va="center", fontsize=8.5, fontweight="bold", color="#0F766E")
    ax.set_yticks(y)
    ax.set_yticklabels(cats_p, fontsize=8.8)
    ax.set_xlim(0, 118)
    ax.set_xlabel("比例 (%)", fontsize=9)
    ax.set_title("A. WP-A4d.2 数据语义清洗前后对比 (N=248)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.5)
    ax.legend(fontsize=8, loc="lower right")

    # Panel 2: Common-267 NLL across 3 slices (View3-119, A3.2-New-129, Heldout-19)
    ax = axes[1]
    models = [x["model"] for x in nll]
    x = np.arange(len(models))
    w = 0.25
    v3 = [x["view3_119_nll"] for x in nll]
    a32 = [x["a32_new_129_nll"] for x in nll]
    ho = [x["heldout_19_nll"] for x in nll]
    ax.bar(x - w, v3, width=w, color="#3B82F6", label="共同旧训练集 View3-119")
    ax.bar(x, a32, width=w, color="#10B981", label="A3.2 新增集 129 题")
    ax.bar(x + w, ho, width=w, color="#F59E0B", label="未入训 Heldout-19")
    for xi, vv, aa, hh in zip(x, v3, a32, ho):
        ax.text(xi + w, hh + 0.015, f"{hh:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if xi == 2 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.8, rotation=15)
    ax.set_ylim(0.95, 1.52)
    ax.set_ylabel("Token Mean NLL（越低离线拟合越深）", fontsize=9)
    ax.set_title("B. 公共 267 题三切片 NLL（仅 Heldout-19 未入训）", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.5)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 3: EOS NLL (log scale) vs Action NLL
    ax = axes[2]
    eos_vals = [x["eos_nll"] * 1e5 for x in nll]
    cols_eos = ["#1D4ED8", "#0D9488", "#15803D", "#DC2626", "#7C3AED"]
    bars = ax.bar(x, eos_vals, color=cols_eos, width=0.55)
    for b, ev in zip(bars, eos_vals):
        ax.text(b.get_x() + b.get_width() / 2, ev + 0.25, f"{ev:.2f}e-5", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.8, rotation=15)
    ax.set_ylabel("EOS Mean NLL ($\\times 10^{-5}$)", fontsize=9)
    ax.set_ylim(0, 9.8)
    ax.set_title("C. EOS 终止分布健康度（A4d 无损修复 vs A4a）", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.5)

    fig.suptitle("数据质量治理成效与 5 模型公共 267 题离线 NLL 诊断（离线 NLL 仅作诊断，不替代在线评测）", fontsize=12, fontweight="bold", y=1.03)
    save_fig(fig, "fig04_data_cleaning_and_5model_nll")


def make_fig05_slices_and_verdict(report: dict[str, Any]) -> None:
    sb = report["slice_breakdown"]
    ver = report["verdict"]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel 1: 5 dual-seed models across 6 key slices
    ax = axes[0]
    slices = [
        ("all_256", "全量 256 题"),
        ("single_opt_194", "单规格\n(194)"),
        ("multi_opt_62", "多规格\n(62)"),
        ("opt_exceeds_budget_79", "规格超预算\n(79)"),
        ("e1_steady_win_120", "E1 稳胜题\n(120)"),
        ("e1_dual_fail_64", "E1 双败题\n(64)"),
    ]
    models = [
        ("E1-SFT", "#1D4ED8"),
        ("E1-A4a", "#0D9488"),
        ("A4d-Step31", "#0284C7"),
        ("A4d-Final", "#15803D"),
        ("M1-Final", "#DC2626"),
        ("M2-Final*", "#7C3AED"),
    ]
    x = np.arange(len(slices))
    w = 0.135
    for mi, (mn, col) in enumerate(models):
        vals = [sb[sk]["dual_seed"][mn]["R_succ_pct"] for sk, _ in slices]
        offset = (mi - 2.5) * w
        bars = ax.bar(x + offset, vals, width=w, color=col, label=mn, edgecolor="#0F172A" if "A4d" in mn else "none", linewidth=0.7)
        if mn == "A4d-Step31":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0284C7")
    ax.set_xticks(x)
    ax.set_xticklabels([sl for _, sl in slices], fontsize=9)
    ax.set_ylim(0, 114)
    ax.set_ylabel("双种子 512 轨严格成功率 R_succ (%)", fontsize=9.5)
    ax.set_title("A. 6 个双种子模型在 6 大固定难度与结构切片上的表现", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.5)
    ax.legend(fontsize=8.5, ncol=3, loc="upper right")

    # Panel 2: Pre-Frozen Tier 1 & Tier 4 Gate Dashboard
    ax = axes[1]
    ax.axis("off")
    ax.set_title("B. 预冻结四档裁决门禁核验仪表板", fontsize=11, fontweight="bold", pad=8)

    # Banner
    ax.add_patch(mpatches.FancyBboxPatch((0.02, 0.85), 0.96, 0.12, boxstyle="round,pad=0.015", facecolor="#DCFCE7", edgecolor="#15803D", linewidth=1.8))
    ax.text(0.50, 0.91, "正式裁决：第一档（Tier 1）— 推荐 A4d 作为 Stage C 主初始策略",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#14532D")

    rows = [
        ("Tier 4 否决: R_succ < 60.0%", "63.67%", "CLEAR", True),
        ("Tier 4 否决: NonBuy > 10.0%", "7.42%", "CLEAR", True),
        ("Tier 4 否决: E1稳胜→未买 ≥ 12", "S1=6 / S2=4", "CLEAR", True),
        ("Tier 1 门禁: R_succ ≥ 62.5%", "63.67% (+1.17pp)", "PASS", True),
        ("Tier 1 门禁: NonBuy ≤ 8.5%", "7.42% (-1.08pp)", "PASS", True),
        ("Tier 1 门禁: WrongBuy ≤ 21.5%", "20.51% (-0.99pp)", "PASS", True),
        ("Tier 1 门禁: multi_opt ≥ 50.0%", "52.42% (+2.42pp)", "PASS", True),
        ("Tier 1 门禁: single_opt ≥ 64.0%", "67.27% (+3.27pp)", "PASS", True),
        ("Tier 1 门禁: 重复子页均次 ≤ 45.0", "45.0 (S1=33/S2=57)", "PASS (压线)", True),
        ("Tier 1 门禁: 首搜真实价格噪声 ≤ 25%", "23.83% (-1.17pp)", "PASS", True),
    ]
    y0 = 0.77
    dy = 0.077
    for idx, (label, val, status, ok) in enumerate(rows):
        yy = y0 - idx * dy
        bg = "#F8FAFC" if idx % 2 == 0 else "#FFFFFF"
        ax.add_patch(mpatches.Rectangle((0.02, yy - 0.03), 0.96, 0.068, facecolor=bg, edgecolor="#E2E8F0", linewidth=0.6))
        ax.text(0.04, yy, label, va="center", ha="left", fontsize=8.8, color="#1E293B")
        ax.text(0.68, yy, val, va="center", ha="right", fontsize=8.8, fontweight="bold", color="#0F172A")
        st_col = "#15803D" if status in ("PASS", "CLEAR") else "#B45309"
        ax.text(0.95, yy, status, va="center", ha="right", fontsize=8.6, fontweight="bold", color=st_col)

    ax.text(0.02, 0.01, "注：四档门槛属项目工程决策规则，非统计显著性结论；A4d vs E1 全量 CI=[-1.56,+7.23] 跨零，multi_opt CI=[+2.42,+18.55] 显著。",
            fontsize=7.8, color="#475569")
    save_fig(fig, "fig05_capability_slices_and_verdict_dashboard")


def build_interactive_html(tasks: list[dict[str, Any]]) -> None:
    slim = []
    for t in tasks:
        m_slim = {}
        for rk, _ in MODEL_COLS:
            m = t["models"][rk]
            m_slim[rk] = {
                "t4": m["terminal_4class"],
                "st": m["status"],
                "s": m["steps"],
                "rs": m["r_succ"],
                "fb": m["failure_behavior_bucket"],
                "be": m["backend"],
                "sp": m["subpage_clicks"],
                "rsp": m["repeat_same_subpage_clicks"],
                "pn": int(m["first_search_price_noise_corrected_sem"]),
                "rt": int(m["reached_target"]),
                "ex": int(m["exited_wrong_item"]),
                "q": m["first_query"],
                "pa": m["purchased_asin"],
            }
        slim.append({
            "idx": t["manifest_index"],
            "seq": t["dev_seq"],
            "tid": t["task_id"],
            "dom": t["domain_zh"],
            "ins": t["instruction_simple"],
            "mo": int(t["is_multi_opt"]),
            "sv": int(t["has_single_val_group"]),
            "oj": int(t["opt_exceeds_budget"]),
            "d4": t["diff_proxy_e0_e1_s1"],
            "d3": t["diff_proxy_e1_2seed"],
            "p8": t["s1_8models_pass_count"],
            "m": m_slim,
        })

    data_json = json.dumps(slim, ensure_ascii=False)
    cols_json = json.dumps(MODEL_COLS, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stage A Final Closeout — Dev-SP-256 逐题 8 模型 × 13 运行交互浏览器</title>
<style>
  :root {{ --succ:#2A9D8F; --tgtf:#E9A825; --wrgb:#D64550; --nonb:#4A3B6B; --bg:#F8FAFC; --ink:#0F172A; --muted:#475569; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", sans-serif; margin:0; padding:18px 22px; background:var(--bg); color:var(--ink); }}
  h1 {{ font-size:20px; margin:0 0 4px 0; }}
  .sub {{ font-size:13px; color:var(--muted); margin-bottom:14px; }}
  .bar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; background:#fff; padding:12px 14px; border:1px solid #CBD5E1; border-radius:8px; margin-bottom:12px; }}
  .bar label {{ font-size:12px; font-weight:600; color:#334155; display:flex; flex-direction:column; gap:3px; }}
  .bar select, .bar input {{ font-size:12px; padding:4px 8px; border:1px solid #CBD5E1; border-radius:5px; background:#fff; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:12px; margin-bottom:12px; font-size:12.5px; }}
  .pill {{ background:#fff; border:1px solid #CBD5E1; border-radius:6px; padding:6px 10px; font-weight:600; }}
  .legend {{ display:flex; gap:14px; flex-wrap:wrap; font-size:12px; margin-bottom:10px; align-items:center; }}
  .sw {{ display:inline-block; width:12px; height:12px; border-radius:3px; vertical-align:-2px; margin-right:4px; }}
  .tbl-wrap {{ overflow-x:auto; background:#fff; border:1px solid #CBD5E1; border-radius:8px; max-height:68vh; overflow-y:auto; }}
  table {{ border-collapse:collapse; width:100%; font-size:11.5px; }}
  th {{ position:sticky; top:0; background:#F1F5F9; padding:7px 5px; border-bottom:2px solid #CBD5E1; text-align:center; white-space:nowrap; z-index:2; }}
  th.left, td.left {{ text-align:left; }}
  th.a4d {{ background:#DCFCE7; color:#14532D; }}
  td {{ padding:5px 5px; border-bottom:1px solid #E2E8F0; text-align:center; vertical-align:middle; }}
  tr:hover td {{ background:#F8FAFC; }}
  .cell {{ display:inline-block; padding:3px 5px; border-radius:4px; color:#fff; font-weight:600; font-size:10.5px; min-width:40px; cursor:pointer; }}
  .c-success {{ background:var(--succ); }}
  .c-target_item_purchase_failure {{ background:var(--tgtf); color:#0F172A; }}
  .c-wrong_item_purchase_failure {{ background:var(--wrgb); }}
  .c-non_buy_termination {{ background:var(--nonb); }}
  .tag {{ display:inline-block; font-size:10px; padding:1px 5px; border-radius:3px; background:#E2E8F0; color:#1E293B; margin-right:3px; }}
  .tag-mo {{ background:#DBEAFE; color:#1E40AF; }}
  .tag-oj {{ background:#FEF3C7; color:#92400E; }}
  .detail {{ background:#fff; border:1px solid #94A3B8; border-radius:8px; padding:12px 14px; margin-top:12px; font-size:12.5px; display:none; }}
  .detail h3 {{ margin:0 0 6px 0; font-size:14px; }}
  .sep {{ border-left:2px solid #94A3B8 !important; }}
</style>
</head>
<body>
<h1>Phase II Stage A 收官 — Dev-SP-256 v1.1 逐题 9 模型 × 15 运行交互浏览器</h1>
<div class="sub">覆盖全部 256 题 × 15 正式评测运行（Schedule 1 全 9 模型 + Schedule 2 六模型 = 3,840 轨，0 基础设施错误）。绿色表头标示本轮 Stage A4d 两个双种子检查点：<b>A4d-Step31 (64.06%, Ep1 补充校准)</b> 与 <b>A4d-Final (63.67%, 预绑定 Tier 1)</b>；*M2-Final S1 索引 202..255 及 S2 全部采用 Colab L4 FP8 8-bit。点击任意色块查看该题全部 15 运行详情。</div>

<div class="bar">
  <label>E1 双种子分层
    <select id="f_d3">
      <option value="all">全部 (256)</option>
      <option value="e1_both_seeds_pass">E1 双种子稳胜 (120)</option>
      <option value="e1_one_seed_pass">E1 单种子波动 (72)</option>
      <option value="e1_both_seeds_fail">E1 双种子均败 (64)</option>
    </select>
  </label>
  <label>任务结构
    <select id="f_struct">
      <option value="all">全部</option>
      <option value="mo">多规格 (62)</option>
      <option value="so">单规格 (194)</option>
      <option value="oj">规格超预算 (79)</option>
    </select>
  </label>
  <label>A4d 关键翻转筛选
    <select id="f_flip">
      <option value="all">全部</option>
      <option value="e1_df_a4d_bw">E1 双败 → A4d 双种子均胜 (7)</option>
      <option value="e1_wb_a4d_s">E1 错买 → A4d 胜 (S1/S2任一)</option>
      <option value="m1_nb_a4d_s">M1-Final 未买 → A4d 胜 (S1/S2任一)</option>
      <option value="e1_sw_a4d_nb">E1 稳胜 → A4d 未买 (S1=6/S2=4)</option>
      <option value="all8_pass">S1 全 8 模型均胜</option>
      <option value="all8_fail">S1 全 8 模型均败</option>
    </select>
  </label>
  <label>商品领域
    <select id="f_dom"><option value="all">全部领域</option></select>
  </label>
  <label>关键词 / Task ID
    <input id="f_q" type="text" placeholder="搜索指令或 task_id..." />
  </label>
</div>

<div class="legend">
  <span><span class="sw" style="background:var(--succ)"></span>成功 (S)</span>
  <span><span class="sw" style="background:var(--tgtf)"></span>目标失败 (TF)</span>
  <span><span class="sw" style="background:var(--wrgb)"></span>错买 (WB)</span>
  <span><span class="sw" style="background:var(--nonb)"></span>未购买 (NB)</span>
  <span style="color:#64748B">数字表示步数；点击任意行/块查看详情</span>
</div>

<div class="stats" id="stats"></div>

<div class="tbl-wrap">
<table>
  <thead>
    <tr>
      <th>#</th>
      <th class="left">Task ID & 指令摘要</th>
      {"".join(f'<th class="{"sep " if i==9 else ""}{"a4d" if "a4d" in rk else ""}">{lbl}</th>' for i, (rk, lbl) in enumerate(MODEL_COLS))}
    </tr>
  </thead>
  <tbody id="tb"></tbody>
</table>
</div>

<div class="detail" id="detail"></div>

<script>
const DATA = {data_json};
const COLS = {cols_json};
const SHORT = {{
  "success": "S",
  "target_item_purchase_failure": "TF",
  "wrong_item_purchase_failure": "WB",
  "non_buy_termination": "NB"
}};

const domSel = document.getElementById("f_dom");
[...new Set(DATA.map(d => d.dom))].sort().forEach(dm => {{
  const opt = document.createElement("option");
  opt.value = dm; opt.textContent = dm;
  domSel.appendChild(opt);
}});

function matchFlip(t, fl) {{
  const m = t.m;
  if (fl === "all") return true;
  if (fl === "e1_df_a4d_bw") return t.d3 === "e1_both_seeds_fail" && m.a4d_s1.rs === 1 && m.a4d_s2.rs === 1;
  if (fl === "e1_wb_a4d_s") return (m.e1_s1.t4 === "wrong_item_purchase_failure" && m.a4d_s1.rs === 1) || (m.e1_s2.t4 === "wrong_item_purchase_failure" && m.a4d_s2.rs === 1);
  if (fl === "m1_nb_a4d_s") return (m.m1_final_s1.t4 === "non_buy_termination" && m.a4d_s1.rs === 1) || (m.m1_final_s2.t4 === "non_buy_termination" && m.a4d_s2.rs === 1);
  if (fl === "e1_sw_a4d_nb") return t.d3 === "e1_both_seeds_pass" && (m.a4d_s1.t4 === "non_buy_termination" || m.a4d_s2.t4 === "non_buy_termination");
  if (fl === "all8_pass") return t.p8 === 8;
  if (fl === "all8_fail") return t.p8 === 0;
  return true;
}}

function showDetail(t) {{
  const box = document.getElementById("detail");
  let rows = COLS.map(([rk, lbl]) => {{
    const x = t.m[rk];
    return `<tr><td class="left"><b>${{lbl}}</b> (${{x.be}})</td><td><span class="cell c-${{x.t4}}">${{SHORT[x.t4]}}</span></td><td>${{x.s}}</td><td>${{x.rsp}}/${{x.sp}}</td><td>${{x.pn ? "有噪声" : "洁净"}}</td><td>${{x.rt ? "是" : "否"}}</td><td>${{x.ex ? "是" : "否"}}</td><td class="left">${{x.q}}</td></tr>`;
  }}).join("");
  box.innerHTML = `<h3>#${{t.seq}} | Task ID: ${{t.tid}} | 领域: ${{t.dom}}</h3>
    <div style="margin-bottom:8px;color:#334155">${{t.ins}}</div>
    <table><thead><tr><th class="left">模型运行</th><th>终局</th><th>步数</th><th>重复/总子页</th><th>首搜价格噪声</th><th>到目标品</th><th>错品退出</th><th class="left">首搜查询词</th></tr></thead><tbody>${{rows}}</tbody></table>`;
  box.style.display = "block";
}}

function render() {{
  const d3 = document.getElementById("f_d3").value;
  const st = document.getElementById("f_struct").value;
  const fl = document.getElementById("f_flip").value;
  const dm = document.getElementById("f_dom").value;
  const q = document.getElementById("f_q").value.trim().toLowerCase();

  const filtered = DATA.filter(t => {{
    if (d3 !== "all" && t.d3 !== d3) return false;
    if (st === "mo" && !t.mo) return false;
    if (st === "so" && t.mo) return false;
    if (st === "oj" && !t.oj) return false;
    if (dm !== "all" && t.dom !== dm) return false;
    if (!matchFlip(t, fl)) return false;
    if (q && !(t.tid.includes(q) || t.ins.toLowerCase().includes(q))) return false;
    return true;
  }});

  const n = filtered.length || 1;
  const e1Dual = filtered.reduce((a, t) => a + t.m.e1_s1.rs + t.m.e1_s2.rs, 0) / (2 * n) * 100;
  const a4dDual = filtered.reduce((a, t) => a + t.m.a4d_s1.rs + t.m.a4d_s2.rs, 0) / (2 * n) * 100;
  const m1Dual = filtered.reduce((a, t) => a + t.m.m1_final_s1.rs + t.m.m1_final_s2.rs, 0) / (2 * n) * 100;
  document.getElementById("stats").innerHTML =
    `<span class="pill">当前筛选题数: ${{filtered.length}} / 256</span>` +
    `<span class="pill">E1 双种子: ${{e1Dual.toFixed(1)}}%</span>` +
    `<span class="pill" style="background:#DCFCE7;border-color:#15803D;color:#14532D">A4d 双种子: ${{a4dDual.toFixed(1)}}%</span>` +
    `<span class="pill">M1-Final 双种子: ${{m1Dual.toFixed(1)}}%</span>`;

  const tb = document.getElementById("tb");
  tb.innerHTML = "";
  filtered.forEach(t => {{
    const tr = document.createElement("tr");
    let tags = (t.mo ? '<span class="tag tag-mo">多规格</span>' : '') + (t.oj ? '<span class="tag tag-oj">超预算</span>' : '');
    let cells = COLS.map(([rk], i) => {{
      const x = t.m[rk];
      return `<td class="${{i===9?'sep':''}}"><span class="cell c-${{x.t4}}">${{SHORT[x.t4]}} ${{x.s}}</span></td>`;
    }}).join("");
    tr.innerHTML = `<td>${{t.seq}}</td><td class="left"><b>${{t.tid}}</b> ${{tags}}<div style="color:#475569;max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${{t.ins}}</div></td>${{cells}}`;
    tr.onclick = () => showDetail(t);
    tb.appendChild(tr);
  }});
}}

["f_d3", "f_struct", "f_flip", "f_dom", "f_q"].forEach(id => document.getElementById(id).addEventListener("input", render));
render();
</script>
</body>
</html>
"""
    (FIG_DIR / "interactive_task_explorer_stage_a_final.html").write_text(html, encoding="utf-8")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    report = json.loads((AN_DIR / "stage_a4d_full_analysis.json").read_text(encoding="utf-8"))
    tasks = json.loads((AN_DIR / "per_task_alignment_dev256_8models_13runs.json").read_text(encoding="utf-8"))
    make_fig01_heatmap(tasks)
    make_fig02_transitions(report)
    make_fig03_dose_frontier(report)
    make_fig04_data_and_nll(report)
    make_fig05_slices_and_verdict(report)
    build_interactive_html(tasks)
    print(f"Generated 5 PNG/SVG figure pairs + interactive HTML explorer in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
