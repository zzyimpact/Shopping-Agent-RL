#!/usr/bin/env python3
"""WP-Retrospective.5: Generate Publication-Grade Vector (SVG/PDF) & 300-DPI PNG Visualizations
and Chart Source Data for the Stage A Comprehensive Retrospective.

Generates 6 cohesive, high-information-density figures under:
  experiments/phase2/stage_a_retrospective/figures/
    - fig01_stage_a_research_lineage.{svg,pdf,png}
    - fig02_per_task_outcome_matrix_256x11.{svg,pdf,png}
    - fig03_difficulty_and_slice_comparison.{svg,pdf,png}
    - fig04_task_flip_and_4x4_transitions.{svg,pdf,png}
    - fig05_terminal_composition_and_pendulum.{svg,pdf,png}
    - fig06_training_data_priors_and_dose_response.{svg,pdf,png}
  experiments/phase2/stage_a_retrospective/figures/chart_source_data/
    - row_index_map_fig02.csv
    - chart_source_summary.json
"""
from __future__ import annotations

import csv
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
from matplotlib.gridspec import GridSpec
import numpy as np

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
RETRO_DIR = REPO_ROOT / "experiments/phase2/stage_a_retrospective"
CAP_DIR = RETRO_DIR / "capability_analysis"
PROF_DIR = RETRO_DIR / "data_profile"
FIG_DIR = RETRO_DIR / "figures"
SRC_DIR = FIG_DIR / "chart_source_data"

# Typography & clean publication styling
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

# Cohesive colorblind-safe palette
COL_SUCC = "#2A9D8F"      # Success (Teal Green)
COL_TGTF = "#E9A825"      # Target-item purchase failure (Amber)
COL_WRGB = "#D64550"      # Wrong-item purchase failure (Coral Red)
COL_NONB = "#4A3B6B"      # Non-buy termination (Deep Slate Purple)
COL_MISS = "#E2E8F0"      # Not evaluated (Light Gray)

MODEL_COLORS = {
    "e0_s1": "#64748B",
    "e1_s1": "#1D4ED8",
    "a4a_s1": "#0D9488",
    "m1_31_s1": "#F59E0B",
    "m2_30_s1": "#EC4899",
    "m1_final_s1": "#DC2626",
    "m2_final_s1": "#7C3AED",
}

MODEL_SHORT = {
    "e0_s1": "E0 Base",
    "e1_s1": "E1 SFT",
    "a4a_s1": "E1-A4a",
    "m1_31_s1": "M1-31",
    "m2_30_s1": "M2-30",
    "m1_final_s1": "M1-Final",
    "m2_final_s1": "M2-Final*",
    "e1_s2": "E1 (S2)",
    "a4a_s2": "A4a (S2)",
    "m1_final_s2": "M1-F (S2)",
    "m2_final_s2": "M2-F* (S2)",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "svg", "pdf"):
        kwargs = {"dpi": 300} if ext == "png" else {}
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#0F172A", body_color="#334155", fs_t=8.5, fs_b=7.2):
    box = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=1.3
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=fs_t, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h - 0.052, body, ha="center", va="top", fontsize=fs_b, color=body_color, linespacing=1.32)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.3, rad=0.0):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color=color, lw=lw, connectionstyle=f"arc3,rad={rad}")
    )


# ------------------------------------------------------------------
# FIGURE 1: Research Lineage Diagram (Problems -> Data -> SFT -> Capability)
# ------------------------------------------------------------------
def make_fig01() -> None:
    fig, ax = plt.subplots(figsize=(15.5, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.975, "Phase I → Phase II Stage A 研究脉络全景：历史问题、数据构型、受控 SFT 与能力演化",
            ha="center", va="top", fontsize=14, fontweight="bold", color="#0F172A")
    ax.text(0.5, 0.942, "区分实证机制（黑实线）与未预期的离线 SFT 副作用回流（红虚线）；Dev-SP-256 v1.1 与 Phase I TEST-1343 严格分口径",
            ha="center", va="top", fontsize=9.2, color="#475569")

    # Column headers
    col_headers = [
        (0.015, 0.22, "① 历史能力问题诊断\n(Phase I + V2.2 Dev-256)", "#E2E8F0", "#475569"),
        (0.260, 0.23, "② 针对性数据构型与母库\n(A1 → A2 → A3.0 → A3.1 → A3.2)", "#DBEAFE", "#1D4ED8"),
        (0.515, 0.22, "③ 受控 SFT-V2 实验\n(A4a → A4b → A4c 剂量谱)", "#FEF3C7", "#B45309"),
        (0.760, 0.225, "④ 实测学生行为与能力变化\n(Dev-SP-256 v1.1, 2,816 轨)", "#DCFCE7", "#15803D"),
    ]
    for cx, cw, label, fc, ec in col_headers:
        hdr = mpatches.FancyBboxPatch((cx, 0.855), cw, 0.062, boxstyle="round,pad=0.006,rounding_size=0.01", facecolor=fc, edgecolor=ec, lw=1.2)
        ax.add_patch(hdr)
        ax.text(cx + cw / 2, 0.886, label, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")

    # Col 1 boxes
    draw_box(ax, 0.015, 0.655, 0.22, 0.175,
             "Phase I: TEST-1343 (V1)",
             "• Frozen 2,659 轨: 70.8% 为 4 步直达\n• 多规格欠采样 (19.0% vs TEST 25.2%)\n• E0 10.3% → E1 27.1% (协议大幅改善)\n• E1 遗留: 单点买错 18.0% / 漏规格 6.6%\n• 价格跳变弃购 / 仅 2.6% 多品对比",
             "#F8FAFC", "#64748B")
    draw_box(ax, 0.015, 0.440, 0.22, 0.190,
             "Harness V2.2 + Dev-256 基线",
             "• V2.2 (M1–M4) 压低无效终止至 0.39%\n• E0 51.6% vs E1 60.5% (+8.98pp, p=0.014)\n• 非对称病理:\n  - E0: 子页死循环 (29 例) / 弃目标 (17)\n  - E1: 冲动买错 66/256 (25.8%)\n    83.3% 首屏可见, 48.5% 跳过 Rank 1",
             "#F8FAFC", "#475569")
    draw_box(ax, 0.015, 0.215, 0.22, 0.195,
             "Stage A1 深度机理与供给",
             "• E1 120 轨训练池探针: 多品恢复 0/11\n• 历史 Tier 1 (2,613) 70.6% 仍为 4 步直达\n• Turn-Mask 机制: TRL 全局 Token 均值\n  → 单步 α 易被长轨迹稀释 (名义 7.7%)\n• 确定外部订阅 Agent (δ主力+α补充)",
             "#F8FAFC", "#475569")
    draw_box(ax, 0.015, 0.045, 0.22, 0.145,
             "工程与语义红线 (A2–A3.0)",
             "• CLI v2 全文件 SHA-256 观测 (0 截断)\n• 因果可见性三视图 + 零越界审计\n• 11 条语义准则 + 5 级盲审 Turn-Mask\n• 严守五层治理隔离 (0 接触 TEST/Holdout)",
             "#F1F5F9", "#94A3B8")

    # Col 2 boxes
    draw_box(ax, 0.260, 0.640, 0.23, 0.190,
             "Stage A3.1 → View3-A4a-rev1",
             "• N=119 独立题 / 484 监督轮 / 43,221 tok\n• 49 新 Teacher (31δ 含 8γ + 18α)\n  + 70 历史 Tier-1 盲审锚定 (50.2% tok)\n• A4a 修订: 掩码 60 冗余轮\n  δ 子页占比 32.7% → 10.6%\n• 短板: B 仅 10 题, A 仅 13 题",
             "#EFF6FF", "#2563EB")
    draw_box(ax, 0.260, 0.390, 0.23, 0.220,
             "Stage A3.2 → View-A4b-Primary-rev1",
             "• 新增 450 题 E1 探针 + 109 合格 Teacher\n  + 20 稀缺历史 (15 多品 + 5 非首位)\n• N=248 题 / 989 监督轮 / 98,022 tok\n• B 扩至 58 题 (B1-δ/B2-δ/B-Exit-α)\n  A=44, G=24, C=32, 历史=90 (31.5% tok)\n• 细节: 错品退回列表 6→50 轮 (8.3×)\n  列表重选 14→83 轮 (5.9×)",
             "#EFF6FF", "#1D4ED8")
    draw_box(ax, 0.260, 0.120, 0.23, 0.240,
             "隐性数据结构偏移 (本轮新核查)",
             "• 产品页非规格决策 Buy:Exit 比坍缩:\n  Phase I 32.4:1 → View3 8.7:1 → View-A4b 2.6:1\n• 无监督 buy now 样本占比:\n  Phase I 0% → View3 19.3% → View-A4b 25.8%\n• Turn-0 首搜盲区: 100% Teacher 掩码 Turn 0\n  → 100% 首搜监督来自历史锚定\n  (其中 54.4%–61.4% 含价格噪声!)\n• View3 子页占比仍达 15.1% (2.1× Phase I)",
             "#FFF1F2", "#E11D48")

    # Col 3 boxes
    draw_box(ax, 0.515, 0.650, 0.22, 0.180,
             "Stage A4a: E1-A4a (低剂量)",
             "• 起点: 冻结 E1 (adapter_continue)\n• 数据: View3-A4a-rev1 (119 题)\n• 30 steps (2 Ep), lr=1e-5 线衰至 0\n• $||\\Delta W||_2$ = 0.350 (轻度增量)\n• 注: 含历史 TRL 异步 offload 缺陷\n  (cos=0.392, 步数少未翻车)",
             "#FFFBEB", "#D97706")
    draw_box(ax, 0.515, 0.380, 0.22, 0.240,
             "Stage A4b: M1 vs M2 (高剂量无损)",
             "• 捕获并根治 INC-A4b-001 (save_on_cpu)\n• 均从冻结 E1 出发, 精确对齐 93 steps\n  lr=2e-5 (5步 warmup), ∑lr=0.00093\n• M1: View-248, 3.0 Ep, $||\\Delta W||_2$=1.278\n• M2: View-119, 6.2 Ep, $||\\Delta W||_2$=1.296\n  (M2 重复学习每条样本 6.2 次!)\n• 267 题 NLL 全面大幅下降 (Heldout -0.195)",
             "#FFFBEB", "#B45309")
    draw_box(ax, 0.515, 0.120, 0.22, 0.230,
             "Stage A4c: M1-31 & M2-30 (剂量校准)",
             "• 零重训拉取无损中间权重 (S1 512 轨)\n• M1-31: 31/93 步 (1.0 Ep), $||\\Delta W||_2$=0.785\n• M2-30: 30/93 步 (2.0 Ep), $||\\Delta W||_2$=0.765\n• 关键发现: 因高 LR 中途截断\n  (lr_end≈1.44e-5), 已吸收 51–52% ∑lr\n  → 仍属中高剂量 (2.2× A4a 位移)",
             "#FEF9C3", "#A16207")

    # Col 4 boxes
    draw_box(ax, 0.760, 0.640, 0.225, 0.190,
             "明确改善的能力",
             "• 多规格 C 类 (A4a): 41.9%→55.7%\n  (+13.71pp, CI [+5.65,+22.58] 显著)\n• 错品识别与退出: 46.7%→70.4%\n  明确语义错配退出 50.3%→79.4% (M1)\n• 最终错品购买率腰斩: 24.4%→12.3%\n• A 类列表首点选错率降: 25.0%→20.2%\n• E1 双败难题双胜突破: 3 → 11 题 (M1)",
             "#F0FDF4", "#16A34A")
    draw_box(ax, 0.760, 0.355, 0.225, 0.255,
             "明确退化与结构性反噬",
             "• 非购买终止暴涨 4×: 6.1%→21.1/22.7%\n• 4×4 逐题流向揭秘 (双通道抵消):\n  E1→M1-F(S1): 错买→胜 26, 错买→未买 21,\n  但 E1 已胜题→未买反噬高达 23 题!\n• single_opt 显著下跌: M1 -5.9pp / M2 -7.0pp\n• 重复子页点击暴涨 6–9× (22→157/115)\n• 正确品误弃翻倍 (4.8%→9.4/10.2%)\n• 首搜价格噪声升: 27.2%→41.4/41.6%",
             "#FEF2F2", "#DC2626")
    draw_box(ax, 0.760, 0.080, 0.225, 0.245,
             "总体 R_succ 与核心结论",
             "• Dev-256 双种子均值 (2,048 轨):\n  E1 60.94% | A4a 62.50% (+1.56pp)\n  M1 58.01% | M2 58.40% (M1 vs A4a 显著跌)\n• S1 7 模型并集可达 226/256 (88.3%)\n  → 8B 潜能已具备, 瓶颈是策略校准\n• 离线纠偏 SFT 无“未买终止 r=0”负反馈\n  → 剂量↑ 同步推高拒错与拒买停滞\n• 推荐: 收束纯离线纠偏, 转向 On-Policy RL",
             "#F8FAFC", "#0F172A")

    # Arrows
    draw_arrow(ax, 0.235, 0.74, 0.260, 0.74, "#475569")
    draw_arrow(ax, 0.235, 0.53, 0.260, 0.53, "#475569")
    draw_arrow(ax, 0.235, 0.31, 0.260, 0.48, "#475569")
    draw_arrow(ax, 0.490, 0.735, 0.515, 0.735, "#2563EB")
    draw_arrow(ax, 0.490, 0.500, 0.515, 0.500, "#1D4ED8")
    draw_arrow(ax, 0.490, 0.690, 0.515, 0.540, "#64748B", rad=-0.08)
    draw_arrow(ax, 0.625, 0.380, 0.625, 0.350, "#B45309")
    draw_arrow(ax, 0.735, 0.740, 0.760, 0.740, "#16A34A")
    draw_arrow(ax, 0.735, 0.500, 0.760, 0.500, "#DC2626")
    draw_arrow(ax, 0.735, 0.235, 0.760, 0.235, "#475569")

    # Dashed causal feedback arrow routed cleanly along the gap between A4b and A4c
    ax.annotate(
        "", xy=(0.760, 0.375), xytext=(0.490, 0.352),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color="#E11D48", lw=1.4, ls="--", connectionstyle="arc3,rad=-0.04")
    )
    ax.text(0.54, 0.042, "红虚线：离线数据先验偏移（Buy:Exit 坍缩、25.8% 无买样本、Turn-0 历史价噪）经高剂量无在线惩罚放大为停滞反噬",
            ha="center", va="center", fontsize=8.0, color="#BE123C", style="italic")

    save_fig(fig, "fig01_stage_a_research_lineage")


# ------------------------------------------------------------------
# FIGURE 2: Per-Task Outcome Heatmap Matrix (256 Tasks x 11 Runs)
# ------------------------------------------------------------------
def make_fig02(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Sort order: E0/E1 S1 4-way difficulty blocks, then pass count desc, then multi_opt desc, then manifest_index
    block_order = {"both_pass": 0, "e1_only_pass": 1, "e0_only_pass": 2, "both_fail": 3}
    block_labels = {
        "both_pass": "E0 & E1 均胜\n(n=103)",
        "e1_only_pass": "仅 E1 胜\n(n=52)",
        "e0_only_pass": "仅 E0 胜\n(n=29)",
        "both_fail": "E0 & E1 均败\n(n=72)",
    }
    sorted_tasks = sorted(
        tasks,
        key=lambda t: (
            block_order[t["diff_proxy_e0_e1_s1"]],
            -t["s1_7models_pass_count"],
            -int(t["is_multi_opt"]),
            t["manifest_index"],
        ),
    )

    col_keys = [
        "e0_s1", "e1_s1", "a4a_s1", "m1_31_s1", "m2_30_s1", "m1_final_s1", "m2_final_s1",
        None,  # spacer column
        "e1_s2", "a4a_s2", "m1_final_s2", "m2_final_s2",
    ]
    code_map = {
        "success": 0,
        "target_item_purchase_failure": 1,
        "wrong_item_purchase_failure": 2,
        "non_buy_termination": 3,
    }

    mat = np.full((256, len(col_keys)), 4, dtype=int)
    struct_strip = np.zeros((256, 2), dtype=int)  # col0: multi_opt, col1: opt_exceeds_budget
    row_index_map = []

    for r_idx, t in enumerate(sorted_tasks):
        struct_strip[r_idx, 0] = 1 if t["is_multi_opt"] else 0
        struct_strip[r_idx, 1] = 1 if t["opt_exceeds_budget"] else 0
        row_index_map.append({
            "matrix_row_1based": r_idx + 1,
            "difficulty_block": t["diff_proxy_e0_e1_s1"],
            "manifest_index": t["manifest_index"],
            "dev_seq": t["dev_seq"],
            "task_id": t["task_id"],
            "domain_zh": t["domain_zh"],
            "is_multi_opt": int(t["is_multi_opt"]),
            "has_single_val_group": int(t["has_single_val_group"]),
            "opt_exceeds_budget": int(t["opt_exceeds_budget"]),
            "s1_7models_pass_count": t["s1_7models_pass_count"],
            "m2_s1_backend": t["models"]["m2_final_s1"]["backend"],
        })
        for c_idx, ck in enumerate(col_keys):
            if ck is None:
                mat[r_idx, c_idx] = 4
            else:
                mat[r_idx, c_idx] = code_map[t["models"][ck]["terminal_4class"]]

    # Save row index lookup CSV
    with (SRC_DIR / "row_index_map_fig02.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row_index_map[0].keys()))
        w.writeheader()
        w.writerows(row_index_map)

    fig = plt.figure(figsize=(14.4, 11.6))
    gs = GridSpec(1, 3, width_ratios=[0.75, 11.2, 2.3], wspace=0.14)

    # Left strip: structural attributes (multi_opt, opt_exceeds_budget)
    ax_left = fig.add_subplot(gs[0, 0])
    cmap_struct = ListedColormap(["#F1F5F9", "#334155"])
    ax_left.imshow(struct_strip, aspect="auto", cmap=cmap_struct, interpolation="nearest", vmin=0, vmax=1)
    ax_left.set_xticks([0, 1])
    ax_left.set_xticklabels(["多规格", "超预算"], fontsize=7.5, rotation=45, ha="right")
    ax_left.set_yticks([])
    ax_left.set_title("任务属性", fontsize=8.5, fontweight="bold", pad=8)

    # Main 256 x 12 matrix
    ax = fig.add_subplot(gs[0, 1])
    cmap_main = ListedColormap([COL_SUCC, COL_TGTF, COL_WRGB, COL_NONB, "#FFFFFF"])
    ax.imshow(mat, aspect="auto", cmap=cmap_main, interpolation="nearest", vmin=0, vmax=4)

    # Compute block boundaries
    counts = [103, 52, 29, 72]
    b_names = ["both_pass", "e1_only_pass", "e0_only_pass", "both_fail"]
    cum = 0
    for cnt, bn in zip(counts, b_names):
        mid = cum + cnt / 2.0
        if cum > 0:
            ax.axhline(cum - 0.5, color="#0F172A", lw=1.6)
            ax_left.axhline(cum - 0.5, color="#0F172A", lw=1.6)
        ax_left.text(-0.65, mid, block_labels[bn], ha="right", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")
        cum += cnt

    # Mark FP8 cells in M2-Final S1 (manifest_index >= 202) with tiny white dot
    for r_idx, t in enumerate(sorted_tasks):
        if t["manifest_index"] >= 202:
            ax.plot(6, r_idx, marker=".", markersize=1.4, color="white", alpha=0.85)

    # Column labels & Schedule headers (clean 2-line horizontal labels with zero overlap)
    two_line_labels = {
        "e0_s1": "E0\nBase",
        "e1_s1": "E1\nSFT",
        "a4a_s1": "E1\nA4a",
        "m1_31_s1": "M1\n31",
        "m2_30_s1": "M2\n30",
        "m1_final_s1": "M1\nFinal",
        "m2_final_s1": "M2\nFinal*",
        "e1_s2": "E1\n(S2)",
        "a4a_s2": "A4a\n(S2)",
        "m1_final_s2": "M1-F\n(S2)",
        "m2_final_s2": "M2-F*\n(S2)",
    }
    x_pos = [i for i, k in enumerate(col_keys) if k is not None]
    x_lbl = [two_line_labels[k] for k in col_keys if k is not None]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_lbl, fontsize=8.3, fontweight="bold", ha="center")
    ax.tick_params(axis="x", length=0, pad=5)
    ax.set_yticks([0, 50, 102, 154, 183, 255])
    ax.set_yticklabels(["#1", "#51", "#103", "#155", "#184", "#256"], fontsize=7.6)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", pad=2)

    # Schedule group brackets above
    ax.text(3.0, -7.5, "Schedule 1 (base_seed=1, 全 7 模型同题同种, n=256)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1E3A8A")
    ax.text(9.5, -7.5, "Schedule 2 (seed=1001, 4 模型)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#7C2D12")
    ax.plot([-0.4, 6.4], [-3.2, -3.2], color="#1E3A8A", lw=1.5, clip_on=False)
    ax.plot([7.6, 11.4], [-3.2, -3.2], color="#7C2D12", lw=1.5, clip_on=False)

    # Column R_succ% and NonBuy% footer cleanly below the 2-line xticklabels
    for c_idx, ck in enumerate(col_keys):
        if ck is None:
            continue
        succ_pct = 100.0 * sum(t["models"][ck]["r_succ"] for t in sorted_tasks) / 256.0
        nb_pct = 100.0 * sum(1 for t in sorted_tasks if t["models"][ck]["terminal_4class"] == "non_buy_termination") / 256.0
        ax.text(c_idx, 274, f"{succ_pct:.1f}%", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#0F172A")
        ax.text(c_idx, 281, f"{nb_pct:.0f}%", ha="center", va="top", fontsize=7.2, color=COL_NONB, fontweight="bold")

    ax.text(-0.62, 274, "R_succ:", ha="right", va="top", fontsize=7.6, fontweight="bold")
    ax.text(-0.62, 281, "NonBuy:", ha="right", va="top", fontsize=7.2, color=COL_NONB, fontweight="bold")

    # Right summary bar: how many of the 7 S1 models solved each task
    ax_r = fig.add_subplot(gs[0, 2])
    pass_counts = np.array([t["s1_7models_pass_count"] for t in sorted_tasks])
    y_arr = np.arange(256)
    colors_bar = [COL_SUCC if c == 7 else ("#94A3B8" if c > 0 else COL_WRGB) for c in pass_counts]
    ax_r.barh(y_arr, pass_counts, height=1.0, color=colors_bar, edgecolor="none")
    ax_r.set_ylim(255.5, -0.5)
    ax_r.set_xlim(0, 7.5)
    ax_r.set_xticks([0, 3, 7])
    ax_r.set_xticklabels(["0", "3", "7/7"], fontsize=7.5)
    ax_r.set_yticks([])
    ax_r.set_title("S1 通过数\n(共 7 模型)", fontsize=8.3, fontweight="bold", pad=8)
    cum = 0
    for cnt in counts[:-1]:
        cum += cnt
        ax_r.axhline(cum - 0.5, color="#0F172A", lw=1.6)

    # Annotate key aggregate callouts in right panel
    ax_r.text(7.3, 18, "全7模型稳胜\n56 题 (21.9%)", ha="right", va="center", fontsize=7.2, color="#0F766E", fontweight="bold", bbox=dict(fc="white", ec="#99F6E4", alpha=0.9, pad=2))
    ax_r.text(7.3, 241, "全7模型均败\n30 题 (11.7%)", ha="right", va="center", fontsize=7.2, color="#B91C1C", fontweight="bold", bbox=dict(fc="white", ec="#FECACA", alpha=0.9, pad=2))

    # Legend
    handles = [
        mpatches.Patch(color=COL_SUCC, label="成功 (R_succ=1)"),
        mpatches.Patch(color=COL_TGTF, label="目标商品购买失败 (规格/价格未满)"),
        mpatches.Patch(color=COL_WRGB, label="错品购买失败 (买非目标)"),
        mpatches.Patch(color=COL_NONB, label="未购买终止 (max_steps / loop / ctx / inv)"),
        mpatches.Patch(color="#334155", label="左侧属性条深色 = 多规格 / 规格超预算"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.3, bbox_to_anchor=(0.52, -0.055))

    fig.suptitle(
        "Dev-SP-256 v1.1 逐题模型能力演进热力矩阵（256 题 × 11 正式评测运行，总计 2,816 轨）",
        fontsize=13.5, fontweight="bold", y=0.985, color="#0F172A"
    )
    fig.text(
        0.52, 0.955,
        "按基线难度代理（E0/E1 S1 四象限，非绝对内在难度）与 7 模型通过数排序；*M2-Final S1 后 54 题（白点标示）及 S2 全部采用 Colab L4 FP8 8-bit；E0/M1-31/M2-30 未跑 S2 故不列入 S2 区。行号索引见 row_index_map_fig02.csv",
        ha="center", va="top", fontsize=7.9, color="#475569"
    )

    save_fig(fig, "fig02_per_task_outcome_matrix_256x11")
    return row_index_map


# ------------------------------------------------------------------
# FIGURE 3: Difficulty & Task-Type Slice Multi-Model Comparison
# ------------------------------------------------------------------
def make_fig03(slices_data: dict[str, Any], links: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = GridSpec(2, 2, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.22)

    s1_models = ["e0_s1", "e1_s1", "a4a_s1", "m1_31_s1", "m2_30_s1", "m1_final_s1", "m2_final_s1"]

    # Panel A: E1 2-Seed Baseline Difficulty Proxy (R_succ %)
    ax1 = fig.add_subplot(gs[0, 0])
    mig = links["complementarity_and_stubborn_core"]["e1_2seed_migration"]
    b_order = ["e1_both_seeds_pass", "e1_one_seed_pass", "e1_both_seeds_fail"]
    b_labels = [
        f"E1 双种子均胜\n(n={mig['e1_both_seeds_pass']['n']})",
        f"E1 单种子胜\n(n={mig['e1_one_seed_pass']['n']})",
        f"E1 双种子均败\n(n={mig['e1_both_seeds_fail']['n']})",
    ]
    x = np.arange(len(b_order))
    w = 0.115
    for i, mk in enumerate(s1_models):
        vals = [mig[b]["s1_r_succ_pct"][mk] for b in b_order]
        ax1.bar(x + (i - 3) * w, vals, width=w, color=MODEL_COLORS[mk], label=MODEL_SHORT[mk], edgecolor="white", lw=0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(b_labels, fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Schedule 1 R_succ (%)", fontsize=9)
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", ls="--", alpha=0.6)
    ax1.set_title("A. 按 E1 双种子基线代理分层 — 成功率 (R_succ %)\n（注意：按 E1 表现分组存在均值回归，须结合 B 图 NonBuy 解读）", fontsize=9.3, fontweight="bold")

    # Panel B: E1 2-Seed Baseline Difficulty Proxy (Non-Buy Termination %)
    ax2 = fig.add_subplot(gs[0, 1])
    for i, mk in enumerate(s1_models):
        vals = [mig[b]["s1_non_buy_pct"][mk] for b in b_order]
        ax2.bar(x + (i - 3) * w, vals, width=w, color=MODEL_COLORS[mk], label=MODEL_SHORT[mk], edgecolor="white", lw=0.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(b_labels, fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Schedule 1 未购买终止率 NonBuy (%)", fontsize=9)
    ax2.set_ylim(0, 40)
    ax2.grid(axis="y", ls="--", alpha=0.6)
    ax2.set_title("B. 同基线分层 — 未购买终止率 (NonBuy %)\n（E1 稳胜题上 NonBuy 从 A4a 0.8% 暴涨至 M1 14.2% / M2 18.3%）", fontsize=9.3, fontweight="bold")

    # Panel C: Structural & Catalog Task Slices (S1 R_succ %)
    ax3 = fig.add_subplot(gs[1, :])
    struct_items = [
        ("spec_complexity", "single_opt", "单规格\n(n=194)"),
        ("spec_complexity", "multi_opt", "多规格\n(n=62)"),
        ("single_val_group", "has_single_val_group", "含单值组\n(n=64)"),
        ("budget_jump", "opt_exceeds_budget", "规格超预算\n(n=79)"),
        ("budget_jump_p1", "opt_exceeds_p1", "跳价 P1口径\n(n=68)"),
        ("persona_implicit", "has_implicit_persona_opt", "画像隐式规格\n(n=84)"),
        ("bm25_difficulty", "rank_1", "BM25 Rank 1\n(n=172)"),
        ("bm25_difficulty", "rank_2_to_5", "BM25 Rank 2-5\n(n=50)"),
        ("bm25_difficulty", "rank_6_to_20", "BM25 Rank 6-20\n(n=21)"),
        ("bm25_difficulty", "not_in_top20", "BM25 >20\n(n=13)"),
    ]
    x3 = np.arange(len(struct_items))
    w3 = 0.115
    for i, mk in enumerate(s1_models):
        vals = [slices_data[g]["slices"][sv]["models"][mk]["r_succ_pct"] for g, sv, _ in struct_items]
        bars = ax3.bar(x3 + (i - 3) * w3, vals, width=w3, color=MODEL_COLORS[mk], edgecolor="white", lw=0.4)
        if mk in ("e1_s1", "a4a_s1", "m1_final_s1"):
            y_bump = 1.8 if mk == "a4a_s1" else 0.7
            for b_obj, v in zip(bars, vals):
                if v >= 5:
                    ax3.text(b_obj.get_x() + b_obj.get_width() / 2, v + y_bump, f"{v:.0f}", ha="center", va="bottom", fontsize=6.1, color=MODEL_COLORS[mk], fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, _, lbl in struct_items], fontsize=8.4, fontweight="bold")
    ax3.set_ylabel("Schedule 1 R_succ (%)", fontsize=9)
    ax3.set_ylim(0, 82)
    ax3.grid(axis="y", ls="--", alpha=0.6)
    ax3.set_title("C. 固定任务结构与检索难度切片下的 7 模型成功率对比（Schedule 1，所有分母严格固定且标注 n）", fontsize=9.8, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5, bbox_to_anchor=(0.5, 0.962))
    fig.suptitle("不同基线难度代理与任务结构切片下的多模型能力迁移（Dev-SP-256 v1.1）", fontsize=13.5, fontweight="bold", y=0.995)

    save_fig(fig, "fig03_difficulty_and_slice_comparison")


# ------------------------------------------------------------------
# FIGURE 4: Exact 4x4 Outcome Transition Matrices (Two-Lane Cross-Flow)
# ------------------------------------------------------------------
def make_fig04(trans: dict[str, Any]) -> None:
    pairs = [
        ("e0_s1__to__e1_s1__S1_256", "E0 Base → E1 SFT (S1)\nΔ = +8.98 pp (p=0.014)"),
        ("e1_s1__to__a4a_s1__S1_256", "E1 → E1-A4a (S1, 低剂量)\nΔ = +0.39 pp (p=1.00)"),
        ("e1_s1__to__m1_31_s1__S1_256", "E1 → M1-31 (S1, 1 Ep)\nΔ = -3.12 pp (p=0.41)"),
        ("e1_s1__to__m1_final_s1__S1_256", "E1 → M1-Final (S1, 3 Ep)\nΔ = 0.00 pp (p=1.00)"),
        ("e1_s1__to__m2_final_s1__S1_256", "E1 → M2-Final* (S1, 6.2 Ep)\nΔ = -3.91 pp (p=0.30)"),
        ("e1_s2__to__m1_final_s2__S2_256", "E1 → M1-Final (S2 验证)\nΔ = -5.86 pp (p=0.12)"),
    ]
    short_cls = ["成功", "错品买", "目标败", "未买"]
    cls_keys = ["success", "wrong_item_purchase_failure", "target_item_purchase_failure", "non_buy_termination"]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.2))
    plt.subplots_adjust(hspace=0.42, wspace=0.28)

    for ax, (pkey, title) in zip(axes.flat, pairs):
        m4 = trans[pkey]["matrix_4x4"]
        arr = np.array([[m4[r][c] for c in cls_keys] for r in cls_keys], dtype=float)
        # Normalize row-wise for color intensity, print raw integer count + row%
        row_sums = arr.sum(axis=1, keepdims=True)
        norm = np.divide(arr, np.maximum(row_sums, 1.0))

        im = ax.imshow(norm, cmap="YlGnBu", vmin=0, vmax=0.85, aspect="equal")
        for i in range(4):
            for j in range(4):
                cnt = int(arr[i, j])
                rp = 100.0 * norm[i, j] if row_sums[i, 0] > 0 else 0.0
                txt_col = "white" if norm[i, j] > 0.48 else "#0F172A"
                weight = "bold" if (i == 0 and j == 3) or (i == 1 and j in (0, 3)) else "normal"
                ax.text(j, i, f"{cnt}\n({rp:.0f}%)", ha="center", va="center", fontsize=8.3, color=txt_col, fontweight=weight)

        # Highlight key cross-flow cells (Success->NonBuy in red border, WrongBuy->Success in green border, WrongBuy->NonBuy in purple border)
        for (ri, ci, ec) in [(0, 3, "#DC2626"), (1, 0, "#16A34A"), (1, 3, "#7C3AED")]:
            rect = mpatches.Rectangle((ci - 0.48, ri - 0.48), 0.96, 0.96, fill=False, edgecolor=ec, lw=2.0)
            ax.add_patch(rect)

        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(short_cls, fontsize=8.5, fontweight="bold")
        ax.set_yticklabels([f"{s}\n(n={int(row_sums[i,0])})" for i, s in enumerate(short_cls)], fontsize=8.2, fontweight="bold")
        ax.set_xlabel("目标模型终局", fontsize=8.3)
        ax.set_ylabel("基线模型终局", fontsize=8.3)
        ax.set_title(title, fontsize=9.3, fontweight="bold", pad=8)

    # Legend for highlighted cells
    h_leg = [
        mpatches.Patch(fill=False, edgecolor="#16A34A", lw=2.0, label="绿框：错品买 → 成功（真实纠错挽回）"),
        mpatches.Patch(fill=False, edgecolor="#7C3AED", lw=2.0, label="紫框：错品买 → 未购买（拒买但未闭环）"),
        mpatches.Patch(fill=False, edgecolor="#DC2626", lw=2.0, label="红框：原已成功 → 未购买（高剂量反噬）"),
    ]
    fig.legend(handles=h_leg, loc="lower center", ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.8, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("逐题 4×4 终局状态翻转矩阵：揭穿“单通道 1:1 置换”表象，证实双通道正负抵消机制（n=256）", fontsize=13.2, fontweight="bold", y=0.985)
    fig.text(0.5, 0.948, "例如 E1→M1-Final (S1) 表面上错品买 -38、未买 +38，实为 26 道错买题真实救回成功 + 21 道错买题转未买，同时 23 道 E1 已胜题反噬落入未买！", ha="center", va="top", fontsize=8.6, color="#475569")

    save_fig(fig, "fig04_task_flip_and_4x4_transitions")


# ------------------------------------------------------------------
# FIGURE 5: Terminal Composition & Exploration-Closure Pendulum
# ------------------------------------------------------------------
def make_fig05(cap_mat: dict[str, Any], p1_summary: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(15.2, 6.8))
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.26)

    s1_models = ["e0_s1", "e1_s1", "a4a_s1", "m1_31_s1", "m2_30_s1", "m1_final_s1", "m2_final_s1"]
    doses = {"e0_s1": "Base", "e1_s1": "$||\\Delta W||_2$=0", "a4a_s1": "0.35", "m1_31_s1": "0.78", "m2_30_s1": "0.76", "m1_final_s1": "1.28", "m2_final_s1": "1.30"}

    # Panel A: 100% Stacked Terminal Outcome Composition (7 Models S1)
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(s1_models))
    succ = np.array([cap_mat["dev256_all_11_runs"][k]["terminal_4class_pct"]["success"] for k in s1_models])
    tgtf = np.array([cap_mat["dev256_all_11_runs"][k]["terminal_4class_pct"]["target_item_purchase_failure"] for k in s1_models])
    wrgb = np.array([cap_mat["dev256_all_11_runs"][k]["terminal_4class_pct"]["wrong_item_purchase_failure"] for k in s1_models])
    nonb = np.array([cap_mat["dev256_all_11_runs"][k]["terminal_4class_pct"]["non_buy_termination"] for k in s1_models])

    bw = 0.62
    ax1.bar(x, succ, width=bw, color=COL_SUCC, label="成功 (R_succ=1)")
    ax1.bar(x, tgtf, width=bw, bottom=succ, color=COL_TGTF, label="目标品购买失败 (规格/价格)")
    ax1.bar(x, wrgb, width=bw, bottom=succ + tgtf, color=COL_WRGB, label="错品购买失败")
    ax1.bar(x, nonb, width=bw, bottom=succ + tgtf + wrgb, color=COL_NONB, label="未购买终止")

    for i in range(len(s1_models)):
        ax1.text(i, succ[i] / 2, f"{succ[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
        ax1.text(i, succ[i] + tgtf[i] / 2, f"{tgtf[i]:.1f}", ha="center", va="center", color="#0F172A", fontsize=7.0, fontweight="bold")
        ax1.text(i, succ[i] + tgtf[i] + wrgb[i] / 2, f"{wrgb[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
        if nonb[i] >= 5.5:
            ax1.text(i, succ[i] + tgtf[i] + wrgb[i] + nonb[i] / 2, f"{nonb[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
        else:
            ax1.text(i, 101.5, f"NB {nonb[i]:.1f}%", ha="center", va="bottom", color=COL_NONB, fontsize=7.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{MODEL_SHORT[k]}\n({doses[k]})" for k in s1_models], fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("占全部 256 题比例 (%)", fontsize=9)
    ax1.set_ylim(0, 110)
    ax1.set_title("A. 七模型四类互斥终局构成（Schedule 1, n=256）\n（错品买 + 未买在 E1→M1-F 间高度守恒于 30.5%–35.9%）", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True, facecolor="white", bbox_to_anchor=(0.5, 1.0))

    # Panel B: Exploration-Closure Pendulum (WrongBuy % vs NonBuy %)
    ax2 = fig.add_subplot(gs[0, 1])
    # Iso-sum diagonals (WrongBuy + NonBuy = 30%, 35%, 40%)
    xg = np.linspace(8, 29, 100)
    for c_sum, ls in [(30, ":"), (32, "--"), (36, ":"), (40, ":")]:
        ax2.plot(xg, c_sum - xg, color="#CBD5E1", ls=ls, lw=1.0, zorder=1)
        ax2.text(28.3, c_sum - 28.3 + 0.35, f"WB+NB={c_sum}%", fontsize=7.0, color="#94A3B8", ha="right")

    # Plot trajectory arrows: E0 -> E1 -> A4a -> M1-31 -> M1-Final and E1 -> M2-30 -> M2-Final
    pts = {k: (cap_mat["dev256_all_11_runs"][k]["terminal_4class_pct"]["wrong_item_purchase_failure"],
               cap_mat["dev256_all_11_runs"][k]["terminal_4class_pct"]["non_buy_termination"]) for k in s1_models}

    path_m1 = [("e0_s1", "e1_s1", "#64748B", "-"), ("e1_s1", "a4a_s1", "#0D9488", "-"),
               ("e1_s1", "m1_31_s1", "#D97706", "--"), ("m1_31_s1", "m1_final_s1", "#DC2626", "-"),
               ("e1_s1", "m2_30_s1", "#EC4899", ":"), ("m2_30_s1", "m2_final_s1", "#7C3AED", "-")]
    for a, b, col, ls in path_m1:
        ax2.annotate("", xy=pts[b], xytext=pts[a], arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=col, lw=1.4, ls=ls, shrinkA=8, shrinkB=8))

    offsets = {
        "e0_s1": (0.7, 0.8),
        "e1_s1": (0.6, 0.6),
        "a4a_s1": (-4.0, -1.8),
        "m1_31_s1": (0.8, 0.3),
        "m2_30_s1": (-4.5, 0.6),
        "m1_final_s1": (0.6, 0.9),
        "m2_final_s1": (0.6, 0.9),
    }
    for k in s1_models:
        px, py = pts[k]
        rs = cap_mat["dev256_all_11_runs"][k]["r_succ_pct"]
        ax2.scatter(px, py, s=120, color=MODEL_COLORS[k], edgecolor="white", lw=1.4, zorder=5)
        ox, oy = offsets[k]
        ax2.text(px + ox, py + oy, f"{MODEL_SHORT[k]}\n({rs:.1f}%)", fontsize=8.0, fontweight="bold", color=MODEL_COLORS[k], zorder=6)

    ax2.set_xlim(8.5, 29.5)
    ax2.set_ylim(2.0, 25.5)
    ax2.set_xlabel("错品购买失败率 Wrong-Item Buy (%) ← 越左越少冲动错买", fontsize=8.8)
    ax2.set_ylabel("未购买终止率 Non-Buy Termination (%) ↓ 越低越少停滞循环", fontsize=8.8)
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.set_title("B. “冲动错买 vs. 犹豫停滞”策略摆荡相图（Dev-SP-256 S1）\n（理想方向为左下角；离线纠偏 SFT 沿 WB+NB≈32% 等值线向左上滑移）", fontsize=9.5, fontweight="bold")

    # Green target zone annotation in bottom-left
    ax2.annotate("理想突破方向\n(On-Policy RL 目标)", xy=(10.5, 5.0), xytext=(14.5, 6.8),
                 arrowprops=dict(arrowstyle="-|>", color="#16A34A", lw=2.0),
                 fontsize=8.2, fontweight="bold", color="#15803D", bbox=dict(fc="#F0FDF4", ec="#86EFAC", pad=3))

    fig.suptitle("七模型终局构成与离线 SFT 的“探索—收束”摆荡轨迹（Dev-SP-256 v1.1, n=256）", fontsize=13.2, fontweight="bold", y=1.01)
    save_fig(fig, "fig05_terminal_composition_and_pendulum")


# ------------------------------------------------------------------
# FIGURE 6: Training Data Priors, Three-Ratio Exposure & Dose-Response Links
# ------------------------------------------------------------------
def make_fig06(profiles: dict[str, Any], exposure: dict[str, Any], cap_mat: dict[str, Any], links: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(15.5, 9.6))
    gs = GridSpec(2, 2, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.25)

    # Panel A: Product-Detail Conditional Non-Option Action Prior Shift
    ax1 = fig.add_subplot(gs[0, 0])
    dsets = ["Phase1-Frozen-2659", "Stage-A4a-View3-rev1", "Stage-A4b-Primary-rev1"]
    dlbls = ["Phase I Frozen\n(N=2,659)\nBuy:Exit=32.4:1", "View3-A4a-rev1\n(N=119 · A4a/M2)\nBuy:Exit=8.7:1", "View-A4b-Primary-rev1\n(N=248 · M1)\nBuy:Exit=2.6:1"]
    x = np.arange(3)
    buy_p = np.array([profiles[d]["product_detail_conditional_priors"]["purchase_closure"]["pct_of_non_opt"] for d in dsets])
    ex_p = np.array([profiles[d]["product_detail_conditional_priors"]["exit_all_from_detail"]["pct_of_non_opt"] for d in dsets])
    sub_p = np.array([profiles[d]["product_detail_conditional_priors"]["subpage_inspection_click"]["pct_of_non_opt"] for d in dsets])
    nobuy_rec = np.array([profiles[d]["behavior_chains"]["records_without_sup_buy"]["pct"] for d in dsets])

    ax1.bar(x - 0.16, buy_p, width=0.30, color=COL_SUCC, label="商品页: Buy Now")
    ax1.bar(x - 0.16, ex_p, width=0.30, bottom=buy_p, color=COL_WRGB, label="商品页: 退出 (<prev/back)")
    ax1.bar(x - 0.16, sub_p, width=0.30, bottom=buy_p + ex_p, color=COL_NONB, label="商品页: 子页查验")
    ax1.bar(x + 0.18, nobuy_rec, width=0.26, color="#F59E0B", edgecolor="#B45309", hatch="//", label="整条无 Buy 监督样本占比")

    for i in range(3):
        ax1.text(i - 0.16, buy_p[i] / 2, f"{buy_p[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        if ex_p[i] >= 6:
            ax1.text(i - 0.16, buy_p[i] + ex_p[i] / 2, f"{ex_p[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
        if sub_p[i] >= 6:
            ax1.text(i - 0.16, buy_p[i] + ex_p[i] + sub_p[i] / 2, f"{sub_p[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.4, fontweight="bold")
        ax1.text(i + 0.18, nobuy_rec[i] + 1.5, f"{nobuy_rec[i]:.1f}%", ha="center", va="bottom", color="#B45309", fontsize=8.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(dlbls, fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("占比 (%)", fontsize=9)
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", ls="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white")
    ax1.set_title("A. 训练数据监督先验剧变：商品页非规格决策占比 & 无 Buy 样本占比", fontsize=9.6, fontweight="bold")

    # Panel B: Cumulative Exposure across 5 Stage A Checkpoints
    ax2 = fig.add_subplot(gs[0, 1])
    mod_exp = [m for m in exposure["models"] if m["model_id"] != "E1_Phase1"]
    m_lbls = [f"{m['model_id']}\n({m['epochs']:.1f}Ep/{m['steps']}步)" for m in mod_exp]
    x2 = np.arange(len(mod_exp))
    w2 = 0.20
    exp_exit = [m["action_exposure"]["exit_mismatched_item_to_list"]["cum_turn_exposures"] + m["action_exposure"]["exit_mismatched_item_to_search"]["cum_turn_exposures"] for m in mod_exp]
    exp_sub = [m["action_exposure"]["subpage_inspection_click"]["cum_turn_exposures"] for m in mod_exp]
    exp_pn = [m["price_noise_init_search_cum_exposures"] for m in mod_exp]
    exp_rewr = [m["action_exposure"]["query_rewrite_effective"]["cum_turn_exposures"] for m in mod_exp]

    ax2.bar(x2 - 1.5 * w2, exp_exit, width=w2, color=COL_WRGB, label="错品退出监督累计曝光")
    ax2.bar(x2 - 0.5 * w2, exp_sub, width=w2, color=COL_NONB, label="子页点击监督累计曝光")
    ax2.bar(x2 + 0.5 * w2, exp_pn, width=w2, color="#F59E0B", label="历史带价首搜累计曝光")
    ax2.bar(x2 + 1.5 * w2, exp_rewr, width=w2, color="#0284C7", label="查询改写监督累计曝光")
    for i in range(len(mod_exp)):
        ax2.text(i - 1.5 * w2, exp_exit[i] + 3, f"{exp_exit[i]:.0f}", ha="center", va="bottom", fontsize=6.6, color=COL_WRGB, fontweight="bold")
        ax2.text(i - 0.5 * w2, exp_sub[i] + 3, f"{exp_sub[i]:.0f}", ha="center", va="bottom", fontsize=6.6, color=COL_NONB, fontweight="bold")
        ax2.text(i + 0.5 * w2, exp_pn[i] + 3, f"{exp_pn[i]:.0f}", ha="center", va="bottom", fontsize=6.6, color="#B45309", fontweight="bold")
        ax2.text(i + 1.5 * w2, exp_rewr[i] + 3, f"{exp_rewr[i]:.0f}", ha="center", va="bottom", fontsize=6.6, color="#0369A1", fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_lbls, fontsize=8.2, fontweight="bold")
    ax2.set_ylabel("累计监督曝光次数 (Turns × Epochs)", fontsize=9)
    ax2.set_ylim(0, 270)
    ax2.grid(axis="y", ls="--", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")
    ax2.set_title("B. 累计训练曝光配比：M2 重复 6.2× 放大历史带价首搜 (230) 与子页 (118)", fontsize=9.6, fontweight="bold")

    # Panel C: Dose-Response Curves (‖ΔW‖₂ vs Corrective & Side-Effect Metrics)
    ax3 = fig.add_subplot(gs[1, 0])
    dose_order = [("e1_s1", 0.0, "E1"), ("a4a_s1", 0.350, "A4a"), ("m2_30_s1", 0.765, "M2-30"), ("m1_31_s1", 0.785, "M1-31"), ("m1_final_s1", 1.278, "M1-F"), ("m2_final_s1", 1.296, "M2-F")]
    dx = [d for _, d, _ in dose_order]
    series = [
        ("错品进入退出率 (r=+0.963**)", [cap_mat["dev256_all_11_runs"][k]["item_selection"]["wrong_item_entry_exit_pct"] for k, _, _ in dose_order], "#0D9488", "o-"),
        ("首搜价格噪声 (r=+0.899*)", [cap_mat["dev256_all_11_runs"][k]["search"]["first_search_price_noise_sem_pct"] for k, _, _ in dose_order], "#F59E0B", "s-"),
        ("最终错品购买率 (r=-0.929**)", [cap_mat["dev256_all_11_runs"][k]["terminal_4class_pct"]["wrong_item_purchase_failure"] for k, _, _ in dose_order], COL_WRGB, "^-"),
        ("未购买终止率 (r=+0.940**)", [cap_mat["dev256_all_11_runs"][k]["terminal_4class_pct"]["non_buy_termination"] for k, _, _ in dose_order], COL_NONB, "D-"),
        ("总成功率 R_succ (r=-0.530 n.s.)", [cap_mat["dev256_all_11_runs"][k]["r_succ_pct"] for k, _, _ in dose_order], "#1D4ED8", "P--"),
    ]
    for lbl, ys, col, fmt in series:
        ax3.plot(dx, ys, fmt, color=col, lw=1.9, markersize=6, label=lbl)
    for _, d, nm in dose_order:
        ax3.axvline(d, color="#E2E8F0", lw=0.8, zorder=0)
    ax3.set_xticks([0.0, 0.35, 0.775, 1.287])
    ax3.set_xticklabels(["0.00\n(E1)", "0.35\n(A4a)", "0.76–0.78\n(M2-30/M1-31)", "1.28–1.30\n(M1-F/M2-F)"], fontsize=8.0, fontweight="bold")
    ax3.set_xlabel("相对冻结 E1 的 LoRA 参数位移 $||\\Delta W||_2$（训练剂量代理）", fontsize=8.8)
    ax3.set_ylabel("Schedule 1 指标比例 (%)", fontsize=9)
    ax3.set_ylim(0, 82)
    ax3.grid(axis="y", ls="--", alpha=0.5)
    ax3.legend(loc="center left", fontsize=7.4, frameon=True, facecolor="white", bbox_to_anchor=(0.01, 0.56))
    ax3.set_title("C. 训练剂量响应曲线：所有行为偏移均与 $||\\Delta W||_2$ 强单调相关，唯独 R_succ 受抵消而停滞", fontsize=9.4, fontweight="bold")

    # Panel D: Within-Task Turn-0 Price Noise Test (Honest Empirical Qualification!)
    ax4 = fig.add_subplot(gs[1, 1])
    pn_imp = links["within_task_price_noise_impact"]
    pn_keys = ["e1_s1_to_m1_final_s1", "e1_s1_to_m2_final_s1", "e1_s2_to_m1_final_s2", "e1_s2_to_m2_final_s2"]
    pn_lbls = ["M1-F (S1)\n+价噪67 | 净115", "M2-F* (S1)\n+价噪67 | 净115", "M1-F (S2)\n+价噪65 | 净128", "M2-F* (S2)\n+价噪67 | 净126"]
    xp = np.arange(4)
    nb_add = [pn_imp[k]["base_clean__cand_noisy"]["cand_non_buy_pct"] for k in pn_keys]
    nb_cln = [pn_imp[k]["base_clean__cand_clean"]["cand_non_buy_pct"] for k in pn_keys]
    p_vals = [pn_imp[k]["fisher_added_pn_vs_stayed_clean"]["p_non_buy"] for k in pn_keys]

    ax4.bar(xp - 0.17, nb_add, width=0.32, color="#EA580C", label="新增首搜价格词题 (E1净 → 新模型带价)")
    ax4.bar(xp + 0.17, nb_cln, width=0.32, color="#64748B", label="保持首搜干净题 (E1净 → 新模型仍净)")
    for i in range(4):
        ax4.text(i - 0.17, nb_add[i] + 0.7, f"{nb_add[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#C2410C", fontweight="bold")
        ax4.text(i + 0.17, nb_cln[i] + 0.7, f"{nb_cln[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#334155", fontweight="bold")
        sig = f"p={p_vals[i]:.3f}" + ("*" if p_vals[i] < 0.05 else " n.s.")
        ax4.text(i, max(nb_add[i], nb_cln[i]) + 3.4, sig, ha="center", va="bottom", fontsize=7.5, color="#0F172A", style="italic")

    ax4.set_xticks(xp)
    ax4.set_xticklabels(pn_lbls, fontsize=8.0, fontweight="bold")
    ax4.set_ylabel("新模型未购买终止率 NonBuy (%)", fontsize=9)
    ax4.set_ylim(0, 36)
    ax4.grid(axis="y", ls="--", alpha=0.5)
    ax4.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    ax4.set_title("D. 反证检验：首搜价格噪声并非未买崩溃主因\n（首搜保持干净的题目仍普遍录得 14%–25% 未购买停滞）", fontsize=9.4, fontweight="bold")

    fig.suptitle("训练数据监督结构、累计曝光配比与学生行为演化的双向实证关联", fontsize=13.5, fontweight="bold", y=0.995)
    save_fig(fig, "fig06_training_data_priors_and_dose_response")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SRC_DIR.mkdir(parents=True, exist_ok=True)

    tasks = json.loads((CAP_DIR / "per_task_alignment_dev256.json").read_text(encoding="utf-8"))
    cap_mat = json.loads((CAP_DIR / "unified_capability_matrix.json").read_text(encoding="utf-8"))
    trans = json.loads((CAP_DIR / "task_flip_and_4x4_transitions.json").read_text(encoding="utf-8"))
    slices_data = json.loads((CAP_DIR / "difficulty_and_slice_breakdown.json").read_text(encoding="utf-8"))
    links = json.loads((CAP_DIR / "data_to_behavior_links.json").read_text(encoding="utf-8"))
    profiles = json.loads((PROF_DIR / "training_datasets_profile.json").read_text(encoding="utf-8"))
    exposure = json.loads((PROF_DIR / "three_ratios_comparison.json").read_text(encoding="utf-8"))
    p1_summary = json.loads((CAP_DIR / "per_task_alignment_phase1_test1343_summary.json").read_text(encoding="utf-8"))

    print("Generating Fig 1: Stage A research lineage...")
    make_fig01()
    print("Generating Fig 2: 256 x 11 per-task outcome heatmap matrix...")
    row_map = make_fig02(tasks)
    print("Generating Fig 3: Difficulty & task-type slice comparison...")
    make_fig03(slices_data, links)
    print("Generating Fig 4: 4x4 task-flip transition matrices...")
    make_fig04(trans)
    print("Generating Fig 5: Terminal failure composition & pendulum...")
    make_fig05(cap_mat, p1_summary)
    print("Generating Fig 6: Training data priors, exposure & dose-response...")
    make_fig06(profiles, exposure, cap_mat, links)

    # Save compact chart source summary JSON
    (SRC_DIR / "chart_source_summary.json").write_text(
        json.dumps({
            "figures": [
                "fig01_stage_a_research_lineage",
                "fig02_per_task_outcome_matrix_256x11",
                "fig03_difficulty_and_slice_comparison",
                "fig04_task_flip_and_4x4_transitions",
                "fig05_terminal_composition_and_pendulum",
                "fig06_training_data_priors_and_dose_response",
            ],
            "formats": ["svg", "pdf", "png"],
            "fig02_row_count": len(row_map),
            "source_files": [
                "experiments/phase2/stage_a_retrospective/capability_analysis/per_task_alignment_dev256.json",
                "experiments/phase2/stage_a_retrospective/capability_analysis/unified_capability_matrix.json",
                "experiments/phase2/stage_a_retrospective/capability_analysis/task_flip_and_4x4_transitions.json",
                "experiments/phase2/stage_a_retrospective/capability_analysis/difficulty_and_slice_breakdown.json",
                "experiments/phase2/stage_a_retrospective/capability_analysis/data_to_behavior_links.json",
                "experiments/phase2/stage_a_retrospective/data_profile/training_datasets_profile.json",
                "experiments/phase2/stage_a_retrospective/data_profile/three_ratios_comparison.json",
            ],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("All 6 figures (SVG/PDF/PNG) written to", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
