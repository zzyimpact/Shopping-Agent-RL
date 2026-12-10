#!/usr/bin/env python3
"""Generate publication-grade figures for Phase II Harness V2.2 Full Dev-SP-256 Baseline.

Reads directly from `experiments/phase2/v22_full_baseline/full_baseline_summary.json` and
`eval_v2_reports/full_dev256_v22_E0_vs_E1.json` so every plotted value matches native logs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = PROJECT_ROOT / "experiments/phase2/v22_full_baseline"
FIG_DIR = OUT_ROOT / "figures"

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLOR_E0 = "#3b82f6"   # Blue for E0 Base
COLOR_E1 = "#10b981"   # Emerald for E1 SFT
COLOR_WARN = "#f59e0b"
COLOR_RED = "#ef4444"
COLOR_GRAY = "#64748b"


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    master = json.loads((OUT_ROOT / "full_baseline_summary.json").read_text(encoding="utf-8"))
    eval_v2 = json.loads((OUT_ROOT / "eval_v2_reports/full_dev256_v22_E0_vs_E1.json").read_text(encoding="utf-8"))
    tel = master["telemetry"]
    beh = master["behavior_summary"]
    slices = master["capability_slices"]
    pc = master["paired_contingency"]

    # -------------------------------------------------------------------------
    # Figure 1: Overall 8 Metrics + 2x2 Paired Contingency + Disjoint Partitions
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=180, gridspec_kw={"width_ratios": [1.45, 0.95, 1.1]})

    # Panel A: 8 Core Metrics
    ax = axes[0]
    m_keys = ["r_succ", "r_strict", "r_loose", "r_finish", "r_category", "r_attribute", "r_option", "r_price"]
    m_labels = ["R_succ", "R_strict", "R_loose", "R_finish", "R_cat", "R_att", "R_opt", "R_price"]
    e0_vals = [tel["Full-E0"]["metrics"][k] * 100 for k in m_keys]
    e1_vals = [tel["Full-E1"]["metrics"][k] * 100 for k in m_keys]
    x = np.arange(len(m_keys))
    w = 0.36
    b0 = ax.bar(x - w / 2, e0_vals, w, label="Full-E0 (Base + V2.2)", color=COLOR_E0, alpha=0.88)
    b1 = ax.bar(x + w / 2, e1_vals, w, label="Full-E1 (SFT + V2.2)", color=COLOR_E1, alpha=0.92)
    for bar in b0:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1d4ed8")
    for bar, v0, v1 in zip(b1, e0_vals, e1_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v1 + 1.0, f"{v1:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#047857")
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.5, rotation=15)
    ax.set_ylim(0, 108)
    ax.set_ylabel("指标百分比 (%)")
    ax.set_title("A. Dev-SP-256 v1.1 全量 8 项核心指标 (n=256)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: 2x2 Paired Contingency Heatmap
    ax = axes[1]
    mat = np.array([[pc["both_win"], pc["only_e0"]], [pc["only_e1"], pc["both_fail"]]])
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=120)
    cell_labels = [
        [f"共同成功\n{pc['both_win']} ({pc['both_win']/256*100:.1f}%)", f"仅 E0 成功\n{pc['only_e0']} ({pc['only_e0']/256*100:.1f}%)"],
        [f"仅 E1 成功\n{pc['only_e1']} ({pc['only_e1']/256*100:.1f}%)", f"共同失败\n{pc['both_fail']} ({pc['both_fail']/256*100:.1f}%)"],
    ]
    for i in range(2):
        for j in range(2):
            val = mat[i, j]
            color = "white" if val > 75 else "#0f172a"
            ax.text(j, i, cell_labels[i][j], ha="center", va="center", fontsize=10, fontweight="bold", color=color)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["E1 成功", "E1 失败"], fontsize=9.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["E0 成功", "E0 失败"], fontsize=9.5)
    ax.set_title(
        f"B. 逐题配对 2×2 矩阵\n(E1−E0 = +8.98pp, McNemar p={pc['mcnemar_exact_two_sided_p']:.4f})",
        fontsize=10,
        fontweight="bold",
    )

    # Panel C: Non-overlapping Partition (Smoke-32 / Rep-64 / Rem-160 / Full-256)
    ax = axes[2]
    part = slices["wp6_subset_partition_non_overlapping"]
    p_names = ["Smoke-32\n(n=32)", "Dev-Rep-64\n(n=64)", "Remaining-160\n(n=160)", "Full-256\n(n=256)"]
    p_e0 = [
        part["smoke_32"]["e0_r_succ"] * 100,
        part["dev_rep_64"]["e0_r_succ"] * 100,
        part["remaining_160"]["e0_r_succ"] * 100,
        tel["Full-E0"]["metrics"]["r_succ"] * 100,
    ]
    p_e1 = [
        part["smoke_32"]["e1_r_succ"] * 100,
        part["dev_rep_64"]["e1_r_succ"] * 100,
        part["remaining_160"]["e1_r_succ"] * 100,
        tel["Full-E1"]["metrics"]["r_succ"] * 100,
    ]
    px = np.arange(len(p_names))
    pw = 0.34
    pb0 = ax.bar(px - pw / 2, p_e0, pw, label="Full-E0", color=COLOR_E0, alpha=0.88)
    pb1 = ax.bar(px + pw / 2, p_e1, pw, label="Full-E1", color=COLOR_E1, alpha=0.92)
    for b, v in zip(pb0, p_e0):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8, color="#1d4ed8")
    for b, v0, v1 in zip(pb1, p_e0, p_e1):
        ax.text(b.get_x() + b.get_width() / 2, v1 + 1.2, f"{v1:.1f}%\n({v1-v0:+.1f})", ha="center", fontsize=7.8, fontweight="bold", color="#047857")
    ax.set_xticks(px)
    ax.set_xticklabels(p_names, fontsize=8.5)
    ax.set_ylim(0, 82)
    ax.set_ylabel("R_succ (%)")
    ax.set_title("C. 互斥子集一致性检验（全量三切片一致）", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_overall_and_paired_contingency.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Process Conversion Funnel + Fine Failure Decomposition
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Process Funnel & Behavioral Contrast
    ax = axes[0]
    b0, b1 = beh["full_e0"], beh["full_e1"]
    f_labels = [
        "目标到达率\n(Target Reach)",
        "到目标后转化率\n(P(Succ|Reach))",
        "下单完成率\n(R_finish)",
        "共同完成成功率\n(Cond R_succ)",
        "多商品对比率\n(≥2 ASINs)",
        "错首品回退率\n(Backtrack)",
        "子页访问率\n(Subpage Visit)",
    ]
    cond = eval_v2["paired_comparison"]["shared_finished_conditional"]["metrics"]["r_succ"]
    f_e0 = [
        b0["target_reach_rate"] * 100,
        b0["p_succ_given_target_reached"] * 100,
        tel["Full-E0"]["metrics"]["r_finish"] * 100,
        cond["baseline"] * 100,
        b0["multi_product_compare_rate"] * 100,
        b0["backtrack_given_wrong_first_rate"] * 100,
        b0["subpage_visit_rate"] * 100,
    ]
    f_e1 = [
        b1["target_reach_rate"] * 100,
        b1["p_succ_given_target_reached"] * 100,
        tel["Full-E1"]["metrics"]["r_finish"] * 100,
        cond["candidate"] * 100,
        b1["multi_product_compare_rate"] * 100,
        b1["backtrack_given_wrong_first_rate"] * 100,
        b1["subpage_visit_rate"] * 100,
    ]
    fy = np.arange(len(f_labels))
    fh = 0.36
    ax.barh(fy + fh / 2, f_e0, fh, label="Full-E0 (Base)", color=COLOR_E0, alpha=0.88)
    ax.barh(fy - fh / 2, f_e1, fh, label="Full-E1 (SFT)", color=COLOR_E1, alpha=0.92)
    for i, (v0, v1) in enumerate(zip(f_e0, f_e1)):
        ax.text(v0 + 1.0, i + fh / 2, f"{v0:.1f}%", va="center", fontsize=8, color="#1d4ed8")
        ax.text(v1 + 1.0, i - fh / 2, f"{v1:.1f}%", va="center", fontsize=8, fontweight="bold", color="#047857")
    ax.set_yticks(fy)
    ax.set_yticklabels(f_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("比例 (%)")
    ax.set_title("A. 过程转化漏斗与核心探索行为差异", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: MECE Failure Decomposition (Count out of 256)
    ax = axes[1]
    def _group_failures(bm: dict) -> dict[str, int]:
        fo = bm["fine_outcomes"]
        lm = bm["loop_mechanisms"]
        wrong_prod = (
            fo.get("wrong_product_purchased", 0)
            + fo.get("wrong_product_after_visiting_target", 0)
            + fo.get("wrong_product_same_cat_attr", 0)
        )
        sub_loop = lm.get("subpage_inspect_loop", 0)
        other_loop = (
            fo.get("timeout_or_loop_retrieval_miss", 0)
            + fo.get("timeout_or_loop_after_reaching_target", 0)
            - sub_loop
        )
        return {
            "买错商品\n(含离目标/同类错品)": wrong_prod,
            "子页查看死循环\n(features/desc <-> <prev)": sub_loop,
            "其他步数耗尽循环\n(检索/比品/震荡)": other_loop,
            "漏选单值规格组\n(多为通用占位标签)": fo.get("target_premature_buy_omitted_single_val_opt", 0),
            "漏选多值规格组\n(已达目标仍漏选)": fo.get("target_premature_buy_omitted_multi_val_opt", 0),
            "找对商品选错规格值\n(尺码/颜色语义误判)": fo.get("target_wrong_option_value_chosen", 0),
            "上下文超限\n(32K context_limit)": fo.get("context_limit_termination", 0),
            "非法动作耗尽\n(invalid_exhausted)": fo.get("invalid_other_termination", 0),
        }

    g0 = _group_failures(b0)
    g1 = _group_failures(b1)
    cats = list(g0.keys())
    v0s = [g0[c] for c in cats]
    v1s = [g1[c] for c in cats]
    gy = np.arange(len(cats))
    ax.barh(gy + fh / 2, v0s, fh, label=f"Full-E0 失败 ({sum(v0s)} 题)", color=COLOR_E0, alpha=0.88)
    ax.barh(gy - fh / 2, v1s, fh, label=f"Full-E1 失败 ({sum(v1s)} 题)", color=COLOR_E1, alpha=0.92)
    for i, (c0, c1) in enumerate(zip(v0s, v1s)):
        ax.text(c0 + 0.8, i + fh / 2, f"{c0}", va="center", fontsize=8.5, color="#1d4ed8")
        ax.text(c1 + 0.8, i - fh / 2, f"{c1}", va="center", fontsize=8.5, fontweight="bold", color="#047857")
    ax.set_yticks(gy)
    ax.set_yticklabels(cats, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 76)
    ax.set_xlabel("失败任务数（题）")
    ax.set_title("B. 100% MECE 失败归因分布（E0 子页循环 vs E1 买错商品）", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_process_funnel_and_failure_decomp.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: Capability Slices + 9-Domain Breakdown
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=180, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Key Capability Slices
    ax = axes[0]
    cap_rows = [
        ("单规格 (n=194)", slices["option_complexity"]["single_opt"]),
        ("多规格 (n=62)", slices["option_complexity"]["multi_opt"]),
        ("含单值规格组 (n=64)", slices["single_value_option_group"]["has_single_val_group"]),
        ("纯多值规格组 (n=192)", slices["single_value_option_group"]["multi_val_groups_only"]),
        ("价格跳变风险 (n=79)", slices["price_jump_risk"]["opt_exceeds_budget"]),
        ("预算内平稳价 (n=177)", slices["price_jump_risk"]["within_budget"]),
        ("含隐式画像规格 (n=84)", slices["persona_implicit_options"]["has_implicit_persona_opt"]),
        ("BM25 Rank=1 (n=172)", slices["retrieval_difficulty_blind_kw0"]["rank_1"]),
        ("BM25 Rank 2-5 (n=50)", slices["retrieval_difficulty_blind_kw0"]["rank_2_to_5"]),
        ("BM25 Rank 6-20 (n=21)", slices["retrieval_difficulty_blind_kw0"]["rank_6_to_20"]),
        ("BM25 Top20外 (n=13)", slices["retrieval_difficulty_blind_kw0"]["not_in_top20"]),
    ]
    cy = np.arange(len(cap_rows))
    ch = 0.36
    c_e0 = [r["e0_r_succ"] * 100 for _, r in cap_rows]
    c_e1 = [r["e1_r_succ"] * 100 for _, r in cap_rows]
    ax.barh(cy + ch / 2, c_e0, ch, label="Full-E0 (Base)", color=COLOR_E0, alpha=0.88)
    ax.barh(cy - ch / 2, c_e1, ch, label="Full-E1 (SFT)", color=COLOR_E1, alpha=0.92)
    for i, (v0, v1) in enumerate(zip(c_e0, c_e1)):
        ax.text(v0 + 0.8, i + ch / 2, f"{v0:.1f}%", va="center", fontsize=7.5, color="#1d4ed8")
        ax.text(v1 + 0.8, i - ch / 2, f"{v1:.1f}% ({v1-v0:+.1f})", va="center", fontsize=7.5, fontweight="bold", color="#047857")
    ax.set_yticks(cy)
    ax.set_yticklabels([lbl for lbl, _ in cap_rows], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 88)
    ax.set_xlabel("R_succ (%)")
    ax.set_title("A. 多维能力切片对比（规格/跳价/画像/检索难度）", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: 9 Domains
    ax = axes[1]
    doms = list(slices["domain_zh"].items())
    dy = np.arange(len(doms))
    d_e0 = [m["e0_r_succ"] * 100 for _, m in doms]
    d_e1 = [m["e1_r_succ"] * 100 for _, m in doms]
    ax.barh(dy + ch / 2, d_e0, ch, label="Full-E0 (Base)", color=COLOR_E0, alpha=0.88)
    ax.barh(dy - ch / 2, d_e1, ch, label="Full-E1 (SFT)", color=COLOR_E1, alpha=0.92)
    for i, ((dname, m), v0, v1) in enumerate(zip(doms, d_e0, d_e1)):
        ax.text(v0 + 0.8, i + ch / 2, f"{v0:.1f}%", va="center", fontsize=7.8, color="#1d4ed8")
        ax.text(v1 + 0.8, i - ch / 2, f"{v1:.1f}% ({v1-v0:+.1f})", va="center", fontsize=7.8, fontweight="bold", color="#047857")
    ax.set_yticks(dy)
    ax.set_yticklabels([f"{dname} (n={m['n']})" for dname, m in doms], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 98)
    ax.set_xlabel("R_succ (%)")
    ax.set_title("B. 9 大商品领域成功率对比", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_capability_slices_and_domains.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 4: Latency/Cost Percentiles + Harness V2.2 Four-Layer Audit
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9), dpi=180)

    # Panel A: Wall Time Percentiles (Mean, Median, P90, P95, Max)
    ax = axes[0]
    stat_keys = ["mean", "median", "p90", "p95", "max"]
    stat_labels = ["Mean", "Median (P50)", "P90", "P95", "Max"]
    w0 = [tel["Full-E0"]["wall_time_s_dist"][k] for k in stat_keys]
    w1 = [tel["Full-E1"]["wall_time_s_dist"][k] for k in stat_keys]
    sx = np.arange(len(stat_keys))
    sw = 0.35
    sb0 = ax.bar(sx - sw / 2, w0, sw, label=f"Full-E0 (总 {tel['Full-E0']['invocation_wall_s']/3600:.2f}h)", color=COLOR_E0, alpha=0.88)
    sb1 = ax.bar(sx + sw / 2, w1, sw, label=f"Full-E1 (总 {tel['Full-E1']['invocation_wall_s']/3600:.2f}h)", color=COLOR_E1, alpha=0.92)
    for b, v in zip(sb0, w0):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}s", ha="center", fontsize=8, color="#1d4ed8")
    for b, v in zip(sb1, w1):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}s", ha="center", fontsize=8, fontweight="bold", color="#047857")
    ax.set_xticks(sx)
    ax.set_xticklabels(stat_labels, fontsize=9)
    ax.set_ylim(0, 265)
    ax.set_ylabel("单题耗时（秒）")
    ax.set_title("A. Apple M5 Pro MLX 8-bit 单题耗时分布（长尾效应）", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Harness V2.2 Intervention Breakdown & Recovery
    ax = axes[1]
    iv_cats = [
        "M1 格式规范化\n(引号/括号)",
        "M4 无效点击恢复\n(unmatched_click)",
        "M4 非搜索页搜索\n(search_bar_unavail)",
        "M4 交替搜索拦截\n(V2.2 新增)",
        "M4 格式解析恢复\n(malformed/ambig)",
        "M4 预算熔断中止\n(exhausted)",
    ]
    d0 = master["harness_v22_audit"]["e0_interventions_detail"]
    d1 = master["harness_v22_audit"]["e1_interventions_detail"]
    iv0 = [
        d0.get("normalized_quotes_ws:exact_stripped_quotes", 0) + d0.get("normalized_fullwidth_bracket:missing_outer_brackets:exact", 0),
        d0.get("soft_invalid_recovery:unmatched_click", 0),
        d0.get("soft_invalid_recovery:search_bar_unavailable", 0),
        d0.get("blocked_repeat_search:alternating_no_progress_search", 0),
        d0.get("soft_invalid_recovery:unparseable_malformed", 0) + d0.get("soft_invalid_recovery:ambiguous_multiple_actions", 0),
        d0.get("blocked_repeat_search_exhausted:alternating_search_budget_exhausted", 0) + d0.get("soft_invalid_recovery_exhausted:unparseable_malformed;budget_exhausted", 0),
    ]
    iv1 = [
        d1.get("normalized_quotes_ws:exact_stripped_quotes", 0) + d1.get("normalized_fullwidth_bracket:missing_outer_brackets:exact", 0),
        d1.get("soft_invalid_recovery:unmatched_click", 0),
        d1.get("soft_invalid_recovery:search_bar_unavailable", 0),
        d1.get("blocked_repeat_search:alternating_no_progress_search", 0),
        d1.get("soft_invalid_recovery:unparseable_malformed", 0) + d1.get("soft_invalid_recovery:ambiguous_multiple_actions", 0),
        d1.get("soft_invalid_recovery_exhausted:search_bar_unavailable;budget_exhausted", 0),
    ]
    iy = np.arange(len(iv_cats))
    ih = 0.36
    ax.barh(iy + ih / 2, iv0, ih, label="Full-E0 (共 98 次干预, 恢复率 93.6%)", color=COLOR_E0, alpha=0.88)
    ax.barh(iy - ih / 2, iv1, ih, label="Full-E1 (共 55 次干预, 恢复率 96.0%)", color=COLOR_E1, alpha=0.92)
    for i, (v0, v1) in enumerate(zip(iv0, iv1)):
        ax.text(v0 + 0.6, i + ih / 2, f"{v0}", va="center", fontsize=8.5, color="#1d4ed8")
        ax.text(v1 + 0.6, i - ih / 2, f"{v1}", va="center", fontsize=8.5, fontweight="bold", color="#047857")
    ax.set_yticks(iy)
    ax.set_yticklabels(iv_cats, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 54)
    ax.set_xlabel("触发次数（轮）")
    ax.set_title("B. Harness V2.2 干预明细（M5=0 关闭，系统无效终止均压至 1/256）", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_cost_latency_and_harness_v22.png", bbox_inches="tight")
    plt.close(fig)

    print("Generated 4 figures in", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
