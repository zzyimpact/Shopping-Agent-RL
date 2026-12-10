# Phase II Harness V2.2 Full `Dev-SP-256 v1.1` Baseline Structured Artifacts

本目录保存 Phase II 冻结 **Harness V2.2（`v2.2-v2_default`, M5 OFF）** 在全量 **`Dev-SP-256 v1.1`（256 题 × 2 模型 = 512 条真实轨迹）** 上的全部结构化统计产物、Evaluation V2 四层配对报告、逐题配对表与可视化图表。

- **合规口径**：`diagnostic_only = true` · `merge_into_formal_results = false`（Apple M5 Pro MLX 8-bit 后端，严禁与 Phase I CUDA/Ascend BF16 正式 `Milestone-TEST-1343` 结果混并）。
- **对应研究报告**：
  - 主报告：[`docs/phase2/V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md`](../../../docs/phase2/V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md)
  - 10 组配对行为案例集：[`docs/phase2/V22_FULL_BASELINE_BEHAVIORAL_CASEBOOK.md`](../../../docs/phase2/V22_FULL_BASELINE_BEHAVIORAL_CASEBOOK.md)
- **本机完整原生轨迹目录（仓库外）**：`/Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/`
  - `e0-base-dev256-v2_2/`（含 `config.json`, `run_manifest.json`, `metrics.jsonl`, `eval/{eval_identity.json,episodes.jsonl,turns.jsonl,responses.jsonl,summary.json}`）
  - `e1-sft-dev256-v2_2/`（同上）

## 目录文件清单

| 文件 / 目录 | 说明 |
|---|---|
| `integrity_audit.json` | 22 项自动化完整性与配对身份核验（256 唯一题顺序、逐题种子、SHA-256、M5 OFF、0 基础设施错误） |
| `full_baseline_summary.json` | 主分析汇总（8 项指标、延迟与成本分位数 Mean/P50/P90/P95/Max、2×2 配对检验、MECE 失败与循环机制、全部能力切片、Harness V2.2 专项审计、WP6 跨版本描述性对照） |
| `paired_dev256_v22_e0_vs_e1.csv` | 256 题完整逐题配对明细表（含任务属性、子集标识、E0/E1 分项指标、步数、耗时、tokens、干预、细类失败与购买 ASIN） |
| `non_target_purchases_audit.json` | 全部非目标 ASIN 购买记录与 Catalog-Fine 目标/实购商品标题与价格对照 |
| `eval_v2_reports/full_dev256_v22_E0_vs_E1.{json,md}` | 官方 `scripts/phase2/eval_v2_report.py` 生成的 Evaluation V2 四层配对审计报告 |
| `eval_v2_reports/full_e{0,1}_single_eval_v2.json` | Full-E0 与 Full-E1 单组 Evaluation V2 结构化报告 |
| `figures/fig1_overall_and_paired_contingency.png` | 全量 8 项核心指标 + 2×2 配对矩阵 + 互斥三子集一致性检验 |
| `figures/fig2_process_funnel_and_failure_decomp.png` | 过程转化漏斗与 100% MECE 失败归因分布 |
| `figures/fig3_capability_slices_and_domains.png` | 多维能力切片与 9 大商品领域对比 |
| `figures/fig4_cost_latency_and_harness_v22.png` | 单题耗时分布（Mean/P50/P90/P95/Max）与 Harness V2.2 干预明细 |

## 复现统计与绘图命令

```bash
cd /Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL
PYTHONPATH=src /Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python scripts/phase2/analyze_v22_full_baseline.py
/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu/bin/python scripts/phase2/plot_v22_full_baseline_figures.py
```
