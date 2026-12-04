# Phase I Technical Retrospective & Phase II Engineering Strategy — 研究总入口

> **状态**：**本轮研究已完成（2026-12-04 CST）** · 基于 `origin/main@9bfe55c` 与本机已 SHA-256 校验的全部 7 个 Release（79 个附件）构成的 **V1 阶段性工程基线**。
> **边界提示**：本目录产物为阶段性技术复盘与二阶段工程策略研究；**不代表** Phase I 正式结项完成（尚余 1,302 题待补评），亦**不代表** Phase II 正式功能开发已启动。
> **无上下文接管入口**：[`collab/phase1-retrospective/STATUS.md`](../../../collab/phase1-retrospective/STATUS.md) 与 [`collab/phase1-retrospective/README.md`](../../../collab/phase1-retrospective/README.md)。

---

## 1. 核心报告与工程决策文档导航

| 文档 | 核心内容与用途 |
| --- | --- |
| **[`REPORT.md`](REPORT.md)** | **核心主报告**：端到端架构与隐性契约复盘、整合 Direct 542 题的实验矩阵与受控共同完成集分解、Teacher 生存偏差与本地数据挖潜、全集 1,343 题 18 类互斥（MECE）归因、对既有诊断的两大关键修正、以及 V1→V2 工程决策路线 |
| **[`CASEBOOK.md`](CASEBOOK.md)** | **真实多步轨迹正反例集（C01–C11）**：贯通策略可见提示、隐藏真值、验证重放/原生观测与多模型原始 `Thought+Action`，覆盖 Base→SFT 改善与四步压缩退化、多规格价格跳变逃离、零回显连点循环、B2 单点近似干扰项、Direct GRPO 原生观测与基准欠定边界 |
| **[`IMPROVEMENT_BACKLOG.md`](IMPROVEMENT_BACKLOG.md)** | **结构化问题与改进候选库（`PB-01`–`PB-12`）**：逐项记录问题描述、实证证据、影响题数、根因置信度、精确代码挂载点、反噬风险对策、算力成本与过程验收指标 |
| **[`PHASE2_ROADMAP_AND_GOVERNANCE.md`](PHASE2_ROADMAP_AND_GOVERNANCE.md)** | **V1→V2 分阶段路线图与测试集防泄漏治理**：四层数据切分（`TRAIN-Pool` / `TRAIN-Dev-500` / `Regression-128` / `Milestone-TEST-1343`）、Stage 0–3 推进门禁、7 项核心过程指标及 1,302 题补齐后刷新规程 |
| **[`EVIDENCE_AND_ASSET_INDEX.md`](EVIDENCE_AND_ASSET_INDEX.md)** | **三层证据溯源与资产清单**：区分直接继承、针对性复核与本轮原创实证；划分补评不敏感结论与暂定结论 |

---

## 2. 新增派生统计表（`tables/`）与图表（`figures/`）

### 统计数据表
- `01_reconciled_experiment_matrix.csv`：老师侧进度 vs 本机可分析数据对账及全模型 8 指标（含 Direct `n=542` 整合）
- `01_common_subset_aligned_metrics.csv`：`common_542`（6 模型严格同题交集）、`common_893`（SFT 剂量同题交集）等对齐指标
- `01_paired_comparisons_integrated.csv`：全集与共同子集配对 Bootstrap 95% CI 及精确 McNemar 检验
- `01_common_finish_controlled_quality.csv`：共同完成购买题交集（`n=442` 等）上的受控条件决策质量拆解
- `01_partial_eval_sensitivity_bounds.csv`：未完成 1,302 题的区间难度对比与反事实翻转阈值边界
- `02_mece_failure_decomposition_1343.csv`：E0 / E1 / E3 在 1,343 道 TEST 题上的 18 类互斥（MECE）归因计数与占比
- `02_test1343_goal_option_cue_sources.csv`：1,697 个目标规格的真实线索来源分布（明示 / Persona 搜索词 / 尺码偏好 / 单项 / 真实欠定）
- `02_b1_bought_target_cue_breakdown.csv`：买中目标失败题的线索与价格跳变交叉标签计数
- `02_search_rank_click_decay.csv`：首轮搜索目标排位（Rank 1 vs 2–3 vs 4–10 vs 11–20）对点击率、成功率与单点买错率的衰减曲线
- `02_persona_search_keyword_utilization.csv`：首轮查询对 Persona 独有关键词的利用率统计
- `02_deep_attribution_summary.json`：多规格显示价格跳变全集发生率（335/1343）与 Direct NVIDIA 36 题原生观测 `P0-D2a` 统计
- `03_teacher_model_heterogeneity_and_bias.csv`：4 个教师模型的通过率、步数与单点直达同质化对比
- `03_train_pool_selection_bias_and_unfrozen_assets.csv`：冻结集（18.95% 多规格）vs Teacher 失败池（37.29% 多规格）生存偏差表
- `03_sft_matched_step_loss_confound.csv`：SFT 三档在相同优化步数（step 20/40/80/160）下的 LR 与 Loss 对照
- `03_teacher_grpo_27b_summary.json`：178 组同题成败偏好对盘点、`EA-03` 组内 `price_upper` 漂移模拟（98.19%）及 Fixed-128 上 8B vs 27B 行为对比
- `04_paired_mece_transitions_E0_E1_E3.csv`：`E0→E1` 与 `E1→E3` 逐题 MECE 状态转移矩阵
- `04_verbatim_casebook_records.json`：典型案例的多源关联结构化记录

### 诊断与策略图表
- `figures/fig01_matrix_and_common_finish.png`：实验主矩阵与共同完成集（`n=442`）受控质量对比
- `figures/fig02_mece_failure_decomposition.png`：1,343 题重放真值验证的 18 类互斥归因堆叠图
- `figures/fig03_rank_decay_and_option_cues.png`：首屏排位衰减定律与 `single_persona` 目标规格线索来源分布
- `figures/fig04_27b_gap_and_teacher_selection_bias.png`：8B-SFT vs 27B 触达/转化解耦与 Teacher 多规格拒绝采样偏差
- `figures/fig05_sft_confound_and_grpo_dynamics.png`：SFT 步数/LR 衰减混杂曲线与双路线 GRPO 训练轨迹
- `figures/fig06_phase2_strategy_portfolio.png`：Phase II 候选工程方案的预期收益 vs 成本风险组合矩阵

---

## 3. 一键纯 CPU 复现命令

```bash
PY=/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu/bin/python
$PY experiments/results/phase1_retrospective/scripts/01_experimental_matrix_and_sensitivity.py
$PY experiments/results/phase1_retrospective/scripts/02_deep_failure_and_observation_attribution.py
$PY experiments/results/phase1_retrospective/scripts/03_teacher_data_and_grpo_dynamics.py
$PY experiments/results/phase1_retrospective/scripts/04_generate_figures_and_casebook_data.py
```
