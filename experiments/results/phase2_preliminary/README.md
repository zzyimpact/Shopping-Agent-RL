# Phase II 前置调研与设计论证 — 产物导航
**（Phase II Preliminary Investigation — Evaluation, Dataset Governance & Harness Design）**

> **状态**：**前置调研已完成（2026-12-06 CST）**，待项目负责人审阅并拍板关键设计决策后再进入工程规划与施工。
> **工作边界**：纯 CPU 程序化核查与离线原型验证；0 GPU/NPU 使用、0 付费 API 调用、未冻结任何新数据集、未触碰 Phase I 冻结合同与历史报告。
> **无上下文接管入口**：[`collab/phase2-preliminary/STATUS.md`](../../../collab/phase2-preliminary/STATUS.md)。

---

## 1. 核心调研与设计文档

| 文档 | 内容概要 |
| --- | --- |
| **[`EVALUATION_AND_DATASET_GOVERNANCE.md`](EVALUATION_AND_DATASET_GOVERNANCE.md)** | **模块 A（Evaluation 与数据集治理）**：23,421 商品与 4 套清单精确对账、双路线 GRPO 400 题核查、原 `TRAIN-Dev-500` 五大疑问实证回应、18,755 剩余 `single` 任务转 `single_persona` 可行性与成本估算、4 套治理方案对比与推荐（方案 A：路径 2 合成无偏 `Dev-SP-300` + 释放官方 664 池）、评测体系演进与待拍板决策 |
| **[`HARNESS_V2_PRELIMINARY_DESIGN.md`](HARNESS_V2_PRELIMINARY_DESIGN.md)** | **模块 B（Harness V2 前置设计）**：四端交互架构与服务端状态清空语义审计、21,612 轮真实重放 CPU 原型验证（100.000% 详情页解析 + `engine.py:297` 末尾空格缺陷捕获 + 61% 冗余连点 vs 合法改选界定）、五大模块语义与分布偏移边界、低成本阶梯消融 + 2×2 解耦矩阵、与 Stage 0 基础设施依赖排期 |

---

## 2. 纯 CPU 可复现脚本与派生数据表

- `scripts/01_audit_catalog_tasks_and_exposure.py`：全库 23,421 商品、四套官方任务清单、Teacher/SFT/GRPO 历史接触矩阵与统计功效分析
  - `tables/01_catalog_and_scenario_breakdown.csv`
  - `tables/01_train_3323_exposure_matrix.csv`
  - `tables/01_grpo_schedule_audit.json`
  - `tables/01_unfrozen_664_profile.csv`
  - `tables/01_full_audit_summary.json`
- `scripts/02_deep_audit_unfrozen_and_new_tasks.py`：Direct GRPO（Ascend 0..49 完整版）vs SFT-init 对账、598 教师全败池解剖、全库严格自可解性检查及 18,755 剩余 `single` 任务可行性审计
  - `tables/02_direct_vs_sftinit_grpo_full50.json`
  - `tables/02_pool_quality_and_difficulty_comparison.csv`
  - `tables/02_remaining_18755_feasibility_and_solvability.json`
- `scripts/03_harness_v2_cpu_prototype_validation.py`：Harness V2 观测解析器、状态追踪、保守规范化与连点/改选界定的 4,029 题（21,612 详情轮）离线原型验证
  - `tables/03_harness_v2_prototype_validation.json`

### 一键纯 CPU 复现命令
```bash
PY=/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu/bin/python
$PY experiments/results/phase2_preliminary/scripts/01_audit_catalog_tasks_and_exposure.py
$PY experiments/results/phase2_preliminary/scripts/02_deep_audit_unfrozen_and_new_tasks.py
$PY experiments/results/phase2_preliminary/scripts/03_harness_v2_cpu_prototype_validation.py
```
