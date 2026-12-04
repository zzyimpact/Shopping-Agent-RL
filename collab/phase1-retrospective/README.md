# Phase I Technical Retrospective & Phase II Engineering Strategy — 研究工作区与接管指南

## 1. 任务定位与边界

本目录服务于 `Shopping-Agent-RL` 项目的跨对话深度研究任务：**Phase I Technical Retrospective & Phase II Engineering Strategy**（第一阶段技术复盘与第二阶段工程策略研究）。

- **性质界定**：
  1. 本任务**不是**本科毕业论文写作，也**不是** Phase I 正式结项验收（Phase I 尚余 1302 道模型—任务评测待老师 GPU 再授权后补齐，见 `collab/phase1-closeout/STATUS.md`）；
  2. 本任务**不启动** Phase II 正式功能开发，也不触发任何远程/本地 GPU/NPU/MPS 训练、推理或付费 API 调用；
  3. 本任务以当前代码（基线 `origin/main@9bfe55c`）与本机已完整接收并经 SHA-256 校验的 7 个 GitHub Release（共 79 个附件，含 4029 题验证重放原文与 Direct `[506,542)` 36 题原始观测快照）作为 **V1 阶段性工程基线**，通过实证复盘、跨源数据分析与行为归因，回答核心工程问题：
     > **基于目前已构建的系统、训练得到的模型和积累的真实数据，下一步最值得做什么、为什么，以及如何严格证明改进有效？**

## 2. 独立工作区与 Git 策略

为保护现有全部工作区及未提交成果，本轮研究在独立 Git worktree 与专用分支上进行：

- **专用 Worktree**：`/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-retrospective`
- **专用分支**：`research/phase1-retrospective-phase2-strategy`（基于 `origin/main@9bfe55c` 切出，定期按里程碑推送到 `origin/research/phase1-retrospective-phase2-strategy`）
- **本机轻量 CPU 分析环境**（不入库）：`/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu`（Python 3.14 + `numpy`, `pandas`, `scipy`, `matplotlib`, `pyyaml`, `pytest`）
- **受保护的既有工作区（只读参考，不修改）**：
  - `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase1-interim`（干净接收快照 `phase1-interim-intake`）
  - `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-analysis`（含 T-004 历史本地分析草稿，只读继承）
  - `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL`、`Shopping-Agent-RL-handoff`、`Shopping-Agent-RL-intake`

## 3. 目录与产物结构

所有本轮新增研究文档、统计脚本、派生数据、图表、案例集与改进候选库统一存放于：

- **协作与跨会话状态入口**：`collab/phase1-retrospective/`
  - `README.md`：本说明文件（定位、边界、目录与接管规范）
  - `STATUS.md`：实时研究进度、数据快照映射、关键假设验证状态与无上下文接管指令
- **研究成果与可复用资产目录**：`experiments/results/phase1_retrospective/`
  - `README.md`：研究成果导航与快速索引
  - `REPORT.md`：**核心主报告**（Phase I 技术复盘与 Phase II 工程策略）
  - `CASEBOOK.md`：真实多步轨迹与跨模型同题正反例深度案例集（严格标注原始记录 vs `replay-derived` 边界）
  - `IMPROVEMENT_BACKLOG.md`：结构化工程问题与改进候选库（含证据、影响面、根因置信度、成本、优先级与验收指标）
  - `PHASE2_ROADMAP_AND_GOVERNANCE.md`：V1→V2 迭代路线图与数据集防泄漏治理方案（Dev / Regression / Fresh Holdout）
  - `EVIDENCE_AND_ASSET_INDEX.md`：老师已有成果继承索引、本机数据路径映射与待 1302 题补齐后自动刷新的结论清单
  - `scripts/`：纯 CPU 可复现研究分析与绘图脚本（与 `src/`、`scripts/` 正式训练评测代码物理隔离，避免污染生产代码及触发冻结合同误报）
  - `tables/`：新增跨源交叉统计表、过程能力画像表、B1/B2 细粒度归因表、Direct 542 题配对表等（CSV/JSON）
  - `figures/`：新增诊断与工程决策图表（PNG）

## 4. 合规与红线遵守

1. **绝不触碰冻结合同**：不修改 `DESIGN.md`、`configs/`、`src/`、`scripts/`、`experiments/deviations.md`、`experiments/datasets/`，不使用 `--ack-frozen`。
2. **数据身份透明**：严格区分（a）运行时直接记录的原始数据、（b）4029 题经逐轮 token 与终局一致性验证的 `replay-derived` 重放数据、（c）派生统计指标与（d）研究者解释。
3. **部分评测严谨标注**：E2 Direct GRPO（542/1343，含 Ascend `[0,506)` + NVIDIA `[506,542)`）、SFT-25%（979/1343）、SFT-50%（1206/1343）一律保留精确样本量、区间与后端信息，采用同 `task_id` 配对子集与敏感性分析，绝不伪装为已完成 full-test。
4. **不入库红线**：原始大模型权重、SQLite、运行目录、大型原始 JSONL 不提交进 Git；提交前运行仓库合规检查确认零测试回归、零密钥误写、零大文件混入。

## 5. 无上下文 Agent 接管流程

若后续由全新会话的 Agent 接手，请按以下顺序在 3 分钟内恢复完整上下文：

1. 阅读 `collab/phase1-retrospective/STATUS.md` 查看已完成模块、当前分支最新 commit、关键实证发现及下一步待办；
2. 阅读 `/Users/zzy/Desktop/Coding/shop-rl/phase1-assets-intake/LOCAL_INTERIM_HANDOFF.md` 了解本机 79 个已校验 Release 附件的存放路径；
3. 阅读 `experiments/results/phase1_retrospective/README.md` 查看已生成的表格、脚本与报告章节状态。
