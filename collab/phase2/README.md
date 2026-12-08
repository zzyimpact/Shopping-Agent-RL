# Phase II Engineering — 跨会话协作入口

本目录是 **Shopping-Agent-RL Phase II（Data-centric & Evaluation-driven Agent Engineering）** 的正式工程协作与持久化交接入口。它承接 `collab/phase2-preliminary/` 的前置调研结论，与 Phase I 冻结合同及历史研究分支（`collab/phase1-closeout/`、`collab/phase1-retrospective/`、`collab/phase2-preliminary/`）严格解耦，不覆盖任何历史产物。

## 1. 当前工作区与分支

- **主工程 Worktree**：`/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase2`
- **当前分支**：`phase2/stage0a-pilot-and-eval-foundation`（基于 `origin/research/phase2-preliminary-investigation@f0e80b1` 切出）
- **当前阶段**：**Stage 0A — Dataset Production Pilot & Evaluation Foundation**
- **状态追踪与交接单**：见 [`STATUS.md`](STATUS.md)（每次里程碑变更同步更新）

## 2. 核心文档导航

| 文档 | 定位 |
| --- | --- |
| [`docs/phase2/README.md`](../../docs/phase2/README.md) | Phase II 总体文档索引与文档维护纪律 |
| [`docs/phase2/PHASE2_ROADMAP.md`](../../docs/phase2/PHASE2_ROADMAP.md) | Phase II 总体定位、已确认项目决策、阶段路线与资源原则 |
| [`docs/phase2/STAGE_0A_MISSION.md`](../../docs/phase2/STAGE_0A_MISSION.md) | Stage 0A 工作包、权限与停止边界 |
| [`docs/phase2/DATASET_GOVERNANCE_AND_TASK_PRODUCTION.md`](../../docs/phase2/DATASET_GOVERNANCE_AND_TASK_PRODUCTION.md) | 数据治理规则、五层题集隔离边界与 `single → single_persona` 任务构造原则 |
| [`docs/phase2/EVALUATION_AND_HARNESS_GUIDANCE.md`](../../docs/phase2/EVALUATION_AND_HARNESS_GUIDANCE.md) | Evaluation V2 观测与分析基础原则、Harness V2 已认可五模块方向（Stage 1） |

## 3. 历史前置研究与只读基线（定位线索）

- **Phase II 前置调研（只读参考）**：`experiments/results/phase2_preliminary/`（`EVALUATION_AND_DATASET_GOVERNANCE.md`、`HARNESS_V2_PRELIMINARY_DESIGN.md`、3 个 CPU 审计脚本与 9 张派生表）
- **Phase I 技术复盘（只读参考）**：`experiments/results/phase1_retrospective/`（`REPORT.md`、`CASEBOOK.md`、`IMPROVEMENT_BACKLOG.md`、`EVIDENCE_AND_ASSET_INDEX.md`）
- **Phase I 最终审计与资产索引**：`experiments/results/phase1_final/`、`collab/HANDOFF.md`、`../phase1-assets-intake/LOCAL_ASSET_RECEIPT_MANIFEST.csv`
- **Phase I 冻结合同**：`configs/training/eval_formal.yaml`、`configs/spec/project.yaml`、`experiments/datasets/single_persona_budgeted_v1.json`、`experiments/deviations.md`（追加只读）— **严禁破坏或覆盖**。

## 4. 新会话无上下文恢复步骤

1. 阅读本文件与 [`STATUS.md`](STATUS.md)。
2. 检查最新 git 状态：`git status -sb && git log -n 5 --oneline`。
3. 如处于 Stage 0A 审阅等待期，先确认项目负责人对 30 题试点的审阅结论，再决定是否启动 Stage 0B（Dev-SP-256 扩产与冻结）或 Stage 1（Harness V2）。
4. 任何提交前运行 `python3 tools/handoff.py --verify --base origin/research/phase2-preliminary-investigation` 核验冻结合同、测试回归与产物卫生。
