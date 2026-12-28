# Phase II Engineering — 跨会话协作入口

本目录是 **Shopping-Agent-RL Phase II（Data-centric & Evaluation-driven Agent Engineering）** 的正式工程协作与持久化交接入口。自 2026-12-10 主线整理完成起，Phase II 全部已认可成果（数据治理、`Dev-SP-256 v1.1`、Evaluation V2、本地 Apple GPU MLX 推理与 **Harness V2.2**）已合入唯一活跃主线 **`main`**，不再保留多 worktree 并行状态。

## 1. 当前工作区与分支

- **唯一活跃项目目录**：`/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL`
- **唯一活跃主线分支**：`main`
- **当前阶段**：**Harness V2.2 Frozen — Ready for Full `Dev-SP-256 v1.1` Evaluation (E0 Base & E1 SFT)**
- **权威状态与运行入口**：见 [`STATUS.md`](STATUS.md)（每次里程碑变更同步更新）

## 2. 核心文档导航

| 文档 | 定位 |
| --- | --- |
| [`STATUS.md`](STATUS.md) | 当前权威工程状态、Harness V2.2 身份、本地 E0/E1 评测启动命令与验证基线 |
| [`FULLTEST_V22_EVAL_HANDOFF.md`](FULLTEST_V22_EVAL_HANDOFF.md) | **老师侧 GPU Agent 任务交接单**：Harness V2.2 + ShopSimulator V2 协议下 `A4d-Step31` / `E1` / `E0` 的 `Milestone-TEST-1343` 全量评测与 GitHub Release 交付规范（配套 `configs/experiments/phase2_test_cuda_v2_2.yaml`） |
| [`docs/phase2/README.md`](../../docs/phase2/README.md) | Phase II 全部工程规范与研究报告索引 |
| [`docs/phase2/WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md`](../../docs/phase2/WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md) | WP6 真实模型研究报告与 Teacher Data V2 前置建议（V2.1 归档） |
| [`docs/phase2/WP6_INTEGRATION_AND_INFERENCE_REPORT.md`](../../docs/phase2/WP6_INTEGRATION_AND_INFERENCE_REPORT.md) | WP6 集成收尾、Overlay 接入与 Apple GPU MLX 推理准入报告 |
| [`docs/phase2/WP6_BEHAVIORAL_CASEBOOK.md`](../../docs/phase2/WP6_BEHAVIORAL_CASEBOOK.md) | WP6 10 组真实模型交互轨迹案例集 |
| [`docs/phase2/HARNESS_V2_IMPLEMENTATION_AND_VALIDATION_REPORT.md`](../../docs/phase2/HARNESS_V2_IMPLEMENTATION_AND_VALIDATION_REPORT.md) | Harness V2 模块设计与机制验证报告 |
| [`docs/phase2/TASK_PRODUCTION_SPEC_V2.md`](../../docs/phase2/TASK_PRODUCTION_SPEC_V2.md) | `single → single_persona` 任务生产规范与盲审标准 V2 |

## 3. 历史只读基线与归档索引

- **历史并行子状态文档（已归档，不再作为活跃入口）**：[`STAGE_0B_DATA_STATUS.md`](STAGE_0B_DATA_STATUS.md) · [`STATUS_STAGE1A_HARNESS.md`](STATUS_STAGE1A_HARNESS.md)
- **WP6 V2.1 冻结标签**：`phase2-wp6-v2.1`（`fd79f4d`）；未采用的 Stage 0B Version A 归档标签：`archive/phase2-stage0b-version-a`（`65e6142`）
- **Phase II 前置调研（只读参考）**：`experiments/results/phase2_preliminary/`
- **Phase I 技术复盘与最终审计（只读参考）**：`experiments/results/phase1_retrospective/` · `experiments/results/phase1_final/`
- **Phase I 冻结合同**：`configs/training/eval_formal.yaml`、`configs/spec/project.yaml`、`experiments/datasets/single_persona_budgeted_v1.json`、`experiments/deviations.md`（追加只读）— **严禁破坏或覆盖**。

## 4. 新会话无上下文恢复步骤

1. 阅读根 [`AGENTS.md`](../../AGENTS.md) 与 [`STATUS.md`](STATUS.md)。
2. 在 `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL` 检查 git 状态：`git status -sb && git log -n 5 --oneline`。
3. 按 `STATUS.md` 第 2 节提供的已验证命令启动本地环境服务与评测，并严守数据隔离与预算边界。
4. 提交前运行 `python3 tools/handoff.py --verify` 核验冻结合同、测试回归、密钥与产物卫生。
