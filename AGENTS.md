# AGENTS.md

所有 AI 助手在本仓库工作前先读本文件。

## 这是什么

基于 ShopSimulator 的 Qwen3-8B 购物智能体研究与工程项目（`single_persona` 场景）。
- **当前唯一活跃主线**：仓库 `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL`，分支 `main`。
- **当前阶段接管入口（Phase II 权威状态）**：[`collab/phase2/STATUS.md`](collab/phase2/STATUS.md)（包含 Harness V2.2 冻结身份、本机 CPU/MLX 环境、模型路径与评测命令）。
- **历史基线与范围文档**：论文范围见 `docs/THESIS_SCOPE_AND_PLAN.md`，原始设计见 `DESIGN.md`，实施流程与决策边界见 `WORKFLOW.md`，Phase I 历史任务单见 `collab/PLAN.md`。

文档、注释用简体中文为主；提交说明沿用现有风格（英文祈使句标题，必要时附简洁说明）。

## 开工前

1. 优先阅读 `collab/phase2/STATUS.md` 并核实 `git status -sb && git log -n 5 --oneline`，严格按项目负责人指派的任务范围工作。
2. 严守决策边界（见 `WORKFLOW.md` §2 与五层数据治理纪律）：
   - 不修改 `[FROZEN]` 条款、`configs/training/eval_formal.yaml`、`configs/spec/project.yaml`、`experiments/datasets/single_persona_budgeted_v1.json` 及已有 Phase I 冻结结果；
   - 不触碰保护测试集 `Milestone-TEST-1343` 与预留 `Fresh Holdout`，不修改 `Dev-SP-256 v1.1` 题面或评分真值；
   - 未经负责人明确授权，不启动远程算力、付费 Teacher API、正式模型训练、Teacher Data V2 生产，不删模型权重/checkpoint/原生实验日志。

## 交回前

```bash
python3 tools/handoff.py --verify   # 测试、冻结合同、记录只追加、产物、密钥、代码增量
```

如涉及 Phase I 协作流程，也可按 `collab/README.md` 规范生成 review 包或追加记录。

## 本机与远端运行环境

- **CPU ShopSimulator + Lucene 测试环境**：`/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python`（配套 OpenJDK 17，完整测试命令见 `README.md` 与 `collab/phase2/STATUS.md`）。若直接用缺少 `torch` 等依赖的解释器运行全量 pytest，`--verify` 会单独统计环境缺失项。
- **本机 Apple GPU MLX 推理环境**（Phase II 本地开发评测，强制 `diagnostic_only=true`）：`/Users/zzy/Desktop/Coding/shop-rl/.venv-mlx-gpu/bin/python`，配置见 `configs/experiments/phase2_dev_mlx_v2_2.yaml`。
- **远端 GPU 环境**（AutoDL / sulab）：训练与正式 BF16 评测，仅在负责人明确授权后使用。
