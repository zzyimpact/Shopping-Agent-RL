# AGENTS.md

所有 AI 助手（Claude、Codex、Qwen/Qoder）在本仓库工作前先读本文件。

## 这是什么

基于 ShopSimulator 的 Qwen3-8B 购物智能体训练与评估系统（本科毕业论文项目）。毕业论文范围以
`docs/THESIS_SCOPE_AND_PLAN.md` 为准：single_persona 场景，E0 基础模型与 E1 SFT 必做，GRPO 视条件而定。
`DESIGN.md` 是原始的论文复现设计，`WORKFLOW.md` 是实施流程与决策边界。

文档、注释用简体中文为主；提交说明沿用现有风格（英文祈使句标题，必要时中文正文），写明任务号。

## 开工前

1. 读 `collab/PLAN.md`，只做学生指派给你的任务，严格按任务合同（Goal / Allowed / Must reuse / Forbidden / Acceptance）的边界做。
2. 合同外的问题写进自己的 `collab/NOTES-<名字>.md` 或 PLAN 的“待拍板”，不顺手改。
3. 决策边界见 `WORKFLOW.md` §2：不改 `[FROZEN]`，不缩规模参数，不启动正式 SFT/GRPO 或付费采集，不删 checkpoint，不重建冻结数据集。

## 交回前

```bash
python3 tools/handoff.py --verify                                  # 测试、冻结合同、记录只追加、产物、密钥、代码增量
python3 tools/handoff.py --from <我> --to <复核方> --base origin/main  # 生成 collab/review-input.md
```

在 `collab/HANDOFF.md` 按汇报格式追加一条，附真实的 `--verify` 输出。协作细节与红线见 `collab/README.md`。

## 运行环境

- 测试：`PYTHONPATH=src python3 -m pytest -q`。本机缺 torch 等依赖时，相关用例会因 `No module named ...` 失败，`--verify` 单独计数、不算回归。
- AutoDL（RTX PRO 6000 96 GB）：训练与正式评测，路径见 `configs/runtime/remote.yaml`；昂贵操作由学生触发。
- sulab（4 × RTX 4090 D 48 GB，共用）：只跑评测，设置见 `docs/THESIS_SCOPE_AND_PLAN.md` 第 6 节；遵守 `collab/README.md` 红线 9。
