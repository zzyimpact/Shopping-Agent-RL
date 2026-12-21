# Phase II — Stage A4c 训练剂量校准正式批准执行方案

- **状态**：**APPROVED & FROZEN FOR STAGE A4c EXECUTION**（2026-12-21）
- **机器可读实验合同**：[`experiments/phase2/stage_a4c/A4C_APPROVED_EXPERIMENT_CONTRACT.json`](../../experiments/phase2/stage_a4c/A4C_APPROVED_EXPERIMENT_CONTRACT.json)
- **前置依据**：[`docs/phase2/STAGE_A4B_CONTROLLED_TRAINING_REPORT.md`](STAGE_A4B_CONTROLLED_TRAINING_REPORT.md)（Rev 1.4）与项目负责人 Stage A4c 正式授权。

---

## 1. 授权范围与严禁红线

- **授权执行**：仅在本地 Apple M5 Pro GPU MLX 8-bit（`q_bits=8, group_size=64`）+ 原冻结 Harness V2.2 上，依次对已持久化无损中间 checkpoint **`M1-31`（`E1-A4c-M1-Step031`）** 与 **`M2-30`（`E1-A4c-M2-Step030`）** 各执行 1 轮完整 **Schedule 1（`base_seed=1`, 256 题）** 诊断评测（合计新增 **512 轨**），随后完成 6 模型 Schedule 1 剂量矩阵分析、前 202 题严格同 MLX 后端子集分析、Stage A4b 有限口径勘误、权威研究报告及双 ZIP 交付，严格停止于 **Stage A4c Review Gate**。
- **严格禁止**：新增任何训练（SFT/GRPO 等）；新增 Teacher/学生采样；执行 Schedule 2；评测其他中间 checkpoint；修改 Harness V2.2 或实施 V2.3 防环补丁；启动 Colab GPU 或远程付费推理；接触 `Milestone-TEST-1343` 或 `Fresh Holdout`；按 M1-31 成绩决定是否执行 M2-30；单凭单种子成绩锁定 `theta_A`。

---

## 2. 已验真中间 Checkpoint 溯源与精确训练剂量

| 核验项 | **`M1-31` (`E1-A4c-M1-Step031`)** | **`M2-30` (`E1-A4c-M2-Step030`)** |
| :--- | :--- | :--- |
| 源无损训练 Run ID | `a4b_m1_formal_l4_lossless_v2` | `a4b_m2_formal_l4_lossless_v2` |
| 训练数据视图 | `View-A4b-Primary-rev1` (`248` 题) | `View3-A4a-rev1` (`119` 题) |
| HF 持久化目录 & Commit | `stage_a4b/m1_formal_v2/checkpoints/step_031` (`65a9bb81b6`) | `stage_a4b/m2_formal_v2/checkpoints/step_030` (`6bba582375`) |
| 实测完整 Adapter SHA-256 | `f63efa7f96077484d298b1a2828662cfa8223e645c056335f54f986608d634f5` | `1d2c9abcc4ce1e0aa3fea3a3e75dfd5c1e8982b24aa3b6cc398cb8ebdd8a3c20` *(勘正 Rev 1.4 笔误 `598c4435...`)* |
| 完成 Epoch / Optimizer Steps | `1.0` Epoch / **`31`** 步（原计划 93 步的 `33.33%`） | `2.0` Epochs / **`30`** 步（原计划 93 步的 `32.26%`） |
| 累计样本 / 监督 Token / 输入 Token | `248` / `98,022` / `1,317,159` | `238` / `86,442` / `1,111,772` |
| 截至步实际 LR / 累计 LR 占比 | `1.432e-5` / `0.0004861` (`52.27%` of 93-step sum) | `1.455e-5` / `0.0004718` (`50.73%` of 93-step sum) |
| 相对冻结 E1 LoRA 位移 `‖ΔW‖₂` | **`0.784804`** (`61.4%` of M1-Final `1.278`; `2.24×` A4a `0.350`) | **`0.764669`** (`59.0%` of M2-Final `1.296`; `2.18×` A4a `0.350`) |
| 本地 MLX 8-bit (`gs=64`) Shard-1 SHA | `06b42a444a9c94d2...`（已验真异于 E1 & M1-Final，加载冒烟通过） | `32c9e392b0af7fc3...`（已验真异于 E1 & M2-Final，加载冒烟通过） |

> **关键解释边界**：`M1-31` 与 `M2-30` 是 93 步线性 LR 调度中的中间检查点（截断处 LR 仍高达 `1.43e-5–1.45e-5`，已吸收 ~51%–52% 累计学习率与 ~60% 参数位移），**不等同于**独立完成完整低 LR 线性衰减至 0 的 30 步短训练。

---

## 3. 强制本地 GPU 散热与间歇休息执行规范（WP-A4c.3）

- 在 [`src/training/eval.py`](../../src/training/eval.py) 与 [`scripts/eval_policy.py`](../../scripts/eval_policy.py) 中以零副作用、可选参数形式实现 `--thermal-rest-interval-s 1800 --thermal-rest-duration-s 300`（不传参时 `run_manifest.json` 与所有既有行为 100% 不变，专项单测 `tests/phase2/test_stage_a4c_thermal_rest.py` 已通过）。
- **触发机制**：仅在一条完整 Episode 结束且 `episodes.jsonl` / `turns.jsonl` / `summary.json` 完整落盘后检查单调时钟；距上次休息连续活跃达到 `1800s`（~30 分钟）且尚未到达第 256 题时，调用 `mx.clear_cache()`、非侵入式采集 `pmset -g therm` 快照、写入 `eval/thermal_rest_log.jsonl`，静默休息 `300s`（5 分钟，期间严禁启动任何 GPU 任务），随后无缝继续下一题。
- **串行执行**：严格先完成 `M1-31`（256 题），再执行 `M2-30`（256 题），同一时间仅运行 1 个本地 GPU 推理进程，最终报告将有效 GPU 评测耗时与散热休息耗时分别统计。
