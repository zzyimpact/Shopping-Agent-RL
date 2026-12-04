# Phase I Retrospective & Phase II Strategy — Persistent Research State

## 1. Snapshot & Environment

| Field | Value |
| --- | --- |
| Last updated | 2026-12-04 11:52 CST (+08:00) |
| Worktree | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-retrospective` |
| Git branch | `research/phase1-retrospective-phase2-strategy` (branched from `origin/main@9bfe55c`) |
| Base commit | `9bfe55c` (`Record student receipt for all 79 release assets and clean staging (T-013)`) |
| CPU Python venv | `/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu/bin/python` |
| Local asset status | **7/7 GitHub Releases (79/79 assets) locally verified** — including `phase1-closeout-interim-v1` (`replay_E{0,1,3}.jsonl` 4029 full observation replays, `badcase_bank.jsonl` 3623 rows, `pair_sets.csv`, `teacher_profile.csv`, `direct-grpo-from506-partial36` 36 tasks / 427 raw `policy_observation` turns, and `t008-p0-throughput` 117 files) |

## 2. Important Delta vs Initial Prompt Assumptions

在启动勘察中已确认一项对本轮研究极为有利的事实更新：
- 用户任务书起草于 `6dcf440` 阶段，当时认为 4029 题重放原文（`replay_E{0,1,3}.jsonl`）、`badcase_bank.jsonl`、`pair_sets.csv`、`teacher_profile.csv` 以及 Direct NVIDIA `[506,542)` 的 36 题原始观测尚未发布或接收；
- 实际上在 `2026-12-04 10:17–10:54 CST`（`9bfe55c`），阶段性 Release `phase1-closeout-interim-v1` 已完成发布、本机下载及 206/206 成员文件 SHA-256 校验（见 `/Users/zzy/Desktop/Coding/shop-rl/phase1-assets-intake/LOCAL_INTERIM_HANDOFF.md`）；
- 因此，**本轮研究无需向老师额外申请补发重放原文或诊断大表**，可以直接在本机对全部 4029 题验证重放 Observation 原文、Direct GRPO 全部已完成 542 题（Ascend 506 + NVIDIA 36 带原生观测）、以及全部原始 Teacher 尝试数据开展深层文本级实证分析。
- 真正尚未存在的实验数据仅为待 GPU 再授权续跑的 **1302 道未完成评测题**（Direct `[542,1343)` 801 题、SFT-25% 缺口 364 题、SFT-50% `[1206,1343)` 137 题）以及正式 GRPO 训练期间未落盘的逐轨迹生成文本。

## 3. Research Modules & Progress

| ID | Module | Status | Key Focus & Deliverables |
| --- | --- | --- | --- |
| RM-00 | 独立工作区、CPU 分析环境与接管脚手架 | DONE | Worktree 创建、目录隔离、本地 79 项资产核实 |
| RM-01 | 已有成果继承与核心代码端到端复盘 | IN_PROGRESS | 消化老师 `phase1_final` 四项审计+初稿、本地 `t004` 历史行为报告、端到端系统代码与 `ShopSimulator` 计分机制 |
| RM-02 | 关键结论独立复核与最新阶段数据（Direct 542 等）整合 | TODO | 整合 Direct `[0,506)+[506,542)` 542 题同题配对、SFT 剂量与步数混杂核查、think 块格式差异、TRAIN 价格未设种子噪声核查、GRPO 322/400 重叠效应检验 |
| RM-03 | B1/B2 失败机制深层拆解与商品目录/观测级归因 | TODO | 结合 `replay_E{0,1,3}.jsonl` 观测原文与商品库，检验老师“72% 属于候选比较失败”与“P1 规格校验提案”的真实适用边界与收益上限 |
| RM-04 | Teacher 5997 条全量数据资产挖掘与学生能力映射 | TODO | 分析 5997 attempts → 2659 frozen 的生存偏差、同质化直达路径对学生探索退化的因果链，以及现存失败-重试对、长轨迹的可复用价值 |
| RM-05 | 非线性过程能力画像、逐题翻转矩阵与真实轨迹案例库 | TODO | 构建可复用的阶段条件能力画像、`CASEBOOK.md`（典型改善、退化、B1/B2 细类、反例、评测器语义张力案例） |
| RM-06 | 核心主报告、结构化改进库与 V1→V2 路线图及治理 | TODO | 撰写 `REPORT.md`、`IMPROVEMENT_BACKLOG.md`、`PHASE2_ROADMAP_AND_GOVERNANCE.md`、`EVIDENCE_AND_ASSET_INDEX.md` |
| RM-07 | 合规校验、Git 里程碑提交推送与最终汇报 | TODO | 验证无回归/无冻结修改/无敏感词，推送远程分支并输出总结 |

## 4. Key Local Data Paths Map (Read-Only Inputs)

- **Phase I 老师审计与初稿派生表**：`/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-retrospective/experiments/results/phase1_final/`
- **4029 题验证重放原文 (`replay_E{0,1,3}.jsonl`)**：`/Users/zzy/Desktop/Coding/shop-rl/phase1-assets-intake/phase1-closeout-interim-v1/x/replay-full-and-pilot/replay-pilot-20261201/full/`
- **诊断三大表 (`badcase_bank.jsonl`, `pair_sets.csv`, `teacher_profile.csv`)**：`/Users/zzy/Desktop/Coding/shop-rl/phase1-assets-intake/phase1-closeout-interim-v1/x/phase1-final-diagnosis-large-tables/experiments/results/phase1_final/diagnosis/`
- **Direct GRPO NVIDIA `[506,542)` 36 题原生观测快照**：`/Users/zzy/Desktop/Coding/shop-rl/phase1-assets-intake/phase1-closeout-interim-v1/x/direct-grpo-from506-partial36/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-grpo-direct-final-full-single_persona-seed1-from506/`
- **Direct GRPO Ascend `[0,506)` 506 题评测与训练记录**：`/Users/zzy/Desktop/Coding/shop-rl/direct-grpo-ascend-20261126/`
- **Teacher 原始采集与冻结数据集**：`/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/data/{teacher_raw,sft_frozen,teacher_profile}/`
- **ShopSimulator 上游环境与商品库**：`/Users/zzy/Desktop/Coding/shop-rl/ShopSimulator-main/`
- **历史本地分析草稿（只读参考）**：`/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-analysis/experiments/results/t004_full_test/`
