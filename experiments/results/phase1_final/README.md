# Phase I 最终报告入口（Shopping-Agent-RL · single_persona）

> 状态：**进行中（2026-12-01 快照）**。剩余正式补评暂停（GPU 已交还），审计、分析、诊断已完成第一版，最终数字待补评完成后重生成。
> 任务书：`collab/phase1-closeout/`；持久状态与决策日志：`collab/phase1-closeout/STATUS.md`。

## 1. Executive Summary

**项目状态。** Teacher 采集、冻结、SFT、两条真实多步在线 GRPO（项目级 G=8、K=8、50 updates）、held-out 评测全部跑通。E0 Base、E1 SFT、E3 SFT-init GRPO 已完成 1343 题正式 full-test。还缺的 1302 题是 E2 Direct GRPO 的 801 题，以及 SFT-25% 和 SFT-50% 的剩余题，断点完整，需要重新授权 GPU 后续跑（约 54 卡·小时）。

**最关键的结果（已完整的部分，Rsucc，n=1343，配对 bootstrap 95% CI）。**

| 对比 | 绝对值 | 差值 | 结论 |
|---|---|---|---|
| E0 Base → E1 SFT | 0.1028 → 0.2710 | +16.83pp [14.30, 19.43]，改善 286 / 退化 60，McNemar p≈2e-36 | 显著 |
| E1 SFT → E3 SFT-init GRPO | 0.2710 → 0.2822 | +1.12pp [−0.97, 3.28]，改善 115 / 退化 100，p=0.34 | 未检出差异 |
| E2 Direct GRPO | 506 题部分 0.1107（Ascend） | — | 【待完整结果】 |

同一模型只换 seed，逐题 Rsucc 的翻转率约 16%，n=1343 时同模型配对差的标准差约 1.1–1.3pp。因此 E3 与 E1 的差距和单次采样噪声相当。这只说明本次训练的两个固定模型之间没有检出差异，不能证明跨训练 seed 的稳定性，也不能证明“GRPO 无效”。

**主要可信性风险（均已证实，无 blocker）。**

1. Teacher 实为多模型混合。冻结的 2659 条中，gpt-5.6-sol 1739、grok-4.6 647、gpt-6-astra 271、gpt-6-sol 2，与配置声明的单一模型不符（TA-01）。
2. 空 think 块的渲染在三处不一致：SFT 训练文本、评测生成前缀、GRPO 的追加式 token 流（EA-01/02）。对效果的影响大小未测。
3. TRAIN 环境的商品价格和隐藏的 `price_upper` 没有设种子，训练 reward 含环境噪声（TR-04/EA-03）。TEST 用固定种子，不受影响。
4. 跨设备与跨后端：
   - E2 前 506 题在 Ascend，其余在 sulab NVIDIA；
   - fixed-128 的 E0/E1 在 AutoDL，其余在 sulab；
   - Direct 第 45–50 步在 NPU 数值路径上训练。
5. GRPO 的 400 个调度任务中，322 个属于 SFT 冻结示范任务（CL-12）。
6. 历史评测没有保存 Observation 原文。环境重放已验证可逐字还原（Direct 新数据 427/427 轮），并已对 E0/E1/E3 全量重放：4029/4029 题的终局与逐轮 token 数全部一致，定级为“经验证可重建”，与原始记录分开标注（`replay_full/`）。

**模型行为的主要发现（WP04）。** 是否点开过目标商品，几乎决定了成败：E1 点开过目标的占 46.7%，其中 56% 成功。主要瓶颈如下：

- **B1 目标页上的规格处理**：E1 点开目标后仍失败的 273 题中，262 题与规格有关。
- **B2 到达目标前不探索、不恢复**：SFT 之后看详情页的比例从 54% 降到 3.5%，复刻了 Teacher 的直达路径。全量环境重放显示，这类失败中约 **72%** 的目标已经出现在模型看过的结果页（名次中位数 3），只有约 28% 是没检索到。所以 B2 以**选择失败**为主，不是检索失败。
- **B3 状态跟踪与工具使用不稳**。

两条 GRPO 都没有改变这些失败机制。

**下一阶段最优先的方向（只是建议，本轮不执行）。** 先做三个低成本的辨别实验：

- think 块格式不一致的离线 NLL 测试，单卡约 10 分钟；
- 用重放得到的观察统计目标商品的曝光情况；
- TRAIN 价格固定种子。

然后做第一次 V1→V2：不训练，在 Agent 层加入“规格状态回显 + 动作校验”，在 TRAIN 中划出的 Dev 集上做配对评测。详见 `diagnosis/phase2_proposal.md`。

**未完成。** 正式补评 1302 题、Direct 跨后端合并、分析与诊断按完整数据重跑、最终 Release 打包与发布、学生接收确认。

## 2. 报告与数据索引

| 主题 | 位置 | 内容 |
|---|---|---|
| Final Experiment Report | `analysis/` | 正式 8 指标总表、配对统计、噪声基线、切片、训练与数据量曲线、Q1–Q5、`claims.csv` 证据索引、`regenerate.sh` |
| Engineering Audit | `engineering_audit/` | 架构与数据流、18 条 findings、测试清单、探针 |
| Data Audit · Teacher | `teacher_audit/` | attempts 5997 → genuine 4051 → accepted 2673 → frozen 2659 的流转、泄漏与隔离、子集、成本，16 条 findings |
| Data Audit · Training | `training_audit/` | 两条 GRPO 逐步时间线、跨设备续训连续性、同调度配对、LoRA 漂移、SFT 三档，11 条 findings |
| Data Audit · Evaluation | `eval_audit/` | 可比性矩阵、548 项指标复算、统一逐题长表 `episodes_long.csv.gz`，17 条 findings |
| Replay | `replay_pilot/`、`replay_full/` | 重放方法、逐字一致性验证、E0/E1/E3 全量重放（4029 题全部一致）、逐轮目标曝光派生表 `search_exposure.csv.gz`（不含原文；原文约 84 MB 在 sulab，交付时进 Release） |
| Agent Behavior & Badcase | `diagnosis/` | 能力画像、taxonomy、同题对照、Badcase Bank（3623 条，规则标签全覆盖，LLM 语义审查 60 条，非人工金标准）、业务指标 |
| Phase II Proposal | `diagnosis/phase2_proposal.md` | 优先瓶颈、首个 V1→V2 方案、对照与验收、数据治理（Dev / Hard-case / Fresh Holdout） |
| Asset Handoff | `assets/` | sulab 盘点、Master Artifact Manifest 草稿（96 行）、拆包上传方案、Liger A 探针摘录；接收脚本 `scripts/phase1_final/receive_assets.sh` |

所有生成脚本位于 `scripts/phase1_final/`，只读取已归档数据，可以在不使用 GPU 的情况下重生成表格和图。原始资产见第 4 节。

## 3. 验收门槛（WP05 §6）

| Gate | 状态 | 证据 / 剩余 |
|---|---|---|
| G1 实验执行 | 未完成 | E0/E1/E3 完整；E2、SFT-25/50 剩 1302 题，断点与续跑命令见 STATUS |
| G2 实验可信度 | 部分 | 已完成 run 的身份、覆盖与指标都能从逐题记录复现；E2 的跨后端合并规则已在启动前写定，工具已测试 |
| G3 工程与数据审计 | 第一版完成 | 四项审计均已完成，并经主 Agent 抽查 |
| G4 研究分析 | 初稿 | 待完整数据后重跑 C3–C7 与 full-test 数据量曲线 |
| G5 行为诊断 | 第一版 | 待 E2 带观测的数据与全量重放后更新 |
| G6 下一阶段建议 | 初稿 | 未启动任何 Phase II 开发 |
| G7 可复现交付 | 部分 | 脚本、`regenerate.sh` 与接收脚本已提交 |
| G8 资产发布 | 未开始 | 盘点与方案完成；新 Release 待补评完成后打包 |
| G9 学生接收 | 未开始 | 已发布 73 个附件中，学生自传的 13 个视为已持有，其余待确认 |

## 4. 原始资产位置（摘要）

- 已发布：6 个 GitHub Release，共 73 个附件，约 5.1 GB（`assets/master_artifact_manifest.csv` R001–R073）。
- 老师侧独有、待归档：sulab 上的 T-008 P0 吞吐原始运行（696 MB）、零散日志约 5.3 MB、本轮补评的部分结果（sulab 原件，另有 yb 备份 `/data/ubuntu/hongfei_1/phase1-closeout/sulab-partial-20261201/`，14 个文件 sha256 与原件一致）。
- 无法补回的缺口：
  - 正式 GRPO 的逐轨迹记录，当时没有落盘；
  - Ascend checkpoint-45 至 49；
  - T-011 的 Mac 原始测速目录，在老师 Mac 上，未访问；
  - Teacher 的货币账单。
