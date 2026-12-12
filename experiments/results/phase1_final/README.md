# Phase I 最终报告入口（Shopping-Agent-RL · single_persona）

> 状态：**Phase I 全部实验、分析与学生侧最终接收验收已完成（2026-12-12）**。六个实验的 full-test 均已覆盖 1,343 题并通过本机接收校验（Release `phase1-final-closeout-v1`：包级 4/4、全 5 附件 5/5、逐文件 205/205 PASS），此前遗留的 1,302 条正式评测待办正式关闭。
> 任务书：`collab/phase1-closeout/`；持久状态与决策日志：`collab/phase1-closeout/STATUS.md`。

## 1. Executive Summary

**项目状态。** Teacher 采集、冻结、SFT、两条真实多步在线 GRPO（项目级 G=8、K=8、50 updates）、held-out 评测全部跑通。E0 Base、E1 SFT、E2 Direct GRPO、E3 SFT-init GRPO 以及 SFT-25%、SFT-50% 全部完成 1343 题 full-test。E2 是 mixed-backend 结果：前 506 题在 Ascend 910B4，后 837 题在 sulab RTX 4090 D，按启动补评前写定的规则合并。

**最关键的结果（Rsucc，n=1343，配对 bootstrap 95% CI）。**

| 对比 | 绝对值 | 差值 | 结论 |
|---|---|---|---|
| E0 Base → E1 SFT | 0.1028 → 0.2710 | +16.83pp [14.30, 19.43]，改善 286 / 退化 60，McNemar p≈2e-36 | 显著 |
| E1 SFT → E3 SFT-init GRPO | 0.2710 → 0.2822 | +1.12pp [−0.97, 3.28]，改善 115 / 退化 100，p=0.34 | 未检出差异 |
| E0 Base → E2 Direct GRPO（mixed-backend） | 0.1028 → 0.1072 | +0.45pp [−1.49, 2.38]，改善 93 / 退化 87，p=0.71 | 未检出差异 |
| E2 Direct → E3 SFT-init GRPO | 0.1072 → 0.2822 | +17.50pp [14.97, 20.03]，改善 287 / 退化 52，p≈2e-40 | 显著，但来自 SFT 起点（见下） |
| E0 Base → SFT-25% | 0.1028 → 0.1124 | +0.97pp [−0.97, 2.90]，p=0.38 | 未检出差异 |
| SFT-25% → SFT-50% | 0.1124 → 0.1459 | +3.35pp [1.12, 5.51]，Holm p=0.014 | 显著 |
| SFT-50% → SFT-100% | 0.1459 → 0.2710 | +12.51pp [9.90, 15.12]，p≈1e-20 | 显著 |

两条 GRPO 路线相对各自起点都没有检出收益；两者增益之差 (E3−E1)−(E2−E0) 为 +0.67pp [−2.23, 3.57]。SFT 的收益集中在数据量 50%→100% 这一档，但 update 数同比例变化、训练设备也不同，不能单独归因于数据量。

同一模型只换 seed，逐题 Rsucc 的翻转率约 16%，n=1343 时同模型配对差的标准差约 1.1–1.3pp。因此 E3 与 E1 的差距和单次采样噪声相当。这只说明本次训练的两个固定模型之间没有检出差异，不能证明跨训练 seed 的稳定性，也不能证明“GRPO 无效”。

**主要可信性风险（均已证实，无 blocker）。**

1. Teacher 实为多模型混合。冻结的 2659 条中，gpt-5.6-sol 1739、grok-4.6 647、gpt-6-astra 271、gpt-6-sol 2，与配置声明的单一模型不符（TA-01）。
2. 空 think 块的渲染在三处不一致：SFT 训练文本、评测生成前缀、GRPO 的追加式 token 流（EA-01/02）。对效果的影响大小未测。
3. TRAIN 环境的商品价格和隐藏的 `price_upper` 没有设种子，训练 reward 含环境噪声（TR-04/EA-03）。TEST 用固定种子，不受影响。
4. 跨设备与跨后端：
   - E2 前 506 题在 Ascend，其余在 sulab NVIDIA，两段没有重叠题，后端影响没有单独测过；
   - fixed-128 的 E0/E1 在 AutoDL，其余在 sulab；
   - Direct 第 45–50 步在 NPU 数值路径上训练。
5. GRPO 的 400 个调度任务中，322 个属于 SFT 冻结示范任务（CL-12）。
6. 历史评测没有保存 Observation 原文。环境重放已验证可逐字还原（Direct 新数据 427/427 轮），并已对 E0/E1/E3 全量重放：4029/4029 题的终局与逐轮 token 数全部一致，定级为“经验证可重建”，与原始记录分开标注（`replay_full/`）。

**模型行为的主要发现（WP04）。** 是否点开过目标商品，几乎决定了成败：E1 点开过目标的占 46.7%，其中 56% 成功。主要瓶颈如下：

- **B1 目标页上的规格处理**：E1 点开目标后仍失败的 273 题中，262 题与规格有关。
- **B2 到达目标前不探索、不恢复**：SFT 之后看详情页的比例从 54% 降到 3.5%，复刻了 Teacher 的直达路径。全量环境重放显示，这类失败中约 **72%** 的目标已经出现在模型看过的结果页（名次中位数 3），只有约 28% 是没检索到。E2 后 837 题自带 Observation 原文，直接统计得到 70.6%，结论相同。所以 B2 以**选择失败**为主，不是检索失败。
- **B3 状态跟踪与工具使用不稳**。

两条 GRPO 都没有改变这些失败机制。

**下一阶段最优先的方向（只是建议，本轮不执行）。** 先做三个低成本的辨别实验：

- think 块格式不一致的离线 NLL 测试，单卡约 10 分钟；
- 用重放得到的观察统计目标商品的曝光情况；
- TRAIN 价格固定种子。

然后做第一次 V1→V2：不训练，在 Agent 层加入“规格状态回显 + 动作校验”，在 TRAIN 中划出的 Dev 集上做配对评测。详见 `diagnosis/phase2_proposal.md`。

**未完成与保留限制。** 最终 Release 学生侧接收校验已完成并出具回执（待老师侧据此清理 sulab 暂存副本并关闭 TEST 服务）；E2 的跨后端敏感性抽样（可选，需要 GPU，未安排）；诊断的语义审查仍沿用原 60 条，未追加 E2 新增样本。

## 2. 报告与数据索引

| 主题 | 位置 | 内容 |
|---|---|---|
| Final Experiment Report | `analysis/` | 正式 8 指标总表、配对统计、噪声基线、切片、训练与数据量曲线、Q1–Q5、`claims.csv` 证据索引、`regenerate.sh` |
| Engineering Audit | `engineering_audit/` | 架构与数据流、18 条 findings、测试清单、探针 |
| Data Audit · Teacher | `teacher_audit/` | attempts 5997 → genuine 4051 → accepted 2673 → frozen 2659 的流转、泄漏与隔离、子集、成本，16 条 findings |
| Data Audit · Training | `training_audit/` | 两条 GRPO 逐步时间线、跨设备续训连续性、同调度配对、LoRA 漂移、SFT 三档，11 条 findings |
| Data Audit · Evaluation | `eval_audit/` | 可比性矩阵、628 项指标复算、统一逐题长表 `episodes_long.csv.gz`，17 条 findings |
| Replay | `replay_pilot/`、`replay_full/` | 重放方法、逐字一致性验证、E0/E1/E3 全量重放（4029 题全部一致）、逐轮目标曝光派生表 `search_exposure.csv.gz`（不含原文；原文已在 Release `phase1-closeout-interim-v1`） |
| Agent Behavior & Badcase | `diagnosis/` | 能力画像、taxonomy、同题对照、Badcase Bank（4372 条，规则标签全覆盖，LLM 语义审查 60 条，非人工金标准）、业务指标 |
| Phase II Proposal | `diagnosis/phase2_proposal.md` | 优先瓶颈、首个 V1→V2 方案、对照与验收、数据治理（Dev / Hard-case / Fresh Holdout） |
| Asset Handoff | `assets/` | sulab 盘点、Master Artifact Manifest 草稿（96 行）、拆包上传方案、Liger A 探针摘录；接收脚本 `scripts/phase1_final/receive_assets.sh` |

所有生成脚本位于 `scripts/phase1_final/`，只读取已归档数据，可以在不使用 GPU 的情况下重生成表格和图。原始资产见第 4 节。

## 3. 验收门槛（WP05 §6）

| Gate | 状态 | 证据 / 剩余 |
|---|---|---|
| G1 实验执行 | 完成 | E0/E1/E2/E3、SFT-25/50 各 1343/1343 题 |
| G2 实验可信度 | 完成 | 身份、覆盖、指标都能从逐题记录复现（628 项一致）；E2 按预定规则合并，五条条件均已核对 |
| G3 工程与数据审计 | 完成 | 四项审计，经主 Agent 抽查；新运行已登记并重跑 |
| G4 研究分析 | 完成 | C1–C7、D1 与 full-test 数据量曲线全部算出 |
| G5 行为诊断 | 完成 | 完整数据重跑见 `diagnosis/README.md` §13；语义审查仍为 60 条 |
| G6 下一阶段建议 | 完成 | `diagnosis/phase2_proposal.md`；Phase II 已由学生侧另行推进 |
| G7 可复现交付 | 完成 | 脚本、`regenerate.sh` 与接收脚本 |
| G8 资产发布 | 完成 | `phase1-final-closeout-v1` |
| G9 学生接收 | 完成 | 全部 84/84 个已发布附件已 `RECEIVED_VERIFIED`；`phase1-final-closeout-v1` 本机包级 4/4（全 5 附件 5/5）、逐文件 205/205 PASS（2026-12-12） |

## 4. 原始资产位置（摘要）

- 已发布：见 `assets/master_artifact_manifest.csv`。最终补评数据在 `phase1-final-closeout-v1`，老师侧历史资产与重放原文在 `phase1-closeout-interim-v1`，其余在更早的 6 个 Release。
- 无法补回的缺口：
  - 正式 GRPO 的逐轨迹记录，当时没有落盘；
  - Ascend checkpoint-45 至 49；
  - T-011 的 Mac 原始测速目录，在老师 Mac 上，未访问；
  - Teacher 的货币账单。
