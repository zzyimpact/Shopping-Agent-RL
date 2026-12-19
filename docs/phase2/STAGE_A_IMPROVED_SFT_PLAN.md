# Phase II Stage A：改进型监督微调（Improved SFT）正式研究规划（Rev 1.4）

> **文档状态与修订说明**：
> - **Rev 1.0**（Stage A0）：经项目负责人与讨论助手审阅修订后正式落档，确立 Phase II Stage A（A1–A5）总体路线与资源边界。
> - **Rev 1.1**（Stage A2）：同步 Stage A1 审阅修订（[`STAGE_A1_REVIEW_AMENDMENTS.md`](STAGE_A1_REVIEW_AMENDMENTS.md)）与 Stage A2 工程建设及真实试点结论（[`STAGE_A2_RESEARCH_REPORT.md`](STAGE_A2_RESEARCH_REPORT.md)）。
> - **Rev 1.2**（Stage A3.0 收尾修订）：记录 **Stage A3.0 Quality & Engineering Patch** 完成（[`STAGE_A3_0_QUALITY_PATCH_REPORT.md`](STAGE_A3_0_QUALITY_PATCH_REPORT.md)、[`TEACHER_SEMANTIC_QUALITY_SPEC.md`](TEACHER_SEMANTIC_QUALITY_SPEC.md)、[`A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md`](A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md)）。
> - **Rev 1.3**（Stage A4a 收尾修订）：同步记录 **Stage A3.1-Prep / Stage A3.1 首批受控生产** 与 **Stage A4a 受控训练与双种子诊断评测**（[`STAGE_A4A_CONTROLLED_TRAINING_REPORT.md`](STAGE_A4A_CONTROLLED_TRAINING_REPORT.md)）完成，明确长期评测资源约束。
> - **Rev 1.4**（Stage A3.2 收尾修订）：同步记录 **Stage A3.2 定向纠偏数据扩量与 A4b 视图准备** 完成（[`STAGE_A3_2_APPROVED_PRODUCTION_PLAN.md`](STAGE_A3_2_APPROVED_PRODUCTION_PLAN.md)、[`STAGE_A3_2_PRODUCTION_REPORT.md`](STAGE_A3_2_PRODUCTION_REPORT.md)）：完成 `450` 题 E1 学生 rollout、`130` 例互斥主 Teacher 生产（`109` 合格：`B=48, A=31, G=16, C=14`）、`30→20` 稀缺历史锚定、全量 `149` 路子代理零越界隔离核验，建成 **`View-A4b-Primary`（`248` 独立题 / `990` 监督轮 / `98,221` 监督 Token）** 与精确 93-step A4b 合同草案。现严格停驻于 **Stage A3.2 Review Gate**，待负责人裁决进入 Stage A4b 受控训练（`M1` + `M2`，`M3` 条件延后）。不覆盖 Phase I 冻结合同与 Harness V2.2 冻结基线。
>
> **证据分层约定**：本文档严格区分四类信息——**[已确认决策]**、**[已有实验证据]**、**[机制假说]** 与 **[待验证问题]**，防止将未证实的推测当作既定结论。

---

## 一、已确认的 Phase II 技术路线与阶段边界

### 1.1 路线拓扑：研究推进顺序 vs Checkpoint 继承树

**[已确认决策]** Phase II 的总体技术路线保持如下：

- **Stage A：Improved SFT**（必选，**当前已完成 Stage A1–A3.1、Stage A4a 及 Stage A3.2 定向扩量与 `View-A4b-Primary` 准备，严格停驻于 Stage A3.2 Review Gate，待裁决进入 Stage A4b 受控训练**）
- **Stage B：Self-Distillation**（探索）
- **Stage C：Preference Optimization**（探索）
- **Stage D：Modern Multi-turn Agentic RL**（必选）

同时确认以下硬性路线约束：
1. **分支演进，不强制串行继承所有 Checkpoint**：Stage B 与 Stage C 围绕 Stage A 产出的公共基座 $\theta_A$ 分支开展研究与评测，最终依据真实收益与探索空间保持情况决定哪些成果进入 Stage D，而非默认 `A → B → C → D` 四层串行叠训。
2. **不采用外部 Teacher OPD**（跨模型 Logits 蒸馏），但允许使用外部 Teacher（订阅 Agent 为主力，辅以授权商业 API）生产监督数据。
3. **暂不考虑 Context / Skill Learning** 与跨会话长期记忆机制。
4. **不再重新开展 Phase I 大规模审计**：仅当遗留实验细节实质影响当前判断时，才做定向核查。

```text
研究推进顺序：  Stage A (必选) ──► Stage B (探索) ──► Stage C (探索) ──► Stage D (必选)

权重演化拓扑：  E0 / E1 ──► θ_A (干净的 V2.2 Improved SFT 公共基座)
                              ├──► [分支 B] θ_AB (探索自蒸馏对失败反馈的内化收益)
                              ├──► [分支 C] θ_AC (探索偏好学习对关键分叉决策的修正收益)
                              └──► [主干 / 择优合流] ──► Stage D: θ_D (Modern Multi-turn Agentic RL)
```

### 1.2 四个阶段的能力定位

| 阶段 | 定位 | 核心负责解决的问题 | 不强求其解决的问题 |
| --- | --- | --- | --- |
| **Stage A：Improved SFT** | 协议对齐 + 行为支撑集构建（必选） | 对齐 Harness V2.2 观测（`[商品状态]`、`[价格参考]`、M4 软恢复）；建立“基于可见证据核验、不符时回退、查询语义改写、多规格/跳价冷静判断、有界查子页”的条件行为先验；守住动作合法率与完成效率。 | 部分可观测条件下的最优多步探索—利用边界精确权衡。 |
| **Stage B：Self-Distillation** | 过程反馈内化探索（探索） | 检验在不引入外部 Teacher Logits 的前提下，能否利用 ShopSim 可验证错因反馈激发 8B 上下文纠错能力。 | 超出 8B 上下文理解上限的知识盲区。 |
| **Stage C：Preference Optimization** | 关键决策分叉对比抑制（探索） | 在共享合法决策上下文的分叉点上，通过锚定参考策略 $\pi_{\text{ref}}$ 的序列级对比显式压低顽固错误决策的相对对数似然。 | 长程多步信用分配或替代真实环境动态状态覆盖。 |
| **Stage D：Modern Multi-turn RL** | 序贯价值与边界校准（必选） | 在真实多步环境交互中校准探索—利用边界、消除模仿学习表面节律偏置，并通过组级/步级信用分配强化终局有效决策。 | 从零发明在有限采样下支撑集概率极低的复杂语义行为模式。 |

### 1.3 已有实验证据 vs 机制假说（A0 审阅校准）

- **[已有实验证据]**（来源：[V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md](V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md) 与 [GOVERNANCE_AND_ISOLATION_REPORT.md](../../experiments/phase2/governance/GOVERNANCE_AND_ISOLATION_REPORT.md)）：
  - 在 Harness V2.2 全量 `Dev-SP-256 v1.1`（MLX 8-bit 本地开发基线，512 条轨迹）上，E1 SFT 以 `60.55% (155/256)` 显著优于 E0 Base 的 `51.56% (132/256)`（`+8.98 pp`，McNemar `p = 0.0140`），且耗时减半（`-49.2%`）、步数 `-37.4%`、无效终止均为 `0.39%`。
  - 两者目标到达率近乎相等（`E0 69.92% vs E1 70.70%`），共同完成交集（`n=199`）成功率近乎打平（`E1 64.32% vs E0 63.32%`），但失败模式非对称：E0 主要败于子页查验死循环（`29/40` 例 `max_steps`）与到达目标后放弃（`17` 题）；E1 主要败于买错商品（`66/256`，占其全部失败的 `65.3%`、占仅 E0 胜的 `58.6%`），且多品对比率（`9.4% vs 16.0%`）与错首品回退率（`26.9% vs 45.1%`）更低。
  - 治理注册表 `phase2-task-governance-v2.1` 覆盖全库 `23,421` 题，隔离校验 `violation_count = 0`；其中 `train_pool_v2_official_sp = 3,222` 题（`2,659` 进过 Phase I 冻结 SFT + `563` 未进冻结 SFT），`train_pool_v2_single_unallocated = 17,873` 题（另保留 `45` 道 Dev 拒题）。
- **[机制假说（不得当作已证事实，留待后续实证）]**：
  - `E0 Base 重训` 是否一定优于 `E1 SFT 续训`；
  - Phase I 的 `4 epochs` 是否是 E1 行为窄化的唯一或主要原因（数据分布本身已极度偏向 4 步直达）；
  - Phase I 的 LoRA 配置（`r=8, q/k/v/o_proj`）是否构成表达瓶颈；
  - `Action-only`、紧凑结构化 `Thought` 或详尽自然 `Thought` 哪种监督格式最适合 8B 模型泛化；
  - SFT 交叉熵本身会对同一位置的非目标词按预测概率 $p_\theta(v \mid h_t)$ 产生负梯度抑制，DPO 的核心差异在于锚定 $\pi_{\text{ref}}$ 对完整多 token 序列做显式对比，而非“SFT 没有负梯度”。

---

## 二、资源授权矩阵与 Stage A1 执行边界

**[已确认决策]** 项目负责人已就 A0 草案 F 部分的四项资源问题作出正式授权：

| 资源类别 | 总体授权状态 | Stage A1 本轮边界 |
| --- | --- | --- |
| **本地 Apple M5 Pro GPU (MLX)** | **已授权**用于 WP-A1-4 学生推理探针；使用限制较此前适度放宽（可按需释放本机内存，不设机械的 1.6–2.5h 硬上限，但需分批持久化与断点续跑）。 | **本轮执行**（在 WP-A1-1/2/3 形成初步结论后开展合法训练池探针）。 |
| **外部 Teacher 生产资源** | **当前阶段优先且仅使用现有订阅 Agent** 作为主力 Teacher 资源，不配置、不测试、不调用付费 Teacher API；远程开源强模型（如 Qwen3-32B）不可用。A2 试点实证表明现有订阅 Agent 足以承担 A3 主力生产（约 200–300 δ + 80–120 α），未来仅在规模 >800–1,000 例无人值守、触发额度限流、需 OS 级物理隔离或需跨模型异构盲审时再评估引入外部 API。 | **A1/A2 均零付费 API 调用**；仅用订阅 Agent 完成小规模实证试点与效率评估。 |
| **`TRAIN-single → single_persona` 扩充** | 若确有必要，授权后续沿用已验证的治理与任务生产规范（Spec V2）将合法 `TRAIN-single` 转换为训练侧 `single_persona` 任务。 | **本轮仅评估必要性、可用范围与成本，不启动批量转换**。 |
| **远程训练 GPU** | 授权后续安排**轻量远程 GPU 受控训练实验**（如 A4a），用于解决少数关键训练方案分歧。 | **本轮不启动远程 GPU 或任何正式模型训练**。 |

**Stage A1 明确允许**：代码/数据/文档只读分析、CPU 环境重放、Lucene 检索诊断、Tokenizer/Turn-Mask/损失归一化最小合成验证、合法训练池上的本地 E0/E1 MLX 推理探针、隔离诊断脚本与研究交付物建设。

**Stage A1 明确禁止**：正式训练或远程 GPU 启动、付费 Teacher API 批量采数、正式 `SFT-V2` 数据生产与冻结、A2 完整工程链路开发、Stage B/C/D 正式算法选型或实现、破坏 Phase I 冻结复现链路 / Harness V2.2 冻结合同 / 现有基线评测口径。

---

## 三、Stage A（A0–A5）整体推进框架

保留 `A0 → A5` 六阶段结构，重点体现两项抗返工设计：
1. **A3 采用“分层母库 + `selection_manifest` 视图”**，不提前僵化规定视图数量或固定配比；
2. **A2 结束后保留“极小训练可行性探针”选项**，**A4 拆分为 `A4a 受控裁决` → `A4b 主力训练与多维评测`**，以最小算力验证 E0 vs E1 起点、监督格式等只能由训练回答的核心分歧。

| 子阶段 | 核心目标 | 主要工作与关键产出 | 准出条件与转向规则 |
| --- | --- | --- | --- |
| **A0：研究规划与问题定义** *(已完成并修订落档)* | 确定技术路线、治理边界、工作包与资源授权。 | 本文档（`STAGE_A_IMPROVED_SFT_PLAN.md`）。 | 负责人审阅确认（已完成）。 |
| **A1：实证诊断、历史迁移核验、工程合同与学生探针** *(已完成并完成 Rev 1.1 审阅修订)* | 以零远程训练、零付费 API 成本拿齐真实证据，支撑制定具体的 A2 试点方案。 | 完整执行 `WP-A1-1` 至 `WP-A1-4`；产出综合研究报告（Rev 1.1）、审阅修订记录、统计证据、4,335 条历史重放与完整 2,613 机械 Tier 1 分层补齐、240 条本地探针原生轨迹与 45 个学生错误前缀候选。 | 已通过审阅验收并完成全部定向修正（[`STAGE_A1_REVIEW_AMENDMENTS.md`](STAGE_A1_REVIEW_AMENDMENTS.md)）。 |
| **A2：最小工程建设与多构型小规模数据试点** *(已完成并通过审阅)* | 补齐 `SFT-V2` 最小可用工程链路，用真实训练侧样本实测数据生产构型、隔离边界与审核标准。 | 45 前缀复核账本与精确重放器；三视图因果隔离与受限 δ CLI；20 独立任务真实订阅 Agent 试点（18 α + 12 正式 δ 含 4 γ）；独立双阶段审核；SFT-V2 最小实现与试点干跑预检。 | 已通过审阅验收；审阅暴露的 CLI 截断、重放边界、侧信道、语义瑕疵与 fail-closed 缺口已转入 A3.0 补丁关闭。 |
| **A3.0：工程质量补丁与试点数据复审** *(已完成并通过审阅)* | 在规模化生产前关闭全部工程缺陷与语义边界漏洞，输出生产前决策备忘录。 | CLI v2 文件验真完整观测交付（0 截断）与 3 例真实 δ 回归（`003/005/012`）；45/45 前缀 22 字段精确重放验真；严格白名单与零侧信道隔离；11 条正式语义规范与 38 条轨迹独立盲审复审；SFT-V2 全量 fail-closed 门禁与 12 项回归测试；A3 生产前决策备忘录。 | 已通过审阅（[`STAGE_A3_0_QUALITY_PATCH_REPORT.md`](STAGE_A3_0_QUALITY_PATCH_REPORT.md)），进入 A3.1-Prep / A3.1。 |
| **A3.1（含 A3.1-Prep）：首批受控生产与历史锚定筛选** *(已完成并通过审阅)* | 验证规模化生产链路并产出首批高质量母库与候选视图。 | 补跑 150 题合法训练池 E1 rollout；完成 60 例正式订阅 Agent 生产（40 δ 含 10 γ + 20 α）与 70 条历史 Tier 1 V2.2 盲审，建成 158 条母库与默认 View 3（119 独立题 / 47,915 tok）。 | 已通过审阅（[`STAGE_A3_1_PRODUCTION_REPORT.md`](STAGE_A3_1_PRODUCTION_REPORT.md)），负责人批准优先进入 A4a 验证训练工程与行为信号。 |
| **A4a：首轮受控训练与诊断评测** *(本轮已完成，停驻于 A4a Review Gate)* | 验真 Colab SFT-V2 真实训练栈，诊断少量纠偏数据能否改变 E1 购物行为及是否引发过度探索副作用。 | 非破坏性修订 `View3-A4a-rev1`（119 题 / 43,221 tok，δ 子页轮占比 `32.67%→10.56%`）；Colab L4 12 项真实 GPU 预检与 30 步 `adapter_continue` 训练（`E1-A4a-Continue-v1`）；双预冻结种子 `Dev-SP-256 v1.1` MLX 8-bit 1,024 轨配对评测（总体 `+1.56 pp`, CI `[-2.54, +5.47]`；固定 `multi_opt +13.71 pp`, CI `[+5.65, +22.58]`；零过度探索）。 | **已完成并严格停驻于 Stage A4a Review Gate**（[`STAGE_A4A_CONTROLLED_TRAINING_REPORT.md`](STAGE_A4A_CONTROLLED_TRAINING_REPORT.md)），建议定向启动 A3.2（聚焦 B/A/G）后再行 A4b 多起点受控对照。 |
| **A3.2 / A4b：定向扩量生产与主力受控训练评测** *(待 A4a Review Gate 审批后启动)* | 补齐 A4a 暴露的 B（错品核验回退）/ A（P1 可见选品）/ G（去噪改写）监督短板，裁决 E1 续训 vs E0/merged-base 与模板/超参分歧，产出最终公共基座 $\theta_A$。 | **A3.2**：合法训练池补跑 300–400 题 E1 rollout 并按 P0 B / P1 A / P2 G / P3 C 新增 `110–145` 条高质量 Teacher（沿用反双子页 Turn-Mask 规范）；**A4b**：在扩量母库上执行受控起点对照与主力训练，并在 `Dev-SP-256 v1.1`（双种子）及 `Hard-Slice-100 v1` 上四层配对评测。 | 总体与核心短板显著改善，未出现机械过度回退或探索坍缩；否则进入 A5 定向迭代。 |
| **A5：归因总结与 Stage B/C/D 交接** | 厘清各类数据对不同能力的边际贡献，划分剩余 Badcase 归属。 | 四象限行为转移分析；区分已解决 / `Pass@K > 0`（交 Stage D RL）/ `Pass@K = 0`（评估 Stage B/C 或补数）；仅在版本完全锁定后按计划调用 `Milestone-TEST-1343`。 | 产出 Stage A 总结与交接资产。 |

---

## 四、Stage A1 四个核心工作包（修订版）

### WP-A1-1：失败机制研究与合法训练池盘点

1. **现有失败轨迹深度机制拆解**（仅使用已落盘 `Dev-SP-256 v1.1` E0/E1 512 条轨迹，严格只用于统计与机制理解，严禁将任何 Dev 题、错误前缀、纠偏示范或偏好对转入训练）：
   - 围绕三个核心维度剖析 E1 错买（66 题）、E0 错买（54 题）与共同失败（72 题）：
     - **可达性（Reachability）**：合理目标商品是否真实出现在模型**实际发出的搜索结果**中，能否经真实环境交互到达（不将盲基准关键词检索排名等同于学生实际查询排名）。
     - **可辨识性（Identifiability）**：模型能否依据**当时实际可见**的用户指令、画像与页面信息判断商品是否匹配。
     - **可恢复性（Recoverability）**：模型进入错误状态后，是否存在合理且可学习的纠偏路径（目标曾出现在结果页 $\neq$ 仅训练回退就一定能救回）。
   - 细粒度机制分层：搜索召回不足（需查询改写）；候选已召回但选品/排序判断失误；进入错品后未识别可见不匹配证据；识别出不匹配但未采取合理恢复动作；到达正确商品后规格/价格/购买决策出错；合理替代品 / 近重复 SKU / 信息不可辨识 / 证据不足边界（**不强求唯一归因，明确标注不确定性**）。
2. **合法训练池盘点与阶段关系研究**：
   - 基于 `task_governance_registry.csv.gz`、`catalog-fine-runtime.json` 及历史采集/训练资产，核实 `train_pool_v2_official_sp`（`3,222` 题：`2,659` 冻结 SFT + `563` 未进 SFT）与 `train_pool_v2_single_unallocated`（`17,873` 题）的能力结构。
   - **细分 563 道未进 SFT 官方 SP 题的历史暴露**：严格区分 Teacher 尝试全败、Teacher 未覆盖/过滤、GRPO 50 步接触与完全未接触任务。
   - **修正后的 SFT 与 RL 训练池关系**：不再强行将 SFT 与 RL 任务池划分为互斥集合（RL 使用参与过 SFT 的任务本身不构成问题），但需定量评估任务难度结构、覆盖面、有效探索空间及是否为 Stage D 保留或扩充部分未参与 SFT 的高难任务；同步评估 `TRAIN-single` 转换的必要性、可用范围与成本（本轮不批量转换）。

### WP-A1-2：历史 Teacher 数据资产的 V2.2 迁移研究

针对合法训练池内的三类存量资产——① `2,659` 条冻结 SP 成功轨迹；② `data/teacher_raw/single_persona` 失败尝试轨迹与同题成败候选对（严格剔除已划入 `Hard-Slice-100` 及同簇隔离兄弟）；③ `2,913` 道历史 `single` 轨迹——从三个兼容层面开展评估：

1. **动作执行兼容性**：历史动作在当前 V2 协议与 Harness V2.2 下能否正常执行，触发 M1/M3/M4 干预的频次与类型。
2. **状态与结果兼容性**：在 V2 `--train-seed 1` 下商品规格、随机结算价与终局奖励发生的变化。**历史成功结果与当前 V2.2 固定 seed 重放结果必须分开记录**（旧环境未保存完整随机状态，固定 seed 重放不等于精确复现原始现场）。
3. **语义兼容性**：原始 `Thought` 在替换为 V2.2 新增 Observation（`[商品状态]`、`[价格参考]`、单值未选中说明）或经历 M1/M3/M4 介入后，是否出现无根据判断、言行脱节、事实冲突或未来信息泄漏；验证历史 `single` 轨迹不能仅靠附加 persona 直接充当有效 `single_persona` 监督。

**四级复用分层标准**：
- **Tier 1**：具备直接重投影复用条件（动作兼容、V2.2 终局验证通过、抽检无系统性语义冲突）；
- **Tier 2**：动作或整体路径具备训练价值，但需要重新审查或更新 `Thought`（如受 V2.2 状态块冲突或 M1/M4 介入影响）；
- **Tier 3**：完整轨迹不适合作为正例，但部分前缀、局部决策或候选纠偏具备复用价值（如优质前半段、仅末步漏单值规格的失败尝试、合法同题成败参考）；
- **Tier 4**：排除出监督数据候选，或仅保留为研究参考（如严重幻觉、动作/环境不可复现、治理排除项）。

**方法纪律**：先用小批代表性样本验证 CPU 重放正确性与耗时，再扩大确定性机械统计范围；机械可计算指标报全量精确值，语义质量抽检须明确报告抽样方法、样本量、分母与局限，**绝不将抽样估计包装为全量精确合格条数**。

### WP-A1-3：`SFT-V2` 工程合同与小模型训练机制研究

1. **多轮模板与 Token 合同**：核查 `sft_data.py`、`policy.py`、`mlx_policy.py`、`token_trace.py` 在 Qwen3 `enable_thinking=False` 下的 `<think>` 渲染与 token 编码差异；目标是语义一致、训练部署兼容且在线 RL 策略 log-prob 计算精确（非机械要求字符串逐字一致）；明确任何评测 Prompt/推理改动对已有 V2.2 基线可比性的影响。
2. **Turn-Mask 与损失权重机制**（源码级核实 + 轻量合成验证，不跑真实模型训练）：
   - 核查固定依赖 `torch 2.8.0 + transformers 4.57.6 + trl 1.12.0` 的 `SFTTrainer` / `Trainer` 损失归一化实现；
   - 量化对比：完整轨迹 vs 仅监督最后 1–2 轮纠偏轨迹的有效 Loss 权重；`per_device_train_batch_size=1, gradient_accumulation_steps=32` 对不同长度样本相对权重的影响；`Thought` 与 `Action` 的 token 占比对监督信号的稀释效应；按样本条数配比 vs 按有效监督 token 与梯度权重配比的差异。
3. **四类文本边界与工程接口**：
   - 明确区分：`模型原始生成文本` vs `Harness 归一化动作` vs `环境实际执行动作与结果` vs `进入监督 Loss 的目标文本`（语义等价的格式微瑕可使用规范化动作作目标，但真实学生错误前缀必须完整保留实际发生的历史并屏蔽其 Loss，严禁改写历史制造从未发生的状态）。
   - 研究 32K 截断风险、可训练 LoRA Adapter 继承接口（支持 E0 Base 与 E1 Adapter 续训双路径，不破坏 Phase I 冻结校验）及强制接入 `task_governance.py` 治理门禁的设计。
   - 输出：《SFT-V2 数据与训练工程合同草案》、源码核查与合成验证证据、A2 工程缺口清单。

### WP-A1-4：合法训练池上的学生推理探针

在 WP-A1-1/2/3 形成初步结论后，在本机 Apple M5 Pro（MLX 8-bit，与 V2.2 基线一致的 Harness V2.2 配置）上对合法训练池（`train_pool_v2_official_sp`，严格零泄漏校验）开展分批、可扩展的学生推理探针：

- **分批设计**：
  - 首批选取约 32–48 道分层代表性合法训练题，对 E0 与 E1 各运行 1 次采样（`K=1`）；
  - 预先划定其中约 16–24 道任务作为多采样子集，逐步扩展至每模型 `K=4`（严格固定同题环境条件，明确区分 `env_seed` 与模型 `sampling_seed`）；
  - 依据首批有效产出率、能力覆盖、速度与内存表现决定是否扩大规模（视研究价值可接近 64–100 题，不追求机械凑数）。
- **核心分析维度**：
  1. E0/E1 各自自然产出的有效轨迹类型与行为分布；
  2. 两者在多品核验、错品回退、查询改写、复杂规格选择上的真实互补性；
  3. 成功轨迹中的真实监督价值占比 vs 侥幸成功 / `Thought` 存在瑕疵的比例；
  4. 单位本地 GPU 时间产出的高质量示范与有价值错误现场效率；
  5. 哪些失败类型优先交外部 Teacher，哪些适合学生自采 + 筛选；
  6. 8B 学生当前的 `Thought` 长度、信息密度、证据判断与言行一致性。
- **方法纪律**：固定样本的 `Pass@K` 与动态补采探索分别记录；`Pass@K = 0` 不等于证明模型绝对不具备该能力；完整保留全部原生轨迹（含成功、失败与异常）；整理约 30–50 个真实合法的训练侧学生错误前缀与高价值候选轨迹（标注为待审核研究候选，严禁伪造未发生的错误现场）。

---

## 五、面向 A2 的数据生产构型与质量治理原则

### 5.1 四种 Teacher 生产构型的实证分工（经 Stage A2 真实试点确定）

| 构型 | A2 实证定位 | 核心机制与 A2 试点表现 | 关键风险与必须落实的防线 | 适用能力切片 |
| --- | --- | --- | --- | --- |
| **构型 δ：订阅 Agent 受限工具交互（含 γ）** | **A3 主力生产构型** | 通过窄 CLI（`start/state/step/finish`）驱动真实 V2.2 环境完成多轮接管；A2 12 例正式案例 `12/12` `r_succ=1.0`、`56/56` 步零干预、审核通过 `11/12`（`9` 完整 + `2` 局部，共 `45` 轮 / `5,712 tok`，均值 Thought `111.4 tok`），并可同源派生单步视图。 | 当前为**受限上下文 + 流程隔离**（非 OS 级物理隔离），须辅以独立子代理转录越界审计；进入 A3 前必须先修复 CLI `start` 长列表 stdout 截断缺陷。 | 多步错品恢复、复杂规格/价格核验、查询改写后闭环 |
| **构型 α：单步局部纠偏** | **A3 定向补齐与高效对照构型** | 提供脱敏 Decision View，单步输出 `Thought + Action` 并经真实 V2.2 环境单步验证；A2 `18/18` 步零干预、审核通过 `17/18` 局部正例（`2,769 tok`，均值 Thought `149.3 tok`）。 | 仅单步有效（有效监督 Token 密度低于 δ），需注意防过长 Thought 与避免在低召回查询上缺乏后续验证。 | 搜索列表首步选品（A 类）、直接收束对照（C 类）、低成本决策边界补充 |
| **构型 γ：查询改写（并入 δ 专项能力）** | **并入 δ，不单独建平台** | Teacher 仅基于当前可见历史提出改写查询并经真实 Lucene 毫秒级检索后继续闭环；A2 4 例正式 γ 案例 `4/4` 通过改写命中并达成 `r_succ=1.0`。 | 严禁在查询生成前暴露检索结果；仅可在事后用于审计与筛选。 | 搜索召回不足、画像强区分词提取、同义/单位换算与条件放宽 |
| **构型 β：预展开真实候选树** | **降级为离线审计与可达性诊断工具** | 仅用于离线检验错误状态是否存在可达恢复路径、评估合理替代品与对照可达性，**不再作为主力 Teacher 数据生产构型**。 | 严禁将使用未来前瞻信息决定的动作补写 Thought 后冒充无特权 Decision Teacher 数据。 | 离线可达性审计、替代品边界核验 |

### 5.2 分级数据质量标准与小模型适配原则

1. **按样本类型设定差异化质量标准**：
   - 完整成功示范：同时验证环境终局结果与过程行为语义；
   - 单步局部纠偏：验证当前步决策合理性、可执行性与可见证据充分性；
   - 多步恢复轨迹：验证真实环境状态转移与恢复路径连贯性；
   - 未来偏好对候选（Stage C）：必须验证共享同一真实决策上下文且排除异源文风混杂（错误前缀 + Teacher 纠偏 $\neq$ 天然合格 DPO 对）；
   - 未来自蒸馏反馈候选（Stage B）：保证错因诊断反馈真实准确（错因诊断 $\neq$ 天然有效自蒸馏反馈）。
   - **双不原则**：不将终局满分作为局部监督的唯一准入条件；也不将终局满分等同于轨迹中每一步都具备监督价值。
2. **8B 小模型条件决策适配**：目标能力是**基于可见证据的条件决策**，而非机械回退、盲目多看商品或模仿长篇套话。纠偏示范必须与同分布下“首点核验匹配 → 果断低成本下单”的顺风正例配对使用。
3. **前向兼容的轻量原始记录原则**：不依赖“仅靠 `(task_id, seed, actions)` 未来一定能完美重建现场”的假设，落盘时应直接保留必要的原始 `observations`、`messages`、`raw_generation`、`executed_actions`、`env_config`、`model_identity`、`interventions` 及治理来源元数据，为后续 Stage B/C/D 留下真实可追溯资产。

---

## 六、当前阶段（Stage A3.0）交付物与停止线

Stage A3.0（Quality & Engineering Patch）五个工作包（WP-A3.0-1 至 WP-A3.0-5）已全部完成，**现严格停止于 A3.0 Review Gate**，等待项目负责人与讨论助手审阅并就 7 项生产前决策拍板，**不自行启动 A3.1、A3.2 或 A4a**。主要交付物包括：
- 综合质量补丁报告、Teacher 语义质量规范与 A3 生产前决策备忘录：[`STAGE_A3_0_QUALITY_PATCH_REPORT.md`](STAGE_A3_0_QUALITY_PATCH_REPORT.md)、[`TEACHER_SEMANTIC_QUALITY_SPEC.md`](TEACHER_SEMANTIC_QUALITY_SPEC.md)、[`A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md`](A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md)；
- 修订合同与规划：[`SFT_V2_ENGINEERING_CONTRACT.md`](SFT_V2_ENGINEERING_CONTRACT.md)（Rev 1.1）与本文档（Rev 1.2）；
- 加固代码与 12 项回归测试：`sft_v2_teacher_cli.py`（v2）、`sft_v2_replay.py`、`sft_v2_teacher_views.py`、`sft_v2_data.py`、`sft_v2.py`、`task_governance.py`、`train_sft_v2.py`、`tests/phase2/test_stage_a3_0_quality_patch.py`；
- Stage A3.0 结构化证据、3 例 CLI v2 原生回归轨迹与修订母库/干跑对比：[`experiments/phase2/stage_a3_0/`](../../experiments/phase2/stage_a3_0/)；
- 双包交付：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA3.0-Quality-Patch-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA3.0-Regression-Native-Traces.zip`。

---

## 七、Stage A3.1-Prep 与 Stage A3.1 进展记录（2026-12-18）

- **Stage A3.1-Prep（已完成，`main@03a0dbd`）**：完成 CLI v2.1 全量观测包 SHA-256 绑定与移除调试跳过开关、Case 012 T0 掩码降级、三类结构化 Caveat fail-closed 门禁，以及 150 道新合法官方 SP 任务的本地 Apple M5 Pro GPU E1 K=1 采样（`83` 胜 / `67` 独立败题，叠加 A1 剩余 18 题构成 85 题供给池）；详见 [`A3_1_PREP_STUDENT_STATE_EXPANSION_REPORT.md`](A3_1_PREP_STUDENT_STATE_EXPANSION_REPORT.md)。
- **Stage A3.1（已完成，现严格停止于 Stage A3.1 Review Gate）**：完成 85 题分叉点逐题复核、冻结 60 例正式清单（58 独立题、`40 δ [含 10 γ] + 20 α`、`60/60` 精确重放）、全部 60 例订阅 Agent 生产（α `19/20` 盲审清洁；δ `31/40` `r_succ=1.0` 且 `27 full + 4 partial`，`9` 例归档 `diagnostic_only`；`60/60` 隔离清洁、`289/289` 观测包 SHA-256 验真）、70 条历史 Tier 1 锚定 V2.2 重放与逐轮盲审（`57 full + 13 partial`）、14 例独立二审一致性复核（`12/14` 完全一致、`0` 漏检）、`a2_delta_case_a2_010` 非破坏性 rev2.2 修订、158 条正式分层母库构建及 4 套候选视图真实 Qwen3 Tokenizer CPU dry-run（View 3 默认联合视图 `119` 独立题 / `47,915` 监督 Token；View 4 含去重 rev2.2 试点 `140` 独立题 / `56,589` 监督 Token）；详见 [`STAGE_A3_1_PRODUCTION_REPORT.md`](STAGE_A3_1_PRODUCTION_REPORT.md)。
- **下一阶段待裁决**：建议在 Review Gate 优先授权启动小规模受控 **Stage A4a**（使用 View 3 或 View 4 + Dev-SP-256 闭环验证），再基于真实训练与评测反馈决定 **Stage A3.2** 扩量方向与最终 SFT-V2 配比；本阶段不擅自冻结最终训练配比或启动训练。
