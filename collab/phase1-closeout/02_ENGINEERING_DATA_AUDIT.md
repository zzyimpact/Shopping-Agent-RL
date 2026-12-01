# WP02 — Comprehensive Engineering & Data Audit

## 目标与方法

对整个已实现项目进行真正的代码与数据审计，不停留在 README、设计说明和历史汇报。覆盖主要运行链路、历史实际代码版本、数据生成及评测证据，说明实现正确性、局限、技术债务与可复现性。审计深度按风险分配，不要求逐行审查无关第三方代码、读取每条轨迹或重新运行所有历史实验。

将事实、经验证的问题、风险、设计取舍和待验证假设区分开。发现严重问题时记录受影响的 run、范围、证据和建议；不静默修改历史结果，也不因为发现一般技术债就开始重构。

## 1. Engineering Audit

先建立项目真实架构图和端到端数据流：原始任务及 persona → Teacher 采集 → 筛选/冻结 → SFT → online rollout/reward/GRPO update → checkpoint/final adapter → held-out eval → 归档。

沿实际调用路径重点审查：

| 模块 | 必须理解/检查的内容 |
|---|---|
| 环境与 Agent | session/reset/release、环境状态、action schema/parser、错误恢复、终止条件、Observation 与上下文构造 |
| 数据采集与过滤 | Teacher 模型/配置、任务选择、重试与接受规则、失败保留、数据版本、筛选和冻结身份 |
| SFT | chat template、tokenization、监督边界、loss mask、长度处理、batch/accumulation、optimizer 与保存 |
| GRPO | 真实多步在线 rollout、每组 G 与每步 K、reward/advantage、policy 更新语义、old logprob、loss/mask、beta 与 optimizer/scheduler |
| Reward | 八项评分的真实定义、strict reward、可达性、约束、奖励退化与 exploit 风险 |
| Eval | 数据切分、模型身份、非思考采样、逐题 seed、终止/错误、分片与指标聚合、跨设备差异 |
| Resume | checkpoint 完整性、任务 cursor、训练/评测断点、重复记录及跨设备恢复合法性 |
| 性能与稳定性 | 长上下文、OOM、Liger、服务崩溃、生成瓶颈、资源开销及恢复机制 |
| 测试与维护 | 实际覆盖、失败/跳过原因、关键断言与回归风险、配置管理、模块边界、依赖及可移植性 |

具体关注既有历史风险：

- Persona 中的标识字段/目标商品 ID 信息、旧版 accepted 数据及 sanitize 前后 policy-visible 变化；验证正式数据与正式评测实际采用的 sanitizer，而非把历史风险当作当前已确认泄漏。
- SFT 冻结样本是否仍为 2659 条；原 16K/12K 候选方案与最终实际 32K 路线的区别，不能将未采用的诊断配置写成正式训练配置。
- Teacher 数据筛选后的 terminal integrity 和 target-id exploitation gate；确认哪些样本被排除、为何排除，及指标定义。
- Liger 路径、observation-token mask 与标准路径的语义关系；复用已有 correctness/admission 证据，必要时运行针对性的低成本测试。
- 两条 GRPO 的真实 update、group、rollout 数及重复/中断记录；设备迁移中 optimizer、scheduler、cursor、RNG 和数值路径的实际差异。
- JVM/TEST 服务异常、错误恢复和历史测试失败。不能把“无新增回归”写成“全部测试通过”；报告当前测试覆盖与未验证范围。

交付：项目技术全景（包括自研与依赖的边界）、模块级发现、问题优先级、受影响实验、证据链接、必要修复建议和可复现性说明。测试优先覆盖高风险路径；记录实际运行的命令和结果。

## 2. Teacher 原始采集与冻结数据审计

学生本轮已进行资产交接。优先获取完整原始 collection（如 `state.sqlite`、`attempts/`、采集配置、原始输出、筛选日志及冻结数据），核对原始采集是否真的完整，而非只分析成功轨迹。

历史定位线索：

- 原始 run：`formal-20260909T035508Z-17af7151`；
- `single_persona_budgeted_v1`；
- Pass A：3000 个 task/coverage slot；历史约 4051 条 trajectories、2673 条候选成功、最终冻结 2659 条；Pass B/C 因 API 预算停止；
- 冻结 corpus 历史 SHA-256：`e61bb4515d07da9a1c589454b9bfeefd31c57ed306675ac809998c1040e6646c`。

这些计数是历史线索；明确 attempts、唯一任务、成功轨迹、accepted 样本和冻结样本的真实口径。以数据库、原始文件、筛选脚本及 hash 验证；不要把历史成功率当作无条件的 Teacher 能力上限。

审计应包含：

- 任务覆盖、任务/商品类别、用户约束与 persona 特征、成功及失败分布；数据重复、缺失、重试、终止与来源差异。
- 全量 attempts → accepted → 2659 冻结样本的流转、剔除原因、筛选偏差及各阶段分母。
- 轨迹步数、上下文/输出长度、动作分布、搜索与购买策略、无效动作、失败后恢复、潜在 shortcut、数据质量和多样性。
- 教师成功与失败轨迹的对照、重试价值、采集成本（如已记录）、任务难度与成功数据代表性。
- 冻结样本与 25%/50% 子集的来源、分层嵌套规则、重叠关系及哈希，确认 TRAIN/TEST 隔离及泄漏风险。
- 判断教师参考指标能够支持哪些结论；若任务或协议不同，只做合理的描述性比较，不把 TRAIN 采集成功率和 TEST 模型分数当作同口径对照。

先通过程序完成全量结构化统计，再有计划地抽取成功、失败、重试、过滤和边界案例进行人工/语义审查。保留样本选择规则、数量、源路径/记录 ID 及不确定性。

## 3. Training 数据审计

SFT：核对实际数据输入、损失/梯度/学习率及有效更新数，三档数据量、训练步数、监督 token 规模、训练资源与实际配置。区分训练 loss 与真实行为能力。

GRPO：对 Direct 与 SFT-init 分别整理有效 1–50 updates 的时间线、每个 task group 与 rollout（如果保存）、奖励分布、zero-advantage group、梯度、loss、有效监督/action token、终止、训练吞吐及异常。

- 区分 rollout 的生成次数、成功写盘的记录、已被 optimizer 消费的样本和重复尝试；仅凭日志行数不能确定有效训练量。
- 特别审查跨服务器续训、optimizer/scheduler/cursor 与训练 run identity。保留不同设备段的 provenance，不要求跨设备逐 bit 一致。
- 如果只保存了 summary/metrics 而没有逐组或逐轮原始数据，明确无法计算的统计，不推断未记录值。
- 记录可获得的中间 checkpoint、历史诊断和性能证据，但不为了复原全部历史实验而额外消耗大量 GPU。

## 4. Evaluation 数据与证据完整性

对所有核心与辅助实验建立真实可比性矩阵，标记 model/adapter、split、seed、代码版本、生成预算、设备、精度、环境与 reward 配置，区分正式/部分/历史/诊断实验。

检查每题身份、指标分母、有效/重复/缺失记录、模型失败与基础设施失败、终止、原始日志、action/Observation 可用性、合并规则及可重生成的统计。

若缺少历史 Observation 原文，可利用正确版本的环境、task_id、episode_seed、动作序列尝试环境重放。先抽样检查状态/终止/reward、已知哈希或其它可验证字段是否一致。区分：

- 原始当时记录；
- 经验证可重建的环境轨迹（replay-derived）；
- 无法确认与原始状态一致的重放；
- 缺失或无法重建。

不得把重放数据伪装成原始观察，也不得用模型重新生成的内容补作历史原文。保留重放脚本、配置、版本及验证记录。

## 5. 审计证据与交付

建议每条 finding 记录：

`finding_id / module / severity / status / affected_run_or_data / evidence_ref / impact / proposed_action / verification / limitations`

severity 可按阻塞实验可信性、重要风险、一般技术债务分级；status 至少能区分已证实、怀疑、已修复、无法验证。具体 schema 由实际数据决定。

输出工程审计、数据审计、全量统计表、可复现脚本与证据索引；可与 WP03/WP04 共用中间表，不重复构建多套口径。

若 AutoDL 或 Ascend 上可能仍有独有资产，汇总准确缺口、已知路径、数据影响和是否需要学生开机补取。不要因一个非阻塞缺口而停止其它审计工作。
