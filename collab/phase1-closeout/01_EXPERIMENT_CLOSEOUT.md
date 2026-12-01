# WP01 — Final Experiment Closeout

## 目标

在已授权的 sulab 计算资源内尽快完成 Phase I 剩余既定实验，保持正式评测定义不变，并生成可审计、可恢复、可合并的原始产物。主 Agent 必须实际执行和监控，而非只给出启动命令。

## 1. 接收并确认真实进度

先定位学生最新交接文档、Release 资产和 sulab 已有运行目录。按 manifest、模型指纹、配置、已完成有效 episode、错误记录与恢复状态检查当前进度。复用已有数据及环境，不重复下载或重建。

历史快照（2026-11-28）如下；实际剩余题目集合必须由真实结果与完整 manifest 做差集得到，不能只使用数量或最大题号推断。

| 实验 | 历史完成量 | 历史剩余量 | 本轮处理 |
|---|---:|---:|---|
| E0 Base full-test | 1343 | 0 | 验证产物、纳入分析，不重跑 |
| E1 SFT full-test | 1343 | 0 | 同上 |
| E2 Direct GRPO full-test | 506 | 837 | 优先完成缺失题目 |
| E3 SFT-init GRPO full-test | 1343 | 0 | 验证产物、纳入分析，不重跑 |
| SFT-25% full-test | 893 | 450 | 完成缺失题目；原有多分片 |
| SFT-50% full-test | 1164 | 179 | 完成缺失题目 |
| 主要剩余量合计 | — | 1466 | 仅为旧快照 |

原 SFT-25% 的 893 题由两个分片构成（863/1090 和 30/253）；不要当成完整顺序前缀。优先核对 `fulltest_jobs.tsv` 及实际分片结果。

Direct GRPO 的正式 run：

`project-grpo-g8k8-u50-v1-direct-single_persona-seed1`

已完成 50/50 updates。历史交接记载：1–42 步在 sulab NVIDIA，43–44 步在后续 NVIDIA 环境，45–50 步在 Ascend。最终 adapter 已导出，权重历史 SHA-256 为：

`52027b0d13c0c63703ab58c4abdf0375aecfcd0b1ae074a788fa204ff6ba27b0`

在真实训练目录、manifest 和交接记录中核对。只加载最终 LoRA adapter 和正确基座做评测，不重新训练、不使用 checkpoint-42 或中间权重代替 final。

Direct GRPO 当时的下一题为 `manifest_index=506`、`episode_seed=507`、`task_id=941032515498`。这些值只用于定位，不覆盖最新数据。SFT 两档使用既有正式训练结果。

检查原计划中的其它已批准项目（如 T-006 Teacher reference 的离线整理）是否还有可利用已有数据低成本收尾的工作。不要将原始 DESIGN 中暂缓的 paper-exact 目标或新训练视为本轮必做事项；需新增 API 采集或明显 GPU 开销时先提出建议。

## 2. 正式评测不变量

以真实 `configs/training/eval_formal.yaml`、运行 manifest 以及先前正式 E0/E1/E3 协议为准。历史已知条件：

- `single_persona`，同一份 1343 题 TEST manifest。
- Persona sanitizer、policy-visible prompt、tokenizer/chat template 和 action/observation contract 一致。
- 非思考采样，temperature=0.7，top_p=0.8，top_k=20，每次最多生成 512 tokens，context cap=32768，最多 30 个 action steps。
- 原有 seed=1 及逐题 seed 调度、reward 定义、终止规则和 evaluator 指标聚合。
- 原八项指标：Rloose、Rstrict、Rsucc、Rfinish、Rcategory、Rattribute、Roption、Rprice。

分片保留原始全局题序、task_id 和 episode_seed，不重新从分片序号安排种子。使用现有分片和 resume 入口（如 `--start-index`、`--resume`）前，确认真实 CLI 与实现。

不得为了加速而未经批准修改生成预算、上下文、采样、精度/量化、跨轮缓存、推理框架或其他可能改变数值及评测语义的计算路径。

## 3. 跨设备续评与合并

Direct 已完成部分来自 Ascend，后续将使用 NVIDIA；记录跨设备差异。相同 seed 不保证跨后端逐 token 一致。

在启动补评前，基于现有 contract、适配代码和实际配置确定结果纳入规则，不依据新旧结果高低再决定是否合并。

- 检查 Base revision、adapter/hash、tokenizer、prompt、任务/seed、reward、dtype、backend、生成实现及已记录 deviations。
- 若原合同允许以相同任务语义跨设备续评，保留各段来源、设备与数值路径，生成完整合并版本；明确是 mixed-backend 评测，不能宣称全量同一设备严格复现。
- 若合同不允许，或存在无法解释的实质变化，保持原始分段；可以继续独立、协议正确的补评，并给出合并风险与所需验证/重跑方案。未经批准不擅自重跑此前有效结果，也不伪造指纹以绕过检查。
- 如需额外同题跨设备验证，优先使用已有证据；新增验证范围最小化且符合授权。由于设备与题目区间可能混杂，不将两段成功率差异直接归因于硬件。

合并按原始任务身份与顺序处理，检查覆盖、缺失、重复、seed、有效终止及错误状态。由明确且不看得分的规则处理重复，真实模型失败属于有效评测；基础设施失败按照原 contract 重试或单列。禁止取同题最好成绩。

从完整逐题数据重新计算正式指标和分母，不能简单平均不同大小分片的 summary。原始分片及合并规则都要保留。

## 4. GPU 调度与运维

老师可以授权最多四张卡给本轮项目，但 GPU 分配及使用窗口由资源所有者明确决定，不能仅凭空闲状态推断授权。若只获得部分卡，按实际授权执行。

建议优先启动 Direct GRPO 与两档 SFT 消融；可按剩余任务量、轨迹耗时和设备可用性动态分片。历史四卡分配仅为建议：两卡用于 Direct，另两卡分别用于 SFT-25% 和 SFT-50%；完成较短实验后，可以在不重复任务且不抢占他人资源的前提下接手未开始的分片。

优先复用既有 `scripts/sulab/run_fulltest_queue.sh`、分片/合并工具、TEST 服务、code-sulab 等真实路径和历史运行方式。若脚本仍包含旧的 Direct 训练等待或启动逻辑，确认不会错误地从 checkpoint-42 再训练。不要无检查执行历史队列。

使用现有 GPU 查询方式与实验室限制（历史约定为 torch 查询/设备 UUID，避免不被允许的命令）。独立 run 目录和 session；合理选择 TEST 服务隔离或受支持的并发方式，避免互相污染。采用低开销轮询、持久化日志、可恢复任务。

监控：有效题数、任务范围、实际吞吐、动态 ETA、基础设施错误、显存、服务健康、磁盘、写入及恢复状态。估计基于真实近期数据，而非旧服务器速度。环境故障按已有恢复策略处理，限制重复失败次数。真正的错误或资源回收时，在安全边界停止并保存。

## 5. 本轮新增数据的可观测性

本轮新评测是获得完整原始交互证据的重要机会。尽可能保存：

- 逐题/逐轮模型输出、解析动作、实际执行动作、环境 Observation、任务/seed/session、reward 分项、终止状态和时间/长度统计；
- 错误、重试、中断、控制台日志、运行参数、设备与软件版本；
- 任务 manifest、代码版本、模型及环境指纹、分片及合并信息。

若现有 evaluator 不记录 Observation 原文，优先检查是否已有安全的只记录功能。可在不改变 policy-visible 内容、环境调用、随机流和正式计算路径的情况下，做必要、轻量且可验证的日志补充；不应为建设新日志框架长时间阻塞剩余评测。记录变更、检查数据权限并排除凭据。

已有历史轨迹中的缺失 Observation 不强制重跑模型；将可信环境重放工作交给 WP02/WP04。未保存的数据如实标记。

## 6. 工作包验收

- 剩余既定评测完成，或记录了明确、可恢复的 blocker。
- 四条核心模型路线及两档 SFT 数据量消融的正式评测身份、覆盖及完整度清楚。
- 各 run、分片、逐题原始结果、日志和合并产物可定位、可复现。
- 完整正式 summary 由真实逐题结果生成；部分结果和混合后端限制已标注。
- 原始失败、重试、异常与有效 episode 区分正确。
- 实验产物进入 WP05 最终回传清单，而不是只留在 sulab。
