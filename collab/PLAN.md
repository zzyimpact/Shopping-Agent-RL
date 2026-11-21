# PLAN · 唯一任务清单与决策记录

> 学生、Claude、Codex、Qwen 共享的**唯一任务事实源**。学生拍板任务、边界与优先级；agent 认领、更新状态、署名。
> 状态：`Backlog → In progress → Review → Done`。每条任务用 `T-<编号>`，交接与提交说明里引用它。
>
> 格式约束：看板每行恰好 5 列，行间不留空行，单元格里的 `|` 要转义成 `\|`；任务合同写在看板下方。

## 状态看板

| ID | 任务 | 状态 | 负责 → 复核 | 关联提交 / 备注 |
| --- | --- | --- | --- | --- |
| T-001 | 搭建协作脚手架（`collab/` + `tools/handoff.py`） | Review | Claude → 学生 | 移植自 infomall-homogenization；验证改为测试、冻结合同、记录只追加、产物、密钥、代码增量 |
| T-002 | 复核 `review/advisor-followups-v2` 的改动（少样本、错误分析、子集、教师参考、路径变量） | Backlog | 学生 / Codex | 约 1000 行，重点见 NOTES-claude 2026-11-18 |
| T-003 | 少样本基线 k=2，固定 128 题 | Backlog | Claude | sulab；等卡规则见 T-007 |
| T-004 | E0、E1 完整测试集（1343 题） | In progress | Claude | sulab 队列等 infomall PREREG33/34 结束且有 ≥40 GiB 整卡再跑；共卡试跑在第 10 条（上下文 25,854 token）OOM，已完成 9 条，续跑保留 |
| T-005 | 数据量消融：25% / 50% 子集 SFT + 固定 128 题评测 | Backlog | 学生（触发训练）→ Claude（评测） | AutoDL 96 GB；子集用 `scripts/make_sft_subsets.py` |
| T-006 | 教师参考上限 | Backlog | Claude | 需要 Mac 上完整的采集目录（`state.sqlite` + `attempts/`） |
| T-007 | sulab 评测队列改为合规方式 | Done | Claude | 不调 `nvidia-smi`，用 `torch.cuda.mem_get_info` 查剩余显存，按 UUID 绑卡 |
| T-008 | GRPO P0 性能观测（未提交的 instrumentation） | In progress | 学生 | AutoDL `code/` 工作区，分支 `p0/grpo-throughput-instrumentation` |
| T-009 | 与导师确认 GRPO 决策日期与降级档位 | Backlog | 学生 | 见 `docs/THESIS_SCOPE_AND_PLAN.md` 第 4 节 |
| T-010 | 强模型参考上限：Qwen3.8-27B-FP8 零样本，固定 128 题 | Backlog | Claude → Codex | 需一张 ≥35 GB 空闲卡（PREREG33/34 之后）；vLLM 服务 + 复用教师 API 客户端 |
| T-011 | Mac MPS 短、中、长轨迹测速及 2686 次评测耗时推算 | Review | Codex → 学生 | 18 条实测＋32K容量探针；中心约5天，排期约一周；见 docs/MAC_EVAL_BENCHMARK.md，SFT长尾为敏感性情景 |
| T-012 | GRPO 显存：Liger 融合损失（不生成整段 logits） | Done | Claude → 学生 | 提交里写作 T-011（与 Mac 测速撞号）；已合入 main；正式配置已打开（学生 2026-11-20 决定），见 deviations.md |
| T-013 | 实验交接归档（小文件进 Git，原始文件作 Release 附件，超大文件列清单） | In progress | Claude → 学生 | `scripts/archive_runs.py` 已在少样本运行上试通；sulab 各评测跑完后统一归档到 `experiments/archive/` 与 Release |
| T-014 | 正式 GRPO（Liger） | Backlog | 学生定档 → Claude 在 sulab 排队 | 4090D 实测每组 8 条约 1000 s：L0 约 70 天、L1 约 9 天、L2 约 3 天；需学生选档，见待拍板 |

## 任务合同

### T-003 少样本基线

```text
Goal:       基础模型 + 2 条训练集示范，在固定 128 题上按正式评测合同跑一次。
Allowed:    在 sulab 运行 scripts/eval_policy.py（--few-shot-data/--few-shot-k 2）；写结果文档。
Must reuse: configs/training/eval_formal.yaml、固定 128 题清单、冻结的 train.jsonl。
Forbidden:  改评测代码或生成参数；在他人排队任务需要的卡上运行。
Expected:   runs/sulab-fewshot2-128-single_persona-seed1/ 与 analyze_errors.py 报告。
Acceptance: summary.json complete=true；run_manifest 里 few_shot_task_ids 与 dry-run 一致。
```

### T-007 sulab 等卡方式

```text
Goal:       评测队列只在“无他人 GPU 任务排队、且某张卡空闲”时启动，按 UUID 绑卡。
Allowed:    修改 sulab 上的 ~/yanhongfei/shop-rl/run_queue.sh。
Forbidden:  调用 nvidia-smi；使用 --gpus all；动别人的进程或容器。
Acceptance: 学生确认等待条件；队列日志能看出等待原因。
```

## 任务合同（续）

### T-013 实验交接归档

```text
Goal:       每个运行的原始日志、逐题结果、配置、命令、环境与校验和可交接：小文件进 Git，原始文件作 GitHub Release 附件，超大文件列清单。
Allowed:    新增 scripts/archive_runs.py 与测试；在 sulab 生成归档；在本仓库建 Release 并上传附件；提交 experiments/archive/。
Forbidden:  修改运行目录；把权重、checkpoint 或受限数据提交进 Git。
Acceptance: INDEX.md 每个运行一行（完成情况、Rsucc、附件 sha256）；files.tsv 覆盖运行目录与日志全部文件；large_items.tsv 列出未打包文件与位置。
已知缺口：评测只记录每轮模型输出与动作（responses.jsonl、episodes.jsonl），不记录环境观察原文；正在运行的评测不改代码，
          观察原文可用 TEST 服务按 task_id 与 episode_seed 重放补齐，或在后续运行中加记录。
```

### T-010 强模型参考上限

```text
Goal:       用 sulab 共享缓存里的 Qwen3.8-27B-FP8 零样本跑固定 128 题，作为“强模型参考上限”。
Allowed:    vLLM docker 服务（itutor-net 惯例，按 UUID 绑卡）；复用 src/rollout/teacher_client.py 的 OpenAI 兼容客户端；
            新增最小的评测入口与测试。
Must reuse: 正式评测的固定 128 题、TEST 服务、奖励与 8 项指标、画像脱敏。
Forbidden:  升级训练环境的 transformers；改冻结合同；把该模型用于训练。
Expected:   runs/sulab-qwen38-27b-fp8-128-single_persona/ 与对比表（Base / SFT / 27B）。
Acceptance: 128 题完成；生成参数在文档中写明（不能与 Qwen3-8B 的合同完全一致时，作为偏差记录）。
```

### T-011 Mac 轨迹测速

```text
Goal:       适配本机 Apple GPU，实测短、中、长轨迹，推算 E0/E1 共 2686 次评测耗时。
Allowed:    独立 MPS 诊断入口、依赖环境、复制既有模型/adapter/轨迹统计；CPU TEST 服务与 SSH 隧道；测速报告。
Must reuse: QwenPolicy、evaluate_policy、eval_formal.yaml 的生成参数、既有冻结 TEST 清单及原索引种子。
Forbidden:  改正式 CUDA 入口或冻结合同；合并诊断结果到正式 run；启动远端 GPU 推理/训练；动他人任务。
Acceptance: Base/SFT 各完成短中长各两题；报告每题时间、分层推算、样本及后端限制。
```

### T-012 GRPO Liger 融合损失

```text
Goal:       给 GRPO 加一个默认关闭的开关 grpo.use_liger_kernel，打开后用 TRL 1.12 自带的 LigerFusedLinearGRPOLoss，
            按块计算 lm_head 与损失，消除约 30K token 轨迹时一次性分配约 17.6 GiB 整段 logits 的 OOM。
Allowed:    src/training/grpo.py（GRPOSpec 字段 + 传给 GRPOConfig）；tests/training/test_grpo.py；
            新增 scripts/check_liger_grpo.py（GPU 正确性检查）；requirements-training.txt 增加 liger-kernel==0.8.5；
            experiments/deviations.md 追加依赖偏差。
Must reuse: TRL 1.12 的 use_liger_kernel 路径（env_mask → tool_mask 的损失掩码）；现有 GRPO 配置与测试。
Forbidden:  改变默认行为或已有 run 的 config 身份；改 max_context / G / 步数；启动正式 GRPO；升级 trl / transformers / torch。
Expected:   开关 + CPU 接线测试；check_liger_grpo.py 在小模型上对比标准路径与 Liger 路径。
Acceptance: 小模型上两条路径 loss 与 LoRA 梯度一致（含 tool_mask，accum=1 与 accum>1 都一致）；
            去掉 tool_mask 时 Liger 损失改变（证明掩码生效）；Liger 路径峰值显存明显更低；
            之后由学生在 AutoDL 用真实 8B 与最长轨迹做一次 admission 验收（T-011 之外）。
```

## 待拍板

- T-014 正式 GRPO 的规模档位（`docs/THESIS_SCOPE_AND_PLAN.md` 第 4 节 L0–L3）：按 sulab 4090D 实测（admission 4 步，每组 8 条 rollout 约 590–1340 s，平均约 1000 s，生成约 9 token/s），L0（200×32×8）约 70 天不可行，L1（50×16×8）约 9 天，L2（30×16×4）约 3 天。
- AutoDL 上 sulab 的公钥何时删除。

## Decision Log

- 2026-11-18 · 毕业论文范围以开题审核表为准：single_persona，E0/E1 必做，GRPO 视条件而定（学生确认）；见 `docs/THESIS_SCOPE_AND_PLAN.md`。
- 2026-11-18 · sulab 只跑评测类任务；训练（SFT 消融、GRPO）留在 AutoDL 96 GB 卡上，不写多卡并行。
- 2026-11-18 · 模型用 sulab 共享缓存里的 Qwen3-8B（快照 `b968826d`），三个元数据文件哈希与项目锁定值一致。
- 2026-11-18 · `review/advisor-followups-v2` 快进合入 `main`（`0377805`）；T-002 复核在合入后继续。
- 2026-11-18 · E0/E1 完整测试集在 sulab 立即运行，与 infomall PREREG33 共用卡 1（老师拍板）。
- 2026-11-18 · 共卡试跑 OOM，且使 PREREG33 的 q72c 每步从 91 s 变慢到 113–127 s；改为等 infomall 排队脚本全部结束、整卡空闲后再跑（老师选 B，不用 AutoDL）。
- 2026-11-18 · 不更换训练主模型；更大的开源模型只作零样本参考上限（T-010）。
- 2026-11-20 · 正式 GRPO 打开 `use_liger_kernel`，`train_grpo.py` 默认设 `expandable_segments:True`；Liger 连带的内核数值变化留档于 deviations.md（学生决定）。
- 2026-11-20 · `fingerprint_upstream.sh` 固定 `LC_ALL=C`，AutoDL 现有指纹不变（学生授权 Claude 自行修复）。
- 2026-11-20 · 编号撞车：Codex 的 Mac 测速与 Claude 的 Liger 都写作 T-011；看板上 Liger 改为 T-012。

## 2026-11-21 · T-013 / T-014 接收与 RTX-4 预算分析（Codex）

本轮由学生直接指派：在无卡模式下接收已有成果、只读检查 AutoDL 产物并分析两条 GRPO 路线预算；
不修改核心代码/冻结配置，不运行训练、评测、admission 或复做老师的测试，不连接 sulab。
Codex 在独立 `docs/t014-rtx4-intake-20261121` 分支完成本次子任务，交学生/Claude 复核。
本段仅补充本轮任务，不重排上方运行队列，不把 T-014 正式训练改为已启动。

- 接收报告与可独立执行的交接子任务：[T014_RTX4_INTAKE_20261121.md](T014_RTX4_INTAKE_20261121.md)。
- 沿用 T-012 已采纳 Liger 的决策，不重开数值等价性测试。
- T-013 的上传对象需按本轮用户要求先审查内容；文件小不代表适合代码仓库公开。未经审查的原始日志、逐轨迹数据、内部环境信息不入代码仓库。
- 当前用户要求保留 Direct 与 SFT-init 两条项目路线，执行机为 RTX-4（GPU 由用户开启）；不套用毕业论文最低档位或 sulab 时间作为 RTX-4 ETA。
- T-008 补充事实：本地已有 P0 提交 `2b50338`，RTX-4 有历史 cuda 4-step 产物；P0 未进入当前 main。此处不合并训练语义分支。
