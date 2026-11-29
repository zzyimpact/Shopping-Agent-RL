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
| T-004 | E0、E1 完整测试集（1343 题） | Done | Claude | 11-21 起四卡并行：主运行 + `--start-index` 分片（SFT 切点 860、基础模型 823），完成后 `merge_eval_shards.py` 合并；11-23 完成，学生已确认交接（Release `t004-full-test-v1`） |
| T-005 | 数据量消融：25% / 50% 子集 SFT + 固定 128 题评测 | Review | 学生（触发训练）→ Claude（评测） | sulab 4090D（2026-11-23 学生拍板，原定 AutoDL 96 GB）；子集用 `scripts/make_sft_subsets.py`，`scripts/sulab/run_sft_ablation.sh`；11-23 完成，r_succ SFT-25 0.117 / SFT-50 0.141（E1 0.281），报告 `experiments/results/t005_t014_fixed128/` |
| T-006 | 教师参考上限 | Backlog | Claude | 需要 Mac 上完整的采集目录（`state.sqlite` + `attempts/`） |
| T-007 | sulab 评测队列改为合规方式 | Done | Claude | 不调 `nvidia-smi`，用 `torch.cuda.mem_get_info` 查剩余显存，按 UUID 绑卡 |
| T-008 | GRPO P0 性能观测（未提交的 instrumentation） | In progress | 学生 | AutoDL `code/` 工作区，分支 `p0/grpo-throughput-instrumentation` |
| T-009 | 与导师确认 GRPO 决策日期与降级档位 | Backlog | 学生 | 见 `docs/THESIS_SCOPE_AND_PLAN.md` 第 4 节 |
| T-010 | 强模型参考上限：Qwen3.8-27B-FP8 零样本，固定 128 题 | Review | Claude → Codex | 需一张 ≥35 GB 空闲卡（PREREG33/34 之后）；vLLM 服务 + 复用教师 API 客户端 |
| T-011 | Mac MPS 短、中、长轨迹测速及 2686 次评测耗时推算 | Review | Codex → 学生 | 18 条实测＋32K容量探针；中心约5天，排期约一周；见 docs/MAC_EVAL_BENCHMARK.md，SFT长尾为敏感性情景 |
| T-012 | GRPO 显存：Liger 融合损失（不生成整段 logits） | Done | Claude → 学生 | 提交里写作 T-011（与 Mac 测速撞号）；已合入 main；正式配置已打开（学生 2026-11-20 决定），见 deviations.md |
| T-013 | 实验交接归档（小文件进 Git，原始文件作 Release 附件，超大文件列清单） | In progress | Claude → 学生 | `scripts/archive_runs.py` 已在少样本运行上试通；E0/E1 完整测试集已归档（Release `t004-full-test-v1`，报告 `experiments/results/t004_full_test/`）；SFT 数据量消融、GRPO 中途评测及 E0/少样本/E1 固定 128 题已归档（Release `t005-t014-fixed128-v1`，报告 `experiments/results/t005_t014_fixed128/`）；27B 参考（`t010-27b-reference-v1`）与准入/诊断/早期评测记录（`records-admission-early-evals-v1`）已归档；11-25 他人需用卡停机，GRPO 两条训练（含全部 checkpoint）与方案 B 完整测试集（含未完成部分）已归档（`t014-grpo-fulltest-handoff-v1`，`experiments/results/t014_grpo_fulltest/`） |
| T-014 | 项目级 GRPO：G8/K8/50，两条路线 | Review | 学生定协议 → Claude/Qoder 执行 → 学生复核 | 两条训练路线均已完成 50/50 updates；SFT-init 正式 full-test 已完成（Rsucc 0.282）。Direct 于 2026-11-26 从 checkpoint-44 恢复至 Ascend，11-27 完成 final adapter 与 checkpoint-50；正式 full-test 当前为 506/1343 的连续有效前缀，`complete=false`，11-28 23:45 按学生安排停止并取回，后续从 manifest_index=506、episode_seed=507 续评。详见本文件 2026-11-28 交接节与 HANDOFF |
| T-015 | 复核 PR #1（评测分片、合并脚本、sulab 脚本入库、27B 诊断配置） | Done | Claude → Codex | 分支 `feat/eval-start-index-T004`；Codex 无 GitHub 账号，结论写 NOTES-codex 并在 PR 留言（学生转贴）；重点：续跑身份、合并校验、`run_queue.sh` 等卡判断；2026-11-21 Codex 已复核，请求修改（2 P1 / 2 P2），见 NOTES-codex；Claude 已修复四项；2026-11-21 Codex 再复核 da515f0 通过，0 回归，待学生确认合并（见 HANDOFF 末条） |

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

- T-014 历史档位讨论（已由2026-11-21下述G8/K8/50决策回答；历史预算保留，不是GPU授权）：（`docs/THESIS_SCOPE_AND_PLAN.md` 第 4 节 L0–L3）：按 sulab 4090D 实测（admission 4 步，每组 8 条 rollout 约 590–1340 s，平均约 1000 s，生成约 9 token/s），L0（200×32×8）约 70 天不可行，L1（50×16×8）约 9 天，L2（30×16×4）约 3 天。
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
- 2026-11-21 · T-004 用 `--start-index` 分片在空卡上并行（学生批准）；合并后的 run 含两个提交（`0377805` / `9de457c`），评测路径相同，论文不另作说明（学生决定）。
- 2026-11-21 · T-010 另跑 27B 放宽 `max_new_tokens=1024` 的诊断，只作诊断、不进正式表（学生决定）。
- 2026-11-21 · sulab 运行脚本纳入仓库 `scripts/sulab/`（学生决定）；仓库为源头，正在运行的脚本不覆盖。
- 2026-11-21 · Codex 再复核 `da515f0` 通过，PR #1 合入 main（学生确认）。

## 2026-11-21 · T-014 项目级方案已定，GPU 使用授权待老师决定

- 学生明确批准 single_persona、Qwen3-8B、G8/K8/50、Liger，两条独立路线；本轮 Codex 只准备配置与交接，交学生/Claude复核。
- 单路线64轨迹/update、3200轨迹、400 task groups；两路线合计6400轨迹。原G8/K32/200配置与记录保留，不称论文规模完整复现。
- checkpoint每10步；10/25步只读健康报告不暂停，50步总结归档；正常单卡先完成SFT-init全部50步再考虑Direct。
- **GPU授权仍为PENDING**：只有老师可分配卡、时间与并发数。禁止发现空闲即启动、排队、监听或把本任务加入已有自动队列；两卡仅是供老师考虑的偏好。
- 本轮方案不构成对历史“sulab只跑评测”资源限制的无条件解除；老师明确授权对应GRPO路线和资源后才可执行。此前评测等卡授权不延伸到GRPO。
- 当前协议与老师Agent直接交接入口：[T014_GRPO_G8K8_U50_HANDOFF.md](T014_GRPO_G8K8_U50_HANDOFF.md)。
- 上轮接收报告 `4d18f34` 原样纳入本分支：[T014_RTX4_INTAKE_20261121.md](T014_RTX4_INTAKE_20261121.md)，其历史候选预算不覆盖本次决定。

### T-014 本轮准备子任务合同

Goal: 准备两路线独立配置、checkpoint/低干扰报告方案，发布协作说明。
Allowed: 配置新增、协作文档与deviation追加、CPU配置验证；commit/push独立分支。
Must reuse: 现有TRL/Liger训练入口、任务调度、metrics.jsonl、resume与TRAIN隔离合同。
Forbidden: 启动/自动排队训练，决定GPU数量，修改核心训练逻辑、reward/loss/sampling/evaluator，扩大100步，覆盖历史记录。
Acceptance: 配置解析为G8/K8/U50/m1/accum64、两init分开，原formal不变；GPU授权边界醒目；监控能力缺口如实记录。

### T-013 继续接收已有成果

沿用既有归档任务，不新增重复编号、不重跑实验：交接Liger A/B已有配置、console、metrics、checkpoint索引；
更新Base/SFT full-test、few-shot、T-010最新时间戳/summary与归档链接。最新main已有T-004分片合并与T-015复核完成，
但不把合并脚本完成当成评测结果已完成。详细待交清单见本轮handoff。

## 2026-11-21 · T-014 老师资源授权（Claude 记录）

- 老师原话：“如果可能，4张空闲gpu卡都用上。”“可以，2张训练2张评测，先跑Direct”。即 sulab 4 卡：2 张训练（每路线单卡单进程），2 张评测（27B 诊断、checkpoint 中间评测）；当前评测跑完后先启动 Direct。
- 协议不允许多卡训练单条路线，4 卡全用于训练需改方案，未做。
- SFT-init 阻塞：正式 SFT run_manifest 记录的基础模型路径为 AutoDL 的 `/root/autodl-tmp/Qwen3-8B`，sulab 模型在 HF 缓存，`validate_lineage` 必然拒绝。可选方案（待老师/学生定）：sulab 上由管理员建同名软链接（不改代码），或经合同修改校验以认可 `SHOPRL_REMOTE_ROOT` 映射。未解决前不启动 SFT-init。
- 2026-11-22 · T-014 TRAIN 服务若崩溃，自动重启服务并从最近的 checkpoint 续跑，每路线最多 3 次；非服务故障不续跑（老师决定，选项 1）。27B 诊断等评测卡空出后再跑（老师决定）。
- 2026-11-22 · T-014 两条路线在 checkpoint-10 存完后改为每 2 步保存一次（学生要求）；只改保存间隔，不改训练数值。续跑时的身份校验只放宽 `grpo.save_steps` 这一项。
- 2026-11-23 · T-005 数据量消融在 sulab 两张评测卡上训练（学生拍板，改变 2026-11-18“训练留在 AutoDL”的安排）；SFT 冻结门禁新增子集通道（`--ack-frozen T-005`）：子集须由 `make_sft_subsets.py` 从冻结全量清单生成，沿用全量 GPU 准入报告，超参数与 E1 相同，更新步数按子集数量（84 / 168）。

## 2026-11-28 · T-014 Direct GRPO Ascend 续训与部分 full-test 交接

- Direct 同一个 run 已完成 50/50 updates。第 45–50 步在 Ascend 910B4 从完整 checkpoint-44 恢复，使用 `liger-eager + SDPA`、主存 saved-tensor offload 和既定跨设备 RNG 处理；没有重算第 43–44 步，也没有从 adapter warm start。
- 学生明确授权此阶段 `save_steps=1`；checkpoint-45…50 都包含 adapter、optimizer、scheduler、trainer、RNG 和任务进度。六步实测约 12 小时 07 分。final adapter 与 checkpoint-50 已在本机逐文件校验。
- 正式评测沿用原 1343 题 manifest 和生成合同。多次实例重启均按完整前缀 `--resume`，没有把未完成题计为模型失败。2026-11-28 23:45 按学生决定停止时共有 506/1343，`complete=false`；唯一 error 为人工 `KeyboardInterrupt`，`infrastructure_errors=0`。
- 部分指标仅用于进度监控：Rsucc 0.11067193675889328，不得写成最终 Direct full-test 结果。下一题为 manifest_index=506、episode_seed=507、task_id=941032515498，剩余 837 题。
- 最终远端快照共 50 个文件、24,488,654 字节，与远端 SHA-256 全部一致；本机交接根目录 `/Users/zzy/Desktop/Coding/shop-rl/direct-grpo-ascend-20261126/`，包含压缩归档及 `HANDOFF.json`。训练和已评数据均已取回，Ascend 可安全关闭。
- 本轮 Git 仅更新 README、协作与偏差记录，并保留 `ascend/direct-grpo-44` 代码分支；不把权重、checkpoint 或逐题运行数据提交到仓库。
