# T-014：G8/K8/50 双路线项目级 GRPO 交接（2026-11-21）

> **给老师 Agent：本文件批准的是实验协议与准备工作，不是 GPU 使用许可。**
> **TEACHER_GPU_AUTHORIZATION: PENDING；TRAINING_STARTED: NO。**
> 不得因看到本任务、发现空闲卡或旧评测队列结束而启动、排队、监听或自动调度GRPO。
> 老师明确决定路线、GPU UUID/数量、时间窗口及并发安排后，才可在该授权范围执行。
> 不修改正在运行的任务，不把GRPO加入 `scripts/sulab/run_queue.sh` 等现有评测队列。

## 1. 接续进度：无需重新读历史对话

本轮基于 `main@533f8ed`，包含最新PR #1合并 `a6fd326`、T-015复核和T-004合并等待脚本。
这些是评测工程进展；尚无本轮直接可读的最终full-test结果，不据此认定评测已完成或失败。

上轮 `4d18f34` 的 `T014_RTX4_INTAKE_20261121.md` 原样纳入本分支，作为历史接收/预算报告。
该报告里的K16等候选及先做RTX-4计时建议不再是本轮执行方案；本次已选K8/U50，资源由老师决定。
T-012 Liger已合main、正式采用；真实Qwen3-8B长序列探针与4-step online admission作为已有成果接收，
不重新运行、不重新数值审计。缺原始产物只列T-013交接待办。

## 2. 已批准协议：project-grpo-g8k8-u50-v1

| 项目 | 两路线共同约定 |
|---|---|
| 场景/模型 | single_persona / Qwen3-8B |
| G / K / optimizer updates | 8 / 8 / 50 |
| microbatch / accumulation | 1 / 64（GRPOSpec推导，不写未知配置键） |
| 规模 | 每步64轨迹、每路线3200轨迹/400 task-group exposures；两路线6400轨迹 |
| 任务 | 同一TRAIN manifest及hash、seed=1、同一400项task schedule/hash；3323任务一轮内不放回 |
| reward / loss | strict alpha=1；GRPO、beta=0、scale_rewards=group |
| Liger | true；沿用已接收的0.8.4及固定TRL/Transformers版本 |
| 上下文/行动/生成上限 | 32768 / 30 / 512 |
| sampling | 沿用formal：non-thinking、temperature=1、top_p=1、top_k=0、min_p=0 |
| optimizer / LR / scheduler | 沿用adamw_torch、1e-6、linear、warmup=0；默认horizon=max_steps=50 |
| LoRA | Direct fresh r8/alpha16/qkvo；SFT-init继续已完成SFT final adapter |
| 日志/checkpoint | logging_steps=1；save_steps=10：10/20/30/40/50 + final |

独立覆盖配置（通过现有 `--config` 合并，不替换原formal YAML）：

- `configs/training/grpo_project_g8k8_u50_sft_init.yaml`：init=sft_adapter。
- `configs/training/grpo_project_g8k8_u50_direct.yaml`：init=base。

配置不含机器路径或自动启动逻辑。两者只在init不同；同一源码SHA下继承同一formal其余参数。
原 `configs/training/grpo.yaml`、`configs/spec/project.yaml`、DESIGN 的G8/K32/200保持不变；
本协议不声称论文原规模复现，差异已追加 `experiments/deviations.md`。
没有批准100步、G/K变更、16K、batching或算法调整；不用 `--admission`、`--scheduler-horizon`。
两路线固定相同任务身份/顺序，不要求不同初始策略生成相同token轨迹。

## 3. 资源安排：只能由老师决定

- 两张卡获批：可考虑每卡一条独立单进程路线，并行与否仍由老师决定；每进程只可见其获批的一张卡，WORLD_SIZE=1，非分布式训练。
- 一张卡获批：优先SFT-init正常连续完成50步；Direct只是后续计划，不创建自动队列。不得在第10步主动切换Direct；它的启动也须在老师明确批准的安排内。
- 暂无资源授权：保持计划，不监视空闲、不启动TRAIN服务/训练进程、不预占卡。
- 历史评测等卡规则不构成GRPO资源授权；本轮不是无条件解除旧“sulab只跑评测”的边界。

两路线使用独立run目录、console日志、metrics、checkpoints和ShopEnv会话。每条trajectory由现有
`env_factory`及现有任务级多会话协议创建独立session，不能共享/reset其他run的session。
同一TRAIN服务仅在其多session合同与老师许可下共用；若需要独立服务，由老师批准安排，不碰TEST服务。
推荐逻辑Run ID（不是已创建目录）：
`project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1`、
`project-grpo-g8k8-u50-v1-direct-single_persona-seed1`。

## 4. 启动前需要老师Agent准备/回复（没有GPU权限时只做静态准备）

1. 记录老师资源授权证据：获批路线、GPU、时间、可否并行/后续Direct启动条件；未批准则停在计划状态。
2. 固定本配置所在代码commit和实际resolved config，核对两路线共同参数、TRAIN manifest与schedule hash；记录依赖与allocator值，不覆盖运行中的checkout。
3. 确认已有模型与正式SFT final可用，提供SFT run_manifest和adapter来源/hash；不重新训练或下载另一套权重替代。
   现有 `validate_lineage` 会严格比较SFT manifest内base/tokenizer的绝对路径，并要求adapter在所声明run的checkpoints下。
   sulab路径若不同，先报告阻塞，提出获批的路径兼容/既有映射方案；不得篡改冻结SFT manifest或跳过lineage校验。
4. 明确TRAIN endpoint（health必须满足现有入口的train、multisession及source fingerprint合同）和manifest路径；不能拿TEST或评测端口替代。
5. 各自确定新output目录和console保存位置，保留10/20/30/40/50完整恢复点。启动前确认磁盘空间及已存在目录，不能覆盖旧run。
6. 由获授权执行方填入 `--model-path`、`--tokenizer-path`（如需）、`--train-task-manifest`、`--endpoint`、`--output-dir`；
   SFT路线另传 `--sft-run-dir`、`--adapter-path <该run/checkpoints/final>`；Direct不传adapter/SFT路径。
   本交接不附可误触的自动启动/等卡脚本，不代表上述路径已经在sulab核实。

K8在48GiB上的完整多组窗口未被原K1 admission覆盖；保留为已知风险，不为本轮交接自动重跑探针。
遇到真实运行问题按第6节处理，不擅自缩context/microbatch或改变合同。

## 5. 无中断、低干扰报告

报告由训练进程之外的CPU读者在获批训练后读取既有 `metrics.jsonl`、console和已经完整写出的checkpoint；
不增加generate、评测或GPU探针，不暂停/重启训练，不写回训练日志。读者忽略正在写的末尾半行并下次重读。
读取频率用分钟级即可；10/25/50阈值报告一次，落在独立报告文件并写清数据截止step/时间，迟到报告不阻塞训练。
本轮只设计此流程，不部署后台监控或修改callback。老师Agent可手动按阈值读取；若要自动报告，先提供只读CPU方案，
不得把报告脚本变成自动启动训练的队列。缺少字段标NOT_RECORDED，不为报告修改核心训练逻辑。

配对规则：rollout事件 `update_index` 为零基，第10次update对应9；update/trl事件 `step` 为一基。
仅纳入已有匹配update完成的rollout，不把正在生成或失败的下一步算作完成；恢复/重试时按step、schedule和日志来源区分，不简单累加行数。

| 报告项 | 现有来源、定义与限制 |
|---|---|
| 数量与任务 | update.step、rollout task_ids/schedule_indices；10步=80组/640轨迹，25步=200组/1600轨迹，50步=400组/3200轨迹（无重试时） |
| reward均值及趋势 | rollout.reward_mean/reward_std；报告累计及最近5个完成updates，避免只挑成功组 |
| 组内variance/零优势 | group_reward_std是组内标准差的均值，不能平方当作平均方差；精确逐组variance未保存则NOT_RECORDED。zero_variance_group_fraction在当前group-relative合同下作为零优势组比例，注明定义 |
| grad_norm/有效更新 | trl日志grad_norm（若有）、LR、loss。正式模式无逐步LoRA hash；10/20/30/40/50 checkpoint完成后用CPU比较相同名字LoRA张量，SFT-init可与来源adapter比较，Direct首个保存点前更新仅有间接证据。25步用20与10作最近已保存变化证据，不能声称精确测了25步参数差。文件hash不同不等同有效学习，有动量时零优势步也可变参数 |
| invalid action | invalid_rate是以trajectory为分母的invalid_action终止率；malformed_rate分开报。不冒充每次环境action的无效率，后者现有聚合不支持 |
| loss/异常 | trl loss、grad_norm与console异常；检查可见NaN/Inf，但不能称每个张量都已检查。loss不必单调下降 |
| 耗时/吞吐 | rollout_wall_s、generation_wall_s、environment_wait_s、update_wall_s；后者包含forward/loss/backward/optimizer/Trainer，不是纯backward。optimizer_update_wall_s是同值别名，不相加。64/(rollout+update)估算训练轨迹/s，保存/启动另计；原trajectories_per_hour仅rollout口径 |
| 显存 | update事件gpu_peak_allocated_bytes/reserved为该step混合峰值，含rollout+update；不是P0分阶段显存。当前main无P0/Liger适配，不把缺失timer报0 |
| ETA | 用本路线近期完整step时间中位数与范围×剩余步数，另注明保存/服务/长尾；不套用另一init、另一GPU或generation token/s |

- **Update 10**：上述完整健康度报告；无重大问题继续至50，不暂停、不切到Direct、不触发全量eval。
- **Update 25**：简短趋势（最近窗口与早期对比、异常、ETA）；checkpoint按10的节奏，不为25另暂停。
- **Update 50**：训练总结；checkpoint-50含optimizer/scheduler/RNG/Trainer恢复状态，final为adapter导出，二者用途不同。
  记录退出状态、实际steps/任务数、代码/配置/manifest/schedule/来源adapter hash、metrics/console、checkpoint清单与校验和，交T-013归档。

恢复必须使用本run完整checkpoint与同一config/schedule身份，不拿final做训练恢复，不把50改100。
不用 `--admission` 来获得LoRA hash或绕过续跑限制。已有step10等checkpoint允许故障后恢复，非要求主动停训练。

评测沿用 `eval_formal.yaml`、同一fixed128及最终full-test协议、TEST隔离。现有Trainer `eval_strategy=no`，
10/25报告不触发评测。项目原每20步fixed128与最终full-test的评测计划保持记录，但执行仍需老师另行安排资源；
可以对已保存20/40等checkpoint及最终50在获批时评测，不为此暂停训练或额外抢卡。
若未执行中间评测，明确标PENDING，不擅自宣布取消或完成；最终两路线使用同一评测协议。

## 6. 重大问题与提前停止

学生允许严重且短时无法修复时提前停止：持续OOM/反复崩溃、NaN/Inf或明显优化异常、
较长窗口几乎全零奖励/零优势且无有效学习信号、K8严重不稳定、其他持续浪费GPU的问题。
老师Agent结合连续窗口、grad_norm/参数变化和任务难度合理判断；保留日志与最近完整checkpoint，
记录原因、最后完成step、影响与建议，向老师及学生报告；不循环重试消耗资源。

少数零奖励组、loss不下降、前10步reward未明显上涨，均不单独构成失败或停止理由。
改变G/K/U、reward、算法、sampling/评测协议或扩大100步需另行同意。

## 7. T-013 既有产物交接（不重跑，不影响当前评测）

| Owner / Task | 要交什么 | 为什么/已有信息 | 优先级 |
|---|---|---|---|
| 老师Agent / T-013接收T-012 | Liger A/B现存参数、manifest、console、metrics、版本、checkpoint索引/hash或受控附件 | A/B成果已接收；补来源与位置，不要求重做测试 | P0 |
| 老师Agent / T-013接收T-004/T-003/T-010 | 最新带时间戳状态、run IDs、已完成summary、分片合并来源和归档链接 | main已有分片合并代码，不等于所有评测已结束；已有few-shot试归档 | P1 |
| 老师Agent / T-014 | 如已有，补rollout/update时间与长度摘要及来源；没有则UNKNOWN | 不为时间估计追加GPU实验 | P1 |
| 老师Agent/学生 / T-013 | Release/受控存储位置、访问权限、checksum；大checkpoint先给索引 | 小文件也须审查；原始日志/个人信息/受限数据不直接入代码仓库 | P1 |

全部交接任务无需GPU、无需中断现有运行；不自行新建Artifacts仓库或上传大文件。

## 8. 交回给学生的最小回复

1. 本协议/配置已读，确认不会自动使用GPU；老师资源授权仍待决定或附明确已获授权范围。
2. 两路线静态准备状态：固定版本、路径/lineage、TRAIN合同、独立目录、报告安排；列出阻塞。
3. 既有实验最新状态及产物索引；无需重新生成实验。

**当前交付仅为可解析的协议配置与协作说明；未部署、未启动、未创建训练自动队列。**
