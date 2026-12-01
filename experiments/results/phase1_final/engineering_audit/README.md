# WP02 §1 工程审计（代码审计）

审计对象：`main@4ebb826`，以及正式运行实际用到的非 main 代码（`origin/ascend/direct-grpo-44@dd1d8f3`、`origin/closeout/direct-eval-obslog@624c921`）。
方式：只读。没有修改代码、配置或历史结果；没有连接 sulab 或任何远程机器；没有启动 GPU 任务。
范围之外的依赖：TRL 1.12.0 只读源码（`pip download trl==1.12.0`），Qwen3-8B 的公开 tokenizer/config 文件（哈希与仓库 `MODEL_METADATA_SHA256` 完全一致），交接包 `phase1-final-audit-handoff-v1` 中的只读记录。

本文区分三类陈述：**事实**（代码、源码或记录可直接核对）、**推断**（有依据但未经实验）、**待验证**（给出最小验证方法）。
另外三个子审计的结论直接引用、不重复：Teacher 数据见 `../teacher_audit/`（TA-xx），训练记录见 `../training_audit/`（TR-xx），评测证据见 `../eval_audit/`（EV-xx）。

---

## 0. 结论先行

**没有发现会推翻正式结论的 blocker。**
已完成的 full-test 结果（Base 10.28 → SFT 27.10 → SFT-init GRPO 28.22 Rsucc）在代码层面的计分、聚合、续跑和合并都是正确的；任务游标、调度和冻结数据身份都已复核通过。

有 5 条 **important** 发现，影响论文怎么写、怎么解释，不影响已报告数字的正确性：

| ID | 一句话 | 受影响 | 状态 |
|---|---|---|---|
| EA-01 | SFT 训练格式没有空 think 块，评测生成前缀却有（`<think>\n\n</think>\n\n`），训练与推理格式不一致 | E1、SFT-25/50、SFT-init GRPO 的初始化及其评测 | 机制已证实；影响大小待验证 |
| EA-02 | GRPO 的追加式 token 流在每个历史 assistant 回合前都保留空 think 块，评测重新渲染的历史里没有，训练上下文与评测上下文不一致 | 两条 GRPO 及其评测 | 机制已证实；影响大小待验证 |
| EA-03 | TRAIN 环境没有按任务固定 RNG：隐藏的 `price_upper` 每次 reset 从全局随机流抽取，同一 GRPO 组的 8 个副本面对的隐藏价格约束可能不同 | 两条 GRPO 的奖励信号 | 机制已证实（代码）；可以解释 TR-04 |
| EA-04 | Direct GRPO 第 45–50 步与 Direct 评测用的 Ascend 代码不在 main 上，`shoprl_liger` 只在交接包中 | Direct final adapter 与 Direct full-test | 已证实 |
| EA-05 | 环境服务 JVM 约 26 小时崩溃一次，更可能是项目服务的线程模型（Flask `threaded=True` + JNI 线程不解除）引起，不是“与本项目代码无关” | 基础设施：重算与中断，不污染指标 | 怀疑 |

### 0.1 两个最需要关注的正确性风险（非 blocker）

**EA-01 / EA-02：三套上下文格式。** 用真实 Qwen3-8B tokenizer 复现（`probes/format_probe.out.txt`）：

```text
SFT 训练：  ...<|im_start|>assistant\nThought: a\nAction: search[x]<|im_end|>\n<|im_start|>user\nOBS2<|im_end|>\n<|im_start|>assistant\nThought: b ...
评测第2轮： ...<|im_start|>assistant\nThought: a\nAction: search[x]<|im_end|>\n<|im_start|>user\nOBS2<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
GRPO第2轮： ...<|im_start|>assistant\n<think>\n\n</think>\n\nThought: a\nAction: search[x]<|im_end|>\n<|im_start|>user\nOBS2<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```

- 事实：三者不同。SFT 目标前面没有空 think 块；评测只有当前回合有；GRPO 每个回合都有。原设计文档承认 GRPO 与评测不同（`docs/ENGINEERING_ROUND_C_GRPO_INTEGRATION.md:88-90`，`src/training/eval.py:63-67`），但 `experiments/deviations.md` 没有把它们记为训练/推理分布差异。
- 推断：每回合只差几个 token，Qwen3 又是混合思考模型，影响大概率较小。对 SFT 来说方向偏保守（收益可能被低估）；对 GRPO 来说，它是“GRPO 收益很小”（TR-05/TR-07）的一个尚未排除的候选因素，但不能当作已证明的原因。
- 受影响的 run：`sft-single-persona-full32k-4epochs-v1`、`sulab-sft-single-persona-frac0{25,50}-32k-4epochs-v1`、`project-grpo-g8k8-u50-v1-{direct,sft-init}-single_persona-seed1`，以及它们的 fixed-128 和 full-test 评测。
- 最小验证（离线，单卡约 10 分钟，不需要环境）：对 E1 final 和 GRPO final adapter，在 50 条冻结 TRAIN 轨迹上做 teacher forcing，比较两种渲染下 assistant token 的平均 NLL：(a) 原样；(b) 每个 assistant 回合前插入空 think 块，且标签不覆盖插入部分。若差异小于约 0.02 nat/token，可认为影响可以忽略。GRPO 还可以在 fixed-128 上用追加式 token 流评测做一次配对比较。

**EA-03：TRAIN 奖励含不受策略控制的随机成分。**

- 事实：`scripts/remote_teacher_env_service.py:62-66` 只在 TEST 下启用任务级 RNG。TRAIN 下，上游 `goal.py:77` 在每次 reset 时用全局 `random` 抽取隐藏的 `price_upper`，`r_price = price <= price_upper`（`goal.py:234-236`）。这个上限不出现在策略可见的指令里，指令只写“约 X 元”。
- 后果：买到目标商品时 `r_price` 恒为 1（上限至少比目标价高一档），所以 Teacher 的接受判定和 `r_succ` 基本不受影响。买到非目标商品时，`r_price`（因而 `r_strict`）会因副本而异，这部分噪声直接进入组内优势。TR-04 观察到“策略采样逐 token 相同、奖励不同”，与这个机制吻合（推断：逐轨迹记录缺失，无法逐条确认）。
- 最小验证（CPU，无模型）：起一个 TRAIN 服务，对同一 task_id 连续 reset 8 次，记录服务端的 `goal.price_upper`。

---

## 1. 项目技术全景

### 1.1 真实架构与端到端数据流

```mermaid
flowchart LR
  subgraph UP[上游依赖：ShopSimulator（未 vendored，源码指纹 2c8373d7…）]
    WAS[web_agent_site<br/>engine/goal/env + Lucene(JVM)]
    CAT[Catalog-Fine + 官方 TRAIN/TEST 清单]
  end
  subgraph SVC[项目服务层 scripts/remote_teacher_env_service.py]
    API[/Flask: /reset /step /release /health<br/>split 准入 · 会话槽 · 全局锁/]
    RNG[TEST 专用任务级 RNG<br/>src/env/evaluation_rng.py]
    OBS[策略可见观察<br/>src/rollout/protocol.py]
    PSAFE[persona 字段过滤 _safe_persona]
  end
  subgraph COL[Teacher 采集 src/rollout/]
    TC[teacher_client（API 模型混合，TA-01）]
    FC[formal_collector：Pass A/B/C 调度<br/>接受=done+购买+r_succ=1+无循环+非重复]
    LED[(storage: state.sqlite + attempts/ + accepted/)]
  end
  subgraph FRZ[冻结 scripts/freeze_sft_dataset.py]
    GATE[离线门：invalid_terminal / target_id_exploitation / 32768]
    SAN[persona-policy-sanitizer-v1]
    DS[(single_persona_budgeted_v1<br/>2659 条，sha e61bb451…)]
    SUB[(25%/50% 嵌套子集 make_sft_subsets.py)]
  end
  subgraph SFT[SFT src/training/sft*.py + scripts/train_sft.py]
    MASK[Qwen 模板 + offset 级 assistant 掩码]
    G32[ORIGINAL_FULL_32K 门控]
    TRLS[TRL SFTTrainer + PEFT LoRA r8/α16]
  end
  subgraph RL[GRPO src/training/grpo.py + scripts/train_grpo.py]
    SCH[固定任务调度 seed=1（400 组）]
    ROL[AgentRollout + TokenTrace<br/>真实多步、env_mask]
    TRLG[TRL GRPOTrainer（rollout_func）<br/>Liger 融合损失 / Ascend liger-eager]
  end
  subgraph EV[评测 scripts/eval_policy.py + src/training/eval.py]
    POL[QwenPolicy 非思考采样<br/>逐题 seed=1+index]
    AGG[episodes.jsonl / summary.json]
    MRG[merge_eval_shards / merge_cross_backend_eval]
  end
  CAT --> WAS --> API
  RNG -.TEST.-> API
  API --> OBS --> TC
  PSAFE --> TC
  TC --> FC --> LED --> GATE --> SAN --> DS --> SUB
  DS --> MASK --> G32 --> TRLS --> ADP1[(SFT adapter)]
  SUB --> MASK
  SCH --> ROL
  API -- TRAIN 5100 --> ROL --> TRLG --> ADP2[(GRPO adapter)]
  ADP1 -- SFT-init --> TRLG
  ADP1 --> POL
  ADP2 --> POL
  API -- TEST 5200 --> POL --> AGG --> MRG --> ARC[(Release/交接归档)]
```

数据流（一句话版）：上游任务与 persona → 服务层生成策略可见的观察 → Teacher API 采集（TRAIN）→ 接受规则 → 离线冻结（2659 条）→ SFT（32K，336 updates）→ 在线 GRPO（TRAIN 服务，G8/K8/50，逐组真实多步交互）→ checkpoint/final adapter → TEST 服务上按逐题 seed 做 held-out 评测 → 分片/跨后端合并 → Release 与交接包归档。

### 1.2 自研与依赖的边界

| 层 | 依赖（不审第三方内部） | 项目自研（本次审计对象） |
|---|---|---|
| 环境 | ShopSimulator `web_agent_site`（goal/engine/scorer/Lucene JVM），未 vendored，经 `apply_shopsim_catalog_compat.py` 打 query 兼容补丁 | HTTP 服务、split 准入、多会话槽、TEST RNG 作用域、策略可见观察投影、persona 过滤 |
| Agent 协议 | 上游动作解析 `_extract_action_from_response`/`parse_action`（服务端仍以上游为准） | `rollout/protocol.py` 镜像解析、`training/rollout.py` 终止/错误分类 |
| 采集 | OpenAI 兼容 API | 调度、接受、去重、续跑、账本 |
| SFT | transformers 4.57.6、TRL 1.12.0 `SFTTrainer`、PEFT 0.19.1 | 投影、清洗、offset 掩码、32K 门控、run 身份 |
| GRPO | TRL 1.12.0 `GRPOTrainer`（优势、损失、优化全部在 TRL）；liger-kernel 0.8.4 | `rollout_func` 胶水、元数据桥、TokenTrace、调度、谱系校验、Ascend 恢复（分支） |
| Reward | 上游 `goal.get_reward` | 八项指标命名与 strict 组合（不重新评分） |
| 评测 | transformers `generate` | 逐题 seed、续跑、分片、合并、诊断 |

---

## 2. 模块级发现

以下每条都对应 `findings.csv` 中的一行。

### 2.1 环境与 Agent（`scripts/remote_teacher_env_service.py`、`src/env/`、`src/training/rollout.py`）

- **会话与释放（事实，正常）**：每条轨迹都新建会话，在 `finally` 中先 release 再 close（`rollout.py:173-183`）。服务端在全局 RLock 内解析会话，避免 release 与 step 竞争（`service:359-363`）。
- **错误分类（事实，正常）**：HTTP 4xx 中的 `invalid_action`/`malformed_action` 记为策略失败，其余一律视为基础设施错误并抛出（`teacher_env_client.py:55`、`rollout.py:154-155`）。评测把 `TeacherEnvError` 记为 `infrastructure_error`，被中断的题在续跑时从头 reset（`eval.py:247,255-256`）。GRPO 中出现基础设施错误时整次训练退出、从 checkpoint 恢复，不会把它当作 reward=0。
- **终止规则**（EA-08）：格式错误或无效动作立即终止，与上游提示词“无效操作页面不变”的说法不一致。规则对所有模型一致，但会显著压低 Base 的 Rfinish。
- **上下文边界（事实，正常）**：评测在剩余预算 ≤0 时不调用模型；预算被压缩导致截断时不解析、不执行动作（`policy.py:164-181`、`rollout.py:132-140`）。GRPO 在前缀达到 32768 时结束，被截断的回合不执行（`token_trace.py:32-39`、`rollout.py:107-118`）。
- **泄漏防护**（EA-10）：清洗和断言都基于键名或字面量。TRAIN 冻结数据的值级检查为 0（TA-02）；TEST persona 的值无法在本机核对。
- **JVM 稳定性**（EA-05）。
- **TEST RNG 冷/热启动**：服务重启后第一题的会话构造使用 `runtime` 作用域（`service:269`），其余题使用 `session` 作用域。仓库有夹具测试 `test_runtime_goal_session_restart_and_order_independence`（本机缺 `SHOPSIM_RNG_SOURCE`，被跳过）；EV-16 的重跑证据未见影响。
- **TRAIN RNG**（EA-03）。

### 2.2 数据采集、筛选与冻结（`src/rollout/`、`scripts/freeze_sft_dataset.py`）

- 接受规则（`formal_collector.py:353-388`）：`done`、有购买 ASIN、八项奖励键齐全、`r_succ==1`、无确定性死循环、与同任务已接受轨迹不完全重复。**没有**检查“购买 ASIN = 目标 ASIN”，这一步由冻结门补上（`freeze_sft_dataset.py:111-112`，剔除 4 条，TA-06）。
- `target_id_exploitation` 门（`freeze_sft_dataset.py:41-56`）是启发式规则：用 ASIN 搜索，或 assistant 文本同时出现 ASIN 和“用户ID”。剔除 10 条，其中 1 条是保守误剔（TA-07）。
- persona 清洗在 SFT 投影阶段重新执行（`sft_data.py:56-69`），历史 accepted 原文不改。本机挂载交接数据后，`test_actual_full_projection_equals_frozen_corpus` 通过，即投影结果逐条等于冻结语料。
- 计数口径、模型混合、历史 ID 泄漏等数据层结论见 TA-01～TA-16，这里不重复统计。

### 2.3 SFT（`src/training/sft_data.py`、`sft.py`、`sft_formal_gate.py`、`scripts/train_sft.py`）

- **监督边界（事实，正常）**：用快速 tokenizer 的字符 offset 只标注 assistant 内容和该回合的 `<|im_end|>`；角色头、观察和模板空白都被掩掉。模板渲染与逐块拼接必须完全相等，token 跨越边界时直接报错；`<|im_end|>` 的数量必须等于 assistant 回合数（`sft_data.py:170-219`）。TRL collator 会原样使用显式 labels（TRL `sft_trainer.py:405,476`），不会退回全序列训练。
- **长度处理**：超过 `max_length` 时报错，不做截断（`sft_data.py:206-207`）。
- **32K 路线**（EA-12）：正式 E1 是 ORIGINAL_FULL_32K，2659 条、336 updates、commit `7c028f79`、工作区干净。16K/12K 只是 OOM 时期的候选诊断视图，正式门控会拒绝；`deviations.md` 第 2 节的 16K/12K 段落是历史候选，不能写成正式配置。
- **batch/累积**：microbatch 1 × 累积 32，单卡；每 epoch 采用 ceil 语义，最后一次 update 只有 3/18/25 条样本（EA-17，TR-11）。
- **格式**（EA-01）。

### 2.4 GRPO（`src/training/grpo.py`、`token_trace.py`、`policy.py`、`scripts/train_grpo.py`）

- **真实多步 rollout（事实）**：TRL 的 `RepeatSampler` 把每个调度任务重复 G=8 次；`group_metadata` 断言每组 8 行属于同一个 `schedule_index`（`grpo.py:109-117`）。每行开一个新的环境会话，完整交互直到终止（`grpo.py:172`）。每次 update = K=8 组 × G=8 = 64 条轨迹，累积 64 个 microbatch，50 次 update 共 3200 条轨迹。
- **token 归属（事实，正常）**：只追加采样得到的 ID，不对生成历史重新 tokenize；观察 token 与模板前缀 `env_mask=0`，采样 token `env_mask=1`。TRL 1.12 把 `env_mask` 当作 `tool_mask` 使用，`loss_mask = completion_mask * tool_mask`（TRL `grpo_trainer.py:2289-2291,2515`）。
- **reward/advantage**：奖励函数直接透传轨迹的 `r_alpha`（=r_strict）（`grpo.py:131-133`），优势是 TRL 的组内标准化（`scale_rewards=group`）。
- **old logprob、截断与 KL**（EA-06）：生成与优化对齐，所以 `old_per_token_logps=None`（TRL `:2660-2675`），重要性比恒为 1，截断从不生效，`beta=0`，没有参考模型。实际是“组内标准化 REINFORCE + 逐序列 token 平均”。
- **Liger 与标准路径**（EA-13）：两者掩码语义相同；数值差异已披露。
- **optimizer/scheduler**：AdamW（0.9/0.999/1e-8，无权重衰减），线性调度、无 warmup，horizon = max_steps = 50；LR 1e-6；`max_grad_norm=1.0`（`grpo.py:276-294`）。
- **谱系**：SFT-init 要求 adapter 属于声明的 SFT run，跨机器时以三个配置文件的哈希代替路径比较（`grpo.py:219-248`）。
- **训练/评测上下文**（EA-02），**TRAIN 奖励随机性**（EA-03），**采样参数与 EOS**（EA-07）。

### 2.5 Reward（`src/rewards/shopsim_reward.py`）

八项指标都直接取自上游 scorer：`r_loose` = 上游 reward；`r_strict` = category × attribute（匹配比例）× option × price；`r_succ` = [r_strict == 1]；`r_finish` = 是否有终局。所有失败都是 0，奖励不区分失败类型。可利用的漏洞：成功按属性/标题判定，同标题重复上架的商品也算成功（TA-06），隐藏价格上限是随机的（EA-03）。详见 EA-11。

### 2.6 评测（`scripts/eval_policy.py`、`src/training/eval.py`、`policy.py`、合并脚本）

- **正式合同（事实，正常）**：`formal_evaluation` 强制 seed=1、30 步、strict、非思考采样（T=0.7/top_p=0.8/top_k=20/min_p=0/512/32768）、TEST RNG 策略和上下文边界策略（`eval_policy.py:121-127`）。每题开始前执行 `set_seed(1+index)`（`eval.py:229-230`）。服务端 RNG 合同在 health 和每次 reset 时都会校验（`teacher_env_client.py:71-75`）。
- **续跑（事实，正常）**：要求已有记录是清单的有序前缀，且 seed/index 逐条匹配，同时要求 git commit 相同（`eval_policy.py:159-164`）。
- **合并**：按起点归属取舍，与得分无关；必须恰好覆盖整个清单，指标从逐题记录重新计算（`merge_eval_shards.py:28-72`）。不检查各段 commit 是否一致；跨后端合并的 adapter 核对依赖操作者给出的目录（EA-09）。`responses.jsonl` 中保留了被中断尝试的逐轮输出（EV-09）。
- **跨设备**：在 Ascend 上运行 eval 需要分支代码（EA-04）；跨后端可比性见 EV-01/EV-02。

### 2.7 Resume

- SFT 和 GRPO 都由 HF 负责恢复 adapter、optimizer、scheduler、step 和 RNG；`prepare_run` 校验 run 身份，只允许 `save_steps` 变化（GRPO）或准入扩展（`runtime.py:67-132`）。
- 任务游标已核验（EA-14）：两条路线的 rollout 任务都与复算的调度（`5678365c…`）逐一相符，错位为 0。
- 跨设备恢复的 optimizer/LR/RNG 连续性见 TR-01/TR-02；Ascend 恢复校验代码见 EA-04。

### 2.8 性能与稳定性

- 长上下文：SFT 的 32K 依赖准入报告（最长样本 29430 输入 token）；GRPO 依赖 Liger 分块损失，CUDA 上 32.5K 探针峰值 30.5 GiB（deviations T-012），Ascend 上依赖主存 offload。
- 生成瓶颈（EA-18）：轨迹逐条串行，评测每轮重新渲染整段历史。
- 服务崩溃（EA-05）：看守与队列脚本（`scripts/sulab/grpo_watchdog.sh`、`run_fulltest_queue.sh`）只在日志含 `endpoint unavailable` 或服务不健康时自动续跑，其他失败不续跑，设计合理；Direct 的 3 次回滚重算就是这样产生的（TR-03）。

### 2.9 测试与维护

见第 5 节、`test_inventory.csv` 和 EA-15、EA-16。

---

## 3. 问题优先级与受影响实验

| 优先级 | ID | 受影响实验 | 建议动作（不改历史结果） |
|---|---|---|---|
| important | EA-01 | E1、SFT-25/50、SFT-init 初始化 | 论文披露；可选做 NLL 离线验证 |
| important | EA-02 | 两条 GRPO 及其评测 | 论文/deviations 披露；可选做 NLL 离线验证或追加式评测对照 |
| important | EA-03 | 两条 GRPO 的奖励 | 论文披露；以后 TRAIN 按任务+副本固定 RNG |
| important | EA-04 | Direct 45–50、Direct full-test | 给分支打 tag，在 README/deviations 写明代码版本 |
| important | EA-05 | 基础设施（重算与中断） | 以后改为 `threaded=False` 或单一 JVM 工作线程 |
| minor | EA-06～EA-18 | 见 CSV | 方法节如实描述；身份绑定与测试路径的小改进 |

---

## 4. 可复现性说明

- **可从 main 复现**：采集、冻结、SFT（E1/SFT-25/SFT-50）、SFT-init GRPO 全程，Direct 第 1–44 步（commit `20e5c4a`→`2e2d75c`，GRPO 关键路径从 `2e2d75c` 到 HEAD 没有变化），CUDA 评测。
- **需要分支和交接包**：Direct 第 45–50 步（`ascend/direct-grpo-44@dd1d8f3` + 交接包 `deployment/prepare_loss.py` 生成 `shoprl_liger`），Direct 评测（Ascend 前缀与 sulab 续评用 `closeout/direct-eval-obslog@624c921`）。
- **不能逐 bit 复现**：跨设备的数值路径和 RNG（已披露）；TRAIN 奖励的隐藏随机成分（EA-03）。同一后端上的评测可以逐 token 复现（EV-11）。
- **外部依赖**：ShopSimulator 源码与 Catalog-Fine 数据不在仓库中（交接包 `shopsimulator-replay-inputs`，源码指纹 `2c8373d7…`）；Qwen3-8B 权重需另行获取（配置哈希写在 `sft_runtime_contract.py`）。

---

## 5. 实际运行的测试命令与结果

所有命令都在本机运行，没有 GPU，也没有 ShopSimulator/JVM。**下面的结果不代表“全部测试通过”**。

1. 基础环境（Python 3.14，按任务要求的命令）：
   ```bash
   PYTHONPATH=src:. uv run --no-project --with pytest --with numpy --with pyyaml --with httpx \
     python -m pytest -q -p no:cacheprovider tests
   ```
   结果：**300 通过、45 失败、24 跳过**。45 个失败全部是环境原因：缺 transformers 19、缺 web_agent_site 10、缺 torch 2（与 transformers 有重叠，按首个报错归类）、缺本地冻结数据 14。代码原因的失败为 0。
2. 扩展环境（Python 3.12；transformers 4.57.6、flask、CPU torch 2.8.0；`QWEN_TOKENIZER_PATH` 指向公开的 Qwen3-8B tokenizer，哈希与仓库合同一致）：
   ```bash
   QWEN_TOKENIZER_PATH=<tokenizer> PYTHONPATH=src:. uv run --python 3.12 --no-project --with pytest --with numpy \
     --with pyyaml --with httpx --with transformers==4.57.6 --with flask --with torch==2.8.0 \
     --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
     --index-strategy unsafe-best-match python -m pytest -q -p no:cacheprovider tests
   ```
   结果：**337 通过、24 失败、8 跳过**。剩余失败：web_agent_site 10，本地冻结数据 14。评测、分片合并、跨后端合并、GRPO（含 torch 用例）、真实 tokenizer 的生成合同和 SFT 标签测试全部通过。
3. 在 scratchpad 中用 `git archive HEAD` 建一个副本，把交接包的 `data/sft_frozen` 和 `data/teacher_raw` 软链进去，再跑 `test_sft_formal_gate.py` 和 `test_sft_gpu_admission.py`：**65 通过、8 失败**。这 8 个失败都是因为测试写死了 AutoDL 路径 `/root/data/shopsim/manifests`。
4. 仍然跳过、本机没有覆盖的测试：CPU preflight（真实 TRL/PEFT 小模型端到端，5 项，需要 `RUN_TRAINING_PREFLIGHT=1` 和本地 Qwen3-8B 目录）、TEST RNG 上游夹具（2 项）、付费 P3a 产物（1 项）。
5. 审计探针（`probes/`）：`format_probe.py`（EA-01/02）、`cursor_check.py` 和 `schedule_check.py`（EA-14），输出保存在 `*.out.txt`。

各测试文件的明细见 `test_inventory.csv`。

---

## 6. 未审计范围

- 没有逐行审读：`src/rollout/profiler.py`、`concurrency.py`、`teacher_client.py`、`collection_policy.py`、`diversity.py` 的细节（只核对了接受规则与计数口径）；`scripts/debug_*`、`profile_*`、`benchmark_*`、`archive_runs.py`、`gpu_preflight.py`、`run_sft_gpu_admission.py`；`src/analysis/error_taxonomy.py`；`scripts/phase1_final/*`（其他子审计的脚本）。
- 第三方内部实现：只核对了 TRL 1.12.0 GRPO/SFT 中与本项目相关的分支；没有审读 PEFT、transformers 和上游 ShopSimulator 的 scorer 细节（上游一致性测试本机无法运行）。
- 没有运行任何模型前向、GPU、NPU 或环境服务；EA-01/02/03/05/10 的影响大小都只给出了最小验证方法，没有执行。
- Ascend 分支只审读了 `git diff 2e2d75c dd1d8f3` 和交接包中的 deployment 脚本，没有审读 `624c921` 的观测日志实现细节，也没有审读交接包里 `ascend.patch`/`activation.patch` 与分支是否逐字一致。
- 数据层与记录层的全量统计由其他子审计完成（TA/TR/EV），本文只引用。
