# Phase I 收尾 WP02 §3：训练数据审计（GRPO 两条路线 + SFT 三档）

范围：`single_persona`、seed=1 的两条正式 GRPO（Direct / SFT-init，G8/K8/50 updates）和三档正式 SFT（2659 / 1330 / 665 条）。本目录只读取已校验的 Release 解包数据，没有启动训练、rollout 或评测。下文标注三类说法：**事实**指脚本从记录直接算出；**推断**指由记录推导，但没有直接观测；**待验证**指需要额外数据或实验才能确认。

## 1. 方法与口径

- 脚本：`scripts/phase1_final/training_audit.py`（只读、参数化、分阶段写盘）。重跑方式：

  ```bash
  uv run --no-project --with transformers==4.57.6 --with jinja2 --with matplotlib --with numpy \
    python -I scripts/phase1_final/training_audit.py \
    --recv /data/ubuntu/hongfei_1/phase1-closeout/recv \
    --out experiments/results/phase1_final/training_audit --stages grpo,ckpt,sft,tokens,plots
  ```

  `grpo` 阶段只需要标准库（`json_hash` 复用 `training.runtime`）；`ckpt` 需要 numpy；`tokens` 复用 `training.sft_data.tokenize_with_assistant_mask` 与 Qwen3 分词器（不需要 torch）；`plots` 需要 matplotlib。torch 序列化文件（optimizer/scheduler/rng）由受限 Unpickler 解析，只读结构和标量，不导入 torch，也不执行任意类。
- 输入：Direct 用最终快照 `remote-final-20261128-2345/run/metrics.jsonl`（从第 1 步追加到第 50 步）。SFT-init 用 `t014-grpo-fulltest-handoff-v1` 的训练目录。另读取 RTX-4 metrics、Ascend 首次尝试的 `metrics.at-exit.jsonl`、checkpoint-10…50 与 final、`schedule.json` 和 TRAIN 清单，以及 SFT 三档的 run 目录与冻结数据 `train.jsonl`。
- **有效步口径**：以 `trainer_state.global_step` 为准。从 `checkpoint-c` resume 时，此前已记录的 step>c 的 rollout/update/trl 全部作废，每步只取最后一条未作废记录。随后把每个有效步的 TRL 记录与 `checkpoint-50/trainer_state.json` 的 `log_history` 逐项比对（loss、grad_norm、lr、reward、num_tokens、frac_reward_zero_std、completion 长度），两条路线 50/50 一致。
- “zero-advantage 组”指组内 8 条 strict reward 完全相同（`group std == 0`）。脚本的 `zero_variance_group_fraction` 与 TRL 的 `frac_reward_zero_std` 逐步相等。reward=strict=类目×属性×选项×价格，取值连续，不是二元。

## 2. GRPO 时间线（事实）

| 路线 | 有效步 | 设备段（以 resume 路径和事件判定） | 会话（start/resume） | 日志行 | 不在血统内的记录 |
| --- | --- | --- | --- | --- | --- |
| Direct | 50 | sulab RTX 4090 D 1–42；RTX-4（AutoDL RTX PRO 6000）43–44；Ascend 910B4 45–50 | 9：start；resume@10、14、28（sulab）；resume@42 ×2（RTX-4，第一次 Triton 缺 `Python.h` 未产生 rollout）；resume@44 ×3（Ascend：首次完成 45 后在 46 采样时 TRAIN JVM SIGSEGV；一次空启动；正式一次） | 170 | 第 15、29、45 步各一组 rollout+update+trl 被回滚重算；RTX-4 上第 45 步 rollout 已完成但未被消费（64 条，1836 s） |
| SFT-init | 50 | 全部 sulab RTX 4090 D | 3：start；resume@10、24（干净恢复，无重复） | 154 | 无 |

- 代码：两条路线都以 `20e5c4a` 启动，NVIDIA 续训用 `2e2d75c`（save_steps 10→2），Ascend 用 `dd1d8f3`（save_steps→1）。run identity 的 `config_sha256`、`task_schedule_sha256` 与 TRAIN 清单哈希在每次 resume 时保持不变；Ascend 只记录 `model_path/output_dir/train_task_manifest` 三处路径变更。
- 每个有效步都是 8 组 × G=8 条：组内 task_id 与 schedule_index 一致，schedule_index 恰为 `8(s−1)…8s−1`，task_id 与 `schedule.json` 逐一相符（`grpo_steps.csv` 的 `schedule_indices_contiguous`、`task_ids_match_schedule` 全为真）。
- LR 逐步等于 `1e-6·(51−s)/50`（warmup 0、horizon 50）。checkpoint 中 optimizer 的 288 个 LoRA 参数 step 计数、scheduler `last_epoch` 与各自 global_step 相等（`grpo_checkpoints.csv`）。
- 已记录但不在血统内的计算（仅 Direct）：4 次 rollout（256 条轨迹，4.81 h）和 3 次 update（2.32 h）。中断时尚未写盘的部分 rollout 不在日志里，无法计数。
- 墙钟（TRL step_time 之和）：Direct sulab 段 78.9 h、RTX-4 段 1.55 h、Ascend 段 12.0 h；SFT-init 47.9 h。平均生成速度分别为 8.9 / 27.6 / 8.8 tok/s（SFT-init 为 9.0）。峰值显存：sulab 34.1 GiB，RTX-4 29.7 GiB，NPU 27.8 GiB。见 `grpo_device_segments.csv`。

## 3. Direct 跨设备续训审计

| 检查项 | 结果 |
| --- | --- |
| metrics 追加文件字节前缀链 | sulab 136 行 ⊂ RTX-4 145 行 ⊂ Ascend 首次尝试 149 行 ⊂ 最终 170 行，全部为字节前缀；RTX-4 文件哈希与 `rtx-run.sha256` 一致（**事实**） |
| schedule/游标 | 第 43 步从 schedule_index 336 开始，第 45 步从 352 开始，第 50 步到 399 结束，连续无跳步、无重复消费（**事实**） |
| LR/scheduler | 42→44→50 的 LR 为 1.6e-7→1.2e-7→…→2e-8，与线性曲线一致；scheduler last_epoch 分别为 42、44、50，`_last_lr` 为下一步 LR（**事实**） |
| optimizer | checkpoint-42/44/50 均为 288 个参数状态，step=42/44/50。Ascend 日志 `resume_state_checked moments=288`（**事实**）。动量数值未逐元素比对 |
| checkpoint 完整性 | checkpoint-44：adapter/optimizer/scheduler/rng/trainer_state/training_args 齐全，15/15 文件与 RTX-4 哈希清单一致；checkpoint-50 齐全；final 与 checkpoint-50 的 adapter 哈希相同，都是 `52027b0d…`（**事实**） |
| RNG | 42/44 的 rng_state 含 cuda 键；50 只含 npu 键。Ascend 首次 rollout 前写入事件 `cuda_to_npu_rng seed=45`。RTX-4 上未消费的第 45 步 rollout 与 Ascend 第 45 步任务相同、生成量不同（49513 vs 39977 tokens），符合随机流已更换（**事实**） |
| 数值路径差异 | 43–44：同为 torch 2.8.0+cu128、Liger-Triton，只换了 GPU。45–50：torch 2.7.1+torch_npu、CANN 8.5.2、Transformers 原生 Qwen3+SDPA、liger-eager 分块损失、saved_tensors_hooks 按原 dtype 把隐状态卸载到主存、NPU allocator expandable_segments、NPU RNG 重新初始化。不要求逐 bit 一致 |
| 设备效应（间接） | 同任务配对差（SFT-init − Direct）：1–42 步 0.223，43–44 步 0.162，45–50 步 0.234。Ascend 段 Direct reward 偏高（0.272），但同步的 SFT-init 也偏高（0.507），说明这几步的任务较容易，未见设备段的系统偏移（**推断**，样本小） |
| 可移植性 | checkpoint-50 的 optimizer 动量以 `torch_npu` 张量序列化，rng 只有 npu 键，CUDA 端需转换后才能续训；final adapter 不受影响 |

**结论**：global_step、schedule 游标、LR/scheduler、optimizer 计数和 checkpoint 文件都连续一致，有效训练量为 50 次 update。第 45–50 步的数值路径与 NVIDIA 段不同，采样随机流已重置，论文需披露。

### 重复尝试的副产品：奖励不确定性（**待验证**，见 TR-04）

同设备从同一 checkpoint 重算时，第 15 步和第 29 步的策略采样被精确重放：`generated_tokens`、`episode_steps`、`invalid_rate` 完全相同，奖励却不同。第 15 步 r_strict 0.0859→0.1172，成功 4→6/64，r_price 23→22/64；第 29 步 r_price 36→37/64，r_strict 不变。Ascend 第 45 步的两次尝试则全部相同。推断奖励含有不受策略控制的环境侧随机成分。疑似原因是上游 `engine.generate_product_prices` 对区间价格商品用 `random.uniform` 生成价格，服务重启后价格表不同。需在环境/评测审计中核对 TRAIN/TEST 服务的价格种子。

## 4. 两条路线对照

- **共用调度（事实）**：两条路线 run_manifest 的 `task_schedule_sha256` 均为 `5678365c…`。`schedule.json` 可由 TRAIN 清单（3323 题，sha `0f876a79…`）以 seed=1 打乱后复算得到，400 组为 400 个不同任务。同一步两条路线面对同样的 8 个任务。
- **配对 reward（事实）**：50/50 步 SFT-init 高于 Direct，平均差 +0.222（SD 0.081，符号检验 p≈1.8e-15）。两路线逐步 reward 的 Pearson r=0.58，逐步波动主要来自任务难度；差值随步数没有明显趋势（斜率 0.0015/步）。见 `grpo_paired_steps.csv`、`fig_grpo_paired_diff.png`。逐组 reward 未记录，只能做步级（8 组/64 条）配对。

| 指标（TRAIN rollout，均值） | Direct 1–10 | Direct 41–50 | Direct 全程 | SFT-init 1–10 | SFT-init 41–50 | SFT-init 全程 |
| --- | --- | --- | --- | --- | --- | --- |
| reward（strict） | 0.216 | 0.261 | 0.233 | 0.414 | 0.476 | 0.455 |
| r_succ | 0.186 | 0.245 | 0.211 | 0.361 | 0.434 | 0.410 |
| 成功轨迹数 / 640 | 119 | 157 | 675/3200 | 231 | 278 | 1313/3200 |
| zero-advantage 组比例 | 0.275 | 0.313 | 0.268（107/400） | 0.163 | 0.213 | 0.193（77/400） |
| 组内 reward std 均值 | 0.288 | 0.287 | 0.296 | 0.338 | 0.323 | 0.334 |
| grad_norm | 0.026 | 0.027 | 0.027 | 0.080 | 0.076 | 0.076 |
| invalid_rate | 0.400 | 0.391 | 0.401 | 0.142 | 0.122 | 0.139 |
| 每轨迹动作步数 | 5.91 | 5.66 | 5.92 | 4.50 | 4.22 | 4.34 |
| completion token/轨迹 | 680 | 669 | 689 | 373 | 356 | 365 |

- **趋势（事实＋推断）**：Direct reward 的 OLS 斜率为 0.00053/步（SE 0.00074），49 步累计约 +0.026，不显著；31–40 步回落到 0.189。SFT-init 斜率为 0.0021/步（SE 0.0009），累计约 +0.10。各步任务不同，单路线曲线混杂了任务难度，以上只作描述。
- **学习信号（事实）**：Direct 的 zero-advantage 组更多，后期也没有下降；grad_norm 约为 SFT-init 的 1/3。两条路线的 GRPO loss 每步记录都是 ±0（单次迭代 on-policy、组内归一化、beta=0），clip_ratio 恒为 0，也没有 KL，loss 曲线不含信息。
- **参数更新幅度（事实）**：50 步后 Direct 的有效权重增量 ‖ΔW‖_F=0.0122，SFT-init 相对 SFT adapter 的漂移为 0.0125，而 SFT adapter 自身的 ‖ΔW‖_F=1.64。每 2 步的增量随 LR 线性衰减，从 0.0011 降到 0.0002（`grpo_lora_drift.csv`、`fig_grpo_lora_drift.png`）。参数确有更新，但幅度不到 SFT 的 1%。这只说明幅度，不说明更新方向是否有益。
- **成功/失败组构成（推断）**：只有 strict 奖励恰为 0/1 的步才能由（成功数、零方差组数、组内 std 均值）反解组内成功数的多重集：Direct 11 步、SFT-init 5 步，其中有唯一解的分别为 8 步和 2 步（`grpo_group_success_multisets_inferred.csv`）。这些步中零方差组以全失败为主。该结果不对应具体任务，其余步无法计算。

## 5. SFT 三档（事实）

| 项 | E1 全量 | SFT-50 | SFT-25 |
| --- | --- | --- | --- |
| 样本数（manifest selected_count） | 2659 | 1330 | 665 |
| update（trainer_state / scheduler last_epoch） | 336 / 336 | 168 / 168 | 84 / 84 |
| 每 epoch 末次 update 的样本数 | 3 | 18 | 25 |
| 监督 token / epoch（复算） | 922,052 | 458,687 | 229,720 |
| 模型输入 token / epoch（复算＝TRL num_tokens/4） | 10,707,313 | 5,330,444 | 2,669,438 |
| 监督占比 | 8.61% | 8.61% | 8.61% |
| 首次记录 loss（step 10） | 2.056 | 2.058 | 2.059 |
| 第 80 次 update 的 loss | 1.338（0.96 ep） | 1.423（1.91 ep） | 1.668（3.81 ep） |
| 末次记录 loss / 全程平均 train_loss | 1.102 / 1.298 | 1.258 / 1.529 | 1.668 / 1.856 |
| 末段 mean_token_accuracy | 0.725 | 0.705 | 0.685 |
| 训练时长 / s per update | 2.48 h / 26.5 | 2.44 h / 52.4 | 1.24 h / 53.1 |
| 设备 / 代码 | AutoDL RTX PRO 6000 / `7c028f7` | sulab RTX 4090 D / `5b0e3b8` | sulab RTX 4090 D / `5b0e3b8` |

- 超参完全相同：4 epoch、有效 batch 32（micro 1×累积 32）、LR 1e-5 线性、warmup 0、LoRA r8/α16、q/k/v/o、dropout 0、32K、seed 1。每档 LR 的衰减 horizon 是自身步数，所以同一 update 序号上的 LR 不同。数据量、update 数和 LR 调度三者同时变化。
- 监督 token 由 `tokenize_with_assistant_mask` 在冻结 `train.jsonl` 上复算：E1 合计与 `sft_runtime_contract.TOTAL_SUPERVISED_TOKENS=922052` 一致；三档的输入 token 与 TRL 记录的 `num_tokens` 逐个精确相等；SFT-25 是 SFT-50 的子集。
- 三档 loss 每 10 步记录一次（33/16/8 个点），且是窗口均值。训练 loss 只反映拟合程度，不代表能力（`fig_sft_loss.png`）。均无 resume。

## 6. 发现（详见 `findings.csv`）

| ID | 严重度 | 状态 | 摘要 |
| --- | --- | --- | --- |
| TR-01 | minor | confirmed | Direct 50 步有效，跨三类设备，游标/LR/optimizer/scheduler/checkpoint 均连续，final=ckpt-50 |
| TR-02 | important | confirmed | 第 43–50 步换设备；第 45–50 步在 NPU 数值路径上、RNG 重置，需披露；未见设备段偏移 |
| TR-03 | minor | confirmed | 日志行数≠训练量；Direct 3 次 update 回滚重算，1 次 rollout 未被消费，非血统计算 7.1 h |
| TR-04 | important | suspected | 同 RNG 重放时奖励不同，疑似环境侧价格随机化；需在环境/评测审计中核对 |
| TR-05 | important | confirmed | Direct 训练 reward 无可分辨的持续增长；zero-advantage 26.8%，后期不降 |
| TR-06 | important | confirmed | 两路线同调度配对，SFT-init 50/50 步更高（+0.222），差值主要来自初始化 |
| TR-07 | important | confirmed | 参数确有更新但幅度很小（‖ΔW‖≈0.012，约为 SFT 的 0.7%）；GRPO loss≡0，不能作学习证据 |
| TR-08 | important | confirmed | 正式训练未记录逐轨迹/逐组数据，多项统计无法计算（见 §7） |
| TR-09 | minor | confirmed | checkpoint-50 的 optimizer/rng 为 NPU 格式，CUDA 端续训需转换 |
| TR-10 | important | confirmed | SFT 三档数据量、update 数、LR 调度同时变化，只能说明联合效应 |
| TR-11 | minor | confirmed | E1 与 SFT-25/50 的硬件、代码版本不同；每 epoch 末次 update 只累积 3/18/25 条样本 |

## 7. 无法计算的统计（不推断）

正式 GRPO 的 `log_completions=False`，`metrics.jsonl` 每步只写聚合量。因此以下统计无法计算：

- 逐轨迹的 reward、动作序列、文本、终止原因（只有每步 invalid/malformed/context_limit 比例）、步数分布；
- 逐组 reward、组内 advantage 分布，以及两条路线逐组配对；zero-advantage 组是全失败还是全成功（仅 §4 所述少数步可推断）；
- 有效 action token 与 observation token 的逐轨迹划分（只有每步 `generated_policy_tokens` 总量与 completion 长度统计）；长程 credit assignment；探索多样性（动作/商品去重等）；
- 中断时未写盘的部分 rollout 的次数和耗时；Ascend checkpoint-45…49 的逐步权重/动量（未交付）；
- SFT 每步 loss（只有 10 步窗口均值）；逐样本 loss；SFT 训练期显存（metrics 未记录）。

## 8. 局限

- 单 seed。每步 64 条轨迹、任务各不相同，趋势检验的统计力低，OLS 忽略了步间相关。
- 设备段与“训练 reward 是否变化”的判断都基于 TRAIN 采样分布，不是 TEST 收益；TEST 收益见评测审计。
- optimizer 动量只核对了结构与 step 计数，没有逐元素比对 42→44 的数值；不要求跨设备逐 bit 一致。
- SFT 设备由输出目录与 `experiments/deviations.md` 推断，日志中没有 GPU 型号行。

## 9. 文件

| 文件 | 内容 |
| --- | --- |
| `grpo_steps.csv` | 每路线每有效步一行：device_segment、session、日志行号、task_ids、schedule 范围、组数/G、rollout 聚合指标、零方差组数、成功数、TRL 指标（loss/grad_norm/lr/num_tokens/长度/clip）、耗时、峰值显存、LR 期望值与各一致性标志 |
| `grpo_groups.csv` | 每路线每步每组一行（800 行）：schedule_index、task_id、G、设备段；逐组 reward 标记为 `NOT_RECORDED` |
| `grpo_group_success_multisets_inferred.csv` | 二元奖励步的组内成功数多重集反解（推断） |
| `grpo_log_events.csv` / `grpo_sessions.csv` | 全部日志事件及其状态（effective / superseded_by_resume / rollout_not_consumed / train_summary）；各会话的 commit、torch、设备、resume 点 |
| `grpo_repeated_attempts.csv` | 被回滚或未消费的尝试与有效记录的对照 |
| `grpo_paired_steps.csv` | 两路线逐步配对（同任务），可直接作图 |
| `grpo_device_segments.csv` | 设备段吞吐、耗时、峰值显存 |
| `grpo_checkpoints.csv` | 全部 GRPO checkpoint 的文件完整性、adapter 哈希、trainer_state/scheduler/optimizer/rng 结构 |
| `grpo_lora_drift.csv` | LoRA 有效权重增量 ‖ΔW‖ 的逐 checkpoint 轨迹 |
| `metrics_prefix_chain.csv` | 追加式 metrics 的字节前缀链 |
| `sft_runs.csv` / `sft_loss_curves.csv` / `sft_supervised_tokens.csv` | SFT 三档的配置与记录、loss 曲线、复算的 token 规模 |
| `summary_*.json` | 各阶段的汇总数字 |
| `fig_grpo_training_curves.png` | 两路线 reward、零方差比例、grad_norm、completion 长度（TRAIN rollout，按设备段标记，n=64/步） |
| `fig_grpo_paired_diff.png`、`fig_grpo_lora_drift.png`、`fig_sft_loss.png` | 配对差、参数漂移、SFT loss（均为正式运行，训练集口径） |
