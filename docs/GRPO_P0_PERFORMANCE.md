# GRPO P0 性能观测交付

## P0_EXECUTIVE_SUMMARY

本轮只实现 measurement，不实现 P1/P2。`--performance-profiling` 默认关闭，显式支持
`wall` 和 `cuda`，启用范围仅 `single_persona`。原生 TRL loss、分组、梯度累积、optimizer
和采样算法不变。所有新增数据进入既有 `metrics.jsonl`，协议为 `grpo-p0-v1`。

代码与 CPU 验证已完成；没有 GPU 实测，因此不报告新的 seconds/G=8、GPU 开销或加速倍数。
不据此宣布 formal GRPO 已具备经济可行性。下一轮先收集 P0 profile，再做 group-local generation
batching；P2 由重新测量后的 update breakdown 决定，不能预设为 microbatch 增大。

## REPOSITORY_STATE_BEFORE_WORK

- 工作目录：`/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL`。
- 起始 HEAD：`3cde5854d63fd489b9e8a1843196cdd91dd5cb8a`，`main`，初始 worktree 干净。
- 本轮独立分支：`p0/grpo-throughput-instrumentation`；未 commit、merge 或部署。
- 续接时该分支已有四个 instrumentation 草稿文件；本轮修复并完成这些草稿。
- 远端只读验证：`/root/autodl-tmp/shop-rl-eval/code` 是有效 checkout，同 HEAD，worktree 干净。
- 真实远端依赖环境：`/root/autodl-tmp/shop-rl-preflight/.venv`。
- 远端 torch `2.8.0+cu128`，本地 CPU torch `2.8.0`；其余均为 TRL `1.12.0`、Transformers
  `4.57.6`、PEFT `0.19.1`、Accelerate `1.15.0`、datasets `4.8.5`。
- 本地与远端安装源码 SHA256 一致：
  - `trl/trainer/grpo_trainer.py`：`cbdda3ff10accab8fe36b6e0059dff916037b49a0d8ffca829e25781c9dfb2a3`
  - `transformers/trainer.py`：`c3eac8fa28bda6330fd4dee131e7fe7d9bdc0fa35d9de944fce52cb97b379bab`
- 读取了历史 admission manifest、metrics 和正式 SFT manifest；未运行模型或改变远端文件。
- 远端 TRAIN `http://127.0.0.1:5100/health` 当前 connection refused；没有启动服务。

历史 `admission-direct-grpo-single-seed1-v2/metrics.jsonl`：

| 记录 | Trainer train_runtime | rollout | generation | environment | update_wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| step 1 | 314.926 s | 203.126 s | 192.131 s | 10.696 s | 111.456 s |
| resume step 2 | 455.416 s | 348.805 s | 338.642 s | 9.841 s | 106.333 s |

`train_runtime` 和 `rollout_wall_s + update_wall_s` 不是完全相同边界；不要混用。
历史 scenario 为 `single`，当前只测 `single_persona`，故历史只能提供数量级背景，不能当作严格同工作负载基线。

## CURRENT_GRPO_CALL_FLOW

```text
scripts/train_grpo.py
  task_schedule → RepeatSampler（原 TRL）
  build_grpo_trainer → Trainer.train
    on_step_begin
    training_step → Transformers.training_step
      _prepare_inputs
        _generate_and_score_completions（metadata_bridge 校验连续 G 分组）
          rollout_func → unwrap 当前训练模型 → eval
            collect_online_batch（每行独立环境 session，顺序执行）
              AgentRollout.run
                reset → policy prompt / persona sanitizer
                TokenTrace.sample_turn
                  prompt / observation tokenize + 累积 prefix
                  QwenPolicy.sample
                    input tensor → HF model.generate
                    generated IDs → host
                    compute_transition_scores → float → host
                    tokenizer.decode → PolicySample
                  追加 sampled IDs/logprobs、environment IDs/env_mask
                action parse → ShopEnv.step → next turn
                terminal strict reward 归一化 → release / close
            恢复模型 training 标记
          TRL reward passthrough → padding / mask / group-relative advantages
        TRL buffer / shuffle / microbatch preparation
      _compute_loss
        _get_per_token_logps_and_entropies
          model forward（decoder + LM head）
          logits slice / temperature / selective_log_softmax / entropy
        原 TRL loss、mask、metrics
      accelerator.backward（含 gradient checkpointing 重计算）
    多个 microbatch 累积 → clip gradients
    on_pre_optimizer_step → optimizer.step → on_optimizer_step
    scheduler.step / zero_grad → on_step_end
    logging / checkpoint
```

安装源码边界：TRL `_get_per_token_logps_and_entropies:1448`、`training_step:1563`、
`_prepare_inputs:1575`、`_compute_loss:3109`、`_save_checkpoint:3472`；Transformers
`training_step:3981`、`accelerator.backward:4071`、optimizer callbacks `2731/2742`。
本轮只包装这些方法或使用 module/public callback hooks，没有复制函数体。

## INSTRUMENTATION_DESIGN

### 模式与 measurement boundaries

| 模式 | CPU perf_counter / monotonic | CUDA events | 主动同步 | 显存 |
| --- | --- | --- | --- | --- |
| 默认 off | 仅原有 timers | 无 | 无新增 | 保持旧行为 |
| wall | 新增粗细 scope | 无 | 无新增 | rollout/update 分阶段 allocator peaks |
| cuda | 与 wall 相同 | generate、transition、forward、logprob、loss、backward、optimizer 等 | rollout 末、update 末各一次 | 同 wall |

CPU timer 表示方法调用的 host wall time。CUDA 异步提交时，不能把 CPU forward/backward 时间
当作 GPU 完成时间。`cuda_stream_elapsed_s` 是同一 CUDA stream 上的事件间隔，可能含 host
调度导致的 GPU 空闲，**不是 kernel busy time**，也不能与 CPU timer 相加。

`step_cpu_wall_s` 从 `on_step_begin` 中 admission 的 before-LoRA-hash 完成后起算，到
`on_step_end` 最终同步前。`step_wall_with_final_sync_s` 再加这一次最终同步等待。
两者都不含 step 后的 checkpoint、after-LoRA-hash、最终 adapter/tokenizer export。
旧 `update_wall_s` 的公式不变；它仍含 Trainer 等开销，不能改称 backward。

`boundary_sync_wait_s` 单列两次主动同步的 host 等待。rollout 末同步在 `_prepare_inputs`
之内，故会进入 preparation residual；update 末同步通过上述单独字段报告。
事件创建、记录、解析和 JSON 序列化本身并非全部包含在各小 timer 中；外层 wall 时间和
配对模式比较用于检验总体开销。没有逐 token 或逐小段 `synchronize()`。

### Rollout / generation

`rollout.performance.trajectory_profiles[]`：

| 字段 | 定义 |
| --- | --- |
| `rollout_wall_s` | 创建该 episode 至 release/close 完成的既有 wall 边界 |
| `generation_wall_s` | 所有 `TokenTrace.sample_turn` 调用 wall 总和，含 capped sample 和预算不足检查 |
| `environment_wait_s` | reset、step、release 的客户调用 wall；不只是网络 RTT |
| `reward_postprocess_cpu_wall_s` | 本地 `metrics_from_environment`；远端 reward 计算已在 step 时间内 |
| `prefix_construction_cpu_wall_s` | prompt/observation tokenization + Python prefix 拼接，含预算不足的最终检查 |
| `sampling_call_seconds` | 所有实际 `policy.sample` 调用 wall 总和 |
| `other_rollout_cpu_wall_s_calculated` | rollout − generation − environment − 本地 reward；含 parse、messages、close 等 |

`performance.cpu_wall_s` 的 generation scopes：
`input_tensor_to_device`、`model_generate`、`generated_ids_to_host`、`transition_scores`、
`transition_scores_to_host`、`tokenizer_decode`。前四个 GPU 相关计算 scope 中的设备操作可有
CUDA events（host-copy scope 不加事件）。D2H timer 包含已有 `.tolist()` / `.cpu()` 引起的
等待及 Python list 转换；没有额外复制，也不能宣称是纯 copy engine 时间。
`model_generate` 包含原调用的 attention-mask 构造；`transition_scores` 包含原 float 转换。

旧顶层 `generation_wall_s` 保持原实现，历史 capped turn 的遗漏不在 P0 中偷偷修正；
新精确边界位于 `performance.trajectory_profiles[].generation_wall_s`，summary 会同时输出两者。

### Token / sequence 统计

唯一 ownership 来源为 `TokenTrace.env_mask`：1 = policy sampled，0 = environment 插入。
不从可见文本长度推断，不重新 tokenize sampled text。

- `sampled_policy_tokens = sum(env_mask)`，含 sampled EOS。
- `environment_inserted_tokens = len(env_mask) - sum(env_mask)`，包括 observation、role/header、
  必要的 close token 和下一轮 assistant prefix；不是纯 observation 自然语言长度。
- `completion_tokens = len(completion_ids) = sampled + environment`。
- `prompt_tokens = len(prompt_ids)`。
- `final_trajectory_tokens = prompt_tokens + completion_tokens`，不含未进入下一次 sampling 的 terminal observation。
- `agent_turns` 是实际 sample 次数（含 context cap）；`environment_action_steps` 是环境执行步数。
- `per_turn_prefix_tokens` 是每次 generate 的完整输入长度；`cumulative_prefix_tokens` 是其和，
  包括重复 prefill 的同一历史 token。它不是最终 trajectory 长度，也不是 FLOPs 实测。
- `per_turn_effective_generation_budget` 是 `min(max_new_tokens, remaining_context)`。
- `max_prefix_tokens` 是实际调用中最大 prefix。
- `sampled_token_density = sampled / completion`，不含 padding。
- `completion_microbatch_shapes` 记录实际 loss 输入 `[B, padded_completion_width]`；
  `padded_completion_positions_calculated` 是所有 microbatch 的 `B*width` 总和。
  它与有效 completion 的差为 padding positions（本轮固定 num_iterations=1）。

这些数值支持区分：实际最终 token stream、累计输入 prefix 工作量、训练 padding 工作量。

### Update timers 与 full-vocab 假设

- `prepare_inputs_inclusive`：原 TRL preparation，包含 rollout，只记录 CPU wall。
- `loss_inclusive`：原 `_compute_loss`，包含 forward/logprob 和 metrics。
- `forward_logprob_entropy`：原 `_get_per_token_logps_and_entropies`。
- `model_forward`：上述 scope 内 model 的 forward hooks；含 decoder + LM head。
- `backward`：临时包围原 `accelerator.backward`，每次仍只调用一次，finally 恢复属性。
- `optimizer_step`：公共 callback 之间的 optimizer.step，含少量 callback 调度。
- `residual_cpu_wall_s_calculated`：
  - `logprob_entropy_after_model = forward_logprob_entropy - model_forward`；含 slice、temperature、
    selective log-softmax、entropy、concat 和 Python 开销，不是纯 log-softmax kernel。
  - `loss_and_metrics = loss_inclusive - forward_logprob_entropy`。
  - `preparation_excluding_rollout = prepare_inputs_inclusive - rollout`，含 padding、advantages、
    buffer、rollout JSON 写入、rollout 边界同步及事件解析。
  - `trainer_other = step_cpu_wall - prepare_inputs_inclusive - loss_inclusive - backward - optimizer_step`，
    包含 clip、scheduler、zero_grad、数据/Trainer 调度等。
- `cuda` 模式额外给出嵌套 event 的两个 residual；保留带符号差值，不用截零隐藏异常。
- `performance_checkpoint` 单独计原 `_save_checkpoint` host wall；不混入每组 update。
- `performance_logging` 只计现有 TRL JSON append；不是全部 Trainer logging，也不含记录这个 timer 的额外写入。

运行时 hooks 仅保存 model 输出 logits 的 shape/dtype/numel/element_size，不留 tensor 或计算图，
不调用 `.item()`、`.cpu()`、`clone()`。hook 只在 logprob 方法作用域启用，因此不会混入
rollout forward 或 backward checkpoint 重计算。

证据分级明确写入 `performance.evidence`：

- **MEASURED**：wall/event elapsed、allocator peak、实际 model 输出 shape/dtype。
- **SOURCE-DERIVED**：`env_mask` ownership；本版本 TRL 对整个 padded completion 求 logps/entropy，
  然后在 loss 使用 `completion_mask * tool_mask`。
- **CALCULATED**：logits elements/bytes、padded positions、density、相减的时间 residual。
- **INFERRED**：据上述数据判断哪项优化能加速，只能在分析报告提出；当前没有写作已实测的加速结论。

`model_output_logits[].bytes_calculated` 是对应 tensor 的逻辑元素体积，可能包含随后丢弃的最后
一个 position。**不是实际 HBM 流量、额外分配量或全模型 peak**。不能把多次输出 bytes 相加称为峰值。
shape、padding/ownership density 与两个 nested timer 联合使用，才能评估 full-vocab 假设的重要性。

### 分阶段显存

rollout callback 入口读取 entry allocated/reserved 后 reset peak；rollout 完成、（cuda 模式）
事件同步后 snapshot，再 reset，开始 update 显存窗口；`on_step_end` snapshot。
update 窗口包含 TRL 后处理及整个 gradient accumulation、optimizer。

字段：`performance.memory.rollout/update.{entry_allocated_bytes,entry_reserved_bytes,peak_allocated_bytes,peak_reserved_bytes}`。
CPU 为 `{}`，evidence 标记不可用。reset 不 `empty_cache()`，不改变 allocator cache 策略。
reserved 会继承前阶段缓存，不能解释为该阶段新增显存；entry 字段帮助解释驻留量。
旧 `gpu_peak_*` 保留，并在 enabled 时取两阶段最大值，不把 reset 后的 update 数值伪装成整步峰值。
wall 模式的 allocator 统计按 host allocator 边界取样，跨边界异步释放可能影响相位归属；
精细显存比较优先使用相同 `cuda` 模式。

## FILES_CHANGED

| 文件 | 修改原因 |
| --- | --- |
| `scripts/train_grpo.py` | 添加默认不写入 config 的 opt-in CLI，保护既有 manifest identity |
| `src/training/performance.py` | recorder、events、memory、shape hooks、原生 Trainer 方法轻量包装 |
| `src/training/grpo.py` | 接入 recorder、阶段边界、公共 optimizer callbacks 和 JSONL schema |
| `src/training/policy.py` | 原 sample 各现有调用外增加 scope，不重写 generate |
| `src/training/token_trace.py` | 基于现有 ownership 的统计、prefix/budget/CPU tokenization 计时 |
| `src/training/rollout.py` | opt-in episode 数据、reward 计时、含 cap 的准确 generation 边界 |
| `scripts/summarize_grpo_performance.py` | 只读新旧 JSONL，输出 warmup 排除后的统计、完整 raw profile 和配对比较 |
| `tests/training/test_performance.py` | counters、cap、G=8 顺序、默认关闭、fake CUDA 边界和异常恢复 |
| `tests/training/runtime/test_cpu_preflight.py` | 提取既有真实 GRPO update/resume 检查，允许相同 fixture 的模式比较 |
| `tests/training/runtime/test_performance_cpu.py` | 三种模式 tiny CPU 实模型采样、梯度、权重及 resume 等价性 |
| `docs/GRPO_P0_PERFORMANCE.md` | 本报告、指标定义和未执行的 benchmark 方案 |

## SEMANTIC_INVARIANTS

没有新增 generate/sample，没有获取/恢复/推进 RNG，没有 reseed；metadata/task schedule/session
创建次数及顺序完全沿用旧代码。没有更改 reward、advantages、mask、loss、梯度累积、LoRA、
optimizer、scheduler 或 checkpoint 内容；instrumentation 不进入 state_dict。

默认无 `performance_profiling` config key；因此旧默认 run identity 不变。显式模式是新 run 的
identity 一部分，同一 run 的 resume 保持相同 flag，不允许借 P0 绕过既有 manifest guard。
没有调整 max context/new tokens、EOS、temperature/top_p/top_k、thinking 或 cache 行为。
`RolloutResult` 未增加 dataclass 序列化字段，只有 enabled 时动态附加 profile；evaluator 输出不变。

真实 CPU 对照逐项检查同一 `single_persona` fixture 的完整 sampled IDs/logprobs/env_mask、
metadata、advantages、rewards、有效梯度、LoRA 最终 hash 和 torch RNG 状态；默认关闭、wall、
cuda CPU 回退一致，均包含一次 native checkpoint 和新 Trainer resume。
这不替代下一轮 GPU 非确定性/性能验证。

## TESTS_RUN

均在本地执行，GPU 不可见，未安装依赖。

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest \
  tests/training/test_rollout.py tests/training/test_policy.py tests/training/test_grpo.py -q
# 51 passed, 1 skipped（基础回归）

CUDA_VISIBLE_DEVICES='' PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  RUN_TRAINING_PREFLIGHT=1 .cache/training-preflight-venv/bin/python -m pytest \
  tests/training/runtime/test_performance_cpu.py -q
# 1 passed（三种模式 + native update/resume）

CUDA_VISIBLE_DEVICES='' PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  RUN_TRAINING_PREFLIGHT=1 .cache/training-preflight-venv/bin/python -m pytest tests/training -q
# 173 passed, 3 skipped（最终回归）

CUDA_VISIBLE_DEVICES='' PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .cache/training-preflight-venv/bin/python -m pytest tests \
  --ignore=tests/rewards/test_shopsim_reward.py -q
# 280 passed, 11 skipped（增加最后两项测试之前）
```

新增纯 CPU instrumentation tests：9 passed；`compileall`、`git diff --check`、CLI help 与
benchmark 的 `bash -n` 静态语法检查均通过；没有执行 benchmark。

全仓系统 Python 尝试：259 passed、24 skipped、20 failed，失败是未安装 Transformers/未加入
ShopSimulator import path。改用已有训练 venv 后上述范围通过；上游 reward tests 加上正确
`PYTHONPATH=src:../ShopSimulator-main/shop_env` 仍有 10 failed、2 passed，原因是此 venv
没有 `spacy`。没有安装包、修改 reward 或掩盖该限制。3 个 training skip 是未设置本地 tokenizer opt-in 路径的检查。

## WHAT_CAN_NOW_BE_MEASURED

可得到实际每组 wall、generation/env/本地 reward；generate、transition、已有 D2H、tokenizer
子阶段；current-policy model forward/logprob/entropy、loss+metrics、backward、optimizer、
preparation 和 Trainer residual；token ownership、重复 prefix、padding、logit shapes；
分阶段 allocated/reserved peaks。可将新旧 JSONL 自动汇总，不需人工 grep 恢复关键字段。

## WHAT_STILL_CANNOT_BE_CLEANLY_MEASURED

- prefill 与 autoregressive decode：保留为 aggregate `model_generate`。
- decoder 与 LM head：保留为 `model_forward`。
- selective log-softmax 与 entropy 单独的 GPU kernels：目前仅 model 后的较粗 residual。
- copy 的纯传输时间、完整 Trainer logging 内部、最终 adapter/tokenizer export、实际显存流量。
- 原 Trainer 内部已有 `.item()` 等同步的独立耗时：会落入其所在 scope，不新增强行同步来拆分。

明确不可分的项目记录 `NOT_SEPARATELY_MEASURABLE_WITH_CURRENT_INSTRUMENTATION`。

## KNOWN_MEASUREMENT_OVERHEAD

默认只增加分支/nullcontext 等轻量 Python 操作，没有事件、hook、额外 JSON 或主动同步。
wall 增加 timers、counter list、每次 logprob 临时 hook 和结构化写入。cuda 另增加每 scope
一对事件与两次阶段末同步。没有每 token hook。真实 GPU overhead **尚未测量**，不提供伪精度百分比。

下一轮用相同 seed/task schedule/init 的 off/wall/cuda runs 配对。若 wall 中位 group wall 比
关闭模式增加超过 5%，或 cuda 超过 10%，先审查事件、写入和同步开销，不能把 profiler 路径
当成无扰动 baseline。阈值是工程验收目标，不是已测结果；若工作负载/LoRA hashes 不同，
比较无效，先调查差异，不得用 timing 得出优化结论。

## NEXT_GPU_BENCHMARK

**以下命令只用于下一轮，未执行。** 前置条件：另行授权后将 P0 代码部署到有效 checkout，
并已有健康 TRAIN 服务；当前服务不可用，命令会在预检处退出，不会启动服务。

工作负载固定为 base Qwen3-8B + fresh LoRA r8/alpha16/q,k,v,o，single_persona TRAIN manifest，
seed=1、strict reward、G=8、groups/update=1、microbatch=1、30 action steps、512 new tokens、
32768 context、temperature/top_p=1、top_k=0、min_p=0、non-thinking、scheduler horizon=200。
模型路径、manifest 以及 venv 均已通过远端只读检查。

off、wall、cuda 各跑 4 个更新：第 1 个为真实更新 warmup（单独保留），随后 3 个作为测量样本。
不额外 generate 来预热，不重置中途 RNG。三个 run 从相同模型和 seed 开始，具有相同任务调度
和在线权重演进。3 个样本是三个 scheduled task groups，**不是固定同一任务的 IID 重复**；
按 step/task 配对，再看 median/min/max，初次 admission 不足以估计全任务分布尾部。

每组主要边界为 `on_step_begin → on_step_end`；另报告 Trainer 总 runtime 和 checkpoint。
同时输出新 `step_wall_with_final_sync_s` 与历史口径 `rollout_wall_s + update_wall_s`，
不能拿只排除 checkpoint 的新指标直接宣称相对历史 runtime 加速。

验收：

1. 每次 8 个同 task/schedule_index 的 contiguous replicas，1 个 optimizer step；所有计数自洽，
   `sampled+environment=completion<=padded`，trajectory=prompt+completion。
2. 所有 timer 有限非负（相减 residual 如出现显著负值，视为边界错误）；cuda events 完整、
   两阶段峰值与 entry 一致、无 OOM。actual logits shape 与 TRL 源码路径吻合。
3. 对比 manifest 中 sampling/model/config/dependencies；对比 task/order、token counts、reward、
   LoRA hash。相同设备/确定性条件下应一致；出现差异先判定采样/服务/非确定性原因，不能接受语义漂移。
4. 至少有非零 group variance 的更新，且 LoRA 更新有效；零 advantage 不必强求每步 hash 改变。
5. wall/cuda overhead 满足前述门槛；否则关闭 instrumentation 可即时回到旧路径，不改变已有 checkpoint。
6. P0 通过后只授权 P1 设计/实现；不据 3 个 persona groups 宣告正式训练经济性，也不预设 P2。

```bash
ssh rtx-4 'bash -s' <<'BASH'
set -euo pipefail
cd /root/autodl-tmp/shop-rl-eval/code
P0_PY=/root/autodl-tmp/shop-rl-preflight/.venv/bin/python
P0_MODEL=/root/autodl-tmp/Qwen3-8B
P0_TASKS=/root/data/shopsim/manifests/train_single_persona.json
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
# 部署与 TRAIN health 预检；失败即退出，不启动服务、不修改原 run。
test -f src/training/performance.py
test -f scripts/summarize_grpo_performance.py
test -f "$P0_TASKS"
"$P0_PY" -B - <<'PY'
from scripts.train_grpo import validate_train_endpoint
from training.grpo import load_grpo_config
from importlib.metadata import version
assert version("trl") == "1.12.0"
assert version("transformers") == "4.57.6"
assert load_grpo_config()["max_action_steps"] == 30
print(validate_train_endpoint("http://127.0.0.1:5100"))
PY
P0_RUN_ROOT="$(mktemp -d /root/autodl-tmp/shop-rl-eval/runs/p0-grpo-persona-XXXXXXXX)"
git rev-parse HEAD > "$P0_RUN_ROOT/code-head.txt"
sha256sum src/training/{grpo,performance,policy,rollout,token_trace}.py \
  scripts/{train_grpo,summarize_grpo_performance}.py > "$P0_RUN_ROOT/source.sha256"
for P0_MODE in off wall cuda; do
  "$P0_PY" -u scripts/train_grpo.py \
    --scenario single_persona --init base --reward strict --seed 1 \
    --model-path "$P0_MODEL" --train-task-manifest "$P0_TASKS" \
    --endpoint http://127.0.0.1:5100 \
    --output-dir "$P0_RUN_ROOT/$P0_MODE" \
    --num-generations 8 --task-groups-per-update 1 \
    --per-device-train-batch-size 1 --max-steps 4 \
    --scheduler-horizon 200 --admission \
    --lora-r 8 --lora-alpha 16 --target-modules q_proj k_proj v_proj o_proj \
    --learning-rate 1e-6 --save-steps 1 --logging-steps 1 \
    --max-new-tokens 512 --max-context-tokens 32768 --temperature 1 --top-p 1 \
    --performance-profiling "$P0_MODE" \
    2>&1 | tee "$P0_RUN_ROOT/$P0_MODE.console.log"
done
"$P0_PY" scripts/summarize_grpo_performance.py --warmup 1 --groups-per-update 1 \
  "$P0_RUN_ROOT/off/metrics.jsonl" \
  "$P0_RUN_ROOT/wall/metrics.jsonl" \
  "$P0_RUN_ROOT/cuda/metrics.jsonl" > "$P0_RUN_ROOT/performance-summary.json"
printf 'P0 artifacts: %s\n' "$P0_RUN_ROOT"
BASH
```

摘要保留所有逐轨迹/逐阶段数据、warmup 和 LoRA hashes；`comparisons_to_first` 只在可观测
workload 字段匹配时给出 median wall 差异。这个布尔值不能代替完整 manifest/token stream
等价性审查。P1 前可将本次 off 模式结果冻结为真正同场景基线。
