# WP02 §4 环境重放试点（Phase I 收尾）

本试点要回答一个问题：历史学生评测都缺少 Observation 原文（EV-05）。如果用 `task_id` 加上原始逐轮模型输出（`visible_response`）去驱动 ShopSimulator TEST 服务，能不能逐字复现当时的 Observation 和终局结果？如果能，就可以给这些评测提供“经验证的 replay-derived 观察”。

**结论：可行。**

- Direct 新评测的 36 题都带当时的 Observation 原文。427 轮重放 Observation 中，427 轮与原文逐字相同（100%）；终局 status、步数、环境回显动作序列、8 项指标全部一致（36/36）。
- 历史 E0/E1/E3 分层抽样 38 题，终局全部一致（38/38）。逐轮输入 token 数也全部相等（482/482 轮）。
- 服务冷启动后的第一题（EV-16）也逐字一致。

整个过程只用 CPU，没有调用任何模型。重放产物都单独存放并标注 `provenance: replay-derived`，没有写回原始记录。

## 1. 方法

脚本是 `scripts/phase1_final/replay_episodes.py`，只依赖标准库和仓库内的 `rollout.prompt`、`rollout.protocol`、`rewards.shopsim_reward`，不 import torch。它有三个子命令：

| 子命令 | 位置 | 作用 |
|---|---|---|
| `prepare` | 本机 | 读原始 `episodes.jsonl` 和 `responses.jsonl`，为每题选出最终尝试的逐轮输出，写成重放输入 |
| `run` | sulab（CPU） | 按 rollout 的调用序列驱动 TEST 服务，逐轮记录 Observation 全文和 sha256、`action_valid`、`done`、终局 8 项指标与 reward payload；可选用 Qwen3-8B tokenizer 重算每轮输入 token 数 |
| `compare` | 本机 | 与原始记录对照，输出逐题表、逐轮表和分级 |

**最终尝试的选取（EV-09）**：先按 `manifest_index` 分组，再在 `turn==1` 处切分出各次尝试。每题取轮数与终止状态相符的最后一次尝试：success、terminal_unsuccessful、max_steps 要求轮数 = 步数；malformed_action、context_limit 要求轮数 = 步数 + 1；invalid_action 两者皆可。另外要求轮号连续。

全量统计中，E0、E1、E3 分别有 3、4、2 题存在多次尝试。凡是轮数符合的尝试，彼此的输出都完全相同，与 EV-11 一致。本次抽中的题都只有 1 次尝试。

### 1.1 调用序列与 `AgentRollout.run`（`src/training/rollout.py`）的对齐

1. **reset**：每题新开一个会话，`POST /reset {scenario: single_persona, task_id}`。校验项与 `TeacherEnvClient` 相同，包括 `evaluation_rng == {test_runtime_task_session_sha256_v1, 1}`、task/scenario 身份和 `environment_version`。然后用 `policy_context_from_reset` 和 `build_initial_messages` 构造首轮消息，首轮 Observation 取 `policy_observation`。
2. **每轮**（最多 30 步），按原始第 k 轮输出依次处理：
   - 原始该轮 `context_limit=true`：判 `context_limit`，不解析、不执行（rollout 第 132–140 行）。
   - `trace_visible_action` 判定动作不规范：判 `malformed_action`，不调用环境。
   - 否则 `POST /step {session_id, response: 原始 visible_response}`。HTTP 4xx 且 error 为 `invalid_action` 或 `malformed_action` 时判 `invalid_action`，与客户端分类一致；其他错误按基础设施错误记录，不判分。
   - step 成功：记录回显动作，步数 +1，执行 `append_turn(response, policy_observation)`。若 `action_valid is False`，判 `invalid_action`；若 `done` 或 `over`，用 `metrics_from_environment(alpha=1.0)` 计算 8 项指标，`r_succ==1` 判 success，否则判 terminal_unsuccessful。
   - 30 步用完仍未终止：判 `max_steps`。
3. **release**：在 finally 中 `POST /release`，与 rollout 相同。
4. **token 校验**：每轮生成前，用 `apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)` 计算 token 数，与原始 `input_tokens_before_generation` 比较，口径与 `QwenPolicy.generate` 相同。E0/E1/E3/Direct 都不是少样本运行，没有 `inject`。
5. **环境随机性**：完全由服务按 `local_rng(1, scope, scenario, task_id)` 决定，与 episode_seed 无关（episode_seed 只影响模型采样）。全程串行、单会话，`internal_slot` 恒为 0；原评测有 4 路并发，slot 可能不为 0，但结果仍逐字一致。

### 1.2 环境与代码版本

- 服务：sulab `code-sulab/scripts/remote_teacher_env_service.py`，由 `scripts/eval_env.py start` 启动，参数为 `--task-split test --eval-seed 1 --port 5200`，与历史评测相同。`code-sulab`、`code-direct`、`code-shard` 和本机仓库中以下四个文件的 sha256 完全相同：
  - `remote_teacher_env_service.py`：`f950aad2…`
  - `rollout/protocol.py`：`5a7d941c…`
  - `rewards/shopsim_reward.py`：`9a35a365…`
  - `env/evaluation_rng.py`：`c0d78f38…`
- 服务 health 报告：`policy_observation_version=single-eval-policy-v1`，`profiler_protocol_version=p3a-visible-action-v2`，`source_fingerprint=unknown`（与历史相同，EV-08）。
- catalog、索引和上游 ShopSimulator 用的是 sulab 上历史评测所用的同一份目录：`$SHOPRL_REMOTE_ROOT/data/shopsim/…`。
- 重放进程用 `yanhongfei_shoprl_train` 的 Python（只用于 transformers tokenizer），设了 `CUDA_VISIBLE_DEVICES=""`，没有加载模型。sulab 上的副本 `replay_episodes.py` 与本机版本的 sha256 同为 `e2bada1f…`。

## 2. 服务启停记录（时间取 sulab `date`，CST +0800）

| 时间 | 事件 |
|---|---|
| 21:51:20 | 预检：5200 无监听，无 `eval_policy` 或服务进程；`run/` 下无 5200 pidfile |
| 21:58:57 | 驱动 `run_pilot.sh` 再次预检，通过；第 1 次 `eval_env.py start` 遇到已知的 “unexpected service command” 竞态，由 helper 自行终止子进程并删除 pidfile |
| 21:59:03 | 第 2 次 start 成功：PID 239701，starttime 12063953，health 显示 `runtime_loaded=false` |
| 21:59:04 | 冷启动题：Direct #506 作为服务启动后的第一题（`cold_start=true`） |
| 21:59:33 – 22:00:13 | Direct 36 题（热） |
| 22:00:13 – 22:01:02 | E0/E1/E3 抽样 38 题 |
| 22:01:02 | health 显示 `active_sessions=0`，执行 `eval_env.py stop`，输出 “Stopped owned TEST PID 239701; 5100 untouched” |
| 22:01:04 | `curl /health` 不可达；`run/` 下只剩 `shop_env_test_5200.lock` 和他人的 `shop_env_train_5100_sulab.pid`，5200 pidfile 已删除 |
| 22:01:45 | 复查：没有 `remote_teacher_env_service`、`eval_policy` 或重放进程，5200 无监听 |

服务的 Flask 访问日志按 `eval_env.py` 的固定路径追加写入 `logs/shop_env_test_5200.log`（只追加，未覆盖）。完整驱动日志见 `sulab_pilot.log`，驱动脚本见 `run_pilot.sh`。

## 3. 结果

### 3.1 Direct 新评测（`sulab-grpo-direct-final-full-single_persona-seed1-from506`，manifest_index 506–541）

| 项目 | 结果 |
|---|---|
| 逐轮 Observation 逐字一致 | **427/427 轮（100%）**；冷启动题另有 30/30 轮 |
| 逐轮输入 token 数一致 | 427/427 轮 |
| 终局 status / 步数 / 回显动作序列 / 8 项指标 | 36/36、36/36、36/36、36/36 |
| 状态覆盖 | terminal_unsuccessful 13，invalid_action 13（均为 `action_valid=false` 路径），max_steps 8，success 1，context_limit 1 |

逐轮明细见 `observation_match.csv`，按 sha256 和字符数比较，不含原文。

### 3.2 EV-16（服务冷启动第一题）

首个 reset 时服务还没有共享 runtime，会在 `runtime` 作用域下构造环境（`service:269`），之后的题在 `session` 作用域下构造。本试点特意把 Direct #506（`941032515498`，30 步 max_steps）放在服务启动后第一个重放。结果是冷启动重放的 30 轮 Observation 与原始记录逐字相同，与之后的热重放也相同。原始 Direct 运行中这一题是在服务已被其他评测加载后才执行的，属于热路径。

也就是说，至少对这一题，冷、热两条路径产出相同的 Observation。所以全量重放不需要“预热题”。这是单题证据，不能证明对所有题都成立：全量重放时，每次服务启动后的第一题仍应单独复核，或者在它之前先用一个无关题预热。

### 3.3 历史抽样（`replay_results.csv`）

抽样方法：按 status 分层，用 `random.Random(20261201)` 抽取，各层题数为 success 2、terminal_unsuccessful 2、invalid_action 2、max_steps 2、context_limit 2、malformed_action 1。另外强制纳入各运行段的首题：E0 为 0 和 823，E1 为 0 和 860，E3 为 0。强制纳入的题按其自身 status 计入，所以各层实际题数会多出几题。

| 运行 | 题数 | status | 步数 | 回显动作 | 8 指标 | 逐轮 token 数 | 状态覆盖 |
|---|---|---|---|---|---|---|---|
| E0 Base（merged，0–822 @0377805，823–1342 @9de457c） | 13 | 13/13 | 13/13 | 13/13 | 13/13 | 201/201 | success 3，terminal 2，invalid 2，max_steps 3，context_limit 2，malformed 1 |
| E1 SFT（merged，0–859 @0377805，860–1342 @9de457c） | 13 | 13/13 | 13/13 | 13/13 | 13/13 | 146/146 | success 4，terminal 2，invalid 2，max_steps 2，context_limit 2，malformed 1 |
| E3 GRPO-SFT-init（单一来源 @0377805） | 12 | 12/12 | 12/12 | 12/12 | 12/12 | 135/135 | success 3，terminal 2，invalid 2，max_steps 2，context_limit 2，malformed 1 |
| 合计 | 38 | 100% | 100% | 100% | 100% | 482/482 | — |

两个代码 commit 的分段都覆盖到了。

## 4. 分级（按 `02_ENGINEERING_DATA_AUDIT.md` §4 的四级）

| 级别 | 判定规则 | 本试点 |
|---|---|---|
| 原始当时记录 | 运行时直接写入的 Observation（Direct 从 #506 起的 `policy_observation`） | Direct 36 题：原文本身就是原始记录，重放逐字复现，用于验证重放方法 |
| 经验证可重建（replay-derived） | 重放终局（status、步数、回显动作、8 项指标）全部一致，且逐轮输入 token 数与原始 `input_tokens_before_generation` 全部相等 | E0 13、E1 13、E3 12，共 38 题 |
| 无法确认与原始一致 | 终局一致但 token 数有不等，或终局有任一项不一致 | 0 |
| 缺失或无法重建 | 重放出现基础设施错误，或原始记录缺少可用的逐轮输出 | 0。另外，`p6a-base-128-single-seed1` 没有 `responses.jsonl`，按定义属于此级（不在本次范围内） |

逐题分级见 `replay_results.csv` 的 `grade` 列。

## 5. 可行性结论与全量方案

**结论**：在同一份 sulab 环境（代码、catalog、索引、上游 ShopSimulator）上，用 task_id 加最终尝试的 `visible_response` 重放，可以逐字复现原始 Observation。在有原文的 Direct 上，427/427 轮逐字一致，这直接证明了重放方法本身是可靠的。在没有原文的历史运行上，终局 5 项校验和逐轮 token 数全部一致，满足“经验证可重建”的判定条件。

**全量方案**：

1. 对每个运行执行 `prepare --all`。
2. 在 sulab 上起一个 TEST 服务，串行执行 `run --tokenizer $MODEL`（可续跑：按 `(run, manifest_index, tag)` 只追加）。
3. 执行 `compare` 并对每题分级。
4. 原始重放输出只放在新目录，并标注 `replay-derived`。

**耗时估计（CPU、串行、含 tokenizer 计数）**：本试点热重放 74 题共 909 轮，用时 89 秒，约 0.10 s/轮；服务冷启动约 22 s。按各运行 `responses.jsonl` 的总轮数估算：

| 运行 | 轮数 | 预计耗时 |
|---|---|---|
| E0 | 约 16.8k | 约 28 分钟 |
| E1 | 约 11.4k | 约 19 分钟 |
| E3 | 约 11.5k | 约 19 分钟 |

E0/E1/E3 全量合计约 1.1 小时。若再加上 SFT-25/50 和 Direct 全量等运行，按每运行 20–30 分钟计，合计约 3–4 小时。长上下文轮次的 tokenizer 计算较慢，所以耗时会随平均上下文长度增长。

存储：每轮 Observation 全文约 2.2 KB，三个运行合计约 40k 轮、约 90 MB，应留在 sulab 或 Release，不进仓库。

## 6. 局限

- **环境同一性**：重放与历史评测用的是 sulab 上同一份 catalog、索引和上游目录，所以本结论只对 sulab 上的评测成立。AutoDL 或 Ascend 上的评测是否与 sulab 环境相同，仍待验证（EV-08，`source_fingerprint=unknown`）。本试点没有对 catalog 或索引做哈希核对。
- **历史题没有原文，只是间接验证**：历史题的判定依据是 token 数相等。这是必要条件，不是充分条件：理论上两段等长但内容不同的文本也会给出相同的 token 数。不过还有终局指标和环境回显动作逐一相同作为约束，加上 Direct 上 427/427 逐字一致作为方法验证，这种情况出现的可能性很低。
- **未覆盖的路径**：
  - 服务端 HTTP 422 `invalid_action`/`malformed_action` 路径。抽样中的 invalid 都是 `action_valid=false`。
  - 原始 `context_limit` 中“模型未调用”（remaining ≤ 0）与“生成被截断”两种子类型没有分开统计。重放对两者的处理相同，都是不执行动作。
  - 只测了一次冷启动。
- **抽样规模**：每个运行只有 12–13 题，对罕见路径的统计把握有限。
- **非实时**：重放时间、`internal_slot`（恒为 0）、会话 ID 等都与原始运行不同，所以重放产物不包含任何计时信息。

## 7. 文件

| 文件 | 内容 |
|---|---|
| `replay_results.csv` | 逐题对照：Direct cold 1 + Direct 36 + 历史 38，含 grade |
| `observation_match.csv` | Direct 逐轮 Observation 对照（sha256、字符数、逐字一致标志），457 行（main 427 + cold 30） |
| `replay_sample.jsonl` | 小样例：Direct #511 与 E1 #0 的完整重放记录（含 Observation 全文），标注 `replay-derived` |
| `run_pilot.sh` | sulab 上的驱动脚本（预检、启动、冷/热/历史重放、停止） |
| `sulab_pilot.log` | 驱动日志（含启停证据） |
| sulab `~/yanhongfei/shop-rl/replay-pilot-20261201/` | 原始重放输出 `replay_output.jsonl`（75 条，sha256 `d0952bc3…`）、`inputs/`、`pilot.log`、脚本副本 |

复现命令（本机）：

```bash
python3 scripts/phase1_final/replay_episodes.py prepare --eval-dir <run>/eval --label E0 --force-indices 0,823 --out input_E0.jsonl
# sulab：source shoprl_env.sh 后执行
CUDA_VISIBLE_DEVICES="" $PY replay_episodes.py run --tokenizer $MODEL --input input_E0.jsonl --out replay_output.jsonl
python3 scripts/phase1_final/replay_episodes.py compare --input input_*.jsonl --replay replay_output.jsonl --out-dir <dir>
```
