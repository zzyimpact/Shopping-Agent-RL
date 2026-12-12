# WP02 §4 评测数据与证据完整性审计

本目录审计**已完成**的历史评测，范围包括 full-test 主运行、分片与 merged，fixed-128，27B 参考与诊断，以及早期作废运行。

> **更新（2026-12-12）**：SFT-25、SFT-50 与 Direct GRPO 已补齐为 1343 题并登记（Release `phase1-final-closeout-v1`）。本次重跑的结果：
> - 39 个运行，1017 项检查：905 PASS / 65 INFO / 46 WARN / 1 FAIL。唯一的 FAIL 仍是作废运行 `p6a-base-128-single-seed1` 缺 responses；WARN 为 TEST 服务指纹标签是 `unknown`、停机中断没有写 errors.jsonl（EV-10）等已知项。
> - 628 项指标复算全部一致；长表 19,936 行。
> - 新增三个 merged 运行的来源 sha256、逐行相等和 errors 拼接均为 PASS。Direct 五段为 Ascend [0,506) 与 sulab [506,895)、[895,1013)、[1013,1188)、[1188,1343)，按预定的起点归属取题。
> - 续跑没有改变已完成的题：t014 时点的 SFT-25 863 + 30 题与完整分片同题逐题相同。
> - t014 的三个部分快照改登记为 `<run_id>@t014-partial`（identity=invalidated，已被取代），不再进入 canonical。
>
> 下文 §2–§7 的计数和“部分”行是 12-01 第一版的记录；现行数字以 `*.csv` 和本段为准。

所有数字都由脚本从逐题文件重算，可重跑。下文分三类表述：

- **事实**：脚本或代码直接给出的结果。
- **推断**：基于事实的解释，明确标注。
- **待验证**：需要额外运行才能确认的内容。

## 1. 方法

```bash
python3 -I scripts/phase1_final/eval_evidence_audit.py \
  --recv /data/ubuntu/hongfei_1/phase1-closeout/recv \
  --out experiments/results/phase1_final/eval_audit      # 约 7 秒；只用标准库，无需 torch
```

- **输入（只读）**：输入是 6 个 Release 解包后的 `<tag>/x/<附件>/`，包括 episodes、responses、errors、summary、config、run_manifest、merge.json 和控制台日志。另外用到 `experiments/archive/`（files.tsv、eval__summary.json、index.json），以及 `experiments/results/{t004,t005_t014,t010,t014}*/report.json`。
- **运行登记**：脚本内的 `REGISTRY` 显式写出每个运行的实验身份。脚本会扫描所有 `eval/summary.json`，有未登记的运行就报 WARN；本次为 0 个。
- **指标口径**：`src/training/eval.py::evaluation_summary` 以 AST 方式抽取后执行，与正式汇总同一函数；`METRIC_KEYS` 来自 `src/rewards/shopsim_reward.py`。逐行不变量按 `rollout.py` 与 `metrics_from_environment` 的语义检查，包括：
  - `r_strict` 等于四个分量之积；
  - `r_succ` 等于 `r_strict==1`；
  - `r_alpha` 等于组合值；
  - `success`、`terminal_unsuccessful` 与 `r_finish`、`r_succ` 一致；
  - 非终局状态的 8 项指标全为 0；
  - `steps` 等于 `len(actions)`，`max_steps` 时恰为 30 步，终局最后一个动作是 `buy now`。
- **合并规则**：按 `scripts/merge_eval_shards.py` 复核，包括来源 sha256、逐行相等、多余行丢弃和 errors 拼接。
- **responses**：同一 `manifest_index` 的 `turn` 回到 1 即视为一次新尝试。最终尝试的生成次数和 generated_tokens 须与 episode 一致。被丢弃的尝试与最终尝试逐轮比较 `visible_response+token_ids` 的指纹。
- **输出文件**：

| 文件 | 内容 |
|---|---|
| `comparability_matrix.csv` | 每个运行一行，共 29 行 |
| `checks.csv` | 760 项逐运行检查：683 PASS / 46 INFO / 30 WARN / 1 FAIL |
| `recomputed_metrics.csv` | 复算值、548 项核对、部分运行的同题子集参照 |
| `episodes_long.csv.gz` | 12,384 行统一长表，1.8 MB |
| `findings.csv` | 17 条发现 |

## 2. 可比性矩阵（摘要）

完整列见 `comparability_matrix.csv`，包括 adapter 路径与本地副本哈希、torch/transformers、采样参数、seed 策略、环境 RNG、上下文边界策略、状态分布、errors、检查计数等。

**正式口径**：非思考采样，temperature 0.7、top_p 0.8、top_k 20、min_p 0；512 新 token，32,768 上下文，30 步，strict 奖励（alpha=1）；seed=1，逐题 seed = 1 + manifest_index；环境 RNG 为 `test_runtime_task_session_sha256_v1`。除特别标注外，下表各运行都满足此口径（`formal_contract` 检查 PASS）。

| 运行（简称） | 实验 | 身份 | 题集 | 题数 / 覆盖 | 设备 | 代码 commit | adapter 本地副本 sha256 | Rsucc |
|---|---|---|---|---|---|---|---|---|
| base-full-merged | E0 | 正式 | full | 1343/1343 | sulab 4090D | 0377805[0,823) + 9de457c[823,1343) | — | 0.1028 |
| base-full（主） / -from823 | E0 | 分片来源 | full | 899 / 520 | sulab | 0377805 / 9de457c | — | 0.1034 / 0.0942 |
| sft-full-merged | E1 | 正式 | full | 1343/1343 | sulab | 0377805[0,860) + 9de457c[860,1343) | 7669546d…（两份副本一致） | 0.2710 |
| sft-full（主） / -from860 | E1 | 分片来源 | full | 1029 / 483 | sulab | 同上 | 同上 | 0.2779 / 0.2608 |
| grpo-sft-init-final-merged | E3 | 正式 | full | 1343/1343 | sulab | 0377805 | 7a0c9b4d… | 0.2822 |
| grpo-sft-init-final（主） | E3 | 副本（merged 的唯一来源，逐行相同） | full | 1343 | sulab | 0377805 | 同上 | 0.2822 |
| sft025-full + -from1090 | SFT-25 | 部分 | full | 863+30=893，缺 [863,1090)、[1120,1343) | sulab | 0377805 / 9de457c | 85a3bfd5… | 0.1075（合计） |
| sft050-full | SFT-50 | 部分 | full | 1164，缺 [1164,1343) | sulab | 0377805 | b3cb4587… | 0.1452 |
| direct-grpo-final-fulltest | E2 | 部分 | full | 506，缺 [506,1343) | **Ascend 910B4**，torch 2.7.1 | dd1d8f3 | 52027b0d…（与交接记载一致） | 0.1107 |
| direct-grpo-ascend-20261126 | E2 | 仅 summary 快照 | full | 401 | Ascend | — | — | 0.1172 |
| mac-mps-direct-grpo-1000-1343 | E2 | 诊断，0 题完成 | full | 0 | Mac MPS，git_dirty | dd1d8f3 | 52027b0d… | — |
| base-fixed128-sanitized-post32k | E0 | 辅助 | fixed-128 | 128 | **AutoDL PRO 6000** | 7c028f7 | — | 0.0703 |
| sft-fixed128-sanitized | E1 | 辅助 | fixed-128 | 128 | **AutoDL PRO 6000** | 3cde585 | 7669546d… | 0.2812 |
| e1-sft025-128 / e1-sft050-128 | SFT-25 / SFT-50 | 辅助 | fixed-128 | 128 / 128 | sulab | 0377805 | 85a3bfd5… / b3cb4587… | 0.1172 / 0.1406 |
| fewshot2-128 | few-shot-2 | 辅助 | fixed-128 | 128 | sulab | 0377805 | —（k=2，seed=1，few-shot-compact-v1） | 0.0938 |
| grpo-sft-init-ckpt26-128 | E3@26 | 辅助，中途 checkpoint | fixed-128 | 128 | sulab | 0377805 | c8a2af5a…（两份副本一致） | 0.2344 |
| grpo-direct-ckpt14-128 | E2@14 | 辅助，中途 checkpoint | fixed-128 | 128 | sulab | 0377805 | 65a62983…（两份副本一致） | 0.0625 |
| qwen38-27b-fp8-128 | 27B | 辅助参考 | fixed-128 | 128 | sulab vLLM FP8 | 3d94916 | — | 0.2812 |
| qwen38-27b-fp8-128-tokens1024 | 27B | **诊断**（max_new_tokens=1024，`formal_evaluation=false`） | fixed-128 | 128 | sulab vLLM | 3d94916 | — | 0.3906 |
| p6a-base-128-single-persona-v4 | E0 早期 | 作废（被 post32k 取代） | fixed-128 | 128 | AutoDL | b1070e6 | — | 0.1172 |
| p6a-base-128-single(-v2/-v3/-v4) | E0 早期 | 作废，single 场景 | fixed-128-single | 31/61/12/128 | AutoDL | 各异 | — | — |
| p6a-decoding-diagnostic | 解码诊断 | 诊断，single 场景 | 6 题 | 6 | AutoDL | 385c0b9 | — | — |

- **adapter 哈希**：评测的 run_manifest 不记录 adapter 哈希。表中哈希是按 `adapter_path` 尾部匹配本地副本后计算的，属于推断关联（EV-07）。
- **精度**：HF 运行为 bfloat16，这是 `src/training/policy.py` 的默认值，config 未记录；27B 为 FP8 权重。

## 3. 逐运行审计结果（事实）

对全部 27 个有逐题数据的运行检查了以下各项，结果均为 PASS：

- 题号连续，从 start_index 起；无重复 manifest_index 或 task_id。
- `episode_seed == 1 + manifest_index`。
- task_id 与题集清单同位置一致：full 题集 sha256 `610997d5…`，fixed-128 题集 `0d9bfa89…`，run_manifest 的 `task_ids_sha256` 一致。
- scenario 一致；逐行不变量全部满足，0 违例。
- summary 与复算一致：8 项指标、status_counts，以及 success/finish/action/invalid/malformed/total_steps/total_generated_tokens 等计数。
- 本地文件 sha256 与 `experiments/archive/*/files.tsv` 一致，`eval__summary.json` 与本地 summary 相同。

早期运行有以下例外，均不影响正式口径：

- 3 个最早的 p6a 运行没有 manifest_index 字段，脚本改用清单前缀比对，结果 PASS。
- `p6a-base-128-single-seed1`（作废）没有 responses.jsonl，这是唯一的 FAIL。

**状态分布与故障分类**

- **模型失败**：表现为 status 中的 invalid_action、malformed_action、max_steps 和 context_limit。各运行的分布见矩阵 `status_counts`。
- **基础设施失败**：不计入 episodes，失败的题会从头重跑。记录在 errors.jsonl 中，共有以下几类：
  - TeacherEnvError：E0 2 次、E1 2 次、E3 2 次、SFT-25 2 次、SFT-50 2 次、ckpt14 1 次、ckpt26 1 次；
  - E1 idx 9 的 GPU OutOfMemoryError，记为 `event=error` 而非 infrastructure_error（EV-14）；
  - 人工停止（KeyboardInterrupt）：E2 idx 506、27B idx 87。
- **中断后的题都已重跑完成**：各运行里报过错的题，最后都有完整的 episode。唯一的例外是运行在该题停止，如 E2 停在 idx 506。
- **errors.jsonl 不是完整的中断记录**（EV-10）：E0 idx 190、E1 idx 253、E2 idx 68 和 idx 422 在 responses 中有多次尝试，但没有错误记录。

**responses**

- 所有完成的 episode 都有逐轮输出。按最后一次尝试统计，生成次数和 generated_tokens 与 episodes 逐题全等。
- 被丢弃的尝试仍保留在文件里。另外，运行停止处有孤立的逐轮输出：E0 主运行 idx 899、E1 主运行 idx 1029、SFT-50 idx 1164、SFT-25 分片 idx 1120（EV-09）。

**合并一致性**（EV-13）

- 三个 merged 运行中，merge.json 记录的来源 sha256 与本地分片文件一致。
- 合并后每一行都与对应分片中的同题行逐字段相等，errors 为各分片的拼接。
- 主运行越过切点的多余行被丢弃：E0 丢弃 [823,899)，E1 丢弃 [860,1029)。
- E3 的 merged 是单一来源副本，与主运行内容相同。

**Ascend 快照**：401 题 summary 快照与 506 题文件前 401 行的复算完全一致。

**复测与确定性**（EV-11）

- **主运行与分片重叠**：同一后端、同一题、同一 seed，由独立进程执行，代码 commit 不同，wall_time 不同。E0 有 76/76 题、E1 有 169/169 题动作序列完全相同，状态和 r_succ 也相同。
- **中断重跑**：所有 HF 本地运行中，被丢弃尝试的每一轮输出（文本+token_ids）都与最终尝试的同轮输出相同，共 17 次重跑。
- **27B 例外**：唯一的一次重跑第 1 轮就不同（EV-06）。原因是 vLLM 请求不传 seed。

## 4. 指标复算核对

**结论：全部一致。** 548 项比较的差异都在容差内（报告与 summary 的容差为 1e-12）：

| 比较对象 | 项数 |
|---|---:|
| summary.json | 216 |
| `experiments/archive/index.json` | 208 |
| t004 报告 | 16 |
| t014 报告 | 16 |
| t005_t014 报告 | 56 |
| t010 报告 | 32 |
| 交接文档历史数字 | 4 |

历史 full-test Rsucc 可由逐题复现：

| 线索 | 复算 | 分母 |
|---|---|---:|
| E0 10.28% | 0.1027550（138/1343） | 1343 |
| E1 27.10% | 0.2710350（364/1343） | 1343 |
| E3 28.22% | 0.2822040（379/1343） | 1343 |
| E2 部分 11.07% | 0.1106719（56/506） | 506 |

完整 8 项指标（复算值，canonical 运行）：

| 运行 | 题数 | r_loose | r_strict | r_succ | r_finish | r_category | r_attribute | r_option | r_price |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 full | 1343 | 0.2523 | 0.1170 | 0.1028 | 0.4028 | 0.3991 | 0.2627 | 0.1250 | 0.3723 |
| E1 full | 1343 | 0.5371 | 0.3152 | 0.2710 | 0.7744 | 0.7643 | 0.5644 | 0.3387 | 0.7111 |
| E3 full | 1343 | 0.5450 | 0.3308 | 0.2822 | 0.7662 | 0.7599 | 0.5716 | 0.3501 | 0.7126 |
| SFT-25 部分 | 893 | 0.2522 | 0.1281 | 0.1075 | 0.4031 | 0.3981 | 0.2612 | 0.1420 | 0.3695 |
| SFT-50 部分 | 1164 | 0.3415 | 0.1697 | 0.1452 | 0.5326 | 0.5258 | 0.3592 | 0.1846 | 0.4794 |
| E2 部分 | 506 | 0.2682 | 0.1268 | 0.1107 | 0.4289 | 0.4180 | 0.2889 | 0.1357 | 0.3933 |
| **SFT-25 full**（12-12） | 1343 | 0.2623 | 0.1338 | 0.1124 | 0.4162 | 0.4114 | 0.2717 | 0.1479 | 0.3768 |
| **SFT-50 full**（12-12） | 1343 | 0.3415 | 0.1716 | 0.1459 | 0.5346 | 0.5283 | 0.3581 | 0.1889 | 0.4803 |
| **E2 full**（mixed-backend，12-12） | 1343 | 0.2737 | 0.1276 | 0.1072 | 0.4289 | 0.4214 | 0.2903 | 0.1400 | 0.3939 |

部分运行覆盖的是清单前缀或区间，不是随机样本。因此 `recomputed_metrics.csv` 给出了 E0、E1、E3 在相同 manifest_index 集合上的参照值（`source=SAME_INDEX_SUBSET_OF:*`），r_succ 如下：

| 子集 | E0 | E1 | E3 | 该部分运行 |
|---|---:|---:|---:|---:|
| [0,506) | 0.1087 | 0.2787 | 0.3063 | E2 0.1107 |
| [0,1164) | 0.1082 | 0.2706 | 0.2861 | SFT-50 0.1452 |
| [0,863)+[1090,1120) | 0.1053 | 0.2800 | 0.3057 | SFT-25 0.1075 |

子集难度与全量不同（EV-04）。这里只给描述性参照，不做检验，检验留给 WP03。

## 5. Observation 可用性与重放可行性

**各 run 记录了什么（事实）**

- `episodes.jsonl` 每题一行，含 task_id、manifest_index、episode_seed、status、8 项指标及 r_alpha、steps、invalid/malformed 计数、input/generated tokens、full_trajectory_tokens、observation_header_tokens、上下文限制字段和计时。其中 `actions` 是环境回显的动作串。
- `responses.jsonl` 每次生成一行，含 visible_response、raw_text（含模板）、token_ids、generated_tokens、截断标记、eos、`input_tokens_before_generation`、remaining_context_tokens 和 turn。27B 运行另有 finish_reason，没有 eos_token_ids。最早的 p6a 运行字段更少，`p6a-base-128-single-seed1` 没有这个文件。
- **没有的内容**：页面 Observation 原文、渲染后的完整 prompt、可点击动作列表、环境 reward_detail 原始 payload。所有学生评测运行都没有这些内容，这是交接文档已知的永久缺口（EV-05）。Teacher 的 raw_observations 另存于 Teacher 原始包，不属于本模块。

**重放所需信息与校验字段（评估，未实际运行）**

TEST 服务的 `/step` 接收的是模型完整回复文本，由服务端 `_extract_action_from_response` 解析动作。因此，用 `task_id` 加上逐轮 `visible_response`（最终尝试）即可驱动重放；episode_seed 只影响模型采样，与环境无关。环境侧的随机性由 `local_rng(1, scope, scenario, task_id)` 决定，goal 和 session 都只依赖 task_id。

可用于验证的已记录字段：

- 每步动作的 `action_valid`，可与 invalid 状态对照；
- 终局 status 与 8 项指标；
- 逐轮 `input_tokens_before_generation`：用 `src/rollout/prompt.py` 的 `build_initial_messages`/`append_turn` 和 Qwen3-8B tokenizer 重建对话，逐轮 token 数应逐一相等；
- episode 的 observation_header_tokens 与 full_trajectory_tokens。

逐轮 token 数与原始记录全部相等的轨迹，可标为“经验证可重建（replay-derived）”；不等的，标为“无法确认一致”。

**需要的环境组件**

| 组件 | 来源 | 状态 |
|---|---|---|
| TEST 服务 `scripts/remote_teacher_env_service.py --task-split test --eval-seed 1 --port 5200` | 仓库；用 `scripts/eval_env.py start/check/stop` 管理（Linux、pidfd） | 可得 |
| 打补丁的上游 ShopSimulator（`web_agent_site`、`shop_agent`，以及 `single_eval/configs/persona/qwen3_235b.yaml` system prompt） | `shopsimulator-replay-inputs/environment-data/ShopSimulator` | 交接包内可得 |
| `catalog-fine-runtime.json`（sha256 `449f600b…`）与 Catalog-Fine Lucene 索引（`indexes/*`，23,421 文档） | 只在 `external-files.sha256` 中列出哈希，**不在交接包内**；在 sulab 原目录中，或用 `scripts/build_catalog_fine_index.py` 重建（需按哈希核对） | 需取回或重建 |
| Java 运行时与 pyserini（Lucene），Flask，conda 环境（`SHOPRL_ENV_PYTHON`） | sulab 现有环境；`scripts/sulab/shoprl_env.sh` | 需环境 |
| TEST/TRAIN 任务清单 | 交接包 `task-manifests/`（TEST 清单 sha256 一致） | 可得 |
| Qwen3-8B tokenizer（rev b968826d，`tokenizer_config_sha256` 记于 run_manifest） | 公开模型 | 可得 |

**可行性判断**：

- **推断**：重放可行，且有较强的间接证据。第 3 节的确定性结果显示，同一 task、同一 seed 在独立进程和服务故障重启后会得到逐 token 相同的模型输出。这只有在环境返回的 Observation 也逐字相同时才可能成立。早期 `p6a-*-v2/audit_status.json` 也记载过两题“非模型重放通过 observation/state 一致性”。
- **待验证**：
  - 服务启动后首个 reset 走不同的 RNG 作用域（EV-16）；
  - Ascend 与 sulab 的环境是否同一，因为 sulab 日志中 `source_fingerprint` 为 `unknown`（EV-08）；
  - 本地重建的索引是否与原索引字节一致。
- **建议**：先抽 20–50 题（覆盖各 status 和服务首题），比对逐轮 token 数与终局指标，再决定是否批量重放。本审计未启动任何服务或模型。

## 6. 统一逐题长表 `episodes_long.csv.gz`

**主键**：`(run_id, manifest_index)`，已验证无重复。分析时一般只取 `canonical=True`，每个“实验×题集”只保留一份，不会重复计入 raw 与 merged。各组合的行数如下：

| 题集 | 实验 | 行数 |
|---|---|---:|
| full | E0、E1、E3 | 各 1343 |
| full | SFT-50 | 1164 |
| full | SFT-25 | 893 |
| full | E2 | 506 |
| fixed-128 | E0、E1、SFT-25、SFT-50、few-shot-2、E3@26、E2@14、27B-ref、27B-1024diag | 各 128 |

| 字段 | 说明 |
|---|---|
| run_id / experiment / identity / variant | 运行目录名；实验（E0/E1/E2/E3/SFT-25/SFT-50/few-shot-2/E3@ckpt26/E2@ckpt14/27B-ref/27B-1024diag/早期）；identity ∈ formal/partial/shard/duplicate/aux/diagnostic/invalidated；variant ∈ raw/shard/merged |
| task_set / canonical | full1343、fixed128、fixed128_single、diag6_single；canonical 表示是否为该实验在该题集上的分析用行 |
| manifest_index / full_test_index | 在本运行题集清单中的零基下标；该题在 1343 题 TEST 清单中的下标（fixed-128 行据此对齐 full-test，但两者的 seed 不同，见 EV-15） |
| task_id / episode_seed / domain / category | 题目 ID；逐题采样 seed，等于 1+manifest_index；领域与类目来自清单 |
| status | success / terminal_unsuccessful / invalid_action / malformed_action / max_steps / context_limit |
| r_loose … r_price, r_alpha | 8 项指标与 alpha 组合，定义见 `src/rewards/shopsim_reward.py` |
| steps … response_characters | 直接取自 episodes.jsonl，含义见 `src/training/rollout.py` 与 `eval.py` |
| last_action / actions_json | 最后一个动作；完整动作序列（JSON 数组） |
| resp_attempts / resp_turns_last_attempt / resp_generated_tokens_sum / resp_any_token_cap | 由 responses.jsonl 计算：尝试次数、最终尝试的轮数与 token 合计、是否有轮次触及 512 上限 |
| device / git_commit | 推断的设备；该行的代码 commit（merged 行按来源分片区间取） |
| source_file / source_line | recv 下的相对路径与行号（1 起），可回溯原始 JSON 行 |

## 7. 主要发现（详见 `findings.csv`）

**important**

| 编号 | 发现 |
|---|---|
| EV-01 | E2 的已有 506 题在 Ascend 910B4 上评测，剩余题在 sulab CUDA 上补跑。后端与题号区间完全混杂，跨后端一致性未测。 |
| EV-02 | fixed-128 的 E0、E1 在 AutoDL 评测，SFT-25/50 等在 sulab 评测。SFT 数据量消融在 fixed-128 上是跨设备比较。 |
| EV-03 | 题内采样方差大。同一模型同一题仅换 seed：E1 128 题中两次都成功 23 题，结果不一致 30 题；SFT-50（同设备同 commit）112 题中两次都成功 6 题，结果不一致 21 题。单样本评测的模型间小差异需谨慎解读。 |
| EV-05 | 历史学生评测均无 Observation 原文。可以重放，但未执行。 |
| EV-06 | 27B 的 vLLM 请求不传 seed，逐题结果不可复现；已观察到重跑输出不同。 |

**minor**

| 编号 | 发现 |
|---|---|
| EV-04 | 部分运行为前缀覆盖，需用同题子集比较。 |
| EV-07 | adapter 哈希未记录于 run_manifest，只能按路径推断。 |
| EV-08 | TEST 环境指纹在 sulab/AutoDL 运行中为 `unknown`，且该字段只是启动参数标签。 |
| EV-09 | responses 中保留了被丢弃的尝试和孤立逐轮输出。 |
| EV-10 | errors.jsonl 漏记部分中断。 |
| EV-11 | 正向结论：同一后端可逐 token 复现。 |
| EV-12 | 正向结论：指标全部可复现。 |
| EV-13 | 合并正确；E3 merged 是单一来源副本。 |
| EV-14 | GPU OOM 未计入 infrastructure_errors。 |
| EV-15 | fixed-128 与 full-test 的 seed 不同，同一题不可配对。 |
| EV-16 | 服务首题 RNG 路径不同（suspected）。 |
| EV-17 | 作废运行已全部标出。 |

**未发现 blocker**：没有发现任何影响已报告数字正确性的问题。

## 8. 局限

- 本审计不运行模型，也不启动环境。重放、跨后端一致性和多 seed 方差都只做了评估或间接证据分析。
- adapter 与评测之间的关联是按路径推断的。远端文件在评测后是否改动，无法从现有记录判断。
- 设备和精度由路径与代码默认值推断；sulab/AutoDL 的 GPU 型号来自 `experiments/archive/environment*.json`。
- 各 commit 之间评测路径的代码差异是人工检查 `git diff` 得出的，结论为非语义差异：路径默认值、few-shot profiling、`--start-index`、NPU 设备选择和 SIGINT 处理。脚本中没有自动化这项检查。
- 早期 single 场景的运行只做了完整性检查，没有做语义分析。
- E2 的跨后端一致性仍未测：两种后端没有重叠题，只能说明来源，不能分离后端影响（EV-01）。
