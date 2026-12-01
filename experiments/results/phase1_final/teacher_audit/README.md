# WP02 §2 Teacher 原始采集与冻结数据审计

审计对象：single_persona 正式采集 `formal-20260909T035508Z-17af7151` 与冻结数据集 `single_persona_budgeted_v1`（含 25%/50% 子集）。
数据来源：交接包 `phase1-final-audit-handoff-v1/x/`（teacher-raw-collection、teacher-frozen-and-selection、shopsimulator-replay-inputs），以及旧 Release `t005-t014-fixed128-v1`（子集清单与 SFT 训练运行 manifest；本次全部 16 个文件 `sha256sum -c` 通过）。
所有输入只读，没有修改原始数据，也没有启动训练、评测或 API 调用。

下文的“事实”都由脚本全量计算得出；“推断”和“待验证”会单独标明。

## 1. 方法

- 脚本：`scripts/phase1_final/teacher_audit.py`（标准库，复用仓库代码，可重跑，约 1.5 分钟）：

  ```bash
  python3 -I scripts/phase1_final/teacher_audit.py \
    --handoff-root /data/ubuntu/hongfei_1/phase1-closeout/recv/phase1-final-audit-handoff-v1/x \
    --subset-release /data/ubuntu/hongfei_1/phase1-closeout/recv/t005-t014-fixed128-v1 \
    --out experiments/results/phase1_final/teacher_audit
  ```
- SQLite 先复制到临时目录，再以 `mode=ro` 打开并执行 `PRAGMA integrity_check`。
- 口径与仓库代码一致：
  - genuine 与基础设施类的划分沿用 `src/rollout/formal_collector.py` 的 `INFRA_STATUSES`；
  - 冻结门直接调用 `scripts/freeze_sft_dataset.py::direct_target_search`，并按原脚本的顺序复跑；
  - SFT 投影调用 `training.sft_data.project_messages`；
  - 子集调用 `scripts/make_sft_subsets.py::build_subsets` 重建；
  - 训练内容哈希按 `scripts/train_sft.py` 的 `json_hash([(accepted_id, task_id, source_sha256)])` 复算；
  - 动作解析用 `rollout.diversity.normalize_action`。
- 先对 5997 条 attempt 全量做结构化统计，再按确定性规则抽样，人工阅读（第 7 节）。
- 输出只包含统计、ID 和不超过 80 字的证据片段，不复制轨迹全文。扫描了原始数据和输出中的密钥模式（`sk-…`、`Bearer …`、api_key 字段），**未发现**。

## 2. 口径与流转（funnel.csv）

| 阶段 | 数量 | 分母 | 说明 |
|---|---:|---:|---|
| Pass A coverage slot（= sft_task_manifest 3000 个 primary 任务） | 3000 | — | |
| ├ slot fulfilled（有 accepted） | 2673 | 3000 | |
| ├ slot exhausted（同层 reserve 用尽仍未成功） | 327 | 3000 | summary 的 `coverage_slots_completed=3000` 是两者之和 |
| └ 未决 | 0 | 3000 | |
| 涉及的唯一任务（primary 3000 + reserve 271） | 3271 | — | 全部在 TRAIN 清单（3323）内 |
| 全部 attempt 记录（DB 行数 = attempts/ 文件数） | 5997 | — | |
| ├ 基础设施类（不计 genuine） | 1946 | 5997 | infrastructure_interrupted 1381 / provider_config_error 344 / environment_fatal_error 221 |
| └ genuine attempts | **4051** | 5997 | 与 summary 一致；覆盖全部 3271 个任务 |
| accepted（每任务至多 1 条） | **2673** | 4051 | 2673 个唯一任务；genuine 接受率 66.0% |
| 冻结 train.jsonl | **2659** | 2673 | 剔除 14 条：target_id_exploitation 10、invalid_terminal 4 |

genuine 失败共 1378 条：terminal_unsuccessful 1261、invalid_action 43、malformed_action 43、max_steps 24、hygiene_reject 7（deterministic_no_progress_loop）。exact duplicate 与 acceptance integrity 拒绝都是 0。

**与历史线索逐条核对：**

| 历史线索 | 核对结果 |
|---|---|
| Pass A 3000 slot | 成立，但“完成”指 2673 个 fulfilled + 327 个 exhausted，不代表 3000 个成功 |
| ≈4051 trajectories | 4051 是 genuine attempts；落盘的 attempt 文件共 5997 个 |
| 2673 accepted | 成立 |
| 2659 frozen | 成立 |
| Pass B/C 因预算停止 | Pass B 实际已经启动：有 6 次 B 尝试（gpt-6-astra），全部基础设施中断，无有效结果；Pass C 为 0。状态为 `stopped`，`current_pass=B` |
| retries 1241 | 是 HTTP 层重试次数之和，不是任务重试。任务级第二次尝试是 780 次 |

### 冻结排除的 14 条（freeze_exclusions.csv）

**target_id_exploitation，10 条：**
- 9 条在 Thought 中明说“商品编号与用户ID一致/吻合”，例如 `accepted/214bafe2…`、`f51b420b…`、`d04cd680…`；
- 1 条（`accepted/886694d0…`，27 步）在第 24 步用目标 ID 回搜。该 ID 此前已在观测中出现多次，属于合理行为，是保守误剔（TA-07）。

**invalid_terminal，4 条：** 买到的是与目标**同标题**的另一个 ASIN（重复上架），但环境给出 r_succ=1（TA-06）。

这 14 条原文仍在 `accepted/` 中。按原脚本顺序复跑冻结门，结果与 manifest 的 `exclusion_counts` 完全一致，冻结集正好等于 accepted 减去这 14 条。

### 重试与 reserve 的价值（distributions.json → retry_value）

- 任务级首次 genuine 尝试接受率为 76.2%（2491/3271）。
- 第二次尝试接受率为 23.3%（182/780）。每任务最多 2 次 genuine Pass A 尝试。
- 冻结集中有 181 条来自第二次尝试（6.8%），205 条来自 reserve 任务（7.7%）。
- primary 任务接受 2466/3000（82.2%）；reserve 任务接受 207/271。121 个分层的 reserve 被用尽。
- 推断：重试和 reserve 合计贡献了约 14% 的冻结样本，但第二次尝试成功率明显更低，说明边际成本较高。

## 3. 冻结数据身份（identity.json、frozen_checks.json）

**哈希：**
- `train.jsonl` sha256 = `e61bb4515d07da9a1c589454b9bfeefd31c57ed306675ac809998c1040e6646c`，与历史值和 manifest.dataset_content_sha256 一致；
- 共 2659 行，accepted_id 与 task_id 均唯一；
- 其余冻结文件：manifest `919b42bf…`、selection_manifest `ef3d8afa…`、stats `956d64d7…`、token_length_stats `421f37e4…`。

**源文件全查：**
- manifest 列出的 2673 个源文件哈希全部与 `accepted/` 匹配：0 不匹配、0 缺失、0 多余；
- selection_manifest 中 2659 项哈希全部匹配；
- accepted 文件与对应 attempt 文件在 actions/messages/reward/terminal 上没有差异。

**SQLite（state.sqlite sha256 `975871d7…`）：**
- 副本 `integrity_check = ok`；
- attempts 表 5997 行、accepted 表 2673 行，与目录双向对齐，差集均为 0；
- `processed_attempt_ids` 与 DB 完全一致；
- `logs/` 目录为空。

**投影一致性：** 对冻结的每一行，`project_messages(accepted 记录)` 与 `train.jsonl` 中的 messages 逐行相同，差异为 0。

**TRAIN 清单：** `train_single_persona.json` 的 sha256 为 `0f876a79…`，与冻结 manifest 及 replay 输入中的版本一致。

## 4. 分布（distributions.json）

分母：冻结 2659 条；genuine 失败 1378 条。

| 指标 | 冻结（成功） | genuine 失败 |
|---|---|---|
| 步数 均值 / p50 / p90 / max | 4.73 / 4 / 6 / 30 | 6.28 / 4 / 11 / 30 |
| 恰好 4 步的占比 | 70.8%（1883） | — |
| 只搜索一次的占比 | 94.5% | 80.6% |
| 首个点击商品即目标的占比 | 97.5% | 41.8% |
| 首个结果页中目标排第 1 的占比 | 64.0% | 41.1% |
| 含无效动作的轨迹占比 | 0% | 3.1% |
| 翻页轨迹占比 | 2.3% | 7.6% |
| 平均返回搜索次数 | 0.09 | 0.35 |
| 消息字符数 p50 / p90 | 6037 / 8296 | 6620 / 13618 |
| 助手输出字符数 p50 / p90 | 482 / 684 | 532 / 1250 |

- **动作总量（冻结）：** search 2891、点击商品 2770、点击规格 3399、详情/特性/评论 208、back to search 237、next 183、prev 196、buy now 2659。另有 27 个带噪声的动作文本，见 TA-09 与 `frozen_noisy_action_text.csv`。
- **Qwen3 token（来自冻结 manifest，本机未复算）：** total 的 p50 / p90 / p99 / max 为 3790 / 5490 / 13453 / 29741；supervised 的 p50 为 312；超过 16384 的有 16 条。
- **领域：** 9 个领域、196 个类目。
  - 冻结样本数：美妆个护健康 418、生产材料农用品 394、家居家装 393、服饰鞋包饰品 383、休闲娱乐文教 324、家用电器数码 301、运动户外交通 177、食品饮品 166、母婴儿童 103。
  - 首次尝试接受率在 0.71（母婴儿童）到 0.81（运动户外交通）之间，领域间差异不大。
- **persona：**
  - 冻结集中性别约为女 1372 / 男 1280；会员以黄金会员为主（74%）；消费等级“中”占 79%。
  - 失败组的分布与之相近；失败组中有 117 条 persona 字段缺失，原因是中断前环境未返回目标。
- **终止类型：** genuine 终止全部为环境给出的明确终局。基础设施类中，global_stop 有 1173 条，是一次停机波及全部在途任务所致。
- **按 Teacher 配置的 genuine 接受率：**

  | 配置 | 接受率 |
  |---|---|
  | gpt-5.6-sol（responses） | 0.60 |
  | gpt-5.6-sol（chat） | 0.68 |
  | grok-4.6 | 0.82 |
  | gpt-6-astra（medium） | 0.56 |
  | gpt-6-sol | 0.22（n=9） |

  这些配置按时段先后使用，与任务构成、重试顺序混杂在一起，**不能**当作模型能力比较（TA-01）。

## 5. 风险检查（leakage_and_isolation.json）

**历史 ID 泄漏（事实）：**
- 采集代码起点为 131e10e，sanitizer 直到 `7bcf32a` 才引入。
- 5841 条含 persona 的 attempt 都带有 `用户ID`。其中 4670 条的值是 `U`+目标商品 ID，1171 条是占位符（U98765432 等，按任务固定）。
- accepted 中有 2128 条是在 ID 可见的条件下产生的。

**当前冻结数据（事实）：** 实际采用的 sanitizer 为 `persona-policy-sanitizer-v1`，manifest 与仓库代码版本一致。冻结的 2659 行中，以下计数**全部为 0**：
- system persona 含 `用户ID`；
- 任一消息含 `U`+目标 ID；
- 助手提到 用户ID；
- 目标 ID 在观测中出现之前就被提及；
- 搜索词含目标 ID；
- 去除 用户ID 后的 persona 仍含目标 ID；
- 含 `__reasoning__` 字段。

**隐性利用（推断，证据为观察性）：** 比较两组 genuine attempt：
- 接受率：用户ID=目标组 65.9%，占位符组 66.4%；
- 目标不在首位时，首个点击即目标的比例：63.9% vs 61.9%；
- 未见可见 ID 带来明显优势（TA-03）。

**终局完整性：** 3934 条带 reward 的记录中，r_succ=1 且买到目标 ASIN 的有 2669 条，r_succ=1 但不是目标 ASIN 的有 4 条（已剔除）。r_succ=0 的有 1261 条，其中 458 条买到了目标 ASIN、但规格或价格不符。

**潜在 shortcut：** persona 的“最近14天搜索关键词”常常复述目标标题（冻结集中 135 条是目标标题的子串），Teacher 首次搜索直接使用这些关键词的有 189 条。这是环境设计带来的线索，TEST 中同样存在，不属于评测字段泄漏（TA-12）。

**TRAIN/TEST 隔离（事实）：**
- TRAIN 3323、primary 3000、所有 attempt 任务、冻结任务与 TEST 1343 的 task_id 交集都是 0。
- 商品库是共享的：1975 条冻结轨迹的观测中出现过 TEST 目标商品 ID，6 条点击过 TEST 目标商品，没有一条买过。
- 冻结集内部：指令文本 2659 条全部不同；目标标题有 12 条重复。
- TRAIN↔TEST 的指令级近重复**无法检查**：交接中没有 TEST 指令文本（TA-11）。

## 6. 子集（subsets.json）

- **来源：** Release `t005-t014-fixed128-v1/t005-t014-inputs.tar.gz`（sha256 `9ddac36e…`，与 SHA256SUMS 一致）。
  - 包内 `full_selection_manifest.json` 与冻结的 selection_manifest 字节相同（`ef3d8afa…`）。
- **25% 子集：** 665 条，selection sha256 `5c615b8f…`。
- **50% 子集：** 1330 条，selection sha256 `7945202b…`。
- **构造规则：**
  - 策略为 `category-stratified-nested-sha256-v1`，seed=1；
  - 用 `make_sft_subsets.build_subsets` 重建，与发布版本逐项相同；
  - 嵌套关系 25% ⊂ 50% ⊂ 全量成立；
  - 各子集条目的源文件哈希都与全量清单一致。
- **类目分布：**
  - 类目占比相对全量的最大绝对偏差：25% 为 0.00075，50% 为 0.00038；
  - 覆盖类目数：全量 196、50% 195、25% 193。
- **构成：**
  - Teacher 混合比例接近全量。以 gpt-5.6-sol 为例：全量 65.4%、50% 66.4%、25% 66.6%。
  - 步数均值约 4.71–4.73，三者接近。
- **训练运行登记：** frac025、frac050、full 三个 SFT 运行 manifest 中记录的 selection_manifest_sha256 和 selected_content_sha256，都与本次复算一致。三者使用的 TRAIN 清单 sha 都是 `0f876a79…`。

## 7. 抽样语义审查（samples.csv）

**抽样规则：** 在每个类别内按 `sha256("wp02-teacher-audit-v1:" + attempt_id)` 排序，取前 k 条；全部被剔除的样本已经通过证据片段自动核对。共抽 26 条，人工阅读了其中 13 条：

- **冻结成功样本：**
  - `attempts/06fa60dc…`（gpt-5.6-sol）：4 步。按指令与价格搜索，首屏点进目标，选规格后购买；Thought 与页面信息一致。
  - `c000f82e…`（grok-4.6）：4 步。在多个候选中按“充电/古铜/价格”核对后选中目标。属于合理推理，不依赖 ID。
- **重试成功：** `3f23107c…`（第 2 次尝试，6 步）。逐一点选 3 个规格后购买，行为正常。
- **失败样本：**
  - `074e7287…`、`e4341723…`：Teacher 按 persona 的品牌偏好（隅田川、李宁）搜索并购买了偏好品牌，而目标商品是其他品牌。这类失败由 persona 偏好与目标冲突引起，属于任务本身的难度，不是 Teacher 格式问题。
- **hygiene_reject：** `cf3e9b62…`（gpt-6-astra）。在规格页反复点击同一规格，页面没有变化，被识别为无进展循环，剔除正确。
- **max_steps：** `df803e93…`。30 步内反复搜索“2025 新款 + 银灰色 + ≤200 元”，一直没有找到同时满足这些条件的商品。说明 Teacher 对硬约束过于严格，难以收敛。
- **被剔除样本：**
  - `886694d0…`：保守误剔，详见第 2 节；
  - `96e07f1a…`：买了同标题的重复商品，环境判为成功。
- **其他观察：**
  - 30 步的冻结样本 `a13d3e92…`（含 3 个带噪声动作）在 Action 后混入英文和德文草稿（如“vermutlich 150/20 = 8 pages”），属于 TA-09 所述的格式噪声。
  - 6 条 Pass B 尝试都是 0–1 步的基础设施中断。

**结论：** 抽样未发现新的泄漏类型。成功示范的推理基本以可见页面为依据。失败主要来自 persona 偏好与目标冲突，以及对硬约束的过度坚持。

## 8. 成本（cost.json）

- **已记录的调用量：** 26905 次 API 调用；输入 227,223,861 tokens，输出 12,277,889 tokens；HTTP 429 共 332 次，5xx 共 256 次；墙钟时间 1,645,361 s，约 19 天。脚本复算结果与 summary.json 完全一致。
- **折算到每条冻结样本：** 约 85.5k 输入 tokens、4.6k 输出 tokens、10.1 次调用。
- **基础设施类 attempt 的消耗：** 输入 59.1M tokens，占 26%。
- **genuine 失败的消耗：** 输入 73.5M tokens，占 32%。
- **按模型的明细：** 见 `cost.json → by_teacher`。
- **货币账单：** 交接中没有供应商的货币账单，金额无法核算。

## 9. Teacher 指标能支持 / 不能支持的结论

**能支持：**
- 冻结数据的来源、规模和身份可以完全追溯：哈希、投影、冻结门和子集都能复现；
- 冻结数据在 policy 可见层面不含 用户ID，也不含显式的目标 ID 利用；
- TRAIN/TEST 按任务隔离；
- 可以描述冻结示范的行为特征：短路径、少恢复动作、多模型混合；
- 25%/50% 子集与全量同分布且严格嵌套，数据量消融的结论只受数据量这一个变量影响（在示范质量分布相同的前提下）。

**不能支持：**
- 把 Teacher 的 TRAIN 采集成功率（首次 76.2%、genuine 66.0%、primary slot 82.2%）当作 Teacher 能力上限，或与学生模型的 TEST 分数同口径比较。原因：
  - 任务集不同（TRAIN vs TEST）；
  - Teacher 是多模型混合；
  - 采集期存在 ID 泄漏；
  - 有重试和 reserve 机制；
  - 推理、上下文与生成约束都与学生评测不同。
- 按 Teacher 模型比较能力，因为各模型的使用时段与任务构成混杂。
- 断言“冻结数据完全没有隐性利用”。现有证据只是观察性对照，结论是“未见明显优势”。

## 10. 局限与未验证项

- `rendered_message_sha256` 和 Qwen3 token 长度需要 Qwen3 tokenizer 及 chat template，本机没有，因此直接引用冻结 manifest 中的数值。
- TRAIN↔TEST 指令级近重复没有检查，因为缺少 TEST 原始任务文本（TA-11）。
- 隐性 ID 利用只有观察性对照，两组样本不是随机分配的。
- 模型切换的原因，以及 131 次 resume 之间的代码差异，都没有逐项审查。
- `teacher-diagnostics/`（P3a profile、debug、并发探测、formal smoke，共 375 个文件）不属于正式数据血统，本次只登记，没有深入审计。
- 货币成本无法核算。

## 11. 文件与字段说明

除注明外，所有文件都由脚本生成。

**identity.json**：输入文件的哈希；SQLite 完整性检查结果；DB 与目录的对齐情况；冻结 manifest 中源文件哈希的全查结果；summary.json 原文。

**funnel.csv**：流转表。字段为 `stage, count, denominator, note`；denominator 为空表示没有上一级分母。

**attempt_status_breakdown.csv**：`db_status × pass × attempt_ordinal × source` 的计数，并用 `genuine` 列标出是否计入 genuine。

**attempts_index.csv**：每条 attempt 一行，共 5997 行，分母是全部 attempt。主要字段：
- 身份与状态：
  - `attempt_id`、`accepted_id`（只有 accepted 才有）、`task_id`（= 目标商品 ID）；
  - `db_status` 取 SQLite 中的状态，`file_status` 取文件中的状态；
  - `pass`、`attempt_ordinal`、`source`（primary/reserve）。
- Teacher 配置：`teacher_model`、`reasoning_effort`、`api_style`。
- 行为：
  - `steps`：动作数；
  - `n_search`、`n_product_clicks`、`n_distinct_products`、`n_option_clicks`、`n_back_to_search`、`n_next_page`、`n_detail_views`、`n_buy`；
  - `n_unparsed`：normalize_action 无法解析的动作文本数；
  - `invalid_steps`：环境判定 action_valid=false 的步数。
- 消耗：`api_calls`、`http_429`、`http_5xx`（取自记录级 retry_events）、`infra_retries`、`input_tokens`、`output_tokens`（Teacher API 计数）。
- 长度：`ctx_chars` 为全部消息的字符数，`out_chars` 为助手回复的字符数。
- 终局：`r_succ`、`r_strict`、`purchase_is_goal`。
- 线索与泄漏信号：
  - `first_product_click_is_goal`；
  - `target_rank_first_page`：首个搜索结果页中目标的名次，0 表示不在首页，空表示没有搜索；
  - `pre_observation_goal_mention`：助手在观测出现目标 ID 之前就提及了它；
  - `search_contains_goal_asin`、`assistant_mentions_userid`；
  - `sys_has_userid`、`userid_equals_goal`、`userid_placeholder`；
  - `first_query_uses_persona_kw`、`persona_kw_in_goal_name`。
- persona 字段：`gender`、`age_band`、`member_level`、`spend_level`、`promo_sensitive`。
- 其他：`in_frozen`；`path` 是相对于运行目录的证据路径。

**task_outcomes.csv**：每个任务一行，共 3271 行。字段：来源、slot、领域与类目、记录数、基础设施类记录数、第 1 和第 2 次 genuine 尝试的结局、Pass B 记录数、是否 accepted、是否冻结。

**freeze_exclusions.csv**：被冻结门剔除的 14 条，附剔除原因和证据片段。

**frozen_checks.json**：冻结数据检查——投影一致性、sanitizer 检查、冻结门复跑结果。

**frozen_noisy_action_text.csv**：冻结集中动作文本带噪声的 14 条。

**frozen_residual_exploitation_flags.csv**：冻结集中带残余显式利用信号的样本。当前为空表，只有表头，表示数量为 0。

**distributions.json**：各类分布，以及成功与失败的对照、重试价值、Teacher 时间线、领域难度和可见回复格式统计。

**leakage_and_isolation.json**：历史 ID 泄漏、显式利用信号、自然对照、终局完整性、TRAIN/TEST 隔离、冻结集内部重复。

**subsets.json**：子集哈希、嵌套关系、复现结果、类目偏差、构成，以及训练运行登记的哈希核对。

**cost.json**：token 与调用数统计，按状态和模型分组，并给出与 summary 的核对结果。

**samples.csv**：抽样规则名、ID、路径和前 12 个动作的预览（每个动作截断到 40 字）。

**findings.csv**（人工编写）：发现列表。severity 取值 blocker/important/minor，status 取值 confirmed/suspected/cannot_verify。
