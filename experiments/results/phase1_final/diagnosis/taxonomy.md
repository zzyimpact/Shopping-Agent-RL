# WP04 能力维度与失败分类（taxonomy）

本文件定义 `behavior_diagnosis.py` 产出的全部规则标签、语义审查标签与判定依据。规则标签对每条 episode 全量计算；语义标签只覆盖抽样（见 README §3）。

## 0. 三层结构

| 层 | 回答的问题 | 来源 | 字段 |
|---|---|---|---|
| **终局表现**（manifestation） | episode 怎么结束、哪项 reward 分项没过 | 复用 `src/analysis/error_taxonomy.py::classify_episode`，与 t004/t014 错误分析同一口径 | `outcome_primary`、`mismatched_dimensions` |
| **可观察行为标签**（rule labels，多标签） | 轨迹里出现了哪些可程序化验证的行为 | 本脚本，只用动作序列、终局分项和模型输出文本 | `labels` |
| **规则主因 + 置信度**（attribution） | 按“越早越根本”的顺序挑一个主因，其余作次因 | 本脚本 `attribute()` | `primary_cause`、`secondary_causes`、`confidence` |

终局表现回答“输在哪个分项”，主因回答“更早在哪一步出了问题”。例如 `attribute_mismatch`（终局）可能对应 `RETR_OR_SELECT.TARGET_NEVER_CLICKED`（没点过目标商品），也可能对应 `GROUND.LEFT_TARGET`（点过目标又离开了）。

## 1. 环境与动作事实（标签所依赖的前提）

| 事实 | 依据 |
|---|---|
| `task_id` 即目标商品 ASIN | `scripts/remote_teacher_env_service.py` reset：`selected = [p for p in products if str(p.get("asin")) == task_id]` |
| 动作只有 `search[...]` 与 `click[...]`。服务端动作抽取取 `\nAction: ` 之后的文本，按正则 `(.+)\[(.+)\]` 解析 | `src/rollout/protocol.py`（镜像上游） |
| 格式不合法 → `malformed_action`。click 的值不在当前可点击列表 → `action_valid=False` → `invalid_action`。两者都**立即终止** episode | `src/training/rollout.py`（EA-08）。上游提示词写的是“操作不可执行时页面不会有任何变化” |
| 非空 `search[...]` 在任何页面都有效，都会重新检索（Lucene BM25，确定性，`shuffle_goals=False`），关键词先小写 | 上游 `SimServer.receive`、`get_top_n_product_from_keywords`；服务端 `action_valid` 对 search 恒为 True |
| 页面状态机：SEARCH →search→ RESULTS →商品ID→ ITEM →description/features/reviews→ SUB。`< prev` 的去向：SUB→ITEM，ITEM→RESULTS，RESULTS 第 n>1 页→上一页。`back to search` →SEARCH。规格只能在 ITEM 页点，`buy now` 也只能在 ITEM 页点 | 由 Teacher 原始 `policy_observations` 中“可点击的按钮”经验归纳（1500 条尝试）。用全部学生轨迹自检：历史有效动作与推演页面不一致的 episode 在 6,592 条 full-test episode 中仅 1 条 |
| 购买的商品 = `buy now` 时所在 ITEM 页的商品（推断） | 由状态机推演得出。判成功但推断商品≠目标的有 2/11/10 条（E0/E1/E3），与 TA-06“同标题不同 ASIN 判成功”一致 |

## 2. 能力维度与规则标签

“证据”一列：fact = 由记录直接计算；inference = 依赖上面的状态机或购买推断；weak = 依赖模型 Thought 自述。

### Tool use（格式 / 非法动作）

| 标签 | 定义 | 证据 | 可修复层 |
|---|---|---|---|
| `TOOL.MALFORMED` | status=malformed_action。子类见 `malformed_kind`：`fullwidth_or_missing_bracket`（多因规格文本以【】开头，模型漏写 ASCII 方括号）、`nested_bracket_option`（规格文本自带 `[]`，正则无法表达）、`token_cap_truncated`（512 token 截断，没有 Action）、`unbalanced_bracket` 等 | fact | agent / system / model |
| `TOOL.NESTED_BRACKET` | 规格文本本身含方括号，协议层无法正确点击 | fact | system |
| `TOOL.INVALID` | status=invalid_action。子类见 `invalid_kind`：`buy_now_on_subpage`、`option_click_on_sub/results`、`features/description_unavailable_on_sub`、`option_text_not_available`（在 ITEM 页，但规格文本与列表不符）、`option_text_quoted`（规格文本外加了引号）、`product_id_not_on_page`、`prev_on_first_results_page` | fact（子类为 inference） | agent / model |
| `TOOL.OPTION_QUOTED` | 规格点击文本外加了引号 | fact | agent |

### State / Context（状态跟踪、循环、上下文）

| 标签 | 定义 | 证据 | 可修复层 |
|---|---|---|---|
| `STATE.PAGE_CONFUSION` | 无效动作的类型与推演页面不符（如在 SUB 页点 buy now 或规格），说明模型不清楚自己在哪个页面 | inference(高) | agent / model |
| `STATE.LOOP` | 同一动作连续 ≥3 次，或 ABAB 往返 ≥4 次；或者 30 步/上下文耗尽且识别出循环机制。机制记在 `loop_type` | fact | agent / model |
| `loop_type` | `option_reclick`（规格连续 ≥5 次）、`search_back_no_click`（search→back 循环 ≥3 次且从未点商品）、`detail_page_oscillation`（详情子页往返 ≥3 次）、`search_back_cycle`、`identical_search_repeat`（同一查询连续 3 次）、`product_hopping`（点商品 ≥3 次） | fact（阈值为经验设定） | — |
| `STATE.OPTION_RECLICK` | 即 `loop_type=option_reclick`。选规格后页面没有可见变化（上游提示第 4 条），模型看不出已经选中 | fact(行为) / inference(机制) | agent / data |
| `STATE.LEFT_TARGET_AFTER_OPTION` | 在目标商品页选完规格后，下一步立即离开该商品，最终也没买目标 | fact(行为) / inference(机制) | agent / data |
| `STATE.CONTEXT_LIMIT` | 超出 32k 上下文 | fact | agent / system |
| `STATE.PAGE_MODEL_MISMATCH_IN_HISTORY` | 历史有效动作与推演页面不一致，用于状态机自检 | fact | — |

### Search / Planning

| 标签 | 定义 | 证据 | 可修复层 |
|---|---|---|---|
| `SEARCH.SINGLE_SHOT` | 买错了商品，且全程只搜索 1 次、只看了 1 个商品（不比较、不改写） | fact | data / model / agent |
| `SEARCH.NO_REWRITE_AFTER_FAIL` | 未购买或买错，且全程没有改写过查询 | fact | data / model |

### Retrieval 与 Grounding / Selection

| 标签 | 定义 | 证据 | 可修复层 |
|---|---|---|---|
| `RETR_OR_SELECT.TARGET_NEVER_CLICKED` | 全程没点过目标商品。没有 Observation 时，无法区分“检索不到”和“看到了没选”，**根因记为 unknown** | fact(结果) / unknown(根因) | 待定 |
| `SELECT.TARGET_EXPOSED_NOT_CLICKED` | 目标出现在模型访问过的结果页，但模型没点。证据有两种：① 本题的 Observation 原文（新 E2 数据）；② **跨运行证据**：同一（规范化查询, 页码）下，有其他运行点过目标商品。Lucene 检索是确定性的，结果页与任务无关 | fact / inference(跨运行) | model / data |
| `RETRIEVAL.TARGET_NOT_EXPOSED` | （仅限有 Observation 的运行）访问过的结果页里都没有目标商品 | fact | data / agent |
| `GROUND.LEFT_TARGET` | 点过目标商品，最后却买了别的或没买 | fact | model / data |
| `GROUND.OPTION_ON_TARGET` | 买的是目标商品（推断），但 r_option<1。`option_partial` 表示 0<r_option<1，即多个规格维度中只对了一部分 | inference(高) | data / agent / model |
| `GROUND.NO_OPTION_SELECTED` | 购买前没选任何规格，违反提示规则 1 | inference(高) | agent |
| `GROUND.ATTRIBUTE_NONTARGET` | 买了非目标商品，且属性分项不满 | fact | model / data |
| `GROUND.OVER_BUDGET` / `GROUND.WRONG_CATEGORY` | r_price=0 / r_category=0（硬约束违规） | fact | agent / model |

### Recovery / Termination

| 标签 | 定义 | 证据 | 可修复层 |
|---|---|---|---|
| `TERM.NO_PURCHASE` | 30 步内没购买，且没有识别出循环机制 | fact | agent / model |
| `TERM.BUY_DESPITE_SELF_REPORTED_MISMATCH` | 购买那一轮的 Thought 自述“没找到/不完全符合/最接近”，仍然购买 | **weak**（依赖模型自述） | agent |
| `RECOVERY.RECOVERED` | 成功，且途中返回过搜索或看过 ≥2 个商品（正向标签） | fact | — |

### Intent / Persona

TEST 的指令和 persona 文本没有随交接提供（TA-11），历史评测也没有 system prompt 原文，因此**不设规则标签**。只在语义审查中通过 Thought 标注 `SEM.QUANTITY_INTENT_ERROR`、`SEM.NUMERIC_CONSTRAINT_ERROR` 等。新 E2 数据的首轮 Observation 带有 `instruction_simple`，脚本会记录其长度（`instruction_chars`），后续可据此扩展规则。

### System / Evaluator

| 标签 | 定义 | 证据 | 可修复层 |
|---|---|---|---|
| `EVAL.SUCCESS_NONTARGET` | 判为成功，但推断购买的不是目标 ASIN（同 TA-06） | inference(高) | eval |
| `EVAL.INVALID_TERMINATES` | 每条 invalid_action 都带这个标签。评测把“页面不变”的无效动作当作终局失败，比上游提示更严（EA-08） | fact | eval / system |
| `SYSTEM.INFRA_RETRY` | 该题因基础设施中断重跑过（responses 中有多次尝试），不计为模型失败 | fact | system |

## 3. 规则主因（`attribute()`）

判定顺序：malformed → invalid → context_limit → max_steps（有循环机制则记 `STATE.LOOP`，否则记 `TERM.NO_PURCHASE`）→ 已购买但失败（依次为 `GROUND.OPTION_ON_TARGET` > `GROUND.LEFT_TARGET` > `RETRIEVAL.TARGET_NOT_EXPOSED` > `SELECT.TARGET_EXPOSED_NOT_CLICKED` > `RETR_OR_SELECT.TARGET_NEVER_CLICKED`）→ 成功（`EVAL.SUCCESS_NONTARGET` 或 `SUCCESS`）。

置信度：

- **high**：机制直接可见，例如格式错误、页面混淆型无效、买到目标但规格错、上下文耗尽。
- **medium**：行为可见、机制需要推断，例如循环、离开目标、跨运行曝光。
- **low**：根因不可区分，例如 `RETR_OR_SELECT.TARGET_NEVER_CLICKED`。

关键步 `key_step`：

| 主因 | 关键步 |
|---|---|
| 格式错误 / 无效动作 | 失败那一轮 |
| 上下文耗尽 | 溢出那一轮 |
| 循环 | 第一次出现重复动作的那一步 |
| 规格错误 | buy now 那一步 |
| 离开目标 | 第一次点击目标的那一步 |
| 未点目标 / 跨运行曝光 | 点击最终购买商品的那一步（承诺步） |

## 4. 主因 → 候选干预 / 验证方法

| 主因 | 候选干预 | 验证方法 |
|---|---|---|
| TOOL.MALFORMED | agent：动作语法校验后重采样，或容错解析规格中的【】；data：清洗 TA-09 噪声动作 | 对失败回合做约束解码，统计格式合规率；在 Dev 上做对照 |
| TOOL.INVALID | agent：按当前可点击列表校验并重采样；data：页面状态感知示范 | 同一 checkpoint 开/关校验各评一次 Dev，比较 invalid 率与 Rsucc |
| TOOL.NESTED_BRACKET | system：协议支持转义，或按序号点击规格 | 修协议后重放受影响的题 |
| STATE.LOOP / OPTION_RECLICK | agent：在 Observation 中显示已选规格；重复动作检测并提示；data：恢复示范 | Dev 上比较循环率、max_steps 率 |
| STATE.CONTEXT_LIMIT | agent：历史压缩，只保留最近 k 轮页面 | 在长轨迹子集上对照 |
| SEARCH.* / RETR_OR_SELECT.* | data：含比较、改写、恢复的示范（TA-08）；agent：至少比较 k 个候选 | 先用 Observation（新 E2 或重放）区分检索与选择，再在 Dev 上对照 |
| GROUND.OPTION_ON_TARGET | data：多规格组示范与 hard-case；agent：购买前检查各规格组是否都已选择 | 重放到目标页后只重采规格动作；Dev 对照 |
| GROUND.LEFT_TARGET | model / data：商品属性比对 | 语义审查 + 重放 |
| EVAL.SUCCESS_NONTARGET | eval：按 ASIN 或去重后的商品族判定 | 逐条复核同标题商品 |
| EVAL.INVALID_TERMINATES | eval：增报“容错口径”敏感性指标（无效动作不终止，上限 k 次） | 在 Dev 上双口径评测 |

## 5. 语义审查标签（`semantic_review.jsonl`，只覆盖抽样）

| 标签 | 含义（依据：动作序列 + Thought） |
|---|---|
| `SEM.OPTION_FEEDBACK_CONFUSION` | 选规格后不知道已选中：重复点同一规格，或立即离开商品页 |
| `SEM.THOUGHT_ACTION_MISMATCH` | Thought 说购买或改写，Action 却是规格点击或同一查询 |
| `SEM.INCOMPLETE_OPTION_GROUPS` | 多个规格组只选了一个（如鞋类只选颜色不选尺码） |
| `SEM.ARBITRARY_OPTION_GUESS` | 需求没有给出、也无从推断的规格被随意选择 |
| `SEM.NUMERIC_CONSTRAINT_ERROR` | 价格区间与预算的比较出错（如“81 元符合 50–60 元”） |
| `SEM.QUANTITY_INTENT_ERROR` | 数量理解错误（如要 5 盒却买 1 支） |
| `SEM.FIRST_PLAUSIBLE_COMMIT` | 第一个看似合理的候选直接买，不做比较 |
| `SEM.COMPROMISE_ACKNOWLEDGED` | Thought 承认不满足需求仍然购买 |
| `SEM.NO_VISIT_MEMORY` | 反复访问同一商品或同一查询，不记得已经看过 |
| `SEM.BACK_TO_SEARCH_MISCONCEPTION` | 以为要先 back to search 才能“精确筛选”，搜完立即返回 |
| `SEM.IDENTICAL_QUERY_DESPITE_REWRITE_INTENT` | 说要调整关键词，实际用的是同一查询 |
| `SEM.PAGE_CONFUSION` | 在详情子页以为自己在商品页 |
| `SEM.DETAIL_PAGE_INFO_SEEKING_LOOP` | 在 description/features/reviews 间反复寻找信息，一直不决策 |
| `SEM.FULLWIDTH_BRACKET_OPTION` | 规格以【】开头，模型漏写 ASCII 方括号 |
| `SEM.HALLUCINATED_ID` | 点击的 ID 或文本与 Thought 描述的商品对不上，且不在列表中 |
| `SEM.EVAL_NEAR_DUPLICATE` | 判成功的非目标商品，看起来是同款或近重复商品 |
| `SEM.PERSONA_KEYWORD_QUERY` | 直接用 persona 的“最近搜索关键词”作为查询（TA-12 shortcut 相关，本身不一定是错误） |

## 6. 已知局限

- 购买商品和页面类型都是推断。推断依赖状态机，状态机的自检不一致率约 0.02%（1/6,592）。
- 循环和单次搜索等阈值是经验设定，没有做敏感性分析。
- `RETR_OR_SELECT` 在无 Observation 的运行中占失败的最大份额（E1 455/979 条失败）。跨运行证据只能把其中一小部分（E1 39 条）改判为“看到了没选”。没有跨运行证据，不等于目标没有曝光。
- 语义标签由 LLM Agent 依据 Thought 文本给出。Thought 是模型自述，不等于模型的内部认知；标签未经人工复核。
