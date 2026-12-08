# Shopping-Agent-RL Phase II Stage 1A — Harness V2 正式工程实现与 CPU 回归验证总报告

> **工作包**：WP4（Harness V2 正式工程实现）& WP5（CPU 机制验证、4,029 题历史资产回归、Evaluation V2 完善）
> **工作区 / 分支 / Base Commit**：`/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase2-stage1a-harness` · `phase2/stage1a-harness-v2` · base `fbbdfba`（`phase2/stage0a-pilot-and-eval-foundation`）
> **合规声明**：全程纯 CPU 实现与验证——**零 GPU/NPU/Apple GPU 使用、零远程计算服务器、零付费 API、零真实模型推理或训练、零修改 Phase I 冻结合同、零修改并行工作线 WP1–3 数据与治理产物**。

---

## 一、 Harness V2 相对于 V1 到底改变了什么（一句话总览）

Phase I 的 **Harness V1（`NoOpV1Harness` + `protocol_version="v1"`）** 是完全透传的冻结基线：服务端使用贪婪正则 `(.+)\[(.+)\]`，客户端对模型输出不做任何形式规范化，页面文本观测不展示已选规格状态，多规格点击后显示价会被单个规格价覆盖而不提醒原区间价，任何单次格式错误或无效动作（例如在 `features`/`description` 子页误点 `buy now`）都会立刻终止整局判 0 分，同时对已选规格的无进展连点不做任何保护。

**Harness V2（`ShopHarnessV2` + `protocol_version="v2"`）** 在**完全保留 V1 协议与冻结合同**的前提下，以独立模块化包 `src/harness/` 实现五个可配置模块（M1–M5），在不读取任何隐藏真值（`target_asin`、`goal_options`、`goal_attributes`、`price_upper`、`product_prices`）的前提下，改变了四个层面的系统行为：

| 维度 | Harness V1（冻结原协议） | Harness V2（Stage 1A 正式实现） |
|---|---|---|
| **合法动作解析与形式容错 (M1)** | 服务端与客户端均受贪婪正则 `(.+)\[(.+)\]` 限制，商品规格含 ASCII `[...]` 直接 422 报错；全角 `click【...】`、外层引号、末尾空格、尾随说明均直接判死 | 双端共享外层边界解析 `^(search\|click)\[(.*)\]$`（V2 服务端通过上下文作用域无侵入切换，不改上游源码）；仅在当前可见 `clickables` 中**精确或唯一匹配**时修复引号/空白/全角括号/尾随噪声；存在任何多候选或多动作歧义时坚决拒绝猜测 |
| **会话状态与页面理解 (M2)** | 无状态追踪；文本模式点击规格后无任何选中回显 | 纯观测状态机 `SessionStateTracker`，100% 同步上游 `web_agent_text_env.py`（进 `search`/`results` 或换商品清空；`item ↔ item_sub` 往返保留；仅在 `action_valid=True` 时更新；解析降级或跨组重名时保守关闭回显） |
| **商品状态与价格信息组织 (M3)** | 详情页仅显示单次被覆盖的 `价格: X`，不展示已选/未选规格组 | 在详情页底部紧凑插入 `[商品状态]`（已选规格 + 页面未选规格组 + 单值有效项透明标注，不代点、不等同于必选组）；仅当商品首次进页为区间价且选规格后变为单价时，插入 `[价格参考]` 回显此前已见的初始区间价并客观解释 UI 显示机制 |
| **无进展循环保护与软恢复 (M4) + 下单软提醒 (M5)** | 单次无效/格式错即 `break` 得 0 分；连点同一已选规格直至 30 步耗尽 | 无效/格式错动作返回可信当前状态与合法按钮列表供模型修正；拦截 100% 无观测变化的冗余连点并**放行合法同组改选**；双预算熔断（总生成轮数上限 30、连续阻塞拦截上限 3、单局阻塞拦截上限 6）；可选 M5 下单前非强制单次提醒（临近轮数上限自动跳过，二次点击无条件放行） |
| **双轨日志与协议隔离** | 单轨记录动作，缺干预区分与 V2 终止态 | `eval_identity.json` / `episodes.jsonl` / `turns.jsonl` 完整分栏记录原始观测、发送观测、原始动作、干预类型与原因、实际执行动作、`turn` vs `env_step` 双预算及状态快照 |

---

## 二、 代码架构与模块清单

为确保未来 **Eval、Teacher V2、GRPO 与离线轨迹重投影** 共享同一套核心业务语义（而不把逻辑写死在 `AgentRollout` 内），Harness V2 独立封装在 `src/harness/`：

| 文件 | 职责 |
|---|---|
| `src/harness/config.py` | 不可变 `HarnessV2Config`、SHA-256 配置指纹、命名预设（`v2_minimal_guard` / `v2_default` / `v2_with_buy_remind`） |
| `src/harness/normalizer.py` | **M1**：客户端/服务端共享 `parse_action_v2`、保守型动作规范化 `normalize_action`、多动作与空白碰撞歧义拒绝 |
| `src/harness/state_tracker.py` | **M2**：纯观测解析器 `parse_item_page` 与 `SessionStateTracker`（100% 同步上游状态机及字典插入顺序） |
| `src/harness/state_echo.py` | **M3**：纯函数 `format_state_echo` / `inject_state_echo`（紧凑状态回显 + 价格安全区间锚定，可供离线 SFT 重投影直接复用） |
| `src/harness/guards.py` | **M4 & M5**：双预算控制器 `BudgetState`、软恢复反馈生成器、冗余连点/震荡/重复搜索保护、M5 非强制单次下单提醒与临近步数保护 |
| `src/harness/shop_harness.py` | `ShopHarnessV2`：实现既有 `HarnessHook` 协议，附加服务端 `action_valid=False` 兜底软恢复 `on_env_invalid_step` |
| `src/harness/__init__.py` | `build_harness` / `make_harness_factory` 统一入口（含 `v1` 映射到 `NoOpV1Harness`） |
| `src/training/rollout.py` | 接入 `turn_index`/`max_turns` 传递、双预算字段（`local_intervention_count`、`normalized_action_count`、`env_step`、`sent_to_env`）及 V2 兜底软恢复；V1 路径零改动 |
| `src/training/eval.py` & `scripts/eval_policy.py` | 落盘 `harness_config` 至 `eval_identity.json`；新增 `--harness`、`--harness-config`、`--allow-dev-manifest`（禁止与 `--formal-evaluation`/`--fixed-128` 混用；不传时 config 键与 Phase I 逐字节一致） |
| `scripts/remote_teacher_env_service.py` & `src/env/teacher_env_client.py` | 新增 `--protocol-version {v1,v2}`（默认 `v1` 冻结不变；`v2` 使用 `_action_parser_scope` 安全切换双端解析器且默认单线程防 Pyserini JNI 泄漏）、PB-03 `--train-seed` 与 `--custom-manifest`（拒绝混入冻结 TEST） |
| `src/analysis/eval_v2_report.py` & `src/analysis/error_taxonomy.py` | 修复全部 5 项分析口径问题并增加 V2 双预算/干预审计 |

---

## 三、 M1–M5 最终业务语义、关键机制发现与默认配置论证

### 3.1 M1 — Conservative Action Normalization

- **双端一致外层边界解析**：`parse_action_v2` 采用 `^(search|click)\[(.*)\]$`（`re.DOTALL | re.IGNORECASE`），限定动作名为 `search`/`click` 并锚定最外层 `[...]`，彻底解决合法规格内嵌 ASCII 方括号（如 `click[卷翘cp[睫毛打底膏+持久卷翘睫毛夹]]`、`click[[vin]二阶魔方-高清光面版]`）被旧贪婪正则截断的问题。
- **服务端无侵入兼容**：在 `scripts/remote_teacher_env_service.py` 中，仅当 `--protocol-version v2` 时通过 `_action_parser_scope("v2")` 在 `/step` 执行 `env.step(action)` 期间临时替换 `engine.parse_action` 与 `web_agent_text_env.parse_action`，退出 `with` 块立即还原，**不修改上游只读 ShopSimulator 源码，不改变 V1 默认行为**。
- **五类无歧义规范化规则（均要求目标在当前可见 `clickables` 中精确或唯一命中）**：
  1. `normalized_v2_bracket_parse`：合法内嵌 `[...]`（需 V2 服务端解析器）；
  2. `normalized_quotes_ws`：剥离外层成对引号（`""`/`''`/`“”`/`‘’`/`` `` ``）与首尾空白；
  3. `normalized_whitespace_unique`：折叠空白及 `\xa0`/`\u3000` 后在 `clickables` 中**存在唯一匹配**（兼容 `engine.py:300` 先 `.strip()` 后 `.replace('/', ' | ')` 造成的末尾空格缺陷）；若匹配数 `> 1`，拒绝为 `ambiguous_whitespace_refused`；
  4. `normalized_fullwidth_bracket`：修复 `click【...】...` 漏写外层 `[]`、全角 `click【buy now】` 或混用闭合括号 `click[...】`（若带 `【】` 与去 `【】` 两者同时存在于 `clickables`，拒绝为 `ambiguous_fullwidth_bracket_refused`）；
  5. `normalized_trailing_text`：裁切闭合 `]` 后的尾随说明（如 `click[buy now]（确认购买）`），但前提是尾随文本中不含第二条 `click[`/`search[` 指令。
- **严格拒绝猜测**：多动作输出（`click[a] click[b]` 或两行动作）、空参数、超长 Thought 截断、无括号裸文本（如 `Action: back to search`）、`has_search_bar=False` 时的 `search[...]` 均不猜测，交由 M4 软恢复让模型自行重写。
- **协议修复亮点**：在真实 CPU 端到端测试中发现，上游 `shop_agent._extract_action_from_response` 严格按 `"\nAction: "`（带前导换行符）切分，因此 M1 规范化后送往 `/step` 的负载使用 `f"\nAction: {executed}"`，保证了客户端规范化与服务端提取 100% 一致。

### 3.2 M2 — Observation & Session State Tracking

- **严格同步上游状态机**：逐行核对并验证 `web_agent_text_env.py:443, 502-526, 650-699`：
  - `search` / `results` 页面（含新搜索、`back to search`、从商品页点 `< prev`）：清空 `current_item_asin`、`initial_price_range`、`selected_by_group` 与计数；
  - `item ↔ item_sub`（`description`/`features`/`reviews`/`attributes`）：完整保留已选规格、初始区间价与 `buy_warned` 状态；
  - 状态更新仅由实际执行的 `action_valid=True` 触发，被拦截、被拒绝或失败的动作绝不污染状态；
  - 降级保护：当页面结构解析失败、存在未归组可点击项或跨组同名选项时，标记 `tracking_degraded=True`，保守关闭 M3 状态回显与 M5 下单提醒，绝不向模型回显错误信息。

### 3.3 M3 — Price-Safe State Echo

- **格式设计**（仅在 `item` 页且 `not tracking_degraded` 时插入在 `搜索功能是否可用:` 之前）：
  ```text
  [商品状态] 已选规格: {"颜色分类": "灰色外套"} | 页面未选规格组: ["尺码"]
  [价格参考] 当前显示单项标价: 1086.0（进页时商品区间价: 200.0 to 1086.0；页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）
  ```
- **关键合规边界**：
  - 单值有效组（剔除含 `"勿拍"`/`"测试"` 后仅剩 1 项）仅透明标注为 `净含量(仅1个有效项: '8g')`，**绝不静默代选**；
  - 始终使用“页面未选规格组”措辞，绝不将其等同于 evaluator 隐藏必选组；
  - `[价格参考]` 仅在商品首屏为区间价且选规格后变为单价时出现，回显的区间价 100% 来自模型进页第一眼已看到的公开观测，**绝不读取隐藏结算价/隐藏预算，绝不暗示区间下限低即可放心购买**；
  - 长度实测（全量 21,612 轮历史详情页）：平均 **87.2–108.0 字符**，P95 **163–170 字符**，最大 **215 字符**，上下文成本极低。

### 3.4 M4 — Loop Guard & Soft Invalid-Action Recovery（含“重复点击是否刷新价格”的实证回答）

**对负责人核心边界问题的源码与全量实证核查结论**：
> 负责人此前提出需验证：*先选灰色(452) → 再选尺码 S(1086) → 再次点击灰色，是否会刷新页面显示价？*

我们通过**上游源码核查 + 真实 CPU `WebAgentTextEnv` 实测（`697892569507`）+ 4,029 题历史重放全量统计**得到了 100% 一致的确定性结论：
1. **源码机理**（`web_agent_text_env.py:510, 524`）：服务端执行 `session["options"][clickable_key] = clickable_name`，随后取 `list(session["options"].values())[-1]` 作为页面显示价格的来源。在 Python 3.7+ 中，对字典已存在的键重新赋值**不会改变键的插入顺序**！因此：
   - 选灰色 → `{"颜色分类": "灰色外套"}`（显示 452）；
   - 选尺码 S → `{"颜色分类": "灰色外套", "尺码": "s"}`（最后插入键是 `"尺码"`，显示 1086）；
   - **再次点击灰色** → 字典仍为 `{"颜色分类": "灰色外套", "尺码": "s"}`，最后插入键仍是 `"尺码"`，**显示价仍为 1086，页面文本逐字节完全不变**！
2. **真实 CPU 实测**（`tests/harness/test_real_cpu_shopsim_e2e.py`）：在真实商品 `697892569507` 上实测 `click[灰色外套]` → `click[s]` → `click[灰色外套]`，第 3 步返回的 `policy_observation` 与第 2 步**完全相等**（价格仍为 `1086`）。
3. **4,029 题全量历史重放实证**：全部 **8,173 次** `selected_by_group[grp] == opt` 的重复点击（其中包含 **122 次**跨组后再回点前一组同一规格值），观测/价格发生变化的次数为 **`0 / 8,173`（0.000%）**！
4. **对比合法同组改选**：历史重放中共有 **1,228 次**同组切向不同规格值（E0 70 题 5 题成功、E1 67 题 6 题成功、E3 66 题 9 题成功）。M4 **完全放行正常同组改选**，仅当单页同一规格组内反复切换次数达到 `oscillation_limit=4`（历史数据中达到 $\ge 4$ 次震荡的 48 题成功率均为 **0/48 = 0.0%**！）才触发保护；同时保留可配置开关 `redundant_reclick_mode ∈ {"block_all_redundant", "block_consecutive_only"}`（默认 `"block_all_redundant"`）。

**双预算与熔断参数论证**：
- **总生成预算 `max_total_turns = 30`**：每次模型生成（无论送交环境还是被 Harness 本地拦截）严格消耗 1 轮总预算，杜绝免费无限重试；同时分开记录 `generation_count`（模型生成轮数）与 `steps`（实际环境执行步数），始终满足 `steps <= generation_count <= max_total_turns`。
- **连续阻塞拦截上限 `max_consecutive_interventions = 3`**、**单局阻塞拦截上限 `max_total_interventions = 6`**：
  - 每次本地拦截（无效动作软恢复、冗余连点、高频震荡、连续重复相同搜索）均消耗连续与单局阻塞预算；一旦模型输出合法动作并成功推进环境（`action_valid=True`），连续计数器归零；
  - 合法的 M1 无歧义规范化因为已送交环境推进状态，**不消耗阻塞熔断预算**；
  - 超出上限后立即熔断终止为明确状态 `invalid_action_exhausted` 或 `loop_aborted`，防止失败轨迹空耗满 30 步推理成本；
  - 每次局部反馈都附带当前真实 `搜索功能是否可用` 与 `可点击的按钮`（以及启用 M3 时的当前 `[商品状态]`），确保模型始终看到可信的当前页面状态。

### 3.5 M5 — Soft Buy Reminder 与 V2 默认配置论证

- **语义**：`buy_guard_mode="soft_remind_once"` 时，在 `item` 页首次点击 `click[buy now]` 且 `not tracking_degraded` 且存在页面未选规格组时，本地提醒一次并列出未选组（含单值有效组透明标注），明确说明“页面规格组不保证全部为必选；若确认直接下单，请再次执行 `click[buy now]`”；**同一商品再次点击 `click[buy now]` 时无论是否补选均无条件放行**；切换商品或返回列表时重置标记。
- **临近轮数上限保护**：要求提醒后剩余轮数 `max_turns - turn_index >= min_remaining_turns_for_buy_remind`（默认 `2`），否则跳过提醒直接放行购买，防止临近步数上限时提醒反而阻断有效下单。
- **推荐默认配置与候选配置**：
  1. **`v2_default`（推荐默认）**：**M1 + M2 + M3（含价格安全锚定）+ M4**，**M5 默认关闭（`buy_guard_mode="off"`）**。
     - *理由*：M1/M2/M4 为确定性正确性与鲁棒性修复；M3 已在商品详情页持续暴露未选规格组与单值项提示；而 M5 会在未选齐时拦截一次下单、额外消耗 1 轮生成，且在零样本 E1 模型上是否会因补选触发次生犹豫（如合法等效商品含非必选规格组）必须通过 WP6 真实模型评测验证，因此暂不默认开启。
  2. **`v2_minimal_guard`（零分布偏移对照组）**：仅 M1 + M2 + M4（关闭 M3 与 M5），完全不改变正常轮输入文本分布，供 WP6 分离“纯规范化+软恢复护栏收益”与“M3 文本注入的 OOD 影响”。
  3. **`v2_with_buy_remind`（完整五模块候选）**：`v2_default` + M5 (`soft_remind_once`)，供 WP6 与 `v2_default` 同题对照验证 M5 的真实收益与副作用。

---

## 四、 WP5 验证结果（四层证据严格隔离）

### 4.1 V1 兼容性与机制单元测试（Layer 1）

- **官方校验门禁 `tools/handoff.py --verify --base fbbdfba`**：
  - `测试：通过 377，失败 14（基线同样失败 14，为本机缺远程依赖/数据），跳过 11；相对 fbbdfba 回归 0`
  - `冻结合同：未改动 | 实验记录：只追加，通过 | 数据/权重产物：未混入 | 密钥：未发现 | 新增宽泛 except 0 处 | 验证：通过`
- **专项 CPU 测试套件**（`tests/harness/` + `tests/env/test_protocol_v2_service.py` + `tests/analysis/test_eval_v2_report.py` + `tests/rollout/` + `tests/training/test_{rollout,eval}.py` + `tests/rewards/` + `tests/tools/`）：**199 passed, 0 failed, 4 skipped (9.26s)**，含 3 个真实 CPU `WebAgentTextEnv` + Lucene 端到端集成测试。

### 4.2 历史 4,029 题资产离线审计（Layer 2 — 仅静态/逐轮观测核查，不编造反事实成功率）

产物：`experiments/phase2/harness_v2_validation/historical_4029_offline_audit.json`

| 审计维度 | E0 (1,343 题) | E1 (1,343 题) | E3 (1,343 题) | 合计 (4,029 题) | 结论 |
|---|---:|---:|---:|---:|---|
| **M2 详情页解析成功** | 8,153 / 8,153 (100%) | 6,689 / 6,689 (100%) | 6,770 / 6,770 (100%) | **21,612 / 21,612 (100.0%)** | 0 失败、0 降级 |
| **M2 终局已选规格 vs 服务端 `Purchased options` 逐题精确一致** | 541 / 541 (100%) | 1,040 / 1,040 (100%) | 1,029 / 1,029 (100%) | **2,610 / 2,610 (100.0%)** | 100% 与真实服务端状态机零漂移 |
| **M1 历史 `malformed_action` 无歧义修复** | 14 / 22 | 15 / 16 (93.8%) | 20 / 23 (87.0%) | **49 / 61 (80.3%)** | 剩余 12 条为截断/裸导航文本，严格零猜测 |
| **M1 历史 `invalid_action` 无歧义修复** | 46 / 395 | 15 / 63 | 7 / 63 | **68 / 521** | 主要为引号/空白/末尾空格；0 歧义误猜 |
| **M1+M4 子页误点 `click[buy now]`（可软恢复触点）** | 184 | 8 | 14 | **206** | 子页触发明确 `< prev` 软恢复提示 |
| **M3 状态回显字符均值 / P95 / 最大** | 87.2 / 163 / 206 | 108.0 / 170 / 192 | 107.9 / 167 / 215 | — | 安全违规 0 次，价格锚定覆盖 2,391 局 |
| **M4 冗余连点导致观测/价格变化** | 0 / 1,961 | 0 / 3,029 | 0 / 3,183 | **0 / 8,173 (0.0%)** | 含 122 次跨组回点（0/122 变化） |
| **M4 合法同组改选（0 误拦）** | 376 次 (70 题, 5 胜) | 488 次 (67 题, 6 胜) | 364 次 (66 题, 9 胜) | **1,228 次 (203 题, 20 胜)** | 历史震荡 $\ge 4$ 次的 48 题成功率 0/48 |
| **M5 历史 `buy now` 未选齐触点（仅观测统计）** | 215 / 541 (214 题 `r_option<1`) | 213 / 1,040 (212 题 `r_option<1`) | 223 / 1,029 (221 题 `r_option<1`) | **651 触点（647 题 `r_option<1`）** | 含 249 题仅余单值有效组；真实模型效果待 WP6 验证 |

### 4.3 真实 CPU ShopSimulator + Lucene 确定性案例对照（Layer 3）

详细逐轮实景对照见 [`experiments/phase2/harness_v2_validation/REAL_CPU_CASE_SHOWCASE.md`](../../experiments/phase2/harness_v2_validation/REAL_CPU_CASE_SHOWCASE.md)（结构化原文在 `real_cpu_v1_vs_v2_cases.json`）：
- **Case 01 (`931194526893`)**：内嵌 ASCII 方括号 `click[卷翘cp[睫毛打底膏+持久卷翘睫毛夹]]` + 单值组 `净含量(仅1个有效项: '8g')` → V1 `malformed_action` (`r_succ=0`)，V2 `success` (`r_succ=1.0`, `normalized_v2_bracket_parse=1`)。
- **Case 02 (`853213556344`)**：全角方括号漏外层 `[]` `click【需漂发】北极星绿（底色够9度黄选这个）` → V1 `malformed_action` (`r_succ=0`)，V2 `success` (`r_succ=1.0`, `normalized_fullwidth_bracket=1`)。
- **Case 03 (`697892569507`, Case C03)**：同值连点拦截 → 同组合法改选放行 → 子页误点 `buy now` 软恢复 → `< prev` 保留状态 → M5 首点 `buy now` 提醒未选 `尺码` → 补选 `s` 跳价 1086 时 M3 回显原始区间价 `200.0 to 1086.0` → 下单成功 `r_succ=1.0`（`generation_count=12`, `steps=9`, `local_intervention_count=3`）。
- **Case 04 (`697892569507`)**：连续 4 次无效点击 → 前 3 次软恢复，第 4 次按 `max_consecutive_interventions=3` 熔断终止为 `invalid_action_exhausted`，验证预算护栏有效。

---

## 五、 Evaluation V2 日志与分析口径完善

针对此前审阅发现的 5 项分析口径问题，已在 `src/analysis/eval_v2_report.py` 与 `src/analysis/error_taxonomy.py` 中逐一修复并验证：

1. **多规格组完整度 `0/0` 问题**：
   - 修复历史 `replay_*.jsonl` 加载逻辑：自动从 `final_observation` 的 `Purchased [SEP] asin [SEP] ... [SEP] options [SEP] {...}` 恢复 `terminal_purchase`；修复后 `E0 vs E1` 报告精确算出 `multi_group_completion_rate`：**E0 `46.97% (31/66)` vs E1 `25.98% (33/127)`**，并新增 `multi_group_correct_rate`（选齐且 `r_option==1.0`）：**E0 `39.39% (26/66)` vs E1 `18.90% (24/127)`**；
   - 当缺乏 catalog 元数据或 `terminal_purchase` 字段时，显式返回 `status="not_computable"` 与 `reason`，Markdown 渲染为 `N/A (reason)`，彻底避免被误解为 0%。
2. **11 类粗分类 vs 18 类 MECE 明确区分**：JSON 与 Markdown 报告明确标注 `taxonomy_schema: "coarse_11_public_fields"`（公开终局字段粗分类，非 Phase I 复盘 18 类 MECE），并将 V2 新增终止态 `invalid_action_exhausted`、`loop_aborted` 合理归类且在 `harness_audit.v2_termination_counts` 单列展示。
3. **价格跳变风险切片 396 vs 335 口径澄清**：核实差异来源于 `task_governance`（子串回退匹配 + 无容差 `> budget`，TEST-1343 为 `396` 题）与 Phase I 复盘（精确规格匹配 + `> 1.02×budget`，同 `catalog-fine-runtime.json` 上为 `343` 题；历史 `fine_items_eval_train_all.json.gz` 上为 `335` 题）；现并列输出两个切片并在报告中明示口径差异。
4. **共同完成交集选择偏差说明**：在 `shared_finished_conditional` JSON 与 Markdown 标题下显式声明：条件交集缓解了完成率引起的幸存者偏差，但不能消除全部选择偏差，须结合全集配对指标解读。
5. **干预后成功因果边界 + V2 双预算统计**：新增 `mean_generation_turns` vs `mean_steps`、`total_local_interventions`、`total_normalized_actions`、`turns_with_modified_observation`，并在 Markdown 报告显式保留“干预后成功仅具描述性，不证明因果”的声明。

**剩余限制**：当前 `eval_v2_report.py` 仍未实现依赖隐藏真值的完整 18×18 失败迁移矩阵（刻意保持公开字段分析引擎轻量、零真值泄漏），复杂真值归因可按需在 WP6 真实模型评测后按脚本按需补充。

---

## 六、 WP6 接管指南（如何接入 Dev-SP-256 / Smoke-32 并用 E1 对照 V1 与 V2）

### 6.1 与并行数据线（WP1–3）的集成接口协议

本工作线未修改任何任务生产、治理注册表及 Dev/Smoke Manifest。WP6 合并两条分支后，只需满足以下最小输入接口即可直接运行：
- **Manifest 格式**：JSON 对象 `{"tasks": [{"task_id": "<asin>", "scenario": "single_persona", ...}]}`（或 `task_id` 列表），且所有 `task_id` 与冻结 `TEST-1343` 零交集。
- **Catalog / Lucene 要求**：若 Dev-SP-256 为 `single → single_persona` 合成的新 persona 字段，服务端需加载包含对应 `user_persona` 与 `instruction_simple` 的 Dev runtime catalog（通过 `--catalog <dev_catalog.json>` 传入 `remote_teacher_env_service.py`），并传 `--custom-manifest <dev_manifest.json> --task-split train --train-seed 1` 以启用确定性价格与预算种子。

### 6.2 使用固定 E1 模型运行 V1 vs V2 同题对照命令示例

1. **启动 V1 基线环境服务（端口 5210，原冻结协议）**：
   ```bash
   python3 scripts/remote_teacher_env_service.py \
     --catalog <DEV_CATALOG_JSON> --search-root <SEARCH_ROOT> --manifests <MANIFESTS_DIR> \
     --task-split train --train-seed 1 --custom-manifest <DEV_SMOKE_32_OR_256_JSON> \
     --protocol-version v1 --single-threaded --port 5210
   ```
2. **启动 V2 环境服务（端口 5220，外层边界解析 + 单线程）**：
   ```bash
   python3 scripts/remote_teacher_env_service.py \
     --catalog <DEV_CATALOG_JSON> --search-root <SEARCH_ROOT> --manifests <MANIFESTS_DIR> \
     --task-split train --train-seed 1 --custom-manifest <DEV_SMOKE_32_OR_256_JSON> \
     --protocol-version v2 --port 5220
   ```
3. **固定 E1 模型运行 V1 vs V2 同题对照（同一 `seed=1`、同一 manifest）**：
   ```bash
   # V1 基线
   python3 scripts/eval_policy.py \
     --scenario single_persona --model-path <QWEN3_8B> --adapter <E1_ADAPTER> \
     --manifest <DEV_MANIFEST> --allow-dev-manifest --endpoint http://127.0.0.1:5210 \
     --seed 1 --output-dir <OUT_V1>

   # V2 默认配置（M1+M2+M3+M4, M5 off）
   python3 scripts/eval_policy.py \
     --scenario single_persona --model-path <QWEN3_8B> --adapter <E1_ADAPTER> \
     --manifest <DEV_MANIFEST> --allow-dev-manifest --endpoint http://127.0.0.1:5220 \
     --harness v2_default --seed 1 --output-dir <OUT_V2_DEFAULT>

   # 可选对比：零分布偏移对照组（--harness v2_minimal_guard）与 M5 软提醒组（--harness v2_with_buy_remind）
   ```
4. **一键生成配对分析报告**：
   ```bash
   python3 scripts/phase2/eval_v2_report.py \
     --baseline <OUT_V1> --baseline-label E1-V1 \
     --run <OUT_V2_DEFAULT> --run-label E1-V2-Default \
     --catalog <DEV_CATALOG_JSON> \
     --out-json <REPORT.json> --out-md <REPORT.md>
   ```

### 6.3 必须留待 WP6 真实模型验证的事项（本轮 CPU 验证无法替代）

1. **M3 文本注入的零样本分布偏移**：未针对 V2 状态回显重训的 E1 权重在看到 `[商品状态]` 与 `[价格参考]` 行后，是否会出现 Thought/Action 格式波动、冗余思考或额外 token 增长？需要对照 `v2_minimal_guard` vs `v2_default`。
2. **M3 价格安全锚定对真实弃购行为的实际作用**：在真实跳价商品上，E1 看到 `[价格参考]` 后是否能真正停止误点 `< prev` 逃离目标商品，同时在本身超预算商品上仍保持合理弃购？
3. **M4 软恢复后的真实模型纠错率与耗时影响**：真实模型收到子页/无效动作局部提示后，是否能按提示成功恢复（而非反复犯错耗尽预算）？平均耗时增加幅度是否可接受？
4. **M5 下单前软提醒是否应纳入默认配置**：对照 `v2_default` vs `v2_with_buy_remind`，评估 M5 在降低漏选第二规格组的同时，是否会在合法等效替代品或跳价场景上引入副作用。
5. **本机 Apple GPU (MPS/MLX) 推理速度与精度口径**：留待 WP6 统一验证，不在本轮实施。
