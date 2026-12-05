# Phase II 前置调研（模块 B）：Agent Harness V2 前置语义与工程设计
**（Harness V2 Preliminary Design）**

> **文档性质**：Phase II Harness V2 前置设计论证文档（聚焦模块职责、数据流、交互语义、兼容性边界与低成本验证方案；**不涉及**逐文件代码 patch、最终函数签名或正式施工）。
> **代码基线与原型证据**：基于 `src/rollout/`、`src/training/`、`scripts/remote_teacher_env_service.py` 与上游 `ShopSimulator-main/shop_env/` 源码审计，并已在全部 **4,029 条已校验重放轨迹（21,612 轮真实商品详情页观测）** 上完成纯 CPU 机制原型验证（`scripts/03_harness_v2_cpu_prototype_validation.py` → `tables/03_harness_v2_prototype_validation.json`）。

---

## 一、 核心设计原则与红线边界

在进入具体架构之前，明确 Harness V2 的五条硬约束：
1. **严格保留 Phase I 原始协议与历史基线**：V1（冻结严格协议）保留为可切换基线模式，不覆盖任何历史产物、权重、冻结合同或 Phase I 剩余 1,302 题补评逻辑。
2. **零隐藏真值泄漏（Strict Policy-Visible Boundary）**：Harness V2 **只能读取模型本就可见的 `policy_observation`、`available_actions` 与历史交互动作**，严禁读取评测器的 `goal_options`、`goal_attributes`、`target_asin`、`price_upper` 或 `product_prices`。
3. **合理电商业务语义**：所有状态回显、价格锚定、重选允许、重复点击提示与下单前校验均对应真实电商商品详情页（SKU 选中高亮、区间价展示、未选规格提醒、无效按钮反馈），不写任何针对特定 `task_id` 或特定品类的作弊规则。
4. **保守且可追溯（Never Guess, Always Log）**：动作规范化仅修复**确定性无歧义**的语法摩擦；任何 Harness 干预（规范化、拦截、软恢复、状态回显）必须与模型原始输出分栏落盘，严格区分**模型原生能力**与**Harness 托底收益**。
5. **全链路共享且支持离线重投影**：同一套无状态/可重放的 `Harness` 核心模块同时挂载于 Eval、GRPO、Teacher V2，并能对历史已接受 SFT/DPO 轨迹做确定性离线重投影，避免训练/推理分布漂移。

---

## 二、 B1：现有实际 Harness 与环境交互架构审计

### 2.1 四条核心管线的共享基础与隐性分裂

逐行审计源码揭示了当前系统的真实数据流与四处此前未充分显式化的工程事实：

```text
                        ┌──────────────────────────────────────────────┐
                        │  scripts/remote_teacher_env_service.py       │
                        │  (/reset, /step, /release) + WebAgentTextEnv │
                        │  - /step 接收整段原始 response (非仅 action) │
                        │  - 内部再跑 extract + engine.parse_action()  │
                        │  - 仅 TEST 设 RNG；Flask threaded=True (JNI) │
                        └──────────────────────┬───────────────────────┘
                                               │ HTTP (TeacherEnvClient)
          ┌────────────────────────────────────┴────────────────────────────────────┐
          ▼                                                                         ▼
┌────────────────────────────────────┐                           ┌────────────────────────────────────┐
│ Teacher 采集 (formal_collector.py) │                           │ 共享 AgentRollout (training/rollout)│
│ • 独立循环，不经 AgentRollout       │                           │  ├─ Eval (training/eval.py)        │
│ • 落盘 policy_obs/purchase/detail  │                           │  │   重渲染历史；仅当前轮带 <think> │
│ • 有 no_progress_loop 卫生拒收     │                           │  └─ GRPO (training/grpo.py)        │
│ • invalid/malformed 同样直接终止   │                           │      TokenTrace 追加；全轮带 <think>│
└─────────────────┬──────────────────┘                           │  • 均丢弃 policy_obs / purchase    │
                  │ accepted/*.json                              │  • invalid/malformed 立即 break=0  │
                  ▼                                              └────────────────────────────────────┘
┌────────────────────────────────────┐
│ SFT 离线数据转换 (training/sft_data)│
│ • 读 messages + sanitize_persona   │
│ • 全轮无 <think>；静态文本训练      │
└────────────────────────────────────┘
```

### 2.2 本轮源码审计与 CPU 原型新发现的四项关键底层事实

1. **发现一（`web_agent_text_env.py` 服务端状态清空与保留的精确语义）**：
   - 经逐行核对 `web_agent_text_env.py:443, 502-512, 650-699`：
     * 进入 `search_results`（含新搜索及从 `item_page` 点 `< prev` 返回搜索列表）时，服务端清空 `session["asin"] = None`、`session["options"] = {}`；
     * 点 `back to search` 时，递归调用 `receive()` 清空全部会话状态；
     * **关键**：从 `item_page` 点入 `description`/`features`/`reviews` 子页，再点 `< prev` 返回 `item_page` 时，服务端**完整保留** `session["asin"]` 与 `session["options"]`（在 4,029 题重放中真实发生了 **986 次**子页带已选规格返回：E0 909 次、E1 15 次、E3 62 次）！
     * 同一商品页内点击同一规格组的新值（如 `"颜色分类"` 从 `"红"` 改点 `"蓝"`），服务端按 `session["options"][group_name.lower()] = val` 原地覆盖，实现**合法规格修改**。
   - **设计启示**：Harness V2 状态追踪器必须与上述服务端状态机 **100% 同步**（仅在进入 `search`/`results` 或切换到新商品时清零，在 `item ↔ item_sub` 往返时保留 `selected_by_group`）。

2. **发现二（上游 `engine.py:297` 末尾斜杠导致的可点击值末尾空格缺陷）**：
   - 在全部 21,612 轮真实 `item_page` 观测原型测试中，发现 18 轮出现 `clickables` 含末尾空格（如 `'#05 粉白色 局部提亮 | 青 | '`）而正文 `[SEP]` 段被 `convert_html_to_text()` `.strip()` 裁掉末尾空格的错位！根因是 `engine.py:297` 先执行 `.strip()` 后执行 `.replace('/', ' | ')`。
   - **双重价值**：① 在观察解析器中按 `c.strip().lower()` 映射回原始 `clickable` 键后，21,612 轮解析精度达到 **`100.000%`（21,612/21,612，0 缺失、0 未归组、0 跨组重名）**；② 保守空白归一器还能直接修复模型照抄正文漏写末尾空格引发的 `invalid_action`。

3. **发现三（内嵌 ASCII 方括号 `[...]` 规格必须双端修复，纯客户端无法解决）**：
   - `/step` 接收客户端发来的文本后，服务端会再次调用 `web_agent_site/engine/engine.py:112` 的贪婪正则 `re.match(r"(.+)\[(.+)\]", action)`。
   - 当合法选项本身含方括号（如 `click[卷翘CP[睫毛打底膏+持久卷翘睫毛夹]]`），贪婪匹配 `(.+)` 会吞到第二个 `[`，把 `action_name` 拆成 `click[卷翘CP`，导致服务端直接返回 `422 malformed_action`！
   - 因此，虽然绝大多数规范化规则可在客户端通过向 `/step` 发送规范化后的 `"Action: ..."` 实现，但**解决内嵌 `[...]` 问题必须在 V2 协议分支下同步修复客户端与服务端的动作解析正则（改用 `^(search|click)\[(.*)\]$`）**。

4. **发现四（复用边界：`formal_collector.py` 未经 `AgentRollout`）**：
   - 若将 Harness V2 写死在 `AgentRollout` 内部，未来 Stage 1B/Stage 2 采集 Teacher Data V2 时 `formal_collector.py` 无法直接复用。
   - **正确架构边界**：将 Harness V2 设计为独立的 **`ShopHarness` 会话包装层**（置于 `src/harness/` 或 `src/rollout/harness.py`），包裹在 `EnvClient` 之上、策略调用之下，使 **Eval / GRPO / Teacher V2 / 离线 SFT 重投影** 四端调用同一份纯函数与状态机代码！

---

## 三、 B2：Harness V2 初步语义与工程设计

### 3.1 总体模块职责与单步数据流

```text
Model raw_response ──► [1. ActionExtractor & ConservativeNormalizer]
                              │
                              ├─(无法解析/非法)──► [4. SoftRecoveryGuard] ──► 本地返回当前页+合法按钮提示 (扣步数/重试预算)
                              │
                              ├─(同商品同组重复点击已选规格)──► [3. RedundantReclickGuard] ──► 本地拦截+状态提示 (不发 /step)
                              │
                              ├─(buy now 且仍有未选规格组, 若启用软提醒)──► [5. SoftBuyCheck] ──► 首碰提醒一次；再点直接放行
                              │
                              ▼ (合法且放行的 normalized_action)
                       EnvClient.step("Action: " + normalized_action)
                              │
                              ▼ (raw policy_observation + available_actions)
                       [2. ObservationParser & SessionStateTracker]
                              │
                              ▼ (仅当启用 StateEcho / PriceAnchor 时追加紧凑状态行)
                       harness_policy_observation ──► 写入双轨日志 & 送入模型下一轮
```

所有五个子模块均通过显式配置对象 `HarnessConfig`（含不可变 `harness_version` 与开关哈希写入 `run_manifest.json`）独立开关，**全关时退化为与 Phase I 逐字节等价的 V1 协议**。

### 3.2 五大核心模块语义原则与原型证据

#### 模块 1：保守型动作规范化层（Conservative Action Normalizer）
- **核心语义原则**：**只消除“模型意图 100% 明确、纯属符号格式摩擦”的错误；一旦存在多候选歧义，坚决拒绝猜测并交由软恢复让模型自行重选。**
- **具体规则（按严格优先级顺序）**：
  1. **非贪婪动作解析**（需在 V2 服务端同步启用 `^(search|click)\[(.*)\]$`）：彻底消除商品选项含 `[...]` 时的语法死锁（覆盖全库 38 题 + E1/E3 各 ~9 题）。
  2. **全角方括号修复**：仅当动作形如 `click【xxx】...` 且剥离 `click` 后的目标串在当前 `clickables` 中**精确存在**时，修复为 `click[【xxx】...]`（覆盖 E1 6 题 / E3 11 题）。
  3. **外层引号与首尾空白剥离**：剥离 `click["xxx"]` / `click['xxx']` / `click[“xxx”]` / `click[ xxx ]` 外层成对引号与空白，仅当结果精确命中 `clickables` 时生效（在 4,029 题重放中直接无歧义救回 E0 42 次、E1 12 次、E3 5 次）。
  4. **空白折叠唯一匹配**（兼容 `engine.py:297` 末尾斜杠空格缺陷及 `\xa0`/`\u3000`）：仅当折叠空白后在 `clickables` 中**存在唯一匹配（`len(matches) == 1`）**时映射回服务端真实 `clickable` 键；若 `len(matches) > 1` 则判为 `ambiguous_refused`，绝不猜测！
  5. **闭合方括号后尾随噪声裁切**：当模型输出 `click[buy now]（确认购买）` 且首段 `buy now` 精确命中 `clickables` 时裁去尾随说明（Phase I `TA-09` 已在 14 条 Teacher 轨迹中证实）。
- **对模型输入分布的影响**：**零分布偏移（Zero Distribution Shift）**——模型看到的观测格式完全不变。

#### 模块 2：纯观测侧页面解析器与状态追踪器（Observation Parser & Session State Tracker）
- **数据来源**：严格只读 `policy_observation`（正文 `[SEP]` 分段 + `可点击的按钮` JSON 列表）和已执行的合法动作，**零隐藏真值**。
- **维护的会话状态**：
  - `page_type ∈ {search, results, item, item_sub, done}`
  - `current_item_key`（当前商品标题/ASIN，用于确认是否切换商品）
  - `initial_price_range: (low, high, is_range)`（**首次进入该商品详情页、尚未点击任何规格时**捕获的原始页面 `价格:` 区间！）
  - `option_groups: OrderedDict[group_name, list[canonical_clickable]]`
  - `single_valid_groups: dict[group_name, canonical_clickable]`（排除含 `"勿拍"`/`"测试"` 后的唯一有效项）
  - `selected_by_group: OrderedDict[group_name, canonical_clickable]`（进入 `search`/`results` 或切换商品时清空；进入 `item_sub` 并 `< prev` 返回时**保留**，100% 对齐 `web_agent_text_env.py`）
  - `consecutive_redundant_reclicks`、`buy_warned_for_current_item`、`local_interventions_total`
- **CPU 原型验证结果**（`tables/03_harness_v2_prototype_validation.json`）：在 E0/E1/E3 全部 **21,612 轮**真实 `item_page` 上实现 **`100.000%` 解析成功、0 缺失按钮、0 未归组选项、0 跨组冲突**。

#### 模块 3：价格安全型极简状态回显（Price-Safe Minimal State Echo）
- **核心问题与语义原则**：
  - 必须解决 `observation_mode="text"` 下“点完规格零回显”导致的漏选第二组（`04_B1`, E1 89 题）与连点死循环（`06_B1+10_TRAP`, E1 105 题）；
  - **更必须防住 Phase I 复盘揭示的 24.9% 多规格显示价跳变弃购陷阱（Cases `C03/C04`）**：绝不使用 evaluator 隐藏的 `price_upper`，也绝不告诉模型“忽略用户预算”！
- **合理业务语义方案（商品原始区间价锚定）**：
  - 在 `item_page` 观测的 `可点击的按钮` 之前，追加一段极简、客观、稳定的结构化状态行：
    ```text
    [商品状态] 已选规格: {"颜色分类": "灰色外套"} | 未选规格组: ["尺码"]
    ```
  - **单值占位规格组显式标注**（如 `"其它"` 或排除测试项后仅 1 个有效项的组）：不替模型偷偷自动点击，而在未选组旁标注客观页面事实，例如：
    ```text
    未选规格组: ["尺码"(仅1个有效项: "其它")]
    ```
  - **价格安全锚定机制（Price-Range Anchor）**：当且仅当该商品首屏展示为**价格区间**（如 `200.0 to 1086.0`），且点击某规格后页面 `价格:` 变为单值（尤其是发生上跳）时，客观回显模型首次进页时本就见过的原始区间价，并说明页面价格刷新机制：
    ```text
    [价格参考] 当前页面单项标价: 1086.0（该商品初始区间价为 200.0 to 1086.0；页面仅按最后点击的单个规格刷新展示价，并非总价累加，请结合商品区间价与用户预算综合判断）
    ```
    * **为什么合规？** `200.0 to 1086.0` 是模型进页第一眼已看到的公开页面信息；“仅按最后点击规格刷新”是网站 UI 的真实客观机制；模型依然自主结合用户预算做决策（若商品本身初始区间下限就远超预算，模型仍应弃购并 `< prev` 回退！）。
- **上下文长度开销（原型实测）**：平均每轮详情页仅增加 **`64.9–78.7` 字符（约 35–45 tokens，P95 约 60–70 tokens）**，完整一题仅增 ~150–250 tokens，占 32K 窗口不到 **0.8%**。
- **分布偏移风险与应对**：该模块**会改变模型输入文本分布**，因此在未重训的 E1 权重上必须单独做零样本消融检查（验证是否造成格式错乱），并在后续 SFT v2 中通过**离线重投影**将完全相同的状态行织入训练数据，彻底消除分布偏移。

#### 模块 4：冗余连点保护与无效动作软恢复（Loop Guard & Soft Invalid-Action Recovery）
- **区分“无意义连点”与“正常规格修改”**（原型关键证据！）：
  - 在 E1 全部 4,946 次规格点击中，**`3,029` 次（61.2%，142 题）**是点击**已在 `selected_by_group` 中的同一个值**（纯无效重复点击）；但同时有 **`488` 次（67 题，其中 6 题最终成功；E3 有 66 题 9 题成功）**是在同一规格组内切换为**不同的规格值**（合法规格修改）！
  - **精确判定原则**：
    * 若 `click[opt]` 满足 `selected_by_group.get(group) == opt`：**判定为冗余连点**。首次（或第 2 次起）本地拦截，不发无效重复点击给服务端，直接反馈：
      `[操作提示] 规格 "{opt}" 当前已处于选中状态，无需重复点击。当前已选: {...}，未选规格组: [...]；如需修改请选择该组其他选项，或点击 buy now / < prev。`
    * 若 `click[opt_2]` 满足 `selected_by_group.get(group) == opt_1 != opt_2`：**判定为合法规格修改，正常放行**给服务端更新状态！（仅当在两项之间反复横跳 $\ge 4$ 次触发单页震荡保护时再提示。）
- **无效动作软恢复（对齐系统提示词第 3 条，修复 `EA-08`）**：
  - 将 `AgentRollout` 的硬终止解耦为可配置策略 `invalid_action_policy ∈ {"terminate_v1", "feedback_continue_v2"}`：
    * `terminate_v1`：100% 保持 Phase I 原始行为（单次无效/格式错即 `break` 得 0 分）；
    * `feedback_continue_v2`：当动作无法规范化或不在当前 `clickables` 中（例如在 `features`/`description` 子页误点 `click[buy now]`——E0 高达 184 题、E1 8 题、E3 14 题）时，不终止整局，而是返回当前页面紧凑恢复提示：
      `[操作不可执行] 当前页面不存在按钮 "{arg}"（例如在商品描述/特性子页需先点击 < prev 返回商品主页再选择规格或购买）。当前可点击按钮: [...]`
      让模型在下一轮自主纠错！
- **双预算护栏（防止软恢复与本地拦截演变为无限死循环或 Token 爆炸）**：
  - **总交互步数上限不变**：`max_total_turns = 30`（**每一次模型生成——无论放行给环境还是被 Harness 本地拦截/软恢复——均消耗 1 步总预算**，确保绝不靠“免费无限重试”作弊拉长有效步数！）；
  - **连续无效/拦截熔断上限**：`max_consecutive_interventions = 3`（连续 3 轮触发无效动作或冗余连点拦截即提前终止为 `invalid_action_exhausted` / `loop_aborted`，避免耗满 30 步浪费大量推理时间与上下文）；
  - **单局总干预上限**：`max_total_interventions = 6`（防止整局反复出错空耗算力）。

#### 模块 5：下单前规格组检查原则（Buy-Now Pre-Check Policy）
- **实测数据基础**：全库核查显示，淘宝 SKU 模式下 `TEST-1343` 中 **`1,343/1,343 (100.0%)`**、`TRAIN-3323` 中 **`3,322/3,323 (99.97%)`** 的目标商品均满足 `页面规格组数 == 必选目标规格数`。
- **为何依然严禁“无限硬锁 `buy now`”？**
  1. 若模型选购的是**合法等效替代品**，该替代品可能含额外非必选规格组或某组含不可点击缺陷；
  2. 真实电商业务语义是**表单校验提醒**，而非永久禁止用户操作；若某组属于真实欠定规格或触发模型犹豫，无限硬锁会把模型困死至 `max_steps`（从部分得分降为 0 分）。
- **推荐语义：`buy_guard ∈ {"off", "soft_remind_once"}`**：
  - 设为 `soft_remind_once` 时：当模型在**当前商品**首次点击 `buy now` 且 `len(unselected_groups) > 0` 时，本地拦截并给一次非强制提醒（消耗 1 步预算）：`[下单前提示] 当前仍有未选规格组: [...]，请确认是否需要补选；若确认直接下单，请再次执行 click[buy now]。`
  - 若模型**再次点击 `buy now`**，无论是否选齐均**无条件放行**给环境完成结算！
  - 且作为独立开关参与消融，专门验证“在有价格安全锚定时，`soft_remind_once` 是否在减少 `04_B1` 漏组的同时保持 `08_B1` 跳价弃购零增长”。

### 3.3 各模块交互关系与分布偏移分级汇总

| 模块 | 是否改变正常轮输入分布 | 是否需改服务端代码 | 潜在次生风险（须监控） | 与 SFT v2 / Teacher V2 的兼容关系 |
| --- | --- | --- | --- | --- |
| **M1a 客户端保守规范化** | 否（零偏移） | 否 | 误猜风险（通过“仅唯一精确匹配”根除） | 天然兼容，且训练前应记录原始错误率 |
| **M1b 非贪婪正则 `^(search\|click)\[(.*)\]$`** | 否（零偏移） | **是**（1 行正则，受版本开关保护） | 需确认不影响原有 `search/click` 单测 | 天然兼容 |
| **M4a 无效动作软恢复** | 仅失败轮注入（极低偏移） | 否 | 原本早死的轨迹变长增加耗时（靠连续 3 次熔断控制） | 为未来 GRPO/SFT 释放子页探索空间 |
| **M4b 冗余连点拦截** | 仅连点轮注入（极低偏移） | 否 | 误拦合法改选（通过按组比对 `==` 根除，实测 0 误拦） | 天然兼容 |
| **M3 价格安全状态回显** | **是**（每轮详情页 +~40 tok） | 否 | 零样本 E1 的 OOD 提示敏感性；价格提示措辞不当仍可能触发弃购 | **强烈建议同步离线重投影进 SFT v2 训练数据** |
| **M5 下单前单次软提醒** | 仅漏选组首点 `buy now` 时注入 | 否 | 若脱离 M3 价格安全说明单独开启，极易引爆 `C03/C04` 跳价弃购！ | 必须绑定 M3 一同消融，不可单独上线 |

---

## 四、 B3：Harness V2 的低成本验证与消融设计

### 4.1 双轨审计日志契约（区分模型原生行为 vs Harness 干预）

在执行任何 Harness V2 实验前，先统一 `responses.jsonl` 与 `episodes.jsonl` 的增量字段（与 `PB-02` 合并实施）：
- **逐轮日志（`responses.jsonl`）**：
  * `policy_observation_raw`（环境返回的原始观测）与 `policy_observation_sent`（经 Harness 状态回显后实际送给模型的观测，无改动时留空/复用哈希省空间）；
  * `raw_model_response`、`raw_extracted_action`（模型原生动作）；
  * `harness_intervention`：`none` | `normalized_quotes_ws` | `normalized_fullwidth_bracket` | `normalized_trailing_text` | `blocked_redundant_reclick` | `soft_invalid_recovery` | `soft_buy_remind_once`；
  * `executed_action`（实际送交环境执行的动作，本地拦截时为 `null`）；
  * `tracker_state_snapshot`（`page_type`, `selected_by_group`, `unselected_groups`, `initial_price_range`, `displayed_price`）。
- **逐局日志（`episodes.jsonl`）**：
  * 终局 `purchased_asin`, `purchased_options`, `reward_detail`（彻底告别离线重放）；
  * `harness_version`, `harness_config_sha256`, `adapter_sha256`；
  * `raw_invalid_count`, `normalized_recovery_count`, `soft_recovery_count`, `reclick_blocked_count`, `buy_remind_count`, `final_recovered_from_intervention`（布尔值：本局曾触发干预且最终 `R_succ == 1`）。

### 4.2 三阶段低成本验证与实验矩阵（拒绝盲目跑满 1,343 题！）

鉴于我们已实测出当前单卡评测的真实耗时（`Dev-SP-300`：PRO 6000 ~2.0h / 4×4090D ~1.9h；`Dev-Fast-100`：PRO 6000 ~40 min / 4×4090D ~39 min），推荐按 **“纯 CPU 机制验证 → 小规模阶梯消融 → 2×2 模型×Harness 解耦”** 三步低成本推进：

1. **阶段 1 · 纯 CPU 单元测试与 4,029 题历史重放回归（0 GPU，开发期立即可跑）**：
   - 验证解析器 100% 精度、状态机在 `item ↔ item_sub` 保留与 `item → results` 清零、`engine.py` 末尾空格兼容、规范化 0 误猜、连续 3 次拦截熔断；
   - **重要纪律**：CPU 测试仅证明**工程机制正确**，绝不作为“模型能力提升”的证据。

2. **阶段 2 · 固定 E1 权重的阶梯式增量消融（`Dev-Fast-100` 初筛 → 胜出配置跑 `Dev-SP-300` + `Hard-Slice-100`）**：
   不要对每个细碎开关做笛卡尔积全排列，只需设计 **4 个递增档位**（均固定 `E1 SFT` 权重与相同 `episode_seed`）：

| 档位 | 开启模块组合 | 核心验证假设与对口机制指标 | 建议评测集与耗时（PRO 6000 / 4×4090D） |
| --- | --- | --- | --- |
| **`H0` (V1 基线)** | 全部关闭（原 Phase I 协议） | 建立新 Dev 集上的干净基线 | `Dev-SP-300` + `Hard-100`（~2.6h） |
| **`H1` (零偏移护栏)** | `M1 (规范化+非贪婪解析) + M4 (软恢复+连点拦截)` | **不改变正常轮输入分布**的情况下，验证 `Invalid_Rate`、`Subpage_Death_Rate`、`Opt_Reclick_Loop_Rate` 断崖式下降且零反噬 | 先跑 `Dev-Fast-100`（~40m）；机制达标再补全至 `Dev-SP-300`（~1.3h） |
| **`H2` (+价格安全状态回显)** | `H1 + M3 (紧凑状态回显 + 原始区间价锚定)` | 检验未重训 E1 对状态回显的零样本适应性：观察 `Multi_Group_Completion_Rate` 是否上升、是否产生 OOD 格式崩坏、`PriceJump_Flee_Rate (08_B1)` 是否 **不上升** | 先跑 `Dev-Fast-100`（~40m）；若无 OOD 退化再补全至 `Dev-SP-300 + Hard-100` |
| **`H3` (+单次下单软提醒)** | `H2 + M5 (buy_guard="soft_remind_once")` | 检验在有价格安全锚定保护下，单次提醒能否进一步压缩 `04_B1`（漏组）而不引发 `08_B1`（跳价弃购）反噬 | 同上（~40m 初筛 + ~2.0h 确认） |

   - **总算力预算**：整套 4 档消融在 PRO 6000 上约 **~8–10 卡时**（若先完成 vLLM 推理加速则仅需 **~2–3 卡时**），远低于盲目在 TEST-1343 上跑 4 遍（140 卡时 on 4090D）！

3. **阶段 3 · 模型学习收益 vs Harness 系统收益的 2×2 正交解耦（进入 SFT v2 后执行）**：
   待后续完成 `SFT v2`（含多规格重平衡 + 离线重投影状态回显）后，仅需在 `Dev-SP-300` 上补齐 2×2 矩阵的 4 个格子：
   - `(E1, H0)` → `(E1, H_best)` = **纯 Harness 系统收益**（零训练）
   - `(E1, H0)` → `(SFT-v2, H0)` = **纯模型能力增益**（在原 V1 严苛协议下的真实模型进步，确保模型不是靠“依赖外挂”才变强！）
   - `(E1, H_best)` → `(SFT-v2, H_best)` = **同分布微调消除 OOD + 数据能力增益**
   - 对比 `[(SFT-v2, H_best) - (E1, H0)]` vs 两者单独增益之和，精确量化**模型与 Harness 的协同放大（Synergy）效应**。

---

## 五、 B4：与 Stage 0 其他基础设施项的依赖与排期建议

结合本轮调研发现，梳理原有 `PB-01..10` 与新增项之间的真实前后依赖，区分**必须先行 / 可并行 / 可延后**：

```mermaid
flowchart LR
    P1["1. 数据集治理定案 & 30题试点 (PB-01 修订版)"] --> P4["4. Harness V2 阶梯消融"]
    P2["2. 双轨观测/终局明细日志 & 统一评测分析 CLI (PB-02 + A5)"] --> P4
    P3["3. 环境服务稳定性: JVM单线程 + TRAIN设种 (PB-03)"] --> P4
    P13["3b. [新增建议] 评测推理加速评估 (vLLM/前缀缓存)"] -.->|"强烈建议并行, 降本4×"| P4
    P5["5. Harness V2 实现 & CPU全量单测 (PB-05/06)"] --> P4
    P4 --> P6["6. <think> 10分钟 NLL 探针 (PB-04) & SFT门控参数化 (PB-08)"]
    P6 --> P7["7. Teacher Data V2 专题设计 & SFT v2"]
    P10["离线 BM25 查询消融 (PB-10, 纯CPU独立)"] -.->|"随时并行, 无阻塞"| P7
```

| 分级 | 工作项 | 为什么处于该优先级 | 是否阻塞 Harness V2 评测？ |
| --- | --- | --- | --- |
| **第一梯队：强前置（必须先于首次上卡）** | **`PB-02`（原生观测/终局明细/双轨日志）+ 轻量 `eval_report.py`（A5）** | 没有双轨日志与终局明细，Harness V2 消融将无法秒级看到 18 类迁移矩阵和干预归因，又要走回小时级重放老路 | **强阻塞** |
| **第一梯队：强前置** | **`PB-01` 修订版（先做 30 题试点并锁定 `Dev-SP-300` + `Hard-Slice-100`）** | 决定 Harness V2 消融到底在哪个干净尺子上跑 | **强阻塞** |
| **第一梯队：强前置** | **`PB-03` 中的 JVM 单线程化（`threaded=False` + `-Xmx512m`）** | 防止远程环境服务在连续跑多轮消融时触发 `SIGSEGV` 中断；顺手一并加上 TRAIN 确定性种子（仅几行代码） | **强建议先修** |
| **第二梯队：高价值并行项** | **新增 `PB-13`：轻量评测推理加速可行性检查** | 本轮核实单卡 4090D 跑 300 题需 7.8 小时；而 27B FP8 走 vLLM 在 4090D 上都只需 30–43s/题！若 8B Eval 支持连接本地 vLLM OpenAI-compatible 端点（项目已有 `TeacherClient` / HTTP 客户端模式可参考），日常迭代速度可提升 3–5× | 不硬阻塞，但 **ROI 极高** |
| **第二梯队：零耦合并行项** | **`PB-10`（纯 CPU 离线 BM25 查询消融）** | 纯 CPU 独立研究，不依赖 GPU 和 Harness V2，随时穿插推进，直接服务于后续 Teacher Data V2 与 Stage 2 | 不阻塞 |
| **第三梯队：延后至首次 SFT v2 启动前** | **`PB-04`（10min `<think>` 离线 NLL 探针）与 `PB-08`（SFT 门控参数化）** | Harness V2 零样本消融仅使用现成 E1 权重，不受 SFT 门控约束；`<think>` 探针可在首次上卡跑 Harness 消融时顺手花 10 分钟一并测完，为 SFT v2 锁定模板 | **可延后至 SFT v2 前** |

---

## 六、 需要项目负责人拍板的 Harness V2 设计决策

1. **服务端 1 行非贪婪正则修复的协议边界**：对于含内嵌 ASCII `[...]` 的商品规格（全库 38 题、TEST 3 题、E1/E3 各约 9 题），是否同意在 V2 环境服务启动参数下（如 `--protocol-version v2`，默认仍保持 V1 冻结行为）启用非贪婪解析 `^(search|click)\[(.*)\]$`？
2. **下单前软提醒（M5 `soft_remind_once`）是否纳入消融**：我们反对无限硬锁 `buy now`，推荐将“仅提醒一次、二次点击无条件放行”作为 `H3` 独立消融档位验证；是否认可这一语义原则？
3. **单值占位规格组（如 `["其它"]`）的处理方式**：我们推荐**仅在状态回显中显式提示**（让模型自己点），不采用“Harness 静默替模型自动点击”；是否确认保持透明原则？
4. **是否把 `PB-13`（评测推理加速：支持 vLLM 端点或前缀缓存）纳入 Stage 0 准备范围**，以显著降低后续 `Dev-SP-300` 多轮迭代的 GPU 等待成本？
