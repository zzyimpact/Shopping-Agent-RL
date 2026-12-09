# Harness V2 真实 CPU 环境案例展板（V1 vs V2 逐轮实景对照）

> **证据来源**：本机纯 CPU `WebAgentTextEnv` + 完整 `Catalog-Fine`（23,421 商品）+ Lucene BM25 索引真实执行结果（零 GPU、零付费 API、零真实 LLM 推理，脚本化确定性动作序列对照）。
> **目的**：直观展示 Harness V2 相对于 V1 到底改变了什么——包括原始 Observation、注入后的发送 Observation、模型请求动作、Harness 干预原因、实际执行动作及环境终局奖励。

## CASE_01_EMBEDDED_BRACKET_AND_SINGLE_VALID_GROUP — 内嵌 ASCII 方括号规格解析修复 (M1+服务端V2协议) + 单值有效组透明提示 (M3)

- **真实商品 ID (`task_id`)**：`931194526893` | **V2 配置预设**：`v2_default`
- **V1 (`v1-noop`, protocol=`v1`) 结果**：status=`malformed_action`, `r_succ=0.0`, env_steps=`2`, generations=`3`
- **V2 (`v2_default`, protocol=`v2`) 结果**：status=`success`, `r_succ=1.0`, env_steps=`5`, generations=`5`, local_interventions=`0`, normalized_actions=`1`
- **V2 干预计数**：`{"normalized_v2_bracket_parse": 1}`
- **V2 终局购买**：asin=`931194526893`, options=`{"颜色分类": "卷翘cp[睫毛打底膏+持久卷翘睫毛夹]", "净含量": "8g"}`

| 轮次 (gen) | 环境步 (env) | 发往环境 | 模型原始请求动作 | Harness 干预 | 实际执行动作 | 原因 / 终止 |
|---:|---:|:---:|---|---|---|---|
| 1 | 1 | 是 | `search[漫野睫毛打底防水不易泛白晕染浓密型卷翘]` | `none` | `search[漫野睫毛打底防水不易泛白晕染浓密型卷翘]` | `—` |
| 2 | 2 | 是 | `click[931194526893]` | `none` | `click[931194526893]` | `—` |
| 3 | 3 | 是 | `click[卷翘cp[睫毛打底膏+持久卷翘睫毛夹]]` | `normalized_v2_bracket_parse` | `click[卷翘cp[睫毛打底膏+持久卷翘睫毛夹]]` | `embedded_bracket_clickable` |
| 4 | 4 | 是 | `click[8g]` | `none` | `click[8g]` | `—` |
| 5 | 5 | 是 | `click[buy now]` | `none` | `click[buy now]` | `success` |

### 关键轮次真实 Observation 变化摘录（模型实际可见文本）

**Turn 2**（干预=`none`，原始动作=`click[931194526893]` → 执行=`click[931194526893]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {} | 页面未选规格组: ["颜色分类", "净含量(仅1个有效项: '8g')"]

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "漫野睫毛打底膏#黑色", "卷翘cp[睫毛打底膏+持久卷翘睫毛夹]", "8g"]
```

**Turn 3**（干预=`normalized_v2_bracket_parse`，原始动作=`click[卷翘cp[睫毛打底膏+持久卷翘睫毛夹]]` → 执行=`click[卷翘cp[睫毛打底膏+持久卷翘睫毛夹]]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {"颜色分类": "卷翘cp[睫毛打底膏+持久卷翘睫毛夹]"} | 页面未选规格组: ["净含量(仅1个有效项: '8g')"]
[价格参考] 当前显示单项标价: 43（进页时商品区间价: 43.0 to 79.0；页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "漫野睫毛打底膏#黑色", "卷翘cp[睫毛打底膏+持久卷翘睫毛夹]", "8g"]
```

**Turn 4**（干预=`none`，原始动作=`click[8g]` → 执行=`click[8g]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {"颜色分类": "卷翘cp[睫毛打底膏+持久卷翘睫毛夹]", "净含量": "8g"} | 页面未选规格组: []
[价格参考] 当前显示单项标价: 43（进页时商品区间价: 43.0 to 79.0；页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "漫野睫毛打底膏#黑色", "卷翘cp[睫毛打底膏+持久卷翘睫毛夹]", "8g"]
```

---

## CASE_02_FULLWIDTH_BRACKET_NORMALIZATION — 中文全角方括号缺失外层 [] 的无歧义规范化修复 (M1)

- **真实商品 ID (`task_id`)**：`853213556344` | **V2 配置预设**：`v2_default`
- **V1 (`v1-noop`, protocol=`v1`) 结果**：status=`malformed_action`, `r_succ=0.0`, env_steps=`2`, generations=`3`
- **V2 (`v2_default`, protocol=`v2`) 结果**：status=`success`, `r_succ=1.0`, env_steps=`4`, generations=`4`, local_interventions=`0`, normalized_actions=`1`
- **V2 干预计数**：`{"normalized_fullwidth_bracket": 1}`
- **V2 终局购买**：asin=`853213556344`, options=`{"颜色分类": "【需漂发】北极星绿（底色够9度黄选这个）"}`

| 轮次 (gen) | 环境步 (env) | 发往环境 | 模型原始请求动作 | Harness 干预 | 实际执行动作 | 原因 / 终止 |
|---:|---:|:---:|---|---|---|---|
| 1 | 1 | 是 | `search[月之蓝染发膏 挂耳染 北极星绿]` | `none` | `search[月之蓝染发膏 挂耳染 北极星绿]` | `—` |
| 2 | 2 | 是 | `click[853213556344]` | `none` | `click[853213556344]` | `—` |
| 3 | 3 | 是 | `click【需漂发】北极星绿（底色够9度黄选这个）` | `normalized_fullwidth_bracket` | `click[【需漂发】北极星绿（底色够9度黄选这个）]` | `missing_outer_brackets:exact` |
| 4 | 4 | 是 | `click[buy now]` | `none` | `click[buy now]` | `success` |

### 关键轮次真实 Observation 变化摘录（模型实际可见文本）

**Turn 2**（干预=`none`，原始动作=`click[853213556344]` → 执行=`click[853213556344]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {} | 页面未选规格组: ["颜色分类"]

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "北极星绿+漂色粉【染过颜色头发选这个】", "月之蓝+漂色粉【染过颜色头发选这个】", "【需漂发】薄藤紫（底色够9度黄选这个）", "蓝灰色+漂色膏【自然黑头发选这个】", "奶奶灰+漂色粉【染过颜色头发选这个】", "樱花粉+漂色粉【染过颜色头发选这个】", "薄藤紫+漂色膏【自然黑头发选这个】", "薄藤紫+漂色粉【染过颜色头发选这个】", "【需漂发】樱花粉（底色够9度黄选这个）", "【需漂发】北极星绿（底色够9度黄选这个）", "银灰色+漂色粉【染过颜色头发选这个】", "【需漂发】银灰色（底色够9度黄选这个）", "樱花粉+漂色膏【自然黑头发选这个】", "银灰色+漂色膏【自然黑头发选这个】", "坏孩子蓝+漂色粉【染过颜色头发选这个】", "月之蓝+漂色膏【自然黑头发选这个】", "【需漂发】月之蓝（底色够9度黄选这个）", "【需
```

**Turn 3**（干预=`normalized_fullwidth_bracket`，原始动作=`click【需漂发】北极星绿（底色够9度黄选这个）` → 执行=`click[【需漂发】北极星绿（底色够9度黄选这个）]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {"颜色分类": "【需漂发】北极星绿（底色够9度黄选这个）"} | 页面未选规格组: []
[价格参考] 当前显示单项标价: 25（进页时商品区间价: 25.0 to 35.0；页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "北极星绿+漂色粉【染过颜色头发选这个】", "月之蓝+漂色粉【染过颜色头发选这个】", "【需漂发】薄藤紫（底色够9度黄选这个）", "蓝灰色+漂色膏【自然黑头发选这个】", "奶奶灰+漂色粉【染过颜色头发选这个】", "樱花粉+漂色粉【染过颜色头发选这个】", "薄藤紫+漂色膏【自然黑头发选这个】", "薄藤紫+漂色粉【染过颜色头发选这个】", "【需漂发】樱花粉（底色够9度黄选这个）", "【需漂发】北极星绿（底色够9度黄选这个）", "银灰色+漂色粉【染过颜色头发选这个】", "【需漂发】银灰色（底色够9度黄选这个）
```

---

## CASE_03_C03_PRICE_ANCHOR_RECLICK_REVISION_SUBPAGE_M5 — 综合机制展示 (Case C03): 重复连点拦截 vs 合法改选放行 + 子页状态保留与软恢复 + M5单次软提醒 + M3价格安全区间锚定

- **真实商品 ID (`task_id`)**：`697892569507` | **V2 配置预设**：`v2_with_buy_remind`
- **V1 (`v1-noop`, protocol=`v1`) 结果**：status=`invalid_action`, `r_succ=0.0`, env_steps=`8`, generations=`8`
- **V2 (`v2_with_buy_remind`, protocol=`v2`) 结果**：status=`success`, `r_succ=1.0`, env_steps=`9`, generations=`12`, local_interventions=`3`, normalized_actions=`0`
- **V2 干预计数**：`{"blocked_redundant_reclick": 1, "soft_invalid_recovery": 1, "soft_buy_remind_once": 1}`
- **V2 终局购买**：asin=`697892569507`, options=`{"颜色分类": "灰色外套", "尺码": "s"}`

| 轮次 (gen) | 环境步 (env) | 发往环境 | 模型原始请求动作 | Harness 干预 | 实际执行动作 | 原因 / 终止 |
|---:|---:|:---:|---|---|---|---|
| 1 | 1 | 是 | `search[周六福 春秋 珠宝店 工作服 灰色 长袖 小西装 套装]` | `none` | `search[周六福 春秋 珠宝店 工作服 灰色 长袖 小西装 套装]` | `—` |
| 2 | 2 | 是 | `click[697892569507]` | `none` | `click[697892569507]` | `—` |
| 3 | 3 | 是 | `click[灰色外套]` | `none` | `click[灰色外套]` | `—` |
| 4 | — | 否(本地) | `click[灰色外套]` | `blocked_redundant_reclick` | `None` | `already_selected:颜色分类` |
| 5 | 4 | 是 | `click[灰色外套+裤子]` | `none` | `click[灰色外套+裤子]` | `—` |
| 6 | 5 | 是 | `click[灰色外套]` | `none` | `click[灰色外套]` | `—` |
| 7 | 6 | 是 | `click[features]` | `none` | `click[features]` | `—` |
| 8 | — | 否(本地) | `click[buy now]` | `soft_invalid_recovery` | `None` | `unmatched_click` |
| 9 | 7 | 是 | `click[< prev]` | `none` | `click[< prev]` | `—` |
| 10 | — | 否(本地) | `click[buy now]` | `soft_buy_remind_once` | `None` | `unselected_page_option_groups` |
| 11 | 8 | 是 | `click[s]` | `none` | `click[s]` | `—` |
| 12 | 9 | 是 | `click[buy now]` | `none` | `click[buy now]` | `success` |

### 关键轮次真实 Observation 变化摘录（模型实际可见文本）

**Turn 2**（干预=`none`，原始动作=`click[697892569507]` → 执行=`click[697892569507]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {} | 页面未选规格组: ["颜色分类", "尺码"]

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl", "m", "s", "5xl", "xl"]
```

**Turn 3**（干预=`none`，原始动作=`click[灰色外套]` → 执行=`click[灰色外套]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {"颜色分类": "灰色外套"} | 页面未选规格组: ["尺码"]
[价格参考] 当前显示单项标价: 452（进页时商品区间价: 200.0 to 1086.0；页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl", "m", "s", "5xl", "xl"]
```

**Turn 4**（干预=`blocked_redundant_reclick`，原始动作=`click[灰色外套]` → 执行=`None`）：
```text
[操作提示] 规格 "灰色外套" 在 "颜色分类" 中已处于选中状态，重复点击不会改变已选规格或页面价格。当前已选: {"颜色分类": "灰色外套"} | 页面未选规格组: ["尺码"]；如需修改请选择该组其他选项，或点击 buy now / < prev。
[商品状态] 已选规格: {"颜色分类": "灰色外套"} | 页面未选规格组: ["尺码"]
[价格参考] 当前显示单项标价: 452（进页时商品区间价: 200.0 to 1086.0；页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl"
```

**Turn 5**（干预=`none`，原始动作=`click[灰色外套+裤子]` → 执行=`click[灰色外套+裤子]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {"颜色分类": "灰色外套+裤子"} | 页面未选规格组: ["尺码"]
[价格参考] 当前显示单项标价: 677（进页时商品区间价: 200.0 to 1086.0；页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl", "m", "s", "5xl", "xl"]
```

**Turn 6**（干预=`none`，原始动作=`click[灰色外套]` → 执行=`click[灰色外套]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {"颜色分类": "灰色外套"} | 页面未选规格组: ["尺码"]
[价格参考] 当前显示单项标价: 452（进页时商品区间价: 200.0 to 1086.0；页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl", "m", "s", "5xl", "xl"]
```

**Turn 8**（干预=`soft_invalid_recovery`，原始动作=`click[buy now]` → 执行=`None`）：
```text
[操作不可执行] 当前位于商品详情子页，不存在按钮 "buy now"；请先执行 click[< prev] 返回商品主页，再选择规格或下单。

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev"]
```

**Turn 9**（干预=`none`，原始动作=`click[< prev]` → 执行=`click[< prev]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {"颜色分类": "灰色外套"} | 页面未选规格组: ["尺码"]
[价格参考] 当前显示单项标价: 452（进页时商品区间价: 200.0 to 1086.0；页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl", "m", "s", "5xl", "xl"]
```

**Turn 10**（干预=`soft_buy_remind_once`，原始动作=`click[buy now]` → 执行=`None`）：
```text
[下单前提示] 当前商品仍有页面未选规格组: ["尺码"]（页面规格组不保证全部为必选）。请确认是否需要补选；若确认直接下单，请再次执行 click[buy now]。
[商品状态] 已选规格: {"颜色分类": "灰色外套"} | 页面未选规格组: ["尺码"]
[价格参考] 当前显示单项标价: 452（进页时商品区间价: 200.0 to 1086.0；页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl", "m", "s", "5xl", "xl"]
```

**Turn 11**（干预=`none`，原始动作=`click[s]` → 执行=`click[s]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {"颜色分类": "灰色外套", "尺码": "s"} | 页面未选规格组: []
[价格参考] 当前显示单项标价: 1086（进页时商品区间价: 200.0 to 1086.0；页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl", "m", "s", "5xl", "xl"]
```

---

## CASE_04_CONSECUTIVE_INTERVENTION_CIRCUIT_BREAKER — M4 连续干预熔断保护（连续 3 次无效动作软恢复后第 4 次熔断为 invalid_action_exhausted，绝不无限空耗）

- **真实商品 ID (`task_id`)**：`697892569507` | **V2 配置预设**：`v2_default`
- **V1 (`v1-noop`, protocol=`v1`) 结果**：status=`invalid_action`, `r_succ=0.0`, env_steps=`3`, generations=`3`
- **V2 (`v2_default`, protocol=`v2`) 结果**：status=`invalid_action_exhausted`, `r_succ=0.0`, env_steps=`2`, generations=`6`, local_interventions=`3`, normalized_actions=`0`
- **V2 干预计数**：`{"soft_invalid_recovery": 3, "soft_invalid_recovery_exhausted": 1}`

| 轮次 (gen) | 环境步 (env) | 发往环境 | 模型原始请求动作 | Harness 干预 | 实际执行动作 | 原因 / 终止 |
|---:|---:|:---:|---|---|---|---|
| 1 | 1 | 是 | `search[周六福 春秋 珠宝店 工作服 灰色 长袖 小西装 套装]` | `none` | `search[周六福 春秋 珠宝店 工作服 灰色 长袖 小西装 套装]` | `—` |
| 2 | 2 | 是 | `click[697892569507]` | `none` | `click[697892569507]` | `—` |
| 3 | — | 否(本地) | `click[不存在规格1]` | `soft_invalid_recovery` | `None` | `unmatched_click` |
| 4 | — | 否(本地) | `click[不存在规格2]` | `soft_invalid_recovery` | `None` | `unmatched_click` |
| 5 | — | 否(本地) | `click[不存在规格3]` | `soft_invalid_recovery` | `None` | `unmatched_click` |
| 6 | — | 否(本地) | `click[不存在规格4]` | `soft_invalid_recovery_exhausted` | `None` | `unmatched_click;budget_exhausted` |

### 关键轮次真实 Observation 变化摘录（模型实际可见文本）

**Turn 2**（干预=`none`，原始动作=`click[697892569507]` → 执行=`click[697892569507]`）：
```text
...(原商品详情页正文不变)...

[商品状态] 已选规格: {} | 页面未选规格组: ["颜色分类", "尺码"]

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl", "m", "s", "5xl", "xl"]
```

**Turn 3**（干预=`soft_invalid_recovery`，原始动作=`click[不存在规格1]` → 执行=`None`）：
```text
[操作不可执行] 当前页面不存在按钮 "不存在规格1"，页面状态未变化。请从下方可点击按钮中选择一个合法操作。
[商品状态] 已选规格: {} | 页面未选规格组: ["颜色分类", "尺码"]

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl", "m", "s", "5xl", "xl"]
```

**Turn 4**（干预=`soft_invalid_recovery`，原始动作=`click[不存在规格2]` → 执行=`None`）：
```text
[操作不可执行] 当前页面不存在按钮 "不存在规格2"，页面状态未变化。请从下方可点击按钮中选择一个合法操作。
[商品状态] 已选规格: {} | 页面未选规格组: ["颜色分类", "尺码"]

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl", "m", "s", "5xl", "xl"]
```

**Turn 5**（干预=`soft_invalid_recovery`，原始动作=`click[不存在规格3]` → 执行=`None`）：
```text
[操作不可执行] 当前页面不存在按钮 "不存在规格3"，页面状态未变化。请从下方可点击按钮中选择一个合法操作。
[商品状态] 已选规格: {} | 页面未选规格组: ["颜色分类", "尺码"]

搜索功能是否可用: False

可点击的按钮: ["back to search", "< prev", "description", "features", "reviews", "buy now", "白衬衣+裤子", "灰色外套+裤子", "灰色裤子", "白色衬衣", "灰外套+裤子+白长衬衣", "白衬衣+裙子", "灰色外套", "灰外套+裤+裙+白衬衣", "灰色裙子", "灰外套+裙子+白衬衣", "灰色外套+裙子", "4xl", "xxxl", "l", "xxl", "m", "s", "5xl", "xl"]
```

---
