# Phase II `single → single_persona` 任务生产规范（V1 · 30 题试点版）

- **规范版本**：`phase2-sp-synthesis-v1`
- **适用范围**：Stage 0A 30 题试点（及审阅通过后的 Stage 0B `Dev-SP-256` 扩产基线）
- **生成方式**：订阅 Agent 语义拆分 + 程序确定性 9 块 Persona 拼装 + 自动化五重门禁 + 独立语义复核 + 本地 CPU `WebAgentTextEnv` 真实环境/Oracle 校验
- **费用与模型调用**：0 付费外部 LLM API 调用；语义拆分与独立复核均由项目订阅 Agent 执行。

---

## 1. 核心目标与红线约束

将 `Catalog-Fine` 剩余 `Rem-TRAIN-single` 中已有的人类标注 `single` 任务，无损转换为符合 `single_persona` 交互协议的任务，满足：

1. **评分真值绝对不可变（Immutable Ground Truth）**：
   - `asin`、`tag`、`domain_zh`、`category`、`title`、`shop_name`、`pricing`、`attribute`、`customization_options`、`instructions[0].instruction`、`instructions[0].attributes`、`instructions[0].instruction_options` 保持逐字节一致，由 `ground_truth_fingerprint()`（SHA-256）强校验。
2. **零答案捷径与零泄漏（Zero Leakage on Rendered Policy Input）**：
   - 永久禁止生成 `"用户ID"`、`$schema`、`__reasoning__` 及任何 evaluator-only 键（`asin`、`goal_options`、`price_upper` 等）。
   - 禁止在 `instruction_simple` 或 `user_persona` 中出现目标 `asin`、原指令未提及的 `shop_name` 原文，或原指令/目标规格之外连续 $\ge 12$ 字的 `title` 逐字照抄。
   - **必须验证最终渲染后的真实 Policy 输入**（调用 `rollout.prompt.build_initial_messages` + `sanitize_persona` + `assert_no_evaluator_leakage`），而非只检原始 JSON。
3. **非退化信息分配（Genuine Persona Necessity）**：
   - `instruction_simple` 保留**自然的用户口吻、核心品类、合理预算**，以及 0–1 项基础条件；
   - 将原完整 `instruction` 中至少 1 项核心规格（`goal_options`）或关键属性（`goal_attributes`）自然拆分至 `user_persona` 的多处合理槽位（如 `最近14天搜索关键词`、`商品属性偏好.{风格,颜色,材质,功能,尺码偏好}`、`人口属性`、`用户标签`、`品牌偏好`），杜绝退化为 `single` 复读机。
   - 推荐压缩比 `len(instruction_simple) / len(instruction)` 落在 `[0.22, 0.72]`（硬上限 `0.85`）。
4. **联合语义可解且无矛盾（Joint Semantic Solvability）**：
   - 全部 `goal_options` 与核心 `goal_attributes` 必须能从 `instruction_simple ∪ user_persona` 联合推导（允许合理口语化/同义表达，不允许凭空缺失或引入与原目标冲突的硬性约束）。
   - `user_persona.兴趣偏好.商品属性偏好.价格区间` 与 `交易特征.平均客单价` 必须与原指令预算及商品价位一致，不得制造自相矛盾的价格画像。
   - **区分环境可解性与语义可解性**：离线 Oracle 满分只证明环境/按钮/BM25/评分链路通畅，不证明正常 Agent 能从可见输入推断出答案；必须经过独立语义复核把关。
5. **严格治理隔离（Governance Isolation）**：
   - 源任务必须来自 `task_governance_registry.csv.gz` 中经预筛的干净 `Rem-TRAIN-single`（零 Phase I 训练接触、零 `teacher_raw/single` 接触、零标题近重复簇跨角色冲突、无上游 `instruction ↔ attributes` 列错位/空属性/方括号阻断缺陷）。
   - 严禁消耗 `milestone_test_1343`、`rem_test_single_116`、`reserved_fresh_holdout_source`。

---

## 2. 混合生产流水线（Agent 语义拆分 + 程序确定性组装）

### 2.1 输入契约（生成端仅提供语义所需字段）
- 提供：`pilot_seq`、`domain_zh`、`category`、`pricing`（区间参考）、原 `instruction`、`goal_attributes`、`goal_options`、以及可选规格组概览（用于确保拆分后的线索足以区分同品内不同 SKU，但不照抄无关标题/店铺名）。
- **显式屏蔽**：生成语义文本时不得引用 `asin` 与 `shop_name`。

### 2.2 Agent 输出的紧凑语义核心（`semantic_core`）
每题输出严格 JSON，包含：
- `instruction_simple`（字符串，自然中文购物请求，通常 18–45 字；不添加原指令未提及的新场景；**一次性的精确购买数量/非穿戴类一次性精确尺寸宜留在 `instruction_simple`，勿写入长期 `用户标签`**）
- `split_rationale`（离线审计字段，**绝不写入政策可见输入**）：说明哪些约束留在 `instruction_simple`，哪些迁移至 `user_persona` 的具体字段
- `semantic_persona`：
  - `性别`、`年龄段`、`消费等级`、`会员等级`、`是否促销敏感`
  - `最近14天搜索关键词`（2–3 条自然口语短词，**每条 ≤ 14 字符**、2–3 个核心词，**禁止**机械堆叠 4 个以上属性，**禁止**将 ≥ 9 字符目标 SKU 名称逐字粘贴进搜索框）
  - `类目偏好`（3 个类目及 高/中/低）
  - `品牌偏好`（1–3 个合理品类品牌；若原指令未要求竞品品牌，竞品偏好设为“中/低”避免误导白牌/特定品牌检索；若原指令点名品牌，可设为“高”）
  - `价格区间`（`{"最小值": ..., "最大值": ...}`，与预算、商品价位及消费等级协调）
  - `风格`、`颜色`（无颜色意义品类允许留空 `[]`，不凑数）、`材质`、`功能`（仅放真实产品功能/用途，不将“包邮/新日期/单瓶试用/赠品套装/团购”等非功能词错放入功能栏）
  - `尺码偏好`（服饰/鞋履/内衣填入简洁尺码如 `S`/`XL`，不照抄 SKU 体重区间文案；其余留空 `""`）
  - `用户标签`（3–5 个自然用户画像标签，承载体重、日期敏感、包装/赠品偏好、小批量试用习惯等）

### 2.3 程序确定性拼装（`src/data/task_synthesis.py::assemble_persona`）
- 按 `task_id` 确定性派生 `注册时间`、`注册渠道`、`地区信息`（按领域区分城市池与农资/工业区县池，避免“深圳南山区水产养殖户”类违和）、`行为特征.{日均浏览时长,近7天访问次数,活跃时间段,常用设备}`、`交易特征`、`最后更新时间`，严格输出官方 9 块结构且永不含 `"用户ID"` 或错位嵌套。

---

## 3. 多层验证与双阶段审阅机制

1. **自动静态门禁（`validate_synthesized_task`，V1.1 经试点首轮复核升级）**：
   - Gate 1：GT SHA-256 零篡改 + 9 块 Schema + 禁键检查；
   - Gate 2：真实 `build_initial_messages` 渲染 + `assert_no_evaluator_leakage` + ASIN / 店铺名 / 标题 $\ge 12$ 字照抄检查；
   - Gate 2b（**试点首轮复核新增**）：搜索关键词长度硬上限（`≤ 14` 字）与防 SKU 逐字照抄门禁（禁 `≥ 9` 字目标规格直贴入搜索词）；
   - Gate 3：压缩比 + 非退化拆分检查（Persona 至少承载 1 项被剥离规格或属性）；
   - Gate 4：`classify_goal_option_cue`（含 3 字中文二元组与 `g ↔ kg` 换算等价）线索覆盖 + 属性线索追踪 + 预算一致性检查；
   - Gate 5：治理隔离核查（`verify_governance_isolation`）。
2. **独立 Agent 语义复核（Reviewer Pass）**：
   - 仅查看原始需求、转换后的 `instruction_simple` + 完整 `user_persona`、以及离线对照真值（`goal_attributes`、`goal_options`、同商品竞争 SKU 列表），逐题判定：
     - **语义可解性（`semantic_solvable`）**：不看原指令与真值，正常购物 Agent 能否从 `instruction_simple + user_persona` 合理推断目标品类、属性、预算与全部目标规格？
     - **自然度与过度暗示检查（`naturalness_and_anti_overhint`）**：Persona 是否像真实用户画像而非“把原句直接剪贴成搜索词清单”？
     - **无隐性矛盾与无额外硬约束（`no_contradiction`）**：是否无意引入与原目标/预算冲突的偏好？
   - 任何不通过或有瑕疵的题目必须记录**首次失败原因 → 返工修改 → 复核确认**（完整保存在 `pilot_30_attempts_log.jsonl`）。
3. **本地 CPU 真实环境验证（`scripts/phase2/verify_tasks_cpu_env.py`）**：
   - 使用不修改冻结 `catalog-fine-runtime.json` 的临时 Overlay 文件加载真实 `WebAgentTextEnv(observation_mode="text", if_persona=True)` 与本地 Lucene 索引；
   - 记录实际使用的环境协议、种子、合理用户关键词 BM25 召回排名（Top-20 / Top-150）、真实 `click[asin] → click[options] → click[buy now]` 轨迹与 `get_reward` 返回的完整 8 项指标。
   - **明确边界**：环境验证通过仅代表*环境可解性（Environment Solvability）*，与*语义可解性*分栏汇报。
