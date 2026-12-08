# Phase II `single → single_persona` 正式任务生产规范（V2 · Dev-SP-256 扩产版）

- **规范版本**：`phase2-sp-synthesis-v2`
- **适用范围**：Stage 0B 正式 `Dev-SP-256`（及后续同管线扩展任务）
- **修订依据**：基于 WP1 全量官方 `TRAIN-SP`（3,323 题）数据画像（`experiments/phase2/train_sp_profile/OFFICIAL_TRAIN_SP_DATA_PROFILE.md`）与 Pilot-30 人工审阅复核结论（15 项线索全部代码核实）。
- **核心理念**：**需求无损保真（Zero Semantic Drift） × 严禁无源答案注入（Zero Reverse-Engineered Shortcuts） × 自然平衡分配（Balanced Split） × 双视角独立语义复核（Fidelity + Blind Solvability）**。

---

## 1. 不可逾越的五条红线

1. **评分真值逐字节不可变（Immutable Ground Truth）**：
   - `asin`、`tag`、`domain_zh`、`category`、`title`、`shop_name`、`pricing`、`attribute`、`customization_options`、`instructions[0].instruction`、`instructions[0].attributes`、`instructions[0].instruction_options` 保持逐字节一致，由 `ground_truth_fingerprint()`（SHA-256）强校验。
2. **区分“无损语义转换”与“Task Repair”——严禁静默修题**：
   - 本流水线只做**无损语义拆分**，不做 Task Repair。
   - 若源任务的 `original_instruction` 本身与评分真值存在**实质矛盾**（如原需求“25片”而真值“20片”、原需求“全套”而真值“单本”）、**不可解欠定**（如多选项组 `套餐一/二/三` 在原指令完全未提）、**严重类目错标**（如连衣裙标为溜冰鞋）或**乱码损坏**（如 `??`），一律**标记原因、拒绝并从替补池更换合规源任务**，绝不篡改用户需求以迁就答案。
3. **严禁根据目标商品反向注入原指令未提及的新增条件**：
   - 生成端输入**显式屏蔽 `asin`、`title`、`shop_name`**，仅提供 `domain_zh`、`category`、`pricing`（区间）、`original_instruction`、`goal_attributes`、`goal_options` 以及各规格组是否为**页面唯一选项（`single_valid_option`）**的标记（及竞争选项概览用于防歧义检查）。
   - **禁止**从商品标题/店铺名/SKU 名称中反向抽取原指令未提及的具体品牌（如 P30 的 `CPB`、P26 的 `ZIPPO`、P05 的 `蓝魄`）、型号（P18 的 `Power 1000`）、参数（P27 的 `CCD/4K`、P05 的 `56度/700ml`）或色号（如 Stage 0A 旧 `FS-02` 的 `礁岩灰`）写入 `instruction_simple` 或 `user_persona`。
   - 仅当 `original_instruction` 本身明确提出品牌/型号/规格时，才允许将其保留或迁移进对应画像字段（此时 `品牌偏好` 可设为 `"高"`；若原指令未要求特定品牌，则仅填写 1–3 个常见品类背景品牌并设为 `"中"` 或 `"低"`，不针对目标品牌作捷径提示）。
4. **真实渲染后 Policy 输入零泄漏**：
   - 全部任务必须通过 `rollout.prompt.build_initial_messages` + `sanitize_persona` + `assert_no_evaluator_leakage` 检验；永不生成 `"用户ID"`、`$schema`、`__reasoning__` 及任何 evaluator-only 键；永不出现目标 `asin`、未提及的 `shop_name` 或 `≥ 12` 字无源标题照抄。
5. **严格治理隔离**：
   - 全部 256 道正式 Dev 均使用**全新的** `Rem-TRAIN-single` 源任务（不复用 Pilot-30，Pilot-30 保留作独立回归资产）；零 `TEST` / `Fresh Holdout` / `Hard-Slice` / 历史训练接触；任何与正式 Dev 处于同一标题近重复簇的未分配 `Rem-TRAIN-single` 兄弟任务必须连带隔离。

---

## 2. 指令与 Persona 的信息分配原则（基于 WP1 实证校准）

1. **平衡分配，拒绝过度剥离（校准 Pilot-30 `76.7%` → 官方参考 `~38.8%`）**：
   - 官方 `TRAIN-SP` 中约 `38.8%` 目标规格仅由 Persona 承载，`51.5%` 任务将全部规格留在 `instruction_simple` 而由 Persona 承载 `goal_attributes`（`93.95%` 任务有仅画像属性）。
   - **V2 目标**：每道题必须确保 Persona 至少承载 1 项从原指令剥离的**核心约束**（可以是关键规格、也可以是核心属性/场景/人群/材质/风格），整体 `persona_only` 目标规格比例自然落在 **35%–55%** 区间，不再机械强迫把所有规格从 `instruction_simple` 搬空。
2. **页面唯一规格（`single_valid_option`）免编造原则**：
   - 若某 `goal_option` 属于页面唯一可选组（如 `颜色分类: ["浅米色"]`、`尺码: ["均码"]`、`高度: ["3-5cm"]`、`尺寸: ["其他长方形尺寸"]`）且 `original_instruction` 未提及，**禁止**为了凑词而在 Persona 中强行编造对应的颜色/尺码/尺寸偏好。
   - 自动门禁允许 `page_unique_only` 直接通过；若原指令本身提到了该属性（如“白色”），正常保留或迁移即可，但不得引入与原指令冲突的数值（如 P11 `57×35×6cm` 与 `3-5cm` 冲突）。
3. **一次性硬约束留 `instruction_simple`，长期稳定特征进 `user_persona`**：
   - **留在 `instruction_simple`**：核心品类、预算（完整保留原预算约束，不丢不改）、**一次性购买数量/件数/包装量**（如 `2.5公斤`、`先买一瓶`、`10袋装`、`4罐`、`单包24贴囤12包`）、**非穿戴类一次性精确尺寸**（如 `57×35×6cm`、`宽1.5米高2.7米`）、**一次性发货/交易条件**（如 `快速发货`、`包邮`、`预付定金`、`现货`）。
   - **适合放入 `user_persona`**：长期身体/人群特征（性别、年龄段、穿戴类 `尺码偏好` 如鞋码/上衣/裤子/裙装/内衣）、长期审美与风格（`风格`、`颜色`）、常购成分/材质/功能诉求（`材质`、`功能`）、明确指定的品牌（`品牌偏好`）以及近期调研意图（`最近14天搜索关键词`）。
   - **严禁**将一次性购买数量或交易方式改写为长期 `用户标签`（如“习惯先买单瓶试用”“习惯按10袋装批量备货”）。
4. **放宽过度僵化的形式启发式，保护需求完整性**：
   - `instruction_simple`：自然口语中文，推荐 **18–45 字**，压缩比推荐 `0.22–0.75`（硬上限 `0.85`），严禁为凑短而砍掉必要条件（如 P15 丢失 `50g` 和 `快速发货`）。
   - `最近14天搜索关键词`：2–3 条自然口语检索词，推荐 **6–16 字**（硬上限 **20 字**，放宽 Spec V1 的 `≤ 14` 字限制以匹配官方均长 `12.2` / P90 `17` 字），保留**反 SKU 逐字照抄（禁 `≥ 9` 字非原指令 SKU 串直贴）**与**反 SEO 堆词**。
   - `用户标签`：3–5 个**简洁长期画像短词**（推荐 **4–8 字/条**，对齐官方均值 `5.74` 字，如 `日式家居爱好者`、`运动防护关注者`、`中端消费群体`），不把长句购物要求塞进标签。
   - `尺码偏好`：仅当原指令明确涉及鞋服/内衣穿戴尺码且非页面唯一 `均码` 时填入简洁尺码；其余留空 `""`。
   - `颜色`：无颜色意义品类允许留空 `[]`，不硬凑。
   - `功能`：仅放真实产品功能/用途，不放“包邮/现货/单瓶装/赠品”等非功能词。

---

## 3. 混合生产流水线与双视角独立语义审核

### 3.1 源任务预筛（Pre-Screening）
在生成前对预留 256 主候选 + 64 分层替补执行自动 + 语义预筛：
- 自动标记：`??` 乱码、疑似未提及的通用套餐/版本规格（`套餐一/二/三`）、疑似类目-标题语义错配、预算缺失/异常、单值规格组清单。
- 凡确认为**上游不可无损转换的源任务**（需求与真值矛盾、真实欠定、严重类目错标、乱码），记录精确剔除原因，**从同领域/同多规格层的替补池无偏替换**，确保正式进入生成的 256 道源任务干净合规。

### 3.2 生成与确定性组装
- 使用 5 条经审计洁净官方 Few-shot（`experiments/phase2/dev_sp_256/few_shot_examples_v2.json`，已替换含官方色号注入缺陷的旧 `FS-02`）。
- 订阅 Agent 分批生成紧凑语义核心（`instruction_simple`、`split_rationale`、`semantic_persona`、`source_issue_flag`）；若生成阶段发现源任务本身存在隐藏语义矛盾，允许直接上报 `source_issue_flag` 触发替补更换，而非强行编造。
- 程序 `assemble_persona()` 确定性组装官方 9 块 Persona（按领域区分城市池与农资/工业区县池，永久无 `"用户ID"` 与嵌套错位）。

### 3.3 自动门禁（Spec V2）
- **Gate 1**：GT SHA-256 零篡改 + 9 块 Schema + 禁键检查；
- **Gate 2**：真实 `build_initial_messages` 渲染 + `assert_no_evaluator_leakage` + ASIN/店铺名/标题 `≥ 12` 字照抄检查 + **无源高偏好品牌注入告警**；
- **Gate 2b**：搜索关键词硬上限 `≤ 20` 字（`> 16` 告警）+ SKU `≥ 9` 字逐字照抄拦截 + **一次性数量词误入 `用户标签` 告警**；
- **Gate 3**：非退化拆分检查（压缩比 `≤ 0.85`、Persona 至少承载 1 项剥离的规格或属性）；
- **Gate 4**：统一正交线索覆盖检查（修正嵌套 `尺码偏好` 路径；允许 `page_unique_only` 无需文本线索；仅当非唯一规格既不在指令也不在画像时触发 `underspecified_warning` 交由语义审核裁定）+ **预算 V2 显式状态校验（`verified_consistent / mismatch / unparsed_* / no_budget_in_orig`）**；
- **Gate 5**：治理隔离核查（零 `TEST/Holdout/Hard/Pilot` 冲突）。

### 3.4 双视角独立语义复核（覆盖全部 256 题）
由独立复核子 Agent（不复用生成上下文）执行两套互补审核，并完整落盘审核记录与返工日志：
1. **Perspective A · Fidelity Review（保真与反无源注入审核）**：
   - 输入：`original_instruction`、`instruction_simple`、`user_persona`、`goal_attributes`、`goal_options`、`single_valid_options`、`title`（仅离线审计用，检查是否偷渡未提及品牌/型号/参数）。
   - 核查项：
     * `demand_fidelity`（原始必要约束是否完整无损？有无静默改需求/Task Repair？）
     * `no_answer_driven_injection`（是否从标题/答案反向注入原指令未提及的品牌、型号、色号或参数？）
     * `oneoff_vs_longterm_placement`（一次性数量/尺寸/发货条件是否合理留在 `instruction_simple`，未强写进长期 `用户标签`？）
     * `page_unique_handling`（单值规格组是否避免无中生有或产生冲突？）
2. **Perspective B · Blind Solvability Review（盲解可解性审核）**：
   - 输入：**仅提供政策可见的 `instruction_simple` + `user_persona`** + 商品各规格组的**无标注可选列表（隐藏哪个是答案！）**。
   - 步骤：复核者先仅凭可见信息提取“用户想买什么、预算多少、每个规格组应选哪一项及理由”，再由程序/复核对照真实 `goal_options` 与 `goal_attributes` 判定：
     * `blind_option_match`（盲解选出的规格是否命中真实 `goal_options`？页面唯一组自动计为页面可确定）；
     * `blind_solvable`（正常 Agent 是否确实能从可见输入唯一、合理地推导出购买目标与规格，而无需猜谜或靠捷径？）。
3. **返工与替补闭环**：
   - 任一视角判定 `fail` 或高风险缺陷 → 记录首轮失败原因 → 属于**生成问题**则针对性返工并重新走完自动门禁 + 双视角复核；属于**源任务本身缺陷**则拒绝源任务并从替补池补充新题重走全流程。

### 3.5 本地 CPU 真实环境与双口径检索验证
- 在本地 CPU `WebAgentTextEnv(observation_mode="text", if_persona=True)` + Lucene 精确分词协议下，逐题验证：
  1. 加载通过与渲染零泄漏；
  2. **双口径检索记录**：并列记录 3 种无目标先验盲搜策略（`blind_inst_simple`、`blind_kw0`、`blind_inst_plus_kw0`）与 Oracle 多可见词最优召回排名；若需兜底查询，据实记录 `used_fallback_query=True`，绝不伪装；
  3. 真实 `click[asin] → click[options] → click[buy now]` + `get_reward` 8 项指标 `r_succ == 1.0`（环境可解性，与语义可解性分栏汇报）。

---

## 4. Spec V2.1 Closeout 修订补遗（Stage 0B 收口生效）

基于 Stage 0B 正式审阅与全量单值规格组复核，在保持 Spec V2 总体框架不变的前提下，新增以下三条强制工程与审核准则：

1. **页面唯一规格（`single_valid_option`）≠ 语义正确**：
   - 页面唯一性仅能解决动作选择问题，**不能**自动证明商品满足用户需求。
   - 用户未提及某规格且页面仅有 1 个合理默认/常规占位值（如 `官方标配`、`均码`、`其他`、`默认`）时，允许免编造直接接受。
   - 一旦页面唯一规格与用户明确约束发生数值、尺寸、容量或功能冲突（典型如 `16-17CM vs 12-14cm`、`5-6cm vs 8-10cm`、`60x40x10cm vs 6/8cm` 或损坏占位符 `0mAh vs 2.0度电`），**严禁**仅凭 `page_unique`、Oracle 满分或评分真值放行，一律标记为源任务缺陷并从干净替补池更换来源，绝不修改用户需求迁就真值。若主张某单值项属合理占位语义，必须有可见商品信息支撑，禁止根据已知真值反向解释。
2. **严格无真值（GT-Free）独立盲解审核协议与作用域边界**：
   - `build_blind_review_input()` 在实现上**永久隔离真值**：绝不读取 `goal_options`、`goal_attributes`、`original_instruction`、`title` 或 `shop_name`；所有规格组完整保留 **100% 可选项**（仅以 `task_id` 哈希确定性打乱；超过单页上限时通过 `option_groups_paged` 完整分页呈现），彻底废除长列表 GT-aware 保留采样。
   - 盲审输出强制支持五类显式裁定：`unique_match`、`multiple_plausible_options`、`insufficient_info`、`spec_conflict`、`underspecified`，并显式输出 `single_val_conflict_detected` 布尔标志。
   - 真实答案比对必须通过独立后置程序 `compare_blind_judgment_to_gt()` 在盲审输出冻结之后执行。
   - **作用域声明**：单商品页盲审只证明“可见指令与 Persona 在该目标商品的规格结构上支持合理、无冲突、无明显歧义的规格选择”，**不等价于**全商品库（23,421 件商品）范围内的全局唯一商品证明。
3. **短 Token 边界感知线索统计（`_token_matches_text`）**：
   - `classify_goal_option_cue()` 与画像统计统一采用边界感知匹配：纯数字 token 使用数字边界 `(?<![0-9])...(?![0-9])`（允许 `110` 匹配 `110cm`/`110码`，禁止 `25` 误命中 `2025`、`100` 误命中 `1000`）；含 ASCII 字母的短 token 使用字母数字边界 `(?<![a-z0-9])...(?![a-z0-9])`（消除 `'S'` 误命中 `'COS服'`、`'L'` 误命中 `'30ml'/'XL'`、`'M'` 误命中 `'10cm'`）。
   - 同时显式声明：基于词面规则的线索分类仍为启发式统计指标（例如 `1.2米` vs `120CM` 单位换算不会被字面命中），任务可解性的最终裁定始终以严格 GT-Free 语义盲审与真实 CPU 环境验证为准。
