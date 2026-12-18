# Phase II — Stage A3.1 首批受控 Teacher 生产与历史锚定筛选总报告

- **阶段标识**：Phase II — Stage A3.1（First Controlled Teacher Production & Historical Anchor Curation）
- **生成日期**：2026-12-18
- **基线提交**：`main@03a0dbd`（Stage A3.1-Prep 完成态，Phase I 冻结合同、Phase II 冻结划分与 Harness V2.2 基线全程未修改）
- **核心边界状态**：已完成 WP-A3.1-1 至 WP-A3.1-4 全部授权工作，**严格停止于 Stage A3.1 Review Gate**；未启用外部付费 API、未新增 GPU 学生 rollout、未启动 A3.2 扩量、未启动 A4a 正式训练、未擅自冻结最终 SFT-V2 训练配比。

---

## 1. 执行摘要

本轮基于经过多轮审阅与加固的 SFT-V2 生产、因果隔离与语义审核工程，在严格遵守 Phase II 数据治理合同（`phase2-task-governance-v2.1`）与 Harness V2.2（`v2.2-v2_default`, `protocol=v2`, `train_seed=1`）的前提下，完成了首批具有正式训练候选价值的数据生产与历史锚定筛选：

| 生产/审核轨道 | 计划/核查规模 | 实际完成与环境验真 | 独立盲审 + 后验最终结果 | 关键工程与质量指标 |
|---|---:|---|---|---|
| **WP-A3.1-1 分叉点复核与前缀重放** | 85 供给池 → 60 正式例 | 85 题逐题复核；冻结 60 例（58 独立题）；**60/60 `verified_exact`**（8.22s） | 0 治理违规；0 与 A2 重叠；拒收 8 合理替代品 + 9 欠定/隐藏/占位 | 精确命中 `40 δ + 20 α`、`A=14/B=18/C=18/G=10` |
| **WP-A3.1-2 独立构型 α 生产** | 20 例 | **20/20 `replay_exact`**，**20/20 `valid_env_exec`**（env 0.871s） | **19/20（95.0%）盲审清洁可用**；1/20（`case_a31_013`）`needs_repair` | 20/20 隔离清洁（0 真实越界读）；单轮有效监督密度 **230.1 tok/turn** |
| **WP-A3.1-2 多步构型 δ（含 10 例 γ）** | 40 例（Batch1 10 + Batch2 30） | **40/40 `completed_env`**，0 基础设施中止；**31/40（77.5%）`r_succ=1.0`** | **27/40（67.5%）`full`** + **4/40（10.0%）`partial`**（合计 **31/40 = 77.5% 可入训**）；**9/40 `diagnostic_only`** | 40/40 隔离清洁；**289/289 轮**全量观测包 SHA-256 验真与 `verified_exact`；0 Harness 干预；0 拒绝提交 |
| **WP-A3.1-3 历史机械 Tier 1 锚定审核** | 70 条（25/20/10/5/10） | **70/70 V2.2 实时重放 `r_succ=1.0`**（4.67s，0 M1/M4，0 价漂） | **57/70（81.4%）`full`** + **13/70（18.6%）`partial`**（掩码 22/346 轮 = 6.36%） | 揭示显著分层语义鸿沟：顺风直达 96.0% full vs 复杂轨迹仅 50.0% full |
| **WP-A3.1-4 一致性复核与 rev2.2 小修** | 14 例二审 + `a2_010` 复核 | 15/15 盲审子代理隔离清洁；14 例独立二审 | 12/14（85.7%）结论与掩码完全一致，**0 例初审漏检**；`a2_delta_case_a2_010` 非破坏性降级为 `needs_repair` | 母库 `master_pool_a3_1.jsonl` 共 **158 条**（含 28 条 δ 派生单步，不计入 α 产量） |
| **WP-A3.1-4 候选训练视图 CPU Dry-Run** | 4 套候选视图 + 3 模板模式 | 真实本地 Qwen3-8B Tokenizer 全部通过（`max_length=32768`, fail-closed） | View 3 默认联合视图：**119 样本 / 119 独立题 / 544 监督轮 / 47,915 监督 Token** | 0 治理违规、0 重复任务/同源、0 超长截断、0 未掩码 `substantive_evidence` |

---

## 2. WP-A3.1-1：85 题供给逐例分叉点复核与 60 例冻结清单

### 2.1 原始 85 题失败池的逐题处置

对 `67` 道 Stage A3.1-Prep 新增独立失败任务 + `18` 道 Stage A1 未用于 A2 试点的独立失败任务（合计 **85** 道任务）逐例核查原始学生轨迹、可见搜索页与详情页，完整账本落盘于 [branch_review_ledger_85.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp1_manifest/branch_review_ledger_85.json)：

| 处置类别 | 任务数 | 占比 | 说明与典型例证 |
|---|---:|---:|---|
| `selected_for_production` | **58** | 68.2% | 产出 60 次正式尝试（含 2 组可控同题 A vs B 对照：`566529515872` 与 `854705120393`） |
| `excluded_reasonable_alternative` | **8** | 9.4% | 非目标商品但当时可见信息合理（含审阅特别点名的 `777403444686` 妇科检查床垫：页面确有 2cm 厚规格且约 90 元） |
| `excluded_placeholder_single_val` | **3** | 3.5% | 畸形单值占位规格导致无法从可见语义自然推导 |
| `excluded_ambiguous_option` | **2** | 2.4% | 规格名称语义高度歧义，学生视角不可区分 |
| `excluded_artifact_option` / `hidden_option` / `underspecified_option` / `ambiguous_long_loop` | **4** | 4.7% | 各 1 题：页面选项构造缺陷、隐藏必选组或欠定规格导致不可解 |
| `skipped_already_in_pilot_rev2_1` | **2** | 2.4% | 已进入旧试点 rev2.1，主动跳过避免重复 |
| `backup_reserve_*`（干净替补池） | **8** | 9.4% | 涵盖 A(1)、C(3)、G(2)、G/Control(1)、通用(1) 8 道合规替补任务（本轮未需动用替补） |
| **合计** | **85** | **100.0%** | **有效可用供给 = 66/85（77.6%）**；17/85（20.0%）因合理替代/欠定/选项缺陷被排除，2/85 已在旧试点 |

### 2.2 冻结 60 例正式清单（Production Manifest）与全量精确重放

冻结清单位于 [production_manifest_60.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp1_manifest/production_manifest_60.json)，前缀精确重放记录位于 [prefix_60_replay_verification.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp1_manifest/prefix_60_replay_verification.json)：

- **精确满足批准配额（60 例 / 58 独立任务）**：
  - `A_list_selection`：δ = 6，α = 8，合计 **14**（100% Prevention）
  - `B_item_verification_recovery`：δ = 16，α = 2，合计 **18**（100% Recovery）
  - `C_pre_purchase_decision`：δ = 8，α = 10，合计 **18**（Prevention = 6，Recovery = 9，Control = 3：`748868546863`、`850970553484`、`911285774084`）
  - `G_query_rewrite`：δ = 10，α = 0，合计 **10**（100% Recovery，实境 Lucene 查询改写）
- **分叉类型分布**：Prevention = **20**（α 13 + δ 7），Recovery = **37**（α 6 + δ 31），Control = **3**（α 1 + δ 2）。
- **来源与任务池分布**：来自 A3.1-Prep 150 题池 **47** 例，来自 A1 剩余 18 题池 **13** 例（E1 10 + E0 3）；非冻结官方 SP 池 **41** 例（68.3%），曾入冻结 SFT 官方 SP 池 **19** 例（31.7%）。
- **治理与前缀重放认证**：`assert_sft_v2_task_ids_allowed` 零违规（0/60）；在本地 V2.2 CPU 实境（`protocol=v2`, `train_seed=1`, `v2.2-v2_default`）上 **60/60 全部 `verified_exact == True`**（耗时 `8.217s`），且全部 60 份 [decision_views/](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/decision_views) 通过白名单字段消毒校验。

---

## 3. WP-A3.1-2：首批 60 例正式订阅 Agent Teacher 生产与隔离审计

### 3.1 分批生产与第一批冒烟门禁

- **Batch 1 冒烟（15 例：`case_a31_001`..`015`，5 α + 10 δ）**：全部通过门禁（[batch1_smoke_acceptance.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/batch1_smoke_acceptance.json)）：15/15 隔离清洁、α 5/5 `replay_exact` & `valid_env_exec`、δ 10/10 `completed_env`（7/10 `r_succ=1.0`）、100% 观测包 SHA-256 验真通过、0 干预、0 拒绝提交。
- **Batch 2 正式生产（45 例：`case_a31_016`..`060`，15 α + 30 δ 分 3 波每波 10 例并行）**：零基础设施中止、零重试、零超配额，全部 60 例一次平稳收官。

### 3.2 因果隔离与完整文件交付核验

依据全部 75 个子代理转录（60 Teacher + 15 Blind Auditor）自动审计结果 [subagent_isolation_and_cost_audit.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/subagent_isolation_and_cost_audit.json)：

- **隔离边界**：严格沿用 `restricted_context_procedural`（不声称 OS 物理隔离）。
- **Teacher 子代理（60/60 隔离清洁）**：
  - 真实越界读取（`real_oob_reads`）= **0**；禁用工具调用 = **0**；异常 CLI 命令 = **0**。
  - 透明记录：在 40 例 δ 的 289 次步进交互中，出现 38 次子代理调用 `read_file` 时将自身 `obs_views` 路径拼写错误（例如目录名漏下划线），均因文件不存在返回 ENOENT（脚本逐一校验 `!Path(p).exists()`），随即正确读取自身观测文件，未触及任何真实外部或隐藏文件。
- **盲审子代理（15/15 隔离清洁）**：全部只读访问 `TEACHER_SEMANTIC_QUALITY_SPEC.md` 与各自唯一指定的消毒盲审批次 JSON，**0 越界读取、0 写工具调用**。
- **完整观测包 SHA-256 交付验真（零跳过）**：
  - 40 例 δ 累计产生 **289 轮** Teacher 步进，**289/289（100%）** `obs_bundle_integrity_verified == True` 且 `resume_replay_verification_status == "verified_exact"`；`duplicate_or_rejected_submissions` = **0**；Harness 干预次数 = **0**。
  - 诚实边界声明：完整文件 SHA-256 回执仅证明子代理接收到的历史 `messages`、`policy_observation_sent` 与 `available_actions` 完整无篡改，不自动等价于语义正确阅读（例如 `case_a31_010`、`case_a31_013`、`case_a31_058` 均在完整文件交付下仍发生了对可见标题/列表信息的漏读，由独立盲审捕获）。

### 3.3 真实环境执行结果（α 20 例与 δ 40 例）

1. **构型 α（20 例）**：
   - `20/20`（100%）严格前缀重放 `replay_exact`、`20/20`（100%）真实 V2.2 环境单步合法执行（[alpha_20_env_verified.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/alpha_runs/alpha_20_env_verified.json)）。
   - 与学生原分支动作对比：**19/20** 进行了实质纠偏（改变了原错误动作），**1/20**（`case_a31_052`，任务 `670076482910`）与学生原动作一致（`click[简约粉【全荞麦壳枕芯】38*60cm丨一只装]`），因为用户显式硬约束要求“粉色荞麦枕”而画像近期词为“茶梗茉莉花枕芯”，Teacher 正确坚持显式硬约束优先而非机械改动作，经盲审确认具高对照监督价值。
2. **构型 δ（40 例，含 10 例 γ）**：
   - 40/40 全部正常终局（`completed_env`），平均步数 `7.23` 步（范围 `2–10` 步），总终局成功率 **`r_succ=1.0` 为 31/40（77.5%）**。
   - 按决策类别拆分：
     - **A 类（列表选品）**：5/6（83.3%）`r_succ=1.0`
     - **B 类（商品验证及错品恢复）**：10/16（62.5%）`r_succ=1.0`
     - **C 类（规格及购前决策）**：**8/8（100.0%）** `r_succ=1.0`
     - **G 类（γ 检索查询改写）**：**8/10（80.0%）** `r_succ=1.0`
   - **9 例终局 `r_succ=0.0` δ 失败机理剖析（全部归档为 `diagnostic_only`，不入训）**：
     - **4 例命中精确目标商品（`r_cat=1.0, r_att=1.0, r_price=1.0`）但 `r_option=0.5`**：
       - `case_a31_053`（`890568348442` 移动电源）：页面要求 `6kWh` 且已选 `3000w-6度电`，另一单值规格组却标为冲突的 `15kwh`，Teacher 合理未强选冲突项（盲审 `full`），但隐藏评估将其计为 `r_option=0.5`（典型“可见规格语义 vs 隐藏评估必选组”冲突案例）。
       - `case_a31_038`（`906610116335` 溯溪鞋）：已选 `绿色`，因页面未显示用户近期搜索 32 码且显式要求 23 码，Teacher 诚实未强选其他尺码（盲审 `full`），终局 `r_option=0.5`。
       - `case_a31_045`（`736503622428` 窗帘）：已选对定制打孔送罗马圈及亚麻黑边款，但单价档位选了 49 元/米（评估期望 60 元/米档位），终局 `r_option=0.5`（盲审 `full`）。
       - `case_a31_048`（`933013001096` 男童皮鞋）：已选 `25码`，但颜色选了 `121-黑色`（非镂空款）且在 T9 标价 78 元超 75 元硬预算时强行下单（盲审亦捕获 T9 因果矛盾）。
     - **5 例购入非目标商品**：其中 `case_a31_002`（`941748400901` 珍珠白米家颈椎按摩器 130 元，盲审 `full`）属高度合理的可见替代品；`case_a31_005`、`015`、`022`、`030` 则在 8–10 步预算附近因检索召回局限或妥协部分约束导致选品偏差。

---

## 4. WP-A3.1-3：70 条历史机械 Tier 1 候选筛选与逐轮语义盲审

从 Stage A1 WP2 的 2,613 条机械 Tier 1（`r_succ=1.0`, 0 M1/M4）资产中，经治理校验、零重叠（与 A3.1 58 题、A2 20 题、rev2.1 试点任务及 `title_cluster_id` 全部零交集）、去重搜/长循环/价漂预滤，按批准分层确定性（`seed=20261218`）均衡抽取 **70 条**（覆盖 9 大品类、3 个历史 Teacher 模型：`gpt-5.6-sol` 29、`grok-4.6` 22、`gpt-6-astra` 19），并在本地 V2.2 实境完成 **70/70 精确重放**（耗时 `4.67s`，保持历史原文 100% 只读），随后由 7 个独立只读盲审子代理逐轮审核。完整账本位于 [hist_70_audit_ledger.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp3_historical_70/hist_70_audit_ledger.json)：

| 互斥分层（WP-A3.1-3） | 候选审核数 | `full` 完整监督 | `partial` 局部掩码 | `full` 通过率 | 有效监督轮 / 总轮数 | 掩码轮数（掩码率） |
|---|---:|---:|---:|---:|---:|---:|
| 顺风直达（`straight_direct`） | 25 | 24 | 1 | **96.0%** | 98 / 100 | 2（2.0%） |
| 有界子页核验（`bounded_subpage`） | 5 | 5 | 0 | **100.0%** | 31 / 31 | 0（0.0%） |
| 多规格（`multi_opt`） | 20 | 16 | 4 | **80.0%** | 95 / 100 | 5（5.0%） |
| 单规格（`single_opt`） | 10 | 7 | 3 | **70.0%** | 37 / 40 | 3（7.5%） |
| 复杂轨迹（多商品 4 + 改写 4 + 翻页 2） | 10 | 5 | 5 | **50.0%** | 63 / 75 | 12（16.0%） |
| **合计** | **70** | **57** | **13** | **81.4%** | **324 / 346** | **22（6.36%）** |

**历史 Tier 1 盲审暴露的五大高频实质缺陷（13 条 partial / 22 个被掩码轮次）**：
1. **画像价格区间升级为硬预算（4 条：`hist_a31_002, 028, 032, 040`）**：用户本次未提预算，历史 Thought 仍称“预算为 1000–5000 元 / 价格也在预算内”（`hist_a31_028` T3 更在标价 8173 元时仅凭标题“券后2999元起”断言“在预算范围内”）。
2. **超前或无依据属性/品牌编造（5 条：`hist_a31_006, 011, 017, 033, 040`）**：搜索页标题未含“透明/粉色/转运”却提前断言，或将“无色素颜心机”误拆为“无色素”（`hist_a31_017`），或虚构“清水”在用户品牌偏好中（`hist_a31_040`）。
3. **与 V2.2 `[规格说明]` 直接冲突的伪强制选规格推理（2 条：`hist_a31_069, 070`）**：旧轨迹在已选 1 个规格后仍断言“根据规则还必须选择规格后才能购买”，与当前 V2.2 注入的“未涉及的页面规格组无需强行选择”形成跨版本语义冲突。
4. **忽略显式安全硬约束直接购买（1 条：`hist_a31_049`）**：进页明确要核验“孕妇可用”，页面无该说明且未查任何子页即直接下单。
5. **上下文/导航事实矛盾（3 条：`hist_a31_002` T5 称返回结果列表却点 `back to search`；`hist_a31_043` T0 在首轮虚构“上一轮关键词过长”；`hist_a31_046` T1–T3 忽略首页精确 15 元首位候选并自相矛盾）。

> **核心方法论验证**：机械重放兼容（70/70 `r_succ=1.0`, 0 M1/M4）绝不等于语义清洁；越复杂的历史轨迹，语义掩码需求越高（50.0% 需要 Turn-Masking），印证了严禁直接全量放行 2,613 条机械 Tier 1 的治理要求。

---

## 5. WP-A3.1-4：双阶段审核、一致性复核、rev2.2 小修、母库与 CPU Dry-Run

### 5.1 60 例新生产 Teacher 双阶段审核总表

完整逐例账本落盘于 [teacher_60_audit_ledger.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp4_audit/teacher_60_audit_ledger.json)：

| 构型与类别 | 正式尝试 | 终局 `r_succ=1.0` | 盲审 `full` | 盲审 `partial` | 盲审 `needs_repair` | 最终 `full` | 最终 `partial`（可入训） | 最终 `needs_repair` | 最终 `diagnostic_only` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **α — A 列表选品** | 8 | N/A | 8 | 0 | 0 | 0\* | **8** | 0 | 0 |
| **α — B 商品验证** | 2 | N/A | 1 | 0 | 1 | 0\* | **1** | **1**（`013`） | 0 |
| **α — C 规格/购前** | 10 | N/A | 10 | 0 | 0 | 0\* | **10** | 0 | 0 |
| **α 小计** | **20** | **20/20 合法执行** | **19 (95.0%)** | **0** | **1 (5.0%)** | **0\*** | **19 (95.0%)** | **1 (5.0%)** | **0** |
| **δ — A 列表选品** | 6 | 5 (83.3%) | 5 | 1 | 0 | **4** | **1**（`028`） | 0 | **1**（`045`） |
| **δ — B 商品验证** | 16 | 10 (62.5%) | 13 | 3 | 0 | **8** | **2**（`010, 058`） | 0 | **6**（`002,015,022,038,048,053`） |
| **δ — C 规格/购前** | 8 | 8 (100.0%) | 8 | 0 | 0 | **8** | **0** | 0 | **0** |
| **δ — G 检索改写（γ）** | 10 | 8 (80.0%) | 8 | 2 | 0 | **7** | **1**（`047`） | 0 | **2**（`005, 030`） |
| **δ 小计** | **40** | **31 (77.5%)** | **34 (85.0%)** | **6 (15.0%)** | **0** | **27 (67.5%)** | **4 (10.0%)** | **0** | **9 (22.5%)** |
| **Teacher 60 合计** | **60** | — | **53 (88.3%)** | **6 (10.0%)** | **1 (1.7%)** | **27** | **23** | **1** | **9** |

\*注：构型 α 的单步 Teacher 轮次在盲审中获 `full_supervision_candidate`（19/20），但在 SFT-V2 母库记录层因前缀学生轮次 `turn_loss_mask=False` 延续 Stage A3.0 约定标注为 `partial_supervision_candidate`，同时在 `audit_record.teacher_step_blind_verdict` 中明确保留其单步盲审结论。

### 5.2 独立分层一致性复核（14 例 = 16.7% Teacher + 4 例历史）

从初审结果中分层抽取 10 例 Teacher（含普通 `full`、`partial` 及争议例 `013`）与 4 例历史轨迹，送交 2 个全新上下文、不可见初审结论的独立复核子代理：
- **总体一致率**：**12 / 14（85.7%）** 达到**案例级结论 + 精确掩码轮次索引 100% 完全一致**（历史 4/4 = 100%，Teacher 8/10 = 80%，含 `013`、`047` [T6, T8]、`058` [T0] 完全重合）。
- **2 例尺度边界差异（均体现初审更严格、零漏检）**：仅 `case_a31_010`（T0）与 `case_a31_028`（T0）初审判为 `partial`（分别掩码 T0 首页漏读与 T0 凭“德国唯宝”外推进口品牌），二审则判为 `full`（记为 `efficiency`）。**初审对二审实质缺陷的漏检率为 0/14（0%）**，母库按 fail-closed 保守策略保留初审的 T0 掩码。

### 5.3 `a2_delta_case_a2_010` 顺手定向复核（非破坏性 rev2.2 修订）

核查原生文件 [delta_case_a2_010_bd2b260f.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a2/delta_sessions/delta_case_a2_010_bd2b260f.json) 确认：
- 商品 `884699670716` 列表标题与详情页仅写 `德国超皇007升级版异质乒乓球拍底板幽灵乾坤007长胶专用球拍全面`，**全文未出现“进口”二字**，且 Teacher 未点击 `description`/`features` 核验。
- 然而 T2–T4（assistant 索引 `[4, 5, 6]`）连续断言“完美契合‘德国进口’”“全面满足德国进口……信息已充分确认”。
- 处置（落盘于 [pilot_rev2_2_amendment.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp4_audit/pilot_rev2_2_amendment.json)，原 A2/A3.0/A3.1-Prep 资产 100% 只读未改）：将 `sftv2_a2_delta_case_a2_010` 的该条 Caveat 从 `style` 升级为 `substantive_evidence`，对 `[4, 5, 6]` 实施掩码（叠加热门已掩码的 T0–T1 `[2, 3]`，有效监督轮归零），整轨由 `partial_supervision_candidate` 降级为 **`needs_repair`**。同期核实 `sftv2_a2_alpha_case_a2_010` 仅严谨表述为“契合德国”并请求 `< prev` 查看，仍保持清洁（未静默替补入 rev2.2，保持 22 → 21 变化透明）。

### 5.4 正式分层母库与 4 套候选训练视图 CPU Dry-Run

- **纯 Stage A3.1 母库** [master_pool_a3_1.jsonl](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/sft_v2_master_pool/master_pool_a3_1.jsonl) 共 **158 条**记录（`100%` 通过 `validate_sft_v2_record(strict_provenance=True)`）：
  - 独立 α：20 条（19 可入训 + 1 `needs_repair`）
  - 多步 δ：40 条（27 `full` + 4 `partial` + 9 `diagnostic_only`）
  - δ 派生单步视图（`derive_single_step_view_from_recovery`）：**28 条**（仅从首 Teacher 轮清洁的 28 条可入训 δ 派生，共享父级 `source_lineage_id`，**严禁与父 δ 同入默认视图，且绝不计入独立 α 产量**）
  - 历史 Tier 1 锚定：70 条（57 `full` + 13 `partial`）
- **合并旧试点 rev2.2 母库** [master_pool_a3_1_plus_pilot_rev2_2.jsonl](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/sft_v2_master_pool/master_pool_a3_1_plus_pilot_rev2_2.jsonl) 供 View 4 可选联合视图独立哈希绑定使用。
- **同题可控对处理**：任务 `854705120393` 拥有 `case_a31_001`（α-A）与 `case_a31_034`（α-B）两个独立分叉点且均盲审清洁；在默认“一题一主样”视图（View 1/3/4）中仅入选 `case_a31_001`，显式延后 `case_a31_034` 并记录于 manifest `same_task_deferred_records`（母库完整保留，杜绝隐式重复加权）。

全部 4 套候选视图使用真实本地 Qwen3-8B Tokenizer（`empty_think_all_turns`, `max_length=32768`, `--fail-on-over-length`, `allow_duplicate_lineage=False`）完成 CPU dry-run，完整汇总位于 [stage_a3_1_dry_run_master_summary.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/dry_runs/stage_a3_1_dry_run_master_summary.json)：

| 指标 | View 1：A3.1 新 Teacher 合格视图 | View 2：历史锚定 70 合格视图 | View 3：A3.1 默认联合视图（推荐基线） | View 4：可选联合（+试点 rev2.2） |
|---|---:|---:|---:|---:|
| **样本数 / 独立任务数 / 独立 Lineage** | 49 / 49 / 49 | 70 / 70 / 70 | **119 / 119 / 119** | **140 / 140 / 140** |
| **重复任务 / 同源冲突 / 超长拒收 / 治理违规** | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | **0 / 0 / 0 / 0** | **0 / 0 / 0 / 0** |
| **`full` / `partial` 样本数** | 27 / 22 | 57 / 13 | **84 / 35** | **93 / 47** |
| **有效监督轮数（Supervised Turns）** | 220 | 324 | **544** | **613** |
| **有效监督 Token（Supervised Tokens）** | 26,202 | 21,713 | **47,915** | **56,589** |
| **总输入 Token（Input Tokens）** | 281,990 | 274,486 | **556,476** | **673,977** |
| **输入 / 监督 Token 比值** | 10.76× | 12.64× | **11.61×** | **11.91×** |
| **Thought / Action / EOS 监督 Token 占比** | 89.43% / 9.73% / 0.84% | 78.79% / 19.72% / 1.49% | **84.61% / 14.26% / 1.14%** | **85.39% / 13.53% / 1.08%** |
| **非冻结 SP / 曾入冻结 SFT 样本数** | 30 / 19 | 0 / 70 | **30 / 89** | **42 / 98** |
| **难度分层（标准单规格 / 多规格 / 单值组）** | 29 / 17 / 3 | 33 / 24 / 13 | **62 / 41 / 16** | **72 / 51 / 17** |
| **来源样本占比（α / δ含γ / 历史 / 试点其他）** | 36.7% / 63.3% / 0% / 0% | 0% / 0% / 100% / 0% | **15.1% / 26.1% / 58.8% / 0%** | **17.9% / 30.0% / 50.0% / 2.1%** |
| **有效监督 Token 占比（α / δ含γ / 历史 / 试点其他）** | 15.8% / 84.2% / 0% / 0% | 0% / 0% / 100% / 0% | **8.64% / 46.04% / 45.32% / 0%** | **9.41% / 50.11% / 38.37% / 2.12%** |
| **未解决 `substantive_evidence` 缺陷数** | 0（5 已掩码） | 0（15 已掩码） | **0（20 已掩码）** | **0（23 已掩码）** |

- **三模板兼容验证（View 3）**：除 `empty_think_all_turns`（输入 556,476 / 监督 47,915）外，`no_think`（输入 553,828 / 监督 47,915 / 0 超长）与 `eval_policy_last_turn_only`（输入 554,288 / 监督 47,915 / 0 超长）全部一次通过。

---

## 6. 核心研究问题逐项证据回答（对应任务书 §5 Q1–Q13）

1. **Q1：现有 85 道独立失败任务是否足够支撑这次正式生产？有多少候选被拒绝或调整？**
   - **足够支撑本轮 60 例且仍有 8 题合规余量**。逐题核查后，85 题中 `58` 题入选（产出 60 例）、`8` 题保留为合规替补（总合格供给 `66/85 = 77.6%`）；**17 题（20.0%）因语义不可用被拒绝**（8 题为学生合理替代品含 `777403444686`、3 题占位单值规格、2 题高度歧义选项、4 题缺陷/隐藏/欠定选项），另有 `2` 题因已在旧试点跳过。对于多道机械定位于 `buy now` 前的 C 类候选，核查后前移至真实规格选择错误发生点（6 例改为 Prevention）。若未来 A3.2 需大规模扩量（如再产 150+ 独立题），则现有仅剩 8 道余量不够，届时需补充新的合法训练任务学生探针。
2. **Q2：A/B/C/G 实际生产覆盖如何？与原目标配额有什么差异？**
   - **60 例尝试 100% 精确命中原目标配额**（零跨类调整）：A=14（δ6+α8）、B=18（δ16+α2）、C=18（δ8+α10）、G=10（δ10+α0）。
   - **最终合格入训产出（View 1，49 独立题）**：A=13（δ5+α8，92.9%）、B=10（δ10+α0*，注：α-B 1 例 `needs_repair`，另 1 例 `034` 与 `001` 同题暂延后；δ-B 10/16 = 62.5%）、C=18（δ8+α10，**100.0%**）、G=8（δ8，80.0%）。B 类因“进入错误商品后需跨商品/多轮恢复且部分题含隐藏规格陷阱”，通过率显著低于 A/C/G。
3. **Q3：Prevention、Recovery、Control 三种状态实际覆盖如何？**
   - 60 例生产清单中：Prevention = **20**（33.3%）、Recovery = **37**（61.7%）、Control = **3**（5.0%）。
   - 最终 View 1 合格分布（49 独立题）：Prevention = **19**（38.8%）、Recovery = **27**（55.1%）、Control = **3**（6.1%，100% 通过），再叠加 70 条历史锚定（含 25 条顺风直达 + 20 多规格 + 10 单规格 + 5 有界子页核验），形成对直接收束与纠偏恢复的均衡覆盖。
4. **Q4：α 与 δ 的正式生产完成率、真实环境执行情况及最终审核通过率是什么？**
   - **构型 α（20 例）**：完成率 **100%**（20/20），精确重放与真实环境单步合法执行 **100%**（20/20），最终语义盲审通过率 **95.0%（19/20）**（1 例 `case_a31_013` 因误判首页已有卧式候选被 `needs_repair`）。
   - **构型 δ（40 例）**：完成率与环境正常终局 **100%**（40/40，0 基础设施中止，0 Harness 干预），终局 `r_succ=1.0` 为 **77.5%（31/40）**，最终语义准入总可用率 **77.5%（31/40 = 27 full + 4 partial）**，9/40（22.5%）归入 `diagnostic_only`。
5. **Q5：δ 的终局成功率和完整监督通过率之间存在多大差距？**
   - 差距为 **10.0 个百分点**（终局 `r_succ=1.0` **77.5% [31/40]** vs 完整监督 `full_supervision_candidate` **67.5% [27/40]**）。
   - 恰好 **4 条** `r_succ=1.0` 轨迹（`case_a31_010` T0、`028` T0、`047` T6/T8、`058` T0）被盲审捕获实质证据缺陷并经 Turn-Masking 降为 `partial`（共掩码 5 轮）。反之，9 条 `r_succ=0.0` 轨迹中有 7 条在纯盲审下为 `full`（如 `053` 因页面冲突单值 `15kwh` 组合理拒选、`002` 选到高匹配替代品），表明**终局奖励既不能保证过程零瑕疵，也包含少量评估器隐藏规格/合理替代品噪声**。
6. **Q6：G 类改写是否实际改善了检索行为，并形成合理恢复闭环？**
   - **是，形成高质量真实 Lucene 检索改写闭环**。10/10 全部真实执行 `click[back to search] → search[rewritten_query]` 状态转移（无假单步捷径），**8/10（80.0%）终局 `r_succ=1.0`**，其中 **7/10 `full` + 1/10 `partial`**（`case_a31_047`）。核心有效改写模式包括：（a）剔除污染 BM25 的价格词（`120元`、`90元以内`、`350-400` 等，6/10 例）；（b）去除过窄软偏好品牌与错别字（`美的`、`共同堂`、`隅田川`）；（c）补充画像近期搜索的高区分度实体属性词（如 `016, 019, 044, 059`）。仅 2 例未达 `r_succ=1.0`（`005` 过宽泛搜 `手机支架`、`030` 陷入第三方多 SKU 混淆页）。
7. **Q7：Teacher 的主要语义失败机制是什么？有哪些新发现？**
   - **已几乎消除旧阶段高频缺陷**：价格认识论过度断言在 60 例中仅出现 1 例末端失败预算妥协（`case_a31_048` T9），元任务泄漏（如“步数充裕”）为 **0/60**，无依据将画像价位升格为硬预算为 **0/60**。
   - **新发现的三大主要问题**：
     1. **长搜索列表/标题的局部漏读（3 例：`case_a31_010` T0、`013` T0、`058` T0）**：即使观测文件 100% 完整交付，Teacher 仍会在 20 条商品列表或长标题中漏看已存在的候选（如 `566529515872`）或标题已有词（如“遮瑕”），据此给出失实排除理由。
     2. **子页查证无果后的形态/属性滑坡断言（3 例：`case_a31_028` T0 凭“德国唯宝”外推进口、`030` 第三方店断言原装、`047` T6/T8 查空子页后仍直接断言“咖啡液”）**：当 `features` 为空、`description` 仅复述标题时，偶发放弃认知保留。
     3. **过度保守的“空 Features + 复述 Description”双子页核验开销（`efficiency` caveat 达 27/60 例，占 δ 约 60%）**：尽管不构成事实错误，但平均为 δ 轨迹增加 2–4 步无增量核验轮次，未来 SFT 应注意与历史直达样本平衡，避免学生学出机械必查空子页的拖沓行为。
8. **Q8：历史 Tier 1 中，不同分层的机械兼容与语义准入差距表现如何？**
   - 在 70 条 100% 机械兼容（V2.2 `r_succ=1.0`, 0 M1/M4）样本中，整体 `full` 率为 **81.4%（57/70）**，呈现出陡峭的复杂度梯度：**顺风直达 96.0%（24/25）**、有界子页 100%（5/5）、**多规格 80.0%（16/20）**、**单规格 70.0%（7/10）**、**复杂轨迹仅 50.0%（5/10，16.0% 轮次须掩码）**。这表明历史高价值复杂轨迹虽值得复用，但绝不可跳过逐轮语义审阅与 Turn-Masking。
9. **Q9：独立 α 的实际监督价值与 Token 密度如何？它主要补充哪些 δ 不易覆盖的能力？**
   - **高通过率、极高有效监督密度**：α 通过率 95.0%（19/20），且 **单轮有效监督 Token 密度高达 `230.1 tok/turn`**（View 1 中 18 轮即贡献 4,141 监督 Token），是 δ（`109.2 tok/turn`）的 **2.1 倍**、历史锚定（`67.0 tok/turn`）的 **3.4 倍**。
   - **独特补充能力**：δ 的 Token 约半数分布在进入详情后的常规导航/核验/收束轮，而独立 α 将 100% 梯度精准聚焦于高杠杆单步分叉点——尤其是 **A 类列表首屏精准选品（8 例）** 与 **C 类多规格价跳/显式约束优先（10 例，含 `052` 显式 vs 画像冲突正确坚持原动作对照）**，且单步制作成本极低（均值 `34.0s/例` vs δ `136.3s/例`，快 4 倍）。
10. **Q10：目前联合候选数据在有效监督 Token 层面的构成如何？是否存在顺风或恢复数据过度主导的问题？**
    - **View 3（119 样本 / 47,915 监督 Token）构成相当均衡，未出现单一类型过度主导**：
      - 新生产 Teacher（49 样本 = 41.2%）贡献 **54.68%** 有效监督 Token（δ 常规 `33.88%` + γ 改写 `12.16%` + 独立 α `8.64%`）；
      - 历史 Tier 1 锚定（70 样本 = 58.8%）贡献 **45.32%** 有效监督 Token（其中 25 条顺风直达约占历史 Token ~30%，即约占全局 ~13–14%，远非顺风主导）。
    - **View 4（140 样本 / 56,589 监督 Token）**：新 Teacher + 试点恢复合计占 **59.52%** Token（含 δ 50.11% + α 9.41%），历史锚定占 **38.37%**，学生自恢复占 **2.12%**。
    - **需关注的结构性风险**：（a）View 3 中 δ 有 ~60% 含保守双子页核验 `efficiency` caveat，在 A4a 训练后需在 Dev-SP-256 上观察平均步数是否被拉长；（b）Thought 占比 `84.6%`（Action `14.3%`），符合推理型 SFT 预期，但需监控过长 Thought 对推理延迟的影响。
11. **Q11：当前订阅 Agent 在正式生产规模下的稳定性、吞吐和实际限制如何？是否出现足以改变暂不使用外部 API 决定的证据？**
    - **稳定性极高，当前规模下无须改用外部付费 API**。本轮共调度 **75 个独立子代理**（60 Teacher + 15 Blind Auditor），**75/75（100%）成功完成，0 速率限制报错、0 超时失败、0 基础设施重试**。10 路并行下，60 例正式 Teacher 生产总墙钟跨度仅 **16.45 分钟（987s）**，130 轨 + 14 复核的全量独立盲审墙钟跨度仅 **16.97 分钟（1,018s）**，端到端吞吐约 **3.6 例 Teacher/分钟**（含全量观测文件 SHA-256 校验与精确重放）。
    - **实际限制**：主要体现在（1）单并发波次建议控制在 10 路左右以维持本地单线程 Flask/Lucene 服务低延迟；（2）长批次仍需主会话按波次编排与汇总。**结论**：在 60–200 例级受控高质量生产规模下，尚未出现需要改变“暂不启用外部付费 API”决定的瓶颈证据；仅若未来需要千例级批量生产或跨模型异构 Teacher 多样性时，再行评估外部 API。
12. **Q12：首批生产完成后，是否已经具备开展 A4a 小规模受控训练的候选数据基础？还缺少什么？**
    - **已基本具备开展 A4a 小规模受控诊断性训练的数据与工程基础**。View 3（119 独立题 / 47,915 监督 Token）与 View 4（140 独立题 / 56,589 监督 Token）在覆盖度（A/B/C/G + Prevention/Recovery/Control + 历史锚定）、语义纯净度（0 未掩码实质缺陷、85.7% 独立二审一致且零漏检）及工程预检（0 治理违规、0 重复同源、三模板全通过）上均已就绪。
    - **仍缺少/待负责人裁决的事项**：（1）正式冻结 A4a 使用 View 3 还是 View 4（及是否需要剔除或降权部分含 4 步空子页核验的 δ 样本以防拉长步数）；（2）确定 A4a 初始化方式（`base_fresh_lora` 从 E0 重训 vs `continue_from_e1` 增量续训）与超参（epoch、lr）；（3）远程 GPU 训练资源与评测预算授权。
13. **Q13：是否建议先做 A4a 再进入 A3.2？下一阶段最需要通过实验确定哪些问题？**
    - **强烈建议先开展小规模受控 A4a，再决定 A3.2 的扩量方向与配比**（不建议盲目先扩量 A3.2）。原因有二：其一，现有 85 失败题供给池仅余 8 道替补，若直接扩量 A3.2 需先做新一轮 GPU 学生 rollout 才有新题源；其二，当前数据首次引入了 Turn-Masking、独立 α 单步高密度补丁、γ 检索改写以及含较多有界子页核验的 δ 轨迹，**唯有通过一次低成本的 A4a 受控训练 + Dev-SP-256（V2.2）评测，才能用真实闭环反馈回答**：
      1. `~119–140` 条高纯度 SFT-V2 数据（配合 `base_fresh_lora` 或 `continue_from_e1`）对 E1 现有核心失败模式（首屏误选、错品滞留、多规格漏选、价格跳变误判、查询含价噪声）的实际改善幅度；
      2. δ 中较普遍的双子页核验（`features`/`description`）是否会显著增加推理步数或触发反效果，从而指导 A3.2 是否需要在 Teacher prompt/审核标准中收紧空子页核验；
      3. 独立 α（高密度单步）与 δ（多步恢复）及历史锚定（45% Token）的边际收益对比，以及 B 类错品恢复是否需要定向补强供给。

---

## 7. 生产成本与资源独立统计（对应任务书 §6）

所有时间与 Token 指标均直接来自本机运行日志及子代理 `transcript.jsonl` 客观记录（**绝不虚构任何不可观测的订阅计费或隐含额度**）：

| 阶段 / 资源维度 | 墙钟耗时（Wall-Clock） | 累计子代理耗时 | 环境工具调用耗时 | 并发度 / 异常重试 | 可观测转录 Token（input / cache_read / output） |
|---|---:|---:|---:|---|---|
| **WP-A3.1-1 前缀复核与 60 例 CPU 重放** | `8.22s`（脚本重放） | — | `8.22s` | 单进程；0 异常 | — |
| **WP-A3.1-2 Teacher 生产（20 α + 40 δ）** | **987.0s（16.45 min）** | **6,131.0s（102.2 min）**<br>（α 679s；δ 5,452s） | **29.03s**<br>（α 0.87s；δ 前缀 1.69s + 步进 26.47s） | α 5–15 并发；δ 10 路/波；**0 异常 / 0 重试** | `2,839,609` / `16,369,681` / `514,734` |
| **WP-A3.1-3 历史 70 例筛选与 V2.2 重放** | `4.67s`（重放） | — | `4.67s` | 单进程；0 异常 | — |
| **WP-A3.1-3/4 全量盲审 + 14 例二审（15 子代理）** | **1,018.0s（16.97 min）** | **3,392.0s（56.5 min）** | 0s（纯只读文件） | 7 路（历史）+ 2 路（α）+ 4 路（δ）+ 2 路（二审）；**0 异常** | `2,068,582` / `1,831,924` / `532,813` |
| **WP-A3.1-4 母库构建 + 6 次 Qwen3 CPU Dry-Run** | `10.28s` | — | 0s（纯 CPU 分词） | 单进程；0 异常 | — |
| **人工操作次数 / 付费外部 API / 本地 GPU** | 人工干预 **0 次** | 付费 API **\$0（未使用）** | 本地/远程 GPU **0s（未使用）** | 订阅额度未触发任何限流 | — |

---

## 8. 后续决策备忘录（Stage A3.1 Review Gate → A4a / A3.2）

请项目负责人与讨论助手在 Review Gate 裁决以下 4 项开放问题：

1. **下一阶段顺序**：批准优先执行 **Stage A4a 小规模受控训练 + Dev-SP-256 评测**（推荐），还是先扩量 A3.2？
2. **A4a 候选视图选择**：采用 **View 3（119 样本 / 47,915 监督 Token，纯 Stage A3.1 统一 V2.2 全量文件交付标准）** 还是 **View 4（140 样本 / 56,589 监督 Token，叠加 rev2.2 去重旧试点）**？以及是否对含 4 步空子页核验的 δ 轨迹保持原样先测基线，或在训练前做敏感性对照？
3. **A4a 初始化策略**：首轮受控对照建议采用 `continue_from_e1`（低 lr 轻量适应，验证纠偏增量且保留 E1 基础能力）还是同步跑 `base_fresh_lora`（排除历史 V1 分布惯性，但 119–140 样本量偏小）？
4. **若后续启动 A3.2**：是否对 Teacher prompt 增加“若标题与规格已充分确认显式需求则无需机械点击空子页”的温和效率提示，并补充新一轮合法训练任务 E1 探针以扩充 B 类恢复与 Control 供给？

---

## 9. 关键资产索引

- 目录总览：[experiments/phase2/stage_a3_1/README.md](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/README.md)
- 85 题分叉点复核账本：[branch_review_ledger_85.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp1_manifest/branch_review_ledger_85.json)
- 60 例冻结生产清单：[production_manifest_60.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp1_manifest/production_manifest_60.json)
- 60 例前缀精确重放证明：[prefix_60_replay_verification.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp1_manifest/prefix_60_replay_verification.json)
- 75 子代理隔离与成本审计：[subagent_isolation_and_cost_audit.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/subagent_isolation_and_cost_audit.json)
- 60 例 Teacher 双阶段审核账本：[teacher_60_audit_ledger.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp4_audit/teacher_60_audit_ledger.json)
- 70 条历史 Tier 1 审核账本：[hist_70_audit_ledger.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp3_historical_70/hist_70_audit_ledger.json)
- `a2_delta_case_a2_010` rev2.2 修订记录：[pilot_rev2_2_amendment.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/wp4_audit/pilot_rev2_2_amendment.json)
- Stage A3.1 正式母库（158 条）：[master_pool_a3_1.jsonl](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/sft_v2_master_pool/master_pool_a3_1.jsonl)
- 4 套候选视图 Dry-Run 总表：[stage_a3_1_dry_run_master_summary.json](file:///Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL/experiments/phase2/stage_a3_1/dry_runs/stage_a3_1_dry_run_master_summary.json)
