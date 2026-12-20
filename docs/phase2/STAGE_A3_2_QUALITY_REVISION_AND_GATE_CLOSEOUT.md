# Stage A3.2 有限质量修订、统计口径修正与 Review Gate 正式关闭报告

- **修订日期**：2026-12-20 CST (+08:00)
- **前置基线**：`Shopping-Agent-RL@653ab5ba9116163d0e3271432621433672035ae6`（Stage A3.2 原生母库与审计证据全量只读保留，零破坏性改写）
- **机器可读变更索引**：[`experiments/phase2/stage_a4b/a3_2_revision/stage_a3_2_quality_revision_ledger.json`](../../experiments/phase2/stage_a4b/a3_2_revision/stage_a3_2_quality_revision_ledger.json)
- **正式批准训练数据**：
  - 修订母库：[`experiments/phase2/stage_a4b/data/master_pool_a3_2_rev1.jsonl`](../../experiments/phase2/stage_a4b/data/master_pool_a3_2_rev1.jsonl)（`sha256 = 089ce7d58908632124dbae763bcbb12ef80f739bc490630442ab698b6f7ca5bc`）
  - 正式选择清单：[`experiments/phase2/stage_a4b/data/selection_manifest_view_a4b_primary_rev1.json`](../../experiments/phase2/stage_a4b/data/selection_manifest_view_a4b_primary_rev1.json)（`sha256 = 41901e6052988f5b8f7c802036ac9546a339d67eacb649849e91b5c743adc976`，`approval_status = "approved_for_formal_training"`，授权范围仅限 Stage A4b `M1`）
- **Review Gate 裁决状态**：**Stage A3.2 Review Gate 正式关闭；`View-A4b-Primary-rev1` 已批准用于 Stage A4b 正式受控训练。**

---

## 1. 定向价格语义复核与全量 248 条只读扫描

### 1.1 复核范围与独立中性盲审合同
针对项目负责人审阅提出的 `case_a32_084` 与 `case_a32_111` 价格语义线索，我们先对 `View-A4b-Primary` 全部 `248` 条样本执行只读价格跳变/预算冲突扫描，检出全部高比例跨规格跳价案例，并选取 4 条匿名案例（`case_a32_084`、`case_a32_111`、扫描同构高跳价 `case_a32_113`［`3718→8924` vs `~3700元`］及洁净对照 `case_a32_130`［`1568→1168` vs `<=1200元`］）交付独立只读中性盲审子代理（`224016fc-f26d-4a62-8a42-3f0eafceeed6`）。
- 盲审严格遵循隔离与中性合同：仅可见 `TEACHER_SEMANTIC_QUALITY_SPEC.md` 及 4 份去标签因果可见对话 JSON（**零负责人预期泄露、零事后成交价、零 `r_succ`**）；转录审计证实 `real_oob_reads = 0`、`forbidden_tools = []`。
- 其余 7 例扫描中出现过前序单项高标价的样本（`case_a32_075`, `094`, `056`, `061`, `129`, `case_a31_014`, `057`）均在终轮选中落在预算内/区间底价的规格，核验洁净。

### 1.2 逐例裁决与最小化处置（零原生 Thought/Action 改写）

| 案例 ID | 原裁决 | 新裁决与最小化处置 | 掩码变化 | 核心因果可见证据与事后边界区分 |
| :--- | :--- | :--- | :--- | :--- |
| **`case_a32_084`** (`B1_delta`, `941038135245`) | `Full`（T6 `style` caveat，T2–T6 监督） | **`Partial` · 局部 Turn-Mask T6**（`substantive_evidence`，保留 T2–T5 监督） | `[F,F,T,T,T,T,T]` → **`[F,F,T,T,T,T,F]`**（`-1` 监督轮） | **决策前可见缺陷**：用户提出**硬预算上限**（“预算不超过60元”）。T2–T5（含 T2 错品退出、T3 重选列表）完全洁净；但选 `50*50` 示 `57元` 后，加选画像软线索升级款 `月牙白单框+同尺寸白色肌理纸+角贴` 时标价跳至 **`70元`（>60元）**，Teacher 未核验同页基础款 `月牙白单框+赠送角贴【真玻璃中空1.99】` 亦未给出该组合大概率 `<=60元` 的价格结构依据即直接购买（违反 Rules 1, 3, 8, 9）。事后实际成交价 `53.45元`（`r_succ=1.0`）**不作为**语义正确充分条件。 |
| **`case_a32_111`** (`A_Prevention_delta`, `572542365977`) | `Full`（T6 `style` caveat，T1–T6 监督） | **`Full` · 保留全轮**（更新 T2 `efficiency` + T6 `style` caveat 及模拟器价格边界披露） | 不变（`[F,T,T,T,T,T,T]`） | **因果可见性成立，两轮独立盲审均评 `Full`**：用户为软预算“400元左右”，Teacher 精确选定区间底价入门档 `爱普生610k\|615k【9成色】 官方标配`（示 `388元`，贴合 `388.0–788.0` 区间下限），随后按单值必选提示点击唯一套餐 `官方标配`（整组标价显示区间上限 `788元`），T6 如实披露 `388/788` 与单项参考价非结算价，决策有据（仅结尾措辞宜补充“大概率”缓和词）。**模拟器结构性边界披露**：经查 `ShopSimulator/shop_env/web_agent_site/engine/goal.py`，结账价 `612.82元` 系环境初始化时于 `[388, 788]` 均匀随机抽样且 `price_upper` 生成于其上方，故 `r_price=1.0` 存在结构性“环境满分与自然语言预算语义不一致”现象，但该随机成交价在购前完全不可见，不应倒推否定合理购前推理。 |
| **`case_a32_113`** (`A_Prevention_delta`, `913669426928`) | `Full`（T4 `style` caveat） | **`Full` · 保留全轮**（更新 T4 `style` caveat） | 不变（`[F,T,T,T,T]`） | 扫描同构跳价（`3718→8924` vs `~3700元`）。两轮独立中性盲审均评 `Full`；爱心款明确标价 `3718元`（选项文案 `标价3998元`）且圈口 `10号` 为最小圈口，T4 采用谨慎“预算参考”措辞，零幻觉。 |
| **`case_a32_130`** (`C_Control_delta`, `936169457983`) | `Full`（无 caveat） | **`Full` · 保留全轮**（补充 T4 `style` caveat） | 不变（`[F,F,F,T,T]`） | 中性盲审对照案例：唯一颜色 `汝窑青` 示 `1568元`（因含定制选项），选标准尺码 `s小领` 后回落区间底价 `1168元`（`<=1200元`），购前推理有据，仅 T4 补注可更显式重申最终结算价购前不可见。 |

---

## 2. Stage A3.2 生产报告统计口径修正与机械/语义指标分离

依据原生机器可读文件 [`wp4_teacher_attempts_and_verdicts_130.json`](../../experiments/phase2/stage_a3_2/wp4_teacher_attempts_and_verdicts_130.json) 与统一动作分类器 [`src/analysis/sft_v2_action_taxonomy.py`](../../src/analysis/sft_v2_action_taxonomy.py) 复算确认以下两处修订（已同步标注于 `STAGE_A3_2_PRODUCTION_REPORT.md` Rev 1.1）：

1. **130 例首次 Teacher 盲审评级与监督轮数**：
   - **原报告 Rev 1.0 表 3.2 笔误**：误写为 `118 Full + 8 Partial + 4 Reject` 与 `389` 监督轮（注：原报告 §5.1 已为 `382`）。
   - **原生权威核对值**：**`117 Full + 9 Partial + 4 Reject`**（`A_Prevention_alpha 24/0/0`, `A_Prevention_delta 9/1/0`, `B1_delta 31/4/3`, `B2_delta 12/2/0`, `B_Exit_alpha 8/0/0`, `C_Control_alpha 9/0/0`, `C_Control_delta 4/1/0`, `G_gamma 20/1/1`）；修订前新 Teacher 监督轮 `382` 轮，本次掩码 `case_a32_084` T6 后为 **`381` 轮**。
2. **最终视图动作分类器统计（表 5.2）**：
   - **原报告 Rev 1.0 表 5.2 笔误**：子页核验误写为 `25 (2.53%)`，`list_initial_selection` 误写为 `166`，`option_selection` 误写为 `240`。
   - **统一脚本权威复算值**：
     - 修订前（`990` 监督轮）：`subpage_inspection_click = 27 (2.73%)`、`option_selection = 269 (27.17%)`、`purchase_closure = 185 (18.69%)`、`list_initial_selection = 151 (15.25%)`；
     - 修订后（**`989` 监督轮**）：`subpage_inspection_click = 27 (2.73%)`、`option_selection = 269 (27.20%)`、`purchase_closure = 184 (18.60%)`（`-1`，即 `case_a32_084` T6）、`list_initial_selection = 151 (15.27%)`。
3. **机械动作统计与语义/闭环能力证据的严格区分**：
   - **错品退出监督**：动作分类器口径（详情页离开非离线目标商品 `current_item_asin != task_id`）为 `50`（回列表）+ `22`（回搜索）= **`72` 轮**（另子页回搜索 `3` 轮、离开目标品 `0` 轮）；**独立盲审认证的真实错品退出**在 129 条 A3.2 新增记录中精确为 **`55` 轮**（新 Teacher `49` + 新稀缺历史 `6`；旧 `View3-A4a-rev1` 未建该显式盲审字段，含 `11` 轮详情页机械退出）。
   - **查询改写监督**：动作分类器 `query_rewrite_effective` 仅检验**语法新查询字符串**（共 **`62` 轮**，全部位于闭环 `r_succ=1.0` 轨迹中）；进一步核验实际检索收益确认：**`53/62 (85.48%)`** 真实改善了 Top-20 召回（其中 `46` 轮使目标商品首次进入 Top-20、`7` 轮提升目标商品在 Top-20 中的排名），`7` 轮目标原已在前页 Top-20 未升位，其余 `2` 轮为多步改写中间步。

---

## 3. 修订前后主视图统计、三模板真实 Tokenizer Dry-Run 与对 A4b 影响

| 维度 | 修订前 `View-A4b-Primary` | 修订后 **`View-A4b-Primary-rev1`** | 变化 |
| :--- | ---: | ---: | ---: |
| 独立任务数 / 唯一谱系 / 唯一标题簇 | `248 / 248 / 248` | **`248 / 248 / 248`** | `0` |
| 有效监督轮数 | `990` | **`989`** | **`-1`**（`case_a32_084` T6） |
| 有效监督 Token（`empty_think_all_turns`） | `98,221` | **`98,022`** | **`-199`** |
| 总输入 Token（`empty_think_all_turns`） | `1,318,036` | **`1,317,159`** | **`-877`**（末轮因果截尾） |
| Thought / Action / EOS Token | `83,988 / 13,243 / 990` | **`83,797 (85.49%) / 13,236 (13.50%) / 989 (1.01%)`** | `-191 / -7 / -1` |
| Teacher / Historical 名义监督 Token 占比 | `68.57% / 31.43%` | **`68.51% (67,150) / 31.49% (30,872)`** | `-0.06 / +0.06 pp` |
| 治理违规 / 超长截断 / 全掩码 / 未掩码实质缺陷 | `0 / 0 / 0 / 0` | **`0 / 0 / 0 / 0`**（`36` 条实质缺陷均由掩码解决） | 全绿通过 |
| **对 A4b 实验设计的影响** | `31 steps/ep × 3 = 93 steps`，`5` warmup | **`31 steps/ep × 3 = 93 steps`，`5` warmup；3-Epoch 累计监督 Token `294,066`** | 步数与 `M2 --max-steps 93` 完全不变，Token 口径精确更新 |

### 三模板真实 Qwen3-8B Tokenizer CPU Dry-Run 精确 SHA-256 绑定
- 原始 A3.2 母库（只读保留）：`edbbbf872579ceb7abffd9c78b1b8fb21b3f4afbb9b9f7507163dc4e427d76d6`
- 原始 A3.2 清单（只读保留）：`25a067fd665f55f0d04519174d2fd16934d3600db9b5e697820ce5c01282a004`
- **修订母库 `master_pool_a3_2_rev1.jsonl`**：`089ce7d58908632124dbae763bcbb12ef80f739bc490630442ab698b6f7ca5bc`
- **正式批准清单 `selection_manifest_view_a4b_primary_rev1.json`**：`41901e6052988f5b8f7c802036ac9546a339d67eacb649849e91b5c743adc976`
- 治理注册表 `task_governance_registry.csv.gz`：`ffcd13ebe355bcfef440572552125a0f4fbc8308f74b608955e722bc2330a889`
- 投影 SHA-256（全部 `0` 违规、`0` 超长截断）：
  - `empty_think_all_turns`：**`f981bb947c67bfe2e5e014d22f715dcbc2a83aaf0cca43f48b4cb98c00e6e55e`**
  - `no_think`：`c76abd8a46d2353c4f30a0b4520a90688c7e22ec5bff133f25aa9e39d500423b`
  - `eval_policy_last_turn_only`：`c5852e60025f3bc19f30712e5b345ebbf45700b8ff942e162e7d64bc11013e87`
