# Dev-SP-256 v1.1 Quality Patch 审阅与收口报告（Stage 0B Closeout）

- **定位**：基于已获认可的 Stage 0B 主版本（版本 B，`d618b51`）开展的定向局部质量修订与治理收口（非全量重写或大规模扩产）。
- **版本锚点**：
  - 归档基线：`dev_sp_256_v1`（SHA-256 `13c7939c0f15e4dfba383e6851cc48092a43f85cae3215db41191e0c9a75d575`）与 `dev_smoke_32_v1` —— **原文件完整保留未覆盖**；
  - 正式冻结：`dev_sp_256_v1.1`（`task_ids_sha256`: `73265b788293f3b8c1d7d7e57f7601b2e90236d73e158ba61348222aad497fa7`，完整 JSONL 文件 `dataset_file_sha256`: `48b4ca7832826e447962824097e5f9756d4286a58be4edcd70ef28edfa50b424`，250 题未变 + 6 题替换）与 `dev_smoke_32_v1.1`（`task_ids_sha256`: `4e0b4758235ceefce3deb7d937b3700bd6fe3f41ff26eb0e2df0cb9433821874`，完整 JSONL 文件 `dataset_file_sha256`: `681d63bff773f64a9720e7858dc1b3a3832c484e3b61e467b14a49c82f498f92`，31 题未变 + `S12/D042` 同步替换）。
  - *WP6 勘误注记*：上述 6 道替换题中，新 `D148`（`875195500331`）与新 `D165`（`943592102498`）历史曾进入已归档版本 A（`stage0b-agy@65e6142`）正式 256 题（治理注册表 `task_governance_registry.csv.gz` 已准确标注 `in_stage0b_version_a_formal=True`；属历史数据生产与审核接触，非学生模型训练泄漏，不构成再次替换理由）。
- **关联审阅材料**：
  - 变动任务紧凑审阅手册：[`DEV_SP_256_V1_1_CHANGED_TASKS_REVIEW.md`](DEV_SP_256_V1_1_CHANGED_TASKS_REVIEW.md)
  - 逐题变更日志：[`dev_sp_256_v1.1_patch_changelog.json`](dev_sp_256_v1.1_patch_changelog.json)
  - 45 题严格 GT-Free 盲审完整档案：[`dev_sp_256_v1.1_blind_reaudit_archive.json`](dev_sp_256_v1.1_blind_reaudit_archive.json)
  - 真实 CPU 环境 256 题验证日志：[`dev_sp_256_v1.1_cpu_env_verification.json`](dev_sp_256_v1.1_cpu_env_verification.json)
  - 治理 v2.1 报告与版本 A 历史接触记录：[`../governance/GOVERNANCE_AND_ISOLATION_REPORT.md`](../governance/GOVERNANCE_AND_ISOLATION_REPORT.md) · [`../governance/stage0b_version_a_exposure_record.json`](../governance/stage0b_version_a_exposure_record.json)

---

## 一、7 道重点复核题与全部 68 道单值规格组核查结论

### 1. 全量 68 道含单值规格组（`has_single_val_group=True`）核查
逐题核查 `Dev-SP-256 v1` 中全部 **68** 道包含单值规格组的任务（对照原始商品页面、`customization_options` 及 SKU 价格）：
- **确认存在真实单值规格冲突（4 题，全部替换）**：`D084`、`D148`、`D165`、`D042`；
- **其余 64 题均无语义冲突**：属于原指令显式一致匹配（如 `颜色分类: 白色`）或用户未提及的常规默认/占位字段（如 `官方标配`、`均码`、`其他`、`默认`、`全套/全款`）。
- 修订后 `Dev-SP-256 v1.1` 含单值规格组任务为 **64** 题（`25.00%`），已知单值语义冲突归 **0**。
- 新原则已正式写入 [`docs/phase2/TASK_PRODUCTION_SPEC_V2.md`](../../../docs/phase2/TASK_PRODUCTION_SPEC_V2.md) 第 4 节（Spec V2.1 Closeout 补遗）：**页面唯一性只能解决点击选择，不能证明商品满足用户需求；一旦与明确约束冲突，绝不以 `page_unique` 或 Oracle 满分放行**。

### 2. 7 道审阅重点复核题处置总表

| 题号 | 旧 `task_id` | 审阅线索核实结论 | 处置 | 新 `task_id` (v1.1) | Smoke-32 同步 |
| --- | --- | --- | :---: | --- | :---: |
| **D084** | `879095264842` | **属实**：单值组 `种球周长: 16-17CM`（¥30）直接矛盾于用户 `12-14cm / ¥20` | **替换** | `937422170813` | — |
| **D148** | `926079803338` | **属实**：单值组 `种球周长: 5-6cm`（¥37）直接矛盾于用户 `8-10cm / ¥20` | **替换** | `875195500331` | — |
| **D165** | `804897122304` | **属实**：单值组 `尺寸: 60x40x10cm`（¥328）直接矛盾于用户 `60×40×6/8cm / ≤¥300` | **替换** | `943592102498` | — |
| **D042** | `785813889797` | **属实**：单值组 `电池容量: 0mAh`（¥19800）损坏占位矛盾于用户 `2.0度电 / ¥2700` | **替换** | `929528243295` | **同步更新 `S12`** |
| **D207** | `898568160993` | **属实**：源指令误将 `9*12mm算盘珠` 写成物理上不可能的“直径9mm、孔径12mm” | **替换** | `907535852053` | — |
| **D239** | `852152025109` | **属实**：大嘴青蛙手工编织手机包材料包的 `加厚星星蓝色款(¥46)` 与 `一体式加大加厚蓝色(¥49)` 存在真实二选一歧义 | **替换** | `910449819807` | — |
| **D178** | `819786919116` | **边界保留**：页面仅 2 项（水15ml+乳15g vs 水+乳+洁颜蜜），可区分套餐范围，但“10ml左右”与 15ml水+15g乳仍保留一定语义近似不确定性（偏大 50%），如实留档不改真值 | **保留** | `819786919116` | — |

> **补位拦截透明留档**：`D239` 首发替补 `936546841203` 在生成阶段被模型主动标记 `source_issue_flag`（源指令写“3元能买到”而商品真实定价 `[24.0, 44.0]` 元，疑似“30元”少写 0），当即拦截退回未分配池并标 `dev_stage0b_v1_1_rejected_source`（零删除），改用干净单例簇零接触源任务 `910449819807`。

---

## 二、严格无真值（GT-Free）盲审协议修复与定向复核结果

### 1. 代码级修复（[`src/data/task_synthesis.py`](../../../src/data/task_synthesis.py)）
- 重写 `build_blind_review_input()`：**永久不读取** `goal_options` / `goal_attributes` / `original_instruction` / `title` / `shop_name`；完整保留每个规格组 **100% 可选项**（仅以 `task_id` 确定性随机打乱，超长组以 `option_groups_paged` 完整分页，彻底废除 GT-aware `must_keep` 采样），同时提供 `single_valid_option_groups` 与 `pricing_range_visible`。
- 新增独立后置真值对照函数 `compare_blind_judgment_to_gt()`：盲审员仅能从五类显式裁定（`unique_match` / `multiple_plausible_options` / `insufficient_info` / `spec_conflict` / `underspecified`）与 `single_val_conflict_detected` 中独立作答，输出冻结后再由程序与 GT 比对。
- 新增单元测试 `test_boundary_aware_cue_matching_and_gt_free_blind_review` 回归保护（[`tests/data/test_task_synthesis.py`](../../../tests/data/test_task_synthesis.py)）。

### 2. v1 受影响范围核算与 45 题严格 GT-Free 复核
- **v1 长列表精确核算**：`Dev-SP-256 v1` 中共有 **38** 题最大规格组选项数 `> 15`（R1 28 题，R2 10 题），其中仅 **3** 题（`D042` 33 项、`D118` 40 项、`D231` 42 项）超过 R2 的 30 项阈值、实际触发过旧版 `must_keep` 采样。
- **定向严格 GT-Free 盲审复核（39 题保留长列表/边界题 + 6 题新替换题 = 45 题）**：
  - **6 题新替换任务（`D042/D084/D148/D165/D207/D239`）**：独立 Fidelity Review **6/6 `pass`**（0 minor / 0 fail），严格 GT-Free 盲审 **6/6 `unique_match` + 后置 GT 100% 精确命中 + 0 单值冲突**。
  - **39 题保留长列表与边界单值题**（含全部未替换的 35 道 `>15` 选项长列表题 [含 `D118` 40 项、`D231` 42 项] + 4 道单值边界题 `D126/D178/D197/D243`）：**38/39 通过（`unique_match` + 后置 GT 全命中 + 0 单值冲突）**。
  - **唯一未直接通过项 `D038`（`941766010655`）核实与留档**：盲审标 `multiple_plausible_options`（`三层纳米抗菌柔性膜` vs `两层超柔抗菌包边膜`）。核查商品原始 SKU 单价发现：目标项 `三层纳米抗菌柔性膜` 定价 **¥120**（契合预算 145 元及纳米抗菌需求），而次选 `两层超柔抗菌包边膜` 定价 **¥300**（超预算 2 倍且不含纳米抗菌）。需要客观说明，两者的实际区分主要依赖 SKU 价格与“纳米抗菌”等组合线索，而不能仅靠“两层以上”这一表述（中文口语中可能含或不含本数）。该保守告警源于盲审输入未展示各 SKU 单独标价，因此**保留 `D038` 并在数据与档案中透明备注上述边界不确定性**。
- **作用域声明**：单商品页盲审用于验证可见需求在目标商品规格结构上的无歧义可解性，不宣称全库 23,421 件商品中的全局唯一性。

---

## 三、短 Token 边界感知匹配修复与统一统计口径校准

- **修复内容**（[`src/data/task_governance.py`](../../../src/data/task_governance.py) `_token_matches_text` & [`scripts/phase2/profile_official_train_sp.py`](../../../scripts/phase2/profile_official_train_sp.py)）：
  - 纯数字 token 采用数字边界 `(?<![0-9])...(?![0-9])`（允许 `110` 匹配 `110cm`/`110码`，消除 `25` 误命中 `2025`、`100` 误命中 `1000`）；
  - 含 ASCII 字母短 token 采用字母数字边界 `(?<![a-z0-9])...(?![a-z0-9])`（消除 `'S'` 误命中 `'COS服'`、`'L'` 误命中 `'30ml'/'XL'`、`'M'` 误命中 `'10cm'`）。
- **对 250 道保留题的影响**：精确修正 **3** 道题的字面线索归类（`D001` `'S'` 从误判 `explicit` 修正为 `implicit_in_persona_size_pref`；`D125` 消除 `25∈2025` 误判后归入 `implicit_in_persona_recent_keywords`；`D194` 消除 `100∈1000` 误判后呈现真实字面换算 `1.2米 vs 120CM`）。
- **统一口径重跑对照（修复前 vs 修复后，含真实 CPU Lucene BM25）**：

| 数据集 | 样本数 | 多规格占比 | 单值规格任务占比 | 预算超价风险 (`v2`) | 仅 Persona 承载规格 (`ortho_persona_only`) | 指令+画像共现 (`ortho_both`) | 页面唯一 (`ortho_page_unique`) | 无源高偏好品牌注入 | 一次性数量误入标签 | Blind `kw0` Top-1 / Top-20 | Oracle Best Top-1 / Top-20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Official `TRAIN-SP`（旧匹配） | 3,323 | 22.09% | 22.54% | 24.77% | 38.75% | 49.29% | 3.66% | 8.35% | 0.17% | 69.18% / 96.12% | 89.44% / 99.76% |
| **Official `TRAIN-SP`（v2.1 边界匹配）** | **3,323** | **22.09%** | **22.54%** | **24.77%** | **38.35%** | **48.54%** | **3.96%** | **8.35%** | **0.17%** | **69.18% / 96.12%** | **89.44% / 99.76%** |
| Pilot-30（v2.1 边界匹配） | 30 | 36.67% | 36.67% | 36.67% | 76.74% | 16.28% | 0.00% | 11.11% | 44.44% | 63.33% / 96.67% | 90.00% / 100.0% |
| `Dev-SP-256 v1`（归档基线） | 256 | 25.00% | 26.56% | 33.59% | 26.23% | 45.37% | 10.19% | 0.00% | 0.00% | 66.41% / 94.92% | 87.50% / 99.61% |
| **`Dev-SP-256 v1.1`（v2.1 边界匹配）** | **256** | **24.22%** | **25.00%** | **31.64%** | **27.33%** | **42.55%** | **9.32%** | **0.00%** | **0.00%** | **67.19% / 94.92%** | **87.89% / 99.61%** |

> 边界匹配修复对官方 `TRAIN-SP` 全集指标的影响幅度均小于 `0.8 pp`，WP1 核心画像结论保持稳健；同时 `Dev-SP-256 v1.1` 保持 `0.00%` 无源高偏好品牌注入、`0.00%` 一次性数量误入标签，预算超价风险从 `33.59%` 降至 `31.64%`（剔除了 `¥19800`/`¥328` 等损坏高价冲突题）。

---

## 四、数据治理 v2.1 对账与版本 A 历史接触留档

- **治理版本**：`phase2-task-governance-v2.1`（全库 **23,421** 条唯一 ASIN，0 重复、0 遗漏、0 删除）。
- **Hard-Slice 标题簇兄弟隔离**：全库核实 `tc_f2d3cb8cc7` 是唯一 Hard-Slice 跨角色多成员簇（`710123990517` Hard-Slice vs `717784191483` `train_pool_v2_official_sp`，且后者 `in_frozen_sft=False, in_grpo_u50=False`）。已将 `717784191483` 连带隔离为 `hard_slice_candidate:hard_slice_cluster_sibling_quarantine`（不加入 `Hard-Slice-100` 评测题清单），并把 `hard_slice_candidate` 与 `TRAIN-SP / unallocated` 边纳入 `verify_governance_isolation()` 强校验。
- **程序化五重隔离校验**：全部 **36** 组跨角色标题簇边界重叠严格为 **0**，`isolation_ok = true`。
- **版本 A（`stage0b-agy@65e6142`）历史接触记录**：
  - 正式 256 题（与 B `v1` 差集 26 题、与 B `v1.1` 差集 29 题）、语义生成/审核 267 题、拒题 25 题，并集 **281** 道唯一任务；与 `Fresh Holdout (411)` / `Hard-Slice-100` / `TEST (1,459)` 交集均为 **0**。
  - 已在 `task_governance_registry.csv.gz` 新增 `in_stage0b_version_a_formal` / `in_stage0b_version_a_semantic_touched` / `in_stage0b_version_a_rejected` 三列，并输出 [`stage0b_version_a_exposure_record.json`](../governance/stage0b_version_a_exposure_record.json)；保留历史资产不删除、不机械禁训，供后续新评测集/Fresh Holdout 避让。

---

## 五、端到端 CPU 验证与加载器回归

1. **真实 CPU `WebAgentTextEnv` + Lucene 256 题全量验证**（`seed=1`，耗时 `24.77s`）：
   - `loaded_count = 256/256`，`policy_leakage_free = 256/256`，`env_solvable_count = 256/256`（`r_succ == 1.0`，`failed_task_ids = []`）；
   - `visible_bm25_recalled_count = 256/256`（`used_fallback_query_count = 0`），`visible_bm25_top20 = 255/256 (99.61%)`，`visible_bm25_top1 = 225/256 (87.89%)`。
2. **独立加载器验证**：`load_phase2_dataset("experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl")`（256 题）与 `load_smoke_subset(..., "experiments/phase2/dev_sp_256/dev_smoke_32_v1.1_manifest.json")`（32 题）全部通过。
3. **CPU 单元测试回归**：`tests/data/ tests/rollout/ tests/analysis/ tests/rewards/ tests/env/ tests/tools/ tests/training/test_rollout.py tests/training/test_eval.py` 共 **189 passed, 4 skipped, 0 failed**。
