# Phase II 数据治理、候选池规划与隔离校验报告（Stage 0A）

- **治理版本**：`phase2-task-governance-v1`（`seed=20261208`）
- **生成与复现脚本**：`scripts/phase2/build_task_governance.py`（核心模块 `src/data/task_governance.py`，单测 `tests/data/test_task_governance.py`）
- **资产覆盖**：`Catalog-Fine` 全部 **23,421** 条唯一 ASIN 任务（零删除任何历史资产或缺陷题，全部保留并显式打标）。

---

## 1. 全库 23,421 任务治理角色与保护边界总览

| 治理角色 (`governance_role`) | 状态 (`role_status`) | 数量 | 使用纪律与隔离边界 |
|---|---|---:|---|
| `milestone_test_1343` | `protected_milestone_readonly` | 1,215 | 官方 `TEST-SP` 里程碑冻结基准（锁定版本后按计划使用） |
| `milestone_test_1343` | `protected_historical_anchor` | 128 | **`Fixed-128` 正式降级为历史只读锚点**，退出日常调参/accept-reject |
| `rem_test_single_116` | `protected_test_side_readonly` | 116 | 官方 `TEST` 侧剩余 `single` 任务，保留 `TEST` 身份，不用于训练/开发扩张 |
| `reserved_fresh_holdout_source` | `reserved_source_not_generated` | 400 | **预留独立 Fresh Holdout 源任务**（全 9 领域、多规格 `25.25%` 对齐 TEST）；**本轮未生成、未锁定最终规模** |
| `reserved_fresh_holdout_source` | `reserved_cluster_sibling_quarantine` | 7 | 与上述 400 题处于同一精确/近重复标题簇的兄弟商品，连带隔离，防训练/开发间接接触 |
| `pilot_30_source` | `stage0a_pilot_selected` | 30 | Stage 0A WP3 30 题转换试点源任务（9 领域全覆盖，19 单规格 + 9 双规格 + 2 三规格） |
| `dev_sp_256_candidate_source` | `candidate_primary_not_generated` | 256 | **预留 Stage 0B `Dev-SP-256` 主候选源**（9 领域全覆盖，多规格 `25.00%`）；**未生成、未冻结，等待试点审阅** |
| `dev_sp_256_candidate_source` | `candidate_backup_not_generated` | 64 | **预留 Stage 0B `Dev-SP-256` 分层替补源**（9 领域全覆盖，多规格 `25.00%`），供扩产过滤时补位 |
| `hard_slice_candidate` | `verified_cpu_env_100_of_100` | 100 | 官方 `TRAIN-SP` 未训练 Teacher 全败 533 池中经质量筛查与 **100/100 CPU 真实环境验证**的困难诊断切片 |
| `train_pool_v2_official_sp` | `available_train_pool` | 3,223 | 官方 `TRAIN-SP` 扣除 Hard-Slice 后的可用训练/补采池（含历史 SFT、剩余教师全败及已打标缺陷题） |
| `train_pool_v2_single_unallocated` | `available_unallocated_single` | 17,882 | 剩余未分配 `Rem-TRAIN-single`（保留全部 2,913 历史 `teacher_raw/single` 资产与缺陷标记题） |
| **总计** | — | **23,421** | **100% 覆盖、0 重复、0 遗漏** |

---

## 2. 本轮新增上游数据质量发现（修正前置报告遗漏）

在 WP2/WP3 排查原始任务时，我们新发现了两类此前 Phase I 复盘与 Phase II 前置调研**未曾识别**的上游 `Catalog-Fine` 标注缺陷：

1. **上游 `instruction ↔ attributes` 列错位缺陷（共 189 题）**：
   - 典型案例：`870776213877` 的 `instruction` 字段被填成了属性列表 `"带扣环，卡扣"`，而 `attributes` 列表却装着完整购物问句 `["需要适用于基础款智能手表的红色腕带", "带扣环设计和固定配件", ..., "有推荐吗？"]`。
   - 全库分布：**`TEST-SP` 0 题、`Rem-TEST` 0 题、`TRAIN-SP` 34 题、`Rem-TRAIN-single` 155 题**。
2. **空字符串属性条目（`"" in attributes`，共 268 题）**：
   - `Rem-TRAIN-single` 占 199 题；会导致 `r_attribute` 匹配口径退化。

**处理原则（遵循资产保留决策）**：不删除任何原题，全部在 `task_governance_registry.csv.gz` 中打标 `instruction_attribute_swap` / `empty_attribute_entry`，并在干净候选池（`Pilot-30`、`Dev-SP-256`、`Fresh Holdout`、`Hard-Slice`）准入时自动排除。在干净未接触 `Rem-TRAIN-single` 池中，连同精确/近重复标题簇隔离后，可用纯净源任务为 **15,198 题**（足够支撑后续数轮扩展）。

---

## 3. 隔离与冲突校验结果（`verify_governance_isolation`）

对全部 23,421 条注册记录及 WP3 30 道衍生试点任务执行程序化验证，全部 **PASS（0 违规）**：

1. **`unique_task_ids`**：23,421 条唯一 `task_id`，0 重复、0 非法角色。
2. **`pairwise_task_id_disjoint`**：所有 8 个治理角色两两 `task_id` 严格零交集。
3. **`title_cluster_isolation`**：在同类目字符 2-gram `Jaccard ≥ 0.80` 精确/近重复标题簇粒度上，检验全部 16 组跨用途边界（`Fresh Holdout` vs 全部其他池、`Pilot-30` vs `TEST`/`Dev`/`Hard`/`TRAIN-SP`、`Dev-SP-256` vs `TEST`/`Hard`/`TRAIN-SP`），**跨角色标题簇重叠严格为 0**。
4. **`exposure_hygiene`**：`Fresh Holdout`、`Pilot-30`、`Dev-SP-256` 候选池的 `in_frozen_sft`、`in_grpo_u50`、`in_teacher_single_raw` 全部严格为 `False`（0 历史接触）；`Hard-Slice-100` 的 `in_frozen_sft` 与 `in_grpo_u50` 全部严格为 `False`（0 学生训练接触）。
5. **`derived_lineage`**：检验 `pilot_30_tasks.jsonl` 30 条衍生任务，全部合法溯源至 `pilot_30_source`，0 消耗 `TEST` 或 `Fresh Holdout`，0 同源跨用途冲突。

---

## 4. Hard-Slice-100 筛选与本地 CPU 真实环境验证

- **来源池**：官方 `TRAIN-SP` 中从未进入任何学生训练（SFT/GRPO）的 Teacher 全败任务 **533 题**。
- **质量筛查（排除 77 题，详细清单见 [`hard_slice_screening.json`](hard_slice_screening.json)）**：
  - 剔除 V1 方括号阻断缺陷（`v1_bracket_blocked_goal_option`）、`instruction_attribute_swap`、`empty_attribute_entry`、不可匹配规格/属性及真实欠定任务（共 77 题，均保留在 `train_pool_v2_official_sp` 并保留质量标记，供未来 Harness V2 验证方括号修复等专项能力）。
- **分层抽样（100 题，[`hard_slice_100_candidates.json`](hard_slice_100_candidates.json)）**：
  - 覆盖全部 9 大领域（6–16 题/领域）；
  - 多规格占比 **42.0%**（58 单规格 + 39 双规格 + 2 三规格 + 1 四规格）；
  - 跳价风险（目标规格价 > 口头预算）占 **32 题**；单值规格组占 **32 题**；
  - Teacher 末次失败形态覆盖：**60 题到达目标但规格/价格失败** + **40 题买错商品**。
- **本地 CPU `WebAgentTextEnv` + Lucene 真实环境验证（[`hard_slice_100_cpu_env_verification.json`](hard_slice_100_cpu_env_verification.json)）**：
  - 协议：`WebAgentTextEnv(observation_mode="text", if_persona=True)` + V1 上游 `parse_action`，`seed=1`，全量耗时 `150.99s`；
  - **加载通过：`100 / 100`**；
  - **Oracle 环境可解（真实 `get_reward` `r_succ == 1.0`）：`100 / 100`**；
  - **仅用政策可见查询词 Lucene BM25 召回**：**Top-20 `99 / 100`**，Top-150 `100 / 100`（仅 1 题在可见词下排位 >100 而需兜底查询）。
  - **结论**：`Hard-Slice-100` 满足质量与环境可解性要求，可正式作为 Phase II 困难能力诊断切片（`hard_slice_100_v1`），严格禁止进入任何训练集。

---

## 5. 产物清单（`experiments/phase2/governance/`）

- `task_governance_registry.csv.gz`：全库 23,421 题治理总表
- `governance_summary.json`：全量统计摘要与隔离验证 JSON
- `fresh_holdout_reserved_sources.json`：400 主源 + 7 标题簇隔离兄弟（未生成）
- `pilot_30_sources.json`：30 题试点源清单
- `dev_sp_256_candidate_sources.json`：256 主候选 + 64 分层替补（未生成、未冻结）
- `hard_slice_100_candidates.json`、`hard_slice_screening.json`、`hard_slice_100_cpu_env_verification.json`：困难切片、筛除审计与 100/100 CPU 环境验证证据
