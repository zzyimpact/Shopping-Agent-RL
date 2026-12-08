# Phase II 数据治理、正式题集冻结与隔离校验报告（Stage 0B Closeout · V2.1）

- **治理版本**：`phase2-task-governance-v2.1`（保留全部 Stage 0A 身份锚点 `seed=20261208` 与 `Dev-SP-256 v1` 历史快照）
- **当前生效主评测版本**：`dev_sp_256_v1.1`（`256` 题）与 `dev_smoke_32_v1.1`（`32` 题）；`dev_sp_256_v1` / `dev_smoke_32_v1` 原样保留作历史归档快照，未做静默覆盖。
- **复现脚本**：[`scripts/phase2/reconcile_stage0b_governance.py`](../../../scripts/phase2/reconcile_stage0b_governance.py)（核心模块 [`src/data/task_governance.py`](../../../src/data/task_governance.py)）
- **资产覆盖**：`Catalog-Fine` 全部 **23,421** 条唯一 ASIN 任务（零删除任何历史资产、拒题、v1 被替换题或版本 A 历史接触记录，全部显式打标留存）。
- **同步保障**：本报告所有数字均由脚本直接从最新 `governance_summary.json` 与 `task_governance_registry.csv.gz` 渲染生成，确保注册表 CSV、派生 Manifest、统计摘要与 Markdown 报告 **100% 数值一致**。

---

## 1. Stage 0B v2 → v2.1 治理收口修订明细

| 收口核查项 | 核实结论 | v2.1 修复与处置 |
| --- | --- | --- |
| `Dev-SP-256 v1 → v1.1` 质量修订（6 题替换 + 1 替补拦截） | 确认 4 道单值规格冲突题（`D042/D084/D148/D165`）、1 道源指令事实错误（`D207`）、1 道真实二选一歧义（`D239`）；首发替补 `936546841203` 因源指令 `3元` 笔误拦截 | 冻结版本化 `dev_sp_256_v1.1`（250 题未变 + 6 题干净替换）与 `dev_smoke_32_v1.1`（同步更新 `S12/D042`）；被替换的 6 题与拦截替补 1 题共 `7` 题退回未分配池并标 `dev_stage0b_v1_1_rejected_source`（连同 v1 拒题 `38` 题共 `45` 题，零删除） |
| `Hard-Slice-100` 与 `TRAIN-SP` 同标题簇兄弟隔离 | 核查全库 23,421 条，确认 `tc_f2d3cb8cc7` 是唯一 Hard-Slice 跨角色多成员簇（`710123990517` Hard-Slice vs `717784191483` `train_pool_v2_official_sp`，且后者 `sft=False, grpo=False`） | 升级 `verify_governance_isolation()` 新增 `hard_slice_candidate` 与 `train_pool_v2_official_sp` / `train_pool_v2_single_unallocated` 强制隔离边，并将 `717784191483` 连带隔离为 `hard_slice_candidate:hard_slice_cluster_sibling_quarantine`（不加入 `Hard-Slice-100` 评测题清单，防止后续训练泄露） |
| 平行工作线版本 A（`stage0b-agy@65e6142`）历史接触留档 | 版本 A 实际正式 256 题（与 B v1 差集 26 题）、语义接触/审核 267 题、拒题 25 题，并集共 **`281`** 道唯一任务；与 `Fresh Holdout / Hard-Slice / TEST` 重叠均为 **`0`** | 注册表新增 `in_stage0b_version_a_formal` / `in_stage0b_version_a_semantic_touched` / `in_stage0b_version_a_rejected` 三列，并输出独立审计记录 [`stage0b_version_a_exposure_record.json`](stage0b_version_a_exposure_record.json)；不删除、不机械禁训，供后续 Fresh Holdout 或新评测集建设避让 |

---

## 2. 全库 23,421 任务最新治理角色与状态总表（100% 与 CSV/JSON 一致）

| 治理角色 (`governance_role`) | 状态 (`role_status`) | 数量 | 使用纪律与隔离边界 |
| --- | --- | ---: | --- |
| `milestone_test_1343` | `protected_milestone_readonly` | 1,215 | 官方 `TEST-SP` 里程碑冻结基准（锁定版本后按计划使用） |
| `milestone_test_1343` | `protected_historical_anchor` | 128 | `Historical-Fixed128`，已退出日常调优，仅保留历史对齐锚点 |
| `rem_test_single_116` | `protected_test_side_readonly` | 116 | 官方 `TEST` 侧剩余 `single`，保留 `TEST` 身份，不用于训练/开发扩张 |
| `reserved_fresh_holdout_source` | `reserved_source_not_generated` | 400 | 预留独立 `Fresh Holdout` 主源任务（本轮未生成） |
| `reserved_fresh_holdout_source` | `reserved_cluster_sibling_quarantine` | 11 | `Fresh Holdout` 同簇近重复标题兄弟，连带隔离（合计 `411`） |
| `pilot_30_source` | `stage0a_pilot_regression_asset` | 30 | Stage 0A 30 题试点（单独保留作造题流程质量回归资产，未混入正式 Dev） |
| `pilot_30_source` | `pilot_cluster_sibling_quarantine` | 0 | `Pilot-30` 同簇标题兄弟连带隔离 |
| **`dev_sp_256_v1_1`** | **`frozen_dev_sp_256_v1_1_and_smoke32`** | **32** | **正式冻结 `Dev-SP-256 v1.1` 且入选 `Dev-Smoke-32 v1.1` 功能覆盖子集** |
| **`dev_sp_256_v1_1`** | **`frozen_dev_sp_256_v1_1`** | **224** | **正式冻结 `Dev-SP-256 v1.1` 其余主开发评测题（两项合计 `256` 题）** |
| `dev_sp_256_v1_1` | `dev_cluster_sibling_quarantine` | 4 | 与正式 `Dev-SP-256 v1.1` 同标题簇的兄弟商品，连带隔离防训练泄露 |
| `dev_sp_256_candidate_source` | `backup_reserve_unused` | 20 | Stage 0B 320 候选池未消耗余额（v1.1 消耗 5 题补位 + 1 题拒题后余 `20` 题） |
| `dev_sp_256_candidate_source` | `backup_cluster_sibling_quarantine` | 0 | 替补预备池同簇兄弟连带隔离 |
| `hard_slice_candidate` | `verified_cpu_env_100_of_100` | 100 | 正式维护的 `Hard-Slice-100 v1`（100/100 真实 CPU 环境验证通过） |
| `hard_slice_candidate` | `hard_slice_cluster_sibling_quarantine` | 1 | 与 `Hard-Slice-100` 同标题簇的 `TRAIN-SP` 兄弟商品（`717784191483`），连带隔离防训练泄露 |
| `train_pool_v2_official_sp` | `available_train_pool` | 3,222 | 官方 `TRAIN-SP` 扣除 Hard-Slice 100 及 1 条同簇隔离兄弟后的可用训练池 |
| `train_pool_v2_single_unallocated` | `available_unallocated_single` | 17,873 | 剩余未分配 `Rem-TRAIN-single`（保留全部 2,913 历史 `teacher_raw/single` 资产） |
| `train_pool_v2_single_unallocated` | `available_unallocated_single_dev_rejected` | 45 | Stage 0B 筛除/替换的 Dev 候选源（v1 阶段 `38` 题 + v1.1 阶段 `7` 题 = `45` 题，零删除留存） |
| **总计** | — | **23,421** | **100% 覆盖、0 重复、0 遗漏** |

---

## 3. 版本 A（`stage0b-agy@65e6142`）历史接触记录摘要

- **定位**：已归档、不作为后续正式 Dev 维护，但完整保留其研究价值与历史接触溯源（详见 [`stage0b_version_a_exposure_record.json`](stage0b_version_a_exposure_record.json)）。
- **接触统计**：
  - 版本 A 正式题集：`256` 题（与版本 B `v1` 重合 `230` 题、独有 `26` 题；与版本 B `v1.1` 重合 `227` 题、独有 `29` 题）
  - 版本 A 语义生成/审核接触：`267` 题；版本 A 拒题：`25` 题；并集总计：**`281`** 道唯一 `task_id`
  - 与 `Fresh Holdout (411)` / `Hard-Slice-100` / `TEST (1,459)` 交集均为 **`0`**
  - 当前仍处于未分配池或替补余额中的版本 A 接触任务共 `50` 题：不删除、不机械禁训，但在未来扩展新评测集或 Fresh Holdout 时应主动避开。

---

## 4. 程序化隔离校验结果（`verify_governance_isolation`）

对全部 **23,421** 条注册记录及 **286** 条衍生任务（`Pilot-30` 30 题 + `Dev-SP-256 v1.1` 256 题）执行五重隔离校验，全部 **PASS（`violation_count = 0`）**：

1. **`unique_task_ids`**：`23,421` 条唯一 `task_id`，`0` 重复、`0` 非法角色。
2. **`pairwise_task_id_disjoint`**：全部治理角色两两 `task_id` 交集严格为 `0`。
3. **`title_cluster_isolation`**：强制检查全部 **36** 组跨角色边界（含 `dev_sp_256_v1_1`、`pilot_30_source`、`reserved_fresh_holdout_source`、`dev_sp_256_candidate_source`、`hard_slice_candidate` 各自与 `TEST / TRAIN-SP / unallocated_single` 的边界），跨角色标题簇重叠严格为 **`0`**。
   - 连带隔离的 Dev 标题簇兄弟（4 题）：`859910176350, 941918373328, 934941308735, 942909388313`
   - 连带隔离的 Hard-Slice 标题簇兄弟（1 题）：`717784191483`
4. **`exposure_hygiene`**：`Fresh Holdout`、`Pilot-30`、`Dev-SP-256 v1.1` 及 `Backup Reserve` 的 `in_frozen_sft`、`in_grpo_u50`、`in_teacher_single_raw` 全部严格为 `False`；`Hard-Slice-100` 及隔离兄弟的学生训练接触严格为 `False`。
5. **`derived_lineage`**：`286` 条衍生任务全部合法溯源至对应角色，`0` 消耗 `TEST` 或 `Fresh Holdout`，`0` 同源跨用途冲突（`Pilot-30` 与 `Dev-SP-256 v1.1` 源任务完全互斥）。
