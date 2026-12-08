# Phase II 数据治理、正式题集冻结与隔离校验报告（Stage 0B · V2）

- **治理版本**：`phase2-task-governance-v2`（保留全部 Stage 0A 身份锚点 `seed=20261208`）
- **复现脚本**：[`scripts/phase2/reconcile_stage0b_governance.py`](../../../scripts/phase2/reconcile_stage0b_governance.py)（核心模块 [`src/data/task_governance.py`](../../../src/data/task_governance.py)）
- **资产覆盖**：`Catalog-Fine` 全部 **23,421** 条唯一 ASIN 任务（零删除任何历史资产、拒题或缺陷题，全部显式打标留存）。
- **同步保障**：本报告所有数字均由脚本直接从最新 `governance_summary.json` 与 `task_governance_registry.csv.gz` 渲染生成，确保注册表 CSV、派生 Manifest、统计摘要与 Markdown 报告 **100% 数值一致**。

---

## 1. Stage 0A → Stage 0B 治理差异核实与全量修复记录

| 审阅指出的 Stage 0A 差异 | 核实结论 | Stage 0B 修复方式 |
| --- | --- | --- |
| Fresh Holdout 报告写 `400+7=407`，实际 JSON/CSV 为 `400+11=411` | **属实**：Stage 0A 报告未在新增列错位过滤重跑后同步更新 | 统一代码生成，CSV/JSON/Manifest/报告全部一致为 **`400` 主预留 + `11` 兄弟隔离 = `411`** |
| 未分配 `Rem-TRAIN-single` `17,878` vs `17,882` 差异（差 4 题） | **属实**：即上述 Holdout 兄弟 `11 - 7 = 4` 的联动差值 | 现已按正式冻结状态全量精确核算，见下表总和严格等于 `23,421` |
| 干净候选池 `15,198` vs 摘要 `14,932` 口径差异 | **属实**：加入 `instruction_attribute_swap`（155 题）与 `empty_attribute_entry`（199 题）过滤后纯净池精确为 **`14,932`** | 统一以程序化口径 **`14,932`** 为基线 |
| Hard-Slice-100 已完成 CPU 验证但 CSV 状态仍为 `candidate_pending_cpu_env_verification` | **属实**：验证跑完后未回写注册表与 Manifest | 脚本直接读取 `hard_slice_100_cpu_env_verification.json`，CSV/JSON/Manifest 全部同步为 **`verified_cpu_env_100_of_100`** |
| 4 组 Dev 候选与未分配 `single` 跨角色标题簇冲突（`819280760840` 等） | **属实**：Stage 0A 隔离校验未包含 `dev vs train_pool_v2_single_unallocated` 边 | 升级 `verify_governance_isolation` 强制校验全部 26 组跨角色边，并将全部 Dev/Pilot/Backup 同簇兄弟（Dev 兄弟 **`4`** 题、Pilot 兄弟 **`0`** 题、Backup 兄弟 **`0`** 题）连带隔离，跨角色簇重叠严格归 **0** |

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
| **`dev_sp_256_v1`** | **`frozen_dev_sp_256_v1_and_smoke32`** | **32** | **正式冻结 `Dev-SP-256 v1` 且入选 `Dev-Smoke-32 v1` 功能覆盖子集** |
| **`dev_sp_256_v1`** | **`frozen_dev_sp_256_v1`** | **224** | **正式冻结 `Dev-SP-256 v1` 其余主开发评测题（两项合计 `256` 题）** |
| `dev_sp_256_v1` | `dev_cluster_sibling_quarantine` | 4 | 与正式 `Dev-SP-256 v1` 同标题簇的兄弟商品，连带隔离防训练泄露 |
| `dev_sp_256_candidate_source` | `backup_reserve_unused` | 26 | Stage 0B 替补池未消耗余额（留作未来版本增量修订预备） |
| `dev_sp_256_candidate_source` | `backup_cluster_sibling_quarantine` | 0 | 替补预备池同簇兄弟连带隔离 |
| `hard_slice_candidate` | `verified_cpu_env_100_of_100` | 100 | 正式维护的 `Hard-Slice-100 v1`（100/100 真实 CPU 环境验证通过） |
| `train_pool_v2_official_sp` | `available_train_pool` | 3,223 | 官方 `TRAIN-SP` 扣除 Hard-Slice 后可用训练池（含历史 SFT 与缺陷标记录） |
| `train_pool_v2_single_unallocated` | `available_unallocated_single` | 17,874 | 剩余未分配 `Rem-TRAIN-single`（保留全部 2,913 历史 `teacher_raw/single` 资产） |
| `train_pool_v2_single_unallocated` | `available_unallocated_single_dev_rejected` | 38 | Stage 0B 筛除的 38 道缺陷/歧义 Dev 候选源（零删除，显式标 `dev_stage0b_rejected_source` 留存） |
| **总计** | — | **23,421** | **100% 覆盖、0 重复、0 遗漏** |

---

## 3. 程序化隔离校验结果（`verify_governance_isolation`）

对全部 **23,421** 条注册记录及 **286** 条衍生任务（`Pilot-30` 30 题 + `Dev-SP-256 v1` 256 题）执行五重隔离校验，全部 **PASS（`violation_count = 0`）**：

1. **`unique_task_ids`**：`23,421` 条唯一 `task_id`，`0` 重复、`0` 非法角色。
2. **`pairwise_task_id_disjoint`**：全部治理角色两两 `task_id` 交集严格为 `0`。
3. **`title_cluster_isolation`**：强制检查全部 **26** 组跨角色边界（含 `dev_sp_256_v1`、`pilot_30_source`、`reserved_fresh_holdout_source`、`dev_sp_256_candidate_source` 各自与 `TEST / Hard / TRAIN-SP / unallocated_single` 的两两边界），跨角色标题簇重叠严格为 **`0`**。
   - 连带隔离的 Dev 标题簇兄弟（4 题）：`859910176350, 941918373328, 934941308735, 942909388313`
4. **`exposure_hygiene`**：`Fresh Holdout`、`Pilot-30`、`Dev-SP-256 v1` 及 `Backup Reserve` 的 `in_frozen_sft`、`in_grpo_u50`、`in_teacher_single_raw` 全部严格为 `False`；`Hard-Slice-100` 的学生训练接触严格为 `False`。
5. **`derived_lineage`**：`286` 条衍生任务全部合法溯源至对应角色，`0` 消耗 `TEST` 或 `Fresh Holdout`，`0` 同源跨用途冲突（`Pilot-30` 与 `Dev-SP-256 v1` 源任务完全互斥）。
