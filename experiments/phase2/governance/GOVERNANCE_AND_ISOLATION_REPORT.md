# Phase II 数据治理、正式题集冻结与隔离校验报告（Stage 0B 同步版）

- **治理版本**：`phase2-task-governance-v1`（Stage 0B 全量同步，`seed=20261208`）
- **生成与复现脚本**：`scripts/phase2/build_task_governance.py`（核心模块 `src/data/task_governance.py`，单测 `tests/data/test_task_governance.py`）
- **资产覆盖**：`Catalog-Fine` 全部 **23,421** 条唯一 ASIN 任务（零删除任何历史资产、源缺陷题或历史 Teacher 轨迹，全部保留并显式打标）。
- **一致性声明**：本报告所有数字均直接源自同步后的 `governance_summary.json`、`task_governance_registry.csv.gz` 与全部 Manifest 文件，**四者 100% 严格一致**。

---

## 1. Stage 0A 历史治理差异核实与 WP3 修复记录

针对 Stage 0A 人工审阅发现的 5 项治理同步隐患，已逐项查明根因并通过程序化重建彻底修复：

| # | Stage 0A 发现的不一致 | 根因核实 | Stage 0B WP3 修复结果 |
|---|---|---|---|
| 1 | Holdout 同簇隔离兄弟：报告写 `7`（总 `407`），JSON/CSV 为 `11`（总 `411`） | Stage 0A 报告未在最终一轮重跑后同步更新 | 确认真实同簇兄弟为 **`11`** 题（`400 + 11 = 411`），报告、JSON、CSV、Manifest 全部统一为 **`411`** |
| 2 | 未分配 single 数量：`17,878` vs `17,882` | 与第 1 项 4 题差额同源（11 - 7 = 4） | 随 Stage 0B Dev 冻结、4 题 Dev 簇隔离与 25 题源缺陷归位，四处产物统一同步为 **`17,897`**（`17,872` 可用 + `25` 源缺陷打标保留） |
| 3 | 干净候选池：`15,198` vs `14,932` | 统计口径层级不同：`18,639` Rem-TRAIN-single → 扣接触与结构缺陷 `15,109` → 扣官方 SP/TEST 标题簇 `15,000` → 再扣 `teacher_raw/single` 标题簇 **`14,932`** | 统一以最严格零接触零簇重叠口径 **`14,932`** 为准，并在报告中完整列明逐层过滤数字 |
| 4 | Hard-Slice-100 CSV 状态仍为 `candidate_pending_cpu_env_verification` | Stage 0A 跑完 CPU 验证后未回写治理注册表 | `build_task_governance.py` 接入 `--hard-slice-cpu-ver` 自动同步并锁定原 100 题 ID，CSV/JSON/Manifest 全部统一为 **`verified_cpu_env_100_of_100`** |
| 5 | 4 对 Dev 候选与未分配训练池存在跨角色标题簇重叠（`819280760840/859910176350` 等） | `verify_governance_isolation` 原先未对 Dev/Pilot/Hard-Slice vs 训练池执行标题簇拦截 | 扩展 `verify_governance_isolation` 覆盖全部 **20 组**跨角色边界；自动隔离 **4 道 Dev 同簇兄弟**（`dev_cluster_sibling_quarantine`）及 **1 道 Hard-Slice 同簇兄弟**（`717784191483`，`hard_slice_cluster_sibling_quarantine`），跨角色标题簇重叠严格归 **`0`** |

---

## 2. 全库 23,421 任务治理角色与保护边界总览（与 CSV/JSON 100% 同步）

| 治理角色 (`governance_role`) | 状态 (`role_status`) | 数量 | 使用纪律与隔离边界 |
|---|---|---:|---|
| `milestone_test_1343` | `protected_milestone_readonly` | **1,215** | 官方 `TEST-SP` 里程碑冻结基准（不参与日常调优） |
| `milestone_test_1343` | `protected_historical_anchor` | **128** | `Fixed-128` 退出日常调优，仅保留历史对齐锚点价值 |
| `rem_test_single_116` | `protected_test_side_readonly` | **116** | 官方 `TEST` 侧剩余 `single`，保留 `TEST` 身份不用于训练/开发扩张 |
| `reserved_fresh_holdout_source` | `reserved_source_not_generated` | **400** | 预留独立 Fresh Holdout 主源（本轮不生成、不触碰） |
| `reserved_fresh_holdout_source` | `reserved_cluster_sibling_quarantine` | **11** | 与 400 主源同标题簇的兄弟商品，连带隔离防间接接触 |
| `pilot_30_source` | `stage0a_pilot_selected` | **30** | Stage 0A 30 题试点源，单独保留作造题流程质量回归资产（不并入 Dev） |
| `dev_sp_256_candidate_source` | `frozen_dev_sp_256_v1` | **224** | **Stage 0B 正式冻结 `Dev-SP-256 v1`**（主集非 Smoke 部分） |
| `dev_sp_256_candidate_source` | `frozen_dev_sp_256_smoke32_v1` | **32** | **Stage 0B 正式冻结 `Dev-Smoke-32 v1`**（属 `Dev-SP-256 v1` 子集，合计 **256 题**） |
| `dev_sp_256_candidate_source` | `candidate_backup_unused_reserved` | **41** | 预留替补池中尚未消耗的洁净备用源 |
| `dev_sp_256_candidate_source` | `dev_cluster_sibling_quarantine` | **4** | 与冻结 Dev 同标题簇的 4 道未分配兄弟（`859910176350`, `941918373328`, `942909388313`, `934941308735`），连带隔离防训练接触 |
| `hard_slice_candidate` | `verified_cpu_env_100_of_100` | **100** | 官方 `TRAIN-SP` 未训练 Teacher 全败困难切片（100/100 CPU 真实环境验证，原 100 题 ID 锁定不变） |
| `hard_slice_candidate` | `hard_slice_cluster_sibling_quarantine` | **1** | 与 Hard-Slice `710123990517` 同簇的 `717784191483`，连带隔离防进入训练 |
| `train_pool_v2_official_sp` | `available_train_pool` | **3,222** | 官方 `TRAIN-SP` 扣除 Hard-Slice 100 及 1 道同簇隔离兄弟后的可用训练池 |
| `train_pool_v2_single_unallocated` | `available_unallocated_single` | **17,872** | 剩余未分配 `Rem-TRAIN-single`（保留全部 2,913 历史 `teacher_raw/single` 及质量标记题） |
| `train_pool_v2_single_unallocated` | `dev_source_defect_rejected_retained` | **25** | Stage 0B Dev 预筛/双审/CPU 门禁拒收的上游源缺陷题（全部打标保留不删除，可供未来 Task Repair 研究） |
| **总计** | — | **23,421** | **100% 覆盖、0 重复、0 遗漏、0 违规** |

---

## 3. 程序化隔离与谱系校验结果（`verify_governance_isolation`）

对全库 23,421 条注册记录及全部 **286 道衍生任务**（`Dev-SP-256 v1` 256 题 + `Pilot-30` 30 题）执行强校验，全部 **PASS（0 违规）**：
1. **`unique_task_ids`**：23,421 条唯一 `task_id`，0 重复、0 非法角色；
2. **`pairwise_task_id_disjoint`**：全部 8 个治理角色两两严格零交集；
3. **`title_cluster_isolation`**：全部 **20 组**跨用途边界（Holdout / Pilot / Dev / Hard-Slice 之间及各自对训练池）标题簇重叠严格为 **`0`**；
4. **`exposure_hygiene`**：Holdout、Pilot-30、Dev-SP-256 全部 0 历史 SFT / GRPO / `teacher_raw/single` 接触；Hard-Slice-100 全部 0 学生训练接触；
5. **`derived_lineage`**：全部 **286 道衍生任务**（256 Dev + 30 Pilot）溯源合法、0 消耗 `TEST`/`Holdout`、0 复用 `Pilot-30` 入 `Dev-SP-256`、0 同源多角色冲突。

---

## 4. 产物清单（`experiments/phase2/governance/`）

- `task_governance_registry.csv.gz`：全库 23,421 题最新同步治理总表
- `governance_summary.json`：全量统计摘要与 5 重隔离校验 JSON
- `fresh_holdout_reserved_sources.json`：400 主源 + 11 隔离兄弟（总 411，未生成）
- `pilot_30_sources.json`：30 题试点源（独立回归资产）
- `dev_sp_256_candidate_sources.json`：256 冻结 Dev-SP-256 源（含 32 Smoke）+ 41 备用 + 4 簇隔离兄弟
- `hard_slice_100_candidates.json`、`hard_slice_screening.json`、`hard_slice_100_cpu_env_verification.json`：维护后的 Hard-Slice-100（状态已同步为 `verified_cpu_env_100_of_100`）
