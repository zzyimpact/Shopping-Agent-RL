# Phase II Stage 0B（数据工作线）— 独立状态与 WP6 接管记录

> **并行协作隔离说明**：本文件为 Stage 0B 数据工作线（WP1–WP3 + Closeout `v1.1`）独立维护的进度与接管文档，**未修改**共享 `collab/phase2/STATUS.md`、`docs/phase2/PHASE2_ROADMAP.md` 或另一并行工作线负责的 Harness/rollout/evaluator 核心文件（`src/rollout/*`、`src/training/*`），以确保 WP6 合并零冲突。

| Field | Value |
| --- | --- |
| Last updated | 2026-12-08 CST (+08:00) |
| Workstream | **Stage 0B Closeout — Dev-SP-256 v1.1 Quality Patch & Governance v2.1 Freeze** |
| Status | **STAGE 0B CLOSEOUT COMPLETED — FROZEN `dev_sp_256_v1.1` / `dev_smoke_32_v1.1` / `hard_slice_100_v1` & READY FOR WP6** |
| Isolated Worktree | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase2-stage0b-data` |
| Branch | `phase2/stage0b-eval-dataset-production` |
| Base Commit (Stage 0A) | `fbbdfba` (`origin/phase2/stage0a-pilot-and-eval-foundation`) |
| Archived Stage 0B v1 Commit | `d618b51` (`dev_sp_256_v1` / `dev_smoke_32_v1` 完整保留未覆盖) |
| Archived Version A Reference | `Shopping-Agent-RL-phase2-stage0b-agy` (`phase2/stage0b-eval-dataset-production-agy@65e6142`，不再作为正式 Dev 维护，历史接触 281 题已永久记入治理注册表) |
| CPU ShopSim + Lucene Venv | `/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python` |

---

## 1. 正式冻结版本与版本锚点（WP6 消费入口）

| 数据角色 | 正式冻结文件（WP6 请直接加载） | 题量 | `task_ids_sha256` | 归档历史快照（保留未删） |
| --- | --- | ---: | --- | --- |
| **`Dev-SP-256 v1.1`（当前生效）** | `experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl` + `dev_sp_256_v1.1_manifest.json` | **256** | `73265b788293f3b8c1d7d7e57f7601b2e90236d73e158ba61348222aad497fa7` | `dev_sp_256_v1.jsonl` (`13c7939c...`, `d618b51`) |
| **`Dev-Smoke-32 v1.1`（当前生效）** | `experiments/phase2/dev_sp_256/dev_smoke_32_v1.1.jsonl` + `dev_smoke_32_v1.1_manifest.json` | **32** | `4e0b4758235ceefce3deb7d937b3700bd6fe3f41ff26eb0e2df0cb9433821874` | `dev_smoke_32_v1.jsonl` (`d618b51`) |
| **`Hard-Slice-100 v1`** | `experiments/phase2/governance/hard_slice_100_v1_manifest.json` | **100** | 同步治理 v2.1（同簇兄弟 `717784191483` 已从训练池隔离） | — |
| **`Pilot-30`（造题回归资产）** | `experiments/phase2/pilot_30/pilot_30_tasks.jsonl` | **30** | 独立保留，0 混入正式 Dev | — |
| **`Fresh Holdout`（预留源池）** | `experiments/phase2/governance/fresh_holdout_reserved_sources.json` | **400+11** | 未生成、0 接触（含与版本 A 交集 = 0） | — |

---

## 2. 工作包完成矩阵（WP1–WP3 + Closeout v1.1）

| 阶段 / WP | 交付内容 | 状态 | 核心产物与验证证据 |
| --- | --- | --- | --- |
| **WP1** | 官方 `TRAIN-SP`（3,323 题）参考数据画像 + Pilot-30 核实 | **Done** | `experiments/phase2/train_sp_profile/` + Closeout 边界感知重跑 `experiments/phase2/dev_sp_256/profile_v1_1/`（短 token 边界修正对官方全集聚合指标影响 `< 0.8 pp`，WP1 核心画像结论稳健） |
| **WP2 (v1)** | Spec V2 + `Dev-SP-256 v1` + `Dev-Smoke-32 v1` + 审阅手册 | **Done (Archived)** | `d618b51`，全量 v1 文件原样保留作历史基线 |
| **Closeout v1.1** | 定向质量修订、严格 GT-Free 盲审协议升级与短 token 边界修复 | **Done (Active)** | `DEV_SP_256_V1_1_QUALITY_PATCH_REPORT.md`、`DEV_SP_256_V1_1_CHANGED_TASKS_REVIEW.md`、`dev_sp_256_v1.1_patch_changelog.json`、`dev_sp_256_v1.1_blind_reaudit_archive.json`、`dev_sp_256_v1.1_cpu_env_verification.json`、`docs/phase2/TASK_PRODUCTION_SPEC_V2.md`（新增 Spec V2.1 Closeout 补遗）：<br>• 全量复核 68 道单值规格题 + 7 道重点题：替换 6 题（`D042/D084/D148/D165/D207/D239`），保留 `D178`，同步更新 Smoke-32 `S12/D042`，拦截 1 道源价笔误替补 `936546841203`；<br>• 重写 `build_blind_review_input()` 彻底 GT-Free（100% 全量选项、0 GT 采样）+ 独立后置 `compare_blind_judgment_to_gt()`；6 题新替换 **6/6 Fidelity PASS + 6/6 GT-Free Blind PASS**，39 题保留长列表/边界题 **38/39 GT-Free Blind PASS**（唯一保守告警 `D038` 经原 SKU 单价核实 ¥120 vs ¥300 无歧义并透明留档）；<br>• 本地 CPU `WebAgentTextEnv + Lucene` 256/256 `env_solvable`（`r_succ=1.0`，0 兜底查询，255/256 可见词 Top-20） |
| **WP3 / Gov v2.1** | 数据治理注册表 v2.1 对账、Hard-Slice 兄弟隔离与版本 A 留档 | **Done** | `src/data/task_governance.py`、`scripts/phase2/reconcile_stage0b_governance.py`、`experiments/phase2/governance/{task_governance_registry.csv.gz,governance_summary.json,stage0b_version_a_exposure_record.json,GOVERNANCE_AND_ISOLATION_REPORT.md}`：<br>• 23,421 条唯一 ASIN 100% 精确对账、0 删除；<br>• 隔离 Hard-Slice 同簇兄弟 `717784191483`（`tc_f2d3cb8cc7`），五重隔离校验 **36 组跨角色边界 0 违规**；<br>• 永久记录版本 A 281 题历史接触（3 列布尔字段 + 独立 JSON 报告） |

---

## 3. 与并行 Harness V2 工作线的接口约定（零冲突适配层）

- **模块路径**：`src/data/phase2_dataset_loader.py`（配套单测 `tests/data/test_phase2_dataset_loader.py`）
- **已验证 `v1.1` 加载调用**：
  1. `load_phase2_dataset(Path("experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"))` → 返回 256 条已脱敏任务；
  2. `load_smoke_subset(Path("experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"), Path("experiments/phase2/dev_sp_256/dev_smoke_32_v1.1_manifest.json"))` → 按 `S01..S32` 顺序返回 32 条任务；
  3. `apply_synthesized_overlay_to_product(product, overlay, verify_gt_sha256=True)` → 不原地修改冻结 catalog，带 SHA-256 强校验注入 `instruction_simple` 与 `user_persona`。
- **代码边界确认**：本分支仅修改 `src/data/`、`scripts/phase2/`、`tests/data/`、`docs/phase2/TASK_PRODUCTION_SPEC_V2.md`、`collab/phase2/STAGE_0B_DATA_STATUS.md` 与 `experiments/phase2/{train_sp_profile,dev_sp_256,governance}/`，**未触碰** `src/rollout/`、`src/training/`、`src/analysis/`、`collab/phase2/STATUS.md` 或任何 Phase I 冻结契约。

---

## 4. 已知边界与 WP6 启动清单

1. **严守 Stage 0B 算力边界**：全程 0 GPU/NPU/Apple GPU 使用、0 真实模型推理；`Dev-SP-256 v1.1` 与 `Dev-Smoke-32 v1.1` 在固定 `E1` / `E3` 模型上的真实成功率校准留待 WP6。
2. **明确的作用域说明**：单商品页 GT-Free 盲审仅验证目标商品规格结构上的可见需求无歧义与无单值冲突，不宣称 23,421 商品库全局唯一性；词面 `classify_goal_option_cue`（已升级边界感知匹配）仍属启发式统计工具。
3. **测试与校验基线**：
   - CPU 全量单元测试：`tests/data/ tests/rollout/ tests/analysis/ tests/rewards/ tests/env/ tests/tools/ tests/training/test_rollout.py tests/training/test_eval.py` → **189 passed, 4 skipped, 0 failed**；
   - `verify_governance_isolation()` → **36 组跨角色标题簇边界 0 违规**；
   - `tools/handoff.py --verify --base origin/phase2/stage0a-pilot-and-eval-foundation` → 提交前全量验证通过。
4. **WP6 推荐启动顺序**：
   - 将 `phase2/stage0b-eval-dataset-production` 与并行 Harness V2 分支合并至集成工作分支；
   - 运行 `pytest` + `reconcile_stage0b_governance.py` 复核零冲突；
   - 先用 `dev_smoke_32_v1.1` 做端到端 Harness V2 冒烟与日志核对；
   - 再在授权算力上对 `dev_sp_256_v1.1` 与 `hard_slice_100_v1` 跑 `E1` 基线校准与 Harness V2 消融。
