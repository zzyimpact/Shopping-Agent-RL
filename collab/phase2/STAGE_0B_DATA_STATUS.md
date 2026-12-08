# Phase II Stage 0B（数据工作线）— 独立状态与 WP6 接管记录

> **并行协作隔离说明**：本文件为 Stage 0B 数据工作线（WP1–WP3）独立维护的进度与接管文档，**未修改**共享 `collab/phase2/STATUS.md`、`docs/phase2/PHASE2_ROADMAP.md` 或另一并行工作线负责的 Harness/rollout/evaluator 核心文件（`src/rollout/*`、`src/training/*`），以确保 WP6 合并零冲突。

| Field | Value |
| --- | --- |
| Last updated | 2026-12-08 CST (+08:00) |
| Workstream | **Stage 0B — Official Data Profiling (WP1), Dev-SP-256 Production (WP2) & Governance Freeze (WP3)** |
| Status | **STAGE 0B COMPLETED — FROZEN `dev_sp_256_v1` / `dev_smoke_32_v1` / `hard_slice_100_v1` & STOPPED BEFORE WP6** |
| Isolated Worktree | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase2-stage0b-data` |
| Branch | `phase2/stage0b-eval-dataset-production` |
| Base Commit | `fbbdfba` (`origin/phase2/stage0a-pilot-and-eval-foundation`) |
| CPU ShopSim + Lucene Venv | `/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python` |

---

## 1. 工作包完成矩阵（WP1–WP3）

| WP | 交付内容 | 状态 | 核心产物与验证证据 |
| --- | --- | --- | --- |
| **WP1** | 官方 `TRAIN-SP`（全量 3,323 题）参考数据画像 + Pilot-30 15 题线索独立核实 | **Done** | `scripts/phase2/profile_official_train_sp.py`、`experiments/phase2/train_sp_profile/{OFFICIAL_TRAIN_SP_DATA_PROFILE.md,train_sp_profile_summary.json,dataset_profile_comparison.csv,per_task_diag_*.csv.gz}`；修复 `classify_goal_option_cue` 嵌套 `尺码偏好` Bug、升级中文数字预算解析器 V2、修正 `SimServer` 精确分词并分列盲搜三策略与 Oracle 上界 |
| **WP2** | 修订规范 Spec V2 + 洁净 Few-shot + 正式生产 `Dev-SP-256 v1` + 双视角独立审核 + CPU 环境验证 + `Dev-Smoke-32 v1` | **Done** | `docs/phase2/TASK_PRODUCTION_SPEC_V2.md`、`experiments/phase2/dev_sp_256/{dev_sp_256_v1.jsonl,dev_sp_256_v1_manifest.json,dev_smoke_32_v1.jsonl,dev_smoke_32_v1_manifest.json,few_shot_examples_v2.json,source_prescreening_log.json,dev_sp_256_attempts_log.jsonl,dev_sp_256_dual_review_summary.json,dev_sp_256_cpu_env_verification.json,DEV_SP_256_DISTRIBUTION_AND_QUALITY_REPORT.md,review_handbook/}` — **256/256 自动门禁通过、256/256 独立 Fidelity 保真审核通过（253 pass + 3 minor）、256/256 独立 Blind 盲解精确命中真值规格、256/256 本地 CPU `WebAgentTextEnv + Lucene` 环境可解（0 兜底查询、255/256 可见词 Top-20）** |
| **WP3** | 数据治理注册表同步修复、跨角色标题簇隔离与正式版本冻结 | **Done** | `src/data/task_governance.py`、`scripts/phase2/reconcile_stage0b_governance.py`、`experiments/phase2/governance/{task_governance_registry.csv.gz,governance_summary.json,fresh_holdout_reserved_sources.json,hard_slice_100_candidates.json,hard_slice_100_v1_manifest.json,GOVERNANCE_AND_ISOLATION_REPORT.md}` — 修复全部 5 项 Stage 0A 差异（Holdout 400+11=411、纯净池 14,932、Hard-Slice 同步 `verified_cpu_env_100_of_100`、4 道 Dev 同簇兄弟连带隔离、26 组跨角色边界隔离校验 **0 违规**） |

---

## 2. 与并行 Harness V2 工作线的接口约定（零冲突适配层）

为避免与并行 Harness V2 工作线在 `src/rollout/` 与 `src/training/eval.py` 发生代码冲突，本工作线提供独立数据加载与内存覆盖适配模块：

- **模块路径**：`src/data/phase2_dataset_loader.py`（配套单测 `tests/data/test_phase2_dataset_loader.py`）
- **核心 API**：
  1. `load_phase2_dataset(path: Path, *, subset_task_ids: set[str] | None = None) -> list[dict[str, Any]]`
     - 支持读取 `dev_sp_256_v1.jsonl`、`dev_smoke_32_v1.jsonl`、`hard_slice_100_v1_manifest.json`、`pilot_30_tasks.jsonl`；加载时自动对 `user_persona` 执行 `sanitize_persona()`。
  2. `load_smoke_subset(dev_jsonl_path: Path, smoke_manifest_path: Path) -> list[dict[str, Any]]`
     - 按 Manifest 固定顺序（`S01..S32`）从 `dev_sp_256_v1.jsonl` 切出 `Dev-Smoke-32 v1`。
  3. `apply_synthesized_overlay_to_product(product: dict[str, Any], overlay: Mapping[str, Any], *, verify_gt_sha256: bool = True) -> dict[str, Any]`
     - **绝不原地修改**冻结的 `catalog-fine-runtime.json`；返回注入 `instruction_simple` 与脱敏 `user_persona` 的浅拷贝商品字典，并可选强校验 `ground_truth_sha256`。
- **WP6 接入建议**：
  - 评估器（`eval_policy.py` 或 Harness V2 runner）只需在加载 Phase II 合成题集时调用 `apply_synthesized_overlay_to_product()` 即可直接复用现有 `WebAgentTextEnv(observation_mode="text", if_persona=True)` 与本地/远程 Lucene 索引；
  - 若运行 `Hard-Slice-100 v1`，直接按 `hard_slice_100_v1_manifest.json` 中的 `task_id` 列表过滤官方 `train_single_persona` 即可，无需 overlay。
- **潜在冲突提示**：本工作线仅修改了 `src/data/`、`scripts/phase2/`（新增/仅修改 `verify_tasks_cpu_env.py`）、`tests/data/`、`docs/phase2/TASK_PRODUCTION_SPEC_V2.md` 与 `experiments/phase2/{train_sp_profile,dev_sp_256,governance}/`，**未触碰** `src/rollout/`、`src/training/`、`src/analysis/`、`collab/phase2/STATUS.md`。唯一可能交汇点为 `scripts/phase2/verify_tasks_cpu_env.py`（若另一分支也修改该脚本，WP6 合并时保留本分支精确 `q.split()` 分词与双口径盲搜统计即可）。

---

## 3. 已知限制与 WP6 接管清单

1. **尚未进行真实模型推理校准（严守 Stage 0B 边界）**：本轮严格 0 GPU/NPU/Apple GPU 使用、0 真实模型推理；`Dev-SP-256 v1` 与 `Dev-Smoke-32 v1` 仅完成了自动门禁、双视角独立语义复核及本地 CPU 环境/BM25 检索验证，其在固定 `E1` / `E3` 模型上的真实成功率分布留待 WP6 集成后实测。
2. **版本变更纪律**：若负责人在人工审阅 `review_handbook/` 后发现个别题目需修订，请以 `dev_sp_256_v1.1` 新版本显式记录变更（使用剩余 26 道干净替补池 `backup_reserve_unused`），切勿静默覆盖 `v1` 文件。
3. **3 题 Fidelity `minor_issue` 留档透明呈现**：`D184`、`D225`、`D255` 在 Round 2 Fidelity 审核中四项核心保真/反注入全过，仅因轻微风格/标签措辞标为 `minor_issue`，已在审阅手册中显式标出供负责人查验。
4. **WP6 推荐启动顺序**：
   - 将 `phase2/stage0b-eval-dataset-production` 与 Harness V2 分支合并至集成工作分支；
   - 运行 `pytest` + `verify_governance_isolation`；
   - 先用 `Dev-Smoke-32 v1` 做端到端 Harness V2 冒烟与日志核对；
   - 再在授权算力上对 `Dev-SP-256 v1` 与 `Hard-Slice-100 v1` 跑 `E1` 基线校准与 Harness V2 消融。
