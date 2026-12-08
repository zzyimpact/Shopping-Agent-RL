# Phase II Stage 0B（数据工作线）独立进度与 WP6 接管单

> **并行协作隔离说明**：本文件专属于 **Stage 0B 数据工作线（WP1–WP3）**，未改动公共 `collab/phase2/STATUS.md`、`collab/phase2/README.md` 或 `docs/phase2/PHASE2_ROADMAP.md`，也未改动另一并行工作线负责的 Harness V2 核心代码（`src/rollout/`、`src/training/`），确保 WP6 集成零冲突。

---

## 1. Git 与环境基线

| 字段 | 值 |
|---|---|
| 独立 Worktree | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase2-stage0b-agy` |
| 分支名称 | `phase2/stage0b-eval-dataset-production-agy` |
| Base Commit（Stage 0A 基线） | `fbbdfbaf2348e35d48032f4482c303557b50f336` (`fbbdfba`) |
| 关键提交索引 | `dd6b701` (WP1 画像与 Spec V2) → `920d0f1` (WP2 Dev-SP-256 v1 与 Smoke-32 v1) → `e5f7da5` (WP3 23,421 治理同步与接管单) → 本收尾验证提交 |
| 测试与门禁结果 | ① 定向 CPU + 上游 ShopSimulator Pytest：**191 passed, 0 failed, 4 skipped** (`5.83s`)；② 官方 `tools/handoff.py --verify --base origin/phase2/stage0a-pilot-and-eval-foundation`：**351 passed, 0 regression, 冻结合同未改动, 密钥未发现, 验证：通过** |
| CPU ShopSim + Lucene 环境 | `/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python`（OpenJDK 17 + Pyserini 0.17.1 + 上游 ShopSimulator，纯 CPU） |
| 资源与边界合规 | 0 GPU/NPU/Apple GPU、0 远程服务器、0 付费 LLM API、0 真实模型推理/训练、0 修改 Phase I 冻结合同、0 生成 Fresh Holdout |

---

## 2. WP1–WP3 完成状态总览

| 工作包 | 状态 | 核心交付物与实证结果 |
|---|---|---|
| **WP1：官方 TRAIN-SP 数据画像** | **已完成** | `docs/phase2/OFFICIAL_TRAIN_SP_DATA_PROFILE.md`、`scripts/phase2/profile_official_train_sp.py`、`experiments/phase2/stage0b_profile/{official_train_sp_profile.json,cohort_comparison_table.csv,retrieval_study_details.json,qualitative_cases_excl_hardslice.json}` — 全量 3,323 题统一口径统计 + 全量 3,323 题 CPU Lucene S1–S5 检索基准（0 抽样误差），修复 `兴趣偏好.商品属性偏好` 嵌套路径 bug，直接驱动 6 项 V1→V2 规范升级 |
| **WP2：规范修订与 Dev-SP-256 正式生产** | **已完成（冻结 v1）** | `docs/phase2/TASK_PRODUCTION_SPEC_V2.md`、`experiments/phase2/dev_sp_256/{dev_sp_256_v1.jsonl,dev_sp_256_manifest.json,dev_smoke_32_v1.jsonl,dev_smoke_32_manifest.json,dev_sp_256_attempts_log.jsonl,dev_sp_256_cpu_env_verification.json,dev_sp_256_distribution_comparison.{json,csv},DEV_SP_256_QUALITY_AND_DISTRIBUTION_REPORT.md,few_shot_examples_v2.json,review_books/REVIEW_BOOK_PART{1..4}_*.md}` — **256/256 V2 自动门禁 PASS、256/256 独立 Fidelity PASS、256/256 独立 Blind 精确命中（255 high/med + 1 `low_conf` 透明保留）、256/256 本地 CPU `WebAgentTextEnv` + Lucene Oracle `R_succ=1.0`**；规格 `exclusive_persona` 校准至 `35.19%`（官方 `38.72%`），搜索词均长 `12.44` 字（官方 `12.22` 字），`S1` 盲检索 Hit@1 `26.56%`（官方 `28.50%`） |
| **WP3：数据治理修复与正式冻结** | **已完成（0 违规）** | `src/data/task_governance.py`、`scripts/phase2/build_task_governance.py`、`experiments/phase2/governance/{task_governance_registry.csv.gz,governance_summary.json,GOVERNANCE_AND_ISOLATION_REPORT.md,*_sources.json,hard_slice_100_candidates.json}` — 彻底修复全部 5 项 Stage 0A 治理同步隐患（Holdout 400+11=411、干净池口径 14,932、Hard-Slice-100 锁定原 ID 并同步为 `verified_cpu_env_100_of_100`、隔离 4 道 Dev 同簇兄弟与 1 道 Hard-Slice 同簇兄弟，全 20 组跨角色边界 + 286 衍生任务 0 冲突） |

---

## 3. 与 Harness V2 工作线（WP4–5）的接口约定与潜在合并点

本工作线**未改动** `src/rollout/`、`src/training/`、`src/analysis/` 或 `scripts/eval_policy.py` 等 Harness/Rollout 核心代码。为确保 WP6 无缝对接，约定如下只读消费契约：

1. **正式题集加载格式（`dev_sp_256_v1.jsonl` / `dev_smoke_32_v1.jsonl`）**：
   - 每行一条 JSON 对象，稳定主键为 `task_id`（即 `Catalog-Fine` 唯一 `asin`）与顺序编号 `dev_seq`（`D001`–`D256`）/`smoke_seq`（`S01`–`S32`）；
   - **Overlay 加载协议**：读取冻结底层 `catalog-fine-runtime.json` 对应 `asin` 后，仅在内存中将 `instructions[0]["instruction_simple"]` 替换为记录中的 `instruction_simple`，将 `user_persona` 替换为记录中的 `user_persona`（永不修改冻结 `catalog-fine-runtime.json` 磁盘文件，可直接复用 `scripts/phase2/verify_tasks_cpu_env.py` 的 overlay 方式或由 Harness V2 加载器适配）；
   - **严禁泄漏进 Policy 输入的字段**：`original_instruction`、`goal_attributes`、`goal_options`、`split_rationale`、`ground_truth_sha256`、`auto_validation`、`semantic_review`、`quality_notes`、`source_meta` 仅限离线评估/分析使用，加载进 Policy 前必须调用 `sanitize_persona()` + `assert_no_evaluator_leakage()`；
   - **离线评测真值校验**：消费端可选校验 `ground_truth_fingerprint(catalog_item) == record["ground_truth_sha256"]`，确保底层商品库与题集版本严格匹配。
2. **Manifest 消费格式**：
   - `dev_sp_256_manifest.json`、`dev_smoke_32_manifest.json`、`hard_slice_100_candidates.json` 均提供顶层 `tasks` 列表（每项含 `task_id`）及 `task_ids_sha256`，可直接兼容现有 manifest 读取逻辑。
3. **WP6 合并零冲突预期**：
   - 本分支仅修改/新增 `src/data/{task_governance,task_synthesis}.py`、`tests/data/test_task_{governance,synthesis}.py`、`scripts/phase2/*`、`docs/phase2/{OFFICIAL_TRAIN_SP_DATA_PROFILE,TASK_PRODUCTION_SPEC_V2}.md`、`experiments/phase2/{stage0b_profile,dev_sp_256,governance}/` 与本接管单；
   - 若 Harness V2 工作线未改动 `src/data/`，WP6 合并预期为干净合并（唯一需留意 `scripts/phase2/verify_tasks_cpu_env.py` 的 1 行 `JAVA_TOOL_OPTIONS` 默认值优化）。

---

## 4. 已知限制与 WP6 接管建议

1. **未开展真实模型难度校准（遵守 Stage 0B 边界）**：本轮严格 0 GPU/NPU/真实模型推理；`Dev-SP-256 v1` 在统计分布与 Lucene 检索难度上高度贴近官方 `TRAIN-SP`，但真实模型（如 `E1`）在 `Dev-SP-256`、`Dev-Smoke-32` 与 `Hard-Slice-100` 上的实际成功率与失败谱需留待 WP6 联调后首次基线实测确认。
2. **2 题透明保留的已知边界**：`D170 (720313668176)` 依赖标题兜底查询（可见词未进 BM25 Top-150），`D206 (852152025109)` 盲解精确命中但置信度 `low`；均已在 `quality_notes` 与审阅手册中显式标出，WP6 分析误差时可单独切片观察。
3. **版本修订纪律**：若负责人审阅 256 题手册后发现个别题需修订，应发布 `dev_sp_256_v1.1` 并记录变更单，不静默覆写 `dev_sp_256_v1`。
4. **WP6 启动前检查清单**：
   - 确认本项目负责人完成对 `Phase2-Stage0B-Dataset-Review.zip` 的审阅；
   - 合并本分支与 Harness V2 分支至集成工作区，跑通全量 CPU 测试与 `Dev-Smoke-32` 端到端冒烟，再按授权推进真实模型基线评测。
