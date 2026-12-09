# Phase II 统一工程状态与跨会话接管总入口（WP6 Completed）

> **统一接管说明**：自 WP6 起，此前独立并行的两条工作线（Data Workstream `STAGE_0B_DATA_STATUS.md` 与 Harness Workstream `STATUS_STAGE1A_HARNESS.md`）已正式集成至单一主分支。下一位无上下文 Agent 请直接以本文件作为 Phase II 唯一权威接管入口（两份历史子状态文档已归档保留供追溯）。

| 字段 | 当前状态 |
|---|---|
| **更新时间** | 2026-12-09 CST (+08:00) |
| **当前阶段** | **Phase II WP6 Completed — Integration, Apple GPU Evaluation & Behavioral Research** |
| **状态** | **READY FOR OWNER REVIEW & TEACHER DATA V2 DESIGN DISCUSSION** *(已停止在正式 Teacher Data V2 生产与模型训练之前)* |
| **当前工作树** | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase2-wp6` |
| **当前分支** | `phase2/wp6-integration-and-model-validation`（合入 `phase2/stage0b-eval-dataset-production@7ad9519` + `phase2/stage1a-harness-v2@f6a0023`） |
| **CPU ShopSim + Lucene 环境** | `/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python`（配套 OpenJDK 17） |
| **Apple GPU MLX 推理环境** | `/Users/zzy/Desktop/Coding/shop-rl/.venv-mlx-gpu/bin/python`（`mlx 0.32.5`, `mlx-lm 0.32.2`, Apple M5 Pro 24 GB） |
| **图表与统计 CPU 环境** | `/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu/bin/python`（含 `matplotlib`, `pandas`, `scipy`） |

---

## 一、核心交付物与报告索引

1. **WP6 研究主报告与 Teacher Data V2 建议**：[`docs/phase2/WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md`](../../docs/phase2/WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md)
2. **WP6 工程集成、遗留收尾与 Apple GPU 推理准入报告**：[`docs/phase2/WP6_INTEGRATION_AND_INFERENCE_REPORT.md`](../../docs/phase2/WP6_INTEGRATION_AND_INFERENCE_REPORT.md)
3. **WP6 真实模型交互轨迹案例集（10 组完整案例）**：[`docs/phase2/WP6_BEHAVIORAL_CASEBOOK.md`](../../docs/phase2/WP6_BEHAVIORAL_CASEBOOK.md)
4. **WP6 结构化分析产物与图表**（已入库）：
   - [`experiments/phase2/wp6_model_validation/wp6_master_analysis.json`](../../experiments/phase2/wp6_model_validation/wp6_master_analysis.json)
   - [`experiments/phase2/wp6_model_validation/smoke32_all_runs_paired_table.csv`](../../experiments/phase2/wp6_model_validation/smoke32_all_runs_paired_table.csv)
   - [`experiments/phase2/wp6_model_validation/rep64_v1_vs_v2_default_paired_table.csv`](../../experiments/phase2/wp6_model_validation/rep64_v1_vs_v2_default_paired_table.csv)
   - [`experiments/phase2/wp6_model_validation/dev_rep_64_disjoint_v1.1_manifest.json`](../../experiments/phase2/wp6_model_validation/dev_rep_64_disjoint_v1.1_manifest.json)（64 题互斥代表集任务清单与 4 重哈希）
   - [`experiments/phase2/wp6_model_validation/eval_v2_reports/`](../../experiments/phase2/wp6_model_validation/eval_v2_reports/)（9 组 Evaluation V2 四层配对报告 `.json` + `.md`）
   - [`experiments/phase2/wp6_model_validation/figures/`](../../experiments/phase2/wp6_model_validation/figures/)（2 张汇总图表）
5. **审阅压缩包（位于 `/Users/zzy/Desktop/Coding/shop-rl/`，不含权重/商品库/密钥）**：
   - `/Users/zzy/Desktop/Coding/shop-rl/Phase2-WP6-Review.zip`（全部报告、Casebook、图表、Evaluation V2 报告、配对表、配置、核心 Diff 摘要及各实验轻量化 `eval_identity.json` + `summary.json`）
   - `/Users/zzy/Desktop/Coding/shop-rl/Phase2-WP6-Native-Evaluation-Traces.zip`（9 组真实模型实验 + 3 题准入验证的完整原生 `episodes.jsonl`、`turns.jsonl`、`responses.jsonl`、`eval_identity.json`、`summary.json`、`config.json` 与 `dev_rep_64_disjoint_v1.1.jsonl`）
6. **本机完整原生实验日志资产**（大文件位于仓库外 `/Users/zzy/Desktop/Coding/shop-rl/wp6-local-runs/`，并已打包进审阅 ZIP）：
   - `wp6-a-e1-v1-smoke32/`（32 题 E1 + V1）
   - `wp6-b-e1-v2_default-smoke32/`（32 题 E1 + `v2_default`）
   - `wp6-c-e1-v2_with_buy_remind-smoke32/`（32 题 E1 + `v2_with_buy_remind`）
   - `wp6-d-e1-v2_minimal_guard-smoke32/`（32 题 E1 + `v2_minimal_guard`）
   - `wp6-e1-e0-v1-smoke32/`（32 题 E0 Base + V1）
   - `wp6-e2-e0-v2_default-smoke32/`（32 题 E0 Base + `v2_default`）
   - `wp6-f1-e1-v1-rep64/`（64 题互斥代表集 E1 + V1）
   - `wp6-f2-e1-v2_default-rep64/`（64 题互斥代表集 E1 + `v2_default`）
   - `wp6-g-e1-truthful-m3m5-probe10/`（10 题真实 UI 话术诊断）
   - `admission-probe-3-v2/`（3 题推理准入验证）
7. **本机衍生 MLX 模型资产**（原始权重与 adapter 只读未改，位于 `/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/`）：
   - `qwen3-8b-e1-mlx-q8/`（E1 最终 adapter `7669546d...` 分片 FP32→BF16 合并 + MLX 8-bit `8.116 GiB`）
   - `qwen3-8b-e0-base-mlx-q8/`（Qwen3-8B Base MLX 8-bit `8.116 GiB`）

---

## 二、正式冻结数据与治理边界（已核实零违规）

| 数据角色 | 生效路径 | 题量 | `task_ids_sha256` | `dataset_file_sha256` | 治理状态 |
|---|---|---:|---|---|---|
| **`Dev-SP-256 v1.1`** | `experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl` | 256 | `73265b78...aad497fa7` | `48b4ca78...dfa50b424` | 活跃开发与评测（WP6 已实测 96 题） |
| **`Dev-Smoke-32 v1.1`** | `experiments/phase2/dev_sp_256/dev_smoke_32_v1.1.jsonl` | 32 | `4e0b4758...9433821874` | `681d63bf...c82f498f92` | 快速功能覆盖与消融门禁 |
| **`Hard-Slice-100 v1`** | `experiments/phase2/governance/hard_slice_100_v1_manifest.json` | 100 | — | — | 高难度专项诊断（不入训练池） |
| **`Milestone-TEST-1343`** | 冻结 Phase I 资产 | 1,343 | `5400fccd...1195c4f1` | — | **只读保护**（本轮 0 触碰） |
| **`Fresh Holdout`** | `experiments/phase2/governance/fresh_holdout_reserved_sources.json` | 400+11 | — | — | **严格预留保护**（未生成、0 接触） |
| **`Train Pool V2`** | 见 `task_governance_registry.csv.gz` | 3,222 SP + 14,932 洁净单任务 | — | — | 未来 Teacher Data V2 合规任务池 |

---

## 三、WP6 核心实证速览

- **正式对照（`E1`, `Dev-Smoke-32 v1.1`, `n=32`）**：`V1 = 25.00% (8/32)` → **`v2_default = 46.88% (15/32)`**（`+21.88 pp`, `+8/-1`, McNemar `p=0.0391`，步数 `-18.4%`，耗时 `-20.5%`，输入 tokens `-35.2%`）。
- **模块因果剥离（`E1`, `Smoke-32`）**：`v2_minimal_guard = 28.12%`（M4 消除连点死循环 `max_steps 4→2`），`v2_default = 46.88%`（**M3 独立贡献 `+18.75 pp`**），`v2_with_buy_remind = 46.88%`（M5 v2.1 触发 10 次、0/10 补选）。
- **M3/M5 话术诊断（`WP6-G`, `n=10`）**：如实告知“系统无默认选中，单值项亦需点击”使 10 题成功率从 `10% → 70%`（6/7 由 M3 独立完成），而 M5 补点引发 `S08` 价格跳变 `context_limit` 退化 → **建议 `v2.2` 修订 M3 话术、继续保持 M5 默认关闭**。
- **2×2 能力解耦（`E0 Base` vs `E1 SFT`, `Smoke-32`）**：`E0+V1 = 21.88%`（11 例无效/格式死亡，含 7 例子页暴毙）→ **`E0+v2_default = 53.12%`（`+31.25 pp, p=0.0129`, `100% r_finish`）**，反超 `E1+v2_default (46.88%)`，凸显 Phase I SFT 在语义检索与错品回退上的过度窄化。
- **互斥自然分布泛化（`E1`, `Dev-Rep-64`, `n=64`）**：`V1 = 54.69% (35/64)` → **`v2_default = 62.50% (40/64)`（`+7.81 pp`, `+8/-3`）**；多规格切片 `33.3% → 60.0% (+26.7 pp)`，多值漏选 `5 → 0`，剩余失败中 **`62.5% (15/24)` 为买错商品/缺乏比较回退**。

---

## 四、测试与质量门禁基线

- CPU + 真实 ShopSim + Lucene 单元测试：**220 passed, 4 skipped, 0 failed**（`tests/data/ tests/harness/ tests/rollout/ tests/analysis/ tests/rewards/ tests/env/ tests/tools/ tests/training/test_rollout.py tests/training/test_eval.py`）；
- 数据治理五重隔离校验：`verify_governance_isolation()` **36/36 组跨角色标题簇 0 违规**（`ok=True`）；
- Phase I 冻结合同与历史归档资产：100% 完整保留未修改。

---

## 五、下一步推荐行动（等待项目负责人审阅后启动）

1. 审阅 WP6 主报告、Casebook 与审阅包，确认 **Harness v2.2 轻量修订范围**（M3 单值真实 UI 话术 + M4 交替搜索防环，保持 M5 默认关闭）；
2. 结合 `E0+V2 > E1+V2` 与 `Dev-Rep-64` 失败分布（62.5% 错品/弱回退），拍板 **Teacher Data V2 的采数策略**（Harness V2 观测分布下采集多步对比/回退轨迹 + 旧高价值轨迹重投影复用 + 失败前缀续写/偏好对）；
3. 严守边界：待负责人审阅并正式授权后，再启动任何 Teacher Data V2 生产、远程算力或模型训练。
