# Phase II 统一工程状态与跨会话接管总入口（Harness V2.2 Frozen · Mainline Consolidated）

> **权威接管说明**：Phase II 多分支并行阶段已正式结束，全部已认可的 Phase II 成果与 **Harness V2.2** 已合入唯一活跃主线 **`main`**，本机默认工作目录已统一为 **`/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL`**。下一位无上下文 Agent 请直接以本文件作为唯一权威接管入口。

| 字段 | 当前状态 |
|---|---|
| **更新时间** | 2026-12-10 CST (+08:00) |
| **当前阶段** | **Phase II — Harness V2.2 Frozen & Repository Consolidated** |
| **状态** | **READY FOR FULL `Dev-SP-256 v1.1` DEV EVALUATION (E0 Base & E1 SFT, 256×2 = 512 episodes)** |
| **唯一活跃项目目录** | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL` |
| **唯一活跃开发分支** | `main`（已与 `origin/main` 同步） |
| **Harness V2.2 冻结版本** | `v2.2-v2_default`（代码冻结 commit：`c31475b`，`harness_config_sha256`：`7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9`） |
| **历史 WP6 V2.1 追溯标签** | `phase2-wp6-v2.1`（commit `fd79f4d`） |
| **CPU ShopSim + Lucene 环境** | `/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python`（配套 OpenJDK 17） |
| **Apple GPU MLX 推理环境** | `/Users/zzy/Desktop/Coding/shop-rl/.venv-mlx-gpu/bin/python`（`mlx 0.32.5`, `mlx-lm 0.32.2`, Apple M5 Pro 24 GB） |
| **图表与统计 CPU 环境** | `/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu/bin/python` |

---

## 一、Harness V2.2 修订摘要（相对 WP6 V2.1）

保持 M1–M5 总体架构不变，基于 WP6 真实模型证据完成两项保守修订与正式版本冻结：

1. **M3 真实 UI 机制话术修订**（`src/harness/state_echo.py`）：
   - 取消易诱导误解的 `仅1个有效项` 措辞，改为逐组标明 `未选中` 及单值组 `未选中；仅1个可选项 'X'，不会自动选中`；
   - 存在未选规格组时附加紧凑 `[规格说明]`：明确“系统不会自动选中任何规格（即使该组仅有1个可选项）；如用户需求涉及该规格，请显式点击对应选项，未涉及的页面规格组无需强行选择”；全部规格组已选时自动省略说明，零冗余；
   - 保留 `[价格参考]` 区间价锚点与状态不确定时的粘性保守降级。
2. **M4 确定无进展交替搜索保护**（`src/harness/state_tracker.py`、`src/harness/guards.py`）：
   - 新增保守检测 `enable_m4_alternating_search_guard=True`（默认 `alternating_search_limit=2`）：仅当在 `search[Q] → click[back to search] → search[Q]` 期间**未点击任何商品、未翻页、未进入详情/子页且未切换查询词**时，于第 3 次相同零进展搜索时触发局部软恢复（`blocked_repeat_search`, `alternating_no_progress_search`），给予模型改写关键词的机会并遵守既有双预算上限（超限安全中止为 `loop_aborted`）；
   - 正常查看商品后重新搜索（如 WP6 `Rep-64/942927624257`）、翻页后重搜、穿插不同查询或单次误点返回后立即回到原结果页均**不会被误拦截**；
   - 继续保留同值重复点击保护；不同值规格震荡保护继续默认关闭（`option_oscillation_mode="off"`）。
3. **M5 与官方默认配置**（`src/harness/config.py`、`configs/experiments/phase2_dev_mlx_v2_2.yaml`）：
   - 同步修正 M5 `soft_buy_remind_once` 话术，但 **M5 继续保持默认关闭**（`buy_guard_mode="off"`）；
   - 新增官方本地 MLX 开发评测配置 [`configs/experiments/phase2_dev_mlx_v2_2.yaml`](../../configs/experiments/phase2_dev_mlx_v2_2.yaml)，显式锁定 `harness: v2_default`（`v2.2-v2_default`）、`backend: mlx`、`allow_dev_manifest: true`、`diagnostic_only: true`、`merge_into_formal_results: false` 及与 Phase I 对齐的生成参数（`temp=0.7, top_p=0.8, top_k=20, min_p=0.0, max_new_tokens=512, context=32768, enable_thinking=false, max_action_steps=30, seed=1`）。

---

## 二、下一轮 E0 Base / E1 SFT 全量 256 题开发评测就绪清单

> **边界提醒**：以下本地 Apple GPU MLX 8-bit 评测均面向 **`Dev-SP-256 v1.1`**（`diagnostic_only=true, merge_into_formal_results=false`），严禁触碰 `Milestone-TEST-1343` 或 `Fresh Holdout`，也不要在本阶段擅自启动 Teacher Data V2 生产或模型训练。

### 2.1 关键资产路径（全部已核实就绪）

| 资产 | 绝对路径 / 相对路径 | 校验身份 |
|---|---|---|
| **正式仓库根目录** | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL` | 分支 `main` |
| **V2.2 评测配置文件** | `configs/experiments/phase2_dev_mlx_v2_2.yaml` | `harness_version = v2.2-v2_default`, `harness_config_sha256 = 7b12670c...` |
| **正式 Dev-256 Overlay** | `experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl` | `task_ids_sha256 = 73265b78...aad497fa7`, `dataset_file_sha256 = 48b4ca78...dfa50b424` |
| **E0 Base MLX 8-bit 模型** | `/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e0-base-mlx-q8` | `model_config_sha256 = c5e63de2...` |
| **E1 SFT MLX 8-bit 模型** | `/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-mlx-q8` | 由正式 E1 final adapter `7669546d...` 合并转换 |
| **商品库与 Lucene 索引** | `/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data` | `catalog-fine-runtime.json` + `indexes/` + `ShopSimulator/` |
| **官方基础 Manifests 目录** | `/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/task-manifests` | 供 `remote_teacher_env_service.py --manifests` 加载 |

### 2.2 推荐启动方式（已实机端到端验证）

**步骤 1：启动 V2 CPU 环境服务（挂接 `Dev-SP-256 v1.1` 只读 Overlay，单线程 + `--train-seed 1`）**

```bash
cd /Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL
ENV_ROOT=/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment
ENV_DATA="$ENV_ROOT/environment-data"
JAVA_HOME=$(/usr/libexec/java_home -v 17) \
UPSTREAM_ROOT="$ENV_DATA/ShopSimulator" \
SHOPSIM_SEARCH_ROOT="$ENV_DATA" \
PYTHONPATH="src:$ENV_DATA/ShopSimulator/shop_env:$ENV_DATA/ShopSimulator/shop_env/shop_env" \
/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python scripts/remote_teacher_env_service.py \
  --port 56102 \
  --catalog "$ENV_DATA/catalog-fine-runtime.json" \
  --search-root "$ENV_DATA" \
  --manifests "$ENV_ROOT/task-manifests" \
  --custom-manifest experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl \
  --protocol-version v2 \
  --train-seed 1 \
  --single-threaded
```

**步骤 2：分别运行 E0 Base 与 E1 SFT 全量 256 题评测（建议将原生大日志输出至仓库外目录，如 `/Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/`，支持 `--resume` 断点续跑）**

```bash
# E0 Base (256 tasks, Harness V2.2)
NO_PROXY=127.0.0.1,localhost PYTHONPATH=src \
/Users/zzy/Desktop/Coding/shop-rl/.venv-mlx-gpu/bin/python scripts/eval_policy.py \
  --config configs/experiments/phase2_dev_mlx_v2_2.yaml \
  --model-path /Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e0-base-mlx-q8 \
  --manifest experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl \
  --endpoint http://127.0.0.1:56102 \
  --output-dir /Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/e0-base-dev256-v2_2

# E1 SFT (256 tasks, Harness V2.2)
NO_PROXY=127.0.0.1,localhost PYTHONPATH=src \
/Users/zzy/Desktop/Coding/shop-rl/.venv-mlx-gpu/bin/python scripts/eval_policy.py \
  --config configs/experiments/phase2_dev_mlx_v2_2.yaml \
  --model-path /Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-mlx-q8 \
  --manifest experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl \
  --endpoint http://127.0.0.1:56102 \
  --output-dir /Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2
```

**步骤 3：生成 Evaluation V2 四层配对分析报告**

```bash
PYTHONPATH=src /Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python scripts/phase2/eval_v2_report.py \
  --run-a /Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/e0-base-dev256-v2_2/eval \
  --label-a E0-Base-V2.2 \
  --run-b /Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2/eval \
  --label-b E1-SFT-V2.2 \
  --out-dir /Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/eval_v2_compare_e0_vs_e1
```

---

## 三、Harness V2.2 验证结果与已知限制

1. **CPU + 真实 ShopSimulator + Lucene 单元测试**：**226 passed, 3 skipped, 0 failed**（包含 `tests/harness/test_harness_v2_2_revisions.py` 全部新机制测试及 S28/S08/S23 真实环境 Overlay 回归）。
2. **`scripts/eval_policy.py --dry-run` 校验**：E0 Base 与 E1 SFT 均通过 `Dev-SP-256 v1.1`（256 题）身份与配置校验，正确解析为 `v2.2-v2_default` 且 `buy_guard_mode="off"`。
3. **本机 Apple GPU MLX 4 题定向真实模型回归（E1 MLX-q8，精确 Smoke-32 种子）**：
   - `S08 (862204127062)`：`status=success, r_succ=1.0, steps=4, inv={}`（无额外单值误点、无 ¥52→¥480 跳变退化）；
   - `S28 (815457457947)`：`status=success, r_succ=1.0, steps=5, inv={}`（WP6-B V2.1 唯一退化题直接翻转成功，零干预）；
   - `S23 (719915979132)` 与 `S12 (929528243295)`：M4 准确于第 5 轮 / 第 7 轮拦截零进展交替搜索（`blocked_repeat_search`, `alternating_no_progress_search`）并促使模型改写关键词；模型虽在改写后仍受自身检索/比较能力所限耗尽步数，但防环与软恢复机制按预期工作、无过早中止或误拦截。
4. **已知限制**：
   - 本地推理使用 MLX 8-bit 量化（Apple M5 Pro 24 GB），单组 256 题预计耗时 90–100 分钟，结果仅限同后端对照，不可与 Phase I CUDA BF16 正式结果混并；
   - M4 不同值规格震荡保护（`option_oscillation_mode="off"`）保持默认关闭，极端长选项页反复切换仍存在触顶 32K `context_limit` 的小概率风险；
   - M4 交替搜索保护保守地只拦截“零进展纯 `search ↔ back to search`”循环，若模型反复 `search[Q] → click[同一旧商品] → back to search → search[Q]`（跨商品循环），留待后续数据/策略改进或研究。

---

## 四、仓库与 Git 整理记录（2026-12-10）

- **统一主线**：已将已认可的 Phase II WP6 成果（`fd79f4d`）与 Harness V2.2 合入 `main` 并同步 `origin/main`；默认工作目录统一为 `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL`。
- **归档标签**：
  - `phase2-wp6-v2.1` → `fd79f4d`（WP6 冻结 V2.1 快照，完整复现历史 WP6 实验）；
  - `archive/phase2-stage0b-version-a` → `65e6142`（未合入的 Stage 0B Version A 历史分支归档引用，治理接触记录继续保留在 `experiments/phase2/governance/`）。
- **本地工作区清理**：安全移除 10 个已完成且完全干净的历史 worktree（`handoff`、`intake`、`phase1-interim`、`retrospective`、`phase2-prep`、`phase2`、`stage0b-data`、`stage0b-agy`、`stage1a-harness`、`wp6`）；保留：
  - `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL`（主线 `main`，保留忽略目录 `data/` 与 `.env.teacher`）；
  - `/Users/zzy/Desktop/Coding/shop-rl/phase1-final-audit-handoff-v1/repo`（Phase I 正式归档，只读未动）；
  - `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-analysis`（含未提交的 `t004_full_test` 行为分析草稿，原样保留）；
  - `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-mac-mps`（归属外部仓库 `/Users/zzy/Projects/ascend-migration/source`，原样保留）；
  - 仓库外全部模型、MLX 权重、虚拟环境、商品库/Lucene 索引及 WP6 原生日志资产（`wp6-local-models/`、`wp6-local-runs/`、`models/`、`.venv-*` 等）全部原样保留。
- **分支清理**：删除已完全合入 `main` 的 22 个本地分支与 24 个远端历史分支；完整保留 `main` 及所有含未合入唯一提交的 7 个远端分支（含 `phase2/stage0b-eval-dataset-production-agy`、`ascend/direct-grpo-44`、`closeout/direct-eval-obslog`、`feat/strong-ref-T010`、`docs/t014-rtx4-intake-20261121`、`p0/grpo-throughput-instrumentation`、`review/advisor-followups`）。

---

## 五、历史研究与归档导航（只读参考）

- **WP6 真实模型研究主报告 / 工程报告 / Casebook**：[`docs/phase2/WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md`](../../docs/phase2/WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md) · [`WP6_INTEGRATION_AND_INFERENCE_REPORT.md`](../../docs/phase2/WP6_INTEGRATION_AND_INFERENCE_REPORT.md) · [`WP6_BEHAVIORAL_CASEBOOK.md`](../../docs/phase2/WP6_BEHAVIORAL_CASEBOOK.md)
- **WP6 结构化产物与图表**：[`experiments/phase2/wp6_model_validation/`](../../experiments/phase2/wp6_model_validation/)；原生日志资产位于 `/Users/zzy/Desktop/Coding/shop-rl/wp6-local-runs/`
- **历史工作线子状态文档（已归档）**：[`STAGE_0B_DATA_STATUS.md`](STAGE_0B_DATA_STATUS.md) · [`STATUS_STAGE1A_HARNESS.md`](STATUS_STAGE1A_HARNESS.md)
- **Phase I 冻结合同与历史报告**：[`experiments/results/phase1_retrospective/REPORT.md`](../../experiments/results/phase1_retrospective/REPORT.md) · [`experiments/results/phase1_final/README.md`](../../experiments/results/phase1_final/README.md)
