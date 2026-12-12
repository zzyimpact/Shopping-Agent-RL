# Shopping-Agent-RL

基于 [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) 的 **Qwen3-8B 购物智能体研究与工程项目**，聚焦 `single_persona`（隐式用户画像 + 多轮电商交互）场景。项目分为两个连续阶段：

- **Phase I（已完成并冻结基线）**：完成 Teacher 轨迹采集与数据冻结、Supervised Fine-Tuning（SFT）与真实多步在线 GRPO 训练，以及 1,343 题正式 held-out 评测与系统性归因复盘。
- **Phase II（当前主线）**：转向 **Data-centric AI 与 Agent Evaluation**，已建成五层数据治理与脱敏开发集（`Dev-SP-256 v1.1`）、模块化交互脚手架（**Harness V2.2**）、四层解耦评测体系（**Evaluation V2**）以及本机 Apple Silicon **MLX 8-bit** 快速开发评测闭环。

> **当前工程主线**：`main` 分支 · 活跃状态与评测入口见 [`collab/phase2/STATUS.md`](collab/phase2/STATUS.md) · AI 助手协作规范见 [`AGENTS.md`](AGENTS.md)

---

## 一、系统总体架构

项目将**模型策略能力**、**交互脚手架（Harness）**、**模拟器环境与数据治理**以及**离线四层审计**解耦为清晰边界，保证实验可对照、可复现、无真值泄漏：

```text
+--------------------+      Action / Thought      +----------------------------------+
|  Policy Model      | -------------------------> |  Harness V2.2 (M1-M4, M5 off)    |
|  (Qwen3-8B E0/E1,  | <------------------------- |  M1 动作规范化 | M2 状态追踪      |
|   CUDA / MLX GPU)  |   Policy Obs + M3 状态回显  |  M3 真实UI回显 | M4 防环与软恢复   |
+--------------------+                            +----------------------------------+
                                                               |      ^
                                       V2 Protocol (/step)     |      | Raw Obs + Available Actions
                                       (Zero-side-effect check)v      | (Server State Unchanged Gate)
                                                  +----------------------------------+
                                                  |  ShopSimulator + Lucene Service  |
                                                  |  + Dev-SP-256 v1.1 Read-only     |
                                                  |    Overlay (Task-scoped RNG)     |
                                                  +----------------------------------+
                                                               |
                                                               v  Native Traces (episodes/turns/responses)
                                                  +----------------------------------+
                                                  |  Evaluation V2 (Four-layer Audit)|
                                                  |  模型原始错误 | Harness 干预      |
                                                  |  恢复动态     | 系统终局与成本    |
                                                  +----------------------------------+
```

- **零真值泄漏约束**：Harness 与运行期环境服务仅使用模型合法可见的页面观测、可用按钮列表与已执行动作，绝不读取目标商品 ID、隐藏价格上限或评分真值。
- **V1 严格冻结**：Phase I 正式 V1 协议（`NoOpV1Harness`、`configs/training/eval_formal.yaml`、`Milestone-TEST-1343`）完整保留且只读，确保历史结果与未来正式终评口径可追溯。

---

## 二、Phase I 已完成工作与正式历史结果（CUDA / Ascend BF16）

Phase I 完成了 `single_persona` 场景的完整 post-training 闭环：

- **冻结 SFT 数据集**：`single_persona_budgeted_v1`（2,659 条成功轨迹样本）。
- **模型与训练**：基座模型 `Qwen3-8B`（E0）、正式 4-epoch SFT（E1）、SFT-init 在线 GRPO（E3，G=8/K=8/50 updates）以及 Direct GRPO（E2，50 updates 完成训练）。
- **正式 held-out 评测（`Milestone-TEST-1343`，PyTorch BF16，seed=1，strict reward，百分比为 `100 × metric`）**：

| 模型（Phase I 正式 BF16） | 评测题数 | Rloose | Rstrict | Rsucc | Rfinish | Rcategory | Rattribute | Roption | Rprice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E0 Base** (`Qwen3-8B`) | 1,343 | 25.23 | 11.70 | 10.28 | 40.28 | 39.91 | 26.27 | 12.50 | 37.23 |
| **SFT-25%**（665 条示范，84 updates） | 1,343 | 26.23 | 13.38 | 11.24 | 41.62 | 41.14 | 27.17 | 14.79 | 37.68 |
| **SFT-50%**（1,330 条示范，168 updates） | 1,343 | 34.15 | 17.16 | 14.59 | 53.46 | 52.83 | 35.81 | 18.89 | 48.03 |
| **E1 SFT-100%**（2,659 条示范，336 updates） | 1,343 | 53.71 | 31.52 | 27.10 | 77.44 | 76.43 | 56.44 | 33.87 | 71.11 |
| **E2 Direct GRPO**（mixed-backend） | 1,343 | 27.37 | 12.76 | 10.72 | 42.89 | 42.14 | 29.03 | 14.00 | 39.39 |
| **E3 SFT-init GRPO** | 1,343 | 54.50 | 33.08 | 28.22 | 76.62 | 75.99 | 57.16 | 35.01 | 71.26 |

> 注：以上全部 6 组为 Phase I 单 seed 正式 held-out 历史基线，已于 2026-12-12 通过 Release `phase1-final-closeout-v1` 完成全部 1,343 题交付与本机接收验收（两条 GRPO 路线相对各自起点均未检出统计显著的 `R_succ` 差异；E2 Direct GRPO 为 `Ascend 910B4 [0,506)` + `sulab RTX 4090 D [506,1343)` 按预定规则合并的 mixed-backend 结果，两段无重叠题，存在跨硬件可比性限制；SFT-25%/50%/100% 数据量与训练步数同比例变化，不可单独归因于数据量）。Phase I 最终正式总报告入口见 [`experiments/results/phase1_final/README.md`](experiments/results/phase1_final/README.md)，此前深度归因复盘见 [`experiments/results/phase1_retrospective/REPORT.md`](experiments/results/phase1_retrospective/REPORT.md)。

---

## 三、Phase II 核心工程成果

### 3.1 五层数据治理与正式题集角色

基于 23,421 商品 Catalog-Fine 构建了机器可校验的五重隔离治理注册表（[`experiments/phase2/governance/task_governance_registry.csv.gz`](experiments/phase2/governance/task_governance_registry.csv.gz)，36 组跨角色标题簇 0 违规）：

| 数据角色 | 路径 / 锚点 | 题量 | 用途与保护边界 |
| --- | --- | ---: | --- |
| **`Dev-SP-256 v1.1`** | [`experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl`](experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl) | 256 | Phase II 活跃开发与模型评测主集（只读 Overlay 注入，不修改原 Catalog） |
| **`Dev-Smoke-32 v1.1`** | [`experiments/phase2/dev_sp_256/dev_smoke_32_v1.1.jsonl`](experiments/phase2/dev_sp_256/dev_smoke_32_v1.1.jsonl) | 32 | 多规格与价格跳变富集子集，用于快速功能门禁与模块消融 |
| **`Hard-Slice-100 v1`** | [`experiments/phase2/governance/hard_slice_100_v1_manifest.json`](experiments/phase2/governance/hard_slice_100_v1_manifest.json) | 100 | 高难度专项诊断切片（严禁入训练池） |
| **`Milestone-TEST-1343`** | Phase I 冻结测试集 | 1,343 | **严格只读保护**，仅用于阶段里程碑最终对照 |
| **`Fresh Holdout`** | [`experiments/phase2/governance/fresh_holdout_reserved_sources.json`](experiments/phase2/governance/fresh_holdout_reserved_sources.json) | 400+11 | **严格预留保护**，尚未生成、0 接触 |
| **`Train Pool V2`** | 见治理注册表 | 3,222 SP + 14,932 洁净单任务 | 未来 Teacher Data V2 合规训练任务池 |

### 3.2 Harness V2.2 与 Evaluation V2

在 WP6 真实模型验证（V2.1，已通过 tag `phase2-wp6-v2.1` 冻结归档）的基础上，当前主线已冻结为 **Harness V2.2**（正式默认预设 `v2_default`，版本身份 `v2.2-v2_default`）：

- **M1（保守动作规范化）**：修复外层括号嵌套（V2 协议兼容含 `[...]` 的合法规格名）、多余引号/空格等格式微偏，歧义场景一律保守拒绝。
- **M2（纯观测状态追踪）**：严格镜像 ShopSimulator 服务端状态机（子页往返保留已选规格、返回列表/切换商品清空状态、异常解析粘性降级）。
- **M3（真实 UI 机制回显 + 价格区间锚点，V2.2 修订）**：清晰展示已选与未选规格组；明确传达“系统不会自动选中任何规格（即使该组仅有 1 个可选项），涉及用户需求需显式点击，未涉及的页面规格组无需强行选择”，同时保留进页区间价锚点。
- **M4（防环与软恢复，V2.2 修订）**：保留同值重复点击保护、子页误点恢复、严格五重门控的服务端安全拒绝恢复及生成/干预双预算上限；新增保守的**确定无进展交替搜索保护**（拦截 `search[Q] ↔ click[back to search]` 纯空转循环，同时放行查看商品、翻页或改写关键词后的正常重新搜索）。不同值规格震荡保护继续默认关闭（`option_oscillation_mode="off"`）。
- **M5（购买前提醒）**：已同步真实 UI 话术，**继续保持默认关闭**（`buy_guard_mode="off"`），仅作为研究可选项保留。
- **Evaluation V2**（[`src/analysis/eval_v2_report.py`](src/analysis/eval_v2_report.py)）：在统一只读动作分类口径下，将原始模型错误率、Harness 干预频次、模型对软恢复的响应动态与最终系统指标/推理成本四层解耦。

### 3.3 本地 Apple GPU（MLX 8-bit）快速开发评测能力

为支持高频机制研究与开发集迭代，项目内置了 Apple Silicon Metal GPU 推理后端（[`src/training/mlx_policy.py`](src/training/mlx_policy.py)），支持分片 FP32→BF16 LoRA 合并、MLX 8-bit 量化与精确公共前缀 KV-Cache 复用。

- **严格口径区分**：本地 MLX 8-bit 评测强制标注 `diagnostic_only=true, merge_into_formal_results=false`，**不与 Phase I 正式 CUDA/Ascend BF16 结果混并**；同一 MLX 8-bit 后端下的模型/系统对照保持统一生成协议与逐题确定性播种。
- **V2.2 全量开发基线结果（`Dev-SP-256 v1.1`，Apple M5 Pro MLX 8-bit，`diagnostic_only=true`，256×2 = 512 条真实轨迹）**：
  - **Full-E0（`Qwen3-8B` Base + `v2.2-v2_default`）**：`R_succ = 51.56% (132/256)`，`R_strict = 54.37%`，`R_finish = 82.03%`，均步数 `9.84`，均耗时 `48.83s`（主要受 29 例“子页查验死循环”拖累）；
  - **Full-E1（Phase I SFT + `v2.2-v2_default`）**：**`R_succ = 60.55% (155/256)`**，`R_strict = 63.34%`，`R_finish = 93.75%`，均步数 `6.16`，均耗时 `24.81s`（配对 **`+8.98 pp`，`52` 仅 E1 胜 vs `29` 仅 E0 胜，McNemar `p = 0.0140`**；剩余核心短板为冲动买错商品 `66/256` 与偏低的多品对比/回退率）。
  - 详细研究报告、配对分析与 10 组真实轨迹案例集见 [`docs/phase2/V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md`](docs/phase2/V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md) 与 [`docs/phase2/V22_FULL_BASELINE_BEHAVIORAL_CASEBOOK.md`](docs/phase2/V22_FULL_BASELINE_BEHAVIORAL_CASEBOOK.md)。

---

## 四、仓库主要目录结构

```text
Shopping-Agent-RL/
├── src/
│   ├── harness/           # Harness V2.2 模块 (config / normalizer / state_tracker / state_echo / guards / shop_harness)
│   ├── data/              # Phase II 数据加载、Overlay 校验、任务合成与五层治理引擎
│   ├── env/               # ShopSimulator 客户端、V2 协议与确定性任务级 RNG 契约
│   ├── rollout/           # 通用 Agent 协议、双通道 HarnessHook 接口与 Teacher 采集管线
│   ├── training/          # Rollout 执行器、评测器、PyTorch/CUDA 与 Apple MLX-LM 策略封装
│   ├── analysis/          # Evaluation V2 四层审计与配对分析工具
│   └── rewards/           # Phase I 冻结 ShopSimulator 奖励函数封装
├── scripts/
│   ├── remote_teacher_env_service.py  # ShopSimulator + Lucene 环境服务（支持 V1/V2 协议与 Dev Overlay）
│   ├── eval_policy.py                 # 统一评测入口（支持 CUDA / MLX 后端、--harness、--resume）
│   ├── train_sft.py / train_grpo.py   # Phase I 训练入口
│   └── phase2/                        # Phase II 数据治理、模型转换、回归与分析脚本
├── configs/
│   ├── experiments/       # Phase II 本地 MLX 正式配置 (`phase2_dev_mlx_v2_2.yaml`) 等
│   ├── training/          # 冻结 Phase I 训练与正式评测合同 (`eval_formal.yaml`)
│   └── spec/              # 冻结项目规范
├── experiments/
│   ├── phase2/            # 冻结 `Dev-SP-256 v1.1`、`Dev-Smoke-32 v1.1`、治理注册表、WP6 分析产物
│   ├── results/           # Phase I 最终报告、技术复盘与 Phase II 前置调研报告
│   └── archive/           # Phase I 历史评测与训练归档索引
├── docs/                  # 工程规范与 Phase II 研究/实现报告 (`docs/phase2/`)
├── collab/                # 跨会话协作规范与活跃状态 (`collab/phase2/STATUS.md`)
├── tests/                 # CPU 单元测试、Harness 机制测试与真实 ShopSimulator 端到端回归
└── tools/handoff.py       # 冻结合同、测试与代码卫生自动门禁校验
```

---

## 五、环境准备与可运行示例

本地开发与评测默认使用两套隔离虚拟环境（CPU 环境服务运行 ShopSimulator + Pyserini/OpenJDK 17；Apple GPU 推理运行 MLX-LM）：

### 1. 运行 CPU 与真实 ShopSimulator 单元测试

```bash
cd /Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL
JAVA_HOME=$(/usr/libexec/java_home -v 17) \
UPSTREAM_ROOT=/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data/ShopSimulator \
SHOPSIM_SEARCH_ROOT=/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data \
PYTHONPATH=src:.:/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data/ShopSimulator/shop_env:/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data/ShopSimulator/shop_env/shop_env \
/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python -m pytest -q \
  tests/data/ tests/harness/ tests/rollout/ tests/analysis/ tests/rewards/ tests/env/ tests/tools/ \
  tests/training/test_rollout.py tests/training/test_eval.py
```

### 2. 启动本地 V2 ShopSimulator + `Dev-SP-256 v1.1` Overlay 服务

```bash
ENV_ROOT=/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment
ENV_DATA="$ENV_ROOT/environment-data"
JAVA_HOME=$(/usr/libexec/java_home -v 17) \
UPSTREAM_ROOT="$ENV_DATA/ShopSimulator" \
SHOPSIM_SEARCH_ROOT="$ENV_DATA" \
PYTHONPATH=src:"$ENV_DATA/ShopSimulator/shop_env:$ENV_DATA/ShopSimulator/shop_env/shop_env" \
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

### 3. 本地 Apple GPU MLX + Harness V2.2 评测校验（`--dry-run` / 实跑）

```bash
PYTHONPATH=src /Users/zzy/Desktop/Coding/shop-rl/.venv-mlx-gpu/bin/python scripts/eval_policy.py \
  --config configs/experiments/phase2_dev_mlx_v2_2.yaml \
  --model-path /Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-mlx-q8 \
  --manifest experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl \
  --endpoint http://127.0.0.1:56102 \
  --output-dir /tmp/eval-e1-dev256-v2_2 \
  --dry-run
```

> 去掉 `--dry-run` 即可执行实际评测，支持 `--resume` 断点续跑。评测完成后可用 `scripts/phase2/eval_v2_report.py` 生成 Evaluation V2 四层配对分析报告。

---

## 六、重要文档与历史研究入口

- **当前活跃状态与下一轮评测接管**：[`collab/phase2/STATUS.md`](collab/phase2/STATUS.md)
- **Phase II 文档总览**：[`docs/phase2/README.md`](docs/phase2/README.md) · [`docs/phase2/PHASE2_ROADMAP.md`](docs/phase2/PHASE2_ROADMAP.md)
- **V2.2 全量开发基线研究主报告与案例集（最新冻结基线）**：
  - [`docs/phase2/V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md`](docs/phase2/V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md)
  - [`docs/phase2/V22_FULL_BASELINE_BEHAVIORAL_CASEBOOK.md`](docs/phase2/V22_FULL_BASELINE_BEHAVIORAL_CASEBOOK.md)
  - [`experiments/phase2/v22_full_baseline/`](experiments/phase2/v22_full_baseline/)
- **WP6 真实模型研究主报告 / 工程报告 / Casebook（V2.1 归档）**：
  - [`docs/phase2/WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md`](docs/phase2/WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md)
  - [`docs/phase2/WP6_INTEGRATION_AND_INFERENCE_REPORT.md`](docs/phase2/WP6_INTEGRATION_AND_INFERENCE_REPORT.md)
  - [`docs/phase2/WP6_BEHAVIORAL_CASEBOOK.md`](docs/phase2/WP6_BEHAVIORAL_CASEBOOK.md)
- **Harness V2 与数据生产规范**：
  - [`docs/phase2/HARNESS_V2_IMPLEMENTATION_AND_VALIDATION_REPORT.md`](docs/phase2/HARNESS_V2_IMPLEMENTATION_AND_VALIDATION_REPORT.md)
  - [`docs/phase2/HARNESS_V2_STAGE1A_CLOSEOUT_REPORT.md`](docs/phase2/HARNESS_V2_STAGE1A_CLOSEOUT_REPORT.md)
  - [`docs/phase2/TASK_PRODUCTION_SPEC_V2.md`](docs/phase2/TASK_PRODUCTION_SPEC_V2.md)
- **Phase I 历史基线、复盘与项目原始规范**：
  - [`experiments/results/phase1_retrospective/REPORT.md`](experiments/results/phase1_retrospective/REPORT.md)
  - [`experiments/results/phase1_final/README.md`](experiments/results/phase1_final/README.md)
  - [`DESIGN.md`](DESIGN.md) · [`WORKFLOW.md`](WORKFLOW.md) · [`docs/THESIS_SCOPE_AND_PLAN.md`](docs/THESIS_SCOPE_AND_PLAN.md)

---

## 七、当前开发状态与下一阶段方向

- **已完成**：Phase I 基线归档、Phase II 数据治理与 `Dev-SP-256 v1.1` 冻结、Evaluation V2、本地 Apple GPU MLX 8-bit 评测管线、Harness V2.2 修订与冻结，以及 **E0 Base & E1 SFT 全量 256×2 = 512 题开发评测基线与配对行为研究**。
- **下一阶段研究方向（待方案讨论，尚未启动）**：基于全量 512 轨迹揭示的非对称能力缺口（E1 冲动买错品/低对比回退 vs E0 子页死循环/过探索），进一步设计与决策 Teacher Data V2 数据生产策略与下一阶段模型后训练方案。
