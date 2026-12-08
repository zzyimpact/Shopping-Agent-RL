# Evaluation V2 Foundation — 使用说明与验证示例（Stage 0A）

本目录保存 Stage 0A WP5 评测基础工程的可复现 CPU 验证示例与运行输出。**本轮未运行任何 GPU/NPU/Apple GPU 真实模型推理**，所有示例均明确标明数据来源（`trace_provenance`）：

- **`replay_reconstructed`**：直接读取本机已校验的 Phase I 历史重放轨迹（`replay_E0.jsonl`、`replay_E1.jsonl`、`replay_E3.jsonl`，各 1,343 题），不冒充原生日志。
- **`synthetic_fixture`**：通过纯 CPU 受控 fixture 端到端跑通新增原生日志（`episodes.jsonl` + `turns.jsonl` + `eval_identity.json`）及双轨 Harness 接口。

## 1. 核心工程改动

1. **双轨 Harness 接口（`src/rollout/harness_interface.py`）**：
   - 定义 `HarnessHook`、`HarnessIdentity`、`TurnDecision` 与严格兼容 Phase I V1 的默认直通实现 `NoOpV1Harness`（`harness_version="v1-noop"`，`harness_intervention="none"`）。
   - Stage 0A **不实现** Harness V2 业务规则；Stage 1 只需实现 `HarnessHook` 即可无缝接入 `AgentRollout` 与 `evaluate_policy`，无需重写评测循环。
2. **原生观测、双轨动作与终局购买记录（`src/training/rollout.py`、`src/training/eval.py`）**：
   - 保持 Phase I 冻结合同、`--resume` 与全部历史单测 100% 向后兼容；
   - `evaluate_policy` 新增输出：
     - `turns.jsonl`：逐轮原生 `policy_observation_raw`、`policy_observation_sent`、`available_actions`、`raw_model_response`、`raw_extracted_action`、`harness_intervention`、`executed_action`、`action_valid`、`post_step_observation_raw`、`step_done`、`tracker_state_snapshot`；
     - `episodes.jsonl` 增量字段：脱敏后的 `terminal_purchase`（`purchased_asin`/`purchased_options`/`purchased_price` 等，绝不混入 evaluator-only `goal`）、`reward_detail`、`harness_version`、`harness_config_sha256`、`intervention_counts`、`trace_provenance`；
     - `eval_identity.json`：记录 run/dataset/model/harness/protocol/seed 身份。
3. **统一 CPU 评测分析引擎（`src/analysis/eval_v2_report.py`、`scripts/phase2/eval_v2_report.py`）**：
   - 复用 `rewards.shopsim_reward.METRIC_KEYS` 与 `analysis.error_taxonomy`；
   - 输出 8 项终局指标、共同完成交集受控指标（消除 `r_finish` 生存偏差）、显式分子/分母的过程指标、能力切片（单/多规格、跳价风险、9 大领域）、精确 McNemar $p$ 值 + Bootstrap 95% CI、错误类别迁移矩阵、退化 `task_id` 列表与双轨 Harness 干预审计。

## 2. 示例产物与复现命令

| 产物 | 数据来源 (`trace_provenance`) | 说明 |
|---|---|---|
| [`phase1_E0_vs_E1_replay_report.md`](phase1_E0_vs_E1_replay_report.md) / `.json` | `replay_reconstructed` | Phase I Base (E0) vs SFT (E1) 全量 `TEST-1343` 配对对比（CPU < 2 秒） |
| [`phase1_E1_vs_E3_replay_report.md`](phase1_E1_vs_E3_replay_report.md) / `.json` | `replay_reconstructed` | Phase I SFT (E1) vs SFT-init GRPO (E3) 全量 `TEST-1343` 配对对比（与 Phase I 复盘 27.10% vs 28.22% 精确对齐） |
| [`cpu_fixture_native_demo_report.md`](cpu_fixture_native_demo_report.md) / `.json` | `synthetic_fixture` | 纯 CPU 受控 fixture 端到端验证 `turns.jsonl`、`eval_identity.json`、`terminal_purchase` 与双轨干预审计 |

```bash
# 示例：配对分析任意两个评测目录或历史重放文件
PYTHONPATH=src /Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python \
  scripts/phase2/eval_v2_report.py \
  --baseline <run_dir_A> --run <run_dir_B> \
  --catalog /Users/zzy/Desktop/Coding/shop-rl/ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz \
  --out-json /tmp/eval_diff.json --out-md /tmp/eval_diff.md
```
