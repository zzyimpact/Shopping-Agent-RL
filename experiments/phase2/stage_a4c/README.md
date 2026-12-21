# Phase II — Stage A4c 产物与溯源索引

本目录归档 Phase II Stage A4c（SFT 训练剂量校准：无损中间检查点 `M1-31` 与 `M2-30` 零重训本地 MLX 8-bit Schedule 1 评测）的全部机器可读合同、权重溯源、六模型配对统计、A4b 勘误与双 ZIP 交付清单。

## 目录结构

- [`A4C_APPROVED_EXPERIMENT_CONTRACT.json`](A4C_APPROVED_EXPERIMENT_CONTRACT.json)：Stage A4c 正式批准机器可读实验合同。
- [`STAGE_A4C_REVIEW_GATE_DECISION_MEMO.md`](STAGE_A4C_REVIEW_GATE_DECISION_MEMO.md)：Stage A4c Review Gate 负责人决策备忘录。
- [`DELIVERY_ZIPS_MANIFEST.json`](DELIVERY_ZIPS_MANIFEST.json)：双交付压缩包（Review / Native-Traces）文件清单、CRC、解压、敏感信息扫描与 SHA-256 验真索引。
- [`checkpoints/m1_step031/`](checkpoints/m1_step031/)：`M1-31`（`f63efa7f...`, `step=31`, `‖ΔW‖₂=0.7848`）完整 `provenance_binding.json`、`mlx_conversion_identity.json`、`trainer_state.json`。
- [`checkpoints/m2_step030/`](checkpoints/m2_step030/)：`M2-30`（`1d2c9abc...`, `step=30`, `‖ΔW‖₂=0.7647`）完整 `provenance_binding.json`、`mlx_conversion_identity.json`、`trainer_state.json`。
- [`eval_analysis/`](eval_analysis/)：
  - `dose_calibration_6models_sched1_report.json`：六模型 Schedule 1 全 256 题 + 前 202 题严格同 MLX-8bit 子集配对统计、互斥终局分类、固定切片、深度 A/B/G/C 机制、规格振荡与散热休息汇总。
  - `dev256_sched1_6models_paired.csv`：256 题 × 6 模型逐题配对结果表。
  - `typical_cases_6models_index.json`：正负代表性原生轨迹索引。
- [`a4b_errata/`](a4b_errata/)：WP-A4c.7 对 Stage A4b Rev 1.4 的只读价格噪声来源审计 `price_noise_source_audit.json` 与勘误说明 `STAGE_A4B_REV1_4_ERRATA.md`。

## 大型模型权重与原生轨迹外部存储索引（不含于审阅 ZIP）

- **私有 HF 源权重（`zzyimpact/shop-rl`）**：
  - `M1-31`：`stage_a4b/m1_formal_v2/checkpoints/step_031`（`adapter_model.safetensors sha256=f63efa7f96077484d298b1a2828662cfa8223e645c056335f54f986608d634f5`，commit `65a9bb81b6`）
  - `M2-30`：`stage_a4b/m2_formal_v2/checkpoints/step_030`（`adapter_model.safetensors sha256=1d2c9abcc4ce1e0aa3fea3a3e75dfd5c1e8982b24aa3b6cc398cb8ebdd8a3c20`，commit `6bba582375`）
- **本地 MLX 8-bit (`gs=64`) 权重**：
  - `M1-31`：`/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-a4c-m1-step031-mlx-q8`（shard1 `06b42a444a9c94d2...`）
  - `M2-30`：`/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-a4c-m2-step030-mlx-q8`（shard1 `32c9e392b0af7fc3...`）
- **本地新增 512 条原生轨迹与散热休息日志**：
  - `/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a4c-runs/dev256_sched1_m1_step031/`（256 轨 + `thermal_rest_log.jsonl`）
  - `/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a4c-runs/dev256_sched1_m2_step030/`（256 轨 + `thermal_rest_log.jsonl`）
