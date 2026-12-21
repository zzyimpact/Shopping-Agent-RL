# Phase II — Stage A4b 产物与溯源索引

本目录归档 Phase II Stage A4b（受控纠偏 SFT 与配对行为评测）的全部机器可读合同、数据修订、无损训练日志、NLL 诊断、溯源绑定与行为统计证据。

## 目录结构

- [`A4B_APPROVED_EXPERIMENT_CONTRACT.json`](A4B_APPROVED_EXPERIMENT_CONTRACT.json)：正式批准实验合同（含 Rev 1.1 `INC-A4b-001` 无损修订与 Rev 1.2–1.4 M2 评测后端执行修订）。
- [`STAGE_A4B_REVIEW_GATE_DECISION_MEMO.md`](STAGE_A4B_REVIEW_GATE_DECISION_MEMO.md)：Stage A4b Review Gate 负责人决策备忘录。
- [`DELIVERY_ZIPS_MANIFEST.json`](DELIVERY_ZIPS_MANIFEST.json)：双交付压缩包（Review / Native-Traces）文件清单、CRC、解压、敏感信息扫描与 SHA-256 验真索引。
- [`a3_2_revision/`](a3_2_revision/)：WP-A4b.1 Stage A3.2 有限质量修订变更索引与独立盲审记录。
- [`data/`](data/)：正式批准训练母库 `master_pool_a3_2_rev1.jsonl` 与清单 `selection_manifest_view_a4b_primary_rev1.json`（`approval_status="approved_for_formal_training"`，248 题 / 989 监督轮 / 98,022 监督 tok）。
- [`dry_runs/`](dry_runs/)：真实 Qwen3-8B Tokenizer 三模板 CPU dry-run 报告（零违规零截断）。
- [`training/`](training/)：
  - `training_and_nll_4models_summary.json`：M1 & M2 训练曲线对比 + 4 模型（E1 / A4a / M1 / M2）公共 267 题 Thought/Action/EOS NLL 汇总。
  - `nll_baselines_e1_and_a4a.json`：原始冻结 E1 (`7669546d...`) 与 A4a 正式导出权重 (`0607a22c...`) 在公共 267 题上的基线 NLL。
  - `m1/`：正式无损 M1 (`a4b_m1_formal_l4_lossless_v2`, `d7378329...`) 训练日志、步级遥测、HF 持久化验真、最终 NLL、MLX 转换身份与单次运行 `provenance_binding.json`。
  - `m2/`：正式无损 M2 (`a4b_m2_formal_l4_lossless_v2`, `f751ced7...`) 训练日志、步级遥测、HF 持久化验真、最终 NLL、本地 MLX 8-bit 转换身份与完整双种子评测（S1 `0..201` 本地 MLX 8-bit + S1 `202..255` & S2 `0..255` Colab L4 FP8 8-bit）`provenance_binding.json`。
  - `invalidated_m1_trl_offload_bug/`：WP-A4b.3.4 失效运行归档（`a4b_m1_formal_l4_v2`）与 `INC-A4b-001` 根因事故报告。
- [`eval_analysis/`](eval_analysis/)：E1 / A4a / M1 / M2 四模型共 **2,048 轨**配对统计、按题聚类 95% CI、固定切片、深度 A/B/G/C 状态转换分析、Eval V2 对比报告（含 `e1_vs_m1`/`a4a_vs_m1`/`e1_vs_m2`/`m2_vs_m1`）、256 题配对 CSV 与典型翻转案例索引。

## 大型权重与原生轨迹外部存储索引（不含于审阅 ZIP）

- **私有 HF 持久化权重（`zzyimpact/shop-rl`）**：
  - M1 正式无损 `checkpoints/final`：`stage_a4b/m1_formal_v2/checkpoints/final`（`adapter_model.safetensors sha256=d7378329bdf257ab33aaeaa26b61b6b6f4124e8f48d49dee1c099490ae9fbe19`，commit `ca937178`）
  - M2 正式无损 `checkpoints/final`：`stage_a4b/m2_formal_v2/checkpoints/final`（`adapter_model.safetensors sha256=f751ced7ec1ce2b39665d70e5ba4cf8ccd41c76f861074e0fbb20730ac607fc9`，commit `8c2ca891`）
  - M2 Colab L4 FP8 8-bit 评测原生轨迹（310 轨）：`stage_a4b/m2_eval_colab_fp8/`（S1 `202..255` 54 轨 + S2 `0..255` 256 轨）
  - M1 失效归档（`INC-A4b-001`）：`stage_a4b/m1_formal/checkpoints/final`（`06351085...`，仅作故障审计）
- **本机仓库外原生评测轨迹与 MLX 权重**：
  - M1 本地 MLX 8-bit 权重：`/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-a4b-m1-mlx-q8`（shard1 `sha256=e2bcbc92...`）
  - M2 本地 MLX 8-bit 权重：`/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-a4b-m2-mlx-q8`（shard1 `sha256=4f175e66...`）
  - M1 Schedule 1 & Schedule 2 原生轨迹（512 轨）：`/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a4b-runs/dev256_sched{1,2}_m1_primary/`
  - M2 Schedule 1 合并与双原始分片 + Schedule 2 原生轨迹（512 轨）：`/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a4b-runs/dev256_sched1_m2_budget_ctrl_merged/`（`0..201` MLX + `202..255` Colab L4 FP8）与 `dev256_sched2_m2_budget_ctrl/`（Colab L4 FP8）
