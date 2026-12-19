# Phase II — Stage A4a 结构化产物索引

**阶段状态**：Completed · Stopped at Stage A4a Review Gate  
**权威主报告**：[`docs/phase2/STAGE_A4A_CONTROLLED_TRAINING_REPORT.md`](../../../docs/phase2/STAGE_A4A_CONTROLLED_TRAINING_REPORT.md)  
**A3.2 / A4b 决策备忘录**：[`A3_2_AND_NEXT_STAGE_DECISION_MEMO.md`](A3_2_AND_NEXT_STAGE_DECISION_MEMO.md)

---

## 目录与关键文件清单

| 路径 | 内容说明 |
|---|---|
| `EXPERIMENT_CONTRACT.json` | 训练前冻结的 A4a 完整实验合同（数据视图、Base/E1 Adapter 哈希、LoRA/超参、评测主次指标与统计分析计划） |
| `configs/phase2_dev_mlx_v2_2_seed2.yaml` | Schedule 2 (`base_seed=1001`) 本地 MLX V2.2 评测配置（保持冻结 `scripts/eval_policy.py` 零改动） |
| `data/master_pool_a4a_rev1.jsonl` | WP-A4a.0-1 非破坏性修订后母库（158 条记录，原生消息 100% 未改写） |
| `data/selection_manifest_view3_a4a_rev1.json` | 正式批准用于 A4a 诊断训练的 `View3-A4a-rev1` 选择清单（119 独立题 / 484 监督轮 / 43,221 监督 Token，0 违规） |
| `data/view3_a4a_rev1_revision_ledger.json` | 18 条修订样本完整账本、语义/效率复核依据、Control 意图 vs 实际表现对比、Token/子页占比变化 |
| `data/diagnostic_heldout_train_side_records.jsonl` | 19 条未入训合法训练侧独立 NLL 诊断记录（0 Dev/TEST 重叠，0 违规） |
| `a31_supplement/a31_75_subagent_transcript_index.json` | Stage A3.1 全部 75 个子代理本地转录留存核查、脱敏哈希索引与三层 SHA-256 校验区分说明 |
| `dry_runs/view3_a4a_rev1_{empty_think,no_think,eval_policy_last_turn_only}/` | 真实 Qwen3-8B Tokenizer CPU dry-run 报告（3 种模板模式，0 违规 / 0 截断） |
| `eval_schedules/seed_schedule_1_frozen_orig.json` | 预先冻结的 Schedule 1 种子表（`base_seed=1`，复用原冻结 E1 256 轨） |
| `eval_schedules/seed_schedule_2_prefrozen_a4a.json` | 预先冻结的 Schedule 2 独立种子表（`base_seed=1001`） |
| `training/colab_preflight_report.json` | 12 项真实 Colab NVIDIA L4 GPU 预检报告（2 步真实更新、重载 `max_abs_diff=0.0`） |
| `training/sft_v2_init_report.json` | 正式训练初始化核验（`adapter_continue`, `peft_config=None`, `288` 可训练 LoRA 张量） |
| `training/sft_v2_train_summary.json` | 正式导出运行 (`a4a-train-l4-export`) 30 步训练汇总与权重哈希 |
| `training/sft_v2_train_summary_v8_nll_run.json` | `a4a-train-l4-v8` 30 步运行汇总（配套全量 Pre/Ep1/Ep2 NLL 诊断） |
| `training/optimizer_steps.jsonl` | 正式导出运行逐 optimizer step（1..30）结构化遥测日志 |
| `training/optimizer_steps_v8_nll_run.jsonl` | `v8` 运行逐 optimizer step（1..30）结构化遥测日志 |
| `training/colab_train.log` | 正式导出运行完整原生训练日志 |
| `training/diagnostic_nll_report.json` | §3.3 定向监督 NLL 诊断（由 `a4a-train-l4-v8` [`final=8acf615b...`] 生成，覆盖 View3-A4a-rev1 与 19 例未入训合法训练侧，按来源/能力/Thought/Action 拆解） |
| `training/nll_and_formal_run_provenance_binding.json` | WP-Design-7 非破坏性溯源绑定文件：显式对照 `a4a-train-l4-v8`（产生 NLL 报告）与 `a4a-train-l4-export`（产生持久化及 MLX 评测权重 `0607a22c...`） |
| `training/artifact_manifest.json` | 私有 HF 仓 `zzyimpact/shop-rl` 持久化 Checkpoint 与最终 Adapter 文件哈希清单 |
| `training/colab_gpu_billing_and_env_manifest.json` | 完整 Colab GPU 8 次启动计费台账（3.22 CU 消耗 / 996.26 CU 剩余 / 0 活跃会话）、依赖版本与持久化模型路径哈希 |
| `training/mlx_conversion_identity.json` | 本地 Apple M5 Pro MLX 8-bit (`q_bits=8, q_group_size=64`) 转换与身份核验记录 |
| `eval_analysis/paired_stats_and_behavioral_report.json` | 2 模型 × 2 种子（1,024 轨）完整配对统计、按题聚类 Bootstrap CI、McNemar、随机性参考、遗忘检验与 A/B/C/G 行为拆解 |
| `eval_analysis/fixed_slice_2seed_clustered_ci.json` | 固定 Catalog-Fine 任务属性切片的 2-Seed 按题聚类 Bootstrap 95% CI |
| `eval_analysis/dev256_paired_2models_2seeds.csv` | 256 行完整配对原始数据表（支持独立复算全部配对与跨种子统计） |
| `eval_analysis/eval_v2_sched{1,2}_e1_vs_a4a.{json,md}` | 官方 Evaluation V2 四层配对分析报告（Schedule 1 与 Schedule 2） |

## 仓库外大体积资产路径（不入 Git、不入交付 ZIP）

- **持久化 Adapter 权重**：`/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a4a-runs/hf_download_export/stage_a4a/formal_run_export/checkpoints/{epoch_1_checkpoint-15, epoch_2_checkpoint-30, final}`（同步托管于私有 HF 仓 `zzyimpact/shop-rl`）
- **本地 MLX 8-bit 评测模型**：`/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-a4a-continue-v1-mlx-q8`（`8.116 GiB`）
- **本轮新增 3 组 256 题原生轨迹**：`/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a4a-runs/{dev256_sched1_e1_a4a_v1, dev256_sched2_e1_a4a_v1, dev256_sched2_e1_orig}/eval/`（原生 JSONL 已完整收入 `Phase2-StageA4a-Native-Traces.zip`）
- **A3.1 75 份脱敏转录**：`/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a4a-runs/a31_supplement/sanitized_75_transcripts/`（已完整收入 `Phase2-StageA4a-Native-Traces.zip`）
