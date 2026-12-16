# Phase II Stage A1 结构化研究产物索引

本目录保存 Stage A1 四个工作包（`WP-A1-1` 至 `WP-A1-4`）的全部机器可读统计、审计结果、最小验证证据及面向 A2 试点的候选研究资产（**均为研究候选，非正式冻结 SFT 训练数据**）。

- `wp1_failure_and_pool/`：Dev-SP-256 V2.2 失败三维诊断（严格只读统计，零 Dev 题入训）与官方 SP 3,222 / 未分配 `TRAIN-single` 17,873 合法训练池审计（`wp1_summary.json`、`e1_failed_101_diagnostics.json`、`e0_failed_124_diagnostics.json`、`official_sp_non_sft_563_inventory.json`）。
- `wp2_historical_migration/`：4,335 条历史 Teacher 轨迹在 V2 (`train_seed=1`) + Harness V2.2 (`v2.2-v2_default`) 下的确定性 CPU 重放结果（`wp2_pilot_summary.json`、`wp2_full_summary.json`、`wp2_frozen_sp_2659_replay.json`、`wp2_sp_beh_fails_replay.json`、`wp2_semantic_audit_sample_45.json`、`wp2_semantic_audit_verdicts_30.json`）。
- `wp3_sft_v2_contract/`：Qwen3-8B 三端 `<think>` 模板对齐审计、Turn-Mask 原型验证、PyTorch 合成损失归一化对比及 Thought/Action 真实 Token 占比审计（`wp3_contract_verification.json`）。
- `wp4_student_probe/`：合法训练池 48 题（24 题 `K=4`）分层探针清单（`wp4_probe_manifest_48.json`，`violation_count=0`）、240 条本地 MLX 轨迹汇总与分类（`wp4_probe_summary.json`、`wp4_all_240_episodes_classified.json`）、14 条非平凡成功轨逐轮质量审查（`wp4_nontrivial_success_audit_14.json`）、45 条合法训练侧真实学生错误前缀候选（`wp4_curated_error_prefixes_for_a2.json`）及 49 条高价值学生自采候选（`wp4_curated_hv_self_sampled_candidates.json`）。
- **完整原生探针轨迹（仓库外）**：`/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a1-probe-runs/`。
