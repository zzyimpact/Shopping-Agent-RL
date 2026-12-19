# Stage A3.2 结构化产物索引（`experiments/phase2/stage_a3_2/`）

本目录存储 **Phase II — Stage A3.2（Targeted Corrective Data Expansion & A4b Dataset Preparation）** 全部可复现合同、清单、审计账本、母库投影、`View-A4b-Primary` 清单、三模板真实 Qwen3-8B CPU dry-run 报告及 Stage A4b 实验合同草案。大体积原生学生 rollout 轨迹、Teacher 完整会话 JSON 与全量观测包归档于仓库外目录 `/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a3_2-runs/` 并随原生证据 ZIP 一并交付。

## 关键文件清单

- **生产合同与决策文件**
  - [`PRODUCTION_CONTRACT.json`](PRODUCTION_CONTRACT.json)：Stage A3.2 交叉审议批准后的权威机器可读生产合同。
  - [`A4B_EXPERIMENT_CONTRACT_DRAFT.json`](A4B_EXPERIMENT_CONTRACT_DRAFT.json)：基于真实 `View-A4b-Primary (N=248)` 精确冻结 `M1`（93 步）、`M2`（`--max-steps 93`）与条件 `M3` 的 Stage A4b 合同草案。
  - [`A3_2_REVIEW_GATE_DECISION_MEMO.md`](A3_2_REVIEW_GATE_DECISION_MEMO.md)：Stage A3.2 Review Gate 决策备忘录。
- **WP-A3.2.0 供给复算与预冻结清单**
  - [`wp0_prep/wp0_audit_and_revised_forecast.json`](wp0_prep/wp0_audit_and_revised_forecast.json)：双口径供给预测（Forecast A/B）、簇排重核查、`Heldout-19` 隔离与 A4a 动作细分类基线。
  - [`manifests/a32_primary_360_manifest.json`](manifests/a32_primary_360_manifest.json) / [`a32_reserve_90_manifest.json`](manifests/a32_reserve_90_manifest.json) / [`a32_scarce_hist_30_candidates.json`](manifests/a32_scarce_hist_30_candidates.json)。
- **WP-A3.2.1 & WP-A3.2.2 Rollout 分析、预审与 130 题互斥派单**
  - [`wp1_rollout_analysis_primary_360.json`](wp1_rollout_analysis_primary_360.json) / [`wp1_rollout_analysis_all_450.json`](wp1_rollout_analysis_all_450.json)
  - [`wp2_prereview_primary_360.json`](wp2_prereview_primary_360.json) / [`wp2_prereview_all_450.json`](wp2_prereview_all_450.json)
  - [`wp2_manifest/production_manifest_130.json`](wp2_manifest/production_manifest_130.json)、[`exact_replay_verification_130.json`](wp2_manifest/exact_replay_verification_130.json)、[`candidate_exclusion_and_reserve_ledger.json`](wp2_manifest/candidate_exclusion_and_reserve_ledger.json)
  - `decision_views/case_a32_001.json..130.json` 与 `internal_case_store/cases.json`
- **WP-A3.2.3 – WP-A3.2.5 分批生产、校准、独立盲审与全量 149 路隔离索引**
  - [`wp4_batch0/batch0_calibration_report.json`](wp4_batch0/batch0_calibration_report.json)（Batch-0 十项校准报告）
  - `wp4_batch0/`, `wp4_batch1/`, `wp4_batch2/`（逐批遥测、隔离审计、盲审输入批次与独立盲审裁决）
  - [`wp4_teacher_attempts_and_verdicts_130.json`](wp4_teacher_attempts_and_verdicts_130.json) & [`wp4_turn_mask_ledger.json`](wp4_turn_mask_ledger.json)
  - [`wp5_consistency_reaudit/consistency_reaudit_16_report.json`](wp5_consistency_reaudit/consistency_reaudit_16_report.json)（16 例分层二次盲审一致性报告与 `case_a32_007` 裁决记录）
  - [`wp5_subagent_isolation_and_transcript_index.json`](wp5_subagent_isolation_and_transcript_index.json)（149 路子代理脱敏工具轨迹索引、转录 SHA-256 与三层校验区分）
- **WP-A3.2.6 稀缺历史 Tier-1 锚定**
  - [`wp6_scarce_hist/hist_30_replay_summary.json`](wp6_scarce_hist/hist_30_replay_summary.json)、[`hist_30_v22_replayed_records.jsonl`](wp6_scarce_hist/hist_30_v22_replayed_records.jsonl)、[`scarce_hist_20_selection_ledger.json`](wp6_scarce_hist/scarce_hist_20_selection_ledger.json)
- **WP-A3.2.8 母库投影、`View-A4b-Primary`、动作对比与三模板 CPU Dry-Run**
  - [`sft_v2_master_pool/master_pool_a3_2_full.jsonl`](sft_v2_master_pool/master_pool_a3_2_full.jsonl)（279 条非破坏性母库）
  - [`sft_v2_master_pool/selection_manifest_view_a4b_primary.json`](sft_v2_master_pool/selection_manifest_view_a4b_primary.json)（248 独立任务候选主视图）
  - [`wp8_action_taxonomy_comparison.json`](wp8_action_taxonomy_comparison.json)
  - `dry_runs/view_a4b_primary_{empty_think_all_turns,no_think,eval_policy_last_turn_only}/sft_v2_preflight_report.json`
