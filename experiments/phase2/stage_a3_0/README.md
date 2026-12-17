# Phase II Stage A3.0 结构化实验产物与回归原生轨迹索引

本目录落盘 **Stage A3.0（Quality & Engineering Patch，WP-A3.0-1 至 WP-A3.0-5）** 全部新增验证证据、CLI v2 完整观测交付文件、3 例真实订阅 Agent 回归原生会话、Rev2 独立盲审账本及 Fail-Closed 修订试点母库与干跑对比产物（Stage A1 与 Stage A2 全部原生资产均保持只读未改）。

> **关联权威文档**：
> - 综合质量补丁报告：[`docs/phase2/STAGE_A3_0_QUALITY_PATCH_REPORT.md`](../../../docs/phase2/STAGE_A3_0_QUALITY_PATCH_REPORT.md)
> - A3 生产前决策备忘录：[`docs/phase2/A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md`](../../../docs/phase2/A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md)
> - Teacher 语义质量规范：[`docs/phase2/TEACHER_SEMANTIC_QUALITY_SPEC.md`](../../../docs/phase2/TEACHER_SEMANTIC_QUALITY_SPEC.md)
> - SFT-V2 正式工程合同（Rev 1.1）：[`docs/phase2/SFT_V2_ENGINEERING_CONTRACT.md`](../../../docs/phase2/SFT_V2_ENGINEERING_CONTRACT.md)

## 1. 精确重放与增强型三视图资产（WP-A3.0-2）

| 路径 | 说明 |
| --- | --- |
| [`prefix_45_replay_verification_v2.json`](prefix_45_replay_verification_v2.json) | 45 前缀原始与修订分叉点双 `45/45` `verified_exact` 重放验证报告（覆盖 22 项字段含完整 `tracker_state_snapshot`，显式列出 `turn.normalized_action` 不可验证历史边界）。 |
| [`internal_case_store_v2/cases.json`](internal_case_store_v2/cases.json) | 增强型 20 题内部母库（附完整 `prefix_turns_verified` 与 `branch_tracker_snapshot`，严禁向 Decision Teacher 暴露）。 |
| [`decision_views_v2/`](decision_views_v2/) | 通过严格结构化字段白名单与前缀一致性校验的 20 份 Decision View v2。 |

## 2. CLI v2 完整观测回归原生资产（WP-A3.0-1）

| 路径 | 说明 |
| --- | --- |
| [`delta_sessions/`](delta_sessions/) | 3 例全新隔离上下文订阅 Agent 回归原生会话（`delta_case_a2_003_3a89fb1a.json`、`delta_case_a2_005_1e8c6957.json`、`delta_case_a2_012_47f04862.json`），全部 `r_succ=1.0`、0 干预、全步 `obs_integrity_verified=true` 与 `resume_replay_verification_status="verified_exact"`。 |
| [`obs_views/`](obs_views/) | CLI v2 原子写入并经写后回读 SHA-256 校验的每会话完整观测文件（`4 + 9 + 7 = 20` 个观测文件）。 |
| [`regression_3_isolation_and_delivery_audit.json`](regression_3_isolation_and_delivery_audit.json) | 基于完整会话转录 `transcript_full.jsonl` 的 3 例回归完整性与隔离审计报告（0 工具截断、100% 实读、0 越界）。 |

## 3. 全量 38 条轨迹独立盲审复审与修订试点母库（WP-A3.0-3 & WP-A3.0-4）

| 路径 | 说明 |
| --- | --- |
| [`audit_views/`](audit_views/) | 脱敏盲审复审输入视图（`blind_reaudit_alpha_18_and_a1_5.json`、`blind_reaudit_delta_15.json`）。 |
| [`quality_audit_ledger_rev2.json`](quality_audit_ledger_rev2.json) | 全部 38 条轨迹（18 A2 α + 5 A1 自采 + 12 A2 正式 δ + 3 A3.0 回归 δ，外加 1 归档 smoke 中止）的独立盲审修订总账本与 9 项状态变更明细。 |
| [`sft_v2_pilot_pool_rev2/master_pool_rev2.jsonl`](sft_v2_pilot_pool_rev2/master_pool_rev2.jsonl) | 通过全部 Fail-Closed 校验的修订试点母库（48 条，含 10 条派生 1-step 谱系视图、完整逐轮 `turn_records`、`audit_caveats` 与 `masked_turn_reasons`）。 |
| [`sft_v2_pilot_pool_rev2/selection_manifest_a2_strict_reaudit_v2.json`](sft_v2_pilot_pool_rev2/selection_manifest_a2_strict_reaudit_v2.json) | 严格复审原 A2 资产（不含回归）的哈希绑定 Manifest（22 样本 / 63 轮 / 8,021 有效 Token）。 |
| [`sft_v2_pilot_pool_rev2/selection_manifest_a3_0_with_regressions_v2.json`](sft_v2_pilot_pool_rev2/selection_manifest_a3_0_with_regressions_v2.json) | 纳入 3 例 CLI v2 回归的哈希绑定 Manifest（22 样本 / 75 轮 / 9,523 有效 Token）。 |
| [`sft_v2_pilot_pool_rev2/dry_run_comparison_a2_vs_a3_0.json`](sft_v2_pilot_pool_rev2/dry_run_comparison_a2_vs_a3_0.json) | A2 原版 vs A3.0 严格复审 vs A3.0 纳入回归三视图完整 CPU Dry-Run 对照指标。 |
