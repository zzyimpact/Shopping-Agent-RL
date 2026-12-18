# Stage A3.1 实验资产目录说明

本目录保存 Phase II Stage A3.1（首批受控 Teacher 生产与历史锚定筛选）的全量结构化产物、原生轨迹、盲审与后验审核账本、正式分层母库及 CPU Dry-Run 结果。原 Phase I 资产及 Stage A1/A2/A3.0/A3.1-Prep 原生文件全程保持只读未改动。

## 目录结构

- `wp1_manifest/`
  - `branch_review_ledger_85.json`：85 道独立失败供给任务逐题分叉点复核账本（58 入选 / 8 合理替代排除 / 9 欠定或选项缺陷排除 / 2 已在旧试点 / 8 干净替补）。
  - `production_manifest_60.json`：冻结 60 例正式生产清单（40 δ 含 10 γ + 20 α，覆盖 58 独立任务，0 治理违规）。
  - `prefix_60_replay_verification.json`：60/60 严格原生前缀 V2.2 实境精确重放验证证明（`verified_exact == True`）。
- `internal_case_store/cases.json`：内部全量案例存储（含 `task_id`、前缀精确重放信息与溯源，严禁暴露给 Teacher/盲审子代理）。
- `decision_views/case_a31_001.json..060.json`：60 份严格白名单消毒后的 Teacher 决策视图。
- `alpha_runs/`
  - `alpha_20_submissions.json`：20 例独立构型 α 原始子代理产出汇总。
  - `alpha_20_env_verified.json`：20/20 V2.2 真实环境单步验证结果（`replay_exact=20, valid_env_exec=20`）。
- `delta_sessions/delta_case_a31_*.json`：全部 40 例构型 δ（含 10 例 γ）原生交互会话（含成功与 9 例失败诊断轨迹、全量 SHA-256 交付证明及终局评分）。
- `obs_views/delta_case_a31_*/turn_*.json`：全部 40 例 δ 逐轮全量无截断观测交付文件。
- `batch1_smoke_acceptance.json`：Batch 1（15 例：5 α + 10 δ）冒烟验收门禁报告（通过）。
- `subagent_isolation_and_cost_audit.json`：全部 75 个子代理（60 Teacher + 15 Blind Auditor）因果隔离、观测完整性与时间/Token 资源客观审计。
- `wp3_historical_70/`
  - `hist_70_selection_manifest.json`：70 条历史机械 Tier 1 候选分层选择与 V2.2 重放验证清单（25/20/10/5/10）。
  - `hist_70_v22_replayed_records.jsonl`：70 条历史轨迹 V2.2 实时重放适配记录（原生历史文本只读保留）。
  - `blind_audit_batches/hist_batch_01..07.json` & `blind_audit_outputs/hist_batch_01..07_verdicts.json`：7 批消毒盲审输入与独立盲审结论。
  - `hist_70_audit_ledger.json`：70 条历史锚定逐条审核汇总账本（57 full / 13 partial）。
- `wp4_audit/`
  - `teacher_blind_batches/` & `teacher_blind_outputs/`：60 例新生产 Teacher 消毒盲审输入（2 α + 4 δ 批次）与初审结论。
  - `consistency_recheck_batches/` & `consistency_recheck_outputs/`：14 例分层独立二审一致性复核输入与结论（12/14 完全一致，0 漏检）。
  - `teacher_60_audit_ledger.json`：60 例 Teacher 双阶段审核总账本。
  - `pilot_rev2_2_amendment.json`：`sftv2_a2_delta_case_a2_010` 非破坏性 rev2.2 修订说明（降级为 `needs_repair`）。
- `sft_v2_master_pool/`
  - `master_pool_a3_1.jsonl`：纯 Stage A3.1 正式分层候选母库（158 条：20 α + 40 δ + 28 δ 派生单步 + 70 历史锚定）。
  - `master_pool_a3_1_plus_pilot_rev2_2.jsonl`：叠加 rev2.2 修订旧试点的联合母库（供 View 4 绑定）。
  - `selection_manifest_view1_a31_teacher_only.json`（49 样本）
  - `selection_manifest_view2_hist_anchor_only.json`（70 样本）
  - `selection_manifest_view3_a31_default_union.json`（119 样本，默认候选联合视图）
  - `selection_manifest_view4_union_with_pilot_rev2_2.json`（140 样本，含去重 rev2.2 试点可选联合视图）
- `dry_runs/`
  - `stage_a3_1_dry_run_master_summary.json`：4 套候选视图及 3 种模板模式的真实 Qwen3-8B Tokenizer CPU dry-run 完整报告。
  - `view1_a31_teacher_only/`, `view2_hist_anchor_only/`, `view3_a31_default_union/`, `view4_union_with_pilot_rev2_2/`, `view3_no_think/`, `view3_eval_policy_last_turn_only/`：各视图独立 `sft_v2_preflight_report.json`。
