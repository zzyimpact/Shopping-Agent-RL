# Phase II Stage A2 结构化实验产物与原生试点资产索引

本目录落盘 **Stage A2（核心工程建设 + 真实小规模订阅 Agent Teacher 试点 + SFT-V2 试点母库与干跑预检）** 的全部结构化统计、审核账本与原生试点轨迹（严格保留全部成功、局部、待修复及异常中止记录，不做删改）。

> **关联权威文档**：
> - 综合研究报告：[`docs/phase2/STAGE_A2_RESEARCH_REPORT.md`](../../../docs/phase2/STAGE_A2_RESEARCH_REPORT.md)
> - 正式工程合同：[`docs/phase2/SFT_V2_ENGINEERING_CONTRACT.md`](../../../docs/phase2/SFT_V2_ENGINEERING_CONTRACT.md)
> - A1 审阅修正：[`docs/phase2/STAGE_A1_REVIEW_AMENDMENTS.md`](../../../docs/phase2/STAGE_A1_REVIEW_AMENDMENTS.md)

## 1. 45 前缀复核与精确重放验证（A2.1）

| 文件 | 说明 |
| --- | --- |
| [`prefix_45_replay_verification.json`](prefix_45_replay_verification.json) | 全量 45 个学生错误前缀在真实 V2.2 CPU 环境下的逐轮 SHA-256 重放验证结果（`raw_responses`: `45/45` 精确一致；`executed_actions_only`: `43/45`，实证 `021/024` 偏移）。 |
| [`prefix_45_review_ledger.json`](prefix_45_review_ledger.json) | 45 个前缀的人工/规则联合复核账本（状态分类、9 处分叉点前移/后移修正、3 类关键决策分布、44/45 有价值候选）。 |

## 2. 三视图因果隔离资产（A2.2）

> **隐私与因果边界警示**：`internal_case_store/` 与 `audit_views/posterior_*` 含任务真值（`task_id` / 目标 ASIN / 后验奖励），**严禁提供给任何 Decision Teacher 或盲审上下文**；Decision Teacher 仅可读取 `decision_views/` 或通过受限 CLI `scripts/phase2/sft_v2_teacher_cli.py` 交互。

| 路径 | 说明 |
| --- | --- |
| [`internal_case_store/cases.json`](internal_case_store/cases.json) | 20 道独立合法训练题的内部研究母库（`case_a2_001`..`case_a2_020`，经 `assert_sft_v2_task_ids_allowed` 验证 `violation_count=0`）。 |
| [`decision_views/`](decision_views/) | 20 份已通过 `assert_decision_view_clean` 零泄漏校验的脱敏 Decision View（`case_a2_001.json`..`case_a2_020.json` + 索引 `index.json`）。 |
| [`audit_views/`](audit_views/) | 盲审输入视图（`blind/blind_audit_alpha_18.json`、`blind/blind_audit_delta_12.json`）与后验审计视图（`posterior/posterior_audit_alpha_18.json`、`posterior/posterior_audit_delta_12.json`）。 |

## 3. 真实订阅 Agent 试点原生记录（A2.3）

| 路径 | 说明 |
| --- | --- |
| [`alpha_raw_submissions.json`](alpha_raw_submissions.json) | 构型 α 18 个独立新鲜上下文子代理提交的原生文本生成记录（`restricted_context_procedural`）。 |
| [`alpha_18_env_verified.json`](alpha_18_env_verified.json) | 构型 α 18 例经精确重放恢复并实际执行单步 V2.2 环境验证后的完整动作、观测与状态记录（`18/18` 合法、0 干预）。 |
| [`delta_sessions/`](delta_sessions/) | 构型 δ（含 4 例 γ 查询改写）全部 13 个真实交互会话原生日志：12 例正式完成会话（`12/12` `r_succ=1.0`，`56/56` 步合法、0 干预）+ 1 例已归档的 CLI smoke 异常中止会话（`delta_case_a2_001_f7682798.json`，原样保留）。 |
| [`subagent_isolation_audit.json`](subagent_isolation_audit.json) | 全部 33 个独立子代理（18 α + 13 δ + 2 盲审）的会话转录工具调用越界审计报告（`33/33` 零越界）。 |

## 4. 双阶段质量审核与生产效率统计（A2.3 / §7）

| 文件 | 说明 |
| --- | --- |
| [`quality_audit_ledger_30.json`](quality_audit_ledger_30.json) | 18 α + 12 正式 δ（外加 1 归档 smoke 中止）的独立盲审 + 后验双阶段审核总账本。 |
| [`production_efficiency_report.json`](production_efficiency_report.json) | 各构型尝试数、完成数、交互步数、有效监督轮/Token、实测环境耗时、人工介入次数及不可观测订阅额度诚实标注。 |

## 5. SFT-V2 试点母库、训练投影与干跑预检（A2.4）

| 路径 | 说明 |
| --- | --- |
| [`sft_v2_pilot_pool/master_pool.jsonl`](sft_v2_pilot_pool/master_pool.jsonl) | SFT-V2 分层母库试点文件（44 条：5 条 A1 rev1 学生自采 + 18 条 α + 12 条正式 δ + 9 条 δ 同源派生单步视图，完整保留四级文本字段与来源谱系）。 |
| [`sft_v2_pilot_pool/selection_manifest_pilot_v1.json`](sft_v2_pilot_pool/selection_manifest_pilot_v1.json) | 试点训练视图清单（严格按审核分级准入并执行 `source_lineage_id` 去重，选中 24 条有效监督记录）。 |
| [`sft_v2_pilot_pool/dry_run_preflight/sft_v2_preflight_report.json`](sft_v2_pilot_pool/dry_run_preflight/sft_v2_preflight_report.json) | `scripts/phase2/train_sft_v2.py --dry-run` 真实 Qwen3-8B Tokenizer 预检报告（`violation_count=0`，23 独立题，24 唯一来源样本，0 超长拒绝，76 有效轮，9,037 有效监督 Token）。 |
