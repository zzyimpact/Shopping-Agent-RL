# `badcase_bank.jsonl` 字段说明

每行一条 JSON。收录范围：E0、E1、E3（full-test 1343）和 E2（当前只有 Ascend [0,506)）的**全部失败 episode**，另加**判成功但推断购买非目标 ASIN** 的 episode（evaluator 可疑成功）。当前共 3,623 条：E0 1,207、E1 990、E2 452、E3 974。

| 字段 | 含义 |
|---|---|
| `badcase_id` | 稳定 ID：`WP04-<实验>-<题集>-<manifest_index 四位>`。在同一实验、同一题集下与数据分段无关，重跑或补数据后不变 |
| `experiment` / `run_device` / `task_set` | 实验（E0/E1/E2/E3）；设备（由 config 的 model_path 推断）；题集 |
| `task_id` / `manifest_index` / `episode_seed` | 题目 ID（即目标商品 ASIN）；TEST 清单下标；逐题采样 seed（=1+manifest_index） |
| `domain` / `category` | 来自 TEST 清单 |
| `source.episodes` | recv 相对路径加 `#L行号`，可回溯原始 episode 行。根目录是 `/data/ubuntu/hongfei_1/phase1-closeout/recv/`（只读） |
| `source.responses` / `responses_dedup` | 逐轮输出文件。必须按 manifest_index 取最后一次尝试（EV-09） |
| `outcome` | status 与 8 项指标（r_loose … r_price） |
| `termination` | 终止类型（同 status） |
| `failure_manifestation` | 终局主类别，复用 `src/analysis/error_taxonomy.py` |
| `candidate_categories` | 规则标签（多标签），定义见 `taxonomy.md` |
| `key_step` / `key_step_action` / `key_step_output_excerpt` | 规则选出的关键步（1 起）、该步动作、该步 Thought 摘录（≤110 字）。选择规则见 taxonomy §3 |
| `preceding_actions` | 关键步之前至多 2 个动作（截断） |
| `trajectory_summary` | 步数、搜索次数、改写次数、访问商品数、是否点过目标、推断购买是否目标、所购商品已选规格数、最长连续重复、`loop_type`、`target_exposure_evidence`（none / own_click / cross_run / own_observation） |
| `visible_evidence` | 历史运行统一为“未保存，归因受限”（EV-05）。有 policy_observation 的新运行为“原文可用” |
| `primary_cause` / `secondary_causes` | 规则主因 / 其余规则标签 |
| `confidence` | high / medium / low（规则置信度，定义见 taxonomy §3） |
| `alternative_explanations` | 主因之外可能成立的解释 |
| `data_gaps` | `NO_OBS(EV-05)`：没有 Observation 原文；`NO_TASK_TEXT(TA-11)`：TEST 指令与 persona 未随交接提供 |
| `fix_layer` | 可修复层：data / model / agent / system / eval / unknown（按主因映射） |
| `candidate_interventions` / `verification` | 候选干预 / 验证方法（按主因映射，完整表见 taxonomy §4） |
| `label_method` | `["rule"]`；经语义审查的条目为 `["rule", "agent-semantic"]` |
| `review_status` | `rule_only_unreviewed`，或 `agent_reviewed（非人工金标准）` |
| `agent_review`（仅抽样条目有） | `semantic_primary`、`agreement_with_rule`（agree / refine / disagree）、`semantic_tags`、`note`、`confidence`、`reviewer`、`review_date`、`evidence_basis` |

使用注意：

- 规则标签覆盖 100% 条目。Agent 语义审查覆盖 60 条（1.66%），抽样方法见 README §3。**语义审查由 LLM Agent 完成，不是人工金标准。**
- 历史运行都没有 Observation。凡涉及“模型当时看到了什么”的结论都只是有限归因。
- 只用于诊断。**不得**用 TEST badcase 构造训练数据（见 `phase2_proposal.md` §5）。
