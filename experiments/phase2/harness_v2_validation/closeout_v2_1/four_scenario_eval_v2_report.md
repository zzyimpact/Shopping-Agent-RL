# Evaluation V2 分析报告

- **Run**：`Closeout-V2.1-FourScenarioShowcase` (`4` tasks)
- **数据来源（Provenance）**：`synthetic_fixture`（含逐轮观测：`True`）
- **Harness 版本**：`v2.1-v2_with_buy_remind`

## 1. 终局指标（8 项）

| 指标 | 数值 |
|---|---:|
| `r_loose` | 50.00% |
| `r_strict` | 50.00% |
| `r_succ` | 50.00% |
| `r_finish` | 50.00% |
| `r_category` | 50.00% |
| `r_attribute` | 50.00% |
| `r_option` | 50.00% |
| `r_price` | 50.00% |

## 2. 过程指标（显式分子/分母；不可计算时显式标注原因）

| 指标 | 数值 |
|---|---:|
| `search_attempted_rate` | 100.00% (4/4) |
| `nominal_target_click_rate` | 75.00% (3/4) |
| `target_reach_rate` | 75.00% (3/4) |
| `p_succ_given_reached_target` | 66.67% (2/3) |
| `backtrack_rate_given_wrong_first_click` | — (0/0) |
| `recovery_rate_given_wrong_first_click` | — (0/0) |
| `subpage_visit_rate` | 25.00% (1/4) |
| `subpage_death_rate` | 0.00% (0/1) |
| `multi_group_completion_rate` | 100.00% (2/2) |
| `multi_group_correct_rate` | 100.00% (2/2) |
| `looping_rate` | 0.00% (0/4) |
| `invalid_action_rate` | 25.00% (1/4) |
| `malformed_action_rate` | 0.00% (0/4) |
| `loop_aborted_rate` | 0.00% (0/4) |
| `server_state_uncertain_rate` | 25.00% (1/4) |
| `context_limit_rate` | 0.00% (0/4) |
| `mean_steps` | 4.0 |
| `mean_generation_turns` | 5.75 |

## 3. 四层行为与系统解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果）

- **A. 模型原始行为**：逐轮原始错误率=`26.09% (6/23)`，含原始错误局占比=`75.00% (3/4)`（不含环境括号解析缺陷 `1` 轮、合法购买提醒 `1` 轮；同值连点 `1` 轮）
- **B. Harness 干预**：总计 `9` 次（本地拦截 `6`，规范化放行 `1`，按类：`{"m1_parser_compat": 1, "m4_budget_exhausted": 1, "m4_local_invalid_recovery": 4, "m4_local_loop_guard": 1, "m4_server_unsafe_abort": 1, "m5_soft_buy_reminder": 1}`，按细类：`{"blocked_redundant_reclick": 1, "normalized_v2_bracket_parse": 1, "server_unsafe_rejection_abort": 1, "soft_buy_remind_once": 1, "soft_invalid_recovery": 4, "soft_invalid_recovery_exhausted": 1}`）
- **C. 模型恢复能力**：M4 恢复机会=`5`，下一轮合法动作率=`40.00% (2/5)`，下一轮环境有效推进率=`20.00% (1/5)`，下一轮复错率=`60.00% (3/5)`，预算熔断率=`25.00% (1/4)`，服务端不确定中止率=`25.00% (1/4)`
- **D. 系统终局与成本**：系统无效终止率=`25.00% (1/4)`（区别于模型原始错误率），平均生成轮数=`5.75`，平均环境步数=`4.0`，平均额外恢复生成成本=`1.75` 轮/题
- 因果边界说明：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
