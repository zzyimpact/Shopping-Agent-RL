# Evaluation V2 分析报告

- **Baseline (A)**：`WP6-C_E1_v2_with_buy_remind_Smoke32`（`n=32`，provenance=`native`，harness=`v2.1-v2_with_buy_remind`）
- **Candidate (B)**：`WP6-G_E1_truthful_m3m5_Probe10`（`n=10`，provenance=`native`，harness=`v2.1-diagnostic_truthful_m3m5_probe`）
- **配对共同任务数**：`10`（Fixed=`7`，Broken=`1`，McNemar `p=0.070312`，95% Bootstrap CI=`[0.1, 0.9]`）

## 1. 终局指标对比（8 项）

| 指标 | WP6-C_E1_v2_with_buy_remind_Smoke32 | WP6-G_E1_truthful_m3m5_Probe10 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 73.44% | 79.58% | +7.51pp |
| `r_strict` | 57.81% | 76.67% | +36.67pp |
| `r_succ` | 46.88% | 70.00% | +60.00pp |
| `r_finish` | 93.75% | 90.00% | -10.00pp |
| `r_category` | 92.19% | 90.00% | -10.00pp |
| `r_attribute` | 79.95% | 80.00% | -10.00pp |
| `r_option` | 57.81% | 76.67% | +36.67pp |
| `r_price` | 87.50% | 90.00% | -10.00pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=9`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | WP6-C_E1_v2_with_buy_remind_Smoke32 | WP6-G_E1_truthful_m3m5_Probe10 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 0.00% | 77.78% | +77.78pp |
| `cond_r_category` | 100.00% | 100.00% | 0.00pp |
| `cond_r_attribute` | 88.89% | 88.89% | 0.00pp |
| `cond_r_option` | 33.33% | 85.19% | +51.85pp |
| `cond_r_price` | 100.00% | 100.00% | 0.00pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | WP6-C_E1_v2_with_buy_remind_Smoke32 | WP6-G_E1_truthful_m3m5_Probe10 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (32/32) | 100.00% (10/10) |
| `nominal_target_click_rate` | 75.00% (24/32) | 90.00% (9/10) |
| `target_reach_rate` | 75.00% (24/32) | 90.00% (9/10) |
| `p_succ_given_reached_target` | 62.50% (15/24) | 77.78% (7/9) |
| `backtrack_rate_given_wrong_first_click` | 14.29% (1/7) | 50.00% (1/2) |
| `recovery_rate_given_wrong_first_click` | 0.00% (0/7) | 0.00% (0/2) |
| `subpage_visit_rate` | 0.00% (0/32) | 0.00% (0/10) |
| `subpage_death_rate` | — (0/0) | — (0/0) |
| `multi_group_completion_rate` | 50.00% (9/18) | 87.50% (7/8) |
| `multi_group_correct_rate` | 44.44% (8/18) | 87.50% (7/8) |
| `looping_rate` | 6.25% (2/32) | 10.00% (1/10) |
| `invalid_action_rate` | 0.00% (0/32) | 0.00% (0/10) |
| `malformed_action_rate` | 0.00% (0/32) | 0.00% (0/10) |
| `loop_aborted_rate` | 0.00% (0/32) | 0.00% (0/10) |
| `server_state_uncertain_rate` | 0.00% (0/32) | 0.00% (0/10) |
| `context_limit_rate` | 0.00% (0/32) | 10.00% (1/10) |
| `mean_steps` | 5.969 | 7.6 |
| `mean_generation_turns` | 6.344 | 7.9 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | WP6-C_E1_v2_with_buy_remind_Smoke32 | WP6-G_E1_truthful_m3m5_Probe10 |
|---|---:|---:|
| `single_opt` (n=12) | 50.00% | 0.00% |
| `multi_opt` (n=20) | 45.00% | 77.78% |

### price_jump_risk

| 切片 | WP6-C_E1_v2_with_buy_remind_Smoke32 | WP6-G_E1_truthful_m3m5_Probe10 |
|---|---:|---:|
| `opt_exceeds_budget` (n=12) | 41.67% | 80.00% |
| `within_budget` (n=20) | 50.00% | 60.00% |

### price_jump_risk_p1_aligned

| 切片 | WP6-C_E1_v2_with_buy_remind_Smoke32 | WP6-G_E1_truthful_m3m5_Probe10 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=10) | 40.00% | 75.00% |
| `within_budget_102pct` (n=22) | 50.00% | 66.67% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | WP6-C_E1_v2_with_buy_remind_Smoke32 | WP6-G_E1_truthful_m3m5_Probe10 |
|---|---:|---:|
| 成功 (`success`) | 46.88% (15) | 70.00% (7) |
| 类目错误 (`wrong_category`) | 3.12% (1) | 0.00% (0) |
| 属性不符 (`attribute_mismatch`) | 15.62% (5) | 10.00% (1) |
| 规格选错 (`option_mismatch`) | 28.12% (9) | 10.00% (1) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 0.00% (0) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 0.00% (0) | 0.00% (0) |
| 超出上下文 (`context_limit`) | 0.00% (0) | 10.00% (1) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 6.25% (2) | 0.00% (0) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）

> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。

| 维度 / 指标 | WP6-C_E1_v2_with_buy_remind_Smoke32 | WP6-G_E1_truthful_m3m5_Probe10 |
|---|---:|---:|
| `[A] 模型逐轮原始错误率 (turns)` | 0.49% (1/203) | 0.00% (0/80) |
| `[A] 含原始错误任务占比 (episodes)` | 3.12% (1/32) | 0.00% (0/10) |
| `[A] 环境括号解析缺陷轮数 (非模型错)` | 0 | 0 |
| `[A] 同值重复点击轮数` | 1 | 0 |
| `[B] Harness 总干预次数` | 12 | 3 |
| `[C] M4 恢复后下一轮合法率` | 100.00% (2/2) | — (0/0) |
| `[C] M4 恢复后下一轮有效推进率` | 100.00% (2/2) | — (0/0) |
| `[C] M4 恢复后下一轮复错率` | 0.00% (0/2) | — (0/0) |
| `[C] 预算熔断中止率 (episodes)` | 0.00% (0/32) | 0.00% (0/10) |
| `[C] 服务端不确定安全中止率` | 0.00% (0/32) | 0.00% (0/10) |
| `[D] 系统无效终止率 (episodes)` | 0.00% (0/32) | 0.00% (0/10) |
| `[D] 平均额外恢复生成轮数` | 0.375 | 0.3 |

- **退化任务（Success → Fail）**：共 `1` 题，前 20 题：`862204127062`
- **Harness 干预按类明细 (B)**：`{"m5_soft_buy_reminder": 3}`
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
