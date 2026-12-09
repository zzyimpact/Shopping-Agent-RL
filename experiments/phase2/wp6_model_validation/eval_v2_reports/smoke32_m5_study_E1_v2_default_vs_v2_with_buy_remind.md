# Evaluation V2 分析报告

- **Baseline (A)**：`WP6-B_E1_v2_default_Smoke32`（`n=32`，provenance=`native`，harness=`v2.1-v2_default`）
- **Candidate (B)**：`WP6-C_E1_v2_with_buy_remind_Smoke32`（`n=32`，provenance=`native`，harness=`v2.1-v2_with_buy_remind`）
- **配对共同任务数**：`32`（Fixed=`0`，Broken=`0`，McNemar `p=1.0`，95% Bootstrap CI=`[0.0, 0.0]`）

## 1. 终局指标对比（8 项）

| 指标 | WP6-B_E1_v2_default_Smoke32 | WP6-C_E1_v2_with_buy_remind_Smoke32 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 73.44% | 73.44% | 0.00pp |
| `r_strict` | 57.81% | 57.81% | 0.00pp |
| `r_succ` | 46.88% | 46.88% | 0.00pp |
| `r_finish` | 93.75% | 93.75% | 0.00pp |
| `r_category` | 92.19% | 92.19% | 0.00pp |
| `r_attribute` | 79.95% | 79.95% | 0.00pp |
| `r_option` | 57.81% | 57.81% | 0.00pp |
| `r_price` | 87.50% | 87.50% | 0.00pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=30`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | WP6-B_E1_v2_default_Smoke32 | WP6-C_E1_v2_with_buy_remind_Smoke32 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 50.00% | 50.00% | 0.00pp |
| `cond_r_category` | 98.33% | 98.33% | 0.00pp |
| `cond_r_attribute` | 85.28% | 85.28% | 0.00pp |
| `cond_r_option` | 61.67% | 61.67% | 0.00pp |
| `cond_r_price` | 93.33% | 93.33% | 0.00pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | WP6-B_E1_v2_default_Smoke32 | WP6-C_E1_v2_with_buy_remind_Smoke32 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (32/32) | 100.00% (32/32) |
| `nominal_target_click_rate` | 75.00% (24/32) | 75.00% (24/32) |
| `target_reach_rate` | 75.00% (24/32) | 75.00% (24/32) |
| `p_succ_given_reached_target` | 62.50% (15/24) | 62.50% (15/24) |
| `backtrack_rate_given_wrong_first_click` | 14.29% (1/7) | 14.29% (1/7) |
| `recovery_rate_given_wrong_first_click` | 0.00% (0/7) | 0.00% (0/7) |
| `subpage_visit_rate` | 0.00% (0/32) | 0.00% (0/32) |
| `subpage_death_rate` | — (0/0) | — (0/0) |
| `multi_group_completion_rate` | 50.00% (9/18) | 50.00% (9/18) |
| `multi_group_correct_rate` | 44.44% (8/18) | 44.44% (8/18) |
| `looping_rate` | 6.25% (2/32) | 6.25% (2/32) |
| `invalid_action_rate` | 0.00% (0/32) | 0.00% (0/32) |
| `malformed_action_rate` | 0.00% (0/32) | 0.00% (0/32) |
| `loop_aborted_rate` | 0.00% (0/32) | 0.00% (0/32) |
| `server_state_uncertain_rate` | 0.00% (0/32) | 0.00% (0/32) |
| `context_limit_rate` | 0.00% (0/32) | 0.00% (0/32) |
| `mean_steps` | 5.969 | 5.969 |
| `mean_generation_turns` | 6.031 | 6.344 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | WP6-B_E1_v2_default_Smoke32 | WP6-C_E1_v2_with_buy_remind_Smoke32 |
|---|---:|---:|
| `single_opt` (n=12) | 50.00% | 50.00% |
| `multi_opt` (n=20) | 45.00% | 45.00% |

### price_jump_risk

| 切片 | WP6-B_E1_v2_default_Smoke32 | WP6-C_E1_v2_with_buy_remind_Smoke32 |
|---|---:|---:|
| `opt_exceeds_budget` (n=12) | 41.67% | 41.67% |
| `within_budget` (n=20) | 50.00% | 50.00% |

### price_jump_risk_p1_aligned

| 切片 | WP6-B_E1_v2_default_Smoke32 | WP6-C_E1_v2_with_buy_remind_Smoke32 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=10) | 40.00% | 40.00% |
| `within_budget_102pct` (n=22) | 50.00% | 50.00% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | WP6-B_E1_v2_default_Smoke32 | WP6-C_E1_v2_with_buy_remind_Smoke32 |
|---|---:|---:|
| 成功 (`success`) | 46.88% (15) | 46.88% (15) |
| 类目错误 (`wrong_category`) | 3.12% (1) | 3.12% (1) |
| 属性不符 (`attribute_mismatch`) | 15.62% (5) | 15.62% (5) |
| 规格选错 (`option_mismatch`) | 28.12% (9) | 28.12% (9) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 0.00% (0) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 0.00% (0) | 0.00% (0) |
| 超出上下文 (`context_limit`) | 0.00% (0) | 0.00% (0) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 6.25% (2) | 6.25% (2) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）

> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。

| 维度 / 指标 | WP6-B_E1_v2_default_Smoke32 | WP6-C_E1_v2_with_buy_remind_Smoke32 |
|---|---:|---:|
| `[A] 模型逐轮原始错误率 (turns)` | 0.52% (1/193) | 0.49% (1/203) |
| `[A] 含原始错误任务占比 (episodes)` | 3.12% (1/32) | 3.12% (1/32) |
| `[A] 环境括号解析缺陷轮数 (非模型错)` | 0 | 0 |
| `[A] 同值重复点击轮数` | 1 | 1 |
| `[B] Harness 总干预次数` | 2 | 12 |
| `[C] M4 恢复后下一轮合法率` | 100.00% (2/2) | 100.00% (2/2) |
| `[C] M4 恢复后下一轮有效推进率` | 100.00% (2/2) | 100.00% (2/2) |
| `[C] M4 恢复后下一轮复错率` | 0.00% (0/2) | 0.00% (0/2) |
| `[C] 预算熔断中止率 (episodes)` | 0.00% (0/32) | 0.00% (0/32) |
| `[C] 服务端不确定安全中止率` | 0.00% (0/32) | 0.00% (0/32) |
| `[D] 系统无效终止率 (episodes)` | 0.00% (0/32) | 0.00% (0/32) |
| `[D] 平均额外恢复生成轮数` | 0.062 | 0.375 |

- **退化任务（Success → Fail）**：共 `0` 题（无）
- **Harness 干预按类明细 (B)**：`{"m4_local_invalid_recovery": 1, "m4_local_loop_guard": 1, "m5_soft_buy_reminder": 10}`
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
