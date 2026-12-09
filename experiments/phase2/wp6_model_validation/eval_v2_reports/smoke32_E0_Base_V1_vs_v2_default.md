# Evaluation V2 分析报告

- **Baseline (A)**：`WP6-E1_E0_V1_Smoke32`（`n=32`，provenance=`native`，harness=`v1-noop`）
- **Candidate (B)**：`WP6-E2_E0_v2_default_Smoke32`（`n=32`，provenance=`native`，harness=`v2.1-v2_default`）
- **配对共同任务数**：`32`（Fixed=`12`，Broken=`2`，McNemar `p=0.012939`，95% Bootstrap CI=`[0.125, 0.5312]`）

## 1. 终局指标对比（8 项）

| 指标 | WP6-E1_E0_V1_Smoke32 | WP6-E2_E0_v2_default_Smoke32 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 48.26% | 85.08% | +36.82pp |
| `r_strict` | 28.21% | 65.71% | +37.50pp |
| `r_succ` | 21.88% | 53.12% | +31.25pp |
| `r_finish` | 59.38% | 100.00% | +40.62pp |
| `r_category` | 59.38% | 100.00% | +40.62pp |
| `r_attribute` | 56.67% | 92.38% | +35.71pp |
| `r_option` | 29.17% | 66.67% | +37.50pp |
| `r_price` | 59.38% | 100.00% | +40.62pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=19`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | WP6-E1_E0_V1_Smoke32 | WP6-E2_E0_v2_default_Smoke32 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 36.84% | 57.89% | +21.05pp |
| `cond_r_category` | 100.00% | 100.00% | 0.00pp |
| `cond_r_attribute` | 95.45% | 95.45% | 0.00pp |
| `cond_r_option` | 49.12% | 75.44% | +26.32pp |
| `cond_r_price` | 100.00% | 100.00% | 0.00pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | WP6-E1_E0_V1_Smoke32 | WP6-E2_E0_v2_default_Smoke32 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (32/32) | 100.00% (32/32) |
| `nominal_target_click_rate` | 75.00% (24/32) | 84.38% (27/32) |
| `target_reach_rate` | 78.12% (25/32) | 87.50% (28/32) |
| `p_succ_given_reached_target` | 28.00% (7/25) | 60.71% (17/28) |
| `backtrack_rate_given_wrong_first_click` | 14.29% (1/7) | 50.00% (4/8) |
| `recovery_rate_given_wrong_first_click` | 0.00% (0/7) | 37.50% (3/8) |
| `subpage_visit_rate` | 50.00% (16/32) | 9.38% (3/32) |
| `subpage_death_rate` | 43.75% (7/16) | 0.00% (0/3) |
| `multi_group_completion_rate` | 33.33% (4/12) | 38.89% (7/18) |
| `multi_group_correct_rate` | 33.33% (4/12) | 33.33% (6/18) |
| `looping_rate` | 9.38% (3/32) | 0.00% (0/32) |
| `invalid_action_rate` | 31.25% (10/32) | 0.00% (0/32) |
| `malformed_action_rate` | 3.12% (1/32) | 0.00% (0/32) |
| `loop_aborted_rate` | 0.00% (0/32) | 0.00% (0/32) |
| `server_state_uncertain_rate` | 0.00% (0/32) | 0.00% (0/32) |
| `context_limit_rate` | 0.00% (0/32) | 0.00% (0/32) |
| `mean_steps` | 6.844 | 4.969 |
| `mean_generation_turns` | 6.875 | 5.062 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | WP6-E1_E0_V1_Smoke32 | WP6-E2_E0_v2_default_Smoke32 |
|---|---:|---:|
| `single_opt` (n=12) | 16.67% | 83.33% |
| `multi_opt` (n=20) | 25.00% | 35.00% |

### price_jump_risk

| 切片 | WP6-E1_E0_V1_Smoke32 | WP6-E2_E0_v2_default_Smoke32 |
|---|---:|---:|
| `opt_exceeds_budget` (n=12) | 25.00% | 41.67% |
| `within_budget` (n=20) | 20.00% | 60.00% |

### price_jump_risk_p1_aligned

| 切片 | WP6-E1_E0_V1_Smoke32 | WP6-E2_E0_v2_default_Smoke32 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=10) | 30.00% | 30.00% |
| `within_budget_102pct` (n=22) | 18.18% | 63.64% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | WP6-E1_E0_V1_Smoke32 | WP6-E2_E0_v2_default_Smoke32 |
|---|---:|---:|
| 成功 (`success`) | 21.88% (7) | 53.12% (17) |
| 类目错误 (`wrong_category`) | 0.00% (0) | 0.00% (0) |
| 属性不符 (`attribute_mismatch`) | 6.25% (2) | 12.50% (4) |
| 规格选错 (`option_mismatch`) | 31.25% (10) | 34.38% (11) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 3.12% (1) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 31.25% (10) | 0.00% (0) |
| 超出上下文 (`context_limit`) | 0.00% (0) | 0.00% (0) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 6.25% (2) | 0.00% (0) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）

> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。

| 维度 / 指标 | WP6-E1_E0_V1_Smoke32 | WP6-E2_E0_v2_default_Smoke32 |
|---|---:|---:|
| `[A] 模型逐轮原始错误率 (turns)` | 5.00% (11/220) | 4.94% (8/162) |
| `[A] 含原始错误任务占比 (episodes)` | 34.38% (11/32) | 9.38% (3/32) |
| `[A] 环境括号解析缺陷轮数 (非模型错)` | 0 | 0 |
| `[A] 同值重复点击轮数` | 0 | 1 |
| `[B] Harness 总干预次数` | 0 | 9 |
| `[C] M4 恢复后下一轮合法率` | — (0/0) | 100.00% (3/3) |
| `[C] M4 恢复后下一轮有效推进率` | — (0/0) | 100.00% (3/3) |
| `[C] M4 恢复后下一轮复错率` | — (0/0) | 0.00% (0/3) |
| `[C] 预算熔断中止率 (episodes)` | 0.00% (0/32) | 0.00% (0/32) |
| `[C] 服务端不确定安全中止率` | 0.00% (0/32) | 0.00% (0/32) |
| `[D] 系统无效终止率 (episodes)` | 31.25% (10/32) | 0.00% (0/32) |
| `[D] 平均额外恢复生成轮数` | 0.031 | 0.093 |

- **退化任务（Success → Fail）**：共 `2` 题，前 20 题：`815457457947, 923183536996`
- **Harness 干预按类明细 (B)**：`{"m1_format_normalization": 6, "m4_local_invalid_recovery": 2, "m4_local_loop_guard": 1}`
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
