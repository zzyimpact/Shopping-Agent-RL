# Evaluation V2 分析报告

- **Baseline (A)**：`WP6-F1_E1_V1_Rep64`（`n=64`，provenance=`native`，harness=`v1-noop`）
- **Candidate (B)**：`WP6-F2_E1_v2_default_Rep64`（`n=64`，provenance=`native`，harness=`v2.1-v2_default`）
- **配对共同任务数**：`64`（Fixed=`8`，Broken=`3`，McNemar `p=0.226562`，95% Bootstrap CI=`[-0.0312, 0.1875]`）

## 1. 终局指标对比（8 项）

| 指标 | WP6-F1_E1_V1_Rep64 | WP6-F2_E1_v2_default_Rep64 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 76.18% | 79.75% | +3.57pp |
| `r_strict` | 60.32% | 65.40% | +5.08pp |
| `r_succ` | 54.69% | 62.50% | +7.81pp |
| `r_finish` | 87.50% | 93.75% | +6.25pp |
| `r_category` | 87.50% | 93.75% | +6.25pp |
| `r_attribute` | 79.06% | 81.98% | +2.93pp |
| `r_option` | 62.50% | 66.41% | +3.91pp |
| `r_price` | 82.81% | 87.50% | +4.69pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=55`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | WP6-F1_E1_V1_Rep64 | WP6-F2_E1_v2_default_Rep64 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 63.64% | 69.09% | +5.45pp |
| `cond_r_category` | 100.00% | 100.00% | 0.00pp |
| `cond_r_attribute` | 90.17% | 88.61% | -1.57pp |
| `cond_r_option` | 72.73% | 73.64% | +0.91pp |
| `cond_r_price` | 94.55% | 96.36% | +1.82pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | WP6-F1_E1_V1_Rep64 | WP6-F2_E1_v2_default_Rep64 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (64/64) | 100.00% (64/64) |
| `nominal_target_click_rate` | 73.44% (47/64) | 73.44% (47/64) |
| `target_reach_rate` | 73.44% (47/64) | 73.44% (47/64) |
| `p_succ_given_reached_target` | 74.47% (35/47) | 85.11% (40/47) |
| `backtrack_rate_given_wrong_first_click` | 15.00% (3/20) | 25.00% (5/20) |
| `recovery_rate_given_wrong_first_click` | 5.00% (1/20) | 10.00% (2/20) |
| `subpage_visit_rate` | 7.81% (5/64) | 4.69% (3/64) |
| `subpage_death_rate` | 20.00% (1/5) | 0.00% (0/3) |
| `multi_group_completion_rate` | 41.67% (5/12) | 75.00% (9/12) |
| `multi_group_correct_rate` | 41.67% (5/12) | 75.00% (9/12) |
| `looping_rate` | 9.38% (6/64) | 4.69% (3/64) |
| `invalid_action_rate` | 3.12% (2/64) | 0.00% (0/64) |
| `malformed_action_rate` | 0.00% (0/64) | 0.00% (0/64) |
| `loop_aborted_rate` | 0.00% (0/64) | 1.56% (1/64) |
| `server_state_uncertain_rate` | 0.00% (0/64) | 0.00% (0/64) |
| `context_limit_rate` | 0.00% (0/64) | 1.56% (1/64) |
| `mean_steps` | 6.766 | 5.531 |
| `mean_generation_turns` | 6.766 | 5.625 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | WP6-F1_E1_V1_Rep64 | WP6-F2_E1_v2_default_Rep64 |
|---|---:|---:|
| `single_opt` (n=49) | 61.22% | 63.27% |
| `multi_opt` (n=15) | 33.33% | 60.00% |

### price_jump_risk

| 切片 | WP6-F1_E1_V1_Rep64 | WP6-F2_E1_v2_default_Rep64 |
|---|---:|---:|
| `opt_exceeds_budget` (n=17) | 52.94% | 58.82% |
| `within_budget` (n=47) | 55.32% | 63.83% |

### price_jump_risk_p1_aligned

| 切片 | WP6-F1_E1_V1_Rep64 | WP6-F2_E1_v2_default_Rep64 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=14) | 42.86% | 57.14% |
| `within_budget_102pct` (n=50) | 58.00% | 64.00% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | WP6-F1_E1_V1_Rep64 | WP6-F2_E1_v2_default_Rep64 |
|---|---:|---:|
| 成功 (`success`) | 54.69% (35) | 62.50% (40) |
| 类目错误 (`wrong_category`) | 0.00% (0) | 0.00% (0) |
| 属性不符 (`attribute_mismatch`) | 17.19% (11) | 21.88% (14) |
| 规格选错 (`option_mismatch`) | 15.62% (10) | 9.38% (6) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 0.00% (0) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 3.12% (2) | 0.00% (0) |
| 超出上下文 (`context_limit`) | 0.00% (0) | 1.56% (1) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 9.38% (6) | 4.69% (3) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）

> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。

| 维度 / 指标 | WP6-F1_E1_V1_Rep64 | WP6-F2_E1_v2_default_Rep64 |
|---|---:|---:|
| `[A] 模型逐轮原始错误率 (turns)` | 0.46% (2/433) | 0.55% (2/361) |
| `[A] 含原始错误任务占比 (episodes)` | 3.12% (2/64) | 3.12% (2/64) |
| `[A] 环境括号解析缺陷轮数 (非模型错)` | 0 | 0 |
| `[A] 同值重复点击轮数` | 0 | 4 |
| `[B] Harness 总干预次数` | 0 | 6 |
| `[C] M4 恢复后下一轮合法率` | — (0/0) | 40.00% (2/5) |
| `[C] M4 恢复后下一轮有效推进率` | — (0/0) | 40.00% (2/5) |
| `[C] M4 恢复后下一轮复错率` | — (0/0) | 60.00% (3/5) |
| `[C] 预算熔断中止率 (episodes)` | 0.00% (0/64) | 1.56% (1/64) |
| `[C] 服务端不确定安全中止率` | 0.00% (0/64) | 0.00% (0/64) |
| `[D] 系统无效终止率 (episodes)` | 3.12% (2/64) | 0.00% (0/64) |
| `[D] 平均额外恢复生成轮数` | 0.0 | 0.094 |

- **退化任务（Success → Fail）**：共 `3` 题，前 20 题：`793278191514, 834362879308, 943592102498`
- **Harness 干预按类明细 (B)**：`{"m4_budget_exhausted": 1, "m4_local_invalid_recovery": 2, "m4_local_loop_guard": 3}`
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
