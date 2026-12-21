# Evaluation V2 分析报告

- **Baseline (A)**：`M2-BudgetCtrl-sched1`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **Candidate (B)**：`M1-Primary-sched1`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **配对共同任务数**：`256`（Fixed=`39`，Broken=`29`，McNemar `p=0.27499`，95% Bootstrap CI=`[-0.0234, 0.1016]`）

## 1. 终局指标对比（8 项）

| 指标 | M2-BudgetCtrl-sched1 | M1-Primary-sched1 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 68.61% | 71.59% | +2.98pp |
| `r_strict` | 59.15% | 62.95% | +3.80pp |
| `r_succ` | 56.64% | 60.55% | +3.91pp |
| `r_finish` | 78.91% | 78.91% | 0.00pp |
| `r_category` | 78.52% | 78.91% | +0.39pp |
| `r_attribute` | 70.04% | 72.30% | +2.25pp |
| `r_option` | 59.57% | 63.80% | +4.23pp |
| `r_price` | 75.78% | 78.12% | +2.34pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=169`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | M2-BudgetCtrl-sched1 | M1-Primary-sched1 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 75.15% | 79.29% | +4.14pp |
| `cond_r_category` | 99.70% | 100.00% | +0.30pp |
| `cond_r_attribute` | 89.55% | 92.48% | +2.93pp |
| `cond_r_option` | 77.12% | 82.74% | +5.62pp |
| `cond_r_price` | 97.04% | 99.41% | +2.37pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | M2-BudgetCtrl-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (256/256) | 100.00% (256/256) |
| `nominal_target_click_rate` | 70.70% (181/256) | 73.05% (187/256) |
| `target_reach_rate` | 70.70% (181/256) | 73.44% (188/256) |
| `p_succ_given_reached_target` | 80.11% (145/181) | 82.45% (155/188) |
| `backtrack_rate_given_wrong_first_click` | 23.73% (14/59) | 29.09% (16/55) |
| `recovery_rate_given_wrong_first_click` | 5.08% (3/59) | 9.09% (5/55) |
| `subpage_visit_rate` | 12.50% (32/256) | 10.55% (27/256) |
| `subpage_death_rate` | 0.00% (0/32) | 0.00% (0/27) |
| `multi_group_completion_rate` | 75.61% (31/41) | 80.00% (32/40) |
| `multi_group_correct_rate` | 70.73% (29/41) | 75.00% (30/40) |
| `looping_rate` | 23.44% (60/256) | 21.88% (56/256) |
| `invalid_action_rate` | 1.95% (5/256) | 1.95% (5/256) |
| `malformed_action_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `loop_aborted_rate` | 1.17% (3/256) | 1.95% (5/256) |
| `server_state_uncertain_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `context_limit_rate` | 0.78% (2/256) | 2.34% (6/256) |
| `mean_steps` | 9.148 | 8.82 |
| `mean_generation_turns` | 9.711 | 9.246 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | M2-BudgetCtrl-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| `single_opt` (n=194) | 59.79% | 64.43% |
| `multi_opt` (n=62) | 46.77% | 48.39% |

### price_jump_risk

| 切片 | M2-BudgetCtrl-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| `opt_exceeds_budget` (n=79) | 46.84% | 53.16% |
| `within_budget` (n=177) | 61.02% | 63.84% |

### price_jump_risk_p1_aligned

| 切片 | M2-BudgetCtrl-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=68) | 41.18% | 51.47% |
| `within_budget_102pct` (n=188) | 62.23% | 63.83% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | M2-BudgetCtrl-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| 成功 (`success`) | 56.64% (145) | 60.55% (155) |
| 类目错误 (`wrong_category`) | 0.78% (2) | 0.00% (0) |
| 属性不符 (`attribute_mismatch`) | 13.28% (34) | 10.16% (26) |
| 规格选错 (`option_mismatch`) | 8.20% (21) | 8.20% (21) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 0.00% (0) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 1.95% (5) | 1.95% (5) |
| 超出上下文 (`context_limit`) | 0.78% (2) | 2.34% (6) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 18.36% (47) | 16.80% (43) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）

> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。

| 维度 / 指标 | M2-BudgetCtrl-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| `[A] 模型逐轮原始错误率 (turns)` | 1.85% (46/2488) | 1.77% (42/2372) |
| `[A] 含原始错误任务占比 (episodes)` | 8.20% (21/256) | 8.20% (21/256) |
| `[A] 环境括号解析缺陷轮数 (非模型错)` | 0 | 0 |
| `[A] 同值重复点击轮数` | 3 | 10 |
| `[B] Harness 总干预次数` | 145 | 110 |
| `[C] M4 恢复后下一轮合法率` | 83.09% (113/136) | 70.41% (69/98) |
| `[C] M4 恢复后下一轮有效推进率` | 83.09% (113/136) | 70.41% (69/98) |
| `[C] M4 恢复后下一轮复错率` | 14.71% (20/136) | 26.53% (26/98) |
| `[C] 预算熔断中止率 (episodes)` | 3.12% (8/256) | 3.91% (10/256) |
| `[C] 服务端不确定安全中止率` | 0.00% (0/256) | 0.00% (0/256) |
| `[D] 系统无效终止率 (episodes)` | 1.95% (5/256) | 1.95% (5/256) |
| `[D] 平均额外恢复生成轮数` | 0.563 | 0.426 |

- **退化任务（Success → Fail）**：共 `29` 题，前 20 题：`599920730998, 641138468407, 647979536545, 673301646615, 699412033778, 719915979132, 722086785729, 724227893835, 734036741429, 736280939822, 740611115597, 759057493364, 766038823771, 870738369013, 871909265581, 889386302538, 890218958711, 907535852053, 909510491515, 910240262271`
- **Harness 干预按类明细 (B)**：`{"m1_format_normalization": 2, "m4_budget_exhausted": 10, "m4_local_invalid_recovery": 35, "m4_local_loop_guard": 63}`
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
