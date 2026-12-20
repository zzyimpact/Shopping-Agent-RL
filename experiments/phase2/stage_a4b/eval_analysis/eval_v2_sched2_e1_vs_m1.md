# Evaluation V2 分析报告

- **Baseline (A)**：`E1-sched2`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **Candidate (B)**：`M1-Primary-sched2`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **配对共同任务数**：`256`（Fixed=`34`，Broken=`49`，McNemar `p=0.123853`，95% Bootstrap CI=`[-0.1289, 0.0078]`）

## 1. 终局指标对比（8 项）

| 指标 | E1-sched2 | M1-Primary-sched2 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 78.72% | 69.14% | -9.58pp |
| `r_strict` | 66.01% | 58.71% | -7.29pp |
| `r_succ` | 61.33% | 55.47% | -5.86pp |
| `r_finish` | 94.14% | 78.91% | -15.23pp |
| `r_category` | 93.55% | 78.52% | -15.04pp |
| `r_attribute` | 79.76% | 70.29% | -9.47pp |
| `r_option` | 67.64% | 59.38% | -8.27pp |
| `r_price` | 90.23% | 77.73% | -12.50pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=194`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | E1-sched2 | M1-Primary-sched2 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 68.56% | 70.10% | +1.55pp |
| `cond_r_category` | 99.23% | 99.48% | +0.26pp |
| `cond_r_attribute` | 87.40% | 89.09% | +1.69pp |
| `cond_r_option` | 75.34% | 75.26% | -0.09pp |
| `cond_r_price` | 96.39% | 98.45% | +2.06pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | E1-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (256/256) | 100.00% (256/256) |
| `nominal_target_click_rate` | 74.22% (190/256) | 73.05% (187/256) |
| `target_reach_rate` | 75.00% (192/256) | 73.44% (188/256) |
| `p_succ_given_reached_target` | 81.77% (157/192) | 75.53% (142/188) |
| `backtrack_rate_given_wrong_first_click` | 18.84% (13/69) | 33.33% (20/60) |
| `recovery_rate_given_wrong_first_click` | 10.14% (7/69) | 5.00% (3/60) |
| `subpage_visit_rate` | 3.52% (9/256) | 16.02% (41/256) |
| `subpage_death_rate` | 0.00% (0/9) | 0.00% (0/41) |
| `multi_group_completion_rate` | 56.10% (23/41) | 70.45% (31/44) |
| `multi_group_correct_rate` | 56.10% (23/41) | 65.91% (29/44) |
| `looping_rate` | 6.64% (17/256) | 23.05% (59/256) |
| `invalid_action_rate` | 0.39% (1/256) | 0.78% (2/256) |
| `malformed_action_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `loop_aborted_rate` | 0.00% (0/256) | 0.78% (2/256) |
| `server_state_uncertain_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `context_limit_rate` | 1.17% (3/256) | 2.73% (7/256) |
| `mean_steps` | 5.82 | 9.473 |
| `mean_generation_turns` | 5.922 | 9.848 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | E1-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| `single_opt` (n=194) | 68.56% | 57.73% |
| `multi_opt` (n=62) | 38.71% | 48.39% |

### price_jump_risk

| 切片 | E1-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| `opt_exceeds_budget` (n=79) | 54.43% | 45.57% |
| `within_budget` (n=177) | 64.41% | 59.89% |

### price_jump_risk_p1_aligned

| 切片 | E1-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=68) | 52.94% | 42.65% |
| `within_budget_102pct` (n=188) | 64.36% | 60.11% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | E1-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| 成功 (`success`) | 61.33% (157) | 55.47% (142) |
| 类目错误 (`wrong_category`) | 1.17% (3) | 0.78% (2) |
| 属性不符 (`attribute_mismatch`) | 20.31% (52) | 12.50% (32) |
| 规格选错 (`option_mismatch`) | 11.33% (29) | 10.16% (26) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 0.00% (0) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 0.39% (1) | 0.78% (2) |
| 超出上下文 (`context_limit`) | 1.17% (3) | 2.73% (7) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 4.30% (11) | 17.58% (45) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）

> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。

| 维度 / 指标 | E1-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| `[A] 模型逐轮原始错误率 (turns)` | 1.71% (26/1519) | 1.19% (30/2527) |
| `[A] 含原始错误任务占比 (episodes)` | 7.03% (18/256) | 7.81% (20/256) |
| `[A] 环境括号解析缺陷轮数 (非模型错)` | 0 | 0 |
| `[A] 同值重复点击轮数` | 0 | 8 |
| `[B] Harness 总干预次数` | 34 | 100 |
| `[C] M4 恢复后下一轮合法率` | 96.00% (24/25) | 85.71% (78/91) |
| `[C] M4 恢复后下一轮有效推进率` | 96.00% (24/25) | 85.71% (78/91) |
| `[C] M4 恢复后下一轮复错率` | 0.00% (0/25) | 10.99% (10/91) |
| `[C] 预算熔断中止率 (episodes)` | 0.39% (1/256) | 1.56% (4/256) |
| `[C] 服务端不确定安全中止率` | 0.00% (0/256) | 0.00% (0/256) |
| `[D] 系统无效终止率 (episodes)` | 0.39% (1/256) | 0.78% (2/256) |
| `[D] 平均额外恢复生成轮数` | 0.102 | 0.375 |

- **退化任务（Success → Fail）**：共 `49` 题，前 20 题：`17134221244, 541121370262, 563532035297, 565485386906, 586202716632, 587654067744, 628931259125, 647979536545, 675330080579, 684621218681, 691576191075, 696620019115, 708329510732, 717595877278, 729696120619, 744126412319, 749077778296, 757146006891, 778848916646, 779878182370`
- **Harness 干预按类明细 (B)**：`{"m1_format_normalization": 5, "m4_budget_exhausted": 4, "m4_local_invalid_recovery": 23, "m4_local_loop_guard": 68}`
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
