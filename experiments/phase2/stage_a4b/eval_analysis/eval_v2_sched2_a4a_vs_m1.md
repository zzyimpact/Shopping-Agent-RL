# Evaluation V2 分析报告

- **Baseline (A)**：`A4a-sched2`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **Candidate (B)**：`M1-Primary-sched2`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **配对共同任务数**：`256`（Fixed=`26`，Broken=`48`，McNemar `p=0.01408`，95% Bootstrap CI=`[-0.1523, -0.0234]`）

## 1. 终局指标对比（8 项）

| 指标 | A4a-sched2 | M1-Primary-sched2 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 79.84% | 69.14% | -10.70pp |
| `r_strict` | 67.16% | 58.71% | -8.45pp |
| `r_succ` | 64.06% | 55.47% | -8.59pp |
| `r_finish` | 94.14% | 78.91% | -15.23pp |
| `r_category` | 94.14% | 78.52% | -15.62pp |
| `r_attribute` | 80.55% | 70.29% | -10.26pp |
| `r_option` | 68.75% | 59.38% | -9.38pp |
| `r_price` | 90.62% | 77.73% | -12.89pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=197`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | A4a-sched2 | M1-Primary-sched2 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 72.08% | 70.56% | -1.52pp |
| `cond_r_category` | 100.00% | 99.75% | -0.25pp |
| `cond_r_attribute` | 87.56% | 89.31% | +1.75pp |
| `cond_r_option` | 77.41% | 75.38% | -2.03pp |
| `cond_r_price` | 96.45% | 98.48% | +2.03pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | A4a-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (256/256) | 100.00% (256/256) |
| `nominal_target_click_rate` | 75.39% (193/256) | 73.05% (187/256) |
| `target_reach_rate` | 75.78% (194/256) | 73.44% (188/256) |
| `p_succ_given_reached_target` | 84.54% (164/194) | 75.53% (142/188) |
| `backtrack_rate_given_wrong_first_click` | 22.22% (16/72) | 33.33% (20/60) |
| `recovery_rate_given_wrong_first_click` | 12.50% (9/72) | 5.00% (3/60) |
| `subpage_visit_rate` | 3.52% (9/256) | 16.02% (41/256) |
| `subpage_death_rate` | 0.00% (0/9) | 0.00% (0/41) |
| `multi_group_completion_rate` | 77.27% (34/44) | 70.45% (31/44) |
| `multi_group_correct_rate` | 70.45% (31/44) | 65.91% (29/44) |
| `looping_rate` | 6.25% (16/256) | 23.05% (59/256) |
| `invalid_action_rate` | 0.00% (0/256) | 0.78% (2/256) |
| `malformed_action_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `loop_aborted_rate` | 0.78% (2/256) | 0.78% (2/256) |
| `server_state_uncertain_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `context_limit_rate` | 0.39% (1/256) | 2.73% (7/256) |
| `mean_steps` | 5.852 | 9.473 |
| `mean_generation_turns` | 5.961 | 9.848 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | A4a-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| `single_opt` (n=194) | 68.04% | 57.73% |
| `multi_opt` (n=62) | 51.61% | 48.39% |

### price_jump_risk

| 切片 | A4a-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| `opt_exceeds_budget` (n=79) | 59.49% | 45.57% |
| `within_budget` (n=177) | 66.10% | 59.89% |

### price_jump_risk_p1_aligned

| 切片 | A4a-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=68) | 55.88% | 42.65% |
| `within_budget_102pct` (n=188) | 67.02% | 60.11% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | A4a-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| 成功 (`success`) | 64.06% (164) | 55.47% (142) |
| 类目错误 (`wrong_category`) | 0.00% (0) | 0.78% (2) |
| 属性不符 (`attribute_mismatch`) | 20.70% (53) | 12.50% (32) |
| 规格选错 (`option_mismatch`) | 9.38% (24) | 10.16% (26) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 0.00% (0) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 0.00% (0) | 0.78% (2) |
| 超出上下文 (`context_limit`) | 0.39% (1) | 2.73% (7) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 5.47% (14) | 17.58% (45) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）

> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。

| 维度 / 指标 | A4a-sched2 | M1-Primary-sched2 |
|---|---:|---:|
| `[A] 模型逐轮原始错误率 (turns)` | 1.24% (19/1527) | 1.19% (30/2527) |
| `[A] 含原始错误任务占比 (episodes)` | 5.08% (13/256) | 7.81% (20/256) |
| `[A] 环境括号解析缺陷轮数 (非模型错)` | 0 | 0 |
| `[A] 同值重复点击轮数` | 10 | 8 |
| `[B] Harness 总干预次数` | 36 | 100 |
| `[C] M4 恢复后下一轮合法率` | 61.54% (16/26) | 85.71% (78/91) |
| `[C] M4 恢复后下一轮有效推进率` | 61.54% (16/26) | 85.71% (78/91) |
| `[C] M4 恢复后下一轮复错率` | 38.46% (10/26) | 10.99% (10/91) |
| `[C] 预算熔断中止率 (episodes)` | 0.78% (2/256) | 1.56% (4/256) |
| `[C] 服务端不确定安全中止率` | 0.00% (0/256) | 0.00% (0/256) |
| `[D] 系统无效终止率 (episodes)` | 0.00% (0/256) | 0.78% (2/256) |
| `[D] 平均额外恢复生成轮数` | 0.109 | 0.375 |

- **退化任务（Success → Fail）**：共 `48` 题，前 20 题：`541121370262, 557663680373, 563532035297, 586202716632, 587654067744, 599920730998, 647979536545, 675330080579, 684621218681, 696620019115, 699174039951, 708329510732, 717595877278, 724227893835, 729696120619, 737255889386, 744126412319, 749077778296, 771722702696, 779878182370`
- **Harness 干预按类明细 (B)**：`{"m1_format_normalization": 5, "m4_budget_exhausted": 4, "m4_local_invalid_recovery": 23, "m4_local_loop_guard": 68}`
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
