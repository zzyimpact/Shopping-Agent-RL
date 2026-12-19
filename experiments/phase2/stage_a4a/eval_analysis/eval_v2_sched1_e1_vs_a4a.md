# Evaluation V2 分析报告

- **Baseline (A)**：`E1-sched1`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **Candidate (B)**：`E1-A4a-Continue-v1-sched1`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **配对共同任务数**：`256`（Fixed=`32`，Broken=`31`，McNemar `p=1.0`，95% Bootstrap CI=`[-0.0547, 0.0625]`）

## 1. 终局指标对比（8 项）

| 指标 | E1-sched1 | E1-A4a-Continue-v1-sched1 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 76.46% | 78.34% | +1.87pp |
| `r_strict` | 63.34% | 64.01% | +0.67pp |
| `r_succ` | 60.55% | 60.94% | +0.39pp |
| `r_finish` | 93.75% | 95.31% | +1.56pp |
| `r_category` | 92.97% | 94.14% | +1.17pp |
| `r_attribute` | 77.31% | 79.76% | +2.45pp |
| `r_option` | 64.84% | 64.65% | -0.20pp |
| `r_price` | 87.89% | 89.84% | +1.95pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=233`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | E1-sched1 | E1-A4a-Continue-v1-sched1 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 65.24% | 63.52% | -1.72pp |
| `cond_r_category` | 99.14% | 98.71% | -0.43pp |
| `cond_r_attribute` | 82.80% | 83.91% | +1.11pp |
| `cond_r_option` | 69.74% | 67.38% | -2.36pp |
| `cond_r_price` | 93.99% | 93.99% | 0.00pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | E1-sched1 | E1-A4a-Continue-v1-sched1 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (256/256) | 100.00% (256/256) |
| `nominal_target_click_rate` | 70.70% (181/256) | 71.09% (182/256) |
| `target_reach_rate` | 71.09% (182/256) | 71.09% (182/256) |
| `p_succ_given_reached_target` | 85.16% (155/182) | 85.71% (156/182) |
| `backtrack_rate_given_wrong_first_click` | 25.97% (20/77) | 15.38% (12/78) |
| `recovery_rate_given_wrong_first_click` | 12.99% (10/77) | 5.13% (4/78) |
| `subpage_visit_rate` | 5.47% (14/256) | 4.30% (11/256) |
| `subpage_death_rate` | 0.00% (0/14) | 0.00% (0/11) |
| `multi_group_completion_rate` | 70.00% (28/40) | 81.25% (39/48) |
| `multi_group_correct_rate` | 67.50% (27/40) | 75.00% (36/48) |
| `looping_rate` | 8.59% (22/256) | 5.47% (14/256) |
| `invalid_action_rate` | 0.39% (1/256) | 0.39% (1/256) |
| `malformed_action_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `loop_aborted_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `server_state_uncertain_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `context_limit_rate` | 0.78% (2/256) | 0.39% (1/256) |
| `mean_steps` | 6.164 | 5.559 |
| `mean_generation_turns` | 6.363 | 5.73 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | E1-sched1 | E1-A4a-Continue-v1-sched1 |
|---|---:|---:|
| `single_opt` (n=194) | 65.46% | 61.34% |
| `multi_opt` (n=62) | 45.16% | 59.68% |

### price_jump_risk

| 切片 | E1-sched1 | E1-A4a-Continue-v1-sched1 |
|---|---:|---:|
| `opt_exceeds_budget` (n=79) | 49.37% | 54.43% |
| `within_budget` (n=177) | 65.54% | 63.84% |

### price_jump_risk_p1_aligned

| 切片 | E1-sched1 | E1-A4a-Continue-v1-sched1 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=68) | 50.00% | 55.88% |
| `within_budget_102pct` (n=188) | 64.36% | 62.77% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | E1-sched1 | E1-A4a-Continue-v1-sched1 |
|---|---:|---:|
| 成功 (`success`) | 60.55% (155) | 60.94% (156) |
| 类目错误 (`wrong_category`) | 1.56% (4) | 2.34% (6) |
| 属性不符 (`attribute_mismatch`) | 24.22% (62) | 21.88% (56) |
| 规格选错 (`option_mismatch`) | 7.42% (19) | 10.16% (26) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 0.00% (0) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 0.39% (1) | 0.39% (1) |
| 超出上下文 (`context_limit`) | 0.78% (2) | 0.39% (1) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 5.08% (13) | 3.91% (10) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）

> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。

| 维度 / 指标 | E1-sched1 | E1-A4a-Continue-v1-sched1 |
|---|---:|---:|
| `[A] 模型逐轮原始错误率 (turns)` | 1.53% (25/1631) | 3.00% (44/1468) |
| `[A] 含原始错误任务占比 (episodes)` | 5.86% (15/256) | 8.59% (22/256) |
| `[A] 环境括号解析缺陷轮数 (非模型错)` | 0 | 0 |
| `[A] 同值重复点击轮数` | 1 | 4 |
| `[B] Harness 总干预次数` | 55 | 55 |
| `[C] M4 恢复后下一轮合法率` | 96.00% (48/50) | 83.72% (36/43) |
| `[C] M4 恢复后下一轮有效推进率` | 96.00% (48/50) | 83.72% (36/43) |
| `[C] M4 恢复后下一轮复错率` | 0.00% (0/50) | 16.28% (7/43) |
| `[C] 预算熔断中止率 (episodes)` | 0.39% (1/256) | 0.39% (1/256) |
| `[C] 服务端不确定安全中止率` | 0.00% (0/256) | 0.00% (0/256) |
| `[D] 系统无效终止率 (episodes)` | 0.39% (1/256) | 0.39% (1/256) |
| `[D] 平均额外恢复生成轮数` | 0.199 | 0.171 |

- **退化任务（Success → Fail）**：共 `31` 题，前 20 题：`563532035297, 632685620124, 649714847802, 698568938089, 722086785729, 724227893835, 732536908555, 740611115597, 759057493364, 793278191514, 802833754632, 819786919116, 822555286806, 839070150759, 871909265581, 889386302538, 899987259674, 902111942175, 903431482925, 903443746020`
- **Harness 干预按类明细 (B)**：`{"m1_format_normalization": 11, "m4_budget_exhausted": 1, "m4_local_invalid_recovery": 32, "m4_local_loop_guard": 11}`
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
