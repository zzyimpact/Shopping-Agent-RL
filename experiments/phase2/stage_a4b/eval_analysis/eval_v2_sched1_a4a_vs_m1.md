# Evaluation V2 分析报告

- **Baseline (A)**：`A4a-sched1`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **Candidate (B)**：`M1-Primary-sched1`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **配对共同任务数**：`256`（Fixed=`35`，Broken=`36`，McNemar `p=1.0`，95% Bootstrap CI=`[-0.0664, 0.0547]`）

## 1. 终局指标对比（8 项）

| 指标 | A4a-sched1 | M1-Primary-sched1 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 78.34% | 71.59% | -6.74pp |
| `r_strict` | 64.01% | 62.95% | -1.05pp |
| `r_succ` | 60.94% | 60.55% | -0.39pp |
| `r_finish` | 95.31% | 78.91% | -16.41pp |
| `r_category` | 94.14% | 78.91% | -15.23pp |
| `r_attribute` | 79.76% | 72.30% | -7.46pp |
| `r_option` | 64.65% | 63.80% | -0.85pp |
| `r_price` | 89.84% | 78.12% | -11.72pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=199`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | A4a-sched1 | M1-Primary-sched1 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 67.34% | 77.39% | +10.05pp |
| `cond_r_category` | 98.99% | 100.00% | +1.01pp |
| `cond_r_attribute` | 84.96% | 91.80% | +6.84pp |
| `cond_r_option` | 70.27% | 81.32% | +11.06pp |
| `cond_r_price` | 94.47% | 98.99% | +4.52pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | A4a-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (256/256) | 100.00% (256/256) |
| `nominal_target_click_rate` | 71.09% (182/256) | 73.05% (187/256) |
| `target_reach_rate` | 71.09% (182/256) | 73.44% (188/256) |
| `p_succ_given_reached_target` | 85.71% (156/182) | 82.45% (155/188) |
| `backtrack_rate_given_wrong_first_click` | 15.38% (12/78) | 29.09% (16/55) |
| `recovery_rate_given_wrong_first_click` | 5.13% (4/78) | 9.09% (5/55) |
| `subpage_visit_rate` | 4.30% (11/256) | 10.55% (27/256) |
| `subpage_death_rate` | 0.00% (0/11) | 0.00% (0/27) |
| `multi_group_completion_rate` | 81.25% (39/48) | 80.00% (32/40) |
| `multi_group_correct_rate` | 75.00% (36/48) | 75.00% (30/40) |
| `looping_rate` | 5.47% (14/256) | 21.88% (56/256) |
| `invalid_action_rate` | 0.39% (1/256) | 1.95% (5/256) |
| `malformed_action_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `loop_aborted_rate` | 0.00% (0/256) | 1.95% (5/256) |
| `server_state_uncertain_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `context_limit_rate` | 0.39% (1/256) | 2.34% (6/256) |
| `mean_steps` | 5.559 | 8.82 |
| `mean_generation_turns` | 5.73 | 9.246 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | A4a-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| `single_opt` (n=194) | 61.34% | 64.43% |
| `multi_opt` (n=62) | 59.68% | 48.39% |

### price_jump_risk

| 切片 | A4a-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| `opt_exceeds_budget` (n=79) | 54.43% | 53.16% |
| `within_budget` (n=177) | 63.84% | 63.84% |

### price_jump_risk_p1_aligned

| 切片 | A4a-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=68) | 55.88% | 51.47% |
| `within_budget_102pct` (n=188) | 62.77% | 63.83% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | A4a-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| 成功 (`success`) | 60.94% (156) | 60.55% (155) |
| 类目错误 (`wrong_category`) | 2.34% (6) | 0.00% (0) |
| 属性不符 (`attribute_mismatch`) | 21.88% (56) | 10.16% (26) |
| 规格选错 (`option_mismatch`) | 10.16% (26) | 8.20% (21) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 0.00% (0) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 0.39% (1) | 1.95% (5) |
| 超出上下文 (`context_limit`) | 0.39% (1) | 2.34% (6) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 3.91% (10) | 16.80% (43) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）

> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。

| 维度 / 指标 | A4a-sched1 | M1-Primary-sched1 |
|---|---:|---:|
| `[A] 模型逐轮原始错误率 (turns)` | 3.00% (44/1468) | 1.77% (42/2372) |
| `[A] 含原始错误任务占比 (episodes)` | 8.59% (22/256) | 8.20% (21/256) |
| `[A] 环境括号解析缺陷轮数 (非模型错)` | 0 | 0 |
| `[A] 同值重复点击轮数` | 4 | 10 |
| `[B] Harness 总干预次数` | 55 | 110 |
| `[C] M4 恢复后下一轮合法率` | 83.72% (36/43) | 70.41% (69/98) |
| `[C] M4 恢复后下一轮有效推进率` | 83.72% (36/43) | 70.41% (69/98) |
| `[C] M4 恢复后下一轮复错率` | 16.28% (7/43) | 26.53% (26/98) |
| `[C] 预算熔断中止率 (episodes)` | 0.39% (1/256) | 3.91% (10/256) |
| `[C] 服务端不确定安全中止率` | 0.00% (0/256) | 0.00% (0/256) |
| `[D] 系统无效终止率 (episodes)` | 0.39% (1/256) | 1.95% (5/256) |
| `[D] 平均额外恢复生成轮数` | 0.171 | 0.426 |

- **退化任务（Success → Fail）**：共 `36` 题，前 20 题：`602331822158, 619951515787, 628931259125, 641138468407, 644109457635, 647979536545, 658384403895, 659571250999, 673301646615, 691576191075, 699412033778, 717595877278, 719915979132, 732389748473, 736280939822, 757146006891, 766038823771, 769100141794, 779878182370, 783034387804`
- **Harness 干预按类明细 (B)**：`{"m1_format_normalization": 2, "m4_budget_exhausted": 10, "m4_local_invalid_recovery": 35, "m4_local_loop_guard": 63}`
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
