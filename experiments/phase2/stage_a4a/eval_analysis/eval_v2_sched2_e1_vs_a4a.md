# Evaluation V2 分析报告

- **Baseline (A)**：`E1-sched2`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **Candidate (B)**：`E1-A4a-Continue-v1-sched2`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **配对共同任务数**：`256`（Fixed=`32`，Broken=`25`，McNemar `p=0.427043`，95% Bootstrap CI=`[-0.0312, 0.0859]`）

## 1. 终局指标对比（8 项）

| 指标 | E1-sched2 | E1-A4a-Continue-v1-sched2 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 78.72% | 79.84% | +1.12pp |
| `r_strict` | 66.01% | 67.16% | +1.16pp |
| `r_succ` | 61.33% | 64.06% | +2.73pp |
| `r_finish` | 94.14% | 94.14% | 0.00pp |
| `r_category` | 93.55% | 94.14% | +0.59pp |
| `r_attribute` | 79.76% | 80.55% | +0.79pp |
| `r_option` | 67.64% | 68.75% | +1.11pp |
| `r_price` | 90.23% | 90.62% | +0.39pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=230`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | E1-sched2 | E1-A4a-Continue-v1-sched2 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 66.09% | 70.00% | +3.91pp |
| `cond_r_category` | 99.78% | 100.00% | +0.22pp |
| `cond_r_attribute` | 86.03% | 86.37% | +0.34pp |
| `cond_r_option` | 73.12% | 75.00% | +1.88pp |
| `cond_r_price` | 95.65% | 96.52% | +0.87pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | E1-sched2 | E1-A4a-Continue-v1-sched2 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (256/256) | 100.00% (256/256) |
| `nominal_target_click_rate` | 74.22% (190/256) | 75.39% (193/256) |
| `target_reach_rate` | 75.00% (192/256) | 75.78% (194/256) |
| `p_succ_given_reached_target` | 81.77% (157/192) | 84.54% (164/194) |
| `backtrack_rate_given_wrong_first_click` | 18.84% (13/69) | 22.22% (16/72) |
| `recovery_rate_given_wrong_first_click` | 10.14% (7/69) | 12.50% (9/72) |
| `subpage_visit_rate` | 3.52% (9/256) | 3.52% (9/256) |
| `subpage_death_rate` | 0.00% (0/9) | 0.00% (0/9) |
| `multi_group_completion_rate` | 56.10% (23/41) | 77.27% (34/44) |
| `multi_group_correct_rate` | 56.10% (23/41) | 70.45% (31/44) |
| `looping_rate` | 6.64% (17/256) | 6.25% (16/256) |
| `invalid_action_rate` | 0.39% (1/256) | 0.00% (0/256) |
| `malformed_action_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `loop_aborted_rate` | 0.00% (0/256) | 0.78% (2/256) |
| `server_state_uncertain_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `context_limit_rate` | 1.17% (3/256) | 0.39% (1/256) |
| `mean_steps` | 5.82 | 5.852 |
| `mean_generation_turns` | 5.922 | 5.961 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | E1-sched2 | E1-A4a-Continue-v1-sched2 |
|---|---:|---:|
| `single_opt` (n=194) | 68.56% | 68.04% |
| `multi_opt` (n=62) | 38.71% | 51.61% |

### price_jump_risk

| 切片 | E1-sched2 | E1-A4a-Continue-v1-sched2 |
|---|---:|---:|
| `opt_exceeds_budget` (n=79) | 54.43% | 59.49% |
| `within_budget` (n=177) | 64.41% | 66.10% |

### price_jump_risk_p1_aligned

| 切片 | E1-sched2 | E1-A4a-Continue-v1-sched2 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=68) | 52.94% | 55.88% |
| `within_budget_102pct` (n=188) | 64.36% | 67.02% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | E1-sched2 | E1-A4a-Continue-v1-sched2 |
|---|---:|---:|
| 成功 (`success`) | 61.33% (157) | 64.06% (164) |
| 类目错误 (`wrong_category`) | 1.17% (3) | 0.00% (0) |
| 属性不符 (`attribute_mismatch`) | 20.31% (52) | 20.70% (53) |
| 规格选错 (`option_mismatch`) | 11.33% (29) | 9.38% (24) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 0.00% (0) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 0.39% (1) | 0.00% (0) |
| 超出上下文 (`context_limit`) | 1.17% (3) | 0.39% (1) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 4.30% (11) | 5.47% (14) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）

> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。

| 维度 / 指标 | E1-sched2 | E1-A4a-Continue-v1-sched2 |
|---|---:|---:|
| `[A] 模型逐轮原始错误率 (turns)` | 1.71% (26/1519) | 1.24% (19/1527) |
| `[A] 含原始错误任务占比 (episodes)` | 7.03% (18/256) | 5.08% (13/256) |
| `[A] 环境括号解析缺陷轮数 (非模型错)` | 0 | 0 |
| `[A] 同值重复点击轮数` | 0 | 10 |
| `[B] Harness 总干预次数` | 34 | 36 |
| `[C] M4 恢复后下一轮合法率` | 96.00% (24/25) | 61.54% (16/26) |
| `[C] M4 恢复后下一轮有效推进率` | 96.00% (24/25) | 61.54% (16/26) |
| `[C] M4 恢复后下一轮复错率` | 0.00% (0/25) | 38.46% (10/26) |
| `[C] 预算熔断中止率 (episodes)` | 0.39% (1/256) | 0.78% (2/256) |
| `[C] 服务端不确定安全中止率` | 0.00% (0/256) | 0.00% (0/256) |
| `[D] 系统无效终止率 (episodes)` | 0.39% (1/256) | 0.00% (0/256) |
| `[D] 平均额外恢复生成轮数` | 0.102 | 0.109 |

- **退化任务（Success → Fail）**：共 `25` 题，前 20 题：`17134221244, 549896751449, 565485386906, 628931259125, 671021566151, 691576191075, 752391949874, 757146006891, 759057493364, 778848916646, 798983721712, 815024208209, 828549041275, 834362879308, 839070150759, 841652278918, 852163258368, 897652516665, 903443746020, 906079964795`
- **Harness 干预按类明细 (B)**：`{"m1_format_normalization": 8, "m4_budget_exhausted": 2, "m4_local_invalid_recovery": 11, "m4_local_loop_guard": 15}`
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
