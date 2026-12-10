# Evaluation V2 分析报告

- **Baseline (A)**：`Full-E0-Base-V2.2`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **Candidate (B)**：`Full-E1-SFT-V2.2`（`n=256`，provenance=`native`，harness=`v2.2-v2_default`）
- **配对共同任务数**：`256`（Fixed=`52`，Broken=`29`，McNemar `p=0.013999`，95% Bootstrap CI=`[0.0234, 0.1562]`）

## 1. 终局指标对比（8 项）

| 指标 | Full-E0-Base-V2.2 | Full-E1-SFT-V2.2 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 67.28% | 76.46% | +9.19pp |
| `r_strict` | 54.37% | 63.34% | +8.97pp |
| `r_succ` | 51.56% | 60.55% | +8.98pp |
| `r_finish` | 82.03% | 93.75% | +11.72pp |
| `r_category` | 81.45% | 92.97% | +11.52pp |
| `r_attribute` | 69.29% | 77.31% | +8.03pp |
| `r_option` | 55.40% | 64.84% | +9.44pp |
| `r_price` | 78.91% | 87.89% | +8.98pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=199`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | Full-E0-Base-V2.2 | Full-E1-SFT-V2.2 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 63.32% | 64.32% | +1.01pp |
| `cond_r_category` | 99.25% | 98.99% | -0.25pp |
| `cond_r_attribute` | 84.92% | 82.01% | -2.92pp |
| `cond_r_option` | 68.26% | 69.85% | +1.59pp |
| `cond_r_price` | 95.98% | 92.96% | -3.02pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | Full-E0-Base-V2.2 | Full-E1-SFT-V2.2 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (256/256) | 100.00% (256/256) |
| `nominal_target_click_rate` | 69.92% (179/256) | 70.70% (181/256) |
| `target_reach_rate` | 69.92% (179/256) | 71.09% (182/256) |
| `p_succ_given_reached_target` | 73.74% (132/179) | 85.16% (155/182) |
| `backtrack_rate_given_wrong_first_click` | 39.56% (36/91) | 25.97% (20/77) |
| `recovery_rate_given_wrong_first_click` | 10.99% (10/91) | 12.99% (10/77) |
| `subpage_visit_rate` | 32.03% (82/256) | 5.47% (14/256) |
| `subpage_death_rate` | 0.00% (0/82) | 0.00% (0/14) |
| `multi_group_completion_rate` | 65.79% (25/38) | 70.00% (28/40) |
| `multi_group_correct_rate` | 63.16% (24/38) | 67.50% (27/40) |
| `looping_rate` | 25.78% (66/256) | 8.59% (22/256) |
| `invalid_action_rate` | 0.39% (1/256) | 0.39% (1/256) |
| `malformed_action_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `loop_aborted_rate` | 0.39% (1/256) | 0.00% (0/256) |
| `server_state_uncertain_rate` | 0.00% (0/256) | 0.00% (0/256) |
| `context_limit_rate` | 1.95% (5/256) | 0.78% (2/256) |
| `mean_steps` | 9.844 | 6.164 |
| `mean_generation_turns` | 10.16 | 6.363 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | Full-E0-Base-V2.2 | Full-E1-SFT-V2.2 |
|---|---:|---:|
| `single_opt` (n=194) | 55.15% | 65.46% |
| `multi_opt` (n=62) | 40.32% | 45.16% |

### price_jump_risk

| 切片 | Full-E0-Base-V2.2 | Full-E1-SFT-V2.2 |
|---|---:|---:|
| `opt_exceeds_budget` (n=79) | 37.97% | 49.37% |
| `within_budget` (n=177) | 57.63% | 65.54% |

### price_jump_risk_p1_aligned

| 切片 | Full-E0-Base-V2.2 | Full-E1-SFT-V2.2 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=68) | 39.71% | 50.00% |
| `within_budget_102pct` (n=188) | 55.85% | 64.36% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | Full-E0-Base-V2.2 | Full-E1-SFT-V2.2 |
|---|---:|---:|
| 成功 (`success`) | 51.56% (132) | 60.55% (155) |
| 类目错误 (`wrong_category`) | 1.17% (3) | 1.56% (4) |
| 属性不符 (`attribute_mismatch`) | 18.75% (48) | 24.22% (62) |
| 规格选错 (`option_mismatch`) | 10.55% (27) | 7.42% (19) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 0.00% (0) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 0.39% (1) | 0.39% (1) |
| 超出上下文 (`context_limit`) | 1.95% (5) | 0.78% (2) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 15.62% (40) | 5.08% (13) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）

> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。

| 维度 / 指标 | Full-E0-Base-V2.2 | Full-E1-SFT-V2.2 |
|---|---:|---:|
| `[A] 模型逐轮原始错误率 (turns)` | 3.11% (81/2605) | 1.53% (25/1631) |
| `[A] 含原始错误任务占比 (episodes)` | 22.27% (57/256) | 5.86% (15/256) |
| `[A] 环境括号解析缺陷轮数 (非模型错)` | 0 | 0 |
| `[A] 同值重复点击轮数` | 0 | 1 |
| `[B] Harness 总干预次数` | 98 | 55 |
| `[C] M4 恢复后下一轮合法率` | 93.59% (73/78) | 96.00% (48/50) |
| `[C] M4 恢复后下一轮有效推进率` | 93.59% (73/78) | 96.00% (48/50) |
| `[C] M4 恢复后下一轮复错率` | 5.13% (4/78) | 0.00% (0/50) |
| `[C] 预算熔断中止率 (episodes)` | 0.78% (2/256) | 0.39% (1/256) |
| `[C] 服务端不确定安全中止率` | 0.00% (0/256) | 0.00% (0/256) |
| `[D] 系统无效终止率 (episodes)` | 0.39% (1/256) | 0.39% (1/256) |
| `[D] 平均额外恢复生成轮数` | 0.316 | 0.199 |

- **退化任务（Success → Fail）**：共 `29` 题，前 20 题：`17134221244, 565485386906, 602331822158, 644109457635, 684621218681, 698324624268, 699174039951, 699412033778, 734036741429, 757146006891, 785358970227, 790795800557, 803081495250, 808446341767, 808728432952, 815457457947, 840887811241, 841425582369, 841652278918, 852839436247`
- **Harness 干预按类明细 (B)**：`{"m1_format_normalization": 4, "m4_budget_exhausted": 1, "m4_local_invalid_recovery": 20, "m4_local_loop_guard": 30}`
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
