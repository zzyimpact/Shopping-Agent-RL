# Evaluation V2 分析报告

- **Baseline (A)**：`Phase1-E0-Base (replay)`（`n=1343`，provenance=`replay_reconstructed`，harness=`v1-replay`）
- **Candidate (B)**：`Phase1-E1-SFT (replay)`（`n=1343`，provenance=`replay_reconstructed`，harness=`v1-replay`）
- **配对共同任务数**：`1343`（Fixed=`286`，Broken=`60`，McNemar `p=0.0`，95% Bootstrap CI=`[0.143, 0.1951]`）

## 1. 终局指标对比（8 项）

| 指标 | Phase1-E0-Base (replay) | Phase1-E1-SFT (replay) | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 25.23% | 53.71% | +28.48pp |
| `r_strict` | 11.70% | 31.52% | +19.82pp |
| `r_succ` | 10.28% | 27.10% | +16.83pp |
| `r_finish` | 40.28% | 77.44% | +37.16pp |
| `r_category` | 39.91% | 76.43% | +36.52pp |
| `r_attribute` | 26.27% | 56.44% | +30.17pp |
| `r_option` | 12.50% | 33.87% | +21.37pp |
| `r_price` | 37.23% | 71.11% | +33.88pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=442`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | Phase1-E0-Base (replay) | Phase1-E1-SFT (replay) | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 25.79% | 38.01% | +12.22pp |
| `cond_r_category` | 99.10% | 98.64% | -0.45pp |
| `cond_r_attribute` | 66.86% | 74.57% | +7.71pp |
| `cond_r_option` | 31.41% | 46.23% | +14.82pp |
| `cond_r_price` | 92.76% | 92.99% | +0.23pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | Phase1-E0-Base (replay) | Phase1-E1-SFT (replay) |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (1343/1343) | 100.00% (1343/1343) |
| `nominal_target_click_rate` | 37.53% (504/1343) | 46.61% (626/1343) |
| `target_reach_rate` | 37.68% (506/1343) | 47.43% (637/1343) |
| `p_succ_given_reached_target` | 27.27% (138/506) | 57.14% (364/637) |
| `backtrack_rate_given_wrong_first_click` | 20.07% (165/822) | 11.56% (80/692) |
| `recovery_rate_given_wrong_first_click` | 1.46% (12/822) | 1.59% (11/692) |
| `subpage_visit_rate` | 53.76% (722/1343) | 3.50% (47/1343) |
| `subpage_death_rate` | 35.87% (259/722) | 34.04% (16/47) |
| `multi_group_completion_rate` | 46.97% (31/66) | 25.98% (33/127) |
| `multi_group_correct_rate` | 39.39% (26/66) | 18.90% (24/127) |
| `looping_rate` | 37.01% (497/1343) | 17.65% (237/1343) |
| `invalid_action_rate` | 29.41% (395/1343) | 4.69% (63/1343) |
| `malformed_action_rate` | 1.64% (22/1343) | 1.19% (16/1343) |
| `loop_aborted_rate` | 0.00% (0/1343) | 0.00% (0/1343) |
| `context_limit_rate` | 4.24% (57/1343) | 3.13% (42/1343) |
| `mean_steps` | 12.424 | 8.363 |
| `mean_generation_turns` | 12.483 | 8.407 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | Phase1-E0-Base (replay) | Phase1-E1-SFT (replay) |
|---|---:|---:|
| `single_opt` (n=1005) | 11.04% | 33.63% |
| `multi_opt` (n=338) | 7.99% | 7.69% |

### price_jump_risk

| 切片 | Phase1-E0-Base (replay) | Phase1-E1-SFT (replay) |
|---|---:|---:|
| `opt_exceeds_budget` (n=396) | 9.34% | 19.95% |
| `within_budget` (n=947) | 10.67% | 30.10% |

### price_jump_risk_p1_aligned

| 切片 | Phase1-E0-Base (replay) | Phase1-E1-SFT (replay) |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=343) | 8.75% | 18.08% |
| `within_budget_102pct` (n=1000) | 10.80% | 30.20% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | Phase1-E0-Base (replay) | Phase1-E1-SFT (replay) |
|---|---:|---:|
| 成功 (`success`) | 10.28% (138) | 27.10% (364) |
| 类目错误 (`wrong_category`) | 0.74% (10) | 2.01% (27) |
| 属性不符 (`attribute_mismatch`) | 20.48% (275) | 31.05% (417) |
| 规格选错 (`option_mismatch`) | 8.79% (118) | 17.27% (232) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 1.64% (22) | 1.19% (16) |
| 无效动作 (`invalid_action`) | 29.41% (395) | 4.69% (63) |
| 超出上下文 (`context_limit`) | 4.24% (57) | 3.13% (42) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 24.42% (328) | 13.40% (180) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.15% (2) |

- **退化任务（Success → Fail）**：共 `60` 题，前 20 题：`527276602328, 565319875858, 623001212207, 638318527552, 644274726361, 653748528921, 656477264290, 671383326399, 675652412920, 676915953875, 679987333808, 692385500467, 692625458972, 693423339586, 726000379556, 728941316683, 730027278518, 733307052133, 756926881879, 777150746736`
- **Harness 双轨干预计数**：A=`0`（本地拦截 `0`），B=`0`（本地拦截 `0`）
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
