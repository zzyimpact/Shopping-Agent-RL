# Evaluation V2 分析报告

- **Baseline (A)**：`RealCPU-Scripted-V1`（`n=3`，provenance=`synthetic_fixture`，harness=`v1-noop`）
- **Candidate (B)**：`RealCPU-Scripted-V2`（`n=3`，provenance=`synthetic_fixture`，harness=`v2.0-v2_with_buy_remind`）
- **配对共同任务数**：`3`（Fixed=`3`，Broken=`0`，McNemar `p=0.25`，95% Bootstrap CI=`[1.0, 1.0]`）

## 1. 终局指标对比（8 项）

| 指标 | RealCPU-Scripted-V1 | RealCPU-Scripted-V2 | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 0.00% | 100.00% | +100.00pp |
| `r_strict` | 0.00% | 100.00% | +100.00pp |
| `r_succ` | 0.00% | 100.00% | +100.00pp |
| `r_finish` | 0.00% | 100.00% | +100.00pp |
| `r_category` | 0.00% | 100.00% | +100.00pp |
| `r_attribute` | 0.00% | 100.00% | +100.00pp |
| `r_option` | 0.00% | 100.00% | +100.00pp |
| `r_price` | 0.00% | 100.00% | +100.00pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=0`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | RealCPU-Scripted-V1 | RealCPU-Scripted-V2 | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | — | — | — |
| `cond_r_category` | — | — | — |
| `cond_r_attribute` | — | — | — |
| `cond_r_option` | — | — | — |
| `cond_r_price` | — | — | — |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | RealCPU-Scripted-V1 | RealCPU-Scripted-V2 |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (3/3) | 100.00% (3/3) |
| `nominal_target_click_rate` | 100.00% (3/3) | 100.00% (3/3) |
| `target_reach_rate` | 100.00% (3/3) | 100.00% (3/3) |
| `p_succ_given_reached_target` | 0.00% (0/3) | 100.00% (3/3) |
| `backtrack_rate_given_wrong_first_click` | — (0/0) | — (0/0) |
| `recovery_rate_given_wrong_first_click` | — (0/0) | — (0/0) |
| `subpage_visit_rate` | 33.33% (1/3) | 33.33% (1/3) |
| `subpage_death_rate` | 100.00% (1/1) | 0.00% (0/1) |
| `multi_group_completion_rate` | — (0/0) | 100.00% (2/2) |
| `multi_group_correct_rate` | — (0/0) | 100.00% (2/2) |
| `looping_rate` | 33.33% (1/3) | 0.00% (0/3) |
| `invalid_action_rate` | 33.33% (1/3) | 0.00% (0/3) |
| `malformed_action_rate` | 66.67% (2/3) | 0.00% (0/3) |
| `loop_aborted_rate` | 0.00% (0/3) | 0.00% (0/3) |
| `context_limit_rate` | 0.00% (0/3) | 0.00% (0/3) |
| `mean_steps` | 4.0 | 6.0 |
| `mean_generation_turns` | 4.667 | 7.0 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | RealCPU-Scripted-V1 | RealCPU-Scripted-V2 |
|---|---:|---:|
| `single_opt` (n=1) | 0.00% | 100.00% |
| `multi_opt` (n=2) | 0.00% | 100.00% |

### price_jump_risk

| 切片 | RealCPU-Scripted-V1 | RealCPU-Scripted-V2 |
|---|---:|---:|
| `opt_exceeds_budget` (n=1) | 0.00% | 100.00% |
| `within_budget` (n=2) | 0.00% | 100.00% |

### price_jump_risk_p1_aligned

| 切片 | RealCPU-Scripted-V1 | RealCPU-Scripted-V2 |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=1) | 0.00% | 100.00% |
| `within_budget_102pct` (n=2) | 0.00% | 100.00% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | RealCPU-Scripted-V1 | RealCPU-Scripted-V2 |
|---|---:|---:|
| 成功 (`success`) | 0.00% (0) | 100.00% (3) |
| 类目错误 (`wrong_category`) | 0.00% (0) | 0.00% (0) |
| 属性不符 (`attribute_mismatch`) | 0.00% (0) | 0.00% (0) |
| 规格选错 (`option_mismatch`) | 0.00% (0) | 0.00% (0) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 66.67% (2) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 33.33% (1) | 0.00% (0) |
| 超出上下文 (`context_limit`) | 0.00% (0) | 0.00% (0) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 0.00% (0) | 0.00% (0) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

- **退化任务（Success → Fail）**：共 `0` 题（无）
- **Harness 双轨干预计数**：A=`0`（本地拦截 `0`），B=`5`（本地拦截 `3`）
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
