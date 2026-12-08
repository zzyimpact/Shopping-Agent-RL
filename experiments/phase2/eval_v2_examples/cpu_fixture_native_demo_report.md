# Evaluation V2 分析报告

- **Baseline (A)**：`CPU-Fixture-V1-NoOp`（`n=3`，provenance=`synthetic_fixture`，harness=`v1-noop`）
- **Candidate (B)**：`CPU-Fixture-DualChannel-Demo`（`n=3`，provenance=`synthetic_fixture`，harness=`demo-dual-channel-stub`）
- **配对共同任务数**：`3`（Fixed=`2`，Broken=`0`，McNemar `p=0.5`，95% Bootstrap CI=`[0.0, 1.0]`）

## 1. 终局指标对比（8 项）

| 指标 | CPU-Fixture-V1-NoOp | CPU-Fixture-DualChannel-Demo | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 33.33% | 100.00% | +66.67pp |
| `r_strict` | 33.33% | 100.00% | +66.67pp |
| `r_succ` | 33.33% | 100.00% | +66.67pp |
| `r_finish` | 66.67% | 100.00% | +33.33pp |
| `r_category` | 66.67% | 100.00% | +33.33pp |
| `r_attribute` | 50.00% | 100.00% | +50.00pp |
| `r_option` | 33.33% | 100.00% | +66.67pp |
| `r_price` | 66.67% | 100.00% | +33.33pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=2`）

| 指标 | CPU-Fixture-V1-NoOp | CPU-Fixture-DualChannel-Demo | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 50.00% | 100.00% | +50.00pp |
| `cond_r_category` | 100.00% | 100.00% | 0.00pp |
| `cond_r_attribute` | 75.00% | 100.00% | +25.00pp |
| `cond_r_option` | 50.00% | 100.00% | +50.00pp |
| `cond_r_price` | 100.00% | 100.00% | 0.00pp |

## 3. 过程指标（显式分子 / 分母）

| 指标 | CPU-Fixture-V1-NoOp | CPU-Fixture-DualChannel-Demo |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (3/3) | 100.00% (3/3) |
| `nominal_target_click_rate` | 66.67% (2/3) | 100.00% (3/3) |
| `target_reach_rate` | 66.67% (2/3) | 100.00% (3/3) |
| `p_succ_given_reached_target` | 50.00% (1/2) | 100.00% (3/3) |
| `backtrack_rate_given_wrong_first_click` | 0.00% (0/1) | 100.00% (1/1) |
| `recovery_rate_given_wrong_first_click` | 0.00% (0/1) | 100.00% (1/1) |
| `subpage_visit_rate` | 0.00% (0/3) | 0.00% (0/3) |
| `subpage_death_rate` | — (0/0) | — (0/0) |
| `multi_group_completion_rate` | 100.00% (1/1) | 100.00% (2/2) |
| `looping_rate` | 0.00% (0/3) | 0.00% (0/3) |
| `invalid_action_rate` | 33.33% (1/3) | 0.00% (0/3) |
| `malformed_action_rate` | 0.00% (0/3) | 0.00% (0/3) |
| `context_limit_rate` | 0.00% (0/3) | 0.00% (0/3) |
| `mean_steps` | 3.0 | 3.667 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | CPU-Fixture-V1-NoOp | CPU-Fixture-DualChannel-Demo |
|---|---:|---:|
| `single_opt` (n=1) | 0.00% | 100.00% |
| `multi_opt` (n=2) | 50.00% | 100.00% |

### price_jump_risk

| 切片 | CPU-Fixture-V1-NoOp | CPU-Fixture-DualChannel-Demo |
|---|---:|---:|
| `opt_exceeds_budget` (n=1) | 0.00% | 100.00% |
| `within_budget` (n=2) | 50.00% | 100.00% |

## 5. 主错误类别分布与退化明细

| 类别 | CPU-Fixture-V1-NoOp | CPU-Fixture-DualChannel-Demo |
|---|---:|---:|
| 成功 (`success`) | 33.33% (1) | 100.00% (3) |
| 类目错误 (`wrong_category`) | 0.00% (0) | 0.00% (0) |
| 属性不符 (`attribute_mismatch`) | 33.33% (1) | 0.00% (0) |
| 规格选错 (`option_mismatch`) | 0.00% (0) | 0.00% (0) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 0.00% (0) | 0.00% (0) |
| 无效动作 (`invalid_action`) | 33.33% (1) | 0.00% (0) |
| 超出上下文 (`context_limit`) | 0.00% (0) | 0.00% (0) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 0.00% (0) | 0.00% (0) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.00% (0) | 0.00% (0) |

- **退化任务（Success → Fail）**：共 `0` 题（无）
- **Harness 双轨干预计数**：A=`0`，B=`1`
