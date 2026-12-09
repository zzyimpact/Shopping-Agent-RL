# Evaluation V2 分析报告

- **Baseline (A)**：`Phase1-E1-SFT (replay)`（`n=1343`，provenance=`replay_reconstructed`，harness=`v1-replay`）
- **Candidate (B)**：`Phase1-E3-SFT-GRPO (replay)`（`n=1343`，provenance=`replay_reconstructed`，harness=`v1-replay`）
- **配对共同任务数**：`1343`（Fixed=`115`，Broken=`100`，McNemar `p=0.339701`，95% Bootstrap CI=`[-0.0104, 0.0335]`）

## 1. 终局指标对比（8 项）

| 指标 | Phase1-E1-SFT (replay) | Phase1-E3-SFT-GRPO (replay) | 配对 Δ (B−A) |
|---|---:|---:|---:|
| `r_loose` | 53.71% | 54.50% | +0.78pp |
| `r_strict` | 31.52% | 33.08% | +1.56pp |
| `r_succ` | 27.10% | 28.22% | +1.12pp |
| `r_finish` | 77.44% | 76.62% | -0.82pp |
| `r_category` | 76.43% | 75.99% | -0.45pp |
| `r_attribute` | 56.44% | 57.16% | +0.72pp |
| `r_option` | 33.87% | 35.01% | +1.14pp |
| `r_price` | 71.11% | 71.26% | +0.15pp |

## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n=878`）

> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。

| 指标 | Phase1-E1-SFT (replay) | Phase1-E3-SFT-GRPO (replay) | Δ (B−A) |
|---|---:|---:|---:|
| `cond_r_succ` | 36.67% | 39.07% | +2.39pp |
| `cond_r_category` | 98.92% | 99.26% | +0.34pp |
| `cond_r_attribute` | 74.29% | 76.48% | +2.18pp |
| `cond_r_option` | 45.52% | 47.51% | +1.99pp |
| `cond_r_price` | 92.71% | 93.39% | +0.68pp |

## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）

| 指标 | Phase1-E1-SFT (replay) | Phase1-E3-SFT-GRPO (replay) |
|---|---:|---:|
| `search_attempted_rate` | 100.00% (1343/1343) | 100.00% (1343/1343) |
| `nominal_target_click_rate` | 46.61% (626/1343) | 47.88% (643/1343) |
| `target_reach_rate` | 47.43% (637/1343) | 48.62% (653/1343) |
| `p_succ_given_reached_target` | 57.14% (364/637) | 58.04% (379/653) |
| `backtrack_rate_given_wrong_first_click` | 11.56% (80/692) | 11.41% (77/675) |
| `recovery_rate_given_wrong_first_click` | 1.59% (11/692) | 1.48% (10/675) |
| `subpage_visit_rate` | 3.50% (47/1343) | 4.84% (65/1343) |
| `subpage_death_rate` | 34.04% (16/47) | 33.85% (22/65) |
| `multi_group_completion_rate` | 25.98% (33/127) | 28.89% (39/135) |
| `multi_group_correct_rate` | 18.90% (24/127) | 21.48% (29/135) |
| `looping_rate` | 17.65% (237/1343) | 18.47% (248/1343) |
| `invalid_action_rate` | 4.69% (63/1343) | 4.69% (63/1343) |
| `malformed_action_rate` | 1.19% (16/1343) | 1.71% (23/1343) |
| `loop_aborted_rate` | 0.00% (0/1343) | 0.00% (0/1343) |
| `context_limit_rate` | 3.13% (42/1343) | 2.76% (37/1343) |
| `mean_steps` | 8.363 | 8.482 |
| `mean_generation_turns` | 8.407 | 8.526 |

## 4. 能力切片对比（`r_succ`）

### option_complexity

| 切片 | Phase1-E1-SFT (replay) | Phase1-E3-SFT-GRPO (replay) |
|---|---:|---:|
| `single_opt` (n=1005) | 33.63% | 34.63% |
| `multi_opt` (n=338) | 7.69% | 9.17% |

### price_jump_risk

| 切片 | Phase1-E1-SFT (replay) | Phase1-E3-SFT-GRPO (replay) |
|---|---:|---:|
| `opt_exceeds_budget` (n=396) | 19.95% | 19.70% |
| `within_budget` (n=947) | 30.10% | 31.78% |

### price_jump_risk_p1_aligned

| 切片 | Phase1-E1-SFT (replay) | Phase1-E3-SFT-GRPO (replay) |
|---|---:|---:|
| `opt_exceeds_budget_102pct` (n=343) | 18.08% | 18.66% |
| `within_budget_102pct` (n=1000) | 30.20% | 31.50% |

> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。

## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）

| 类别 | Phase1-E1-SFT (replay) | Phase1-E3-SFT-GRPO (replay) |
|---|---:|---:|
| 成功 (`success`) | 27.10% (364) | 28.22% (379) |
| 类目错误 (`wrong_category`) | 2.01% (27) | 1.27% (17) |
| 属性不符 (`attribute_mismatch`) | 31.05% (417) | 30.01% (403) |
| 规格选错 (`option_mismatch`) | 17.27% (232) | 17.13% (230) |
| 超出预算 (`over_budget`) | 0.00% (0) | 0.00% (0) |
| 其他（分项满分但未成功） (`other_unsuccessful`) | 0.00% (0) | 0.00% (0) |
| 输出格式错误 (`format_error`) | 1.19% (16) | 1.71% (23) |
| 无效动作 (`invalid_action`) | 4.69% (63) | 4.69% (63) |
| 超出上下文 (`context_limit`) | 3.13% (42) | 2.76% (37) |
| 步数耗尽（重复循环） (`step_limit_loop`) | 13.40% (180) | 14.15% (190) |
| 步数耗尽（无明显循环） (`step_limit_wander`) | 0.15% (2) | 0.07% (1) |

- **退化任务（Success → Fail）**：共 `100` 题，前 20 题：`17240559785, 535823820181, 554445201673, 563815399328, 610034724584, 628598789641, 637636596736, 642376149688, 659407523829, 661648188041, 666034448469, 667721828887, 672313913968, 677116099388, 677675193789, 679095357712, 679965717313, 703927902089, 704100882209, 712695405559`
- **Harness 双轨干预计数**：A=`0`（本地拦截 `0`），B=`0`（本地拦截 `0`）
- **因果边界**：Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.
