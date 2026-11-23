# 固定 128 题：Qwen3.8-27B-FP8 强模型参考（single_persona，128 题）

由 `scripts/fixed128_report.py` 生成，只读评测产物。括号内为按题自助法 95% 区间（10000 次，种子 0），所有模型共用同一组重抽样下标。128 题的 r_succ 标准误约 0.03–0.04，相差 0.05 以内的结果不应解读为差异。

## 主要结果

| 模型 | r_succ | r_strict | r_loose | r_finish | r_category | r_attribute | r_option | r_price |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.070 | 0.082 | 0.236 | 0.398 | 0.398 | 0.255 | 0.098 | 0.352 |
| E1 | 0.281 | 0.320 | 0.552 | 0.789 | 0.785 | 0.583 | 0.337 | 0.711 |
| 27B | 0.281 | 0.294 | 0.443 | 0.656 | 0.648 | 0.431 | 0.340 | 0.602 |
| 27B-1024诊断 | 0.391 | 0.425 | 0.611 | 0.867 | 0.863 | 0.598 | 0.470 | 0.805 |

| 模型 | r_succ 95% CI | r_strict 95% CI | r_loose 95% CI | r_finish 95% CI |
|---|---|---|---|---|
| E0 | [0.031, 0.117] | [0.039, 0.128] | [0.179, 0.294] | [0.312, 0.484] |
| E1 | [0.203, 0.359] | [0.244, 0.397] | [0.485, 0.619] | [0.719, 0.859] |
| 27B | [0.203, 0.359] | [0.217, 0.371] | [0.373, 0.515] | [0.570, 0.734] |
| 27B-1024诊断 | [0.305, 0.477] | [0.341, 0.509] | [0.543, 0.677] | [0.805, 0.922] |

## 配对比较

Δ = B − A，区间为配对自助法 95% 区间；McNemar 为 r_succ 精确检验（只看两者结果不同的题）。

| A → B | Δ r_succ | 95% CI | Δ r_strict | 95% CI | Δ r_loose | 95% CI | Δ r_finish | 95% CI | 仅 A 成功 | 仅 B 成功 | McNemar p |
|---|---:|---|---:|---|---:|---|---:|---|---:|---:|---:|
| E0 → 27B | +0.211 | [0.133, 0.289] | +0.212 | [0.136, 0.290] | +0.207 | [0.125, 0.290] | +0.258 | [0.141, 0.367] | 2 | 29 | 4.63e-07 |
| E1 → 27B | +0.000 | [-0.094, 0.094] | -0.027 | [-0.123, 0.072] | -0.109 | [-0.201, -0.016] | -0.133 | [-0.242, -0.023] | 20 | 20 | 1 |
| 27B → 27B-1024诊断 | +0.109 | [0.039, 0.180] | +0.132 | [0.060, 0.205] | +0.168 | [0.098, 0.239] | +0.211 | [0.125, 0.297] | 5 | 19 | 0.00661 |
| E1 → 27B-1024诊断 | +0.109 | [0.008, 0.211] | +0.105 | [0.002, 0.206] | +0.060 | [-0.027, 0.146] | +0.078 | [-0.008, 0.164] | 16 | 30 | 0.0541 |

## 终止状态

| 状态 | E0 | E1 | 27B | 27B-1024诊断 |
|---|---:|---:|---:|---:|
| context_limit | 5 | 3 | 0 | 0 |
| invalid_action | 40 | 7 | 0 | 3 |
| malformed_action | 3 | 3 | 43 | 10 |
| max_steps | 29 | 14 | 1 | 4 |
| success | 9 | 36 | 36 | 50 |
| terminal_unsuccessful | 42 | 65 | 48 | 61 |

## 按领域（r_succ）

| 领域 | 题数 | E0 | E1 | 27B | 27B-1024诊断 |
|---|---:|---:|---:|---:|---:|
| 家居家装 | 27 | 0.037 | 0.259 | 0.333 | 0.407 |
| 休闲娱乐文教 | 21 | 0.048 | 0.286 | 0.238 | 0.381 |
| 美妆个护健康 | 21 | 0.143 | 0.286 | 0.286 | 0.333 |
| 生产材料农用品 | 14 | 0.071 | 0.071 | 0.214 | 0.500 |
| 家用电器数码 | 13 | 0.000 | 0.308 | 0.231 | 0.231 |
| 服饰鞋包饰品 | 11 | 0.091 | 0.455 | 0.455 | 0.636 |
| 食品饮品 | 9 | 0.222 | 0.333 | 0.222 | 0.222 |
| 母婴儿童 | 6 | 0.000 | 0.500 | 0.000 | 0.333 |
| 运动户外交通 | 6 | 0.000 | 0.167 | 0.500 | 0.500 |

## 运行诊断

| 项目 | E0 | E1 | 27B | 27B-1024诊断 |
|---|---:|---:|---:|---:|
| mean_steps | 11.73 | 7.61 | 4.24 | 6.02 |
| mean_generated_tokens | 1317.38 | 695.04 | 891.98 | 1289.91 |
| mean_input_tokens | 98647.02 | 61030.81 | 18679.55 | 32973.37 |
| mean_wall_time_s | 30.28 | 24.00 | 30.04 | 43.46 |
| invalid_action_count | 40.00 | 7.00 | 0.00 | 3.00 |
| malformed_action_count | 3.00 | 3.00 | 43.00 | 10.00 |
| context_limit_count | 5.00 | 3.00 | 0.00 | 0.00 |
| max_steps_count | 29.00 | 14.00 | 1.00 | 4.00 |

## 评测配置

下表取自 E0 的 config.json；其余模型与它的差异（路径类键除外）逐个列在后面。

```json
{
  "generation": {
    "max_new_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "do_sample": true,
    "max_context_tokens": 32768,
    "chat_template_kwargs": {
      "enable_thinking": false
    }
  },
  "seed": 1,
  "base_seed": 1,
  "max_action_steps": 30,
  "reward_alpha": 1.0,
  "formal_evaluation": true,
  "sampling_seed_strategy": "per_episode_manifest_index_v1",
  "environment_rng_strategy": "test_runtime_task_session_sha256_v1",
  "context_boundary_strategy": "remaining_context_budget_v1",
  "upstream_reference_commit": "51bb26012cee31aea7ac26177c5ffe807026ac07",
  "fixed_128": true
}
```

- 任务清单 sha256 `0d9bfa893baead87362c01acf7c54e7fac4e452e95ff3b7f11f1f53ecafa6845`，题号列表 sha256 `68db6d538a6c06efe0e181957499bef470be73b01ae77ad2eb48174864ba3410`。
- 基础模型 Qwen3-8B，config / index / tokenizer_config sha256：`f7c4eadfbbf52247…` / `f9fdbcb91c23971c…` / `d5d09f07b48c3086…`。
- 不参与下面两项一致性检查（另换基础模型或改了评测配置，逐题审计照做）：27B, 27B-1024诊断。
- 其余模型的基础模型文件 sha256 一致：是。
- E0：adapter `无（基础模型）`；与 E0 不同的配置键：无。
- E1：adapter `/root/autodl-tmp/shop-rl-eval/runs/sft-single-persona-full32k-4epochs-v1/checkpoints/final`；与 E0 不同的配置键：无。
- 27B：adapter `无（基础模型）`；与 E0 不同的配置键：`policy_endpoint`, `served_model`。
- 27B-1024诊断：adapter `无（基础模型）`；与 E0 不同的配置键：`diagnostic_only`, `fixed_128`, `formal_evaluation`, `generation`, `merge_into_formal_results`, `policy_endpoint`, `served_model`。
- 核心评测配置（generation, seed, base_seed, max_action_steps, reward_alpha, formal_evaluation, sampling_seed_strategy, environment_rng_strategy, context_boundary_strategy, upstream_reference_commit, fixed_128）除豁免运行外全部一致：是。

## 运行清单与审计

| 模型 | 目录 | 代码 | dirty | 启动/续跑 | errors.jsonl | summary_complete | manifest_index_0_to_n_once | task_order_matches_manifest | episode_seed_is_index_plus_base | metrics_equal_episode_means | task_ids_sha256_matches | task_manifest_sha256_matches |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | `base-single-persona-fixed128-sanitized-post32k-v1` | `7c028f7` | False | 1/0 | 无 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| E1 | `sft-single-persona-fixed128-sanitized-v1` | `3cde585` | False | 1/0 | 无 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| 27B | `sulab-qwen38-27b-fp8-128-single_persona-seed1` | `3d94916` | False | 1/1 | KeyboardInterrupt×1 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| 27B-1024诊断 | `sulab-qwen38-27b-fp8-128-tokens1024-diagnostic` | `3d94916` | False | 1/0 | 无 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |

全部审计项通过。
