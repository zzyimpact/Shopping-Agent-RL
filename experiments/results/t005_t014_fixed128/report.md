# 固定 128 题：SFT 数据量消融与 GRPO 中途 checkpoint（single_persona，128 题）

由 `scripts/fixed128_report.py` 生成，只读评测产物。括号内为按题自助法 95% 区间（10000 次，种子 0），所有模型共用同一组重抽样下标。128 题的 r_succ 标准误约 0.03–0.04，相差 0.05 以内的结果不应解读为差异。

## 主要结果

| 模型 | r_succ | r_strict | r_loose | r_finish | r_category | r_attribute | r_option | r_price |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.070 | 0.082 | 0.236 | 0.398 | 0.398 | 0.255 | 0.098 | 0.352 |
| 少样本-2 | 0.094 | 0.105 | 0.252 | 0.453 | 0.453 | 0.249 | 0.121 | 0.398 |
| SFT-25 | 0.117 | 0.123 | 0.300 | 0.469 | 0.469 | 0.322 | 0.133 | 0.422 |
| SFT-50 | 0.141 | 0.169 | 0.339 | 0.578 | 0.570 | 0.332 | 0.195 | 0.539 |
| E1 | 0.281 | 0.320 | 0.552 | 0.789 | 0.785 | 0.583 | 0.337 | 0.711 |
| GRPO-SFT@26 | 0.234 | 0.278 | 0.547 | 0.797 | 0.797 | 0.573 | 0.299 | 0.742 |
| GRPO-Direct@14 | 0.062 | 0.078 | 0.233 | 0.367 | 0.363 | 0.246 | 0.087 | 0.328 |

| 模型 | r_succ 95% CI | r_strict 95% CI | r_loose 95% CI | r_finish 95% CI |
|---|---|---|---|---|
| E0 | [0.031, 0.117] | [0.039, 0.128] | [0.179, 0.294] | [0.312, 0.484] |
| 少样本-2 | [0.047, 0.148] | [0.055, 0.159] | [0.193, 0.313] | [0.367, 0.539] |
| SFT-25 | [0.062, 0.172] | [0.070, 0.181] | [0.236, 0.366] | [0.383, 0.555] |
| SFT-50 | [0.086, 0.203] | [0.110, 0.231] | [0.275, 0.405] | [0.492, 0.664] |
| E1 | [0.203, 0.359] | [0.244, 0.397] | [0.485, 0.619] | [0.719, 0.859] |
| GRPO-SFT@26 | [0.164, 0.305] | [0.206, 0.352] | [0.482, 0.611] | [0.727, 0.867] |
| GRPO-Direct@14 | [0.023, 0.109] | [0.036, 0.124] | [0.174, 0.294] | [0.289, 0.453] |

## 配对比较

Δ = B − A，区间为配对自助法 95% 区间；McNemar 为 r_succ 精确检验（只看两者结果不同的题）。

| A → B | Δ r_succ | 95% CI | Δ r_strict | 95% CI | Δ r_loose | 95% CI | Δ r_finish | 95% CI | 仅 A 成功 | 仅 B 成功 | McNemar p |
|---|---:|---|---:|---|---:|---|---:|---|---:|---:|---:|
| E0 → SFT-25 | +0.047 | [-0.016, 0.109] | +0.042 | [-0.023, 0.109] | +0.064 | [-0.014, 0.142] | +0.070 | [-0.039, 0.180] | 6 | 12 | 0.238 |
| SFT-25 → SFT-50 | +0.023 | [-0.047, 0.094] | +0.045 | [-0.027, 0.120] | +0.039 | [-0.044, 0.125] | +0.109 | [-0.008, 0.227] | 10 | 13 | 0.678 |
| SFT-50 → E1 | +0.141 | [0.055, 0.227] | +0.152 | [0.062, 0.240] | +0.213 | [0.124, 0.300] | +0.211 | [0.102, 0.320] | 9 | 27 | 0.00393 |
| SFT-25 → E1 | +0.164 | [0.070, 0.250] | +0.197 | [0.105, 0.287] | +0.252 | [0.166, 0.338] | +0.320 | [0.203, 0.438] | 8 | 29 | 0.000753 |
| E0 → 少样本-2 | +0.023 | [-0.039, 0.086] | +0.023 | [-0.038, 0.084] | +0.016 | [-0.059, 0.089] | +0.055 | [-0.062, 0.172] | 7 | 10 | 0.629 |
| E1 → GRPO-SFT@26 | -0.047 | [-0.125, 0.031] | -0.042 | [-0.116, 0.033] | -0.005 | [-0.079, 0.069] | +0.008 | [-0.086, 0.102] | 15 | 9 | 0.307 |
| E0 → GRPO-Direct@14 | -0.008 | [-0.055, 0.047] | -0.004 | [-0.058, 0.051] | -0.003 | [-0.078, 0.072] | -0.031 | [-0.141, 0.078] | 6 | 5 | 1 |

## SFT 训练

超参数相同（LoRA r 8 / α 16，q/k/v/o，学习率 1e-5，有效批量 32，4 轮，上下文 32768），只改训练数据量。

| 模型 | 合同 | 样本数 | 更新步数 | 完成 | 最终 train_loss | 末次记录 loss | 末次 token 准确率 | 训练 token | 用时 (h) | 代码 | 训练目录 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| SFT-25 | ORIGINAL_FULL_32K_FRAC025 | 665 | 84 | 是 | 1.8561 | 1.6675 | 0.6853 | 10.7M | 1.24 | `5b0e3b8` | `sulab-sft-single-persona-frac025-32k-4epochs-v1` |
| SFT-50 | ORIGINAL_FULL_32K_FRAC050 | 1330 | 168 | 是 | 1.5289 | 1.2575 | 0.7051 | 21.3M | 2.44 | `5b0e3b8` | `sulab-sft-single-persona-frac050-32k-4epochs-v1` |
| E1 | ORIGINAL_FULL_32K | 2659 | 336 | 是 | 1.2980 | 1.1016 | 0.7247 | 42.8M | 2.48 | `7c028f7` | `sft-single-persona-full32k-4epochs-v1` |

训练 loss（每 10 步记录一次）：

| 步 | SFT-25 | SFT-50 | E1 |
|---:|---:|---:|---:|
| 10 | 2.0591 | 2.0579 | 2.0564 |
| 20 | 2.0306 | 2.0566 | 2.0544 |
| 30 | 1.9699 | 1.9736 | 1.9622 |
| 40 | 1.8765 | 1.8627 | 1.8554 |
| 50 | 1.8298 | 1.7551 | 1.7140 |
| 60 | 1.7502 | 1.6577 | 1.5650 |
| 70 | 1.7442 | 1.5317 | 1.4455 |
| 80 | 1.6675 | 1.4225 | 1.3384 |
| 90 |  | 1.3606 | 1.2881 |
| 100 |  | 1.3193 | 1.2907 |
| 110 |  | 1.3067 | 1.2555 |
| 120 |  | 1.2913 | 1.2157 |
| 130 |  | 1.2839 | 1.2143 |
| 140 |  | 1.2714 | 1.2046 |
| 150 |  | 1.2731 | 1.2068 |
| 160 |  | 1.2575 | 1.1979 |
| 170 |  |  | 1.1537 |
| 180 |  |  | 1.1713 |
| 190 |  |  | 1.1488 |
| 200 |  |  | 1.1210 |
| 210 |  |  | 1.1387 |
| 220 |  |  | 1.1425 |
| 230 |  |  | 1.1331 |
| 240 |  |  | 1.1304 |
| 250 |  |  | 1.1210 |
| 260 |  |  | 1.0944 |
| 270 |  |  | 1.1134 |
| 280 |  |  | 1.0921 |
| 290 |  |  | 1.1079 |
| 300 |  |  | 1.0989 |
| 310 |  |  | 1.0889 |
| 320 |  |  | 1.0946 |
| 330 |  |  | 1.1016 |

## 终止状态

| 状态 | E0 | 少样本-2 | SFT-25 | SFT-50 | E1 | GRPO-SFT@26 | GRPO-Direct@14 |
|---|---:|---:|---:|---:|---:|---:|---:|
| context_limit | 5 | 5 | 4 | 4 | 3 | 2 | 8 |
| invalid_action | 40 | 33 | 37 | 27 | 7 | 8 | 42 |
| malformed_action | 3 | 5 | 1 | 4 | 3 | 1 | 4 |
| max_steps | 29 | 27 | 26 | 19 | 14 | 15 | 27 |
| success | 9 | 12 | 15 | 18 | 36 | 30 | 8 |
| terminal_unsuccessful | 42 | 46 | 45 | 56 | 65 | 72 | 39 |

## 按领域（r_succ）

| 领域 | 题数 | E0 | 少样本-2 | SFT-25 | SFT-50 | E1 | GRPO-SFT@26 | GRPO-Direct@14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 家居家装 | 27 | 0.037 | 0.037 | 0.074 | 0.148 | 0.259 | 0.296 | 0.037 |
| 休闲娱乐文教 | 21 | 0.048 | 0.000 | 0.095 | 0.143 | 0.286 | 0.095 | 0.000 |
| 美妆个护健康 | 21 | 0.143 | 0.095 | 0.190 | 0.000 | 0.286 | 0.238 | 0.000 |
| 生产材料农用品 | 14 | 0.071 | 0.000 | 0.000 | 0.286 | 0.071 | 0.214 | 0.214 |
| 家用电器数码 | 13 | 0.000 | 0.154 | 0.000 | 0.077 | 0.308 | 0.308 | 0.000 |
| 服饰鞋包饰品 | 11 | 0.091 | 0.455 | 0.273 | 0.273 | 0.455 | 0.273 | 0.182 |
| 食品饮品 | 9 | 0.222 | 0.000 | 0.333 | 0.222 | 0.333 | 0.222 | 0.222 |
| 母婴儿童 | 6 | 0.000 | 0.333 | 0.000 | 0.000 | 0.500 | 0.333 | 0.000 |
| 运动户外交通 | 6 | 0.000 | 0.000 | 0.167 | 0.167 | 0.167 | 0.167 | 0.000 |

## 运行诊断

| 项目 | E0 | 少样本-2 | SFT-25 | SFT-50 | E1 | GRPO-SFT@26 | GRPO-Direct@14 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean_steps | 11.73 | 10.75 | 10.64 | 9.28 | 7.61 | 7.64 | 11.92 |
| mean_generated_tokens | 1317.38 | 1382.38 | 1158.06 | 968.11 | 695.04 | 690.23 | 1318.45 |
| mean_input_tokens | 98647.02 | 112468.32 | 92255.79 | 73535.34 | 61030.81 | 59133.56 | 110782.66 |
| mean_wall_time_s | 30.28 | 121.52 | 153.25 | 111.98 | 24.00 | 82.66 | 166.71 |
| invalid_action_count | 40.00 | 33.00 | 37.00 | 27.00 | 7.00 | 8.00 | 42.00 |
| malformed_action_count | 3.00 | 5.00 | 1.00 | 4.00 | 3.00 | 1.00 | 4.00 |
| context_limit_count | 5.00 | 5.00 | 4.00 | 4.00 | 3.00 | 2.00 | 8.00 |
| max_steps_count | 29.00 | 27.00 | 26.00 | 19.00 | 14.00 | 15.00 | 27.00 |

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
- 所有模型的基础模型文件 sha256 一致：是。
- E0：adapter `无（基础模型）`；与 E0 不同的配置键：无。
- 少样本-2：adapter `无（基础模型）`；与 E0 不同的配置键：`few_shot_data`, `few_shot_format`, `few_shot_k`, `few_shot_seed`。
- SFT-25：adapter `/home/sulabuser/yanhongfei/shop-rl/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-sft-single-persona-frac025-32k-4epochs-v1/checkpoints/final`；与 E0 不同的配置键：无。
- SFT-50：adapter `/home/sulabuser/yanhongfei/shop-rl/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-sft-single-persona-frac050-32k-4epochs-v1/checkpoints/final`；与 E0 不同的配置键：无。
- E1：adapter `/root/autodl-tmp/shop-rl-eval/runs/sft-single-persona-full32k-4epochs-v1/checkpoints/final`；与 E0 不同的配置键：无。
- GRPO-SFT@26：adapter `/home/sulabuser/yanhongfei/shop-rl/autodl-root/root/autodl-tmp/shop-rl-eval/runs/project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1/checkpoints/checkpoint-26`；与 E0 不同的配置键：无。
- GRPO-Direct@14：adapter `/home/sulabuser/yanhongfei/shop-rl/autodl-root/root/autodl-tmp/shop-rl-eval/runs/project-grpo-g8k8-u50-v1-direct-single_persona-seed1/checkpoints/checkpoint-14`；与 E0 不同的配置键：无。
- 核心评测配置（generation, seed, base_seed, max_action_steps, reward_alpha, formal_evaluation, sampling_seed_strategy, environment_rng_strategy, context_boundary_strategy, upstream_reference_commit, fixed_128）全部一致：是。

## 运行清单与审计

| 模型 | 目录 | 代码 | dirty | 启动/续跑 | errors.jsonl | summary_complete | manifest_index_0_to_n_once | task_order_matches_manifest | episode_seed_is_index_plus_base | metrics_equal_episode_means | task_ids_sha256_matches | task_manifest_sha256_matches |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | `base-single-persona-fixed128-sanitized-post32k-v1` | `7c028f7` | False | 1/0 | 无 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| 少样本-2 | `sulab-fewshot2-128-single_persona-seed1` | `0377805` | False | 1/0 | 无 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| SFT-25 | `e1-sft025-128-single_persona-seed1` | `0377805` | False | 1/0 | 无 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| SFT-50 | `e1-sft050-128-single_persona-seed1` | `0377805` | False | 1/0 | 无 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| E1 | `sft-single-persona-fixed128-sanitized-v1` | `3cde585` | False | 1/0 | 无 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| GRPO-SFT@26 | `sulab-grpo-sft-init-ckpt26-128-single_persona-seed1` | `0377805` | False | 1/1 | TeacherEnvError×1 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| GRPO-Direct@14 | `sulab-grpo-direct-ckpt14-128-single_persona-seed1` | `0377805` | False | 1/1 | TeacherEnvError×1 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |

全部审计项通过。
