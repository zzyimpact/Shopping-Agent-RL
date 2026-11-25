# 完整测试集结果：E1 与 GRPO-SFT初始化（single_persona，1343 题）

由 `scripts/full_test_report.py` 生成，只读评测产物。置信区间为按题配对自助法 95% 区间（10000 次，种子 0）；Δ 为两者之差。

## 主要结果

| 指标 | E1 | E1 95% CI | GRPO-SFT初始化 | GRPO-SFT初始化 95% CI | Δ (GRPO-SFT初始化−E1) | Δ 95% CI |
|---|---:|---|---:|---|---:|---|
| r_succ | 0.271 | [0.247, 0.296] | 0.282 | [0.258, 0.307] | +0.011 | [-0.010, 0.033] |
| r_strict | 0.315 | [0.292, 0.339] | 0.331 | [0.307, 0.355] | +0.016 | [-0.006, 0.038] |
| r_loose | 0.537 | [0.516, 0.558] | 0.545 | [0.524, 0.566] | +0.008 | [-0.012, 0.029] |
| r_finish | 0.774 | [0.752, 0.796] | 0.766 | [0.743, 0.789] | -0.008 | [-0.034, 0.017] |
| r_category | 0.764 | [0.742, 0.786] | 0.760 | [0.737, 0.783] | -0.004 | [-0.030, 0.021] |
| r_attribute | 0.564 | [0.541, 0.588] | 0.572 | [0.549, 0.595] | +0.007 | [-0.015, 0.030] |
| r_option | 0.339 | [0.315, 0.363] | 0.350 | [0.326, 0.374] | +0.011 | [-0.011, 0.034] |
| r_price | 0.711 | [0.687, 0.735] | 0.713 | [0.688, 0.736] | +0.001 | [-0.025, 0.028] |

r_succ 配对比较：两者都成功 264 题，只有 E1 成功 100 题，只有 GRPO-SFT初始化 成功 115 题；精确 McNemar 检验 p = 3.40e-01。

## 终止状态

| 状态 | E1 | GRPO-SFT初始化 |
|---|---:|---:|
| context_limit | 42 | 37 |
| invalid_action | 63 | 63 |
| malformed_action | 16 | 23 |
| max_steps | 182 | 191 |
| success | 364 | 379 |
| terminal_unsuccessful | 676 | 650 |

## 按领域（r_succ）

| 领域 | 题数 | E1 | GRPO-SFT初始化 | Δ |
|---|---:|---:|---:|---:|
| 家居家装 | 247 | 0.275 | 0.263 | -0.012 |
| 生产材料农用品 | 189 | 0.270 | 0.296 | +0.026 |
| 美妆个护健康 | 183 | 0.377 | 0.393 | +0.016 |
| 休闲娱乐文教 | 179 | 0.168 | 0.196 | +0.028 |
| 服饰鞋包饰品 | 161 | 0.211 | 0.255 | +0.043 |
| 家用电器数码 | 150 | 0.327 | 0.287 | -0.040 |
| 食品饮品 | 86 | 0.279 | 0.337 | +0.058 |
| 运动户外交通 | 81 | 0.284 | 0.309 | +0.025 |
| 母婴儿童 | 67 | 0.239 | 0.194 | -0.045 |

## 运行诊断

| 项目 | E1 | GRPO-SFT初始化 |
|---|---:|---:|
| mean_steps | 8.36 | 8.48 |
| mean_generated_tokens | 739.68 | 761.78 |
| mean_input_tokens | 69474.71 | 71091.18 |
| mean_wall_time_s | 93.50 | 93.27 |
| trajectories_per_hour | 38.50 | 38.60 |
| generation_tokens_per_second | 7.96 | 8.22 |
| invalid_action_count | 63.00 | 63.00 |
| malformed_action_count | 16.00 | 23.00 |
| context_limit_count | 42.00 | 37.00 |
| max_steps_count | 182.00 | 191.00 |

## 评测配置

两个模型的评测配置相同（下表取自合并目录的 config.json）：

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
  "fixed_128": false
}
```

- 任务清单 sha256 `610997d5cf8fadf611caf14fc8155a60d7ccbaae6391520d69b388f8270d3b09`，题号列表 sha256 `5400fccd1319241d940368297d356ba36ab2c21e7d6d8a4698c8d5991195c4f1`。
- 基础模型 Qwen3-8B，config / index / tokenizer_config sha256：`f7c4eadfbbf52247…` / `f9fdbcb91c23971c…` / `d5d09f07b48c3086…`。
- E1 adapter：`/home/sulabuser/yanhongfei/shop-rl/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sft-single-persona-full32k-4epochs-v1/checkpoints/final`。
- GRPO-SFT初始化 adapter：`/home/sulabuser/yanhongfei/shop-rl/autodl-root/root/autodl-tmp/shop-rl-eval/runs/project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1/checkpoints/final`。
- 两者配置一致：是。

## 运行清单与审计

### E1（`sulab-sft-full-single_persona-seed1-merged`）

| 分段目录 | 题号区间 | 代码 | dirty | 记录题数 | 采用 | 越界丢弃 | 启动/续跑 | errors.jsonl | sha256 一致 |
|---|---|---|---|---:|---:|---:|---|---|---|
| `sulab-sft-full-single_persona-seed1` | [0, 860) | `0377805` | False | 1029 | 860 | 169 | 1/3 | OutOfMemoryError×1, TeacherEnvError×1 | True |
| `sulab-sft-full-single_persona-seed1-from860` | [860, 1343) | `9de457c` | False | 483 | 483 | 0 | 1/1 | TeacherEnvError×1 | True |

| 审计项 | 结果 |
|---|---|
| summary_complete | 通过 |
| manifest_index_0_to_n_once | 通过 |
| task_order_matches_manifest | 通过 |
| episode_seed_is_index_plus_base | 通过 |
| metrics_equal_episode_means | 通过 |
| task_ids_sha256_matches | 通过 |
| segment_episodes_sha256_match | 通过 |

### GRPO-SFT初始化（`sulab-grpo-sft-init-final-full-single_persona-seed1-merged`）

| 分段目录 | 题号区间 | 代码 | dirty | 记录题数 | 采用 | 越界丢弃 | 启动/续跑 | errors.jsonl | sha256 一致 |
|---|---|---|---|---:|---:|---:|---|---|---|
| `sulab-grpo-sft-init-final-full-single_persona-seed1` | [0, 1343) | `0377805` | False | 1343 | 1343 | 0 | 1/2 | TeacherEnvError×2 | True |

| 审计项 | 结果 |
|---|---|
| summary_complete | 通过 |
| manifest_index_0_to_n_once | 通过 |
| task_order_matches_manifest | 通过 |
| episode_seed_is_index_plus_base | 通过 |
| metrics_equal_episode_means | 通过 |
| task_ids_sha256_matches | 通过 |
| segment_episodes_sha256_match | 通过 |

全部审计项通过。
