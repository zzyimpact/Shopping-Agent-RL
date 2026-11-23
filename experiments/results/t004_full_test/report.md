# 完整测试集结果：E0 与 E1（single_persona，1343 题）

由 `scripts/full_test_report.py` 生成，只读评测产物。置信区间为按题配对自助法 95% 区间（10000 次，种子 0）；Δ 为两者之差。

## 主要结果

| 指标 | E0 | E0 95% CI | E1 | E1 95% CI | Δ (E1−E0) | Δ 95% CI |
|---|---:|---|---:|---|---:|---|
| r_succ | 0.103 | [0.087, 0.119] | 0.271 | [0.247, 0.296] | +0.168 | [0.143, 0.194] |
| r_strict | 0.117 | [0.101, 0.134] | 0.315 | [0.292, 0.339] | +0.198 | [0.173, 0.224] |
| r_loose | 0.252 | [0.233, 0.272] | 0.537 | [0.516, 0.558] | +0.285 | [0.258, 0.311] |
| r_finish | 0.403 | [0.377, 0.429] | 0.774 | [0.752, 0.796] | +0.372 | [0.338, 0.404] |
| r_category | 0.399 | [0.373, 0.426] | 0.764 | [0.742, 0.786] | +0.365 | [0.332, 0.398] |
| r_attribute | 0.263 | [0.242, 0.284] | 0.564 | [0.541, 0.588] | +0.302 | [0.273, 0.330] |
| r_option | 0.125 | [0.108, 0.142] | 0.339 | [0.315, 0.363] | +0.214 | [0.188, 0.240] |
| r_price | 0.372 | [0.346, 0.398] | 0.711 | [0.687, 0.735] | +0.339 | [0.305, 0.372] |

r_succ 配对比较：两者都成功 78 题，只有 E0 成功 60 题，只有 E1 成功 286 题；精确 McNemar 检验 p = 2.04e-36。

## 终止状态

| 状态 | E0 | E1 |
|---|---:|---:|
| context_limit | 57 | 42 |
| invalid_action | 395 | 63 |
| malformed_action | 22 | 16 |
| max_steps | 328 | 182 |
| success | 138 | 364 |
| terminal_unsuccessful | 403 | 676 |

## 按领域（r_succ）

| 领域 | 题数 | E0 | E1 | Δ |
|---|---:|---:|---:|---:|
| 家居家装 | 247 | 0.093 | 0.275 | +0.182 |
| 生产材料农用品 | 189 | 0.116 | 0.270 | +0.153 |
| 美妆个护健康 | 183 | 0.153 | 0.377 | +0.224 |
| 休闲娱乐文教 | 179 | 0.061 | 0.168 | +0.106 |
| 服饰鞋包饰品 | 161 | 0.130 | 0.211 | +0.081 |
| 家用电器数码 | 150 | 0.073 | 0.327 | +0.253 |
| 食品饮品 | 86 | 0.116 | 0.279 | +0.163 |
| 运动户外交通 | 81 | 0.099 | 0.284 | +0.185 |
| 母婴儿童 | 67 | 0.060 | 0.239 | +0.179 |

## 运行诊断

| 项目 | E0 | E1 |
|---|---:|---:|
| mean_steps | 12.42 | 8.36 |
| mean_generated_tokens | 1380.36 | 739.68 |
| mean_input_tokens | 110349.41 | 69474.71 |
| mean_wall_time_s | 107.69 | 93.50 |
| trajectories_per_hour | 33.43 | 38.50 |
| generation_tokens_per_second | 12.91 | 7.96 |
| invalid_action_count | 395.00 | 63.00 |
| malformed_action_count | 22.00 | 16.00 |
| context_limit_count | 57.00 | 42.00 |
| max_steps_count | 328.00 | 182.00 |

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
- E0 adapter：`无（基础模型）`。
- E1 adapter：`/home/sulabuser/yanhongfei/shop-rl/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sft-single-persona-full32k-4epochs-v1/checkpoints/final`。
- 两者配置一致：是。

## 运行清单与审计

### E0（`sulab-base-full-single_persona-seed1-merged`）

| 分段目录 | 题号区间 | 代码 | dirty | 记录题数 | 采用 | 越界丢弃 | 启动/续跑 | errors.jsonl | sha256 一致 |
|---|---|---|---|---:|---:|---:|---|---|---|
| `sulab-base-full-single_persona-seed1` | [0, 823) | `0377805` | False | 899 | 823 | 76 | 1/2 | TeacherEnvError×1 | True |
| `sulab-base-full-single_persona-seed1-from823` | [823, 1343) | `9de457c` | False | 520 | 520 | 0 | 1/1 | TeacherEnvError×1 | True |

| 审计项 | 结果 |
|---|---|
| summary_complete | 通过 |
| manifest_index_0_to_n_once | 通过 |
| task_order_matches_manifest | 通过 |
| episode_seed_is_index_plus_base | 通过 |
| metrics_equal_episode_means | 通过 |
| task_ids_sha256_matches | 通过 |
| segment_episodes_sha256_match | 通过 |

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

全部审计项通过。
