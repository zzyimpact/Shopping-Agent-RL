# GPU 用时统计

由 `scripts/gpu_usage.py` 生成（2026-11-22 09:16 CST），口径见脚本说明；每个 run 都是单卡，1 小时即 1 GPU 小时。仍在运行的 run 只统计到生成时刻。

| 机器 | GPU |
|---|---|
| AutoDL | RTX PRO 6000 96 GB |
| sulab | RTX 4090 D 48 GB |

## 正式实验

| run | 用途 | 机器 | GPU 小时 | 口径 | 进度 |
|---|---|---|---:|---|---|
| `base-single-persona-fixed128-sanitized-post32k-v1` | E0 fixed128 评测 | AutoDL | 1.1 | 各题用时之和 | 128 题 |
| `project-grpo-g8k8-u50-v1-direct-single_persona-seed1` | GRPO Direct（G8/K8/50） | sulab | 7.1 | 各步 rollout+update 之和 | 4 步 |
| `project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1` | GRPO SFT-init（G8/K8/50） | sulab | 7.0 | 各步 rollout+update 之和 | 6 步 |
| `sft-single-persona-fixed128-sanitized-v1` | E1 fixed128 评测 | AutoDL | 0.9 | 各题用时之和 | 128 题 |
| `sft-single-persona-full32k-4epochs-v1` | E1 SFT 训练 | AutoDL | 2.5 | train_runtime |  |
| `sulab-base-full-single_persona-seed1` | E0 完整测试集（主运行） | sulab | 17.2 | 各题用时之和 | 567 题 |
| `sulab-base-full-single_persona-seed1-from823` | E0 完整测试集（分片） | sulab | 6.4 | 各题用时之和 | 183 题 |
| `sulab-fewshot2-128-single_persona-seed1` | 少样本基线 fixed128 | sulab | 4.3 | 各题用时之和 | 128 题 |
| `sulab-qwen38-27b-fp8-128-single_persona-seed1` | 27B 强参照 fixed128（vLLM） | sulab | 1.1 | 各题用时之和 | 128 题 |
| `sulab-sft-full-single_persona-seed1` | E1 完整测试集（主运行） | sulab | 17.3 | 各题用时之和 | 670 题 |
| `sulab-sft-full-single_persona-seed1-from860` | E1 完整测试集（分片） | sulab | 6.4 | 各题用时之和 | 205 题 |

## 工程准入与诊断

| run | 用途 | 机器 | GPU 小时 | 口径 | 进度 |
|---|---|---|---:|---|---|
| `admission-direct-grpo-single-seed1` | 工程准入/诊断 | AutoDL | 0.1 | 各步 rollout+update 之和 | 1 步 |
| `admission-direct-grpo-single-seed1-v2` | 工程准入/诊断 | AutoDL | 0.2 | 各步 rollout+update 之和 | 2 步 |
| `p0-grpo-persona-20261004-155242` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `p0-grpo-persona-20261004-155320` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `p0-grpo-persona-20261004-155400` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `p0-grpo-persona-20261004-155540` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `p0-grpo-persona-20261004-155752` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `p0-grpo-persona-20261004-161129` | 工程准入/诊断 | AutoDL | 0.6 | 近似（文件时间） |  |
| `p0-grpo-persona-2b50338` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `p6a-base-128-single-persona-seed1-v4` | 工程准入/诊断 | AutoDL | 1.0 | 各题用时之和 | 128 题 |
| `p6a-base-128-single-seed1` | 工程准入/诊断 | AutoDL | 0.1 | 各题用时之和 | 31 题 |
| `p6a-base-128-single-seed1-v2` | 工程准入/诊断 | AutoDL | 0.7 | 各题用时之和 | 61 题 |
| `p6a-base-128-single-seed1-v3` | 工程准入/诊断 | AutoDL | 0.2 | 各题用时之和 | 12 题 |
| `p6a-base-128-single-seed1-v4` | 工程准入/诊断 | AutoDL | 1.5 | 各题用时之和 | 128 题 |
| `p6a-decoding-diagnostic-nonthinking-sampling-seed1` | 工程准入/诊断 | AutoDL | 0.1 | 各题用时之和 | 6 题 |
| `sft-gpu-admission-single-persona-12k-v1` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `sft-gpu-admission-single-persona-16k-v1` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `sft-gpu-admission-single-persona-32k-trainmode-v1` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `sft-gpu-admission-single-persona-32k-trainmode-v1-prior-schema-failure-cfm_tmb3` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `sft-gpu-admission-single-persona-v1` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `sft-gpu-admission-single-persona-v1-failed-eager-oom` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `sft-phase-a-memory-diagnostic-single-persona-12k-trainmode-v1` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `sft-phase-a-memory-diagnostic-single-persona-12k-v1` | 工程准入/诊断 | AutoDL | 未记录 | 近似（文件时间） |  |
| `sulab-grpo-liger-admission-single_persona-seed1` | 工程准入/诊断 | sulab | 1.1 | 各步 rollout+update 之和 | 4 步 |

## 合计（GPU 小时）

| 类别 | AutoDL | sulab | 合计 |
|---|---:|---:|---:|
| 正式实验 | 4.4 | 66.7 | 71.1 |
| 工程准入与诊断 | 4.4 | 1.1 | 5.5 |
| 全部 | 8.8 | 67.8 | 76.6 |

## 未计入

- 模型加载、vLLM 容器启动、等卡排队，以及因中断丢弃、之后重跑的题；`-merged` 合并目录（只是拼接）。
- T-012 Liger 正确性检查（sulab，分钟级，没有 run 目录）。
- T-011 Mac MPS 测速（不是 GPU，见 `docs/MAC_EVAL_BENCHMARK.md`）；教师轨迹采集走付费 API，不占本项目 GPU。
- 仍在运行的 GRPO 与完整测试集只统计到生成时刻，跑完后重新生成本文件。
