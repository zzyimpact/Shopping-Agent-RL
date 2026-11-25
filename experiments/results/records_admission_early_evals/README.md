# 工程记录：显存准入、显存诊断与早期基础模型评测

这些运行不是论文结果，但记录了正式配置是怎么定下来的（上下文上限、显存、GRPO 融合损失）以及早期评测为何作废，
归档备查。原始文件在 GitHub Release `records-admission-early-evals-v1`（约 470 MB）；每个运行的小文件与
全文件 sha256 在 [`experiments/archive/`](../../archive/INDEX.md)（“Release”列为 `records-admission-early-evals-v1` 的各行）。

```bash
gh release download records-admission-early-evals-v1 -R zzyimpact/Shopping-Agent-RL -D records && (cd records && sha256sum -c SHA256SUMS)
```

## SFT 显存准入与诊断（AutoDL RTX PRO 6000 96 GB）

| 运行 | 内容 |
|---|---|
| `sft-gpu-admission-single-persona-v1` | 第一版准入，sdpa 注意力，阶段 A OOM（FAIL） |
| `sft-gpu-admission-single-persona-v1-failed-eager-oom` | 同期 eager 注意力，阶段 A OOM（FAIL） |
| `sft-phase-a-memory-diagnostic-single-persona-12k-v1`、`…-12k-trainmode-v1` | 12K 上下文的显存诊断（推理模式 / 训练模式） |
| `sft-gpu-admission-single-persona-12k-v1`、`…-16k-v1` | 12K、16K 上下文的准入 |
| `sft-gpu-admission-single-persona-32k-trainmode-v1-prior-schema-failure-…` | 32K 准入在旧报告格式下的失败记录 |
| `sft-gpu-admission-single-persona-32k-trainmode-v1` | **正式 32K 准入报告**（E1 与 SFT-25/50 训练都由它放行，SFT 门禁按 336 步校验） |

每个目录含 `sft_gpu_admission.json`（峰值显存、步数、合同）与日志。

## GRPO 准入

| 运行 | 内容 |
|---|---|
| `admission-direct-grpo-single-seed1`、`…-v2` | 2026-09 在 AutoDL 上的直接 GRPO 准入（代码 `d425e8e` / `6239692`），含导出的 LoRA 与日志 |
| `sulab-grpo-liger-admission-single_persona-seed1` | 2026-11-20 sulab 4090 D 上的 Liger 融合损失准入（T-012，代码 `c9e9657`）；T-014 正式 GRPO 的显存与每步用时依据 |

## 早期基础模型评测（已作废，被 `base-single-persona-fixed128-sanitized-post32k-v1` 取代）

| 运行 | 状态 |
|---|---|
| `p6a-base-128-single-seed1` | 31/128 作废（`invalidation.json`：思考模式 + 贪心解码导致动作被生成上限截断） |
| `p6a-base-128-single-seed1-v2` | 61/128 暂停（`audit_status.json`：基线语义审计，不续跑） |
| `p6a-base-128-single-seed1-v3` | 12/128 中止（`abort_status.json`：旧的上下文边界检查，与正式版不兼容） |
| `p6a-base-128-single-seed1-v4`、`p6a-base-128-single-persona-seed1-v4` | 128/128 完成；正式 E0 后来改用 `base-single-persona-fixed128-sanitized-post32k-v1` |
| `p6a-decoding-diagnostic-nonthinking-sampling-seed1` | 6 题解码参数诊断（非思考采样） |

论文的 E0 固定 128 题只用 sanitized 版本。

## 未归档

- `p0-grpo-persona-*`：学生的 T-008 GRPO 性能观测（进行中，归学生），不在本次归档范围。
- GRPO 正式训练（T-014）与最终模型的完整测试集评测：已在 2026-11-25 停机时归档，见 [`t014_grpo_fulltest`](../t014_grpo_fulltest/README.md)。
