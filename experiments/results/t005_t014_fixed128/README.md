# T-005 SFT 数据量消融与 T-014 GRPO 中途 checkpoint：固定 128 题交接

single_persona 固定 128 题（`eval_128_single_persona.json`），评测合同与 E0/E1 相同（非思考采样 temperature 0.7 /
top_p 0.8 / top_k 20，max_new_tokens 512，上下文 32768，30 步，严格奖励，seed 1，逐题种子 = 题号 + 1）。
为便于对照，E0、少样本-2、E1 的固定 128 题结果一并收入。

| 简称 | 内容 | 评测目录 |
|---|---|---|
| E0 | Qwen3-8B 基础模型 | `base-single-persona-fixed128-sanitized-post32k-v1` |
| 少样本-2 | 基础模型 + 2 条示例轨迹 | `sulab-fewshot2-128-single_persona-seed1` |
| SFT-25 | 25% 训练数据（665 条）SFT，其余与 E1 相同 | `e1-sft025-128-single_persona-seed1` |
| SFT-50 | 50% 训练数据（1330 条）SFT | `e1-sft050-128-single_persona-seed1` |
| E1 | 全量训练数据（2659 条）SFT | `sft-single-persona-fixed128-sanitized-v1` |
| GRPO-SFT@26 | GRPO（从 E1 初始化）第 26 步 checkpoint | `sulab-grpo-sft-init-ckpt26-128-single_persona-seed1` |
| GRPO-Direct@14 | GRPO（从基础模型直接训练）第 14 步 checkpoint | `sulab-grpo-direct-ckpt14-128-single_persona-seed1` |

## 主要结论

| 模型 | r_succ | r_strict | r_loose | r_finish |
|---|---:|---:|---:|---:|
| E0 | 0.070 | 0.082 | 0.236 | 0.398 |
| 少样本-2 | 0.094 | 0.105 | 0.252 | 0.453 |
| SFT-25 | 0.117 | 0.123 | 0.300 | 0.469 |
| SFT-50 | 0.141 | 0.169 | 0.339 | 0.578 |
| E1 | 0.281 | 0.320 | 0.552 | 0.789 |
| GRPO-SFT@26 | 0.234 | 0.278 | 0.547 | 0.797 |
| GRPO-Direct@14 | 0.062 | 0.078 | 0.233 | 0.367 |

- 数据量：四项指标随数据量单调上升。E0→SFT-25、SFT-25→SFT-50 的差在 128 题上不显著（r_succ 配对 95% CI 跨 0）；
  SFT-50→E1 显著（Δ r_succ +0.141，CI [0.055, 0.227]，McNemar p = 0.004）。
- GRPO 中途 checkpoint 只用于观察趋势，不用来挑 checkpoint，论文只报第 50 步。第 26 步的 SFT 初始化路线与 E1 无显著差异
  （Δ r_succ −0.047，CI [−0.125, 0.031]）；第 14 步的直接训练路线与 E0 无差异。
- 置信区间、配对比较、训练 loss、终止状态、按领域、诊断、配置与审计见 `report.md`；错误分类见 `error_analysis/`。

## 本目录

| 文件 | 内容 |
|---|---|
| `report.md` / `report.json` | `scripts/fixed128_report.py` 生成：8 项指标与自助法 95% CI、配对 Δ 与 McNemar、SFT 训练摘要与 loss 曲线、终止状态、按领域、诊断、评测配置差异、运行清单与审计（全部通过） |
| `error_analysis/` | `scripts/analyze_errors.py` 生成的错误分类与迁移（逐题 `classified.jsonl`） |
| `regenerate.sh` | 从 Release 附件在本地重新生成以上全部文件 |

运行级的小文件（run_manifest、config、summary、metrics、errors、每个文件的 sha256）在
[`experiments/archive/`](../../archive/INDEX.md)；本批的评测机环境记录在 `experiments/archive/environment-t005-t014.json`。

## 原始数据（GitHub Release `t005-t014-fixed128-v1`，约 860 MB）

```bash
gh release download t005-t014-fixed128-v1 -R zzyimpact/Shopping-Agent-RL -D t005 && (cd t005 && sha256sum -c SHA256SUMS)
bash experiments/results/t005_t014_fixed128/regenerate.sh t005 out   # 只需 Python 3 标准库
```

| 附件 | 内容 |
|---|---|
| 7 个评测目录 `<评测目录>.tar.gz` | 逐题结果 `eval/episodes.jsonl`、逐轮模型输出 `eval/responses.jsonl`、`summary.json`、`metrics.jsonl`、`errors.jsonl`、`run_manifest.json`、`config.json` 与完整控制台日志 |
| `sulab-sft-single-persona-frac0{25,50}-32k-4epochs-v1.tar.gz` | SFT-25/50 训练目录：`checkpoints/final`（评测所用 adapter）、最后一个可续训 checkpoint（含优化器状态）、`metrics.jsonl`（每 10 步 loss）、`run_manifest.json`（训练合同、数据 sha256）与训练日志 |
| `sft-single-persona-full32k-4epochs-v1.tar.gz` | E1 训练目录（全部 checkpoint 与 `final`），作消融的 100% 一档 |
| `project-grpo-{sft-init-checkpoint-26,direct-checkpoint-14}.tar.gz` | 两个中途评测所用的 GRPO LoRA checkpoint |
| `t005-t014-inputs.tar.gz` | 两个子集的 `selection_manifest.json`、全量 selection manifest、32K GPU 准入报告、固定 128 题清单 |
| `t005-t014-fixed128-ops.tar.gz` | 启动脚本与日志：`run_sft_ablation.sh/.log`、`run_grpo_midevals.sh/.log`（含崩溃后续跑记录）、`shoprl_env.sh`、`archive_runs.py` |
| `sulab-test-service-5200-20261123.tar.gz` | TEST 环境服务日志（11-23 09:56 崩溃的 `hs_err_pid870011.log` 已在 `t004-full-test-v1` 的 `sulab-test-service-5200.tar.gz` 中） |
| `eval_128_single_persona.json` | 固定 128 题清单（sha256 `0d9bfa89…`） |

## 复现

- **SFT-25/50 训练**：`scripts/sulab/run_sft_ablation.sh`，代码 `5b0e3b8`（冻结门禁的子集通道，学生 2026-11-23 批准，
  `--ack-frozen T-005`）。子集由 `category-stratified-nested-sha256-v1`（seed 1）从全量 2659 条中按类目分层、嵌套抽取，
  SFT-25 ⊂ SFT-50 ⊂ 全量；超参数与 E1 完全相同（`configs/experiments/single_persona_sft.yaml`，4 轮、有效批量 32）。
- **评测**：同一脚本训练完成后接着评测；GRPO 中途评测为 `scripts/sulab/run_grpo_midevals.sh`；评测代码 `0377805`。
- **E0/E1 固定 128 题与 E1 训练**：在 AutoDL 上完成（E0 评测与 E1 训练代码 `7c028f7`，E1 评测 `3cde585`），见 `collab/HANDOFF.md`。

## 需在论文中说明的事项

- **数据量与更新步数一起变化**：三档都训练 4 轮，更新步数随数据量变化（84 / 168 / 336 步）。消融比较的是“同样轮数下的数据量”，
  不是“同样步数下的数据量”。
- **硬件不同**：SFT-25/50 的训练与所有 sulab 评测在 RTX 4090 D（48 GB）上，E0/E1 的固定 128 题评测与 E1 训练在 AutoDL
  RTX PRO 6000（96 GB）上；依赖版本一致（见各 run_manifest），但不同 GPU 上的采样数值不保证逐位相同。
  E1 训练用时（2.48 h）与 SFT-50（2.44 h）相近即因为硬件不同。
- **中断与续跑**：11-23 09:56 TEST 服务 JVM 崩溃（上游 ShopSimulator 的 Java 运行时），两个 GRPO 中途评测中断
  （SFT 初始化 115/128、直接训练 55/128），16:53 用 `--resume` 续跑完成；中断那一题不记录、续跑时重跑，
  `errors.jsonl` 中各有一条 `TeacherEnvError`。其余评测没有中断。
- **样本量**：128 题上 r_succ 的标准误约 0.03–0.04，相差 0.05 以内不应解读为差异；需要更强结论的比较应在完整测试集上做。
- **已知缺口**：评测不记录环境返回的观察原文（同 T-004），如需完整轨迹可按 `task_id` 与 `episode_seed` 重放补齐。
- **GPU 用时**：见 `experiments/compute_usage.md`。
