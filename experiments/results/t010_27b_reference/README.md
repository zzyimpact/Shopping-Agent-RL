# T-010 强模型参考：Qwen3.8-27B-FP8 零样本，固定 128 题交接

用 sulab 共享缓存里的 Qwen3.8-27B-FP8（vLLM docker 服务，OpenAI 兼容接口）零样本跑 single_persona 固定 128 题，
作为“强模型参考”。TEST 服务、奖励、8 项指标、逐题种子与 E0/E1 相同。

| 简称 | 内容 | 评测目录 |
|---|---|---|
| 27B | 正式参考：生成参数与 Qwen3-8B 的评测合同相同（非思考，temperature 0.7 / top_p 0.8 / top_k 20，max_new_tokens 512） | `sulab-qwen38-27b-fp8-128-single_persona-seed1` |
| 27B-1024诊断 | 诊断：只把 max_new_tokens 放宽到 1024，其余相同；`diagnostic_only: true`，**不进正式表** | `sulab-qwen38-27b-fp8-128-tokens1024-diagnostic` |

E0、E1 的固定 128 题作对照（附件在 Release `t005-t014-fixed128-v1`）。

## 主要结论

| 模型 | r_succ | r_strict | r_loose | r_finish | malformed_action |
|---|---:|---:|---:|---:|---:|
| E0 | 0.070 | 0.082 | 0.236 | 0.398 | 3 |
| E1 | 0.281 | 0.320 | 0.552 | 0.789 | 3 |
| 27B | 0.281 | 0.294 | 0.443 | 0.656 | 43 |
| 27B-1024诊断 | 0.391 | 0.425 | 0.611 | 0.867 | 10 |

- 在相同的 512 token 合同下，27B 的成功率与 E1 相同（Δ 0.000，配对 95% CI [−0.094, 0.094]），r_loose 与 r_finish 低于 E1；
  主要原因是 43 题以 `malformed_action` 结束：27B 每轮输出更长，512 token 截断后动作不完整。
- 放宽到 1024 token 后 malformed 降到 10，r_succ 升到 0.391（比 512 token 高 0.109，CI [0.039, 0.180]）。
  这说明 512 token 的限制对 27B 不利；论文中 27B 作为参考时应同时报两者，并注明 1024 是诊断、生成合同与其他模型不同。
- 置信区间、配对比较、终止状态、按领域、诊断、配置差异与审计见 `report.md`；错误分类见 `error_analysis/`。

## 本目录

| 文件 | 内容 |
|---|---|
| `report.md` / `report.json` | `scripts/fixed128_report.py` 生成；27B 两个运行另换基础模型（诊断还改了 max_new_tokens），用 `--exempt` 跳过“同一基础模型、同一核心配置”两项检查，逐题审计照做，全部通过 |
| `error_analysis/` | `scripts/analyze_errors.py` 生成的错误分类与迁移 |
| `regenerate.sh` | 从 Release 附件在本地重新生成以上全部文件（命令见脚本开头） |

运行级小文件在 [`experiments/archive/`](../../archive/INDEX.md)，评测机环境 `experiments/archive/environment-t010.json`。

## 原始数据（GitHub Release `t010-27b-reference-v1`，约 0.5 MB）

| 附件 | 内容 |
|---|---|
| `sulab-qwen38-27b-fp8-128-single_persona-seed1.tar.gz` | 逐题结果、逐轮模型输出、summary、metrics、errors、run_manifest、config 与控制台日志 |
| `sulab-qwen38-27b-fp8-128-tokens1024-diagnostic.tar.gz` | 同上（诊断） |
| `t010-27b-ops.tar.gz` | `run_queue.sh` 与历史日志（正式 27B 评测由评测队列启动）、`run_27b_diagnostic.sh` 及其日志、诊断配置 `eval_27b_tokens_diagnostic.yaml`、`shoprl_env.sh` |

## 复现与说明

- 代码 `3d94916`（`src/training/remote_policy.py`，`eval_policy.py --policy-endpoint / --served-model`，采样在 vLLM 服务端），诊断配置 `configs/training/eval_27b_tokens_diagnostic.yaml`，
  启动脚本 `scripts/sulab/run_27b_diagnostic.sh`。vLLM 服务以 docker 容器运行（端口 8790 / 8791），评测结束后容器已删除，
  服务端日志未保留；模型快照 `017b9c7a…`（config sha256 见 run_manifest）。
- 正式 27B 运行中断过一次（`errors.jsonl` 中的 `KeyboardInterrupt`，人工停止，停在 87/128），11-21 17:20 在原容器名与 vLLM 参数下 `--resume` 续跑，17:47 完成；中断那一题不记录、续跑时重跑。续跑时 `--ipc=host` 在 sulab 挂载失败，改用 `--shm-size 16g`。
- 27B 为 FP8 量化、vLLM 推理，Qwen3-8B 为 bf16、transformers 推理；采样实现不同，逐题结果不可逐位复现，只作参考。
- 已知缺口同 T-004：不记录环境返回的观察原文。
