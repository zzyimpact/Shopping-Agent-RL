# T-014 GRPO 训练与完整测试集交接（2026-11-25 停机）

> 2026-12-01 更新：Direct 已完成第 50 次 update。下文的 checkpoint-42 续训命令属于 11 月 25 日历史现场。当前 506 题前缀、最终 adapter 与剩余评测入口见[最终交接](../../../collab/PHASE1_FINAL_HANDOFF.md)。

2026-11-25 16:21 他人需用卡，按用户要求停下 sulab 上的全部任务（方案 B 完整测试集队列、GRPO 看守与直接训练），
已完成与未完成的部分都归档到 GitHub Release `t014-grpo-fulltest-handoff-v1`。sulab 上的运行目录与全部 checkpoint 保留未删。

```bash
gh release download t014-grpo-fulltest-handoff-v1 -R zzyimpact/Shopping-Agent-RL -D t014 && (cd t014 && sha256sum -c SHA256SUMS)
```

## 停机时的状态

| 任务 | 状态 | sulab 目录（`$RUNS` 下） |
|---|---|---|
| GRPO SFT 初始化训练 | **完成** 50/50 步，`checkpoints/final` 已导出（11-24 03:50） | `project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1` |
| GRPO 直接训练 | **未完成**，停在第 43 步，完整的最近 checkpoint 为 `checkpoint-42`（42/50 步） | `project-grpo-g8k8-u50-v1-direct-single_persona-seed1` |
| GRPO SFT 初始化最终模型，完整测试集 | **完成** 1343/1343，已合并 | `sulab-grpo-sft-init-final-full-single_persona-seed1`（`-merged`） |
| SFT-50 完整测试集 | 未完成 1164/1343 | `sulab-sft050-full-single_persona-seed1` |
| SFT-25 完整测试集 | 未完成：前段 [0, 1090) 863 题，后段 [1090, 1343) 30 题 | `sulab-sft025-full-single_persona-seed1`、`…-from1090` |
| GRPO 直接训练最终模型，完整测试集 | 未开始（等训练完成） | — |

停止方式：先 SIGTERM 队列与看守脚本（防止自动续跑），再停评测与训练进程（SIGINT 2 分钟未退出，改 SIGTERM）。
评测逐题写盘，停止时正在跑的那一题不记录，`--resume` 时重跑；训练从 `checkpoint-42` 续跑会重算第 43 步。
TRAIN / TEST 环境服务也已停止。两份运维日志末尾各追加了一行“人工停止”记录。

## GRPO SFT 初始化最终模型 vs E1（完整测试集 1343 题）

| 指标 | E1 | GRPO-SFT初始化 | Δ | Δ 95% CI |
|---|---:|---:|---:|---|
| r_succ | 0.271 | 0.282 | +0.011 | [−0.010, 0.033] |
| r_strict | 0.315 | 0.331 | +0.016 | [−0.006, 0.038] |
| r_loose | 0.537 | 0.545 | +0.008 | [−0.012, 0.029] |
| r_finish | 0.774 | 0.766 | −0.008 | [−0.034, 0.017] |

- r_succ 配对：只有 E1 成功 100 题，只有 GRPO 成功 115 题，精确 McNemar p = 0.34。**GRPO 相对 E1 没有显著提升**，8 项指标的 Δ 置信区间都包含 0。
- 审计全部通过（题号、顺序、种子、指标与逐题均值一致、分段 sha256）。完整内容（CI、终止状态、按领域、诊断、配置、审计）见 `report.md`，错误分类见 `error_analysis/`（修复 115、退化 100）。
- E1 数据为 T-004 的合并结果（Release `t004-full-test-v1`）。

## GRPO 训练趋势（训练采样，非评测；每 10 步平均）

| 步 | SFT 初始化 r_succ | SFT 初始化 reward | 直接训练 r_succ | 直接训练 reward |
|---|---:|---:|---:|---:|
| 0–9 | 0.361 | 0.414 | 0.186 | 0.216 |
| 10–19 | 0.383 | 0.413 | 0.219 | 0.238 |
| 20–29 | 0.444 | 0.489 | 0.234 | 0.259 |
| 30–39 | 0.430 | 0.482 | 0.170 | 0.189 |
| 40–49 | 0.434 | 0.476 | 0.219（只有 40–41） | 0.247 |

取自各运行 `metrics.jsonl` 的 `rollout` 事件（续跑后同一步重算时取最后一次）。每步只有 8 题 × 8 条轨迹，波动大，只看趋势。
训练中 TRAIN 服务故障共 2 次（11-23 04:49 两条都中断，11-24 12:30 直接训练中断），均由 `grpo_watchdog.sh` 重启服务、从最近 checkpoint 续跑；
另外两条都在 checkpoint-10 处按计划改为每 2 步保存续跑一次（`grpo_watchdog.log*`）。

## 本目录

| 文件 | 内容 |
|---|---|
| `report.md` / `report.json` | `scripts/full_test_report.py` 在 sulab 上生成（E1 合并目录 vs GRPO-SFT初始化合并目录） |
| `error_analysis/` | `scripts/analyze_errors.py` 在 sulab 上生成（`PYTHONPATH` 用评测代码 `0377805` 的 `src`） |

已在本机从 Release 附件（本 Release 的 GRPO 评测目录 + `t004-full-test-v1` 的 E1 目录与测试集清单）重新生成：
`report.md`、`error_analysis/report.md`、`classified.jsonl` 逐字节一致，`summary.json` 只有输入路径不同。

```bash
mkdir -p x && for f in t014/sulab-grpo-sft-init-final-full*.tar.gz t004/sulab-sft-full-single_persona-seed1*.tar.gz; do tar xzf $f -C x; done
python3 scripts/full_test_report.py --run E1=x/sulab-sft-full-single_persona-seed1-merged/run \
    --run GRPO-SFT初始化=x/sulab-grpo-sft-init-final-full-single_persona-seed1-merged/run --segments-root x \
    --task-manifest t004/test_single_persona.json --out-md out/report.md --out-json out/report.json
PYTHONPATH=src python3 scripts/analyze_errors.py --run E1=x/sulab-sft-full-single_persona-seed1-merged/run \
    --run GRPO-SFT初始化=x/sulab-grpo-sft-init-final-full-single_persona-seed1-merged/run \
    --compare E1:GRPO-SFT初始化 --output-dir out/error_analysis
```

运行级小文件（run_manifest、config、metrics、summary、errors、每个文件的 sha256）在 [`experiments/archive/`](../../archive/INDEX.md)
（“Release”列为 `t014-grpo-fulltest-handoff-v1` 的各行）；环境：训练 `experiments/archive/environment-t014-grpo.json`（代码 `2e2d75c`），
评测 `environment-fulltest-b.json`（代码 `0377805`，分片 `9de457c`）。

## 原始数据（Release `t014-grpo-fulltest-handoff-v1`，约 3.4 GB）

| 附件 | 内容 |
|---|---|
| `project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1.tar.gz`（1.8 GB） | 训练运行目录：checkpoint-10…50（每 2 步，含 LoRA、优化器、调度器、随机数状态与 trainer_state）与 `final`、`metrics.jsonl`、`run_manifest.json`、训练日志 |
| `project-grpo-g8k8-u50-v1-direct-single_persona-seed1.tar.gz`（1.4 GB） | 同上，checkpoint-10…42，无 `final` |
| `sulab-grpo-sft-init-final-full-single_persona-seed1{,-merged}.tar.gz` | GRPO SFT 初始化最终模型完整测试集：逐题结果、逐轮模型输出、summary、errors、日志；合并目录含 `merge.json` |
| `sulab-sft050-full-single_persona-seed1.tar.gz`、`sulab-sft025-full-single_persona-seed1{,-from1090}.tar.gz` | 未完成的 SFT-50 / SFT-25 完整测试集（同上格式） |
| `t014-fulltest-ops.tar.gz` | `run_fulltest_queue.sh` 及日志、`fulltest_jobs.tsv`（各段区间与卡）、`grpo_watchdog.sh` 及日志、`run_grpo.sh` 及日志、`shoprl_env.sh`、归档脚本 |
| `sulab-services-20261125.tar.gz` | TEST（5200）、TRAIN（5100）服务日志与 JVM 崩溃报告 `hs_err_pid*.log` |

测试集清单 `test_single_persona.json` 在 Release `t004-full-test-v1`。

## 有卡后如何续跑（sulab）

- **评测**：在 `~/yanhongfei/shop-rl/` 重新启动 `nohup bash run_fulltest_queue.sh &`。队列读 `fulltest_jobs.tsv`，
  对已有结果的段自动加 `--resume`（sft050@0 从 1164 题、sft025@0 到 1090 为止、sft025@1090），各段完成后合并；
  GRPO 直接训练的 `checkpoints/final` 出现且训练进程退出后，自动排上它的完整测试集。启动前确认卡空闲、不抢他人排队的卡（红线 9）；
  脚本里的四张卡 UUID 是写死的，卡分配变化时先改脚本。
- **GRPO 直接训练**：用 `grpo_watchdog.sh` 中 `launch()` 的同一条命令，在空卡上加
  `--resume-from-checkpoint <run>/checkpoints/checkpoint-42 --save-steps 2` 续跑剩余 8 步（按 11-24/25 的速度约 1.5–2 小时一步），
  需要先起 TRAIN 服务（5100）。看守脚本只在 TRAIN 服务故障时续跑，不会自己从人工停止处恢复。
- 剩余工作量（单卡，按停机前速度）：SFT-50 约 180 题 ≈ 7 小时；SFT-25 约 480 题 ≈ 20 小时（可拆两卡）；
  GRPO 直接训练 8 步 ≈ 14 小时，之后完整测试集 1343 题单卡 ≈ 35 小时（可拆）。
