# Harness V2.2 `Milestone-TEST-1343` 全量评测（sulab）

任务书：[`collab/phase2/FULLTEST_V22_EVAL_HANDOFF.md`](../../../collab/phase2/FULLTEST_V22_EVAL_HANDOFF.md)。
部署在 sulab `~/yanhongfei/shop-rl/phase2-v22-fulltest/`（下称 `$W`），从那里运行；评测代码是其中固定在 `97f03da` 的独立检出 `code-v22-fulltest`。
**续跑完成前不要更新该检出**：`--resume` 要求原 commit 与原配置。

| 脚本 | 用途 |
|---|---|
| `env.sh` | 公共路径与环境变量（其余脚本 source） |
| `start_env.sh` | 启动 V2 TEST 服务（127.0.0.1:5202，单线程），pid 写入 `env.pid` |
| `run_eval.sh <名称> <GPU_UUID> <输出目录名> [参数...]` | 单卡启动一个评测，pid 写入 `<名称>.pid`；续跑时追加 `--resume` |
| `guard_shard0.sh` | E0 前半片满 672 题后发 SIGINT；每次启动或续跑 `e0_shard0` 后都要重新启动 |
| `watch.sh <名称...>` | 只读哨兵：进程退出、服务连续不健康或 45 分钟无新日志时打印原因并退出 |
| `progress.sh` | 只读进度（题数、均时、预计剩余） |
| `merge_e0.sh` | 任务书 §6：合并 E0 两片并补齐 `turns.jsonl`、`eval_identity.json`（尚未在完整数据上运行） |
| `check_run.py <运行目录...>` | 任务书 §7.3 完整性自检（目前只在未完成的运行上试过，按预期判 FAIL） |

## 进度（sulab 时间）

| 时间 | 事件 |
|---|---|
| 2026-12-29 08:35 | 四卡（RTX 4090 D）启动；输入、环境、基座哈希与 dry-run、`/health` 均核对通过 |
| 2026-12-29 10:06 | 按老师要求 SIGINT 停止 |
| 2026-12-30 10:17 | `--resume` 续跑；`/health` 配置字段与首次一致，已存结果未变 |
| 2026-12-30 10:46 | 按老师要求再次 SIGINT 停止，服务已停，四卡已释放 |

| 名称 | 输出目录（`$W/runs/`） | 参数 | 已保存 | 下一题 `manifest_index` |
|---|---|---|---:|---:|
| `a4d_step31` | `a4d-step31-v22-fulltest-seed1` | `--adapter $RECV/a4d-step31-adapter` | 77 / 1343 | 77 |
| `e1` | `e1-v22-fulltest-seed1` | `--adapter $RECV/e1-sft-final-adapter` | 114 / 1343 | 114 |
| `e0_shard0` | `e0-v22-fulltest-seed1-shard0` | `--start-index 0` | 43 / 672 | 43 |
| `e0_shard672` | `e0-v22-fulltest-seed1-shard672` | `--start-index 672` | 77 / 671 | 749 |

三个模型都未跑完，没有合并、没有结果 Release；部分结果不用于比较或选型。

- 每次中断在 `errors.jsonl` 留一条 `interrupted`。中断那一题的部分记录可能留在 `responses.jsonl`，续跑会从头重做该题，因此会有重复行；`episodes.jsonl`、`turns.jsonl` 只含已完成的题。
- `/health` 中评测种子的字段是 `evaluation_rng.formal_eval_seed`（=1），任务书写作 `base_seed`。

## 续跑

1. 用 `torch.cuda.mem_get_info` 确认空闲卡，不调用 `nvidia-smi`；卡不够时按 `a4d_step31 > e1 > e0` 分配。
2. `bash start_env.sh`，核对 `/health` 与 `logs/health_5202.json` 的配置字段一致。
3. 按上表 `bash run_eval.sh <名称> <GPU_UUID> <输出目录> <参数> --resume`。
4. 若启动了 `e0_shard0`：`setsid nohup bash guard_shard0.sh >> logs/guard_shard0.log 2>&1 < /dev/null &`。
5. 停止用 `kill -INT $(cat <名称>.pid)`，不要用 `kill -9`。
