# T-004 完整测试集评测交接：E0（Qwen3-8B 基础模型）与 E1（SFT）

single_persona 测试集 1343 题，正式评测合同（非思考采样 temperature 0.7 / top_p 0.8 / top_k 20，
max_new_tokens 512，上下文 32768，30 步，严格奖励，seed 1，逐题种子 = 题号 + 1）。
在 sulab（RTX 4090 D 48 GB，单卡）上运行，2026-11-18 开始，2026-11-23 完成。

## 本目录

| 文件 | 内容 |
|---|---|
| `report.md` / `report.json` | 结果汇总（8 项指标与配对自助法 95% CI、Δ、McNemar）、终止状态、按领域、运行诊断、评测配置、运行清单与审计 |
| `error_analysis/report.md`、`summary.json` | 错误分类（`scripts/analyze_errors.py`，E0→E1 迁移） |
| `error_analysis/classified.jsonl` | 逐题错误分类（两个模型各 1343 行） |

运行级的小文件（run_manifest、config、summary、metrics、errors、每个文件的 sha256）在
[`experiments/archive/`](../../archive/INDEX.md)，`environment.json` 记录评测机的依赖、GPU、驱动与代码提交。

## 原始数据（GitHub Release `t004-full-test-v1`）

```bash
gh release download t004-full-test-v1 -R zzyimpact/Shopping-Agent-RL -D t004 && cd t004 && sha256sum -c SHA256SUMS
```

| 附件 | 内容 |
|---|---|
| `sulab-{base,sft}-full-single_persona-seed1.tar.gz` | 主运行（题号 0 起）：逐题结果 `eval/episodes.jsonl`、逐轮模型输出 `eval/responses.jsonl`、`errors.jsonl`、`summary.json`、`metrics.jsonl`、`run_manifest.json`、`config.json` 与完整控制台日志 |
| `…-from823.tar.gz` / `…-from860.tar.gz` | 分片（`--start-index`，后段题），内容同上 |
| `…-merged.tar.gz` | 合并后的完整 1343 题（报告所用），含 `merge.json`（各段区间、代码提交、episodes sha256） |
| `sulab-full-test-ops.tar.gz` | 启动、分片、续跑、合并脚本及其日志，`shoprl_env.sh` |
| `sulab-test-service-5200.tar.gz` | TEST 环境服务日志与两次 JVM 崩溃报告 `hs_err_pid*.log` |
| `test_single_persona.json` | 测试集任务清单（1343 题，含领域、类目；sha256 `610997d5…`） |
| `sft-single-persona-full32k-4epochs-v1-final-adapter.tar.gz` | E1 所用 LoRA adapter（`checkpoints/final`，约 45 MB，复现 E1 评测需要） |

每个附件的 sha256 见 Release 内 `SHA256SUMS` 与 `experiments/archive/INDEX.md`；包内每个文件的 sha256 见对应 `files.tsv`。

## 本地重新生成报告

在仓库根目录、下载并校验附件后（只需 Python 3 标准库，不需要 GPU 或 torch）：

```bash
mkdir -p t004/x && for f in t004/sulab-*full*.tar.gz; do tar xzf $f -C t004/x; done
X=t004/x/sulab
python3 scripts/full_test_report.py --run E0=$X-base-full-single_persona-seed1-merged/run \
    --run E1=$X-sft-full-single_persona-seed1-merged/run --segments-root t004/x \
    --task-manifest t004/test_single_persona.json --out-md out/report.md --out-json out/report.json
PYTHONPATH=src python3 scripts/analyze_errors.py --run E0=$X-base-full-single_persona-seed1-merged/run \
    --run E1=$X-sft-full-single_persona-seed1-merged/run --compare E0:E1 --output-dir out/error_analysis
```

已在本地按此流程从 Release 附件重新生成，`report.md`、`error_analysis/report.md` 与 `classified.jsonl` 与本目录逐字节一致。

## 复现评测

命令见 `scripts/sulab/run_queue.sh`（主运行）、`run_shards.sh`（分片）、`resume_evals.sh`（崩溃后续跑）、
`merge_when_done.sh` / `scripts/merge_eval_shards.py`（合并），环境见 `scripts/sulab/shoprl_env.sh`
与 `docs/THESIS_SCOPE_AND_PLAN.md` 第 3 节。主运行代码 `0377805`，分片 `9de457c`，合并 `88cee3e`。

## 运行经过与需在论文中说明的事项

- **分段**：为加速，后段题用 `--start-index` 在另一张卡上并行跑（E0 从 823、E1 从 860），合并脚本按题号拼接并校验配置、输入、题号与种子连续。逐题种子只取决于题号，所以分段不改变结果语义。
- **中断与续跑**：2026-11-22 01:13 TEST 服务 JVM 崩溃（上游 ShopSimulator 的 Java 运行时，约运行一天后崩溃一次），四段评测中断，07:47 重启服务后 `--resume` 续跑；中断那一题不记录，续跑时重跑。`errors.jsonl` 中的 `TeacherEnvError` 即这些中断；E1 主运行有一次 `OutOfMemoryError`（同一题续跑后完成）。
- **越过切点**：续跑后主运行没有在切点停下，多跑了分片区间的题（E0 76 题、E1 169 题），合并时丢弃，报告中“越界丢弃”一列即此。
- **已知缺口**：评测记录每轮模型输出（`responses.jsonl`）与动作、奖励（`episodes.jsonl`），**不记录环境返回的观察原文**；如需完整轨迹，可用 TEST 服务按 `task_id` 与 `episode_seed` 重放补齐。
- **硬件**：E0/E1 的固定 128 题评测在 AutoDL（RTX PRO 6000），完整测试集在 sulab（RTX 4090 D）；两台的依赖版本一致（见 `environment.json` 与 run_manifest）。
- **GPU 用时**：见 `experiments/compute_usage.md`。
