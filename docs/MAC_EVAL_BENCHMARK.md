# T-011 本机完整轨迹测速

2026-11-19，用户指派：适配本机，测短、中、长轨迹，再推算 E0/E1 全量 2686 次评测耗时。

## 方法

- 本机：M4 Max，40 核 GPU，128 GB 统一内存；独立 `.venv-mps`，Python 3.10。
- 后端：PyTorch 2.14.1 MPS、BF16；Transformers 4.57.6、PEFT 0.19.1。独立依赖清单为 `requirements-mac-benchmark.txt`。
- 使用 sulab 原始 Qwen3-8B 快照 `b968826d9c46dd6066d109eabc6255188de91218` 和已完成的 SFT adapter，不量化。
- 复用 `QwenPolicy`、`evaluate_policy`、`AgentRollout`；正式 CUDA 入口未修改。
- MPS 默认整段预填充在第一版真实轨迹约 11K token 时 OOM；该版本产物保留于 `runs/mac-mps-benchmark-v1/`，不能据此声称完成全量评测可行。
- 最终版使用新版 PyTorch 原生 MPS 注意力，不包含自定义注意力或分块实现。进程内存比例设为 0.8（相对于 MPS 推荐工作集，并非总物理内存）。不改变上下文预算、权重或精度。
- PyTorch 2.14 提供针对 Apple GPU 的新版预填充注意力内核，见[官方发布说明](https://pytorch.org/blog/pytorch-2-14-release-blog/)。仅升级本机独立诊断环境；远端训练依赖保持不变。
- 生成参数读取 `configs/training/eval_formal.yaml`：关闭 thinking、temperature=0.7、top_p=0.8、top_k=20、min_p=0、每步最多 512 token、上下文 32768、最多 30 步。
- 主估计分别按 Base/SFT 各自已有固定 128 题记录的最终上下文长度排序，分为 42/43/43 题三层，每层选 1/4、3/4 位置，各六题；抽样不看奖励。
- 另有 SFT 对 Base 六题的同题对照：全部四步结束，未覆盖 SFT 自己的历史长尾，不用于主估计。
- 每题种子为 `1 + 完整1343题清单中的索引`。每题独立输出目录，目录内 `manifest_index=0`；`plan.json` 记录原始索引。
- TEST 环境在 sulab 独立 CPU 服务 5201 上，通过本机 SSH 55201 转发；测量包含网络延迟。目录/检索资源在测速前预热。

## 产物与重跑

依赖准备：`python3.10 -m venv .venv-mps`，然后 `.venv-mps/bin/python -m pip install -r requirements-mac-benchmark.txt`。

最终版独立诊断目录：`runs/mac-mps-benchmark-v2/`。`plan.json` 保存任务、原索引、参考长度、分层权重及清单哈希；`runtime.json` 保存依赖及模型元数据；每题目录保存完整响应和轨迹计时；`measurements.json` 汇总实测；`estimate.json` 保存推算。

Base 主估计及同题 SFT 对照在上述目录；SFT 按自身长度分层的主估计位于 `runs/mac-mps-sft-length-benchmark-v1/`。

```bash
.venv-mps/bin/python -u scripts/benchmark_mac_eval.py \
  --model-path models/Qwen3-8B --adapter models/e1-final \
  --manifest data/mac-benchmark/test_single_persona.json \
  --reference data/mac-benchmark/base-reference.jsonl \
  --output-dir runs/mac-mps-benchmark-v2
```

同一目录自动跳过已完成的题，中断的当前题重新 reset。运行需要 Apple GPU 权限及到 TEST 服务的隧道；客户端直接访问 localhost，不读取系统代理。

SFT 自身长度分层的重跑命令：上述参数中将 `--reference` 改为 `data/mac-benchmark/sft-reference.jsonl`，输出改为 `runs/mac-mps-sft-length-benchmark-v1`，并增加 `--models sft`。

## 推算与限制

每模型预测小时数 = `1343 × Σ(历史层占比 × 该层两题平均实测秒数) / 3600`；总耗时为两模型相加。分层两题各取最小/最大时间所得范围只是样本敏感性范围，不是统计置信区间。

历史各模型的 128 题长度分布作为全量测试集的代理，样本量很小。MPS 与 CUDA 的随机数和数值计算不同，相同种子不保证相同动作；因此历史“短题”也可能在本次变成长轨迹。报告必须同时检查实际步数和上下文长度，不能把参考分层当成本次轨迹长度。

选样校验：Base 六题在原历史记录中的分层加权平均为 38.45 秒，而原 128 题平均为 30.28 秒，相差约 +27%；SFT 对应为 23.63 秒与 24.00 秒，相差约 -1.6%。小样本代表性有限，不能把本次中心估计当作精确工期，也不能假设简单按该比值修正 Mac 后端的偏差。

结果仅用于本机后端容量规划，不并入正式评测，不接续 sulab 已完成的九题。不含安装、下载和模型加载时间，也不覆盖休眠、其他应用争用 GPU、长时间热降频等影响。

## 实测结果

容量探针（人工 token 输入，仅验证容量，不用于轨迹耗时推算）：

| 输入 token | 生成 token | 预填充及生成时间 |
| --- | --- | --- |
| 8192 | 1 | 11.04 秒 |
| 16384 | 1 | 24.66 秒 |
| 32700 | 1 | 62.89 秒 |

来源：`data/mac-benchmark/probe-torch214.log`。三档均完成；这是单次容量验证，不能证明长期运行绝无内存增长。

| 模型 | task_id | 历史分层 | 实际步数 | 实际最终上下文 token | 实测秒 |
| --- | --- | --- | --- | --- | --- |
| base | 924700981193 | short | 6 | 3795 | 52.86 |
| base | 730027278518 | short | 30 | 7693 | 279.74 |
| base | 678702333328 | medium | 4 | 4236 | 38.54 |
| base | 552733218640 | medium | 17 | 13129 | 275.24 |
| base | 650627124794 | long | 30 | 14576 | 543.07 |
| base | 901508064137 | long | 30 | 14602 | 558.02 |
| sft | 932251708850 | short | 4 | 3465 | 34.41 |
| sft | 740235290973 | short | 3 | 3085 | 21.80 |
| sft | 702825901403 | medium | 4 | 5498 | 33.30 |
| sft | 626920846324 | medium | 4 | 3564 | 27.77 |
| sft | 744007408717 | long | 5 | 3605 | 36.16 |
| sft | 891844725215 | long | 4 | 4268 | 34.53 |

主样本共 12 条，累计轨迹墙钟 32.26 分钟；另有同题 SFT 对照六条。两组加起来共 18 条真实轨迹，累计 35.58 分钟。主样本中环境等待合计 8.09 秒，主要耗时在推理。

| 推算项目 | 小样本分层外推 |
| --- | --- |
| E0，1343 题 | 109.0 小时（4.54 天） |
| E1，1343 题 | 11.7 小时 |
| 合计，2686 次 | 120.7 小时（5.03 天） |

合并结果来源：`runs/mac-mps-combined-estimate.json`。不要使用同题对照目录中的旧 `total_hours_2686` 作为主估计。

**排期建议：预留约一周。** 样本层内最小/最大时间替换所得合计为 3.74～6.32 天，仅为样本敏感性范围，不是置信区间。Base 实际覆盖 4～30 步、3.8K～14.6K 最终上下文；SFT 自身分层样本实际只覆盖 3～5 步、3.1K～5.5K，上下文更长的容量只由人工探针验证。

SFT 的主样本中，历史 30 步、20K 上下文那题在本次四步成功结束，因此 **11.7 小时不能证明 E1 全量也只需半天**。历史 SFT 128 题平均 7.61 步，有 14 题达到 30 步、3 题到上下文边界，合计长尾占比 17/128。若沿用该比例，并假设长题耗时为本次 Base 30 步样本平均的 1～2 倍（约 9.2～18.4 分钟），则 E1 约 37.4～64.7 小时，总体约 6.1～7.2 天。这是显式的敏感性情景，不能冒充 SFT 长轨迹实测。

最初的“2～5 天”是未经本机实测的估算；本轮据实测修正为样本中心约 5 天、排期约一周。没有启动 2686 次本机全量评测。
