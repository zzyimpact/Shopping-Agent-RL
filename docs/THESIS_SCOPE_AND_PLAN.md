# 毕业论文范围与执行计划（2026-11-18）

本文件把仓库的执行优先级与毕业论文开题审核表对齐。`DESIGN.md` 第 4 节的实验矩阵
（E0–E4，两个场景、4 次 GRPO）是**最初的论文复现目标**，保留不删；毕业论文按本文件的
范围执行，二者冲突时以本文件为准。

## 1. 范围

开题审核表的写法：SFT 对照实验是主线，GRPO「在条件允许的情况下」再做。对应到仓库：

| 级别 | 内容 | 场景 |
|---|---|---|
| **必做** | E0 基础模型、E1 SFT（2659 条，全量）；固定 128 题 + 完整测试集 1343 题 | single_persona |
| **必做（低成本补充）** | 零样本 / 少样本提示基线；教师参考上限；数据量消融 25% / 50%；错误分析 | single_persona |
| 条件允许 | E3 SFT→GRPO（Strict）优先；E2 直接 GRPO 其次 | single_persona |
| 不做 | `single` 场景（已搁置）、E4、多轮场景 | — |

只保留 `single_persona` 一个场景，正好对应题目里的「个性化」：任务带用户画像，
智能体要从画像中推断偏好（预算、风格、使用场景等）再选商品和规格。

## 2. 当前进度（2026-11-18 核对 AutoDL 服务器）

| 实验 | 状态 | run 目录（`$RUNS` 下） |
|---|---|---|
| E0 基础模型，固定 128 题 | **已完成** | `base-single-persona-fixed128-sanitized-post32k-v1` |
| E1 SFT（2659 条，32K，4 epoch），固定 128 题 | **已完成** | 训练 `sft-single-persona-full32k-4epochs-v1`，评测 `sft-single-persona-fixed128-sanitized-v1` |
| E0/E1 完整测试集 1343 题 | 未做 | — |
| 少样本基线、数据量消融 | 未做 | — |
| 教师参考上限 | 缺数据 | 服务器上只有 `accepted/`，`state.sqlite` 与 `attempts/` 在本地 Mac 的采集目录 |
| GRPO | P0 性能观测（未提交） | `p0-grpo-persona-*` |

固定 128 题结果（Rstrict 为训练目标，Rsucc 为完全成功率）：

| 方法 | Rloose | Rstrict | Rsucc | Rfinish | Rcategory | Rattribute | Roption | Rprice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.236 | 0.082 | 0.070 | 0.398 | 0.398 | 0.255 | 0.098 | 0.352 |
| SFT | 0.552 | 0.320 | 0.281 | 0.789 | 0.785 | 0.583 | 0.337 | 0.711 |

错误分析（`scripts/analyze_errors.py`，同一批 128 题）：

| 主类别 | Base | SFT |
|---|---:|---:|
| 成功 | 7.0% | 28.1% |
| 无效动作 | 31.2% | 5.5% |
| 步数耗尽（重复循环） | 22.7% | 10.9% |
| 属性不符 | 23.4% | 32.0% |
| 规格选错 | 9.4% | 18.0% |
| 格式错误 / 超上下文 / 类目错误 | 6.2% | 5.4% |

Base→SFT：修复 30 题，退化 3 题。SFT 主要修好的是**过程失败**（60.2%→21.1%）：
无效动作和重复循环大幅减少，平均步数从 11.7 降到 7.6。但买到的商品里属性仍错 41.6%、
规格仍错 62.4%，**结果失败**成为主要瓶颈。这正是 Rstrict 奖励直接针对的部分，
可以作为论文中引出 GRPO 的动机。

## 3. 执行顺序与命令

以下命令都在远程机器上执行，延续 `docs/P6A_BASELINE_SEMANTICS_AUDIT.md` 的环境变量写法。
公共前缀：

```bash
cd /root/autodl-tmp/shop-rl-eval/code
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=/root/autodl-tmp/shop-rl-preflight/.venv/bin/python
RUNS=/root/autodl-tmp/shop-rl-eval/runs
M128=/root/data/shopsim/manifests/eval_128_single_persona.json
DATASET_DIR=/root/autodl-tmp/shop-rl-eval/code/data/sft_frozen/single_persona_budgeted_v1
ACCEPTED=/root/autodl-tmp/shop-rl-eval/code/data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151/accepted
TRAIN_MANIFEST=/root/data/shopsim/manifests/train_single_persona.json
```

### 3.1 E0 基础模型（零样本）

```bash
$PY -u scripts/eval_policy.py --config configs/training/eval_formal.yaml \
  --scenario single_persona --model-path /root/autodl-tmp/Qwen3-8B \
  --manifest $M128 --endpoint http://127.0.0.1:5200 \
  --output-dir $RUNS/e0-base-128-single_persona-seed1 \
  --fixed-128 --seed 1 --reward strict
```

已完成的 run 里 `eval/summary.json` 的 `diagnostics.trajectories_per_hour`，第 4 节的 GRPO
算力估算要用。

### 3.2 少样本提示基线（k=2）

```bash
$PY -u scripts/eval_policy.py --config configs/training/eval_formal.yaml \
  --scenario single_persona --model-path /root/autodl-tmp/Qwen3-8B \
  --manifest $M128 --endpoint http://127.0.0.1:5200 \
  --output-dir $RUNS/e0-fewshot2-128-single_persona-seed1 \
  --fixed-128 --seed 1 --reward strict \
  --few-shot-data $DATASET_DIR/train.jsonl --few-shot-k 2
```

示范按 `sha256(seed:task_id)` 确定性抽取，只来自训练集，评测前断言与测试任务不相交；
抽中的任务 ID 写入 `run_manifest.json`。示范只保留初始页面和每步 Thought/Action，
中间页面省略；单条示范超过 6000 字符的会被跳过（偏向较短轨迹，论文里要说明）。

### 3.3 教师参考上限（不花 API）

```bash
$PY scripts/teacher_reference.py \
  --run-root <本地 Mac 上完整的 formal-20260909T035508Z-17af7151 目录，需含 state.sqlite 与 attempts/> \
  --output $RUNS/analysis/teacher_reference_single_persona.json
```

统计 Pass A 中每个任务**第一次尝试**的 8 项指标和错误分布。注意这些是训练集任务，
与学生模型的测试题不同，只能作为同分布参考。若要严格同题对比，需另花 API 额度
让教师跑一遍固定 128 题（约 128 次轨迹）。

### 3.4 E1 SFT（全量 2659 条）——已完成

以下为复现说明。
按 `scripts/run_sft_gpu_admission.sh` 通过准入后，用正式参数训练（4 epoch，
有效 batch 32，学习率 1e-5，LoRA），再用 `--adapter <checkpoints/final>` 跑 3.1 的评测命令，
输出目录 `e1-sft100-128-single_persona-seed1`。

### 3.5 数据量消融

```bash
$PY scripts/make_sft_subsets.py \
  --selection-manifest $DATASET_DIR/selection_manifest.json \
  --train-task-manifest $TRAIN_MANIFEST \
  --fractions 0.25 0.5 --seed 1 --output-dir $DATASET_DIR/subsets
```

生成 `single_persona_budgeted_v1-frac025`（约 665 条）和 `-frac050`（约 1330 条），
嵌套且按类目分层。分别用这两个 `selection_manifest.json` 训练，**其余超参数与 E1 完全相同**
（同样 4 epoch，所以更新步数按比例减少），评测同 3.4。

### 3.6 完整测试集

E0 与 E1 在完整测试集（1343 题）上各跑一次，作为论文主表；少样本和消融只跑固定 128 题即可。

### 3.7 错误分析

```bash
$PY scripts/analyze_errors.py \
  --run Base=$RUNS/e0-base-128-single_persona-seed1 \
  --run FewShot=$RUNS/e0-fewshot2-128-single_persona-seed1 \
  --run SFT-25=$RUNS/e1-sft025-128-single_persona-seed1 \
  --run SFT-50=$RUNS/e1-sft050-128-single_persona-seed1 \
  --run SFT=$RUNS/e1-sft100-128-single_persona-seed1 \
  --compare Base:SFT --output-dir $RUNS/analysis/main-128
```

输出 `report.md`（中文表格，可直接放进论文草稿）、`summary.json`、`classified.jsonl`。
分类体系见 `src/analysis/error_taxonomy.py`：先分「过程失败」（格式错误、无效动作、
超上下文、步数耗尽且循环 / 无循环）和「结果失败」（类目、属性、规格、预算），
每条只归一个主类别，同时保留所有不满足的维度，便于统计组合错误。

## 4. GRPO：截止日期与降级档位

**以下日期是建议，需与导师确认后写入开题报告的进度安排。**

| 日期 | 节点 |
|---|---|
| 2026-12-20 | 少样本基线、教师参考完成（固定 128 题） |
| 2027-01-20 | E0/E1 完整测试集完成 |
| 2027-02-20 | 数据量消融完成 |
| **2027-03-01** | **GRPO 决策点**：只有 E0/E1 完整测试集结果都已完成，才开始 GRPO |
| **2027-04-15** | **GRPO 硬截止**：无论进度如何停止训练，用已有 checkpoint 写扩展实验一节 |

开始前用 E0 实测的 `trajectories_per_hour`（GRPO 采样另加训练开销，按 1.5 倍估）估算：

```
所需小时 ≈ 步数 × 每步任务数 × 组大小 / trajectories_per_hour × 1.5
```

从上往下选**第一个能在剩余时间内跑完一半以上的档位**：

| 档位 | 步数 × 任务数 × 组大小 | 轨迹总数 | 说明 |
|---|---|---:|---|
| L0 论文规模 | 200 × 32 × 8 | 51,200 | DESIGN 原定值 |
| L1 | 50 × 16 × 8 | 6,400 | 保留组大小 8；每 10 步评测一次 |
| L2 | 30 × 16 × 4 | 1,920 | 组大小减半；上下文可降到 16K（按 SFT 数据 p99 长度定） |
| L3 | 不做 GRPO | 0 | 改为拒绝采样微调（用 SFT 模型在训练任务上采样，只保留成功轨迹再训一轮），只需推理 + 一次 SFT |

档位对应 `configs/training/grpo.yaml` 的 `max_steps`、`task_groups_per_update`、
`num_generations`（L1 另把 `save_steps` 改为 10），均可用 `scripts/train_grpo.py` 的命令行参数覆盖。
只做 E3（SFT→GRPO），不做 E2。任何档位都要在论文里写明与论文规模的差距，
结论只说「在该预算下的趋势」。

## 5. 与审核意见的对应

| 审核意见 | 落实位置 |
|---|---|
| 个性化体现 | 第 1 节；论文中说明画像字段与脱敏规则（`src/rollout/prompt.py`） |
| 轨迹数据来源与筛选 | `experiments/deviations.md`、`DESIGN.md` 第 7–10 节 |
| 指标与切分 | `DESIGN.md` 2.4、3.3、5.2 节；评测参数见 `configs/training/eval_formal.yaml` |
| 提示词基线 / 上限 / 消融 | 3.2、3.3、3.5 节 |
| 算力与降级 | 第 4 节 |
| 错误分析 | 第 2 节（初版结果）、3.7 节 |

## 6. 在 sulab 上跑评测（2026-11-18 搭建）

训练（SFT 消融、GRPO）留在 AutoDL 的 96 GB 卡上；sulab（4 × RTX 4090 D 48 GB，与他人共用）
只跑评测类任务，且只在有整卡空闲时运行。

| 项目 | 位置 |
|---|---|
| AutoDL 数据镜像 | `~/yanhongfei/shop-rl/autodl-root/root/`（目录结构与 AutoDL 的 `/root` 一致，`rsync` 可增量更新） |
| 代码 | `.../autodl-tmp/shop-rl-eval/code-sulab`（本分支；`data/` 软链到学生原 checkout 的 `code/data`） |
| 模型 | sulab 的 HF 缓存 `models--Qwen--Qwen3-8B/snapshots/b968826d…`，三个元数据文件哈希与项目锁定值一致 |
| 环境 | conda `yanhongfei_shoprl_train`（Python 3.10，训练/评测）、`yanhongfei_shoprl_env`（Python 3.12，ShopEnv 服务）；sulab 禁用 uv |
| 公共变量 | `~/yanhongfei/shop-rl/shoprl_env.sh`：`SHOPRL_REMOTE_ROOT`、`SHOPRL_ENV_PYTHON`、`JAVA_HOME` 等 |
| 评测队列 | `~/yanhongfei/shop-rl/run_queue.sh`，日志 `run_queue.log` |

注意：

- `scripts/eval_env.py` 需要 `os.pidfd_open`，conda 的 Python 没有，用系统的 `/usr/bin/python3` 运行它；
- ShopEnv 服务需要 `JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64`，否则 reset 报 `Unable to find javac`；
- 队列等一张卡显存占用 < 1 GB、利用率 < 5% 连续 3 分钟才启动，依次跑：少样本 k=2（固定 128 题）、
  SFT 完整测试集、基础模型完整测试集；可重复启动，已完成的跳过，中断的自动 `--resume`。
