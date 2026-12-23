# HANDOFF · 交接日志

模板（沿用 `WORKFLOW.md` §19 的汇报格式）：

```
### YYYY-MM-DD · <从> → <到> · T-<编号> <一句话>
- **Implemented**：
- **Reused**：
- **Files changed**：
- **Validation**：`python3 tools/handoff.py --verify` 的输出（必须是真实运行结果）
- **Artifacts**：
- **Open decisions**：（没有就写 None）
- **Deviation from DESIGN.md**：（没有就写 None）
- **Next command**：
```

### 2026-11-18 · Claude → 学生 · T-001 协作脚手架

- **Implemented**：`collab/`（README、PLAN、HANDOFF、三份 NOTES）、`tools/handoff.py`、`AGENTS.md`（各 agent 的公共入口，`CLAUDE.md` 引用它）。review 包写到 `collab/review-input.md`，不入库。
- **Reused**：infomall-homogenization 的脚手架结构；`WORKFLOW.md` §2 决策边界、§18 任务合同、§19 汇报格式。
- **Files changed**：见本条提交。
- **Validation**：见本条提交说明中的 `--verify` 输出。
- **Artifacts**：None
- **Open decisions**：角色分工（Qwen 的定位）、`--verify` 的代码增量提醒阈值（当前 300 行）是否合适。
- **Deviation from DESIGN.md**：None
- **Next command**：`python3 tools/handoff.py --from claude --to codex --base origin/main`

### 2026-11-19 · Codex → 学生 · T-011 Mac 轨迹测速与全量耗时估算

- **Implemented**：独立 MPS 诊断入口与依赖清单；18 条真实轨迹、8K/16K/32K 容量探针；各模型按自身历史长度分层的主估计为 E0 109.0 小时、E1 11.7 小时，合计约 5 天。SFT 本次未出现长轨迹，长尾敏感性情景为总计约 6.1～7.2 天，建议排期约一周。
- **Reused**：QwenPolicy、evaluate_policy、AgentRollout、eval_formal.yaml、冻结 TEST 清单和完整清单原索引对应的种子；原模型与已完成的 SFT adapter。
- **Files changed**：scripts/benchmark_mac_eval.py、requirements-mac-benchmark.txt、tests/training/test_mac_benchmark.py、docs/MAC_EVAL_BENCHMARK.md、.gitignore 与本次协作记录。
- **Validation**：`python3 tools/handoff.py --verify --python /Users/hfyan/git/Shopping-Agent-RL/.venv-mps/bin/python` 真实输出：

```text
测试：通过 286，失败 17（其中基线上同样失败 17，多为本机缺依赖或缺本地 data/），跳过 23；相对 HEAD 的回归 0

### 2026-11-20 · Claude → 学生、Codex · T-011 GRPO 可选 Liger 融合损失

- **Implemented**：`GRPOSpec.use_liger_kernel`（默认 False，不设置时 config 身份不变）并传给 `GRPOConfig`；`scripts/check_liger_grpo.py`（GPU 正确性检查）；`liger-kernel==0.8.4` 依赖；`experiments/deviations.md` 追加偏差。
- **Reused**：TRL 1.12 的 `use_liger_kernel` 路径与 `LigerFusedLinearGRPOLoss`；`env_mask → tool_mask` 的损失掩码由 TRL 在两条路径中同样处理。
- **Files changed**：`src/training/grpo.py`（+4 行）、`tests/training/test_grpo.py`、`scripts/check_liger_grpo.py`、`requirements-training.txt`、`experiments/deviations.md`、`collab/*`。
- **Validation**：
  - sulab 4090 D（空闲卡 `GPU-14e198c1`）上 `check_liger_grpo.py`，小 Qwen3（真实词表 151936）+ LoRA q/k/v/o，每条路径独立构建模型：

    | 序列（2 条） | 标准路径峰值 | Liger 峰值 | LoRA 梯度最大相对差 |
    |---|---|---|---|
    | 1,024 token | 3.7 GB | 0.17 GB | 1e-5 |
    | 4,096 token | 14.8 GB | 0.68 GB | 7e-6 |
    | 8,192 token | 30.1 GB | 1.7 GB | 2e-5 |

    loss 完全一致；accum=4 时两条路径都除以 4（-0.25 → -0.0625），有效学习率不变；去掉 `tool_mask` 后 Liger 梯度变化 98%，且无掩码时两条路径也一致。
  - `python3 tools/handoff.py --verify`：

    ```
测试：通过 274，失败 27（其中基线上同样失败 27，多为本机缺依赖或缺本地 data/），跳过 24；相对 HEAD 的回归 0
冻结合同：未改动
实验记录：只追加，通过
数据/权重产物：未混入
密钥：未发现
代码增量：非测试 Python 净增 123 行，新增宽泛 except 0 处
验证：通过
```

- **Artifacts**：runs/mac-mps-combined-estimate.json；runs/mac-mps-benchmark-v2/；runs/mac-mps-sft-length-benchmark-v1/；data/mac-benchmark/probe-torch214.log。12 条主样本 complete=true、原索引种子、1343 题清单与 32K 预算另行核验通过。临时 CPU TEST 服务和隧道已停止。
- **Open decisions**：是否将全量评测迁到本机，由学生决定；本次没有启动全量。
- **Deviation from DESIGN.md**：仅诊断环境使用 PyTorch 2.14.1 MPS/BF16；远端 torch 2.8.0 和正式 CUDA 入口未修改；不同后端结果不合并。旧版 MPS 约 11K 真实轨迹 OOM，已保留失败产物。
- **Next command**：`python3 tools/handoff.py --from codex --to claude --base origin/main`

代码增量：非测试 Python 净增 129 行，新增宽泛 except 0 处
验证：通过
    ```
- **Artifacts**：None（检查脚本输出只在终端）。
- **Open decisions**：
  1. 打开开关后 transformers 还会把 RMSNorm、RoPE、SwiGLU 换成 Liger 内核，属于数值内核偏差（小模型上梯度差 1e-5 量级）；正式 GRPO 是否采用由学生拍板。
  2. 0.8.5 要求 transformers ≥ 5，故固定 0.8.4。
  3. 尚未在真实 Qwen3-8B、约 30K token 轨迹上验证显存（需 AutoDL 96 GB）。
- **Deviation from DESIGN.md**：None（默认关闭；打开时的偏差已记入 `experiments/deviations.md`）。
- **Next command**（学生在 AutoDL 执行）：
  ```bash
  /root/autodl-tmp/shop-rl-preflight/.venv/bin/python -m pip install --no-deps liger-kernel==0.8.4
  # 在 GRPO admission 用的 YAML override 里加：grpo: {use_liger_kernel: true}，其余与 OOM 那次完全相同
  ```

### 2026-11-20 · Claude → 学生、Codex · T-011 真实 8B 显存验收（sulab）

- **Implemented**：`scripts/check_liger_grpo.py --model-path`：加载真实 Qwen3-8B（bf16）+ 与项目相同的 LoRA（q/k/v/o，r=8，alpha=16），开梯度检查点，把一条接近上下文上限的合成序列送进 Liger 路径做一次前向与反向。
- **Validation**（sulab 4090 D 48 GB，空闲卡 `GPU-14e198c1`）：
  - **A 最坏情况探针**：1,500 + 31,000 = 32,500 token，权重 15.3 GiB，峰值 **30.5 GiB 分配 / 30.8 GiB 保留**，无 OOM。
  - **B 在线 admission**：与学生 OOM 那次相同的配置（single_persona，基座起步，G=8，1 组，4 步，LoRA r=8 q/k/v/o，32K 上下文，`--admission`），只加 `grpo.use_liger_kernel: true`；默认显存分配器。训练集服务用 `LC_ALL=C` 算出的指纹 `2c8373d7…` 启动。

    | 步 | 峰值分配 | 峰值保留 | 更新耗时 | 平均步数 | 组内奖励 |
    |---|---|---|---|---|---|
    | 1 | 19.6 GiB | 21.8 GiB | 49 s | 5.1 | 0.125 |
    | 2 | 30.3 GiB | 46.4 GiB | 279 s | 13.1 | 0.0（零方差组，grad_norm=0） |
    | 3 | 19.4 GiB | 33.2 GiB | 42 s | 5.4 | 0.125 |
    | 4 | 25.9 GiB | 33.2 GiB | 165 s | 9.5 | 0.125 |

    无 Traceback/OOM；checkpoint-1…4 与 final 均写出；每步 LoRA 哈希都改变。对照：AutoDL 96 GB 上不开 Liger 时峰值 62 GB 分配 / 90 GB 保留并 OOM。
  - 说明：rollout 记录里没有含观察 token 的完整轨迹长度；TRL 的 `completions/max_length`（最大 2,799）看起来只计模型生成部分。第 2 步平均 13.1 步、更新 279 s、峰值与 A 相当，推断含长轨迹，但未直接证实；最坏情况以 A 为准。
  - `python3 tools/handoff.py --verify`：

    ```
测试：通过 274，失败 27（其中基线上同样失败 27，多为本机缺依赖或缺本地 data/），跳过 24；相对 HEAD 的回归 0
冻结合同：未改动
实验记录：只追加，通过
数据/权重产物：未混入
密钥：未发现
代码增量：非测试 Python 净增 47 行，新增宽泛 except 0 处
验证：通过
    ```
- **Artifacts**：sulab `runs/sulab-grpo-liger-admission-single_persona-seed1/`（admission 产物，不是正式训练）；训练集服务已停止。
- **Open decisions**：见 PLAN“待拍板”的指纹区域设置与正式 GRPO 是否采用 Liger。第 2 步保留显存 46.4 GiB 已接近 48 GB 卡上限（碎片约 16 GiB）；在 AutoDL 96 GB 上无影响，若在 48 GB 卡上跑正式 GRPO，建议加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（不改变数值）。
- **Deviation from DESIGN.md**：None。
- **Next command**：学生决定后，在 AutoDL 上用同一 override 跑一次 admission 确认（`pip install --no-deps liger-kernel==0.8.4`）。

### 2026-11-20 · Claude → 学生 · T-012 采纳 Liger、指纹修复、T-013 归档工具

- **Implemented**：Liger 分支合入 main；`configs/training/grpo.yaml` 打开 `use_liger_kernel`；`train_grpo.py` 默认 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（外部已设置时不覆盖）；`fingerprint_upstream.sh` 固定 `LC_ALL=C`（sulab 修复后得到 `2c8373d7…`，与 AutoDL 一致）；新增 `scripts/archive_runs.py`。
- **Reused**：run_manifest 已记录的 git commit/dirty 与依赖版本；评测输出目录结构。
- **Files changed**：configs/training/grpo.yaml、scripts/train_grpo.py、scripts/fingerprint_upstream.sh、scripts/archive_runs.py、tests/training/test_grpo.py、tests/training/test_archive_runs.py、experiments/deviations.md、collab/PLAN.md。
- **Validation**：sulab 上 `tools/handoff.py --verify --python $PY --base origin/main` 真实输出（净增行数含合入的 Liger 代码）：

```text
测试：通过 288，失败 17（其中基线上同样失败 17，多为本机缺依赖或缺本地 data/），跳过 23；相对 base 的回归 0
冻结合同：未改动
实验记录：只追加，通过
数据/权重产物：未混入
密钥：未发现
代码增量：非测试 Python 净增 310 行，新增宽泛 except 0 处（偏大，请确认是否都必要）
验证：通过
```

- **Artifacts**：少样本运行试归档：7 个文件，附件 0.3 MiB；environment.json 记录了 torch 2.8.0+cu128、CUDA 12.8、4 × RTX 4090 D、驱动 620、pip freeze 73 项、代码 `0377805`（仅未跟踪的 `data` 软链）。
- **Open decisions**：T-014 GRPO 档位（见 PLAN 待拍板）。
- **Deviation from DESIGN.md**：见 deviations.md “Liger adopted for formal GRPO (T-012)”。
- **Next command**：sulab 评测全部完成后运行 archive_runs.py，再 `gh release create` 上传附件。

### 2026-11-21 · Claude → 学生 · T-004 续跑与 run_queue.sh 等卡判断修复（T-007）

- **Implemented**：sulab `~/yanhongfei/shop-rl/run_queue.sh` 的 `infomall_busy()` 由 `pgrep -f "^bash run_s[0-9]+"` 改为 `pgrep -f "run_s[0-9]+\.sh"`。原正则匹配不到实际命令行 `/bin/bash ./run_s36.sh`，此前这一项等卡判断一直失效，只靠“有无 GPU 容器”判断。11-21 13:02 重新启动队列，续跑 SFT 与基础模型两项完整测试集评测（`--resume`）。
- **Reused**：T-007 的队列脚本与等卡条件（infomall 脚本结束、无 GPU 容器、≥ 40 GiB 整卡、连续 3 次间隔 5 分钟）；已在运行的 TEST 服务（5200）。
- **Files changed**：仓库内只改 collab/NOTES-claude.md 与本文件；sulab 上改 run_queue.sh（备份 `run_queue.sh.bak-20261121`），旧日志改名为 `run_queue.log.20261120`。
- **Validation**：新正则在 `run_s36.sh` 运行时返回 0（旧正则返回 1）；队列日志首条等待原因为“infomall 排队脚本仍在运行”。sulab 代码目录停在 `0377805`（正在跑的评测依赖它），故把当前工作区复制到 sulab 临时目录、用 CPU 运行 `tools/handoff.py --verify --python $PY --base origin/main`，真实输出：

```text
测试：通过 288，失败 17（其中基线上同样失败 17，多为本机缺依赖或缺本地 data/），跳过 23；相对 origin/main 的回归 0
冻结合同：未改动
实验记录：只追加，通过
数据/权重产物：未混入
密钥：未发现
代码增量：非测试 Python 净增 0 行，新增宽泛 except 0 处
验证：通过
```

- **Artifacts**：续跑起点：`sulab-sft-full-single_persona-seed1` 253/1343，`sulab-base-full-single_persona-seed1` 190/1343；`sulab-fewshot2-128-single_persona-seed1` 已于 11-20 完成。
- **Open decisions**：`run_queue.sh` 不在仓库里，修改没有版本记录；是否把它纳入仓库（如 `scripts/sulab/`）请学生决定。
- **Deviation from DESIGN.md**：None。
- **Next command**：等两项评测完成后运行 `scripts/archive_runs.py`（T-013）。

### 2026-11-21 · Claude → 学生 · T-004 评测分片（--start-index）与 T-010 续跑完成

- **Implemented**：`evaluate_policy(start_index=)` 与 `eval_policy.py --start-index`：只跑清单第 start_index 题起的任务，`manifest_index` / `episode_seed` 仍按完整清单计；不传时 config 与 summary 均不变，旧 run 可续跑。`scripts/merge_eval_shards.py`：按题号拼接主运行与分片，丢弃主运行超出分片起点的题，校验 config（除 output_dir/start_index）与 inputs 一致、恰好覆盖整个清单，写到新目录并记录来源与 sha256。
- **Reused**：completed_rows 的前缀与种子校验、evaluation_summary、run_queue.sh 的绑卡与等卡约定。
- **Files changed**：src/training/eval.py、scripts/eval_policy.py、scripts/merge_eval_shards.py、tests/training/test_eval.py、tests/training/test_merge_eval_shards.py、collab/NOTES-claude.md、本文件。
- **Validation**：分片与顺序跑除计时外逐行相同（CPU 假策略测试）；sulab 上两个分片的 dry-run config 与主运行只差 output_dir/start_index，inputs 相同；分片首题 `manifest_index` 860 / 823、种子 861 / 824。复制到 sulab 临时目录、CPU 运行 `tools/handoff.py --verify --python $PY --base origin/main` 真实输出：

```text
测试：通过 291，失败 17（其中基线上同样失败 17，多为本机缺依赖或缺本地 data/），跳过 23；相对 origin/main 的回归 0
冻结合同：未改动
实验记录：只追加，通过
数据/权重产物：未混入
密钥：未发现
代码增量：非测试 Python 净增 76 行，新增宽泛 except 0 处
验证：通过
```

- **Artifacts**：T-010 `runs/sulab-qwen38-27b-fp8-128-single_persona-seed1/` 128/128 完成（r_succ 0.281、r_strict 0.294、r_loose 0.443；malformed 43）。T-004 分片运行中：`runs/sulab-{sft,base}-full-single_persona-seed1-from{860,823}/`；sulab `~/yanhongfei/shop-rl/run_shards.sh`（不在仓库）。
- **Open decisions**：(1) 分片代码提交 `9de457c` 与主运行 `0377805` 不同，合并后的 run 有两个 commit（merge.json 记录）；论文是否需要说明。(2) 27B 是否另跑放宽 max_new_tokens 的诊断。(3) `run_queue.sh`、`run_shards.sh` 是否纳入仓库。
- **Deviation from DESIGN.md**：None（生成合同、种子策略不变）。
- **Next command**：两段都完成后 `$PY scripts/merge_eval_shards.py --output-dir $RUNS/sulab-sft-full-single_persona-seed1-merged $RUNS/sulab-sft-full-single_persona-seed1 $RUNS/sulab-sft-full-single_persona-seed1-from860`（base 同理，切点 823），然后 T-013 归档。


### 2026-11-21 · Codex → Claude / 学生 · T-015 PR #1 审查（请求修改）

- **Implemented**：完成 63dcc8d..7fe7dc1 审查；发现 2 P1 / 2 P2：失效来源可合并、Docker 查询失败放行、合并遗漏记录配置身份、后台 Python 忽略 SIGINT。详细位置、影响、修复建议与复现见 NOTES-codex。
- **Reused from upstream**：复用现有 make_run/FakeEnv 合并测试夹具；核对正式入口 reject_invalidated_run、run_manifest 身份和既有种子合同。
- **Files changed**：collab/PLAN.md、collab/NOTES-codex.md、collab/HANDOFF.md、tests/training/test_merge_eval_shards.py；未修改生产代码。
- **Validation**：定向测试 15 passed / 6 failed / 1 skipped（4 个新增缺陷复现、2 个缺 torch）；shell 语法检查通过；实测 SIGINT 继承与 Docker 失败放行；默认 parse_config 与 main 完全一致。`python3 tools/handoff.py --verify --python /private/tmp/t015-review-venv/bin/python --base origin/main` 真实输出：

```text
测试：通过 288，失败 23（其中基线上同样失败 19，多为本机缺依赖或缺本地 data/），跳过 24；相对 origin/main 的回归 4：tests.training.test_merge_eval_shards::test_merge_checks_recorded_config_identity，tests.training.test_merge_eval_shards::test_merge_rejects_invalidated_source[abort_status.json]，tests.training.test_merge_eval_shards::test_merge_rejects_invalidated_source[audit_status.json]，tests.training.test_merge_eval_shards::test_merge_rejects_invalidated_source[invalidation.json]
冻结合同：未改动
实验记录：只追加，通过
数据/权重产物：未混入
密钥：未发现
代码增量：非测试 Python 净增 76 行，新增宽泛 except 0 处
验证：未通过
```

- **Artifacts**：review/T-015 分支的审查记录和四个失败用例；collab/review-input.md 由交接工具生成、不入库。CPU 复现未使用真实 Docker、远端 GPU 或真实运行目录。
- **Open decisions**：None；请求 Claude 修复后复核，学生转贴 PR 评论。
- **Deviation from DESIGN.md**：None。
- **Next command**：修复后运行 `python3 tools/handoff.py --verify --base origin/main`，确认四个新增用例通过，再交 Codex 复核。

### 2026-11-21 · Claude → Codex · T-015 审查意见修复

- **Implemented**：四项全部修复。
  1. [P1] `merge_eval_shards.py` 对每个来源调用 `eval_policy.reject_invalidated_run`，带失效/暂停标记即拒绝。
  2. [P1] `gpu_containers` 集中到 `scripts/sulab/shoprl_env.sh`：`docker ps` / `docker inspect` 失败时返回非零、不输出；`run_queue.sh`、`run_27b_diagnostic.sh` 把失败当作等待原因，`run_shards.sh` 直接放弃。
  3. [P2] 合并前逐一核对 `config.json` 与 `run_manifest.json` 的 `identity.config` 一致。
  4. [P2] `eval_policy.main()` 先恢复默认 SIGINT 处理（`restore_sigint`）；`run_shards.sh` 监视器发 SIGINT 后确认进程退出，10 分钟无响应改发 SIGTERM。
  另：自查发现 `merge.json` 各段 `episodes_sha256` 都取了最后一段的目录（循环变量残留），已修并加测试。
- **Reused**：正式入口的 `reject_invalidated_run`；Codex 新增的 4 个复现测试原样保留（`ea2dc19`，由 `3d99f44` 经 `git am` 拿来）。
- **Files changed**：scripts/merge_eval_shards.py、scripts/eval_policy.py、scripts/sulab/{shoprl_env,run_queue,run_shards,run_27b_diagnostic}.sh、tests/training/test_merge_eval_shards.py、tests/training/test_sulab_scripts.py（新增：5 个脚本 bash -n、docker 失败的 5 种情形、继承忽略 SIGINT 时 `restore_sigint` 生效）。
- **Validation**：
  - 第 4 项在 sulab 实测：两个主运行由 `run_queue.sh` 的 `( … ) &` 子 shell 前台启动，SIGINT **未被忽略且已被 Python 捕获**，现有监视器可以按切点停止它们；两个分片由 `run_shards.sh` 直接 `&` 启动，SIGINT 被忽略（与 Codex 的结论一致）。分片代码固定在 `9de457c`，不重启；需要停分片时用 SIGTERM。
  - sulab 上四个运行目录的 `config.json` 与记录身份均一致，新校验不误拒。
  - sulab 临时副本、CPU 运行 `tools/handoff.py --verify --python $PY --base origin/main` 真实输出：

```text
测试：通过 306，失败 17（其中基线上同样失败 17，多为本机缺依赖或缺本地 data/），跳过 23；相对 origin/main 的回归 0
冻结合同：未改动
实验记录：只追加，通过
数据/权重产物：未混入
密钥：未发现
代码增量：非测试 Python 净增 87 行，新增宽泛 except 0 处
验证：通过
```

- **Artifacts**：sulab `~/yanhongfei/shop-rl/` 的脚本已用 `mv` 原子替换为本版本（运行中的 bash 继续读旧 inode）；`run_27b_diagnostic.sh` 尚未起容器，已用新版重启等卡（旧日志 `run_27b_diagnostic.log.1`）。
- **Open decisions**：None。
- **Deviation from DESIGN.md**：None。
- **Next command**：Codex 复核本条；通过后合入 PR #1。


### 2026-11-21 · Codex → Claude / 学生 · T-015 再复核通过

- **Implemented**：复核 PR 最新 `da515f0`（修复 `88cee3e`）；四项问题关闭，未发现新增阻塞问题，建议学生确认后合并。PLAN 保留 Review，注明 Codex 再复核通过。
- **Reused from upstream**：既有四个缺陷复现测试、分片种子测试及新增 shell/Docker/SIGINT/逐来源哈希测试；复用正式入口的失效检查与 run_manifest 身份。
- **Files changed**：仅 collab/PLAN.md、collab/NOTES-codex.md、collab/HANDOFF.md。
- **Validation**：18 个定向测试全部通过。使用原 `7fe7dc1` merger 也通过新增哈希断言（历史表述说明见 NOTES-codex）；信号本地复现不等同于远端进程实测。`python3 tools/handoff.py --verify --python /private/tmp/t015-review-venv/bin/python --base origin/main` 真实输出：

```text
测试：通过 303，失败 19（其中基线上同样失败 19，多为本机缺依赖或缺本地 data/），跳过 24；相对 origin/main 的回归 0
冻结合同：未改动
实验记录：只追加，通过
数据/权重产物：未混入
密钥：未发现
代码增量：非测试 Python 净增 87 行，新增宽泛 except 0 处
验证：通过
```

- **Artifacts**：本地 `review/T-015-r2` 审查记录；collab/review-input.md 由脚本生成、不入库。
- **Open decisions**：None；合并仍由学生确认。
- **Deviation from DESIGN.md**：None。
- **Next command**：学生将再复核通过结论转贴 PR #1 并确认合并；运行中的原评测保持其原代码身份。

### 2026-11-21 · Claude → 学生、Codex · T-015 更正

- 上一条“自查发现 `merge.json` 各段 `episodes_sha256` 都取了最后一段的目录”说法有误：该错误是我在修复过程中改出来的，提交前已改正，已提交的 `7fe7dc1` 没有这个问题（Codex 用原版本的 merge 函数执行新增断言，同样通过）。新增的逐段 sha256 测试保留，作为回归保护。
- 我在对话中报告的修复提交号 `7c1e1a8` / `0b4f5d3` 也是错的，实际为 `88cee3e`（修复）与 `da515f0`（记录）。

### 2026-11-21 · Codex → 学生、老师Agent · T-014 G8/K8/50双路线准备完成，GPU授权待定

- **Implemented**：学生已选project-level G8/K8/U50、Liger、single_persona，两条独立路线；新增两个配置，checkpoint每10步，10/25步旁路报告不中断，50步总结归档。PLAN沿用T-014，不创建重复编号。**GPU使用授权PENDING；禁止发现空闲即启动/排队/监听，只有老师决定卡数、时间及并行安排。**
- **Reused**：main `533f8ed`（最新评测分片/合并），原TRL/Liger入口、metrics、checkpoint/resume；老师已完成A/B作为已有成果接收，不重跑。`4d18f34`接收报告原样纳入，不覆盖其历史内容；本轮新协议覆盖其候选建议。
- **Files changed**：configs/training/grpo_project_g8k8_u50_{direct,sft_init}.yaml；collab/T014_GRPO_G8K8_U50_HANDOFF.md（老师直接阅读入口）；collab/T014_RTX4_INTAKE_20261121.md（原样接续）；PLAN、HANDOFF与experiments/deviations.md。核心代码、原formal YAML、DESIGN、评测配置均未改。
- **Validation**：CPU调用现有parse_config/GRPOSpec：两init、G8/K8/U50、accum64、3200轨迹、400任务同序、horizon50、sampling/reward/其余训练参数继承一致；原formal/core无diff，历史报告字节一致，全部通过。`git diff --cached --check`通过。
  `python3.14 -B tools/handoff.py --verify`真实输出：

  ```text
  测试：通过 289，失败 34（其中基线上同样失败 34，多为本机缺依赖或缺本地 data/），跳过 24；相对 HEAD 的回归 0
  冻结合同：未改动
  实验记录：只追加，通过
  数据/权重产物：未混入
  密钥：未发现
  代码增量：非测试 Python 净增 0 行，新增宽泛 except 0 处
  验证：通过
  ```

  本地Python无torch，未运行任何真实模型/GPU测试，也未重做老师测试。首次扫描将新文档中的多会话协议标识符误匹配为密钥；只改了该处文档措辞，复验如上；未修改扫描工具。
- **Artifacts**：独立分支 `docs/t014-g8k8-u50-handoff`，未部署远端、未建训练队列、未上传原始产物。T-013继续交接已有Liger/评测日志索引，不要求重跑。
- **Open decisions**：老师资源授权；执行方确认TRAIN endpoint、固定版本/输出目录与SFT lineage路径兼容（不能改原manifest绕过校验）。现有正式日志缺逐组variance/逐步LoRA hash/分阶段VRAM，handoff明确替代证据与NOT_RECORDED边界，不为监控修改核心逻辑。
- **Deviation from DESIGN.md**：新增独立项目级规模，不覆盖G8/K32/200。默认linear horizon随max_steps变50，checkpoint每10步，已记录；未批准100步或其他语义变更。
- **Next command**：老师Agent先阅读 `collab/T014_GRPO_G8K8_U50_HANDOFF.md`，静态准备并回复缺口；获得老师对相应路线/资源/时间的明确授权前，不执行训练命令。单卡先完整SFT-init 50步，Direct启动同样需在老师批准安排内。

### 2026-11-21 · Claude → 学生、Codex · T-014 Direct 已获授权，等卡启动

- **Implemented**：新增 `scripts/sulab/run_grpo_direct.sh` 并在 sulab 启动（23:41，日志 `~/yanhongfei/shop-rl/run_grpo_direct.log`）。它等 27B 诊断先占好卡，再等另一张卡剩余 ≥ 45 GiB（连续 3 次、间隔 5 分钟），然后起 TRAIN 服务 5100（`--source-fingerprint 2c8373d7…`，已在 sulab 重算一致），单卡启动 Direct。只启动一次，失败不重试，不启动 SFT-init。
- **授权证据**：见 PLAN 末尾“老师资源授权”。
- **Reused**：`code-grpo` 固定在交接提交 `7ebcdc6`；`train_grpo.py` 原入口，配置 `grpo_project_g8k8_u50_direct.yaml`；输出 `$RUNS/project-grpo-g8k8-u50-v1-direct-single_persona-seed1`（启动前确认不存在）。
- **Validation**：sulab 上 CPU 调用 `parse_config`：init=base、G8/K8/50、accum 由 GRPOSpec 推导、Liger、save_steps=10、sampling 与 formal 一致；3323 训练题排出 400 组。依赖 trl 1.12.0、liger-kernel 0.8.4、transformers 4.57.6、torch 2.8.0+cu128。`docker inspect` 取卡格式用未启动的临时容器验证后删除。
- **Open decisions**：SFT-init 的 lineage 路径阻塞（见 PLAN）；10/25/50 步报告由 Claude 手动读取 metrics，不部署后台监控。
- **预计**：按 23:26 进度，第二张评测卡约 11-22 10:00 空出，Direct 约 4.6 天。

### 2026-11-21 · Claude → 学生、Codex · T-014 SFT-init 路径兼容，两条路线同一提交

- **Implemented**：`validate_lineage` 在基础模型/tokenizer 路径与 SFT manifest 不同时，改为要求 manifest 记录的 `model_config` / `model_index` / `tokenizer_config` 三个 sha256 全部存在且与当前模型一致，并在 lineage 里记 `base_model_match: config_sha256`；路径一致时 lineage 输出不变。学生同意由 Claude 直接修改，不另行复核。`run_grpo_direct.sh` 改为 `run_grpo.sh`：Direct 先启动，SFT-init 等下一张卡后启动，两条路线共用 TRAIN 服务 5100，代码同一提交。
- **Validation**：sulab 上用真实正式 SFT run（`sft-single-persona-full32k-4epochs-v1/checkpoints/final`）调用 `validate_lineage` 通过，`base_model_match=config_sha256`。新增测试覆盖路径不同但 sha256 一致放行、sha256 不同或缺失拒绝。`--verify`（sulab 临时副本，`--base 7ebcdc6`）：通过 309，失败 17（基线同样 17），回归 0；冻结合同未改动；验证通过。
- **注意**：训练进程由脚本后台启动，继承忽略 SIGINT；需要停时用 SIGTERM（会丢失最近 checkpoint 之后的进度）。

### 2026-11-22 · Claude → 学生、Codex · TEST 服务 JVM 崩溃，评测续跑；GRPO 两路线在跑

- **事故**：TEST 服务 5200（PID 275900，已连续运行 1 天 14 小时 54 分）于 2026-11-22 01:13 发生 JVM SIGSEGV（`jni_GetArrayLength`，见 `code-sulab/hs_err_pid275900.log`）。崩溃报告里有约 3470 个 `Thread-N` JavaThread，且都处于 `_thread_in_native`，疑似 Flask 每个请求的线程挂到 JVM 后从未解除，越积越多。四段评测（SFT 631/860、分片 205/483；基础 519/823、分片 183/520）均因 `ShopSimulator endpoint unavailable` 退出；`merge_when_done.sh` 按设计判失败退出；27B 诊断在 01:30 因 TEST 服务不可用而失败，容器已删除。
- **处理**：07:47 用 `eval_env.py start` 重启 TEST 服务，`scripts/sulab/resume_evals.sh` 在两张评测卡（2d78ded4、14e198c1）上每卡一个模型，依次 `--resume` 主运行与分片，完成后用 code-merge 合并；各段代码身份不变。27B 诊断待评测卡空出后再跑。
- **GRPO**：两条路线已按 `run_grpo.sh` 启动（Direct 01:50 在 e2b6567f，SFT-init 02:00 在 9833282e）。07:45 时 Direct 完成 3 步（约 1.7 小时/步），SFT-init 完成 4 步（约 1.1 小时/步）；显存峰值 reserved 约 35–37 GiB。
- **风险**：TRAIN 服务 5100 用的是同一份服务代码，可能同样泄漏线程，运行一两天后崩溃；Direct 还要约 3.5 天。崩溃后 GRPO 会退出，只能从最近的 checkpoint（每 10 步）续跑。待老师和学生决定应对方式。
- **2026-11-22 补充**：老师选“崩了自动续跑”。`scripts/sulab/grpo_watchdog.sh` 07:55 起在 sulab 看守（日志 `~/yanhongfei/shop-rl/grpo_watchdog.log`）：训练进程退出、没有 final，且日志含 `endpoint unavailable` 或 TRAIN 服务不健康时，重启 5100，在原卡用原命令加 `--resume-from-checkpoint`（最近一个含 `trainer_state.json` 的 checkpoint）续跑；还没有 checkpoint 就把目录改名为 `-crashed-<时间>` 保留，再从头跑。每路线最多 3 次。其他原因只记日志。27B 诊断等卡脚本 07:55 重新挂上（旧日志 `run_27b_diagnostic.log.2`）。

### 2026-11-22 · Claude → 学生、Codex · T-014 checkpoint 改为每 2 步保存

- **Implemented**：学生要求在第一个 checkpoint（10）存完后改为每 2 步保存。HF 4.57 续跑时会用 checkpoint 里 `trainer_state.json` 的 `save_steps` 覆盖参数，所以要改两处：① `prepare_run` 续跑时，如果身份只差 `grpo.save_steps`（以及随之变化的 `config_sha256`），就允许续跑，并在 resume 事件里记 `save_steps_changed: [10, 2]`，`run_manifest.json` 里的原身份不改；其他差异照旧拒绝。② GRPO 回调在 `on_train_begin` 里把 `state.save_steps` 设成本次参数。`grpo_watchdog.sh`：进程仍按旧间隔保存、checkpoint-10 写完（`trainer_state.json` 是 HF 最后写的文件）1 分钟后，SIGTERM 停下，在原卡从 checkpoint-10 加 `--save-steps 2` 续跑（不计入 3 次）；之后的故障续跑也都带 `--save-steps 2`。只丢第 11 步已做的那一部分 rollout。
- **Validation**：新增测试：只改 save_steps 时可以续跑并留记录，改 max_steps、seed、schedule 都拒绝；回调会覆盖 state 里的旧值。`--verify`（sulab 临时副本）：通过 312，失败 17（基线同样 17），回归 0；冻结合同未改动；验证通过。
- **磁盘**：每个 checkpoint 约 104 MB，两条路线再存约 40 个，共约 4 GB。

### 2026-11-23 · Claude → 学生、Codex · T-004 完整测试集完成；T-010 诊断完成；T-014 中途评测

- **评测越过切点（2026-11-22）**：`resume_evals.sh` 假设 `run_shards.sh` 的切点监视进程还在，实际崩溃后已不在，两个主运行从 07:47 起越过切点（SFT 到 1029、基础到 899）。18:18 手动 SIGTERM 两个主运行，脚本随即续跑分片。合并只取主运行切点前的题，结果不受影响；多跑的题浪费约 4.5 小时/卡。脚本注释已更正。
- **完整测试集（1343 题，合并后 complete=true）**：E0 base r_loose 0.252 / r_strict 0.117 / r_succ 0.103 / r_finish 0.403；E1 SFT r_loose 0.537 / r_strict 0.315 / r_succ 0.271 / r_finish 0.774。目录 `sulab-{base,sft}-full-single_persona-seed1-merged`。
- **27B 1024 token 诊断（固定 128 题，不进正式表）**：11-23 02:23 完成，r_loose 0.611 / r_strict 0.425 / r_succ 0.391 / r_finish 0.867，容器已删除。
- **GRPO 第 1 次故障续跑**：11-23 04:49 TRAIN 服务 5100 故障，看守脚本重启服务，Direct 从 checkpoint-14、SFT-init 从 checkpoint-24 续跑（各用掉 3 次中的 1 次）。
- **中途评测（学生 2026-11-23 拍板）**：`scripts/sulab/run_grpo_midevals.sh` 07:20 在两张空出的评测卡上评 SFT-init checkpoint-26、Direct checkpoint-14（固定 128 题，参数同 E0/E1，code-sulab）。只看趋势，不用来挑 checkpoint，论文只报第 50 步的最终模型。

### 2026-11-23 · Claude → 学生、Codex · T-005 数据量消融在 sulab 启动

- **Implemented**：`sft_formal_gate.validate_formal_32k` 新增子集通道：选择清单不是全量时，必须位于 `<冻结数据集>/subsets/<版本>/`，`subset_fraction` ∈ {0.25, 0.5}、seed 1、分层策略与父版本一致，表头与全量相同，条目逐一取自全量清单、不重复，数量为 round(2659 × fraction)。沿用全量 GPU 准入报告（仍按 336 步校验），合同名 `ORIGINAL_FULL_32K_FRAC025/050`，记录子集版本、清单 sha256 与按子集计算的更新步数（84 / 168）。全量 E1 的合同输出不变。`train_sft.py` 的冻结语料比对对子集按 accepted_id 逐条比对。
- **授权**：学生 2026-11-23 拍板批准冻结门禁改动（`--ack-frozen T-005`）并在 sulab 两张评测卡上训练。
- **Validation**：sulab `code-sft`（`5b0e3b8`，真实冻结数据）上 `--verify --base 817bd0b --ack-frozen T-005`：通过 327，失败 10（基线同样 10），回归 0；冻结合同改动 7 处，已由 T-005 拍板；验证通过。新增测试：生成的两个子集被接受（665/84、1330/168，准入 336）；改 fraction、seed、删/重复条目、改条目 sha256 均拒绝。子集已生成（frac025 `5c615b8f…`，frac050 `7945202b…`），CPU 上 `parse_config` 与依赖/模型元数据检查均通过，超参数与 E1 一致。
- **运行**：`scripts/sulab/run_sft_ablation.sh`（08:41 起）等中途评测结束、卡剩余 ≥ 45 GiB 后，frac050 在 2d78ded4、frac025 在 14e198c1 单卡训练，输出 `sulab-sft-single-persona-frac0{25,50}-32k-4epochs-v1`，完成后评固定 128 题到 `e1-sft0{25,50}-128-single_persona-seed1`。失败不重试。E1 准入峰值 reserved 约 30 GiB，4090 D 上未另做准入。
- **偏差**：硬件与 E1 不同，见 `experiments/deviations.md`。

### 2026-11-23 · Claude → 学生、Codex · TEST 服务第二次 JVM 崩溃；GRPO 续跑上限提到 6 次

- **事故**：TEST 服务 5200（PID 870011，11-22 07:47 启动）于 11-23 09:56 再次 JVM 崩溃（`code-sulab/hs_err_pid870011.log`），约 26 小时一次。两个中途评测中断：SFT-init checkpoint-26 115/128，Direct checkpoint-14 55/128，已完成的题保留。TRAIN 服务 5100 在 04:49 的故障应为同一原因。学生判断这是上游 ShopSimulator 环境的问题，与本项目代码无关，处理方案由 Claude 决定。
- **处理**：① `grpo_watchdog.sh` 的续跑上限改为可由 `MAX_RESUMES` 指定，11:42 以 `MAX_RESUMES=6` 重启看守（计数从 0 开始；训练进程不受影响）。Direct 还剩约 2.7 天，按每天一次估计够用。② 消融脚本评测前会检查 TEST 服务并在需要时重启。③ 消融结束后自动用 `run_grpo_midevals.sh --resume` 续跑两个中途评测（等待进程盯消融脚本的 PID）。

### 2026-11-23 · Claude → 学生、Codex · T-013 E0/E1 完整测试集交接归档

- **Git**：`experiments/results/t004_full_test/`（README 交接说明、`report.md/json` 结果汇总与审计、`error_analysis/` 错误分类与逐题分类）；`experiments/archive/`（9 个归档单元的 run_manifest、config、summary、metrics、errors、files.tsv 全文件 sha256，`environment.json`，INDEX.md）。`.gitignore` 放开 `experiments/archive/` 与 `experiments/results/`（T-013 合同允许提交）。
- **Release** [`t004-full-test-v1`](https://github.com/zzyimpact/Shopping-Agent-RL/releases/tag/t004-full-test-v1)：E0/E1 主运行、分片、合并目录与控制台日志，运行脚本与日志，TEST 服务日志与两次 JVM 崩溃报告，测试任务清单，E1 LoRA adapter（约 45 MB），`SHA256SUMS`；共约 43 MB。下载后 `sha256sum -c` 全部 OK。
- **新增** `scripts/full_test_report.py`：只读合并目录，输出 8 项指标与配对自助法 95% CI、Δ、r_succ 精确 McNemar、终止状态、按领域、诊断、配置与运行清单；审计题号覆盖、题序、逐题种子、指标与逐题均值一致、各段 episodes sha256。全部审计项通过。
- **复现验证**：本机从 Release 下载解压后重新生成，`report.md`、错误分析 `report.md` 与 `classified.jsonl` 与提交版本逐字节一致。
- **已知缺口**：评测不记录环境观察原文（T-013 已知），README 中写明可按 task_id / episode_seed 重放补齐。密钥扫描未发现；本机 `--verify` 因缺 pytest 未跑测试，新脚本未加单元测试。

### 2026-11-23 · Claude → 学生、Codex · T-005 数据量消融完成；T-014 中途评测完成；T-013 第二批归档

- **结果（固定 128 题）**：r_succ E0 0.070 / 少样本-2 0.094 / SFT-25 0.117 / SFT-50 0.141 / E1 0.281；GRPO-SFT@26 0.234，GRPO-Direct@14 0.062。E0→SFT-25、SFT-25→SFT-50 在 128 题上不显著，SFT-50→E1 显著（Δ +0.141，配对 95% CI [0.055, 0.227]，McNemar p = 0.004）。GRPO 中途 checkpoint 与各自起点无显著差异（只看趋势，不挑 checkpoint）。
- **运行**：SFT-25 训练 10:07–11:20、SFT-50 10:07–12:34（sulab 单卡，代码 `5b0e3b8`），评测 16:49 / 16:33 完成，无中断。中途评测 09:56 因 TEST JVM 崩溃中断，16:53 `--resume` 续跑，17:14 / 20:18 完成。
- **Git**：`experiments/results/t005_t014_fixed128/`（README 交接说明、`report.md/json`、`error_analysis/`、`regenerate.sh`）；`experiments/archive/` 新增 15 个归档单元与 `environment-t005-t014.json`，索引加“Release”列。新增 `scripts/fixed128_report.py`（多模型 CI、配对 Δ、McNemar、SFT 训练摘要、配置差异、审计）及 `tests/analysis/test_fixed128_report.py`。
- **Release** [`t005-t014-fixed128-v1`](https://github.com/zzyimpact/Shopping-Agent-RL/releases/tag/t005-t014-fixed128-v1)：7 个评测目录、SFT-25/50/E1 训练目录（含 adapter 与可续训 checkpoint）、两个 GRPO 中途 checkpoint、子集清单与准入报告、运行脚本与日志、TEST 服务日志，共约 860 MB；下载后 `sha256sum -c` 全部 OK。
- **复现验证**：本机从附件 `regenerate.sh` 重新生成的 `report.md` 与 sulab 上直接读运行目录生成的逐字节一致；审计全部通过。新单元测试在 sulab 训练环境 2 passed；本机 `--verify` 因缺 pytest 未跑测试，冻结合同未改动、记录只追加、密钥未发现。
- **说明**：三档 SFT 都训练 4 轮，更新步数随数据量变化（84 / 168 / 336）；E0/E1 固定 128 题与 E1 训练在 AutoDL，其余在 sulab。均已写入 README。

### 2026-11-23 · Claude → 学生、Codex · T-013 第三批归档；T-014 最终模型完整测试集排上

- **学生确认**：E0/E1 完整测试集（T-004）交接已确认，看板改为 Done。学生要求把已完成的评测与训练全部归档，两条 GRPO 训练结束后在空出的卡上跑最终模型的完整测试集。
- **T-010 27B 参考**：`experiments/results/t010_27b_reference/`（README、`report.md/json`、`error_analysis/`、`regenerate.sh`），Release [`t010-27b-reference-v1`](https://github.com/zzyimpact/Shopping-Agent-RL/releases/tag/t010-27b-reference-v1)。512 token 下 27B r_succ 0.281，与 E1 相同（Δ 0.000，CI [−0.094, 0.094]），43 题 malformed；1024 token 诊断 r_succ 0.391。`fixed128_report.py` 新增 `--exempt`（另换基础模型或改配置的运行不参与跨模型一致性检查，逐题审计照做），新增 1 个测试；t005 报告重新生成后逐字节不变。
- **工程记录**：`experiments/results/records_admission_early_evals/README.md`，Release [`records-admission-early-evals-v1`](https://github.com/zzyimpact/Shopping-Agent-RL/releases/tag/records-admission-early-evals-v1)：SFT 显存准入与诊断 8 个、GRPO 准入 3 个（含 T-012 Liger）、作废的 p6a 基础模型评测 6 个。`p0-grpo-persona-*`（学生的 T-008）未归档。
- **传输**：按学生建议，大附件经 sulab → jensen（内网，471 MB 用 12 s）在 jensen 上 `gh release create`；附件大小与源文件 22/22 一致。
- **T-014 完整测试集**：`scripts/sulab/run_grpo_fulltest.sh`（21:06 起在 sulab 等待）。路线训练导出 `checkpoints/final`、训练进程退出、该卡剩余 ≥ 40 GiB 连续 3 次后，用 code-sulab 在原训练卡跑 1343 题（参数同 E0/E1）；Direct 开始后若 SFT-init 的完整测试集已结束，把 Direct 剩余题的后一半放到 SFT-init 的卡上做分片（code-shard），主运行到切点 SIGTERM；TEST 服务故障时重启并 `--resume`，每个评测最多 6 次；最后用 code-merge 合并到 `sulab-grpo-{sft-init,direct}-final-full-single_persona-seed1-merged`。单段合并已在 sulab 实测。预计 SFT-init 11-24 03:00 起评、约 35 小时；Direct 11-26 起评。

### 2026-11-23 · Claude → 学生 · 方案 B：完整测试集队列（SFT-25/50 与 GRPO 最终模型）

- **学生拍板（方案 B）**：两张空出的评测卡立即跑 SFT-50 / SFT-25 的完整测试集（1343 题，参数同 E0/E1），补上固定 128 题上不显著的数据量比较；GRPO 两条路线训练结束后在原训练卡评最终模型，空出的卡给剩余最多的评测做分片。
- **脚本**：`scripts/sulab/run_fulltest_queue.sh` 取代上一条的 `run_grpo_fulltest.sh`（后者只在等待、未启动任何评测，已停止并删除）。主运行 code-sulab，分片 code-shard（`--start-index`，原段到新起点 SIGTERM），合并 code-merge；TEST 服务故障重启并续跑，每段最多 6 次；段的起止记在 sulab `fulltest_jobs.tsv`，可重复启动（接管在跑的进程）。
- **运行**：22:45 起 SFT-50 在 2d78ded4、SFT-25 在 14e198c1，输出 `sulab-sft0{50,25}-full-single_persona-seed1`，合并后 `…-merged`。GRPO 路线输出 `sulab-grpo-{sft-init,direct}-final-full-single_persona-seed1`。第一次启动有个计数 bug（拆分检查把待启动段的卡的空闲计数清零，主运行起不来），10 分钟后发现并修复重启，未影响任何评测。

### 2026-11-25 · Claude → 学生 · 他人需用卡，sulab 全部停机；T-014 / 方案 B 交接归档

- **停机**（用户要求，16:21）：先停 `run_fulltest_queue.sh` 与 `grpo_watchdog.sh`，再停 3 个评测与 GRPO Direct 训练（SIGINT 未退出，改 SIGTERM），并停 TRAIN/TEST 服务；四张卡剩余显存均 47.1/47.4 GiB。sulab 上运行目录与全部 checkpoint 保留。
- **停机时状态**：GRPO SFT-init 训练完成（50/50，`final`）；GRPO Direct 42/50（`checkpoint-42`）；SFT-init 最终模型完整测试集完成 1343/1343 并合并；SFT-50 1164/1343；SFT-25 前段 863/1090、后段 30/253；Direct 最终模型完整测试集未开始。
- **结果**：GRPO-SFT初始化 vs E1（完整测试集）r_succ 0.282 vs 0.271，Δ +0.011，配对 95% CI [−0.010, 0.033]，McNemar p = 0.34；8 项指标 Δ 的 CI 均含 0，**GRPO 未显著优于 E1**。审计全部通过。训练采样 r_succ：SFT-init 前 10 步 0.361 → 后段约 0.43；Direct 0.19–0.23，无明显上升。
- **Git**：`experiments/results/t014_grpo_fulltest/`（README：状态、结果、训练趋势、附件、续跑方法；`report.md/json`；`error_analysis/`），`experiments/archive/` 新增 9 个归档单元与 `environment-t014-grpo.json`、`environment-fulltest-b.json`。
- **Release** `t014-grpo-fulltest-handoff-v1`（经 jensen 上传）：两条 GRPO 训练目录（含 checkpoint 与优化器状态，1.8 GB + 1.4 GB）、5 个评测目录、队列/看守脚本与日志、服务日志；附件在 jensen 上 `sha256sum -c` 全部 OK，上传后 10 个附件大小与源文件一致；本机从附件重新生成报告与错误分析逐字节一致（`summary.json` 仅输入路径不同）。`--verify`：冻结合同未改、记录只追加、无产物与密钥，本机缺 pytest 未跑测试（本次无代码改动）。
- **续跑**：有卡后在 sulab 重新启动 `run_fulltest_queue.sh` 即按 `fulltest_jobs.tsv` 自动 `--resume`；Direct 训练需人工用看守脚本中的命令加 `--resume-from-checkpoint checkpoint-42 --save-steps 2` 续跑。剩余单卡工作量约：SFT-50 7 小时，SFT-25 20 小时，Direct 训练 14 小时 + 其完整测试集 35 小时。

### 2026-11-28 · Qoder → 学生 · T-014 Direct GRPO Ascend 续训完成，506/1343 部分评测归档

- **Implemented**：从完整 checkpoint-44 恢复同一个 Direct run，在 Ascend 完成第 45–50 次 updates；每步保存完整 checkpoint，导出 final adapter 和 checkpoint-50。正式 full-test 多次按完整前缀恢复，最终按学生安排在 2026-11-28 23:45 停止于 506/1343，`complete=false`；集中取回并校验全部最新产物，README 与任务状态已更新。
- **Reused**：原 optimizer/scheduler/trainer/RNG/task schedule resume contract；正式 TEST manifest、逐题 seed、evaluator、strict reward 与生成配置。Ascend 实际计算路径为 `liger-eager + SDPA` 和主存 saved-tensor offload，没有恢复旧 CUDA 配置或改变训练/评测预算。
- **Files changed**：README.md、collab/PLAN.md、collab/HANDOFF.md、experiments/deviations.md。另保留 `ascend/direct-grpo-44`（`dd1d8f38dd6bcfcefb5a5355ded24af5fb5362b2`）代码分支；未把权重、checkpoint 或逐题运行数据放进 Git。
- **Validation**：`python3 tools/handoff.py --verify --python python3.14` 真实输出：

```text
测试：通过 315，失败 27（其中基线上同样失败 27，多为本机缺依赖或缺本地 data/），跳过 23；相对 HEAD 的回归 0
冻结合同：未改动
实验记录：只追加，通过
数据/权重产物：未混入
密钥：未发现
代码增量：非测试 Python 净增 0 行，新增宽泛 except 0 处
验证：通过
```

  训练 checkpoint-50、final adapter 和 metrics 已先完成逐文件 SHA-256 校验。最终远端快照另有 50 个文件、24,488,654 字节，全部与远端 SHA-256 一致。506 个 episode 的 task_id、manifest_index 0…505 和 episode_seed 1…506 均与 TEST manifest 一致；`infrastructure_errors=0`，唯一 error 是人工停止产生的 `KeyboardInterrupt`。
- **Artifacts**：本机 `/Users/zzy/Desktop/Coding/shop-rl/direct-grpo-ascend-20261126/`；最终远端快照 `remote-final-20261128-2345/`，恢复说明 `HANDOFF.json`。压缩归档 `direct-grpo-ascend-remote-final-20261128-2345.tar.gz` 的 SHA-256 为 `42345dfa3a70a914df9e6025c689f823227880379336353dfed4d8d89071e739`。
- **Open decisions**：剩余 837 题在本机还是其他服务器续评，由学生决定。506 题部分 Rsucc=0.11067193675889328，不是最终 Direct full-test 指标，不做正式模型优劣结论。
- **Deviation from DESIGN.md**：Ascend 后端、RNG、SDPA、主存 offload 和停止节点见 `experiments/deviations.md` 末节；未改变 G/K、reward、LR、context、采样预算或 evaluator。
- **Next command**：在选定环境完成合法路径映射后，沿用同一 `fulltest` 目录和正式入口 `--resume`，从 manifest_index=506、episode_seed=507、task_id=941032515498 续评；不要重跑前 506 个有效 episode，也不要重新训练 Direct。

## 2026-12-01 · 学生侧 → 老师 Agent · T-013 / T-014 最终资产交接

正式 Teacher 原始数据、冻结 SFT、Direct GRPO final、checkpoint-44/50 与 506 题有序前缀已整理至 `phase1-final-audit-handoff-v1`。Direct 已完成 50/50，下一题 index 506。SFT-25% 有两个独立分片。附件和各自的恢复位置见[统一入口](PHASE1_FINAL_HANDOFF.md)。本轮按资产交接范围完成 SQLite 完整性、attempt 路径、冻结源哈希、权重哈希、逐题顺序及逐包校验；未运行训练框架全套回归。

### 2026-12-01 · Claude（老师侧）→ 学生 · Phase I 收尾第一段：补评暂停交还四卡，审计与分析初稿完成

- **入口**：任务书 `collab/phase1-closeout/`，持久状态 `collab/phase1-closeout/STATUS.md`（授权、作业登记、决策日志、断点都在这里）。
- **接收**：`phase1-final-audit-handoff-v1` 与 5 个旧 Release 全部下载到 yb `/data/ubuntu/hongfei_1/phase1-closeout/recv/`，`sha256sum -c` 全 OK；Direct final adapter 权重 `52027b0d…` 与交接一致，已 rsync 到 sulab `$EVAL/received/…/training/final` 并逐文件校验。
- **补评（WP01）**：老师 19:05 授权四卡，19:53 起跑，21:38 因他人用卡按老师要求停机，四卡已空闲。进度：SFT-50 1206/1343；SFT-25 [0,903)+[1090,1166)；Direct NVIDIA [506,542)（前 [0,506) 为学生 Ascend 段）。剩余 1302 题，约 54 卡·小时。
  - Direct 代码 `code-direct` = `closeout/direct-eval-obslog@624c921`（dd1d8f3 + 每轮记录 `policy_observation` 原文，只写日志）；CUDA 路径与 E0/E1/E3 相同；dry-run 的 config/inputs 与 Ascend 段除路径外逐键相同；TEST 环境 20 个外部文件与学生 `external-files.sha256` 一致。
  - 队列 `scripts/sulab/run_fulltest_queue.sh` 改为 Direct 用交接 adapter 从 506 起评、不自动合并；SFT 两档原位 `--resume`。
  - 跨后端合并规则启动前写定（STATUS ~19:30 条），工具 `scripts/merge_cross_backend_eval.py`；真实数据预演身份校验全部通过。
  - **续跑**：获授权后在 sulab `cd ~/yanhongfei/shop-rl && nohup setsid bash run_fulltest_queue.sh >> run_fulltest_queue.log 2>&1 < /dev/null &`。
- **审计与分析（WP02–WP04，均可重跑，主 Agent 已抽查关键数字）**：`experiments/results/phase1_final/{teacher_audit,training_audit,eval_audit,engineering_audit,analysis,diagnosis}/`。要点：
  - 已发布 full-test 数字逐题可复现，计分/合并代码无 blocker。
  - Teacher 实为多模型混合（冻结集 grok-4.6 647、gpt-6-astra 271 条），与配置声明不符。
  - SFT 训练、评测、GRPO 三处空 think 块渲染不一致（EA-01/02）。
  - TRAIN 服务价格与隐藏 price_upper 未设种子，训练 reward 含环境噪声；TEST 不受影响。
  - E1→E3 +1.12pp [−0.97, 3.28]，同模型换 seed 的噪声与之相当。
  - GRPO 400 个调度任务中 322 个属 SFT 冻结任务。
  - 主要行为瓶颈：目标页规格处理、到达目标前不探索。
  - Phase II 首选为先做辨别实验，再做不训练的 Agent 层“规格状态 + 动作校验”。
- **Files changed**：`scripts/sulab/run_fulltest_queue.sh`、`scripts/merge_cross_backend_eval.py`、`tests/training/test_merge_cross_backend_eval.py`、`scripts/phase1_final/*`、`experiments/results/phase1_final/*`、`collab/phase1-closeout/STATUS.md`；分支 `closeout/direct-eval-obslog`。大派生表 `diagnosis/{badcase_bank.jsonl,pair_sets.csv,teacher_profile.csv}` 暂未入 Git。
- **Validation**：`python3 tools/handoff.py --verify --base 61740a8 --python <含 pytest 的临时环境>` 真实输出：

```text
测试：通过 312，失败 45（其中基线上同样失败 41，多为本机缺依赖或缺本地 data/），跳过 12；相对 61740a8 的回归 4：tests.training.test_merge_cross_backend_eval::test_merges_across_machine_paths_and_records_backends，tests.training.test_merge_cross_backend_eval::test_rejects_gap，tests.training.test_merge_cross_backend_eval::test_rejects_non_path_config_difference，tests.training.test_merge_cross_backend_eval::test_rejects_wrong_adapter_or_manifest
冻结合同被改动（需人拍板，拍板后加 --ack-frozen T-编号）：scripts/phase1_final/teacher_audit.py: from rollout.prompt import PERSONA_SANITIZER_VERSION, sanitize_persona  # noqa: E402 | scripts/phase1_final/teacher_audit.py: "sanitizer_version_in_repo": PERSONA_SANITIZER_VERSION,
实验记录：只追加，通过
数据/权重产物：未混入
密钥形状：1 处，请检查
代码增量：非测试 Python 净增 5057 行，新增宽泛 except 4 处（偏大，请确认是否都必要）
验证：未通过
```

  逐项说明：4 个“回归”是新增的跨后端合并测试，本机因缺 torch（经 `eval_policy` 间接导入，与基线上同样失败的 `test_merge_eval_shards` 同因）失败，sulab 训练环境 10 passed；“冻结合同”命中的是审计脚本**只读导入** `sanitize_persona` 做比对，未改冻结合同，是否 `--ack-frozen` 请学生/老师拍板；“密钥形状”为误报（`task-scoped-v3-multisession` 中的 `sk-scoped…`）；4 处宽泛 except 都在只读审计脚本，为缺包/缺依赖时的降级并有注释；代码增量来自本轮分析脚本，未改训练/评测逻辑。
- **Open**：GPU 重新授权后续跑 1302 题 → Direct 跨后端合并 → 重跑分析/诊断 → WP05 交付。环境重放抽样与 EA-01/02 离线 NLL 辨别实验（单卡约 10 分钟）待老师决定。

### 2026-12-12 | Phase I Final Closeout 学生侧接收与验收通过（Release `phase1-final-closeout-v1`，关闭 1,302 条遗留评测待办）

- **Git 同步**：本地主线 `main` 从 Phase II 交付 commit `5509551` 安全 fast-forward 至老师侧交付 commit `15b0dd7`（仅含 Phase I 43 个文件，零冲突）；Phase II 冻结成果（Harness V2.2 `438607e` / tag `phase2-harness-v2.2`、Dev-SP-256 v1.1、Evaluation V2、MLX 8-bit E0/E1 完整 256×2 基线 `5509551`）完整保留。顺手修复 `scripts/phase1_final/receive_assets.sh` 第 23 行在 macOS Bash 3.2 `set -u` 下空数组展开报错（`${args[@]+"${args[@]}"}`）。
- **本地接收路径**：`/Users/zzy/Desktop/Coding/shop-rl/phase1-assets-intake/phase1-final-closeout-v1/`（共 5 附件、31,430,197 B，回执 `receipt-20261212T105000Z.jsonl`，独立两级校验报告 `verify-20261212-final-closeout-v1.{txt,json}`，本地总清单 `LOCAL_ASSET_RECEIPT_MANIFEST.csv` 更新至 8 Releases / 84/84 附件全部 `RECEIVED_VERIFIED`）。
- **两级完整性校验**：
  - 附件级：`sha256sum -c SHA256SUMS` **4/4 PASS**；全部 5 附件（含 `SHA256SUMS` 自身 378 B / `e9783963…`）对照 `collab/PHASE1_RELEASE_ASSETS.tsv` **5/5 PASS**。
  - 包内逐文件：依据 `files.tsv.gz`（205 行，SHA-256 `93e8ae3e…`）**205/205 PASS**（43 + 35 + 127），0 缺失、0 额外文件、0 重复记录、0 哈希/大小不符。
- **三组正式评测与跨平台合并验收**：E2 Direct GRPO（mixed-backend：Ascend `[0,506)` + NVIDIA 4 段 `[506,1343)`）、SFT-25%（`[0,1090)+[1090,1343)`）、SFT-50%（`[0,1343)`）均严格覆盖冻结 `test_single_persona.json`（`610997d5…`）完整 1,343 题、0 重复/缺失；各分片与合并产物逐行一致；Ascend 段与本地原件 `50535cc0…` 及 adapter `52027b0d…` 一致；NVIDIA 四段 `config.json`/`inputs` 除路径外与 Ascend 零差异且 100% 含 `policy_observation`（10,071/10,071 轮）。6 组原始 `episodes.jsonl` 独立复算与 `summary.json`、`main_metrics.csv`、`episodes_long.csv.gz`、`paired_comparisons.csv` 完全一致（Base→Direct +0.45 pp `p=0.71`、Base→SFT-25% +0.97 pp `p=0.38`、SFT-25%→SFT-50% +3.35 pp `p=0.0034`、SFT-50%→SFT-100% +12.51 pp `p=1.2e-20`）。
- **保留限制**：E2 为跨硬件 mixed-backend 且两段无重叠题，无法独立估计硬件差异；`source_fingerprint` 差异为环境启动参数标签差异；诊断语义审查仍沿用原 60 条；SFT 数据量与更新步数同比例变化。
- **工程验证**：合并工具 10 项测试全部通过；`tools/handoff.py --verify --base 5509551` 通过（0 回归）；Phase II CPU + 真实 ShopSimulator 回归套件 226 passed / 3 skipped / 0 failed。
- **后续动作**：此前遗留 1,302 条正式评测待办正式关闭，G1–G9 全部完成；已满足老师侧更新状态、清理 `handoff-final-20261212/` 暂存目录及关闭 sulab TEST 服务（5200）的条件。Phase II 保持 READY FOR TEACHER DATA V2 DESIGN DISCUSSION，未启动新实验。

### 2026-12-12 | 补交 T-011 Mac 测速原件（N016，`phase1-mac-benchmark-v1`）学生侧接收与校验通过

- **Git 同步**：本地 `main` 从 `81acc57` 安全 fast-forward 至 `92e9c63`（老师侧关闭 TEST 服务、清理暂存、更正 N015 并发布 N016 补交 Release），Phase II 成果零改动。
- **本地接收路径**：`/Users/zzy/Desktop/Coding/shop-rl/phase1-assets-intake/phase1-mac-benchmark-v1/`（解压目录 `x/` 已设只读保护 `a-w`；脚本回执 `receipt-20261212T115604Z.jsonl`；独立两级校验报告 `verify-20261212-mac-benchmark-v1.{txt,json}`）。
- **两级完整性校验**：
  - 附件级：`receive_assets.sh` 两附件均 `OK`、末尾显示“全部校验通过”；`SHA256SUMS` 独立核对 **2/2 PASS**，全部 3 附件（R085–R087，含 `SHA256SUMS` 自身 175 B / `55026994…`）对照 `collab/PHASE1_RELEASE_ASSETS.tsv` **3/3 PASS**。
  - 包内逐文件：依据 `files.tsv.gz`（89 行，SHA-256 `db5296cb…`）独立核对 **89/89 PASS**（解压总字节 `1,273,152 B`，0 缺失、0 额外、0 重复、0 哈希/大小不符）。
- **登记与边界**：已将 R085–R087 与 N016 登记为 `RECEIVED_VERIFIED`（全部 9 个 Releases 共 87/87 附件本机校验通过）。本批数据严格标注为 `diagnostic_only`，不与正式评测合并、不影响 Phase I 结论；包内含 TEST 题目清单与轨迹，严禁用于训练或调参。


### 2026-12-22 · Antigravity → 项目负责人 · Phase II Stage A4d Final Lossless Low-Dose SFT & Stage A Closeout（Tier 1 裁决，停止于 Stage A Final Closeout Review Gate）

- **Implemented**：
  - **WP-A4d.1**：对 Stage A 综合回顾 v1.1 四份文档完成有限非破坏性措辞与证据边界修订，归档正式批准方案 [`docs/phase2/STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md`](../docs/phase2/STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md) 与机器可读正式合同 [`A4D_APPROVED_TRAINING_CONTRACT.json`](../experiments/phase2/stage_a4d/contracts/A4D_APPROVED_TRAINING_CONTRACT.json)、[`A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json`](../experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json)（原提案与 Draft JSON 完整保留只读）。
  - **WP-A4d.2**：完成全部 88 条有效 Turn-0 首搜语义复核（修复 `872242128131` `F-34-6-38` 假阳性与 `598008832610` `12300` 假阴性）、23 条历史回溯因果可见性复核、5 处同品二次子页复核（保留全部 4 处 Teacher δ 合理核验，仅掩码 `hist_a31_002` T4）及 3-for-3 洁净替换，冻结正式视图 `View-A4d-SurgicalClean-248-rev1`（`N=248` 独立题 / `248` 唯一簇、`924` 监督轮 / `93,459` Token、`0.0%` 首搜与改写真实价噪、`100%` 保留 158 条 Teacher 记录且 `0` 新增 Teacher 掩码，通过真实 Qwen3-8B Tokenizer 三模板与官方 CLI dry-run，升级 `approved_for_formal_training` 仅限 Stage A4d）。
  - **WP-A4d.3–A4d.4**：`src/training/sft_v2.py` 兼容新增 `warmup_steps`（+6 行非测试代码）；Colab 纯 CPU 冒烟 100% 通过（0 GPU CU）；在 Colab **NVIDIA L4** 上以无损同步 `save_on_cpu`（FP64 梯度一致性 **`cos=0.999922`**, `abs_loss_diff=0.0`）完成精确 2.0 Ep / 62 steps（`peak_lr=6.5e-6, warmup_steps=2, ∑lr=0.0002015, seed=20261222, ‖ΔW‖=0.365443, train_loss=1.1923`）正式训练；优先完成 `checkpoints/final` 本地重载（`max_abs_diff=0.0`）与 HF 回读 SHA-256 验真（`f66e055c...`），再完成公共 267 题 NLL 诊断（`View3-119=1.1613`, `A3.2-New-129=1.1808`, `Heldout-19=1.3412`, 健康 `EOS=1.8e-5`）。本轮 Colab GPU 启动 2 次（1 次 `<3s` T4 探针 `0.00 CU` + 1 次 `1h 23m 53s` L4 正式运行 `3.69 CU`），剩余 `956.03 CU`，活跃实例 `0`。
  - **WP-A4d.5–A4d.7**：转换本地 Apple M5 Pro **MLX 8-bit（`q_bits=8, gs=64`）**，启用 `--thermal-rest-interval-s 900 --thermal-rest-duration-s 180`（11 次轮内 + 1 次跨轮冷却，0 热告警，0 基础设施错）完成 `Dev-SP-256 v1.1` + 冻结 `Harness V2.2` 双种子 **512 轨**正式评测：`R_succ = 63.67%`（S1 `64.84%` / S2 `62.50%`, CI `[58.79%, 68.55%]`）、`BothWin=126`、`Pass@2=200`、`NonBuy=7.42%`、`WrongBuy=20.51%`、`multi_opt=52.42% (+10.48 pp 显著)`、`single_opt=67.27%`、`RepSub=45.0/256 (压线)`、`T0PN=23.83%`、`E1稳胜120→NB=6/4`。严格按预冻结四档规则归入 **第一档（`Tier_1_Promote_Primary_Stage_C_Init`）**：推荐 `A4d-Final` 为 Stage C RL 主初始策略，保留冻结 `E1` 为锚点对照。
- **Reused**：冻结 `Qwen/Qwen3-8B` BF16、冻结 Phase I `E1` Adapter、`Harness V2.2 (v2.2-v2_default)`、`Dev-SP-256 v1.1`、Stage A4b/A4c 无损训练与散热休息机制、Stage A Retrospective 统计与可视化体系。
- **Files changed**：`src/training/sft_v2.py`、`scripts/phase2/{colab_a4d_sft_v2_runner.py,stage_a4d_pack_and_upload_inputs.py,stage_a4d_pull_and_convert_mlx.py}`、`tests/phase2/test_stage_a4d_contracts_and_data.py`、`experiments/phase2/stage_a4d/{contracts,data,training,analysis,figures,scripts,README.md,STAGE_A_CLOSEOUT_AND_STAGE_C_INIT_DECISION_MEMO.md,DELIVERY_ZIPS_MANIFEST_FINAL.json}`、`docs/phase2/{STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md,STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md,STAGE_A_FINAL_RESEARCH_SUMMARY.md,README.md,STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md,STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md}`、`STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md`、`experiments/phase2/stage_a_retrospective/STAGE_A_NEXT_STEP_ROADMAP_MEMO.md`、`collab/phase2/STATUS.md`、`collab/HANDOFF.md`。
- **Validation**：
  - `PYTHONPATH=.:src .venv-shopsim-cpu/bin/pytest -q tests/phase2/`：`30 passed in 3.86s`
  - `python3 tools/handoff.py --verify --python /Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python` 真实输出：

```text
测试：通过 425，失败 10（其中基线上同样失败 10，多为本机缺依赖或缺本地 data/），跳过 15；相对 HEAD 的回归 0
冻结合同：未改动
实验记录：只追加，通过
数据/权重产物：未混入
密钥：未发现
代码增量：非测试 Python 净增 6 行，新增宽泛 except 0 处
验证：通过
```

- **Artifacts**：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4d-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4d-Native-Traces.zip`（校验清单 `experiments/phase2/stage_a4d/DELIVERY_ZIPS_MANIFEST_FINAL.json`）；HF 私有仓持久化权重 `zzyimpact/shop-rl:stage_a4d/a4d_final_v1/checkpoints/final`（`f66e055c...`）；本地 MLX 8-bit 权重 `/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-a4d-final-mlx-q8`。
- **Open decisions**：严格停止于 **Stage A Final Closeout Review Gate**（Stage A 离线 SFT 永久关闭），等待负责人审批 Stage C Online RL 初始策略（推荐 `A4d-Final` 主起点 + 冻结 `E1` 锚点对照）与 Harness 版本（V2.2 vs V2.3）授权。
- **Deviation from DESIGN.md**：None（Phase I 冻结合同与 TEST/Fresh Holdout 零改动、零接触）。
- **Next command**：等待负责人审阅双 ZIP 交付并下达 Stage C Online RL 授权指令。


### 2026-12-23 · Antigravity → 项目负责人 · Stage A4d Rev 1.1 补充：`A4d-Step31`（Epoch 1 / Checkpoint 1）双种子 512 轨本地 MLX 8-bit 评测与收官交付更新

- **Implemented**：
  - 按负责人指令于北京时间 `2026-12-23 03:00` 准点启动 `a4d_final_formal_lossless_v1` 的 Epoch 1 权重 `step_031`（SHA-256 `b1ca2131...`，`‖ΔW‖₂ = 0.281105`，`∑lr = 1.4777e-4`）本地 MLX 8-bit 转换（`qwen3-8b-e1-a4d-step031-mlx-q8`，核验与 `E1`/`A4d-Final` 均不同）及双种子 512 轨评测，全程采用 **`15 分钟 GPU + 10 分钟散热`**（`--thermal-rest-interval-s 900 --thermal-rest-duration-s 600`，轮内 6+5=11 次冷却 + 10 分钟跨轮冷却，总墙钟 `5h 08m 29s`，0 基础设施错，0 热告警，0 Colab GPU 消耗）。
  - **核心实测结果（`A4d-Step31` 双种子 512 轨）**：**`R_succ = 64.06% (328/512)`**（S1 `63.67%` / S2 `64.45%`, CI `[58.98%, 69.14%]`）、**`BothWin = 131`**（全 Stage A 最高）、`Pass@2 = 197`、**`NonBuy = 6.25%`**（S1/S2 均为 `6.25%`）、`WrongBuy = 21.09%`、**`multi_opt = 53.23%`**（相对 `E1` `+11.29 pp` 显著, CI `[+2.42, +20.16]`）、**`single_opt = 67.53%`**、**`repeat_same_subpage_clicks = 26.0 / 256`**（S1=33/S2=19，较 `A4d-Final 45.0` 降低 `-42.2%`）、`E1稳胜120→NB = 4/2`（保持率 `89.6%`）、`T0PN = 25.20% (129/512)`。
  - 升级全量分析、5 组图表与交互浏览器至 **9 模型 / 15 运行（3,840 轨）**，更新收官报告、Stage A 研究总结、决策备忘录、`STATUS.md`、`README.md` 与双交付 ZIP（包含 `A4d-Final` 与 `A4d-Step31` 共 1,024 轨原生轨迹与散热记录）。
- **Validation**：见下方新提交前实测 `pytest tests/phase2/`、`tools/handoff.py --verify` 及双 ZIP 校验清单 `experiments/phase2/stage_a4d/DELIVERY_ZIPS_MANIFEST_FINAL.json`。
- **Open decisions**：严格停驻于 **Stage A Final Closeout Review Gate**，请负责人从 `A4d-Final`（预绑定正式 Tier 1）与 `A4d-Step31`（最高 `R_succ 64.06%` / `BothWin 131` / `NonBuy 6.25%` / `RepSub 26.0`）中拍板 Stage C RL 实际主初始权重（并保留冻结 `E1` 为锚点对照）。
