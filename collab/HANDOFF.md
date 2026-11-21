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

### 2026-11-21 · Codex → 学生、Claude · T-013 / T-014 成果接收与 RTX-4 规模预算

- **Implemented**：仅协调文档。新增 `collab/T014_RTX4_INTAKE_20261121.md`，追加 PLAN 本轮接收合同；在独立 `docs/t014-rtx4-intake-20261121` 分支交付，不改 main 或老师运行队列。
- **Reused**：main `63dcc8d` 的 PLAN/HANDOFF/NOTES、已合入的 T-012 Liger 与 T-013 归档工具；RTX-4 既有 SFT/fixed128/P0 产物；论文附录 D.1 的 200×32×8。接收老师既有 A/B 成果，不重新审计其数值等价性。
- **Files changed**：collab/PLAN.md（只追加）、collab/HANDOFF.md（只追加）、collab/T014_RTX4_INTAKE_20261121.md（新报告）。无核心代码、配置、冻结合同或原始实验文件改动。
- **Validation**：本轮遵照学生“成果接收、不复做已完成实验/测试”的范围，未运行完整 `tools/handoff.py --verify`（它会对当前代码及基线各跑一遍 pytest），不声称全套验证通过。复用了该工具的静态检查函数，并检查预算算术；真实输出：

  ```text
  frozen_edits []
  append_only_edits []
  artifact_files []
  secret_shape_matches 0
  code_growth {'net_lines': 0, 'broad_excepts': 0}
  coordination_append_only PASS
  budget_table_arithmetic PASS (8 scenarios)
  STATIC_CHECKS PASS; full --verify/pytest not run
  ```

  `git diff --cached --check` 通过；既有正文保持不变。没有新增训练/评测/GPU benchmark，远端只读，没有连接 sulab。
- **Artifacts**：本文报告仅包含摘要与交接索引，不上传原始日志、逐轨迹数据、环境文件或 checkpoint。老师原始 A/B 和评测产物按 REPORTED_EXTERNAL / HANDOFF_PENDING 接收；GitHub Releases/Issues 的实时状态因本机 gh 未认证为 UNKNOWN，不能认定没有发布。
- **Open decisions**：保留 Direct 与 SFT-init 两路线，学生选择 K/U 和预算；正式采用 Liger 已于 11-20 决定，不重开。RTX-4 尚未部署 Liger；P0 未合 main，后续观测需考虑 `compute_liger_loss` 路径。当前绝对耗时只有敏感性预算情景，不是已校准 ETA；下一轮用户开卡后只补缺失的目标机多组计时。
- **Deviation from DESIGN.md**：None。K16×50、K8×50/100、K32×50 与 pilot 都是待决候选，没有启用或替换冻结配置，也不取消原200步目标。
- **Next command**：先读报告 F 节，按 T-013/T-014 子项交接已有文件/时间戳/索引；无需 GPU、无需中断运行或重跑实验。当前分支只提交文档，未合并主线。
