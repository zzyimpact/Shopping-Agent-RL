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

### 2026-11-20 · Claude → Codex · T-010 强模型参考（运行中）

- **Implemented**：`src/training/remote_policy.py`（vLLM OpenAI 兼容接口的 policy，接口同 QwenPolicy；上下文预算用服务端 `/tokenize` 计数）；`eval_policy.py` 新增 `--policy-endpoint` / `--served-model`（只做零样本，与 `--adapter`、少样本互斥；远端模式不要求本地 GPU）。
- **Reused**：evaluate_policy、AgentRollout、eval_formal.yaml 与 FORMAL_GENERATION、固定 128 题清单与哈希校验、TEST 服务（5200）、奖励与 8 项指标。
- **Files changed**：src/training/remote_policy.py、scripts/eval_policy.py、tests/training/test_remote_policy.py、experiments/deviations.md、collab/PLAN.md。
- **Validation**：sulab 上 `tools/handoff.py --verify --python $PY --base main` 真实输出：

```text
测试：通过 290，失败 17（其中基线上同样失败 17，多为本机缺依赖或缺本地 data/），跳过 23；相对 main 的回归 0
冻结合同：未改动
实验记录：只追加，通过
数据/权重产物：未混入
密钥：未发现
代码增量：非测试 Python 净增 86 行，新增宽泛 except 0 处
验证：通过
```

- **Artifacts**：运行中 `runs/sulab-qwen38-27b-fp8-128-single_persona-seed1/`（代码 `3d94916`，sulab `code-t010`）；vLLM 容器 `yanhongfei-shoprl-t010`，GPU-2d78ded4，端口 127.0.0.1:8790，`--max-model-len 32768 --gpu-memory-utilization 0.9 --max-num-seqs 8`。前 9 题中 3 题为 malformed_action：模型的 Thought 过长，在 512 token 上限处截断、没写出 Action——这是正式合同下的真实行为，不是接线问题。
- **Open decisions**：结果出来后是否另跑一组放宽 max_new_tokens 的诊断（只作诊断，不进正式表）。
- **Deviation from DESIGN.md**：见 deviations.md “Strong-model reference via vLLM (T-010)”。
- **Next command**：跑完后 `docker rm -f yanhongfei-shoprl-t010`，然后 `scripts/analyze_errors.py --run 27b=<run>/eval`。
