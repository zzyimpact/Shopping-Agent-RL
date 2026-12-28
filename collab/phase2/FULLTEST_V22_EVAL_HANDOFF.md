# Phase II Harness V2.2 — `Milestone-TEST-1343` 全量评测任务交接单（老师侧 GPU Agent 执行）

> **定位**：面向老师侧 GPU Agent 的自包含执行任务书。读取本文即可启动任务，无需翻阅历史聊天记录。  
> **任务性质**：在 **最新仓库代码（`main`）+ Harness V2.2（`v2.2-v2_default`）+ ShopSimulator V2 协议（`--protocol-version v2`）+ CUDA BF16** 下，对 **3 个选定模型**运行冻结的 `Milestone-TEST-1343`（`1,343` 题）全量评测，收集完整分析轨迹并通过 **GitHub Release** 交付结果。  
> **严格红线**：**绝不使用本次 `TEST-1343` 结果进行任何调参、提示词修改、超参搜索或模型选型**；不修改 `[FROZEN]` 条款、`configs/training/eval_formal.yaml`、`test_single_persona.json` 或上游 `ShopSimulator` 源码文件。

---

## 1. 评测目标、优先级与卡数自适应调度

### 1.1 模型清单与优先级（**`A4d-Step31 > E1 > E0`**）

| 优先级 | 模型简称 | 正式模型说明 | 加载方式（**务必仔细阅读**） | `adapter_model.safetensors` SHA-256 |
| :---: | :--- | :--- | :--- | :--- |
| **P0（最高）** | **`A4d-Step31`** | `E1-A4d-SurgicalClean-LowDose-Step031`（Epoch 1 / step 31） | **`Qwen/Qwen3-8B` + `--adapter a4d-step31-adapter`**<br>⚠️ **系 `adapter_continue` 独立 LoRA，直接挂 Base，`绝对不要叠加在 E1 上`** | `b1ca213107a7a6917f4f2b08c523d1af6d934cc97c4e2ebe5bb85ff73800c345` |
| **P1（次高）** | **`E1`** | Phase I 正式 SFT（`sft-single-persona-full32k-4epochs-v1`） | `Qwen/Qwen3-8B` + `--adapter e1-sft-final-adapter` | `7669546df261ca3bb1012ba466c746c133580f29d7ca8e2d5cde7c960944f0fe` |
| **P2（基础）** | **`E0`** | `Qwen/Qwen3-8B` Base（无 LoRA） | `Qwen/Qwen3-8B`（不传 `--adapter`）<br>⚠️ **E0 平均步数长、rollout 很慢，有 4 卡时请切分两片并行** | —（Base 原生权重） |

> **Tokenizer 说明**：`a4d-step31-adapter` 未重复打包 tokenizer 文件；`scripts/eval_policy.py` 在未传 `--tokenizer-path` 时会自动从 `--model-path`（冻结 `Qwen/Qwen3-8B`）加载 tokenizer。`adapter_config.json` 中记录的 `base_model_name_or_path: "/root/autodl-tmp/Qwen3-8B"` 为历史训练路径，PEFT 加载时会忽略它并挂载到已加载的 Base 模型上。

### 1.2 根据实际空闲卡数调度（共享服务器礼仪优先）

| 当前空闲卡数 | 推荐并行分配方案 | 说明 |
| :---: | :--- | :--- |
| **4 卡** | - 卡 1：`A4d-Step31` 全量 `[0, 1343)`<br>- 卡 2：`E1` 全量 `[0, 1343)`<br>- 卡 3：`E0` 前半片 `start-index 0`（跑满 `[0, 672)` 后 `kill -INT` 安全停止）<br>- 卡 4：`E0` 后半片 `start-index 672`（跑满 `[672, 1343)` 自动结束） | 充分利用四卡，解决 `E0` 拖尾长板；结束后合并 `E0` 两片并保留原始分片目录 |
| **3 卡** | - 卡 1：`A4d-Step31` `[0, 1343)`<br>- 卡 2：`E1` `[0, 1343)`<br>- 卡 3：`E0` `start-index 0`（某张卡先空出后，若 `E0` 尚未过 672，可再起 `E0` `start-index 672` 加速） | 保证 P0/P1 最先完整落袋 |
| **2 卡** | - 先并行跑 **`A4d-Step31`** + **`E1`**<br>- 任意卡空出后，按剩卡数启动 **`E0`** 全量或 `[0, 672)` / `[672, 1343)` 两片 | 严格满足 `A4d-Step31 > E1 > E0` |
| **1 卡** | - 严格串行：**`A4d-Step31` → `E1` → `E0`** | 时间不够时优先保住 P0 和 P1 完整 1,343 题交付 |

> **共享服务器红线（沿用 `collab/README.md` §红线 9）**：若在 `sulab` 上运行，**不要调用 `nvidia-smi`**（查空闲显存用 `torch.cuda.mem_get_info`），按 GPU UUID 传 `CUDA_VISIBLE_DEVICES=<UUID>`；使用 conda 环境（不要用 `uv`）；模型复用共享缓存 `~/.cache/huggingface/hub`；不要抢占正在排队的他人任务卡。

---

## 2. 输入资产与校验（已上传 GitHub Release）

### 2.1 本次输入 Release：`phase2-v22-fulltest-inputs-v1`

仓库：`zzyimpact/Shopping-Agent-RL`（Tag: **`phase2-v22-fulltest-inputs-v1`**）。包含两份 LoRA adapter 包与冻结测试清单：

| 附件名 | SHA-256 | 内容说明 |
| :--- | :--- | :--- |
| `a4d-step31-adapter.tar.gz` | `7b875e20181ad404d3b0c0acfe6807a2c571aa5fecaebbce091419e69b329f73` | `A4d-Step31` 独立 LoRA（含 `adapter_model.safetensors`, `adapter_config.json`, `trainer_state.json`, `README_PROVENANCE.txt`） |
| `e1-sft-final-adapter.tar.gz` | `0f5ff535431d813705f92de4309251687375d44c06012081cedcb6524f9a3823` | `E1` SFT final LoRA 与 tokenizer 元文件 |
| `test_single_persona.json` | `610997d5cf8fadf611caf14fc8155a60d7ccbaae6391520d69b388f8270d3b09` | 冻结 `Milestone-TEST-1343`（`task_ids_sha256 = 5400fccd1319241d940368297d356ba36ab2c21e7d6d8a4698c8d5991195c4f1`） |
| `SHA256SUMS` | — | 以上 3 项校验和 |

下载与校验命令：

```bash
RECV="$HOME/yanhongfei/shop-rl/phase2-v22-fulltest/inputs"
mkdir -p "$RECV" && cd "$RECV"
gh release download phase2-v22-fulltest-inputs-v1 -R zzyimpact/Shopping-Agent-RL
sha256sum -c SHA256SUMS
tar -xzf a4d-step31-adapter.tar.gz
tar -xzf e1-sft-final-adapter.tar.gz
sha256sum a4d-step31-adapter/adapter_model.safetensors e1-sft-final-adapter/adapter_model.safetensors
```

### 2.2 既有基础模型与 ShopSimulator 环境校验

1. **基座模型 `Qwen/Qwen3-8B`（revision `b968826d9c46dd6066d109eabc6255188de91218`）**：
   - `config.json`: `f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30`
   - `model.safetensors.index.json`: `f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc`
   - `tokenizer_config.json`: `d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101`
   - `sulab` 默认路径：`$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218`
2. **ShopSimulator 补丁版源码 + Catalog-Fine + Lucene 索引**：
   - 补丁版源码与 Phase I Release `phase1-final-audit-handoff-v1` 的 `shopsimulator-replay-inputs.tar.gz` **完全一致**（`sulab` 上已有则直接复用并核对哈希）：
     - `shop_env/web_agent_site/engine/engine.py`: `bb6fdac2b89143c6c69322bc5f6c4ef5b0f3964ff619a36eb2250f97a833352c`
     - `shop_env/web_agent_site/engine/goal.py`: `70770af2f7318f58d2f5db064c425fdbca8bead78cdb8b64e81f644cefde2045`
     - `shop_env/web_agent_site/utils.py`: `d1412098ec10e37ed5cbe847747094e45b686936bbc038b91ab3046f0fad4631`
   - **“仓库最新版 ShopSimulator 环境”的关键在于服务端脚本与协议版本**：必须使用 **最新 `main` 分支** 的 `scripts/remote_teacher_env_service.py` 并显式传入 **`--protocol-version v2 --single-threaded`**（其在内存中挂载 `parse_action_v2` 外边界解析器与零副作用预检，并默认单线程规避 Pyserini JNI/JVM 崩溃；无需修改磁盘上的上游源码）。
   - 如果本地需要确认 `catalog-fine-runtime.json` 与 19 个 Lucene 索引文件，可沿用 `shopsimulator-replay-inputs.tar.gz` 中的 `external-files.sha256` 校验。

---

## 3. 代码、配置与 V2.2 冻结身份核对

请检出本仓库 **`origin/main` 最新提交**（到一个独立工作目录，例如 `$EVAL/code-v22-fulltest`，不要覆盖旧的 `code-sulab`），确保工作树干净（`git status --short` 为空），记录 `git rev-parse HEAD`。

> ⚠️ **重要**：**不要** 使用 `configs/training/eval_formal.yaml`！因为 `scripts/eval_policy.py` 禁止将 Phase I 的 `formal_evaluation: true` 与 Harness V2 混用。  
> 本次专用配置文件已提交在：**[`configs/experiments/phase2_test_cuda_v2_2.yaml`](../../configs/experiments/phase2_test_cuda_v2_2.yaml)**。

关键参数一览：
- `harness: v2_default` → 必须解析为 **`v2.2-v2_default`**、`harness_config_sha256 = 7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9`、`protocol_mode = v2`（M5 关闭、`option_oscillation_mode = "off"`、真实 M3 单值规格话术、M4 交替搜索保护）
- `backend: torch`（单卡可见 CUDA BF16，非 MLX 8-bit）
- `generation`: `do_sample=true, temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, max_new_tokens=512, max_context_tokens=32768, enable_thinking=false`
- `max_action_steps=30, reward_alpha=1.0, seed=1, base_seed=1, sampling_seed_strategy=per_episode_manifest_index_v1`
- `formal_evaluation: false, diagnostic_only: false, merge_into_formal_results: false, allow_dev_manifest: false`

### 3.1 启动前必跑 `--dry-run`（不占 GPU）

```bash
CODE=/path/to/Shopping-Agent-RL          # 最新 origin/main 干净检出
PY=/path/to/conda_train_env/bin/python   # 含 torch/transformers/peft 的训练环境
BASE=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
RECV=$HOME/yanhongfei/shop-rl/phase2-v22-fulltest/inputs
MANIFEST="$RECV/test_single_persona.json"
RUNS=$HOME/yanhongfei/shop-rl/phase2-v22-fulltest/runs
mkdir -p "$RUNS"

PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/eval_policy.py" \
  --config "$CODE/configs/experiments/phase2_test_cuda_v2_2.yaml" \
  --model-path "$BASE" \
  --adapter "$RECV/a4d-step31-adapter" \
  --manifest "$MANIFEST" \
  --output-dir "$RUNS/dryrun-check" --dry-run
```

核对输出 JSON 中必须满足：
- `inputs.task_count == 1343`
- `inputs.task_manifest_sha256 == "610997d5cf8fadf611caf14fc8155a60d7ccbaae6391520d69b388f8270d3b09"`
- `inputs.task_ids_sha256 == "5400fccd1319241d940368297d356ba36ab2c21e7d6d8a4698c8d5991195c4f1"`
- `inputs.harness_identity.harness_version == "v2.2-v2_default"`
- `inputs.harness_identity.harness_config_sha256 == "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9"`
- `inputs.harness_identity.protocol_mode == "v2"`

（`--dry-run` 不会创建输出目录；核对通过后即可启动环境服务与正式评测。）

---

## 4. 启动 ShopSimulator V2 TEST 服务与健康检查

推荐使用最新 `main` 的 `scripts/remote_teacher_env_service.py`，单线程运行（默认 `MAX_SESSIONS=32`，单个服务可安全承载 4 个并行评测进程，亦规避 Pyserini JNI 线程泄露崩溃）。如有需要也可为不同卡开独立端口（内存允许时），参数完全一致。

```bash
ENV_PY=/path/to/conda_env/bin/python     # 含 flask / pyserini / spacy / shopsim 依赖
ENV_ROOT=/path/to/shop-rl-env            # 含 catalog-fine-runtime.json / search_engine / manifests / ShopSimulator
LOGDIR=$HOME/yanhongfei/shop-rl/phase2-v22-fulltest/logs
mkdir -p "$LOGDIR"

# 传入实际源码指纹（如已核对 3 个补丁文件 SHA-256），不要留 unknown
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64   # 或环境对应的 JDK 17/21
export UPSTREAM_ROOT="$ENV_ROOT/ShopSimulator"
export SHOPSIM_SEARCH_ROOT="$ENV_ROOT/search_engine"
export PYTHONPATH="$CODE/src:$UPSTREAM_ROOT/shop_env:$UPSTREAM_ROOT/shop_env/shop_env"

nohup "$ENV_PY" "$CODE/scripts/remote_teacher_env_service.py" \
  --host 127.0.0.1 --port 5202 \
  --catalog "$ENV_ROOT/catalog-fine-runtime.json" \
  --search-root "$ENV_ROOT/search_engine" \
  --manifests "$ENV_ROOT/manifests" \
  --task-split test \
  --eval-seed 1 \
  --protocol-version v2 \
  --single-threaded \
  --source-fingerprint "2c8373d721766f0c1c5c98292bc59bbea2f6bbaef139eb20ac00fb09fd5ef67b" \
  > "$LOGDIR/shopsim_v22_test_5202.log" 2>&1 &
```

> **注意**：`--source-fingerprint` 为启动元数据标签，请**仅在确认 `engine.py`/`goal.py`/`utils.py` 与 `external-files.sha256` 校验一致后**再填入上述指纹；若环境未完成核对请如实留空/`unverified` 并记录实际哈希。

启动后保存并核对 `/health` 返回（保存到 `$LOGDIR/health_5202.json` 随结果交付）：

```bash
curl -fsS http://127.0.0.1:5202/health | tee "$LOGDIR/health_5202.json"
```

必查字段：
- `status`: `"ok"`
- `task_split`: `"test"`
- `protocol_version`: `"v2"`
- `action_parser_version`: V2 外边界解析器版本（非 `upstream-greedy-v1`）
- `single_threaded`: `true`
- `rng_mode`: `"test_eval_rng"`
- `evaluation_rng.base_seed`: `1`（且策略为 `test_runtime_task_session_sha256_v1`）
- `environment_version`: `"task-scoped-v3-multisession"`
- `catalog_sha256`: 非空（随包存档）

---

## 5. 正式评测启动命令（按优先级与卡数选择）

公共环境变量（每个进程仅暴露 **1 张** 分配到的 GPU UUID，避免 `eval_policy.py` 多卡报错）：

```bash
export NO_PROXY=127.0.0.1,localhost
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
ENDPOINT="http://127.0.0.1:5202"
CFG="$CODE/configs/experiments/phase2_test_cuda_v2_2.yaml"
```

### 5.1 P0：`A4d-Step31`（完整 `[0, 1343)`，**单卡独立 LoRA，不叠加 E1**）

```bash
CUDA_VISIBLE_DEVICES="<GPU_UUID_1>" PYTHONPATH="$CODE/src" nohup "$PY" "$CODE/scripts/eval_policy.py" \
  --config "$CFG" \
  --model-path "$BASE" \
  --adapter "$RECV/a4d-step31-adapter" \
  --manifest "$MANIFEST" \
  --endpoint "$ENDPOINT" \
  --output-dir "$RUNS/a4d-step31-v22-fulltest-seed1" \
  > "$LOGDIR/eval_a4d_step31.log" 2>&1 &
```

### 5.2 P1：`E1`（完整 `[0, 1343)`）

```bash
CUDA_VISIBLE_DEVICES="<GPU_UUID_2>" PYTHONPATH="$CODE/src" nohup "$PY" "$CODE/scripts/eval_policy.py" \
  --config "$CFG" \
  --model-path "$BASE" \
  --adapter "$RECV/e1-sft-final-adapter" \
  --manifest "$MANIFEST" \
  --endpoint "$ENDPOINT" \
  --output-dir "$RUNS/e1-v22-fulltest-seed1" \
  > "$LOGDIR/eval_e1.log" 2>&1 &
```

### 5.3 P2：`E0` Base（4 卡时切为两片并行；1–2 卡时可单卡全量）

- **分片 A（`[0, 672)`）**：
```bash
CUDA_VISIBLE_DEVICES="<GPU_UUID_3>" PYTHONPATH="$CODE/src" nohup "$PY" "$CODE/scripts/eval_policy.py" \
  --config "$CFG" \
  --model-path "$BASE" \
  --manifest "$MANIFEST" \
  --endpoint "$ENDPOINT" \
  --start-index 0 \
  --output-dir "$RUNS/e0-v22-fulltest-seed1-shard0" \
  > "$LOGDIR/eval_e0_shard0.log" 2>&1 &
E0_S0_PID=$!
```
> **安全停片说明**：`eval_policy.py` 没有 `--end-index`（为保持 V2.2 冻结合同与分片合并兼容，本次不改代码）。当 `$RUNS/e0-v22-fulltest-seed1-shard0/eval/episodes.jsonl` 行数达到 **`>= 672`**（即已完成 `manifest_index` `0..671`）时，给 `$E0_S0_PID` 发 **`kill -INT "$E0_S0_PID"`**（注意：是 `SIGINT` 不是 `SIGKILL`！脚本已恢复 SIGINT 处理，会在安全落盘已完成题后写入 `interrupted` 记录并退出；即使超过 672 题，合并脚本也会自动按 `[0, 672)` 裁齐）。  
> **简单停片守护示例**：
> ```bash
> while kill -0 "$E0_S0_PID" 2>/dev/null; do
>   n=$(wc -l < "$RUNS/e0-v22-fulltest-seed1-shard0/eval/episodes.jsonl" 2>/dev/null || echo 0)
>   if [ "$n" -ge 672 ]; then kill -INT "$E0_S0_PID"; break; fi
>   sleep 30
> done
> ```

- **分片 B（`[672, 1343)`，自动跑到第 1,343 题结束）**：
```bash
CUDA_VISIBLE_DEVICES="<GPU_UUID_4>" PYTHONPATH="$CODE/src" nohup "$PY" "$CODE/scripts/eval_policy.py" \
  --config "$CFG" \
  --model-path "$BASE" \
  --manifest "$MANIFEST" \
  --endpoint "$ENDPOINT" \
  --start-index 672 \
  --output-dir "$RUNS/e0-v22-fulltest-seed1-shard672" \
  > "$LOGDIR/eval_e0_shard672.log" 2>&1 &
```

> **中断续跑**：任意运行（含单分片）中断后，保留原目录与原 git commit，在原命令上追加 **`--resume`** 即可从已落盘的 `episodes.jsonl` 继续（未完成的那 1 题会从头重跑）。

---

## 6. `E0` 双分片合并（含补齐 `turns.jsonl` 与 `eval_identity.json`）

`scripts/merge_eval_shards.py` 会合并 `episodes.jsonl`、`responses.jsonl`、`errors.jsonl`、`summary.json`、`config.json` 与 `merge.json`，但 **不会** 合并 `turns.jsonl` 或复制 `eval_identity.json`。合并后请务必执行下面的补齐脚本（**保留两个原始分片目录不删**！）：

```bash
MERGED="$RUNS/e0-v22-fulltest-seed1-merged"
S0="$RUNS/e0-v22-fulltest-seed1-shard0"
S1="$RUNS/e0-v22-fulltest-seed1-shard672"

PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/merge_eval_shards.py" \
  --output-dir "$MERGED" "$S0" "$S1"

# 补齐逐轮轨迹 turns.jsonl 与 eval_identity.json（分析行为机制必备！）
"$PY" - "$S0" "$S1" "$MERGED" <<'PY'
import json, shutil, sys
from pathlib import Path
s0, s1, out = map(Path, sys.argv[1:4])
def read_range(p, lo, hi):
    f = p / "eval/turns.jsonl"
    if not f.exists():
        return []
    return [ln for ln in f.read_text(encoding="utf-8").splitlines()
            if ln.strip() and lo <= json.loads(ln)["manifest_index"] < hi]
turns = read_range(s0, 0, 672) + read_range(s1, 672, 1343)
(out / "eval/turns.jsonl").write_text("\n".join(turns) + "\n", encoding="utf-8")
shutil.copy2(s0 / "eval/eval_identity.json", out / "eval/eval_identity.json")
print(f"merged turns: {len(turns)} lines")
PY
```

---

## 7. 必收集分析数据、环境元数据与自检清单

为了支持后续完整行为诊断（`WB→S` / `S→NB` 双通道、重复子页点击、`P(Buy|Reach)`、M3/M4 干预触发统计、首搜价格噪声、错误动作分类等），请确保交付包中包含以下全部文件：

### 7.1 每个运行目录必含文件
- `config.json`、`run_manifest.json`、`metrics.jsonl`（合并目录另含 `merge.json`）
- `eval/eval_identity.json`（记录 `harness_version`, `harness_config`, `env_protocol_version`, `env_action_parser_version`, `env_catalog_sha256` 等）
- `eval/episodes.jsonl`（含逐题指标、`terminal_purchase`、`reward_detail`、`intervention_counts`、`local_intervention_count`、`manifest_index`、`episode_seed`、`steps`、`wall_time_s`、token 统计）
- **`eval/turns.jsonl`**（**极其关键**：含逐轮 `policy_observation_raw`, `policy_observation_sent`, `available_actions`, `raw_model_response`, `raw_extracted_action`, `raw_action_class`, `execution_outcome`, `harness_intervention`, `executed_action`, `tracker_state_snapshot`）
- `eval/responses.jsonl`（含逐轮 `generated_tokens`, `eos_reached`, `input_tokens_before_generation`, `at_token_cap`, `context_window_cap` 等）
- `eval/errors.jsonl`（若有）与 `eval/summary.json`
- **若是 `E0` 双分片**：同时交付 `shard0`、`shard672` 两个原始目录与 `merged` 目录。

### 7.2 必附环境与执行元数据（放到 `env_meta/` 目录）
- `git_commit.txt`（`git rev-parse HEAD` + `git status --short`）
- `gpu_and_versions.txt`（用 Python 输出每张卡 `torch.cuda.get_device_name` / `mem_get_info`、`torch`, `transformers`, `peft`, `accelerate`, `python`, `java -version`, `pyserini`, `flask` 版本；注意不要打印任何 API key/token）
- `shopsim_hashes.txt`（`engine.py`, `goal.py`, `utils.py`, `catalog-fine-runtime.json`, `test_single_persona.json`, 两个 adapter 的 `sha256sum`）
- `health_5202.json`（启动时 `/health` 原始响应）
- 全部日志：`shopsim_v22_test_5202.log`、`eval_a4d_step31.log`、`eval_e1.log`、`eval_e0_shard0.log`、`eval_e0_shard672.log`

### 7.3 打包前完整性自检（每模型跑一遍）

对每个完整 1,343 题运行目录（`a4d-step31`、`e1`、`e0-merged`）验证：
- `eval/episodes.jsonl` 共 `1,343` 行，`manifest_index` 严格等于 `0..1342` 无重复无缺失，`episode_seed` 等于 `1..1343`；
- `eval/turns.jsonl` 存在且非空，覆盖全部 `1,343` 个 `manifest_index`，且 `harness_version == "v2.2-v2_default"`；
- `eval/summary.json` 中 `complete == true` 且 `expected_episodes == 1343`；
- `eval/eval_identity.json` 中 `env_protocol_version == "v2"`、`harness.harness_version == "v2.2-v2_default"`、`harness.harness_config_sha256 == "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9"`；
- 打包前做密钥扫描（排除 `.env` / token / 私人 ssh 配置 / 路径中的凭据）。

---

## 8. GitHub Release 交付规范

- **建议 Tag**：`phase2-v22-fulltest-results-v1`（若仅部分模型完成如 P0/P1 先完成，可先发 `-partial-v1` 或分批追加并在说明中写清覆盖范围；设为**非 Latest**）。
- **建议附件拆分**（方便按需下载且避开单文件 2 GB 限制）：
  1. `a4d-step31-v22-fulltest-1343.tar.gz`
  2. `e1-v22-fulltest-1343.tar.gz`
  3. `e0-v22-fulltest-1343.tar.gz`（含 `merged` + 原始 `shard0` + `shard672`）
  4. `env-meta-and-logs.tar.gz`
  5. `files.tsv.gz`（包内逐文件：附件名、路径、字节数、SHA-256）
  6. `SHA256SUMS`（覆盖上述全部 `.tar.gz` 与 `files.tsv.gz`）
- **上传与回验**：上传后从远端重新下载校验 `sha256sum -c SHA256SUMS` 通过再发回执；确认没有敏感信息泄露（本仓库为 public，**上传前务必确认无任何密钥/私密日志**）。
- **回执内容建议**：各已完成模型（`A4d-Step31` / `E1` / `E0`）的 `R_succ`、`complete`、`infrastructure_errors`、实际 GPU 型号与耗时、代码 commit、是否有中断续跑或 JVM 异常。

---

## 9. 收尾清理

全部任务完成（或按授权停机）后：
1. 确认所有 `eval_policy.py` 进程已正常退出并落盘；
2. 停止 `remote_teacher_env_service.py`（核对 pid 与命令行后 `SIGTERM`），确认 `5202` 端口已释放；
3. 保留原始运行目录直到学生侧完成下载与两级 SHA-256 校验回执后再做清理决定。
