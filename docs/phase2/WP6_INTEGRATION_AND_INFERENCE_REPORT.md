# Phase II WP6 工程集成、遗留收尾与 Apple GPU 本地推理报告

- **工作分支**：`phase2/wp6-integration-and-model-validation`（独立工作树 `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase2-wp6`）
- **集成来源**：
  - Data Workstream：`phase2/stage0b-eval-dataset-production` @ `7ad9519`（选定版本 B，`Dev-SP-256 v1.1` / `Dev-Smoke-32 v1.1` / 治理 v2.1）
  - Harness Workstream：`phase2/stage1a-harness-v2` @ `f6a0023`（Harness V2.1 M1–M5 与 Evaluation V2）
  - 共同基线：`fbbdfba`（Stage 0A）；合入提交：`74b9211`（`--no-ff`，零文件重叠、零冲突；未合入已归档版本 A `65e6142`）
- **WP6 工程里程碑提交**：
  - `6ebf932`：数据与 Harness 全部遗留问题收尾 + `Dev-SP-256/Smoke-32 v1.1` 环境服务 Overlay 端到端集成
  - `3fd07f2`：Apple Silicon MLX-LM 本地推理后端（`MLXQwenPolicy`）、分片 LoRA 合并与 8-bit 转换工具及 WP6 本地评测配置

---

## 一、两条工作线集成与遗留问题核查修订

### 1.1 Data Workstream 遗留收尾（4 项全部关闭）

| 遗留项 | 独立核查结论 | WP6 实际修订与验证 |
|---|---|---|
| **A. 哈希身份与口径混淆** | 此前报告仅列出了有序 `task_ids_sha256`，未给出完整 JSONL 文件字节哈希及模型可见内容哈希。 | 独立复算并核对无误（与审阅包逐字节一致）；在 `src/data/phase2_dataset_loader.py` 新增 `compute_dataset_identity()`，明确区分四层哈希（见下表），并自动写入环境服务 `/health` 与 `eval_identity.json`。原冻结 JSONL 未做任何字节改动。 |
| **B. 两处历史文档描述错误** | 1) 旧 `D239 (852152025109)` 在 `patch_changelog.json` 与 `CHANGED_TASKS_REVIEW.md` 中误写为“蓝色加厚护膝/防风防寒”，实际原题为“大嘴青蛙造型手工编织手机包材料包”（多候选歧义替换依据仍成立）；<br>2) 新 `D148 (875195500331)` 与新 `D165 (943592102498)` 在报告文案中误称“无版本 A 接触”，而机器可读治理注册表 `task_governance_registry.csv.gz` 与 `stage0b_version_a_exposure_record.json` 已准确记录 `in_stage0b_version_a_formal=True`。 | 修正 `DEV_SP_256_V1_1_QUALITY_PATCH_REPORT.md`、`DEV_SP_256_V1_1_CHANGED_TASKS_REVIEW.md` 与 `dev_sp_256_v1.1_patch_changelog.json` 全部对应描述，保留机器可读治理注册表对版本 A 接触的准确记录（属历史制题接触，非训练泄漏，不触发再次换题）。 |
| **C. 盲审后置比较函数过松** | `src/data/task_synthesis.py:compare_blind_judgment_to_gt()` 原先使用 `na == nb or na in nb or nb in na`，会将 `L` 与 `XL`、`蓝色` 与 `深蓝色` 误判匹配，且未检查规格组归属与同组多余错选项。 | 升级为**严格规范化精确匹配**（`normalize_option_val(a) == normalize_option_val(b)`）+ **规格组归属校验** + **多余错选项（`extra_wrong_options`）与无法确定匹配（`indeterminate_matches`）显式拦截**；在 `tests/data/test_task_synthesis.py` 新增 `test_compare_blind_judgment_to_gt_rejects_substring_conflation_and_extra_wrong_options` 回归保护。 |
| **D. 边界题不确定性备注** | `D178 (819786919116)` 需求“各10ml左右”与目标 `15ml水+15g乳` 存在 50% 近似余量；`D038 (941766010655)` 区分两候选主要依赖 SKU 价格（¥120 vs ¥300）与“纳米抗菌”组合线索而非单独“两层以上”。 | 在报告与变更日志中如实完善质量边界备注；严守冻结边界，未改动 256 题购物语义、Persona 或评分真值。 |

#### 正式冻结数据集四层哈希身份（独立复算核实）

| 数据集 | 题量 | `task_ids_sha256`（有序 ID 清单） | `dataset_file_sha256`（完整 JSONL 字节） | `policy_visible_content_sha256`（模型可见指令+脱敏画像） | `gt_fingerprints_sha256`（评分真值指纹清单） |
|---|---:|---|---|---|---|
| **`Dev-SP-256 v1.1`** | 256 | `73265b788293f3b8c1d7d7e57f7601b2e90236d73e158ba61348222aad497fa7` | `48b4ca7832826e447962824097e5f9756d4286a58be4edcd70ef28edfa50b424` | `dd11a955881fe6ad9b6015dc85786eae5724536d220fcef42f5e11785c55493d` | `8b65d9aef27c0b86bdb27ab4433c9b80758a4a88a959aadfbc0074a96d754277` |
| **`Dev-Smoke-32 v1.1`** | 32 | `4e0b4758235ceefce3deb7d937b3700bd6fe3f41ff26eb0e2df0cb9433821874` | `681d63bff773f64a9720e7858dc1b3a3832c484e3b61e467b14a49c82f498f92` | `97a470498f5d56322783aec1bafb701bf196a2c728d126294d64dc0b9fa5675b` | `076287879a45146558bc571818b3e769e57c75556fa92707d21cf7091b858146` |

### 1.2 Harness Workstream 遗留收尾（4 项全部关闭）

| 遗留项 | 核查与根因定位 | WP6 实际修订与测试验证 |
|---|---|---|
| **A. S2 服务端拒绝后的状态安全** | 仅靠 `post_obs == pre_obs` 与 `post_avail == pre_avail` 无法严格排除 `env.step()` 内部会话或 RNG 副作用。核查上游 `WebAgentTextEnv.step()` 确认：非合法 `click` 会进入 `else` 分支不调用 browser/RNG，但仍向 `prev_actions/prev_obs` 追加且无法对未知服务端作证。 | 1) 在 `scripts/remote_teacher_env_service.py` 的 **V2 协议** `/step` 中，当 `not action_valid` 时**完全跳过调用 `env.step()`**（零 browser/session/RNG 变更），显式返回 `env_step_skipped=True, server_state_unchanged=True`（V1 协议 100% 冻结不变）；<br>2) 在 `ShopHarnessV2.on_env_invalid_step()` 新增第 5 道安全门：仅当服务端显式声明 `server_state_unchanged is True` 且全部可见态字节一致、非 `buy now`、`done=False` 时才允许软恢复，否则一律安全中止为 `server_state_uncertain`。 |
| **B. 合法动作被服务端拒绝的错误归因** | `src/training/rollout.py:447` 在 `action_valid is False` 时无条件覆写 `turn_raw_class = "model_invalid_action"`（4xx 异常路径同样覆写），导致合法按钮被服务端拒绝时被误归因为模型错误。 | 修复 `rollout.py` 永久保留执行前基于模型输出与合法可见状态判定的 `raw_action_class`，不再被服务端结果覆写；新增正交字段 `execution_outcome`（区分 `env_accepted` / `local_intercepted` / `server_rejected_valid_action` / `server_rejected_invalid_action` / `server_rejected_422_malformed` 等），并在四层审计中单列 `server_rejected_valid_action_turns`。 |
| **C. V1/V2 原始动作分析口径统一** | `NoOpV1Harness.before_step()` 未检查 `available_actions`，导致 V1 与 V2 的 `raw_action_class` 判定能力不对等。 | 在 `src/harness/normalizer.py` 新增纯只读无状态函数 `classify_raw_action_uniform()`（仅用原始响应 + `available_actions`，零 GT、零副作用），同时用于 `NoOpV1Harness` 日志标注（不改变 V1 任何实际执行/终止行为）及 `eval_v2_report.py` 离线重算 `uniform_raw_model_error_turn_rate`。 |
| **D. 恢复与成本指标命名与口径精确化** | 旧版 `m4_next_turn_valid_action_rate` 混入 M1 规范化，`m4_next_turn_env_progress_rate` 实际仅测环境接受，`m4_next_turn_repeat_error_rate` 混入合法动作再被循环拦截，`mean_extra_recovery_turns` 实为生成数与环境步数差值而非反事实因果额外成本。 | 在 `src/analysis/eval_v2_report.py`（升级 schema 至 `phase2-eval-v2-report-v1.3`）拆分并明确定义：`m4_next_turn_raw_valid_rate` vs `m4_next_turn_executable_after_m1_rate`、`m4_next_turn_env_accepted_rate` vs `m4_next_turn_obs_changed_rate`、`m4_next_turn_repeat_raw_error_rate` vs `m4_next_turn_reintercepted_rate`，以及 `mean_non_env_generation_turns`（保留旧键兼容并附显式方法论注记）。 |

---

## 二、Dev-SP-256 / Smoke-32 v1.1 真实环境接入与 CPU 端到端验收

### 2.1 数据 Overlay 接入设计（零原地修改冻结 Catalog）
- **`scripts/remote_teacher_env_service.py`**：
  - 新增 `--dev-overlay` 参数（当 `--custom-manifest` 本身为包含 `instruction_simple` 与 `user_persona` 的 Phase II `.jsonl` 时自动启用）；
  - 启动时复用 `data.phase2_dataset_loader.load_phase2_dataset()` 与 `compute_dataset_identity()`，在 `/health` 完整暴露 `dev_overlay_count`、`dev_overlay_file_sha256`、`dev_overlay_task_ids_sha256`、`dev_overlay_visible_content_sha256`、`dev_overlay_gt_fingerprints_sha256`、`catalog_sha256` 与 `train_rng`；
  - 每次 `/reset` 通过 `apply_synthesized_overlay_to_product(..., verify_gt_sha256=True)` 返回浅拷贝补丁商品（**原始 `server.product_item_dict` 永不原地修改**，全部 256 题已验证 `verify_gt_sha256=True` 100% 通过）；
  - 安全熔断：在 `custom_ids` + `single_persona` 模式下若 `instruction_simple` 或脱敏 `user_persona` 为空，服务端立即抛错拒绝，杜绝静默退回原始 `single` 指令。
- **`src/training/eval.py` & `scripts/eval_policy.py`**：
  - `load_task_ids()` 兼容 Phase II Dev `.jsonl` 与 manifest JSON（冻结 Phase I `split="test"` 严格校验保持 100% 不变）；
  - `eval_identity.json` 自动固化服务端全部 overlay 哈希、catalog 哈希、协议版本与 `train_rng` 身份。

### 2.2 CPU 端到端测试与冻结合同核验
- 新增端到端集成测试 [`tests/harness/test_wp6_dev_overlay_e2e.py`](../../tests/harness/test_wp6_dev_overlay_e2e.py)，真实加载 23,421 商品 Catalog + Lucene 索引 + `dev_smoke_32_v1.1.jsonl`，实测验证：
  - `Smoke-32` 与 `Dev-SP-256 v1.1` 逐题顺序、可见指令、脱敏画像与真值 SHA-256 100% 一致；
  - `--train-seed 1` 下穿插其他任务后再次 reset 同一任务，隐藏 `price_upper`、初始观测与可用动作完全确定性一致（任务级 RNG 独立于前序题目）；
  - V1 与 V2 双协议执行、M4 软恢复、原生日志落盘、断点 `--resume` 续跑与四层统一口径审计全部通过。
- **全量 CPU 单元测试**（`.venv-shopsim-cpu` + OpenJDK 17 + 真实 ShopSimulator + Lucene）：**220 passed, 4 skipped, 0 failed**（`9.82s`）。
- **治理五重隔离核验**（`verify_governance_isolation`）：23,421 条唯一 ASIN，0 重复，36 组跨角色标题簇边界 **0 违规**，`ok=True`。
- **Phase I 冻结合同**：`configs/spec/`、`src/rewards/shopsim_reward.py`、`src/rollout/prompt.py`、历史 TEST manifest 及全部历史归档结果保持只读未改动。

---

## 三、本机 Apple M5 Pro GPU 真实模型推理准入报告

### 3.1 硬件与软件环境核查
- **硬件**：MacBook Pro，**Apple M5 Pro**（`applegpu_g17s`），**24 GiB 统一内存**（`25,769,803,776 bytes`，Metal 推荐工作集上限 `19.07 GB / 17.76 GiB`），磁盘可用 `543 GiB`，全程接通 AC 电源。
- **历史 MPS BF16 阻塞复盘**：仓库历史记录（`mac-mps-direct-grpo-1000-1343/HANDOFF.md`）证实，在 24 GiB 统一内存上用 PyTorch MPS 直接加载 BF16 `Qwen3-8B`（权重 15.28 GiB + FP32 LoRA + KV Cache + JVM Lucene + OS）会触发约 15 GB Swap / 16 GB 压缩内存，首轮生成超过 9 分钟无法返回。
- **WP6 推理技术路线（MLX-LM 8-bit + 分片 FP32→BF16 合并 + 精确前缀 KV Cache）**：
  - 建立隔离推理环境 `/Users/zzy/Desktop/Coding/shop-rl/.venv-mlx-gpu`：Python `3.14.7`、`mlx 0.32.5`、`mlx-metal 0.32.5`、`mlx-lm 0.32.2`、`transformers 5.27.0`；
  - 编写可审计转换脚本 [`scripts/phase2/prepare_local_mlx_model.py`](../../scripts/phase2/prepare_local_mlx_model.py)：
    1. 核验 **E1 正式 SFT 最终 adapter**（`sft-single-persona-full32k-4epochs-v1-final-adapter.tar.gz`，归档包 SHA-256 `db308bac...`，解包后 `adapter_model.safetensors` SHA-256 `7669546df261ca3bb1012ba466c746c133580f29d7ca8e2d5cde7c960944f0fe`，与 `experiments/archive/.../files.tsv` 逐位一致；`r=8, lora_alpha=16, scaling=2.0`, target=`q/k/v/o_proj`, 288 tensors / 144 weights）；
    2. 逐分片在 FP32 中精确执行 `W' = (W_base_f32 + 2.0 * (B_f32 @ A_f32)).astype(bf16)`（原始 `models/Qwen3-8B` 与原始 adapter 只读不改），校验 144/144 权重全部合入且 L2 增量非零（`min=0.0556, mean=0.1276, max=0.2209`，耗时 `5.19s`）；
    3. 量化为 **MLX 8-bit**（`q_bits=8, q_group_size=64, 8.500 bpw`，总权重 **`8.116 GiB`**，耗时 `3.10s`），同步生成 `mlx_conversion_identity.json`；
    4. 以相同 8-bit 精度转换未微调基座 **`E0 Base (Qwen3-8B)`**（`8.116 GiB`，耗时 `2.91s`）供 2×2 能力解耦研究。
  - 实现 [`src/training/mlx_policy.py`](../../src/training/mlx_policy.py)（`MLXQwenPolicy`）：
    - 严格校验 `mx.default_device().type == mx.DeviceType.gpu`（确认在 `Apple M5 Pro` Metal GPU 执行，绝不静默回退 CPU）；
    - 完全保留 Phase I 生成合同（[`configs/experiments/phase2_wp6_local_mlx.yaml`](../../configs/experiments/phase2_wp6_local_mlx.yaml)：`do_sample=true, temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, max_new_tokens=512, max_context_tokens=32768, enable_thinking=false, max_action_steps=30, seed=1`）及逐题播种 `seed_episode()`（同步播种 `mx.random.seed`）；
    - 采用 **`trim_prompt_cache` 精确公共前缀 KV-Cache 复用**：考虑到 Qwen3 chat template 在历史轮会移除 `<think>\n\n</think>\n\n`（4 tokens），每轮计算精确公共 token 前缀并回退缓存后仅增量 prefill 新增观测，经贪心解码验证 **100% 逐 token 完全等价**，长上下文多轮 prefill 提速 3–5×，并在每题结束自动 `mx.clear_cache()` 防止显存累积。

### 3.2 本机实测推理性能与资源稳定性汇总（全部 9 组共 330 题）

| 实验组 | 模型 / 精度 | 数据集 (n) | 加载耗时 | 均步数 / 均生成 | 均耗时 / 题 | 吞吐（题/小时） | 有效生成速率 (tok/s，含 prefill) | 总输入 / 总生成 Tokens | 均 CPU 环境等待 | 基础设施错误 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Admission Probe | E1 MLX-q8 | Smoke-3 (3) | 1.17s | 4.33 / 4.33 | 16.70s | 215.6 | 25.77 | 33K / 1.1K | 1.88s* | 0 |
| **WP6-A (V1)** | E1 MLX-q8 | Smoke-32 (32) | ~1.2s | 7.31 / 7.31 | 30.17s | 119.3 | 21.84 | 1.86M / 20.9K | 0.29s | 0 |
| **WP6-B (`v2_default`)** | E1 MLX-q8 | Smoke-32 (32) | ~1.2s | 5.97 / 6.03 | 23.98s | 150.1 | 22.47 | 1.20M / 17.2K | 0.11s | 0 |
| **WP6-C (`v2_with_buy_remind`)** | E1 MLX-q8 | Smoke-32 (32) | ~1.2s | 5.97 / 6.34 | 25.21s | 142.8 | 22.52 | 1.25M / 18.0K | 0.28s | 0 |
| **WP6-D (`v2_minimal_guard`)** | E1 MLX-q8 | Smoke-32 (32) | ~1.2s | 5.66 / 5.75 | 21.97s | 163.9 | 23.71 | 1.16M / 16.6K | 0.10s | 0 |
| **WP6-E1 (V1)** | E0 Base MLX-q8 | Smoke-32 (32) | ~1.2s | 6.84 / 6.88 | 29.09s | 123.7 | 26.86 | 0.99M / 24.8K | 0.27s | 0 |
| **WP6-E2 (`v2_default`)** | E0 Base MLX-q8 | Smoke-32 (32) | ~1.2s | 4.97 / 5.06 | 22.18s | 162.3 | 26.96 | 0.54M / 19.1K | 0.08s | 0 |
| **WP6-F1 (V1)** | E1 MLX-q8 | Dev-Rep-64 (64) | ~1.2s | 6.77 / 6.77 | 26.44s | 136.1 | 24.60 | 2.68M / 41.5K | 0.10s | 0 |
| **WP6-F2 (`v2_default`)** | E1 MLX-q8 | Dev-Rep-64 (64) | ~1.2s | 5.53 / 5.62 | 21.74s | 165.6 | 24.40 | 2.04M / 33.8K | 0.09s | 0 |
| **WP6-G (M3/M5 话术诊断)** | E1 MLX-q8 | Probe-10 (10) | ~1.2s | 7.60 / 7.90 | 32.6s | ~110 | ~24 | — | <0.1s | 0 |

*\*首题冷启动包含 23,421 商品 Catalog 与 Lucene 索引加载约 5.5 秒，后续每题 CPU 环境等待仅 `0.08–0.11s`。*

- **内存与稳定性结论**：加载后 Metal 活跃显存 `8.70 GB`，常规 3K–7K 上下文峰值 `9.7–11.0 GB`（远低于 17.76 GiB Metal 工作集上限），运行全程 `Swapins = 0 / Swapouts = 0`，累计 **330 条真实多轮轨迹、0 次崩溃、0 次基础设施错误**。
- **本地适合承担的评测规模**：
  - `Dev-Smoke-32 v1.1`（32 题）：单组 **11–16 分钟**，极适合快速消融与高频迭代；
  - `Dev-Rep-64`（64 题）：单组 **22–28 分钟**，适合重要改动的自然分布验证；
  - 全量 `Dev-SP-256 v1.1`（256 题）：单组约 **90–100 分钟**，完全可行（可利用 `--resume` 分段执行），但 1,343 题正式 Milestone TEST 及模型训练仍应留待远端 GPU 集群。
- **与 Phase I 历史结果的可比性边界**：
  1. 本轮使用 **MLX 8-bit 量化（group_size=64）+ Apple Metal GPU**，而 Phase I 正式 TEST 使用 **PyTorch BF16 + CUDA/Ascend NPU**，因此所有本地 MLX 运行均强制标注 `diagnostic_only=true, merge_into_formal_results=false`，不与 Phase I 历史正式结果混并；
  2. 所有 WP6 内部对照（V1 vs `v2_default` / `v2_minimal_guard` / `v2_with_buy_remind` / `E0` vs `E1`）均严格使用完全相同的 MLX 8-bit 后端、权重转换管线、生成参数与 `--train-seed 1` 环境，因此**WP6 内部的系统间差异与模型间差异严格可控、高度可比**。
