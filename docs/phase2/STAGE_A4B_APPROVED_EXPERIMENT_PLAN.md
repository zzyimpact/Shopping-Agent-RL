# Phase II — Stage A4b 正式批准受控训练与配对评测执行方案

- **状态**：**APPROVED & FROZEN FOR STAGE A4b EXECUTION**（2026-12-20）
- **机器可读正式合同**：[`experiments/phase2/stage_a4b/A4B_APPROVED_EXPERIMENT_CONTRACT.json`](../../experiments/phase2/stage_a4b/A4B_APPROVED_EXPERIMENT_CONTRACT.json)
- **演进溯源**：由 Stage A3.2 草案 [`A4B_EXPERIMENT_CONTRACT_DRAFT.json`](../../experiments/phase2/stage_a3_2/A4B_EXPERIMENT_CONTRACT_DRAFT.json) 升级冻结（原草案只读保留），并依据 WP-A4b.1 修订报告 [`STAGE_A3_2_QUALITY_REVISION_AND_GATE_CLOSEOUT.md`](STAGE_A3_2_QUALITY_REVISION_AND_GATE_CLOSEOUT.md) 更新 `View-A4b-Primary-rev1` 真实 Token 数与 SHA-256。

---

## 1. 授权边界与冻结起点

- **授权执行**：`M1`（`E1-A4b-Continue-Primary`）与 `M2`（`E1-A4b-BudgetControl-View3`）两套受控 SFT-V2 训练、四模型共同诊断集 NLL 分析、双种子 `Dev-SP-256 v1.1` 配对评测（新增 `1,024` 轨 + 复用 `E1`/`A4a` 既有 `1,024` 轨）及权威研究报告。
- **严格禁止**：自行启动 `M3`、新增学生采样或 Teacher 生产、动用 A3.2 剩余 15 次预算、接触 `Milestone-TEST-1343` / `Fresh Holdout`、按中途 Dev 成绩更改超参或挑选 checkpoint、调用外部付费 API。
- **共同未改冻结起点**：原始 BF16 `Qwen/Qwen3-8B`（`config.json sha256=f7c4eadf...`）+ Phase I 原始冻结 `E1` Final LoRA Adapter（`adapter_model.safetensors sha256=7669546d...`），严禁从 A4a Adapter 叠训，严禁以本地 MLX 8-bit 权重作 SFT 起点。

---

## 2. M1 与 M2 正式训练配置对照

| 配置项 | **M1 (`E1-A4b-Continue-Primary`)** | **M2 (`E1-A4b-BudgetControl-View3`)** |
| :--- | :--- | :--- |
| 数据视图 | `View-A4b-Primary-rev1`（`248` 题 / `989` 监督轮 / `98,022` 监督 tok） | `View3-A4a-rev1`（`119` 题 / `484` 监督轮 / `43,221` 监督 tok） |
| Init Mode & LoRA | `adapter_continue`, `r=8, alpha=16, dropout=0.0, q/k/v/o_proj` | 同 M1 |
| Epochs / `max_steps` | `3 epochs`, `max_steps=-1`（`31 × 3 = 93` 步，零尾批） | `num_train_epochs=7`, **`--max-steps 93`**（约 `6.20` epochs） |
| 累计样本 / 监督 Token | `744` 样本 / **`294,066`** 监督 tok（输入 `3,951,477` tok） | `738` 样本（`6×119 + 3×8`）/ 实测累计监督 tok 由 step 日志记录 |
| LR / Warmup / Scheduler | `Peak LR = 2e-5`, `warmup_ratio = 0.05` (`5` steps), `linear` | 同 M1（完全对齐 `93` 步与 `5` 步 warmup） |
| Optimizer / Batch / Clip | `adamw_torch`, `1 × 8 = 8`, `max_grad_norm = 1.0`, `seed = 1` | 同 M1 |
| Precision / Memory / Length | `BF16`, 无损 `activation_offloading = True`, `max_length = 32768`, `packing = False` | 同 M1 |
| Template & Loss | `empty_think_all_turns`, `global_valid_supervised_token_mean` | 同 M1 |
| 预指定正式评测 Checkpoint | **`checkpoints/final` (step 93)** | **`checkpoints/final` (step 93)** |

**解释边界**：
- `M1 vs M2` 在严格对齐 `93` 优化器步下比较扩充混合视图 vs 旧视图的整体收益，**非**等 Token / 等 FLOPs / 等样本重复次数的单变量消融。
- `M2 vs A4a` 同时改变步数（`30→93`）、Peak LR（`1e-5→2e-5`）与 Warmup（`0→0.05`），属联合训练预算比较，**非**纯 Epoch 消融。
- `M3`（`merged_base_fresh_lora`, `r=16`, Attn+MLP）保持条件性延后，本轮严禁启动。

---

## 3. 远程训练可靠性、持久化与流水线执行计划（WP-A4b.3 & WP-A4b.4）

针对 A4a 曾出现的“首次训练完成但因 PEFT `README.md` 路径校验导致目录上传失败、被迫重训”的历史教训，本轮在 [`scripts/phase2/colab_a4b_sft_v2_runner.py`](../../scripts/phase2/colab_a4b_sft_v2_runner.py) 中实施五重工程防护：
1. **纯 CPU 冒烟先行**：按 `AGENTS.md` 与 `SKILL.md` 先在 Colab 纯 CPU 会话完成依赖栈、M1/M2 清单加载、`warmup_ratio=0.05`、`max_steps`、保存与 HF 私有仓回读全链路验证（0 GPU CU）。
2. **训练中按 Epoch 实时备份**：每完成一个 Epoch 自动剥离 PEFT `README.md` 并将 `adapter_model.safetensors`、`adapter_config.json`、`trainer_state.json`、`scheduler.pt` 上传至私有 HF 仓。
3. **训完优先持久化与回读验真（先于 NLL）**：`trainer.train()` 结束后**第一时间**保存 `checkpoints/final`（含 Adapter、Config、Tokenizer、`trainer_state.json`、`resolved_runtime_config.json`、`optimizer.pt`、`scheduler.pt`）、剥离所有 `README.md`、执行本地重载精度校验（`max_abs_diff == 0.0`）、上传 HF 私有仓并**强制 `force_download=True` 回读核对 SHA-256**；**全部通过后**才启动后训练 NLL 诊断。
4. **单次运行精确绑定（100% Provenance Binding）**：M1 与 M2 的正式训练、`checkpoints/final`、Post-Train NLL 及本地 MLX 8-bit 导出均严格绑定同一次正式运行的同一份权重 SHA-256；并在 M1 会话中一并计算原始 `E1`（`7669546d...`）与 A4a 正式导出权重（`0607a22c...`）在共同 267 题诊断集上的精确 NLL。
5. **跨机安全流水线**：M1 训练完成并验真持久化后，立即在本地拉回转换 MLX 8-bit 并于 Apple M5 Pro 启动 M1 双种子评测；**并行**在 Colab L4 启动 M2 正式训练（配置已预先冻结，不受 M1 评测结果影响），随后执行 M2 MLX 转换与双种子评测。

### 3.1 Rev 1.1 无损工程修订（`INC-A4b-001`）

- 首次 M1 训练（`a4b_m1_formal_l4_v2`）虽 100% 完整持久化，但在 NLL 核验中发现 Loss 不降反升且 EOS NLL 放大 3,200×；经隔离梯度一致性审计（`a4b-diag-l4-v2`）实证定位为 `trl==1.12.0` 异步流 `OffloadActivations` 与 `gradient_checkpointing(use_reentrant=False)` 在 `Qwen3-8B` BF16 CUDA 下冲突导致反向梯度严重失真（`cos_sim = 0.3921`，违反本合同“无损 activation offloading”约束）。
- 本轮在不改动任何训练超参、数据视图与优化步数的前提下，将 [`src/training/sft_v2.py`](../../src/training/sft_v2.py) 永久切换为 PyTorch 原生同步 `torch.autograd.graph.save_on_cpu(pin_memory=True)`，并在正式训练前增加强制 fail-closed `[GRAD-PARITY-CHECK]` 门禁。正式无损 M1（`a4b_m1_formal_l4_lossless_v2`）与 M2（`a4b_m2_formal_l4_lossless_v2`）均以 `abs_loss_diff = 0.0`、`grad_max_abs_diff <= 8.5e-4`、`cos_sim ≈ 1.000` 通过门禁，失效运行按 WP-A4b.3.4 完整归档于 [`invalidated_m1_trl_offload_bug/retrain_incident_report.json`](../../experiments/phase2/stage_a4b/training/invalidated_m1_trl_offload_bug/retrain_incident_report.json)。

---

## 4. 正式双种子配对评测与研究警戒指标（WP-A4b.5 & WP-A4b.7）

- 严格沿用冻结 `Dev-SP-256 v1.1`（`48b4ca78...`）、Harness V2.2（`v2.2-v2_default`, `7b12670c...`）与 Schedule 1 (`base_seed=1`) / Schedule 2 (`base_seed=1001`)，严禁依 Schedule 1 决定是否跑 Schedule 2。
- **Rev 1.2 / Rev 1.3 / Rev 1.4 评测范围与后端执行演进（2026-12-20 至 2026-12-21 负责人裁决）**：`M1` 在本地 Apple M5 Pro MLX 8-bit（`q_bits=8, gs=64`）完整执行 512 轨双种子评测，与复用 `E1`/`A4a`（共 1,536 轨）同后端对齐；`M2` 历经 Colab L4 BF16 OOM 试跑中止（11/256 残片严禁入统）与暂缓后，负责人授权恢复评测：本地 Apple M5 Pro MLX 8-bit 洁净跑完 Schedule 1 前 **`202/256`** 轨（`0..201`）后因意外服务重启中断，2026-12-21 负责人明确指示**剩余 `310` 轨（Schedule 1 `202..255` + Schedule 2 `0..255`）迁移至单卡 Colab NVIDIA L4 GPU 以原生硬件 FP8 8-bit（`rowwise_scaled_mm torch.float8_e4m3fn`, `8.803 GB` VRAM, 0 OOM, 0 基础设施错误）完整跑完**并如实记录于合同与报告。至此全部 4 模型 × 双种子 **`2,048` 轨**完整收官，严格停止于 Stage A4b Review Gate。
- 预定研究目标与副作用警戒参考（非自动机械通过/否决门禁）：相对 E1 总 `R_succ >= +3.5 pp`、目标商品到达率 `>= +3.0 pp`、最终错品购买率 `<= 20.5%`、`multi_opt R_succ >= 52%`、E1 双种子胜且新模型双种子败超过 `8` 题触发副作用警戒。
