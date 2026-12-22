# Phase II — Stage A4d 正式无损低剂量 SFT 训练、双种子评测与收官报告

- **阶段状态**：**COMPLETED — 严格停止于 Stage A Final Closeout Review Gate**
- **正式模型名称**：`E1-A4d-SurgicalClean-LowDose`（简称 **`A4d-Final`**）
- **正式运行 ID**：`a4d_final_formal_lossless_v1`（单一运行 100% 精确绑定，0 跨运行混绑）
- **最终训练视图**：`View-A4d-SurgicalClean-248-rev1`（`N=248` 独立任务、`248` 唯一标题簇、`924` 有效监督轮、`93,459` 有效监督 Token，状态 `approved_for_formal_training` 仅限 Stage A4d）
- **正式预冻结四档裁决**：**`Tier_1_Promote_Primary_Stage_C_Init`（第一档）** — 推荐 **`A4d-Final`** 作为 Stage C Online RL 主初始策略，同时保留冻结 Phase I **`E1`** 作为锚点对照；**无论裁决结果如何，Stage A 离线数据扩量与 SFT 优化均永久收官**。
- **统计与因果边界声明**：四档门槛属于项目工程决策规则，**非统计显著性结论**。`A4d-Final` 相对 `E1` 的全量双种子差值 `+2.73 pp`（题级聚类 Bootstrap 95% CI `[-1.56, +7.23]`）跨零；但 `multi_opt` 相对 `E1` 提升 **`+10.48 pp`**（95% CI `[+2.42, +18.55]`）、全量相对 `M1-Final` 提升 **`+5.66 pp`**（95% CI `[+1.37, +10.16]`）及相对 `M2-Final*` 提升 **`+5.27 pp`**（95% CI `[+0.78, +9.57]`）均具统计显著性。同时，A4d 联合改变了数据语义清洗、训练剂量与训练种子 `20261222`，**不可归因为任一单变量的独立因果效应**。

---

## 一、WP-A4d.1 & WP-A4d.2：有限修订与最终训练视图冻结

### 1.1 WP-A4d.1 有限非破坏性修订与正式合同归档

按负责人指示，在不覆盖原始提案与 Draft JSON 历史记录的前提下，完成了以下有限修订与正式归档：
- 修订 [`STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md`](./STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md)、[`STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md`](../../STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md)、[`STAGE_A_NEXT_STEP_ROADMAP_MEMO.md`](../../experiments/phase2/stage_a_retrospective/STAGE_A_NEXT_STEP_ROADMAP_MEMO.md) 及 [`STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md`](./STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md)，收敛“结构性上限/守恒墙”等过强表述，明确首次进入商品后的 `Buy:Exit` 为**训练监督构成**而非模型动作概率，并对 `target_asin` / 预算 / 类别 / `n_unselected==0` 启发式分类补充证据边界说明。
- 正式归档批准方案与机器可读合同（纠正 Draft 中 `lora_r=16`、`weight_decay=0.01`、`train_seed=42`、`S2 base_seed=2`、`top_p=0.95` 及四档重叠错误）：
  - [`docs/phase2/STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md`](./STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md)
  - [`experiments/phase2/stage_a4d/contracts/A4D_APPROVED_TRAINING_CONTRACT.json`](../../experiments/phase2/stage_a4d/contracts/A4D_APPROVED_TRAINING_CONTRACT.json)
  - [`experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json`](../../experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json)

### 1.2 WP-A4d.2 因果语义质量复核与 `View-A4d-SurgicalClean-248-rev1`

完整逐记录、逐轮审计账本见 [`a4d_final_data_quality_audit_ledger.json`](../../experiments/phase2/stage_a4d/data/a4d_final_data_quality_audit_ledger.json) 与构造脚本 [`06_build_final_approved_view_a4d_rev1.py`](../../experiments/phase2/stage_a4d/scripts/06_build_final_approved_view_a4d_rev1.py)。核心修订结果如下：

1. **首搜价格噪声语义复核（§3.1，全量 88 条有效 Turn-0）**：
   - 识别并修复旧正则的 **1 例假阳性**（历史任务 `872242128131` / `hist_a32_mp_15` 中 `search[艾本德 F-34-6-38 转子 50ml 适配器]` 的 `F-34-6-38` 为商品型号，非价格区间）与 **1 例假阴性**（历史任务 `598008832610` / `hist_a31_066` 中 `search[天蓝色 乒乓球拍 12300]` 裸写预算数字 `12300`）。
   - 修正规则剥离型号编码与物理规格区间（如 `60-80KG`、`1-6岁`、`10-12cm`）并捕捉显式价词与裸预算数。清洗后，参与 Loss 的有效 Turn-0 真实价格噪声由 `46/88 (52.27%)` 降至 **`0/36 (0.00%)`**（旧正则残留 1 次命中仅来自 `mp_15` 合法型号 `F-34-6-38`）；有效改写轮真实价格噪声由 `7/61 (11.48%)` 降至 **`0/54 (0.00%)`**。
   - **明确边界**：掩码首搜轮仅移除其 Loss 监督，历史查询文本仍保留在后续轮的上下文前缀中，且清洗训练监督并不意味着模型推理时必然归零（因 E1 起点本身已有 ~25% 首搜带价先验）。
2. **历史回溯轨迹因果复核（§3.2）**：
   - 严格按动作发生时模型实际可见信息（不以事后 `target_asin` 倒推）审核全部 23 条相关历史记录。大多数跨品点击与进页查价因列表页无色码/SKU 价段属于当时合理的信息获取，予以保留；确认为明确因果缺陷并新增掩码的包括：**3 处 Thought-Action 导航错配**（`hist_a31_031` T3、`hist_a31_040` T2 & T5：Thought 写“返回搜索结果”却执行 `click[back to search]`）与 **7 处含价格噪声的历史改写轮**。
3. **同品二次子页核验复核（§3.3，全部 5 处）**：
   - 仅 **`hist_a31_002` T4** 属点击前即可判断的冗余核验（页面 7 个颜色选项已明确不含“彩虹白”且首次 `description` 仅重复标题）→ 新增掩码。
   - 其余 **4 条 Teacher δ 记录**（`case_a31_008`、`case_a31_047`、`case_a32_064`、`case_a32_067`）在点击第 2 子页前均有未确认硬需求且第 1 子页为空/复述标题，属当时合理核验 → **全部保留**。由此，最终视图 **100% 保留全部 158 条 Teacher 记录且 0 新增 Teacher 轮掩码**（纠正了此前草案对 3 条 Teacher 记录新增 5 轮掩码的过度裁剪）。
4. **历史记录 3-for-3 洁净替换（§3.4）**：
   - 弃用草案中误剔除洁净记录 `mp_15`、`mp_07` 及引入不完整记录 `mp_21` 的 4-for-4 方案；改为仅剔除碎片化最重的 3 条历史记录（`mp_09`、`mp_11`、`mp_14`），替换为合法已审核母库中 3 条 100% 洁净的 `full_supervision_candidate` 记录（`mp_20`、`nt1_06`、`nt1_07`）。

| 视图资产校验项 | 原 `View-A4b-248` (M1) | 正式 **`View-A4d-SurgicalClean-248-rev1`** |
| :--- | :---: | :---: |
| 独立任务数 / 唯一标题簇 | `248` / `248` | **`248` / `248`**（`EffBS=8` 整除，0 尾批） |
| 治理违规 / Heldout-19 重叠 / 全掩码 / 超长截断 | `0 / 0 / 0 / 0` | **`0 / 0 / 0 / 0`**（`max_seq_len=18,767`） |
| 来源构成（Teacher / 历史） | `158` (`63.7%`) / `90` (`36.3%`) | **`158` (`63.7%`) / `90` (`36.3%`)** |
| 有效监督轮 / 掩码轮 | `981` / `453` | **`924` / `512`**（Teacher 0 新增掩码） |
| 有效监督 Token（Thought / Action / EOS） | `98,022` | **`93,459`**（`80,716` [86.37%] / `11,819` [12.65%] / `924` [0.99%]） |
| 有效 Turn-0 / 改写轮真实价格噪声 | `46/88 (52.3%)` / `7/61 (11.5%)` | **`0/36 (0.0%)` / `0/54 (0.0%)`** |
| Pool / Manifest / Projected SHA-256 | — | `6c0bc62e...` / `928bd519...` / `079a375c...` |

真实 Qwen3-8B Tokenizer 三模板 CPU dry-run（[`view_a4d_surgical_clean_248_rev1_dry_run_3templates.json`](../../experiments/phase2/stage_a4d/data/view_a4d_surgical_clean_248_rev1_dry_run_3templates.json)）与官方 CLI dry-run（[`sft_v2_preflight_report.json`](../../experiments/phase2/stage_a4d/data/official_cli_dry_run_empty_think/sft_v2_preflight_report.json)）100% 通过。

---

## 二、WP-A4d.3 & WP-A4d.4：正式无损训练、持久化回读验真与公共 267 题 NLL

### 2.1 纯 CPU 冒烟与 Colab 503 事件透明记录

1. **Colab 纯 CPU 冒烟（0 GPU CU）**：`a4d-smoke-cpu`（耗时 `1m 14s`）100% 通过，精确校验 `warmup_steps=2`、`62` 步线性调度累计学习率 `∑lr = 0.0002015000` 及 HF 读写闭环（日志：`phase2-stage-a4d-runs/a4d_cpu_smoke.log`）。
2. **Colab CLI 高阶卡 503 拥堵与接管记录**：因当前时段 Google Colab `POST /tun/m/assign` 对 CLI 高阶卡出现 ~31 秒网关 HTTP 503 超时（经诊断 `T4` 探针 `a4d-probe-t4` 秒级分配并立即释卡，耗时 `<3s`、`0.00 CU`，但 T4 无原生 BF16 且 15 GiB 无法无损装载 Qwen3-8B），最终由负责人在 Colab 网页端连接单卡 **NVIDIA L4（`gpu-l4-s-ass1b0-3jlpbkyk53uiw`）**，本机 `colab-cli` 自动化安全接管并执行完整训练与自动双保险释卡，全程严格遵守密钥隔离与零人工弹窗持久化规范。

### 2.2 训练前门禁、精确剂量验真与权重持久化

| 正式训练与验真项 | 合同要求 | **`a4d_final_formal_lossless_v1` 实测值** | 状态 |
| :--- | :--- | :--- | :---: |
| 基座与起点权重 | 冻结 `Qwen/Qwen3-8B` BF16 + 冻结 `E1` Adapter (`7669546d...`) | 逐字节 SHA-256 一致；训练前后基座指纹完全一致 (`8ca1a7b2...`) | **PASS** |
| LoRA 拓扑 | `adapter_continue`, `r=8, α=16, dropout=0.0`, `q/k/v/o_proj` | `288` 可训练张量，`7,667,712` 参数，`0` 非 LoRA 可训练参数 | **PASS** |
| 种子绑定 | `seed = data_seed = 20261222` | Python / NumPy / PyTorch CPU & CUDA / `set_seed` / Trainer 全部绑定 `20261222` | **PASS** |
| 无损 offload 路径 | PyTorch 同步 `save_on_cpu(pin_memory=True)`，禁用 TRL 异步 offload | `trl_async_activation_offloading=false`, `backend=pytorch_sync_save_on_cpu` | **PASS** |
| **FP64 BF16 梯度一致性门禁** | `grad_cosine >= 0.9999`, `|loss_diff| <= 1e-4` | **`grad_cosine = 0.999922`**，`ref_loss = active_loss = 1.173916` (`diff = 0.0`) | **PASS** |
| 最长样本显存门禁 | 18,767 tok 零权重更新前向+反向无 OOM | 峰值 **`20,801.26 MB`**（正式训练峰值 **`20,889.71 MB` / 22.03 GiB L4**） | **PASS** |
| 步数、样本曝光与学习率调度 | 2.0 Ep = 62 steps, 496 样本, `peak=6.5e-6`, `warmup_steps=2`, `∑lr=2.015e-4` | **精确 `62` steps**，`496` 样本，`186,918` 有效 Token，`s1=0.0, s2=3.25e-6, s3=6.5e-6, s62=1.0833e-7`，**实测 `∑lr = 0.0002015000`** | **PASS** |
| 训练动态与位移 | `max_grad_norm=1.0`, `weight_decay=0.0`，事前预测 `‖ΔW‖ ∈ [0.28, 0.37]` | `train_loss=1.1923`，`mean_grad_norm=0.5016 (max 0.7610)`，**实测 `‖ΔW‖ = 0.365443`**（全部 288 张量更新） | **PASS** |
| 中间与最终权重持久化 | Ep1 (`step_031`) 即时上传；`final` 本地重载 + HF 回读 SHA-256 先于 NLL | `step_031` (`b1ca2131...`) & `step_062` 即时备份；`checkpoints/final` 本地重载 **`max_abs_diff = 0.0`**，HF 回读 SHA-256 **`f66e055c47ba9bfba385e693a9fffd08bb21ec358b24e7de7954074de3843732`** 100% 一致（commit `f8a2f058...`） | **PASS** |

完整训练摘要与逐 step 记录见 [`sft_v2_train_summary.json`](../../experiments/phase2/stage_a4d/training/a4d_final/sft_v2_train_summary.json)、[`optimizer_steps.jsonl`](../../experiments/phase2/stage_a4d/training/a4d_final/optimizer_steps.jsonl)、[`persistence_verification.json`](../../experiments/phase2/stage_a4d/training/a4d_final/persistence_verification.json) 与 [`provenance_binding.json`](../../experiments/phase2/stage_a4d/training/a4d_final/provenance_binding.json)。

### 2.3 五模型公共 267 题离线 NLL 诊断

> **严格口径边界**：公共 267 题由 **共同旧训练集 `View3-119`**、**A3.2 新增集 `129` 题**（M1 及 A4d 大部已入训）与 **所有受训模型均未入训的 `Heldout-19`** 组成。**仅 `Heldout-19` 属于未入训留出集，绝不将全部 267 题称为 Heldout；离线 NLL 仅为诊断，不替代在线行为评测，也不作为 checkpoint 挑选依据。**

| 模型 | 步数 | 累计 LR `∑lr` | 有效 Token 曝光 | 相对 E1 位移 `‖ΔW‖` | 全 267 NLL | `View3-119` (已训) | `A3.2-New-129` | **`Heldout-19` (全未入训)** | Action NLL | **EOS NLL** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1-SFT`** | `0` | `0` | `0` | `0.0000` | `1.2458` | `1.2224` | `1.2495` | `1.4250` | `0.1351` | `1.0e-5` |
| **`E1-A4a`** *(异步 bug)* | `30` | `1.45e-4` | `86,298` | `0.3512` | `1.2115` | `1.1905` | `1.2143` | `1.3782` | `0.1247` | **`8.3e-5`** *(8.3× 放大)* |
| **`A4d-Final` (本轮)** | **`62`** | **`2.015e-4`** | **`186,918`** | **`0.3654`** | **`1.1797`** | **`1.1613`** | **`1.1808`** | **`1.3412`** | **`0.1237`** | **`1.8e-5`** *(健康无损)* |
| **`M1-Final`** | `93` | `9.30e-4` | `294,066` | `1.2784` | `1.0869` | `1.0784` | `1.0818` | `1.2302` | `0.1149` | `3.5e-5` |
| **`M2-Final`** | `93` | `9.30e-4` | `267,522` | `1.2960` | `1.0937` | `1.0683` | `1.1009` | `1.2506` | `0.1172` | `1.9e-5` |

- **关键发现**：在几乎相同的参数位移下（`A4d 0.3654` vs `A4a 0.3512`），无损低剂量 `A4d-Final` 在全部三个切片（含未入训 `Heldout-19`：`1.3412` vs `1.3782`）的拟合效率均优于 `A4a`，同时 **EOS NLL 保持在健康低位 `1.8e-5`**（仅为 `A4a` `8.3e-5` 的 `21.7%`）；而 `M1/M2` 虽将离线 NLL 进一步压低至 `1.087–1.094`，却伴随 `‖ΔW‖ ≈ 1.28–1.30` 的剧烈在线策略崩塌，再次印证离线 NLL 不可替代在线评测。

---

## 三、WP-A4d.5：本地 MLX 8-bit 转换、双种子正式评测与散热纪律日志

### 3.1 权重转换与身份绑定
- 将经 HF 回读验证的 `checkpoints/final`（`f66e055c...`）与冻结 `Qwen3-8B` 合并后量化为本地 Apple Silicon **MLX 8-bit（`q_bits=8, q_group_size=64`）**，输出至 `/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-a4d-final-mlx-q8`（`8.116 GiB`，`144` 个目标权重全部合并，`mlx_differs_from_e1=true`，`mlx_shard1_sha256=e2b2ae96...`）。
- 评测严格锁定 **`Dev-SP-256 v1.1`**（`48b4ca78...`）、冻结 **`Harness V2.2 (v2.2-v2_default)`**（`7b12670c...`，**零修改 M4，未引入 V2.3**）、本地 ShopSim V2.2 服务（`train_seed=1`, `protocol=v2`, `single_threaded=true`）与冻结生成参数（`T=0.7, top_p=0.8, top_k=20, min_p=0.0, max_new_tokens=512, enable_thinking=false`）。

### 3.2 双种子运行与 15m/3m 散热纪律完整台账

按负责人新增散热要求，全程启用 `--thermal-rest-interval-s 900 --thermal-rest-duration-s 180`（仅在完整 Episode 落盘边界触发冷却，不破坏任务顺序与种子状态），并在 Schedule 1 与 Schedule 2 之间追加 3 分钟跨轮冷却：

| Schedule | 种子范围 | 完整轨数 | 基础设施错 | 活跃评测时长 | 散热冷却次数与时长 | 总墙钟时长 | macOS 热告警 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Schedule 1** | `base_seed=1` (`1..256`) | `256 / 256` | **`0`** | `1h 45m 54s` (`6353.8s`) | **`6` 次 / `18m 00s`** (`1080.0s`) | `2h 03m 57s` (`7436.9s`) | **0 次（全程正常）** |
| **跨轮冷却** | — | — | — | — | `1` 次 / `3m 00s` (`180s`) | `3m 00s` | **0 次** |
| **Schedule 2** | `base_seed=1001` (`1001..1256`) | `256 / 256` | **`0`** | `1h 29m 37s` (`5377.2s`) | **`5` 次 / `15m 00s`** (`900.0s`) | `1h 44m 40s` (`6279.9s`) | **0 次（全程正常）** |
| **双种子合计** | **独立双种子** | **`512 / 512`** | **`0`** | **`3h 15m 31s`** | **`11` 次轮内 + `1` 次跨轮（共 `36m 00s`）** | **`3h 51m 37s`** | **0 次** |

---

## 四、WP-A4d.6：全量 8 模型 / 13 运行（3,328 轨）对比分析与预冻结四档裁决

### 4.1 五个双种子模型（各 512 轨）主指标对比矩阵

> **M2-Final\* 混合后端显式披露**：`E1`、`A4a`、`M1-Final`、`A4d-Final` 全部 `2,048` 轨均在本地 Apple M5 Pro MLX 8-bit 同后端执行；`M2-Final*` 的 S1 前 202 轨（`0..201`）为本地 MLX 8-bit，S1 后 54 轨（`202..255`）与 S2 全部 256 轨为 Colab L4 原生 FP8 8-bit。下文同时提供严格同后端 `MLX-202` 子集对照。

| 模型（512 轨双种子） | **双种子 `R_succ`** (95% CI) | S1 / S2 | `BothWin` / `Pass@2` | **WrongBuy** | TargetBuyFail | **NonBuy** | **`multi_opt` (62)** | **`single_opt` (194)** | 重复子页/256 | 首搜真实价噪 | `E1稳胜→未买` (S1/S2) | `E1双败→BothWin` | 均步 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1-SFT`** | `60.94%` `[55.86, 66.02]` | `60.55 / 61.33` | `120 / 192` | `24.41%` | `8.59%` | `6.05%` | `41.94%` | `67.01%` | `16.5` | `25.00%` | `0 / 0` | `0` | `5.99` |
| **`E1-A4a`** | `62.50%` `[57.62, 67.58]` | `60.94 / 64.06` | `124 / 196` | `23.83%` | `8.40%` | `5.27%` | **`55.65%`** | `64.69%` | `22.0` | `24.02%` | `1 / 2` | `3` | `5.71` |
| **`A4d-Final` (本轮)** | **`63.67%`** `[58.79, 68.55]` | **`64.84 / 62.50`** | **`126 / 200`** | **`20.51%`** | `8.40%` | **`7.42%`** | **`52.42%`** | **`67.27%`** | **`45.0`** *(33/57)* | **`23.83%`** | **`6 / 4`** | **`7`** | **`5.94`** |
| **`M1-Final`** | `58.01%` `[52.73, 63.28]` | `60.55 / 55.47` | `116 / 181` | `12.30%` | `8.59%` | `21.09%` | `48.39%` | `61.08%` | `154.5` | `39.84%` | `17 / 13` | `11` | `9.15` |
| **`M2-Final*`** *(混合)* | `58.40%` `[53.52, 63.28]` | `56.64 / 60.16` | `109 / 190` | `12.89%` | `6.05%` | `22.66%` | `53.23%` | `60.05%` | `128.5` | `39.65%` | `22 / 11` | `10` | `9.05` |

### 4.2 全部 8 模型 Schedule 1（256 轨）与严格同后端 `MLX-202` 子集对比

| 模型 (S1, `base_seed=1`) | 全量 256 轨 `R_succ` (95% CI) | S1 WrongBuy / NonBuy | 严格同后端 `MLX-202` (`0..201`) `R_succ` | 相对 A4d S1 配对差值 (256 轨) |
| :--- | :---: | :---: | :---: | :--- |
| **`E0-Base`** | `51.56%` `[45.70, 57.42]` | `21.09% / 17.97%` | — | A4d `+13.28 pp` `[+6.64, +19.92]`, McNemar `p=0.00015` |
| **`E1-SFT`** | `60.55%` `[54.30, 66.41]` | `25.78% / 6.25%` | `58.91%` `[51.98, 65.84]` | A4d `+4.30 pp` `[-1.56, +10.16]`, `p=0.193` |
| **`E1-A4a`** | `60.94%` `[55.08, 66.80]` | `25.78% / 4.69%` | `58.42%` `[51.49, 65.35]` | A4d `+3.91 pp` `[-2.34, +10.16]`, `p=0.282` |
| **`M1-31`** | `57.42%` `[51.56, 63.28]` | `17.58% / 16.41%` | `55.45%` `[48.51, 62.38]` | A4d **`+7.42 pp`** `[+1.56, +13.28]`, **`p=0.018`** |
| **`M2-30`** | `59.38%` `[53.52, 65.62]` | `15.62% / 16.80%` | `58.91%` `[51.98, 65.84]` | A4d `+5.47 pp` `[-0.78, +11.72]`, `p=0.114` |
| **`M1-Final`** | `60.55%` `[54.69, 66.41]` | `10.94% / 21.09%` | `62.38%` `[55.94, 68.81]` | A4d `+4.30 pp` `[-1.56, +10.16]`, `p=0.200` |
| **`M2-Final*`** | `56.64%` `[50.78, 62.89]` | `14.84% / 21.09%` | `55.94%` `[49.01, 62.87]` | A4d **`+8.20 pp`** `[+1.56, +14.84]` (`MLX-202`: `+7.43 pp` `[-0.50, +14.85]`) |
| **`A4d-Final` (本轮)** | **`64.84%`** `[58.98, 70.70]` | **`19.53% / 8.98%`** | **`63.37%`** `[56.93, 69.80]` | **全 8 模型及严格 MLX-202 均居首位** |

### 4.3 题级聚类 Bootstrap 95% CI（512 轨配对差值）

| 配对比较（512 轨双种子） | `Δ R_succ` (95% CI) | `Δ NonBuy` (95% CI) | `Δ WrongBuy` (95% CI) | `Δ multi_opt` (95% CI) | `Δ single_opt` (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`A4d vs E1`** | `+2.73 pp` `[-1.56, +7.23]` | `+1.37 pp` `[-1.37, +4.10]` | `-3.91 pp` `[-8.01, +0.20]` | **`+10.48 pp`** **`[+2.42, +18.55]` ★** | `+0.26 pp` `[-4.90, +5.41]` |
| **`A4d vs A4a`** | `+1.17 pp` `[-3.12, +5.47]` | `+2.15 pp` `[-0.20, +4.49]` | `-3.32 pp` `[-7.03, +0.59]` | `-3.23 pp` `[-12.10, +5.65]` | `+2.58 pp` `[-2.32, +7.47]` |
| **`A4d vs M1-Final`** | **`+5.66 pp`** **`[+1.37, +10.16]` ★** | **`-13.67 pp`** **`[-17.58, -9.77]` ★** | `+8.20 pp` `[+4.49, +12.11]` ★ | `+4.03 pp` `[-5.65, +13.71]` | **`+6.19 pp`** **`[+1.29, +11.08]` ★** |
| **`A4d vs M2-Final*`** | **`+5.27 pp`** **`[+0.78, +9.57]` ★** | **`-15.23 pp`** **`[-19.34, -11.33]` ★** | `+7.62 pp` `[+3.52, +11.91]` ★ | `-0.81 pp` | `+7.22 pp` |

*(注：★ 表示 95% 题级聚类 Bootstrap CI 不跨零。)*

### 4.4 能力机制漏斗、固定难度切片与 4×4 双通道分解

1. **到达目标品漏斗（双种子 512 轨）**：
   - **`P(Reach Target)`**：`A4d` 达 **`75.00%`**（S1 `75.39%` / S2 `74.61%`），居全部模型首位（`E1 72.46%`、`A4a 72.85%`、`M1-Final 72.46%`、`M2-Final* 70.90%`）。
   - **`P(Buy | Reach)`**：`A4d` 达 **`96.88%`**（S1 `96.89%` / S2 `96.86%`），几乎完全恢复 `E1`（`97.31%`）的果断收束能力，彻底扭转 `M1-Final`（`91.37%`）与 `M2-Final*`（`90.64%`）的到达后犹豫停滞。
   - **`P(Success | Reach)`**：`A4d` 达 **`84.11%`**（vs `E1 83.29%`、`M1-Final 78.71%`）。
   - **正确目标误退出**：S1 `13` 次 / S2 `4` 次（合计 `17` 次，低于 `E1` `20` 次与 `M1-Final` `25` 次）。
2. **4×4 双通道（`WB→S` vs `S→NB`，双种子 512 轨）**：
   - **`E1 → M1-Final`**：`WB→S = 43`，但 `S→NB = 47`（反噬超过挽回，净值 `-15` 轨）。
   - **`E1 → A4a`**：`WB→S = 36`，`S→NB = 8`（净值 `+8` 轨，但 `single_opt` 回撤 `-2.32 pp`）。
   - **`E1 → A4d-Final`**：**`WB→S = 47`**（超过 `M1-Final` 的 `43`！），而 **`S→NB = 14`**（较 `M1-Final` 大幅压缩 **`-70.2%`**），净增 **`+14` 轨（`+2.73 pp`）**。
   - **`M1-Final → A4d-Final`**：`NB→S = 47` vs `S→NB = 8`，净增 **`+29` 轨（`+5.66 pp`）**，说明 A4d 精准解除了高剂量造成的非购买停滞并把其中 47 条停滞轨转化为真实成功购买。
3. **关键固定切片表现（双种子 512 轨）**：
   - `opt_exceeds_budget (79 题)`：`A4d 59.5%` > `A4a 57.0%` > `E1 51.9%` > `M1-Final 49.4%` > `M2-Final* 48.7%`（全模型最高，`+7.6 pp` vs E1）。
   - `has_single_val_group (64 题)`：`A4d 59.4%` vs `E1 56.2%`、`M1-Final 57.0%`。
   - `E1 稳胜 120 题`：`A4d` 保持率 `86.2%`（`S1→NB=6, S2→NB=4`，远优于 `M1-Final 79.2% [17/13]` 与 `M2-Final* 80.0% [22/11]`）。
   - `E1 单种子波动 72 题`：`A4d 59.0%`（全模型最高，vs `E1 50.0%`、`A4a 56.2%`、`M1-Final 52.1%`）。
   - `E1 双败 64 题`：`A4d` 成功率 `26.6%`，实现 **`7` 题转为双种子均胜（`BothWin`）**（vs `A4a 3` 题）。
   - `rep64 (64 题)`：`A4d 64.1%`（全模型最高）；`smoke32 (32 题)`：`A4d 50.0%`（小样本波动提示不可依赖 32 题切片做裁决）。

### 4.5 预冻结四档裁决执行结果（优先级：Tier 4 → Tier 1 → Tier 2 → Tier 3）

严格按 [`A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json`](../../experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json) 逐项自动核验（[`stage_a4d_verdict.json`](../../experiments/phase2/stage_a4d/analysis/stage_a4d_verdict.json)）：

| 优先级与门禁条款 | 预冻结门槛 | **`A4d-Final` 实测值** | 核验状态 |
| :--- | :---: | :---: | :---: |
| **Tier 4 否决 1**：`R_succ < 60.0%` | `< 60.0%` 触发 | **`63.67%`** | **CLEAR** |
| **Tier 4 否决 2**：`NonBuy > 10.0%` | `> 10.0%` 触发 | **`7.42%`** | **CLEAR** |
| **Tier 4 否决 3**：`E1稳胜120题 → NonBuy` 任一 Schedule `≥ 12` | `max(S1,S2) ≥ 12` 触发 | **`S1 = 6, S2 = 4` (`max=6`)** | **CLEAR** |
| **Tier 1 门禁 1**：`R_succ ≥ 62.5%` | `≥ 62.5%` | **`63.67%`** (`+1.17 pp` 余量) | **PASS** |
| **Tier 1 门禁 2**：`NonBuy ≤ 8.5%` | `≤ 8.5%` | **`7.42%`** (`-1.08 pp` 余量) | **PASS** |
| **Tier 1 门禁 3**：`WrongBuy ≤ 21.5%` | `≤ 21.5%` | **`20.51%`** (`-0.99 pp` 余量) | **PASS** |
| **Tier 1 门禁 4**：`multi_opt R_succ ≥ 50.0%` | `≥ 50.0%` | **`52.42%`** (`+2.42 pp` 余量) | **PASS** |
| **Tier 1 门禁 5**：`single_opt R_succ ≥ 64.0%` | `≥ 64.0%` | **`67.27%`** (`+3.27 pp` 余量) | **PASS** |
| **Tier 1 门禁 6**：`repeat_same_subpage_clicks` 均值 `≤ 45.0 / 256` | `≤ 45.0` | **`45.0`**（S1 `33` / S2 `57`，**精确压线，0 余量**） | **PASS（压线）** |
| **Tier 1 门禁 7**：首搜真实价格噪声率 `≤ 25.0%` | `≤ 25.0%` | **`23.83%`**（旧正则口径 `25.00%`） | **PASS** |

> **裁决结论**：Tier 4 三项否决全部未触发，Tier 1 七项门禁 7/7 全部通过，正式归入 **第一档（`Tier_1_Promote_Primary_Stage_C_Init`）**。须重点提示的边界风险为：**重复子页点击均值 `45.0 / 256`（S1=33, S2=57）恰好压线**，且仍高于 E1 的 `16.5 / 256`，表明在 Harness V2.2 未拦截重复子页的环境下，残余子页复查倾向仍需交由 Stage C Online RL 步数/终局奖励（或经授权的 Harness V2.3 M4）继续根治。

### 4.6 对六个核心研究问题的直接回答

1. **无损、完整衰减的低剂量 SFT 是否保持正常购买与收束能力？** — **是**。`P(Buy|Reach)` 达 `96.88%`（vs `E1 97.31%`），`NonBuy` 控在 `7.42%`（较 `M1-Final` 显著下降 `-13.67 pp`），均步回落至 `5.94`。
2. **是否保留部分 A/B 类错品辨识和恢复收益？** — **是**。`WrongBuy` 从 `E1 24.41%` 降至 `20.51%`（`-3.91 pp`），`E1→A4d` 的 `WB→S` 挽回达 `47` 轨（高于 `M1-Final` 的 `43` 轨），`P(Reach)` 升至全模型最高的 `75.00%`。
3. **是否保留 C 类多规格收益？** — **强证据支持**。`multi_opt` 达 `52.42%`（相对 `E1` 统计显著提升 `+10.48 pp`, 95% CI `[+2.42, +18.55]`），且 `opt_exceeds_budget` 达全模型最高 `59.5%`，同时 `single_opt` 达 `67.27%` 零回撤。
4. **首搜价格噪声和重复子页问题是否受到遏制？** — **显著遏制但未彻底归零**。首搜真实价格噪声由 `M1-Final 39.84%` 压回 `23.83%`（略低于 `E1 25.00%`），重复子页点击由 `154.5 / 256` 压降 `-70.9%` 至 `45.0 / 256`（压线通过，但 S2 仍有 57 次，高于 E1 的 16.5 次）。
5. **历史稳胜题是否再次出现反噬？** — **大幅缓解但仍有少量残余**。`E1` 120 稳胜题中转为 `NonBuy` 仅 `6` 题（S1）/ `4` 题（S2），远低于 `M1-Final`（`17/13`）与 `M2-Final*`（`22/11`），总保持率达 `86.2%`。
6. **哪些假设获得支持，哪些仍无法解释？** — 联合组合方案（精准清洗 + 无损同步 offload + 低剂量完整衰减）确实打破了此前高剂量 M1/M2 的“高未买反噬”僵局，在 `Dev-SP-256` 上创下 Stage A 最高综合表现；但因 A4d 同时改变了数据清洗、训练剂量（`6.5e-6`, `62` 步）与训练种子（`20261222`），**无法单独分离清洗收益、剂量收益与随机种子各自的因果占比**，也无法解释为何 S2 在无显著步数暴涨时重复子页点击升至 `57` 次（主要集中于极少数卡滞长尾题）。

### 4.7 代表性原生轨迹案例摘要

完整 16 个代表性案例见 [`stage_a4d_full_analysis.json`](../../experiments/phase2/stage_a4d/analysis/stage_a4d_full_analysis.json) 及交互浏览器 [`interactive_task_explorer_stage_a_final.html`](../../experiments/phase2/stage_a4d/figures/interactive_task_explorer_stage_a_final.html)：

- **正向挽回（错品退出 + 多规格收束，`744126412319`）**：E1 S1 误买 5ml 错品，M1-Final S1 用带价噪声查询陷入 26 步检索死循环；A4d S1 误入错品 `904881935682` 后识别规格不符，果断 `click[< prev]` 退出并切入目标品 `744126412319`，准确选中 `02#自然色` 与 `30g` 后 8 步成功购买（S2 5 步成功）。
- **正向突破（E1 双败 → A4d 双种子均胜，`771722702696` & `918459141365`）**：E1 双种子均买错推车/错规格铅丝，M1-Final 双双卡在 26–30 步未购买；A4d 双种子均在 4 步内精准命中目标品并一次完成购买。
- **稳胜保护（`870738369013` & `717595877278`）**：M1-Final 在这两道 E1 稳胜题上分别因重复子页核验与超长带价查询停滞于 29–30 步未购买，A4d 双种子完全保持 4–5 步极速精准购买。
- **负向反噬（诚实暴露残余弱点，`899987259674` & `929528243295`）**：在 `929528243295`（商用方冰制冰机）上，A4d S1/S2 分别因检索过宽与子页复查在 27–30 步未购买，暴露出极少数任务上残留的过度谨慎倾向。
- **顽固双败（`612865296386` & `603371072908`）**：跨 `E1 / A4a / M1 / A4d` 均双败（全 4 MLX 模型共同双败共 `32` 题左右），体现离线模仿学习的残余难例边界，需留待 Stage C Online RL 探索突破。

---

## 五、本轮可视化资产与 Colab GPU 五项核账

### 5.1 本轮新增图表与交互浏览器
- [`fig01_dev256_per_task_heatmap_8models.png`](../../experiments/phase2/stage_a4d/figures/fig01_dev256_per_task_heatmap_8models.png)（8 模型 × 13 运行 3,328 轨逐题热图）
- [`fig02_4x4_transitions_and_dual_channels_a4d.png`](../../experiments/phase2/stage_a4d/figures/fig02_4x4_transitions_and_dual_channels_a4d.png)（4×4 终局翻转矩阵与双通道净效应）
- [`fig03_dose_behavior_frontier_stage_a_final.png`](../../experiments/phase2/stage_a4d/figures/fig03_dose_behavior_frontier_stage_a_final.png)（剂量 `‖ΔW‖` — 行为前沿）
- [`fig04_data_cleaning_and_5model_nll.png`](../../experiments/phase2/stage_a4d/figures/fig04_data_cleaning_and_5model_nll.png)（数据语义清洗前后对比与 5 模型公共 267 题 NLL）
- [`fig05_capability_slices_and_verdict_dashboard.png`](../../experiments/phase2/stage_a4d/figures/fig05_capability_slices_and_verdict_dashboard.png)（6 大固定切片对比与预冻结四档裁决仪表板）
- [`interactive_task_explorer_stage_a_final.html`](../../experiments/phase2/stage_a4d/figures/interactive_task_explorer_stage_a_final.html)（自包含 256 题 × 13 运行交互式逐题浏览器）

### 5.2 Colab GPU 五项正式核账

| 核账项目 | 实测结果 |
| :--- | :--- |
| **1. GPU 启动次数** | **`2` 次**（① 1 次极短 `T4` 连通性诊断探针 `a4d-probe-t4`；② 1 次正式 `L4` 训练与 NLL 会话 `a4d-train-gpu` / `gpu-l4-s-ass1b0-3jlpbkyk53uiw`；另有 1 次 `0 CU` 纯 CPU 冒烟 `a4d-smoke-cpu` 及若干 0 分配 503 轮询） |
| **2. 使用的 GPU 型号** | `NVIDIA T4`（连通性探针）、`NVIDIA L4 (22.03 GiB)`（正式无损训练 + 公共 267 题 NLL） |
| **3. GPU 工作时长** | ① `T4` 探针：`< 3s`；② `L4` 正式运行：**`1h 23m 53s`**（`5,028s`，UTC `09:22:40Z–10:46:31Z`，其中 62 步训练 `69m 02s` + 公共 267 题 NLL `10m 17s` + 下载/门禁/持久化 `4m 34s`）；**累计 GPU 时长 `1h 23m 56s`** |
| **4. 消耗的计算单元** | 本次 `L4` 正式训练与 NLL 实耗 **`3.69 CU`**（`959.72 → 956.03 CU`，低于 `5.0 CU` 预算上限；`T4` 探针 `0.00 CU`；自本轮开工基线 `959.74 → 956.03 CU` 含 `0.02 CU` 网页端短时 High-RAM CPU，总计差额 `3.71 CU`） |
| **5. 目前剩余的计算单元** | **`956.03 CU`**（已核实 `colab sessions` 活跃实例 **`0`**，`Usage rate: 0.00/hr`） |
