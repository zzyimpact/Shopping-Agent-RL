# Phase II — Stage A4d 正式批准执行方案（Approved Experiment Plan）

- **文档状态**：**APPROVED FOR FORMAL EXECUTION（Stage A4d 正式批准执行方案）**
- **批准日期**：2026-12-22
- **版本关系**：取代设计阶段草案 [`STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md`](STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md)（原提案及 `*_DRAFT.json` 完整保留只读历史记录，不做覆盖）
- **机器可读正式合同**：
  - 训练合同：[`experiments/phase2/stage_a4d/contracts/A4D_APPROVED_TRAINING_CONTRACT.json`](../../experiments/phase2/stage_a4d/contracts/A4D_APPROVED_TRAINING_CONTRACT.json)
  - 评测与预冻结停止合同：[`experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json`](../../experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json)
- **定位与永久停止红线**：本实验为 **Stage A 最后一次有效正式离线 SFT 实验**。本轮不启动新学生数据采样或 Teacher 数据生产、不开启 SFT 超参搜索、不执行 `M3`、不启动 Stage C RL 训练、不接触 `Milestone-TEST-1343` 或 `Fresh Holdout`。无论结果落入哪一档位，完成后均永久收官 Stage A 离线 SFT，等待负责人对 Stage C Online RL 方案的授权。

---

## 一、对上一轮设计草案的关键修正摘要（负责人裁决优先）

| 序号 | 修正维度 | 上一轮 Draft 偏差 | 本正式 Approved Plan 权威裁决 |
| ---: | :--- | :--- | :--- |
| 1 | **LoRA 拓扑与起点** | 误写为 `r=16, alpha=32, dropout=0.05`, 7 模块 Attention+MLP | 核实冻结 Phase I `E1` `adapter_config.json` 与 A4b `M1/M2` resolved config，严格采用 **`adapter_continue`, `r=8, alpha=16, dropout=0.0`, `q_proj/k_proj/v_proj/o_proj`**（`288` 个 LoRA 张量，`7,667,712` 可训参数） |
| 2 | **训练随机种子** | 误写为 `seed=42` | 正式采用 **`seed=20261222`**（`data_seed=20261222`，全面绑定 Python/NumPy/PyTorch/Trainer；严禁使用 `42` 或 `1`） |
| 3 | **优化器与 Warmup** | 误写 `weight_decay=0.01`，仅设 `warmup_ratio=0.032` | 核实 A4b `M1` `optimizer.pt` 真实值，沿用 **`weight_decay=0.0`, `adamw_torch`, `betas=(0.9,0.999)`, `eps=1e-8`, `max_grad_norm=1.0`**；显式设置 **`warmup_steps=2`**（`warmup_ratio=0.0`）杜绝框架取整差异 |
| 4 | **数据视图有限语义复核** | Draft 存在正则误判 `mp_15 (F-34-6-38)`、漏检 `hist_a31_066 (12300)`、基于事后 `target_asin` 过度掩码历史探索及误掩码 3 条 Teacher 记录的 5 个二次子页轮 | 冻结 **`View-A4d-SurgicalClean-248-rev1`**（`approved_for_formal_training`，仅限 Stage A4d）：修复 `F-34-6-38` 误判与 `12300` 漏检；**100% 保留全部 `158` 条 Teacher 记录及其全部已审监督轮（0 新增 Teacher 掩码）**；严格按动作发生时可见信息仅掩码 3 处导航错配 + 1 处点击前即冗余的二次子页（`hist_a31_002` T4）+ 全部真实含价搜索轮（52 Turn-0 + 7 历史改写）；改用 **3-for-3** 干净全监督替换（保留 `mp_07` 与 `mp_15`，换出 `mp_09/11/14`，换入 `mp_20/nt1_06/nt1_07`） |
| 5 | **评测 Schedule 2 种子与生成参数** | Draft 误写 `Schedule 2 base_seed=2` 与 `top_p=0.95`，且设 S1 分数熔断 | 严格对齐冻结 `phase2_dev_mlx_v2_2.yaml`：**`Schedule 1 base_seed=1` + `Schedule 2 base_seed=1001`**（512 轨），`temp=0.7, top_p=0.8, top_k=20, min_p=0.0, max_new_tokens=512, max_context=32768`；**取消按 S1 分数决定是否跑 S2**，无条件跑完双种子 512 轨（仅真实故障/安全风险/负责人中止例外） |
| 6 | **本地 GPU 散热纪律** | Draft 沿用 30m 活跃 / 5m 休息 | 按负责人新增决策升级为 **每约 15 分钟活跃休息 3 分钟**（`--thermal-rest-interval-s 900 --thermal-rest-duration-s 180`），严格在完整 Episode 落盘边界执行 |
| 7 | **四档裁决优先级与口径** | Draft 区间存在重叠与空洞 | 采用明确无歧义优先级：**先判第四档 → 再判第一档 → 再判第二档 → 其余有效完整结果归第三档**，训前绑定全部指标公式与分母 |
| 8 | **研究归因边界** | — | 显式声明：A4d **同时改变数据清洗、训练剂量与新随机种子（`20261222`）**，检验的是**最终组合方案有效性**，不是分离数据清洗收益、学习率收益与随机种子影响的单变量消融实验 |

---

## 二、正式冻结训练视图绑定（WP-A4d.2）

- **视图名称**：`View-A4d-SurgicalClean-248-rev1`（`approval_status = "approved_for_formal_training"`，仅限 Stage A4d）
- **母库路径与 SHA-256**：`experiments/phase2/stage_a4d/data/master_pool_a4d_surgical_clean_rev1.jsonl`（`6c0bc62e01d998c5921ec6d77ecb25f955ecd78ce5bff0d12326dfce230dbea1`）
- **选择清单路径与 SHA-256**：`experiments/phase2/stage_a4d/data/selection_manifest_view_a4d_surgical_clean_248_rev1.json`（`928bd5195af92341548f2fcc88fef0b58e8f47f242971308f1f015a363084959`）
- **治理与干跑验证**：`N = 248` 独立任务、`248` 唯一标题簇、`0` 治理违规、`0` Heldout-19 重叠、`0` 全掩码样本、`0` 未掩码实质缺陷、`0` 超长截断（三模板 `max_seq_len = 18,767 <= 32,768`）；`empty_think_all_turns` 投影哈希 `079a375cc6fe8b9da250179c380b0685290aa65b0731d7e3f61cfd5cc26ccfdc`。
- **监督构成（每 Epoch）**：`924` 有效监督轮 / `512` 掩码轮 / `93,459` 有效监督 Token（`Thought 80,716 [86.37%]` / `Action 11,819 [12.65%]` / `EOS 924 [0.99%]`；总输入 `1,312,768` tok）；2.0 Epoch 累计 `496` 样本曝光、`186,918` 有效监督 Token、`2,625,536` 输入 Token。
- **纯净度**：参与 Loss 的 Turn-0 首搜真实价噪 **`0 / 36 (0.0%)`**（保留合法型号 `F-34-6-38`）；参与 Loss 的查询改写真实价噪 **`0 / 54 (0.0%)`**；详情页训练监督构成（非模型直接动作概率）`Buy:Exit = 184:71 (2.592:1)`，首次进入商品 Item #1 训练监督构成 `85:66 (1.288:1)`；详细逐记录逐轮账本见 [`a4d_final_data_quality_audit_ledger.json`](../../experiments/phase2/stage_a4d/data/a4d_final_data_quality_audit_ledger.json)。

---

## 三、正式无损训练与远程 GPU 执行合同（WP-A4d.3 & WP-A4d.4）

- **算力授权**：纯 CPU 冒烟验证（`0 CU`）通过后，直接申请 **Colab NVIDIA L4（22.03 GiB）**（不尝试 T4）；预计约 **`3.8 CU`**，硬上限 **`5.0 CU`**。
- **核心参数**：冻结 `Qwen/Qwen3-8B` BF16 + 原始冻结 Phase I `E1` Adapter（`7669546d...`）→ `adapter_continue`（`r=8, alpha=16, dropout=0.0, q/k/v/o_proj`, `288` 张量）→ `EffBS=8 (1×8)`, `2.0 Epochs = 62 steps`, `peak_lr = 6.5e-6`, `warmup_steps = 2`, `linear` 完整衰减至 `0`（精确累计 `∑lr = 2.015e-4`），`optim=adamw_torch, weight_decay=0.0, max_grad_norm=1.0`, `seed = data_seed = 20261222`, `empty_think_all_turns`, 同步 `torch.autograd.graph.save_on_cpu(pin_memory=True)`（硬禁用 TRL 异步 offload）。
- **训前 Fail-Closed 门禁**：起点 Base & E1 Adapter SHA-256 精确匹配；288 LoRA 张量与拓扑核验；真实样本 BF16 无 offload vs 同步 `save_on_cpu` 梯度一致性校验 **`grad_cosine >= 0.9999`**（FP64 精确计算）且 `|loss_diff| <= 1e-4`；最长样本（`18,767` tok）显存校验。
- **持久化优先顺序**：`step_031`（Epoch 1）训中实时备份 HF；`step_062`（`checkpoints/final`）训完立即本地重载验真（`max_abs_diff == 0.0`）→ 完整性校验 → 上传私有 HF 仓 → 强制重新下载 SHA-256 回读验真 → **全部通过后再执行公共 267 题 NLL 诊断**（严格区分 `View3-119`、`A3.2-New-129`、`Heldout-19`，不得将全部 267 题称为 Heldout）。

---

## 四、本地 MLX 8-bit 双种子评测与预冻结四档裁决规则（WP-A4d.5 & WP-A4d.6）

- **模型转换与验真**：合并原始 `Qwen3-8B` BF16 + 经 HF 回读验真的 `checkpoints/final`，按与历史实验完全一致的 `q_bits=8, q_group_size=64` 转换为本地 MLX 8-bit 模型并保留完整 SHA-256 绑定。
- **评测协议**：`Dev-SP-256 v1.1` + 冻结 `Harness V2.2 (v2.2-v2_default)`（不修改 M4、不引入 V2.3）+ `Schedule 1 (base_seed=1)` & `Schedule 2 (base_seed=1001)` = **512 轨** + 散热保护 `--thermal-rest-interval-s 900 --thermal-rest-duration-s 180`（记录全部散热事件、热状态与耗时）。
- **预冻结四档裁决规则（严格按 4 → 1 → 2 → 3 优先级判定，详见 JSON 合同）**：
  1. **第四档（明确拒绝 A4d 升格）**：满足任一：`R_succ < 60.0%`；或 `NonBuy > 10.0%`；或在固定 `E1` 双种子均胜 120 题中任一 Schedule 出现 `≥ 12` 题转为 `NonBuy`。
  2. **第一档（推荐 A4d 作为 Stage C RL 主初始策略）**：未触发第四档且同时满足：`R_succ ≥ 62.5%`、`NonBuy ≤ 8.5%`、`WrongBuy ≤ 21.5%`、`multi_opt ≥ 50.0%`、`single_opt ≥ 64.0%`、重复子页点击均值 `≤ 45` 次/256轨、首搜真实价格噪声率 `≤ 25.0%`。
  3. **第二档（保留 A4d 为辅助 RL 起点，主起点仍为冻结 E1）**：未触发第四档且未达第一档，同时满足 `R_succ ≥ 60.5%`、`NonBuy ≤ 10.0%`，且至少满足一项结构性收益（`WrongBuy ≤ 20.5%` 或固定 `E1` 双败 64 题中 `≥ 6` 题转为双种子均胜 或 `multi_opt ≥ 50.0%`）。
  4. **第三档（不推荐 A4d 升格，主起点推荐冻结 E1）**：所有剩余有效完整双种子结果。
