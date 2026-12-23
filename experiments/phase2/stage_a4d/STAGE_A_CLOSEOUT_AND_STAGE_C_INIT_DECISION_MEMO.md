# Stage A 最终收官与 Stage C Online RL 初始策略决策备忘录（PI Decision Memo）

- **日期**：2026-12-22
- **状态**：**STOPPED AT STAGE A FINAL CLOSEOUT REVIEW GATE — 等待负责人对 Stage C Online RL 方案的进一步授权**
- **依据证据**：
  - 正式训练与评测报告：[`docs/phase2/STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md`](../../../docs/phase2/STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md)
  - Stage A 最终研究总结：[`docs/phase2/STAGE_A_FINAL_RESEARCH_SUMMARY.md`](../../../docs/phase2/STAGE_A_FINAL_RESEARCH_SUMMARY.md)
  - 机器可读裁决与全量统计：[`analysis/stage_a4d_verdict.json`](./analysis/stage_a4d_verdict.json)、[`analysis/stage_a4d_full_analysis.json`](./analysis/stage_a4d_full_analysis.json)

---

## 一、正式裁决与核心推荐

依据预冻结四档裁决合同（[`contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json`](./contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json)，优先级 `Tier 4 → Tier 1 → Tier 2 → Tier 3`，零事后改阈值）：

- **正式档位**：**第一档（`Tier_1_Promote_Primary_Stage_C_Init`）**
  - Tier 4 三项否决全部 **CLEAR**（`R_succ=63.67%`、`NonBuy=7.42%`、`E1稳胜120→NonBuy` 为 `S1=6 / S2=4 < 12`）。
  - Tier 1 七项门禁 **7/7 全部 PASS**：
    1. `R_succ = 63.67% ≥ 62.5%`（`326/512`，S1 `64.84%` / S2 `62.50%`，95% CI `[58.79%, 68.55%]`）
    2. `NonBuy = 7.42% ≤ 8.5%`（较 `M1-Final 21.09%` 显著降低 `-13.67 pp`）
    3. `WrongBuy = 20.51% ≤ 21.5%`（较 `E1 24.41%` 降低 `-3.91 pp`）
    4. `multi_opt R_succ = 52.42% ≥ 50.0%`（相对 `E1 41.94%` 统计显著提升 **`+10.48 pp`**, CI `[+2.42, +18.55]`）
    5. `single_opt R_succ = 67.27% ≥ 64.0%`（相对 `E1 67.01%` 零回撤，相对 `M1-Final` 显著提升 `+6.19 pp`）
    6. `repeat_same_subpage_clicks = 45.0 / 256 ≤ 45.0`（S1 `33` / S2 `57`，**精确压线通过**）
    7. `turn0_real_price_noise = 23.83% ≤ 25.0%`（较 `M1-Final 39.84%` 降低 `-16.01 pp`）

### 推荐的 Stage C RL 初始策略配置（含 `A4d-Step31` 补充校准对照）
1. **预绑定正式第一档主初始策略**：**`E1-A4d-SurgicalClean-LowDose`（`A4d-Final`, `step_062`）**
   - 权威权重（HF 私有仓已回读验证）：`stage_a4d/a4d_final_v1/checkpoints/final`（`adapter_model.safetensors` SHA-256 `f66e055c47ba9bfba385e693a9fffd08bb21ec358b24e7de7954074de3843732`）。
   - 核心优势：唯一严格按预冻结合同 **7/7 通过 Tier 1**（`R_succ 63.67%`, `Pass@2 200/256 = 78.1%`, `WrongBuy 20.51%`, `T0PN 23.83%`, `opt_exceeds_budget 59.5%`, `EOS NLL 1.8e-5`）；唯需关注重复子页点击 `45.0 / 256`（S1=33/S2=57）压线。
2. **追加授权中期校准备选主起点**：**`E1-A4d-SurgicalClean-LowDose-Step031`（`A4d-Step31`, `Epoch 1 / step_031`, `‖ΔW‖=0.281`）**
   - 权威权重（HF 私有仓已备份校验）：`stage_a4d/a4d_final_v1/checkpoints/step_031`（`adapter_model.safetensors` SHA-256 `b1ca213107a7a6917f4f2b08c523d1af6d934cc97c4e2ebe5bb85ff73800c345`）。
   - 核心亮点：双种子 512 轨达到全 Stage A 最高 **`R_succ = 64.06%`**（S1 `63.67%` / S2 `64.45%`, CI `[58.98%, 69.14%]`）、最高 **`BothWin = 131`**、最高 **`single_opt = 67.53%`**、最高 **`P(Reach) = 76.17%`**、最高 **`E1稳胜120保持率 = 89.6%`（`S1/S2→NB = 4/2`）**、`multi_opt = 53.23% (+11.29 pp 显著)`、**`NonBuy = 6.25%`**，且**重复子页点击仅 `26.0 / 256`（S1=33/S2=19），比 `A4d-Final` 低 `-42.2%` 完全无压线风险**；机械对照 Tier 1 规则时仅首搜价噪 `129/512 = 25.20%` 距 `25.00%` 差 1 轨。
   - **选型建议**：遵循合同严谨性，正式裁决仍记录为 `A4d-Final`（Tier 1）；但在进入 Stage C Online RL 时，若负责人优先看重**更低的非购买率与子页循环洁净度及更高跨种子稳定性**，授权改用 **`A4d-Step31`** 作为实际 RL 起始权重同样具备极强实证依据（两者均为 `‖ΔW‖ ∈ [0.28, 0.37]` 稳健低剂量平台上的近等价点，配对差仅 `+0.39 pp`, CI `[-3.71, +4.49]`）。
3. **锚点对照起点（Anchor Control）**：**冻结 Phase I `E1`**
   - 保留 `E1` 作为 Stage C 实验矩阵中的标准对照锚点，确保后续 RL 报告既能衡量“相对 A4d 的增益”，也能衡量“相对 Phase I 冻结基线的总增益”。

---

## 二、负责人审阅须重点关注的三项风险与证据边界

1. **压线风险（重复子页点击 `45.0 / 256`）**：S1 为 `33` 次、S2 为 `57` 次，均值 `45.0` 恰好踩在 `≤ 45.0` 门禁线上且高于 `E1` 的 `16.5`。这说明 `A4d-Final` 虽大幅收敛了 M1/M2 的子页循环，但尚未根除。建议在 Stage C Online RL 中配合终局未买惩罚/步数惩罚（或独立对照评估 Harness V2.3 M4 重复子页拦截）重点治理。
2. **统计显著性与多因素归因边界**：`A4d-Final vs E1` 全量 `+2.73 pp` 的 95% CI `[-1.56, +7.23]` 仍跨零（属工程门禁达标 + `multi_opt` 显著 + 相对 M1/M2 全量显著）；此外 A4d 同时改动了数据清洗、训练剂量与种子 `20261222`，不宣称单一因素的独立因果效应。
3. **停止纪律**：Stage A 离线数据生产与 SFT 迭代已**彻底结束**，不自动启动任何追加 SFT 或 Stage C RL 训练。

---

## 三、待负责人批复的下一阶段决策点（Stage C 准入）

请负责人审阅本批交付物后批复以下决策：
1. 是否正式批准以 **`A4d-Final`** 为 Stage C Online RL 主初始策略（保留冻结 **`E1`** 作为锚点对照）？
2. Stage C Online RL 的环境与 Harness 基线是否继续锁定冻结 **Harness V2.2**，还是在单独对照后升级启用包含重复子页拦截的 **Harness V2.3**？
3. 是否授权基于既有在线 RL 研究方案进入 Stage C 工程准备与冒烟验证阶段？
