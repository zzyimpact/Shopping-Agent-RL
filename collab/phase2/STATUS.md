# Phase II 统一工程状态与跨会话接管总入口（Stage A4d Final Closeout Completed · Stopped at Stage A Final Closeout Review Gate）

> **权威接管说明**：Phase II 唯一活跃主线为 **`main`**，本机默认工作目录为 **`/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL`**。已完成 **Phase II — Stage A4d：最后一次无损低剂量 SFT 正式训练、本地 MLX 8-bit 双种子评测与 Stage A 最终收官**（权威收官报告 [`docs/phase2/STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md`](../../docs/phase2/STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md)，Stage A 最终研究总结 [`docs/phase2/STAGE_A_FINAL_RESEARCH_SUMMARY.md`](../../docs/phase2/STAGE_A_FINAL_RESEARCH_SUMMARY.md)，负责人决策备忘录 [`experiments/phase2/stage_a4d/STAGE_A_CLOSEOUT_AND_STAGE_C_INIT_DECISION_MEMO.md`](../../experiments/phase2/stage_a4d/STAGE_A_CLOSEOUT_AND_STAGE_C_INIT_DECISION_MEMO.md)，正式批准方案 [`docs/phase2/STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md`](../../docs/phase2/STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md) 与完整产物目录 [`experiments/phase2/stage_a4d/README.md`](../../experiments/phase2/stage_a4d/README.md)）：本轮严格执行 **WP-A4d.1–WP-A4d.7**（**0 新学生采样、0 新 Teacher 生产、0 超参搜索、0 接触 `Milestone-TEST-1343` 或 `Fresh Holdout`、0 修改冻结资产**）。核心结果：(1) 完成 `View-A4d-SurgicalClean-248-rev1` 因果语义复核与正式冻结（`N=248` 独立题 / `248` 唯一簇、`924` 监督轮 / `93,459` 有效 Token，`0.0%` 首搜与改写真实价格噪声，`100%` 保留全部 158 条 Teacher 记录且 `0` 新增 Teacher 掩码，修复 `872242128131` `F-34-6-38` 假阳性与 `598008832610` `12300` 假阴性）；(2) 在 Colab **NVIDIA L4** 上以同步 `save_on_cpu`（FP64 梯度一致性 **`cos=0.999922`**, `abs_loss_diff=0.0`）完成精确 2.0 Ep / 62 steps（`peak_lr=6.5e-6, warmup_steps=2, ∑lr=0.0002015, seed=20261222`, `‖ΔW‖=0.365443`, `train_loss=1.1923`）正式训练，优先完成 `checkpoints/final` 本地重载（`max_abs_diff=0.0`）与 HF 强制回读 SHA-256 验真（`f66e055c...`），再完成公共 267 题 NLL 诊断（`Heldout-19=1.3412`, 健康无损 `EOS=1.8e-5`；本轮 GPU 启动 2 次［1 次 `<3s` T4 探针 + 1 次 `1h 23m 53s` L4 正式运行］，实耗 `3.69 CU`，余额 `956.03 CU`，活跃实例 `0`）；(3) 转换本地 Apple M5 Pro **MLX 8-bit (`q_bits=8, gs=64`)** 并以 15m/3m 散热纪律（共 11 次轮内 + 1 次跨轮冷却，0 热告警，0 基础设施错）完整完成 `Dev-SP-256 v1.1` 双种子 **512 轨**正式评测（`S1 base_seed=1`: `64.84%`, `S2 base_seed=1001`: `62.50%`, 联合双种子 **`63.67%`** `[58.79%, 68.55%]`, `BothWin=126`, `Pass@2=200`, `NonBuy=7.42%`, `WrongBuy=20.51%`, `multi_opt=52.42% [+10.48 pp 显著]`, `single_opt=67.27%`, `RepSub=45.0/256 [压线]`, `T0PN=23.83%`, `E1稳胜120→NonBuy=6/4`）；(4) 严格按预冻结四档规则（`Tier 4 → 1 → 2 → 3`）归入 **第一档（`Tier_1_Promote_Primary_Stage_C_Init`）**：推荐 **`A4d-Final`** 为 Stage C Online RL 主初始策略，保留冻结 **`E1`** 为锚点对照。**Stage A 离线数据扩量与 SFT 优化于此永久收官，现严格停止于 Stage A Final Closeout Review Gate，等待负责人对 Stage C Online RL 方案的正式授权。**

| 字段 | 当前状态 |
|---|---|
| **更新时间** | 2026-12-28 CST (+08:00) |
| **老师侧 V2.2 TEST 交接单** | [`FULLTEST_V22_EVAL_HANDOFF.md`](FULLTEST_V22_EVAL_HANDOFF.md)（`A4d-Step31 > E1 > E0`，输入 Release：`phase2-v22-fulltest-inputs-v1`，配置：[`configs/experiments/phase2_test_cuda_v2_2.yaml`](../../configs/experiments/phase2_test_cuda_v2_2.yaml)） |
| **老师侧 V2.2 TEST 进度** | 2026-12-30 10:46（sulab 时间）按老师要求暂停，可 `--resume`：`A4d-Step31` 77/1343、`E1` 114/1343、`E0` 43/672 + 77/671；未完成、未发布结果。脚本与续跑步骤见 [`scripts/sulab/phase2_v22_fulltest/README.md`](../../scripts/sulab/phase2_v22_fulltest/README.md) |
| **当前阶段** | **Phase II — Stage A4d Final Lossless Low-Dose SFT (Rev 1.1 含 A4d-Step31 双种子校准) · Stage A Permanently Closed** |
| **状态** | **STOPPED AT STAGE A FINAL CLOSEOUT REVIEW GATE（预绑定正式裁决：`A4d-Final` 第一档 Tier 1 [`63.67%`]；追加授权 Epoch-1 校准点 `A4d-Step31` 双种子实测 **`64.06%`** [`BothWin 131`, `NonBuy 6.25%`, `RepSub 26.0/256`, `E1稳胜保持 89.6%`]；建议负责人于两者中选定 Stage C RL 主起点并保留冻结 `E1` 为锚点对照；不再启动后续 SFT，严禁接触 TEST/Fresh Holdout）** |
| **唯一活跃项目目录** | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL` |
| **唯一活跃开发分支** | `main`（本地提交领先 `origin/main`，按规范维护本地版本记录） |
| **Harness V2.2 冻结版本** | `v2.2-v2_default`（代码冻结 commit：`c31475b`，评测执行代码基线：`438607e` / tag `phase2-harness-v2.2`，`harness_config_sha256`：`7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9`） |
| **历史 WP6 V2.1 追溯标签** | `phase2-wp6-v2.1`（commit `fd79f4d`） |
| **CPU ShopSim + Lucene 环境** | `/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python`（配套 OpenJDK 17） |
| **Apple GPU MLX 推理环境** | `/Users/zzy/Desktop/Coding/shop-rl/.venv-mlx-gpu/bin/python`（`mlx 0.32.5`, `mlx-lm 0.32.2`, Apple M5 Pro 24 GB） |
| **图表与统计 CPU 环境** | `/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu/bin/python` |

---

## 零-L、Phase II Stage A4d 正式无损低剂量 SFT 与 Stage A 最终收官摘要（2026-12-22）

- **权威正式训练与双种子收官主报告**：[`docs/phase2/STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md`](../../docs/phase2/STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md)
- **Stage A 最终研究总结报告**：[`docs/phase2/STAGE_A_FINAL_RESEARCH_SUMMARY.md`](../../docs/phase2/STAGE_A_FINAL_RESEARCH_SUMMARY.md)
- **Stage A 收官与 Stage C 初始策略决策备忘录**：[`experiments/phase2/stage_a4d/STAGE_A_CLOSEOUT_AND_STAGE_C_INIT_DECISION_MEMO.md`](../../experiments/phase2/stage_a4d/STAGE_A_CLOSEOUT_AND_STAGE_C_INIT_DECISION_MEMO.md)
- **正式批准方案与机器可读合同**：[`docs/phase2/STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md`](../../docs/phase2/STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md) · [`experiments/phase2/stage_a4d/contracts/A4D_APPROVED_TRAINING_CONTRACT.json`](../../experiments/phase2/stage_a4d/contracts/A4D_APPROVED_TRAINING_CONTRACT.json) · [`experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json`](../../experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json)
- **关键实证指标与资产索引**：[`experiments/phase2/stage_a4d/README.md`](../../experiments/phase2/stage_a4d/README.md) · 5 组新增图表（`fig01`–`fig05`）+ 8 模型 × 13 运行交互式逐题浏览器 [`experiments/phase2/stage_a4d/figures/interactive_task_explorer_stage_a_final.html`](../../experiments/phase2/stage_a4d/figures/interactive_task_explorer_stage_a_final.html)
- **双交付审阅压缩包**：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4d-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4d-Native-Traces.zip`（校验清单见 `experiments/phase2/stage_a4d/DELIVERY_ZIPS_MANIFEST_FINAL.json`）

---

## 零-K、Phase II Stage A4d 最后一次无损低剂量 SFT 实验设计审议与回顾报告 v1.1 修订完成摘要（2026-12-22，历史设计期归档）

- **权威实验设计主提案（完整回答 Q1–Q15）**：[`docs/phase2/STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md`](../../docs/phase2/STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md)
- **负责人快速决策备忘录**：[`experiments/phase2/stage_a4d/STAGE_A4D_PI_DECISION_MEMO.md`](../../experiments/phase2/stage_a4d/STAGE_A4D_PI_DECISION_MEMO.md)
- **综合回顾 `v1.1` 有限勘误与交叉审阅增补详录**：[`docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md`](../../docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md)
- **训练与评测合同草案及完整复现目录（Fail-Closed `draft_pending_stage_a4d_review_gate`）**：[`experiments/phase2/stage_a4d/contracts/A4D_TRAINING_EXPERIMENT_CONTRACT_DRAFT.json`](../../experiments/phase2/stage_a4d/contracts/A4D_TRAINING_EXPERIMENT_CONTRACT_DRAFT.json) · [`experiments/phase2/stage_a4d/contracts/A4D_EVALUATION_AND_STOPPING_CONTRACT_DRAFT.json`](../../experiments/phase2/stage_a4d/contracts/A4D_EVALUATION_AND_STOPPING_CONTRACT_DRAFT.json) · [`experiments/phase2/stage_a4d/README.md`](../../experiments/phase2/stage_a4d/README.md)
- **双交付审阅压缩包**：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4d-Design-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4d-Design-Evidence.zip`（校验清单见 `experiments/phase2/stage_a4d/DELIVERY_ZIPS_MANIFEST.json`）

---

## 零-J、Phase II Stage A 综合研究回顾与独立审议完成摘要（2026-12-21 · v1.1 同步于 2026-12-22）

- **权威综合研究主报告（12 章独立复盘）**：[`docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md`](../../docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md)
- **负责人快速审阅摘要**：[`STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md`](../../STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md)
- **独立路线决策备忘录、证据索引与复现工作区**：[`experiments/phase2/stage_a_retrospective/STAGE_A_NEXT_STEP_ROADMAP_MEMO.md`](../../experiments/phase2/stage_a_retrospective/STAGE_A_NEXT_STEP_ROADMAP_MEMO.md) · [`experiments/phase2/stage_a_retrospective/evidence_index.md`](../../experiments/phase2/stage_a_retrospective/evidence_index.md) · [`experiments/phase2/stage_a_retrospective/README.md`](../../experiments/phase2/stage_a_retrospective/README.md)
- **可视化与离线交互式浏览器**：6 张出版级 SVG/PDF/PNG 图表（`fig01`–`fig06`）+ [`experiments/phase2/stage_a_retrospective/figures/interactive_task_explorer.html`](../../experiments/phase2/stage_a_retrospective/figures/interactive_task_explorer.html)
- **双交付审阅压缩包**：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA-Retrospective-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA-Retrospective-Evidence.zip`（校验清单见 `experiments/phase2/stage_a_retrospective/DELIVERY_ZIPS_MANIFEST.json`）

---

## 零-I、Phase II Stage A4c 训练剂量校准（M1-31 & M2-30）完成摘要（2026-12-21）

- **权威研究主报告（完整回答 Q1–Q16）**：[`docs/phase2/STAGE_A4C_SFT_DOSE_CALIBRATION_REPORT.md`](../../docs/phase2/STAGE_A4C_SFT_DOSE_CALIBRATION_REPORT.md)
- **正式批准执行方案与机器可读合同**：[`docs/phase2/STAGE_A4C_APPROVED_EXPERIMENT_PLAN.md`](../../docs/phase2/STAGE_A4C_APPROVED_EXPERIMENT_PLAN.md) · [`experiments/phase2/stage_a4c/A4C_APPROVED_EXPERIMENT_CONTRACT.json`](../../experiments/phase2/stage_a4c/A4C_APPROVED_EXPERIMENT_CONTRACT.json)
- **Review Gate 决策备忘录、A4b 勘误与产物索引**：[`experiments/phase2/stage_a4c/STAGE_A4C_REVIEW_GATE_DECISION_MEMO.md`](../../experiments/phase2/stage_a4c/STAGE_A4C_REVIEW_GATE_DECISION_MEMO.md) · [`experiments/phase2/stage_a4c/a4b_errata/STAGE_A4B_REV1_4_ERRATA.md`](../../experiments/phase2/stage_a4c/a4b_errata/STAGE_A4B_REV1_4_ERRATA.md) · [`experiments/phase2/stage_a4c/README.md`](../../experiments/phase2/stage_a4c/README.md)
- **核心实证数据**：
  - **权重验真与剂量（0 新训练 / 0 Colab GPU）**：`M1-31`（`f63efa7f...`, `step=31`, `ep=1.0`, `‖ΔW‖₂=0.7848`, `∑lr 52.3%`）与 `M2-30`（`1d2c9abc...`, `step=30`, `ep=2.0`, `‖ΔW‖₂=0.7647`, `∑lr 50.7%`）均已吸收约 51%–52% 的 93 步累计 LR 与 A4a 的 `2.2×` 参数位移。
  - **WP-A4c.3 散热休息评测（`512/512` 轨零错）**：每模型 30m 活跃 / 5m 冷却各休息 4 次（各 `20m`）+ 模型间冷却 `5m 24s`，有效 GPU `4h 35m 27s`、总墙钟 `5h 20m 58s`，零散热告警。
  - **六模型 Schedule 1 结论**：全 256 题 `E1 60.55%` / `A4a 60.94%` / `M1-31 57.42%` / `M2-30 59.38%` / `M1-Final 60.55%` / `M2-Final 56.64%`；严格同 MLX-202 子集 `M2-30 58.91% vs M2-Final 55.94% (+2.97 pp)`；非目标错买失败率与未购买终止率呈近 1:1 守恒置换（`30.5%–35.9%`），证明 30–31 步已形成显著停滞副作用；不建议追加 Schedule 2，推荐转入 Stage C On-Policy GRPO。
- **双交付审阅压缩包**：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4c-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4c-Native-Traces.zip`

---

## 零-H、Phase II Stage A4b 受控纠偏 SFT 训练与四模型完整配对行为评测完成摘要（2026-12-21 · Rev 1.4）

- **权威研究主报告（完整回答 Q1–Q25）**：[`docs/phase2/STAGE_A4B_CONTROLLED_TRAINING_REPORT.md`](../../docs/phase2/STAGE_A4B_CONTROLLED_TRAINING_REPORT.md)
- **正式批准执行方案与机器可读合同**：[`docs/phase2/STAGE_A4B_APPROVED_EXPERIMENT_PLAN.md`](../../docs/phase2/STAGE_A4B_APPROVED_EXPERIMENT_PLAN.md) · [`experiments/phase2/stage_a4b/A4B_APPROVED_EXPERIMENT_CONTRACT.json`](../../experiments/phase2/stage_a4b/A4B_APPROVED_EXPERIMENT_CONTRACT.json)
- **Stage A3.2 质量修订与关门报告**：[`docs/phase2/STAGE_A3_2_QUALITY_REVISION_AND_GATE_CLOSEOUT.md`](../../docs/phase2/STAGE_A3_2_QUALITY_REVISION_AND_GATE_CLOSEOUT.md)
- **Review Gate 决策备忘录与产物索引**：[`experiments/phase2/stage_a4b/STAGE_A4B_REVIEW_GATE_DECISION_MEMO.md`](../../experiments/phase2/stage_a4b/STAGE_A4B_REVIEW_GATE_DECISION_MEMO.md) · [`experiments/phase2/stage_a4b/README.md`](../../experiments/phase2/stage_a4b/README.md)
- **核心实证数据**：
  - **WP-A4b.1（`View-A4b-Primary-rev1` 正式批准）**：`case_a32_084` T6 局部 Turn-Mask（`substantive_evidence`），`case_a32_111/113/130` 保留 `Full`；`248` 题 / `989` 监督轮 / `98,022` 监督 Token（3 Ep `294,066`），三模板真机 CPU dry-run 零违规零截断。
  - **WP-A4b.3（`INC-A4b-001` 修复与无损训练）**：实证捕获 `trl==1.12.0` 异步 `OffloadActivations` 梯度失真（`cos=0.3921`，归档失效 run `a4b_m1_formal_l4_v2`），永久切换为 PyTorch 同步 `save_on_cpu` + `[GRAD-PARITY-CHECK]`；无损 M1（`d7378329...`, `loss=1.1269`, `‖ΔW‖=1.278`）与 M2（`f751ced7...`, `loss=1.1105`, `‖ΔW‖=1.296`）严格对齐 `93` 步并 100% 完成 HF 回读持久化验真；全 Stage A4b 累计 Colab GPU 启动 `12` 次（`11 L4 + 1 T4`）、累计 `14h 03m 46s`、消耗 `36.52 CU`（含本次 M2 L4 FP8 310 轨评测 `7h 22m 12s / 19.96 CU`）、剩余 `959.74 CU`、活跃会话 `0`。
  - **四模型公共 267 题 NLL**：`Heldout-19` `E1 1.4250 → A4a 1.3782 → M2 1.2506 → M1 1.2302`；M1 在全部新增 A/B/C/G 纠错桶均优于 M2，零 EOS 退化。
  - **四模型 × 双种子 `Dev-SP-256 v1.1` 配对行为评测（`2,048` 轨零错；M2 S1 `0..201` MLX 8-bit + S1 `202..255` & S2 `0..255` Colab L4 FP8 8-bit）**：`E1 60.94%` / `A4a 62.50%` / `M1 58.01%` / `M2 58.40%`（`M1 vs M2: -0.39 pp`, CI `[-5.08, +4.10]`；`M1 vs A4a: -4.49 pp`, CI `[-8.79, -0.20]`；`M2 vs A4a: -4.10 pp`, CI `[-8.40, +0.20]`；`single_opt` M1 `-5.93 pp` / M2 `-6.96 pp` 均显著下跌；`multi_opt` M2 `53.23%` / M1 `48.39%`）。M1 与 M2 均将错品购买率腰斩（`12.3% / 12.9%`），但同样因 93 步 `lr=2e-5` 高剂量离线 SFT 爆发非购买停滞循环（M1 `21.1%` / M2 `22.7%`, `max_steps 40.5 / 41.5`, `loop_aborted 3.5 / 8.5`, 重复子页点击 `154.5 / 128.5`, 目标放弃 `9.44% / 10.19%`）。
- **双交付审阅压缩包**：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4b-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4b-Native-Traces.zip`

---

## 零-G、Phase II Stage A3.2 定向纠偏数据扩量与 A4b 训练视图准备完成摘要（2026-12-20）

- **权威生产主报告（完整回答 Q1–Q22）**：[`docs/phase2/STAGE_A3_2_PRODUCTION_REPORT.md`](../../docs/phase2/STAGE_A3_2_PRODUCTION_REPORT.md)
- **最终批准生产方案与合同**：[`docs/phase2/STAGE_A3_2_APPROVED_PRODUCTION_PLAN.md`](../../docs/phase2/STAGE_A3_2_APPROVED_PRODUCTION_PLAN.md) · [`experiments/phase2/stage_a3_2/PRODUCTION_CONTRACT.json`](../../experiments/phase2/stage_a3_2/PRODUCTION_CONTRACT.json)
- **A4b 实验合同草案与 Review Gate 备忘录**：[`experiments/phase2/stage_a3_2/A4B_EXPERIMENT_CONTRACT_DRAFT.json`](../../experiments/phase2/stage_a3_2/A4B_EXPERIMENT_CONTRACT_DRAFT.json) · [`experiments/phase2/stage_a3_2/A3_2_REVIEW_GATE_DECISION_MEMO.md`](../../experiments/phase2/stage_a3_2/A3_2_REVIEW_GATE_DECISION_MEMO.md)
- **结构化产物索引**：[`experiments/phase2/stage_a3_2/README.md`](../../experiments/phase2/stage_a3_2/README.md)
- **核心实证数据**：
  - **学生 Rollout（`450/450` 零错）**：`Primary-360`（`157.81 min`, `128` 胜 / `232` 败）+ 依 §2.3 启用的 `Reserve-90`（`26.12 min`, `39` 胜 / `51` 败），累计 Apple M5 Pro GPU `183.93 min`，实测原始 ABG `194` 题、洁净独立 ABG `160` 题。
  - **130 例互斥主 Teacher 生产与 Batch-0 校准**：`130/130` V2.2 精确重放 `verified_exact`；Batch-0（20 例）校准捕获 3 例软偏好冗余双子页（原始 `30.77%`）并按 §5.3 微调中性提示词，使 Batch-1/2 双子页率骤降至 `5.26%` / `2.63%`；全量 `130` 例后验通过 `112/130 (86.15%)`，经 `14` 路独立盲审 + `16` 例分层二审（`15/16 = 93.75%` 一致，唯一分歧 `case_a32_007` 采纳 `excluded`）最终合格 **`109/130 (83.85%)`**（`B=48, A=31, G=16, C=14`，未触发 §8.2 条件补充）。
  - **稀缺历史锚定（`30→20`）与全量 `149` 路隔离审计**：`30/30` V2.2 实时重放与 3 路盲审按序选入 `15` 多品回退 + `5` 非首位直购（`124` 监督轮，`6` 未掩码真实错品退出）；全部 `149` 路子代理 `real_oob_reads = 0`、`forbidden = 0`、`487/487` δ 轮全文件 SHA-256 绑定。
  - **`View-A4b-Primary` 与三模板 CPU Dry-Run**：`248` 独立题（`248 = 31 × 8` 整除 EffBS=8，`248` 唯一标题簇，零 `Heldout-19` 重叠，零违规，零超长截断）、`990` 监督轮、`98,221` 监督 Token（Teacher `68.57%` / 历史 `31.43%`；`Thought 85.51% / Action 13.48% / EOS 1.01%`）；`exit_mismatched_item_to_list` `6→50 (8.33×)`、`list_reselection_after_exit` `14→83 (5.93×)`；A4b 合同草案精确对齐 `M1`（`3 Epoch = 93 steps`）与 `M2`（`--max-steps 93`）。
- **双交付审阅压缩包**：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA3.2-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA3.2-Native-Traces.zip`

---

## 零-F、Phase II Stage A4a 受控 SFT-V2 训练与诊断评测完成摘要（2026-12-19）

- **A3.2 & A4b 独立研究设计方案（最新待审议主文档）**：[`docs/phase2/STAGE_A3_2_AND_A4B_RESEARCH_DESIGN_PROPOSAL.md`](../../docs/phase2/STAGE_A3_2_AND_A4B_RESEARCH_DESIGN_PROPOSAL.md)（支撑统计见 [`experiments/phase2/stage_a3_2_a4b_design/`](../../experiments/phase2/stage_a3_2_a4b_design/)）
- **Stage A4a 权威主报告（Rev 1.1 含 WP-Design-7 溯源与 M4 统计小修）**：[`docs/phase2/STAGE_A4A_CONTROLLED_TRAINING_REPORT.md`](../../docs/phase2/STAGE_A4A_CONTROLLED_TRAINING_REPORT.md)
- **A3.2 / A4b 决策备忘录**：[`experiments/phase2/stage_a4a/A3_2_AND_NEXT_STAGE_DECISION_MEMO.md`](../../experiments/phase2/stage_a4a/A3_2_AND_NEXT_STAGE_DECISION_MEMO.md)
- **结构化产物索引**：[`experiments/phase2/stage_a4a/README.md`](../../experiments/phase2/stage_a4a/README.md)
- **核心成果摘要**：
  - **WP-A4a.0-1 (`View3-A4a-rev1` 与 A3.1 证据补充)**：定向修订 `18/119` 条样本（`case_a31_008` T10 升级 `substantive_evidence` 掩码 + 17 条 `efficiency` 冗余/绕路/Control 偏离轮次掩码，共新增掩码 `60` 轮）；最终 `119` 独立题 / `68 full + 51 partial` / `484` 有效监督轮 / `43,221` 有效监督 Token（δ 子页+返回轮占比 `32.67% → 10.56%`，`0` 违规 / `0` 截断）；补充 A3.1 `75/75` 子代理本地转录留存脱敏索引（`0` 凭证命中）及三层 SHA-256 校验区分。
  - **WP-A4a.0-2 & WP-A4a.1 (Colab GPU 12 项预检与正式受控训练)**：预训练冻结实验合同与双评测种子表；补齐 `sft_v2.py`/`train_sft_v2.py` 最小配置（`19/19` 单测通过）；经纯 CPU 冒烟后，在 Colab **NVIDIA L4 (22.03 GiB, 原生 BF16, 无损 `activation_offloading=True`)** 上通过 12 项预检（峰值 `20.1 GB`，重载 `max_abs_diff=0.0`）并完成 `E1-A4a-Continue-v1` 30 步正式导出训练（`a4a-train-l4-export`: `loss=1.1968`, `base_weights_unchanged=true`, `288/288` LoRA 更新 `delta_L2=0.3502`, Epoch 1/2/Final [`0607a22c...`] 持久化至私有 HF 仓 `zzyimpact/shop-rl`；同配置同种子前序运行 `a4a-train-l4-v8` [`8acf615b..., loss=1.1974`] 生成的诊断 NLL 证实 `View3` `1.2224 → 1.1910`、未入训 19 例 Thought `1.5705 → 1.5182` / Action 持平）。Colab 共分配 8 次 L4，累计 `3.22 CU`（余额 `996.26 CU`，活跃会话 `0`）。
  - **WP-A4a.2 (本地 MLX 8-bit 转换与双种子配对 Dev-SP-256 评测)**：转换 `qwen3-8b-e1-a4a-continue-v1-mlx-q8`（`8.116 GiB`, 与冻结 E1 量化口径完全一致），完成 2 模型 × 2 种子 `1,024` 轨评测（`0` 基础设施错误）：
    - 主指标 `R_succ`：Schedule 1 (`base_seed=1`) `60.55% → 60.94% (+0.39 pp, p=1.0)`；Schedule 2 (`base_seed=1001`) `61.33% → 64.06% (+2.73 pp, p=0.427)`；联合 2-Seed 按题聚类均值 **`60.94% → 62.50% (+1.56 pp, 95% CI [-2.54, +5.47])`**（E1 自身跨种子翻转率 `28.12%`）。
    - 核心机制拆解：固定多规格切片 `multi_opt (n=62)` 显著跃升 **`+13.71 pp` (`41.94% → 55.65%`, 95% CI `[+5.65, +22.58]`)**，`has_single_value_option_group (n=64)` 双种子均 **`+7.81 pp`**，`opt_exceeds_budget (n=79)` 双种子均 **`+5.06 pp`**；A/B 错品购买（`21.9–25.8%`）与回退恢复尚未撬动；无过度子页查验、无效率退化、无灾难性遗忘（M4 同值重复点击在 3 道题上小幅增加 `1→4` / `0→10`，S2 2 例 `loop_aborted` 精确拆分为 1 例同值重击耗尽 + 1 例交替搜索耗尽）。
- **双交付审阅压缩包**：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4a-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA4a-Native-Traces.zip`

---

## 零-E、Phase II Stage A3.1 首批受控 Teacher 生产与历史锚定筛选完成摘要（2026-12-18）

- **权威主报告**（含全部 13 项核心研究问题解答、资源成本独立核查与 A4a/A3.2 决策备忘录）：[`docs/phase2/STAGE_A3_1_PRODUCTION_REPORT.md`](../../docs/phase2/STAGE_A3_1_PRODUCTION_REPORT.md)
- **结构化产物索引**：[`experiments/phase2/stage_a3_1/README.md`](../../experiments/phase2/stage_a3_1/README.md)
- **核心成果摘要**：
  - **WP-A3.1-1 分叉点复核与冻结清单**：逐题复核 85 失败供给池（58 入选 / 8 合理替代品排除含 `777403444686` / 9 欠定或选项缺陷排除 / 2 已在旧试点 / 8 干净替补）；冻结 60 例清单（58 独立题，精确命中 `40 δ [A=6,B=16,C=8,G=10] + 20 α [A=8,B=2,C=10,G=0]`；Prevention 20 / Recovery 37 / Control 3；`0` 治理违规；`60/60` 严格前缀精确重放 `verified_exact`，耗时 `8.22s`）。
  - **WP-A3.1-2 60 例正式订阅 Agent 生产**：Batch-1（15 例）冒烟门禁通过后完成 Batch-2（45 例），总墙钟跨度 `16.45 min`（累计子代理 `102.2 min`，`0` 异常、`0` 重试，`0` 外部付费 API）。`60/60` 隔离清洁（`restricted_context_procedural`，`0` 真实越界读）；`20/20` α `replay_exact` & `valid_env_exec`（`19/20 = 95.0%` 盲审清洁、`1` 例 `013` `needs_repair`）；`40/40` δ `completed_env`（`289/289` 轮全量观测包 SHA-256 验真、`0` Harness 干预、`31/40 = 77.5%` `r_succ=1.0`，其中 G 类 `8/10 = 80.0%` 形成真实 Lucene 查询改写闭环；双阶段审核 `27 full + 4 partial + 9 diagnostic_only`）。
  - **WP-A3.1-3 70 条历史 Tier 1 锚定审核**：按 `25/20/10/5/10` 互斥分层抽样（9 品类、3 历史模型、零重叠、`0` 治理违规），`70/70` 实时 V2.2 重放 `r_succ=1.0`（`4.67s`，原文件只读），7 个独立只读盲审子代理逐轮审核产出 `57 full (81.4%) + 13 partial (18.6%)`（掩码 `22/346` 轮），实证复杂度梯度（顺风直达 `96% full` vs 复杂轨迹 `50% full`）。
  - **WP-A3.1-4 审核一致性、rev2.2 小修、母库与 Dry-Run**：15/15 盲审子代理隔离清洁（墙钟 `16.97 min`）；14 例独立二审一致性复核 `12/14 (85.7%)` 完全一致、`0` 初审漏检；非破坏性 rev2.2 修订将 `sftv2_a2_delta_case_a2_010` 降级为 `needs_repair`；建成 158 条正式母库（含 28 条 δ 派生单步，不计入 α 产量），4 套候选视图与 3 种模板模式通过真实 Qwen3-8B Tokenizer CPU dry-run（View 3 默认联合视图 `119` 样本 / `119` 独立题 / `544` 监督轮 / `47,915` 监督 Token [δ 含 γ `46.04%` / 历史 `45.32%` / α `8.64%`，α 单轮密度 `230.1 tok/turn`]；View 4 含去重 rev2.2 试点 `140` 样本 / `56,589` 监督 Token；均 `0` 违规、`0` 同源冲突、`0` 超长、`0` 未掩码实质缺陷）。
- **双交付审阅压缩包**：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA3.1-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA3.1-Native-Traces.zip`

---

## 零-D、Phase II Stage A3.1-Prep 学生状态扩展与遗留质量小修完成摘要（2026-12-18）

- **权威报告**：[`docs/phase2/A3_1_PREP_STUDENT_STATE_EXPANSION_REPORT.md`](../../docs/phase2/A3_1_PREP_STUDENT_STATE_EXPANSION_REPORT.md)
- **结构化产物索引**：[`experiments/phase2/stage_a3_1_prep/README.md`](../../experiments/phase2/stage_a3_1_prep/README.md)
- **核心成果摘要**：
  - **WP1 遗留质量小修**：`sft_v2_teacher_cli.py` 升级完整观测文件全包 SHA-256 绑定（覆盖 `messages`、`observation`、`available_actions`、会话与轮次）并移除 `--allow-missing-obs-ack` 跳过开关（`14/14` 专项单测通过）；独立复核并单轮掩码 Case 012 回归轨 Teacher T0（`full -> partial`，零原生改写）；`sft_v2_data.py` 新增 `style` / `efficiency` / `substantive_evidence` 三类结构化 Caveat fail-closed 门禁，定向掩码 `a1_self_hv_011` T3 与 `a1_self_hv_019` T6，修订 `rev2.1` CPU dry-run 通过（`22` 样本，`9` full / `13` partial，`72` 监督轮，`9,111` 监督 tokens，`0` 治理违规，`0` 未掩码实质缺陷）。
  - **WP2 真实 E1 本地 GPU 采样**：前置冻结 Batch-1（120 题）+ Reserve（30 题）合法官方 SP 清单（60% 非冻结 SFT 含 24 题零历史 Teacher 尝试 `reserve_52` + 40% 冻结 SFT，9 类目均衡，与 A1-48 及同簇零重叠，`0` 治理违规）；完成 `150/150` 独立任务 E1 MLX 8-bit K=1 采样（总耗时 `50.85 min`，`20.34 s/轨`，峰值显存 `13.40 GB`，`0` 基础设施异常；完成后已关闭本地 56112 环境服务）。
  - **WP3 验真与候选盘点**：`150/150` 原生完整性、`0` 泄漏、`0` 治理违规、`16/16` A/B/C/G 优先候选 CPU 精确重放 `verified_exact`；总体成功率 `55.33% (83/150)`，新增 **`67` 道独立失败任务（`104` 个初步候选分叉点：`A=24 / B=37 / C=28 / G=15`）**与 **`83` 道独立成功任务（含 `78` 例果断直购、`40` 例非平凡成功特征，未认证入训）**；叠加 A1 剩余未用 `18` 题合计形成 **`85` 道可用独立失败任务池**。
- **双交付压缩包与原生大资产**：
  - 仓库外完整原生轨迹：`/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a3_1-prep-runs/`（`e1-sft-batch1-120-v2_2` + `e1-sft-reserve-30-v2_2`）
  - 双审阅压缩包：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-A3.1-Prep-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-A3.1-Prep-Native-Traces.zip`

---

## 零-C、Phase II Stage A3.0 工程质量补丁与试点复审完成摘要（2026-12-18）

- **综合质量补丁报告**（回答 8 项停止线问题与 6 类边界分层）：[`docs/phase2/STAGE_A3_0_QUALITY_PATCH_REPORT.md`](../../docs/phase2/STAGE_A3_0_QUALITY_PATCH_REPORT.md)
- **A3 正式生产前决策备忘录**（供给盘点、成本核查、A3.1 参考规模可行性与 7 项待裁决决策）：[`docs/phase2/A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md`](../../docs/phase2/A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md)
- **Teacher 语义质量与行为规范**：[`docs/phase2/TEACHER_SEMANTIC_QUALITY_SPEC.md`](../../docs/phase2/TEACHER_SEMANTIC_QUALITY_SPEC.md)
- **修订合同与规划**：[`docs/phase2/SFT_V2_ENGINEERING_CONTRACT.md`](../../docs/phase2/SFT_V2_ENGINEERING_CONTRACT.md)（Rev 1.1）· [`docs/phase2/STAGE_A_IMPROVED_SFT_PLAN.md`](../../docs/phase2/STAGE_A_IMPROVED_SFT_PLAN.md)（Rev 1.2）
- **核心工程修复与实证数据**：
  - **WP-A3.0-1**：定位 A2 `13/13` δ 会话存在 `run_command` stdout 截断；升级 `sft_v2_teacher_cli.py` 为受限目录原子观测文件 + 写后回读 SHA-256 + 紧凑 stdout + `--ack-obs-sha256` 强制确认 + 零隐藏 `task_id` 侧信道。3 例真实订阅 Agent 回归（`case_a2_003`/`005`/`012`）实现 `3/3` `r_succ=1.0`、完整转录 `0` 截断、`100%` 实读、`0` 越界，`case_a2_003` 由 5 步绕路收敛为 3 步零瑕疵。
  - **WP-A3.0-2**：`sft_v2_replay.py` 严格区分 `verified_exact` vs `unverified_no_reference`/`incomplete_reference`/`mismatch`，修复本地干预 `action_valid` 偏差，重跑 45 前缀实现原始与修订分叉点双 `45/45` 覆盖 22 项字段（含 `tracker_state_snapshot`）；`sft_v2_teacher_views.py` 升级为严格结构化键名白名单。
  - **WP-A3.0-3**：2 名独立盲审子代理（`0` 越界）按 11 条新规范复审全部 38 条轨迹，形成 9 项严格降级/收紧调整（含新检出的 `a1_self_hv_014` 编造热敷降级、`a1_self_hv_023/043` 与 `delta 012/017/010`、`alpha 012/017/018`），3 例 A3.0 回归全部独立盲审通过。
  - **WP-A3.0-4**：`sft_v2_data.py`/`task_governance.py`/`sft_v2.py`/`train_sft_v2.py` 全量 fail-closed 加固（严格 bool Mask、强制 `turn_records`、转换证明、哈希绑定、正式训练授权护栏）；12/12 Phase II 专项单测通过；修订母库（48 条）双视图干跑对比完成（严格复审 A2 资产：`22` 样本 / `63` 轮 / `8,021` tok；纳入 3 例回归：`22` 样本 / `75` 轮 / `9,523` tok，输入/监督比 `12.99×`，`15` 条保留 `audit_caveats`，`0` 违规）。
- **结构化产物与原生回归资产**：
  - 目录索引：[`experiments/phase2/stage_a3_0/README.md`](../../experiments/phase2/stage_a3_0/README.md)
  - 双交付压缩包：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA3.0-Quality-Patch-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA3.0-Regression-Native-Traces.zip`

---

## 零-B、Phase II Stage A2 核心工程建设与真实 Teacher 试点完成摘要（2026-12-17）

- **Stage A2 综合研究报告**（回答全部 12 项核心问题、A3 初步方案与 API 必要性判断）：[`docs/phase2/STAGE_A2_RESEARCH_REPORT.md`](../../docs/phase2/STAGE_A2_RESEARCH_REPORT.md)
- **SFT-V2 正式数据与训练工程合同**：[`docs/phase2/SFT_V2_ENGINEERING_CONTRACT.md`](../../docs/phase2/SFT_V2_ENGINEERING_CONTRACT.md)
- **Stage A1 审阅定向修正记录**：[`docs/phase2/STAGE_A1_REVIEW_AMENDMENTS.md`](../../docs/phase2/STAGE_A1_REVIEW_AMENDMENTS.md)（同步更新 [`STAGE_A1_RESEARCH_REPORT.md`](../../docs/phase2/STAGE_A1_RESEARCH_REPORT.md) 至 Rev 1.1、[`STAGE_A_IMPROVED_SFT_PLAN.md`](../../docs/phase2/STAGE_A_IMPROVED_SFT_PLAN.md) 至 Rev 1.1）
- **核心工程模块与测试**：
  - 真实前缀精确重放与分叉环境：`src/training/sft_v2_replay.py`（`45/45` `raw_responses` 逐轮 SHA-256 精确一致，实证 `executed_actions_only` 在 `021/024` 存在 Harness 干预偏移）
  - 三视图因果隔离与受限工具闭环：`src/training/sft_v2_teacher_views.py`、`scripts/phase2/sft_v2_teacher_cli.py`、`scripts/phase2/sft_v2_alpha_runner.py`
  - 治理强门禁与 SFT-V2 数据/训练最小实现：`src/data/task_governance.py`（`assert_sft_v2_task_ids_allowed`）、`src/training/sft_v2_data.py`、`src/training/sft_v2.py`、`scripts/phase2/train_sft_v2.py`、`tests/phase2/test_sft_v2_engineering.py`（CPU + 真机 Qwen3 Tokenizer 端到端集成 `6/6` 通过）
- **核心试点成果与关键数据**：
  - **18 α + 12 正式 δ（含 4 γ）+ 1 归档 smoke 中止**（覆盖 20 道独立合法训练题、10 例 α/δ 重叠对照）：`18/18` α 步零干预、审核通过 `17` 局部正例（`2,769 tok`）；`12/12` 正式 δ `r_succ=1.0`、`56/56` 步零干预、审核通过 `11` 例（`9` 完整 + `2` 局部，共 `45` 轮 / `5,712 tok`，均 Thought `111.4 tok`）；独立子代理转录审计 **`33/33` 零越界**（如实标注为 `restricted_context_procedural`）。
  - **SFT-V2 试点母库与干跑预检**：`44` 条母库记录 → `selection_manifest_pilot_v1.json` 选中 `24` 条同源去重合格记录 → `train_sft_v2.py --dry-run` 零治理违规、零超长截断、`76` 有效监督轮、`9,037` 有效监督 Token（Thought `89.06%` / Action `10.10%` / EOS `0.84%`）。
  - **API 必要性结论**：现有订阅 Agent（δ 主力 + α 补齐 + 独立盲审）**足以承担 Stage A3 主力生产**，当前无需启用付费外部 API；进入 A3 前的首要工程修复是消除 δ CLI `start` 长列表 stdout 截断。
- **结构化产物与原生试点资产**：
  - 索引与全套产物：[`experiments/phase2/stage_a2/README.md`](../../experiments/phase2/stage_a2/README.md)
  - 本轮交付双压缩包：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA2-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA2-Native-Traces.zip`

---

## 零-A、Phase II Stage A1 前置研究完成摘要（2026-12-17，已于 A2 完成 Rev 1.1 修正）

- **正式修订规划**：[`docs/phase2/STAGE_A_IMPROVED_SFT_PLAN.md`](../../docs/phase2/STAGE_A_IMPROVED_SFT_PLAN.md)
- **综合研究主报告**：[`docs/phase2/STAGE_A1_RESEARCH_REPORT.md`](../../docs/phase2/STAGE_A1_RESEARCH_REPORT.md)
- **SFT-V2 工程合同草案**：[`docs/phase2/SFT_V2_ENGINEERING_CONTRACT_DRAFT.md`](../../docs/phase2/SFT_V2_ENGINEERING_CONTRACT_DRAFT.md)
- **核心研究资产**：
  - 四个工作包结构化统计、审计与 45 条合法训练侧真实学生错误前缀候选：[`experiments/phase2/stage_a1/`](../../experiments/phase2/stage_a1/)
  - 仓库外完整原生探针轨迹（240 条：E1 120 轨 `44.31m` + E0 120 轨 `95.79m`，0 基础设施错误）：`/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a1-probe-runs/`
  - 本轮交付压缩包：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA1-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-StageA1-Native-Traces.zip`

---

## 零、Phase II Harness V2.2 全量开发基线冻结结果（`Dev-SP-256 v1.1`, 512 条真实轨迹）

> **口径标识**：`diagnostic_only = true` · `merge_into_formal_results = false`（Apple M5 Pro MLX 8-bit 本地开发基线，**严禁与 Phase I CUDA/Ascend BF16 正式 `Milestone-TEST-1343` 结果混并**）。

| 冻结基线实验 | 模型身份（MLX 8-bit, group=64） | 题量 | `R_succ` | `R_strict` | `R_loose` | `R_finish` | `R_option` | `R_att` | `max_steps` | 均步数 | 单题均/中位耗时 | 总耗时 | 基础设施错误 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full-E0** | `Qwen3-8B` Base (`5db71029...`) | 256 | **51.56%** (`132`) | 54.37% | 67.28% | 82.03% (`210`) | 55.40% | 69.29% | **39** | 9.84 | 48.83s / 23.74s | 3h 28m 24s | **0** |
| **Full-E1** | Phase I 正式 SFT (`7669546d...` 合并) | 256 | **60.55%** (`155`) | 63.34% | 76.46% | 93.75% (`240`) | 64.84% | 77.31% | **13** | 6.16 | 24.81s / 15.38s | 1h 45m 54s | **0** |
| **配对 Δ (`E1 − E0`)** | 严格同序同种 (`seed=1..256`) | 256 | **+8.98 pp** (`+23 题`) | +8.97 pp | +9.19 pp | +11.72 pp | +9.44 pp | +8.03 pp | -26 | -37.4% | -49.2% | — | McNemar `p=0.0140` |

- **核心研究结论**：
  1. **全量显著修正 WP6 小样本局部观察**：在全量 256 题及全部 3 个互斥子切片（`Smoke-32: 62.5% vs 37.5%`、`Dev-Rep-64: 59.4% vs 54.7%`、`Remaining-160: 60.6% vs 53.1%`）上，`E1 SFT` 均稳定优于 `E0 Base`（`52` 仅 E1 胜 vs `29` 仅 E0 胜，精确双侧 McNemar `p = 0.0140`，Bootstrap 95% CI `[+1.95 pp, +15.62 pp]`），且成本减半（输入 tokens `-51.9%`、耗时 `-49.2%`）。
  2. **非对称行为病理清晰解耦**：双模型目标到达率几乎相等（`E0 69.9% vs E1 70.7%`），但在共同完成交集（`n=199`）上成功率近乎打平（`E1 64.32% vs E0 63.32%`）。**E0 的主要失分是脱离 V1 子页暴毙后新暴露的“子页查验死循环（`features/description ↔ < prev`，`29/40 = 72.5%` 例 `max_steps`，其中 14 题已达目标）”与到达目标后放弃（17 题）**；而 **E1 的主要短板是冲动买错商品（`66/256 = 25.8%`，占其全部失败的 `65.3%`、占“仅 E0 胜”的 `58.6%`）与偏低的多品对比率（`9.4% vs 16.0%`）和错首品回退率（`26.9% vs 45.1%`）**。
  3. **Harness V2.2 实证稳健**：M1+M4 将 E0（22.3% 含原始错任务）与 E1（5.9%）的系统无效终止均压至 `0.39% (1/256)`，M4 下一轮恢复率达 `93.6% / 96.0%`；M4 交替搜索保护共触发 45 次、**0 误拦截**，91.1% 促使下一轮改写并直接挽回 2 题（含 E1 `S23/719915979132` `0.8L → 800ml`）；M3 修订后单值切片双模型均达 `56.25%`（`R_finish 95.3%`），残余各 10 例多为源库通用占位标签（`其他/正常规格/官方标配`）；M5 严格保持 `0` 触发。
- **报告与原生轨迹资产**：
  - 主报告：[`docs/phase2/V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md`](../../docs/phase2/V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md)
  - 10 组配对行为案例集：[`docs/phase2/V22_FULL_BASELINE_BEHAVIORAL_CASEBOOK.md`](../../docs/phase2/V22_FULL_BASELINE_BEHAVIORAL_CASEBOOK.md)
  - 结构化产物、256 题配对 CSV、Eval V2 报告与图表：[`experiments/phase2/v22_full_baseline/`](../../experiments/phase2/v22_full_baseline/)
  - 仓库外完整原生轨迹：`/Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/`
  - 审阅压缩包：`/Users/zzy/Desktop/Coding/shop-rl/Phase2-V22-Full-Baseline-Review.zip` 与 `/Users/zzy/Desktop/Coding/shop-rl/Phase2-V22-Full-Baseline-Native-Traces.zip`

---

## 一、Harness V2.2 修订摘要（相对 WP6 V2.1）

保持 M1–M5 总体架构不变，基于 WP6 真实模型证据完成两项保守修订与正式版本冻结：

1. **M3 真实 UI 机制话术修订**（`src/harness/state_echo.py`）：
   - 取消易诱导误解的 `仅1个有效项` 措辞，改为逐组标明 `未选中` 及单值组 `未选中；仅1个可选项 'X'，不会自动选中`；
   - 存在未选规格组时附加紧凑 `[规格说明]`：明确“系统不会自动选中任何规格（即使该组仅有1个可选项）；如用户需求涉及该规格，请显式点击对应选项，未涉及的页面规格组无需强行选择”；全部规格组已选时自动省略说明，零冗余；
   - 保留 `[价格参考]` 区间价锚点与状态不确定时的粘性保守降级。
2. **M4 确定无进展交替搜索保护**（`src/harness/state_tracker.py`、`src/harness/guards.py`）：
   - 新增保守检测 `enable_m4_alternating_search_guard=True`（默认 `alternating_search_limit=2`）：仅当在 `search[Q] → click[back to search] → search[Q]` 期间**未点击任何商品、未翻页、未进入详情/子页且未切换查询词**时，于第 3 次相同零进展搜索时触发局部软恢复（`blocked_repeat_search`, `alternating_no_progress_search`），给予模型改写关键词的机会并遵守既有双预算上限（超限安全中止为 `loop_aborted`）；
   - 正常查看商品后重新搜索（如 WP6 `Rep-64/942927624257`）、翻页后重搜、穿插不同查询或单次误点返回后立即回到原结果页均**不会被误拦截**；
   - 继续保留同值重复点击保护；不同值规格震荡保护继续默认关闭（`option_oscillation_mode="off"`）。
3. **M5 与官方默认配置**（`src/harness/config.py`、`configs/experiments/phase2_dev_mlx_v2_2.yaml`）：
   - 同步修正 M5 `soft_buy_remind_once` 话术，但 **M5 继续保持默认关闭**（`buy_guard_mode="off"`）；
   - 新增官方本地 MLX 开发评测配置 [`configs/experiments/phase2_dev_mlx_v2_2.yaml`](../../configs/experiments/phase2_dev_mlx_v2_2.yaml)，显式锁定 `harness: v2_default`（`v2.2-v2_default`）、`backend: mlx`、`allow_dev_manifest: true`、`diagnostic_only: true`、`merge_into_formal_results: false` 及与 Phase I 对齐的生成参数（`temp=0.7, top_p=0.8, top_k=20, min_p=0.0, max_new_tokens=512, context=32768, enable_thinking=false, max_action_steps=30, seed=1`）。

---

## 二、下一轮 E0 Base / E1 SFT 全量 256 题开发评测就绪清单

> **边界提醒**：以下本地 Apple GPU MLX 8-bit 评测均面向 **`Dev-SP-256 v1.1`**（`diagnostic_only=true, merge_into_formal_results=false`），严禁触碰 `Milestone-TEST-1343` 或 `Fresh Holdout`，也不要在本阶段擅自启动 Teacher Data V2 生产或模型训练。

### 2.1 关键资产路径（全部已核实就绪）

| 资产 | 绝对路径 / 相对路径 | 校验身份 |
|---|---|---|
| **正式仓库根目录** | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL` | 分支 `main` |
| **V2.2 评测配置文件** | `configs/experiments/phase2_dev_mlx_v2_2.yaml` | `harness_version = v2.2-v2_default`, `harness_config_sha256 = 7b12670c...` |
| **正式 Dev-256 Overlay** | `experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl` | `task_ids_sha256 = 73265b78...aad497fa7`, `dataset_file_sha256 = 48b4ca78...dfa50b424` |
| **E0 Base MLX 8-bit 模型** | `/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e0-base-mlx-q8` | `model_config_sha256 = c5e63de2...` |
| **E1 SFT MLX 8-bit 模型** | `/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-mlx-q8` | 由正式 E1 final adapter `7669546d...` 合并转换 |
| **商品库与 Lucene 索引** | `/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data` | `catalog-fine-runtime.json` + `indexes/` + `ShopSimulator/` |
| **官方基础 Manifests 目录** | `/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/task-manifests` | 供 `remote_teacher_env_service.py --manifests` 加载 |

### 2.2 推荐启动方式（已实机端到端验证）

**步骤 1：启动 V2 CPU 环境服务（挂接 `Dev-SP-256 v1.1` 只读 Overlay，单线程 + `--train-seed 1`）**

```bash
cd /Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL
ENV_ROOT=/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment
ENV_DATA="$ENV_ROOT/environment-data"
JAVA_HOME=$(/usr/libexec/java_home -v 17) \
UPSTREAM_ROOT="$ENV_DATA/ShopSimulator" \
SHOPSIM_SEARCH_ROOT="$ENV_DATA" \
PYTHONPATH="src:$ENV_DATA/ShopSimulator/shop_env:$ENV_DATA/ShopSimulator/shop_env/shop_env" \
/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python scripts/remote_teacher_env_service.py \
  --port 56102 \
  --catalog "$ENV_DATA/catalog-fine-runtime.json" \
  --search-root "$ENV_DATA" \
  --manifests "$ENV_ROOT/task-manifests" \
  --custom-manifest experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl \
  --protocol-version v2 \
  --train-seed 1 \
  --single-threaded
```

**步骤 2：分别运行 E0 Base 与 E1 SFT 全量 256 题评测（建议将原生大日志输出至仓库外目录，如 `/Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/`，支持 `--resume` 断点续跑）**

```bash
# E0 Base (256 tasks, Harness V2.2)
NO_PROXY=127.0.0.1,localhost PYTHONPATH=src \
/Users/zzy/Desktop/Coding/shop-rl/.venv-mlx-gpu/bin/python scripts/eval_policy.py \
  --config configs/experiments/phase2_dev_mlx_v2_2.yaml \
  --model-path /Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e0-base-mlx-q8 \
  --manifest experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl \
  --endpoint http://127.0.0.1:56102 \
  --output-dir /Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/e0-base-dev256-v2_2

# E1 SFT (256 tasks, Harness V2.2)
NO_PROXY=127.0.0.1,localhost PYTHONPATH=src \
/Users/zzy/Desktop/Coding/shop-rl/.venv-mlx-gpu/bin/python scripts/eval_policy.py \
  --config configs/experiments/phase2_dev_mlx_v2_2.yaml \
  --model-path /Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-mlx-q8 \
  --manifest experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl \
  --endpoint http://127.0.0.1:56102 \
  --output-dir /Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2
```

**步骤 3：生成 Evaluation V2 四层配对分析报告**

```bash
PYTHONPATH=src /Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python scripts/phase2/eval_v2_report.py \
  --run-a /Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/e0-base-dev256-v2_2/eval \
  --label-a E0-Base-V2.2 \
  --run-b /Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2/eval \
  --label-b E1-SFT-V2.2 \
  --out-dir /Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs/eval_v2_compare_e0_vs_e1
```

---

## 三、Harness V2.2 验证结果与已知限制

1. **CPU + 真实 ShopSimulator + Lucene 单元测试**：**226 passed, 3 skipped, 0 failed**（包含 `tests/harness/test_harness_v2_2_revisions.py` 全部新机制测试及 S28/S08/S23 真实环境 Overlay 回归）。
2. **`scripts/eval_policy.py --dry-run` 校验**：E0 Base 与 E1 SFT 均通过 `Dev-SP-256 v1.1`（256 题）身份与配置校验，正确解析为 `v2.2-v2_default` 且 `buy_guard_mode="off"`。
3. **本机 Apple GPU MLX 4 题定向真实模型回归（E1 MLX-q8，精确 Smoke-32 种子）**：
   - `S08 (862204127062)`：`status=success, r_succ=1.0, steps=4, inv={}`（无额外单值误点、无 ¥52→¥480 跳变退化）；
   - `S28 (815457457947)`：`status=success, r_succ=1.0, steps=5, inv={}`（WP6-B V2.1 唯一退化题直接翻转成功，零干预）；
   - `S23 (719915979132)` 与 `S12 (929528243295)`：M4 准确于第 5 轮 / 第 7 轮拦截零进展交替搜索（`blocked_repeat_search`, `alternating_no_progress_search`）并促使模型改写关键词；模型虽在改写后仍受自身检索/比较能力所限耗尽步数，但防环与软恢复机制按预期工作、无过早中止或误拦截。
4. **已知限制**：
   - 本地推理使用 MLX 8-bit 量化（Apple M5 Pro 24 GB），单组 256 题预计耗时 90–100 分钟，结果仅限同后端对照，不可与 Phase I CUDA BF16 正式结果混并；
   - M4 不同值规格震荡保护（`option_oscillation_mode="off"`）保持默认关闭，极端长选项页反复切换仍存在触顶 32K `context_limit` 的小概率风险；
   - M4 交替搜索保护保守地只拦截“零进展纯 `search ↔ back to search`”循环，若模型反复 `search[Q] → click[同一旧商品] → back to search → search[Q]`（跨商品循环），留待后续数据/策略改进或研究。

---

## 四、仓库与 Git 整理记录（2026-12-10）

- **统一主线**：已将已认可的 Phase II WP6 成果（`fd79f4d`）与 Harness V2.2 合入 `main` 并同步 `origin/main`；默认工作目录统一为 `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL`。
- **归档标签**：
  - `phase2-wp6-v2.1` → `fd79f4d`（WP6 冻结 V2.1 快照，完整复现历史 WP6 实验）；
  - `archive/phase2-stage0b-version-a` → `65e6142`（未合入的 Stage 0B Version A 历史分支归档引用，治理接触记录继续保留在 `experiments/phase2/governance/`）。
- **本地工作区清理**：安全移除 10 个已完成且完全干净的历史 worktree（`handoff`、`intake`、`phase1-interim`、`retrospective`、`phase2-prep`、`phase2`、`stage0b-data`、`stage0b-agy`、`stage1a-harness`、`wp6`）；保留：
  - `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL`（主线 `main`，保留忽略目录 `data/` 与 `.env.teacher`）；
  - `/Users/zzy/Desktop/Coding/shop-rl/phase1-final-audit-handoff-v1/repo`（Phase I 正式归档，只读未动）；
  - `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-analysis`（含未提交的 `t004_full_test` 行为分析草稿，原样保留）；
  - `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-mac-mps`（归属外部仓库 `/Users/zzy/Projects/ascend-migration/source`，原样保留）；
  - 仓库外全部模型、MLX 权重、虚拟环境、商品库/Lucene 索引及 WP6 原生日志资产（`wp6-local-models/`、`wp6-local-runs/`、`models/`、`.venv-*` 等）全部原样保留。
- **分支清理**：删除已完全合入 `main` 的 22 个本地分支与 24 个远端历史分支；完整保留 `main` 及所有含未合入唯一提交的 7 个远端分支（含 `phase2/stage0b-eval-dataset-production-agy`、`ascend/direct-grpo-44`、`closeout/direct-eval-obslog`、`feat/strong-ref-T010`、`docs/t014-rtx4-intake-20261121`、`p0/grpo-throughput-instrumentation`、`review/advisor-followups`）。

---

## 五、历史研究与归档导航（只读参考）

- **WP6 真实模型研究主报告 / 工程报告 / Casebook**：[`docs/phase2/WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md`](../../docs/phase2/WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md) · [`WP6_INTEGRATION_AND_INFERENCE_REPORT.md`](../../docs/phase2/WP6_INTEGRATION_AND_INFERENCE_REPORT.md) · [`WP6_BEHAVIORAL_CASEBOOK.md`](../../docs/phase2/WP6_BEHAVIORAL_CASEBOOK.md)
- **WP6 结构化产物与图表**：[`experiments/phase2/wp6_model_validation/`](../../experiments/phase2/wp6_model_validation/)；原生日志资产位于 `/Users/zzy/Desktop/Coding/shop-rl/wp6-local-runs/`
- **历史工作线子状态文档（已归档）**：[`STAGE_0B_DATA_STATUS.md`](STAGE_0B_DATA_STATUS.md) · [`STATUS_STAGE1A_HARNESS.md`](STATUS_STAGE1A_HARNESS.md)
- **Phase I 冻结合同与历史报告**：[`experiments/results/phase1_retrospective/REPORT.md`](../../experiments/results/phase1_retrospective/REPORT.md) · [`experiments/results/phase1_final/README.md`](../../experiments/results/phase1_final/README.md)（Phase I 全部 6 组 `Milestone-TEST-1343` 正式评测已于 2026-12-12 通过 Release `phase1-final-closeout-v1` 完成本机接收验收，详见 [`collab/phase1-closeout/STATUS.md`](../phase1-closeout/STATUS.md)；与本文件 Phase II `Dev-SP-256 v1.1` / MLX 8-bit 结果严格分界，互不混并）
