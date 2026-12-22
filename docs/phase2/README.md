# Shopping-Agent-RL — Phase II 工程与研究文档索引

**当前阶段：Stage A4d Final Lossless Low-Dose SFT & Stage A Closeout Completed · Stopped at Stage A Final Closeout Review Gate (`main`)**  
**权威状态与接管入口**：[`collab/phase2/STATUS.md`](../../collab/phase2/STATUS.md) · [`collab/phase2/README.md`](../../collab/phase2/README.md)

本目录承载 Phase II（Data-centric AI 与 Agent Evaluation）的总体路线、数据治理与任务生产规范、Harness V2 工程实现与 WP6 真实模型研究报告。文档随工程进展维护，不覆盖 Phase I 冻结合同与历史只读快照。

## 1. 路线与规范文档

1. [`PHASE2_ROADMAP.md`](PHASE2_ROADMAP.md)：Phase II 总体定位、已确认决策、阶段路线与资源原则。
2. [`DATASET_GOVERNANCE_AND_TASK_PRODUCTION.md`](DATASET_GOVERNANCE_AND_TASK_PRODUCTION.md)：五层题集使用纪律、隔离边界与 `single → single_persona` 任务构造原则。
3. [`EVALUATION_AND_HARNESS_GUIDANCE.md`](EVALUATION_AND_HARNESS_GUIDANCE.md)：Evaluation V2 四层解耦原则与 Harness V2 五模块设计方向。
4. [`TASK_PRODUCTION_SPEC_V2.md`](TASK_PRODUCTION_SPEC_V2.md)：现行 `Dev-SP-256 v1.1` 任务合成、脱敏与双审质量规范（取代试点期 [`TASK_PRODUCTION_SPEC_V1.md`](TASK_PRODUCTION_SPEC_V1.md)）。
5. [`STAGE_0A_MISSION.md`](STAGE_0A_MISSION.md)：*(历史归档)* Stage 0A 试点阶段任务书。
6. [`STAGE_A_IMPROVED_SFT_PLAN.md`](STAGE_A_IMPROVED_SFT_PLAN.md)：**Stage A 正式研究规划（Rev 1.3）** — Improved SFT（A0–A5）技术路线、资源授权边界、Stage A3.1 与 Stage A4a 完成态及 A3.2/A4b 衔接规则。
7. [`SFT_V2_ENGINEERING_CONTRACT.md`](SFT_V2_ENGINEERING_CONTRACT.md)：**SFT-V2 正式数据与训练工程合同（Rev 1.1 · Stage A3.0 Hardened）** — CLI v2 文件验真观测交付、精确重放状态分界、三视图严格白名单、Fail-Closed 数据准入门禁、哈希绑定与正式训练授权护栏（取代历史草案 [`SFT_V2_ENGINEERING_CONTRACT_DRAFT.md`](SFT_V2_ENGINEERING_CONTRACT_DRAFT.md)）。
8. [`TEACHER_SEMANTIC_QUALITY_SPEC.md`](TEACHER_SEMANTIC_QUALITY_SPEC.md)：**Teacher 语义质量与行为规范（Rev 1.0 · Stage A3.0）** — 十一条核心语义准则（含价格参考认知校准、材质边界、画像偏好与硬约束区分、禁元信息泄漏）、五级审核分类与受控修订派生规则。

## 2. Harness V2、WP6、V2.2 全量基线与 Stage A1–A4d 实证研究、最终收官报告

1. [`STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md`](STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md)：**最新权威正式收官主报告（Stage A4d — Final Lossless Low-Dose SFT & Stage A Closeout）** — `View-A4d-SurgicalClean-248-rev1` 因果语义审计与冻结、Colab NVIDIA L4 无损同步 offload 精确 62 步训练（`grad_cosine=0.999922`, `∑lr=0.0002015`, `‖ΔW‖=0.365443`, `HF 回读 SHA-256 100% 验真`）、5 模型公共 267 题 NLL 诊断、本地 Apple M5 Pro MLX 8-bit 15m/3m 散热双种子 512 轨正式评测（**`R_succ=63.67%`**, `NonBuy=7.42%`, `WrongBuy=20.51%`, `multi_opt=52.42%`, `single_opt=67.27%`, `RepSub=45.0/256`, `T0PN=23.83%`）、8 模型 × 13 运行（3,328 轨）全量对齐分析、预冻结四档裁决（**第一档 Tier 1**）与 Colab GPU 五项核账。
2. [`STAGE_A_FINAL_RESEARCH_SUMMARY.md`](STAGE_A_FINAL_RESEARCH_SUMMARY.md)：**Stage A 最终研究总结报告** — Phase I 顺风 SFT 至 Phase II 纠错 SFT 全阶段研究脉络、强证据 vs 提示性证据分层、残余问题及 Stage C Online RL 遗产继承指南（配套负责人决策备忘录 [`experiments/phase2/stage_a4d/STAGE_A_CLOSEOUT_AND_STAGE_C_INIT_DECISION_MEMO.md`](../../experiments/phase2/stage_a4d/STAGE_A_CLOSEOUT_AND_STAGE_C_INIT_DECISION_MEMO.md)）。
3. [`STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md`](STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md)：**Stage A4d 正式批准实验方案**（纠正 Draft 中 LoRA rank/seed/weight_decay/Schedule 2 种子/四档重叠等项，并保留原始设计提案 [`STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md`](STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md) 与 Draft 历史只读归档）。
4. [`STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md`](STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md)：*(历史设计期归档)* Stage A4d 原始设计提案与条件监督审计报告。
2. [`STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md`](STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md)：**Stage A 综合研究回顾报告（Rev v1.1 · 含 WP-A4d.1 有限勘误与交叉审阅增补）** — 覆盖 Phase I (`TEST-1343`, V1) 至 Phase II Stage A4c (`Dev-SP-256 v1.1`, 7 模型 / 11 运行 / 2,816 轨) 的独立综合复盘：真实 Qwen3-8B Tokenizer 三类数据配比与商品页 `Buy:Exit` 12.7×（首入商品 `Item #1` 30×）坍缩审计、购买与目标到达漏斗 `P(Buy)×P(S|Buy)`、Turn-0 历史锚定首搜价噪盲区及配对题内分层检验、精确 `256×11` 逐题演化热力矩阵（全 11 轮事后并集 `237/256 = 92.58%`）与 4×4 双通道正负抵消发现、6 张出版级图表 + 离线交互式逐题浏览器、完整证据索引（EV-01~EV-17）及配套 [`STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md`](../../STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md)（v1.1）、[`STAGE_A_NEXT_STEP_ROADMAP_MEMO.md`](../../experiments/phase2/stage_a_retrospective/STAGE_A_NEXT_STEP_ROADMAP_MEMO.md)（v1.1）与 [`STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md`](STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md)。
2. [`STAGE_A4C_SFT_DOSE_CALIBRATION_REPORT.md`](STAGE_A4C_SFT_DOSE_CALIBRATION_REPORT.md)：**Stage A4c 主报告（SFT Dose Calibration）** — 零重训拉取并验真无损 `M1-31`（`f63efa7f...`, `‖ΔW‖₂=0.7848`）与 `M2-30`（`1d2c9abc...`, `‖ΔW‖₂=0.7647`），按 30m/5m 本地 GPU 散热休息规范完成 Schedule 1 新增 512 轨零错评测，构建六模型 Schedule 1 剂量矩阵（全 256 题 + 前 202 题严格同 MLX-8bit 子集），揭示离线纠偏 SFT“错品买率 ↓ ↔ 未购买率 ↑”近 1:1 守恒置换现象，同步完成对 Stage A4b Rev 1.4 的有限口径与价格噪声来源勘误（WP-A4c.7），完整回答 Q1–Q16 并给出 Stage A4c Review Gate 建议。
2. [`STAGE_A4C_APPROVED_EXPERIMENT_PLAN.md`](STAGE_A4C_APPROVED_EXPERIMENT_PLAN.md)：**Stage A4c 正式批准执行方案**（含 WP-A4c.2 中间权重剂量核验与 WP-A4c.3 本地 GPU 散热休息规范）。
3. [`STAGE_A4B_CONTROLLED_TRAINING_REPORT.md`](STAGE_A4B_CONTROLLED_TRAINING_REPORT.md)：**Stage A4b 权威主报告（Rev 1.4 含 WP-A4c.7 第 8 节勘误）** — WP-A4b.1 Stage A3.2 质量修订与关门（`View-A4b-Primary-rev1` 248 题 / 989 监督轮 / 98,022 监督 tok）、`INC-A4b-001`（TRL 1.12.0 异步 Offload 梯度失真 `cos=0.3921`）根因定位与 PyTorch 同步 `save_on_cpu` 无损修复、无损 M1（`d7378329...`）与 M2（`f751ced7...`）严格 93 步训练与 100% 单次运行 HF 持久化绑定、四模型公共 267 题 Thought/Action/EOS NLL 诊断、完整四模型 × 双种子（`E1`/`A4a`/`M1`/`M2` 共 **2,048 轨**，含 M2 S1 `0..201` 本地 MLX 8-bit + 剩余 310 轨 Colab L4 FP8 8-bit 完整披露）配对统计与深度 A/B/G/C 行为机制分析、全部 25 项研究问题（Q1–Q25）解答及 Stage A4b Review Gate 路线建议。
2. [`STAGE_A4B_APPROVED_EXPERIMENT_PLAN.md`](STAGE_A4B_APPROVED_EXPERIMENT_PLAN.md)：**Stage A4b 正式批准实验方案**（含 Rev 1.1 无损修订与 Rev 1.2–1.4 评测后端执行裁决）。
3. [`STAGE_A3_2_QUALITY_REVISION_AND_GATE_CLOSEOUT.md`](STAGE_A3_2_QUALITY_REVISION_AND_GATE_CLOSEOUT.md)：**Stage A3.2 有限质量修订与关门报告**（`case_a32_084` T6 局部掩码、`case_a32_111/113/130` 独立盲审结论、统计口径勘误与 `View-A4b-Primary-rev1` 正式批准）。
4. [`STAGE_A3_2_PRODUCTION_REPORT.md`](STAGE_A3_2_PRODUCTION_REPORT.md)：**Stage A3.2 生产主报告（Rev 1.1 含 WP-A4b.1 勘误表）** — 450 题冻结 `E1` MLX 学生 rollout（Primary-360 + 依 §2.3 启用的 Reserve-90）、130 例一题一主分支互斥 Teacher 生产（Batch-0 校准压降双子页率 `30.77%→5.26%/2.63%`，总合格 `109/130 [B=48, A=31, G=16, C=14]`，16 例二次盲审 `93.75%` 一致并采纳 `case_a32_007` 剔除裁决）、`30→20` 稀缺历史锚定、全量 149 路子代理零越界隔离索引、`View-A4b-Primary` 三模板真实 Qwen3-8B CPU dry-run、A4b 精确 93-step 合同草案及全部 22 项研究问题（Q1–Q22）解答。
2. [`STAGE_A3_2_APPROVED_PRODUCTION_PLAN.md`](STAGE_A3_2_APPROVED_PRODUCTION_PLAN.md)：**Stage A3.2 最终批准生产方案** — 逐项记录交叉审议对原独立提案的 10 项修订、双口径分层供给预测、130 题主生产矩阵、分批门禁与硬预算。
3. [`STAGE_A3_2_AND_A4B_RESEARCH_DESIGN_PROPOSAL.md`](STAGE_A3_2_AND_A4B_RESEARCH_DESIGN_PROPOSAL.md)：*(历史研究档案，已完成交叉审议)* Stage A3.2 & A4b 独立研究方案原提案。
2. [`STAGE_A4A_CONTROLLED_TRAINING_REPORT.md`](STAGE_A4A_CONTROLLED_TRAINING_REPORT.md)：**Stage A4a 实证主报告（Rev 1.1: Controlled SFT-V2 Training & Diagnostic Evaluation）** — `View3-A4a-rev1` 训练前非破坏性质量修订（18 条修订 / 60 轮新增掩码 / δ 子页轮占比 `32.67%→10.56%`）与 A3.1 75 子代理脱敏转录补充、真实 Colab NVIDIA L4 12 项 GPU 预检与 `E1-A4a-Continue-v1` 30 步正式导出训练（`a4a-train-l4-export`: `loss=1.1968`, `delta_L2=0.3502`, `final=0607a22c...`；前序 `a4a-train-l4-v8` [`8acf615b..., loss=1.1974`] 生成 Pre/Ep1/Ep2 诊断 NLL；消耗 `3.22 CU`）、本地 Apple GPU MLX 8-bit 转换与双预冻结独立种子配对 `Dev-SP-256 v1.1` 评测（1,024 轨：总体 `+1.56 pp`, CI `[-2.54, +5.47]`；固定 `multi_opt` 切片显著 `+13.71 pp`, CI `[+5.65, +22.58]`；零过度探索副作用）及全部 15 项研究问题解答。
2. [`STAGE_A3_1_PRODUCTION_REPORT.md`](STAGE_A3_1_PRODUCTION_REPORT.md)：Stage A3.1 主报告（First Controlled Teacher Production & Historical Anchor Curation） — WP-A3.1-1 85 题分叉点逐题复核与 60 例冻结清单（58 独立题，60/60 精确重放，0 治理违规）、WP-A3.1-2 首批 60 例正式订阅 Agent Teacher 生产（20 α `100%` 实境执行 / `95.0%` 盲审通过；40 δ 含 10 γ `100%` 完成 / `77.5%` `r_succ=1.0` / `67.5%` `full` + `10.0%` `partial`；60/60 隔离清洁、289/289 全量观测包 SHA-256 验真）、WP-A3.1-3 70 条历史 Tier 1 锚定 V2.2 重放与逐轮盲审（57 `full` / 13 `partial`，揭示复杂层 50% 掩码梯度）、WP-A3.1-4 14 例独立二审一致性复核（12/14 = 85.7% 精确一致、0 漏检）、`a2_delta_case_a2_010` rev2.2 修订、158 条正式母库、4 套候选视图 Qwen3 Tokenizer CPU dry-run（View 3 默认联合 119 题 / 47,915 监督 Token）及 13 项核心研究问题与生产成本核查。
2. [`A3_1_PREP_STUDENT_STATE_EXPANSION_REPORT.md`](A3_1_PREP_STUDENT_STATE_EXPANSION_REPORT.md)：Stage A3.1-Prep 主报告 — WP1 完整观测包全文件 SHA-256 绑定与移除调试跳过开关、Case 012 回归轨 T0 掩码降级及三类结构化 Caveat 门禁、WP2 150 题合法官方 SP 本地 Apple GPU E1 K=1 采样（`50.85 min`、`0` 异常、`0` 治理违规）、WP3 104 候选分叉点（67 独立败题 + 83 成功行为盘点 + A1 剩余 18 题补充 + 16/16 CPU 精确重放抽检）及 8 项生产前决策支撑。
2. [`STAGE_A3_0_QUALITY_PATCH_REPORT.md`](STAGE_A3_0_QUALITY_PATCH_REPORT.md)：Stage A3.0 Quality & Engineering Patch 主报告 — CLI v2 观测截断根因与 3 例真实回归（0 截断、100% 实读）、45 前缀 22 字段精确重放验真、零侧信道三视图白名单、全量 38 条轨迹独立盲审复审（9 项降级/收紧）、Fail-Closed 门禁与修订干跑对比。
2. [`A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md`](A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md)：**A3 正式数据生产前决策备忘录** — 现有 240 探针与历史资产剩余供给精确盘点、本地 rollout 成本估算、八类行为覆盖、多维配比框架、精确分口径耗时核查、去阈值化 API 判据、A3.1 参考批次可行性分析及 7 项待裁决开放问题。
3. [`STAGE_A2_RESEARCH_REPORT.md`](STAGE_A2_RESEARCH_REPORT.md)：Stage A2 工程建设与小规模订阅 Agent 试点研究报告。
2. [`STAGE_A1_REVIEW_AMENDMENTS.md`](STAGE_A1_REVIEW_AMENDMENTS.md)：**Stage A1 审阅定向修正记录** — WP4 `a1_self_hv_014/011/023` 语义复核降级、历史机械 Tier 1 缺失 101 条全量分类补齐与轻抽检、以及 A1 五项严谨性表述校准。
3. [`STAGE_A1_RESEARCH_REPORT.md`](STAGE_A1_RESEARCH_REPORT.md)：**Stage A1 实证研究主报告（Rev 1.1）** — WP-A1-1 至 WP-A1-4 全部实证结论（E1 错买三维机理、4,335 条历史 V2.2 CPU 重放、SFT-V2 损失归一化核验、合法训练池 240 条本地 MLX 探针与 A2 构型评估）。
4. [`V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md`](V22_FULL_BASELINE_EVALUATION_AND_RESEARCH_REPORT.md)：**冻结开发基线** — Harness V2.2 (`v2.2-v2_default`, M5 off) 全量 `Dev-SP-256 v1.1`（E0 Base vs E1 SFT，256×2 = 512 条真实轨迹）配对评测、行为解耦与 Teacher Data V2 实证启发主报告。
5. [`V22_FULL_BASELINE_BEHAVIORAL_CASEBOOK.md`](V22_FULL_BASELINE_BEHAVIORAL_CASEBOOK.md)：V2.2 全量基线 10 组配对真实轨迹案例集（涵盖 E0 子页死循环、E1 冲动错品购买、M4 交替搜索真实挽回与 Catalog-Fine 真值对照）。
6. [`HARNESS_V2_IMPLEMENTATION_AND_VALIDATION_REPORT.md`](HARNESS_V2_IMPLEMENTATION_AND_VALIDATION_REPORT.md)：Stage 1A Harness V2（M1–M5）工程实现、CPU 机制测试与 4,029 题历史重放回归报告。
7. [`HARNESS_V2_STAGE1A_CLOSEOUT_REPORT.md`](HARNESS_V2_STAGE1A_CLOSEOUT_REPORT.md)：Stage 1A 收尾质量补丁（服务端状态安全、四层口径、预算一致性与 `v2.1` 冻结）。
8. [`WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md`](WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md)：WP6 真实模型评测主报告（Apple GPU MLX 8-bit，330 条轨迹、2×2 能力解耦、M3/M5 话术归因及 Teacher Data V2 前置建议；对应 V2.1 归档标签 `phase2-wp6-v2.1`）。
9. [`WP6_INTEGRATION_AND_INFERENCE_REPORT.md`](WP6_INTEGRATION_AND_INFERENCE_REPORT.md)：WP6 双工作线集成、遗留项关闭、`Dev-SP-256 v1.1` Overlay 接入与 Apple GPU MLX 推理准入报告。
10. [`WP6_BEHAVIORAL_CASEBOOK.md`](WP6_BEHAVIORAL_CASEBOOK.md)：WP6 10 组真实模型交互轨迹案例集（含 S28 单值误读、S08 价格跳变与 S23 交替搜索盲区，直接支撑主线 **Harness V2.2** 修订）。

## 3. 文档维护原则

- **区分不同评测口径**：严禁将 Phase II 本地 MLX 8-bit 开发评测（`diagnostic_only=true`）与 Phase I 正式 CUDA/Ascend BF16 `Milestone-TEST-1343` 结果混并。
- **实际证据优先于历史快照**：历史前置调研（`experiments/results/phase2_preliminary/`）与 Phase I 技术复盘（`experiments/results/phase1_retrospective/`）保持只读参考，当前状态以 [`collab/phase2/STATUS.md`](../../collab/phase2/STATUS.md) 与代码实测为准。
- **保护 Phase I 冻结合同**：不修改 `configs/training/eval_formal.yaml`、`configs/spec/project.yaml`、`experiments/datasets/single_persona_budgeted_v1.json`、`experiments/deviations.md`（追加只读）及 `DESIGN.md` 中 `[FROZEN]` 条款。
