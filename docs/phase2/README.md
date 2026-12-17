# Shopping-Agent-RL — Phase II 工程与研究文档索引

**当前阶段：Stage A2 Completed · Ready for Stage A2 Review & Stage A3 Approval (`main`)**  
**权威状态与接管入口**：[`collab/phase2/STATUS.md`](../../collab/phase2/STATUS.md) · [`collab/phase2/README.md`](../../collab/phase2/README.md)

本目录承载 Phase II（Data-centric AI 与 Agent Evaluation）的总体路线、数据治理与任务生产规范、Harness V2 工程实现与 WP6 真实模型研究报告。文档随工程进展维护，不覆盖 Phase I 冻结合同与历史只读快照。

## 1. 路线与规范文档

1. [`PHASE2_ROADMAP.md`](PHASE2_ROADMAP.md)：Phase II 总体定位、已确认决策、阶段路线与资源原则。
2. [`DATASET_GOVERNANCE_AND_TASK_PRODUCTION.md`](DATASET_GOVERNANCE_AND_TASK_PRODUCTION.md)：五层题集使用纪律、隔离边界与 `single → single_persona` 任务构造原则。
3. [`EVALUATION_AND_HARNESS_GUIDANCE.md`](EVALUATION_AND_HARNESS_GUIDANCE.md)：Evaluation V2 四层解耦原则与 Harness V2 五模块设计方向。
4. [`TASK_PRODUCTION_SPEC_V2.md`](TASK_PRODUCTION_SPEC_V2.md)：现行 `Dev-SP-256 v1.1` 任务合成、脱敏与双审质量规范（取代试点期 [`TASK_PRODUCTION_SPEC_V1.md`](TASK_PRODUCTION_SPEC_V1.md)）。
5. [`STAGE_0A_MISSION.md`](STAGE_0A_MISSION.md)：*(历史归档)* Stage 0A 试点阶段任务书。
6. [`STAGE_A_IMPROVED_SFT_PLAN.md`](STAGE_A_IMPROVED_SFT_PLAN.md)：**Stage A 正式研究规划（Rev 1.1）** — Improved SFT（A0–A5）技术路线、资源授权边界、经 A2 实证校准的生产构型分工（δ 主力 + α 补齐 + γ 并入 δ + β 离线审计）及 A3/A4a 衔接规则。
7. [`SFT_V2_ENGINEERING_CONTRACT.md`](SFT_V2_ENGINEERING_CONTRACT.md)：**SFT-V2 正式数据与训练工程合同（Stage A2）** — 四级文本保真分层、可配置三模式 `<think>` 模板合同、Turn-Mask 与 EOS/32K 边界、CPU 集成验证与远程 A4a 预检边界、治理门禁与双起点 LoRA 加载合同（取代历史草案 [`SFT_V2_ENGINEERING_CONTRACT_DRAFT.md`](SFT_V2_ENGINEERING_CONTRACT_DRAFT.md)）。

## 2. Harness V2、WP6、V2.2 全量基线与 Stage A1/A2 实证研究报告

1. [`STAGE_A2_RESEARCH_REPORT.md`](STAGE_A2_RESEARCH_REPORT.md)：**最新研究主报告（Stage A2）** — 45 前缀复核与 45/45 精确重放验证、三视图因果隔离、订阅 Agent 真实小规模 Teacher 试点（18 α + 12 正式 δ 含 4 γ，10 重叠对照，33/33 隔离审计零越界）、独立盲审+后验审核、SFT-V2 最小实现与 24 条试点干跑预检、A3 方案及 API 必要性实证判断（完整回答 12 项核心问题）。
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
