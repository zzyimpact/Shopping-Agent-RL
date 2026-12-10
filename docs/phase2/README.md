# Shopping-Agent-RL — Phase II 工程与研究文档索引

**当前阶段：Harness V2.2 Frozen · Mainline Consolidated (`main`)**  
**权威状态与接管入口**：[`collab/phase2/STATUS.md`](../../collab/phase2/STATUS.md) · [`collab/phase2/README.md`](../../collab/phase2/README.md)

本目录承载 Phase II（Data-centric AI 与 Agent Evaluation）的总体路线、数据治理与任务生产规范、Harness V2 工程实现与 WP6 真实模型研究报告。文档随工程进展维护，不覆盖 Phase I 冻结合同与历史只读快照。

## 1. 路线与规范文档

1. [`PHASE2_ROADMAP.md`](PHASE2_ROADMAP.md)：Phase II 总体定位、已确认决策、阶段路线与资源原则。
2. [`DATASET_GOVERNANCE_AND_TASK_PRODUCTION.md`](DATASET_GOVERNANCE_AND_TASK_PRODUCTION.md)：五层题集使用纪律、隔离边界与 `single → single_persona` 任务构造原则。
3. [`EVALUATION_AND_HARNESS_GUIDANCE.md`](EVALUATION_AND_HARNESS_GUIDANCE.md)：Evaluation V2 四层解耦原则与 Harness V2 五模块设计方向。
4. [`TASK_PRODUCTION_SPEC_V2.md`](TASK_PRODUCTION_SPEC_V2.md)：现行 `Dev-SP-256 v1.1` 任务合成、脱敏与双审质量规范（取代试点期 [`TASK_PRODUCTION_SPEC_V1.md`](TASK_PRODUCTION_SPEC_V1.md)）。
5. [`STAGE_0A_MISSION.md`](STAGE_0A_MISSION.md)：*(历史归档)* Stage 0A 试点阶段任务书。

## 2. Harness V2 与 WP6 实证研究报告

1. [`HARNESS_V2_IMPLEMENTATION_AND_VALIDATION_REPORT.md`](HARNESS_V2_IMPLEMENTATION_AND_VALIDATION_REPORT.md)：Stage 1A Harness V2（M1–M5）工程实现、CPU 机制测试与 4,029 题历史重放回归报告。
2. [`HARNESS_V2_STAGE1A_CLOSEOUT_REPORT.md`](HARNESS_V2_STAGE1A_CLOSEOUT_REPORT.md)：Stage 1A 收尾质量补丁（服务端状态安全、四层口径、预算一致性与 `v2.1` 冻结）。
3. [`WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md`](WP6_MODEL_EVALUATION_AND_RESEARCH_REPORT.md)：WP6 真实模型评测主报告（Apple GPU MLX 8-bit，330 条轨迹、2×2 能力解耦、M3/M5 话术归因及 Teacher Data V2 前置建议；对应 V2.1 归档标签 `phase2-wp6-v2.1`）。
4. [`WP6_INTEGRATION_AND_INFERENCE_REPORT.md`](WP6_INTEGRATION_AND_INFERENCE_REPORT.md)：WP6 双工作线集成、遗留项关闭、`Dev-SP-256 v1.1` Overlay 接入与 Apple GPU MLX 推理准入报告。
5. [`WP6_BEHAVIORAL_CASEBOOK.md`](WP6_BEHAVIORAL_CASEBOOK.md)：WP6 10 组真实模型交互轨迹案例集（含 S28 单值误读、S08 价格跳变与 S23 交替搜索盲区，直接支撑主线 **Harness V2.2** 修订）。

## 3. 文档维护原则

- **区分不同评测口径**：严禁将 Phase II 本地 MLX 8-bit 开发评测（`diagnostic_only=true`）与 Phase I 正式 CUDA/Ascend BF16 `Milestone-TEST-1343` 结果混并。
- **实际证据优先于历史快照**：历史前置调研（`experiments/results/phase2_preliminary/`）与 Phase I 技术复盘（`experiments/results/phase1_retrospective/`）保持只读参考，当前状态以 [`collab/phase2/STATUS.md`](../../collab/phase2/STATUS.md) 与代码实测为准。
- **保护 Phase I 冻结合同**：不修改 `configs/training/eval_formal.yaml`、`configs/spec/project.yaml`、`experiments/datasets/single_persona_budgeted_v1.json`、`experiments/deviations.md`（追加只读）及 `DESIGN.md` 中 `[FROZEN]` 条款。
