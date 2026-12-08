# Shopping-Agent-RL — Phase II 工程文档索引

**当前阶段：Stage 0A · Dataset Production Pilot & Evaluation Foundation**  
**协作入口**：[`collab/phase2/README.md`](../../collab/phase2/README.md) · [`collab/phase2/STATUS.md`](../../collab/phase2/STATUS.md)

本目录承载项目负责人审阅 Phase I 技术复盘与 Phase II 前置调研后形成的 Phase II 工程总体方案、数据治理原则、任务生产规范及评测基础指南。文档随实际工程进展持续维护，不覆盖 Phase I 冻结合同与历史研究快照。

## 1. 核心文档

1. [`PHASE2_ROADMAP.md`](PHASE2_ROADMAP.md)：Phase II 总体定位、已确认项目决策、阶段路线、资源原则以及与 Phase I 补评的独立推进边界。
2. [`STAGE_0A_MISSION.md`](STAGE_0A_MISSION.md)：Stage 0A 的实际工程范围（WP1–WP5）、资源权限、停止边界及审阅交付要求。
3. [`DATASET_GOVERNANCE_AND_TASK_PRODUCTION.md`](DATASET_GOVERNANCE_AND_TASK_PRODUCTION.md)：数据资产全貌、五层题集使用纪律、隔离要求以及 `single → single_persona` 试点质量目标。
4. [`EVALUATION_AND_HARNESS_GUIDANCE.md`](EVALUATION_AND_HARNESS_GUIDANCE.md)：Evaluation V2 原生记录与分析基础、分级验证体系，以及后续 Stage 1 Harness V2 已认可的五模块方向。
5. [`TASK_PRODUCTION_SPEC_V1.md`](TASK_PRODUCTION_SPEC_V1.md)：*(WP3 产出)* 可复用的 `single → single_persona` 生成规范、Schema 约定、脱敏与质量门禁说明。

## 2. 文档维护原则

- **区分已确认决策与开放建议**：对项目负责人已确认的决策保持语义一致；如实证数据或源码表明需要修改，须记录证据、影响与建议并提交负责人拍板，不将建议静默改为已批准决策。
- **实际证据优先于历史快照**：前置报告（`experiments/results/phase2_preliminary/`、`experiments/results/phase1_retrospective/`）的统计快照继续作为只读参考，实际口径以本仓库实测数据和可复现脚本输出为准。
- **保护 Phase I 冻结合同**：不修改 `configs/training/eval_formal.yaml`、`configs/spec/project.yaml`、`experiments/datasets/single_persona_budgeted_v1.json` 及 `DESIGN.md` 中 `[FROZEN]` 条款。
