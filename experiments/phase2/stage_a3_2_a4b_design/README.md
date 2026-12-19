# Phase II — Stage A3.2 & A4b 独立研究设计支撑证据索引

**阶段定位**：独立研究方案设计轮（零正式数据生产、零新增学生 rollout、零 GPU 训练/评测）  
**权威方案文档**：[`docs/phase2/STAGE_A3_2_AND_A4B_RESEARCH_DESIGN_PROPOSAL.md`](../../../docs/phase2/STAGE_A3_2_AND_A4B_RESEARCH_DESIGN_PROPOSAL.md)

## 文件与可复现来源索引

1. [`design_evidence_and_funnel_tables.json`](design_evidence_and_funnel_tables.json)：由 [`scripts/phase2/stage_a3_2_a4b_design_audit.py`](../../../scripts/phase2/stage_a3_2_a4b_design_audit.py) 直接读取本地原生治理注册表、A3.1-Prep 150 轨、A4a 训练视图 `View3-A4a-rev1` 与 `diagnostic_nll_report.json` 生成的可复核结构化统计，包含：
   - 官方合法 SP 池剩余未探针高洁净零簇重叠任务精确分层（总计 `2,646` 题）；
   - `View3-A4a-rev1` 全部 `484` 个有效监督轮的细粒度动作类别拆解（揭示真正退出错误商品详情页的 `click[< prev]` 仅 `6` 轮 = `1.24%`，而规格点击+购买收束占 `232` 轮 = `47.93%`）；
   - A4a 逐样本条件 `Action NLL` vs `Thought NLL` 按能力桶与数据来源的变化（显式绑定 `a4a-train-l4-v8`）；
   - A3.1-Prep 150 轨 E1 真实按层错误率（`wrong_item_ABG` vs `right_item_C`）；
   - A3.2 推荐采样规模（`Primary-360` + `Reserve-90`）、Teacher 尝试漏斗（`130` 尝试 → `101` 预期合格 + `20` 稀缺历史锚定）与合并视图 `View-A4b-Primary`（`240` 独立题 / `899` 监督轮 / `~90,941` 监督 Token）预测表。
2. 关联 WP-Design-7 非破坏性修订证据：
   - [`experiments/phase2/stage_a4a/training/nll_and_formal_run_provenance_binding.json`](../stage_a4a/training/nll_and_formal_run_provenance_binding.json)
   - [`experiments/phase2/stage_a4a/eval_analysis/paired_stats_and_behavioral_report.json`](../stage_a4a/eval_analysis/paired_stats_and_behavioral_report.json)
   - [`docs/phase2/STAGE_A4A_CONTROLLED_TRAINING_REPORT.md`](../../../docs/phase2/STAGE_A4A_CONTROLLED_TRAINING_REPORT.md)（Rev 1.1）
