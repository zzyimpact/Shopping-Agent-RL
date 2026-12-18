# Stage A3.1-Prep 实验产物目录索引

- **权威报告**：[`docs/phase2/A3_1_PREP_STUDENT_STATE_EXPANSION_REPORT.md`](../../../docs/phase2/A3_1_PREP_STUDENT_STATE_EXPANSION_REPORT.md)
- **状态**：**Completed · Stopped at A3.1-Prep Review Gate**（零修改 A1/A2/A3.0 原生只读资产）

## 目录结构

1. [`wp1_quality_fixes/`](wp1_quality_fixes/) — WP1.2 & WP1.3 修订账本与试点干跑对比：
   - `quality_audit_ledger_rev2_1.json`：非破坏性 rev2.1 审核账本（含 Case 012 回归轨 T0 掩码降级及三类结构化 Caveat 分类）
   - `master_pool_rev2_1.jsonl` & `selection_manifest_a3_1_prep_rev2_1.json`：修订母库与哈希绑定投影清单
   - `dry_run_rev2_1/sft_v2_preflight_report.json` & `dry_run_comparison_a3_0_vs_a3_1_prep.json`：修订后 CPU dry-run 与 A3.0 逐项差异对比
2. [`wp2_manifests/`](wp2_manifests/) — WP2 采样前冻结的任务清单与治理校验：
   - `batch1_manifest_120.json`：首批 120 题冻结清单（前 8 题标记为 `is_smoke_subset_8`）
   - `reserve_manifest_30.json`：预留 30 题冻结清单
   - `governance_verification_150.json`：全量 150 题治理零违规、零同簇重叠校验报告
   - `reserve_trigger_decision.json`：首批 120 题完成后触发预留 30 题的量化触发记录
3. [`wp3_inventory_150/`](wp3_inventory_150/) — WP3 全量 150 题原生验真、统计与初步候选状态盘点：
   - `native_integrity_verification.json`：150 轨完整性、零泄漏、零治理违规及全量原生文件 SHA-256 清单
   - `rollout_summary_stats.json`：分源/分层/分难度成功率、步数、长度、耗时、显存、Harness 干预与 A1 描述性对比
   - `preliminary_candidate_state_catalog.json`：A/B/C/G 104 个候选分叉点（67 独立败题）、79 轮合理学生对照、83 题成功行为盘点、A1 剩余 18 题补充对账及 16/16 CPU 精确重放抽检结果
   - `full_rollout_index.json`：全部 150 轨结构化索引

## 仓库外完整原生轨迹路径（已全部打包入 `Phase2-A3.1-Prep-Native-Traces.zip`）

- `/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a3_1-prep-runs/e1-sft-batch1-120-v2_2/`（120 轨完整 `episodes.jsonl`、`turns.jsonl`、`run_metadata.json`）
- `/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a3_1-prep-runs/e1-sft-reserve-30-v2_2/`（30 轨完整 `episodes.jsonl`、`turns.jsonl`、`run_metadata.json`）
