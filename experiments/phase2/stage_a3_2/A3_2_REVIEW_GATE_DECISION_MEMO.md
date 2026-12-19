# Stage A3.2 Review Gate 决策备忘录（A4b 启动审议）

- **日期**：2026-12-20 CST (+08:00)
- **当前状态**：**STOPPED AT STAGE A3.2 REVIEW GATE**（待项目负责人审阅批准后方可进入 Stage A4b GPU 训练）
- **权威主报告**：[`docs/phase2/STAGE_A3_2_PRODUCTION_REPORT.md`](../../../docs/phase2/STAGE_A3_2_PRODUCTION_REPORT.md)
- **候选训练视图**：`View-A4b-Primary`（`approval_status = "pending_stage_a3_2_review_gate"`，[`selection_manifest_view_a4b_primary.json`](sft_v2_master_pool/selection_manifest_view_a4b_primary.json)）
- **精确实验合同草案**：[`A4B_EXPERIMENT_CONTRACT_DRAFT.json`](A4B_EXPERIMENT_CONTRACT_DRAFT.json)

---

## 1. 生产交付是否满足进入 A4b 审议条件

**结论：完全满足，建议批准进入 Stage A4b（先跑 `M1` + `M2`，保留 `M3` 为条件备选）。**

- **硬预算严格受控**：学生 rollout `450/450`（未越 450 上限，本地 Apple M5 Pro `183.93 min`），Teacher 主尝试 `130/130`（未动用 15 次条件补充，距 145 硬上限结余 15 次），稀缺历史候选审 `30` 选 `20`，**零 Colab GPU 消耗、零外部付费 API**。
- **质量与覆盖全面达标**：新合格 Teacher **`109`**（中心目标 101 / 下限 90）：`B=48`（下限 32）、`A=31`（下限 25）、`G=16`（下限 12）、`C=14`（下限 10）；新增未掩码真实错品退出 **`55` 轮**（下限 25）；合并视图 `View-A4b-Primary` 含 **`248` 独立题 / `990` 监督轮 / `98,221` 监督 Token**（历史占 `31.43%`），`exit_mismatched_item_to_list` 扩大 **`8.33×`**（`6 → 50` 轮），`list_reselection_after_exit` 扩大 **`5.93×`**（`14 → 83` 轮）。
- **审计零硬伤**：`149/149` 子代理 `real_oob_reads = 0`、`forbidden = 0`；`487/487` δ 轮全文件 SHA-256 绑定；`16` 例二次独立盲审 `15/16 (93.75%)` 一致，唯一分歧 `case_a32_007` 已采纳更严 `excluded` 裁决；三模板真实 Qwen3-8B CPU dry-run `0` 违规、`0` 截断、`0` 未掩码已标实质缺陷。

---

## 2. 请求负责人于 Review Gate 裁决的 4 项具体审批

1. **批准将 `View-A4b-Primary`（`N=248`, SHA-256 `25a067fd...`）的 `approval_status` 升级为 `approved_for_formal_training`**（仅限 Stage A4b 授权范围）。
2. **批准首轮 A4b 训练执行 `M1`（`E1-A4b-Continue-Primary`, `N=248`, `3 Epoch = 93 steps`）与 `M2`（`E1-A4b-BudgetControl-View3`, `N=119`, `--max-steps 93`）**：均从原始冻结 Phase I `E1` Adapter 出发，`Peak LR = 2e-5`, `warmup_ratio = 0.05`, `EffBS = 8`, `seed = 1`, Colab L4 BF16 + 无损 `activation_offloading=True`（合计预计 `~2.9–3.5 CU`）。
3. **批准复用 `E1` 与 `E1-A4a` 既有双种子结果，并新增 `M1` + `M2` 双种子 `Dev-SP-256` 本地 MLX 8-bit 评测**（`1,024` 轨，预计 `6.0–7.5 h`，预指定 `final` checkpoint，严禁依 Seed 1 挑跑 Seed 2）。
4. **确认 `M3`（`MergedBase-A4b-FreshLoRA` r=16 Attn+MLP）保持条件性延后**，待 `M1`/`M2` 双种子结果出炉后再决定是否启用。
