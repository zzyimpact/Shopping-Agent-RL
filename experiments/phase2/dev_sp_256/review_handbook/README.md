# Dev-SP-256 v1 全部 256 题紧凑人工审阅手册（索引）

本手册按 8 个均衡批次（每批 32 题，覆盖全部 9 大领域）呈现 `Dev-SP-256 v1` 的全部 256 道正式评测题，方便负责人与讨论助手快速逐题审阅。

| 批次 | 编号范围 | 题数 | 入选 Smoke-32 | R2 返工精修 | Fidelity `minor_issue` | 手册链接 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Batch 01 | `D001–D032` | 32 | 9 | 5 | 0 | [`DEV_SP_256_REVIEW_BATCH_01.md`](DEV_SP_256_REVIEW_BATCH_01.md) |
| Batch 02 | `D033–D064` | 32 | 7 | 4 | 0 | [`DEV_SP_256_REVIEW_BATCH_02.md`](DEV_SP_256_REVIEW_BATCH_02.md) |
| Batch 03 | `D065–D096` | 32 | 1 | 4 | 0 | [`DEV_SP_256_REVIEW_BATCH_03.md`](DEV_SP_256_REVIEW_BATCH_03.md) |
| Batch 04 | `D097–D128` | 32 | 4 | 1 | 0 | [`DEV_SP_256_REVIEW_BATCH_04.md`](DEV_SP_256_REVIEW_BATCH_04.md) |
| Batch 05 | `D129–D160` | 32 | 2 | 1 | 0 | [`DEV_SP_256_REVIEW_BATCH_05.md`](DEV_SP_256_REVIEW_BATCH_05.md) |
| Batch 06 | `D161–D192` | 32 | 4 | 3 | 1 | [`DEV_SP_256_REVIEW_BATCH_06.md`](DEV_SP_256_REVIEW_BATCH_06.md) |
| Batch 07 | `D193–D224` | 32 | 4 | 0 | 0 | [`DEV_SP_256_REVIEW_BATCH_07.md`](DEV_SP_256_REVIEW_BATCH_07.md) |
| Batch 08 | `D225–D256` | 32 | 1 | 4 | 2 | [`DEV_SP_256_REVIEW_BATCH_08.md`](DEV_SP_256_REVIEW_BATCH_08.md) |

## 关联机器可读证据（通过 `task_id` 稳定关联）
- 完整 256 题数据（含完整 9 块 Persona、双审核明细与 GT SHA-256）：[`../dev_sp_256_v1.jsonl`](../dev_sp_256_v1.jsonl)
- 全部剔除/替补/返工日志：[`../dev_sp_256_attempts_log.jsonl`](../dev_sp_256_attempts_log.jsonl)
- 双视角独立审核汇总：[`../dev_sp_256_dual_review_summary.json`](../dev_sp_256_dual_review_summary.json)
- 本地 CPU 真实环境验证原始记录：[`../dev_sp_256_cpu_env_verification.json`](../dev_sp_256_cpu_env_verification.json)
- `Dev-Smoke-32 v1` 清单：[`../dev_smoke_32_v1_manifest.json`](../dev_smoke_32_v1_manifest.json)
