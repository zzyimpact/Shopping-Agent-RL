# Phase II Stage 1A (WP4–WP5) — Harness V2 Independent Status & WP6 Handoff

> **并行协作隔离说明**：本文件为 Stage 1A（WP4–WP5 Harness V2 工作线）独立维护的状态与接管单。**未修改**公共 `collab/phase2/STATUS.md`、总路线文档或并行数据工作线（WP1–3）负责的任何任务生产、治理注册表与 Manifest 文件，以避免 WP6 集成前的合并冲突。

| Field | Value |
|---|---|
| Last updated | 2026-12-08 CST (+08:00) |
| Stage / Scope | **Phase II Stage 1A — WP4 (Harness V2 Implementation) & WP5 (CPU Validation & Regression)** |
| Status | **COMPLETED — READY FOR OWNER REVIEW & WP6 INTEGRATION** *(Stopped cleanly before WP6; zero GPU/model inference executed)* |
| Worktree | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase2-stage1a-harness` |
| Branch | `phase2/stage1a-harness-v2` |
| Base Commit | `fbbdfba` (`origin/phase2/stage0a-pilot-and-eval-foundation`) |
| CPU ShopSim + Lucene Venv | `/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python` |

## 1. Deliverables Summary

- **WP4 (Harness V2 Implementation)**:
  - Modular package `src/harness/{__init__,config,normalizer,state_tracker,state_echo,guards,shop_harness}.py` implementing M1–M5 behind the existing `HarnessHook` interface.
  - Presets: `v1` (`NoOpV1Harness`), `v2_minimal_guard` (M1+M2+M4, zero normal-turn shift), `v2_default` (recommended default: M1+M2+M3+M4, M5 off), `v2_with_buy_remind` (all M1–M5).
  - Rollout & Eval integration: `src/training/rollout.py`, `src/training/eval.py`, `scripts/eval_policy.py` (strictly backwards-compatible with V1 / Phase I frozen contracts).
  - Versioned environment protocol & PB-03 foundation: `scripts/remote_teacher_env_service.py` (`--protocol-version {v1,v2}`, scoped `parse_action_v2` without touching upstream source, default single-threaded in v2, optional `--train-seed` & `--custom-manifest`), `src/env/teacher_env_client.py`.
- **WP5 (CPU Validation, 4,029-Episode Regression & Evaluation V2 Refinement)**:
  - Unit, protocol & real-CPU ShopSimulator+Lucene E2E tests: `tests/harness/test_{m1_normalizer,m2_m3_state_and_echo,m4_m5_guards_and_rollout,real_cpu_shopsim_e2e}.py`, `tests/env/test_protocol_v2_service.py`.
  - Updated Evaluation V2 analytics: `src/analysis/eval_v2_report.py`, `src/analysis/error_taxonomy.py`, `tests/analysis/test_eval_v2_report.py`.
  - Regression & showcase runner + outputs: `scripts/phase2/run_harness_v2_cpu_regression.py` → `experiments/phase2/harness_v2_validation/` (`historical_4029_offline_audit.json`, `real_cpu_v1_vs_v2_cases.json`, `REAL_CPU_CASE_SHOWCASE.md`, `eval_v2_real_cpu_demo_V1_vs_V2.{json,md}`, `eval_v2_updated_replay_{E0_vs_E1,E1_vs_E3}.{json,md}`).
  - Technical report: `docs/phase2/HARNESS_V2_IMPLEMENTATION_AND_VALIDATION_REPORT.md`.

## 2. Verification Snapshot

- Targeted CPU + real ShopSimulator + Lucene pytest: **199 passed, 0 failed, 4 skipped** (`9.26s`).
- Official `tools/handoff.py --verify --base fbbdfba`: **377 passed, 14 failed (same 14 baseline env/data skips), 11 skipped, 0 regressions, frozen contracts untouched, 0 new broad excepts — PASS**.
- 4,029-episode historical offline audit (`E0/E1/E3`):
  - M2 item-page parsing: **21,612 / 21,612 (100.0%)**, 0 degraded.
  - M2 terminal tracked options vs real server `Purchased [SEP] options`: **2,610 / 2,610 (100.0%) exact match**.
  - M1 unambiguous repairs: **49 / 61** historical `malformed_action` + **68 / 521** `invalid_action`, 0 ambiguous guesses.
  - M4 redundant reclick invariance: **0 / 8,173** observation/price changes (including **0 / 122** cross-group reclicks); **1,228** legitimate same-group revisions 100% preserved.

## 3. Potential Integration Conflicts & WP6 Notes

- **Zero overlap with WP1–3 data files**: Did not touch `src/data/`, `experiments/phase2/governance/`, `experiments/phase2/pilot_30/`, `collab/phase2/STATUS.md`, or `docs/phase2/{PHASE2_ROADMAP,DATASET_GOVERNANCE_AND_TASK_PRODUCTION,TASK_PRODUCTION_SPEC_V1}.md`.
- **Expected clean merge in WP6**: Only check if WP1–3 modified `src/analysis/eval_v2_report.py` or `scripts/eval_policy.py` (unlikely; if so, resolve cleanly favoring Stage 1A V2 harness hooks + updated analytics).
- **WP6 Entry**: See Section 6 of `docs/phase2/HARNESS_V2_IMPLEMENTATION_AND_VALIDATION_REPORT.md` for exact commands to plug in Dev-SP-256 / Dev-Smoke-32 and run fixed-E1 V1 vs V2 controlled comparisons.
