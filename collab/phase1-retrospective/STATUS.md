# Phase I Retrospective & Phase II Strategy — Persistent Research State & Handoff Entry

## 1. Current Checkpoint & Repository State

| Field | Value |
| --- | --- |
| Last updated | 2026-12-04 12:38 CST (+08:00) |
| Task status | **COMPLETED (Phase I Retrospective & Phase II Engineering Strategy Research)** — *Note: Phase I formal closeout (1,302 evals pending) and Phase II formal implementation remain separate gates.* |
| Dedicated Worktree | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-retrospective` |
| Git Branch | `research/phase1-retrospective-phase2-strategy` (pushed to `origin/research/phase1-retrospective-phase2-strategy`, branched cleanly from `origin/main@9bfe55c`) |
| Protected Existing Worktrees | `Shopping-Agent-RL-phase1-interim`, `Shopping-Agent-RL-analysis`, `Shopping-Agent-RL`, `Shopping-Agent-RL-handoff`, `Shopping-Agent-RL-intake` — **0 modifications** |
| CPU Analysis Venv | `/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu/bin/python` |
| Local Verified Assets | **7/7 GitHub Releases (79/79 assets) verified locally** (`phase1-assets-intake/LOCAL_ASSET_RECEIPT_MANIFEST.csv`) |

---

## 2. Completed Research Modules Summary

| ID | Module | Status | Key Outputs |
| --- | --- | --- | --- |
| RM-00 | 独立工作区、CPU 环境与接管脚手架 | DONE | Worktree + `collab/phase1-retrospective/` |
| RM-01 | 既有审计（`phase1_final`）、历史本地报告（`t004`）与端到端源码复盘 | DONE | 完整核实 `src/`、`scripts/` 与 `ShopSimulator-main/` 契约及漏洞 |
| RM-02 | 最新阶段数据对账（集成 Direct 542 题）、共同完成集拆解与补评敏感性分析 | DONE | `scripts/01_*.py` + `tables/01_*.csv`（5 张表） |
| RM-03 | 全集 1,343 题重放真值 18 类互斥（MECE）归因、规格线索溯源与多规格跳价陷阱量化 | DONE | `scripts/02_*.py` + `tables/02_*.csv/json`（6 项产物，含 Direct 36 题 `P0-D2a`） |
| RM-04 | Teacher 5,997 次采集资产挖潜、`EA-03` 组内噪声模拟与 8B vs 27B 机制解耦 | DONE | `scripts/03_*.py` + `tables/03_*.csv/json`（4 项产物） |
| RM-05 | 跨模型逐题状态转移矩阵、6 张诊断策略图与 11 组真实轨迹正反例集 | DONE | `scripts/04_*.py` + `figures/fig01..06.png` + `CASEBOOK.md` |
| RM-06 | 核心主报告、结构化改进候选库（`PB-01..12`）与 V1→V2 路线图及防泄漏治理 | DONE | `REPORT.md`, `IMPROVEMENT_BACKLOG.md`, `PHASE2_ROADMAP_AND_GOVERNANCE.md`, `EVIDENCE_AND_ASSET_INDEX.md` |

---

## 3. Top Takeaways for Next Zero-Context Agent

1. **Read First**:
   - Core report: `experiments/results/phase1_retrospective/REPORT.md`
   - Actionable engineering backlog: `experiments/results/phase1_retrospective/IMPROVEMENT_BACKLOG.md`
   - Execution sequence & dataset governance: `experiments/results/phase1_retrospective/PHASE2_ROADMAP_AND_GOVERNANCE.md`
   - Real trajectories & counterexamples: `experiments/results/phase1_retrospective/CASEBOOK.md`
2. **Immediate Next Engineering Actions (Once Authorized by Project Owner to Begin Phase II Stage 0)**:
   - Execute **`PB-01`**: Carve out `dev_single_persona_v2.json` (`TRAIN-Dev-500`) from the 664 unfrozen official TRAIN tasks so `test_single_persona.json` (1,343) stays strictly read-only for milestone benchmarking;
   - Execute **`PB-02` & `PB-03`**: Enable native `policy_observation` + terminal `purchased_options` logging, add deterministic `--train-seed` to `remote_teacher_env_service.py` (fixing 98.2% within-group `price_upper` noise), and make Flask JNI execution single-threaded (fixing 26h JVM `SIGSEGV`);
   - Execute **`PB-05` + `PB-06` + `PB-07` (Stage 1)**: Implement **Price-Safe** spec state echo + loop/bracket guardrail (avoiding the 24.9% multi-option `option_to_price` jump abandonment trap proven in Cases `C03/C04`) + soft invalid-action recovery, paired with a ~2h single-GPU multi-option rebalanced SFT v2 / 178-pair DPO run targeting the `-23.5pp` `P(Succ | Click Target)` gap against 27B;
   - Execute **`PB-09` + `PB-10` (Stage 2)**: Run offline BM25 query precision ablation + collect 400–600 student-state Prefix DAgger `< prev` backtracking trajectories to break `14_B2` (`242` single-click distractor failures = `18.02%`).
3. **Separate Track — When Teacher Re-Authorizes sulab GPUs for Phase I Closeout**:
   - Follow `collab/phase1-closeout/STATUS.md` to finish the remaining **1,302** Phase I evaluations, merge shards, and re-run `experiments/results/phase1_retrospective/scripts/01_experimental_matrix_and_sensitivity.py` to refresh the partial cells in Chapter 3 of `REPORT.md`.
