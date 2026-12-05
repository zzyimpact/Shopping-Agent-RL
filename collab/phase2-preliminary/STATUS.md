# Phase II Preliminary Investigation — Persistent Status & Handoff

| Field | Value |
| --- | --- |
| Last updated | 2026-12-06 CST (+08:00) |
| Status | **PRELIMINARY INVESTIGATION COMPLETED — Awaiting Project Owner Design Decisions** *(Not yet authorized for formal Stage 0 / Stage 1 implementation or dataset freezing)* |
| Worktree | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase2-prep` |
| Branch | `research/phase2-preliminary-investigation` (branched from `research/phase1-retrospective-phase2-strategy@0a6bb99`) |
| CPU Venv | `/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu/bin/python` |

## 1. Completed Deliverables
1. **Module A (`experiments/results/phase2_preliminary/EVALUATION_AND_DATASET_GOVERNANCE.md`)**:
   - Verified exact Catalog-Fine (23,421) × 4 official manifests × Teacher/SFT/GRPO exposure matrix (`01_*`, `02_*`).
   - Corrected 4 key items from Phase I retrospective: (a) Dev-500 eval time is 3.3h PRO 6000 / 12.9h 1×4090D, not 18 min; (b) GRPO 322/400 SFT overlap matches uniform expectation 320.07; (c) Unfrozen 664 has severe floor effect, 10× bracket-bug concentration, and only 223 multi-opt in 598 Teacher-Failed; (d) Remaining 18,755 items are human-annotated `single` tasks (15,602 completely clean untouched, 4,198 multi-opt, 100% TEST category coverage).
   - Evaluated Path 1/2/3 new-task construction feasibility & cost (Path 2 `single → single_persona` ≈ \$0.5–\$5 / 500 tasks) and proposed Option A five-tier dataset governance (`Dev-SP-300` + `Dev-Fast-100` + `Hard-Slice-100` + demoting `Fixed-128` to historical anchor).
   - Formalized Process-Level Evaluation Suite denominators, capability slicing, and 18×18 failure migration diffing.
2. **Module B (`experiments/results/phase2_preliminary/HARNESS_V2_PRELIMINARY_DESIGN.md`)**:
   - Audited shared vs divergent paths across `formal_collector.py`, `sft_data.py`, `grpo.py`, `eval.py`, `remote_teacher_env_service.py`, and `web_agent_text_env.py`.
   - Validated observation-only item-page parser & state tracker across **21,612 real `item_page` turns** (4,029 verified episodes) reaching **100.000% parse accuracy** after catching upstream `engine.py:297` trailing-space bug on `/`-terminated options (`03_*`).
   - Designed modular 5-component Harness V2 (Conservative Normalizer, State Tracker, Price-Safe Compact State Echo + Price-Range Anchor, Redundant-Reclick vs Legit-Revision Guard + Soft Invalid Recovery, Soft-Once Buy Pre-Check), dual-channel logging, low-cost 4-step ablation + 2×2 decoupling matrix, and Stage 0 dependency ordering (including newly proposed `PB-13` eval inference speedup).

## 2. Pending Project Owner Decisions (Before Phase II Engineering Plan)
- **D1 (Dataset Governance)**: Approve Option A (Path 2 synthesized `Dev-SP-300` + `Hard-Slice-100`, freeing 664 pool) vs zero-API interim Option B?
- **D2 (30-Task Pilot)**: Authorize a <\$1 30-task Path 2 synthesis pilot to calibrate style/difficulty before creating any formal Dev set?
- **D3 (`Fixed-128` Governance)**: Confirm retiring `Fixed-128` from daily accept/reject loops (historical anchor only)?
- **D4 (Harness V2 Protocol)**: Approve V2-flagged server non-greedy regex `^(search|click)\[(.*)\]$` (1-line fix for embedded `[...]`), `soft_remind_once` buy-check ablation, and transparent single-value option hints (no silent auto-click)?
- **D5 (`PB-13` Eval Speedup)**: Include lightweight vLLM / prefix-caching eval acceleration check in Stage 0?

## 3. Handoff Rule for Next Zero-Context Agent
Read `experiments/results/phase2_preliminary/README.md` and the two reports above; await explicit owner answers to D1–D5 before writing the Phase II formal engineering plan or modifying any production code/manifests.
