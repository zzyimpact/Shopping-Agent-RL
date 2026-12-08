# Phase II Engineering — Persistent Status & Handoff

| Field | Value |
| --- | --- |
| Last updated | 2026-12-08 CST (+08:00) |
| Active Stage | **Stage 0A — Dataset Production Pilot & Evaluation Foundation** |
| Status | **STAGE 0A COMPLETED — STOPPED AT OWNER PILOT REVIEW GATE** *(Do NOT auto-scale/freeze Dev-SP-256 or implement Harness V2 before owner approval)* |
| Worktree | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase2` |
| Branch | `phase2/stage0a-pilot-and-eval-foundation` (branched from `origin/research/phase2-preliminary-investigation@f0e80b1`) |
| CPU Analysis Venv | `/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu/bin/python` |
| CPU ShopSim + Lucene Venv | `/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python` (OpenJDK 17 + Pyserini 0.17.1 + spaCy `zh_core_web_sm` + upstream `ShopSimulator`, pure CPU) |

## 1. Stage 0A Work Package Completion Matrix

| WP | Description | Status | Key Deliverables & Evidence |
| --- | --- | --- | --- |
| WP1 | Phase II engineering entry & persistent handoff | **Done** | `collab/phase2/{README,STATUS}.md`, `docs/phase2/{README,PHASE2_ROADMAP,STAGE_0A_MISSION,DATASET_GOVERNANCE_AND_TASK_PRODUCTION,EVALUATION_AND_HARNESS_GUIDANCE,TASK_PRODUCTION_SPEC_V1}.md` |
| WP2 | Lightweight task governance, exposure registry & isolation checks | **Done** | `src/data/task_governance.py`, `scripts/phase2/build_task_governance.py`, `tests/data/test_task_governance.py`, `experiments/phase2/governance/` (`23,421` tasks indexed, `0` isolation violations; discovered `189` upstream `instruction <-> attributes` column-swap defects & `268` empty-attribute entries) |
| WP3 | 30-task `single → single_persona` pilot, dual semantic audit & CPU env verification | **Done (Awaiting Owner Review)** | `src/data/task_synthesis.py`, `scripts/phase2/{validate_pilot_tasks,verify_tasks_cpu_env,generate_pilot_review_materials}.py`, `tests/data/test_task_synthesis.py`, `experiments/phase2/pilot_30/{PILOT_30_REVIEW_BOOK.md,PILOT_30_QUALITY_REPORT.md,pilot_30_tasks.jsonl,pilot_30_attempts_log.jsonl,pilot_30_cpu_env_verification.json,few_shot_examples.json}` — **30/30 auto pass, 30/30 independent semantic approval (R1 1/30 → R2 27/30 → R2b 30/30), 30/30 real CPU ShopSimulator + Lucene BM25 Top-20 + Oracle `R_succ=1.0`** |
| WP4 | Dev-SP-256 candidate pool, Fresh Holdout source reservation & Hard-Slice-100 | **Done** | `experiments/phase2/governance/{fresh_holdout_reserved_sources.json,dev_sp_256_candidate_sources.json,hard_slice_100_candidates.json,hard_slice_screening.json,hard_slice_100_cpu_env_verification.json,GOVERNANCE_AND_ISOLATION_REPORT.md}` — Fresh Holdout `400+7` reserved (not generated), Dev-SP-256 `256+64` candidates reserved (not generated/frozen), Hard-Slice-100 verified **100/100** in real CPU `WebAgentTextEnv` + Lucene (`99/100` visible BM25 Top-20) |
| WP5 | Evaluation V2 native logging, dual-channel Harness hook interface & CPU analytics CLI | **Done** | `src/rollout/harness_interface.py`, `src/training/{rollout,eval}.py`, `src/analysis/eval_v2_report.py`, `scripts/phase2/{eval_v2_report,run_eval_v2_cpu_fixture_demo}.py`, `tests/rollout/test_harness_interface.py`, `tests/analysis/test_eval_v2_report.py`, `experiments/phase2/eval_v2_examples/` (validated on real 1,343-task Phase I E0/E1/E3 replay + controlled CPU native fixtures) |

## 2. Boundary & Compliance Confirmation

- **Zero GPU / NPU / Apple GPU usage**, **zero remote server access**, **zero paid external LLM API calls**, **zero real LLM model inference/training**.
- **Zero edits** to Phase I frozen contracts (`configs/training/eval_formal.yaml`, `configs/spec/project.yaml`, `DESIGN.md` `[FROZEN]`, `experiments/datasets/single_persona_budgeted_v1.json`, `experiments/deviations.md`).
- **Not yet executed (strictly awaiting owner review & authorization)**:
  1. Scaling & freezing formal `Dev-SP-256` and selecting `Dev-Smoke-32` (Stage 0B).
  2. Generating `Fresh Holdout` (timing & size TBD).
  3. Implementing Harness V2 (M1–M5) (Stage 1) and running any real model inference (e.g., E1 baseline calibration on Pilot-30 / Dev-SP-256).

## 3. Items Ready for Project Owner Review & Decisions

1. **Pilot-30 Manual Review**: Review `experiments/phase2/pilot_30/PILOT_30_REVIEW_BOOK.md` and `PILOT_30_QUALITY_REPORT.md` to approve/adjust `docs/phase2/TASK_PRODUCTION_SPEC_V1.md` (V1.1).
2. **Stage 0B Authorization**: Confirm whether to scale `single → single_persona` generation to formal `Dev-SP-256` (optionally including approved Pilot-30 tasks with pilot provenance preserved, or generating 256 fresh tasks from `dev_sp_256_candidate_sources.json`), then pick `Dev-Smoke-32`.
3. **Stage 1 Authorization**: Confirm launching Harness V2 (M1–M5) CPU implementation & mechanism test suite, and whether to authorize local Apple GPU / remote GPU small-scale E1 smoke calibration afterwards.

## 4. Verification & Git State

- **Official `tools/handoff.py --verify --base origin/research/phase2-preliminary-investigation`** (with `.venv-shopsim-cpu`):
  - `测试：通过 346，失败 24（基线上同样失败 24，为本机缺 untracked data/ 或 upstream path），跳过 11；相对基线回归 0`
  - `冻结合同：未改动` | `实验记录：只追加，通过` | `数据/权重产物：未混入` | `密钥：未发现` | `新增宽泛 except 0 处` | **`验证：通过`**
- **Targeted CPU + Upstream ShopSimulator Pytest** (`tests/data/ tests/rollout/ tests/analysis/ tests/rewards/ tests/env/ tests/tools/ tests/training/test_rollout.py tests/training/test_eval.py`): **186 passed, 0 failed, 4 skipped** (`5.72s`).
- **Commits on `phase2/stage0a-pilot-and-eval-foundation`** (pushed to `origin`):
  - `94ea8b0` Establish Phase II Stage 0A engineering entry and collaboration docs (WP1)
  - `9a37169` Add lightweight task governance, candidate pools, and CPU-verified Hard-Slice-100 (WP2, WP4)
  - `4c8688b` Complete 30-task single->single_persona pilot with dual audit and CPU env verification (WP3)
  - `776ce61` Build Evaluation V2 native logging, dual-channel Harness hook interface, and CPU analytics CLI (WP5)

## 5. Handoff Rule for Next Zero-Context Agent

1. Read `collab/phase2/README.md`, this `STATUS.md`, and `docs/phase2/PHASE2_ROADMAP.md`.
2. Verify current git branch (`phase2/stage0a-pilot-and-eval-foundation`) and run CPU verification:
   ```bash
   export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home
   export UPSTREAM_ROOT=/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data/ShopSimulator
   PYTHONPATH="src:$UPSTREAM_ROOT/shop_env:$UPSTREAM_ROOT/shop_env/shop_env" \
     /Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python -m pytest -q tests/data/ tests/rollout/ tests/analysis/ tests/training/test_rollout.py tests/training/test_eval.py tests/rewards/
   ```
3. Do NOT scale Dev-SP-256 or implement Harness V2 until the project owner confirms the Stage 0A pilot review outcome.
