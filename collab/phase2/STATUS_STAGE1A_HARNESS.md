# Phase II Stage 1A (WP4–WP5 + Closeout Quality Patch) — Harness V2 Independent Status & WP6 Handoff

> **并行协作隔离说明**：本文件为 Stage 1A（Harness V2 工作线）独立维护的状态与接管单。**未修改**公共 `collab/phase2/STATUS.md`、总体路线文档或并行数据工作线（`phase2/stage0b-eval-dataset-production`）负责的任何任务生产、治理注册表与 Manifest 文件，确保 WP6 合并零冲突。

| Field | Value |
|---|---|
| Last updated | 2026-12-09 CST (+08:00) |
| Stage / Scope | **Phase II Stage 1A Closeout — Harness V2 Quality Patch (`v2.1`) & Pre-integration Readiness** |
| Status | **STAGE 1A CLOSEOUT COMPLETED — READY FOR OWNER REVIEW & WP6 INTEGRATION** *(Stopped cleanly before WP6; zero GPU/model inference; unmerged)* |
| Worktree | `/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL-phase2-stage1a-harness` |
| Branch | `phase2/stage1a-harness-v2` |
| Base Commit | `fbbdfba` (`origin/phase2/stage0a-pilot-and-eval-foundation`) |
| Prior Commits | `bb1e262` (WP4 Harness V2 core), `b7fe280` (WP5 CPU validation & 4,029 regression) |
| CPU ShopSim + Lucene Venv | `/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python` |

## 1. Stage 1A Closeout Quality Patch (`v2.1`) Highlights

1. **M4 Safe Server-Side Rejection Policy** (`src/harness/shop_harness.py`, `src/training/rollout.py`, `src/env/teacher_env_client.py`):
   - Strictly separated local pre-step recovery from server-side rejection recovery.
   - Only HTTP 422 `malformed_action` (provably rejected before `env.step()`) and HTTP 200 `action_valid=False` passing all 4 safety gates (`done=False`, non-`buy now`, non-empty post state, byte-identical `post_obs==pre_obs` and `post_avail==pre_avail`) allow bounded recovery.
   - Any unverified 4xx error, state divergence, `done=True`, or server-rejected `buy now` immediately aborts safely as `server_state_uncertain` (never claims page unchanged, never retries uncertain purchases); infrastructure errors keep raising as `TeacherEnvError`.
2. **M4 Decoupled Redundant-Reclick vs Option-Oscillation Protection** (`src/harness/{config,state_tracker,guards}.py`):
   - Preserved default-ON same-value redundant reclick guard (0/8,173 historical obs/price changes).
   - Decoupled different-value oscillation into independent `option_oscillation_mode ∈ {"off", "revisit_guard"}`, defaulting to **`"off"`** across all presets so legitimate multi-option exploration (`A→B→C→D→E→F`) is never blocked; optional `"revisit_guard"` tracks per-group value history and intercepts only cyclic revisits to previously selected values (`oscillation_revisit_limit=3`) while always allowing brand-new values.
3. **M1 Adjacent Multi-Action Boundary & M2 Sticky Item-Scoped Degradation** (`src/harness/{normalizer,state_tracker}.py`):
   - M1 rejects directly adjacent multi-actions (`search[灰色]click[buy now]`, `click[a]click[b]`, `search[a]click【b】`) without breaking valid embedded-bracket clickables or bracketed search queries.
   - M2 `tracking_degraded` is now sticky for the remainder of the current item (including `item ↔ item_sub` round-trips), disabling M3 echo / M4 option guards / M5 buy remind until server state resets upon entering `search`/`results` or switching products.
4. **Strict V1/V2 Protocol Identity, Dev Train-RNG Matching & Unified Effective Budget** (`scripts/{eval_policy,remote_teacher_env_service}.py`, `src/training/{rollout,eval}.py`):
   - Both V1 and V2 evaluators enforce `expected_protocol_version` (legacy V1 servers omitting `protocol_version` stay compatible as `"v1"`, while V1 evaluator → V2 server mismatch is immediately rejected).
   - `--allow-dev-manifest` defaults to strict `train_rng == rng_contract(base_seed)` verification (with `--allow-unseeded-dev-env` debug opt-out), and `/health` + `eval_identity.json` log `rng_mode`, `catalog_sha256`, `custom_manifest_sha256`, `single_threaded`, and `effective_max_generation_turns`.
   - `eval_policy.py` rejects conflicting `harness_config.max_total_turns != max_action_steps`; `AgentRollout` enforces a single authoritative `effective_max_generation_turns` for both loop cap and M5 remaining-turn check.
   - Blocking budget semantics unified across code/tests/docs: `max_consecutive_interventions=3` allows up to 3 consecutive recovery feedbacks (4th aborts); `max_total_interventions=6` allows up to 6 per episode (7th aborts).
5. **Evaluation V2 Four-Layer Audit (`v1.2`)** (`src/analysis/{eval_v2_report,error_taxonomy}.py`, `src/rollout/harness_interface.py`):
   - Separates **A. Raw model errors** (excluding upstream bracket parser bugs & valid M5 buy attempts; marking missing legacy fields as `not_computable`), **B. Harness interventions by category**, **C. Model recovery dynamics** (next-turn valid vs next-turn env progress vs repeat error vs budget/server aborts), and **D. System outcomes & extra generation cost**.
   - Validated via 4-scenario native showcase (`experiments/phase2/harness_v2_validation/closeout_v2_1/four_scenario_eval_v2_report.{md,json}`).

## 2. Verification Summary

- Targeted CPU + real ShopSimulator + Lucene pytest: **205 passed, 0 failed, 4 skipped** (`9.21s`).
- Lightweight 4,029-episode Closeout delta audit (`closeout_4029_delta_check.json`): `0` spurious M2 sticky degradations; 1,228 historical revisions split cleanly into `442` new-value explorations + `786` old-value revisits.
- Official `tools/handoff.py --verify --base fbbdfba`: verified post-commit with `0` regressions vs `fbbdfba`, frozen contracts untouched, `0` new broad excepts (historical 14 baseline failures on untracked local `data/`/GPU deps unchanged and explicitly reported).

## 3. WP6 Pre-Integration Checklist (Read-Only Verified Against Data Workstream)

- **Zero file overlap** with Data Workstream (`phase2/stage0b-eval-dataset-production`, `Dev-SP-256 v1.1` / `Dev-Smoke-32 v1.1` / `Hard-Slice-100 v1`).
- **Items reserved for WP6**:
  1. Merge Data Workstream + Harness Workstream into an integration branch and re-run full CPU tests + governance check.
  2. Wire `src/data/phase2_dataset_loader.py:apply_synthesized_overlay_to_product(..., verify_gt_sha256=True)` into Dev runtime catalog generation or `remote_teacher_env_service.py` overlay loading, ensuring identical `catalog_sha256` and `--train-seed 1` across V1 and V2 servers.
  3. Run fixed-E1 V1 vs `v2_default` comparison first on `dev_smoke_32_v1.1`, then on `dev_sp_256_v1.1`; evaluate `v2_minimal_guard` and `v2_with_buy_remind` (M5) only as warranted by real-model evidence.
