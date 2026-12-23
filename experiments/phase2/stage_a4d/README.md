# Stage A4d — Final Lossless Low-Dose SFT & Stage A Closeout Artifacts

- **Current Gate**: **COMPLETED — Stopped at Stage A Final Closeout Review Gate** (Stage A offline data scaling & SFT optimization permanently closed; awaiting PI authorization for Stage C Online RL).
- **Pre-Frozen 4-Tier Verdict**: **`Tier_1_Promote_Primary_Stage_C_Init` (第一档)** on pre-bound **`A4d-Final` (`step_062`)** (`R_succ = 63.67%`, `NonBuy = 7.42%`, `WrongBuy = 20.51%`, `multi_opt = 52.42%`, `single_opt = 67.27%`, `RepSub = 45.0/256`, `T0PN = 23.83%`).
- **PI-Authorized Supplemental Mid-Training Calibration (`A4d-Step31`, Epoch 1, `‖ΔW‖=0.281`)**: Dual-seed 512-traj MLX 8-bit (`15m/10m` thermal rest, 0 errors): **`R_succ = 64.06%`** (`S1 63.67% / S2 64.45%`), **`BothWin = 131`**, `NonBuy = 6.25%`, `WrongBuy = 21.09%`, `multi_opt = 53.23%`, `single_opt = 67.53%`, **`RepSub = 26.0/256`**, `T0PN = 25.20% (129/512)`, `E1 steady-win retention = 89.6% (S1/S2→NB = 4/2)`. Both checkpoints sit on a flat, robust low-dose Pareto plateau (`+0.39 pp`, CI `[-3.71, +4.49]`).

## Authoritative Closeout Documents
1. Formal Training, Evaluation & Closeout Report: [`../../../docs/phase2/STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md`](../../../docs/phase2/STAGE_A4D_TRAINING_EVALUATION_AND_CLOSEOUT_REPORT.md)
2. Stage A Final Research Summary: [`../../../docs/phase2/STAGE_A_FINAL_RESEARCH_SUMMARY.md`](../../../docs/phase2/STAGE_A_FINAL_RESEARCH_SUMMARY.md)
3. Stage A Closeout & Stage C Init Policy Decision Memo: [`STAGE_A_CLOSEOUT_AND_STAGE_C_INIT_DECISION_MEMO.md`](STAGE_A_CLOSEOUT_AND_STAGE_C_INIT_DECISION_MEMO.md)
4. Approved Experiment Plan: [`../../../docs/phase2/STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md`](../../../docs/phase2/STAGE_A4D_APPROVED_EXPERIMENT_PLAN.md)
5. Preserved Historical Design Review Docs (read-only): [`../../../docs/phase2/STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md`](../../../docs/phase2/STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md), [`STAGE_A4D_PI_DECISION_MEMO.md`](STAGE_A4D_PI_DECISION_MEMO.md), [`../../../docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md`](../../../docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md)

## Directory Structure & Reproducibility
1. **`contracts/`**:
   - `A4D_APPROVED_TRAINING_CONTRACT.json`, `A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json` (formal approved contracts)
   - `A4D_TRAINING_EXPERIMENT_CONTRACT_DRAFT.json`, `A4D_EVALUATION_AND_STOPPING_CONTRACT_DRAFT.json` (preserved drafts)
2. **`data/`** (`View-A4d-SurgicalClean-248-rev1`, `approved_for_formal_training` scoped to Stage A4d only):
   - `master_pool_a4d_surgical_clean_rev1.jsonl` (`6c0bc62e...`)
   - `selection_manifest_view_a4d_surgical_clean_248_rev1.json` (`928bd519...`)
   - `a4d_final_data_quality_audit_ledger.json` (complete Turn-0 / causal backtrack / 5 subpage / 3-for-3 swap audit ledger)
   - `view_a4d_surgical_clean_248_rev1_dry_run_3templates.json` & `official_cli_dry_run_empty_think/sft_v2_preflight_report.json`
3. **`training/a4d_final/`** (single-run exact provenance `a4d_final_formal_lossless_v1`, Colab L4):
   - `sft_v2_train_summary.json`, `resolved_runtime_config.json`, `sft_v2_init_report.json`, `optimizer_steps.jsonl`, `persistence_verification.json`, `provenance_binding.json`, `nll_a4d_final.json`, `train.log`
4. **`analysis/`** (all 8 models / 13 runs = 3,328 Dev-SP-256 trajectories):
   - `stage_a4d_full_analysis.json`, `stage_a4d_verdict.json`, `per_task_alignment_dev256_8models_13runs.json`, `unified_capability_matrix_8models_13runs.csv`
5. **`figures/`**:
   - `fig01_dev256_per_task_heatmap_8models.{png,svg}`
   - `fig02_4x4_transitions_and_dual_channels_a4d.{png,svg}`
   - `fig03_dose_behavior_frontier_stage_a_final.{png,svg}`
   - `fig04_data_cleaning_and_5model_nll.{png,svg}`
   - `fig05_capability_slices_and_verdict_dashboard.{png,svg}`
   - `interactive_task_explorer_stage_a_final.html` (256 tasks × 13 runs static explorer)
   - Preserved design review figures (`fig01_a4d_*`, `fig02_a4d_*`)
6. **`scripts/`**:
   - `01`–`05` (preserved design review scripts)
   - `06_build_final_approved_view_a4d_rev1.py` (WP-A4d.2 causal semantic audit & view freeze)
   - `07_analyze_a4d_full_comparison.py` (WP-A4d.6 full 8-model/13-run analysis & 4-tier verdict engine)
   - `08_generate_a4d_visualizations_and_explorer.py` (WP-A4d.6 figures & interactive HTML explorer)
   - `09_build_and_verify_a4d_final_zips.py` (WP-A4d.7 dual ZIP builder & verifier)
7. **Preserved Design Review Directories**: `errata_and_cross_review/`, `conditional_state_audit/`, `candidate_views/`, `training_dose_and_budget/`, `evidence_citations_index.json`, `DELIVERY_ZIPS_MANIFEST.json`.
8. **Final Delivery Manifest**: `DELIVERY_ZIPS_MANIFEST_FINAL.json` covering `Phase2-StageA4d-Review.zip` and `Phase2-StageA4d-Native-Traces.zip`.
