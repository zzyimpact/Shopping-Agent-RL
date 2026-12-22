# Stage A4d — Final Low-Dose Lossless SFT Design Review Artifacts

- **Current Gate**: **Stopped at Stage A4d Design Review Gate** (`approval_status = "draft_pending_stage_a4d_review_gate"` across all candidate manifests and contracts; `0` new rollouts, `0` new Teacher production, `0` formal SFT training, `0` GPU sessions launched, `0` Holdout/TEST access).
- **Authoritative Main Design Proposal**: [`../../../docs/phase2/STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md`](../../../docs/phase2/STAGE_A4D_FINAL_LOW_DOSE_SFT_DESIGN_PROPOSAL.md)
- **PI Quick Decision Memo**: [`STAGE_A4D_PI_DECISION_MEMO.md`](STAGE_A4D_PI_DECISION_MEMO.md)
- **Stage A Retrospective v1.1 Errata & Cross-Review Addendum**: [`../../../docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md`](../../../docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_ERRATA_AND_ADDENDUM_A4D.md)

## Directory Structure & Reproducibility

1. **`scripts/`** (Deterministic CPU-only analysis, dry-run & packaging scripts):
   - `01_verify_retrospective_errata_and_cross_review.py`: Recomputes `WP-A4d.1` behavioral funnels (`P(Buy) x P(S|Buy)` and target-reach funnels), target vs non-target detail-page supervision, positional `Item #1` `Buy:Exit` collapse (`36.75:1 -> 6.80:1 -> 1.24:1`), 11-run Oracle union (`237/256`, `11/30` S1-stubborn solved in S2), Roadmap cleaning arithmetic (`8` formal `B_Exit_alpha` vs `11` exit-no-buy), and 4 cross-report engineering reconciliations.
   - `02_audit_conditional_states_and_candidate_views.py`: Audits 9 policy-observable conditional decision states (`S1..S9`) across `Phase1-2659`, `View3-119`, `View-A4b-248` (Direction A), and `View-A4d-SurgicalClean-248` (Direction B), constructs the fail-closed draft candidate pool & manifest, and executes 3-template Qwen3-8B Tokenizer dry-runs.
   - `03_derive_low_dose_sft_configs_and_budget.py`: Verifies HF `transformers==4.57.6` linear warmup exact step LRs (`0.0` error vs `A4a/M1` logs), runs 5,000-trial Monte Carlo per-task cumulative LR exposure checks (`1-Ep` 8 zero-LR tasks vs `2-Ep` 0 zero-LR tasks), compares 5 low-dose candidate schedules, derives empirical Colab NVIDIA L4 VRAM/CU budgets (`20.40 GiB` peak -> T4 rejected; L4 `~3.76 CU`), and emits machine-readable draft training & evaluation contracts.
   - `04_generate_a4d_figures.py`: Generates publication-grade vector & raster figures (`.png`, `.svg`, `.pdf`).
   - `05_build_and_verify_a4d_delivery_zips.py`: Builds and verifies dual delivery ZIP archives (`Phase2-StageA4d-Design-Review.zip` and `Phase2-StageA4d-Design-Evidence.zip`) with CRC, full extraction, manifest, and SHA-256 checks.
2. **`errata_and_cross_review/`**: `wp_a4d_1_verification_results.json`, `purchase_and_reach_funnel.csv`.
3. **`conditional_state_audit/`**: `conditional_9states_coverage_audit.json`, `conditional_9states_coverage_summary.csv`.
4. **`candidate_views/`**: `master_pool_a4d_surgical_clean_draft.jsonl`, `selection_manifest_view_a4d_surgical_clean_248_draft.json` (`approval_status = "draft_pending_stage_a4d_review_gate"`), `surgical_mask_revision_ledger.json`, `dry_run_3templates_verification.json`, `candidate_views_comparison.json`.
5. **`training_dose_and_budget/`**: `low_dose_schedule_comparison.json`, `low_dose_schedule_comparison.csv`, `colab_l4_resource_budget.json`.
6. **`contracts/`**: `A4D_TRAINING_EXPERIMENT_CONTRACT_DRAFT.json`, `A4D_EVALUATION_AND_STOPPING_CONTRACT_DRAFT.json`.
7. **`figures/`**: `fig01_a4d_conditional_states_and_item1_prior.{png,svg,pdf}`, `fig02_a4d_low_dose_schedule_and_dose_gap.{png,svg,pdf}`.
8. **`evidence_citations_index.json`**: Exact native file, line, hash, and script provenance index for every claim in Stage A4d.
