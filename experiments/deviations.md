# Current single_persona dataset deviation

The historical P3b-v1.1 collection plan targeted 6000 successful trajectories
per scenario (approximately two demonstrations per task) across two active
scenarios. The recorded run `formal-20260909T035508Z-17af7151` completed Pass A
for single_persona, reached 3000/3000 coverage slots, and was stopped before
Pass B/C when the teacher API budget was exhausted. Its collection status and
raw accepted artifacts remain historical and unchanged.

The current offline decision is a budgeted dataset freeze for
`single_persona` only. It starts from 2673 candidate accepted unique tasks and
freezes 2659 after offline terminal-integrity and target-id-exploitation gates
(10 target-id exploitation + 4 invalid terminal = 14 excluded; see
`experiments/datasets/single_persona_budgeted_v1.json`);
there is one demonstration per task. Teacher models are retained as recorded.

`persona-policy-sanitizer-v1` removes identifier-only persona fields (including
`用户ID`) from policy-visible prompts. This changes the Persona policy-observation
contract; the historical Persona fixed-128 result is therefore historical only.
Future Base, SFT, Direct GRPO, and SFT→GRPO Persona runs must use this same
sanitizer version and a newly collected/evaluated sanitized Persona baseline.

# Thesis scope (2026-11-18)

The graduation-thesis proposal narrows the required work to E0 (Base) and E1
(SFT) on `single_persona`, plus low-cost baselines (zero/few-shot, teacher
reference, data-size ablation) and error analysis. GRPO (E3 first, then E2) is
conditional on a dated decision gate and downgrade ladder. The DESIGN.md
experiment matrix remains the original paper-reproduction target. See
`docs/THESIS_SCOPE_AND_PLAN.md`.
