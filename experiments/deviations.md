# Current single_persona dataset deviation

The historical P3b-v1.1 collection plan targeted 6000 successful trajectories
per scenario (approximately two demonstrations per task) across two active
scenarios. The recorded run `formal-20260909T035508Z-17af7151` completed Pass A
for single_persona, reached 3000/3000 coverage slots, and was stopped before
Pass B/C when the teacher API budget was exhausted. Its collection status and
raw accepted artifacts remain historical and unchanged.

The current offline decision is a budgeted dataset freeze for
`single_persona` only. It starts from 2673 candidate accepted unique tasks and
freezes 2659 after offline terminal-integrity and target-id-exploitation gates;
there is one demonstration per task. Teacher models are retained as recorded.

`persona-policy-sanitizer-v1` removes identifier-only persona fields (including
`用户ID`) from policy-visible prompts. This changes the Persona policy-observation
contract; the historical Persona fixed-128 result is therefore historical only.
Future Base, SFT, Direct GRPO, and SFT→GRPO Persona runs must use this same
sanitizer version and a newly collected/evaluated sanitized Persona baseline.

## Dual context-cap runtime views

Correction: the immutable `single_persona_budgeted_v1` corpus freezes **2659**
examples (not 2668). Its content SHA256 remains
`e61bb4515d07da9a1c589454b9bfeefd31c57ed306675ac809998c1040e6646c`.

The original SFT target was `max_length=32768`, with all 2659 frozen examples
eligible and no trajectory truncation. Two Phase A GPU admissions OOMed on the
real longest example (`model_input_tokens=29430`). The approved response is to
keep the frozen teacher corpus unchanged and define two deterministic runtime
views using production `model_input_tokens`. Eligibility excludes a whole
example; trajectories are never truncated.

- Primary 16K candidate: 2643 eligible, 16 excluded (0.6017% of the corpus),
  898684/922052 supervised tokens retained (97.4657%). It removes all three
  `action_steps==30` examples; maximum retained action steps is 27.
- Fallback 12K candidate: 2629 eligible, 30 excluded (1.1282%),
  884768/922052 supervised tokens retained (95.9564%). It removes all three
  `action_steps==30` examples; maximum retained action steps is 24.

Neither cap is GPU-proven. Run 16K first. Run 12K only if 16K fails specifically
with CUDA OOM; correctness or preflight failures must be fixed instead. The
historical directory
`sft-gpu-admission-single-persona-v1-failed-eager-oom` is retained unchanged;
its name is historical and the eager attribution was not runtime-proven.

# Thesis scope (2026-11-18)

The graduation-thesis proposal narrows the required work to E0 (Base) and E1
(SFT) on `single_persona`, plus low-cost baselines (zero/few-shot, teacher
reference, data-size ablation) and error analysis. GRPO (E3 first, then E2) is
conditional on a dated decision gate and downgrade ladder. The DESIGN.md
experiment matrix remains the original paper-reproduction target. See
`docs/THESIS_SCOPE_AND_PLAN.md`.

# Strong-model reference via vLLM (T-010, 2026-11-20)

`Qwen/Qwen3.8-27B-FP8` (snapshot `017b9c7a`) is evaluated zero-shot on the
fixed-128 `single_persona` TEST subset as a reference upper bound only; it is
never used for training and its numbers are not merged into E0/E1 results.
Prompting, persona sanitization, TEST service, rewards, 30 action steps and the
frozen generation contract (non-thinking, temperature 0.7, top_p 0.8, top_k 20,
min_p 0, 512 new tokens, 32768 context budget) are unchanged. Differences:

- Generation runs in vLLM 0.34.0 (`vllm/vllm-openai:latest`, FP8 weights) through
  `--policy-endpoint`; the per-episode local seed does not control server-side
  sampling, so episodes are not seed-reproducible.
- Prompt length for the context budget comes from vLLM `/tokenize` with the same
  chat template; no local tokenizer is loaded, so `full_trajectory_tokens` and
  `observation_header_tokens` are recorded as null.
