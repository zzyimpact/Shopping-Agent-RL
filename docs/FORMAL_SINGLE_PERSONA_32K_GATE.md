# GPU-proven ORIGINAL_FULL_32K formal entry

32K_GPU_ADMISSION = PASS. FORMAL_32K_CONTRACT_WIRED = YES.
FORMAL_SFT_STARTED = NO. This change performs no GPU workload.

The verified run is `sft-gpu-admission-single-persona-32k-trainmode-v1`.
Its Phase A (29430 model-input tokens), three Phase B examples, and Phase C
(32 examples / one optimizer update / changed LoRA weights) passed.

The formal entry requires `--context-cap 32768` and `--gpu-admission-report`.
It rejects reduced views and requires the original **2659-example training
selection_manifest.json**, not the 32-example admission selection. The latter's
SHA remains `3e68e4aad2ebd1c7a0f236c3d19d6a390792cbf3a34d8059740eb12d8544af72`.
Frozen dataset SHA remains
`e61bb4515d07da9a1c589454b9bfeefd31c57ed306675ac809998c1040e6646c`.

The legacy PASS JSON has no explicit frozen count, trajectory truncation or
whole-example exclusion fields. The gate proves those using the exact frozen
train.jsonl hash and full training selection hash/count, and compares the actual
projected messages to the frozen messages before model imports. Explicit
contradictory report fields are rejected. No historical artifact is rewritten.

The gate checks phase results, finite loss/gradients, LoRA weight-change hashes,
decoder training/GC, use_cache=false, dependency versions, and runtime provenance.
Model/tokenizer metadata is checked before loading weights. Formal config remains
BF16 / SDPA / LoRA r8 alpha16 dropout0 q,k,v,o / assistant-only loss /
microbatch1 accumulation32 / four epochs / LR1e-5 / gradient checkpointing.
Updates are calculated as ceil(eligible_count / effective_batch) * epochs = 336.
Trainer, optimizer, scheduler, masking, and resume implementations are unchanged.
16K/12K artifacts remain historical diagnostics created before the train-mode /
decoder-GC correction, and remain usable by diagnostic tooling.

## Next GPU session: sanitized Base fixed-128

Only the user executes this after the code is synchronized. It starts/checks the
TEST-only service on 5200 (not the collection endpoint on 5100). Sanitization is
provided by the existing policy prompt formatter. This turn did not execute it.

```bash
(
set -euo pipefail
cd /root/autodl-tmp/shop-rl-eval/code
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=/root/autodl-tmp/shop-rl-preflight/.venv/bin/python
RUN=/root/autodl-tmp/shop-rl-eval/runs/base-single-persona-fixed128-sanitized-post32k-v1
LOG=/root/autodl-tmp/shop-rl-eval/logs/base-single-persona-fixed128-sanitized-post32k-v1.log
test ! -e "$RUN"
test ! -e "$LOG"
mkdir -p "$(dirname "$LOG")"
"$PY" scripts/eval_env.py start
"$PY" scripts/eval_env.py check
"$PY" -u scripts/eval_policy.py \
  --config configs/training/eval_formal.yaml --scenario single_persona \
  --model-path /root/autodl-tmp/Qwen3-8B \
  --manifest /root/data/shopsim/manifests/eval_128_single_persona.json \
  --endpoint http://127.0.0.1:5200 --output-dir "$RUN" \
  --fixed-128 --seed 1 --reward strict 2>&1 | tee "$LOG"
)
```

## Only after Base fixed-128 succeeds: formal SFT

This is four-epoch formal SFT, not admission. It creates a new run and cannot
consume or overwrite admission checkpoint-1. No automatic cap fallback exists.

```bash
(
set -euo pipefail
cd /root/autodl-tmp/shop-rl-eval/code
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=/root/autodl-tmp/shop-rl-preflight/.venv/bin/python
RUN=/root/autodl-tmp/shop-rl-eval/runs/sft-single-persona-full32k-4epochs-v1
LOG=/root/autodl-tmp/shop-rl-eval/logs/sft-single-persona-full32k-4epochs-v1.log
test ! -e "$RUN"
test ! -e "$LOG"
mkdir -p "$(dirname "$LOG")"
"$PY" -u scripts/train_sft.py \
  --config configs/experiments/single_persona_sft.yaml --scenario single_persona \
  --model-path /root/autodl-tmp/Qwen3-8B \
  --selection-manifest data/sft_frozen/single_persona_budgeted_v1/selection_manifest.json \
  --accepted-root data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151/accepted \
  --train-task-manifest /root/data/shopsim/manifests/train_single_persona.json \
  --context-cap 32768 --epochs 4 \
  --gpu-admission-report /root/autodl-tmp/shop-rl-eval/runs/sft-gpu-admission-single-persona-32k-trainmode-v1/sft_gpu_admission.json \
  --output-dir "$RUN" 2>&1 | tee "$LOG"
)
```
