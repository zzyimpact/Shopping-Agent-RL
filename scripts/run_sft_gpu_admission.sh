#!/usr/bin/env bash
set -o errexit
set -o nounset
set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-$ROOT/models/Qwen3-8B}"
CONTEXT_CAP="${CONTEXT_CAP:-}"
if [[ "$CONTEXT_CAP" != "32768" && "$CONTEXT_CAP" != "16384" && "$CONTEXT_CAP" != "12288" ]]; then
  echo "SFT_GPU_ADMISSION: FAIL"
  echo "FAILURE_PHASE: preflight"
  echo "FAILURE_REASON: UNAPPROVED_CONTEXT_CAP"
  exit 2
fi
if [[ "$CONTEXT_CAP" == "32768" ]]; then LABEL="32k"; elif [[ "$CONTEXT_CAP" == "16384" ]]; then LABEL="16k"; else LABEL="12k"; fi
RUN_ID="${RUN_ID:-sft-gpu-admission-single-persona-${LABEL}-v1}"
OUT_DIR="${OUT_DIR:-$ROOT/../runs/$RUN_ID}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/$RUN_ID.log"
if [[ -e "$OUT_DIR" ]]; then
  REPORT="$OUT_DIR/sft_gpu_admission.json"
  if [[ ! -f "$REPORT" ]] || ! grep -Eq '"status": "FAIL"' "$REPORT"; then
    echo "SFT_GPU_ADMISSION: FAIL"
    echo "FAILURE_PHASE: preflight"
    echo "FAILURE_REASON: OUTPUT_DIR_ALREADY_EXISTS_REFUSING_OVERWRITE"
    exit 2
  fi
  echo "SFT_GPU_ADMISSION_RETRYING_PRIOR_FAILURE: $OUT_DIR"
fi
cd "$ROOT"
set +e
diagnostic_args=()
if [[ "${PHASE_A_DIAGNOSTIC_ONLY:-0}" == "1" ]]; then
  if [[ "$CONTEXT_CAP" != "12288" ]]; then
    echo "SFT_GPU_ADMISSION: FAIL"
    echo "FAILURE_PHASE: preflight"
    echo "FAILURE_REASON: DIAGNOSTIC_MODE_REQUIRES_12K"
    exit 2
  fi
  diagnostic_args+=(--phase-a-diagnostic-only)
fi
"$PYTHON_BIN" -u scripts/run_sft_gpu_admission.py \
  --model-path "$MODEL_PATH" --context-cap "$CONTEXT_CAP" --output-dir "$OUT_DIR" \
  "${diagnostic_args[@]}" 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e
if [[ -d "$OUT_DIR" ]]; then
  cp "$LOG" "$OUT_DIR/sft_gpu_admission.log"
fi
exit "$status"
