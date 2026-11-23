#!/bin/bash
# 从 GitHub Release 附件在本地重新生成本目录的 report.md / report.json / error_analysis/。
# 27B 两个评测在 t010-27b-reference-v1；作对照的 E0/E1 固定 128 题在 t005-t014-fixed128-v1。
# 只需 Python 3 标准库（不需要 GPU 或 torch）。在仓库根目录运行：
#   gh release download t010-27b-reference-v1 -R zzyimpact/Shopping-Agent-RL -D t010
#   gh release download t005-t014-fixed128-v1 -R zzyimpact/Shopping-Agent-RL -D t010 \
#       -p 'base-single-persona-fixed128-sanitized-post32k-v1.tar.gz' -p 'sft-single-persona-fixed128-sanitized-v1.tar.gz' \
#       -p eval_128_single_persona.json
#   (cd t010 && sha256sum -c --ignore-missing SHA256SUMS)
#   bash experiments/results/t010_27b_reference/regenerate.sh t010 out
set -euo pipefail
REL=${1:?Release 下载目录}
OUT=${2:?输出目录}
X=$REL/x
mkdir -p "$X" "$OUT"
for f in "$REL"/*.tar.gz; do tar xzf "$f" -C "$X"; done

E0=$X/base-single-persona-fixed128-sanitized-post32k-v1/run
E1=$X/sft-single-persona-fixed128-sanitized-v1/run
B=$X/sulab-qwen38-27b-fp8-128-single_persona-seed1/run
BD=$X/sulab-qwen38-27b-fp8-128-tokens1024-diagnostic/run

python3 scripts/fixed128_report.py --task-manifest "$REL/eval_128_single_persona.json" \
  --title "固定 128 题：Qwen3.8-27B-FP8 强模型参考" \
  --run E0=$E0 --run E1=$E1 --run 27B=$B --run 27B-1024诊断=$BD \
  --exempt 27B --exempt 27B-1024诊断 \
  --compare E0:27B --compare E1:27B --compare 27B:27B-1024诊断 --compare E1:27B-1024诊断 \
  --out-md "$OUT/report.md" --out-json "$OUT/report.json"

PYTHONPATH=src python3 scripts/analyze_errors.py \
  --run E0=$E0 --run E1=$E1 --run 27B=$B --run 27B-1024诊断=$BD \
  --compare E1:27B --compare 27B:27B-1024诊断 --output-dir "$OUT/error_analysis"
