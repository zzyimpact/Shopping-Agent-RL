#!/bin/bash
# 从 GitHub Release t005-t014-fixed128-v1 的附件在本地重新生成本目录的 report.md / report.json / error_analysis/。
# 只需 Python 3 标准库（不需要 GPU 或 torch）。在仓库根目录运行：
#   gh release download t005-t014-fixed128-v1 -R zzyimpact/Shopping-Agent-RL -D t005
#   (cd t005 && sha256sum -c SHA256SUMS)
#   bash experiments/results/t005_t014_fixed128/regenerate.sh t005 out
set -euo pipefail
REL=${1:?Release 下载目录}
OUT=${2:?输出目录}
X=$REL/x
mkdir -p "$X" "$OUT"
for f in "$REL"/*.tar.gz; do tar xzf "$f" -C "$X"; done

E0=$X/base-single-persona-fixed128-sanitized-post32k-v1/run
FS=$X/sulab-fewshot2-128-single_persona-seed1/run
S25=$X/e1-sft025-128-single_persona-seed1/run
S50=$X/e1-sft050-128-single_persona-seed1/run
E1=$X/sft-single-persona-fixed128-sanitized-v1/run
GS=$X/sulab-grpo-sft-init-ckpt26-128-single_persona-seed1/run
GD=$X/sulab-grpo-direct-ckpt14-128-single_persona-seed1/run

python3 scripts/fixed128_report.py --task-manifest "$REL/eval_128_single_persona.json" \
  --title "固定 128 题：SFT 数据量消融与 GRPO 中途 checkpoint" \
  --run E0=$E0 --run 少样本-2=$FS --run SFT-25=$S25 --run SFT-50=$S50 --run E1=$E1 \
  --run GRPO-SFT@26=$GS --run GRPO-Direct@14=$GD \
  --compare E0:SFT-25 --compare SFT-25:SFT-50 --compare SFT-50:E1 --compare SFT-25:E1 --compare E0:少样本-2 \
  --compare E1:GRPO-SFT@26 --compare E0:GRPO-Direct@14 \
  --train SFT-25=$X/sulab-sft-single-persona-frac025-32k-4epochs-v1/run \
  --train SFT-50=$X/sulab-sft-single-persona-frac050-32k-4epochs-v1/run \
  --train E1=$X/sft-single-persona-full32k-4epochs-v1/run \
  --out-md "$OUT/report.md" --out-json "$OUT/report.json"

PYTHONPATH=src python3 scripts/analyze_errors.py \
  --run E0=$E0 --run SFT-25=$S25 --run SFT-50=$S50 --run E1=$E1 --run GRPO-SFT@26=$GS --run GRPO-Direct@14=$GD \
  --compare E0:SFT-25 --compare SFT-25:SFT-50 --compare SFT-50:E1 --compare E1:GRPO-SFT@26 --compare E0:GRPO-Direct@14 \
  --output-dir "$OUT/error_analysis"
