#!/usr/bin/env bash
# WP03 最终实验分析：从 recv 原始数据与 eval_audit 产物重生成 analysis/ 下全部表、图、stats.json、claims.csv。
# 无需 GPU、不连接远程机器。约 30 秒（不含 REAUDIT）。
#
# 用法（仓库根目录或任意目录均可）：
#   bash experiments/results/phase1_final/analysis/regenerate.sh            # 只重跑分析（读现有 eval_audit/episodes_long.csv.gz）
#   REAUDIT=1 bash experiments/results/phase1_final/analysis/regenerate.sh  # 先重跑评测证据审计，重建统一长表（约 7 秒，只用标准库）
#
# 补跑（E2 / SFT-25 / SFT-50）完成后：
#   1. 跨后端合并 / 分片合并完成，并通过审计；
#   2. 二选一：
#      a) 在 scripts/phase1_final/eval_evidence_audit.py 的 REGISTRY 登记合并目录，使长表出现 canonical 的完整行，然后 REAUDIT=1；
#      b) 或在 scripts/phase1_final/analysis_runs.json 把对应实验的 source 改为 episodes_dirs（见各条 _when_complete 示例）；
#   3. 把这三个实验的 identity 从 partial 改为 formal（覆盖不完整时脚本会拒绝并报出缺失区间）；
#   4. 运行本脚本。C3–C7、D1 与 SFT 数据量 full-test 曲线会自动计算，pending 行消失；
#   5. 按 tables/ 与 stats.json 更新 README.md 中标注【待 E2/SFT-25/50 完整结果】的段落与 claims.csv 的叙述。
#
# 依赖：本机 python3 无 numpy/pandas/matplotlib，用 uv 临时环境；中文字体使用系统 Noto Sans CJK / Noto Sans SC。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
RECV="${RECV:-/data/ubuntu/hongfei_1/phase1-closeout/recv}"

if [[ "${REAUDIT:-0}" == "1" ]]; then
  python3 -I scripts/phase1_final/eval_evidence_audit.py --recv "$RECV" --out experiments/results/phase1_final/eval_audit
fi

uv run --no-project --with numpy --with matplotlib --with pandas \
  python -I scripts/phase1_final/analysis.py \
  --config scripts/phase1_final/analysis_runs.json \
  --out experiments/results/phase1_final/analysis

du -sh experiments/results/phase1_final/analysis
