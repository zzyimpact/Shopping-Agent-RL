#!/bin/bash
# Phase I 资产接收（学生端）：下载指定 Release 附件 → sha256 校验 → 逐包解压到独立目录 → 写接收回执。
# 不覆盖已有文件：已存在且校验通过的附件跳过下载；解压目标目录已存在则跳过该包并在回执中注明。
# 依赖：gh（已登录且能读私有仓库）、sha256sum、tar、python3。
#
# 用法：
#   bash scripts/phase1_final/receive_assets.sh <接收根目录> <tag> [<tag> ...]
#   例：bash scripts/phase1_final/receive_assets.sh ~/shop-rl-assets phase1-final-closeout-v1 t004-full-test-v1
# 只取部分附件：PATTERN='*direct*' bash ... （传给 gh release download -p）
# 产物：<根>/<tag>/ 下为附件与 SHA256SUMS，<根>/<tag>/x/<附件名去 .tar.gz>/ 为解压内容，
#       <根>/receipt-<时间>.json 为回执（tag、附件、大小、sha256、校验结果、解压状态）。
set -euo pipefail
REPO=${REPO:-zzyimpact/Shopping-Agent-RL}
[ $# -ge 2 ] || { sed -n '2,12p' "$0"; exit 2; }
ROOT=$1; shift
mkdir -p "$ROOT"
RECEIPT="$ROOT/receipt-$(date -u +%Y%m%dT%H%M%SZ).jsonl"
fail=0
for TAG in "$@"; do
  dir="$ROOT/$TAG"; mkdir -p "$dir"
  echo "== $TAG → $dir"
  args=(); [ -n "${PATTERN:-}" ] && args=(-p "$PATTERN" -p SHA256SUMS)
  (cd "$dir" && gh release download "$TAG" -R "$REPO" --skip-existing ${args[@]+"${args[@]}"})
  [ -f "$dir/SHA256SUMS" ] || { echo "缺 SHA256SUMS：$TAG"; fail=1; continue; }
  # 只校验已下载的附件（PATTERN 时为子集）
  (cd "$dir" && awk '{print $2}' SHA256SUMS | while read -r f; do [ -f "$f" ] && grep -F "  $f" SHA256SUMS; done > .sums.present
   sha256sum -c .sums.present > .sums.result 2>&1) || true
  while read -r line; do
    f=${line%: *}; st=${line##*: }
    x=""
    if [ "$st" = OK ] && [[ "$f" == *.tar.gz ]]; then
      out="$dir/x/${f%.tar.gz}"
      if [ -e "$out" ]; then x=exists_skipped
      else mkdir -p "$out" && tar -xzf "$dir/$f" -C "$out" && x=extracted || { x=extract_failed; fail=1; }
      fi
    fi
    [ "$st" = OK ] || { fail=1; echo "  ！$f 校验失败：删除该文件后重跑本脚本即可重新下载"; }
    python3 - "$TAG" "$dir" "$f" "$st" "$x" >> "$RECEIPT" <<'PY'
import hashlib, json, os, sys
tag, d, f, st, x = sys.argv[1:]
p = os.path.join(d, f)
sha = None
for line in open(os.path.join(d, "SHA256SUMS")):
    h, name = line.split(maxsplit=1)
    if name.strip() == f:
        sha = h
print(json.dumps({"tag": tag, "asset": f, "bytes": os.path.getsize(p) if os.path.exists(p) else None,
                  "sha256_expected": sha, "verify": st, "extract": x or None, "path": os.path.abspath(p)},
                 ensure_ascii=False))
PY
    echo "  $f: $st ${x}"
  done < <(grep -E ': (OK|FAILED.*)$' "$dir/.sums.result")
  rm -f "$dir/.sums.present" "$dir/.sums.result"
done
echo "回执：$RECEIPT"
[ $fail = 0 ] && echo "全部校验通过" || { echo "存在校验或解压失败，见回执"; exit 1; }
