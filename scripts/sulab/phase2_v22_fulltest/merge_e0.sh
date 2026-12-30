# 按交接文档 §6 合并 E0 两片并补齐 turns.jsonl / eval_identity.json
set -e
. $HOME/yanhongfei/shop-rl/phase2-v22-fulltest/env.sh
S0=$RUNS/e0-v22-fulltest-seed1-shard0 S1=$RUNS/e0-v22-fulltest-seed1-shard672 MERGED=$RUNS/e0-v22-fulltest-seed1-merged
PYTHONPATH=$CODE/src $PY $CODE/scripts/merge_eval_shards.py --output-dir $MERGED $S0 $S1
$PY - $S0 $S1 $MERGED <<'PY'
import json, shutil, sys
from pathlib import Path
s0, s1, out = map(Path, sys.argv[1:4])
def read_range(p, lo, hi):
    f = p / "eval/turns.jsonl"
    if not f.exists():
        return []
    return [ln for ln in f.read_text(encoding="utf-8").splitlines()
            if ln.strip() and lo <= json.loads(ln)["manifest_index"] < hi]
turns = read_range(s0, 0, 672) + read_range(s1, 672, 1343)
(out / "eval/turns.jsonl").write_text("\n".join(turns) + "\n", encoding="utf-8")
shutil.copy2(s0 / "eval/eval_identity.json", out / "eval/eval_identity.json")
print(f"merged turns: {len(turns)} lines")
PY
