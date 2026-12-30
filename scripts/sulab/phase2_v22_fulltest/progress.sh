. $HOME/yanhongfei/shop-rl/phase2-v22-fulltest/env.sh
date; $PY - $RUNS/*/ <<'P'
import json,sys,pathlib
for d in map(pathlib.Path,sys.argv[1:]):
    f=d/"eval/episodes.jsonl"; e=[json.loads(l) for l in f.open()] if f.exists() else []
    er=d/"eval/errors.jsonl"; ne=sum(1 for _ in er.open()) if er.exists() else 0
    if not e: print(d.name,"0 episodes, errors",ne); continue
    w=sum(x["wall_time_s"] for x in e)/len(e); lo=e[0]["manifest_index"]; hi=672 if d.name.endswith("shard0") else 1343
    from collections import Counter
    print(f"{d.name}: {len(e)}/{hi-lo} avg {w:.0f}s env_wait {sum(x['environment_wait_s'] for x in e)/len(e):.1f}s steps {sum(x['steps'] for x in e)/len(e):.1f} ETA {(hi-lo-len(e))*w/3600:.1f}h errors {ne} status {dict(Counter(x['status'] for x in e))}")
P
