import sys, json
from training.eval import load_task_ids
from training.grpo import task_schedule
from training.runtime import json_hash
tasks = load_task_ids(sys.argv[1], scenario="single_persona", split="train")
sched = task_schedule(tasks, seed=1, groups=8, updates=50)
print("schedule json_hash", json_hash(sched))
for p in sys.argv[2:]:
    ok = True
    for l in open(p):
        e = json.loads(l)
        if e.get("event") == "rollout":
            ok &= all(sched[i] == t for i, t in zip(e["schedule_indices"], e["task_ids"]))
    try:
        man = json.load(open(p.replace("metrics.jsonl","run_manifest.json")))
        mh = man["identity"]["inputs"]["task_schedule_sha256"] == json_hash(sched)
    except Exception as exc:
        mh = repr(exc)[:80]
    print(p.split("/x/")[1][:70], "| rollout tasks == recomputed schedule:", ok, "| manifest schedule hash equal:", mh)
