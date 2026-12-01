import json, sys, collections
for path in sys.argv[1:]:
    ev = [json.loads(l) for l in open(path)]
    roll = [e for e in ev if e.get("event")=="rollout"]
    kinds = collections.Counter(e.get("event") for e in ev)
    bad = 0; per_step = collections.Counter(); taskmap = {}
    conflict = 0
    for e in roll:
        u = e["update_index"]; per_step[u]+=1
        exp = [i for i in range(u*8, u*8+8) for _ in range(8)]
        if e["schedule_indices"] != exp: bad += 1
        for si, t in zip(e["schedule_indices"], e["task_ids"]):
            if taskmap.setdefault(si, t) != t: conflict += 1
        # 组内一致
    upd = [e for e in ev if e.get("event")=="update"]
    steps = [e["step"] for e in upd]
    print(path.split("/x/")[-1])
    print("  events:", dict(kinds))
    print("  rollout events:", len(roll), "distinct update_index:", len(per_step), "range", min(per_step), max(per_step))
    print("  update_index with >1 rollout (重复/中断):", {k:v for k,v in sorted(per_step.items()) if v>1})
    print("  cursor mismatches:", bad, " schedule_index->task conflicts:", conflict)
    print("  update steps logged:", len(steps), "distinct:", len(set(steps)), "max:", max(steps) if steps else None)
