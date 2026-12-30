"""§7.3 完整性自检：check_run.py <run_dir>..."""
import json, sys
from pathlib import Path
HV, HS = "v2.2-v2_default", "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9"
bad = 0
for d in map(Path, sys.argv[1:]):
    ev = d / "eval"; rows = lambda f: [json.loads(l) for l in (ev / f).open(encoding="utf-8") if l.strip()]
    ep, tu, s, i = rows("episodes.jsonl"), rows("turns.jsonl"), json.load(open(ev / "summary.json")), json.load(open(ev / "eval_identity.json"))
    c = {
        "files": all((d / f).exists() for f in (("config.json", "merge.json") if (d / "merge.json").exists() else ("config.json", "run_manifest.json", "metrics.jsonl"))) and (ev / "responses.jsonl").exists(),
        "episodes_1343_in_order": [e["manifest_index"] for e in ep] == list(range(1343)),
        "episode_seed": [e["episode_seed"] for e in ep] == list(range(1, 1344)),
        "turns_cover_all": {t["manifest_index"] for t in tu} == set(range(1343)),
        "turns_harness": {t.get("harness_version") for t in tu} == {HV},
        "summary": s.get("complete") is True and s.get("expected_episodes") == 1343,
        "identity": i.get("env_protocol_version") == "v2" and i["harness"]["harness_version"] == HV and i["harness"]["harness_config_sha256"] == HS,
    }
    bad += not all(c.values())
    print(d.name, "PASS" if all(c.values()) else "FAIL", c, {k: v for k, v in s.items() if not isinstance(v, (dict, list))})
sys.exit(bool(bad))
