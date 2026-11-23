"""scripts/fixed128_report.py：合成 4 题的评测目录，检查审计、均值与配对比较。"""

import hashlib
import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
METRICS = ("r_succ", "r_strict", "r_loose", "r_finish", "r_category", "r_attribute", "r_option", "r_price")


def _write_run(root: Path, name: str, tasks, succ, manifest_sha, *, seed_offset=1):
    d = root / name
    (d / "eval").mkdir(parents=True)
    rows = [{"manifest_index": i, "task_id": t["task_id"], "episode_seed": i + seed_offset,
             "reward_metrics": {m: float(s) for m in METRICS}} for i, (t, s) in enumerate(zip(tasks, succ))]
    (d / "eval/episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    mean = sum(succ) / len(succ)
    (d / "eval/summary.json").write_text(json.dumps({
        "episodes": len(rows), "complete": True, "status_counts": {"success": sum(succ)},
        "metrics": {m: mean for m in METRICS}, "diagnostics": {}}))
    (d / "config.json").write_text(json.dumps({"seed": 1, "base_seed": 1, "fixed_128": True, "adapter_path": None}))
    ids = "\n".join(t["task_id"] for t in tasks)
    (d / "run_manifest.json").write_text(json.dumps({
        "git_commit": "abcdef0123", "git_dirty": False,
        "identity": {"inputs": {"task_ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
                                "task_manifest_sha256": manifest_sha, "model_config_sha256": "a" * 64,
                                "model_index_sha256": "b" * 64, "tokenizer_config_sha256": "c" * 64}}}))
    (d / "metrics.jsonl").write_text(json.dumps({"event": "eval_start"}) + "\n")
    return d


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sys.modules.pop("fixed128_report", None)
    import fixed128_report
    return fixed128_report


def test_report_audits_and_compares(tmp_path, report):
    tasks = [{"task_id": f"t{i}", "domain": "d"} for i in range(4)]
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps(tasks))
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    a = _write_run(tmp_path, "a", tasks, [0, 0, 1, 0], sha)
    b = _write_run(tmp_path, "b", tasks, [1, 1, 1, 0], sha)
    out = tmp_path / "out"
    assert report.main(["--task-manifest", str(manifest), "--run", f"A={a}", "--run", f"B={b}",
                        "--compare", "A:B", "--out-md", str(out / "r.md"), "--out-json", str(out / "r.json")]) == 0
    data = json.loads((out / "r.json").read_text())
    assert data["all_checks_pass"]
    assert data["metrics"]["A"]["r_succ"]["mean"] == 0.25 and data["metrics"]["B"]["r_succ"]["mean"] == 0.75
    cmp = data["comparisons"][0]
    assert cmp["r_succ"]["delta"] == 0.5
    assert cmp["mcnemar_r_succ"] == {"both": 1, "only_a": 0, "only_b": 2, "p_exact": 0.5}


def test_report_flags_wrong_seed(tmp_path, report):
    tasks = [{"task_id": f"t{i}"} for i in range(3)]
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps(tasks))
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    a = _write_run(tmp_path, "a", tasks, [0, 1, 0], sha, seed_offset=2)
    out = tmp_path / "out"
    report.main(["--task-manifest", str(manifest), "--run", f"A={a}",
                 "--out-md", str(out / "r.md"), "--out-json", str(out / "r.json")])
    data = json.loads((out / "r.json").read_text())
    assert not data["all_checks_pass"]
    assert data["runs"][0]["checks"]["episode_seed_is_index_plus_base"] is False


def test_exempt_run_skips_cross_model_checks(tmp_path, report):
    tasks = [{"task_id": f"t{i}"} for i in range(3)]
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps(tasks))
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    a = _write_run(tmp_path, "a", tasks, [0, 1, 0], sha)
    big = _write_run(tmp_path, "big", tasks, [1, 1, 0], sha)
    m = json.loads((big / "run_manifest.json").read_text())
    m["identity"]["inputs"]["model_config_sha256"] = "d" * 64
    (big / "run_manifest.json").write_text(json.dumps(m))
    out = tmp_path / "out"
    common = ["--task-manifest", str(manifest), "--run", f"A={a}", "--run", f"Big={big}",
              "--out-md", str(out / "r.md"), "--out-json", str(out / "r.json")]
    report.main(common)
    assert not json.loads((out / "r.json").read_text())["all_checks_pass"]
    report.main(common + ["--exempt", "Big"])
    assert json.loads((out / "r.json").read_text())["all_checks_pass"]
