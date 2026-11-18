import json
import sqlite3

from scripts.teacher_reference import main, wilson


def make_run(root):
    root.mkdir()
    (root / "attempts").mkdir()
    db = sqlite3.connect(root / "state.sqlite")
    db.execute("CREATE TABLE attempts (attempt_id TEXT, task_id TEXT, scenario TEXT, status TEXT, "
               "artifact_path TEXT, started_at TEXT, finished_at TEXT, teacher_attempt INTEGER)")
    good = dict(r_succ=1.0, r_finish=1.0, r_strict=1.0, r_loose=1.0, r_category=1.0,
                r_attribute=1.0, r_option=1.0, r_price=1.0)
    attempts = [
        ("a1", "t1", "accepted", "A", 1, good),
        ("a2", "t1", "accepted", "B", 1, good),               # 第二遍，不计
        ("a3", "t2", "terminal_unsuccessful", "A", 1, {**good, "r_succ": 0.0, "r_option": 0.5}),
        ("a4", "t2", "accepted", "A", 2, good),               # 重试，不计
        ("a5", "t3", "infrastructure_interrupted", "A", 1, {}),
        ("a6", "t4", "teacher_empty_response", "A", 1, {}),
    ]
    for aid, tid, status, pass_name, ordinal, metrics in attempts:
        path = f"attempts/{aid}.json"
        (root / path).write_text(json.dumps({
            "status": status, "actions": ["search[x]"], "reward_metrics": metrics,
            "teacher_config": {"model": "teacher"},
            "formal_work": {"pass": pass_name, "attempt_ordinal": ordinal}}))
        db.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?)",
                   (aid, tid, "single_persona", status, path, "", "", ordinal))
    db.commit()


def test_first_attempt_reference(tmp_path):
    make_run(tmp_path / "run")
    assert main(["--run-root", str(tmp_path / "run"), "--output", str(tmp_path / "ref.json")]) == 0
    result = json.loads((tmp_path / "ref.json").read_text())
    assert result["episodes"] == 3 and result["skipped"]["infrastructure"] == 1
    assert abs(result["metrics"]["r_succ"] - 1 / 3) < 1e-9
    counts = result["error_analysis"]["primary_counts"]
    assert counts["success"] == 1 and counts["option_mismatch"] == 1 and counts["format_error"] == 1


def test_wilson_interval():
    low, high = wilson(19, 24)
    assert 0.59 < low < 0.60 and 0.90 < high < 0.91
    assert wilson(0, 0) is None
