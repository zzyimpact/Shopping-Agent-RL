import json
import tarfile

from scripts import archive_runs


def test_small_files_to_git_big_files_listed_and_rest_packed(tmp_path):
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    (run / "config.json").write_text("{}")
    (run / "eval/summary.json").write_text(json.dumps({"complete": True, "episodes": 2, "metrics": {"r_succ": 0.5}}))
    (run / "eval/episodes.jsonl").write_text("{}\n{}\n")
    (run / "checkpoint.bin").write_bytes(b"x" * 2048)
    log = tmp_path / "a.log"
    log.write_text("stdout\n")
    git_out, rel = tmp_path / "git", tmp_path / "rel"
    archive_runs.main(["--run", f"r1={run}", "--log", f"r1={log}", "--code", str(tmp_path), "--python", "python3",
                       "--git-out", str(git_out), "--release-out", str(rel), "--large-mb", "0.001"])
    files = (git_out / "r1/files.tsv").read_text()
    assert "run/eval/episodes.jsonl" in files and "logs/0/a.log" in files
    assert "run/checkpoint.bin" in (git_out / "r1/large_items.tsv").read_text()
    assert (git_out / "r1/eval__summary.json").is_file() and (git_out / "r1/config.json").is_file()
    with tarfile.open(rel / "r1.tar.gz") as tar:
        names = tar.getnames()
    assert "r1/run/eval/episodes.jsonl" in names and "r1/logs/0/a.log" in names
    assert "r1/run/checkpoint.bin" not in names
    assert "| r1 | True | 2 | 0.500 |" in (git_out / "INDEX.md").read_text()
    assert "pip_freeze" in json.loads((git_out / "environment.json").read_text())
