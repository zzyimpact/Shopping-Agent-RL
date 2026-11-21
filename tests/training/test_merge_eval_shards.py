import json
import sys
from pathlib import Path

import pytest

from training.eval import evaluate_policy
from tests.training.test_rollout import FakeEnv, FakePolicy, step_payload

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from merge_eval_shards import merge  # noqa: E402

TASKS = ["t1", "t2", "t3", "t4"]


def make_run(root, manifest, name, start, stop, **override):
    run = root / name
    config = {"scenario": "single", "task_manifest": str(manifest), "base_seed": 1, "reward_alpha": 1.0,
              "output_dir": str(run), **({"start_index": start} if start else {}), **override}
    run.mkdir()
    (run / "config.json").write_text(json.dumps(config))
    (run / "run_manifest.json").write_text(json.dumps(
        {"identity": {"config": config, "inputs": {"task_count": 4}}, "git_commit": "abc"}))
    count = stop - start
    envs = iter([FakeEnv([step_payload("done", done=True, success=True)]) for _ in range(count)])
    policy = FakePolicy(["Thought: x\nAction: click[Buy]"] * count)
    evaluate_policy(policy=policy, scenario="single", task_ids=TASKS[:stop], env_factory=lambda: next(envs),
                    output_dir=run / "eval", start_index=start)
    return run


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"tasks": [{"task_id": t, "scenario": "single", "official_split": "test"}
                                          for t in TASKS]}))
    return path


def test_merge_drops_overshoot_and_covers_manifest(tmp_path, manifest):
    main = make_run(tmp_path, manifest, "main", 0, 3)  # 主运行跑过了分片起点
    shard = make_run(tmp_path, manifest, "shard", 2, 4)
    summary = merge([shard, main], tmp_path / "merged")
    assert summary["complete"] and summary["episodes"] == 4
    rows = [json.loads(l) for l in (tmp_path / "merged/eval/episodes.jsonl").read_text().splitlines()]
    assert [(r["task_id"], r["manifest_index"], r["episode_seed"]) for r in rows] == [
        ("t1", 0, 1), ("t2", 1, 2), ("t3", 2, 3), ("t4", 3, 4)]
    responses = (tmp_path / "merged/eval/responses.jsonl").read_text().splitlines()
    assert [json.loads(l)["manifest_index"] for l in responses] == [0, 1, 2, 3]
    sources = json.loads((tmp_path / "merged/merge.json").read_text())["sources"]
    assert [s["range"] for s in sources] == [[0, 2], [2, 4]]
    from training.runtime import sha256_file
    assert [s["episodes_sha256"] for s in sources] == [
        sha256_file(main / "eval/episodes.jsonl"), sha256_file(shard / "eval/episodes.jsonl")]


def test_merge_rejects_gap_and_config_mismatch(tmp_path, manifest):
    main = make_run(tmp_path, manifest, "main", 0, 1)
    shard = make_run(tmp_path, manifest, "shard", 2, 4)
    with pytest.raises(ValueError, match="covers 1 of tasks"):
        merge([main, shard], tmp_path / "out1")
    other = make_run(tmp_path, manifest, "other", 1, 4, adapter_path="x")
    with pytest.raises(ValueError, match="config"):
        merge([main, other], tmp_path / "out2")


@pytest.mark.parametrize("marker", ["abort_status.json", "invalidation.json", "audit_status.json"])
def test_merge_rejects_invalidated_source(tmp_path, manifest, marker):
    """T-015：合并不能绕过正式入口的失效/暂停检查。"""
    main = make_run(tmp_path, manifest, "main", 0, 2)
    shard = make_run(tmp_path, manifest, "shard", 2, 4)
    (shard / marker).write_text(json.dumps({"reason": "review reproduction"}))
    with pytest.raises(ValueError):
        merge([main, shard], tmp_path / "merged")


def test_merge_checks_recorded_config_identity(tmp_path, manifest):
    """T-015：外部 config 副本一致，不能掩盖真实运行配置不同。"""
    main = make_run(tmp_path, manifest, "main", 0, 2)
    shard = make_run(tmp_path, manifest, "shard", 2, 4)
    path = shard / "run_manifest.json"
    recorded = json.loads(path.read_text())
    recorded["identity"]["config"]["adapter_path"] = "different-adapter"
    path.write_text(json.dumps(recorded))
    with pytest.raises(ValueError):
        merge([main, shard], tmp_path / "merged")
