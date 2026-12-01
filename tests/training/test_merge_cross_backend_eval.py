import json
import sys
from pathlib import Path

import pytest

from tests.training.test_merge_eval_shards import TASKS, make_run  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from merge_cross_backend_eval import file_sha256, merge_cross_backend  # noqa: E402


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"tasks": [{"task_id": t, "scenario": "single", "official_split": "test"}
                                          for t in TASKS]}))
    return path


def backend_run(tmp_path, manifest, name, start, stop, machine, **override):
    """模拟另一台机器的一段：路径字段不同，其余身份相同。"""
    run = make_run(tmp_path, manifest, name, start, stop, model_path=f"/{machine}/model",
                   adapter_path=f"/{machine}/final", **override)
    recorded = json.loads((run / "run_manifest.json").read_text())
    recorded["identity"]["config"]["task_manifest"] = f"/{machine}/test.json"
    recorded["identity"]["inputs"].update(task_manifest_sha256=file_sha256(manifest),
                                          model_config_sha256="cfg", model_path=f"/{machine}/model",
                                          tokenizer_path=f"/{machine}/model")
    (run / "run_manifest.json").write_text(json.dumps(recorded))
    (run / "config.json").write_text(json.dumps(recorded["identity"]["config"]))
    return run


@pytest.fixture
def adapter(tmp_path):
    path = tmp_path / "adapter"
    path.mkdir()
    (path / "adapter_model.safetensors").write_bytes(b"weights")
    return path


def test_merges_across_machine_paths_and_records_backends(tmp_path, manifest, adapter):
    ascend = backend_run(tmp_path, manifest, "ascend", 0, 3, "npu")  # 超出下一段起点的题按归属丢弃
    nvidia = backend_run(tmp_path, manifest, "nvidia", 2, 4, "cuda")
    sha = file_sha256(adapter / "adapter_model.safetensors")
    summary = merge_cross_backend([(nvidia, "nvidia", adapter), (ascend, "ascend", adapter)],
                                  tmp_path / "merged", manifest=manifest, adapter_sha256=sha)
    assert summary["complete"] and summary["episodes"] == 4
    rows = [json.loads(l) for l in (tmp_path / "merged/eval/episodes.jsonl").read_text().splitlines()]
    assert [(r["manifest_index"], r["episode_seed"]) for r in rows] == [(0, 1), (1, 2), (2, 3), (3, 4)]
    meta = json.loads((tmp_path / "merged/merge.json").read_text())
    assert [(s["backend"], s["range"], s["dir"]) for s in meta["sources"]] == [
        ("ascend", [0, 2], str(ascend)), ("nvidia", [2, 4], str(nvidia))]
    assert meta["sources"][0]["original_paths"]["model_path"] == "/npu/model"
    assert meta["sources"][0]["segment_metrics"]["r_succ"] == 1.0
    assert meta["cross_backend"]["backends"] == ["ascend", "nvidia"]
    assert not (ascend / "merge.json").exists()  # 原分段不改


def test_rejects_non_path_config_difference(tmp_path, manifest, adapter):
    ascend = backend_run(tmp_path, manifest, "ascend", 0, 2, "npu")
    nvidia = backend_run(tmp_path, manifest, "nvidia", 2, 4, "cuda", reward_alpha=0.5)
    sha = file_sha256(adapter / "adapter_model.safetensors")
    with pytest.raises(ValueError, match="config"):
        merge_cross_backend([(ascend, "a", adapter), (nvidia, "n", adapter)], tmp_path / "m",
                            manifest=manifest, adapter_sha256=sha)


def test_rejects_wrong_adapter_or_manifest(tmp_path, manifest, adapter):
    ascend = backend_run(tmp_path, manifest, "ascend", 0, 2, "npu")
    nvidia = backend_run(tmp_path, manifest, "nvidia", 2, 4, "cuda")
    with pytest.raises(ValueError, match="adapter sha256"):
        merge_cross_backend([(ascend, "a", adapter), (nvidia, "n", adapter)], tmp_path / "m1",
                            manifest=manifest, adapter_sha256="0" * 64)
    other = tmp_path / "other.json"
    other.write_text(manifest.read_text() + " ")
    sha = file_sha256(adapter / "adapter_model.safetensors")
    with pytest.raises(ValueError, match="manifest sha256"):
        merge_cross_backend([(ascend, "a", adapter), (nvidia, "n", adapter)], tmp_path / "m2",
                            manifest=other, adapter_sha256=sha)


def test_rejects_gap(tmp_path, manifest, adapter):
    ascend = backend_run(tmp_path, manifest, "ascend", 0, 1, "npu")
    nvidia = backend_run(tmp_path, manifest, "nvidia", 2, 4, "cuda")
    sha = file_sha256(adapter / "adapter_model.safetensors")
    with pytest.raises(ValueError, match="covers 1 of tasks"):
        merge_cross_backend([(ascend, "a", adapter), (nvidia, "n", adapter)], tmp_path / "m",
                            manifest=manifest, adapter_sha256=sha)
