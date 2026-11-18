import json

import pytest

from scripts.make_sft_subsets import build_subsets, main


def selection(n=200):
    return {"dataset_version": "dv", "scenario": "single_persona",
            "artifacts": [{"path": f"{i}.json", "task_id": str(i), "accepted_id": f"a{i}"} for i in range(n)]}


CATEGORY = {str(i): ("鞋" if i < 150 else "包") for i in range(200)}


def test_subsets_are_nested_deterministic_and_stratified():
    subsets = build_subsets(selection(), CATEGORY, [0.5, 0.25], seed=1)
    quarter = {a["task_id"] for a in subsets[0.25]["artifacts"]}
    half = {a["task_id"] for a in subsets[0.5]["artifacts"]}
    assert len(quarter) == 50 and len(half) == 100 and quarter < half
    assert subsets[0.25]["category_counts"] == {"鞋": 37, "包": 13} or \
        subsets[0.25]["category_counts"] == {"鞋": 38, "包": 12}
    again = build_subsets(selection(), CATEGORY, [0.25], seed=1)
    assert again[0.25]["artifacts"] == subsets[0.25]["artifacts"]
    other = build_subsets(selection(), CATEGORY, [0.25], seed=2)
    assert other[0.25]["artifacts"] != subsets[0.25]["artifacts"]
    assert subsets[0.25]["dataset_version"] == "dv-frac025"


def test_rejects_non_train_and_bad_fraction(tmp_path):
    with pytest.raises(ValueError, match="TRAIN"):
        build_subsets(selection(), {}, [0.5], seed=1)
    with pytest.raises(ValueError, match="fractions"):
        build_subsets(selection(), CATEGORY, [1.0], seed=1)


def test_cli_writes_loadable_manifests(tmp_path):
    (tmp_path / "sel.json").write_text(json.dumps(selection()))
    (tmp_path / "train.json").write_text(json.dumps({"tasks": [
        {"task_id": k, "category": v, "official_split": "train"} for k, v in CATEGORY.items()]}))
    assert main(["--selection-manifest", str(tmp_path / "sel.json"), "--train-task-manifest",
                 str(tmp_path / "train.json"), "--output-dir", str(tmp_path / "out")]) == 0
    written = json.loads((tmp_path / "out" / "dv-frac050" / "selection_manifest.json").read_text())
    assert written["scenario"] == "single_persona" and len(written["artifacts"]) == 100
