#!/usr/bin/env python3
"""数据量消融：从已冻结的 SFT 选择清单生成嵌套子集（如 25% ⊂ 50% ⊂ 100%）。

- 嵌套：小子集一定包含在大子集里，差异只来自数据量；
- 按商品类目分层：每个类目内按 sha256(seed:task_id) 排序，再按类目内分位数
  交错合并，使各子集的类目分布接近全集；
- 只读输入，输出新的 selection_manifest.json，可直接传给 scripts/train_sft.py。

示例：

    python scripts/make_sft_subsets.py \
        --selection-manifest /root/data/shopsim/sft/single_persona_budgeted_v1/selection_manifest.json \
        --train-task-manifest /root/data/shopsim/manifests/single_persona_train.json \
        --fractions 0.25 0.5 --seed 1 \
        --output-dir /root/data/shopsim/sft/single_persona_budgeted_v1/subsets
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


SUBSET_STRATEGY = "category-stratified-nested-sha256-v1"


def _rank(seed: int, task_id: str) -> str:
    return hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest()


def stratified_order(artifacts: list[dict], category_of: dict[str, str], seed: int) -> list[dict]:
    """返回一个确定的全序；取任意前缀都近似保持类目比例。"""
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in artifacts:
        groups[category_of.get(str(item["task_id"]), "")].append(item)
    keyed = []
    for items in groups.values():
        items.sort(key=lambda x: _rank(seed, str(x["task_id"])))
        for position, item in enumerate(items):
            keyed.append(((position + 0.5) / len(items), _rank(seed, str(item["task_id"])), item))
    keyed.sort(key=lambda x: (x[0], x[1]))
    return [item for _, _, item in keyed]


def build_subsets(selection: dict, category_of: dict[str, str], fractions: list[float],
                  seed: int) -> dict[float, dict]:
    artifacts = selection["artifacts"]
    if len({str(a["task_id"]) for a in artifacts}) != len(artifacts):
        raise ValueError("selection must have one artifact per task for this ablation")
    missing = [a["task_id"] for a in artifacts if str(a["task_id"]) not in category_of]
    if missing:
        raise ValueError(f"{len(missing)} selected tasks are absent from the TRAIN manifest")
    ordered = stratified_order(list(artifacts), category_of, seed)
    result = {}
    for fraction in sorted(fractions):
        if not 0 < fraction < 1:
            raise ValueError("fractions must be in (0, 1); the full set is the frozen dataset itself")
        count = round(len(ordered) * fraction)
        chosen = ordered[:count]
        result[fraction] = {
            **{k: v for k, v in selection.items() if k != "artifacts"},
            "dataset_version": f"{selection['dataset_version']}-frac{round(fraction * 100):03d}",
            "parent_dataset_version": selection["dataset_version"],
            "subset_fraction": fraction, "subset_seed": seed, "subset_strategy": SUBSET_STRATEGY,
            "category_counts": dict(Counter(category_of[str(a["task_id"])] for a in chosen).most_common()),
            "artifacts": chosen,
        }
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selection-manifest", required=True)
    parser.add_argument("--train-task-manifest", required=True)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--category-key", default="category")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    selection = json.loads(Path(args.selection_manifest).read_text(encoding="utf-8"))
    task_doc = json.loads(Path(args.train_task_manifest).read_text(encoding="utf-8"))
    tasks = task_doc.get("tasks", task_doc) if isinstance(task_doc, dict) else task_doc
    if any(t.get("official_split", "train") != "train" for t in tasks):
        raise ValueError("train task manifest contains non-TRAIN tasks")
    category_of = {str(t["task_id"]): str(t.get(args.category_key, "")) for t in tasks}
    subsets = build_subsets(selection, category_of, args.fractions, args.seed)
    out = Path(args.output_dir)
    summary = {"parent": selection["dataset_version"], "parent_count": len(selection["artifacts"]), "subsets": {}}
    for fraction, subset in subsets.items():
        directory = out / subset["dataset_version"]
        directory.mkdir(parents=True, exist_ok=False)
        path = directory / "selection_manifest.json"
        path.write_text(json.dumps(subset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary["subsets"][subset["dataset_version"]] = {
            "fraction": fraction, "count": len(subset["artifacts"]),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
