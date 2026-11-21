#!/usr/bin/env python3
"""把同一评测的分片（--start-index）按题号拼成一个完整运行，原分片目录不改。

用法：merge_eval_shards.py --output-dir <新目录> <主运行目录> <分片目录> ...
分片按 start_index 排序；前一段超出下一段起点的多余题丢弃。各段 config 除
output_dir / start_index 外必须一致，拼接后必须恰好覆盖完整清单、题号与种子连续。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_policy import reject_invalidated_run
from training.eval import completed_rows, evaluation_summary, load_task_ids
from training.runtime import sha256_file


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def merge(parts: list[Path], output: Path) -> dict:
    def identity(config):
        return {k: v for k, v in config.items() if k not in ("output_dir", "start_index")}
    for part in parts:
        reject_invalidated_run(part)  # 与正式入口一致：失效/暂停的运行不能被合并复用
    manifests = [json.loads((p / "run_manifest.json").read_text()) for p in parts]
    configs = [json.loads((p / "config.json").read_text()) for p in parts]
    if any(m["identity"]["config"] != c for m, c in zip(manifests, configs)):
        raise ValueError("config.json differs from the identity recorded in run_manifest.json")
    order = sorted(range(len(parts)), key=lambda i: configs[i].get("start_index", 0))
    parts, configs, manifests = ([x[i] for i in order] for x in (parts, configs, manifests))
    if any(identity(c) != identity(configs[0]) for c in configs):
        raise ValueError("shards differ in config beyond output_dir/start_index")
    inputs = [m["identity"]["inputs"] for m in manifests]
    if any(i != inputs[0] for i in inputs):
        raise ValueError("shards differ in task manifest/model inputs")
    config = configs[0]
    tasks = load_task_ids(config["task_manifest"], scenario=config["scenario"], split="test")
    starts = [c.get("start_index", 0) for c in configs] + [len(tasks)]
    if starts[0] != 0 or len(set(starts)) != len(starts):
        raise ValueError("shards must start at 0 with distinct start_index")
    rows, responses, errors, sources = [], [], [], []
    for part, manifest, lo, hi in zip(parts, manifests, starts, starts[1:]):
        eval_dir = part / "eval"
        kept = [r for r in completed_rows(eval_dir / "episodes.jsonl", tasks, config["scenario"],
                                          base_seed=config["base_seed"], start_index=lo)
                if r["manifest_index"] < hi]
        if len(kept) != hi - lo:
            raise ValueError(f"{part} covers {len(kept)} of tasks [{lo}, {hi})")
        rows += kept
        responses += [r for r in read_jsonl(eval_dir / "responses.jsonl") if lo <= r["manifest_index"] < hi]
        errors += read_jsonl(eval_dir / "errors.jsonl")
        sources.append({"dir": str(part), "range": [lo, hi], "git_commit": manifest["git_commit"],
                        "episodes_sha256": sha256_file(eval_dir / "episodes.jsonl")})
    invocation = sum(json.loads((p / "eval/summary.json").read_text())["diagnostics"]["invocation_wall_s"]
                     for p in parts)
    summary = evaluation_summary(rows, scenario=config["scenario"], reward_alpha=config["reward_alpha"],
                                 expected=len(tasks), invocation_s=invocation, errors=errors)
    (output / "eval").mkdir(parents=True, exist_ok=False)
    for name, items in (("episodes.jsonl", rows), ("responses.jsonl", responses), ("errors.jsonl", errors)):
        (output / "eval" / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items))
    (output / "eval/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (output / "config.json").write_text(json.dumps({**config, "output_dir": str(output)}, indent=2) + "\n")
    (output / "merge.json").write_text(json.dumps({"sources": sources, "inputs": inputs[0]}, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("parts", nargs="+", type=Path)
    args = parser.parse_args(argv)
    summary = merge(args.parts, args.output_dir)
    print(json.dumps({k: summary[k] for k in ("episodes", "complete", "metrics")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
