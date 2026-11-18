#!/usr/bin/env python3
"""对一个或多个评测输出目录做错误分类，输出 JSON 和中文 Markdown 表。

示例（Base 与 SFT 在同一份 fixed-128 上对比）：

    python scripts/analyze_errors.py \
        --run Base=/root/runs/shopsim-rl/p6a-base-128-single_persona-seed1 \
        --run SFT=/root/runs/shopsim-rl/p6b-sft-128-single_persona-seed1 \
        --compare Base:SFT --output-dir /root/runs/shopsim-rl/analysis/base-vs-sft

只读评测产物，不加载模型、不连接环境。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis.error_taxonomy import (classify_episode, load_episodes, markdown_report,
                                     summarize, transition_matrix)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=PATH",
                        help="评测输出目录或 episodes.jsonl，可重复")
    parser.add_argument("--compare", action="append", default=[], metavar="A:B",
                        help="统计 A→B 在共同任务上的类别迁移，可重复")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    runs = {}
    for item in args.run:
        name, sep, path = item.partition("=")
        if not sep or not name or name in runs:
            parser.error(f"--run 需要唯一的 NAME=PATH：{item}")
        runs[name] = path
    pairs = []
    for item in args.compare:
        a, sep, b = item.partition(":")
        if not sep or a not in runs or b not in runs:
            parser.error(f"--compare 的名字必须来自 --run：{item}")
        pairs.append((a, b))
    return runs, pairs, Path(args.output_dir)


def main(argv=None) -> int:
    runs, pairs, out = parse_args(argv)
    classified = {name: [classify_episode(row) for row in load_episodes(path)] for name, path in runs.items()}
    scenarios = set()
    for path in runs.values():
        scenarios.update(str(r.get("scenario")) for r in load_episodes(path))
    if len(scenarios) > 1:
        raise ValueError(f"不同场景的评测不能放在一张表里：{sorted(scenarios)}")
    summaries = {name: summarize(items) for name, items in classified.items()}
    transitions = {f"{a} → {b}": transition_matrix(classified[a], classified[b]) for a, b in pairs}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "classified.jsonl").open("w", encoding="utf-8") as handle:
        for name, items in classified.items():
            for item in items:
                handle.write(json.dumps({"run": name, **item}, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(
        {"runs": runs, "summaries": summaries, "transitions": transitions},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = markdown_report(summaries, transitions)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
