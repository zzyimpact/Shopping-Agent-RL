#!/usr/bin/env python3
"""Reusable CPU CLI for Evaluation V2 single-run analysis and paired baseline comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis.eval_v2_report import (
    EVAL_REPORT_SCHEMA_VERSION,
    compare_eval_runs,
    load_catalog_task_features,
    load_eval_run,
    render_markdown_report,
    summarize_single_run,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Candidate eval dir, episodes.jsonl, or replay JSONL")
    parser.add_argument("--run-label", help="Display label for candidate run")
    parser.add_argument("--baseline", type=Path, help="Optional baseline run for paired A/B comparison")
    parser.add_argument("--baseline-label", help="Display label for baseline run")
    parser.add_argument("--catalog", type=Path, help="Optional Catalog-Fine JSON/JSON.GZ for capability slicing")
    parser.add_argument("--provenance", help="Optional explicit provenance tag override for --run")
    parser.add_argument("--out-json", type=Path, help="Write machine-readable JSON report")
    parser.add_argument("--out-md", type=Path, help="Write Chinese Markdown report")
    args = parser.parse_args(argv)

    features = load_catalog_task_features(args.catalog) if args.catalog else None
    cand = load_eval_run(args.run, label=args.run_label, provenance_override=args.provenance)

    if args.baseline:
        base = load_eval_run(args.baseline, label=args.baseline_label)
        report = compare_eval_runs(base, cand, task_features=features)
    else:
        single = summarize_single_run(cand, task_features=features)
        single.pop("_classified", None)
        report = {"schema_version": EVAL_REPORT_SCHEMA_VERSION, "run": single}

    md = render_markdown_report(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if not args.out_json and not args.out_md:
        print(md)
    else:
        print(f"Wrote report: json={args.out_json} md={args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
