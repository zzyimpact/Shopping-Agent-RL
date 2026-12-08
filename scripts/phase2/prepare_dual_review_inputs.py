#!/usr/bin/env python3
"""Prepare inputs for independent Dual Semantic Review (Fidelity Review + Blind Solvability Review)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import extract_goal_options, is_single_valid_option, load_catalog
from data.task_synthesis import build_blind_review_input


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--in-jsonl", type=Path, default=None, help="Optional single JSONL instead of assembled/batch_*.jsonl")
    parser.add_argument("--tag", type=str, default="r1")
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz",
    )
    args = parser.parse_args()

    items = load_catalog(args.catalog)
    by_asin = {str(it["asin"]): it for it in items}

    records: list[dict[str, Any]] = []
    if args.in_jsonl is not None:
        for line in args.in_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    else:
        for p in sorted((args.work_dir / "assembled").glob("batch_*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
        records.sort(key=lambda r: r["dev_seq"])
        merged = args.work_dir / f"dev_sp_256_{args.tag}.jsonl"
        with merged.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    fid_dir = args.work_dir / f"fidelity_inputs_{args.tag}"
    blind_dir = args.work_dir / f"blind_inputs_{args.tag}"
    fid_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)

    fidelity_items = []
    blind_items = []
    for rec in records:
        tid = str(rec["task_id"])
        src = by_asin[tid]
        ins = src["instructions"][0]
        cust = src.get("customization_options") or {}
        goal_opts = extract_goal_options(ins)
        sv_opts = [o for o in goal_opts if is_single_valid_option(o, cust)]

        up = rec["user_persona"]
        compact_persona = {
            "人口属性": up.get("人口属性"),
            "最近14天搜索关键词": (up.get("行为特征") or {}).get("最近14天搜索关键词"),
            "类目偏好": (up.get("兴趣偏好") or {}).get("类目偏好"),
            "品牌偏好": (up.get("兴趣偏好") or {}).get("品牌偏好"),
            "商品属性偏好": (up.get("兴趣偏好") or {}).get("商品属性偏好"),
            "用户标签": up.get("用户标签"),
        }
        fidelity_items.append({
            "dev_seq": rec["dev_seq"],
            "domain_zh": rec["domain_zh"],
            "category": rec["category"],
            "title_audit_only": src.get("title"),
            "shop_name_audit_only": src.get("shop_name"),
            "original_instruction": rec["original_instruction"],
            "goal_attributes": rec["goal_attributes"],
            "goal_options": goal_opts,
            "single_valid_options": sv_opts,
            "instruction_simple": rec["instruction_simple"],
            "split_rationale": rec.get("split_rationale"),
            "persona_semantic": compact_persona,
            "auto_warnings": (rec.get("auto_validation") or {}).get("warnings") or [],
        })

        blind_in = build_blind_review_input(
            src,
            instruction_simple=rec["instruction_simple"],
            persona=up,
            seq_id=rec["dev_seq"],
        )
        # Keep blind input compact & readable (strip deterministic timestamps/regions not relevant to specs)
        blind_in["user_persona"] = compact_persona
        blind_items.append(blind_in)

    n_chunks = 0
    for i in range(0, len(records), args.chunk_size):
        n_chunks += 1
        (fid_dir / f"chunk_{n_chunks:02d}.json").write_text(
            json.dumps(fidelity_items[i : i + args.chunk_size], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (blind_dir / f"chunk_{n_chunks:02d}.json").write_text(
            json.dumps(blind_items[i : i + args.chunk_size], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(f"Prepared {len(records)} tasks into {n_chunks} Fidelity chunks and {n_chunks} Blind chunks (tag={args.tag}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
