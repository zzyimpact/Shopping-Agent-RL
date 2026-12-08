#!/usr/bin/env python3
"""Select 32 high-coverage engineering/diagnostic tasks (`Dev-Smoke-32 v1`) from frozen `Dev-SP-256 v1`.

Goal: Maximize functional & edge-case coverage across all 9 domains, multi-option complexity,
price-jump risk, page-unique single-value option groups, implicit Persona cues (size/color/kw/brand),
one-off constraints, and BM25 retrieval difficulty spectrum (including pagination Rank > 10).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import inspect_catalog_item_quality, load_catalog


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dev-jsonl",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.jsonl",
    )
    parser.add_argument(
        "--cpu-verify-json",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_cpu_env_verification.json",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/dev_sp_256",
    )
    args = parser.parse_args()

    items = load_catalog(args.catalog)
    by_asin = {str(it["asin"]): it for it in items}
    dev_tasks = [json.loads(l) for l in args.dev_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    cpu_res = {r["task_id"]: r for r in json.loads(args.cpu_verify_json.read_text(encoding="utf-8"))["results"]}

    annotated = []
    for t in dev_tasks:
        tid = t["task_id"]
        src = by_asin[tid]
        qual = inspect_catalog_item_quality(src)
        cv = cpu_res[tid]
        cues = t["auto_validation"]["option_cues"]
        tags: list[str] = []
        n_opts = len(t["goal_options"])
        if n_opts >= 3:
            tags.append("3plus_goal_options")
        elif n_opts == 2:
            tags.append("2_goal_options")
        else:
            tags.append("1_goal_option")
        if qual["opt_exceeds_budget"]:
            tags.append("price_jump_risk")
        if qual["has_single_val_group"]:
            tags.append("has_single_val_group")
        if any(c["cue"] == "single_valid_option_in_group" for c in cues):
            tags.append("page_unique_unmentioned_opt")
        if any(c["cue"] == "implicit_in_persona_size_pref" for c in cues):
            tags.append("persona_size_pref_cue")
        if any(c["cue"].startswith("implicit_in_persona_") for c in cues):
            tags.append("persona_implicit_opt_cue")
        if t["auto_validation"]["budget_check_status"] == "no_budget_in_orig":
            tags.append("no_verbal_budget")
        if (cv.get("best_visible_bm25_rank") or 999) > 10:
            tags.append("hard_retrieval_rank_gt10")
        elif cv.get("blind_inst_simple_bm25_rank") is None or cv["blind_inst_simple_bm25_rank"] > 20:
            tags.append("persona_critical_retrieval")
        elif cv.get("blind_inst_simple_bm25_rank") == 1:
            tags.append("easy_rank1_regression_probe")
        if (src.get("pricing") or [0])[-1] >= 2000:
            tags.append("high_price_item_ge2000")
        if t.get("reworked_in_r2"):
            tags.append("r2_reworked_verified")
        annotated.append({
            "task": t,
            "qual": qual,
            "cv": cv,
            "tags": tags,
        })

    selected: list[dict[str, Any]] = []
    sel_ids: set[str] = set()
    domain_counts: Counter[str] = Counter()

    def take(entry: dict[str, Any], reason: str) -> bool:
        tid = entry["task"]["task_id"]
        if tid in sel_ids or len(selected) >= 32:
            return False
        sel_ids.add(tid)
        domain_counts[entry["task"]["domain_zh"]] += 1
        selected.append({**entry, "selection_reason": reason})
        return True

    # 1. All hard-retrieval rank > 10 tasks (pagination & search recovery edge cases)
    for e in sorted(annotated, key=lambda x: -(x["cv"].get("best_visible_bm25_rank") or 0)):
        if "hard_retrieval_rank_gt10" in e["tags"]:
            take(e, "hard_retrieval_pagination_edge_case")

    # 2. All 3+ goal_option tasks (highest multi-spec complexity)
    for e in sorted(annotated, key=lambda x: x["task"]["dev_seq"]):
        if "3plus_goal_options" in e["tags"]:
            take(e, "max_multi_spec_3plus_options")

    # 3. Apparel size_pref implicit cues (at least 3)
    cnt = 0
    for e in sorted(annotated, key=lambda x: (-len(x["tags"]), x["task"]["dev_seq"])):
        if "persona_size_pref_cue" in e["tags"] and cnt < 3:
            if take(e, "persona_size_pref_reasoning"):
                cnt += 1

    # 4. Page-unique unmentioned options (verify model handles single-value groups without hallucination)
    cnt = 0
    for e in sorted(annotated, key=lambda x: (-len(x["tags"]), x["task"]["dev_seq"])):
        if "page_unique_unmentioned_opt" in e["tags"] and domain_counts[e["task"]["domain_zh"]] < 4 and cnt < 4:
            if take(e, "page_unique_unmentioned_option_handling"):
                cnt += 1

    # 5. Price-jump risk + multi-opt (high-priority Harness V2 guardrail probe)
    cnt = 0
    for e in sorted(annotated, key=lambda x: (-len(x["tags"]), x["task"]["dev_seq"])):
        if "price_jump_risk" in e["tags"] and "2_goal_options" in e["tags"] and domain_counts[e["task"]["domain_zh"]] < 4 and cnt < 5:
            if take(e, "multi_opt_price_jump_guardrail"):
                cnt += 1

    # 6. No-verbal-budget edge case (2 tasks)
    cnt = 0
    for e in sorted(annotated, key=lambda x: x["task"]["dev_seq"]):
        if "no_verbal_budget" in e["tags"] and cnt < 2:
            if take(e, "no_verbal_budget_edge_case"):
                cnt += 1

    # 7. Guarantee >= 3 tasks per domain across all 9 domains (prefer rich persona_critical_retrieval / multi-opt / price-jump)
    all_domains = sorted({e["task"]["domain_zh"] for e in annotated})
    for dom in all_domains:
        cands_dom = [e for e in annotated if e["task"]["domain_zh"] == dom and e["task"]["task_id"] not in sel_ids]
        cands_dom.sort(key=lambda x: (
            0 if "persona_critical_retrieval" in x["tags"] else 1,
            0 if "2_goal_options" in x["tags"] else 1,
            0 if "price_jump_risk" in x["tags"] else 1,
            x["task"]["dev_seq"],
        ))
        for e in cands_dom:
            if domain_counts[dom] >= 3:
                break
            take(e, f"domain_coverage_{dom}")

    # 8. Fill remaining slots up to 32 with easy Rank-1 regression probes + high-price items so we detect regressions on normal tasks too!
    remaining_cands = [e for e in annotated if e["task"]["task_id"] not in sel_ids]
    remaining_cands.sort(key=lambda x: (
        domain_counts[x["task"]["domain_zh"]],
        0 if "easy_rank1_regression_probe" in x["tags"] else 1,
        0 if "high_price_item_ge2000" in x["tags"] else 1,
        x["task"]["dev_seq"],
    ))
    for e in remaining_cands:
        if len(selected) >= 32:
            break
        take(e, "normal_regression_and_price_spectrum_probe")

    selected.sort(key=lambda x: x["task"]["dev_seq"])
    assert len(selected) == 32

    smoke_tasks_jsonl = [e["task"] for e in selected]
    manifest_entries = []
    for idx, e in enumerate(selected, 1):
        t = e["task"]
        cv = e["cv"]
        manifest_entries.append({
            "smoke_seq": f"S{idx:02d}",
            "dev_seq": t["dev_seq"],
            "task_id": t["task_id"],
            "domain_zh": t["domain_zh"],
            "category": t["category"],
            "n_goal_opts": len(t["goal_options"]),
            "n_opt_groups": e["qual"]["n_opt_groups"],
            "opt_exceeds_budget": e["qual"]["opt_exceeds_budget"],
            "has_single_val_group": e["qual"]["has_single_val_group"],
            "blind_inst_simple_bm25_rank": cv.get("blind_inst_simple_bm25_rank"),
            "blind_kw0_bm25_rank": cv.get("blind_kw0_bm25_rank"),
            "best_visible_bm25_rank": cv.get("best_visible_bm25_rank"),
            "selection_reason": e["selection_reason"],
            "coverage_tags": e["tags"],
        })

    tag_counts = Counter(tag for e in selected for tag in e["tags"])
    manifest = {
        "schema_version": "phase2-sp-synthesis-v2",
        "dataset_version": "dev_smoke_32_v1",
        "parent_dataset_version": "dev_sp_256_v1",
        "purpose": "Fast functional coverage & regression smoke subset (NOT an overall accuracy estimator).",
        "task_count": 32,
        "task_ids_sha256": hashlib.sha256("\n".join(m["task_id"] for m in manifest_entries).encode("utf-8")).hexdigest(),
        "domain_dist": dict(sorted(Counter(m["domain_zh"] for m in manifest_entries).items())),
        "n_goal_opts_dist": dict(sorted(Counter(m["n_goal_opts"] for m in manifest_entries).items())),
        "coverage_tag_counts": dict(sorted(tag_counts.items())),
        "tasks": manifest_entries,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "dev_smoke_32_v1_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.out_dir / "dev_smoke_32_v1.jsonl").open("w", encoding="utf-8") as fh:
        for t in smoke_tasks_jsonl:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(json.dumps({k: v for k, v in manifest.items() if k != "tasks"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
