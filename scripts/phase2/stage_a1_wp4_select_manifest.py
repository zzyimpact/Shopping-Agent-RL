#!/usr/bin/env python3
"""Stage A1 WP-A1-4: Select stratified 48-task legal training probe manifest (24 pre-designated for K=4).

Strict Governance Gate:
- Draws ONLY from `train_pool_v2_official_sp` (`available_train_pool`) with `v1_structurally_clean == True`
  and `any_underspecified == False`.
- Explicitly verifies 0 overlap with Dev-SP-256 v1.1, Hard-Slice-100 (+sibling), Pilot-30,
  Fresh Holdout (+siblings), Backup Reserve, and Milestone-TEST-1343.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
GOV_CSV = REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz"
DIAG_CSV = REPO_ROOT / "experiments/phase2/train_sp_profile/per_task_diag_official_train_sp_3323.csv.gz"
OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gov_bytes = GOV_CSV.read_bytes()
    gov_sha = hashlib.sha256(gov_bytes).hexdigest()

    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        gov_rows = list(csv.DictReader(f))
    gov_by_tid = {r["task_id"]: r for r in gov_rows}

    with gzip.open(DIAG_CSV, "rt", encoding="utf-8") as f:
        diag_by_tid = {r["task_id"]: r for r in csv.DictReader(f)}

    # Build clean legal official SP pool
    candidates: list[dict[str, Any]] = []
    for r in gov_rows:
        if r["governance_role"] != "train_pool_v2_official_sp" or r["role_status"] != "available_train_pool":
            continue
        if r["v1_structurally_clean"] != "True":
            continue
        tid = r["task_id"]
        d = diag_by_tid.get(tid, {})
        if d.get("any_underspecified") == "True":
            continue
        rk_raw = d.get("rank_blind_kw0", "")
        rk = int(rk_raw) if rk_raw not in ("", "None", None) else None
        candidates.append({
            "task_id": tid,
            "domain_zh": r["domain_zh"],
            "category": r["category"],
            "in_frozen_sft": r["in_frozen_sft"] == "True",
            "in_grpo_u50": r["in_grpo_u50"] == "True",
            "sft_pool": r["sft_pool"],
            "is_multi_opt": r["is_multi_opt"] == "True",
            "has_single_val_group": r["has_single_val_group"] == "True",
            "opt_exceeds_budget": r["opt_exceeds_budget"] == "True",
            "any_persona_only_opt": d.get("any_persona_only_opt") == "True",
            "blind_kw0_rank": rk,
            "n_goal_opts": int(r["n_goal_opts"]),
            "title_cluster_id": r["title_cluster_id"],
        })

    rng = random.Random(20261217)
    used_tids: set[str] = set()
    used_clusters: set[str] = set()

    def pick_from(pool: list[dict[str, Any]], count: int, stratum_name: str, k4_count: int) -> list[dict[str, Any]]:
        eligible = [
            c for c in pool
            if c["task_id"] not in used_tids and c["title_cluster_id"] not in used_clusters
        ]
        # Sort stably then shuffle with rng, preferring domain spread
        eligible.sort(key=lambda x: x["task_id"])
        rng.shuffle(eligible)
        chosen: list[dict[str, Any]] = []
        dom_counts: Counter[str] = Counter()
        # Greedy domain-balanced selection
        while len(chosen) < count and eligible:
            eligible.sort(key=lambda x: (dom_counts[x["domain_zh"]], x["task_id"]))
            # Break ties randomly among lowest domain count
            min_d = dom_counts[eligible[0]["domain_zh"]]
            tier = [x for x in eligible if dom_counts[x["domain_zh"]] == min_d]
            item = rng.choice(tier)
            eligible.remove(item)
            if item["title_cluster_id"] in used_clusters:
                continue
            used_tids.add(item["task_id"])
            used_clusters.add(item["title_cluster_id"])
            dom_counts[item["domain_zh"]] += 1
            rec = dict(item)
            rec["probe_stratum"] = stratum_name
            chosen.append(rec)
        # Pre-designate first k4_count as multi_sample_k4
        for idx, rec in enumerate(chosen):
            rec["in_k4_subset"] = idx < k4_count
        return chosen

    # 5 strata totaling 48 tasks (32 non-SFT unseen official SP + 16 SFT-seen hard official SP), 24 pre-designated K=4
    s1_pool = [
        c for c in candidates
        if not c["in_frozen_sft"] and (c["is_multi_opt"] or c["opt_exceeds_budget"])
    ]
    s1 = pick_from(s1_pool, 12, "non_sft_multi_opt_or_price_jump", k4_count=6)

    s2_pool = [
        c for c in candidates
        if not c["in_frozen_sft"] and (c["blind_kw0_rank"] is None or c["blind_kw0_rank"] >= 2)
    ]
    # Ensure at least 4 tasks with blind_kw0_rank >= 6 or None inside s2
    s2_hard = [c for c in s2_pool if c["blind_kw0_rank"] is None or c["blind_kw0_rank"] >= 6]
    s2_mid = [c for c in s2_pool if c["blind_kw0_rank"] is not None and 2 <= c["blind_kw0_rank"] <= 5]
    s2 = pick_from(s2_hard, 5, "non_sft_hard_retrieval", k4_count=3) + pick_from(
        s2_mid, 5, "non_sft_hard_retrieval", k4_count=3
    )

    s3_pool = [
        c for c in candidates
        if not c["in_frozen_sft"] and c["blind_kw0_rank"] == 1
    ]
    s3 = pick_from(s3_pool, 10, "non_sft_rank1_general", k4_count=4)

    s4_pool = [
        c for c in candidates
        if c["in_frozen_sft"] and (c["is_multi_opt"] or c["opt_exceeds_budget"])
    ]
    s4 = pick_from(s4_pool, 8, "sft_seen_multi_opt_or_price_jump", k4_count=4)

    s5_pool = [
        c for c in candidates
        if c["in_frozen_sft"] and (c["blind_kw0_rank"] is None or c["blind_kw0_rank"] >= 2)
    ]
    s5_hard = [c for c in s5_pool if c["blind_kw0_rank"] is None or c["blind_kw0_rank"] >= 6]
    s5_mid = [c for c in s5_pool if c["blind_kw0_rank"] is not None and 2 <= c["blind_kw0_rank"] <= 5]
    s5 = pick_from(s5_hard, 4, "sft_seen_hard_retrieval", k4_count=2) + pick_from(
        s5_mid, 4, "sft_seen_hard_retrieval", k4_count=2
    )

    selected = s1 + s2 + s3 + s4 + s5
    assert len(selected) == 48, f"Expected 48, got {len(selected)}"
    assert sum(1 for x in selected if x["in_k4_subset"]) == 24

    # Strict Governance Verification
    forbidden_roles = {
        "dev_sp_256_v1_1",
        "hard_slice_candidate",
        "pilot_30_source",
        "reserved_fresh_holdout_source",
        "dev_sp_256_candidate_source",
        "milestone_test_1343",
        "rem_test_single_116",
    }
    violations = []
    for idx, rec in enumerate(selected):
        rec["manifest_index"] = idx
        g = gov_by_tid[rec["task_id"]]
        if g["governance_role"] != "train_pool_v2_official_sp" or g["governance_role"] in forbidden_roles:
            violations.append(rec["task_id"])
    assert not violations, f"Governance violations: {violations}"
    assert len({r["task_id"] for r in selected}) == 48

    manifest = {
        "schema_version": "stage-a1-wp4-probe-manifest-v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "seed": 20261217,
        "scenario": "single_persona",
        "governance_registry_sha256": gov_sha,
        "governance_violation_count": len(violations),
        "total_tasks": len(selected),
        "k4_subset_tasks": sum(1 for x in selected if x["in_k4_subset"]),
        "strata_counts": dict(Counter(x["probe_stratum"] for x in selected)),
        "domain_counts": dict(Counter(x["domain_zh"] for x in selected)),
        "feature_summary": {
            "in_frozen_sft": sum(1 for x in selected if x["in_frozen_sft"]),
            "not_in_frozen_sft": sum(1 for x in selected if not x["in_frozen_sft"]),
            "in_grpo_u50": sum(1 for x in selected if x["in_grpo_u50"]),
            "is_multi_opt": sum(1 for x in selected if x["is_multi_opt"]),
            "opt_exceeds_budget": sum(1 for x in selected if x["opt_exceeds_budget"]),
            "has_single_val_group": sum(1 for x in selected if x["has_single_val_group"]),
            "any_persona_only_opt": sum(1 for x in selected if x["any_persona_only_opt"]),
            "blind_kw0_gt1": sum(1 for x in selected if x["blind_kw0_rank"] is None or x["blind_kw0_rank"] >= 2),
            "blind_kw0_gt5": sum(1 for x in selected if x["blind_kw0_rank"] is None or x["blind_kw0_rank"] >= 6),
        },
        "tasks": selected,
    }
    out_path = OUT_DIR / "wp4_probe_manifest_48.json"
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({len(selected)} tasks, 0 governance violations)")
    print(json.dumps({k: v for k, v in manifest.items() if k != "tasks"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
