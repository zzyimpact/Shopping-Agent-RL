#!/usr/bin/env python3
"""Stage A3.1-Prep WP2: Select & Freeze Batch-1 (120 tasks) + Reserve (30 tasks) Legal Official SP Manifests.

Hard Governance & Quality Guarantees:
- Draws ONLY from `train_pool_v2_official_sp` (`available_train_pool`) with:
  - `v1_structurally_clean == True`
  - `any_underspecified != True`
  - `quality_flags == ""` (excludes `truly_underspecified_official_persona`)
  - Disjoint from Stage A1's 48 probe tasks AND A1's `title_cluster_id`s
  - Zero duplicate `task_id` and zero duplicate `title_cluster_id` across all 150 tasks
- Verified via `assert_sft_v2_task_ids_allowed` against frozen `task_governance_registry.csv.gz` (0 violations).
- Explicitly tracks historical exposure (`in_frozen_sft`, `sft_pool`, `in_grpo_u50`,
  `in_teacher_sp_raw`, `n_teacher_sp_attempts`) and avoids concentrating on historical
  Teacher-all-failed extreme outliers.
- Frozen BEFORE launching any student GPU rollout.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH, assert_sft_v2_task_ids_allowed

GOV_CSV = REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH
DIAG_CSV = REPO_ROOT / "experiments/phase2/train_sp_profile/per_task_diag_official_train_sp_3323.csv.gz"
A1_MANIFEST = REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe/wp4_probe_manifest_48.json"
OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a3_1_prep/wp2_manifests"


def _summarize_tasks(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "total_tasks": len(tasks),
        "strata_counts": dict(Counter(t["probe_stratum"] for t in tasks)),
        "domain_counts": dict(Counter(t["domain_zh"] for t in tasks)),
        "sft_pool_counts": dict(Counter(t["sft_pool"] for t in tasks)),
        "exposure_summary": {
            "in_frozen_sft": sum(1 for t in tasks if t["in_frozen_sft"]),
            "not_in_frozen_sft": sum(1 for t in tasks if not t["in_frozen_sft"]),
            "in_grpo_u50": sum(1 for t in tasks if t["in_grpo_u50"]),
            "not_in_grpo_u50": sum(1 for t in tasks if not t["in_grpo_u50"]),
            "in_teacher_sp_raw": sum(1 for t in tasks if t["in_teacher_sp_raw"]),
            "never_attempted_by_teacher_sp": sum(1 for t in tasks if not t["in_teacher_sp_raw"]),
            "teacher_failed_598": sum(1 for t in tasks if t["sft_pool"] == "teacher_failed_598"),
            "reserve_52_untouched": sum(1 for t in tasks if t["sft_pool"] == "reserve_52"),
            "gate_rejected_14": sum(1 for t in tasks if t["sft_pool"] == "gate_rejected_14"),
        },
        "feature_summary": {
            "is_multi_opt": sum(1 for t in tasks if t["is_multi_opt"]),
            "opt_exceeds_budget": sum(1 for t in tasks if t["opt_exceeds_budget"]),
            "has_single_val_group": sum(1 for t in tasks if t["has_single_val_group"]),
            "any_persona_only_opt": sum(1 for t in tasks if t["any_persona_only_opt"]),
            "blind_kw0_rank_1": sum(1 for t in tasks if t["blind_kw0_rank"] == 1),
            "blind_kw0_rank_2_to_5": sum(1 for t in tasks if t["blind_kw0_rank"] is not None and 2 <= t["blind_kw0_rank"] <= 5),
            "blind_kw0_rank_ge6_or_none": sum(1 for t in tasks if t["blind_kw0_rank"] is None or t["blind_kw0_rank"] >= 6),
        },
    }


def _interleave_by_stratum(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin interleave across strata so the first 6-10 tasks form a balanced smoke slice."""
    by_s: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for t in tasks:
        s = t["probe_stratum"]
        if s not in by_s:
            by_s[s] = []
            order.append(s)
        by_s[s].append(t)
    out: list[dict[str, Any]] = []
    while any(by_s.values()):
        for s in order:
            if by_s[s]:
                out.append(by_s[s].pop(0))
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gov_sha = hashlib.sha256(GOV_CSV.read_bytes()).hexdigest()

    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        gov_rows = list(csv.DictReader(f))
    with gzip.open(DIAG_CSV, "rt", encoding="utf-8") as f:
        diag_by_tid = {r["task_id"]: r for r in csv.DictReader(f)}

    a1_manifest = json.loads(A1_MANIFEST.read_text(encoding="utf-8"))
    a1_tids = {str(t["task_id"]) for t in a1_manifest["tasks"]}
    a1_clusters = {str(t["title_cluster_id"]) for t in a1_manifest["tasks"]}

    candidates: list[dict[str, Any]] = []
    excluded_reasons: Counter[str] = Counter()
    for r in gov_rows:
        if r["governance_role"] != "train_pool_v2_official_sp" or r["role_status"] != "available_train_pool":
            continue
        tid = str(r["task_id"])
        if tid in a1_tids:
            excluded_reasons["in_a1_probe_48"] += 1
            continue
        if r["v1_structurally_clean"] != "True":
            excluded_reasons["not_v1_structurally_clean"] += 1
            continue
        if (r.get("quality_flags") or "").strip():
            excluded_reasons[f"quality_flag:{r['quality_flags']}"] += 1
            continue
        if str(r["title_cluster_id"]) in a1_clusters:
            excluded_reasons["shares_a1_title_cluster"] += 1
            continue
        d = diag_by_tid.get(tid, {})
        if d.get("any_underspecified") == "True":
            excluded_reasons["any_underspecified"] += 1
            continue
        rk_raw = d.get("rank_blind_kw0", "")
        rk = int(rk_raw) if rk_raw not in ("", "None", None) else None
        candidates.append({
            "task_id": tid,
            "domain_zh": r["domain_zh"],
            "category": r["category"],
            "sft_pool": r["sft_pool"],
            "in_frozen_sft": r["in_frozen_sft"] == "True",
            "in_grpo_u50": r["in_grpo_u50"] == "True",
            "in_teacher_sp_raw": r["in_teacher_sp_raw"] == "True",
            "n_teacher_sp_attempts": int(r["n_teacher_sp_attempts"] or 0),
            "is_multi_opt": r["is_multi_opt"] == "True",
            "has_single_val_group": r["has_single_val_group"] == "True",
            "opt_exceeds_budget": r["opt_exceeds_budget"] == "True",
            "any_persona_only_opt": d.get("any_persona_only_opt") == "True",
            "n_goal_opts": int(r["n_goal_opts"]),
            "n_opt_groups": int(r["n_opt_groups"]),
            "n_goal_attrs": int(r["n_goal_attrs"]),
            "blind_kw0_rank": rk,
            "title_cluster_id": str(r["title_cluster_id"]),
        })

    rng = random.Random(20261218)
    used_tids: set[str] = set()
    used_clusters: set[str] = set()

    def pick_from(
        pool: list[dict[str, Any]],
        n_batch1: int,
        n_reserve: int,
        stratum_name: str,
        *,
        prefer_not_grpo: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        total = n_batch1 + n_reserve
        eligible = [
            c for c in pool
            if c["task_id"] not in used_tids and c["title_cluster_id"] not in used_clusters
        ]
        eligible.sort(key=lambda x: x["task_id"])
        rng.shuffle(eligible)
        chosen: list[dict[str, Any]] = []
        dom_counts: Counter[str] = Counter()
        while len(chosen) < total and eligible:
            # Prefer balanced domains; lightly prefer non-grpo tasks unless pool needs grpo tasks
            eligible.sort(
                key=lambda x: (
                    dom_counts[x["domain_zh"]],
                    (1 if (prefer_not_grpo and x["in_grpo_u50"]) else 0),
                    x["task_id"],
                )
            )
            best_key = (
                dom_counts[eligible[0]["domain_zh"]],
                (1 if (prefer_not_grpo and eligible[0]["in_grpo_u50"]) else 0),
            )
            tier = [
                x for x in eligible
                if (dom_counts[x["domain_zh"]], (1 if (prefer_not_grpo and x["in_grpo_u50"]) else 0)) == best_key
            ]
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
        if len(chosen) != total:
            raise RuntimeError(f"Stratum {stratum_name}: needed {total}, got {len(chosen)}")
        return chosen[:n_batch1], chosen[n_batch1:]

    batch1: list[dict[str, Any]] = []
    reserve: list[dict[str, Any]] = []

    def add_stratum(b1: list[dict[str, Any]], res: list[dict[str, Any]]) -> None:
        batch1.extend(b1)
        reserve.extend(res)

    # --- A. Non-frozen-SFT Legal Official SP (60%: 72 in Batch 1 + 18 in Reserve = 90) ---
    # N1: Untouched reserve_52 (never attempted by Teacher SP, not in frozen SFT) -> 18 + 6 = 24
    add_stratum(
        *pick_from(
            [c for c in candidates if c["sft_pool"] == "reserve_52"],
            18, 6, "non_sft_reserve_untouched",
        )
    )
    # N2: Phase I gate-rejected (Teacher succeeded in V1, not extreme all-failed) -> 6 + 2 = 8
    add_stratum(
        *pick_from(
            [c for c in candidates if c["sft_pool"] == "gate_rejected_14"],
            6, 2, "non_sft_gate_rejected",
        )
    )
    # N3: teacher_failed_598 (<=5 attempts, multi-opt or price-jump) -> 18 + 4 = 22
    add_stratum(
        *pick_from(
            [
                c for c in candidates
                if c["sft_pool"] == "teacher_failed_598"
                and c["n_teacher_sp_attempts"] <= 5
                and (c["is_multi_opt"] or c["opt_exceeds_budget"])
            ],
            18, 4, "non_sft_tf_multi_opt_or_price",
        )
    )
    # N4: teacher_failed_598 (<=5 attempts, mid/hard retrieval: half rank 2..5, half >=6/None) -> 16 + 4 = 20
    add_stratum(
        *pick_from(
            [
                c for c in candidates
                if c["sft_pool"] == "teacher_failed_598"
                and c["n_teacher_sp_attempts"] <= 5
                and c["blind_kw0_rank"] is not None
                and 2 <= c["blind_kw0_rank"] <= 5
            ],
            8, 2, "non_sft_tf_retrieval_mid_hard",
        )
    )
    add_stratum(
        *pick_from(
            [
                c for c in candidates
                if c["sft_pool"] == "teacher_failed_598"
                and c["n_teacher_sp_attempts"] <= 5
                and (c["blind_kw0_rank"] is None or c["blind_kw0_rank"] >= 6)
            ],
            8, 2, "non_sft_tf_retrieval_mid_hard",
        )
    )
    # N5: teacher_failed_598 (<=5 attempts, rank == 1 general) -> 14 + 2 = 16
    add_stratum(
        *pick_from(
            [
                c for c in candidates
                if c["sft_pool"] == "teacher_failed_598"
                and c["n_teacher_sp_attempts"] <= 5
                and c["blind_kw0_rank"] == 1
            ],
            14, 2, "non_sft_tf_rank1_general",
        )
    )

    # --- B. Frozen-SFT Legal Official SP (40%: 48 in Batch 1 + 12 in Reserve = 60) ---
    # S1: frozen_sft_2659 multi-opt or price-jump -> 18 + 5 = 23
    add_stratum(
        *pick_from(
            [c for c in candidates if c["in_frozen_sft"] and (c["is_multi_opt"] or c["opt_exceeds_budget"])],
            18, 5, "sft_seen_multi_opt_or_price",
            prefer_not_grpo=False,  # allow realistic ~10% natural GRPO overlap too
        )
    )
    # S2: frozen_sft_2659 mid/hard retrieval (8+2 mid, 7+2 hard) -> 15 + 4 = 19
    add_stratum(
        *pick_from(
            [
                c for c in candidates
                if c["in_frozen_sft"] and c["blind_kw0_rank"] is not None and 2 <= c["blind_kw0_rank"] <= 5
            ],
            8, 2, "sft_seen_retrieval_mid_hard",
            prefer_not_grpo=False,
        )
    )
    add_stratum(
        *pick_from(
            [
                c for c in candidates
                if c["in_frozen_sft"] and (c["blind_kw0_rank"] is None or c["blind_kw0_rank"] >= 6)
            ],
            7, 2, "sft_seen_retrieval_mid_hard",
            prefer_not_grpo=False,
        )
    )
    # S3: frozen_sft_2659 rank == 1 general -> 15 + 3 = 18
    add_stratum(
        *pick_from(
            [c for c in candidates if c["in_frozen_sft"] and c["blind_kw0_rank"] == 1],
            15, 3, "sft_seen_rank1_general",
            prefer_not_grpo=False,
        )
    )

    batch1 = _interleave_by_stratum(batch1)
    reserve = _interleave_by_stratum(reserve)

    assert len(batch1) == 120, f"Expected 120 batch1, got {len(batch1)}"
    assert len(reserve) == 30, f"Expected 30 reserve, got {len(reserve)}"

    for idx, t in enumerate(batch1):
        t["batch_name"] = "batch1_120"
        t["manifest_index"] = idx
        t["is_smoke_subset_8"] = idx < 8
    for idx, t in enumerate(reserve):
        t["batch_name"] = "reserve_30"
        t["manifest_index"] = 120 + idx
        t["is_smoke_subset_8"] = False

    all_150 = batch1 + reserve
    all_tids = [t["task_id"] for t in all_150]
    assert len(set(all_tids)) == 150
    assert len({t["title_cluster_id"] for t in all_150}) == 150
    assert not (set(all_tids) & a1_tids)
    assert not ({t["title_cluster_id"] for t in all_150} & a1_clusters)

    # Run official fail-closed governance gate on all 150 tasks!
    gov_report = assert_sft_v2_task_ids_allowed(
        all_tids,
        registry_path=GOV_CSV,
        allow_converted_single=False,
        expected_registry_sha256=gov_sha,
    )
    assert gov_report["violation_count"] == 0

    rationale = (
        "60% legal non-frozen-SFT (72 in Batch-1 / 18 in Reserve) + 40% legal frozen-SFT (48 in Batch-1 / 12 in Reserve). "
        "Within non-frozen-SFT, explicitly balances genuinely untouched reserve_52 (18+6=24, never attempted by historical Teacher) "
        "and gate_rejected_14 (6+2=8) alongside teacher_failed_598 (<=5 historical attempts, 48+10=58) so sampling does NOT "
        "concentrate solely on extreme historical Teacher-all-failed tasks. Across all strata, balances all 9 product domains, "
        "multi-option/price-jump complexity, retrieval difficulty (rank 1, 2-5, >=6/None), and persona-only options, while "
        "enforcing 0 overlap with A1-48 (and its title clusters), 0 underspecified/flagged tasks, and 0 governance violations."
    )

    def _build_manifest_dict(name: str, tasks_list: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "schema_version": "stage-a3_1_prep-wp2-manifest-v1",
            "manifest_name": name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            "frozen_before_rollout": True,
            "selection_seed": 20261218,
            "scenario": "single_persona",
            "k_per_task": 1,
            "governance_registry_sha256": gov_sha,
            "governance_violation_count": 0,
            "selection_rationale": rationale,
            "clean_candidate_pool_size": len(candidates),
            "pool_exclusions_summary": dict(excluded_reasons),
            **_summarize_tasks(tasks_list),
            "tasks": tasks_list,
        }

    m1 = _build_manifest_dict("stage_a3_1_prep_batch1_120", batch1)
    m2 = _build_manifest_dict("stage_a3_1_prep_reserve_30", reserve)

    p1 = OUT_DIR / "batch1_manifest_120.json"
    p2 = OUT_DIR / "reserve_manifest_30.json"
    p1.write_text(json.dumps(m1, ensure_ascii=False, indent=2), encoding="utf-8")
    p2.write_text(json.dumps(m2, ensure_ascii=False, indent=2), encoding="utf-8")

    gov_out = {
        "schema_version": "stage-a3_1_prep-wp2-governance-verification-v1",
        "verified_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "batch1_manifest_sha256": hashlib.sha256(p1.read_bytes()).hexdigest(),
        "reserve_manifest_sha256": hashlib.sha256(p2.read_bytes()).hexdigest(),
        "combined_150_governance_report": gov_report,
        "a1_overlap_task_count": 0,
        "a1_overlap_cluster_count": 0,
        "duplicate_task_count": 0,
        "duplicate_cluster_count": 0,
        "batch1_summary": _summarize_tasks(batch1),
        "reserve_summary": _summarize_tasks(reserve),
        "combined_150_summary": _summarize_tasks(all_150),
    }
    (OUT_DIR / "governance_verification_150.json").write_text(
        json.dumps(gov_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Frozen WP2 manifests cleanly! 0 governance violations across all 150 tasks.")
    print("Batch-1 (120) exposure:", json.dumps(m1["exposure_summary"], ensure_ascii=False))
    print("Batch-1 (120) features:", json.dumps(m1["feature_summary"], ensure_ascii=False))
    print("Batch-1 (120) domains:", json.dumps(m1["domain_counts"], ensure_ascii=False))
    print("Reserve (30)  exposure:", json.dumps(m2["exposure_summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
