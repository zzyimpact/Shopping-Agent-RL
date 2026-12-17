#!/usr/bin/env python3
"""Stage A2.2/A2.3: Prepare the 20 anonymized pilot cases (Internal Case Store + sanitized Decision Views).

Enforces:
  1. Strict Phase II governance gate (`assert_sft_v2_task_ids_allowed`, official SP only, 0 violations).
  2. Exact V2.2 `raw_responses` prefix replay verification for every pilot case.
  3. Complete separation between Internal Case Store (private ground truth + metadata) and
     Decision Views (strictly sanitized, anonymous case IDs, verified by `assert_decision_view_clean`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
PROBE_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a1-probe-runs")
CATALOG_PATH = Path("/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json")
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.task_governance import assert_sft_v2_task_ids_allowed
from env.teacher_env_client import TeacherEnvClient
from training.sft_v2_replay import replay_to_branch
from training.sft_v2_teacher_views import (
    assert_decision_view_clean,
    build_decision_view,
    build_internal_case_record,
)

# 20 unique-task pilot plan: 18 alpha + 12 delta (incl. 4 gamma query-rewrite), 10 overlap
PILOT_SPECS: list[tuple[str, str, list[str]]] = [
    # A. List Selection (4 cases; 2 overlap with delta)
    ("case_a2_001", "a1_err_prefix_011", ["alpha", "delta"]),
    ("case_a2_002", "a1_err_prefix_016", ["alpha"]),
    ("case_a2_003", "a1_err_prefix_021", ["alpha", "delta"]),  # has M4 prefix intervention
    ("case_a2_004", "a1_err_prefix_022", ["alpha"]),
    # B. Item Page Verification & Recovery (7 cases; 4 overlap with delta)
    ("case_a2_005", "a1_err_prefix_002", ["alpha", "delta"]),
    ("case_a2_006", "a1_err_prefix_003", ["alpha"]),
    ("case_a2_007", "a1_err_prefix_005", ["alpha"]),
    ("case_a2_008", "a1_err_prefix_014", ["alpha", "delta"]),
    ("case_a2_009", "a1_err_prefix_024", ["alpha", "delta"]),  # has M4 prefix intervention
    ("case_a2_010", "a1_err_prefix_025", ["alpha", "delta"]),
    ("case_a2_011", "a1_err_prefix_030", ["alpha"]),
    # C. Pre-Purchase Decision & Direct-Closure Control (4 cases; 2 overlap with delta)
    ("case_a2_012", "a1_err_prefix_001", ["alpha", "delta"]),
    ("case_a2_013", "a1_err_prefix_026", ["alpha"]),
    ("case_a2_014", "a1_err_prefix_027", ["alpha", "delta"]),
    ("case_a2_015", "a1_err_prefix_035", ["alpha"]),           # direct-closure control!
    # G. Query Rewrite & Keep-Correct-Behavior Control (3 alpha; 2 overlap with delta)
    ("case_a2_016", "a1_err_prefix_020", ["alpha", "delta", "gamma"]),
    ("case_a2_017", "a1_err_prefix_032", ["alpha", "delta", "gamma"]),
    ("case_a2_018", "a1_err_prefix_009", ["alpha"]),           # original student action reasonable control!
    # Additional 2 delta+gamma multi-turn recovery/rewrite cases
    ("case_a2_019", "a1_err_prefix_018", ["delta", "gamma"]),
    ("case_a2_020", "a1_err_prefix_038", ["delta", "gamma"]),
]


def load_turns(mdir: str) -> dict[tuple[str, int], list[dict[str, Any]]]:
    out: dict[tuple[str, int], list[dict[str, Any]]] = {}
    with open(PROBE_ROOT / mdir / "turns.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.setdefault((str(r["task_id"]), int(r["sample_k"])), []).append(r)
    for k in out:
        out[k].sort(key=lambda x: int(x["turn"]))
    return out


def main() -> None:
    prefixes = {
        p["candidate_id"]: p
        for p in json.loads(
            (REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe/wp4_curated_error_prefixes_for_a2.json").read_text(encoding="utf-8")
        )
    }
    ledger = {
        e["candidate_id"]: e
        for e in json.loads(
            (REPO_ROOT / "experiments/phase2/stage_a2/prefix_45_review_ledger.json").read_text(encoding="utf-8")
        )["entries"]
    }
    cat_raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    cat_by_asin = {str(p["asin"]): p for p in cat_raw} if isinstance(cat_raw, list) else {str(k): v for k, v in cat_raw.items()}

    # 1. Governance check BEFORE constructing any pilot artifact
    pilot_tids = [str(prefixes[src_cid]["task_id"]) for _, src_cid, _ in PILOT_SPECS]
    assert len(pilot_tids) == len(set(pilot_tids)), "Pilot cases must cover unique tasks!"
    gov_res = assert_sft_v2_task_ids_allowed(
        pilot_tids,
        registry_path=REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz",
        allow_converted_single=False,
    )
    print("Governance gate passed:", gov_res)

    e0_turns = load_turns("e0-base-train48-v2_2")
    e1_turns = load_turns("e1-sft-train48-v2_2")
    client = TeacherEnvClient("http://127.0.0.1:56108", expected_protocol_version="v2")

    internal_dir = REPO_ROOT / "experiments/phase2/stage_a2/internal_case_store"
    dview_dir = REPO_ROOT / "experiments/phase2/stage_a2/decision_views"
    internal_dir.mkdir(parents=True, exist_ok=True)
    dview_dir.mkdir(parents=True, exist_ok=True)

    internal_cases = []
    alpha_ids = []
    delta_ids = []
    gamma_ids = []
    overlap_ids = []

    for anon_id, src_cid, configs in PILOT_SPECS:
        p = prefixes[src_cid]
        le = ledger[src_cid]
        tid = str(p["task_id"])
        k = int(p["sample_k"])
        rev_bt = int(le["revised_branch_turn_1based"])

        tlist = (e0_turns if p["prefix_model"] == "E0" else e1_turns)[(tid, k)]
        prefix_native = [t for t in tlist if int(t["turn"]) < rev_bt]
        branch_native = next(t for t in tlist if int(t["turn"]) == rev_bt)
        prefix_raw = [t["raw_model_response"] for t in prefix_native]

        ver, _ = replay_to_branch(
            client=client,
            task_id=tid,
            scenario="single_persona",
            prefix_raw_responses=prefix_raw,
            expected_native_turns=prefix_native,
            expected_branch_turn_record=branch_native,
            harness_preset="v2_default",
            env_seed=int(p["env_seed"]),
            replay_mode="raw_responses",
        )
        assert ver.verified_exact, f"Replay verification failed for {anon_id} ({src_cid}): {ver.error} {ver.diffs}"

        cat_item = cat_by_asin.get(tid, {})
        icase = build_internal_case_record(
            anon_case_id=anon_id,
            source_candidate_id=src_cid,
            task_id=tid,
            scenario="single_persona",
            governance_role=p["governance_role"],
            governance_registry_sha256=gov_res["governance_registry_sha256"],
            prefix_model=p["prefix_model"],
            sample_k=k,
            env_seed=int(p["env_seed"]),
            sampling_seed=int(p["sampling_seed"]),
            harness_version=ver.harness_version,
            harness_config_sha256=ver.harness_config_sha256,
            branch_turn_1based=rev_bt,
            decision_stage=le["decision_stage"],
            review_category=le["review_category"],
            review_rationale=le["review_rationale"],
            prefix_raw_responses=prefix_raw,
            prefix_messages_verified=ver.messages_at_branch,
            current_observation_sent=ver.branch_observation_sent,
            current_available_actions=ver.branch_available_actions,
            student_original_response_at_branch=branch_native["raw_model_response"],
            student_original_action_at_branch=branch_native.get("executed_action") or f"LOCAL({branch_native.get('harness_intervention')})",
            student_original_terminal_status=p["student_original_terminal_status"],
            student_original_terminal_purchase=p["student_original_terminal_purchase"],
            student_original_reward_metrics=p["student_original_reward_metrics"],
            target_catalog_info={
                "title": cat_item.get("title"),
                "pricing": cat_item.get("pricing"),
                "category": cat_item.get("category"),
                "domain_zh": cat_item.get("domain_zh"),
            },
            prefix_local_interventions=ver.prefix_local_interventions,
            planned_configs=configs,
        )
        internal_cases.append(icase)

        # Build & strictly validate sanitized Decision View
        mode = "alpha_and_delta" if ("alpha" in configs and "delta" in configs) else ("alpha_single_step" if "alpha" in configs else "delta_multi_turn")
        dview = build_decision_view(
            icase,
            decision_mode=mode,
            max_teacher_steps=(10 if "delta" in configs else 1),
        )
        assert_decision_view_clean(
            dview,
            forbidden_task_id=tid,
            forbidden_student_branch_response=branch_native["raw_model_response"],
        )
        (dview_dir / f"{anon_id}.json").write_text(json.dumps(dview, ensure_ascii=False, indent=2), encoding="utf-8")

        if "alpha" in configs:
            alpha_ids.append(anon_id)
        if "delta" in configs:
            delta_ids.append(anon_id)
        if "gamma" in configs:
            gamma_ids.append(anon_id)
        if "alpha" in configs and "delta" in configs:
            overlap_ids.append(anon_id)

    store_payload = {
        "schema_version": "sft-v2-internal-case-store-v1",
        "generated_at": "2026-12-17",
        "warning": "PRIVATE INTERNAL STORE — CONTAINS GROUND TRUTH task_id AND POSTERIOR LABELS. NEVER EXPOSE TO DECISION TEACHER.",
        "governance_verification": gov_res,
        "pilot_plan_counts": {
            "total_unique_cases": len(internal_cases),
            "alpha_count": len(alpha_ids),
            "delta_count": len(delta_ids),
            "gamma_subset_count": len(gamma_ids),
            "alpha_delta_overlap_count": len(overlap_ids),
            "alpha_ids": alpha_ids,
            "delta_ids": delta_ids,
            "gamma_ids": gamma_ids,
            "overlap_ids": overlap_ids,
        },
        "cases": internal_cases,
    }
    (internal_dir / "cases.json").write_text(json.dumps(store_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Public sanitized manifest listing ONLY anon_case_ids and modes (zero task_id!)
    public_index = {
        "schema_version": "sft-v2-decision-views-index-v1",
        "generated_at": "2026-12-17",
        "note": "Sanitized index for Decision Teachers. Contains zero ground truth or task_id.",
        "alpha_case_ids": alpha_ids,
        "delta_case_ids": delta_ids,
        "gamma_case_ids": gamma_ids,
        "overlap_case_ids": overlap_ids,
    }
    (dview_dir / "index.json").write_text(json.dumps(public_index, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Successfully prepared 20 pilot cases:", store_payload["pilot_plan_counts"])


if __name__ == "__main__":
    main()
