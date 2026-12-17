#!/usr/bin/env python3
"""WP-A3.0-2: Re-run full 45-prefix CPU exact replay verification (original & revised branches)
with strict Stage A3.0 internal-state verification and build enriched v2 internal case store
under `experiments/phase2/stage_a3_0/` (preserving all Stage A2 native assets untouched).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
PROBE_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/phase2-stage-a1-probe-runs")
sys.path.insert(0, str(REPO_ROOT / "src"))

from env.teacher_env_client import TeacherEnvClient
from training.sft_v2_replay import replay_to_branch
from training.sft_v2_teacher_views import build_decision_view, build_internal_case_record


def load_turns(mdir: str) -> dict[tuple[str, int], list[dict[str, Any]]]:
    out: dict[tuple[str, int], list[dict[str, Any]]] = {}
    with open(PROBE_ROOT / mdir / "turns.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.setdefault((str(r["task_id"]), int(r["sample_k"])), []).append(r)
    for k in out:
        out[k].sort(key=lambda x: int(x["turn"]))
    return out


def verify_one_branch(
    client: TeacherEnvClient,
    tlist: list[dict[str, Any]],
    tid: str,
    branch_turn: int,
    env_seed: int,
    expected_harness_sha: str,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    prefix_native = [t for t in tlist if int(t["turn"]) < branch_turn]
    branch_native = next(t for t in tlist if int(t["turn"]) == branch_turn)
    prefix_raw = [t["raw_model_response"] for t in prefix_native]
    ver, _ = replay_to_branch(
        client=client,
        task_id=tid,
        scenario="single_persona",
        prefix_raw_responses=prefix_raw,
        expected_native_turns=prefix_native,
        expected_branch_turn_record=branch_native,
        expected_harness_config_sha256=expected_harness_sha,
        expected_env_seed=env_seed,
        harness_preset="v2_default",
        env_seed=env_seed,
        max_turns=30,
        replay_mode="raw_responses",
    )
    return ver, prefix_native, branch_native


def main() -> None:
    out_dir = REPO_ROOT / "experiments/phase2/stage_a3_0"
    out_dir.mkdir(parents=True, exist_ok=True)

    prefixes = json.loads(
        (REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe/wp4_curated_error_prefixes_for_a2.json").read_text(encoding="utf-8")
    )
    ledger_by_cid = {
        e["candidate_id"]: e
        for e in json.loads(
            (REPO_ROOT / "experiments/phase2/stage_a2/prefix_45_review_ledger.json").read_text(encoding="utf-8")
        )["entries"]
    }
    e0_meta = json.loads((PROBE_ROOT / "e0-base-train48-v2_2/run_metadata.json").read_text(encoding="utf-8"))
    e1_meta = json.loads((PROBE_ROOT / "e1-sft-train48-v2_2/run_metadata.json").read_text(encoding="utf-8"))
    e0_turns = load_turns("e0-base-train48-v2_2")
    e1_turns = load_turns("e1-sft-train48-v2_2")

    client = TeacherEnvClient("http://127.0.0.1:56108", expected_protocol_version="v2")

    t0 = time.monotonic()
    entries: list[dict[str, Any]] = []
    verified_field_counts: Counter[str] = Counter()
    unverifiable_field_counts: Counter[str] = Counter()
    tracker_state_counters_seen = {
        "prefixes_with_local_interventions": 0,
        "prefixes_with_m1_normalizations": 0,
        "prefixes_with_repeat_search_streak_ge_2": 0,
        "prefixes_with_search_bounce_flag": 0,
        "prefixes_with_selected_options_at_branch": 0,
        "prefixes_with_price_jump_detected_at_branch": 0,
    }

    for p in prefixes:
        cid = p["candidate_id"]
        tid = str(p["task_id"])
        k = int(p["sample_k"])
        model = p["prefix_model"]
        env_seed = int(p["env_seed"])
        exp_hsha = (e0_meta if model == "E0" else e1_meta)["harness_config_sha256"]
        tlist = (e0_turns if model == "E0" else e1_turns)[(tid, k)]

        orig_bt = int(p["branch_turn_1based"])
        rev_bt = int(ledger_by_cid[cid]["revised_branch_turn_1based"])

        ver_orig, _, _ = verify_one_branch(client, tlist, tid, orig_bt, env_seed, exp_hsha)
        if rev_bt == orig_bt:
            ver_rev = ver_orig
        else:
            ver_rev, _, _ = verify_one_branch(client, tlist, tid, rev_bt, env_seed, exp_hsha)

        for vf in ver_rev.verified_fields:
            verified_field_counts[vf] += 1
        for uf in ver_rev.unverifiable_fields:
            unverifiable_field_counts[uf] += 1

        snap = ver_rev.branch_tracker_snapshot or {}
        budget = snap.get("budget") or {}
        if ver_rev.prefix_local_interventions > 0 or int(budget.get("total_blocking_interventions") or 0) > 0:
            tracker_state_counters_seen["prefixes_with_local_interventions"] += 1
        if ver_rev.prefix_norm_interventions > 0 or int(budget.get("total_normalizations") or 0) > 0:
            tracker_state_counters_seen["prefixes_with_m1_normalizations"] += 1
        if int(snap.get("no_progress_search_streak") or 0) >= 2:
            tracker_state_counters_seen["prefixes_with_repeat_search_streak_ge_2"] += 1
        if bool(snap.get("search_bounced_via_back_to_search")):
            tracker_state_counters_seen["prefixes_with_search_bounce_flag"] += 1
        if snap.get("selected_by_group"):
            tracker_state_counters_seen["prefixes_with_selected_options_at_branch"] += 1
        if bool(snap.get("price_jump_detected")):
            tracker_state_counters_seen["prefixes_with_price_jump_detected_at_branch"] += 1

        entries.append({
            "candidate_id": cid,
            "task_id": tid,
            "prefix_model": model,
            "sample_k": k,
            "env_seed": env_seed,
            "original_branch_turn_1based": orig_bt,
            "revised_branch_turn_1based": rev_bt,
            "branch_moved": orig_bt != rev_bt,
            "original_branch_verification": ver_orig.to_summary_dict(),
            "revised_branch_verification": ver_rev.to_summary_dict(),
        })

    elapsed = round(time.monotonic() - t0, 3)

    report = {
        "schema_version": "stage-a3_0-prefix-45-replay-verification-v2",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_s": elapsed,
        "total_prefixes": len(entries),
        "original_branch_verified_exact_count": sum(1 for e in entries if e["original_branch_verification"]["verified_exact"]),
        "revised_branch_verified_exact_count": sum(1 for e in entries if e["revised_branch_verification"]["verified_exact"]),
        "original_status_counts": dict(Counter(e["original_branch_verification"]["verification_status"] for e in entries)),
        "revised_status_counts": dict(Counter(e["revised_branch_verification"]["verification_status"] for e in entries)),
        "branch_moved_count": sum(1 for e in entries if e["branch_moved"]),
        "verified_field_coverage_across_45_revised": dict(sorted(verified_field_counts.items())),
        "unverifiable_field_boundaries_across_45_revised": dict(sorted(unverifiable_field_counts.items())),
        "unverifiable_boundary_explanation": {
            "turn.normalized_action": "A1 native turns.jsonl logs raw_extracted_action and executed_action (plus harness_intervention='m1_normalized') rather than a separate normalized_action column; normalized_action equals executed_action when sent_to_env=True, so executed_action & harness_intervention cover this transition.",
        },
        "internal_tracker_state_coverage_at_revised_branch": tracker_state_counters_seen,
        "entries": entries,
    }
    (out_dir / "prefix_45_replay_verification_v2.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Also build enriched v2 Internal Case Store for the 20 pilot cases (with full prefix_turns_verified + branch_tracker_snapshot)
    a2_store = json.loads((REPO_ROOT / "experiments/phase2/stage_a2/internal_case_store/cases.json").read_text(encoding="utf-8"))
    v2_cases: list[dict[str, Any]] = []
    v2_dviews_dir = out_dir / "decision_views_v2"
    v2_dviews_dir.mkdir(parents=True, exist_ok=True)
    for ic in a2_store["cases"]:
        tid = str(ic["task_id"])
        k = int(ic["sample_k"])
        model = ic["prefix_model"]
        bt = int(ic["branch_turn_1based"])
        env_seed = int(ic["env_seed"])
        exp_hsha = ic["harness_config_sha256"]
        tlist = (e0_turns if model == "E0" else e1_turns)[(tid, k)]
        ver, _, _ = verify_one_branch(client, tlist, tid, bt, env_seed, exp_hsha)
        assert ver.verified_exact and ver.verification_status == "verified_exact", (
            f"v2 internal case build failed for {ic['anon_case_id']}: {ver.verification_status} {ver.diffs}"
        )
        v2_ic = build_internal_case_record(
            anon_case_id=ic["anon_case_id"],
            source_candidate_id=ic["source_candidate_id"],
            task_id=tid,
            scenario=ic["scenario"],
            governance_role=ic["governance_role"],
            governance_registry_sha256=ic["governance_registry_sha256"],
            prefix_model=model,
            sample_k=k,
            env_seed=env_seed,
            sampling_seed=int(ic["sampling_seed"]),
            harness_version=ver.harness_version,
            harness_config_sha256=ver.harness_config_sha256,
            branch_turn_1based=bt,
            decision_stage=ic["decision_stage"],
            review_category=ic["review_category"],
            review_rationale=ic["review_rationale"],
            prefix_raw_responses=ic["prefix_raw_responses"],
            prefix_messages_verified=ver.messages_at_branch,
            current_observation_sent=ver.branch_observation_sent,
            current_available_actions=ver.branch_available_actions,
            student_original_response_at_branch=ic["student_original_response_at_branch"],
            student_original_action_at_branch=ic["student_original_action_at_branch"],
            student_original_terminal_status=ic["student_original_terminal_status"],
            student_original_terminal_purchase=ic["student_original_terminal_purchase"],
            student_original_reward_metrics=ic["student_original_reward_metrics"],
            target_catalog_info=ic.get("target_catalog_info"),
            prefix_local_interventions=ver.prefix_local_interventions,
            planned_configs=ic.get("planned_configs") or (),
            prefix_turns_verified=[t.to_dict() for t in ver.replayed_turns],
            branch_tracker_snapshot=ver.branch_tracker_snapshot,
        )
        v2_cases.append(v2_ic)
        dv = build_decision_view(v2_ic, decision_mode="delta_multi_turn", max_teacher_steps=8)
        (v2_dviews_dir / f"{ic['anon_case_id']}.json").write_text(
            json.dumps(dv, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    v2_store_dir = out_dir / "internal_case_store_v2"
    v2_store_dir.mkdir(parents=True, exist_ok=True)
    (v2_store_dir / "cases.json").write_text(
        json.dumps(
            {
                "schema_version": "sft-v2-internal-case-store-v2",
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
                "governance_verification": a2_store["governance_verification"],
                "pilot_plan_counts": a2_store["pilot_plan_counts"],
                "cases": v2_cases,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "elapsed_s": elapsed,
                "original_verified_exact": report["original_branch_verified_exact_count"],
                "revised_verified_exact": report["revised_branch_verified_exact_count"],
                "verified_fields": report["verified_field_coverage_across_45_revised"],
                "unverifiable_fields": report["unverifiable_field_boundaries_across_45_revised"],
                "tracker_state_coverage": tracker_state_counters_seen,
                "v2_internal_cases_built": len(v2_cases),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
