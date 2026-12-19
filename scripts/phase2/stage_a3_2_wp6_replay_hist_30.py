#!/usr/bin/env python3
"""Stage A3.2 WP-A3.2.6: Live V2.2 CPU replay and sanitized blind audit batch export
for the 30 pre-frozen ordered scarce historical Tier-1 candidates (22 multi-product backtrack
+ 8 non-top-1 straight direct).

Strict guarantees:
  - Uses pre-frozen manifest `experiments/phase2/stage_a3_2/manifests/a32_scarce_hist_30_candidates.json`.
  - Preserves original historical model output verbatim (zero Thought rewriting).
  - Live V2.2 replay (protocol=v2, train_seed=1, Harness V2.2) verifies mechanical Tier-1,
    completed_done=True, m1=0, m4=0, v22_r_succ=1.0.
  - Exports 3 strictly sanitized blind audit batches (NO task_id, NO target_asin, NO rewards).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts/phase2"))

from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH, assert_sft_v2_task_ids_allowed
from env.teacher_env_client import TeacherEnvClient
from harness import make_harness_factory
from stage_a1_wp2_historical_v22_replay import replay_record_v22
from stage_a3_1_wp3_select_hist_70 import load_raw_records_by_accepted_id

GOV_CSV = REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH
MANIFEST_30 = REPO_ROOT / "experiments/phase2/stage_a3_2/manifests/a32_scarce_hist_30_candidates.json"
OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a3_2/wp6_scarce_hist"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:56117")
    args = parser.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    batches_dir = OUT_DIR / "blind_audit_batches"
    batches_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads(MANIFEST_30.read_text(encoding="utf-8"))
    candidates = list(man["ordered_candidates_multi_product_22"]) + list(man["ordered_candidates_non_top1_straight_8"])
    assert len(candidates) == 30, f"Expected 30 candidates, got {len(candidates)}"

    # Fail-closed governance check
    assert_sft_v2_task_ids_allowed([str(c["task_id"]) for c in candidates], registry_path=GOV_CSV)

    raw_by_acc = load_raw_records_by_accepted_id()
    client = TeacherEnvClient(args.endpoint, expected_protocol_version="v2", timeout=60.0)
    hfactory = make_harness_factory("v2_default")

    replayed_records: list[dict[str, Any]] = []
    failed_replays: list[dict[str, Any]] = []
    t_rep = time.monotonic()

    for c in candidates:
        acc_id = str(c["accepted_id"])
        raw_rec, raw_rel_path = raw_by_acc[acc_id]
        raw_sha256 = hashlib.sha256((REPO_ROOT / raw_rel_path).read_bytes()).hexdigest()

        rep = replay_record_v22(client, hfactory, raw_rec, "single_persona", capture_turns=True)
        ok = (
            rep["mechanical_tier"] == "Tier1_direct_reproject_candidate"
            and rep["layer1_execution"]["completed_done"] is True
            and rep["layer1_execution"]["m1_count"] == 0
            and rep["layer1_execution"]["m4_count"] == 0
            and float(rep["layer2_state_outcome"]["v22_r_succ"]) >= 1.0
        )
        if not ok:
            failed_replays.append({
                "hist_candidate_id": c["hist_candidate_id"],
                "task_id": c["task_id"],
                "mechanical_tier": rep["mechanical_tier"],
                "layer1": rep["layer1_execution"],
                "layer2": rep["layer2_state_outcome"],
            })
            continue

        sys_msg = ""
        for m in raw_rec.get("messages") or []:
            if m.get("role") == "system":
                sys_msg = m.get("content") or ""
                break
        assert sys_msg, f"Missing system prompt in {acc_id}"

        v22_messages: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
        turns_out = []
        for t in rep["captured_turns"]:
            v22_messages.append({"role": "user", "content": t["obs_sent"]})
            v22_messages.append({"role": "assistant", "content": t["raw_resp"]})
            turns_out.append({
                "turn_0based": t["turn"],
                "policy_observation_sent_v22": t["obs_sent"],
                "raw_model_response": t["raw_resp"],
                "executed_action": t["executed_action"],
                "action_valid": t["action_valid"],
                "v22_price": t["v22_price"],
                "hist_price": t["hist_price"],
            })

        replayed_records.append({
            "schema_version": "stage-a3_2-hist-v22-replayed-v1",
            "hist_case_id": c["hist_candidate_id"],
            "target_bucket": c["target_bucket"],
            "priority_tier": c.get("priority_tier"),
            "task_id": str(c["task_id"]),
            "accepted_id": acc_id,
            "source_lineage_id": f"hist_sp_frozen_{acc_id}",
            "source_raw_path": raw_rel_path,
            "source_raw_sha256": raw_sha256,
            "teacher_model": c["teacher_model"],
            "domain_zh": c["domain_zh"],
            "title_cluster_id": c["title_cluster_id"],
            "blind_kw0_rank": c.get("blind_kw0_rank"),
            "price_drifted_in_v22_obs": c.get("price_drifted_in_v22_obs"),
            "thought_price_contradiction_turns": c.get("thought_price_contradiction_turns", 0),
            "behavior_tags": c.get("tags") or [],
            "n_steps": len(turns_out),
            "v22_replay_verified": True,
            "v22_r_succ": float(rep["layer2_state_outcome"]["v22_r_succ"]),
            "v22_terminal_metrics": {
                "r_succ": float(rep["layer2_state_outcome"]["v22_r_succ"]),
                "r_price": float(rep["layer2_state_outcome"]["v22_r_price"]),
                "r_option": float(rep["layer2_state_outcome"]["v22_r_option"]),
            },
            "v22_purchased_asin": rep["layer2_state_outcome"]["v22_purch_asin"],
            "v22_purchased_price": rep["layer2_state_outcome"]["v22_purch_price"],
            "m1_count": rep["layer1_execution"]["m1_count"],
            "m4_count": rep["layer1_execution"]["m4_count"],
            "messages_v22": v22_messages,
            "turns_v22": turns_out,
        })

    replay_elapsed = round(time.monotonic() - t_rep, 3)

    replayed_jsonl = OUT_DIR / "hist_30_v22_replayed_records.jsonl"
    with replayed_jsonl.open("w", encoding="utf-8") as f:
        for r in replayed_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Split into 3 ordered blind audit batches:
    #   batch_01: mp_01..mp_11 (all 11 strict zero-price-drift Tier A multi-product)
    #   batch_02: mp_12..mp_22 (11 Tier B multi-product)
    #   batch_03: nt1_01..nt1_08 (8 non-top-1 straight direct)
    mp_recs = [r for r in replayed_records if r["target_bucket"] == "multi_product_backtrack"]
    nt1_recs = [r for r in replayed_records if r["target_bucket"] == "non_top1_straight_direct"]
    chunks = [
        ("hist_a32_batch_01", mp_recs[:11]),
        ("hist_a32_batch_02", mp_recs[11:]),
        ("hist_a32_batch_03", nt1_recs),
    ]
    batch_paths: list[str] = []
    for bid, chunk in chunks:
        sanitized_cases = []
        for r in chunk:
            sys_content = r["messages_v22"][0]["content"]
            marker = "用户的个人文档是："
            persona_str = sys_content.split(marker, 1)[1].strip() if marker in sys_content else sys_content
            sanitized_cases.append({
                "hist_case_id": r["hist_case_id"],
                "target_bucket": r["target_bucket"],
                "n_steps": r["n_steps"],
                "user_persona": persona_str,
                "turns": [
                    {
                        "assistant_turn_0based": t["turn_0based"],
                        "policy_observation_sent_v22": t["policy_observation_sent_v22"],
                        "raw_model_response": t["raw_model_response"],
                        "executed_action": t["executed_action"],
                    }
                    for t in r["turns_v22"]
                ],
            })
        bp = batches_dir / f"{bid}.json"
        bp.write_text(
            json.dumps(
                {
                    "schema_version": "stage-a3_2-hist-blind-audit-batch-v1",
                    "batch_id": bid,
                    "n_cases": len(sanitized_cases),
                    "isolation_note": "Strictly visible-evidence-only V2.2 reprojected observations and verbatim historical assistant responses. No task_id, no target_asin, no offline rewards.",
                    "cases": sanitized_cases,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        batch_paths.append(str(bp.relative_to(REPO_ROOT)))

    summary = {
        "schema_version": "stage-a3_2-wp6-hist-30-replay-summary-v1",
        "manifest_sha256": hashlib.sha256(MANIFEST_30.read_bytes()).hexdigest(),
        "total_candidates": len(candidates),
        "v22_replay_verified": len(replayed_records),
        "v22_replay_failed": len(failed_replays),
        "failed_replays": failed_replays,
        "by_bucket": dict(Counter(r["target_bucket"] for r in replayed_records)),
        "by_priority_tier": dict(Counter(r["priority_tier"] for r in replayed_records)),
        "replay_elapsed_s": replay_elapsed,
        "total_elapsed_s": round(time.monotonic() - t0, 3),
        "blind_audit_batches": batch_paths,
    }
    (OUT_DIR / "hist_30_replay_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
