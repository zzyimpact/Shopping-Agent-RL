#!/usr/bin/env python3
"""Stage A3.2 WP-A3.2.6: Finalize Scarce Historical Anchor Selection Ledger (up to 15+5 = 20)
from the 30 pre-frozen ordered candidates and 3 independent blind audit verdict files.

Enforces:
  - Strict pre-frozen order selection (stop immediately when bucket cap 15 / 5 is reached).
  - Never includes Rejected cases.
  - Preserves exact Turn-Mask (`recommended_mask_turns_0based`) for Partial cases without modifying
    original historical responses.
  - Audits the 3 read-only Blind Auditor transcripts to verify zero OOB file reads (`real_oob_reads == 0`).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
WP6_DIR = REPO_ROOT / "experiments/phase2/stage_a3_2/wp6_scarce_hist"
BRAIN_DIR = Path("/Users/zzy/.gemini/antigravity/brain")
MANIFEST_30 = REPO_ROOT / "experiments/phase2/stage_a3_2/manifests/a32_scarce_hist_30_candidates.json"


def audit_auditor_transcript(conv_id: str, allowed_suffixes: list[str]) -> dict[str, Any]:
    tpath = BRAIN_DIR / conv_id / ".system_generated/logs/transcript.jsonl"
    if not tpath.is_file():
        return {"conversation_id": conv_id, "exists": False, "real_oob_reads": -1}
    reads: list[str] = []
    oob: list[str] = []
    other_tools: list[str] = []
    for ln in tpath.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        for tc in rec.get("tool_calls") or []:
            name = tc.get("name")
            args = tc.get("args") or {}
            if name == "read_file":
                p = str(args.get("Path") or "").strip('"')
                reads.append(p)
                if not any(p.endswith(s) for s in allowed_suffixes):
                    oob.append(p)
            elif name == "send_message":
                continue
            else:
                other_tools.append(str(name))
    return {
        "conversation_id": conv_id,
        "exists": True,
        "n_read_file_calls": len(reads),
        "real_oob_reads": len(oob),
        "oob_paths": oob,
        "other_tools": other_tools,
    }


def main() -> None:
    man = json.loads(MANIFEST_30.read_text(encoding="utf-8"))
    ordered_mp = [c["hist_candidate_id"] for c in man["ordered_candidates_multi_product_22"]]
    ordered_nt1 = [c["hist_candidate_id"] for c in man["ordered_candidates_non_top1_straight_8"]]

    replayed = {
        r["hist_case_id"]: r
        for r in [json.loads(ln) for ln in (WP6_DIR / "hist_30_v22_replayed_records.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    }

    verdicts_by_id: dict[str, dict[str, Any]] = {}
    auditor_isolation: list[dict[str, Any]] = []
    for b_idx in (1, 2, 3):
        vp = WP6_DIR / f"audit_results/hist_a32_batch_{b_idx:02d}_verdict.json"
        vdata = json.loads(vp.read_text(encoding="utf-8"))
        conv_id = vdata["auditor_conversation_id"]
        iso = audit_auditor_transcript(
            conv_id,
            [
                "docs/phase2/TEACHER_SEMANTIC_QUALITY_SPEC.md",
                f"experiments/phase2/stage_a3_2/wp6_scarce_hist/blind_audit_batches/hist_a32_batch_{b_idx:02d}.json",
            ],
        )
        iso["batch_id"] = f"hist_a32_batch_{b_idx:02d}"
        auditor_isolation.append(iso)
        for v in vdata["verdicts"]:
            v["batch_id"] = f"hist_a32_batch_{b_idx:02d}"
            v["auditor_conversation_id"] = conv_id
            verdicts_by_id[v["case_id"]] = v

    selected_mp: list[dict[str, Any]] = []
    selected_nt1: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []

    def process_bucket(order_ids: list[str], cap: int, out_list: list[dict[str, Any]], bucket: str) -> None:
        for cid in order_ids:
            v = verdicts_by_id[cid]
            r = replayed[cid]
            verd = v["verdict"]
            mask = sorted({int(x) for x in (v.get("recommended_mask_turns_0based") or [])})
            n_turns = int(r["n_steps"])
            sup_turns = [i for i in range(n_turns) if i not in mask]
            assert verd in ("Full", "Partial", "Reject")
            if verd == "Full":
                assert not mask, f"Full verdict {cid} has non-empty mask {mask}"
            if verd in ("Full", "Partial") and len(sup_turns) > 0 and len(out_list) < cap:
                disposition = "selected_for_view_a4b_primary"
                row = {
                    "hist_case_id": cid,
                    "task_id": r["task_id"],
                    "accepted_id": r["accepted_id"],
                    "source_lineage_id": r["source_lineage_id"],
                    "target_bucket": bucket,
                    "priority_tier": r["priority_tier"],
                    "domain_zh": r["domain_zh"],
                    "title_cluster_id": r["title_cluster_id"],
                    "verdict": verd,
                    "audit_level": "full_supervision_candidate" if verd == "Full" else "partial_supervision_candidate",
                    "disposition": disposition,
                    "n_turns_total": n_turns,
                    "supervised_turn_indices": sup_turns,
                    "masked_turn_indices": mask,
                    "genuine_wrong_item_exit_turns_0based": v.get("genuine_wrong_item_exit_turns_0based") or [],
                    "unmasked_genuine_wrong_item_exit_turns": [
                        t for t in (v.get("genuine_wrong_item_exit_turns_0based") or []) if t not in mask
                    ],
                    "substantive_evidence_defects": v.get("substantive_evidence_defects") or [],
                    "efficiency_caveats": v.get("efficiency_caveats") or [],
                    "style_caveats": v.get("style_caveats") or [],
                    "rationale": v.get("rationale") or "",
                    "auditor_conversation_id": v["auditor_conversation_id"],
                }
                out_list.append(row)
                ledger_rows.append(row)
            else:
                disposition = (
                    "rejected_semantic_gate"
                    if verd == "Reject" or len(sup_turns) == 0
                    else "audited_qualified_unselected_after_cap_reached"
                )
                ledger_rows.append({
                    "hist_case_id": cid,
                    "task_id": r["task_id"],
                    "accepted_id": r["accepted_id"],
                    "source_lineage_id": r["source_lineage_id"],
                    "target_bucket": bucket,
                    "priority_tier": r["priority_tier"],
                    "domain_zh": r["domain_zh"],
                    "title_cluster_id": r["title_cluster_id"],
                    "verdict": verd,
                    "audit_level": "excluded" if verd == "Reject" else ("full_supervision_candidate" if verd == "Full" else "partial_supervision_candidate"),
                    "disposition": disposition,
                    "n_turns_total": n_turns,
                    "supervised_turn_indices": sup_turns if verd != "Reject" else [],
                    "masked_turn_indices": mask if verd != "Reject" else list(range(n_turns)),
                    "genuine_wrong_item_exit_turns_0based": v.get("genuine_wrong_item_exit_turns_0based") or [],
                    "unmasked_genuine_wrong_item_exit_turns": [],
                    "substantive_evidence_defects": v.get("substantive_evidence_defects") or [],
                    "efficiency_caveats": v.get("efficiency_caveats") or [],
                    "style_caveats": v.get("style_caveats") or [],
                    "rationale": v.get("rationale") or "",
                    "auditor_conversation_id": v["auditor_conversation_id"],
                })

    process_bucket(ordered_mp, 15, selected_mp, "multi_product_backtrack")
    process_bucket(ordered_nt1, 5, selected_nt1, "non_top1_straight_direct")

    selected_all = selected_mp + selected_nt1
    summary = {
        "schema_version": "stage-a3_2-wp6-scarce-hist-20-ledger-v1",
        "total_audited": len(ledger_rows),
        "verdict_counts_all_30": dict(Counter(r["verdict"] for r in ledger_rows)),
        "disposition_counts_all_30": dict(Counter(r["disposition"] for r in ledger_rows)),
        "selected_total": len(selected_all),
        "selected_multi_product": len(selected_mp),
        "selected_non_top1_straight": len(selected_nt1),
        "selected_by_verdict": dict(Counter(r["verdict"] for r in selected_all)),
        "selected_by_priority_tier": dict(Counter(r["priority_tier"] for r in selected_all)),
        "selected_total_turns": sum(r["n_turns_total"] for r in selected_all),
        "selected_supervised_turns": sum(len(r["supervised_turn_indices"]) for r in selected_all),
        "selected_masked_turns": sum(len(r["masked_turn_indices"]) for r in selected_all),
        "selected_unmasked_genuine_wrong_item_exits": sum(len(r["unmasked_genuine_wrong_item_exit_turns"]) for r in selected_all),
        "auditor_isolation_audit": auditor_isolation,
        "all_auditors_zero_oob": all(a["real_oob_reads"] == 0 and not a.get("other_tools") for a in auditor_isolation),
        "selected_case_ids": [r["hist_case_id"] for r in selected_all],
        "ledger": ledger_rows,
    }
    out_p = WP6_DIR / "scarce_hist_20_selection_ledger.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "ledger"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
