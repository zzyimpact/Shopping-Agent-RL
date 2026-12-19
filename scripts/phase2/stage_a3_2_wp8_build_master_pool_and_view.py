#!/usr/bin/env python3
"""Stage A3.2 WP-A3.2.8: Build Non-Destructive Master Pool (`master_pool_a3_2_full.jsonl`),
`View-A4b-Primary` Selection Manifest (`selection_manifest_view_a4b_primary.json`),
Complete 130-Case Teacher Attempt & Verdict Ledger, Turn-Mask Ledger,
Full Subagent Isolation & Sanitized Transcript Index, and Fine-Grained Action Comparison vs View3-A4a-rev1.

Strictly non-destructive on Stage A3.1 / A4a / Phase I native assets.
"""
from __future__ import annotations

import csv
import glob
import gzip
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from analysis.sft_v2_action_taxonomy import summarize_records_action_taxonomy
from data.task_governance import DEFAULT_GOVERNANCE_REGISTRY_PATH, assert_sft_v2_task_ids_allowed

STAGE_DIR = REPO_ROOT / "experiments/phase2/stage_a3_2"
RUNS_DIR = ROOT / "phase2-stage-a3_2-runs"
BRAIN_DIR = Path("/Users/zzy/.gemini/antigravity/brain")
GOV_CSV = REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH

A4A_POOL = REPO_ROOT / "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl"
A4A_MAN = REPO_ROOT / "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json"
HELDOUT_19 = REPO_ROOT / "experiments/phase2/stage_a4a/data/diagnostic_heldout_train_side_records.jsonl"

MANIFEST_130 = STAGE_DIR / "wp2_manifest/production_manifest_130.json"
STORE_PATH = STAGE_DIR / "internal_case_store/cases.json"
HIST_REPLAYED = STAGE_DIR / "wp6_scarce_hist/hist_30_v22_replayed_records.jsonl"
HIST_LEDGER = STAGE_DIR / "wp6_scarce_hist/scarce_hist_20_selection_ledger.json"
REGISTRY_PATH = STAGE_DIR / "subagent_registry.jsonl"

EXPECTED_HARNESS_SHA = "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_turn_records(messages: list[dict[str, Any]], n_prefix_asst: int, teacher_actor: str) -> list[dict[str, Any]]:
    asst_msgs = [m for m in messages if m.get("role") == "assistant"]
    out = []
    for k, m in enumerate(asst_msgs):
        out.append({
            "turn_index": k,
            "actor": "student_e1" if k < n_prefix_asst else teacher_actor,
            "raw_model_response": str(m["content"]),
            "action_canonicalized": False,
            "thought_revised": False,
        })
    return out


def build_structured_caveats(v: dict[str, Any], masked_indices: list[int] | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    flat: list[str] = []
    struct: list[dict[str, Any]] = []
    t_idx = sorted(int(x) for x in (masked_indices or []))
    for cat_key, cat_name in [
        ("substantive_evidence_defects", "substantive_evidence"),
        ("efficiency_caveats", "efficiency"),
        ("style_caveats", "style"),
    ]:
        for txt in v.get(cat_key) or []:
            s = str(txt).strip()
            if s:
                flat.append(s)
                entry: dict[str, Any] = {"category": cat_name, "text": s}
                if cat_name == "substantive_evidence" and t_idx:
                    entry["turn_indices"] = t_idx
                elif t_idx:
                    entry["turn_indices"] = t_idx
                struct.append(entry)
    return flat, struct


def main() -> None:
    pool_dir = STAGE_DIR / "sft_v2_master_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)

    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        gov_by_tid = {r["task_id"]: r for r in csv.DictReader(f)}
    gov_sha = sha256_file(GOV_CSV)

    heldout19_tids = {str(r["task_id"]) for r in load_jsonl(HELDOUT_19)}
    heldout19_clusters = {gov_by_tid[t]["title_cluster_id"] for t in heldout19_tids if t in gov_by_tid}

    # 1. Load View3-A4a-rev1 base (119 records, kept verbatim!)
    a4a_man = json.loads(A4A_MAN.read_text(encoding="utf-8"))
    a4a_sel_ids = set(a4a_man["selected_record_ids"])
    a4a_all_recs = load_jsonl(A4A_POOL)
    base_119_recs = [r for r in a4a_all_recs if r["record_id"] in a4a_sel_ids]
    assert len(base_119_recs) == 119, f"Expected 119 View3-A4a-rev1 records, got {len(base_119_recs)}"

    # 2. Load 130-case manifest, internal store, all batch sessions/alphas, and all blind verdicts
    man130 = json.loads(MANIFEST_130.read_text(encoding="utf-8"))
    store = json.loads(STORE_PATH.read_text(encoding="utf-8"))
    store_by_id = {c["anon_case_id"]: c for c in store["cases"]}

    delta_by_id: dict[str, dict[str, Any]] = {}
    alpha_by_id: dict[str, dict[str, Any]] = {}
    verdict_by_id: dict[str, dict[str, Any]] = {}
    tel_case_by_id: dict[str, dict[str, Any]] = {}

    for bno in (0, 1, 2):
        sdir = RUNS_DIR / f"teacher_sessions/batch_{bno}"
        for sp in sorted(sdir.glob("*.json")):
            sd = json.loads(sp.read_text(encoding="utf-8"))
            cid = str(sd.get("anon_case_id") or "")
            prev = delta_by_id.get(cid)
            if prev is None or len(sd.get("teacher_turns") or []) >= len(prev.get("teacher_turns") or []):
                delta_by_id[cid] = sd
        ap = RUNS_DIR / f"alpha_exec_batch{bno}.json"
        if ap.is_file():
            ad = json.loads(ap.read_text(encoding="utf-8"))
            for r in ad.get("runs") or []:
                alpha_by_id[str(r["anon_case_id"])] = r
        tp = STAGE_DIR / f"wp4_batch{bno}/batch{bno}_telemetry_and_isolation.json"
        if tp.is_file():
            td = json.loads(tp.read_text(encoding="utf-8"))
            for c in td.get("cases") or []:
                tel_case_by_id[str(c["anon_case_id"])] = c
        for vp in sorted(glob.glob(str(STAGE_DIR / f"wp4_batch{bno}/audit_results/*_verdict.json"))):
            vd = json.loads(Path(vp).read_text(encoding="utf-8"))
            for v in vd.get("verdicts") or []:
                v["auditor_conversation_id"] = vd.get("auditor_conversation_id")
                v["blind_batch_id"] = vd.get("batch_id")
                verdict_by_id[str(v["case_id"])] = v

    # Adjudication from 16-case 2nd-opinion consistency re-audit:
    # case_a32_007 had primary=Partial (mask [8,9,10]) vs 2nd-opinion=Reject for buying placeholder SKU
    # "【此项勿拍！非对应商品，直播间看货】" + meta-rule leak; adopt stricter Reject/excluded ruling!
    CONSISTENCY_ADJUDICATION_EXCLUDED = {"case_a32_007"}
    new_teacher_all_130: list[dict[str, Any]] = []
    new_teacher_qualified_ids: list[str] = []
    attempt_ledger: list[dict[str, Any]] = []
    turn_mask_ledger: list[dict[str, Any]] = []

    for mc in man130["cases"]:
        cid = mc["anon_case_id"]
        tid = str(mc["task_id"])
        cfg = mc["config_type"]
        sc = mc["sub_config"]
        cat = mc["decision_category"]
        btype = mc["branch_type"]
        icase = store_by_id[cid]
        v = verdict_by_id[cid]
        tc = tel_case_by_id[cid]
        flat_cav, struct_cav = build_structured_caveats(v, v.get("recommended_mask_turns_0based") or [])

        prefix_msgs = list(icase["prefix_messages_verified"])  # system + alternating student prefix user/assistant (+ trailing branch user obs!)
        if prefix_msgs and prefix_msgs[-1].get("role") == "user":
            prefix_msgs = prefix_msgs[:-1]
        n_prefix_asst = (len(prefix_msgs) - 1) // 2

        if cfg == "teacher_delta":
            sd = delta_by_id[cid]
            tturns = sd.get("teacher_turns") or []
            rm = sd.get("terminal_metrics") or {}
            r_succ = float(rm.get("r_succ", 0.0))
            passed_post = r_succ >= 1.0
            rec_id = f"sftv2_a32_delta_{cid}"
            lineage_id = f"lineage_a32_delta_{sd['session_id']}"
            data_origin = "teacher_delta_gamma" if sc == "G_gamma" else "teacher_delta"
            sample_type = "multi_step_recovery"

            messages = list(prefix_msgs)
            for tt in tturns:
                messages.append({"role": "user", "content": str(tt.get("policy_observation_sent") or "")})
                messages.append({"role": "assistant", "content": str(tt.get("raw_model_response") or "")})
            n_total_asst = n_prefix_asst + len(tturns)

            rec_mask_set = {int(x) for x in (v.get("recommended_mask_turns_0based") or []) if n_prefix_asst <= int(x) < n_total_asst}
            blind_v = v["verdict"]

            if not passed_post:
                review_status = "diagnostic_only" if blind_v != "Reject" else "excluded"
                mask = [False] * n_total_asst
                masked_reasons = {str(i): "authentic_student_prefix_unsupervised" for i in range(n_prefix_asst)}
                for i in range(n_prefix_asst, n_total_asst):
                    masked_reasons[str(i)] = f"posterior_delta_terminal_r_succ_{r_succ}_{review_status}"
            elif blind_v == "Reject" or cid in CONSISTENCY_ADJUDICATION_EXCLUDED:
                review_status = "excluded"
                mask = [False] * n_total_asst
                masked_reasons = {str(i): "authentic_student_prefix_unsupervised" for i in range(n_prefix_asst)}
                for i in range(n_prefix_asst, n_total_asst):
                    masked_reasons[str(i)] = (
                        "consistency_2nd_opinion_adjudicated_excluded_placeholder_sku"
                        if cid in CONSISTENCY_ADJUDICATION_EXCLUDED
                        else "blind_audit_rejected_semantic_gate"
                    )
            else:
                mask = [False] * n_prefix_asst + [(False if (n_prefix_asst + j) in rec_mask_set else True) for j in range(len(tturns))]
                if sum(mask) == 0:
                    review_status = "excluded"
                elif rec_mask_set or n_prefix_asst > 0:
                    review_status = "partial_supervision_candidate"
                else:
                    review_status = "full_supervision_candidate"
                masked_reasons = {str(i): "authentic_student_prefix_unsupervised" for i in range(n_prefix_asst)}
                for idx_m in sorted(rec_mask_set):
                    masked_reasons[str(idx_m)] = "blind_audit_turn_mask_localized_defect_or_redundancy"
                    turn_mask_ledger.append({
                        "record_id": rec_id,
                        "anon_case_id": cid,
                        "task_id": tid,
                        "sub_config": sc,
                        "masked_turn_0based": idx_m,
                        "reason": "blind_audit_turn_mask_localized_defect_or_redundancy",
                        "rationale": v.get("rationale", ""),
                    })

            cap_tags = [cat, f"branch_{btype}", f"subconfig_{sc}", f"subbucket_{mc['sub_bucket']}", "teacher_delta_multi_turn"]
            if sc == "G_gamma":
                cap_tags.append("teacher_gamma_query_rewrite")

            record = {
                "record_id": rec_id,
                "source_lineage_id": lineage_id,
                "schema_version": "sft-v2-record-v2.1",
                "task_id": tid,
                "scenario": "single_persona",
                "source_pool": "train_pool_v2_official_sp",
                "governance_registry_sha256": gov_sha,
                "sample_type": sample_type,
                "data_origin": data_origin,
                "review_status": review_status,
                "capability_tags": cap_tags,
                "harness_version": "v2.2-v2_default",
                "harness_config_sha256": EXPECTED_HARNESS_SHA,
                "env_seed": int(mc["env_seed"]),
                "isolation_level": "restricted_context_procedural",
                "audit_caveats": flat_cav,
                "audit_caveats_structured": struct_cav,
                "masked_turn_reasons": masked_reasons,
                "verification_boundaries": [
                    "Independent fresh-context subagent isolation is restricted_context_procedural (not OS physical isolation).",
                    "Server-side 64-hex full-file SHA-256 verification and Teacher 16-hex ack prove intact bundle delivery, distinct from semantic comprehension (independently evaluated by Blind Audit).",
                ],
                "audit_record": {
                    "audit_version": "stage-a3_2-v1",
                    "batch_no": mc["batch_no"],
                    "sub_config": sc,
                    "sub_bucket": mc["sub_bucket"],
                    "blind_verdict": blind_v,
                    "final_review_status": review_status,
                    "replay_verified_exact": True,
                    "obs_ack_all_verified": bool(tc.get("obs_ack_all_verified")),
                    "terminal_r_succ": r_succ,
                    "double_subpage_justified": v.get("double_subpage_justified"),
                    "genuine_wrong_item_exit_turns_0based": v.get("genuine_wrong_item_exit_turns_0based") or [],
                    "recommended_mask_turns_0based": sorted(rec_mask_set),
                    "auditor_conversation_id": v.get("auditor_conversation_id"),
                    "rationale": v.get("rationale", ""),
                },
                "messages": messages,
                "turn_loss_mask": mask,
                "turn_records": build_turn_records(messages, n_prefix_asst, "teacher_a32_delta"),
            }
            new_teacher_all_130.append(record)
            if review_status in ("full_supervision_candidate", "partial_supervision_candidate") and sum(mask) > 0:
                new_teacher_qualified_ids.append(rec_id)

            attempt_ledger.append({
                "anon_case_id": cid,
                "record_id": rec_id,
                "task_id": tid,
                "batch_no": mc["batch_no"],
                "config_type": cfg,
                "sub_config": sc,
                "sub_bucket": mc["sub_bucket"],
                "decision_category": cat,
                "branch_type": btype,
                "n_teacher_turns": len(tturns),
                "n_supervised_turns": sum(mask),
                "n_teacher_turns_masked_by_audit": len(rec_mask_set),
                "passed_posterior": passed_post,
                "terminal_r_succ": r_succ,
                "blind_verdict": blind_v,
                "final_review_status": review_status,
                "selected_in_view_a4b_primary": rec_id in new_teacher_qualified_ids,
                "genuine_wrong_item_exit_turns_0based": v.get("genuine_wrong_item_exit_turns_0based") or [],
                "unmasked_genuine_wrong_item_exits": sum(
                    1 for t in (v.get("genuine_wrong_item_exit_turns_0based") or []) if t < len(mask) and mask[t] == 1
                ),
            })
        else:
            ar = alpha_by_id[cid]
            tt = (ar.get("teacher_turns") or [{}])[0]
            passed_post = bool(tc.get("action_valid")) and bool(tc.get("posterior_direction_ok"))
            rec_id = f"sftv2_a32_alpha_{cid}"
            lineage_id = f"lineage_a32_alpha_{cid}"
            blind_v = v["verdict"]

            messages = list(prefix_msgs)
            messages.append({"role": "user", "content": str(icase["branch_observation_sent"])})
            messages.append({"role": "assistant", "content": str(tt.get("raw_model_response") or tt.get("raw_response") or "")})
            n_total_asst = n_prefix_asst + 1

            if not passed_post:
                review_status = "diagnostic_only" if blind_v != "Reject" else "excluded"
                mask = [False] * n_total_asst
                masked_reasons = {str(i): "authentic_student_prefix_unsupervised" for i in range(n_prefix_asst)}
                masked_reasons[str(n_prefix_asst)] = f"posterior_alpha_direction_mismatch_{review_status}"
            elif blind_v == "Reject":
                review_status = "excluded"
                mask = [False] * n_total_asst
                masked_reasons = {str(i): "authentic_student_prefix_unsupervised" for i in range(n_prefix_asst)}
                masked_reasons[str(n_prefix_asst)] = "blind_audit_rejected_semantic_gate"
            else:
                review_status = "partial_supervision_candidate" if n_prefix_asst > 0 else "full_supervision_candidate"
                mask = [False] * n_prefix_asst + [True]
                masked_reasons = {str(i): "authentic_student_prefix_unsupervised" for i in range(n_prefix_asst)}

            cap_tags = [cat, f"branch_{btype}", f"subconfig_{sc}", f"subbucket_{mc['sub_bucket']}", "teacher_alpha_single_step"]
            record = {
                "record_id": rec_id,
                "source_lineage_id": lineage_id,
                "schema_version": "sft-v2-record-v2.1",
                "task_id": tid,
                "scenario": "single_persona",
                "source_pool": "train_pool_v2_official_sp",
                "governance_registry_sha256": gov_sha,
                "sample_type": "single_step_patch",
                "data_origin": "teacher_alpha",
                "review_status": review_status,
                "capability_tags": cap_tags,
                "harness_version": "v2.2-v2_default",
                "harness_config_sha256": EXPECTED_HARNESS_SHA,
                "env_seed": int(mc["env_seed"]),
                "isolation_level": "restricted_context_procedural",
                "audit_caveats": flat_cav,
                "audit_caveats_structured": struct_cav,
                "masked_turn_reasons": masked_reasons,
                "verification_boundaries": [
                    "Independent fresh-context subagent isolation is restricted_context_procedural (not OS physical isolation).",
                    "Alpha single-step patch executes 1 real V2.2 env step; terminal episode reward is not applicable unless action is buy now.",
                ],
                "audit_record": {
                    "audit_version": "stage-a3_2-v1",
                    "batch_no": mc["batch_no"],
                    "sub_config": sc,
                    "sub_bucket": mc["sub_bucket"],
                    "blind_verdict": blind_v,
                    "final_review_status": review_status,
                    "replay_verified_exact": True,
                    "action_valid": bool(tc.get("action_valid")),
                    "posterior_direction_ok": bool(tc.get("posterior_direction_ok")),
                    "posterior_note": tc.get("posterior_note"),
                    "genuine_wrong_item_exit_turns_0based": v.get("genuine_wrong_item_exit_turns_0based") or [],
                    "auditor_conversation_id": v.get("auditor_conversation_id"),
                    "rationale": v.get("rationale", ""),
                },
                "messages": messages,
                "turn_loss_mask": mask,
                "turn_records": build_turn_records(messages, n_prefix_asst, "teacher_a32_delta"),
            }
            new_teacher_all_130.append(record)
            if review_status in ("full_supervision_candidate", "partial_supervision_candidate") and sum(mask) > 0:
                new_teacher_qualified_ids.append(rec_id)

            attempt_ledger.append({
                "anon_case_id": cid,
                "record_id": rec_id,
                "task_id": tid,
                "batch_no": mc["batch_no"],
                "config_type": cfg,
                "sub_config": sc,
                "sub_bucket": mc["sub_bucket"],
                "decision_category": cat,
                "branch_type": btype,
                "n_teacher_turns": 1,
                "n_supervised_turns": sum(mask),
                "n_teacher_turns_masked_by_audit": 0,
                "passed_posterior": passed_post,
                "terminal_r_succ": None,
                "blind_verdict": blind_v,
                "final_review_status": review_status,
                "selected_in_view_a4b_primary": rec_id in new_teacher_qualified_ids,
                "genuine_wrong_item_exit_turns_0based": v.get("genuine_wrong_item_exit_turns_0based") or [],
                "unmasked_genuine_wrong_item_exits": sum(
                    1 for t in (v.get("genuine_wrong_item_exit_turns_0based") or []) if t < len(mask) and mask[t] == 1
                ),
            })

    # 3. Build SFT-V2 records for WP-A3.2.6 Scarce Historical 30 (20 selected + 10 retained in pool)
    hist_replayed_by_id = {r["hist_case_id"]: r for r in load_jsonl(HIST_REPLAYED)}
    hist_ledger = json.loads(HIST_LEDGER.read_text(encoding="utf-8"))
    new_hist_all_30: list[dict[str, Any]] = []
    new_hist_selected_ids: list[str] = []

    for hrow in hist_ledger["ledger"]:
        hcid = hrow["hist_case_id"]
        hr = hist_replayed_by_id[hcid]
        rec_id = f"sftv2_a32_hist_{hcid}"
        n_turns = int(hrow["n_turns_total"])
        mask_set = set(int(x) for x in hrow["masked_turn_indices"])
        if hrow["disposition"] == "selected_for_view_a4b_primary":
            mask = [False if i in mask_set else True for i in range(n_turns)]
            review_status = hrow["audit_level"]
            new_hist_selected_ids.append(rec_id)
        elif hrow["disposition"] == "rejected_semantic_gate":
            mask = [False] * n_turns
            review_status = "excluded"
        else:
            mask = [False if i in mask_set else True for i in range(n_turns)]
            review_status = hrow["audit_level"]

        masked_reasons = {str(i): "blind_audit_turn_mask_localized_defect_or_redundancy" for i in sorted(mask_set)}
        if hrow["disposition"] == "selected_for_view_a4b_primary":
            for idx_m in sorted(mask_set):
                turn_mask_ledger.append({
                    "record_id": rec_id,
                    "anon_case_id": hcid,
                    "task_id": str(hr["task_id"]),
                    "sub_config": f"hist_{hrow['target_bucket']}",
                    "masked_turn_0based": idx_m,
                    "reason": "blind_audit_turn_mask_localized_defect_or_redundancy",
                    "rationale": hrow.get("rationale", ""),
                })

        flat_cav, struct_cav = build_structured_caveats(hrow, sorted(mask_set))
        new_hist_all_30.append({
            "record_id": rec_id,
            "source_lineage_id": hr["source_lineage_id"],
            "schema_version": "sft-v2-record-v2.1",
            "task_id": str(hr["task_id"]),
            "scenario": "single_persona",
            "source_pool": "train_pool_v2_official_sp",
            "governance_registry_sha256": gov_sha,
            "sample_type": "historical_anchor_v22_reprojected",
            "data_origin": "historical_tier1_v22_reprojected",
            "review_status": review_status,
            "capability_tags": [
                f"hist_a32_bucket_{hrow['target_bucket']}",
                f"hist_priority_{hrow['priority_tier']}",
            ] + list(hr.get("behavior_tags") or []),
            "harness_version": "v2.2-v2_default",
            "harness_config_sha256": EXPECTED_HARNESS_SHA,
            "env_seed": 1,
            "isolation_level": "historical_readonly_v22_reprojected",
            "audit_caveats": flat_cav,
            "audit_caveats_structured": struct_cav,
            "masked_turn_reasons": masked_reasons,
            "verification_boundaries": [
                "Native historical Thought/Action kept verbatim read-only; observations reprojected via exact live V2.2 CPU replay (train_seed=1, r_succ=1.0, 0 M1/M4)."
            ],
            "audit_record": {
                "audit_version": "stage-a3_2-scarce-hist30-v1",
                "target_bucket": hrow["target_bucket"],
                "priority_tier": hrow["priority_tier"],
                "blind_verdict": hrow["verdict"],
                "disposition": hrow["disposition"],
                "final_review_status": review_status,
                "v22_r_succ": 1.0,
                "genuine_wrong_item_exit_turns_0based": hrow.get("genuine_wrong_item_exit_turns_0based") or [],
                "auditor_conversation_id": hrow.get("auditor_conversation_id"),
                "rationale": hrow.get("rationale", ""),
            },
            "messages": hr["messages_v22"],
            "turn_loss_mask": mask,
            "turn_records": build_turn_records(hr["messages_v22"], 0, "historical_teacher_v22"),
        })

    # 4. Write combined non-destructive master pool (119 A4a base + 130 A3.2 Teacher + 30 A3.2 Hist = 279 records)
    master_pool_records = base_119_recs + new_teacher_all_130 + new_hist_all_30
    pool_path = pool_dir / "master_pool_a3_2_full.jsonl"
    with pool_path.open("w", encoding="utf-8") as f:
        for r in master_pool_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pool_sha = sha256_file(pool_path)

    # 5. Build `View-A4b-Primary` Selection Manifest & verify ALL hard invariants!
    selected_ids = [r["record_id"] for r in base_119_recs] + new_teacher_qualified_ids + new_hist_selected_ids
    rec_by_id = {r["record_id"]: r for r in master_pool_records}
    sel_recs = [rec_by_id[rid] for rid in selected_ids]

    sel_tids = [str(r["task_id"]) for r in sel_recs]
    sel_lineages = [str(r["source_lineage_id"]) for r in sel_recs]
    sel_clusters = [gov_by_tid[t]["title_cluster_id"] for t in sel_tids]

    assert len(selected_ids) == len(set(selected_ids)), "Duplicate record_id in View-A4b-Primary!"
    assert len(sel_tids) == len(set(sel_tids)), f"Duplicate task_id in View-A4b-Primary: {len(sel_tids)} vs {len(set(sel_tids))}"
    assert len(sel_lineages) == len(set(sel_lineages)), "Duplicate source_lineage_id!"
    assert len(sel_clusters) == len(set(sel_clusters)), f"Duplicate title_cluster_id: {len(sel_clusters)} vs {len(set(sel_clusters))}"
    assert not (set(sel_tids) & heldout19_tids), "Overlap with Heldout-19 task_ids!"
    assert not (set(sel_clusters) & heldout19_clusters), "Overlap with Heldout-19 title_clusters!"
    assert all(sum(1 for x in r["turn_loss_mask"] if x) > 0 for r in sel_recs), "Zero-supervised-turn record in View-A4b-Primary!"
    assert all(r["review_status"] in ("full_supervision_candidate", "partial_supervision_candidate") for r in sel_recs)

    gov_check = assert_sft_v2_task_ids_allowed(sel_tids, registry_path=GOV_CSV)
    assert gov_check["violation_count"] == 0

    sel_manifest = {
        "schema_version": "sft-v2-selection-manifest-v1",
        "manifest_name": "View-A4b-Primary",
        "data_version": "stage_a3_2_view_a4b_primary_v1",
        "approval_status": "pending_stage_a3_2_review_gate",
        "approved_by": None,
        "approved_scope": "stage_a3_2_dry_run_and_review_gate_submission_only",
        "not_approved_for": [
            "formal_gpu_training_before_a3_2_review_gate_approval",
            "test_or_fresh_holdout_evaluation",
        ],
        "base_view_manifest": str(A4A_MAN.relative_to(REPO_ROOT)),
        "base_view_manifest_sha256": sha256_file(A4A_MAN),
        "master_pool_path": str(pool_path.relative_to(REPO_ROOT)),
        "master_pool_sha256": pool_sha,
        "governance_registry_sha256": gov_sha,
        "governance_violation_count": gov_check["violation_count"],
        "selection_policy": {
            "base_view": "View3-A4a-rev1 (119 unique tasks: 49 Teacher + 70 historical Tier 1)",
            "new_a32_teacher_included": len(new_teacher_qualified_ids),
            "new_a32_scarce_hist_included": len(new_hist_selected_ids),
            "allow_duplicate_lineage": False,
            "allow_duplicate_task_id": False,
            "allow_duplicate_title_cluster": False,
            "exclude_pre_cli_v2_a2_delta": True,
            "exclude_heldout_19": True,
        },
        "counts_summary": {
            "total_records": len(sel_recs),
            "unique_tasks": len(set(sel_tids)),
            "unique_title_clusters": len(set(sel_clusters)),
            "by_origin": dict(Counter(r["data_origin"] for r in sel_recs)),
            "by_review_status": dict(Counter(r["review_status"] for r in sel_recs)),
            "total_supervised_turns": sum(sum(1 for x in r["turn_loss_mask"] if x) for r in sel_recs),
            "total_masked_turns": sum(sum(1 for x in r["turn_loss_mask"] if not x) for r in sel_recs),
        },
        "selected_record_ids": selected_ids,
    }
    sel_man_path = pool_dir / "selection_manifest_view_a4b_primary.json"
    sel_man_path.write_text(json.dumps(sel_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # 6. Fine-Grained Supervised Action Taxonomy Comparison: View-A4b-Primary vs View3-A4a-rev1
    tax_a4a = summarize_records_action_taxonomy(base_119_recs)
    tax_a4b = summarize_records_action_taxonomy(sel_recs)
    tax_new_only = summarize_records_action_taxonomy([rec_by_id[rid] for rid in (new_teacher_qualified_ids + new_hist_selected_ids)])

    action_cmp = {
        "schema_version": "stage-a3_2-action-taxonomy-comparison-v1",
        "view3_a4a_rev1": tax_a4a,
        "new_a32_additions_only": tax_new_only,
        "view_a4b_primary": tax_a4b,
    }
    (STAGE_DIR / "wp8_action_taxonomy_comparison.json").write_text(
        json.dumps(action_cmp, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 7. Write 130-case Teacher Attempt Ledger & Turn-Mask Ledger
    qual_rows = [r for r in attempt_ledger if r["selected_in_view_a4b_primary"]]
    by_cat_qual = Counter(r["decision_category"] for r in qual_rows)
    by_sc_stats = {}
    for sc in sorted({r["sub_config"] for r in attempt_ledger}):
        sub = [r for r in attempt_ledger if r["sub_config"] == sc]
        qsub = [r for r in sub if r["selected_in_view_a4b_primary"]]
        by_sc_stats[sc] = {
            "attempts": len(sub),
            "passed_posterior": sum(1 for r in sub if r["passed_posterior"]),
            "blind_full": sum(1 for r in sub if r["blind_verdict"] == "Full"),
            "blind_partial": sum(1 for r in sub if r["blind_verdict"] == "Partial"),
            "blind_reject": sum(1 for r in sub if r["blind_verdict"] == "Reject"),
            "qualified": len(qsub),
            "qualified_pct": round(100.0 * len(qsub) / len(sub), 2),
            "supervised_turns": sum(r["n_supervised_turns"] for r in qsub),
            "unmasked_genuine_wrong_item_exits": sum(r["unmasked_genuine_wrong_item_exits"] for r in qsub),
        }

    ledger_out = {
        "schema_version": "stage-a3_2-teacher-attempts-and-verdicts-130-v1",
        "total_primary_attempts": len(attempt_ledger),
        "qualified_total": len(qual_rows),
        "qualified_pct": round(100.0 * len(qual_rows) / len(attempt_ledger), 2),
        "by_final_review_status": dict(Counter(r["final_review_status"] for r in attempt_ledger)),
        "by_blind_verdict": dict(Counter(r["blind_verdict"] for r in attempt_ledger)),
        "qualified_by_decision_category": dict(by_cat_qual),
        "by_sub_config": by_sc_stats,
        "new_teacher_unmasked_genuine_wrong_item_exits": sum(r["unmasked_genuine_wrong_item_exits"] for r in qual_rows),
        "scarce_hist_unmasked_genuine_wrong_item_exits": hist_ledger["selected_unmasked_genuine_wrong_item_exits"],
        "total_new_unmasked_genuine_wrong_item_exits": (
            sum(r["unmasked_genuine_wrong_item_exits"] for r in qual_rows)
            + hist_ledger["selected_unmasked_genuine_wrong_item_exits"]
        ),
        "attempts": attempt_ledger,
    }
    (STAGE_DIR / "wp4_teacher_attempts_and_verdicts_130.json").write_text(
        json.dumps(ledger_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (STAGE_DIR / "wp4_turn_mask_ledger.json").write_text(
        json.dumps(
            {
                "schema_version": "stage-a3_2-turn-mask-ledger-v1",
                "total_audit_masked_turns_in_selected_records": len(turn_mask_ledger),
                "entries": turn_mask_ledger,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "view_a4b_primary_counts": sel_manifest["counts_summary"],
                "new_teacher_qualified": len(new_teacher_qualified_ids),
                "new_teacher_by_cat": dict(by_cat_qual),
                "new_teacher_by_sub_config": {k: f"{v['qualified']}/{v['attempts']}" for k, v in by_sc_stats.items()},
                "new_scarce_hist_selected": len(new_hist_selected_ids),
                "total_new_unmasked_genuine_wrong_item_exits": ledger_out["total_new_unmasked_genuine_wrong_item_exits"],
                "a4a_exit_to_list": tax_a4a["supervised_by_action_class"].get("exit_mismatched_item_to_list", {}).get("count", 0),
                "a4b_exit_to_list": tax_a4b["supervised_by_action_class"].get("exit_mismatched_item_to_list", {}).get("count", 0),
                "a4a_exit_to_search": tax_a4a["supervised_by_action_class"].get("exit_mismatched_item_to_search", {}).get("count", 0),
                "a4b_exit_to_search": tax_a4b["supervised_by_action_class"].get("exit_mismatched_item_to_search", {}).get("count", 0),
                "a4b_reselection_after_exit": tax_a4b["supervised_by_action_class"].get("list_reselection_after_exit", {}).get("count", 0),
                "a4b_query_rewrite": tax_a4b["supervised_by_action_class"].get("query_rewrite_effective", {}).get("count", 0),
                "master_pool_sha256": pool_sha,
                "selection_manifest_sha256": sha256_file(sel_man_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
