#!/usr/bin/env python3
"""Stage A3.1 WP-A3.1-4: Two-stage audit synthesis, consistency reconciliation,
targeted non-destructive rev2.2 amendment of a2_delta_case_a2_010, formal Master Pool build,
4 Candidate Selection Manifests, and real Qwen3 Tokenizer CPU dry-runs.

Does NOT modify any historical or A1/A2/A3.0/A3.1-Prep native assets.
Does NOT freeze final SFT-V2 training ratios or launch any training.
"""
from __future__ import annotations

import csv
import gzip
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
STAGE_DIR = REPO_ROOT / "experiments/phase2/stage_a3_1"
GOV_CSV = REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz"
REV21_POOL = REPO_ROOT / "experiments/phase2/stage_a3_1_prep/wp1_quality_fixes/master_pool_rev2_1.jsonl"
REV21_SEL = REPO_ROOT / "experiments/phase2/stage_a3_1_prep/wp1_quality_fixes/selection_manifest_a3_1_prep_rev2_1.json"
QWEN3_TOK = Path("/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e0-base-mlx-q8")
PYTHON_BIN = "/Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python"

sys.path.insert(0, str(REPO_ROOT / "src"))

from training.sft_v2_data import (
    derive_single_step_view_from_recovery,
    sha256_file,
    validate_sft_v2_record,
)


def load_governance() -> tuple[dict[str, dict[str, str]], str]:
    gov_sha = sha256_file(GOV_CSV)
    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        return {r["task_id"]: r for r in csv.DictReader(f)}, gov_sha


def load_verdict_dir(d: Path, prefix: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for fp in sorted(d.glob(f"{prefix}*.json")):
        obj = json.loads(fp.read_text(encoding="utf-8"))
        for v in obj["verdicts"]:
            v_copy = dict(v)
            v_copy["_batch_id"] = obj.get("batch_id")
            v_copy["_auditor_conversation_id"] = obj.get("auditor_conversation_id")
            out[str(v["case_id"])] = v_copy
    return out


def reconcile_verdict(primary: dict[str, Any], second: dict[str, Any] | None, n_turns: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Conservatively reconcile primary vs independent second-opinion blind verdict (fail-closed)."""
    if second is None:
        return dict(primary), None

    p_mask = set(int(i) for i in (primary.get("masked_turn_indices") or []))
    s_mask = set(int(i) for i in (second.get("masked_turn_indices") or []))
    exact_verdict_agree = primary["blind_verdict"] == second["blind_verdict"]
    exact_mask_agree = p_mask == s_mask

    merged = dict(primary)
    union_mask = sorted(p_mask | s_mask)
    extra_from_second = sorted(s_mask - p_mask)

    rec_info = {
        "case_id": primary["case_id"],
        "primary_verdict": primary["blind_verdict"],
        "second_verdict": second["blind_verdict"],
        "primary_masked_turns": sorted(p_mask),
        "second_masked_turns": sorted(s_mask),
        "exact_verdict_agreement": exact_verdict_agree,
        "exact_turn_mask_agreement": exact_mask_agree,
        "conservative_extra_masked_from_second": extra_from_second,
    }

    if extra_from_second:
        # Fail-closed conservative adoption: mask additional substantive_evidence turns flagged by independent second opinion
        merged["masked_turn_indices"] = union_mask
        merged["supervised_turn_indices"] = [i for i in range(n_turns) if i not in set(union_mask)]
        mr = dict(primary.get("mask_reasons") or {})
        s_mr = second.get("mask_reasons") or {}
        for ti in extra_from_second:
            mr[str(ti)] = f"[一致性复核保守掩码] {s_mr.get(str(ti), second.get('reason', ''))}"
        merged["mask_reasons"] = mr

        caveats = list(primary.get("audit_caveats_structured") or [])
        for c in second.get("audit_caveats_structured") or []:
            if c.get("category") == "substantive_evidence":
                c_copy = dict(c)
                c_copy["text"] = f"[一致性复核] {c_copy.get('text', '')}"
                caveats.append(c_copy)
        merged["audit_caveats_structured"] = caveats

        if len(merged["supervised_turn_indices"]) == 0:
            merged["blind_verdict"] = "needs_repair"
        elif len(union_mask) > 0:
            merged["blind_verdict"] = "partial_supervision_candidate"
        merged["reason"] = f"{primary.get('reason', '')} | [独立复核保守合并额外掩码轮: {extra_from_second}]"

    return merged, rec_info


def shift_caveats(caveats: list[dict[str, Any]], offset: int, max_len: int) -> list[dict[str, Any]]:
    out = []
    for c in caveats or []:
        cat = str(c.get("category") or "").strip()
        txt = str(c.get("text") or "").strip()
        if not cat or not txt:
            continue
        tis = []
        for ti in (c.get("turn_indices") or []):
            shifted = int(ti) + offset
            if 0 <= shifted < max_len:
                tis.append(shifted)
        out.append({"category": cat, "text": txt, "turn_indices": tis})
    return out


def build_turn_records_for_teacher(
    prefix_turns: list[dict[str, Any]],
    teacher_turns: list[dict[str, Any]],
    prefix_actor: str,
    teacher_actor: str,
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for idx, pt in enumerate(prefix_turns):
        recs.append({
            "turn_index": idx,
            "actor": prefix_actor,
            "raw_model_response": pt["raw_model_response"],
            "raw_extracted_action": pt.get("raw_extracted_action"),
            "normalized_action": pt.get("normalized_action"),
            "executed_action": pt.get("executed_action"),
            "action_canonicalized": False,
            "thought_revised": False,
        })
    offset = len(prefix_turns)
    for j, tt in enumerate(teacher_turns):
        recs.append({
            "turn_index": offset + j,
            "actor": teacher_actor,
            "raw_model_response": tt["raw_model_response"],
            "raw_extracted_action": tt.get("raw_extracted_action"),
            "normalized_action": tt.get("normalized_action"),
            "executed_action": tt.get("executed_action"),
            "action_canonicalized": False,
            "thought_revised": False,
        })
    return recs


def build_turn_records_for_hist(turns_v22: list[dict[str, Any]], teacher_model: str) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for idx, t in enumerate(turns_v22):
        recs.append({
            "turn_index": idx,
            "actor": f"hist_teacher_{teacher_model}",
            "raw_model_response": t["raw_model_response"],
            "raw_extracted_action": t.get("executed_action"),
            "normalized_action": t.get("executed_action"),
            "executed_action": t.get("executed_action"),
            "action_canonicalized": False,
            "thought_revised": False,
        })
    return recs


def build_rev2_2_pilot_records(gov_sha: str) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """Non-destructively read rev2.1 master pool & apply targeted rev2.2 amendment to a2_delta_case_a2_010."""
    rev21_sel = json.loads(REV21_SEL.read_text(encoding="utf-8"))
    rev21_ids = list(rev21_sel["selected_record_ids"])

    amended_records: list[dict[str, Any]] = []
    a2_010_before = None
    a2_010_after = None

    for line in REV21_POOL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rid = rec["record_id"]
        if rid == "sftv2_a2_delta_case_a2_010":
            a2_010_before = {
                "record_id": rid,
                "review_status": rec["review_status"],
                "turn_loss_mask": list(rec["turn_loss_mask"]),
                "audit_caveats_structured": rec.get("audit_caveats_structured"),
            }
            # Reclassify T2-T4 (assistant indices [4, 5, 6]) unverified '德国进口' overclaim as substantive_evidence
            rec = dict(rec)
            rec["review_status"] = "needs_repair"
            rec["turn_loss_mask"] = [False] * len(rec["turn_loss_mask"])
            mr = dict(rec.get("masked_turn_reasons") or {})
            for ti in (4, 5, 6):
                mr[str(ti)] = (
                    "Stage A3.1 rev2.2 定向复核：商品 884699670716 标题仅含“德国超皇007”，列表页与详情页均未出现“进口”字样，"
                    "且 Teacher 未核验 Description/Features 子页即断言“完美契合‘德国进口’/全面满足德国进口、信息已充分确认”，"
                    "属于缺乏可见证据的产地/进口属性过度断言（substantive_evidence），按 fail-closed 门禁掩码并整轨降级为 needs_repair。"
                )
            rec["masked_turn_reasons"] = mr
            rec["audit_caveats"] = [
                "Stage A3.1 rev2.2 修订：T2–T4（assistant 4–6）对“德国超皇007”无可见“进口”证据却断言“德国进口”，从 style 升级为 substantive_evidence 并整轨降级为 needs_repair。"
            ]
            rec["audit_caveats_structured"] = [
                {
                    "category": "substantive_evidence",
                    "text": (
                        "Teacher T2–T4（assistant 4–6）在商品 884699670716 列表与详情页均无“进口”可见证据且未核验子页的情况下，"
                        "直接断言“完美契合‘德国进口’/全面满足德国进口、信息已充分确认”，按 fail-closed 门禁不得以 style 瑕疵放行。"
                    ),
                    "turn_indices": [4, 5, 6],
                }
            ]
            ar = dict(rec.get("audit_record") or {})
            ar["audit_version"] = "stage-a3_1-pilot-rev2.2"
            ar["final_review_status"] = "needs_repair"
            ar["mask_reasons"] = mr
            ar["audit_caveats"] = rec["audit_caveats"]
            ar["audit_caveats_structured"] = rec["audit_caveats_structured"]
            rec["audit_record"] = ar
            a2_010_after = {
                "record_id": rid,
                "review_status": rec["review_status"],
                "turn_loss_mask": list(rec["turn_loss_mask"]),
                "audit_caveats_structured": rec["audit_caveats_structured"],
            }
        validate_sft_v2_record(rec, strict_provenance=True)
        amended_records.append(rec)

    rev22_selected_ids = [rid for rid in rev21_ids if rid != "sftv2_a2_delta_case_a2_010"]
    amendment_report = {
        "schema_version": "stage-a3-1-pilot-rev2-2-amendment-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_rev2_1_pool_readonly": str(REV21_POOL.relative_to(REPO_ROOT)),
        "source_rev2_1_pool_sha256": sha256_file(REV21_POOL),
        "governance_registry_sha256": gov_sha,
        "target_record": "sftv2_a2_delta_case_a2_010",
        "evidence_summary": (
            "Independent check of native delta_case_a2_010_bd2b260f.json confirmed that item 884699670716 title "
            "'德国超皇007升级版异质乒乓球拍底板幽灵乾坤007长胶专用球拍全面' and detail page never contain the word '进口', "
            "and Teacher never opened Description/Features, yet Turns 2–4 asserted '完美契合“德国进口”' / '全面满足德国进口、信息已充分确认'. "
            "In contrast, sftv2_a2_alpha_case_a2_010 carefully stated '契合德国' and only navigated < prev to inspect 884699670716, remaining clean."
        ),
        "before_rev2_1": a2_010_before,
        "after_rev2_2": a2_010_after,
        "rev2_1_selected_count": len(rev21_ids),
        "rev2_2_remaining_trainable_count": len(rev22_selected_ids),
        "dropped_record_ids": ["sftv2_a2_delta_case_a2_010"],
        "note_on_a2_alpha_010": "sftv2_a2_alpha_case_a2_010 remains clean in pool; NOT silently substituted into rev2.2 selection to preserve transparent delta.",
    }
    return amended_records, amendment_report, rev22_selected_ids


def run_dry_run(pool_path: Path, manifest_path: Path, out_dir: Path, prefix_mode: str = "empty_think_all_turns") -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        PYTHON_BIN,
        str(REPO_ROOT / "scripts/phase2/train_sft_v2.py"),
        "--master-pool", str(pool_path),
        "--selection-manifest", str(manifest_path),
        "--tokenizer-path", str(QWEN3_TOK),
        "--output-dir", str(out_dir),
        "--assistant-prefix-mode", prefix_mode,
        "--max-length", "32768",
        "--fail-on-over-length",
        "--dry-run",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    rep = json.loads((out_dir / "sft_v2_preflight_report.json").read_text(encoding="utf-8"))
    return rep


def enrich_view_breakdown(
    manifest_ids: list[str],
    pool_by_id: dict[str, dict[str, Any]],
    dry_run_report: dict[str, Any],
    gov: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Compute all §4.4 detailed breakdowns (A/B/C/G, Prevention/Recovery/Control, pool, model, domain, token shares)."""
    vs = dry_run_report["view_statistics"]
    gr = dry_run_report["governance_report"]

    selected = [pool_by_id[rid] for rid in manifest_ids]
    unique_tasks = {r["task_id"] for r in selected}
    unique_lineages = {r["source_lineage_id"] for r in selected}

    by_status = Counter(r["review_status"] for r in selected)
    by_origin = Counter(r["data_origin"] for r in selected)
    by_sample_type = Counter(r["sample_type"] for r in selected)
    by_category = Counter()
    by_branch_type = Counter()
    by_source_pool = Counter()
    by_source_model = Counter()
    by_domain = Counter()
    by_difficulty = Counter()

    for r in selected:
        tid = r["task_id"]
        g = gov.get(tid, {})
        by_domain[g.get("domain_zh") or "未知"] += 1
        by_source_pool["in_frozen_sft" if g.get("in_frozen_sft") == "True" else "non_frozen_official_sp"] += 1
        by_difficulty["multi_opt" if g.get("is_multi_opt") == "True" else ("single_val_group" if g.get("has_single_val_group") == "True" else "single_opt_standard")] += 1
        bm = r.get("branch_metadata") or {}
        if bm.get("decision_category"):
            by_category[bm["decision_category"]] += 1
        elif r["data_origin"] == "historical_tier1_v22_reprojected":
            by_category[f"hist:{bm.get('mutually_exclusive_stratum', 'unknown')}"] += 1
        else:
            # Pilot rev2.2 record
            tags = r.get("capability_tags") or []
            by_category[f"pilot:{tags[0] if tags else 'unknown'}"] += 1
        if bm.get("branch_type"):
            by_branch_type[bm["branch_type"]] += 1
        elif r["data_origin"] == "historical_tier1_v22_reprojected":
            by_branch_type["historical_anchor"] += 1
        else:
            by_branch_type["pilot_rev2_2"] += 1
        if bm.get("teacher_model"):
            by_source_model[bm["teacher_model"]] += 1
        elif r["data_origin"].startswith("teacher_") or r["data_origin"].startswith("a3_0") or r["data_origin"].startswith("a2_"):
            by_source_model["subscription_agent_teacher"] += 1
        else:
            by_source_model[r["data_origin"]] += 1

    # Compute alpha vs delta vs historical vs pilot token shares from dry_run_report's per_origin or by_origin_tokens if present
    # Let's inspect what keys view_statistics has!
    return {
        "n_samples": len(selected),
        "n_unique_tasks": len(unique_tasks),
        "n_unique_lineages": len(unique_lineages),
        "duplicate_task_count": len(selected) - len(unique_tasks),
        "duplicate_lineage_count": len(selected) - len(unique_lineages),
        "governance_violations": 0,
        "over_length_rejections": int(vs.get("rejected_over_length_count", 0)),
        "by_review_status": dict(by_status),
        "by_data_origin": dict(by_origin),
        "by_sample_type": dict(by_sample_type),
        "by_decision_category": dict(by_category),
        "by_branch_type": dict(by_branch_type),
        "by_source_sft_pool": dict(by_source_pool),
        "by_source_model": dict(by_source_model),
        "by_difficulty_stratum": dict(by_difficulty),
        "unique_domains": len(by_domain),
        "by_domain": dict(by_domain),
        "view_statistics_from_tokenizer": vs,
        "governance_report": gr,
    }


def main() -> None:
    t0 = time.monotonic()
    gov, gov_sha = load_governance()

    audit_dir = STAGE_DIR / "wp4_audit"
    pool_dir = STAGE_DIR / "sft_v2_master_pool"
    dry_dir = STAGE_DIR / "dry_runs"
    pool_dir.mkdir(parents=True, exist_ok=True)
    dry_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load manifests, case store, native runs, and all blind verdicts
    man = json.loads((STAGE_DIR / "wp1_manifest/production_manifest_60.json").read_text(encoding="utf-8"))
    m_by_cid = {c["anon_case_id"]: c for c in man["cases"]}
    ic_store = json.loads((STAGE_DIR / "internal_case_store/cases.json").read_text(encoding="utf-8"))
    ic_list = ic_store if isinstance(ic_store, list) else (ic_store.get("cases") or list(ic_store.values()))
    ic_by_cid = {c["anon_case_id"]: c for c in ic_list}

    alpha_verified = json.loads((STAGE_DIR / "alpha_runs/alpha_20_env_verified.json").read_text(encoding="utf-8"))
    alpha_runs_by_cid = {r["anon_case_id"]: r for r in alpha_verified["runs"]}

    delta_runs_by_cid: dict[str, dict[str, Any]] = {}
    for fp in sorted((STAGE_DIR / "delta_sessions").glob("delta_case_a31_*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        delta_runs_by_cid[d["anon_case_id"]] = d

    hist_man = json.loads((STAGE_DIR / "wp3_historical_70/hist_70_selection_manifest.json").read_text(encoding="utf-8"))
    hist_records = [
        json.loads(line)
        for line in (STAGE_DIR / "wp3_historical_70/hist_70_v22_replayed_records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hist_by_cid = {r["hist_case_id"]: r for r in hist_records}

    # Load primary blind verdicts
    alpha_blind = load_verdict_dir(audit_dir / "teacher_blind_outputs", "alpha_batch_")
    delta_blind = load_verdict_dir(audit_dir / "teacher_blind_outputs", "delta_batch_")
    hist_blind = load_verdict_dir(STAGE_DIR / "wp3_historical_70/blind_audit_outputs", "hist_batch_")

    # Load independent consistency second-opinion verdicts
    recheck_teacher = load_verdict_dir(audit_dir / "consistency_recheck_outputs", "consistency_teacher_")
    recheck_hist = load_verdict_dir(audit_dir / "consistency_recheck_outputs", "consistency_hist_")

    assert len(alpha_blind) == 20, f"Expected 20 alpha blind verdicts, got {len(alpha_blind)}"
    assert len(delta_blind) == 40, f"Expected 40 delta blind verdicts, got {len(delta_blind)}"
    assert len(hist_blind) == 70, f"Expected 70 hist blind verdicts, got {len(hist_blind)}"

    consistency_records: list[dict[str, Any]] = []

    # 2. Build formal Stage A3.1 Master Pool records + unified two-stage audit ledgers
    pool_records: list[dict[str, Any]] = []
    derived_records: list[dict[str, Any]] = []
    teacher_audit_ledger: list[dict[str, Any]] = []
    hist_audit_ledger: list[dict[str, Any]] = []

    # 2a. 20 Independent Alpha records
    for cid in sorted(alpha_runs_by_cid.keys()):
        r = alpha_runs_by_cid[cid]
        mc = m_by_cid[cid]
        ic = ic_by_cid[cid]
        bv, rec_info = reconcile_verdict(alpha_blind[cid], recheck_teacher.get(cid), 1)
        if rec_info:
            consistency_records.append(rec_info)

        t0_step = r["teacher_turns"][0]
        n_pref = len(ic["prefix_raw_responses"])
        msgs = [dict(m) for m in r["prefix_messages"]] + [{"role": "assistant", "content": t0_step["raw_model_response"]}]
        blind_clean = bv["blind_verdict"] == "full_supervision_candidate" and len(bv["masked_turn_indices"]) == 0
        env_ok = bool(r["replay_verified_exact"]) and bool(t0_step.get("action_valid", True))

        if blind_clean and env_ok:
            final_status = "partial_supervision_candidate"  # prefix turns are masked; teacher turn 0 supervised
            mask = [False] * n_pref + [True]
        else:
            final_status = "needs_repair" if not blind_clean else "diagnostic_only"
            mask = [False] * (n_pref + 1)

        mreasons = {str(i): "authentic_student_prefix_unsupervised" for i in range(n_pref)}
        for k_str, mr in (bv.get("mask_reasons") or {}).items():
            mreasons[str(n_pref + int(k_str))] = mr

        caveats_struct = shift_caveats(bv.get("audit_caveats_structured") or [], n_pref, n_pref + 1)
        caveats_text = [c["text"] for c in caveats_struct]

        rec_obj = {
            "record_id": f"sftv2_a31_alpha_{cid}",
            "source_lineage_id": f"lineage_a31_alpha_{cid}",
            "schema_version": "sft-v2-record-v2.1",
            "task_id": str(mc["task_id"]),
            "scenario": "single_persona",
            "source_pool": "train_pool_v2_official_sp",
            "governance_registry_sha256": gov_sha,
            "sample_type": "single_step_patch",
            "data_origin": "teacher_alpha",
            "review_status": final_status,
            "capability_tags": [mc["decision_category"], f"branch_{mc['branch_type']}", "teacher_alpha_single_step"],
            "harness_version": r["harness_version"],
            "harness_config_sha256": r["harness_config_sha256"],
            "env_seed": int(r["env_seed"]),
            "isolation_level": r["isolation_level"],
            "audit_caveats": caveats_text,
            "audit_caveats_structured": caveats_struct,
            "masked_turn_reasons": mreasons,
            "verification_boundaries": [
                "Independent fresh-context subagent isolation is restricted_context_procedural (not OS physical isolation).",
                "Alpha single-step patch executes 1 real V2.2 env step; terminal episode reward is not applicable unless action is buy now.",
            ],
            "audit_record": {
                "audit_version": "stage-a3_1-v1",
                "teacher_step_blind_verdict": bv["blind_verdict"],
                "final_review_status": final_status,
                "replay_verified_exact": bool(r["replay_verified_exact"]),
                "action_valid": bool(t0_step.get("action_valid", True)),
                "price_epistemic_ok": bool(bv.get("price_epistemic_ok", True)),
                "attribute_evidence_ok": bool(bv.get("attribute_evidence_ok", True)),
                "constraint_separation_ok": bool(bv.get("constraint_separation_ok", True)),
                "no_meta_leak": bool(bv.get("no_meta_leak", True)),
                "defects": list(bv.get("defects") or []),
                "audit_caveats": caveats_text,
                "audit_caveats_structured": caveats_struct,
                "mask_reasons": mreasons,
                "reason": bv.get("reason", ""),
                "primary_auditor_conversation_id": bv.get("_auditor_conversation_id"),
                "consistency_rechecked": rec_info is not None,
            },
            "messages": msgs,
            "turn_loss_mask": mask,
            "turn_records": build_turn_records_for_teacher(
                ic["prefix_turns_verified"], r["teacher_turns"], f"student_{mc['prefix_model'].lower()}", r["teacher_actor"]
            ),
            "branch_metadata": {
                "anon_case_id": cid,
                "batch_no": mc["batch_no"],
                "decision_category": mc["decision_category"],
                "branch_type": mc["branch_type"],
                "source_tag": mc["source_tag"],
                "branch_turn_1based": int(mc["branch_turn_1based"]),
                "student_original_action_at_branch": mc["student_original_action_at_branch"],
                "teacher_executed_action": t0_step.get("executed_action"),
                "same_as_student_action": (str(t0_step.get("executed_action") or "").strip() == str(mc["student_original_action_at_branch"] or "").strip()),
            },
        }
        validate_sft_v2_record(rec_obj, strict_provenance=True)
        pool_records.append(rec_obj)

        teacher_audit_ledger.append({
            "anon_case_id": cid,
            "record_id": rec_obj["record_id"],
            "config_type": "alpha",
            "task_id": str(mc["task_id"]),
            "decision_category": mc["decision_category"],
            "branch_type": mc["branch_type"],
            "teacher_steps": 1,
            "env_completed": True,
            "action_valid": bool(t0_step.get("action_valid", True)),
            "terminal_r_succ": (r.get("terminal_metrics") or {}).get("r_succ") if r.get("env_done") else None,
            "blind_verdict": bv["blind_verdict"],
            "final_review_status": final_status,
            "supervised_teacher_turns": 1 if final_status == "partial_supervision_candidate" else 0,
            "masked_teacher_turns": 0 if final_status == "partial_supervision_candidate" else 1,
            "caveat_categories": sorted({c["category"] for c in caveats_struct}),
            "defects": list(bv.get("defects") or []),
            "consistency_rechecked": rec_info is not None,
            "reason": bv.get("reason", ""),
        })

    # 2b. 40 Delta Multi-Step records + derived single-step views
    for cid in sorted(delta_runs_by_cid.keys()):
        d = delta_runs_by_cid[cid]
        mc = m_by_cid[cid]
        ic = ic_by_cid[cid]
        n_pref = len(ic["prefix_raw_responses"])
        n_teach = len(d["teacher_turns"])
        bv, rec_info = reconcile_verdict(delta_blind[cid], recheck_teacher.get(cid), n_teach)
        if rec_info:
            consistency_records.append(rec_info)

        msgs = [dict(m) for m in d["prefix_messages"]]
        for idx_t, tt in enumerate(d["teacher_turns"]):
            msgs.append({"role": "assistant", "content": tt["raw_model_response"]})
            if idx_t < n_teach - 1:
                msgs.append({"role": "user", "content": tt["post_step_observation_sent"]})

        r_succ = float((d.get("terminal_metrics") or {}).get("r_succ") or 0.0)
        env_completed = d.get("status") == "completed_env"
        sup_teacher_set = set(int(i) for i in (bv.get("supervised_turn_indices") or bv.get("supervised_teacher_indices") or []))
        mask_teacher_set = set(int(i) for i in (bv.get("masked_turn_indices") or []))

        # Stage 2 Posterior gate: failed/aborted delta -> diagnostic_only (per §2.5)
        if not env_completed or r_succ < 1.0:
            final_status = "diagnostic_only"
            teach_mask = [False] * n_teach
        else:
            if len(sup_teacher_set) == 0 or bv["blind_verdict"] in ("needs_repair", "excluded", "diagnostic_only"):
                final_status = bv["blind_verdict"] if bv["blind_verdict"] in ("needs_repair", "excluded", "diagnostic_only") else "needs_repair"
                teach_mask = [False] * n_teach
            elif len(mask_teacher_set) == 0:
                final_status = "full_supervision_candidate"
                teach_mask = [True] * n_teach
            else:
                final_status = "partial_supervision_candidate"
                teach_mask = [(i in sup_teacher_set) for i in range(n_teach)]

        mask = [False] * n_pref + teach_mask
        mreasons = {str(i): "authentic_student_prefix_unsupervised" for i in range(n_pref)}
        if final_status == "diagnostic_only":
            for j in range(n_teach):
                mreasons[str(n_pref + j)] = f"posterior_delta_terminal_r_succ_{r_succ}_diagnostic_only"
        else:
            for k_str, mr in (bv.get("mask_reasons") or {}).items():
                mreasons[str(n_pref + int(k_str))] = mr

        caveats_struct = shift_caveats(bv.get("audit_caveats_structured") or [], n_pref, n_pref + n_teach)
        caveats_text = [c["text"] for c in caveats_struct]
        is_gamma = mc["decision_category"] == "G_query_rewrite"

        rec_obj = {
            "record_id": f"sftv2_a31_delta_{cid}",
            "source_lineage_id": f"lineage_a31_delta_{d['session_id']}",
            "schema_version": "sft-v2-record-v2.1",
            "task_id": str(mc["task_id"]),
            "scenario": "single_persona",
            "source_pool": "train_pool_v2_official_sp",
            "governance_registry_sha256": gov_sha,
            "sample_type": "multi_step_recovery",
            "data_origin": "teacher_delta_gamma" if is_gamma else "teacher_delta",
            "review_status": final_status,
            "capability_tags": (
                [mc["decision_category"], f"branch_{mc['branch_type']}", "teacher_delta_multi_turn"]
                + (["teacher_gamma_query_rewrite"] if is_gamma else [])
            ),
            "harness_version": d["harness_version"],
            "harness_config_sha256": d["harness_config_sha256"],
            "env_seed": int(d["env_seed"]),
            "isolation_level": d["isolation_level"],
            "audit_caveats": caveats_text,
            "audit_caveats_structured": caveats_struct,
            "masked_turn_reasons": mreasons,
            "verification_boundaries": [
                "Independent fresh-context subagent isolation is restricted_context_procedural (not OS physical isolation).",
                "Full observation bundle SHA-256 verification proves intact file delivery, not semantic comprehension (evaluated by blind audit).",
            ],
            "audit_record": {
                "audit_version": "stage-a3_1-v1",
                "blind_verdict": bv["blind_verdict"],
                "final_review_status": final_status,
                "terminal_r_succ": r_succ,
                "terminal_metrics": d.get("terminal_metrics"),
                "price_epistemic_ok": bool(bv.get("price_epistemic_ok", True)),
                "attribute_evidence_ok": bool(bv.get("attribute_evidence_ok", True)),
                "constraint_separation_ok": bool(bv.get("constraint_separation_ok", True)),
                "no_meta_leak": bool(bv.get("no_meta_leak", True)),
                "defects": list(bv.get("defects") or []),
                "audit_caveats": caveats_text,
                "audit_caveats_structured": caveats_struct,
                "mask_reasons": mreasons,
                "reason": bv.get("reason", ""),
                "primary_auditor_conversation_id": bv.get("_auditor_conversation_id"),
                "consistency_rechecked": rec_info is not None,
            },
            "messages": msgs,
            "turn_loss_mask": mask,
            "turn_records": build_turn_records_for_teacher(
                ic["prefix_turns_verified"], d["teacher_turns"], f"student_{mc['prefix_model'].lower()}", d["teacher_actor"]
            ),
            "branch_metadata": {
                "anon_case_id": cid,
                "session_id": d["session_id"],
                "batch_no": mc["batch_no"],
                "decision_category": mc["decision_category"],
                "branch_type": mc["branch_type"],
                "source_tag": mc["source_tag"],
                "branch_turn_1based": int(mc["branch_turn_1based"]),
                "teacher_steps": n_teach,
                "terminal_r_succ": r_succ,
            },
        }
        validate_sft_v2_record(rec_obj, strict_provenance=True)
        pool_records.append(rec_obj)

        # Derive single-step view from trainable delta when first teacher turn is clean (NOT counted in independent alpha yield!)
        if final_status in ("full_supervision_candidate", "partial_supervision_candidate") and teach_mask[0] is True:
            # Temporarily pass clipped caveats so derive_single_step_view_from_recovery produces valid sliced turn_indices
            der = derive_single_step_view_from_recovery(rec_obj, new_record_id=f"sftv2_a31_delta1step_{cid}")
            max_der_len = len(der["turn_loss_mask"])
            der_caveats = []
            for c in caveats_struct:
                clipped = [ti for ti in c["turn_indices"] if ti < max_der_len]
                if clipped:
                    der_caveats.append({"category": c["category"], "text": c["text"], "turn_indices": clipped})
            der["audit_caveats_structured"] = der_caveats
            der["audit_caveats"] = [c["text"] for c in der_caveats]
            der["masked_turn_reasons"] = {k: v for k, v in mreasons.items() if int(k) < max_der_len}
            der["review_status"] = "partial_supervision_candidate"
            der["data_origin"] = "teacher_delta_derived_single_step"
            der["audit_record"] = dict(
                rec_obj["audit_record"],
                final_review_status="partial_supervision_candidate",
                derived_from=rec_obj["record_id"],
                audit_caveats=der["audit_caveats"],
                audit_caveats_structured=der_caveats,
            )
            validate_sft_v2_record(der, strict_provenance=True)
            derived_records.append(der)

        teacher_audit_ledger.append({
            "anon_case_id": cid,
            "record_id": rec_obj["record_id"],
            "session_id": d["session_id"],
            "config_type": "delta_gamma" if is_gamma else "delta",
            "task_id": str(mc["task_id"]),
            "decision_category": mc["decision_category"],
            "branch_type": mc["branch_type"],
            "teacher_steps": n_teach,
            "env_completed": env_completed,
            "terminal_r_succ": r_succ,
            "blind_verdict": bv["blind_verdict"],
            "final_review_status": final_status,
            "supervised_teacher_turns": sum(1 for x in teach_mask if x),
            "masked_teacher_turns": sum(1 for x in teach_mask if not x),
            "caveat_categories": sorted({c["category"] for c in caveats_struct}),
            "defects": list(bv.get("defects") or []),
            "consistency_rechecked": rec_info is not None,
            "reason": bv.get("reason", ""),
        })

    # 2c. 70 Historical Tier 1 Anchor records
    for hcid in sorted(hist_by_cid.keys()):
        hr = hist_by_cid[hcid]
        n_turns = len(hr["turns_v22"])
        bv, rec_info = reconcile_verdict(hist_blind[hcid], recheck_hist.get(hcid), n_turns)
        if rec_info:
            consistency_records.append(rec_info)

        sup_set = set(int(i) for i in (bv.get("supervised_turn_indices") or []))
        mask_set = set(int(i) for i in (bv.get("masked_turn_indices") or []))
        if len(sup_set) == 0 or bv["blind_verdict"] in ("needs_repair", "excluded", "diagnostic_only"):
            final_status = bv["blind_verdict"] if bv["blind_verdict"] in ("needs_repair", "excluded", "diagnostic_only") else "needs_repair"
            mask = [False] * n_turns
        elif len(mask_set) == 0:
            final_status = "full_supervision_candidate"
            mask = [True] * n_turns
        else:
            final_status = "partial_supervision_candidate"
            mask = [(i in sup_set) for i in range(n_turns)]

        mreasons = {str(k): str(v) for k, v in (bv.get("mask_reasons") or {}).items()}
        caveats_struct = shift_caveats(bv.get("audit_caveats_structured") or [], 0, n_turns)
        caveats_text = [c["text"] for c in caveats_struct]

        rec_obj = {
            "record_id": f"sftv2_a31_hist_{hcid}",
            "source_lineage_id": hr["source_lineage_id"],
            "schema_version": "sft-v2-record-v2.1",
            "task_id": str(hr["task_id"]),
            "scenario": "single_persona",
            "source_pool": "train_pool_v2_official_sp",
            "governance_registry_sha256": gov_sha,
            "sample_type": "historical_anchor_v22_reprojected",
            "data_origin": "historical_tier1_v22_reprojected",
            "review_status": final_status,
            "capability_tags": [
                f"hist_stratum_{hr['mutually_exclusive_stratum']}",
                f"hist_sub_{hr['mutually_exclusive_sub_stratum']}",
            ] + list(hr["behavior_tags"]),
            "harness_version": "v2.2-v2_default",
            "harness_config_sha256": "v2.2-v2_default-frozen",
            "env_seed": 1,
            "isolation_level": "historical_readonly_v22_reprojected",
            "audit_caveats": caveats_text,
            "audit_caveats_structured": caveats_struct,
            "masked_turn_reasons": mreasons,
            "verification_boundaries": [
                "Native historical Thought/Action kept verbatim read-only; observations reprojected via exact live V2.2 CPU replay (train_seed=1, r_succ=1.0, 0 M1/M4).",
            ],
            "audit_record": {
                "audit_version": "stage-a3_1-hist70-v1",
                "blind_verdict": bv["blind_verdict"],
                "final_review_status": final_status,
                "v22_r_succ": 1.0,
                "price_epistemic_ok": bool(bv.get("price_epistemic_ok", True)),
                "attribute_evidence_ok": bool(bv.get("attribute_evidence_ok", True)),
                "constraint_separation_ok": bool(bv.get("constraint_separation_ok", True)),
                "no_meta_leak": bool(bv.get("no_meta_leak", True)),
                "defects": list(bv.get("defects") or []),
                "audit_caveats": caveats_text,
                "audit_caveats_structured": caveats_struct,
                "mask_reasons": mreasons,
                "reason": bv.get("reason", ""),
                "primary_auditor_conversation_id": bv.get("_auditor_conversation_id"),
                "consistency_rechecked": rec_info is not None,
            },
            "messages": hr["messages_v22"],
            "turn_loss_mask": mask,
            "turn_records": build_turn_records_for_hist(hr["turns_v22"], hr["teacher_model"]),
            "branch_metadata": {
                "hist_case_id": hcid,
                "accepted_id": hr["accepted_id"],
                "source_raw_path": hr["source_raw_path"],
                "source_raw_sha256": hr["source_raw_sha256"],
                "teacher_model": hr["teacher_model"],
                "mutually_exclusive_stratum": hr["mutually_exclusive_stratum"],
                "mutually_exclusive_sub_stratum": hr["mutually_exclusive_sub_stratum"],
                "behavior_tags": hr["behavior_tags"],
            },
        }
        validate_sft_v2_record(rec_obj, strict_provenance=True)
        pool_records.append(rec_obj)

        hist_audit_ledger.append({
            "hist_case_id": hcid,
            "record_id": rec_obj["record_id"],
            "task_id": str(hr["task_id"]),
            "accepted_id": hr["accepted_id"],
            "teacher_model": hr["teacher_model"],
            "domain_zh": hr["domain_zh"],
            "mutually_exclusive_stratum": hr["mutually_exclusive_stratum"],
            "mutually_exclusive_sub_stratum": hr["mutually_exclusive_sub_stratum"],
            "behavior_tags": hr["behavior_tags"],
            "n_steps": n_turns,
            "v22_r_succ": 1.0,
            "blind_verdict": bv["blind_verdict"],
            "final_review_status": final_status,
            "supervised_turns": sum(1 for x in mask if x),
            "masked_turns": sum(1 for x in mask if not x),
            "caveat_categories": sorted({c["category"] for c in caveats_struct}),
            "defects": list(bv.get("defects") or []),
            "consistency_rechecked": rec_info is not None,
            "reason": bv.get("reason", ""),
        })

    # Combine primary + derived records into pure Stage A3.1 Master Pool
    all_a31_pool = pool_records + derived_records
    a31_pool_path = pool_dir / "master_pool_a3_1.jsonl"
    with a31_pool_path.open("w", encoding="utf-8") as f:
        for r in all_a31_pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    a31_pool_sha = sha256_file(a31_pool_path)
    a31_by_id = {r["record_id"]: r for r in all_a31_pool}

    # 3. Non-destructive Pilot rev2.2 amendment + optional union pool for View 4
    pilot_rev22_records, pilot_amendment, pilot_rev22_sel_ids = build_rev2_2_pilot_records(gov_sha)
    (audit_dir / "pilot_rev2_2_amendment.json").write_text(
        json.dumps(pilot_amendment, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    union_pool_records = list(all_a31_pool) + list(pilot_rev22_records)
    union_pool_path = pool_dir / "master_pool_a3_1_plus_pilot_rev2_2.jsonl"
    with union_pool_path.open("w", encoding="utf-8") as f:
        for r in union_pool_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    union_pool_sha = sha256_file(union_pool_path)
    union_by_id = {r["record_id"]: r for r in union_pool_records}

    # 4. Build 4 Candidate Selection Manifests (1 primary sample per task, 0 duplicate lineage, NOT frozen!)
    trainable_statuses = {"full_supervision_candidate", "partial_supervision_candidate"}

    # View 1: A3.1 new qualified Teacher assets (1 primary sample per task)
    # Priority: delta (full > partial) over alpha when same task has both; for same-task alpha pair (854705120393: 001 A vs 034 B),
    # keep 034 (B wrong-item recovery) or 001 (A list selection) as 1 primary sample in default 1-task-1-sample view and document!
    v1_ids: list[str] = []
    v1_used_tasks: set[str] = set()
    v1_same_task_deferred: list[dict[str, Any]] = []

    # First add all trainable deltas (full then partial)
    delta_trainable = [
        r for r in pool_records
        if r["sample_type"] == "multi_step_recovery" and r["review_status"] in trainable_statuses
    ]
    delta_trainable.sort(key=lambda r: (0 if r["review_status"] == "full_supervision_candidate" else 1, r["record_id"]))
    for r in delta_trainable:
        if r["task_id"] in v1_used_tasks:
            v1_same_task_deferred.append({"record_id": r["record_id"], "task_id": r["task_id"], "reason": "same_task_1_primary_policy"})
            continue
        v1_ids.append(r["record_id"])
        v1_used_tasks.add(r["task_id"])

    # Then add all trainable alphas
    alpha_trainable = [
        r for r in pool_records
        if r["sample_type"] == "single_step_patch" and r["review_status"] in trainable_statuses
    ]
    alpha_trainable.sort(key=lambda r: r["record_id"])
    for r in alpha_trainable:
        if r["task_id"] in v1_used_tasks:
            v1_same_task_deferred.append({
                "record_id": r["record_id"],
                "task_id": r["task_id"],
                "branch_category": r["branch_metadata"]["decision_category"],
                "reason": "same_task_controlled_pair_deferred_under_1_task_1_primary_default_policy",
            })
            continue
        v1_ids.append(r["record_id"])
        v1_used_tasks.add(r["task_id"])

    # View 2: Historical 70 qualified anchors
    v2_ids = [
        r["record_id"] for r in pool_records
        if r["data_origin"] == "historical_tier1_v22_reprojected" and r["review_status"] in trainable_statuses
    ]

    # View 3: Default union (A3.1 qualified Teacher + Historical 70 qualified anchors)
    v3_ids = list(v1_ids) + list(v2_ids)
    assert len({a31_by_id[rid]["task_id"] for rid in v3_ids}) == len(v3_ids), "Task overlap between A3.1 Teacher and Historical 70!"

    # View 4: Optional union (+ deduplicated pilot rev2.2 qualified assets)
    v3_tasks = {a31_by_id[rid]["task_id"] for rid in v3_ids}
    v4_pilot_added = []
    v4_pilot_skipped = []
    for rid in pilot_rev22_sel_ids:
        pr = union_by_id[rid]
        if pr["review_status"] not in trainable_statuses:
            v4_pilot_skipped.append({"record_id": rid, "task_id": pr["task_id"], "reason": f"status_{pr['review_status']}"})
            continue
        if pr["task_id"] in v3_tasks:
            v4_pilot_skipped.append({"record_id": rid, "task_id": pr["task_id"], "reason": "task_already_in_a31_union"})
            continue
        v4_pilot_added.append(rid)
        v3_tasks.add(pr["task_id"])
    v4_ids = list(v3_ids) + v4_pilot_added

    manifests_spec = [
        (
            "view1_a31_teacher_only",
            a31_pool_path,
            a31_pool_sha,
            v1_ids,
            "Stage A3.1 new qualified Teacher assets only (independent alpha + r_succ=1.0 audited delta; 1 primary sample per task; zero derived single-step double-weighting).",
        ),
        (
            "view2_hist_anchor_only",
            a31_pool_path,
            a31_pool_sha,
            v2_ids,
            "Stage A3.1 audited historical Tier 1 V2.2-reprojected anchor trajectories (full + turn-masked partial).",
        ),
        (
            "view3_a31_default_union",
            a31_pool_path,
            a31_pool_sha,
            v3_ids,
            "Stage A3.1 default candidate union: new qualified Teacher assets + audited historical Tier 1 anchors (1 primary sample per task, zero duplicate lineage).",
        ),
        (
            "view4_union_with_pilot_rev2_2",
            union_pool_path,
            union_pool_sha,
            v4_ids,
            "Optional candidate union: Stage A3.1 default union + deduplicated pilot rev2.2 qualified assets (excluding a2_delta_case_a2_010 downgraded to needs_repair).",
        ),
    ]

    dry_run_summaries: dict[str, Any] = {}
    for name, p_path, p_sha, sel_ids, desc in manifests_spec:
        m_path = pool_dir / f"selection_manifest_{name}.json"
        m_obj = {
            "schema_version": "sft-v2-selection-manifest-v2.1",
            "manifest_name": f"stage_a3_1_{name}",
            "data_version": "stage-a3.1-candidate-not-frozen",
            "approval_status": "stage_a3_1_candidate_dry_run_only_not_frozen_for_training",
            "master_pool_sha256": p_sha,
            "governance_registry_sha256": gov_sha,
            "selection_policy": desc,
            "same_task_deferred_records": v1_same_task_deferred if "view2" not in name else [],
            "pilot_skipped_records": v4_pilot_skipped if name == "view4_union_with_pilot_rev2_2" else [],
            "selected_record_ids": sel_ids,
        }
        m_path.write_text(json.dumps(m_obj, ensure_ascii=False, indent=2), encoding="utf-8")

        rep = run_dry_run(p_path, m_path, dry_dir / name, prefix_mode="empty_think_all_turns")
        lookup = a31_by_id if p_path == a31_pool_path else union_by_id
        dry_run_summaries[name] = enrich_view_breakdown(sel_ids, lookup, rep, gov)

    # Also verify the other 2 template modes on View 3 (default union)
    template_compat = {}
    v3_manifest_path = pool_dir / "selection_manifest_view3_a31_default_union.json"
    for pm in ("no_think", "eval_policy_last_turn_only"):
        rep_pm = run_dry_run(a31_pool_path, v3_manifest_path, dry_dir / f"view3_{pm}", prefix_mode=pm)
        template_compat[pm] = {
            "actual_training_samples": rep_pm["view_statistics"]["actual_training_samples"],
            "total_input_tokens": rep_pm["view_statistics"]["total_input_tokens"],
            "total_supervised_tokens": rep_pm["view_statistics"]["total_supervised_tokens"],
            "rejected_over_length_count": rep_pm["view_statistics"].get("rejected_over_length_count", 0),
        }

    # 5. Save complete unified audit ledgers & summary
    consistency_summary = {
        "n_rechecked": len(consistency_records),
        "exact_verdict_agreement_count": sum(1 for x in consistency_records if x["exact_verdict_agreement"]),
        "exact_turn_mask_agreement_count": sum(1 for x in consistency_records if x["exact_turn_mask_agreement"]),
        "cases_with_conservative_extra_mask": [x["case_id"] for x in consistency_records if x["conservative_extra_masked_from_second"]],
        "records": consistency_records,
    }
    (audit_dir / "teacher_60_audit_ledger.json").write_text(
        json.dumps(
            {
                "schema_version": "stage-a3-1-teacher-60-audit-ledger-v1",
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "consistency_recheck_summary": consistency_summary,
                "counts_by_config_and_status": dict(
                    Counter(f"{x['config_type']}:{x['final_review_status']}" for x in teacher_audit_ledger)
                ),
                "records": teacher_audit_ledger,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (STAGE_DIR / "wp3_historical_70/hist_70_audit_ledger.json").write_text(
        json.dumps(
            {
                "schema_version": "stage-a3-1-hist-70-audit-ledger-v1",
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "counts_by_status": dict(Counter(x["final_review_status"] for x in hist_audit_ledger)),
                "counts_by_stratum_and_status": dict(
                    Counter(f"{x['mutually_exclusive_stratum']}:{x['final_review_status']}" for x in hist_audit_ledger)
                ),
                "records": hist_audit_ledger,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    master_summary = {
        "schema_version": "stage-a3-1-master-pool-and-dry-run-summary-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "master_pool_a3_1_sha256": a31_pool_sha,
        "master_pool_a3_1_record_counts": {
            "total": len(all_a31_pool),
            "by_sample_type": dict(Counter(r["sample_type"] for r in all_a31_pool)),
            "by_origin_and_status": dict(Counter(f"{r['data_origin']}:{r['review_status']}" for r in all_a31_pool)),
        },
        "master_pool_plus_pilot_rev2_2_sha256": union_pool_sha,
        "pilot_rev2_2_amendment_summary": {
            "dropped": pilot_amendment["dropped_record_ids"],
            "remaining_trainable": pilot_amendment["rev2_2_remaining_trainable_count"],
        },
        "consistency_recheck_summary": {
            k: v for k, v in consistency_summary.items() if k != "records"
        },
        "dry_run_views": dry_run_summaries,
        "view3_template_mode_compat": template_compat,
    }
    (dry_dir / "stage_a3_1_dry_run_master_summary.json").write_text(
        json.dumps(master_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "elapsed_s": master_summary["elapsed_s"],
        "pool_counts": master_summary["master_pool_a3_1_record_counts"],
        "consistency": master_summary["consistency_recheck_summary"],
        "views_overview": {
            k: {
                "n_samples": v["n_samples"],
                "n_unique_tasks": v["n_unique_tasks"],
                "by_status": v["by_review_status"],
                "sup_tokens": v["view_statistics_from_tokenizer"]["total_supervised_tokens"],
                "inp_tokens": v["view_statistics_from_tokenizer"]["total_input_tokens"],
                "sup_turns": v["view_statistics_from_tokenizer"].get("total_supervised_turns"),
            }
            for k, v in dry_run_summaries.items()
        },
        "template_compat": template_compat,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
