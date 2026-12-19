#!/usr/bin/env python3
"""Reproducible CPU evidence & funnel calculator for Phase II Stage A3.2 & A4b Research Design.

Strictly read-only over all Phase I / Phase II native assets. Generates:
  experiments/phase2/stage_a3_2_a4b_design/design_evidence_and_funnel_tables.json
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
WS_ROOT = REPO_ROOT.parent
OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a3_2_a4b_design"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Governance registry & remaining unprobed clean SP pool
    with gzip.open(REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz", "rt", encoding="utf-8") as fh:
        reg = {row["task_id"]: row for row in csv.DictReader(fh)}

    a1_48 = json.loads((REPO_ROOT / "experiments/phase2/stage_a1/wp4_student_probe/wp4_probe_manifest_48.json").read_text(encoding="utf-8"))
    a1_tids = {str(x["task_id"]) for x in (a1_48["tasks"] if isinstance(a1_48, dict) and "tasks" in a1_48 else a1_48)}
    b120 = json.loads((REPO_ROOT / "experiments/phase2/stage_a3_1_prep/wp2_manifests/batch1_manifest_120.json").read_text(encoding="utf-8"))
    r30 = json.loads((REPO_ROOT / "experiments/phase2/stage_a3_1_prep/wp2_manifests/reserve_manifest_30.json").read_text(encoding="utf-8"))
    prep150_tids = {str(x["task_id"]) for x in (b120.get("tasks", b120) if isinstance(b120, dict) else b120)} | {
        str(x["task_id"]) for x in (r30.get("tasks", r30) if isinstance(r30, dict) else r30)
    }

    mp_plus = read_jsonl(REPO_ROOT / "experiments/phase2/stage_a3_1/sft_v2_master_pool/master_pool_a3_1_plus_pilot_rev2_2.jsonl")
    mp_tids = {str(r["task_id"]) for r in mp_plus}
    probed_tids = a1_tids | prep150_tids
    used_clusters = {reg[t]["title_cluster_id"] for t in (probed_tids | mp_tids) if t in reg and reg[t].get("title_cluster_id")}

    sp_pool = [r for r in reg.values() if r["governance_role"] == "train_pool_v2_official_sp" and r["role_status"] == "available_train_pool"]
    unprobed_clean = []
    for r in sp_pool:
        tid = r["task_id"]
        if tid in probed_tids or tid in mp_tids:
            continue
        if r.get("title_cluster_id") and r["title_cluster_id"] in used_clusters:
            continue
        if r.get("v1_structurally_clean") != "True":
            continue
        if "underspecified" in str(r.get("quality_flags") or ""):
            continue
        unprobed_clean.append(r)

    pool_strata = Counter()
    for r in unprobed_clean:
        sp = r["sft_pool"]
        opt = "multi_opt" if r["is_multi_opt"] == "True" else "single_opt"
        att = int(r["n_teacher_sp_attempts"] or 0)
        if sp == "teacher_failed_598":
            band = "le5" if att <= 5 else "gt5"
            pool_strata[f"{sp}_{band}_{opt}"] += 1
        else:
            pool_strata[f"{sp}_{opt}"] += 1

    # 2. View3-A4a-rev1 supervised action & token role audit
    mp_rev1 = {r["record_id"]: r for r in read_jsonl(REPO_ROOT / "experiments/phase2/stage_a4a/data/master_pool_a4a_rev1.jsonl")}
    sel_rev1 = json.loads((REPO_ROOT / "experiments/phase2/stage_a4a/data/selection_manifest_view3_a4a_rev1.json").read_text(encoding="utf-8"))
    nll = json.loads((REPO_ROOT / "experiments/phase2/stage_a4a/training/diagnostic_nll_report.json").read_text(encoding="utf-8"))

    act_detail_counts = Counter()
    for rid in sel_rev1["selected_record_ids"]:
        r = mp_rev1[rid]
        asst_turns = []
        last_u = ""
        for m in r["messages"]:
            if m["role"] == "user":
                last_u = m["content"]
            elif m["role"] == "assistant":
                asst_turns.append((last_u, m["content"]))
        for idx, ((u_obs, a_txt), keep) in enumerate(zip(asst_turns, r["turn_loss_mask"])):
            if not keep:
                continue
            mm = re.search(r"Action:\s*(search|click)\[(.*)\]\s*$", a_txt.strip(), re.I | re.S)
            if not mm:
                act_detail_counts["other"] += 1
                continue
            k, arg = mm.group(1).lower(), mm.group(2).strip()
            low = arg.lower()
            prev_act = ""
            if idx > 0:
                pm = re.search(r"Action:\s*(search|click)\[(.*)\]\s*$", asst_turns[idx - 1][1].strip(), re.I | re.S)
                if pm:
                    prev_act = f"{pm.group(1).lower()}[{pm.group(2).strip().lower()}]"
            if k == "search":
                act_detail_counts["search_initial" if idx == 0 else "search_rewrite"] += 1
            elif low == "buy now":
                act_detail_counts["click_buy_now"] += 1
            elif low == "< prev":
                if prev_act in ("click[features]", "click[description]", "click[reviews]"):
                    act_detail_counts["click_prev_from_subpage"] += 1
                else:
                    act_detail_counts["click_prev_exit_item_to_list"] += 1
            elif low == "back to search":
                act_detail_counts["click_back_to_search"] += 1
            elif low in ("features", "description", "reviews"):
                act_detail_counts[f"click_subpage_{low}"] += 1
            elif low in ("next >", "< prev page"):
                act_detail_counts["click_pagination"] += 1
            elif re.fullmatch(r"\d{8,16}", low):
                parts = [p.strip() for p in u_obs.split("[SEP]")]
                page_asins = [p for p in parts if re.fullmatch(r"\d{8,16}", p)]
                rk = (page_asins.index(low) + 1) if low in page_asins else 0
                act_detail_counts["click_asin_rank1" if rk == 1 else "click_asin_rank_ge2"] += 1
            else:
                act_detail_counts["click_option"] += 1

    # 3. Per-bucket conditional Action vs Thought NLL summary
    def summarize_nll_pair(pre_k: str, post_k: str) -> dict[str, Any]:
        pre_m = {x["record_id"]: x for x in nll[pre_k]["per_record"]}
        post_m = {x["record_id"]: x for x in nll[post_k]["per_record"]}
        out = {"by_capability": {}, "by_origin": {}}
        for field, out_k in [("cap_bucket", "by_capability"), ("data_origin", "by_origin")]:
            grp: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
            for rid, pr in pre_m.items():
                grp[pr[field]].append((pr, post_m[rid]))
            for gk, pairs in sorted(grp.items()):
                n = len(pairs)
                pa = sum(p["action_mean_nll"] for p, _ in pairs) / n
                qa = sum(q["action_mean_nll"] for _, q in pairs) / n
                pt = sum(p["thought_mean_nll"] for p, _ in pairs) / n
                qt = sum(q["thought_mean_nll"] for _, q in pairs) / n
                out[out_k][gk] = {
                    "n_records": n,
                    "action_nll_pre": round(pa, 4),
                    "action_nll_post": round(qa, 4),
                    "action_nll_delta": round(qa - pa, 4),
                    "action_records_improved": sum(1 for p, q in pairs if q["action_mean_nll"] < p["action_mean_nll"]),
                    "thought_nll_pre": round(pt, 4),
                    "thought_nll_post": round(qt, 4),
                    "thought_nll_delta": round(qt - pt, 4),
                }
        return out

    # 4. Empirical A3.1-Prep E1 failure rates by stratum (for exact A3.2 rollout funnel)
    eps150 = []
    for sub in ("e1-sft-batch1-120-v2_2", "e1-sft-reserve-30-v2_2"):
        eps150.extend(read_jsonl(WS_ROOT / f"phase2-stage-a3_1-prep-runs/{sub}/episodes.jsonl"))

    emp_strata = defaultdict(Counter)
    for ep in eps150:
        tid = str(ep["task_id"])
        r = reg[tid]
        sp = r["sft_pool"]
        opt = "multi_opt" if r["is_multi_opt"] == "True" else "single_opt"
        succ = ep["reward_metrics"]["r_succ"] >= 1.0
        acts = [str(a).lower() for a in (ep.get("actions") or [])]
        asin_clicks = [a for a in acts if a.startswith("click[") and a[6:-1].isdigit()]
        reached = f"click[{tid}]" in asin_clicks
        if succ:
            outcome = "success"
        elif not reached or (asin_clicks and asin_clicks[-1] != f"click[{tid}]"):
            outcome = "wrong_item_ABG"
        else:
            outcome = "right_item_C"
        emp_strata[f"{sp}_{opt}"][outcome] += 1

    # 5. Primary Recommended A3.2 Production Funnel & A4b Training Token Projections
    # Measured post-revision token densities in View3-A4a-rev1:
    #   teacher_alpha: 18 records, 18 turns, 4,141 tokens -> 1.00 turn/rec, 230.06 tok/rec (Thought ~89%, Action ~10%, EOS ~0.4%)
    #   teacher_delta: 23 records, 93 turns, 11,903 tokens -> 4.04 turns/rec, 517.52 tok/rec
    #   teacher_delta_gamma: 8 records, 49 turns, 5,464 tokens -> 6.125 turns/rec, 683.00 tok/rec (post anti-subpage: ~5.2 turns/rec, ~580 tok/rec)
    #   historical_tier1: 70 records, 324 turns, 21,713 tokens -> 4.63 turns/rec, 310.19 tok/rec (multi_product_backtrack ~6.2 turns, ~430 tok/rec)
    recommended_rollout_plan = {
        "student_model": "qwen3-8b-e1-mlx-q8 (Phase I frozen E1 MLX 8-bit, K=1, V2.2 Harness, env_seed=1)",
        "primary_batch_tasks": 360,
        "reserve_batch_tasks": 90,
        "max_authorized_rollout_tasks": 450,
        "primary_batch_stratification": {
            "teacher_failed_598_le5_single_opt": {"planned_tasks": 160, "available_unprobed_clean": pool_strata["teacher_failed_598_le5_single_opt"], "emp_abg_rate": 0.444, "emp_c_rate": 0.167, "expected_abg_raw": 71.0, "expected_c_raw": 26.7},
            "teacher_failed_598_le5_multi_opt": {"planned_tasks": 50, "available_unprobed_clean": pool_strata["teacher_failed_598_le5_multi_opt"], "emp_abg_rate": 0.318, "emp_c_rate": 0.455, "expected_abg_raw": 15.9, "expected_c_raw": 22.8},
            "reserve_52_and_gate_rejected_clean": {"planned_tasks": 20, "available_unprobed_clean": pool_strata["reserve_52_single_opt"] + pool_strata["reserve_52_multi_opt"] + pool_strata["gate_rejected_14_single_opt"] + pool_strata["gate_rejected_14_multi_opt"], "emp_abg_rate": 0.250, "emp_c_rate": 0.083, "expected_abg_raw": 5.0, "expected_c_raw": 1.7},
            "frozen_sft_2659_single_opt_retrieval_mid_hard_priority": {"planned_tasks": 110, "available_unprobed_clean": pool_strata["frozen_sft_2659_single_opt"], "emp_abg_rate": 0.280, "emp_c_rate": 0.030, "expected_abg_raw": 30.8, "expected_c_raw": 3.3},
            "frozen_sft_2659_multi_opt": {"planned_tasks": 20, "available_unprobed_clean": pool_strata["frozen_sft_2659_multi_opt"], "emp_abg_rate": 0.150, "emp_c_rate": 0.300, "expected_abg_raw": 3.0, "expected_c_raw": 6.0},
        },
        "expected_primary_360_outcomes": {
            "raw_wrong_item_ABG_failed_tasks": 126,
            "raw_right_item_C_failed_tasks": 60,
            "total_raw_failed_tasks": 186,
            "expected_success_tasks": 174,
            "plus_existing_a31_clean_backup_reserves": {"A": 1, "G": 3, "C": 4, "total": 8},
            "clean_forkable_rate_assumption": 0.78,
            "expected_clean_forkable_ABG_from_primary_360_plus_4_ABG_reserves": round(126 * 0.78 + 4, 1),
            "if_reserve_90_triggered_additional_clean_ABG": round(90 * 0.38 * 0.78, 1),
            "total_clean_forkable_ABG_with_reserve_450": round(126 * 0.78 + 4 + 90 * 0.38 * 0.78, 1),
            "expected_clean_forkable_C_from_primary_360_plus_4_C_reserves": round(60 * 0.78 + 4, 1),
        },
        "local_mlx_rollout_cost_estimate": {
            "throughput_traj_per_hour_measured_a31_prep": 177.0,
            "sec_per_traj_measured_a31_prep": 20.34,
            "primary_360_wall_hours": round(360 * 20.34 / 3600, 2),
            "with_reserve_450_wall_hours": round(450 * 20.34 / 3600, 2),
        },
    }

    #Note: Look at expected_clean_forkable_ABG: 126 * 0.78 + 4 = 102.3 from Primary-360, and 129.0 with Reserve-90 (450 total)!
    # Let's make sure our Primary Teacher Attempt target fits comfortably inside Primary-360 + Reserve-90 WITHOUT needing any shortfall!
    # Look: 102–129 clean unique ABG tasks + 50 clean unique C tasks!
    # So if we target 116 clean unique ABG attempts (60 B + 34 A + 22 G) + 14 C attempts = 130 total unique Teacher attempts -> ~102 effective new Teacher records:
    #   - Primary-360 + Reserve-90 (450 tasks, 2.54h local MLX) yields ~129 clean unique ABG tasks (>= 116 needed, with +13 task safety margin!) and ~51 clean C tasks (>= 14 needed)!
    a32_teacher_funnel = {
        "strict_one_task_one_attempt": True,
        "buckets": {
            "B_item_verification_recovery": {
                "delta_attempts": 52,
                "alpha_attempts": 8,
                "total_attempts": 60,
                "assumed_pass_rate_delta": 0.654,
                "assumed_pass_rate_alpha": 0.875,
                "expected_effective_delta": 34,
                "expected_effective_alpha": 7,
                "expected_effective_total": 41,
                "expected_supervised_turns": 34 * 4 + 7 * 1,
                "expected_supervised_tokens": 34 * 485 + 7 * 220,
            },
            "A_list_selection": {
                "delta_attempts": 10,
                "alpha_attempts": 24,
                "total_attempts": 34,
                "assumed_pass_rate_delta": 0.80,
                "assumed_pass_rate_alpha": 0.917,
                "expected_effective_delta": 8,
                "expected_effective_alpha": 22,
                "expected_effective_total": 30,
                "expected_supervised_turns": 8 * 4 + 22 * 1,
                "expected_supervised_tokens": 8 * 470 + 22 * 230,
            },
            "G_query_rewrite_gamma": {
                "delta_attempts": 22,
                "alpha_attempts": 0,
                "total_attempts": 22,
                "assumed_pass_rate_delta": 0.773,
                "assumed_pass_rate_alpha": None,
                "expected_effective_delta": 17,
                "expected_effective_alpha": 0,
                "expected_effective_total": 17,
                "expected_supervised_turns": 17 * 5,
                "expected_supervised_tokens": 17 * 560,
            },
            "C_pre_purchase_and_control": {
                "delta_attempts": 5,
                "alpha_attempts": 9,
                "total_attempts": 14,
                "assumed_pass_rate_delta": 1.00,
                "assumed_pass_rate_alpha": 0.889,
                "expected_effective_delta": 5,
                "expected_effective_alpha": 8,
                "expected_effective_total": 13,
                "expected_supervised_turns": 5 * 3 + 8 * 1,
                "expected_supervised_tokens": 5 * 380 + 8 * 225,
            },
        },
        "scarce_historical_tier1_supplement": {
            "description": "Blind-audit 20 additional non-overlapping mechanical Tier-1 trajectories: 15 from tier1_multi_product_backtrack (out of 61) + 5 from tier1_clean_straight rank>=2 decisive buys",
            "candidates_audited": 20,
            "expected_effective_records": 20,
            "expected_supervised_turns": 15 * 6 + 5 * 4,
            "expected_supervised_tokens": 15 * 420 + 5 * 270,
        },
    }

    tot_att = sum(b["total_attempts"] for b in a32_teacher_funnel["buckets"].values())
    tot_eff_t = sum(b["expected_effective_total"] for b in a32_teacher_funnel["buckets"].values())
    tot_turns_t = sum(b["expected_supervised_turns"] for b in a32_teacher_funnel["buckets"].values())
    tot_toks_t = sum(b["expected_supervised_tokens"] for b in a32_teacher_funnel["buckets"].values())
    hist_sup = a32_teacher_funnel["scarce_historical_tier1_supplement"]

    combined_view_a4b_primary = {
        "existing_a4a_teacher_records": 49,
        "existing_a4a_teacher_turns": 160,
        "existing_a4a_teacher_tokens": 21508,
        "new_a32_teacher_records": tot_eff_t,
        "new_a32_teacher_turns": tot_turns_t,
        "new_a32_teacher_tokens": tot_toks_t,
        "existing_a4a_hist_records": 70,
        "existing_a4a_hist_turns": 324,
        "existing_a4a_hist_tokens": 21713,
        "new_a32_scarce_hist_records": hist_sup["expected_effective_records"],
        "new_a32_scarce_hist_turns": hist_sup["expected_supervised_turns"],
        "new_a32_scarce_hist_tokens": hist_sup["expected_supervised_tokens"],
    }
    total_records = 49 + tot_eff_t + 70 + hist_sup["expected_effective_records"]
    total_turns = 160 + tot_turns_t + 324 + hist_sup["expected_supervised_turns"]
    total_tokens = 21508 + tot_toks_t + 21713 + hist_sup["expected_supervised_tokens"]
    total_hist_tokens = 21713 + hist_sup["expected_supervised_tokens"]
    eos_tok = total_turns
    act_tok = round(total_tokens * 0.151)
    th_tok = total_tokens - act_tok - eos_tok
    combined_view_a4b_primary.update({
        "merged_unique_tasks": total_records,
        "merged_total_trajectories": total_records,
        "merged_supervised_turns": total_turns,
        "merged_supervised_tokens": total_tokens,
        "expected_thought_tokens": th_tok,
        "expected_action_tokens": act_tok,
        "expected_eos_tokens": eos_tok,
        "historical_anchor_token_share_pct": round(100.0 * total_hist_tokens / total_tokens, 2),
        "new_plus_existing_teacher_token_share_pct": round(100.0 * (total_tokens - total_hist_tokens) / total_tokens, 2),
        "optimizer_steps_at_eff_bs_8_per_epoch": math.ceil(total_records / 8),
        "optimizer_steps_3_epochs_eff_bs_8": 3 * math.ceil(total_records / 8),
        "optimizer_steps_2_epochs_eff_bs_8": 2 * math.ceil(total_records / 8),
    })

    payload = {
        "schema_version": "stage-a3_2-a4b-design-evidence-v1",
        "unprobed_clean_sp_pool_total": len(unprobed_clean),
        "unprobed_clean_sp_pool_by_stratum": dict(sorted(pool_strata.items())),
        "view3_a4a_rev1_supervised_action_audit_484_turns": dict(act_detail_counts.most_common()),
        "a4a_nll_per_record_conditional_breakdown": {
            "source_colab_session": "a4a-train-l4-v8 (final_adapter_sha256=8acf615b...)",
            "view3_a4a_rev1": summarize_nll_pair("pre_train_e1_view3", "post_epoch2_final_view3"),
            "heldout_19_legal_train_side": summarize_nll_pair("pre_train_e1_heldout_train_side", "post_epoch2_final_heldout_train_side"),
        },
        "a31_prep_150_empirical_e1_failure_rates": {k: dict(v) for k, v in sorted(emp_strata.items())},
        "recommended_a32_rollout_plan": recommended_rollout_plan,
        "recommended_a32_teacher_funnel": {
            **a32_teacher_funnel,
            "total_teacher_attempts": tot_att,
            "total_expected_effective_new_teacher_records": tot_eff_t,
            "total_expected_new_teacher_turns": tot_turns_t,
            "total_expected_new_teacher_tokens": tot_toks_t,
        },
        "projected_view_a4b_primary": combined_view_a4b_primary,
    }

    out_path = OUT_DIR / "design_evidence_and_funnel_tables.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "unprobed_clean_sp_pool_total": len(unprobed_clean),
        "pool_strata": dict(sorted(pool_strata.items())),
        "total_teacher_attempts": tot_att,
        "total_expected_effective_new_teacher_records": tot_eff_t,
        "projected_view_a4b_primary": combined_view_a4b_primary,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
