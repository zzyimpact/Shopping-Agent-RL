#!/usr/bin/env python3
"""Phase II Stage A4c — WP-A4c.5 & WP-A4c.6 Complete 6-Model Schedule 1 Dose Calibration
Analysis (E1, A4a, M1-31, M2-30, M1-Final, M2-Final) on Dev-SP-256 v1.1 (full 256 + strict
same-MLX-backend manifest_index 0..201 subset).

Outputs under experiments/phase2/stage_a4c/eval_analysis/:
  - dose_calibration_6models_sched1_report.json
  - dev256_sched1_6models_paired.csv
  - typical_cases_6models_index.json
"""
from __future__ import annotations

import csv
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
WS_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts/phase2"))

from analysis.eval_v2_report import load_catalog_task_features
from stage_a4b_wp7_analyze_4models_paired import (
    bootstrap_ci,
    exact_mcnemar_p,
    load_run_behaviors,
    parse_action,
    parse_budget_from_instr,
    read_jsonl,
    summarize_behavior,
)

DEV_256_JSONL = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"
CATALOG_PATH = WS_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"
A4C_ANALYSIS_OUT = REPO_ROOT / "experiments/phase2/stage_a4c/eval_analysis"

SCHED1_RUNS = {
    "e1": WS_ROOT / "phase2-dev256-v2_2-runs/e1-sft-dev256-v2_2/eval",
    "a4a": WS_ROOT / "phase2-stage-a4a-runs/dev256_sched1_e1_a4a_v1/eval",
    "m1_31": WS_ROOT / "phase2-stage-a4c-runs/dev256_sched1_m1_step031/eval",
    "m2_30": WS_ROOT / "phase2-stage-a4c-runs/dev256_sched1_m2_step030/eval",
    "m1_final": WS_ROOT / "phase2-stage-a4b-runs/dev256_sched1_m1_primary/eval",
    "m2_final": WS_ROOT / "phase2-stage-a4b-runs/dev256_sched1_m2_budget_ctrl_merged/eval",
}

MODEL_ORDER = ["e1", "a4a", "m1_31", "m2_30", "m1_final", "m2_final"]

PAIR_LIST = [
    ("m1_31", "m1_final"),
    ("m1_31", "e1"),
    ("m1_31", "a4a"),
    ("m2_30", "m2_final"),
    ("m2_30", "e1"),
    ("m2_30", "a4a"),
    ("m1_31", "m2_30"),
    ("m1_final", "m2_final"),
    ("m1_final", "e1"),
    ("m2_final", "e1"),
    ("m2_final", "a4a"),
    ("a4a", "e1"),
]

# Background 2-seed reference from A4b Rev 1.4 (NEVER subtracted from single-seed S1 as paired delta)
BACKGROUND_TWO_SEED_REF = {
    "e1": {"two_seed_avg_r_succ_pct": 60.94, "s1_pct": 60.55, "s2_pct": 61.33, "note": "Background reference only"},
    "a4a": {"two_seed_avg_r_succ_pct": 62.50, "s1_pct": 60.94, "s2_pct": 64.06, "note": "Background reference only"},
    "m1_final": {"two_seed_avg_r_succ_pct": 58.01, "s1_pct": 60.55, "s2_pct": 55.47, "note": "Background reference only"},
    "m2_final": {"two_seed_avg_r_succ_pct": 58.40, "s1_pct": 56.64, "s2_pct": 60.16, "note": "Background reference only (mixed MLX+FP8)"},
}


def load_manifest() -> list[dict[str, Any]]:
    rows = read_jsonl(DEV_256_JSONL)
    assert len(rows) == 256
    return rows


def load_episodes_by_idx(eval_dir: Path, manifest_tids: list[str]) -> list[dict[str, Any]]:
    eps = read_jsonl(eval_dir / "episodes.jsonl")
    assert len(eps) == 256, f"Expected 256 episodes in {eval_dir}, got {len(eps)}"
    for idx, ep in enumerate(eps):
        assert int(ep["manifest_index"]) == idx, f"manifest_index mismatch in {eval_dir} at {idx}"
        assert str(ep["task_id"]) == manifest_tids[idx], f"task_id mismatch in {eval_dir} at {idx}"
        assert int(ep["episode_seed"]) == 1 + idx, f"episode_seed mismatch in {eval_dir} at {idx}"
        assert ep.get("status") != "error" and not ep.get("error"), f"Infra error in {eval_dir} at {idx}"
    return eps


def classify_terminal_outcome(ep: dict[str, Any]) -> str:
    """WP-A4c.6.2 strictly mutually exclusive 4-category terminal taxonomy.
    Note: plausible alternatives with r_succ == 1.0 are ALWAYS classified as 'success'."""
    rm = ep.get("reward_metrics") or {}
    if float(rm.get("r_succ", 0.0) or 0.0) >= 1.0:
        return "success"
    if float(rm.get("r_finish", 0.0) or 0.0) <= 0.0:
        return "non_buy_termination"
    tp = ep.get("terminal_purchase") or {}
    purchased_asin = str(tp.get("purchased_asin") or "").strip()
    if not purchased_asin:
        # Fallback: infer last clicked ASIN before buy now
        for a in reversed(ep.get("actions") or []):
            kind, arg = parse_action(a)
            if kind == "click" and re.fullmatch(r"\d{8,16}", arg):
                purchased_asin = arg
                break
    if purchased_asin == str(ep["task_id"]):
        return "target_item_purchase_failure"
    return "wrong_item_purchase_failure"


def count_option_oscillations(turns_by_tid: dict[str, list[dict[str, Any]]], tids: list[str]) -> dict[str, Any]:
    """Count alternating option clicks within the same product page (e.g. A -> B -> A)."""
    total_osc_events = 0
    eps_with_osc = 0
    nav_or_sub = {"buy now", "< prev", "back to search", "next >", "description", "features", "reviews"}
    for tid in tids:
        turns = turns_by_tid.get(tid, [])
        cur_item = None
        seen_opt_clicks: list[str] = []
        ep_osc = 0
        for tr in turns:
            act = str(tr.get("executed_action") or tr.get("raw_action") or "").strip()
            kind, arg = parse_action(act)
            if kind == "search":
                cur_item = None
                seen_opt_clicks = []
            elif kind == "click":
                al = arg.lower()
                if re.fullmatch(r"\d{8,16}", arg):
                    cur_item = arg
                    seen_opt_clicks = []
                elif al in ("< prev", "back to search"):
                    cur_item = None
                    seen_opt_clicks = []
                elif cur_item is not None and al not in nav_or_sub:
                    # Option click on current product page: count revisit of earlier non-adjacent option (A -> B -> A)
                    if len(seen_opt_clicks) >= 2 and al in seen_opt_clicks[:-1] and al != seen_opt_clicks[-1]:
                        ep_osc += 1
                    seen_opt_clicks.append(al)
        if ep_osc > 0:
            eps_with_osc += 1
            total_osc_events += ep_osc
    return {
        "total_option_oscillation_events": total_osc_events,
        "episodes_with_option_oscillation": eps_with_osc,
        "episodes_with_option_oscillation_pct": round(100.0 * eps_with_osc / len(tids), 2) if tids else 0.0,
    }


def summarize_subset(
    model_eps: dict[str, list[dict[str, Any]]],
    indices: list[int],
    catalog_features: dict[str, Any],
    manifest_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    n = len(indices)
    models_out: dict[str, Any] = {}
    for m in MODEL_ORDER:
        eps = [model_eps[m][i] for i in indices]
        succ = sum(1 for e in eps if float(e["reward_metrics"]["r_succ"]) >= 1.0)
        strict = sum(float(e["reward_metrics"]["r_strict"]) for e in eps) / n
        loose = sum(float(e["reward_metrics"]["r_loose"]) for e in eps) / n
        finish = sum(float(e["reward_metrics"]["r_finish"]) for e in eps) / n
        tax = Counter(classify_terminal_outcome(e) for e in eps)
        assert sum(tax.values()) == n
        statuses = Counter(str(e.get("status", "unknown")) for e in eps)
        steps_list = [int(e.get("steps", 0)) for e in eps]
        models_out[m] = {
            "n_tasks": n,
            "success_count": succ,
            "r_succ_pct": round(100.0 * succ / n, 2),
            "r_strict_pct": round(100.0 * strict, 2),
            "r_loose_pct": round(100.0 * loose, 2),
            "r_finish_pct": round(100.0 * finish, 2),
            "terminal_taxonomy_counts": {
                "success": tax["success"],
                "wrong_item_purchase_failure": tax["wrong_item_purchase_failure"],
                "target_item_purchase_failure": tax["target_item_purchase_failure"],
                "non_buy_termination": tax["non_buy_termination"],
            },
            "terminal_taxonomy_pct": {
                "success": round(100.0 * tax["success"] / n, 2),
                "wrong_item_purchase_failure": round(100.0 * tax["wrong_item_purchase_failure"] / n, 2),
                "target_item_purchase_failure": round(100.0 * tax["target_item_purchase_failure"] / n, 2),
                "non_buy_termination": round(100.0 * tax["non_buy_termination"] / n, 2),
            },
            "status_counts": dict(statuses),
            "mean_steps": round(sum(steps_list) / n, 3),
            "median_steps": round(float(statistics.median(steps_list)), 2),
            "p90_steps": round(float(sorted(steps_list)[int(0.9 * (n - 1))]), 2),
        }

    paired_out: dict[str, Any] = {}
    for cand, base in PAIR_LIST:
        ce = [model_eps[cand][i] for i in indices]
        be = [model_eps[base][i] for i in indices]
        c_bin = [1 if float(e["reward_metrics"]["r_succ"]) >= 1.0 else 0 for e in ce]
        b_bin = [1 if float(e["reward_metrics"]["r_succ"]) >= 1.0 else 0 for e in be]
        ss = sum(1 for b, c in zip(b_bin, c_bin) if b == 1 and c == 1)
        sf = sum(1 for b, c in zip(b_bin, c_bin) if b == 1 and c == 0)
        fs = sum(1 for b, c in zip(b_bin, c_bin) if b == 0 and c == 1)
        ff = sum(1 for b, c in zip(b_bin, c_bin) if b == 0 and c == 0)
        diffs_pp = [(c - b) * 100.0 for b, c in zip(b_bin, c_bin)]
        ci_lo, ci_hi = bootstrap_ci(diffs_pp, n_boot=10000, seed=20261221)
        paired_out[f"{cand}_vs_{base}"] = {
            "n_tasks": n,
            "base_success": sum(b_bin),
            "cand_success": sum(c_bin),
            "base_r_succ_pct": round(100.0 * sum(b_bin) / n, 2),
            "cand_r_succ_pct": round(100.0 * sum(c_bin) / n, 2),
            "delta_pp": round(100.0 * (sum(c_bin) - sum(b_bin)) / n, 2),
            "paired_bootstrap_95_ci_pp": [round(ci_lo, 2), round(ci_hi, 2)],
            "contingency": {"S_to_S": ss, "S_to_F": sf, "F_to_S": fs, "F_to_F": ff},
            "net_gain_tasks": fs - sf,
            "mcnemar_exact_p": round(exact_mcnemar_p(sf, fs), 6),
            "flip_rate_pct": round(100.0 * (sf + fs) / n, 2),
        }

    # Fixed capability slices (exact same Catalog-Fine definitions as Stage A4a/A4b)
    slice_defs = {
        "single_option_group_tasks": lambda idx: int(catalog_features[str(manifest_rows[idx]["task_id"])]["n_opt_groups"]) == 1,
        "multi_option_group_tasks": lambda idx: int(catalog_features[str(manifest_rows[idx]["task_id"])]["n_opt_groups"]) >= 2,
        "has_single_value_option_group": lambda idx: bool(catalog_features[str(manifest_rows[idx]["task_id"])]["has_single_val_group"]),
        "opt_exceeds_budget": lambda idx: bool(catalog_features[str(manifest_rows[idx]["task_id"])]["opt_exceeds_budget"]),
        "opt_exceeds_budget_p1_aligned": lambda idx: bool(catalog_features[str(manifest_rows[idx]["task_id"])]["opt_exceeds_budget_p1_aligned"]),
        "has_explicit_budget": lambda idx: bool(catalog_features[str(manifest_rows[idx]["task_id"])]["has_budget"]),
    }
    slices_out: dict[str, Any] = {}
    for sname, pred in slice_defs.items():
        s_idx = [i for i in indices if pred(i)]
        sn = len(s_idx)
        sm = {}
        for m in MODEL_ORDER:
            c = sum(1 for i in s_idx if float(model_eps[m][i]["reward_metrics"]["r_succ"]) >= 1.0)
            sm[m] = {"success_count": c, "r_succ_pct": round(100.0 * c / sn, 2) if sn else 0.0}
        sp = {}
        for cand, base in (("m1_31", "m1_final"), ("m1_31", "e1"), ("m2_30", "m2_final"), ("m2_30", "e1"), ("m1_31", "m2_30")):
            diffs = [
                (
                    (1 if float(model_eps[cand][i]["reward_metrics"]["r_succ"]) >= 1.0 else 0)
                    - (1 if float(model_eps[base][i]["reward_metrics"]["r_succ"]) >= 1.0 else 0)
                ) * 100.0
                for i in s_idx
            ]
            lo, hi = bootstrap_ci(diffs, n_boot=10000, seed=20261221) if diffs else (0.0, 0.0)
            sp[f"{cand}_vs_{base}"] = {
                "delta_pp": round(sum(diffs) / sn, 2) if sn else 0.0,
                "paired_bootstrap_95_ci_pp": [round(lo, 2), round(hi, 2)],
            }
        slices_out[sname] = {"n_tasks": sn, "models": sm, "paired_deltas": sp}

    return {"models": models_out, "pairwise_comparisons": paired_out, "fixed_slices": slices_out}


def main() -> int:
    A4C_ANALYSIS_OUT.mkdir(parents=True, exist_ok=True)
    manifest_rows = load_manifest()
    manifest_tids = [str(r["task_id"]) for r in manifest_rows]
    cat_raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    cat_by_asin = {str(x["asin"]): x for x in cat_raw} if isinstance(cat_raw, list) else {str(k): v for k, v in cat_raw.items()}
    cat_feats = load_catalog_task_features(CATALOG_PATH)

    task_attrs: dict[str, dict[str, Any]] = {}
    budgets_by_tid: dict[str, tuple[float | None, bool]] = {}
    for r in manifest_rows:
        tid = str(r["task_id"])
        cf = cat_feats.get(tid) or {}
        instr = str(r.get("instruction_simple") or r.get("instruction_text") or "")
        b_val, is_hard = parse_budget_from_instr(instr)
        budgets_by_tid[tid] = (b_val, is_hard)
        task_attrs[tid] = {
            "n_opt_groups": int(cf.get("n_opt_groups") or 0),
            "n_goal_opts": int(cf.get("n_goal_opts") or 0),
            "has_single_val_group": bool(cf.get("has_single_val_group")),
            "opt_exceeds_budget": bool(cf.get("opt_exceeds_budget")),
            "opt_exceeds_budget_p1_aligned": bool(cf.get("opt_exceeds_budget_p1_aligned")),
            "has_budget": b_val is not None,
            "category": str(cf.get("domain_zh") or r.get("category") or cf.get("category") or "unknown"),
        }

    model_eps: dict[str, list[dict[str, Any]]] = {}
    behavioral_full: dict[str, Any] = {}
    behavioral_mlx202: dict[str, Any] = {}
    for m in MODEL_ORDER:
        edir = SCHED1_RUNS[m]
        model_eps[m] = load_episodes_by_idx(edir, manifest_tids)
        ident, beh_map, _ = load_run_behaviors(edir, cat_by_asin, budgets_by_tid)
        assert ident["harness"]["harness_version"] == "v2.2-v2_default", m
        assert ident["harness"]["harness_config_sha256"] == "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9", m
        assert ident["env_train_rng"]["formal_eval_seed"] == 1, m
        assert ident["task_manifest_sha256"] == "48b4ca7832826e447962824097e5f9756d4286a58be4edcd70ef28edfa50b424", m
        assert ident["diagnostic_only"] is True and ident["merge_into_formal_results"] is False, m

        beh256 = summarize_behavior(beh_map, manifest_tids, task_attrs)
        beh202 = summarize_behavior(beh_map, manifest_tids[:202], task_attrs)
        turns = read_jsonl(edir / "turns.jsonl")
        turns_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tr in turns:
            turns_by_tid[str(tr["task_id"])].append(tr)
        beh256["option_oscillation"] = count_option_oscillations(turns_by_tid, manifest_tids)
        beh202["option_oscillation"] = count_option_oscillations(turns_by_tid, manifest_tids[:202])
        behavioral_full[m] = beh256
        behavioral_mlx202[m] = beh202

    full_256 = summarize_subset(model_eps, list(range(256)), task_attrs, manifest_rows)
    mlx_202 = summarize_subset(model_eps, list(range(202)), task_attrs, manifest_rows)

    # Also compute exact behavioral summary for M2-30 vs M2-Final on 0..201 (same MLX backend)
    # and thermal rest summaries for M1-31 & M2-30
    thermal_summaries: dict[str, Any] = {}
    for m in ("m1_31", "m2_30"):
        ts_path = SCHED1_RUNS[m] / "thermal_rest_summary.json"
        tl_path = SCHED1_RUNS[m] / "thermal_rest_log.jsonl"
        thermal_summaries[m] = {
            "summary": json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.is_file() else None,
            "log_events_count": len([ln for ln in tl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]) if tl_path.is_file() else 0,
        }

    # Build balanced typical case index across all 6 models (WP-A4c.6.4)
    def ok(m: str, idx: int) -> bool:
        return float(model_eps[m][idx]["reward_metrics"]["r_succ"]) >= 1.0

    def nb(m: str, idx: int) -> bool:
        return float(model_eps[m][idx]["reward_metrics"]["r_finish"]) <= 0.0

    def wrong_first_recovered(m: str, idx: int) -> bool:
        if not ok(m, idx):
            return False
        tid = manifest_tids[idx]
        first_item = None
        for a in model_eps[m][idx].get("actions") or []:
            k, arg = parse_action(a)
            if k == "click" and re.fullmatch(r"\d{8,16}", arg):
                first_item = arg
                break
        return first_item is not None and first_item != tid

    cases_index = {
        "m1_final_nonbuy_loop_but_m1_31_won": [manifest_tids[i] for i in range(256) if nb("m1_final", i) and ok("m1_31", i)],
        "m2_final_nonbuy_loop_but_m2_30_won_all256": [manifest_tids[i] for i in range(256) if nb("m2_final", i) and ok("m2_30", i)],
        "m2_final_nonbuy_loop_but_m2_30_won_mlx202": [manifest_tids[i] for i in range(202) if nb("m2_final", i) and ok("m2_30", i)],
        "m1_31_already_nonbuy_loop": [manifest_tids[i] for i in range(256) if nb("m1_31", i)],
        "m2_30_already_nonbuy_loop": [manifest_tids[i] for i in range(256) if nb("m2_30", i)],
        "m1_31_wrong_first_click_recovered": [manifest_tids[i] for i in range(256) if wrong_first_recovered("m1_31", i)],
        "m2_30_wrong_first_click_recovered": [manifest_tids[i] for i in range(256) if wrong_first_recovered("m2_30", i)],
        "m1_31_won_m2_30_lost": [manifest_tids[i] for i in range(256) if ok("m1_31", i) and not ok("m2_30", i)],
        "m2_30_won_m1_31_lost": [manifest_tids[i] for i in range(256) if ok("m2_30", i) and not ok("m1_31", i)],
        "e1_won_m1_31_lost": [manifest_tids[i] for i in range(256) if ok("e1", i) and not ok("m1_31", i)],
        "e1_lost_m1_31_won": [manifest_tids[i] for i in range(256) if not ok("e1", i) and ok("m1_31", i)],
        "e1_won_m2_30_lost": [manifest_tids[i] for i in range(256) if ok("e1", i) and not ok("m2_30", i)],
        "e1_lost_m2_30_won": [manifest_tids[i] for i in range(256) if not ok("e1", i) and ok("m2_30", i)],
    }

    # Write 256-row 6-model paired CSV
    csv_path = A4C_ANALYSIS_OUT / "dev256_sched1_6models_paired.csv"
    fieldnames = [
        "manifest_index",
        "task_id",
        "m2_final_backend",
        "option_group_count",
        "opt_exceeds_budget",
    ]
    for m in MODEL_ORDER:
        fieldnames.extend([f"{m}_r_succ", f"{m}_outcome", f"{m}_status", f"{m}_steps"])
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for i, tid in enumerate(manifest_tids):
            cf = task_attrs[tid]
            row: dict[str, Any] = {
                "manifest_index": i,
                "task_id": tid,
                "m2_final_backend": "mlx_8bit" if i < 202 else "colab_l4_fp8",
                "option_group_count": cf["n_opt_groups"],
                "opt_exceeds_budget": cf["opt_exceeds_budget"],
            }
            for m in MODEL_ORDER:
                ep = model_eps[m][i]
                row[f"{m}_r_succ"] = int(float(ep["reward_metrics"]["r_succ"]) >= 1.0)
                row[f"{m}_outcome"] = classify_terminal_outcome(ep)
                row[f"{m}_status"] = ep.get("status")
                row[f"{m}_steps"] = ep.get("steps")
            w.writerow(row)

    report = {
        "schema_version": "stage-a4c-6models-sched1-report-v1",
        "schedule": "Schedule 1 (base_seed=1, Dev-SP-256 v1.1)",
        "diagnostic_only": True,
        "merge_into_formal_results": False,
        "models_evaluated": MODEL_ORDER,
        "background_two_seed_reference_only": BACKGROUND_TWO_SEED_REF,
        "full_256_schedule1": full_256,
        "strict_same_mlx_202_subset": mlx_202,
        "behavioral_mechanisms_full_256": behavioral_full,
        "behavioral_mechanisms_mlx_202": behavioral_mlx202,
        "thermal_rest_summaries": thermal_summaries,
        "typical_cases_summary_counts": {k: len(v) for k, v in cases_index.items()},
    }
    (A4C_ANALYSIS_OUT / "dose_calibration_6models_sched1_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (A4C_ANALYSIS_OUT / "typical_cases_6models_index.json").write_text(
        json.dumps(cases_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("=== STAGE A4c 6-MODEL SCHEDULE 1 SUMMARY (FULL 256) ===")
    for m in MODEL_ORDER:
        ms = full_256["models"][m]
        tx = ms["terminal_taxonomy_pct"]
        print(
            f"  {m:8s}: R_succ={ms['success_count']:3d}/256 ({ms['r_succ_pct']:5.2f}%) | "
            f"wrong_buy={tx['wrong_item_purchase_failure']:5.2f}% | target_fail={tx['target_item_purchase_failure']:5.2f}% | "
            f"non_buy={tx['non_buy_termination']:5.2f}% | max_steps={ms['status_counts'].get('max_steps',0):2d} | steps={ms['mean_steps']:.2f}"
        )
    print("\n=== KEY SCHEDULE 1 PAIRED COMPARISONS (FULL 256) ===")
    for pk in ("m1_31_vs_m1_final", "m1_31_vs_e1", "m1_31_vs_a4a", "m2_30_vs_m2_final", "m2_30_vs_e1", "m2_30_vs_a4a", "m1_31_vs_m2_30"):
        pv = full_256["pairwise_comparisons"][pk]
        print(f"  {pk:18s}: {pv['delta_pp']:+6.2f} pp (95% CI {pv['paired_bootstrap_95_ci_pp']}, 0->1:{pv['contingency']['F_to_S']}/1->0:{pv['contingency']['S_to_F']}, p={pv['mcnemar_exact_p']:.4f})")
    print("\n=== STRICT SAME-MLX-BACKEND 202-TASK SUBSET (manifest_index 0..201) ===")
    for m in MODEL_ORDER:
        ms = mlx_202["models"][m]
        print(f"  {m:8s}: R_succ={ms['success_count']:3d}/202 ({ms['r_succ_pct']:5.2f}%) | non_buy={ms['terminal_taxonomy_pct']['non_buy_termination']:5.2f}% | max_steps={ms['status_counts'].get('max_steps',0):2d}")
    for pk in ("m2_30_vs_m2_final", "m1_31_vs_m1_final", "m1_31_vs_m2_30", "m2_30_vs_e1", "m2_final_vs_e1"):
        pv = mlx_202["pairwise_comparisons"][pk]
        print(f"  [MLX-202] {pk:18s}: {pv['delta_pp']:+6.2f} pp (95% CI {pv['paired_bootstrap_95_ci_pp']}, p={pv['mcnemar_exact_p']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
