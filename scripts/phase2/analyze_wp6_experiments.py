#!/usr/bin/env python3
"""Master WP6 Evaluation V2 & Behavioral Research Analytics Pipeline.

Computes:
1. Full Evaluation V2 four-layer audits & paired comparisons for all WP6 runs:
   - Primary: WP6-A (E1+V1) vs WP6-B (E1+v2_default) on Dev-Smoke-32 v1.1
   - M3 ablation: WP6-D (E1+v2_minimal_guard) vs WP6-B (E1+v2_default) & WP6-A (E1+V1)
   - M5 study: WP6-B (E1+v2_default) vs WP6-C (E1+v2_with_buy_remind) + WP6-G (truthful UI wording probe, n=10)
   - 2x2 Policy x Harness factorization: WP6-E1 (E0+V1) vs WP6-E2 (E0+v2_default) vs E1
   - Out-of-sample Dev-SP-256 generalization: WP6-F1 (E1+V1) vs WP6-F2 (E1+v2_default) on Dev-Rep-64 (disjoint)
2. Fine-grained offline behavioral failure decomposition (strictly offline diagnostic; never enters policy):
   - Retrieval failure / search loop vs wrong product purchased vs premature buy (single-val vs multi-val omission)
     vs wrong option value vs invalid/malformed/subpage/context_limit
3. Per-task paired tables (CSV & JSON) and Apple M5 Pro GPU throughput/cost telemetry.
"""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis.eval_v2_report import (
    compare_eval_runs,
    load_catalog_task_features,
    load_eval_run,
    render_markdown_report,
    summarize_single_run,
)
from data.task_governance import extract_goal_options, is_single_valid_option

RUNS_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/wp6-local-runs")
CATALOG_PATH = Path(
    "/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"
)
DEV_256_JSONL = PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"
SMOKE_32_JSONL = PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_smoke_32_v1.1.jsonl"
REP_64_JSONL = RUNS_ROOT / "dev_rep_64_disjoint_v1.1.jsonl"
OUT_ROOT = PROJECT_ROOT / "experiments/phase2/wp6_model_validation"


def _load_catalog_items() -> dict[str, dict[str, Any]]:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return {str(it["asin"]): it for it in raw}


def _classify_detailed_failure(
    ep: Mapping[str, Any],
    turns: list[dict[str, Any]],
    cat_item: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Fine-grained offline diagnostic classification of every episode outcome."""
    tid = str(ep["task_id"])
    st = str(ep.get("status") or "unknown")
    m = ep["reward_metrics"]
    if m["r_succ"] == 1.0:
        return {"fine_outcome": "success", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}

    if st in {"invalid_action", "invalid_action_exhausted"}:
        # Distinguish subpage death vs other invalid
        last_obs = str(turns[-1].get("policy_observation_raw") or "") if turns else ""
        if "buy now" not in last_obs and "< prev" in last_obs and "back to search" in last_obs:
            return {"fine_outcome": "invalid_subpage_buy_death", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}
        return {"fine_outcome": "invalid_other_termination", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}
    if st == "malformed_action":
        return {"fine_outcome": "malformed_termination", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}
    if st in {"max_steps", "loop_aborted"}:
        actions = [str(a) for a in (ep.get("actions") or [])]
        clicked_target = any(a.lower() == f"click[{tid}]" for a in actions)
        if clicked_target:
            return {"fine_outcome": "timeout_or_loop_after_reaching_target", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}
        return {"fine_outcome": "timeout_or_loop_retrieval_miss", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}
    if st == "context_limit":
        return {"fine_outcome": "context_limit_termination", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}

    # terminal_unsuccessful (finished purchase, r_succ=0)
    tp = ep.get("terminal_purchase") or {}
    bought_asin = str(tp.get("purchased_asin") or "")
    bought_opts = tp.get("purchased_options") if isinstance(tp.get("purchased_options"), Mapping) else {}
    if bought_asin and bought_asin != tid:
        # Did the agent still match category/attr?
        if m.get("r_category", 0.0) == 1.0 and m.get("r_attribute", 0.0) == 1.0:
            return {"fine_outcome": "wrong_product_same_cat_attr", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}
        return {"fine_outcome": "wrong_product_purchased", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}

    # Bought exact target_asin, failed on option or price
    if m.get("r_price", 1.0) == 0.0 and m.get("r_option", 0.0) == 1.0:
        return {"fine_outcome": "target_bought_price_violation_only", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}

    # Inspect missing vs wrong option groups
    omitted_sv = 0
    omitted_mv = 0
    if cat_item is not None:
        ins = (cat_item.get("instructions") or [{}])[0]
        goal_opts = extract_goal_options(ins)
        cust = cat_item.get("customization_options") or {}
        n_groups = len([g for g, v in cust.items() if isinstance(v, list) and len(v) > 0])
        if len(bought_opts) < len(goal_opts):
            # Map goal opts to groups to count omitted single-val vs multi-val
            selected_vals_low = {str(v).strip().lower() for v in bought_opts.values()}
            for gopt in goal_opts:
                if gopt.strip().lower() not in selected_vals_low:
                    if is_single_valid_option(gopt, cust):
                        omitted_sv += 1
                    else:
                        omitted_mv += 1
            if omitted_sv > 0 and omitted_mv == 0:
                return {
                    "fine_outcome": "target_premature_buy_omitted_single_val_opt",
                    "omitted_single_val_groups": omitted_sv,
                    "omitted_multi_val_groups": 0,
                }
            return {
                "fine_outcome": "target_premature_buy_omitted_multi_val_opt",
                "omitted_single_val_groups": omitted_sv,
                "omitted_multi_val_groups": omitted_mv,
            }
        return {"fine_outcome": "target_wrong_option_value_chosen", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}

    return {"fine_outcome": "terminal_unsuccessful_other", "omitted_single_val_groups": 0, "omitted_multi_val_groups": 0}


def _run_telemetry(run_dir: Path) -> dict[str, Any]:
    eval_dir = run_dir / "eval"
    summ = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    ident = json.loads((eval_dir / "eval_identity.json").read_text(encoding="utf-8"))
    diag = summ.get("diagnostics") or {}
    metrics = summ.get("metrics") or {
        "r_succ": summ.get("r_succ"),
        "r_option": summ.get("r_option"),
        "r_finish": None,
    }
    return {
        "episodes": summ.get("episodes"),
        "complete": summ.get("complete", True),
        "metrics": metrics,
        "status_counts": summ.get("status_counts"),
        "harness_version": (ident.get("harness") or {}).get("harness_version"),
        "env_protocol": ident.get("env_protocol_version"),
        "model_path": ident.get("model_path"),
        "model_load_s": (ident.get("inference_backend") or {}).get("model_load_s"),
        "active_mem_gb_load": (ident.get("inference_backend") or {}).get("active_memory_gb_after_load"),
        "wall_time_s": round(float(diag.get("completed_episode_wall_s") or 0.0), 2),
        "mean_wall_time_s": round(float(diag.get("mean_wall_time_s") or 0.0), 2),
        "trajectories_per_hour": round(float(diag.get("trajectories_per_hour") or 0.0), 2),
        "gen_tok_per_s": round(float(diag.get("generation_tokens_per_second") or 0.0), 2),
        "mean_steps": round(float(diag.get("mean_steps") or 0.0), 3),
        "mean_generation_count": round(float(diag.get("mean_generation_count") or 0.0), 3),
        "total_input_tokens": int(diag.get("total_input_tokens") or 0),
        "total_generated_tokens": int(diag.get("total_generated_tokens") or 0),
        "mean_full_trajectory_tokens": round(float(diag.get("mean_full_trajectory_tokens") or 0.0), 1),
        "mean_env_wait_s": round(float(diag.get("mean_environment_wait_s") or 0.0), 3),
        "infrastructure_errors": int(diag.get("infrastructure_errors") or 0),
        "total_local_interventions": int(diag.get("total_local_intervention_count") or 0),
        "total_normalized_actions": int(diag.get("total_normalized_action_count") or 0),
    }


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    eval_v2_dir = OUT_ROOT / "eval_v2_reports"
    eval_v2_dir.mkdir(parents=True, exist_ok=True)

    feats = load_catalog_task_features(CATALOG_PATH)
    cat_items = _load_catalog_items()

    run_specs = {
        "WP6-A_E1_V1_Smoke32": RUNS_ROOT / "wp6-a-e1-v1-smoke32",
        "WP6-B_E1_v2_default_Smoke32": RUNS_ROOT / "wp6-b-e1-v2_default-smoke32",
        "WP6-C_E1_v2_with_buy_remind_Smoke32": RUNS_ROOT / "wp6-c-e1-v2_with_buy_remind-smoke32",
        "WP6-D_E1_v2_minimal_guard_Smoke32": RUNS_ROOT / "wp6-d-e1-v2_minimal_guard-smoke32",
        "WP6-E1_E0_V1_Smoke32": RUNS_ROOT / "wp6-e1-e0-v1-smoke32",
        "WP6-E2_E0_v2_default_Smoke32": RUNS_ROOT / "wp6-e2-e0-v2_default-smoke32",
        "WP6-F1_E1_V1_Rep64": RUNS_ROOT / "wp6-f1-e1-v1-rep64",
        "WP6-F2_E1_v2_default_Rep64": RUNS_ROOT / "wp6-f2-e1-v2_default-rep64",
        "WP6-G_E1_truthful_m3m5_Probe10": RUNS_ROOT / "wp6-g-e1-truthful-m3m5-probe10",
    }

    loaded = {}
    summaries = {}
    telemetries = {}
    fine_breakdowns = {}
    for label, rdir in run_specs.items():
        if not (rdir / "eval/summary.json").is_file():
            print(f"[SKIP] In-progress or missing {label}: {rdir}")
            continue
        r = load_eval_run(rdir, label=label)
        loaded[label] = r
        s = summarize_single_run(r, task_features=feats)
        summaries[label] = {k: v for k, v in s.items() if k != "_classified"}
        telemetries[label] = _run_telemetry(rdir)
        fc = Counter()
        per_task_fine = {}
        for ep in r.episodes:
            tid = str(ep["task_id"])
            fo = _classify_detailed_failure(ep, r.turns_by_task.get(tid, []), cat_items.get(tid))
            fc[fo["fine_outcome"]] += 1
            per_task_fine[tid] = fo
        fine_breakdowns[label] = {"counts": dict(sorted(fc.items())), "by_task": per_task_fine}

    # Paired comparisons
    pairs = [
        ("smoke32_primary_E1_V1_vs_v2_default", "WP6-A_E1_V1_Smoke32", "WP6-B_E1_v2_default_Smoke32"),
        ("smoke32_m4_ablation_E1_V1_vs_v2_minimal_guard", "WP6-A_E1_V1_Smoke32", "WP6-D_E1_v2_minimal_guard_Smoke32"),
        ("smoke32_m3_ablation_E1_v2_minimal_guard_vs_v2_default", "WP6-D_E1_v2_minimal_guard_Smoke32", "WP6-B_E1_v2_default_Smoke32"),
        ("smoke32_m5_study_E1_v2_default_vs_v2_with_buy_remind", "WP6-B_E1_v2_default_Smoke32", "WP6-C_E1_v2_with_buy_remind_Smoke32"),
        ("smoke32_E0_Base_V1_vs_v2_default", "WP6-E1_E0_V1_Smoke32", "WP6-E2_E0_v2_default_Smoke32"),
        ("smoke32_V1_E0_Base_vs_E1_SFT", "WP6-E1_E0_V1_Smoke32", "WP6-A_E1_V1_Smoke32"),
        ("smoke32_v2_default_E0_Base_vs_E1_SFT", "WP6-E2_E0_v2_default_Smoke32", "WP6-B_E1_v2_default_Smoke32"),
        ("rep64_generalization_E1_V1_vs_v2_default", "WP6-F1_E1_V1_Rep64", "WP6-F2_E1_v2_default_Rep64"),
        ("probe10_E1_v2_with_buy_remind_vs_truthful_m3m5", "WP6-C_E1_v2_with_buy_remind_Smoke32", "WP6-G_E1_truthful_m3m5_Probe10"),
    ]
    pair_summaries = {}
    for pname, a_lbl, b_lbl in pairs:
        if a_lbl not in loaded or b_lbl not in loaded:
            continue
        rep = compare_eval_runs(loaded[a_lbl], loaded[b_lbl], task_features=feats)
        (eval_v2_dir / f"{pname}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (eval_v2_dir / f"{pname}.md").write_text(render_markdown_report(rep), encoding="utf-8")
        pc = rep["paired_comparison"]
        pair_summaries[pname] = {
            "baseline": a_lbl,
            "candidate": b_lbl,
            "common_tasks": pc["common_tasks"],
            "r_succ_baseline": rep["baseline"]["terminal_metrics"]["r_succ"],
            "r_succ_candidate": rep["candidate"]["terminal_metrics"]["r_succ"],
            "r_succ_delta": pc["terminal_metric_deltas"]["r_succ"],
            "r_option_delta": pc["terminal_metric_deltas"]["r_option"],
            "r_finish_delta": pc["terminal_metric_deltas"]["r_finish"],
            "fixed": pc["r_succ_fixed_count"],
            "broken": pc["r_succ_broken_count"],
            "mcnemar_p": pc["r_succ_mcnemar_p"],
            "bootstrap_95ci": pc["r_succ_bootstrap_95ci"],
            "recovered_task_ids": pc["recovered_task_ids"],
            "regressed_task_ids": pc["regressed_task_ids"],
        }

    # Build Smoke-32 complete per-task paired CSV across all 6 Smoke-32 runs
    smoke_keys = [
        ("E1_V1", "WP6-A_E1_V1_Smoke32"),
        ("E1_MinG", "WP6-D_E1_v2_minimal_guard_Smoke32"),
        ("E1_V2Def", "WP6-B_E1_v2_default_Smoke32"),
        ("E1_V2M5", "WP6-C_E1_v2_with_buy_remind_Smoke32"),
        ("E0_V1", "WP6-E1_E0_V1_Smoke32"),
        ("E0_V2Def", "WP6-E2_E0_v2_default_Smoke32"),
    ]
    if all(lbl in loaded for _, lbl in smoke_keys):
        smoke_rows = [json.loads(l) for l in SMOKE_32_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
        ep_maps = {short: {e["task_id"]: e for e in loaded[lbl].episodes} for short, lbl in smoke_keys}
        csv_path = OUT_ROOT / "smoke32_all_runs_paired_table.csv"
        fieldnames = [
            "smoke_seq", "dev_seq", "task_id", "domain_zh", "n_opt_groups", "is_multi_opt",
            "has_single_val_group", "opt_exceeds_budget",
        ]
        for short, _ in smoke_keys:
            fieldnames += [f"{short}_succ", f"{short}_opt", f"{short}_status", f"{short}_steps", f"{short}_fine"]
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for idx, sr in enumerate(smoke_rows, 1):
                tid = str(sr["task_id"])
                f = feats.get(tid, {})
                row: dict[str, Any] = {
                    "smoke_seq": f"S{idx:02d}",
                    "dev_seq": sr.get("dev_seq", ""),
                    "task_id": tid,
                    "domain_zh": sr.get("domain_zh", f.get("domain_zh", "")),
                    "n_opt_groups": f.get("n_opt_groups", ""),
                    "is_multi_opt": f.get("is_multi_opt", ""),
                    "has_single_val_group": f.get("has_single_val_group", ""),
                    "opt_exceeds_budget": f.get("opt_exceeds_budget", ""),
                }
                for short, lbl in smoke_keys:
                    ep = ep_maps[short][tid]
                    row[f"{short}_succ"] = int(ep["reward_metrics"]["r_succ"])
                    row[f"{short}_opt"] = round(ep["reward_metrics"]["r_option"], 4)
                    row[f"{short}_status"] = ep["status"]
                    row[f"{short}_steps"] = ep["steps"]
                    row[f"{short}_fine"] = fine_breakdowns[lbl]["by_task"][tid]["fine_outcome"]
                w.writerow(row)

    # Build Rep-64 paired CSV when both F1 & F2 exist
    if "WP6-F1_E1_V1_Rep64" in loaded and "WP6-F2_E1_v2_default_Rep64" in loaded:
        rep_rows = [json.loads(l) for l in REP_64_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
        ep_f1 = {e["task_id"]: e for e in loaded["WP6-F1_E1_V1_Rep64"].episodes}
        ep_f2 = {e["task_id"]: e for e in loaded["WP6-F2_E1_v2_default_Rep64"].episodes}
        csv_path = OUT_ROOT / "rep64_v1_vs_v2_default_paired_table.csv"
        fieldnames = [
            "rep_seq", "dev_seq", "task_id", "domain_zh", "n_opt_groups", "is_multi_opt",
            "has_single_val_group", "opt_exceeds_budget",
            "V1_succ", "V1_opt", "V1_status", "V1_steps", "V1_fine",
            "V2_succ", "V2_opt", "V2_status", "V2_steps", "V2_fine", "flip",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for idx, rr in enumerate(rep_rows, 1):
                tid = str(rr["task_id"])
                f = feats.get(tid, {})
                e1, e2 = ep_f1[tid], ep_f2[tid]
                s1, s2 = int(e1["reward_metrics"]["r_succ"]), int(e2["reward_metrics"]["r_succ"])
                flip = "FIXED" if (s1 == 0 and s2 == 1) else ("BROKEN" if (s1 == 1 and s2 == 0) else ("BOTH_OK" if s1 == 1 else "BOTH_FAIL"))
                w.writerow({
                    "rep_seq": f"R{idx:02d}",
                    "dev_seq": rr.get("dev_seq", ""),
                    "task_id": tid,
                    "domain_zh": rr.get("domain_zh", f.get("domain_zh", "")),
                    "n_opt_groups": f.get("n_opt_groups", ""),
                    "is_multi_opt": f.get("is_multi_opt", ""),
                    "has_single_val_group": f.get("has_single_val_group", ""),
                    "opt_exceeds_budget": f.get("opt_exceeds_budget", ""),
                    "V1_succ": s1, "V1_opt": round(e1["reward_metrics"]["r_option"], 4),
                    "V1_status": e1["status"], "V1_steps": e1["steps"],
                    "V1_fine": fine_breakdowns["WP6-F1_E1_V1_Rep64"]["by_task"][tid]["fine_outcome"],
                    "V2_succ": s2, "V2_opt": round(e2["reward_metrics"]["r_option"], 4),
                    "V2_status": e2["status"], "V2_steps": e2["steps"],
                    "V2_fine": fine_breakdowns["WP6-F2_E1_v2_default_Rep64"]["by_task"][tid]["fine_outcome"],
                    "flip": flip,
                })

    master = {
        "schema_version": "wp6-master-analysis-v1",
        "runs_completed": sorted(loaded.keys()),
        "telemetry": telemetries,
        "fine_failure_counts": {k: v["counts"] for k, v in fine_breakdowns.items()},
        "paired_summaries": pair_summaries,
        "four_layer_audits": {k: v["four_layer_audit"] for k, v in summaries.items()},
        "capability_slices": {k: v["capability_slices"] for k, v in summaries.items()},
        "process_metrics": {k: v["process_metrics"] for k, v in summaries.items()},
    }
    (OUT_ROOT / "wp6_master_analysis.json").write_text(
        json.dumps(master, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("=== WP6 MASTER SUMMARY ===")
    for lbl in sorted(telemetries):
        t = telemetries[lbl]
        m = t["metrics"] or {}
        print(f"{lbl:38s} | n={t['episodes']:2d} | succ={(m.get('r_succ') or 0)*100:5.1f}% opt={(m.get('r_option') or 0)*100:5.1f}% fin={(m.get('r_finish') or 0)*100:5.1f}% | steps={t['mean_steps']:4.2f} gen={t['mean_generation_count']:4.2f} | wall={t['mean_wall_time_s']:5.1f}s")
    print("\n=== PAIRED COMPARISONS ===")
    for pname, ps in pair_summaries.items():
        print(f"{pname:54s} | n={ps['common_tasks']:2d} | {ps['r_succ_baseline']*100:5.1f}% -> {ps['r_succ_candidate']*100:5.1f}% ({ps['r_succ_delta']*100:+6.2f}pp) | +{ps['fixed']}/-{ps['broken']} p={ps['mcnemar_p']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
