#!/usr/bin/env python3
"""03_teacher_data_and_grpo_dynamics.py

Layer 2 & Layer 3 analysis of:
1. Teacher Data Asset Mining (5,997 raw attempts -> 4,051 genuine -> 2,673 accepted -> 2,659 frozen):
   - Multi-teacher behavioral heterogeneity (gpt-5.6-sol vs grok-4.6 vs gpt-6-astra)
   - Survivorship bias & 4-step straight-shot dominance vs exploratory/backtracking trajectories
   - Data-centric reuse inventory: 182 same-task (failed -> succeeded retry) natural preference/recovery pairs,
     multi-step exploratory successes in frozen set, and characterization of the 664 unfrozen TRAIN tasks
     (crucial for Phase II Dev split & targeted DAgger / DPO data production without TEST leakage!)
2. SFT Dose Confounding Verification (matched optimizer step loss comparison across 25% / 50% / 100%)
3. Online GRPO Bottleneck Quantification:
   - Exact Monte Carlo / analytical quantification of TRAIN unseeded `price_upper` group-internal variance (EA-03)
     across all 3,323 TRAIN tasks using upstream `goal.py:get_price_range_above`
   - Group reward variance, zero-std starvation, and SFT-overlap saturation across the 50 updates (400 groups)
   - Paired E0->E1 and E1->E3 transition matrix & Fixed-128 E1 vs 27B-1024 head-to-head divergence breakdown
"""

from __future__ import annotations

import gzip
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
SHOP_RL_ROOT = REPO_ROOT.parent
PHASE1_FINAL = REPO_ROOT / "experiments/results/phase1_final"
CATALOG_PATH = SHOP_RL_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz"
TRAIN_MANIFEST_PATH = SHOP_RL_ROOT / "Shopping-Agent-RL/.cache/teacher_manifests/train_single_persona.json"
FROZEN_SFT_PATH = SHOP_RL_ROOT / "Shopping-Agent-RL/data/sft_frozen/single_persona_budgeted_v1/train.jsonl"
TEACHER_SQLITE = (
    SHOP_RL_ROOT
    / "Shopping-Agent-RL/data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151/state.sqlite"
)
TEACHER_PROFILE_CSV = (
    SHOP_RL_ROOT
    / "phase1-assets-intake/phase1-closeout-interim-v1/x/phase1-final-diagnosis-large-tables"
    / "experiments/results/phase1_final/diagnosis/teacher_profile.csv"
)
OUT_TABLES = REPO_ROOT / "experiments/results/phase1_retrospective/tables"


def get_price_range_above(price: float) -> list[int]:
    """Exact mirror of ShopSimulator shop_env/web_agent_site/engine/goal.py:15-40."""
    base_price = int(math.ceil(price / 10.0) * 10)
    if price <= 100:
        count = 3
    elif price <= 1000:
        count = 10
    elif price <= 5000:
        count = 50
    elif price <= 10000:
        count = 100
    else:
        count = 4
    return [base_price + 10 * i for i in range(count)]


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)

    # 1. Teacher Data Asset Mining & Reuse Inventory
    tp = pd.read_csv(TEACHER_PROFILE_CSV)
    tp["task_id"] = tp["task_id"].astype(str)

    with open(FROZEN_SFT_PATH, "r", encoding="utf-8") as f:
        frozen_rows = [json.loads(line) for line in f if line.strip()]
    frozen_tids = {str(r["task_id"]) for r in frozen_rows}

    with open(TRAIN_MANIFEST_PATH, "r", encoding="utf-8") as f:
        train_manifest = json.load(f)["tasks"]
    train_tids = [str(x["task_id"]) for x in train_manifest]

    with gzip.open(CATALOG_PATH, "rt", encoding="utf-8") as f:
        catalog = json.load(f)
    train_gt = {}
    for row in train_manifest:
        tid = str(row["task_id"])
        it = catalog[int(row["source_index"])]
        inst0 = it["instructions"][0]
        cust_opts = it.get("customization_options") or {}
        goal_opts = inst0.get("instruction_options") or inst0.get("options") or []
        train_gt[tid] = {
            "pricing": it.get("pricing") or [100.0],
            "n_cust_groups": len(cust_opts),
            "n_goal_options": len(goal_opts),
            "category": row["category"],
            "domain": row["domain"],
        }

    # Teacher by model breakdown on genuine attempts vs frozen set
    tp_frozen = tp[(tp["r_succ"] == 1.0) & (tp["task_id"].isin(frozen_tids))].drop_duplicates(subset=["task_id"])
    teacher_model_rows = []
    for m_name, grp in tp.groupby("teacher_model"):
        f_grp = tp_frozen[tp_frozen["teacher_model"] == m_name]
        teacher_model_rows.append(
            {
                "teacher_model": m_name,
                "genuine_attempts": len(grp),
                "genuine_succ_rate": round(float((grp["r_succ"] == 1.0).mean()), 4),
                "genuine_mean_steps": round(float(grp["steps"].mean()), 2),
                "frozen_count": len(f_grp),
                "frozen_share": round(len(f_grp) / max(1, len(tp_frozen)), 4),
                "frozen_mean_steps": round(float(f_grp["steps"].mean()), 2) if len(f_grp) else None,
                "frozen_exact_4steps_rate": round(float((f_grp["steps"] == 4).mean()), 4) if len(f_grp) else None,
                "frozen_first_click_is_target_rate": round(float(f_grp["first_product_is_target"].mean()), 4) if len(f_grp) else None,
                "frozen_multi_product_rate": round(float((f_grp["n_distinct_products"] >= 2).mean()), 4) if len(f_grp) else None,
                "frozen_detail_view_rate": round(float((f_grp["n_detail_view"] >= 1).mean()), 4) if len(f_grp) else None,
            }
        )
    df_tm = pd.DataFrame(teacher_model_rows).sort_values("genuine_attempts", ascending=False)
    df_tm.to_csv(OUT_TABLES / "03_teacher_model_heterogeneity_and_bias.csv", index=False)

    # Same-task (failed -> succeeded) natural preference/recovery pairs & unfrozen TRAIN pool
    by_task = defaultdict(list)
    for _, r in tp.iterrows():
        by_task[r["task_id"]].append(r)

    retry_pairs = 0
    retry_fail_modes = Counter()
    all_failed_tasks = []
    never_attempted_tasks = []
    for tid in train_tids:
        atts = by_task.get(tid, [])
        if not atts:
            never_attempted_tasks.append(tid)
            continue
        has_succ = any(a["r_succ"] == 1.0 for a in atts)
        has_fail = any(a["r_succ"] < 1.0 for a in atts)
        if has_succ and has_fail:
            retry_pairs += 1
            for a in atts:
                if a["r_succ"] < 1.0:
                    retry_fail_modes[str(a["status"])] += 1
        elif not has_succ:
            all_failed_tasks.append(tid)

    # Compare difficulty features (2+ goal options) across Frozen (2659) vs Teacher-All-Failed vs Never-Attempted Reserve
    pool_comparison = []
    for pool_name, tid_list in [
        ("Frozen_SFT_Train_2659", sorted(frozen_tids)),
        ("Teacher_Attempted_All_Failed", all_failed_tasks),
        ("Reserve_Never_Attempted", never_attempted_tasks),
    ]:
        n_multi_opt = sum(1 for t in tid_list if train_gt[t]["n_goal_options"] >= 2)
        n_multi_grp = sum(1 for t in tid_list if train_gt[t]["n_cust_groups"] >= 2)
        pool_comparison.append(
            {
                "train_pool_segment": pool_name,
                "n_tasks": len(tid_list),
                "share_of_3323_train": round(len(tid_list) / 3323.0, 4),
                "rate_2plus_goal_options": round(n_multi_opt / max(1, len(tid_list)), 4),
                "rate_2plus_cust_groups": round(n_multi_grp / max(1, len(tid_list)), 4),
            }
        )
    df_pool = pd.DataFrame(pool_comparison)
    df_pool.to_csv(OUT_TABLES / "03_train_pool_selection_bias_and_unfrozen_assets.csv", index=False)

    # High-value exploratory subsets ALREADY inside frozen 2,659
    frozen_exploratory = {
        "total_frozen": len(tp_frozen),
        "exact_4_steps": int((tp_frozen["steps"] == 4).sum()),
        "multi_product_inspected_ge2": int((tp_frozen["n_distinct_products"] >= 2).sum()),
        "used_back_or_rewrite_search_ge2": int(((tp_frozen["n_search"] >= 2) | (tp_frozen["n_back_to_search"] >= 1)).sum()),
        "inspected_detail_subpage_ge1": int((tp_frozen["n_detail_view"] >= 1).sum()),
        "multi_goal_options_ge2": int((tp_frozen["n_goal_options"] >= 2).sum()),
        "same_task_fail_to_succ_preference_pairs_on_disk": retry_pairs,
        "same_task_fail_modes": dict(retry_fail_modes),
    }

    # 2. SFT Dose Matched-Step Loss Comparison (Proving TR-10 Step/LR Confound)
    sft_loss = pd.read_csv(PHASE1_FINAL / "training_audit/sft_loss_curves.csv")
    sft_step_rows = []
    for run_col_val in sft_loss["run"].unique():
        sub = sft_loss[sft_loss["run"] == run_col_val].sort_values("step")
        for target_step in [20, 40, 80, 84, 160, 168, 330, 336]:
            near = sub[sub["step"].between(target_step - 5, target_step + 5)]
            if len(near) > 0:
                row0 = near.iloc[(near["step"] - target_step).abs().argsort()[:1]].iloc[0]
                sft_step_rows.append(
                    {
                        "run_id": run_col_val,
                        "actual_step": int(row0["step"]),
                        "epoch": round(float(row0["epoch"]), 3),
                        "learning_rate": float(f"{row0['learning_rate']:.3e}"),
                        "loss": round(float(row0["loss"]), 4),
                        "mean_token_accuracy": round(float(row0["mean_token_accuracy"]), 4)
                        if "mean_token_accuracy" in row0 and pd.notna(row0["mean_token_accuracy"])
                        else None,
                    }
                )
    pd.DataFrame(sft_step_rows).to_csv(OUT_TABLES / "03_sft_matched_step_loss_confound.csv", index=False)

    # 3. Quantifying EA-03 (TRAIN Unseeded `price_upper` & `product_prices` Group-Internal Noise)
    rng = np.random.default_rng(2026)
    n_range_priced_train = 0
    group8_distinct_price_upper_counts = []
    price_upper_cv_list = []
    for tid in train_tids:
        pricing = train_gt[tid]["pricing"]
        if len(pricing) >= 2 and float(pricing[1]) > float(pricing[0]):
            n_range_priced_train += 1
            p_mid = 0.5 * (float(pricing[0]) + float(pricing[1]))
        else:
            p_mid = float(pricing[0]) if pricing else 100.0
        cand = get_price_range_above(p_mid)
        # Draw G=8 independent rollouts' price_upper = max of 2 without replacement from cand
        draws = [max(rng.choice(cand, size=2, replace=False)) for _ in range(8)]
        group8_distinct_price_upper_counts.append(len(set(draws)))
        price_upper_cv_list.append(float(np.std(draws) / max(1.0, np.mean(draws))))

    ea03_noise_stats = {
        "train_total_tasks": len(train_tids),
        "range_priced_tasks_subject_to_restart_drift": n_range_priced_train,
        "range_priced_share": round(n_range_priced_train / len(train_tids), 4),
        "prob_G8_group_has_divergent_price_upper": round(
            float(np.mean([c > 1 for c in group8_distinct_price_upper_counts])), 4
        ),
        "mean_distinct_price_upper_values_per_G8_group": round(float(np.mean(group8_distinct_price_upper_counts)), 2),
        "mean_within_group_price_upper_cv": round(float(np.mean(price_upper_cv_list)), 4),
    }

    # 4. GRPO 400-Group Signal Density & SFT-Overlap Analysis
    grpo_groups = pd.read_csv(PHASE1_FINAL / "training_audit/grpo_groups.csv")
    grpo_steps = pd.read_csv(PHASE1_FINAL / "training_audit/grpo_steps.csv")
    grpo_summary = {}
    for route, grp in grpo_steps.groupby("route"):
        grpo_summary[str(route)] = {
            "n_steps": len(grp),
            "mean_reward_strict": round(float(grp["r_strict"].mean()), 4),
            "mean_r_succ": round(float(grp["r_succ"].mean()), 4),
            "mean_zero_std_frac": round(float(grp["zero_variance_group_fraction"].mean()), 4),
            "all_fail_groups_total": int(grp["inferred_all_fail_groups"].sum()),
            "all_succ_groups_total": int(grp["inferred_all_success_groups"].sum()),
            "mixed_informative_groups_total": int(grp["inferred_mixed_groups"].sum()),
            "mean_grad_norm": round(float(grp["trl_grad_norm"].mean()), 4),
            "mean_completion_length": round(float(grp["trl_completions_mean_length"].mean()), 1),
            "mean_invalid_rate": round(float(grp["invalid_rate"].mean()), 4),
        }

    # 5. Fixed-128 Head-to-Head Behavioral Divergence: E1 (8B SFT) vs 27B-512 vs 27B-1024diag
    p_e1_128 = (
        SHOP_RL_ROOT
        / "release-intake-20261125/t005-t014-fixed128-v1/extracted/sft-single-persona-fixed128-sanitized-v1/run/eval/episodes.jsonl"
    )
    p_27b_512 = (
        SHOP_RL_ROOT
        / "release-intake-20261125/t010-27b-reference-v1/extracted/sulab-qwen38-27b-fp8-128-single_persona-seed1/run/eval/episodes.jsonl"
    )
    p_27b_1024 = (
        SHOP_RL_ROOT
        / "release-intake-20261125/t010-27b-reference-v1/extracted/sulab-qwen38-27b-fp8-128-tokens1024-diagnostic/run/eval/episodes.jsonl"
    )

    def summarize_128_jsonl(path: Path) -> dict[str, dict]:
        out = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                tid = str(d["task_id"])
                acts = [str(a) for a in d["actions"]]
                prod_clicks = []
                n_back = 0
                n_detail = 0
                for a in acts:
                    if a.lower().startswith("click[") and a.endswith("]"):
                        arg = a[6:-1].strip().lower()
                        if arg.isdigit() and len(arg) >= 10:
                            prod_clicks.append(arg)
                        elif arg in {"< prev", "back to search"}:
                            n_back += 1
                        elif arg in {"description", "features", "reviews"}:
                            n_detail += 1
                out[tid] = {
                    "status": d["status"],
                    "steps": int(d["steps"]),
                    "r_succ": float(d["reward_metrics"]["r_succ"]),
                    "r_finish": float(d["reward_metrics"]["r_finish"]),
                    "r_attribute": float(d["reward_metrics"]["r_attribute"]),
                    "r_option": float(d["reward_metrics"]["r_option"]),
                    "clicked_target": tid.lower() in prod_clicks,
                    "n_distinct_products": len(set(prod_clicks)),
                    "n_back": n_back,
                    "n_detail": n_detail,
                    "gen_cap": int(d.get("generation_cap_count", 0)) > 0,
                }
        return out

    d_e1 = summarize_128_jsonl(p_e1_128)
    d_512 = summarize_128_jsonl(p_27b_512)
    d_1024 = summarize_128_jsonl(p_27b_1024)
    tids_128 = sorted(d_e1.keys())
    only_1024_wins = [t for t in tids_128 if d_e1[t]["r_succ"] == 0 and d_1024[t]["r_succ"] == 1]
    only_e1_wins = [t for t in tids_128 if d_e1[t]["r_succ"] == 1 and d_1024[t]["r_succ"] == 0]

    def agg_128(m_dict: dict[str, dict]) -> dict:
        vals = list(m_dict.values())
        clicked_t = [v for v in vals if v["clicked_target"]]
        return {
            "r_succ": round(float(np.mean([v["r_succ"] for v in vals])), 4),
            "r_finish": round(float(np.mean([v["r_finish"] for v in vals])), 4),
            "clicked_target_rate": round(float(np.mean([v["clicked_target"] for v in vals])), 4),
            "succ_given_clicked_target": round(
                float(np.mean([v["r_succ"] for v in clicked_t])) if clicked_t else 0.0, 4
            ),
            "multi_product_ge2_rate": round(float(np.mean([v["n_distinct_products"] >= 2 for v in vals])), 4),
            "backtrack_rate": round(float(np.mean([v["n_back"] >= 1 for v in vals])), 4),
            "detail_subpage_rate": round(float(np.mean([v["n_detail"] >= 1 for v in vals])), 4),
            "malformed_rate": round(float(np.mean([v["status"] == "malformed_action" for v in vals])), 4),
            "invalid_rate": round(float(np.mean([v["status"] == "invalid_action" for v in vals])), 4),
            "max_steps_rate": round(float(np.mean([v["status"] == "max_steps" for v in vals])), 4),
        }

    h2h_27b = {
        "n_paired": len(tids_128),
        "E1_8B_SFT": agg_128(d_e1),
        "Qwen3_8_27B_512tok": agg_128(d_512),
        "Qwen3_8_27B_1024tok_diag": agg_128(d_1024),
        "only_27B_1024_wins_n": len(only_1024_wins),
        "only_E1_wins_n": len(only_e1_wins),
        "on_30_tasks_where_27B1024_beats_E1": {
            "e1_had_clicked_target_but_failed_B1": sum(1 for t in only_1024_wins if d_e1[t]["clicked_target"]),
            "e1_never_clicked_target_B2_or_trap": sum(1 for t in only_1024_wins if not d_e1[t]["clicked_target"]),
            "m27b_inspected_multiple_products_to_win": sum(
                1 for t in only_1024_wins if d_1024[t]["n_distinct_products"] >= 2
            ),
            "m27b_inspected_detail_subpage_to_win": sum(1 for t in only_1024_wins if d_1024[t]["n_detail"] >= 1),
        },
        "on_16_tasks_where_E1_beats_27B1024": {
            "m27b_clicked_target_but_failed": sum(1 for t in only_e1_wins if d_1024[t]["clicked_target"]),
            "m27b_never_clicked_target": sum(1 for t in only_e1_wins if not d_1024[t]["clicked_target"]),
            "m27b_hit_1024_token_cap_malformed": sum(
                1 for t in only_e1_wins if d_1024[t]["status"] == "malformed_action"
            ),
        },
    }

    out_summary = {
        "teacher_exploratory_and_preference_assets": frozen_exploratory,
        "ea03_train_unseeded_price_noise": ea03_noise_stats,
        "grpo_step_metrics_summary": grpo_summary,
        "fixed128_e1_vs_27b1024_head_to_head": h2h_27b,
    }
    with open(OUT_TABLES / "03_teacher_grpo_27b_summary.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, ensure_ascii=False, indent=2)

    print("=== 03 Teacher Model Heterogeneity & Bias ===")
    print(df_tm.to_string(index=False))
    print("\n=== 03 TRAIN Pool Selection Bias & Unfrozen Assets ===")
    print(df_pool.to_string(index=False))
    print("\n=== 03 Summary JSON ===")
    print(json.dumps(out_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
