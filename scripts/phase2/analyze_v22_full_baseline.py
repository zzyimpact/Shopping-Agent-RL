#!/usr/bin/env python3
"""Master Phase II Harness V2.2 Full Dev-SP-256 Baseline Analytics Pipeline.

Directly reads native evaluation logs for Full-E0 (E0 Base) and Full-E1 (E1 SFT) on
`Dev-SP-256 v1.1` (256 tasks each, 512 total trajectories) under frozen Harness V2.2
(`v2.2-v2_default`, M5 OFF), performs:
  1. Complete run-identity, seed-alignment, and trace-integrity verification;
  2. Full aggregate metrics, termination breakdown, latency/cost percentiles (mean, P50,
     P90, P95, max), and Metal GPU / KV-cache telemetry;
  3. Paired per-task 2x2 contingency table, exact McNemar test, 10,000-resample Bootstrap
     95% CIs, and 256-row paired CSV;
  4. Fine-grained MECE failure decomposition (including post-target-reach failure and
     max_steps decomposition) for both runs and for the 4 paired quadrants (Both-Win,
     Only-E1, Only-E0, Both-Fail);
  5. Multi-dimensional capability slices (option complexity, single-value option groups,
     price jump risk, persona implicit requirements, BM25 retrieval difficulty, 9 domains,
     raw action validity, plus non-double-counted Smoke-32 / Dev-Rep-64 / Remaining-160);
  6. Behavioral deep-dive (search rewrites, candidate exploration & comparison, wrong-first-click
     backtracking/recovery, target abandonment, subpage visits, product vs option errors,
     and Catalog-Fine inspection of non-target purchases);
  7. Harness V2.2 specific audit (M1 normalizations, M3 single-value wording outcome,
     M4 alternating-search guard full trigger audit, M4 recovery rates, M5=0 verification);
  8. Explicit seed-checked descriptive comparison with WP6 V2.1 runs (strictly separated
     from paired V2.2 results).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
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

RUNS_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs")
E0_DIR = RUNS_ROOT / "e0-base-dev256-v2_2"
E1_DIR = RUNS_ROOT / "e1-sft-dev256-v2_2"
WP6_RUNS_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/wp6-local-runs")

CATALOG_PATH = Path(
    "/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"
)
DEV_256_JSONL = PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"
DEV_256_MANIFEST = PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1_manifest.json"
DEV_256_CPU_VER = PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1_cpu_env_verification.json"
SMOKE_32_JSONL = PROJECT_ROOT / "experiments/phase2/dev_sp_256/dev_smoke_32_v1.1.jsonl"
REP_64_JSONL = WP6_RUNS_ROOT / "dev_rep_64_disjoint_v1.1.jsonl"

OUT_ROOT = PROJECT_ROOT / "experiments/phase2/v22_full_baseline"

EXPECTED_FILE_SHA256 = "48b4ca7832826e447962824097e5f9756d4286a58be4edcd70ef28edfa50b424"
EXPECTED_IDS_SHA256 = "73265b788293f3b8c1d7d7e57f7601b2e90236d73e158ba61348222aad497fa7"
EXPECTED_HARNESS_VERSION = "v2.2-v2_default"
EXPECTED_HARNESS_SHA256 = "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def _dist_stats(values: list[float], digits: int = 2) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "p90": None, "p95": None, "min": None, "max": None, "sum": None}
    return {
        "mean": round(sum(values) / len(values), digits),
        "median": round(statistics.median(values), digits),
        "p90": round(_percentile(values, 90.0), digits),
        "p95": round(_percentile(values, 95.0), digits),
        "min": round(min(values), digits),
        "max": round(max(values), digits),
        "sum": round(sum(values), digits),
    }


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar test p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _bootstrap_ci_paired(diffs: list[float], n_boot: int = 10000, seed: int = 20261210) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return (round(lo, 6), round(hi, 6))


def _extract_action_kind_and_arg(act: str) -> tuple[str, str]:
    s = act.strip()
    m = re.match(r"^(search|click)\[(.*)\]$", s, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return ("other", s)
    return (m.group(1).lower(), m.group(2).strip())


def _is_asin(s: str) -> bool:
    return bool(re.fullmatch(r"\d{8,16}", s.strip()))


def _extract_behavioral_features(
    ep: Mapping[str, Any],
    turns: list[dict[str, Any]],
    cat_item: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Extract fine-grained behavioral & failure features from native episode + turns."""
    tid = str(ep["task_id"])
    st = str(ep.get("status") or "unknown")
    m = ep["reward_metrics"]
    actions = [str(a) for a in (ep.get("actions") or [])]

    searches: list[str] = []
    clicked_asins: list[str] = []
    subpage_clicks: list[str] = []
    nav_clicks: list[str] = []
    option_clicks: list[str] = []
    buy_clicks = 0
    for a in actions:
        kind, arg = _extract_action_kind_and_arg(a)
        arg_low = arg.lower()
        if kind == "search":
            searches.append(arg)
        elif kind == "click":
            if _is_asin(arg):
                clicked_asins.append(arg)
            elif arg_low in {"description", "features", "reviews"}:
                subpage_clicks.append(arg_low)
            elif arg_low in {"< prev", "back to search", "next >"}:
                nav_clicks.append(arg_low)
            elif arg_low == "buy now":
                buy_clicks += 1
            else:
                option_clicks.append(arg)

    unique_searches = list(dict.fromkeys(s.strip().lower() for s in searches))
    unique_asins = list(dict.fromkeys(clicked_asins))
    reached_target = tid in set(clicked_asins)
    first_clicked_asin = clicked_asins[0] if clicked_asins else None
    wrong_first_click = first_clicked_asin is not None and first_clicked_asin != tid
    # Backtracked after wrong first click: genuinely left first wrong product (back to search,
    # new search, another ASIN, or < prev from product page rather than returning from a subpage)
    backtracked_after_wrong_first = False
    if wrong_first_click:
        seen_first = False
        on_subpage = False
        for a in actions:
            kind, arg = _extract_action_kind_and_arg(a)
            arg_low = arg.lower()
            if not seen_first:
                if kind == "click" and arg == first_clicked_asin:
                    seen_first = True
                continue
            if kind == "click" and arg_low in {"description", "features", "reviews"}:
                on_subpage = True
                continue
            if kind == "click" and arg_low == "< prev":
                if on_subpage:
                    on_subpage = False
                    continue
                backtracked_after_wrong_first = True
                break
            if kind == "search" or (kind == "click" and arg_low == "back to search") or (
                kind == "click" and _is_asin(arg) and arg != first_clicked_asin
            ):
                backtracked_after_wrong_first = True
                break

    # Did agent click target, then later leave target (back to search / < prev / another ASIN)?
    abandoned_target = False
    if reached_target:
        seen_target = False
        for a in actions:
            kind, arg = _extract_action_kind_and_arg(a)
            if not seen_target:
                if kind == "click" and arg == tid:
                    seen_target = True
                continue
            if kind == "search" or (kind == "click" and arg.lower() == "back to search") or (
                kind == "click" and _is_asin(arg) and arg != tid
            ):
                abandoned_target = True
                break

    # Count target page visits vs non-target page visits
    n_target_clicks = sum(1 for x in clicked_asins if x == tid)
    n_non_target_clicks = sum(1 for x in clicked_asins if x != tid)

    # Fine-grained MECE outcome classification
    omitted_sv = 0
    omitted_mv = 0
    fine_outcome = "unknown"
    max_steps_subtype = None
    loop_mechanism = None
    if st in {"max_steps", "loop_aborted"}:
        if len(subpage_clicks) >= 4:
            loop_mechanism = "subpage_inspect_loop"
        elif len(searches) >= 4 and len(unique_asins) <= 1:
            loop_mechanism = "search_loop"
        elif len(clicked_asins) >= 4:
            loop_mechanism = "product_revisit_or_compare_loop"
        elif len(option_clicks) >= 4:
            loop_mechanism = "option_or_price_oscillation"
        else:
            loop_mechanism = "other_nav_loop"

    if m["r_succ"] == 1.0:
        fine_outcome = "success"
    elif st in {"invalid_action", "invalid_action_exhausted"}:
        last_obs = str(turns[-1].get("policy_observation_raw") or "") if turns else ""
        if "buy now" not in last_obs and "< prev" in last_obs and "back to search" in last_obs:
            fine_outcome = "invalid_subpage_buy_death"
        else:
            fine_outcome = "invalid_other_termination"
    elif st == "malformed_action":
        fine_outcome = "malformed_termination"
    elif st == "context_limit":
        fine_outcome = "context_limit_termination"
    elif st in {"max_steps", "loop_aborted"}:
        if reached_target:
            fine_outcome = "timeout_or_loop_after_reaching_target"
            # Classify WHY timed out after reaching target
            if len(unique_asins) >= 2:
                max_steps_subtype = "post_target_multi_product_wandering"
            elif len(subpage_clicks) >= 2:
                max_steps_subtype = "post_target_subpage_or_inspect_loop"
            elif len(option_clicks) >= 4:
                max_steps_subtype = "post_target_option_or_price_oscillation"
            else:
                max_steps_subtype = "post_target_search_or_nav_loop"
        else:
            fine_outcome = "timeout_or_loop_retrieval_miss"
            if len(unique_asins) >= 2:
                max_steps_subtype = "retrieval_miss_multi_product_wandering"
            elif len(unique_searches) <= 2 and len(searches) >= 4:
                max_steps_subtype = "retrieval_miss_repeat_search_loop"
            elif len(unique_searches) >= 3:
                max_steps_subtype = "retrieval_miss_query_rewrite_exhausted"
            else:
                max_steps_subtype = "retrieval_miss_other_loop"
    else:
        # terminal_unsuccessful (finished purchase, r_succ=0)
        tp = ep.get("terminal_purchase") or {}
        bought_asin = str(tp.get("purchased_asin") or "")
        bought_opts = tp.get("purchased_options") if isinstance(tp.get("purchased_options"), Mapping) else {}
        if bought_asin and bought_asin != tid:
            if reached_target:
                fine_outcome = "wrong_product_after_visiting_target"
            elif m.get("r_category", 0.0) == 1.0 and m.get("r_attribute", 0.0) == 1.0:
                fine_outcome = "wrong_product_same_cat_attr"
            else:
                fine_outcome = "wrong_product_purchased"
        elif m.get("r_price", 1.0) == 0.0 and m.get("r_option", 0.0) == 1.0:
            fine_outcome = "target_bought_price_violation_only"
        elif cat_item is not None:
            ins = (cat_item.get("instructions") or [{}])[0]
            goal_opts = extract_goal_options(ins)
            cust = cat_item.get("customization_options") or {}
            if len(bought_opts) < len(goal_opts):
                selected_vals_low = {str(v).strip().lower() for v in bought_opts.values()}
                for gopt in goal_opts:
                    if gopt.strip().lower() not in selected_vals_low:
                        if is_single_valid_option(gopt, cust):
                            omitted_sv += 1
                        else:
                            omitted_mv += 1
                if omitted_sv > 0 and omitted_mv == 0:
                    fine_outcome = "target_premature_buy_omitted_single_val_opt"
                else:
                    fine_outcome = "target_premature_buy_omitted_multi_val_opt"
            else:
                fine_outcome = "target_wrong_option_value_chosen"
        else:
            fine_outcome = "terminal_unsuccessful_other"

    # Extract turn-level raw error and intervention details
    raw_error_turns = 0
    interventions = Counter()
    alt_search_turns: list[dict[str, Any]] = []
    for t in turns:
        raw_cls = str(t.get("raw_action_class") or "")
        if raw_cls and not raw_cls.startswith("valid"):
            raw_error_turns += 1
        iv = t.get("harness_intervention")
        reason = t.get("intervention_reason")
        if iv:
            interventions[f"{iv}:{reason}" if reason else str(iv)] += 1
        if reason == "alternating_no_progress_search" or iv == "blocked_repeat_search":
            alt_search_turns.append({
                "task_id": tid,
                "turn": t.get("turn"),
                "env_step": t.get("env_step"),
                "intervention": iv,
                "reason": reason,
                "raw_extracted_action": t.get("raw_extracted_action"),
                "execution_outcome": t.get("execution_outcome"),
            })

    return {
        "fine_outcome": fine_outcome,
        "max_steps_subtype": max_steps_subtype,
        "loop_mechanism": loop_mechanism,
        "omitted_single_val_groups": omitted_sv,
        "omitted_multi_val_groups": omitted_mv,
        "n_searches": len(searches),
        "n_unique_searches": len(unique_searches),
        "rewrote_search": len(unique_searches) >= 2,
        "n_product_clicks": len(clicked_asins),
        "n_unique_products": len(unique_asins),
        "compared_multi_products": len(unique_asins) >= 2,
        "reached_target": reached_target,
        "n_target_clicks": n_target_clicks,
        "n_non_target_clicks": n_non_target_clicks,
        "first_clicked_asin": first_clicked_asin,
        "wrong_first_click": wrong_first_click,
        "backtracked_after_wrong_first": backtracked_after_wrong_first,
        "recovered_after_wrong_first": wrong_first_click and m["r_succ"] == 1.0,
        "abandoned_target": abandoned_target,
        "n_subpage_clicks": len(subpage_clicks),
        "visited_subpage": len(subpage_clicks) > 0,
        "n_nav_clicks": len(nav_clicks),
        "n_option_clicks": len(option_clicks),
        "raw_error_turns": raw_error_turns,
        "has_raw_error": raw_error_turns > 0,
        "interventions_detail": dict(interventions),
        "alt_search_turns": alt_search_turns,
        "searches": searches,
        "unique_asins": unique_asins,
    }


def _check_integrity(e0_dir: Path, e1_dir: Path, expected_ids: list[str]) -> dict[str, Any]:
    e0_eps = _read_jsonl(e0_dir / "eval/episodes.jsonl")
    e1_eps = _read_jsonl(e1_dir / "eval/episodes.jsonl")
    e0_turns = _read_jsonl(e0_dir / "eval/turns.jsonl")
    e1_turns = _read_jsonl(e1_dir / "eval/turns.jsonl")
    e0_resps = _read_jsonl(e0_dir / "eval/responses.jsonl")
    e1_resps = _read_jsonl(e1_dir / "eval/responses.jsonl")
    e0_id = json.loads((e0_dir / "eval/eval_identity.json").read_text(encoding="utf-8"))
    e1_id = json.loads((e1_dir / "eval/eval_identity.json").read_text(encoding="utf-8"))
    e0_man = json.loads((e0_dir / "run_manifest.json").read_text(encoding="utf-8"))
    e1_man = json.loads((e1_dir / "run_manifest.json").read_text(encoding="utf-8"))
    e0_sum = json.loads((e0_dir / "eval/summary.json").read_text(encoding="utf-8"))
    e1_sum = json.loads((e1_dir / "eval/summary.json").read_text(encoding="utf-8"))

    e0_ids = [str(r["task_id"]) for r in e0_eps]
    e1_ids = [str(r["task_id"]) for r in e1_eps]
    e0_seeds = [(r["manifest_index"], r["episode_seed"]) for r in e0_eps]
    e1_seeds = [(r["manifest_index"], r["episode_seed"]) for r in e1_eps]

    shared_keys = [
        "scenario",
        "reward_alpha",
        "max_action_steps",
        "effective_max_generation_turns",
        "base_seed",
        "start_index",
        "task_count",
        "harness",
        "harness_config",
        "task_manifest",
        "task_manifest_sha256",
        "generation_config",
        "diagnostic_only",
        "merge_into_formal_results",
        "env_protocol_version",
        "env_action_parser_version",
        "env_rng_mode",
        "env_train_rng",
        "env_single_threaded",
        "env_catalog_sha256",
        "env_custom_manifest_sha256",
        "env_dev_overlay_count",
        "env_dev_overlay_file_sha256",
        "env_dev_overlay_task_ids_sha256",
        "env_dev_overlay_visible_content_sha256",
        "env_dev_overlay_gt_fingerprints_sha256",
    ]
    mismatched_identity_keys = [k for k in shared_keys if e0_id.get(k) != e1_id.get(k)]

    checks = {
        "e0_episode_count_256": len(e0_eps) == 256,
        "e1_episode_count_256": len(e1_eps) == 256,
        "e0_unique_256": len(set(e0_ids)) == 256,
        "e1_unique_256": len(set(e1_ids)) == 256,
        "e0_exact_manifest_order": e0_ids == expected_ids,
        "e1_exact_manifest_order": e1_ids == expected_ids,
        "paired_seeds_exact_match": e0_seeds == e1_seeds and e0_seeds == [(i, i + 1) for i in range(256)],
        "dataset_file_sha256_match": e0_id.get("task_manifest_sha256") == EXPECTED_FILE_SHA256,
        "dataset_ids_sha256_match": e0_id.get("env_dev_overlay_task_ids_sha256") == EXPECTED_IDS_SHA256,
        "harness_version_v2_2_default": (e0_id.get("harness") or {}).get("harness_version") == EXPECTED_HARNESS_VERSION,
        "harness_config_sha256_match": (e0_id.get("harness") or {}).get("harness_config_sha256") == EXPECTED_HARNESS_SHA256,
        "m5_buy_guard_off": (e0_id.get("harness_config") or {}).get("buy_guard_mode") == "off",
        "m4_alt_search_on": (e0_id.get("harness_config") or {}).get("enable_m4_alternating_search_guard") is True,
        "diagnostic_only_true": e0_id.get("diagnostic_only") is True and e1_id.get("diagnostic_only") is True,
        "merge_into_formal_false": e0_id.get("merge_into_formal_results") is False and e1_id.get("merge_into_formal_results") is False,
        "shared_identity_exact_match": len(mismatched_identity_keys) == 0,
        "same_git_commit": e0_man.get("git_commit") == e1_man.get("git_commit"),
        "zero_infra_errors": (
            e0_sum["diagnostics"]["infrastructure_errors"] == 0
            and e1_sum["diagnostics"]["infrastructure_errors"] == 0
            and e0_sum["diagnostics"]["error_count"] == 0
            and e1_sum["diagnostics"]["error_count"] == 0
            and not (e0_dir / "eval/errors.jsonl").exists()
            and not (e1_dir / "eval/errors.jsonl").exists()
        ),
        "e0_turns_cover_all_256": len({str(t["task_id"]) for t in e0_turns}) == 256,
        "e1_turns_cover_all_256": len({str(t["task_id"]) for t in e1_turns}) == 256,
        "e0_responses_cover_all_256": len({str(r["task_id"]) for r in e0_resps}) == 256,
        "e1_responses_cover_all_256": len({str(r["task_id"]) for r in e1_resps}) == 256,
        "distinct_models": e0_id.get("model_path") != e1_id.get("model_path"),
    }
    return {
        "all_passed": all(checks.values()),
        "checks": checks,
        "mismatched_identity_keys": mismatched_identity_keys,
        "git_commit": e0_man.get("git_commit"),
        "counts": {
            "e0_episodes": len(e0_eps),
            "e0_turns": len(e0_turns),
            "e0_responses": len(e0_resps),
            "e1_episodes": len(e1_eps),
            "e1_turns": len(e1_turns),
            "e1_responses": len(e1_resps),
        },
        "e0_model": {
            "model_path": e0_id.get("model_path"),
            "conversion_identity": (e0_id.get("inference_backend") or {}).get("conversion_identity"),
        },
        "e1_model": {
            "model_path": e1_id.get("model_path"),
            "conversion_identity": (e1_id.get("inference_backend") or {}).get("conversion_identity"),
        },
    }


def _telemetry(run_dir: Path, eps: list[dict[str, Any]], resps: list[dict[str, Any]]) -> dict[str, Any]:
    summ = json.loads((run_dir / "eval/summary.json").read_text(encoding="utf-8"))
    ident = json.loads((run_dir / "eval/eval_identity.json").read_text(encoding="utf-8"))
    diag = summ["diagnostics"]
    wall_s = [float(e["wall_time_s"]) for e in eps]
    gen_s = [float(e["generation_time_s"]) for e in eps]
    env_s = [float(e["environment_wait_s"]) for e in eps]
    steps = [float(e["steps"]) for e in eps]
    gens = [float(e["generation_count"]) for e in eps]
    in_toks = [float(e["input_tokens"]) for e in eps]
    out_toks = [float(e["generated_tokens"]) for e in eps]
    full_toks = [float(e["full_trajectory_tokens"]) for e in eps if e.get("full_trajectory_tokens") is not None]

    peak_mems = [float(r["peak_memory_gb"]) for r in resps if r.get("peak_memory_gb") is not None]
    prompt_tps = [float(r["prompt_tps"]) for r in resps if r.get("prompt_tps") is not None]
    gen_tps = [float(r["generation_tps"]) for r in resps if r.get("generation_tps") is not None]
    kv_reused = [int(r["kv_cache_reused_tokens"]) for r in resps if r.get("kv_cache_reused_tokens") is not None]
    kv_prefill = [int(r["kv_cache_prefill_tokens"]) for r in resps if r.get("kv_cache_prefill_tokens") is not None]
    total_reused = sum(kv_reused)
    total_prefill = sum(kv_prefill)

    return {
        "episodes": summ["episodes"],
        "complete": summ["complete"],
        "metrics": summ["metrics"],
        "status_counts": summ["status_counts"],
        "harness_version": (ident.get("harness") or {}).get("harness_version"),
        "harness_config_sha256": (ident.get("harness") or {}).get("harness_config_sha256"),
        "invocation_wall_s": round(float(diag["invocation_wall_s"]), 2),
        "completed_episode_wall_s": round(float(diag["completed_episode_wall_s"]), 2),
        "total_generation_time_s": round(float(diag["total_generation_time_s"]), 2),
        "total_environment_wait_s": round(float(diag["total_environment_wait_s"]), 2),
        "generation_share_of_wall_pct": round(
            100.0 * float(diag["total_generation_time_s"]) / float(diag["completed_episode_wall_s"]), 2
        ),
        "trajectories_per_hour_episode_wall": round(float(diag["trajectories_per_hour"]), 2),
        "trajectories_per_hour_invocation": round(256.0 / float(diag["invocation_wall_s"]) * 3600.0, 2),
        "generation_tokens_per_second": round(float(diag["generation_tokens_per_second"]), 2),
        "wall_time_s_dist": _dist_stats(wall_s, 2),
        "generation_time_s_dist": _dist_stats(gen_s, 2),
        "env_wait_s_dist": _dist_stats(env_s, 3),
        "steps_dist": _dist_stats(steps, 2),
        "generation_count_dist": _dist_stats(gens, 2),
        "input_tokens_dist": _dist_stats(in_toks, 1),
        "generated_tokens_dist": _dist_stats(out_toks, 1),
        "full_trajectory_tokens_dist": _dist_stats(full_toks, 1),
        "total_input_tokens": int(diag["total_input_tokens"]),
        "total_generated_tokens": int(diag["total_generated_tokens"]),
        "total_local_interventions": int(diag["total_local_intervention_count"]),
        "total_normalized_actions": int(diag["total_normalized_action_count"]),
        "generation_cap_count": int(diag["total_generation_cap_count"]),
        "context_window_cap_count": int(diag["total_context_window_cap_count"]),
        "infrastructure_errors": int(diag["infrastructure_errors"]),
        "model_load_s": (ident.get("inference_backend") or {}).get("model_load_s"),
        "active_mem_gb_after_load": (ident.get("inference_backend") or {}).get("active_memory_gb_after_load"),
        "peak_memory_gb_dist": _dist_stats(peak_mems, 3),
        "prompt_tps_dist": _dist_stats(prompt_tps, 2),
        "generation_tps_dist": _dist_stats(gen_tps, 2),
        "kv_cache_reuse_ratio_pct": round(100.0 * total_reused / max(1, total_reused + total_prefill), 2),
        "kv_cache_total_reused_tokens": total_reused,
        "kv_cache_total_prefill_tokens": total_prefill,
    }


def _slice_metrics(
    task_ids: list[str],
    e0_by_id: Mapping[str, Mapping[str, Any]],
    e1_by_id: Mapping[str, Mapping[str, Any]],
    e0_beh: Mapping[str, Mapping[str, Any]],
    e1_beh: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    n = len(task_ids)
    if n == 0:
        return {"n": 0}
    e0_succ = [int(e0_by_id[t]["reward_metrics"]["r_succ"] == 1.0) for t in task_ids]
    e1_succ = [int(e1_by_id[t]["reward_metrics"]["r_succ"] == 1.0) for t in task_ids]
    both_win = sum(1 for a, b in zip(e0_succ, e1_succ) if a == 1 and b == 1)
    only_e1 = sum(1 for a, b in zip(e0_succ, e1_succ) if a == 0 and b == 1)
    only_e0 = sum(1 for a, b in zip(e0_succ, e1_succ) if a == 1 and b == 0)
    both_fail = sum(1 for a, b in zip(e0_succ, e1_succ) if a == 0 and b == 0)
    diffs = [b - a for a, b in zip(e0_succ, e1_succ)]
    return {
        "n": n,
        "e0_r_succ": round(sum(e0_succ) / n, 6),
        "e0_succ_count": sum(e0_succ),
        "e1_r_succ": round(sum(e1_succ) / n, 6),
        "e1_succ_count": sum(e1_succ),
        "delta_e1_minus_e0": round((sum(e1_succ) - sum(e0_succ)) / n, 6),
        "both_win": both_win,
        "only_e1": only_e1,
        "only_e0": only_e0,
        "both_fail": both_fail,
        "mcnemar_p": round(_exact_mcnemar_p(only_e1, only_e0), 6),
        "bootstrap_95ci": _bootstrap_ci_paired(diffs, n_boot=4000, seed=101 + n),
        "e0_r_finish": round(sum(e0_by_id[t]["reward_metrics"]["r_finish"] for t in task_ids) / n, 6),
        "e1_r_finish": round(sum(e1_by_id[t]["reward_metrics"]["r_finish"] for t in task_ids) / n, 6),
        "e0_r_strict": round(sum(e0_by_id[t]["reward_metrics"]["r_strict"] for t in task_ids) / n, 6),
        "e1_r_strict": round(sum(e1_by_id[t]["reward_metrics"]["r_strict"] for t in task_ids) / n, 6),
        "e0_r_option": round(sum(e0_by_id[t]["reward_metrics"]["r_option"] for t in task_ids) / n, 6),
        "e1_r_option": round(sum(e1_by_id[t]["reward_metrics"]["r_option"] for t in task_ids) / n, 6),
        "e0_r_attribute": round(sum(e0_by_id[t]["reward_metrics"]["r_attribute"] for t in task_ids) / n, 6),
        "e1_r_attribute": round(sum(e1_by_id[t]["reward_metrics"]["r_attribute"] for t in task_ids) / n, 6),
        "e0_r_price": round(sum(e0_by_id[t]["reward_metrics"]["r_price"] for t in task_ids) / n, 6),
        "e1_r_price": round(sum(e1_by_id[t]["reward_metrics"]["r_price"] for t in task_ids) / n, 6),
        "e0_target_reach": round(sum(1 for t in task_ids if e0_beh[t]["reached_target"]) / n, 6),
        "e1_target_reach": round(sum(1 for t in task_ids if e1_beh[t]["reached_target"]) / n, 6),
        "e0_mean_steps": round(sum(e0_by_id[t]["steps"] for t in task_ids) / n, 3),
        "e1_mean_steps": round(sum(e1_by_id[t]["steps"] for t in task_ids) / n, 3),
        "e0_max_steps_count": sum(1 for t in task_ids if e0_by_id[t]["status"] == "max_steps"),
        "e1_max_steps_count": sum(1 for t in task_ids if e1_by_id[t]["status"] == "max_steps"),
    }


def _wp6_cross_version_descriptive(
    e0_v22_by_id: Mapping[str, Mapping[str, Any]],
    e1_v22_by_id: Mapping[str, Mapping[str, Any]],
    e0_v22_beh: Mapping[str, Mapping[str, Any]],
    e1_v22_beh: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Descriptive comparison with WP6 V2.1 runs, with explicit seed-overlap verification."""
    wp6_runs = {
        "WP6-B_E1_V2.1_Smoke32": WP6_RUNS_ROOT / "wp6-b-e1-v2_default-smoke32/eval/episodes.jsonl",
        "WP6-E2_E0_V2.1_Smoke32": WP6_RUNS_ROOT / "wp6-e2-e0-v2_default-smoke32/eval/episodes.jsonl",
        "WP6-F2_E1_V2.1_Rep64": WP6_RUNS_ROOT / "wp6-f2-e1-v2_default-rep64/eval/episodes.jsonl",
        "WP6-A_E1_V1_Smoke32": WP6_RUNS_ROOT / "wp6-a-e1-v1-smoke32/eval/episodes.jsonl",
        "WP6-F1_E1_V1_Rep64": WP6_RUNS_ROOT / "wp6-f1-e1-v1-rep64/eval/episodes.jsonl",
    }
    out: dict[str, Any] = {
        "methodological_note": (
            "Cross-version comparison between WP6 (V2.1 on Smoke-32/Rep-64 manifests) and "
            "Full-Baseline (V2.2 on Dev-SP-256 manifest) is DESCRIPTIVE ONLY, because "
            "`per_episode_manifest_index_v1` assigns different episode seeds when manifest indices differ."
        ),
        "comparisons": {},
    }
    for name, path in wp6_runs.items():
        if not path.is_file():
            continue
        rows = _read_jsonl(path)
        tids = [str(r["task_id"]) for r in rows]
        is_e0 = "_E0_" in name
        v22_map = e0_v22_by_id if is_e0 else e1_v22_by_id
        v22_beh = e0_v22_beh if is_e0 else e1_v22_beh
        same_seed_count = sum(
            1 for r in rows if int(r["episode_seed"]) == int(v22_map[str(r["task_id"])]["episode_seed"])
        )
        wp6_succ = sum(1 for r in rows if r["reward_metrics"]["r_succ"] == 1.0)
        v22_succ = sum(1 for t in tids if v22_map[t]["reward_metrics"]["r_succ"] == 1.0)
        wp6_opt = sum(r["reward_metrics"]["r_option"] for r in rows) / len(rows)
        v22_opt = sum(v22_map[t]["reward_metrics"]["r_option"] for t in tids) / len(tids)
        wp6_fin = sum(r["reward_metrics"]["r_finish"] for r in rows) / len(rows)
        v22_fin = sum(v22_map[t]["reward_metrics"]["r_finish"] for t in tids) / len(tids)
        wp6_steps = sum(r["steps"] for r in rows) / len(rows)
        v22_steps = sum(v22_map[t]["steps"] for t in tids) / len(tids)
        # Single-val omission count in V2.2 on this subset
        v22_sv_omit = sum(
            1 for t in tids if v22_beh[t]["fine_outcome"] == "target_premature_buy_omitted_single_val_opt"
        )
        out["comparisons"][name] = {
            "n": len(rows),
            "same_episode_seed_count": same_seed_count,
            "seed_mismatch_count": len(rows) - same_seed_count,
            "wp6_r_succ": round(wp6_succ / len(rows), 6),
            "wp6_succ_count": wp6_succ,
            "v22_full_slice_r_succ": round(v22_succ / len(tids), 6),
            "v22_full_slice_succ_count": v22_succ,
            "descriptive_delta_v22_minus_wp6": round((v22_succ - wp6_succ) / len(tids), 6),
            "wp6_r_option": round(wp6_opt, 6),
            "v22_full_slice_r_option": round(v22_opt, 6),
            "wp6_r_finish": round(wp6_fin, 6),
            "v22_full_slice_r_finish": round(v22_fin, 6),
            "wp6_mean_steps": round(wp6_steps, 3),
            "v22_full_slice_mean_steps": round(v22_steps, 3),
            "v22_omitted_single_val_opt_count": v22_sv_omit,
        }
    return out


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    eval_v2_dir = OUT_ROOT / "eval_v2_reports"
    eval_v2_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen Dev-SP-256 v1.1 metadata
    dev_rows = _read_jsonl(DEV_256_JSONL)
    expected_ids = [str(r["task_id"]) for r in dev_rows]
    dev_by_id = {str(r["task_id"]): r for r in dev_rows}
    manifest_doc = json.loads(DEV_256_MANIFEST.read_text(encoding="utf-8"))
    man_by_id = {str(t["task_id"]): t for t in manifest_doc["tasks"]}
    cpu_ver_doc = json.loads(DEV_256_CPU_VER.read_text(encoding="utf-8"))
    cpu_ver_by_id = {str(r["task_id"]): r for r in cpu_ver_doc["results"]}
    smoke_ids = {str(r["task_id"]) for r in _read_jsonl(SMOKE_32_JSONL)}
    rep64_ids = {str(r["task_id"]) for r in _read_jsonl(REP_64_JSONL)} if REP_64_JSONL.is_file() else set()

    # Load Catalog-Fine & Eval V2 task features
    feats = load_catalog_task_features(CATALOG_PATH)
    cat_raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    cat_by_id = {str(it["asin"]): it for it in cat_raw}

    # 1. Integrity & pairing audit
    integrity = _check_integrity(E0_DIR, E1_DIR, expected_ids)
    (OUT_ROOT / "integrity_audit.json").write_text(
        json.dumps(integrity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not integrity["all_passed"]:
        print("ERROR: Integrity checks failed!", json.dumps(integrity["checks"], indent=2))
        return 1

    # Load native runs via Eval V2 loader
    e0_run = load_eval_run(E0_DIR / "eval", label="Full-E0-Base-V2.2")
    e1_run = load_eval_run(E1_DIR / "eval", label="Full-E1-SFT-V2.2")
    e0_eps = _read_jsonl(E0_DIR / "eval/episodes.jsonl")
    e1_eps = _read_jsonl(E1_DIR / "eval/episodes.jsonl")
    e0_resps = _read_jsonl(E0_DIR / "eval/responses.jsonl")
    e1_resps = _read_jsonl(E1_DIR / "eval/responses.jsonl")
    e0_by_id = {str(e["task_id"]): e for e in e0_eps}
    e1_by_id = {str(e["task_id"]): e for e in e1_eps}

    # Official Eval V2 single & paired reports
    e0_single = summarize_single_run(e0_run, task_features=feats)
    e0_single.pop("_classified", None)
    e1_single = summarize_single_run(e1_run, task_features=feats)
    e1_single.pop("_classified", None)
    paired_eval_v2 = compare_eval_runs(e0_run, e1_run, task_features=feats)
    (eval_v2_dir / "full_e0_single_eval_v2.json").write_text(
        json.dumps(e0_single, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (eval_v2_dir / "full_e1_single_eval_v2.json").write_text(
        json.dumps(e1_single, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (eval_v2_dir / "full_dev256_v22_E0_vs_E1.json").write_text(
        json.dumps(paired_eval_v2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (eval_v2_dir / "full_dev256_v22_E0_vs_E1.md").write_text(
        render_markdown_report(paired_eval_v2), encoding="utf-8"
    )

    # 2. Telemetry
    e0_tel = _telemetry(E0_DIR, e0_eps, e0_resps)
    e1_tel = _telemetry(E1_DIR, e1_eps, e1_resps)

    # 3. Extract behavioral features per task
    e0_beh = {
        tid: _extract_behavioral_features(e0_by_id[tid], e0_run.turns_by_task.get(tid, []), cat_by_id.get(tid))
        for tid in expected_ids
    }
    e1_beh = {
        tid: _extract_behavioral_features(e1_by_id[tid], e1_run.turns_by_task.get(tid, []), cat_by_id.get(tid))
        for tid in expected_ids
    }

    # 4. Paired 2x2 contingency, Bootstrap CIs (10,000 resamples) for all metrics & costs
    quadrants: dict[str, list[str]] = {"both_win": [], "only_e1": [], "only_e0": [], "both_fail": []}
    for tid in expected_ids:
        a = e0_by_id[tid]["reward_metrics"]["r_succ"] == 1.0
        b = e1_by_id[tid]["reward_metrics"]["r_succ"] == 1.0
        if a and b:
            quadrants["both_win"].append(tid)
        elif (not a) and b:
            quadrants["only_e1"].append(tid)
        elif a and (not b):
            quadrants["only_e0"].append(tid)
        else:
            quadrants["both_fail"].append(tid)

    paired_deltas: dict[str, Any] = {}
    for mk in ("r_succ", "r_strict", "r_loose", "r_finish", "r_category", "r_attribute", "r_option", "r_price"):
        diffs = [float(e1_by_id[t]["reward_metrics"][mk]) - float(e0_by_id[t]["reward_metrics"][mk]) for t in expected_ids]
        paired_deltas[mk] = {
            "e0_mean": round(sum(e0_by_id[t]["reward_metrics"][mk] for t in expected_ids) / 256.0, 6),
            "e1_mean": round(sum(e1_by_id[t]["reward_metrics"][mk] for t in expected_ids) / 256.0, 6),
            "delta_e1_minus_e0": round(sum(diffs) / 256.0, 6),
            "bootstrap_95ci": _bootstrap_ci_paired(diffs, n_boot=10000, seed=2026),
        }
    for ck in ("steps", "generation_count", "wall_time_s", "generation_time_s", "input_tokens", "generated_tokens"):
        diffs = [float(e1_by_id[t][ck]) - float(e0_by_id[t][ck]) for t in expected_ids]
        paired_deltas[ck] = {
            "e0_mean": round(sum(float(e0_by_id[t][ck]) for t in expected_ids) / 256.0, 3),
            "e1_mean": round(sum(float(e1_by_id[t][ck]) for t in expected_ids) / 256.0, 3),
            "delta_e1_minus_e0": round(sum(diffs) / 256.0, 3),
            "bootstrap_95ci": _bootstrap_ci_paired(diffs, n_boot=10000, seed=2027),
        }

    # 5. Fine-grained failure breakdown & quadrant analysis
    def _summarize_behavior(tids: list[str], beh_map: Mapping[str, Mapping[str, Any]], ep_map: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        n = len(tids)
        if n == 0:
            return {"n": 0}
        fc = Counter(beh_map[t]["fine_outcome"] for t in tids)
        ms_sub = Counter(beh_map[t]["max_steps_subtype"] for t in tids if beh_map[t]["max_steps_subtype"])
        loop_mech = Counter(beh_map[t]["loop_mechanism"] for t in tids if beh_map[t]["loop_mechanism"])
        sub_loop_reached_target = sum(
            1 for t in tids if beh_map[t]["loop_mechanism"] == "subpage_inspect_loop" and beh_map[t]["reached_target"]
        )
        iv_det = Counter()
        for t in tids:
            iv_det.update(beh_map[t]["interventions_detail"])
        wfc = [t for t in tids if beh_map[t]["wrong_first_click"]]
        reached = [t for t in tids if beh_map[t]["reached_target"]]
        abandoned = [t for t in reached if beh_map[t]["abandoned_target"]]
        abandoned_fail = [t for t in abandoned if ep_map[t]["reward_metrics"]["r_succ"] == 0.0]
        rewrote = [t for t in tids if beh_map[t]["rewrote_search"]]
        multi_prod = [t for t in tids if beh_map[t]["compared_multi_products"]]
        subpage = [t for t in tids if beh_map[t]["visited_subpage"]]
        return {
            "n": n,
            "fine_outcomes": dict(sorted(fc.items(), key=lambda x: (-x[1], x[0]))),
            "max_steps_subtypes": dict(sorted(ms_sub.items(), key=lambda x: (-x[1], x[0]))),
            "loop_mechanisms": dict(sorted(loop_mech.items(), key=lambda x: (-x[1], x[0]))),
            "subpage_inspect_loop_reached_target_count": sub_loop_reached_target,
            "interventions_detail": dict(sorted(iv_det.items(), key=lambda x: (-x[1], x[0]))),
            "mean_searches": round(sum(beh_map[t]["n_searches"] for t in tids) / n, 3),
            "mean_unique_searches": round(sum(beh_map[t]["n_unique_searches"] for t in tids) / n, 3),
            "search_rewrite_rate": round(len(rewrote) / n, 4),
            "search_rewrite_count": len(rewrote),
            "mean_product_clicks": round(sum(beh_map[t]["n_product_clicks"] for t in tids) / n, 3),
            "mean_unique_products": round(sum(beh_map[t]["n_unique_products"] for t in tids) / n, 3),
            "multi_product_compare_rate": round(len(multi_prod) / n, 4),
            "multi_product_compare_count": len(multi_prod),
            "target_reach_count": len(reached),
            "target_reach_rate": round(len(reached) / n, 4),
            "p_succ_given_target_reached": round(
                sum(1 for t in reached if ep_map[t]["reward_metrics"]["r_succ"] == 1.0) / max(1, len(reached)), 4
            ),
            "abandoned_target_count": len(abandoned),
            "abandoned_target_rate_given_reached": round(len(abandoned) / max(1, len(reached)), 4),
            "abandoned_target_and_failed_count": len(abandoned_fail),
            "wrong_first_click_count": len(wfc),
            "backtrack_given_wrong_first_count": sum(1 for t in wfc if beh_map[t]["backtracked_after_wrong_first"]),
            "backtrack_given_wrong_first_rate": round(
                sum(1 for t in wfc if beh_map[t]["backtracked_after_wrong_first"]) / max(1, len(wfc)), 4
            ),
            "recover_given_wrong_first_count": sum(1 for t in wfc if beh_map[t]["recovered_after_wrong_first"]),
            "recover_given_wrong_first_rate": round(
                sum(1 for t in wfc if beh_map[t]["recovered_after_wrong_first"]) / max(1, len(wfc)), 4
            ),
            "subpage_visit_count": len(subpage),
            "subpage_visit_rate": round(len(subpage) / n, 4),
            "mean_subpage_clicks": round(sum(beh_map[t]["n_subpage_clicks"] for t in tids) / n, 3),
            "omitted_single_val_opt_episodes": sum(
                1 for t in tids if beh_map[t]["fine_outcome"] == "target_premature_buy_omitted_single_val_opt"
            ),
            "omitted_multi_val_opt_episodes": sum(
                1 for t in tids if beh_map[t]["fine_outcome"] == "target_premature_buy_omitted_multi_val_opt"
            ),
        }

    behavior_summary = {
        "full_e0": _summarize_behavior(expected_ids, e0_beh, e0_by_id),
        "full_e1": _summarize_behavior(expected_ids, e1_beh, e1_by_id),
        "quadrant_only_e1_e0_failures": _summarize_behavior(quadrants["only_e1"], e0_beh, e0_by_id),
        "quadrant_only_e0_e1_failures": _summarize_behavior(quadrants["only_e0"], e1_beh, e1_by_id),
        "quadrant_both_fail_e0": _summarize_behavior(quadrants["both_fail"], e0_beh, e0_by_id),
        "quadrant_both_fail_e1": _summarize_behavior(quadrants["both_fail"], e1_beh, e1_by_id),
    }

    # 6. Capability slices
    slice_defs: dict[str, dict[str, list[str]]] = {}

    # Option complexity
    slice_defs["option_complexity"] = {
        "single_opt": [t for t in expected_ids if int(man_by_id[t]["n_goal_opts"]) <= 1],
        "multi_opt": [t for t in expected_ids if int(man_by_id[t]["n_goal_opts"]) >= 2],
    }

    # Single-value goal option presence (from auto_validation option_cues + manifest)
    has_sv_goal = []
    no_sv_goal = []
    for t in expected_ids:
        cues = (dev_by_id[t].get("auto_validation") or {}).get("option_cues") or []
        if any(c.get("is_single_valid_group") for c in cues) or man_by_id[t].get("has_single_val_group"):
            has_sv_goal.append(t)
        else:
            no_sv_goal.append(t)
    slice_defs["single_value_option_group"] = {
        "has_single_val_group": has_sv_goal,
        "multi_val_groups_only": no_sv_goal,
    }

    # Price jump risk
    slice_defs["price_jump_risk"] = {
        "opt_exceeds_budget": [t for t in expected_ids if bool(feats[t].get("opt_exceeds_budget"))],
        "within_budget": [t for t in expected_ids if not bool(feats[t].get("opt_exceeds_budget"))],
    }
    slice_defs["price_jump_risk_p1_aligned"] = {
        "opt_exceeds_budget_102pct": [t for t in expected_ids if bool(feats[t].get("opt_exceeds_budget_p1_aligned"))],
        "within_budget_102pct": [t for t in expected_ids if not bool(feats[t].get("opt_exceeds_budget_p1_aligned"))],
    }

    # Persona implicit requirements
    slice_defs["persona_implicit_options"] = {
        "has_implicit_persona_opt": [
            t for t in expected_ids if int((dev_by_id[t].get("auto_validation") or {}).get("n_opts_implicit_in_persona") or 0) > 0
        ],
        "no_implicit_persona_opt": [
            t for t in expected_ids if int((dev_by_id[t].get("auto_validation") or {}).get("n_opts_implicit_in_persona") or 0) == 0
        ],
    }
    slice_defs["persona_implicit_attrs"] = {
        "attrs_in_persona_0": [
            t for t in expected_ids if int((dev_by_id[t].get("auto_validation") or {}).get("n_attrs_in_persona_only") or 0) == 0
        ],
        "attrs_in_persona_1": [
            t for t in expected_ids if int((dev_by_id[t].get("auto_validation") or {}).get("n_attrs_in_persona_only") or 0) == 1
        ],
        "attrs_in_persona_2plus": [
            t for t in expected_ids if int((dev_by_id[t].get("auto_validation") or {}).get("n_attrs_in_persona_only") or 0) >= 2
        ],
    }

    # Retrieval difficulty (BM25 blind_kw0_bm25_rank and blind_inst_simple_bm25_rank)
    def _rank_bucket(rank: int | None) -> str:
        if rank is None or rank <= 0:
            return "not_in_top20"
        if rank == 1:
            return "rank_1"
        if rank <= 5:
            return "rank_2_to_5"
        if rank <= 20:
            return "rank_6_to_20"
        return "not_in_top20"

    ret_kw0: dict[str, list[str]] = defaultdict(list)
    ret_inst: dict[str, list[str]] = defaultdict(list)
    for t in expected_ids:
        cv = cpu_ver_by_id.get(t) or {}
        ret_kw0[_rank_bucket(cv.get("blind_kw0_bm25_rank"))].append(t)
        ret_inst[_rank_bucket(cv.get("blind_inst_simple_bm25_rank"))].append(t)
    slice_defs["retrieval_difficulty_blind_kw0"] = {
        k: ret_kw0[k] for k in ("rank_1", "rank_2_to_5", "rank_6_to_20", "not_in_top20") if ret_kw0[k]
    }
    slice_defs["retrieval_difficulty_inst_simple"] = {
        k: ret_inst[k] for k in ("rank_1", "rank_2_to_5", "rank_6_to_20", "not_in_top20") if ret_inst[k]
    }

    # Domain (9 domains)
    dom_map: dict[str, list[str]] = defaultdict(list)
    for t in expected_ids:
        dom_map[str(dev_by_id[t].get("domain_zh") or "未知")].append(t)
    slice_defs["domain_zh"] = dict(sorted(dom_map.items(), key=lambda x: (-len(x[1]), x[0])))

    # Raw action validity slices
    slice_defs["raw_action_validity_e0"] = {
        "e0_had_raw_error": [t for t in expected_ids if e0_beh[t]["has_raw_error"]],
        "e0_zero_raw_error": [t for t in expected_ids if not e0_beh[t]["has_raw_error"]],
    }
    slice_defs["raw_action_validity_e1"] = {
        "e1_had_raw_error": [t for t in expected_ids if e1_beh[t]["has_raw_error"]],
        "e1_zero_raw_error": [t for t in expected_ids if not e1_beh[t]["has_raw_error"]],
    }

    # Historical WP6 subset slices (non-overlapping partition of the 256 tasks)
    slice_defs["wp6_subset_partition_non_overlapping"] = {
        "smoke_32": [t for t in expected_ids if t in smoke_ids],
        "dev_rep_64": [t for t in expected_ids if t in rep64_ids],
        "remaining_160": [t for t in expected_ids if t not in smoke_ids and t not in rep64_ids],
    }

    slices_out: dict[str, dict[str, Any]] = {}
    for group_name, buckets in slice_defs.items():
        slices_out[group_name] = {
            bname: _slice_metrics(btids, e0_by_id, e1_by_id, e0_beh, e1_beh)
            for bname, btids in buckets.items()
        }

    # 7. Harness V2.2 specific audit (M1, M3 single-val, M4 alternating search, M5=0)
    def _audit_alt_search(run_label: str, run_obj: Any, ep_map: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
        events = []
        for tid in expected_ids:
            turns = run_obj.turns_by_task.get(tid, [])
            for idx, t in enumerate(turns):
                iv = t.get("harness_intervention")
                reason = t.get("intervention_reason")
                if reason == "alternating_no_progress_search" or iv == "blocked_repeat_search":
                    prev_actions = [turns[j].get("executed_action") or turns[j].get("raw_extracted_action") for j in range(max(0, idx - 4), idx)]
                    next_turn = turns[idx + 1] if idx + 1 < len(turns) else None
                    events.append({
                        "run": run_label,
                        "task_id": tid,
                        "turn": t.get("turn"),
                        "env_step": t.get("env_step"),
                        "intervention": iv,
                        "reason": reason,
                        "blocked_action": t.get("raw_extracted_action"),
                        "prev_4_actions": prev_actions,
                        "next_action": (next_turn.get("raw_extracted_action") if next_turn else None),
                        "next_outcome": (next_turn.get("execution_outcome") if next_turn else None),
                        "rewrote_query_next_turn": bool(
                            next_turn
                            and str(next_turn.get("raw_extracted_action") or "").lower().startswith("search[")
                            and str(next_turn.get("raw_extracted_action") or "").lower() != str(t.get("raw_extracted_action") or "").lower()
                        ),
                        "episode_status": ep_map[tid]["status"],
                        "episode_r_succ": ep_map[tid]["reward_metrics"]["r_succ"],
                    })
        return events

    e0_alt_events = _audit_alt_search("Full-E0", e0_run, e0_by_id)
    e1_alt_events = _audit_alt_search("Full-E1", e1_run, e1_by_id)

    # Check M5 triggers (must be 0)
    m5_triggers_e0 = sum(
        1 for tid in expected_ids for t in e0_run.turns_by_task.get(tid, [])
        if "buy_remind" in str(t.get("harness_intervention") or "") or "buy_guard" in str(t.get("intervention_reason") or "")
    )
    m5_triggers_e1 = sum(
        1 for tid in expected_ids for t in e1_run.turns_by_task.get(tid, [])
        if "buy_remind" in str(t.get("harness_intervention") or "") or "buy_guard" in str(t.get("intervention_reason") or "")
    )

    harness_v22_audit = {
        "m5_triggers_e0": m5_triggers_e0,
        "m5_triggers_e1": m5_triggers_e1,
        "m3_single_val_omission_e0_count": behavior_summary["full_e0"]["omitted_single_val_opt_episodes"],
        "m3_single_val_omission_e1_count": behavior_summary["full_e1"]["omitted_single_val_opt_episodes"],
        "m3_single_val_omission_e0_tasks": [
            t for t in expected_ids if e0_beh[t]["fine_outcome"] == "target_premature_buy_omitted_single_val_opt"
        ],
        "m3_single_val_omission_e1_tasks": [
            t for t in expected_ids if e1_beh[t]["fine_outcome"] == "target_premature_buy_omitted_single_val_opt"
        ],
        "m4_repeat_search_events_e0_count": len(e0_alt_events),
        "m4_repeat_search_events_e1_count": len(e1_alt_events),
        "m4_alt_search_only_e0_count": sum(1 for e in e0_alt_events if e["reason"] == "alternating_no_progress_search"),
        "m4_alt_search_only_e1_count": sum(1 for e in e1_alt_events if e["reason"] == "alternating_no_progress_search"),
        "m4_repeat_search_events_e0": e0_alt_events,
        "m4_repeat_search_events_e1": e1_alt_events,
        "e0_interventions_detail": behavior_summary["full_e0"]["interventions_detail"],
        "e1_interventions_detail": behavior_summary["full_e1"]["interventions_detail"],
    }

    # 8. Cross-version descriptive comparison with WP6 V2.1
    wp6_desc = _wp6_cross_version_descriptive(e0_by_id, e1_by_id, e0_beh, e1_beh)

    # 9. Non-target purchased product catalog audit (check title/price/category similarity for both E0 and E1!)
    non_target_audit = []
    for tid in expected_ids:
        for lbl, ep_map, beh_map in (("E0", e0_by_id, e0_beh), ("E1", e1_by_id, e1_beh)):
            ep = ep_map[tid]
            tp = ep.get("terminal_purchase") or {}
            bought_asin = str(tp.get("purchased_asin") or "")
            if bought_asin and bought_asin != tid and ep["reward_metrics"]["r_succ"] == 0.0:
                target_cat = cat_by_id.get(tid) or {}
                bought_cat = cat_by_id.get(bought_asin) or {}
                non_target_audit.append({
                    "model": lbl,
                    "task_id": tid,
                    "domain_zh": dev_by_id[tid].get("domain_zh"),
                    "instruction_simple": dev_by_id[tid].get("instruction_simple"),
                    "goal_attributes": dev_by_id[tid].get("goal_attributes"),
                    "goal_options": dev_by_id[tid].get("goal_options"),
                    "budget": (dev_by_id[tid].get("auto_validation") or {}).get("simple_budget"),
                    "target_title": target_cat.get("title") or target_cat.get("name"),
                    "target_price": target_cat.get("pricing") or target_cat.get("price"),
                    "bought_asin": bought_asin,
                    "bought_title": bought_cat.get("title") or bought_cat.get("name") or tp.get("purchased_name"),
                    "bought_price": tp.get("purchased_price"),
                    "bought_options": tp.get("purchased_options"),
                    "r_category": ep["reward_metrics"]["r_category"],
                    "r_attribute": ep["reward_metrics"]["r_attribute"],
                    "r_option": ep["reward_metrics"]["r_option"],
                    "r_price": ep["reward_metrics"]["r_price"],
                    "r_loose": ep["reward_metrics"]["r_loose"],
                    "fine_outcome": beh_map[tid]["fine_outcome"],
                })

    # Write 256-row paired CSV
    csv_path = OUT_ROOT / "paired_dev256_v22_e0_vs_e1.csv"
    fieldnames = [
        "manifest_index", "episode_seed", "task_id", "domain_zh", "in_smoke32", "in_rep64",
        "n_goal_opts", "is_multi_opt", "has_single_val_group", "opt_exceeds_budget",
        "n_opts_implicit_in_persona", "n_attrs_in_persona_only", "blind_kw0_rank", "blind_inst_rank",
        "quadrant",
        "e0_status", "e0_r_succ", "e0_r_strict", "e0_r_loose", "e0_r_finish", "e0_r_cat", "e0_r_att", "e0_r_opt", "e0_r_price",
        "e0_steps", "e0_gen_turns", "e0_wall_s", "e0_input_tokens", "e0_gen_tokens",
        "e0_local_iv", "e0_norm_iv", "e0_raw_err_turns", "e0_fine_outcome", "e0_max_steps_subtype",
        "e0_reached_target", "e0_n_unique_searches", "e0_n_unique_products", "e0_subpage_clicks", "e0_purchased_asin",
        "e1_status", "e1_r_succ", "e1_r_strict", "e1_r_loose", "e1_r_finish", "e1_r_cat", "e1_r_att", "e1_r_opt", "e1_r_price",
        "e1_steps", "e1_gen_turns", "e1_wall_s", "e1_input_tokens", "e1_gen_tokens",
        "e1_local_iv", "e1_norm_iv", "e1_raw_err_turns", "e1_fine_outcome", "e1_max_steps_subtype",
        "e1_reached_target", "e1_n_unique_searches", "e1_n_unique_products", "e1_subpage_clicks", "e1_purchased_asin",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for tid in expected_ids:
            e0, e1 = e0_by_id[tid], e1_by_id[tid]
            b0, b1 = e0_beh[tid], e1_beh[tid]
            m0, m1 = e0["reward_metrics"], e1["reward_metrics"]
            av = dev_by_id[tid].get("auto_validation") or {}
            cv = cpu_ver_by_id.get(tid) or {}
            q = (
                "both_win" if (m0["r_succ"] == 1 and m1["r_succ"] == 1)
                else "only_e1" if (m0["r_succ"] == 0 and m1["r_succ"] == 1)
                else "only_e0" if (m0["r_succ"] == 1 and m1["r_succ"] == 0)
                else "both_fail"
            )
            w.writerow({
                "manifest_index": e0["manifest_index"],
                "episode_seed": e0["episode_seed"],
                "task_id": tid,
                "domain_zh": dev_by_id[tid].get("domain_zh"),
                "in_smoke32": tid in smoke_ids,
                "in_rep64": tid in rep64_ids,
                "n_goal_opts": man_by_id[tid]["n_goal_opts"],
                "is_multi_opt": int(man_by_id[tid]["n_goal_opts"]) >= 2,
                "has_single_val_group": tid in set(has_sv_goal),
                "opt_exceeds_budget": bool(feats[tid].get("opt_exceeds_budget")),
                "n_opts_implicit_in_persona": av.get("n_opts_implicit_in_persona"),
                "n_attrs_in_persona_only": av.get("n_attrs_in_persona_only"),
                "blind_kw0_rank": cv.get("blind_kw0_bm25_rank"),
                "blind_inst_rank": cv.get("blind_inst_simple_bm25_rank"),
                "quadrant": q,
                "e0_status": e0["status"],
                "e0_r_succ": m0["r_succ"],
                "e0_r_strict": round(m0["r_strict"], 4),
                "e0_r_loose": round(m0["r_loose"], 4),
                "e0_r_finish": m0["r_finish"],
                "e0_r_cat": m0["r_category"],
                "e0_r_att": round(m0["r_attribute"], 4),
                "e0_r_opt": round(m0["r_option"], 4),
                "e0_r_price": m0["r_price"],
                "e0_steps": e0["steps"],
                "e0_gen_turns": e0["generation_count"],
                "e0_wall_s": round(e0["wall_time_s"], 2),
                "e0_input_tokens": e0["input_tokens"],
                "e0_gen_tokens": e0["generated_tokens"],
                "e0_local_iv": e0["local_intervention_count"],
                "e0_norm_iv": e0["normalized_action_count"],
                "e0_raw_err_turns": b0["raw_error_turns"],
                "e0_fine_outcome": b0["fine_outcome"],
                "e0_max_steps_subtype": b0["max_steps_subtype"] or "",
                "e0_reached_target": b0["reached_target"],
                "e0_n_unique_searches": b0["n_unique_searches"],
                "e0_n_unique_products": b0["n_unique_products"],
                "e0_subpage_clicks": b0["n_subpage_clicks"],
                "e0_purchased_asin": (e0.get("terminal_purchase") or {}).get("purchased_asin", ""),
                "e1_status": e1["status"],
                "e1_r_succ": m1["r_succ"],
                "e1_r_strict": round(m1["r_strict"], 4),
                "e1_r_loose": round(m1["r_loose"], 4),
                "e1_r_finish": m1["r_finish"],
                "e1_r_cat": m1["r_category"],
                "e1_r_att": round(m1["r_attribute"], 4),
                "e1_r_opt": round(m1["r_option"], 4),
                "e1_r_price": m1["r_price"],
                "e1_steps": e1["steps"],
                "e1_gen_turns": e1["generation_count"],
                "e1_wall_s": round(e1["wall_time_s"], 2),
                "e1_input_tokens": e1["input_tokens"],
                "e1_gen_tokens": e1["generated_tokens"],
                "e1_local_iv": e1["local_intervention_count"],
                "e1_norm_iv": e1["normalized_action_count"],
                "e1_raw_err_turns": b1["raw_error_turns"],
                "e1_fine_outcome": b1["fine_outcome"],
                "e1_max_steps_subtype": b1["max_steps_subtype"] or "",
                "e1_reached_target": b1["reached_target"],
                "e1_n_unique_searches": b1["n_unique_searches"],
                "e1_n_unique_products": b1["n_unique_products"],
                "e1_subpage_clicks": b1["n_subpage_clicks"],
                "e1_purchased_asin": (e1.get("terminal_purchase") or {}).get("purchased_asin", ""),
            })

    master = {
        "schema_version": "phase2-v22-full-baseline-analytics-v1",
        "diagnostic_only": True,
        "merge_into_formal_results": False,
        "integrity_all_passed": integrity["all_passed"],
        "telemetry": {"Full-E0": e0_tel, "Full-E1": e1_tel},
        "paired_contingency": {
            "n": 256,
            "both_win": len(quadrants["both_win"]),
            "only_e1": len(quadrants["only_e1"]),
            "only_e0": len(quadrants["only_e0"]),
            "both_fail": len(quadrants["both_fail"]),
            "mcnemar_exact_two_sided_p": round(_exact_mcnemar_p(len(quadrants["only_e1"]), len(quadrants["only_e0"])), 6),
            "only_e1_task_ids": quadrants["only_e1"],
            "only_e0_task_ids": quadrants["only_e0"],
        },
        "paired_deltas": paired_deltas,
        "behavior_summary": behavior_summary,
        "capability_slices": slices_out,
        "harness_v22_audit": harness_v22_audit,
        "wp6_cross_version_descriptive": wp6_desc,
        "non_target_purchases_count": {
            "e0": sum(1 for x in non_target_audit if x["model"] == "E0"),
            "e1": sum(1 for x in non_target_audit if x["model"] == "E1"),
            "e0_same_cat_and_att_eq_1": sum(1 for x in non_target_audit if x["model"] == "E0" and x["r_category"] == 1.0 and x["r_attribute"] == 1.0),
            "e1_same_cat_and_att_eq_1": sum(1 for x in non_target_audit if x["model"] == "E1" and x["r_category"] == 1.0 and x["r_attribute"] == 1.0),
        },
    }
    (OUT_ROOT / "full_baseline_summary.json").write_text(
        json.dumps(master, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT_ROOT / "non_target_purchases_audit.json").write_text(
        json.dumps(non_target_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("SUCCESS! Integrity passed:", integrity["all_passed"])
    print(json.dumps({
        "paired_contingency": {k: v for k, v in master["paired_contingency"].items() if not k.endswith("_ids")},
        "r_succ": paired_deltas["r_succ"],
        "r_finish": paired_deltas["r_finish"],
        "r_strict": paired_deltas["r_strict"],
        "steps": paired_deltas["steps"],
        "wall_time_s": paired_deltas["wall_time_s"],
        "smoke32_slice": slices_out["wp6_subset_partition_non_overlapping"]["smoke_32"],
        "rep64_slice": slices_out["wp6_subset_partition_non_overlapping"]["dev_rep_64"],
        "rem160_slice": slices_out["wp6_subset_partition_non_overlapping"]["remaining_160"],
        "harness_v22_audit_counts": {k: v for k, v in harness_v22_audit.items() if not isinstance(v, list)},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
