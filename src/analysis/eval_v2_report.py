"""Reusable CPU Evaluation V2 analysis engine (Stage 0A foundation).

Supports three input formats with explicit data provenance separation:
1. Native Evaluation V2 runs (`episodes.jsonl` + optional `turns.jsonl` + `eval_identity.json`)
   -> provenance = ``"native"`` (or ``"synthetic_fixture"`` when declared by identity).
2. Phase I verified replay JSONL (`replay_*.jsonl`)
   -> provenance = ``"replay_reconstructed"`` (never conflated with native traces).
3. Legacy Phase I `episodes.jsonl` without native turn observations
   -> provenance = ``"legacy_episodes_only"``.

Computes:
- 8 terminal metrics (`METRIC_KEYS`) and Phase I 11-class `error_taxonomy` distribution
- Process metrics with explicit numerator/denominator pairs (search attempted, target reach,
  P(Succ | Reached_Target), backtrack vs recovery given wrong first click, subpage visit & death,
  multi-group option completion, loop/invalid/malformed/context-limit rates)
- Dual-channel raw-vs-executed Harness intervention audit (0 in V1)
- Capability slicing by catalog metadata (1-opt vs multi-opt, price-jump risk, domain)
- Paired baseline comparison with shared-finished conditional metrics, exact two-sided McNemar
  p-value, deterministic bootstrap 95% CI, failure transition matrix, and regressed task_id list
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence

from analysis.error_taxonomy import CATEGORIES, CATEGORY_LABELS_ZH, classify_episode, transition_matrix
from rewards.shopsim_reward import METRIC_KEYS


EVAL_REPORT_SCHEMA_VERSION = "phase2-eval-v2-report-v1.3"
_PRODUCT_CLICK_RE = re.compile(r"^click\[(\d{8,16})\]$", re.IGNORECASE)
_SUBPAGE_ACTIONS = {"click[description]", "click[features]", "click[reviews]", "click[attributes]"}
_BACKTRACK_ACTIONS = {"click[< prev]", "click[back to search]"}
_PURCHASED_OBS_RE = re.compile(
    r"Purchased\s*\[SEP\]\s*asin\s*\[SEP\]\s*([^\s\[]+)\s*\[SEP\]\s*options\s*\[SEP\]\s*(\{.*?\})(?:\s*\[SEP\]|$)",
    re.DOTALL,
)

# Strictly separates true raw model errors from upstream parser bugs or valid guarded actions.
MODEL_RAW_ERROR_CLASSES = frozenset({
    "model_format_repairable",
    "model_format_unparseable",
    "model_ambiguous_output",
    "model_invalid_action",
})
EXECUTABLE_VALID_RAW_CLASSES = frozenset({
    "valid_exact",
    "valid_env_parser_bug_bracket",
    "valid_buy_with_unselected_groups",
})
M4_RECOVERY_FEEDBACK_CATEGORIES = frozenset({
    "m4_local_invalid_recovery",
    "m4_local_loop_guard",
    "m4_server_recovery",
})
M4_BLOCKING_OR_ABORT_CATEGORIES = frozenset({
    "m4_local_invalid_recovery",
    "m4_local_loop_guard",
    "m4_server_recovery",
    "m4_budget_exhausted",
    "m4_server_unsafe_abort",
})


def _parse_terminal_purchase_from_obs(final_obs: str | None) -> dict[str, Any] | None:
    """Reconstruct purchased_asin & purchased_options from replay final_observation when available."""
    if not isinstance(final_obs, str) or "Purchased" not in final_obs:
        return None
    m = _PURCHASED_OBS_RE.search(final_obs)
    if m is None:
        return None
    asin = m.group(1).strip()
    raw_opts = m.group(2).strip()
    try:
        parsed_opts = json.loads(raw_opts)
    except ValueError:
        parsed_opts = {}
    if not isinstance(parsed_opts, Mapping):
        parsed_opts = {}
    return {
        "purchased_asin": asin or None,
        "purchased_options": {str(k): str(v) for k, v in parsed_opts.items()},
        "source": "parsed_from_final_observation",
    }


@dataclass
class EvalRunData:
    label: str
    source_path: str
    provenance: str  # native | replay_reconstructed | legacy_episodes_only | synthetic_fixture | unknown
    identity: dict[str, Any] = field(default_factory=dict)
    episodes: list[dict[str, Any]] = field(default_factory=list)
    turns_by_task: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


def _normalize_metrics(raw: Mapping[str, Any] | None) -> dict[str, float]:
    src = raw or {}
    return {k: float(src.get(k, 0.0) or 0.0) for k in METRIC_KEYS}


def load_eval_run(path: str | Path, *, label: str | None = None, provenance_override: str | None = None) -> EvalRunData:
    """Load an evaluation run from a native V2 dir, legacy episodes.jsonl, or replay JSONL."""
    target = Path(path)
    run_label = label or target.stem

    # Case A: Replay JSONL file (single file with embedded `turns` & `replay_started_at` or `provenance`)
    if target.is_file():
        lines = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"Empty run file: {target}")
        sample = lines[0]
        is_replay = ("replay_started_at" in sample) or ("turns" in sample and "terminal_payload" in sample)
        if is_replay:
            episodes: list[dict[str, Any]] = []
            turns_by_task: dict[str, list[dict[str, Any]]] = {}
            for row in lines:
                tid = str(row["task_id"])
                tp = row.get("terminal_payload") or {}
                purchase = tp.get("purchase") if isinstance(tp, Mapping) else None
                term_purchase = None
                if isinstance(purchase, Mapping):
                    term_purchase = {
                        "purchased_asin": str(purchase.get("asin") or "") or None,
                        "purchased_options": purchase.get("options") if isinstance(purchase.get("options"), Mapping) else {},
                        "source": "terminal_payload",
                    }
                else:
                    term_purchase = _parse_terminal_purchase_from_obs(row.get("final_observation"))
                episodes.append({
                    "task_id": tid,
                    "scenario": row.get("scenario", "single_persona"),
                    "status": row.get("status", "unknown"),
                    "actions": [str(a) for a in (row.get("actions") or [])],
                    "steps": int(row.get("steps") or len(row.get("actions") or [])),
                    "invalid_action_count": int(row.get("invalid_action_count") or 0),
                    "malformed_action_count": int(row.get("malformed_action_count") or 0),
                    "reward_metrics": _normalize_metrics(row.get("reward_metrics")),
                    "terminal_purchase": term_purchase,
                    "reward_detail": tp.get("reward_detail") if isinstance(tp, Mapping) else None,
                    "harness_version": "v1-replay",
                    "intervention_counts": {},
                    "trace_provenance": "replay_reconstructed",
                })
                raw_turns = row.get("turns") or []
                turns_by_task[tid] = [
                    {
                        "task_id": tid,
                        "turn": int(t.get("turn") or idx + 1),
                        "policy_observation_raw": t.get("observation_before"),
                        "policy_observation_sent": t.get("observation_before"),
                        "raw_extracted_action": t.get("action"),
                        "executed_action": t.get("action"),
                        "harness_intervention": "none",
                        "action_valid": t.get("action_valid"),
                        "step_done": bool(t.get("done")),
                    }
                    for idx, t in enumerate(raw_turns)
                ]
            return EvalRunData(
                label=run_label,
                source_path=str(target),
                provenance=provenance_override or "replay_reconstructed",
                identity={
                    "run_id": sample.get("run") or run_label,
                    "scenario": sample.get("scenario", "single_persona"),
                    "harness_version": "v1-replay",
                    "source_type": "phase1_verified_replay",
                },
                episodes=episodes,
                turns_by_task=turns_by_task,
            )

        # Otherwise legacy or native single episodes.jsonl file
        prov = provenance_override or str(sample.get("trace_provenance") or "legacy_episodes_only")
        for row in lines:
            row["task_id"] = str(row["task_id"])
            row["reward_metrics"] = _normalize_metrics(row.get("reward_metrics"))
        return EvalRunData(
            label=run_label,
            source_path=str(target),
            provenance=prov,
            identity={"run_id": run_label, "harness_version": sample.get("harness_version", "unknown")},
            episodes=lines,
            turns_by_task={},
        )

    # Case B: Run directory (`dir/` or `dir/eval/`)
    eval_dir = target / "eval" if (target / "eval" / "episodes.jsonl").exists() else target
    ep_path = eval_dir / "episodes.jsonl"
    if not ep_path.is_file():
        raise FileNotFoundError(f"Missing episodes.jsonl in {target}")
    episodes = [json.loads(line) for line in ep_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not episodes:
        raise ValueError(f"Empty episodes.jsonl in {ep_path}")
    for row in episodes:
        row["task_id"] = str(row["task_id"])
        row["reward_metrics"] = _normalize_metrics(row.get("reward_metrics"))

    turns_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    turns_path = eval_dir / "turns.jsonl"
    has_native_turns = turns_path.is_file()
    if has_native_turns:
        for line in turns_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            tr = json.loads(line)
            turns_by_task[str(tr["task_id"])].append(tr)

    identity: dict[str, Any] = {}
    id_path = eval_dir / "eval_identity.json"
    if id_path.is_file():
        identity = json.loads(id_path.read_text(encoding="utf-8"))
    elif (target / "run_manifest.json").is_file():
        manifest = json.loads((target / "run_manifest.json").read_text(encoding="utf-8"))
        identity = {"run_manifest": manifest.get("identity", {})}

    default_prov = (
        str(identity.get("trace_provenance") or episodes[0].get("trace_provenance") or "native")
        if has_native_turns
        else str(episodes[0].get("trace_provenance") or "legacy_episodes_only")
    )
    return EvalRunData(
        label=label or target.name,
        source_path=str(target),
        provenance=provenance_override or default_prov,
        identity=identity,
        episodes=episodes,
        turns_by_task=dict(turns_by_task),
    )


def load_catalog_task_features(catalog_path: Path | None) -> dict[str, dict[str, Any]]:
    """Extract lightweight offline task metadata for capability slicing (domain, multi-opt, price-jump)."""
    if catalog_path is None or not catalog_path.exists():
        return {}
    from data.task_governance import (
        extract_goal_options,
        inspect_catalog_item_quality,
        normalize_option_val,
        parse_budget_from_instruction,
    )
    opener = gzip.open if str(catalog_path).endswith(".gz") else open
    with opener(catalog_path, "rt", encoding="utf-8") as fh:
        items = json.load(fh)
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        tid = str(item.get("asin") or "")
        if not tid:
            continue
        qual = inspect_catalog_item_quality(item)
        # Phase I retrospective aligned price-jump flag:
        # exact goal-option price match & max(goal_opt_prices) > stated_budget * 1.02
        # (yields n=335 on TEST-1343, vs n=396 for task_governance strict `> budget` with substring fallback).
        instructions = item.get("instructions") or []
        ins = instructions[0] if instructions and isinstance(instructions[0], Mapping) else {}
        vis_inst = str(ins.get("instruction_simple") or ins.get("instruction") or "")
        full_inst = str(ins.get("instruction") or "")
        p1_budget = parse_budget_from_instruction(vis_inst) or parse_budget_from_instruction(full_inst)
        cust = item.get("customization_options") or {}
        opt_to_price: dict[str, float] = {}
        for vals in cust.values():
            if not isinstance(vals, list):
                continue
            for entry in vals:
                if isinstance(entry, Mapping) and entry.get("value") is not None and entry.get("price") is not None:
                    try:
                        opt_to_price[normalize_option_val(str(entry["value"]))] = float(entry["price"])
                    except (TypeError, ValueError):
                        pass
        goal_prices: list[float] = []
        for opt in extract_goal_options(ins):
            ng = normalize_option_val(opt)
            if ng in opt_to_price:
                goal_prices.append(opt_to_price[ng])
        p1_price_jump = bool(p1_budget is not None and goal_prices and max(goal_prices) > p1_budget * 1.02)

        out[tid] = {
            "domain_zh": str(item.get("domain_zh") or "unknown"),
            "category": str(item.get("category") or "unknown"),
            "n_goal_opts": qual["n_goal_opts"],
            "is_multi_opt": qual["is_multi_opt"],
            "n_opt_groups": qual["n_opt_groups"],
            "opt_exceeds_budget": qual["opt_exceeds_budget"],
            "opt_exceeds_budget_p1_aligned": p1_price_jump,
            "has_single_val_group": qual["has_single_val_group"],
        }
    return out


def _ratio(
    num: int,
    den: int,
    *,
    status: str = "ok",
    reason: str | None = None,
    unit: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "numerator": num,
        "denominator": den,
        "rate": round(num / den, 4) if (status == "ok" and den > 0) else None,
        "status": status if (status != "ok" or den > 0) else "empty_denominator",
    }
    if unit:
        out["unit"] = unit
    if reason:
        out["reason"] = reason
    return out


def _episode_process_signals(
    ep: Mapping[str, Any],
    turns: Sequence[Mapping[str, Any]],
    task_meta: Mapping[str, Any] | None,
) -> dict[str, Any]:
    tid = str(ep["task_id"])
    actions = [str(a).strip() for a in (ep.get("actions") or [])]
    metrics = ep["reward_metrics"]
    r_succ = metrics["r_succ"] == 1.0
    r_finish = metrics["r_finish"] == 1.0

    searched = any(a.lower().startswith("search[") for a in actions)
    clicked_products: list[str] = []
    visited_subpage = False
    subpage_invalid_death = False
    backtracked_after_wrong_first = False

    in_subpage = False
    for idx, act in enumerate(actions):
        low = act.lower()
        m_prod = _PRODUCT_CLICK_RE.match(act)
        if m_prod:
            clicked_products.append(m_prod.group(1))
            in_subpage = False
        elif low in _SUBPAGE_ACTIONS:
            visited_subpage = True
            in_subpage = True
        elif low in _BACKTRACK_ACTIONS:
            in_subpage = False
        elif low.startswith("search["):
            in_subpage = False

    # Check if episode ended with invalid_action while in a subpage.
    if ep.get("status") == "invalid_action" and visited_subpage and in_subpage:
        subpage_invalid_death = True
    elif ep.get("status") == "invalid_action" and turns:
        last_turn = turns[-1]
        last_obs = str(last_turn.get("policy_observation_raw") or "")
        if "buy now" not in last_obs and "< prev" in last_obs and "back to search" in last_obs:
            subpage_invalid_death = True

    nominal_target_clicked = tid in clicked_products
    # Target reach includes nominal target product click OR legitimate equivalent-product R_succ == 1.
    target_reached = nominal_target_clicked or r_succ

    first_product = clicked_products[0] if clicked_products else None
    wrong_first_click = (
        first_product is not None
        and first_product != tid
        and not (r_succ and len(set(clicked_products)) == 1)
    )
    if wrong_first_click:
        # Check whether agent backtracked and clicked at least one second distinct product.
        first_prod_idx = next(i for i, a in enumerate(actions) if _PRODUCT_CLICK_RE.match(a))
        later_actions = [a.lower() for a in actions[first_prod_idx + 1 :]]
        did_back = any(a in _BACKTRACK_ACTIONS or a.startswith("search[") for a in later_actions)
        clicked_second_distinct = len(set(clicked_products)) >= 2
        backtracked_after_wrong_first = did_back and clicked_second_distinct

    # Multi-group option completion (only when terminal_purchase + catalog metadata available).
    multi_opt_target_purchased = False
    multi_opt_completed = False
    multi_opt_correct = False
    has_terminal_purchase = isinstance(ep.get("terminal_purchase"), Mapping)
    tp = ep.get("terminal_purchase")
    if (
        r_finish
        and task_meta is not None
        and task_meta.get("n_opt_groups", 0) >= 2
        and isinstance(tp, Mapping)
        and str(tp.get("purchased_asin") or "") == tid
    ):
        multi_opt_target_purchased = True
        p_opts = tp.get("purchased_options") or {}
        if isinstance(p_opts, Mapping) and len(p_opts) >= int(task_meta["n_opt_groups"]):
            multi_opt_completed = True
            if metrics.get("r_option", 0.0) >= 1.0:
                multi_opt_correct = True

    # Dual-channel intervention, raw model behavior, and recovery dynamics signals
    inv_counts = ep.get("intervention_counts") or {}
    total_interventions = sum(int(v) for v in inv_counts.values())
    raw_vs_exec_diff = 0
    obs_modified_turns = 0
    local_interception_turns = 0
    raw_class_counts: Counter[str] = Counter()
    uniform_raw_class_counts: Counter[str] = Counter()
    inv_category_counts: Counter[str] = Counter()
    classified_turns = 0
    raw_model_error_turns = 0
    uniform_classified_turns = 0
    uniform_raw_model_error_turns = 0
    server_rejected_valid_action_turns = 0

    # Recovery dynamics after M4 recovery feedback (local invalid/loop or verified-safe server recovery)
    m4_recovery_opportunities = 0
    m4_recovery_next_raw_valid = 0
    m4_recovery_next_valid = 0
    m4_recovery_next_env_progress = 0
    m4_recovery_next_obs_changed = 0
    m4_recovery_next_repeat_raw_error = 0
    m4_recovery_next_reintercepted = 0
    m4_recovery_next_repeat_error = 0
    m5_remind_opportunities = 0
    m5_remind_next_env_progress = 0

    from harness.normalizer import classify_raw_action_uniform

    for idx, tr in enumerate(turns):
        raw_a = tr.get("raw_extracted_action")
        exec_a = tr.get("executed_action")
        if tr.get("harness_intervention", "none") != "none" or (raw_a is not None and exec_a is not None and raw_a != exec_a):
            raw_vs_exec_diff += 1
        if tr.get("sent_to_env") is False and tr.get("harness_intervention", "none") != "none":
            local_interception_turns += 1
        raw_o = tr.get("policy_observation_raw")
        sent_o = tr.get("policy_observation_sent")
        if raw_o is not None and sent_o is not None and raw_o != sent_o:
            obs_modified_turns += 1

        rc = tr.get("raw_action_class")
        if isinstance(rc, str) and rc and rc not in {"unknown", "unknown_legacy"}:
            classified_turns += 1
            raw_class_counts[rc] += 1
            if rc in MODEL_RAW_ERROR_CLASSES:
                raw_model_error_turns += 1

        # Cross-version uniform read-only classifier (identical semantics across V1 and V2)
        raw_resp = tr.get("raw_model_response")
        avail_tr = tr.get("available_actions")
        if isinstance(raw_resp, str) and isinstance(avail_tr, Mapping) and rc != "context_limit_truncated":
            u_cls = classify_raw_action_uniform(
                raw_response=raw_resp,
                raw_extracted_action=str(raw_a) if raw_a is not None else None,
                available_actions=avail_tr,
            )
            uniform_classified_turns += 1
            uniform_raw_class_counts[u_cls] += 1
            if u_cls in MODEL_RAW_ERROR_CLASSES:
                uniform_raw_model_error_turns += 1
            if tr.get("sent_to_env") is True and tr.get("action_valid") is False and u_cls in EXECUTABLE_VALID_RAW_CLASSES:
                server_rejected_valid_action_turns += 1
        elif tr.get("execution_outcome") == "server_rejected_valid_action":
            server_rejected_valid_action_turns += 1

        ic = tr.get("intervention_category")
        if isinstance(ic, str) and ic and ic != "none":
            inv_category_counts[ic] += 1

        # Evaluate next-turn recovery strictly when a non-terminal recovery feedback was delivered.
        if ic in M4_RECOVERY_FEEDBACK_CATEGORIES and tr.get("terminated_by") is None:
            m4_recovery_opportunities += 1
            if idx + 1 < len(turns):
                nxt = turns[idx + 1]
                nxt_rc = nxt.get("raw_action_class")
                nxt_ic = nxt.get("intervention_category")
                if nxt_rc in EXECUTABLE_VALID_RAW_CLASSES and nxt_ic != "m1_format_normalization":
                    m4_recovery_next_raw_valid += 1
                if nxt_rc in EXECUTABLE_VALID_RAW_CLASSES or nxt_ic in {"m1_parser_compat", "m1_format_normalization"}:
                    m4_recovery_next_valid += 1
                if nxt.get("sent_to_env") is True and nxt.get("action_valid") is True:
                    m4_recovery_next_env_progress += 1
                    nxt_pre = nxt.get("policy_observation_raw")
                    nxt_post = nxt.get("post_step_observation_raw")
                    if isinstance(nxt_pre, str) and isinstance(nxt_post, str) and nxt_post != nxt_pre:
                        m4_recovery_next_obs_changed += 1
                if nxt_rc in MODEL_RAW_ERROR_CLASSES:
                    m4_recovery_next_repeat_raw_error += 1
                if nxt_ic in M4_BLOCKING_OR_ABORT_CATEGORIES:
                    m4_recovery_next_reintercepted += 1
                if (nxt_rc in MODEL_RAW_ERROR_CLASSES) or (nxt_ic in M4_BLOCKING_OR_ABORT_CATEGORIES):
                    m4_recovery_next_repeat_error += 1
        elif ic == "m5_soft_buy_reminder" and tr.get("terminated_by") is None:
            m5_remind_opportunities += 1
            if idx + 1 < len(turns):
                nxt = turns[idx + 1]
                if nxt.get("sent_to_env") is True and nxt.get("action_valid") is True:
                    m5_remind_next_env_progress += 1

    return {
        "searched": searched,
        "nominal_target_clicked": nominal_target_clicked,
        "target_reached": target_reached,
        "wrong_first_click": wrong_first_click,
        "backtracked_after_wrong_first": backtracked_after_wrong_first,
        "recovered_after_wrong_first": wrong_first_click and r_succ,
        "visited_subpage": visited_subpage,
        "subpage_invalid_death": subpage_invalid_death,
        "has_terminal_purchase": has_terminal_purchase,
        "multi_opt_target_purchased": multi_opt_target_purchased,
        "multi_opt_completed": multi_opt_completed,
        "multi_opt_correct": multi_opt_correct,
        "total_interventions": total_interventions,
        "raw_vs_exec_diff_turns": raw_vs_exec_diff,
        "local_interception_turns": local_interception_turns,
        "obs_modified_turns": obs_modified_turns,
        "recovered_after_intervention": (total_interventions > 0 and r_succ),
        "classified_turns": classified_turns,
        "raw_class_counts": dict(raw_class_counts),
        "uniform_classified_turns": uniform_classified_turns,
        "uniform_raw_class_counts": dict(uniform_raw_class_counts),
        "uniform_raw_model_error_turns": uniform_raw_model_error_turns,
        "had_uniform_raw_model_error": uniform_raw_model_error_turns > 0,
        "server_rejected_valid_action_turns": server_rejected_valid_action_turns,
        "inv_category_counts": dict(inv_category_counts),
        "raw_model_error_turns": raw_model_error_turns,
        "had_raw_model_error": raw_model_error_turns > 0,
        "m4_recovery_opportunities": m4_recovery_opportunities,
        "m4_recovery_next_raw_valid": m4_recovery_next_raw_valid,
        "m4_recovery_next_valid": m4_recovery_next_valid,
        "m4_recovery_next_env_progress": m4_recovery_next_env_progress,
        "m4_recovery_next_obs_changed": m4_recovery_next_obs_changed,
        "m4_recovery_next_repeat_raw_error": m4_recovery_next_repeat_raw_error,
        "m4_recovery_next_reintercepted": m4_recovery_next_reintercepted,
        "m4_recovery_next_repeat_error": m4_recovery_next_repeat_error,
        "had_m4_recovery_and_succeeded": (m4_recovery_opportunities > 0 and r_succ),
        "m5_remind_opportunities": m5_remind_opportunities,
        "m5_remind_next_env_progress": m5_remind_next_env_progress,
    }


def summarize_single_run(
    run: EvalRunData,
    *,
    task_features: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute terminal, taxonomy, process, intervention, and capability-slice metrics for one run."""
    episodes = run.episodes
    n = len(episodes)
    classified = [classify_episode(ep) for ep in episodes]
    class_by_id = {c["task_id"]: c for c in classified}

    terminal_means = {
        k: round(sum(ep["reward_metrics"][k] for ep in episodes) / n, 4) if n else None
        for k in METRIC_KEYS
    }
    status_counts = Counter(str(ep.get("status") or "unknown") for ep in episodes)
    primary_counts = Counter(c["primary"] for c in classified)

    signals = [
        _episode_process_signals(
            ep,
            run.turns_by_task.get(str(ep["task_id"]), ()),
            (task_features or {}).get(str(ep["task_id"])),
        )
        for ep in episodes
    ]

    reached_n = sum(1 for s in signals if s["target_reached"])
    reached_succ = sum(
        1 for ep, s in zip(episodes, signals) if s["target_reached"] and ep["reward_metrics"]["r_succ"] == 1.0
    )
    wrong_first_n = sum(1 for s in signals if s["wrong_first_click"])
    subpage_n = sum(1 for s in signals if s["visited_subpage"])
    multi_purchased_n = sum(1 for s in signals if s["multi_opt_target_purchased"])
    finished_n = sum(1 for ep in episodes if ep["reward_metrics"]["r_finish"] == 1.0)
    finished_with_tp_n = sum(
        1 for ep, s in zip(episodes, signals)
        if ep["reward_metrics"]["r_finish"] == 1.0 and s["has_terminal_purchase"]
    )
    if not task_features:
        mg_completion = _ratio(0, 0, status="not_computable", reason="missing_catalog_metadata")
        mg_correct = _ratio(0, 0, status="not_computable", reason="missing_catalog_metadata")
    elif finished_n > 0 and finished_with_tp_n == 0:
        mg_completion = _ratio(0, 0, status="not_computable", reason="missing_terminal_purchase_field")
        mg_correct = _ratio(0, 0, status="not_computable", reason="missing_terminal_purchase_field")
    else:
        mg_completion = _ratio(sum(1 for s in signals if s["multi_opt_completed"]), multi_purchased_n)
        mg_correct = _ratio(sum(1 for s in signals if s["multi_opt_correct"]), multi_purchased_n)

    gen_counts = [
        float(ep["generation_count"]) if ep.get("generation_count") is not None
        else float(len(run.turns_by_task.get(str(ep["task_id"]), ())) or ep.get("steps") or len(ep.get("actions") or []))
        for ep in episodes
    ]
    env_steps_list = [float(ep.get("steps") or len(ep.get("actions") or [])) for ep in episodes]

    process_metrics = {
        "search_attempted_rate": _ratio(sum(1 for s in signals if s["searched"]), n),
        "nominal_target_click_rate": _ratio(sum(1 for s in signals if s["nominal_target_clicked"]), n),
        "target_reach_rate": _ratio(reached_n, n),
        "p_succ_given_reached_target": _ratio(reached_succ, reached_n),
        "backtrack_rate_given_wrong_first_click": _ratio(
            sum(1 for s in signals if s["backtracked_after_wrong_first"]), wrong_first_n
        ),
        "recovery_rate_given_wrong_first_click": _ratio(
            sum(1 for s in signals if s["recovered_after_wrong_first"]), wrong_first_n
        ),
        "subpage_visit_rate": _ratio(subpage_n, n),
        "subpage_death_rate": _ratio(sum(1 for s in signals if s["subpage_invalid_death"]), subpage_n),
        "multi_group_completion_rate": mg_completion,
        "multi_group_correct_rate": mg_correct,
        "looping_rate": _ratio(sum(1 for c in classified if c["looping"]), n),
        "invalid_action_rate": _ratio(
            status_counts.get("invalid_action", 0) + status_counts.get("invalid_action_exhausted", 0), n,
            unit="episodes",
        ),
        "malformed_action_rate": _ratio(status_counts.get("malformed_action", 0), n, unit="episodes"),
        "loop_aborted_rate": _ratio(status_counts.get("loop_aborted", 0), n, unit="episodes"),
        "server_state_uncertain_rate": _ratio(status_counts.get("server_state_uncertain", 0), n, unit="episodes"),
        "context_limit_rate": _ratio(status_counts.get("context_limit", 0), n, unit="episodes"),
        "mean_steps": round(sum(env_steps_list) / n, 3) if n else None,
        "mean_generation_turns": round(sum(gen_counts) / n, 3) if n else None,
    }

    # Dual-channel Harness intervention audit
    intervention_by_type: Counter[str] = Counter()
    for ep in episodes:
        for k, v in (ep.get("intervention_counts") or {}).items():
            intervention_by_type[str(k)] += int(v)
    total_local_inv = sum(
        int(ep.get("local_intervention_count") or s["local_interception_turns"])
        for ep, s in zip(episodes, signals)
    )
    total_norm_act = sum(
        int(ep.get("normalized_action_count") or 0) for ep in episodes
    )
    total_inv_cat: Counter[str] = Counter()
    total_raw_cls: Counter[str] = Counter()
    total_uniform_raw_cls: Counter[str] = Counter()
    for s in signals:
        for k, v in s["inv_category_counts"].items():
            total_inv_cat[k] += int(v)
        for k, v in s["raw_class_counts"].items():
            total_raw_cls[k] += int(v)
        for k, v in s["uniform_raw_class_counts"].items():
            total_uniform_raw_cls[k] += int(v)

    total_classified_turns = sum(s["classified_turns"] for s in signals)
    has_raw_classification = total_classified_turns > 0
    total_raw_err_turns = sum(s["raw_model_error_turns"] for s in signals)
    eps_with_raw_err = sum(1 for s in signals if s["had_raw_model_error"])
    total_uniform_classified_turns = sum(s["uniform_classified_turns"] for s in signals)
    total_uniform_raw_err_turns = sum(s["uniform_raw_model_error_turns"] for s in signals)
    eps_with_uniform_raw_err = sum(1 for s in signals if s["had_uniform_raw_model_error"])
    total_srv_rejected_valid_turns = sum(s["server_rejected_valid_action_turns"] for s in signals)

    m4_rec_opp = sum(s["m4_recovery_opportunities"] for s in signals)
    m4_rec_raw_valid = sum(s["m4_recovery_next_raw_valid"] for s in signals)
    m4_rec_valid = sum(s["m4_recovery_next_valid"] for s in signals)
    m4_rec_prog = sum(s["m4_recovery_next_env_progress"] for s in signals)
    m4_rec_obs_changed = sum(s["m4_recovery_next_obs_changed"] for s in signals)
    m4_rec_rep_raw = sum(s["m4_recovery_next_repeat_raw_error"] for s in signals)
    m4_rec_reint = sum(s["m4_recovery_next_reintercepted"] for s in signals)
    m4_rec_rep = sum(s["m4_recovery_next_repeat_error"] for s in signals)
    m4_rec_ep_succ = sum(1 for s in signals if s["had_m4_recovery_and_succeeded"])
    m5_rem_opp = sum(s["m5_remind_opportunities"] for s in signals)
    m5_rem_prog = sum(s["m5_remind_next_env_progress"] for s in signals)

    mean_gen = round(sum(gen_counts) / n, 3) if n else None
    mean_env = round(sum(env_steps_list) / n, 3) if n else None
    mean_non_env_gen_turns = round(mean_gen - mean_env, 3) if (mean_gen is not None and mean_env is not None) else None

    if has_raw_classification:
        model_raw_behavior: dict[str, Any] = {
            "status": "ok",
            "total_classified_turns": total_classified_turns,
            "raw_model_error_turn_rate": _ratio(total_raw_err_turns, total_classified_turns, unit="turns"),
            "episodes_with_raw_model_error_rate": _ratio(eps_with_raw_err, n, unit="episodes"),
            "by_raw_action_class": dict(sorted(total_raw_cls.items())),
            "uniform_classifier_status": "ok" if total_uniform_classified_turns > 0 else "not_computable",
            "uniform_raw_model_error_turn_rate": (
                _ratio(total_uniform_raw_err_turns, total_uniform_classified_turns, unit="turns")
                if total_uniform_classified_turns > 0
                else _ratio(0, 0, status="not_computable", reason="missing_raw_response_or_available_actions")
            ),
            "uniform_episodes_with_raw_model_error_rate": (
                _ratio(eps_with_uniform_raw_err, n, unit="episodes")
                if total_uniform_classified_turns > 0
                else _ratio(0, 0, status="not_computable", reason="missing_raw_response_or_available_actions")
            ),
            "by_uniform_raw_action_class": dict(sorted(total_uniform_raw_cls.items())),
            "env_parser_bug_bracket_turns": total_raw_cls.get("valid_env_parser_bug_bracket", 0),
            "redundant_reclick_turns": total_raw_cls.get("valid_but_redundant_reclick", 0),
            "loop_repeat_turns": total_raw_cls.get("valid_but_loop_repeat", 0),
            "valid_buy_with_unselected_turns": total_raw_cls.get("valid_buy_with_unselected_groups", 0),
            "server_rejected_valid_action_turns": total_srv_rejected_valid_turns,
            "classification_note": (
                "Excludes upstream V1 bracket-parser defects (`valid_env_parser_bug_bracket`), "
                "valid purchases reminded by M5 (`valid_buy_with_unselected_groups`), and valid actions "
                "rejected by server (`server_rejected_valid_action_turns`) from raw model errors. "
                "`uniform_*` applies the exact same stateless read-only classifier across V1 and V2."
            ),
        }
        model_recovery_dynamics: dict[str, Any] = {
            "status": "ok",
            "m4_recovery_opportunities": m4_rec_opp,
            "m4_next_turn_raw_valid_rate": _ratio(m4_rec_raw_valid, m4_rec_opp, unit="recovery_turns"),
            "m4_next_turn_executable_after_m1_rate": _ratio(m4_rec_valid, m4_rec_opp, unit="recovery_turns"),
            "m4_next_turn_valid_action_rate": _ratio(m4_rec_valid, m4_rec_opp, unit="recovery_turns"),
            "m4_next_turn_env_accepted_rate": _ratio(m4_rec_prog, m4_rec_opp, unit="recovery_turns"),
            "m4_next_turn_env_progress_rate": _ratio(m4_rec_prog, m4_rec_opp, unit="recovery_turns"),
            "m4_next_turn_obs_changed_rate": _ratio(m4_rec_obs_changed, m4_rec_opp, unit="recovery_turns"),
            "m4_next_turn_repeat_raw_error_rate": _ratio(m4_rec_rep_raw, m4_rec_opp, unit="recovery_turns"),
            "m4_next_turn_reintercepted_rate": _ratio(m4_rec_reint, m4_rec_opp, unit="recovery_turns"),
            "m4_next_turn_repeat_error_rate": _ratio(m4_rec_rep, m4_rec_opp, unit="recovery_turns"),
            "m4_episodes_with_recovery_eventually_succeeded": m4_rec_ep_succ,
            "m5_buy_remind_opportunities": m5_rem_opp,
            "m5_next_turn_env_accepted_rate": _ratio(m5_rem_prog, m5_rem_opp, unit="remind_turns"),
            "m5_next_turn_env_progress_rate": _ratio(m5_rem_prog, m5_rem_opp, unit="remind_turns"),
            "budget_exhaustion_abort_rate": _ratio(
                status_counts.get("invalid_action_exhausted", 0) + status_counts.get("loop_aborted", 0),
                n,
                unit="episodes",
            ),
            "server_unsafe_abort_rate": _ratio(status_counts.get("server_state_uncertain", 0), n, unit="episodes"),
            "causality_note": (
                "`m4_next_turn_raw_valid_rate` excludes M1 format repairs (`m4_next_turn_executable_after_m1_rate` / "
                "legacy `m4_next_turn_valid_action_rate` includes them); `m4_next_turn_env_accepted_rate` (legacy "
                "`m4_next_turn_env_progress_rate`) measures server acceptance (`action_valid=True`), while "
                "`m4_next_turn_obs_changed_rate` checks actual raw observation change; `m4_next_turn_repeat_raw_error_rate` "
                "separates raw model errors from valid actions re-intercepted by loop guard (`m4_next_turn_reintercepted_rate`)."
            ),
        }
    else:
        model_raw_behavior = {
            "status": "not_computable",
            "reason": "missing_native_raw_action_classification",
            "note": "Legacy/replay traces lack per-turn `raw_action_class`; missing fields are NOT treated as zero errors.",
        }
        model_recovery_dynamics = {
            "status": "not_computable",
            "reason": "missing_native_raw_action_classification",
            "note": "Requires native V2 turn traces with `raw_action_class` and `intervention_category`.",
        }

    four_layer_audit = {
        "model_raw_behavior": model_raw_behavior,
        "harness_interventions": {
            "total_interventions": sum(intervention_by_type.values()),
            "by_intervention_category": dict(sorted(total_inv_cat.items())),
            "by_intervention_type": dict(sorted(intervention_by_type.items())),
            "episodes_with_intervention": _ratio(sum(1 for s in signals if s["total_interventions"] > 0), n, unit="episodes"),
        },
        "model_recovery_dynamics": model_recovery_dynamics,
        "system_outcomes_and_cost": {
            "system_success_rate": _ratio(
                sum(1 for ep in episodes if ep["reward_metrics"]["r_succ"] == 1.0), n, unit="episodes"
            ),
            "system_invalid_termination_rate": _ratio(
                status_counts.get("invalid_action", 0) + status_counts.get("invalid_action_exhausted", 0),
                n,
                unit="episodes",
            ),
            "system_malformed_termination_rate": _ratio(status_counts.get("malformed_action", 0), n, unit="episodes"),
            "system_loop_abort_rate": _ratio(status_counts.get("loop_aborted", 0), n, unit="episodes"),
            "system_server_unsafe_abort_rate": _ratio(status_counts.get("server_state_uncertain", 0), n, unit="episodes"),
            "mean_generation_turns": mean_gen,
            "mean_env_steps": mean_env,
            "mean_non_env_generation_turns": mean_non_env_gen_turns,
            "mean_extra_recovery_turns": mean_non_env_gen_turns,
            "metric_note": (
                "`system_invalid_termination_rate` (and legacy `invalid_action_rate`) measures episode-level "
                "termination due to invalid actions, NOT the model's raw invalid-action generation rate. "
                "`mean_non_env_generation_turns` (legacy alias `mean_extra_recovery_turns`) is the observed "
                "difference `mean_generation_turns - mean_env_steps` (local/intercepted turns), NOT a "
                "counterfactual causal extra-cost estimate relative to V1."
            ),
        },
    }

    harness_audit = {
        "harness_versions_seen": sorted({str(ep.get("harness_version") or "unknown") for ep in episodes}),
        "total_interventions": sum(intervention_by_type.values()),
        "total_local_interventions": total_local_inv,
        "total_normalized_actions": total_norm_act,
        "by_intervention_category": dict(sorted(total_inv_cat.items())),
        "by_intervention_type": dict(sorted(intervention_by_type.items())),
        "episodes_with_intervention": sum(1 for s in signals if s["total_interventions"] > 0),
        "raw_vs_executed_diff_turns": sum(s["raw_vs_exec_diff_turns"] for s in signals),
        "turns_with_modified_observation": sum(s["obs_modified_turns"] for s in signals),
        "recovered_after_intervention_episodes": sum(1 for s in signals if s["recovered_after_intervention"]),
        "v2_termination_counts": {
            k: status_counts.get(k, 0)
            for k in ("invalid_action_exhausted", "loop_aborted", "server_state_uncertain")
            if status_counts.get(k, 0) > 0
        },
        "causality_note": "Post-intervention success is descriptive only; causal attribution requires same-task controlled A/B comparison.",
    }

    # Capability slices (only populated if task_features cover episodes)
    slices: dict[str, dict[str, Any]] = {}
    if task_features:
        def slice_stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
            m = len(subset)
            if m == 0:
                return {"n": 0, "r_succ": None, "r_finish": None, "r_option": None, "r_attribute": None}
            return {
                "n": m,
                "r_succ": round(sum(e["reward_metrics"]["r_succ"] for e in subset) / m, 4),
                "r_finish": round(sum(e["reward_metrics"]["r_finish"] for e in subset) / m, 4),
                "r_option": round(sum(e["reward_metrics"]["r_option"] for e in subset) / m, 4),
                "r_attribute": round(sum(e["reward_metrics"]["r_attribute"] for e in subset) / m, 4),
            }

        matched = [ep for ep in episodes if str(ep["task_id"]) in task_features]
        if matched:
            slices["option_complexity"] = {
                "single_opt": slice_stats([e for e in matched if not task_features[str(e["task_id"])]["is_multi_opt"]]),
                "multi_opt": slice_stats([e for e in matched if task_features[str(e["task_id"])]["is_multi_opt"]]),
            }
            slices["price_jump_risk"] = {
                "opt_exceeds_budget": slice_stats([e for e in matched if task_features[str(e["task_id"])]["opt_exceeds_budget"]]),
                "within_budget": slice_stats([e for e in matched if not task_features[str(e["task_id"])]["opt_exceeds_budget"]]),
            }
            if all("opt_exceeds_budget_p1_aligned" in task_features[str(e["task_id"])] for e in matched):
                slices["price_jump_risk_p1_aligned"] = {
                    "opt_exceeds_budget_102pct": slice_stats([e for e in matched if task_features[str(e["task_id"])]["opt_exceeds_budget_p1_aligned"]]),
                    "within_budget_102pct": slice_stats([e for e in matched if not task_features[str(e["task_id"])]["opt_exceeds_budget_p1_aligned"]]),
                }
            by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for e in matched:
                by_dom[str(task_features[str(e["task_id"])]["domain_zh"])].append(e)
            slices["domain_zh"] = {dom: slice_stats(sub) for dom, sub in sorted(by_dom.items())}

    return {
        "label": run.label,
        "source_path": run.source_path,
        "trace_provenance": run.provenance,
        "identity": run.identity,
        "episodes": n,
        "has_turn_observations": bool(run.turns_by_task),
        "terminal_metrics": terminal_means,
        "status_counts": dict(sorted(status_counts.items())),
        "taxonomy_schema": "coarse_11_public_fields",
        "taxonomy_note": (
            "Uses the 11-class public-field error_taxonomy (with V2 terminations mapped into "
            "invalid_action/step_limit_loop), distinct from the Phase I retrospective 18-class MECE tree."
        ),
        "taxonomy_primary_counts": {c: primary_counts.get(c, 0) for c in CATEGORIES},
        "taxonomy_primary_rates": {c: round(primary_counts.get(c, 0) / n, 4) for c in CATEGORIES} if n else {},
        "process_metrics": process_metrics,
        "harness_audit": harness_audit,
        "four_layer_audit": four_layer_audit,
        "capability_slices": slices,
        "slice_definitions": {
            "price_jump_risk": "task_governance definition: substring-fallback option-price match & any goal option price > verbal_budget (no tolerance)",
            "price_jump_risk_p1_aligned": "Phase I retrospective definition: exact option-price match & max(goal_opt_prices) > stated_budget * 1.02",
        },
        "_classified": class_by_id,
    }


def mcnemar_exact_p(n01: int, n10: int) -> float:
    """Exact two-sided McNemar p-value using binomial tail via math.comb."""
    discordant = n01 + n10
    if discordant == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(discordant, i) for i in range(k + 1)) / (2 ** discordant)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 20261208,
) -> tuple[float, float] | None:
    if not diffs:
        return None
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_resamples)
    )
    lo = means[int(0.025 * n_resamples)]
    hi = means[min(n_resamples - 1, int(0.975 * n_resamples))]
    return round(lo, 4), round(hi, 4)


def compare_eval_runs(
    baseline: EvalRunData,
    candidate: EvalRunData,
    *,
    task_features: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Produce paired comparison report between baseline (A) and candidate (B) on exact common tasks."""
    sum_a = summarize_single_run(baseline, task_features=task_features)
    sum_b = summarize_single_run(candidate, task_features=task_features)

    ep_a = {str(e["task_id"]): e for e in baseline.episodes}
    ep_b = {str(e["task_id"]): e for e in candidate.episodes}
    common_ids = sorted(set(ep_a) & set(ep_b))
    n_common = len(common_ids)

    # Paired deltas on common tasks
    paired_deltas: dict[str, float | None] = {}
    for k in METRIC_KEYS:
        if n_common:
            paired_deltas[k] = round(
                sum(ep_b[t]["reward_metrics"][k] - ep_a[t]["reward_metrics"][k] for t in common_ids) / n_common,
                4,
            )
        else:
            paired_deltas[k] = None

    # Exact McNemar & Bootstrap CI on r_succ
    fixed_ids = [t for t in common_ids if ep_a[t]["reward_metrics"]["r_succ"] == 0.0 and ep_b[t]["reward_metrics"]["r_succ"] == 1.0]
    broken_ids = [t for t in common_ids if ep_a[t]["reward_metrics"]["r_succ"] == 1.0 and ep_b[t]["reward_metrics"]["r_succ"] == 0.0]
    diffs_succ = [ep_b[t]["reward_metrics"]["r_succ"] - ep_a[t]["reward_metrics"]["r_succ"] for t in common_ids]
    ci_95 = paired_bootstrap_ci(diffs_succ)
    p_val = round(mcnemar_exact_p(len(fixed_ids), len(broken_ids)), 6)

    # Shared-finished conditional comparison (eliminates survivorship bias when r_finish shifts)
    both_finished = [
        t for t in common_ids
        if ep_a[t]["reward_metrics"]["r_finish"] == 1.0 and ep_b[t]["reward_metrics"]["r_finish"] == 1.0
    ]
    n_bf = len(both_finished)
    shared_finished = {
        "common_finished_count": n_bf,
        "methodological_note": (
            "Conditioning on r_finish_A == 1 and r_finish_B == 1 mitigates survivorship shift "
            "from finish-rate changes, but does NOT eliminate all selection bias; interpret alongside full-set paired deltas."
        ),
        "metrics": {
            k: {
                "baseline": round(sum(ep_a[t]["reward_metrics"][k] for t in both_finished) / n_bf, 4) if n_bf else None,
                "candidate": round(sum(ep_b[t]["reward_metrics"][k] for t in both_finished) / n_bf, 4) if n_bf else None,
                "delta": round(sum(ep_b[t]["reward_metrics"][k] - ep_a[t]["reward_metrics"][k] for t in both_finished) / n_bf, 4) if n_bf else None,
            }
            for k in ("r_succ", "r_category", "r_attribute", "r_option", "r_price")
        },
    }

    trans = transition_matrix(
        [sum_a["_classified"][t] for t in common_ids],
        [sum_b["_classified"][t] for t in common_ids],
    )

    clean_a = {k: v for k, v in sum_a.items() if k != "_classified"}
    clean_b = {k: v for k, v in sum_b.items() if k != "_classified"}

    return {
        "schema_version": EVAL_REPORT_SCHEMA_VERSION,
        "baseline": clean_a,
        "candidate": clean_b,
        "paired_comparison": {
            "common_tasks": n_common,
            "baseline_only_tasks": len(set(ep_a) - set(ep_b)),
            "candidate_only_tasks": len(set(ep_b) - set(ep_a)),
            "terminal_metric_deltas": paired_deltas,
            "r_succ_fixed_count": len(fixed_ids),
            "r_succ_broken_count": len(broken_ids),
            "r_succ_mcnemar_p": p_val,
            "r_succ_bootstrap_95ci": list(ci_95) if ci_95 else None,
            "shared_finished_conditional": shared_finished,
            "taxonomy_transition": trans,
            "regressed_task_ids": broken_ids,
            "recovered_task_ids": fixed_ids,
        },
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render single-run or paired comparison report into readable Chinese Markdown."""
    lines: list[str] = ["# Evaluation V2 分析报告", ""]
    is_paired = "paired_comparison" in report

    def fmt_pct(v: float | None) -> str:
        return "—" if v is None else f"{v * 100:.2f}%"

    def fmt_delta(v: float | None) -> str:
        if v is None:
            return "—"
        sign = "+" if v > 0 else ""
        return f"{sign}{v * 100:.2f}pp"

    def fmt_ratio_cell(val: Mapping[str, Any]) -> str:
        status = val.get("status", "ok")
        if status == "not_computable":
            reason = val.get("reason", "missing_fields")
            return f"N/A (`{reason}`)"
        if val.get("denominator", 0) == 0:
            return "— (0/0)"
        return f"{fmt_pct(val.get('rate'))} ({val['numerator']}/{val['denominator']})"

    if not is_paired:
        run = report["run"]
        lines += [
            f"- **Run**：`{run['label']}` (`{run['episodes']}` tasks)",
            f"- **数据来源（Provenance）**：`{run['trace_provenance']}`（含逐轮观测：`{run['has_turn_observations']}`）",
            f"- **Harness 版本**：`{', '.join(run['harness_audit']['harness_versions_seen'])}`",
            "",
            "## 1. 终局指标（8 项）",
            "",
            "| 指标 | 数值 |",
            "|---|---:|",
        ]
        for k in METRIC_KEYS:
            lines.append(f"| `{k}` | {fmt_pct(run['terminal_metrics'][k])} |")
        lines += [
            "",
            "## 2. 过程指标（显式分子/分母；不可计算时显式标注原因）",
            "",
            "| 指标 | 数值 |",
            "|---|---:|",
        ]
        for k, val in run["process_metrics"].items():
            if isinstance(val, Mapping):
                lines.append(f"| `{k}` | {fmt_ratio_cell(val)} |")
            else:
                lines.append(f"| `{k}` | {val} |")
        fl = run.get("four_layer_audit") or {}
        mrb = fl.get("model_raw_behavior") or {}
        mrd = fl.get("model_recovery_dynamics") or {}
        soc = fl.get("system_outcomes_and_cost") or {}
        lines += [
            "",
            "## 3. 四层行为与系统解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果）",
            "",
            f"- **A. 模型原始行为**："
            + (
                f"逐轮原始错误率=`{fmt_ratio_cell(mrb['raw_model_error_turn_rate'])}`，统一口径原始错误率=`{fmt_ratio_cell(mrb['uniform_raw_model_error_turn_rate'])}`，含原始错误局占比=`{fmt_ratio_cell(mrb['episodes_with_raw_model_error_rate'])}`"
                f"（不含环境括号解析缺陷 `{mrb.get('env_parser_bug_bracket_turns', 0)}` 轮、合法购买提醒 `{mrb.get('valid_buy_with_unselected_turns', 0)}` 轮、合法动作被服务端拒绝 `{mrb.get('server_rejected_valid_action_turns', 0)}` 轮；同值连点 `{mrb.get('redundant_reclick_turns', 0)}` 轮）"
                if mrb.get("status") == "ok"
                else f"N/A (`{mrb.get('reason', 'not_computable')}` — 缺失原生字段，不视为零错误)"
            ),
            f"- **B. Harness 干预**：总计 `{run['harness_audit']['total_interventions']}` 次（本地拦截 `{run['harness_audit']['total_local_interventions']}`，规范化放行 `{run['harness_audit']['total_normalized_actions']}`，按类：`{json.dumps(run['harness_audit'].get('by_intervention_category', {}), ensure_ascii=False)}`，按细类：`{json.dumps(run['harness_audit']['by_intervention_type'], ensure_ascii=False)}`）",
            f"- **C. 模型恢复能力**："
            + (
                f"M4 恢复机会=`{mrd['m4_recovery_opportunities']}`，下一轮原始合法率=`{fmt_ratio_cell(mrd['m4_next_turn_raw_valid_rate'])}`，含M1可执行率=`{fmt_ratio_cell(mrd['m4_next_turn_executable_after_m1_rate'])}`，下一轮环境接受率=`{fmt_ratio_cell(mrd['m4_next_turn_env_accepted_rate'])}`，下一轮观测变化率=`{fmt_ratio_cell(mrd['m4_next_turn_obs_changed_rate'])}`，下一轮原始复错率=`{fmt_ratio_cell(mrd['m4_next_turn_repeat_raw_error_rate'])}`，下一轮再被拦截率=`{fmt_ratio_cell(mrd['m4_next_turn_reintercepted_rate'])}`，预算熔断率=`{fmt_ratio_cell(mrd['budget_exhaustion_abort_rate'])}`，服务端不确定中止率=`{fmt_ratio_cell(mrd['server_unsafe_abort_rate'])}`"
                if mrd.get("status") == "ok"
                else f"N/A (`{mrd.get('reason', 'not_computable')}`)"
            ),
            f"- **D. 系统终局与成本**：系统无效终止率=`{fmt_ratio_cell(soc['system_invalid_termination_rate'])}`（区别于模型原始错误率），平均生成轮数=`{soc.get('mean_generation_turns')}`，平均环境步数=`{soc.get('mean_env_steps')}`，生成数减环境步数差值=`{soc.get('mean_non_env_generation_turns')}` 轮/题（非反事实因果额外成本）",
            f"- 因果边界说明：{run['harness_audit']['causality_note']}",
            "",
        ]
        return "\n".join(lines)

    a = report["baseline"]
    b = report["candidate"]
    pc = report["paired_comparison"]
    lines += [
        f"- **Baseline (A)**：`{a['label']}`（`n={a['episodes']}`，provenance=`{a['trace_provenance']}`，harness=`{','.join(a['harness_audit']['harness_versions_seen'])}`）",
        f"- **Candidate (B)**：`{b['label']}`（`n={b['episodes']}`，provenance=`{b['trace_provenance']}`，harness=`{','.join(b['harness_audit']['harness_versions_seen'])}`）",
        f"- **配对共同任务数**：`{pc['common_tasks']}`（Fixed=`{pc['r_succ_fixed_count']}`，Broken=`{pc['r_succ_broken_count']}`，McNemar `p={pc['r_succ_mcnemar_p']}`，95% Bootstrap CI=`{pc['r_succ_bootstrap_95ci']}`）",
        "",
        "## 1. 终局指标对比（8 项）",
        "",
        f"| 指标 | {a['label']} | {b['label']} | 配对 Δ (B−A) |",
        "|---|---:|---:|---:|",
    ]
    for k in METRIC_KEYS:
        lines.append(
            f"| `{k}` | {fmt_pct(a['terminal_metrics'][k])} | {fmt_pct(b['terminal_metrics'][k])} | {fmt_delta(pc['terminal_metric_deltas'][k])} |"
        )

    sf = pc["shared_finished_conditional"]
    lines += [
        "",
        f"## 2. 共同完成交集受控指标（`r_finish_A == 1 ∧ r_finish_B == 1`, `n={sf['common_finished_count']}`）",
        "",
        "> 注：共同完成交集可缓解完成率变化带来的幸存者偏差，但**不能消除全部选择偏差**，须结合全集配对指标共同解读。",
        "",
        f"| 指标 | {a['label']} | {b['label']} | Δ (B−A) |",
        "|---|---:|---:|---:|",
    ]
    for k, vals in sf["metrics"].items():
        lines.append(f"| `cond_{k}` | {fmt_pct(vals['baseline'])} | {fmt_pct(vals['candidate'])} | {fmt_delta(vals['delta'])} |")

    lines += [
        "",
        "## 3. 过程指标（显式分子 / 分母；缺失字段显式标为 `N/A`）",
        "",
        f"| 指标 | {a['label']} | {b['label']} |",
        "|---|---:|---:|",
    ]
    for k in a["process_metrics"]:
        va, vb = a["process_metrics"][k], b["process_metrics"][k]
        if isinstance(va, Mapping) and isinstance(vb, Mapping):
            lines.append(f"| `{k}` | {fmt_ratio_cell(va)} | {fmt_ratio_cell(vb)} |")
        else:
            lines.append(f"| `{k}` | {va} | {vb} |")

    if a.get("capability_slices") and b.get("capability_slices"):
        lines += ["", "## 4. 能力切片对比（`r_succ`）", ""]
        for group_name in ("option_complexity", "price_jump_risk", "price_jump_risk_p1_aligned"):
            if group_name in a["capability_slices"] and group_name in b["capability_slices"]:
                lines += [f"### {group_name}", "", f"| 切片 | {a['label']} | {b['label']} |", "|---|---:|---:|"]
                for sname, sa in a["capability_slices"][group_name].items():
                    sb = b["capability_slices"][group_name].get(sname, {})
                    lines.append(f"| `{sname}` (n={sa['n']}) | {fmt_pct(sa.get('r_succ'))} | {fmt_pct(sb.get('r_succ'))} |")
                lines.append("")
        lines.append("> 切片口径说明：`price_jump_risk` 采用 `task_governance` 含子串回退匹配且无容差口径（`opt_price > budget`）；`price_jump_risk_p1_aligned` 采用 Phase I 复盘精确规格匹配且带 2% 容差口径（`max(goal_opt_prices) > 1.02×budget`）。两者定义不同，不可混用。")
        lines.append("")

    lines += [
        "## 5. 主错误类别分布与退化明细（11 类公开字段粗分类，非 18 类 MECE）",
        "",
        f"| 类别 | {a['label']} | {b['label']} |",
        "|---|---:|---:|",
    ]
    for cat in CATEGORIES:
        lines.append(
            f"| {CATEGORY_LABELS_ZH[cat]} (`{cat}`) | {fmt_pct(a['taxonomy_primary_rates'].get(cat))} ({a['taxonomy_primary_counts'].get(cat, 0)}) | {fmt_pct(b['taxonomy_primary_rates'].get(cat))} ({b['taxonomy_primary_counts'].get(cat, 0)}) |"
        )
    reg_preview = pc["regressed_task_ids"][:20]
    fl_a = a.get("four_layer_audit") or {}
    fl_b = b.get("four_layer_audit") or {}

    def fmt_fl_cell(fl: Mapping[str, Any], sec: str, key: str) -> str:
        s = fl.get(sec) or {}
        if s.get("status") == "not_computable":
            return f"N/A (`{s.get('reason', 'missing')}`)"
        val = s.get(key)
        if isinstance(val, Mapping):
            return fmt_ratio_cell(val)
        return "—" if val is None else str(val)

    lines += [
        "",
        "## 6. 四层解耦审计（模型原始错误 vs Harness 干预 vs 恢复能力 vs 系统结果与成本）",
        "",
        "> 注：本节明确区分“模型原始生成错误”与“系统终局终止”；`valid_env_parser_bug_bracket`（环境解析缺陷）与 `valid_buy_with_unselected_groups`（M5 提醒的合法下单）不计入模型错误；旧日志缺失字段显式标为 `N/A`。",
        "",
        f"| 维度 / 指标 | {a['label']} | {b['label']} |",
        "|---|---:|---:|",
        f"| `[A] 模型逐轮原始错误率 (turns)` | {fmt_fl_cell(fl_a, 'model_raw_behavior', 'raw_model_error_turn_rate')} | {fmt_fl_cell(fl_b, 'model_raw_behavior', 'raw_model_error_turn_rate')} |",
        f"| `[A] 含原始错误任务占比 (episodes)` | {fmt_fl_cell(fl_a, 'model_raw_behavior', 'episodes_with_raw_model_error_rate')} | {fmt_fl_cell(fl_b, 'model_raw_behavior', 'episodes_with_raw_model_error_rate')} |",
        f"| `[A] 环境括号解析缺陷轮数 (非模型错)` | {fmt_fl_cell(fl_a, 'model_raw_behavior', 'env_parser_bug_bracket_turns')} | {fmt_fl_cell(fl_b, 'model_raw_behavior', 'env_parser_bug_bracket_turns')} |",
        f"| `[A] 同值重复点击轮数` | {fmt_fl_cell(fl_a, 'model_raw_behavior', 'redundant_reclick_turns')} | {fmt_fl_cell(fl_b, 'model_raw_behavior', 'redundant_reclick_turns')} |",
        f"| `[B] Harness 总干预次数` | {a['harness_audit']['total_interventions']} | {b['harness_audit']['total_interventions']} |",
        f"| `[C] M4 恢复后下一轮合法率` | {fmt_fl_cell(fl_a, 'model_recovery_dynamics', 'm4_next_turn_valid_action_rate')} | {fmt_fl_cell(fl_b, 'model_recovery_dynamics', 'm4_next_turn_valid_action_rate')} |",
        f"| `[C] M4 恢复后下一轮有效推进率` | {fmt_fl_cell(fl_a, 'model_recovery_dynamics', 'm4_next_turn_env_progress_rate')} | {fmt_fl_cell(fl_b, 'model_recovery_dynamics', 'm4_next_turn_env_progress_rate')} |",
        f"| `[C] M4 恢复后下一轮复错率` | {fmt_fl_cell(fl_a, 'model_recovery_dynamics', 'm4_next_turn_repeat_error_rate')} | {fmt_fl_cell(fl_b, 'model_recovery_dynamics', 'm4_next_turn_repeat_error_rate')} |",
        f"| `[C] 预算熔断中止率 (episodes)` | {fmt_fl_cell(fl_a, 'model_recovery_dynamics', 'budget_exhaustion_abort_rate')} | {fmt_fl_cell(fl_b, 'model_recovery_dynamics', 'budget_exhaustion_abort_rate')} |",
        f"| `[C] 服务端不确定安全中止率` | {fmt_fl_cell(fl_a, 'model_recovery_dynamics', 'server_unsafe_abort_rate')} | {fmt_fl_cell(fl_b, 'model_recovery_dynamics', 'server_unsafe_abort_rate')} |",
        f"| `[D] 系统无效终止率 (episodes)` | {fmt_fl_cell(fl_a, 'system_outcomes_and_cost', 'system_invalid_termination_rate')} | {fmt_fl_cell(fl_b, 'system_outcomes_and_cost', 'system_invalid_termination_rate')} |",
        f"| `[D] 平均额外恢复生成轮数` | {fmt_fl_cell(fl_a, 'system_outcomes_and_cost', 'mean_extra_recovery_turns')} | {fmt_fl_cell(fl_b, 'system_outcomes_and_cost', 'mean_extra_recovery_turns')} |",
        "",
        f"- **退化任务（Success → Fail）**：共 `{len(pc['regressed_task_ids'])}` 题"
        + (f"，前 20 题：`{', '.join(reg_preview)}`" if reg_preview else "（无）"),
        f"- **Harness 干预按类明细 (B)**：`{json.dumps(b['harness_audit'].get('by_intervention_category', {}), ensure_ascii=False)}`",
        f"- **因果边界**：{b['harness_audit']['causality_note']}",
        "",
    ]
    return "\n".join(lines)
