#!/usr/bin/env python3
"""
Phase II Preliminary Investigation — Script 03:
Lightweight CPU prototype validation of Harness V2 parsing, state tracking,
action normalization, loop detection, and price-range anchoring across ALL
4,029 verified Phase I replay episodes (replay_E0, replay_E1, replay_E3) +
raw responses (to inspect malformed/invalid actions).

Note: Strictly an offline research prototype — does NOT modify production code.
Outputs:
  - tables/03_harness_v2_prototype_validation.json
"""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl")
REPO = ROOT / "Shopping-Agent-RL-phase2-prep"
REPLAY_DIR = (
    ROOT
    / "phase1-assets-intake/phase1-closeout-interim-v1/x/replay-full-and-pilot/replay-pilot-20261201/full"
)
OUT_DIR = REPO / "experiments/results/phase2_preliminary/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAV_BUTTONS = {
    "back to search", "< prev", "next >",
    "description", "features", "reviews", "attributes", "buy now",
}


def split_policy_obs(obs: str) -> tuple[str, bool, list[str]]:
    """Split policy_observation into (page_text, has_search_bar, clickables)."""
    m_search = re.search(r"\n\n搜索功能是否可用:\s*(True|False)", obs)
    m_click = re.search(r"\n\n可点击的按钮:\s*(\[.*\])\s*$", obs, re.DOTALL)
    page_text = obs[: m_search.start()] if m_search else obs
    has_search = (m_search.group(1) == "True") if m_search else False
    clickables: list[str] = []
    if m_click:
        try:
            clickables = json.loads(m_click.group(1))
        except Exception:
            clickables = []
    return page_text, has_search, clickables


def classify_page_type(page_text: str, has_search: bool, clickables: list[str]) -> str:
    cset = set(clickables)
    if has_search and not clickables:
        return "search"
    if "Page " in page_text and "Total results:" in page_text:
        return "results"
    if "buy now" in cset and "description" in cset:
        return "item"
    if "back to search" in cset and "< prev" in cset and "buy now" not in cset:
        return "item_sub"
    if "Purchased [SEP]" in page_text:
        return "done"
    return "other"


def parse_price_field(price_seg: str) -> tuple[float | None, float | None, bool]:
    """Parse '价格: 42.0 to 388.0' or '价格: 999.0' -> (low, high, is_range)."""
    s = price_seg.replace("价格:", "").strip()
    m_range = re.match(r"([0-9]+(?:\.[0-9]+)?)\s+to\s+([0-9]+(?:\.[0-9]+)?)", s)
    if m_range:
        return float(m_range.group(1)), float(m_range.group(2)), True
    m_single = re.match(r"([0-9]+(?:\.[0-9]+)?)", s)
    if m_single:
        v = float(m_single.group(1))
        return v, v, False
    return None, None, False


def parse_item_page(page_text: str, clickables: list[str]) -> dict[str, Any]:
    """Pure observation-only item_page parser (ZERO evaluator ground truth)."""
    segs = [s.strip() for s in page_text.split(" [SEP] ")]
    # Option clickables are clickables not in NAV_BUTTONS
    # Note: engine.py runs .strip().replace('/', ' | ') so values ending with '/'
    # carry a trailing space in clickables while convert_html_to_text() strips it.
    opt_clickables = [c for c in clickables if c not in NAV_BUTTONS]
    opt_click_by_stripped = {c.strip().lower(): c for c in opt_clickables}

    # Locate '< Prev' and '价格:'
    try:
        prev_idx = segs.index("< Prev")
    except ValueError:
        return {"ok": False, "reason": "no_prev"}

    price_idx = next((i for i in range(prev_idx + 1, len(segs)) if segs[i].startswith("价格:")), None)
    if price_idx is None or price_idx < prev_idx + 2:
        return {"ok": False, "reason": "no_price"}

    title = segs[price_idx - 1]
    price_low, price_high, is_range = parse_price_field(segs[price_idx])
    opt_block = segs[prev_idx + 1 : price_idx - 1]

    # Parse option groups from opt_block using opt_click_by_stripped
    groups: dict[str, list[str]] = {}
    current_group: str | None = None
    unassigned_opts: list[str] = []
    duplicate_opt_across_groups: list[str] = []
    opt_to_groups: dict[str, list[str]] = defaultdict(list)

    for seg in opt_block:
        seg_key = seg.strip().lower()
        if seg_key in opt_click_by_stripped:
            canonical_opt = opt_click_by_stripped[seg_key]
            if current_group is None:
                unassigned_opts.append(canonical_opt)
            else:
                groups[current_group].append(canonical_opt)
                opt_to_groups[canonical_opt].append(current_group)
        else:
            # New option group header
            current_group = seg
            if current_group not in groups:
                groups[current_group] = []

    for o, gs in opt_to_groups.items():
        if len(set(gs)) > 1:
            duplicate_opt_across_groups.append(o)

    # Check coverage: did every clickable option get assigned to a group?
    assigned_set = {o for vals in groups.values() for o in vals}
    missing_clickables = [c for c in opt_clickables if c not in assigned_set]

    # Identify single-valid-option groups (excluding '勿拍'/'测试')
    single_valid_groups = {}
    for g, vals in groups.items():
        real_vals = [v for v in vals if "勿拍" not in v and "测试" not in v]
        if len(real_vals) == 1:
            single_valid_groups[g] = real_vals[0]

    return {
        "ok": True,
        "title": title,
        "price_low": price_low,
        "price_high": price_high,
        "is_range": is_range,
        "groups": groups,
        "opt_to_groups": dict(opt_to_groups),
        "missing_clickables": missing_clickables,
        "unassigned_opts": unassigned_opts,
        "duplicate_opt_across_groups": duplicate_opt_across_groups,
        "single_valid_groups": single_valid_groups,
    }


def try_deterministic_normalize(raw_action: str, clickables: list[str], has_search: bool) -> dict[str, Any]:
    """Conservative, unambiguous action normalizer prototype (NEVER guesses when ambiguous)."""
    act = raw_action.strip()
    # 1. Non-greedy parse: ^(search|click)\[(.*)\]$
    m_ng = re.match(r"^(search|click)\[(.*)\]$", act, re.DOTALL)
    if m_ng:
        aname, aarg = m_ng.group(1).lower(), m_ng.group(2)
        if aname == "search":
            if has_search and aarg.strip():
                return {"status": "already_valid_or_non_greedy_search", "normalized": f"search[{aarg.strip()}]"}
            return {"status": "unrepairable_search_unavailable"}
        # click
        low = aarg.lower()
        cset = set(clickables)
        if low in cset:
            # Check if upstream greedy regex would have broken it (embedded [ or ])
            m_up = re.match(r"(.+)\[(.+)\]", act)
            if m_up is None or m_up.group(1) != "click" or m_up.group(2).lower() != low:
                return {"status": "fixed_embedded_bracket_requires_server_parser", "normalized": f"click[{low}]"}
            return {"status": "already_valid", "normalized": f"click[{low}]"}

        # Rule A: strip outer whitespace & matching quotes ('...' / "..." / “...” / `...`)
        cand = aarg.strip()
        for lq, rq in [('"', '"'), ("'", "'"), ("“", "”"), ("`", "`"), ("‘", "’")]:
            if len(cand) >= 2 and cand.startswith(lq) and cand.endswith(rq):
                cand = cand[1:-1].strip()
        if cand.lower() in cset:
            return {"status": "fixed_quotes_or_whitespace", "normalized": f"click[{cand.lower()}]"}

        # Rule B: collapse internal whitespace & full-width spaces (\xa0, \u3000) -> unique match only
        def fold_ws(s: str) -> str:
            return re.sub(r"[\s\u00a0\u3000]+", "", s).lower()

        folded_target = fold_ws(cand)
        ws_matches = [c for c in clickables if fold_ws(c) == folded_target]
        if len(ws_matches) == 1:
            return {"status": "fixed_whitespace_unique", "normalized": f"click[{ws_matches[0]}]"}
        if len(ws_matches) > 1:
            return {"status": "ambiguous_refused"}

        # Rule C: trailing noise after closing ']' (e.g., 'click[buy now] ...')
        m_trail = re.match(r"^click\[([^\]]+)\].+", act)
        if m_trail and m_trail.group(1).strip().lower() in cset:
            return {"status": "fixed_trailing_text", "normalized": f"click[{m_trail.group(1).strip().lower()}]"}

        return {"status": "unmatched_click"}

    # 2. Full-width bracket mistake: click【xxx】... -> click[【xxx】...]
    if act.lower().startswith("click【"):
        arg = act[5:].strip()
        if arg.lower() in set(clickables):
            return {"status": "fixed_fullwidth_bracket", "normalized": f"click[{arg.lower()}]"}
        # Also try stripping trailing closing ']' if model wrote click【xxx】]
        if arg.endswith("]") and arg[:-1].strip().lower() in set(clickables):
            return {"status": "fixed_fullwidth_bracket", "normalized": f"click[{arg[:-1].strip().lower()}]"}

    return {"status": "unparseable_malformed"}


def main() -> None:
    results = {}
    for model_tag, fname in [("E0", "replay_E0.jsonl"), ("E1", "replay_E1.jsonl"), ("E3", "replay_E3.jsonl")]:
        path = REPLAY_DIR / fname
        ep_count = 0
        item_turns = 0
        parse_ok = 0
        parse_fail_reasons = Counter()
        turns_with_missing_clickables = 0
        turns_with_unassigned_opts = 0
        turns_with_dup_opt_across_groups = 0
        turns_with_single_val_group = 0

        # State tracker stats (simulated on recorded actions)
        total_opt_clicks = 0
        redundant_reclicks = 0
        episodes_with_redundant_reclick = 0
        legit_revisions = 0
        episodes_with_legit_revision = 0
        episodes_legit_revision_succeeded = 0
        price_jump_up_events = 0
        episodes_with_price_jump_up = 0
        subpage_preserved_opts_returns = 0

        # Invalid / malformed action classification
        invalid_by_page_and_norm = Counter()
        malformed_by_page_and_norm = Counter()
        invalid_subpage_buy_now = 0
        echo_extra_chars_per_item_turn = []

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                ep = json.loads(line)
                ep_count += 1
                turns = ep.get("turns") or []

                # Per-episode Harness V2 state simulator
                current_asin: str | None = None
                initial_price_range: tuple[float | None, float | None, bool] | None = None
                selected_by_group: dict[str, str] = {}
                ep_had_redundant = False
                ep_had_revision = False
                ep_had_price_jump = False
                prev_page_type = "search"
                prev_displayed_price: float | None = None

                for t in turns:
                    obs = t.get("observation_before") or ""
                    act = t.get("action") or ""
                    valid = t.get("action_valid")

                    page_text, has_search, clickables = split_policy_obs(obs)
                    ptype = classify_page_type(page_text, has_search, clickables)

                    # Track page transitions for state clearing (matching web_agent_text_env.py!)
                    if ptype in ("search", "results"):
                        current_asin = None
                        initial_price_range = None
                        selected_by_group = {}
                        prev_displayed_price = None
                    elif ptype == "item":
                        item_turns += 1
                        parsed = parse_item_page(page_text, clickables)
                        if parsed["ok"]:
                            parse_ok += 1
                            if parsed["missing_clickables"]:
                                turns_with_missing_clickables += 1
                            if parsed["unassigned_opts"]:
                                turns_with_unassigned_opts += 1
                            if parsed["duplicate_opt_across_groups"]:
                                turns_with_dup_opt_across_groups += 1
                            if parsed["single_valid_groups"]:
                                turns_with_single_val_group += 1

                            if initial_price_range is None:
                                initial_price_range = (parsed["price_low"], parsed["price_high"], parsed["is_range"])
                            else:
                                # Detect upward displayed price jump vs initial lower bound or previous price
                                cur_p = parsed["price_low"]
                                init_low = initial_price_range[0]
                                if cur_p is not None and (
                                    (init_low is not None and cur_p > init_low + 1e-6)
                                    or (prev_displayed_price is not None and cur_p > prev_displayed_price + 1e-6)
                                ):
                                    price_jump_up_events += 1
                                    ep_had_price_jump = True
                            prev_displayed_price = parsed["price_low"]

                            if prev_page_type == "item_sub" and selected_by_group:
                                subpage_preserved_opts_returns += 1

                            # Measure compact state echo string length
                            unselected = [g for g in parsed["groups"].keys() if g not in selected_by_group]
                            echo_line = f"[商品状态] 已选规格: {json.dumps(selected_by_group, ensure_ascii=False)} | 未选规格组: {json.dumps(unselected, ensure_ascii=False)}"
                            if initial_price_range[2] and not parsed["is_range"] and initial_price_range[0] is not None:
                                echo_line += f" | 商品原始区间价: {initial_price_range[0]} to {initial_price_range[1]}（单项标价随所点规格变动，结算以商品基础价为准）"
                            echo_extra_chars_per_item_turn.append(len(echo_line))

                            # Simulate action effect on selected_by_group
                            m_click = re.match(r"^click\[(.*)\]$", act.strip(), re.DOTALL)
                            if m_click and valid:
                                arg_low = m_click.group(1).lower()
                                if arg_low in parsed["opt_to_groups"]:
                                    total_opt_clicks += 1
                                    # Match first group (or unique group)
                                    grp = parsed["opt_to_groups"][arg_low][0]
                                    if grp in selected_by_group:
                                        if selected_by_group[grp] == arg_low:
                                            redundant_reclicks += 1
                                            ep_had_redundant = True
                                        else:
                                            legit_revisions += 1
                                            ep_had_revision = True
                                    selected_by_group[grp] = arg_low
                        else:
                            parse_fail_reasons[parsed["reason"]] += 1

                    # Analyze invalid / malformed turns
                    if valid is False:
                        norm = try_deterministic_normalize(act, clickables, has_search)
                        invalid_by_page_and_norm[(ptype, norm["status"])] += 1
                        if ptype == "item_sub" and act.strip().lower() == "click[buy now]":
                            invalid_subpage_buy_now += 1
                    elif valid is None and ep.get("status") == "malformed_action" and t is turns[-1]:
                        norm = try_deterministic_normalize(act, clickables, has_search)
                        malformed_by_page_and_norm[(ptype, norm["status"])] += 1

                    prev_page_type = ptype

                if ep_had_redundant:
                    episodes_with_redundant_reclick += 1
                if ep_had_revision:
                    episodes_with_legit_revision += 1
                    if float((ep.get("reward_metrics") or {}).get("r_succ", 0.0)) == 1.0:
                        episodes_legit_revision_succeeded += 1
                if ep_had_price_jump:
                    episodes_with_price_jump_up += 1

        results[model_tag] = {
            "episodes": ep_count,
            "item_turns": item_turns,
            "item_page_parse_ok": parse_ok,
            "item_page_parse_ok_pct": round(100 * parse_ok / max(1, item_turns), 3),
            "parse_fail_reasons": dict(parse_fail_reasons),
            "turns_with_missing_clickables": turns_with_missing_clickables,
            "turns_with_unassigned_opts": turns_with_unassigned_opts,
            "turns_with_dup_opt_across_groups": turns_with_dup_opt_across_groups,
            "turns_with_single_val_group": turns_with_single_val_group,
            "total_opt_clicks": total_opt_clicks,
            "redundant_reclicks": redundant_reclicks,
            "episodes_with_redundant_reclick": episodes_with_redundant_reclick,
            "legit_revisions": legit_revisions,
            "episodes_with_legit_revision": episodes_with_legit_revision,
            "episodes_legit_revision_succeeded": episodes_legit_revision_succeeded,
            "price_jump_up_events": price_jump_up_events,
            "episodes_with_price_jump_up": episodes_with_price_jump_up,
            "subpage_preserved_opts_returns": subpage_preserved_opts_returns,
            "invalid_subpage_buy_now": invalid_subpage_buy_now,
            "invalid_by_page_and_norm": {str(k): v for k, v in invalid_by_page_and_norm.most_common(25)},
            "malformed_by_page_and_norm": {str(k): v for k, v in malformed_by_page_and_norm.most_common(25)},
            "echo_chars_mean_per_item_turn": round(statistics.mean(echo_extra_chars_per_item_turn), 1) if echo_extra_chars_per_item_turn else 0,
            "echo_chars_p95_per_item_turn": round(sorted(echo_extra_chars_per_item_turn)[int(0.95 * len(echo_extra_chars_per_item_turn))], 1) if echo_extra_chars_per_item_turn else 0,
        }

    with open(OUT_DIR / "03_harness_v2_prototype_validation.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
