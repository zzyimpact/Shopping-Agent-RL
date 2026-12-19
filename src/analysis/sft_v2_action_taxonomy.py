"""WP-A3.2.0 §1.3: Environment-State-Aware Fine-Grained Critical Supervised Action Classifier.

Classifies every assistant turn in an SFT-V2 record using actual page state, clickables,
observed item identity, state transitions, and target task_id (offline diagnostic truth only) —
NEVER treating arbitrary numeric clicks as product ASINs or bare `< prev` strings as wrong-item exits.

Action taxonomy (mutually exclusive fine-grained classes):
  - exit_mismatched_item_to_list     : On a non-target product detail page -> click[< prev] returning to search list
  - exit_mismatched_item_to_search   : On a non-target product detail page -> click[back to search] to rewrite/re-search
  - exit_target_or_reasonable_item   : On the target product detail page -> click[< prev] or click[back to search] (potential mechanical/detour exit)
  - return_from_subpage_to_detail    : On a subpage (features/description/reviews) -> click[< prev] back to detail page
  - exit_subpage_to_search           : On a subpage -> click[back to search]
  - list_back_to_search_for_rewrite  : On a search results list -> click[back to search] to rewrite query
  - query_initial_search             : Initial search[...] on search entry page
  - query_rewrite_effective          : Subsequent search[...] with distinct query text (not repeating an earlier query)
  - query_repeat_or_low_gain         : Subsequent search[...] repeating an earlier query verbatim/normalized
  - list_reselection_after_exit      : Clicking a list product ASIN AFTER previously exiting a different item
  - list_initial_selection           : Clicking a list product ASIN on initial search page (before any item exit)
  - subpage_inspection_click         : Clicking features / description / reviews on a detail page
  - option_selection                 : Clicking an option button on a product detail page (including numeric options like "37", "41"!)
  - purchase_closure                 : Clicking buy now on a product detail page
  - pagination_click                 : Clicking next > / < prev page on search results list
  - other_or_unknown                 : Any uncategorized action
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Mapping, Sequence

ACTION_RE = re.compile(r"Action:\s*(search|click)\[(.*)\]\s*$", re.IGNORECASE | re.DOTALL)
SEP_ASIN_RE = re.compile(r"^\d{8,16}$")


def detect_page_type(obs_text: str) -> str:
    """Detect real ShopSim V2.2 page type from policy observation text."""
    txt = str(obs_text or "")
    if "搜索功能是否可用: True" in txt and "Page " not in txt and "[商品状态]" not in txt:
        return "search_entry"
    if "Page " in txt and "Total results:" in txt:
        return "search_results_list"
    if "[商品状态]" in txt or "[价格参考]" in txt or '"buy now"' in txt.lower():
        return "product_detail"
    if "< Prev [SEP]" in txt and '"< prev"' in txt.lower() and '"buy now"' not in txt.lower():
        return "subpage"
    return "unknown"


def extract_search_list_asins(obs_text: str) -> list[str]:
    """Extract ordered product ASINs from a verified search_results_list observation."""
    if detect_page_type(obs_text) != "search_results_list":
        return []
    # Prefer the explicit 可点击的按钮 JSON list if present (authoritative environment clickables)
    m_btn = re.search(r"可点击的按钮:\s*(\[.*?\])\s*$", obs_text, re.DOTALL)
    if m_btn:
        import json
        try:
            btns = json.loads(m_btn.group(1))
            asins = [str(b).strip() for b in btns if SEP_ASIN_RE.fullmatch(str(b).strip())]
            if asins:
                return asins
        except Exception:
            pass
    parts = [p.strip() for p in obs_text.split("[SEP]")]
    return [p for p in parts if SEP_ASIN_RE.fullmatch(p)]


def extract_action_from_turn(asst_content: str, turn_record: Mapping[str, Any] | None = None) -> tuple[str, str]:
    """Extract (kind, arg) prioritizing verified executed_action from turn_records when available."""
    raw_act = ""
    if turn_record and turn_record.get("executed_action"):
        raw_act = str(turn_record["executed_action"]).strip()
    if not raw_act:
        m = ACTION_RE.search(str(asst_content or "").strip())
        if m:
            raw_act = f"{m.group(1).lower()}[{m.group(2).strip()}]"
    m2 = re.match(r"^(search|click)\[(.*)\]$", raw_act, re.IGNORECASE | re.DOTALL)
    if not m2:
        return ("other", raw_act)
    return (m2.group(1).lower(), m2.group(2).strip())


def classify_record_turns(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Classify every assistant turn in an SFT-V2 record with full state-transition context."""
    target_tid = str(record.get("task_id") or "")
    msgs = record.get("messages") or []
    masks = record.get("turn_loss_mask") or []
    t_recs = record.get("turn_records") or []

    asst_pairs: list[tuple[str, str]] = []
    last_user = ""
    for m in msgs:
        role = m.get("role")
        if role == "user":
            last_user = str(m.get("content") or "")
        elif role == "assistant":
            asst_pairs.append((last_user, str(m.get("content") or "")))

    current_item_asin: str | None = None
    has_exited_any_item = False
    exited_mismatched_items: set[str] = set()
    seen_queries_norm: set[str] = set()
    results: list[dict[str, Any]] = []

    for idx, (u_obs, a_txt) in enumerate(asst_pairs):
        trec = t_recs[idx] if idx < len(t_recs) else None
        supervised = bool(masks[idx]) if idx < len(masks) else False
        page_type = detect_page_type(u_obs)
        list_asins = extract_search_list_asins(u_obs) if page_type == "search_results_list" else []
        kind, arg = extract_action_from_turn(a_txt, trec)
        low = arg.lower()

        action_class = "other_or_unknown"
        clicked_item_rank: int | None = None
        clicked_is_target: bool | None = None
        current_item_is_target: bool | None = (
            (current_item_asin == target_tid) if (current_item_asin and target_tid) else None
        )

        if kind == "search":
            q_norm = re.sub(r"\s+", " ", low).strip()
            if not seen_queries_norm:
                action_class = "query_initial_search"
            elif q_norm in seen_queries_norm:
                action_class = "query_repeat_or_low_gain"
            else:
                action_class = "query_rewrite_effective"
            seen_queries_norm.add(q_norm)
            current_item_asin = None

        elif kind == "click":
            if page_type == "search_results_list":
                if low == "back to search":
                    action_class = "list_back_to_search_for_rewrite"
                elif low in ("next >", "< prev", "< prev page"):
                    action_class = "pagination_click"
                elif low in list_asins:
                    clicked_item_rank = list_asins.index(low) + 1
                    clicked_is_target = (low == target_tid) if target_tid else None
                    action_class = (
                        "list_reselection_after_exit" if has_exited_any_item else "list_initial_selection"
                    )
                    current_item_asin = low
                else:
                    action_class = "other_or_unknown"

            elif page_type == "subpage":
                if low == "< prev":
                    action_class = "return_from_subpage_to_detail"
                elif low == "back to search":
                    action_class = "exit_subpage_to_search"
                    if current_item_asin:
                        has_exited_any_item = True
                    current_item_asin = None
                else:
                    action_class = "other_or_unknown"

            elif page_type == "product_detail":
                if low == "buy now":
                    action_class = "purchase_closure"
                elif low in ("features", "description", "reviews"):
                    action_class = "subpage_inspection_click"
                elif low == "< prev":
                    has_exited_any_item = True
                    if current_item_asin and target_tid and current_item_asin == target_tid:
                        action_class = "exit_target_or_reasonable_item"
                    else:
                        action_class = "exit_mismatched_item_to_list"
                        if current_item_asin:
                            exited_mismatched_items.add(current_item_asin)
                    current_item_asin = None
                elif low == "back to search":
                    has_exited_any_item = True
                    if current_item_asin and target_tid and current_item_asin == target_tid:
                        action_class = "exit_target_or_reasonable_item"
                    else:
                        action_class = "exit_mismatched_item_to_search"
                        if current_item_asin:
                            exited_mismatched_items.add(current_item_asin)
                    current_item_asin = None
                else:
                    # On product_detail, any other clickable (including numeric sizes like "37", "41") is an option!
                    action_class = "option_selection"

        results.append({
            "record_id": str(record.get("record_id") or ""),
            "task_id": target_tid,
            "data_origin": str(record.get("data_origin") or ""),
            "turn_index": idx,
            "supervised": supervised,
            "page_type": page_type,
            "action_kind": kind,
            "action_arg": arg,
            "action_class": action_class,
            "current_item_asin_before": current_item_asin if action_class in ("option_selection", "purchase_closure", "subpage_inspection_click") else None,
            "current_item_is_target": current_item_is_target,
            "clicked_item_rank": clicked_item_rank,
            "clicked_is_target": clicked_is_target,
        })

    return results


def summarize_records_action_taxonomy(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate supervised and masked turn counts across fine-grained action classes."""
    sup_counts: Counter[str] = Counter()
    masked_counts: Counter[str] = Counter()
    by_origin: dict[str, Counter[str]] = {}
    exit_item_details: list[dict[str, Any]] = []

    for r in records:
        orig = str(r.get("data_origin") or "unknown")
        by_origin.setdefault(orig, Counter())
        for item in classify_record_turns(r):
            cls = item["action_class"]
            if item["supervised"]:
                sup_counts[cls] += 1
                by_origin[orig][cls] += 1
                if cls in (
                    "exit_mismatched_item_to_list",
                    "exit_mismatched_item_to_search",
                    "exit_target_or_reasonable_item",
                ):
                    exit_item_details.append({
                        "record_id": item["record_id"],
                        "task_id": item["task_id"],
                        "data_origin": orig,
                        "turn_index": item["turn_index"],
                        "action_class": cls,
                        "action": f"{item['action_kind']}[{item['action_arg']}]",
                    })
            else:
                masked_counts[cls] += 1

    total_sup = sum(sup_counts.values())
    return {
        "total_records": len(records),
        "total_supervised_turns": total_sup,
        "total_masked_turns": sum(masked_counts.values()),
        "supervised_by_action_class": {
            k: {"count": v, "pct": round(100.0 * v / total_sup, 2) if total_sup else 0.0}
            for k, v in sup_counts.most_common()
        },
        "masked_by_action_class": dict(masked_counts.most_common()),
        "supervised_by_origin": {k: dict(v.most_common()) for k, v in sorted(by_origin.items())},
        "supervised_item_exit_turn_details": exit_item_details,
    }
