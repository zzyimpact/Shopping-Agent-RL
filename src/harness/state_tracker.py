"""M2 — Pure-Observation Page Parser & Session State Tracker.

Strictly policy-visible: reads ONLY `policy_observation`, `available_actions`,
and actually executed valid actions. Mirrors `web_agent_text_env.py` server
state machine semantics:
- Entering `search` or `results` (including `search[...]`, `back to search`,
  and `< prev` from `item_page`) clears `current_item_key`, `selected_by_group`,
  `initial_price_range`, and per-item counters.
- Round-tripping `item_page` <-> `item_sub_page` (`description`/`features`/
  `reviews`/`attributes` then `< prev`) PRESERVES `selected_by_group`,
  `option_insertion_order`, `initial_price_range`, and `buy_warned`.
- Option updates ONLY happen on verified `action_valid=True` steps; blocked,
  refused, or invalid actions never mutate `selected_by_group`.
- Mirrors Python 3.7+ dict insertion-order behavior of `session["options"]`
  (used by `web_agent_text_env.py:524` to compute displayed `selected_price`).
- Conservative degradation: if an item page fails structural parsing or has
  ambiguous cross-group duplicate options, tracking degrades safely without
  echoing unreliable state to the model.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
import json
import re
from typing import Any, Mapping, Sequence

from harness.normalizer import parse_action_v2

NAV_BUTTONS = frozenset({
    "back to search",
    "< prev",
    "next >",
    "description",
    "features",
    "reviews",
    "attributes",
    "buy now",
})

SUBPAGE_BUTTONS = frozenset({
    "description",
    "features",
    "reviews",
    "attributes",
})

_SEARCH_AVAIL_RE = re.compile(r"\n\n搜索功能是否可用:\s*(True|False)")
_CLICKABLES_RE = re.compile(r"\n\n可点击的按钮:\s*(\[.*\])\s*$", re.DOTALL)
_PRICE_RANGE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s+to\s+([0-9]+(?:\.[0-9]+)?)")
_PRICE_SINGLE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")
_ASIN_RE = re.compile(r"^\d{8,16}$")


@dataclass(frozen=True)
class PriceInfo:
    low: float | None
    high: float | None
    is_range: bool
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "low": self.low,
            "high": self.high,
            "is_range": self.is_range,
            "raw_text": self.raw_text,
        }


@dataclass(frozen=True)
class ParsedItemPage:
    ok: bool
    reason: str = "ok"
    title: str = ""
    price: PriceInfo = field(default_factory=lambda: PriceInfo(None, None, False, ""))
    groups: dict[str, list[str]] = field(default_factory=dict)
    opt_to_groups: dict[str, list[str]] = field(default_factory=dict)
    single_valid_groups: dict[str, str] = field(default_factory=dict)
    missing_clickables: tuple[str, ...] = ()
    unassigned_opts: tuple[str, ...] = ()
    duplicate_opt_across_groups: tuple[str, ...] = ()

    @property
    def degraded(self) -> bool:
        return (
            not self.ok
            or bool(self.missing_clickables)
            or bool(self.unassigned_opts)
            or bool(self.duplicate_opt_across_groups)
        )


def split_policy_observation(
    obs: str,
    available_actions: Mapping[str, Any] | None = None,
) -> tuple[str, bool, list[str]]:
    """Split a policy_observation into ``(page_text, has_search_bar, clickables)``."""
    text = str(obs or "")
    m_search = _SEARCH_AVAIL_RE.search(text)
    m_click = _CLICKABLES_RE.search(text)
    page_text = text[: m_search.start()] if m_search else text

    if isinstance(available_actions, Mapping):
        has_search = bool(available_actions.get("has_search_bar", False))
        raw_cl = available_actions.get("clickables") or []
        if isinstance(raw_cl, Sequence) and not isinstance(raw_cl, (str, bytes)):
            clickables = [str(c) for c in raw_cl if str(c).lower() != "search"]
            return page_text, has_search, clickables

    has_search = (m_search.group(1) == "True") if m_search else False
    clickables = []
    if m_click:
        try:
            parsed = json.loads(m_click.group(1))
            if isinstance(parsed, list):
                clickables = [str(c) for c in parsed if str(c).lower() != "search"]
        except ValueError:
            clickables = []
    return page_text, has_search, clickables


def classify_page_type(page_text: str, has_search: bool, clickables: Sequence[str]) -> str:
    """Classify current visible page into `search | results | item | item_sub | done | other`."""
    cset = {str(c).lower() for c in clickables}
    if "Purchased [SEP]" in page_text or "Thank you for shopping with us!" in page_text:
        return "done"
    if has_search and not cset:
        return "search"
    if "Page " in page_text and "Total results:" in page_text:
        return "results"
    if "buy now" in cset and "description" in cset:
        return "item"
    if "back to search" in cset and "< prev" in cset and "buy now" not in cset:
        return "item_sub"
    return "other"


def parse_price_field(price_seg: str) -> PriceInfo:
    """Parse ``'价格: 42.0 to 388.0'`` or ``'价格: 999.0'`` into ``PriceInfo``."""
    raw = price_seg.replace("价格:", "", 1).strip()
    m_range = _PRICE_RANGE_RE.match(raw)
    if m_range:
        return PriceInfo(
            low=float(m_range.group(1)),
            high=float(m_range.group(2)),
            is_range=True,
            raw_text=raw,
        )
    m_single = _PRICE_SINGLE_RE.match(raw)
    if m_single:
        val = float(m_single.group(1))
        return PriceInfo(low=val, high=val, is_range=False, raw_text=raw)
    return PriceInfo(low=None, high=None, is_range=False, raw_text=raw)


def parse_item_page(page_text: str, clickables: Sequence[str]) -> ParsedItemPage:
    """Parse an item detail page strictly from visible observation & clickables.

    Handles the upstream `engine.py:300` `.strip().replace('/', ' | ')` bug where
    option values ending in `/` carry a trailing space in `clickables` while
    `convert_html_to_text()` strips that trailing space in page text.
    """
    segs = [s.strip() for s in page_text.split(" [SEP] ")]
    opt_clickables = [str(c) for c in clickables if str(c).lower() not in NAV_BUTTONS]

    # Map stripped lowercase text -> list of canonical clickables to detect collisions conservatively.
    stripped_to_canonicals: dict[str, list[str]] = defaultdict(list)
    for c in opt_clickables:
        stripped_to_canonicals[c.strip().lower()].append(c)

    try:
        prev_idx = segs.index("< Prev")
    except ValueError:
        return ParsedItemPage(ok=False, reason="no_prev")

    price_idx = next(
        (i for i in range(prev_idx + 1, len(segs)) if segs[i].startswith("价格:")),
        None,
    )
    if price_idx is None or price_idx < prev_idx + 2:
        return ParsedItemPage(ok=False, reason="no_price")

    title = segs[price_idx - 1]
    price = parse_price_field(segs[price_idx])
    opt_block = segs[prev_idx + 1 : price_idx - 1]

    groups: dict[str, list[str]] = {}
    current_group: str | None = None
    unassigned_opts: list[str] = []
    opt_to_groups: dict[str, list[str]] = defaultdict(list)

    # Track consumption cursor when multiple clickables share the same stripped key (edge guard).
    used_cursor: dict[str, int] = defaultdict(int)

    for seg in opt_block:
        seg_key = seg.strip().lower()
        candidates = stripped_to_canonicals.get(seg_key)
        if candidates:
            idx = min(used_cursor[seg_key], len(candidates) - 1)
            canonical_opt = candidates[idx]
            used_cursor[seg_key] += 1
            if current_group is None:
                unassigned_opts.append(canonical_opt)
            else:
                groups[current_group].append(canonical_opt)
                opt_to_groups[canonical_opt.lower()].append(current_group)
        else:
            current_group = seg
            if current_group not in groups:
                groups[current_group] = []

    duplicate_opt_across_groups = tuple(
        opt for opt, gs in opt_to_groups.items() if len(set(gs)) > 1
    )
    assigned_lower = {o.lower() for vals in groups.values() for o in vals}
    missing_clickables = tuple(c for c in opt_clickables if c.lower() not in assigned_lower)

    single_valid_groups: dict[str, str] = {}
    for gname, vals in groups.items():
        real_vals = [v for v in vals if "勿拍" not in v and "测试" not in v]
        if len(real_vals) == 1:
            single_valid_groups[gname] = real_vals[0]

    return ParsedItemPage(
        ok=True,
        reason="ok",
        title=title,
        price=price,
        groups=groups,
        opt_to_groups={k: list(dict.fromkeys(v)) for k, v in opt_to_groups.items()},
        single_valid_groups=single_valid_groups,
        missing_clickables=missing_clickables,
        unassigned_opts=tuple(unassigned_opts),
        duplicate_opt_across_groups=duplicate_opt_across_groups,
    )


class SessionStateTracker:
    """Policy-visible session state tracker synchronized with `WebAgentTextEnv`."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.page_type: str = "search"
        self.has_search_bar: bool = True
        self.clickables: list[str] = []
        self.current_item_asin: str | None = None
        self.current_item_key: str | None = None
        self.current_item_page: ParsedItemPage | None = None
        self.initial_price_range: PriceInfo | None = None
        self.displayed_price: PriceInfo | None = None
        self.price_history_by_option: dict[str, PriceInfo] = {}
        # OrderedDict mirrors Python 3.7+ dict insertion order of server `session["options"]`.
        self.selected_by_group: OrderedDict[str, str] = OrderedDict()
        self.uncertain_groups: set[str] = set()
        self.tracking_degraded: bool = False
        self.degraded_reason: str | None = None
        self.last_clicked_option: str | None = None
        self.last_clicked_group: str | None = None
        self.group_revision_counts: dict[str, int] = defaultdict(int)
        # Per-group history of distinct/revisited selected values on the current item.
        self.group_selection_history: dict[str, list[str]] = defaultdict(list)
        self.group_revisit_counts: dict[str, int] = defaultdict(int)
        self.buy_warned_for_current_item: bool = False
        self.last_search_query: str | None = None
        self.consecutive_same_search: int = 0
        self.no_progress_search_query: str | None = None
        self.no_progress_search_streak: int = 0
        self.search_bounced_via_back_to_search: bool = False
        self.subpage_return_count: int = 0
        self.price_jump_detected: bool = False

    def _clear_item_state(self) -> None:
        self.current_item_asin = None
        self.current_item_key = None
        self.current_item_page = None
        self.initial_price_range = None
        self.displayed_price = None
        self.price_history_by_option = {}
        self.selected_by_group = OrderedDict()
        self.uncertain_groups = set()
        self.tracking_degraded = False
        self.degraded_reason = None
        self.last_clicked_option = None
        self.last_clicked_group = None
        self.group_revision_counts = defaultdict(int)
        self.group_selection_history = defaultdict(list)
        self.group_revisit_counts = defaultdict(int)
        self.buy_warned_for_current_item = False
        self.price_jump_detected = False

    def mark_degraded(self, reason: str) -> None:
        """Mark current-item state tracking as untrusted (sticky until item state clears)."""
        self.tracking_degraded = True
        if self.degraded_reason is None:
            self.degraded_reason = reason

    def _item_signature(self, parsed: ParsedItemPage, asin_hint: str | None) -> str:
        group_sig = "|".join(f"{g}:{len(vals)}" for g, vals in parsed.groups.items())
        return f"{asin_hint or ''}::{parsed.title}::{group_sig}"

    def on_reset(
        self,
        raw_observation: str,
        available_actions: Mapping[str, Any] | None = None,
    ) -> None:
        self.reset()
        self.observe_page(raw_observation, available_actions=available_actions)

    def observe_page(
        self,
        raw_observation: str,
        *,
        available_actions: Mapping[str, Any] | None = None,
        executed_action: str | None = None,
        action_valid: bool | None = None,
    ) -> None:
        """Update tracker strictly from a real environment observation and executed valid action."""
        prev_page_type = self.page_type
        page_text, has_search, clickables = split_policy_observation(
            raw_observation, available_actions=available_actions
        )
        new_page_type = classify_page_type(page_text, has_search, clickables)
        self.has_search_bar = has_search
        self.clickables = list(clickables)

        # Parse executed action if it actually succeeded on the server.
        act_name: str | None = None
        act_arg: str | None = None
        if executed_action is not None and action_valid is True:
            act_name, act_arg = parse_action_v2(executed_action.strip())

        # Track repeated identical searches (strict consecutive + provably no-progress alternating).
        if act_name == "search" and act_arg is not None:
            q_norm = re.sub(r"\s+", " ", act_arg.strip().lower())
            if q_norm == self.last_search_query:
                self.consecutive_same_search += 1
            else:
                self.last_search_query = q_norm
                self.consecutive_same_search = 1
            if new_page_type in {"results", "search"}:
                if q_norm == self.no_progress_search_query:
                    self.no_progress_search_streak += 1
                else:
                    self.no_progress_search_query = q_norm
                    self.no_progress_search_streak = 1
            else:
                self.no_progress_search_query = None
                self.no_progress_search_streak = 0
            self.search_bounced_via_back_to_search = False
        elif act_name == "click":
            self.consecutive_same_search = 0
            is_direct_results_bounce = (
                act_arg is not None
                and act_arg.strip().lower() == "back to search"
                and prev_page_type == "results"
                and new_page_type == "search"
                and self.no_progress_search_query is not None
            )
            if is_direct_results_bounce:
                # Provably zero-progress bounce from results back to search without
                # viewing any product, paginating, or inspecting subpages.
                self.search_bounced_via_back_to_search = True
            else:
                # Any product click, pagination (`next >`/`< prev`), subpage, or return
                # from an item page represents genuine exploration progress -> reset streak.
                self.no_progress_search_query = None
                self.no_progress_search_streak = 0
                self.search_bounced_via_back_to_search = False

        # Server clears item & options upon entering search or search_results.
        if new_page_type in {"search", "results"}:
            self._clear_item_state()
            self.page_type = new_page_type
            return

        if new_page_type == "item_sub":
            # Entering subpage preserves current item state (matching web_agent_text_env.py).
            self.page_type = "item_sub"
            return

        if new_page_type == "done":
            self.page_type = "done"
            return

        if new_page_type == "item":
            parsed = parse_item_page(page_text, clickables)
            asin_hint = self.current_item_asin
            entering_new_product = False
            if (
                act_name == "click"
                and act_arg is not None
                and prev_page_type == "results"
                and _ASIN_RE.match(act_arg.strip())
            ):
                asin_hint = act_arg.strip()
                entering_new_product = True

            new_sig = self._item_signature(parsed, asin_hint) if parsed.ok else None
            # Detect product switch if we came from results/search OR title+group signature changed.
            if (
                entering_new_product
                or prev_page_type in {"search", "results"}
                or (
                    self.current_item_key is not None
                    and new_sig is not None
                    and new_sig != self.current_item_key
                )
            ):
                self._clear_item_state()
                self.current_item_asin = asin_hint
                self.current_item_key = new_sig

            if prev_page_type == "item_sub" and self.selected_by_group:
                self.subpage_return_count += 1

            self.current_item_page = parsed
            # Sticky item-scoped degradation: once tracking becomes untrusted on the
            # current product (e.g. failed parse, cross-group ambiguity, or unmapped
            # executed option click), never auto-recover until server state is cleanly
            # reset by entering search/results or switching to a new product.
            if parsed.degraded:
                reason = (
                    parsed.reason if not parsed.ok else
                    "duplicate_opt_across_groups" if parsed.duplicate_opt_across_groups else
                    "missing_clickables" if parsed.missing_clickables else
                    "unassigned_opts"
                )
                self.mark_degraded(reason)
            self.page_type = "item"

            if not parsed.ok:
                return

            if self.current_item_key is None:
                self.current_item_key = new_sig

            # Record initial price ONLY on first arrival to this product before any option click.
            if self.initial_price_range is None:
                self.initial_price_range = parsed.price

            prev_price = self.displayed_price
            self.displayed_price = parsed.price

            # Apply option state mutation ONLY when a real valid option click just succeeded.
            if (
                act_name == "click"
                and act_arg is not None
                and action_valid is True
                and prev_page_type == "item"
            ):
                arg_low = act_arg.lower()
                if arg_low not in NAV_BUTTONS:
                    matched_groups = parsed.opt_to_groups.get(arg_low, [])
                    if len(matched_groups) == 1:
                        grp = matched_groups[0]
                        canonical_val = next(
                            (v for v in parsed.groups.get(grp, ()) if v.lower() == arg_low),
                            act_arg,
                        )
                        prev_val = self.selected_by_group.get(grp)
                        history = self.group_selection_history[grp]
                        if prev_val is not None and prev_val.lower() != canonical_val.lower():
                            self.group_revision_counts[grp] += 1
                            if canonical_val.lower() in history:
                                self.group_revisit_counts[grp] += 1
                        if not history or history[-1] != canonical_val.lower():
                            history.append(canonical_val.lower())
                        # OrderedDict update of existing key preserves original insertion order,
                        # exactly matching Python dict behavior in `web_agent_text_env.py:510`!
                        self.selected_by_group[grp] = canonical_val
                        self.last_clicked_option = canonical_val
                        self.last_clicked_group = grp
                        if parsed.price.low is not None:
                            self.price_history_by_option[canonical_val.lower()] = parsed.price
                    elif len(matched_groups) > 1:
                        # Ambiguous cross-group duplicate option: do not guess group assignment.
                        self.mark_degraded("ambiguous_cross_group_option_click")
                        self.uncertain_groups.update(matched_groups)
                    else:
                        # Executed valid non-nav click on item page could not be mapped to any group:
                        # server state may have changed in a way tracker cannot verify -> sticky degrade.
                        self.mark_degraded("unmapped_valid_option_click")

            # Detect upward displayed price jump vs initial range low or previous displayed price.
            if parsed.price.low is not None:
                init_low = self.initial_price_range.low if self.initial_price_range else None
                if (
                    (init_low is not None and parsed.price.low > init_low + 1e-6)
                    or (prev_price is not None and prev_price.low is not None and parsed.price.low > prev_price.low + 1e-6)
                ):
                    self.price_jump_detected = True
            return

        # Fallback for any unrecognized page type: stay conservative.
        self.page_type = new_page_type

    def unselected_groups(self) -> list[str]:
        if self.current_item_page is None or not self.current_item_page.ok:
            return []
        return [
            g for g in self.current_item_page.groups.keys()
            if g not in self.selected_by_group and g not in self.uncertain_groups
        ]

    def group_for_option(self, option_value: str) -> str | None:
        """Return unique option group name for `option_value`, or None if unknown/ambiguous."""
        if self.current_item_page is None or not self.current_item_page.ok:
            return None
        groups = self.current_item_page.opt_to_groups.get(option_value.lower(), [])
        if len(groups) == 1:
            return groups[0]
        return None

    def price_driver_group(self) -> str | None:
        """Return the group currently driving displayed price (last inserted key in server options)."""
        if not self.selected_by_group:
            return None
        return next(reversed(self.selected_by_group))

    def has_visited_option_in_group(self, group: str, option_value: str) -> bool:
        """Return True if `option_value` was previously selected in `group` on the current item."""
        return option_value.lower() in self.group_selection_history.get(group, ())

    def snapshot(self) -> dict[str, Any]:
        """Return compact policy-visible state snapshot for Evaluation V2 trace logging."""
        return {
            "page_type": self.page_type,
            "current_item_asin": self.current_item_asin,
            "tracking_degraded": self.tracking_degraded,
            "degraded_reason": self.degraded_reason,
            "selected_by_group": dict(self.selected_by_group),
            "option_insertion_order": list(self.selected_by_group.keys()),
            "group_revisit_counts": dict(self.group_revisit_counts),
            "unselected_groups": self.unselected_groups(),
            "single_valid_groups": (
                dict(self.current_item_page.single_valid_groups)
                if self.current_item_page and self.current_item_page.ok
                else {}
            ),
            "initial_price_range": (
                self.initial_price_range.to_dict() if self.initial_price_range else None
            ),
            "displayed_price": (
                self.displayed_price.to_dict() if self.displayed_price else None
            ),
            "price_driver_group": self.price_driver_group(),
            "price_jump_detected": self.price_jump_detected,
            "buy_warned_for_current_item": self.buy_warned_for_current_item,
            "subpage_return_count": self.subpage_return_count,
            "no_progress_search_query": self.no_progress_search_query,
            "no_progress_search_streak": self.no_progress_search_streak,
            "search_bounced_via_back_to_search": self.search_bounced_via_back_to_search,
        }
