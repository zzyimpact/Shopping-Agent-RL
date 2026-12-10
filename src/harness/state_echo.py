"""M3 — Price-Safe Minimal State Echo.

Formats a compact, strictly policy-visible status summary for `item` pages:
- Shows currently selected options and remaining unselected visible option groups.
- Transparently notes single-valid-option groups (excluding "勿拍"/"测试") without
  ever auto-clicking them or claiming all page groups are mandatory evaluator goals.
- When a product initially showed a price range and clicking an option switched the
  displayed price to a single option price, echoes the previously seen initial price
  range and explains the UI's single-option display mechanism objectively (without
  referencing hidden checkout prices or hidden budgets, and without implying that a
  low range bound makes purchase safe).
- Designed as pure functions reusable by Eval, future Teacher V2, GRPO, and offline
  SFT trajectory re-projection.
"""

from __future__ import annotations

import json
import re

from harness.config import HarnessV2Config
from harness.state_tracker import SessionStateTracker

_SEARCH_MARKER_RE = re.compile(r"\n\n搜索功能是否可用:\s*(True|False)")


def format_unselected_groups(tracker: SessionStateTracker) -> list[str]:
    """Format unselected page option groups truthfully without implying auto-selection."""
    unselected = tracker.unselected_groups()
    single_valid = (
        tracker.current_item_page.single_valid_groups
        if tracker.current_item_page and tracker.current_item_page.ok
        else {}
    )
    formatted: list[str] = []
    for grp in unselected:
        if grp in single_valid:
            formatted.append(
                f"{grp}(未选中；仅1个可选项 '{single_valid[grp]}'，不会自动选中)"
            )
        else:
            formatted.append(f"{grp}(未选中)")
    return formatted


def format_state_echo(
    tracker: SessionStateTracker,
    config: HarnessV2Config,
) -> str | None:
    """Build the compact M3 state echo block for the current item page, or None."""
    if not config.enable_m3_state_echo:
        return None
    if tracker.page_type != "item":
        return None
    if tracker.current_item_page is None or not tracker.current_item_page.ok:
        return None
    if tracker.tracking_degraded:
        # Conservative: never echo potentially inaccurate group/option tracking.
        return None

    selected_json = json.dumps(dict(tracker.selected_by_group), ensure_ascii=False)
    unselected_fmt = format_unselected_groups(tracker)
    unselected_json = json.dumps(unselected_fmt, ensure_ascii=False)
    lines = [
        f"[商品状态] 已选规格: {selected_json} | 未选规格组: {unselected_json}"
    ]
    if unselected_fmt:
        lines.append(
            "[规格说明] 系统不会自动选中任何规格（即使该组仅有1个可选项）；"
            "如用户需求涉及该规格，请显式点击对应选项，未涉及的页面规格组无需强行选择。"
        )

    if config.enable_m3_price_anchor:
        init_p = tracker.initial_price_range
        cur_p = tracker.displayed_price
        if (
            init_p is not None
            and init_p.is_range
            and init_p.low is not None
            and init_p.high is not None
            and cur_p is not None
            and not cur_p.is_range
            and cur_p.low is not None
        ):
            lines.append(
                f"[价格参考] 当前显示单项标价: {cur_p.raw_text}"
                f"（进页时商品区间价: {init_p.low} to {init_p.high}；"
                "页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）"
            )

    return "\n".join(lines)


def inject_state_echo(raw_observation: str, echo_block: str | None) -> str:
    """Insert `echo_block` immediately before the available-actions footer."""
    if not echo_block:
        return raw_observation
    text = str(raw_observation)
    match = _SEARCH_MARKER_RE.search(text)
    if match is None:
        return f"{text}\n\n{echo_block}"
    idx = match.start()
    return f"{text[:idx]}\n\n{echo_block}{text[idx:]}"
