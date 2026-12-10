"""CPU mechanism tests for Harness V2 M2 (State Tracking) and M3 (Price-Safe State Echo)."""

from __future__ import annotations

import json

from harness.config import HarnessV2Config
from harness.state_echo import format_state_echo, inject_state_echo
from harness.state_tracker import SessionStateTracker, parse_item_page


def _make_item_obs(
    title: str,
    price_str: str,
    groups: dict[str, list[str]],
    *,
    clickables_override: list[str] | None = None,
) -> tuple[str, dict]:
    parts = ["Instruction:", "买一件灰色外套", "Back to Search", "< Prev"]
    clickables = ["back to search", "< prev"]
    for gname, vals in groups.items():
        parts.append(gname)
        for v in vals:
            parts.append(v.strip())
            clickables.append(v.lower())
    parts.extend([title, f"价格: {price_str}", "店铺: 测试店", "Description", "Features", "Reviews", "Buy Now"])
    clickables.extend(["description", "features", "reviews", "buy now"])
    if clickables_override is not None:
        clickables = clickables_override
    avail = {"has_search_bar": False, "clickables": clickables}
    obs = (
        " [SEP] ".join(parts)
        + f"\n\n搜索功能是否可用: False\n\n可点击的按钮: {json.dumps(clickables, ensure_ascii=False)}"
    )
    return obs, avail


def _make_results_obs() -> tuple[str, dict]:
    clickables = ["back to search", "next >", "1000000001", "1000000002"]
    avail = {"has_search_bar": False, "clickables": clickables}
    obs = (
        "Instruction: [SEP] 买一件灰色外套 [SEP] Back to Search [SEP] Page 1 (Total results: 20) [SEP] "
        "1000000001 [SEP] 外套A [SEP] 200.0 to 1086.0"
        + f"\n\n搜索功能是否可用: False\n\n可点击的按钮: {json.dumps(clickables, ensure_ascii=False)}"
    )
    return obs, avail


def _make_subpage_obs() -> tuple[str, dict]:
    clickables = ["back to search", "< prev"]
    avail = {"has_search_bar": False, "clickables": clickables}
    obs = (
        "Instruction: [SEP] 买一件灰色外套 [SEP] Back to Search [SEP] < Prev [SEP] 纯棉面料"
        + f"\n\n搜索功能是否可用: False\n\n可点击的按钮: {json.dumps(clickables, ensure_ascii=False)}"
    )
    return obs, avail


def test_m2_preserves_state_across_subpage_and_clears_on_results_or_product_switch():
    tracker = SessionStateTracker()
    tracker.on_reset("买一件灰色外套\n\n搜索功能是否可用: True\n\n可点击的按钮: []", {"has_search_bar": True, "clickables": []})
    assert tracker.page_type == "search"

    # Search -> results
    res_obs, res_avail = _make_results_obs()
    tracker.observe_page(res_obs, available_actions=res_avail, executed_action="search[灰色外套]", action_valid=True)
    assert tracker.page_type == "results"

    # Enter item 1000000001
    item_obs_init, item_avail = _make_item_obs(
        "春季风衣外套",
        "200.0 to 1086.0",
        {"颜色分类": ["灰色外套", "黑色外套"], "尺码": ["s", "m"]},
    )
    tracker.observe_page(item_obs_init, available_actions=item_avail, executed_action="click[1000000001]", action_valid=True)
    assert tracker.page_type == "item"
    assert tracker.current_item_asin == "1000000001"
    assert tracker.initial_price_range.is_range is True
    assert tracker.initial_price_range.low == 200.0
    assert tracker.initial_price_range.high == 1086.0
    assert tracker.selected_by_group == {}

    # Failed / invalid action MUST NOT mutate selected_by_group
    tracker.observe_page(item_obs_init, available_actions=item_avail, executed_action="click[灰色外套]", action_valid=False)
    assert tracker.selected_by_group == {}

    # Valid option click 1: 颜色分类 -> 灰色外套 (price becomes 452.0)
    item_obs_p1, _ = _make_item_obs(
        "春季风衣外套",
        "452.0",
        {"颜色分类": ["灰色外套", "黑色外套"], "尺码": ["s", "m"]},
    )
    tracker.observe_page(item_obs_p1, available_actions=item_avail, executed_action="click[灰色外套]", action_valid=True)
    assert dict(tracker.selected_by_group) == {"颜色分类": "灰色外套"}
    assert tracker.unselected_groups() == ["尺码"]
    assert tracker.price_driver_group() == "颜色分类"

    # Visit description subpage -> state MUST be preserved
    sub_obs, sub_avail = _make_subpage_obs()
    tracker.observe_page(sub_obs, available_actions=sub_avail, executed_action="click[description]", action_valid=True)
    assert tracker.page_type == "item_sub"
    assert dict(tracker.selected_by_group) == {"颜色分类": "灰色外套"}

    # Return via `< prev` -> state STILL preserved!
    tracker.observe_page(item_obs_p1, available_actions=item_avail, executed_action="click[< prev]", action_valid=True)
    assert tracker.page_type == "item"
    assert dict(tracker.selected_by_group) == {"颜色分类": "灰色外套"}
    assert tracker.subpage_return_count == 1
    assert tracker.initial_price_range.is_range is True

    # Valid option click 2: 尺码 -> s (price jumps to 1086.0)
    item_obs_p2, _ = _make_item_obs(
        "春季风衣外套",
        "1086.0",
        {"颜色分类": ["灰色外套", "黑色外套"], "尺码": ["s", "m"]},
    )
    tracker.observe_page(item_obs_p2, available_actions=item_avail, executed_action="click[s]", action_valid=True)
    assert list(tracker.selected_by_group.items()) == [("颜色分类", "灰色外套"), ("尺码", "s")]
    assert tracker.price_driver_group() == "尺码"
    assert tracker.price_jump_detected is True

    # Legitimate same-group revision: 颜色分类 -> 黑色外套 (dict insertion order stays [颜色分类, 尺码]!)
    tracker.observe_page(item_obs_p2, available_actions=item_avail, executed_action="click[黑色外套]", action_valid=True)
    assert list(tracker.selected_by_group.items()) == [("颜色分类", "黑色外套"), ("尺码", "s")]
    assert tracker.price_driver_group() == "尺码"
    assert tracker.group_revision_counts["颜色分类"] == 1

    # Return to results via `< prev` -> MUST clear all item state
    tracker.observe_page(res_obs, available_actions=res_avail, executed_action="click[< prev]", action_valid=True)
    assert tracker.page_type == "results"
    assert tracker.selected_by_group == {}
    assert tracker.initial_price_range is None
    assert tracker.current_item_asin is None


def test_m2_degrades_safely_on_cross_group_duplicate_or_unparseable_page():
    # Cross-group duplicate option "标准" -> degraded=True, M3 refuses to echo unreliable state
    obs, avail = _make_item_obs(
        "测试商品",
        "100.0",
        {"版本": ["标准", "加强"], "包装": ["标准", "礼盒"]},
    )
    tracker = SessionStateTracker()
    tracker.observe_page(obs, available_actions=avail)
    assert tracker.tracking_degraded is True
    assert format_state_echo(tracker, HarnessV2Config()) is None

    # Trailing space clickable aligns cleanly without degradation
    obs_ws, avail_ws = _make_item_obs(
        "美妆商品",
        "88.0",
        {"颜色分类": ["#05 粉白色 | 青 | ", "#06 自然色"]},
    )
    parsed = parse_item_page(obs_ws.split("\n\n搜索功能是否可用:")[0], avail_ws["clickables"])
    assert parsed.ok is True
    assert parsed.degraded is False
    assert parsed.groups["颜色分类"] == ["#05 粉白色 | 青 | ", "#06 自然色"]


def test_m2_sticky_degradation_does_not_auto_recover_on_same_item_until_state_reset():
    """Once tracking degrades on an item (e.g. unparseable turn or ambiguous/unmapped valid click),
    subsequent clean item pages on the SAME product MUST remain degraded until leaving to results/search.
    """
    tracker = SessionStateTracker()
    res_obs, res_avail = _make_results_obs()
    tracker.observe_page(res_obs, available_actions=res_avail)

    clean_obs, clean_avail = _make_item_obs(
        "春季外套",
        "200.0 to 500.0",
        {"颜色分类": ["灰色", "黑色"], "尺码": ["s", "m"]},
    )
    tracker.observe_page(clean_obs, available_actions=clean_avail, executed_action="click[1000000001]", action_valid=True)
    assert tracker.tracking_degraded is False

    # Turn triggers an executed valid non-nav click that cannot be mapped to any known group
    tracker.observe_page(clean_obs, available_actions=clean_avail, executed_action="click[神秘隐藏规格]", action_valid=True)
    assert tracker.tracking_degraded is True
    assert tracker.degraded_reason == "unmapped_valid_option_click"
    assert format_state_echo(tracker, HarnessV2Config()) is None

    # Next turn renders a clean item page -> MUST STAY DEGRADED (sticky!)
    tracker.observe_page(clean_obs, available_actions=clean_avail, executed_action="click[灰色]", action_valid=True)
    assert tracker.tracking_degraded is True
    assert format_state_echo(tracker, HarnessV2Config()) is None

    # Visiting subpage and returning -> STILL degraded!
    sub_obs, sub_avail = _make_subpage_obs()
    tracker.observe_page(sub_obs, available_actions=sub_avail, executed_action="click[description]", action_valid=True)
    tracker.observe_page(clean_obs, available_actions=clean_avail, executed_action="click[< prev]", action_valid=True)
    assert tracker.tracking_degraded is True
    assert format_state_echo(tracker, HarnessV2Config()) is None

    # Returning to search results clears server options -> safe to recover trusted tracking!
    tracker.observe_page(res_obs, available_actions=res_avail, executed_action="click[< prev]", action_valid=True)
    assert tracker.tracking_degraded is False
    assert tracker.degraded_reason is None
    tracker.observe_page(clean_obs, available_actions=clean_avail, executed_action="click[1000000002]", action_valid=True)
    assert tracker.tracking_degraded is False
    assert format_state_echo(tracker, HarnessV2Config()) is not None


def test_m3_price_safe_echo_includes_range_anchor_and_transparent_single_valid_group():
    obs_init, avail = _make_item_obs(
        "冬季棉服",
        "200.0 to 1086.0",
        {"颜色分类": ["灰色", "黑色"], "尺码": ["其它", "测试勿拍"]},
    )
    obs_after, _ = _make_item_obs(
        "冬季棉服",
        "1086.0",
        {"颜色分类": ["灰色", "黑色"], "尺码": ["其它", "测试勿拍"]},
    )
    tracker = SessionStateTracker()
    tracker.observe_page(obs_init, available_actions=avail)
    cfg = HarnessV2Config()
    echo_init = format_state_echo(tracker, cfg)
    assert echo_init is not None
    assert "未选规格组" in echo_init
    assert "未选中；仅1个可选项 '其它'，不会自动选中" in echo_init
    assert "仅1个有效项" not in echo_init
    assert "[规格说明]" in echo_init
    assert "系统不会自动选中任何规格" in echo_init
    assert "未涉及的页面规格组无需强行选择" in echo_init
    assert "[价格参考]" not in echo_init  # Still showing original range price

    # After clicking option -> displayed price switches from range to single value
    tracker.observe_page(obs_after, available_actions=avail, executed_action="click[灰色]", action_valid=True)
    echo_after = format_state_echo(tracker, cfg)
    assert echo_after is not None
    assert "[价格参考]" in echo_after
    assert "200.0 to 1086.0" in echo_after
    assert "1086.0" in echo_after
    # Strict safety check: never implies low bound makes purchase safe or reveals hidden checkout price
    assert "放心购买" not in echo_after
    assert "必选" not in echo_after

    injected = inject_state_echo(obs_after, echo_after)
    assert injected.index("[商品状态]") < injected.index("搜索功能是否可用:")
