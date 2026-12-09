"""CPU mechanism tests for Harness V2 M1 — Conservative Action Normalization & V2 Parser."""

from __future__ import annotations

import pytest

from harness.normalizer import normalize_action, parse_action_v2


def test_parse_action_v2_handles_embedded_ascii_brackets():
    cases = [
        ("click[卷翘cp[睫毛打底膏+持久卷翘睫毛夹]]", "click", "卷翘cp[睫毛打底膏+持久卷翘睫毛夹]"),
        ("click[[vin]二阶魔方-高清光面版]", "click", "[vin]二阶魔方-高清光面版"),
        ("click[035[普通款]pc黑色 | 黑顶]", "click", "035[普通款]pc黑色 | 黑顶"),
        ("click[太阳能暖光 - [带双面贴和磁铁]]", "click", "太阳能暖光 - [带双面贴和磁铁]"),
        ("search[儿童 [加厚] 羽绒服]", "search", "儿童 [加厚] 羽绒服"),
    ]
    for raw, exp_name, exp_arg in cases:
        name, arg = parse_action_v2(raw)
        assert name == exp_name
        assert arg == exp_arg


def test_m1_normalizes_embedded_bracket_clickable_and_marks_v2_parser_required():
    opt = "卷翘cp[睫毛打底膏+持久卷翘睫毛夹]"
    avail = {"has_search_bar": False, "clickables": ["back to search", "< prev", opt, "buy now"]}
    res = normalize_action(
        raw_response=f"Thought: select option\nAction: click[{opt}]",
        raw_extracted_action=f"click[{opt}]",
        available_actions=avail,
    )
    assert res.valid_against_page is True
    assert res.normalized_action == f"click[{opt}]"
    assert res.harness_intervention == "normalized_v2_bracket_parse"
    assert res.requires_v2_server_parser is True


def test_m1_strips_outer_quotes_and_whitespace_only_when_unambiguous():
    avail = {"has_search_bar": False, "clickables": ["buy now", "红色", "灰色外套"]}
    for raw in ('click["buy now"]', "click['buy now']", "click[“红色”]", "click[  灰色外套  ]"):
        res = normalize_action(
            raw_response=f"Thought: ok\nAction: {raw}",
            raw_extracted_action=raw,
            available_actions=avail,
        )
        assert res.valid_against_page is True
        assert res.harness_intervention == "normalized_quotes_ws"
        assert res.normalized_action in {"click[buy now]", "click[红色]", "click[灰色外套]"}


def test_m1_fixes_engine_trailing_space_and_refuses_ambiguous_whitespace_collision():
    # Upstream engine.py `.strip().replace('/', ' | ')` produces trailing space for values ending in `/`
    trailing_opt = "#05 粉白色 局部提亮 | 青 | "
    avail_unique = {"has_search_bar": False, "clickables": [trailing_opt, "buy now"]}
    res_ok = normalize_action(
        raw_response="Thought: click\nAction: click[#05 粉白色 局部提亮 | 青 |]",
        raw_extracted_action="click[#05 粉白色 局部提亮 | 青 |]",
        available_actions=avail_unique,
    )
    assert res_ok.valid_against_page is True
    assert res_ok.normalized_action == f"click[{trailing_opt}]"
    assert res_ok.harness_intervention == "normalized_whitespace_unique"

    # Ambiguous whitespace collision MUST be refused (never guess!)
    avail_ambig = {"has_search_bar": False, "clickables": ["黑 白色", "黑白 色", "buy now"]}
    res_ambig = normalize_action(
        raw_response="Thought: click\nAction: click[黑白色]",
        raw_extracted_action="click[黑白色]",
        available_actions=avail_ambig,
    )
    assert res_ambig.valid_against_page is False
    assert res_ambig.ambiguous is True
    assert res_ambig.reason == "ambiguous_whitespace_refused"


def test_m1_fullwidth_brackets_and_mixed_closing_bracket_and_ambiguity_refusal():
    opt = "【护眼推荐】配1.67防蓝光辐射镜片"
    avail = {"has_search_bar": False, "clickables": [opt, "buy now"]}
    res = normalize_action(
        raw_response=f"Thought: ok\nAction: click{opt}",
        raw_extracted_action=f"click{opt}",
        available_actions=avail,
    )
    assert res.valid_against_page is True
    assert res.normalized_action == f"click[{opt}]"
    assert res.harness_intervention == "normalized_fullwidth_bracket"

    # Real E0 case 863120032519: mixed closing full-width bracket `】`
    opt_mixed = "110cm （身高110-120 [体重 39-45]"
    res_mixed = normalize_action(
        raw_response=f"Thought: ok\nAction: click[{opt_mixed}】",
        raw_extracted_action=f"click[{opt_mixed}】",
        available_actions={"has_search_bar": False, "clickables": [opt_mixed, "buy now"]},
    )
    assert res_mixed.valid_against_page is True
    assert res_mixed.normalized_action == f"click[{opt_mixed}]"
    assert res_mixed.harness_intervention == "normalized_fullwidth_bracket"

    # Ambiguous fullwidth bracket when BOTH `【红】` and `红` are valid clickables -> refuse!
    res_ambig = normalize_action(
        raw_response="Thought: ok\nAction: click【红】",
        raw_extracted_action="click【红】",
        available_actions={"has_search_bar": False, "clickables": ["【红】", "红"]},
    )
    assert res_ambig.valid_against_page is False
    assert res_ambig.ambiguous is True
    assert res_ambig.reason == "ambiguous_fullwidth_bracket_refused"


def test_m1_trailing_text_repair_vs_multiple_actions_refusal():
    avail = {"has_search_bar": False, "clickables": ["buy now", "红色", "大号"]}
    res_trail = normalize_action(
        raw_response="Thought: buy\nAction: click[buy now]（确认购买）",
        raw_extracted_action="click[buy now]（确认购买）",
        available_actions=avail,
    )
    assert res_trail.valid_against_page is True
    assert res_trail.normalized_action == "click[buy now]"
    assert res_trail.harness_intervention == "normalized_trailing_text"

    # Multiple actions in one output MUST be refused as ambiguous (both spaced AND directly adjacent!)
    for multi in (
        "click[红色] click[大号]",
        "click[红色]\nclick[大号]",
        "click[buy now] click[红色]",
        "click[红色]click[大号]",
        "click[buy now]click[红色]",
        "click[红色]click[大号]（确认）",
        "search[灰色]click[buy now]",
        "search[灰色] click[buy now]",
        "search[灰色]search[黑色]",
        "search[灰色]click【buy now】",
    ):
        res_multi = normalize_action(
            raw_response=f"Thought: two actions\nAction: {multi}",
            raw_extracted_action=multi,
            available_actions={"has_search_bar": True, "clickables": ["buy now", "红色", "大号"]},
        )
        assert res_multi.valid_against_page is False, f"should reject multi-action: {multi}"
        assert res_multi.ambiguous is True, f"should flag ambiguous: {multi}"
        assert res_multi.reason == "ambiguous_multiple_actions"

    # Legal search query containing embedded brackets MUST still pass!
    res_legal_search = normalize_action(
        raw_response="Thought: search\nAction: search[儿童 [加厚] 羽绒服]",
        raw_extracted_action="search[儿童 [加厚] 羽绒服]",
        available_actions={"has_search_bar": True, "clickables": []},
    )
    assert res_legal_search.valid_against_page is True
    assert res_legal_search.normalized_action == "search[儿童 [加厚] 羽绒服]"


def test_m1_empty_args_missing_action_and_search_availability():
    avail_item = {"has_search_bar": False, "clickables": ["buy now", "back to search"]}
    res_search_unavail = normalize_action(
        raw_response="Thought: search again\nAction: search[运动鞋]",
        raw_extracted_action="search[运动鞋]",
        available_actions=avail_item,
    )
    assert res_search_unavail.valid_against_page is False
    assert res_search_unavail.reason == "search_bar_unavailable"

    res_empty = normalize_action(
        raw_response="Thought: empty\nAction: click[   ]",
        raw_extracted_action="click[   ]",
        available_actions=avail_item,
    )
    assert res_empty.valid_against_page is False
    assert res_empty.reason == "empty_click_arg"

    res_trunc = normalize_action(
        raw_response="Thought: 商品A价格128元，商品B价格256元，还在比较中",
        raw_extracted_action="Thought: 商品A价格128元，商品B价格256元，还在比较中",
        available_actions=avail_item,
    )
    assert res_trunc.valid_against_page is False
    assert res_trunc.reason == "unparseable_malformed"
