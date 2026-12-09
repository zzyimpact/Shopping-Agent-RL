"""Unit tests for Phase II `single -> single_persona` task assembly and automated validator."""

from __future__ import annotations

from data.task_synthesis import (
    assemble_persona,
    ground_truth_fingerprint,
    validate_synthesized_task,
)


def _source_item() -> dict:
    return {
        "asin": "999000111222",
        "tag": "train",
        "domain_zh": "家居家装",
        "category": "家装主材›贴纸›改色膜",
        "title": "厨房冰箱改色翻新贴纸自粘防水防油拉丝黑加厚PVC装饰膜",
        "shop_name": "某某家居专营店",
        "pricing": [18.0, 25.0],
        "attribute": ["冰箱", "自粘", "改色", "防水"],
        "customization_options": {
            "颜色分类": [{"value": "拉丝黑色", "price": 22.0}, {"value": "拉丝银色", "price": 22.0}],
            "尺寸": [{"value": "50x100cm", "price": 22.0}, {"value": "60x200cm", "price": 38.0}],
        },
        "instructions": [
            {
                "instruction": "想给冰箱贴膜改变颜色，要黑色拉丝纹理的款式，背面自带胶水，有防水性能，尺寸在50cmx100cm，价格不超过25元。",
                "attributes": ["冰箱", "自粘", "改色", "防水"],
                "instruction_options": ["拉丝黑色", "50x100cm"],
            }
        ],
    }


def _semantic_core() -> dict:
    return {
        "性别": "女",
        "年龄段": "25-34",
        "消费等级": "中",
        "会员等级": "黄金会员",
        "最近14天搜索关键词": ["黑色拉丝冰箱改色膜", "自粘防水贴纸50x100"],
        "类目偏好": {"家居家装": "高", "厨卫用品": "中", "服饰鞋包": "低"},
        "品牌偏好": [{"品牌名称": "网易严选", "偏好程度": "中"}],
        "价格区间": {"最小值": 10, "最大值": 60},
        "风格": ["现代简约", "轻奢"],
        "颜色": ["黑色", "深灰"],
        "材质": ["拉丝纹理", "防水材质"],
        "功能": ["自粘", "防水", "翻新改色"],
        "尺码偏好": {},
        "用户标签": ["租房改造党", "需要50x100cm尺寸贴膜", "性价比关注者"],
    }


def test_valid_synthesis_passes_all_gates_and_preserves_gt():
    src = _source_item()
    fp_before = ground_truth_fingerprint(src)
    persona = assemble_persona(src, _semantic_core())
    assert "用户ID" not in persona
    report = validate_synthesized_task(
        src,
        instruction_simple="想买一款给冰箱翻新改色的贴膜，预算25元以内。",
        persona=persona,
        allowed_source_ids={"999000111222"},
        forbidden_source_ids={"111111111111"},
    )
    assert report["passed"] is True, report["errors"]
    assert report["ground_truth_sha256"] == fp_before
    assert report["policy_render_ok"] is True
    assert report["n_opts_implicit_in_persona"] == 2


def test_validator_rejects_asin_leak_underspec_and_degenerate_copy():
    src = _source_item()
    bad_core = _semantic_core()
    bad_core["最近14天搜索关键词"] = ["冰箱贴纸 999000111222"]
    bad_core["颜色"] = []
    bad_core["材质"] = []
    bad_persona = assemble_persona(src, bad_core)
    report = validate_synthesized_task(
        src,
        instruction_simple="想买一款冰箱贴膜，预算25元以内。",
        persona=bad_persona,
        forbidden_source_ids={"999000111222"},
    )
    assert report["passed"] is False
    errs = " ".join(report["errors"])
    assert "target_asin_leaked_in_policy_input" in errs
    assert "underspecified_goal_options" in errs
    assert "source_task_in_forbidden_pool" in errs


def test_validator_catches_search_keyword_overhint_stuffing():
    src = _source_item()
    stuffed = _semantic_core()
    stuffed["最近14天搜索关键词"] = ["拉丝黑色自粘防水防油冰箱翻新装饰改色贴纸50x100cm"]
    persona = assemble_persona(src, stuffed)
    report = validate_synthesized_task(
        src,
        instruction_simple="想买一款冰箱改色贴膜，预算25元以内。",
        persona=persona,
    )
    assert report["passed"] is False
    assert any("search_keyword_too_long_overhint" in e for e in report["errors"])


def test_v2_validator_allows_page_unique_option_and_catches_brand_injection_and_budget_status():
    from data.task_governance import _token_matches_text, classify_goal_option_cue, parse_budget_detailed
    from data.task_synthesis import build_blind_review_input, build_generation_input

    # Budget V2 handles Chinese numerals and '价格650左右' / '480多元'
    assert parse_budget_detailed("价格不能超过一万块")["value"] == 10000.0
    assert parse_budget_detailed("价格在480多元")["value"] == 480.0
    assert parse_budget_detailed("二十块预算")["value"] == 20.0
    assert parse_budget_detailed("只有30几的预算")["value"] == 30.0
    assert parse_budget_detailed("价格650左右")["value"] == 650.0
    assert parse_budget_detailed("只要好看就行")["status"] == "no_budget_mentioned"

    src = {
        "asin": "888000111222",
        "tag": "train",
        "domain_zh": "服饰鞋包饰品",
        "category": "运动鞋›跑步鞋",
        "title": "ADIDAS阿迪达斯男子透气耐磨跑步鞋GY3094",
        "shop_name": "阿迪达斯官方旗舰店",
        "pricing": [349.0],
        "attribute": ["男款", "透气", "耐磨"],
        "customization_options": {
            "颜色分类": [{"value": "GY3094", "price": 349.0}],
            "鞋码": [{"value": "42", "price": 349.0}, {"value": "46", "price": 349.0}],
        },
        "instructions": [
            {
                "instruction": "有没有鞋码为46的男子跑步鞋推荐？需要透气且耐磨，三百五左右。",
                "attributes": ["男款", "透气", "耐磨"],
                "instruction_options": ["GY3094", "46"],
            }
        ],
    }

    # Generation input strips asin, title, shop_name and marks single_valid_options
    gen_in = build_generation_input(src, seq_id="D001")
    assert "asin" not in gen_in and "title" not in gen_in and "shop_name" not in gen_in
    assert gen_in["single_valid_options"] == ["GY3094"]

    # Clean V2 persona does NOT fabricate GY3094 and uses nested 尺码偏好
    clean_core = {
        "性别": "男",
        "年龄段": "25-34",
        "消费等级": "中",
        "会员等级": "黄金会员",
        "最近14天搜索关键词": ["男子透气训练跑步鞋", "耐磨运动跑鞋"],
        "类目偏好": {"运动户外": "高", "鞋靴": "高", "数码家电": "低"},
        "品牌偏好": [{"品牌名称": "Nike", "偏好程度": "中"}],
        "价格区间": {"最小值": 200, "最大值": 500},
        "风格": ["运动", "简约"],
        "颜色": ["黑色", "灰色"],
        "材质": ["透气网面"],
        "功能": ["透气", "耐磨"],
        "尺码偏好": {"鞋码": "46"},
        "用户标签": ["跑步达人", "中端消费群体", "功能型消费者"],
    }
    persona = assemble_persona(src, clean_core)
    # Verify nested size_pref fix!
    assert classify_goal_option_cue("46", "想买一双跑步鞋，预算350元左右。", persona, src["customization_options"]) == "implicit_in_persona_size_pref"
    assert classify_goal_option_cue("GY3094", "想买一双跑步鞋，预算350元左右。", persona, src["customization_options"]) == "single_valid_option_in_group"

    res = validate_synthesized_task(
        src,
        instruction_simple="想买一双跑步鞋，预算350元左右。",
        persona=persona,
        spec_version="v2",
    )
    assert res["passed"] is True, res["errors"]
    assert res["budget_check_status"] == "verified_consistent"

    # Blind review input hides original_instruction, goal_options, title, asin
    blind_in = build_blind_review_input(src, instruction_simple="想买一双跑步鞋，预算350元左右。", persona=persona, seq_id="D001")
    assert "original_instruction" not in blind_in and "goal_options" not in blind_in and "title" not in blind_in
    assert set(blind_in["unlabeled_option_groups"].keys()) == {"颜色分类", "鞋码"}

    # V2 validator catches unmentioned target brand injected as high preference
    injected_core = dict(clean_core)
    injected_core["品牌偏好"] = [{"品牌名称": "阿迪达斯", "偏好程度": "高"}]
    res_bad = validate_synthesized_task(
        src,
        instruction_simple="想买一双跑步鞋，预算350元左右。",
        persona=assemble_persona(src, injected_core),
        spec_version="v2",
    )
    assert res_bad["passed"] is False
    assert any("unmentioned_target_brand_injected_as_high_pref" in e for e in res_bad["errors"])


def test_boundary_aware_cue_matching_and_gt_free_blind_review():
    from data.task_governance import _token_matches_text, classify_goal_option_cue
    from data.task_synthesis import build_blind_review_input, compare_blind_judgment_to_gt

    # 1. 'S' must NOT falsely match 'COS服'; 'L' must NOT match '30ml' or 'XL'; 'M' must NOT match '10cm'
    persona_s = {
        "行为特征": {"最近14天搜索关键词": ["代号鸢安期cos服"]},
        "兴趣偏好": {"商品属性偏好": {"尺码偏好": {"上衣": "S", "裤子": "", "裙装": "", "鞋码": "", "内衣": ""}}},
    }
    cust_s = {"大小": [{"value": "S"}, {"value": "M"}, {"value": "L"}, {"value": "XL"}]}
    assert classify_goal_option_cue("S", "急需一款代号鸢里安期的COS服！预算480元左右。", persona_s, cust_s) == "implicit_in_persona_size_pref"
    assert classify_goal_option_cue("L", "买一瓶30ml防晒霜，穿XL码防晒衣", {"行为特征": {"最近14天搜索关键词": ["防晒"]}}, cust_s) == "truly_underspecified"
    assert classify_goal_option_cue("M", "买一个10cm的收纳盒", {"行为特征": {"最近14天搜索关键词": ["收纳盒"]}}, cust_s) == "truly_underspecified"
    assert classify_goal_option_cue("S", "想买S码的COS服", persona_s, cust_s) == "explicit_in_instruction_simple"

    # 2. Strictly GT-free blind input: works even when `instructions` is completely removed from source_item!
    # Preserves 100% of options (e.g. 42 options > 30) with zero GT dependence.
    big_opts = [{"value": f"型号-{i:02d}", "price": 100 + i} for i in range(42)]
    src_no_gt = {
        "asin": "999111222333",
        "domain_zh": "家用电器数码",
        "category": "数码›电源",
        "pricing": [100.0, 141.0],
        "customization_options": {"颜色分类": big_opts},
    }
    blind_in = build_blind_review_input(
        src_no_gt,
        instruction_simple="想买型号-37的电源",
        persona={"行为特征": {"最近14天搜索关键词": ["型号-37电源"]}},
        seq_id="T01",
    )
    assert len(blind_in["unlabeled_option_groups"]["颜色分类"]) == 42
    assert "型号-37" in blind_in["unlabeled_option_groups"]["颜色分类"]

    # Independent post-hoc comparator handles unique_match, multiple_plausible_options, and single_val_conflict
    src_with_gt = {**src_no_gt, "instructions": [{"instruction": "买型号-37", "instruction_options": ["型号-37"]}]}
    ok_cmp = compare_blind_judgment_to_gt(
        src_with_gt,
        {"verdict": "unique_match", "candidate_options": {"颜色分类": ["型号-37"]}, "single_val_conflict_detected": False},
    )
    assert ok_cmp["passed"] is True
    ambig_cmp = compare_blind_judgment_to_gt(
        src_with_gt,
        {"verdict": "multiple_plausible_options", "candidate_options": {"颜色分类": ["型号-37", "型号-38"]}, "single_val_conflict_detected": False},
    )
    assert ambig_cmp["passed"] is False
    conflict_cmp = compare_blind_judgment_to_gt(
        src_with_gt,
        {"verdict": "spec_conflict", "candidate_options": {"颜色分类": ["型号-37"]}, "single_val_conflict_detected": True},
    )
    assert conflict_cmp["passed"] is False

    # Pure numeric boundary: '110' matches '110cm'/'110码', while '25' must NOT match '2025' and '100' must NOT match '1000'
    assert _token_matches_text("110", "身高110cm儿童冲锋衣") is True
    assert _token_matches_text("110", "110码秋装") is True
    assert _token_matches_text("25", "2025苏迪曼杯纪念款") is False
    assert _token_matches_text("100", "价格区间1000元") is False


def test_compare_blind_judgment_to_gt_rejects_substring_conflation_and_extra_wrong_options():
    from data.task_synthesis import compare_blind_judgment_to_gt

    src = {
        "asin": "888000111222",
        "customization_options": {
            "尺码": [{"value": "L"}, {"value": "XL"}],
            "颜色分类": [{"value": "蓝色"}, {"value": "深蓝色"}],
        },
        "instructions": [{"instruction": "买深蓝色XL", "instruction_options": ["深蓝色", "XL"]}],
    }

    # 1. Substring conflation ('L' vs 'XL', '蓝色' vs '深蓝色') MUST fail!
    bad_sub = compare_blind_judgment_to_gt(
        src,
        {"verdict": "unique_match", "candidate_options": {"尺码": ["L"], "颜色分类": ["蓝色"]}, "single_val_conflict_detected": False},
    )
    assert bad_sub["passed"] is False
    assert bad_sub["all_gt_matched"] is False
    assert len(bad_sub["extra_wrong_options"]) == 2

    # 2. Selecting GT PLUS an extra wrong option in the same group MUST fail even if verdict says unique_match!
    extra_opt = compare_blind_judgment_to_gt(
        src,
        {"verdict": "unique_match", "candidate_options": {"尺码": ["XL", "L"], "颜色分类": ["深蓝色"]}, "single_val_conflict_detected": False},
    )
    assert extra_opt["passed"] is False
    assert extra_opt["all_gt_matched"] is False
    assert extra_opt["extra_wrong_options"] == [{"group": "尺码", "selected": "L"}]

    # 3. Exact normalized match in right groups passes cleanly
    exact_ok = compare_blind_judgment_to_gt(
        src,
        {"verdict": "unique_match", "candidate_options": {"尺码": ["xl"], "颜色分类": ["深蓝色"]}, "single_val_conflict_detected": False},
    )
    assert exact_ok["passed"] is True
    assert exact_ok["extra_wrong_options"] == []
    assert exact_ok["indeterminate_matches"] == []
