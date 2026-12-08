"""Unit tests for Phase II lightweight task governance and isolation checks."""

from __future__ import annotations

from data.task_governance import (
    build_title_clusters,
    classify_goal_option_cue,
    inspect_catalog_item_quality,
    parse_budget_diagnostic,
    select_hard_slice,
    verify_governance_isolation,
)


def _sample_item(
    asin: str,
    title: str,
    *,
    category: str = "服饰›上衣›T恤",
    options: list[str] | None = None,
    goal_opts: list[str] | None = None,
    attrs: list[str] | None = None,
    instruction: str = "想买一件200元以内的纯棉白色T恤，选L码",
    persona: dict | None = None,
) -> dict:
    opts = options if options is not None else ["L码", "XL码"]
    gopts = goal_opts if goal_opts is not None else ["L码"]
    item_attrs = attrs if attrs is not None else ["纯棉", "白色"]
    rec = {
        "asin": asin,
        "tag": "train",
        "domain_zh": "服饰鞋包饰品",
        "category": category,
        "title": title,
        "full_description": title,
        "attribute": item_attrs,
        "customization_options": {
            "尺码": [{"value": v, "price": 120} for v in opts],
        },
        "instructions": [
            {
                "instruction": instruction,
                "instruction_simple": "想买一件200元以内的纯棉T恤",
                "attributes": item_attrs,
                "instruction_options": gopts,
            }
        ],
    }
    if persona is not None:
        rec["user_persona"] = persona
    return rec


def test_title_clusters_group_exact_and_near_duplicates():
    items = [
        _sample_item("1001", "夏季纯棉宽松圆领短袖T恤男白色百搭潮牌"),
        _sample_item("1002", "夏季纯棉宽松圆领短袖T恤男白色百搭潮牌"),  # exact dup
        _sample_item("1003", "夏季纯棉宽松圆领短袖T恤男白色百搭潮牌款"),  # near dup
        _sample_item("1004", "冬季加绒加厚防风防水冲锋衣外套男户外登山"),  # distinct
    ]
    clusters = build_title_clusters(items, near_dup_jaccard=0.80)
    assert clusters["1001"]["cluster_id"] == clusters["1002"]["cluster_id"]
    assert clusters["1001"]["cluster_id"] == clusters["1003"]["cluster_id"]
    assert clusters["1004"]["cluster_id"] != clusters["1001"]["cluster_id"]
    assert clusters["1004"]["match_type"] == "unique"


def test_quality_inspector_flags_bracket_bug_and_preserves_item():
    bad = _sample_item(
        "2001",
        "睫毛膏套装",
        options=["卷翘CP[睫毛打底膏+睫毛夹]"],
        goal_opts=["卷翘CP[睫毛打底膏+睫毛夹]"],
        attrs=["卷翘"],
        instruction="买卷翘睫毛膏套装，200元以内",
    )
    qual = inspect_catalog_item_quality(bad)
    assert qual["has_bracket_blocked_goal_opt"] is True
    assert "bracket_blocked_goal_option" in qual["quality_flags"]
    assert qual["v1_structurally_clean"] is False


def test_quality_inspector_catches_instruction_attribute_swap_and_empty_attr():
    swapped = _sample_item(
        "2002",
        "智能手表表带",
        attrs=["需要适用于基础款智能手表的红色腕带", "配备安装工具", "有推荐吗？"],
        instruction="带扣环，卡扣",
    )
    q_swap = inspect_catalog_item_quality(swapped)
    assert q_swap["has_inst_attr_swap"] is True
    assert "instruction_attribute_swap" in q_swap["quality_flags"]
    assert q_swap["v1_structurally_clean"] is False

    empty_attr = _sample_item("2003", "发热姜贴", attrs=[""])
    q_empty = inspect_catalog_item_quality(empty_attr)
    assert q_empty["has_empty_attr"] is True
    assert "empty_attribute_entry" in q_empty["quality_flags"]
    assert q_empty["v1_structurally_clean"] is False


def test_verify_governance_isolation_catches_cluster_exposure_and_derived_conflicts():
    records = [
        {
            "task_id": "t1",
            "official_split": "test",
            "has_official_persona": True,
            "title_cluster_id": "c_shared",
            "sft_pool": "test_sp_1343",
            "in_frozen_sft": False,
            "in_grpo_u50": False,
            "in_teacher_single_raw": False,
            "governance_role": "milestone_test_1343",
        },
        {
            "task_id": "h1",
            "official_split": "train",
            "has_official_persona": False,
            "title_cluster_id": "c_shared",  # intentional cluster leak with TEST
            "sft_pool": "rem_train_single",
            "in_frozen_sft": False,
            "in_grpo_u50": False,
            "in_teacher_single_raw": True,  # intentional exposure violation
            "governance_role": "reserved_fresh_holdout_source",
        },
        {
            "task_id": "p1",
            "official_split": "train",
            "has_official_persona": False,
            "title_cluster_id": "c_pilot",
            "sft_pool": "rem_train_single",
            "in_frozen_sft": False,
            "in_grpo_u50": False,
            "in_teacher_single_raw": False,
            "governance_role": "pilot_30_source",
        },
    ]
    report = verify_governance_isolation(
        records,
        derived_tasks=[
            {"source_task_id": "h1", "derived_role": "pilot_30"},
            {"source_task_id": "p1", "derived_role": "pilot_30"},
            {"source_task_id": "p1", "derived_role": "train_pool_v2"},
        ],
    )
    assert report.ok is False
    assert report.checks["title_cluster_isolation"]["passed"] is False
    assert report.checks["exposure_hygiene"]["passed"] is False
    assert report.checks["derived_lineage"]["passed"] is False


def test_select_hard_slice_excludes_defects_with_audit_log():
    pool = [
        {
            "task_id": "bad_bracket",
            "domain_zh": "美妆个护健康",
            "n_goal_opts": 1,
            "is_multi_opt": False,
            "title_cluster_id": "c1",
            "has_bracket_blocked_goal_opt": True,
            "has_unmatched_goal_opt": False,
            "has_unmatched_attr": False,
            "any_underspecified_official_persona": False,
            "has_empty_goal_opts": False,
            "n_teacher_sp_attempts": 2,
            "last_failure_bucket": "wrong_item_purchased",
        },
        {
            "task_id": "clean_1",
            "domain_zh": "美妆个护健康",
            "n_goal_opts": 2,
            "is_multi_opt": True,
            "title_cluster_id": "c2",
            "has_bracket_blocked_goal_opt": False,
            "has_unmatched_goal_opt": False,
            "has_unmatched_attr": False,
            "any_underspecified_official_persona": False,
            "has_empty_goal_opts": False,
            "n_teacher_sp_attempts": 3,
            "last_failure_bucket": "target_purchased_spec_or_price_fail",
        },
    ]
    selected, excluded = select_hard_slice(pool, target_n=10, seed=1)
    assert [r["task_id"] for r in selected] == ["clean_1"]
    assert len(excluded) == 1
    assert excluded[0]["task_id"] == "bad_bracket"
    assert "v1_bracket_blocked_goal_option" in excluded[0]["exclusion_reasons"]


def test_parse_budget_diagnostic_distinguishes_parsed_unparsed_and_absent():
    assert parse_budget_diagnostic("预算不超过300元")["status"] == "parsed_v1"
    r_zh = parse_budget_diagnostic("三百预算内能搞定吗")
    assert r_zh["status"] == "parsed_extended" and r_zh["budget"] == 300.0
    r_approx = parse_budget_diagnostic("价格在650左右")
    assert r_approx["status"] == "parsed_extended" and r_approx["budget"] == 650.0
    r_qual = parse_budget_diagnostic("性价比高点、便宜实惠")
    assert r_qual["status"] == "qualitative_or_unparsed" and r_qual["budget"] is None
    r_none = parse_budget_diagnostic("帮我挑一件纯棉短袖T恤")
    assert r_none["status"] == "no_budget_mentioned" and r_none["budget"] is None


def test_classify_goal_option_cue_nested_size_and_semantic_equivalences():
    persona = {
        "行为特征": {"最近14天搜索关键词": ["纯棉运动上衣", "男士防晒霜"]},
        "兴趣偏好": {
            "商品属性偏好": {
                "颜色": ["黑色", "桃色"],
                "尺码偏好": {"上衣": "L", "鞋码": ""},
            }
        },
        "用户标签": ["身高180体重85公斤"],
    }
    assert classify_goal_option_cue("L", "买件运动上衣", persona, {}) == "implicit_in_persona_size_pref"
    assert classify_goal_option_cue("象牙黑", "买件运动上衣", persona, {}) == "implicit_in_persona_other_fields"
    assert classify_goal_option_cue("传家宝桃FSHL", "买件运动上衣", persona, {}) == "implicit_in_persona_other_fields"
    assert classify_goal_option_cue("3XL（160-175斤）", "买件运动上衣", persona, {}) == "implicit_in_persona_other_fields"
    assert classify_goal_option_cue("150ml", "容量在100到200毫升之间的防晒霜", persona, {}) == "explicit_in_instruction_simple"
    assert classify_goal_option_cue("95ml", "容量接近100毫升的花露水", persona, {}) == "explicit_in_instruction_simple"


def test_verify_governance_isolation_catches_dev_vs_unallocated_cluster_overlap():
    records = [
        {
            "task_id": "d1",
            "official_split": "train",
            "has_official_persona": False,
            "title_cluster_id": "c_dup",
            "sft_pool": "rem_train_single",
            "in_frozen_sft": False,
            "in_grpo_u50": False,
            "in_teacher_single_raw": False,
            "governance_role": "dev_sp_256_candidate_source",
            "role_status": "frozen_dev_sp_256_v1",
        },
        {
            "task_id": "u1",
            "official_split": "train",
            "has_official_persona": False,
            "title_cluster_id": "c_dup",
            "sft_pool": "rem_train_single",
            "in_frozen_sft": False,
            "in_grpo_u50": False,
            "in_teacher_single_raw": False,
            "governance_role": "train_pool_v2_single_unallocated",
            "role_status": "available_unallocated_single",
        },
    ]
    report = verify_governance_isolation(records)
    assert report.ok is False
    assert "dev_sp_256_candidate_source__x__train_pool_v2_single_unallocated" in report.checks["title_cluster_isolation"]["overlaps"]
