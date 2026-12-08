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
