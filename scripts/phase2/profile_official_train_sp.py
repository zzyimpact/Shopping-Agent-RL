#!/usr/bin/env python3
"""WP1: Comprehensive Official TRAIN-SP Data Profiling & Unified Comparison Tool.

Profiles:
  - Official TRAIN-SP (all 3,323 tasks)
  - Frozen SFT subset (2,659 tasks) vs Unfrozen subset (664 tasks) vs Teacher-Failed (598)
  - Stage 0A Pilot-30 (30 tasks)
  - Optional Stage 0B Dev-SP-256 (or any synthesized JSONL dataset)

Covers five research dimensions under a single unified methodology:
  A. Task structure, complexity, pricing/budget & upstream quality defects
  B. Instruction vs Persona information allocation (fixing nested size_pref lookup,
     separating page-unique single-valid-option groups, redundancy, and one-off vs long-term cues)
  C. Language style, keyword/tag/preference density & rendered Policy Input length
  D. Real local CPU Lucene BM25 retrieval difficulty, explicitly separating blind fixed-query
     strategies from oracle best-of-visible-queries recall
  E. Official data strengths, answer-driven injection defects & clean few-shot candidates
     (strictly excluding Hard-Slice / TEST / Fresh Holdout)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import (
    _token_matches_text,
    classify_goal_option_cue,
    extract_core_tokens,
    extract_goal_options,
    inspect_catalog_item_quality,
    load_catalog,
    load_exposure_matrix_csv,
    parse_budget_from_instruction,
)
from data.task_synthesis import render_policy_visible_input


_CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000, "万": 10000}


def parse_chinese_number(text: str) -> float | None:
    """Convert simple Chinese numerals (e.g. 二十, 三百, 一万, 两千五百, 三百五十) to float."""
    s = text.strip()
    if not s:
        return None
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", s):
        return float(s)
    # Handle "一万二" / "三百五" / "两千五" shorthand
    total = 0
    section = 0
    num = 0
    has_any = False
    for ch in s:
        if ch in _CN_DIGIT:
            num = _CN_DIGIT[ch]
            has_any = True
        elif ch in _CN_UNIT:
            unit = _CN_UNIT[ch]
            has_any = True
            if unit == 10000:
                section = (section + (num if num else (1 if section == 0 else 0))) * unit
                total += section
                section = 0
                num = 0
            else:
                if num == 0 and unit == 10 and section == 0 and total == 0:
                    num = 1
                section += num * unit
                num = 0
        else:
            return None
    if not has_any:
        return None
    # Shorthand trailing digit e.g. 三百五 -> 350, 一万二 -> 12000
    if num > 0 and section == 0 and total >= 10000:
        total += num * 1000
    elif num > 0 and section >= 100 and section % 100 == 0 and len(s) >= 2 and s[-2] in ("百", "千"):
        mul = 10 if s[-2] == "百" else 100
        total += section + num * mul
    else:
        total += section + num
    return float(total) if total > 0 else None


def parse_budget_v2(text: str) -> dict[str, Any]:
    """Enhanced budget parser distinguishing parsed value, Chinese numerals, and explicit unparsed flags."""
    s = str(text or "")
    values: list[float] = []

    # 1. Arabic numerals with currency or price context
    arabic_pats = (
        r"(?:不超过|以内|以下|最多|预算[^\d]{0,5}|价格[^\d]{0,5}|价位[^\d]{0,5}|大概|大约|约|控制在|接受在|在)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:多|几|余|来)?\s*(?:元|块钱|块|rmb|RMB)",
        r"(?:预算|价格|价位|预估价格|价格接受在|价格控制在|价格在|大概|大约)\s*(?:在|为|不超过|控制在|大概|大约|约|只有|也就)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:多|几|余|来)?(?:\s*(?:左右|以内|以下|元|块|的预算|出头|上下|之内|内))?",
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:多|几|余)?\s*(?:的预算|预算内|预算左右)",
    )
    for pat in arabic_pats:
        for m in re.finditer(pat, s):
            try:
                val = float(m.group(1))
            except ValueError:
                continue
            # Avoid picking up years like 2025 unless explicitly followed by 元/块
            span_text = m.group(0)
            if 1990 <= val <= 2035 and not any(u in span_text for u in ("元", "块", "预算", "价格", "价位")):
                continue
            if val > 1.0:
                values.append(val)

    # 2. Chinese numerals with currency or budget context
    cn_num_re = r"[一二两三四五六七八九十百千万零〇]+"
    cn_pats = (
        rf"({cn_num_re})\s*(?:多|几|余|来)?\s*(?:元|块钱|块)",
        rf"(?:预算|价格|价位|不超过|控制在|大概|大约)\s*(?:在|为|不超过)?\s*({cn_num_re})\s*(?:多|几|余|来)?(?:\s*(?:左右|以内|以下|之内|内|出头|预算))?",
        rf"({cn_num_re})\s*(?:预算内|的预算|块预算|块钱出头)",
    )
    for pat in cn_pats:
        for m in re.finditer(pat, s):
            val = parse_chinese_number(m.group(1))
            if val is not None and val > 1.0:
                values.append(val)

    has_price_keyword = bool(re.search(r"(预算|价格|价位|元|块钱|块|左右|以内|以下|不超过|百|千|万|出头|花销|花费|价钱)", s))
    if values:
        return {"value": max(values), "status": "parsed", "has_price_keyword": has_price_keyword}
    return {
        "value": None,
        "status": "unparsed_with_price_cue" if has_price_keyword else "no_budget_mentioned",
        "has_price_keyword": has_price_keyword,
    }


def _strip_persona_meta(persona: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(persona, Mapping):
        return {}
    return {
        k: v for k, v in persona.items()
        if str(k) != "__reasoning__" and "用户id" not in str(k).lower() and str(k) != "用户ID"
    }


def _get_nested_attr_pref(persona_clean: Mapping[str, Any]) -> Mapping[str, Any]:
    interest = persona_clean.get("兴趣偏好")
    if isinstance(interest, Mapping) and isinstance(interest.get("商品属性偏好"), Mapping):
        return interest["商品属性偏好"]
    if isinstance(persona_clean.get("商品属性偏好"), Mapping):
        return persona_clean["商品属性偏好"]
    return {}


def is_single_valid_option(opt: str, cust_options: Mapping[str, Any] | None) -> bool:
    opt_norm = str(opt).strip().lower()
    for vals in (cust_options or {}).values():
        if not isinstance(vals, list):
            continue
        real_vals = [
            str(v.get("value", "")).strip().lower()
            for v in vals
            if isinstance(v, Mapping)
            and "勿拍" not in str(v.get("value", ""))
            and "测试" not in str(v.get("value", ""))
        ]
        if len(real_vals) == 1 and (opt_norm in real_vals[0] or real_vals[0] in opt_norm):
            return True
    return False


def _matches_option(opt: str, haystack: str) -> bool:
    opt_norm = str(opt).lower().strip()
    h = (haystack or "").lower()
    if not opt_norm or not h:
        return False
    if _token_matches_text(opt_norm, h):
        return True
    tokens = extract_core_tokens(opt_norm) or [opt_norm]
    return any(_token_matches_text(tok, h) for tok in tokens if len(tok) >= 2 or any(ch.isdigit() for ch in tok))


def analyze_option_allocation_unified(
    opt: str,
    full_inst: str,
    simple_inst: str,
    persona: Mapping[str, Any] | None,
    cust_options: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Unified, orthogonal option cue analysis fixing the nested size_pref bug."""
    p_clean = _strip_persona_meta(persona)
    beh = p_clean.get("行为特征") if isinstance(p_clean.get("行为特征"), Mapping) else {}
    kw_list = beh.get("最近14天搜索关键词") if isinstance(beh.get("最近14天搜索关键词"), list) else []
    kw_text = json.dumps(kw_list, ensure_ascii=False)

    interest = p_clean.get("兴趣偏好") if isinstance(p_clean.get("兴趣偏好"), Mapping) else {}
    attr_pref = _get_nested_attr_pref(p_clean)
    size_text = json.dumps(attr_pref.get("尺码偏好") or {}, ensure_ascii=False)
    color_text = json.dumps(attr_pref.get("颜色") or [], ensure_ascii=False)
    mat_text = json.dumps(attr_pref.get("材质") or [], ensure_ascii=False)
    style_text = json.dumps(attr_pref.get("风格") or [], ensure_ascii=False)
    func_text = json.dumps(attr_pref.get("功能") or [], ensure_ascii=False)
    brand_text = json.dumps(interest.get("品牌偏好") or [], ensure_ascii=False)
    tags_text = json.dumps(p_clean.get("用户标签") or [], ensure_ascii=False)
    demo_text = json.dumps(p_clean.get("人口属性") or {}, ensure_ascii=False)
    all_persona_text = json.dumps(p_clean, ensure_ascii=False)

    in_orig = _matches_option(opt, full_inst)
    in_simple = _matches_option(opt, simple_inst)
    in_persona = _matches_option(opt, all_persona_text)
    single_valid = is_single_valid_option(opt, cust_options)

    slot_hits: list[str] = []
    for slot_name, slot_txt in (
        ("size_pref", size_text),
        ("recent_keywords", kw_text),
        ("color_pref", color_text),
        ("material_pref", mat_text),
        ("style_pref", style_text),
        ("func_pref", func_text),
        ("brand_pref", brand_text),
        ("user_tags", tags_text),
        ("demographics", demo_text),
    ):
        if _matches_option(opt, slot_txt):
            slot_hits.append(slot_name)
    if in_persona and not slot_hits:
        slot_hits.append("other_persona_field")

    # Orthogonal primary class (disentangling redundancy and page-unique groups)
    if in_simple and in_persona:
        ortho_class = "both_simple_and_persona"
    elif in_simple:
        ortho_class = "simple_only"
    elif in_persona:
        ortho_class = "persona_only"
    elif single_valid:
        ortho_class = "page_unique_only"
    else:
        ortho_class = "truly_underspecified"

    # Fixed Stage-0A priority order (for direct comparison with historical 41.1% vs 76.7%)
    if in_simple:
        fixed_priority = "explicit_in_instruction_simple"
    elif "size_pref" in slot_hits:
        fixed_priority = "implicit_in_persona_size_pref"
    elif "recent_keywords" in slot_hits:
        fixed_priority = "implicit_in_persona_recent_keywords"
    elif in_persona:
        fixed_priority = "implicit_in_persona_other_fields"
    elif single_valid:
        fixed_priority = "single_valid_option_in_group"
    else:
        fixed_priority = "truly_underspecified"

    legacy_class = classify_goal_option_cue(opt, simple_inst, persona, cust_options)

    return {
        "in_orig_instruction": in_orig,
        "in_simple": in_simple,
        "in_persona": in_persona,
        "is_single_valid_group": single_valid,
        "slot_hits": slot_hits,
        "ortho_class": ortho_class,
        "fixed_priority_class": fixed_priority,
        "legacy_stage0a_class": legacy_class,
        "added_not_in_orig": (not in_orig) and (in_simple or in_persona),
    }


def _extract_clean_query_from_inst(text: str) -> str:
    s_inst = re.sub(
        r"(帮我找一下|帮我找一款|帮我找|想买一款|想买个|想买|请帮我找|麻烦帮我推荐|推荐一款|求安利一款|求一款|有没有|预算[^\s，。！？,]+|价格[^\s，。！？,]+|左右|以内|以下|以上|吗|呢|吧)",
        " ",
        str(text or ""),
    )
    s_inst = re.sub(r"[，。！？、,.!?；;：:（）()【】\[\]\"'“”]", " ", s_inst)
    return " ".join(s_inst.split())


def _extract_oneoff_tokens(text: str) -> dict[str, list[str]]:
    s = str(text or "")
    qty = re.findall(r"[0-9]+(?:\.[0-9]+)?\s*(?:片|袋|瓶|罐|盒|包|支|颗|个|条|件|双|套|副|g|kg|ml|l|斤|公斤|升|毫升|米|厘米|cm|mm)", s, flags=re.I)
    dims = re.findall(r"[0-9]+(?:\.[0-9]+)?\s*[*x×]\s*[0-9]+(?:\.[0-9]+)?(?:\s*[*x×]\s*[0-9]+(?:\.[0-9]+)?)?", s, flags=re.I)
    oneoff_words = re.findall(r"(先买一|先试|本次|这次|包邮|快速发货|急用|送礼|送人|礼物|买来送)", s)
    return {"qty": qty, "dims": dims, "oneoff_words": oneoff_words}


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def _quantiles(vals: Sequence[float]) -> dict[str, float | None]:
    if not vals:
        return {"mean": None, "median": None, "p10": None, "p25": None, "p75": None, "p90": None, "min": None, "max": None}
    sv = sorted(vals)
    n = len(sv)
    def q(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return round(float(sv[idx]), 3)
    return {
        "mean": round(statistics.mean(sv), 3),
        "median": round(statistics.median(sv), 3),
        "p10": q(0.10),
        "p25": q(0.25),
        "p75": q(0.75),
        "p90": q(0.90),
        "min": round(float(sv[0]), 3),
        "max": round(float(sv[-1]), 3),
    }


def inspect_persona_schema_anomalies(persona: Mapping[str, Any] | None) -> list[str]:
    flags: list[str] = []
    if not isinstance(persona, Mapping):
        return ["missing_persona"]
    if any("用户id" in str(k).lower() or str(k) == "用户ID" for k in persona.keys()):
        flags.append("has_user_id_field")
    if "$schema" in persona or "__reasoning__" in persona:
        flags.append("has_meta_key")
    if not isinstance(persona.get("交易特征"), Mapping):
        flags.append("tx_block_missing_or_misnested")
    beh = persona.get("行为特征")
    if isinstance(beh, Mapping) and isinstance(beh.get("交易特征"), Mapping):
        flags.append("tx_misnested_inside_behavior")
    kws = beh.get("最近14天搜索关键词") if isinstance(beh, Mapping) else None
    if not isinstance(kws, list) or not kws:
        flags.append("empty_recent_keywords")
    interest = persona.get("兴趣偏好")
    if not isinstance(interest, Mapping) or not isinstance(interest.get("商品属性偏好"), Mapping):
        flags.append("attr_pref_missing_or_misnested")
    # Trailing comma artifact (e.g. "UTC+8, " or "35-44, ")
    raw = json.dumps(persona, ensure_ascii=False)
    if ", \"" in raw or ", \"}" in raw:
        # Check leaf strings ending with ", "
        def has_trailing_comma(obj: Any) -> bool:
            if isinstance(obj, str):
                return obj.rstrip().endswith(",")
            if isinstance(obj, Mapping):
                return any(has_trailing_comma(v) for v in obj.values())
            if isinstance(obj, list):
                return any(has_trailing_comma(v) for v in obj)
            return False
        if has_trailing_comma(persona):
            flags.append("trailing_comma_string_artifact")
    return flags


def profile_dataset(
    name: str,
    entries: Sequence[dict[str, Any]],
    *,
    search_engine: Any = None,
    all_products: Any = None,
    product_item_dict: Any = None,
    product_prices: Any = None,
    engine_module: Any = None,
) -> dict[str, Any]:
    """Compute full WP1 profile (A/B/C/D/E) on a list of normalized single_persona entries."""
    n = len(entries)
    domains: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    n_goal_opts_dist: Counter[int] = Counter()
    n_opt_groups_dist: Counter[int] = Counter()
    n_goal_attrs_dist: Counter[int] = Counter()

    single_val_group_tasks = 0
    opt_exceeds_budget_v1 = 0
    opt_exceeds_budget_v2 = 0
    budget_v1_parsed = 0
    budget_v2_status: Counter[str] = Counter()
    quality_flag_counts: Counter[str] = Counter()
    persona_anomaly_counts: Counter[str] = Counter()
    v1_clean_count = 0

    # B: Allocation
    total_opts = 0
    ortho_counts: Counter[str] = Counter()
    fixed_prio_counts: Counter[str] = Counter()
    legacy_counts: Counter[str] = Counter()
    slot_hit_counts: Counter[str] = Counter()
    single_valid_opt_total = 0
    single_valid_opt_in_orig = 0
    single_valid_opt_in_persona = 0
    single_valid_opt_in_simple = 0
    single_valid_opt_unmentioned = 0
    opt_in_orig_total = 0
    opt_added_not_in_orig = 0
    multi_val_opt_added_not_in_orig = 0
    tasks_with_any_persona_only_opt = 0
    tasks_with_all_opts_in_simple = 0
    tasks_with_any_underspecified = 0
    tasks_with_any_persona_only_attr = 0

    total_attrs = 0
    attr_alloc_counts: Counter[str] = Counter()

    # One-off tracking
    qty_in_orig = 0
    qty_kept_in_simple = 0
    qty_in_persona_tags = 0
    qty_in_persona_kw = 0
    qty_lost = 0

    # Brand injection tracking
    tasks_with_high_brand = 0
    high_brand_in_orig = 0
    high_brand_in_title_only = 0
    high_brand_distractor = 0

    # C: Style & density
    orig_lens: list[int] = []
    simple_lens: list[int] = []
    comp_ratios: list[float] = []
    kw_counts: list[int] = []
    kw_lens: list[int] = []
    kw_gt14 = 0
    kw_gt18 = 0
    kw_sku_copy_ge9 = 0
    tag_counts: list[int] = []
    tag_lens: list[int] = []
    brand_counts: list[int] = []
    cat_pref_counts: list[int] = []
    color_counts: list[int] = []
    color_empty_tasks = 0
    mat_counts: list[int] = []
    style_counts: list[int] = []
    func_counts: list[int] = []
    size_nonempty_all = 0
    size_nonempty_apparel = 0
    apparel_total = 0
    policy_input_chars: list[int] = []

    # D: Retrieval
    ret_ranks: dict[str, list[int | None]] = {
        "blind_inst_simple": [],
        "blind_kw0": [],
        "blind_inst_plus_kw0": [],
        "oracle_best_visible": [],
        "orig_inst_single": [],
    }
    oracle_queries_tried_counts: list[int] = []

    # Per-task diagnostics for case studies & clean few-shot selection
    per_task_diag: list[dict[str, Any]] = []

    def _search_rank(query: str, target_asin: str) -> int | None:
        if not query or not query.strip():
            return None
        q_tokens = query.strip().split()
        top = engine_module.get_top_n_product_from_keywords(
            q_tokens, search_engine, all_products, product_item_dict, product_prices
        )
        for i, p in enumerate(top):
            if str(p.get("asin")) == target_asin:
                return i + 1
        return None

    for entry in entries:
        src = entry["source_item"]
        tid = str(src["asin"])
        ins = (src.get("instructions") or [{}])[0]
        full_inst = str(ins.get("instruction") or "")
        simple_inst = str(entry["instruction_simple"] or "")
        persona = entry["user_persona"]
        cust = src.get("customization_options") or {}
        goal_opts = extract_goal_options(ins)
        goal_attrs = [str(a).strip() for a in (ins.get("attributes") or []) if str(a).strip()]
        dom = str(src.get("domain_zh") or "")
        cat = str(src.get("category") or "")
        title = str(src.get("title") or "")
        shop = str(src.get("shop_name") or "")

        domains[dom] += 1
        categories[cat] += 1
        n_goal_opts_dist[len(goal_opts)] += 1
        n_opt_groups_dist[len(cust)] += 1
        n_goal_attrs_dist[len(goal_attrs)] += 1

        qual = inspect_catalog_item_quality(src)
        if qual["has_single_val_group"]:
            single_val_group_tasks += 1
        if qual["v1_structurally_clean"]:
            v1_clean_count += 1
        for fl in qual["quality_flags"]:
            quality_flag_counts[fl] += 1
        if qual["verbal_budget"] is not None:
            budget_v1_parsed += 1
        if qual["opt_exceeds_budget"]:
            opt_exceeds_budget_v1 += 1

        b2_orig = parse_budget_v2(full_inst)
        budget_v2_status[b2_orig["status"]] += 1
        # Check v2 price jump
        if b2_orig["value"] is not None:
            matched_prices = []
            for vals in cust.values():
                if not isinstance(vals, list):
                    continue
                for v in vals:
                    if isinstance(v, Mapping) and v.get("price") is not None:
                        nv = str(v.get("value") or "").strip().lower()
                        if any(str(g).strip().lower() == nv or str(g).strip().lower() in nv for g in goal_opts):
                            try:
                                matched_prices.append(float(v["price"]))
                            except (TypeError, ValueError):
                                pass
            if any(p > b2_orig["value"] for p in matched_prices):
                opt_exceeds_budget_v2 += 1

        p_anoms = inspect_persona_schema_anomalies(persona)
        for fl in p_anoms:
            persona_anomaly_counts[fl] += 1

        # Allocation analysis
        p_clean = _strip_persona_meta(persona)
        p_json = json.dumps(p_clean, ensure_ascii=False)
        beh = p_clean.get("行为特征") if isinstance(p_clean.get("行为特征"), Mapping) else {}
        kws = [str(k).strip() for k in (beh.get("最近14天搜索关键词") or []) if str(k).strip()] if isinstance(beh.get("最近14天搜索关键词"), list) else []
        interest = p_clean.get("兴趣偏好") if isinstance(p_clean.get("兴趣偏好"), Mapping) else {}
        attr_pref = _get_nested_attr_pref(p_clean)
        tags = [str(t).strip() for t in (p_clean.get("用户标签") or []) if str(t).strip()] if isinstance(p_clean.get("用户标签"), list) else []
        tags_text = " ".join(tags)
        kws_text = " ".join(kws)

        opt_analyses = []
        any_p_only = False
        all_in_simple = True
        any_under = False
        any_multi_added = False
        for opt in goal_opts:
            oa = analyze_option_allocation_unified(opt, full_inst, simple_inst, persona, cust)
            opt_analyses.append({"option": opt, **oa})
            total_opts += 1
            ortho_counts[oa["ortho_class"]] += 1
            fixed_prio_counts[oa["fixed_priority_class"]] += 1
            legacy_counts[oa["legacy_stage0a_class"]] += 1
            for sh in oa["slot_hits"]:
                slot_hit_counts[sh] += 1
            if oa["in_orig_instruction"]:
                opt_in_orig_total += 1
            if oa["added_not_in_orig"]:
                opt_added_not_in_orig += 1
                if not oa["is_single_valid_group"]:
                    multi_val_opt_added_not_in_orig += 1
                    any_multi_added = True
            if oa["is_single_valid_group"]:
                single_valid_opt_total += 1
                if oa["in_orig_instruction"]:
                    single_valid_opt_in_orig += 1
                if oa["in_persona"]:
                    single_valid_opt_in_persona += 1
                if oa["in_simple"]:
                    single_valid_opt_in_simple += 1
                if not oa["in_persona"] and not oa["in_simple"]:
                    single_valid_opt_unmentioned += 1
            if oa["ortho_class"] == "persona_only":
                any_p_only = True
            if not oa["in_simple"]:
                all_in_simple = False
            if oa["ortho_class"] == "truly_underspecified":
                any_under = True

        if any_p_only:
            tasks_with_any_persona_only_opt += 1
        if all_in_simple and goal_opts:
            tasks_with_all_opts_in_simple += 1
        if any_under:
            tasks_with_any_underspecified += 1

        any_attr_p_only = False
        for a in goal_attrs:
            total_attrs += 1
            a_low = a.lower()
            in_s = a_low in simple_inst.lower() or any(t in simple_inst.lower() for t in extract_core_tokens(a_low) if len(t) >= 2)
            in_p = a_low in p_json.lower() or any(t in p_json.lower() for t in extract_core_tokens(a_low) if len(t) >= 2)
            if in_s and in_p:
                attr_alloc_counts["both_simple_and_persona"] += 1
            elif in_s:
                attr_alloc_counts["simple_only"] += 1
            elif in_p:
                attr_alloc_counts["persona_only"] += 1
                any_attr_p_only = True
            else:
                attr_alloc_counts["paraphrased_or_missing"] += 1
        if any_attr_p_only:
            tasks_with_any_persona_only_attr += 1

        # One-off quantity tracking
        oo = _extract_oneoff_tokens(full_inst)
        for qtok in oo["qty"]:
            qnorm = re.sub(r"\s+", "", qtok).lower()
            qty_in_orig += 1
            in_s = qnorm in re.sub(r"\s+", "", simple_inst).lower()
            in_t = qnorm in re.sub(r"\s+", "", tags_text).lower()
            in_k = qnorm in re.sub(r"\s+", "", kws_text).lower()
            if in_s:
                qty_kept_in_simple += 1
            if in_t:
                qty_in_persona_tags += 1
            if in_k:
                qty_in_persona_kw += 1
            if not in_s and not in_t and not in_k and qnorm not in re.sub(r"\s+", "", p_json).lower():
                qty_lost += 1

        # High brand preference origin tracking
        brands = interest.get("品牌偏好") if isinstance(interest.get("品牌偏好"), list) else []
        brand_counts.append(len(brands))
        high_brands = [
            str(b.get("品牌名称") or "").strip()
            for b in brands
            if isinstance(b, Mapping) and str(b.get("偏好程度") or "").strip() == "高" and str(b.get("品牌名称") or "").strip()
        ]
        task_brand_injected = False
        if high_brands:
            tasks_with_high_brand += 1
            b_in_orig = any(b.lower() in full_inst.lower() for b in high_brands)
            b_in_title = any(b.lower() in title.lower() or b.lower() in shop.lower() for b in high_brands)
            if b_in_orig:
                high_brand_in_orig += 1
            elif b_in_title:
                high_brand_in_title_only += 1
                task_brand_injected = True
            else:
                high_brand_distractor += 1

        # Style & density
        orig_lens.append(len(full_inst))
        simple_lens.append(len(simple_inst))
        comp_ratios.append(len(simple_inst) / max(1, len(full_inst)))
        kw_counts.append(len(kws))
        for kw in kws:
            kw_lens.append(len(kw))
            if len(kw) > 14:
                kw_gt14 += 1
            if len(kw) > 18:
                kw_gt18 += 1
            kw_c = re.sub(r"\s+", "", kw).lower()
            if any(len(re.sub(r"[\s【】\[\]()（）]", "", o)) >= 9 and re.sub(r"[\s【】\[\]()（）]", "", o).lower() in kw_c for o in goal_opts):
                kw_sku_copy_ge9 += 1

        tag_counts.append(len(tags))
        for t in tags:
            tag_lens.append(len(t))
        cat_pref = interest.get("类目偏好") if isinstance(interest.get("类目偏好"), Mapping) else {}
        cat_pref_counts.append(len(cat_pref))
        colors = attr_pref.get("颜色") if isinstance(attr_pref.get("颜色"), list) else []
        color_counts.append(len(colors))
        if not colors:
            color_empty_tasks += 1
        mats = attr_pref.get("材质") if isinstance(attr_pref.get("材质"), list) else []
        mat_counts.append(len(mats))
        styles = attr_pref.get("风格") if isinstance(attr_pref.get("风格"), list) else []
        style_counts.append(len(styles))
        funcs = attr_pref.get("功能") if isinstance(attr_pref.get("功能"), list) else []
        func_counts.append(len(funcs))

        sp = attr_pref.get("尺码偏好") if isinstance(attr_pref.get("尺码偏好"), Mapping) else {}
        sp_nonempty = any(str(v or "").strip(" ,，") for v in sp.values())
        if sp_nonempty:
            size_nonempty_all += 1
        if dom == "服饰鞋包饰品":
            apparel_total += 1
            if sp_nonempty:
                size_nonempty_apparel += 1

        # Rendered policy input chars
        try:
            msgs = render_policy_visible_input(simple_inst, persona)
            p_chars = sum(len(m["content"]) for m in msgs)
            policy_input_chars.append(p_chars)
        except (ValueError, KeyError, TypeError):
            p_chars = -1

        # Retrieval (D)
        r_inst = r_kw0 = r_comb = r_best = r_orig = None
        if search_engine is not None:
            q_inst = _extract_clean_query_from_inst(simple_inst)
            q_orig = _extract_clean_query_from_inst(full_inst)
            q_kw0 = kws[0] if kws else ""
            q_comb = f"{q_inst} {q_kw0}".strip()

            r_inst = _search_rank(q_inst, tid)
            r_kw0 = _search_rank(q_kw0, tid) if q_kw0 else None
            r_comb = _search_rank(q_comb, tid) if q_comb else None
            r_orig = _search_rank(q_orig, tid)

            vis_queries: list[str] = []
            for q in [*kws, q_inst]:
                if q and q not in vis_queries:
                    vis_queries.append(q)
            vis_queries = vis_queries[:4]
            oracle_queries_tried_counts.append(len(vis_queries))
            ranks_vis = []
            for q in vis_queries:
                if q == q_inst:
                    rk = r_inst
                elif q == q_kw0:
                    rk = r_kw0
                else:
                    rk = _search_rank(q, tid)
                if rk is not None:
                    ranks_vis.append(rk)
            r_best = min(ranks_vis) if ranks_vis else None

            ret_ranks["blind_inst_simple"].append(r_inst)
            ret_ranks["blind_kw0"].append(r_kw0)
            ret_ranks["blind_inst_plus_kw0"].append(r_comb)
            ret_ranks["oracle_best_visible"].append(r_best)
            ret_ranks["orig_inst_single"].append(r_orig)

        per_task_diag.append({
            "task_id": tid,
            "domain_zh": dom,
            "category": cat,
            "n_goal_opts": len(goal_opts),
            "n_opt_groups": len(cust),
            "n_goal_attrs": len(goal_attrs),
            "v1_clean": qual["v1_structurally_clean"],
            "persona_anomalies": p_anoms,
            "compression_ratio": round(len(simple_inst) / max(1, len(full_inst)), 3),
            "any_persona_only_opt": any_p_only,
            "any_persona_only_attr": any_attr_p_only,
            "any_underspecified": any_under,
            "any_multi_opt_added_not_in_orig": any_multi_added,
            "high_brand_injected_from_title": task_brand_injected,
            "policy_input_chars": p_chars,
            "rank_blind_inst_simple": r_inst,
            "rank_blind_kw0": r_kw0,
            "rank_blind_inst_plus_kw0": r_comb,
            "rank_oracle_best_visible": r_best,
            "rank_orig_inst_single": r_orig,
        })

    def _summarize_ranks(ranks: list[int | None]) -> dict[str, Any]:
        if not ranks:
            return {}
        m = len(ranks)
        h1 = sum(1 for r in ranks if r is not None and r <= 1)
        h3 = sum(1 for r in ranks if r is not None and r <= 3)
        h10 = sum(1 for r in ranks if r is not None and r <= 10)
        h20 = sum(1 for r in ranks if r is not None and r <= 20)
        h150 = sum(1 for r in ranks if r is not None and r <= 150)
        mrr20 = sum((1.0 / r) for r in ranks if r is not None and r <= 20) / m
        found_ranks = [r for r in ranks if r is not None]
        return {
            "n": m,
            "hit_at_1": _pct(h1, m),
            "hit_at_3": _pct(h3, m),
            "hit_at_10": _pct(h10, m),
            "hit_at_20": _pct(h20, m),
            "hit_at_150": _pct(h150, m),
            "mrr_at_20": round(mrr20, 4),
            "median_rank_when_found": round(statistics.median(found_ranks), 1) if found_ranks else None,
        }

    # Unified Persona cue % under legacy vs fixed vs orthogonal
    legacy_persona_opts = sum(v for k, v in legacy_counts.items() if k.startswith("implicit_in_persona_"))
    fixed_persona_opts = sum(v for k, v in fixed_prio_counts.items() if k.startswith("implicit_in_persona_"))

    return {
        "dataset": name,
        "task_count": n,
        "A_structure": {
            "domain_dist": dict(sorted(domains.items())),
            "domain_pct": {k: _pct(v, n) for k, v in sorted(domains.items())},
            "unique_categories": len(categories),
            "n_goal_opts_dist": dict(sorted(n_goal_opts_dist.items())),
            "multi_opt_rate_pct": _pct(sum(v for k, v in n_goal_opts_dist.items() if k >= 2), n),
            "n_opt_groups_dist": dict(sorted(n_opt_groups_dist.items())),
            "n_goal_attrs_quantiles": _quantiles([k for k, v in n_goal_attrs_dist.items() for _ in range(v)]),
            "has_single_val_group_pct": _pct(single_val_group_tasks, n),
            "budget_v1_parsed_pct": _pct(budget_v1_parsed, n),
            "budget_v2_status_dist": dict(budget_v2_status),
            "budget_v2_parsed_pct": _pct(budget_v2_status.get("parsed", 0), n),
            "opt_exceeds_budget_v1_pct": _pct(opt_exceeds_budget_v1, n),
            "opt_exceeds_budget_v2_pct": _pct(opt_exceeds_budget_v2, n),
            "v1_structurally_clean_pct": _pct(v1_clean_count, n),
            "quality_flag_counts": dict(sorted(quality_flag_counts.items())),
            "persona_anomaly_counts": dict(sorted(persona_anomaly_counts.items())),
        },
        "B_allocation": {
            "total_goal_options": total_opts,
            "legacy_stage0a_cue_dist": dict(sorted(legacy_counts.items())),
            "legacy_stage0a_persona_pct": _pct(legacy_persona_opts, total_opts),
            "fixed_priority_cue_dist": dict(sorted(fixed_prio_counts.items())),
            "fixed_priority_persona_pct": _pct(fixed_persona_opts, total_opts),
            "orthogonal_cue_dist": dict(sorted(ortho_counts.items())),
            "orthogonal_cue_pct": {k: _pct(v, total_opts) for k, v in sorted(ortho_counts.items())},
            "persona_slot_hit_counts": dict(sorted(slot_hit_counts.items())),
            "persona_slot_hit_pct_of_opts": {k: _pct(v, total_opts) for k, v in sorted(slot_hit_counts.items())},
            "single_valid_option_breakdown": {
                "total_single_valid_opts": single_valid_opt_total,
                "pct_of_all_opts": _pct(single_valid_opt_total, total_opts),
                "mentioned_in_orig_pct": _pct(single_valid_opt_in_orig, single_valid_opt_total),
                "mentioned_in_simple_pct": _pct(single_valid_opt_in_simple, single_valid_opt_total),
                "mentioned_in_persona_pct": _pct(single_valid_opt_in_persona, single_valid_opt_total),
                "unmentioned_in_policy_pct": _pct(single_valid_opt_unmentioned, single_valid_opt_total),
            },
            "opt_in_orig_instruction_pct": _pct(opt_in_orig_total, total_opts),
            "opt_added_not_in_orig_pct": _pct(opt_added_not_in_orig, total_opts),
            "multi_val_opt_added_not_in_orig_count": multi_val_opt_added_not_in_orig,
            "multi_val_opt_added_not_in_orig_pct": _pct(multi_val_opt_added_not_in_orig, total_opts),
            "tasks_with_any_persona_only_opt_pct": _pct(tasks_with_any_persona_only_opt, n),
            "tasks_with_all_opts_in_simple_pct": _pct(tasks_with_all_opts_in_simple, n),
            "tasks_with_any_persona_only_attr_pct": _pct(tasks_with_any_persona_only_attr, n),
            "tasks_with_any_underspecified_pct": _pct(tasks_with_any_underspecified, n),
            "total_goal_attributes": total_attrs,
            "attribute_allocation_dist": dict(sorted(attr_alloc_counts.items())),
            "attribute_allocation_pct": {k: _pct(v, total_attrs) for k, v in sorted(attr_alloc_counts.items())},
            "oneoff_quantity_migration": {
                "qty_tokens_in_orig": qty_in_orig,
                "kept_in_simple_pct": _pct(qty_kept_in_simple, qty_in_orig),
                "in_persona_tags_pct": _pct(qty_in_persona_tags, qty_in_orig),
                "in_persona_kw_pct": _pct(qty_in_persona_kw, qty_in_orig),
                "lost_from_policy_pct": _pct(qty_lost, qty_in_orig),
            },
            "high_brand_pref_origin": {
                "tasks_with_high_brand": tasks_with_high_brand,
                "pct_of_tasks": _pct(tasks_with_high_brand, n),
                "mentioned_in_orig_pct": _pct(high_brand_in_orig, tasks_with_high_brand),
                "injected_from_title_or_shop_only_pct": _pct(high_brand_in_title_only, tasks_with_high_brand),
                "distractor_not_in_orig_or_title_pct": _pct(high_brand_distractor, tasks_with_high_brand),
            },
        },
        "C_style_density": {
            "orig_instruction_len": _quantiles(orig_lens),
            "simple_instruction_len": _quantiles(simple_lens),
            "compression_ratio": _quantiles(comp_ratios),
            "recent_kw_count": _quantiles(kw_counts),
            "recent_kw_len": _quantiles(kw_lens),
            "recent_kw_gt14_pct": _pct(kw_gt14, len(kw_lens)),
            "recent_kw_gt18_pct": _pct(kw_gt18, len(kw_lens)),
            "recent_kw_sku_copy_ge9_pct": _pct(kw_sku_copy_ge9, len(kw_lens)),
            "user_tag_count": _quantiles(tag_counts),
            "user_tag_len": _quantiles(tag_lens),
            "brand_pref_count": _quantiles(brand_counts),
            "cat_pref_count": _quantiles(cat_pref_counts),
            "color_pref_count": _quantiles(color_counts),
            "color_pref_empty_pct": _pct(color_empty_tasks, n),
            "material_pref_count": _quantiles(mat_counts),
            "style_pref_count": _quantiles(style_counts),
            "func_pref_count": _quantiles(func_counts),
            "size_pref_nonempty_all_pct": _pct(size_nonempty_all, n),
            "size_pref_nonempty_apparel_pct": _pct(size_nonempty_apparel, apparel_total),
            "rendered_policy_input_chars": _quantiles(policy_input_chars),
        },
        "D_retrieval_bm25": (
            {
                "avg_oracle_visible_queries_tried": round(statistics.mean(oracle_queries_tried_counts), 2)
                if oracle_queries_tried_counts else None,
                **{k: _summarize_ranks(v) for k, v in ret_ranks.items()},
            }
            if search_engine is not None
            else {"skipped": True}
        ),
        "per_task_diag": per_task_diag,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz",
    )
    parser.add_argument(
        "--runtime-catalog",
        type=Path,
        default=WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json",
    )
    parser.add_argument(
        "--search-root",
        type=Path,
        default=WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data",
    )
    parser.add_argument(
        "--upstream-root",
        type=Path,
        default=WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/ShopSimulator",
    )
    parser.add_argument(
        "--exposure-csv",
        type=Path,
        default=PROJECT_ROOT / "experiments/results/phase2_preliminary/tables/01_train_3323_exposure_matrix.csv",
    )
    parser.add_argument(
        "--pilot-jsonl",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/pilot_30/pilot_30_tasks.jsonl",
    )
    parser.add_argument(
        "--extra-jsonl",
        type=Path,
        default=None,
        help="Optional extra synthesized JSONL dataset (e.g. Dev-SP-256) to include in unified comparison.",
    )
    parser.add_argument("--extra-name", type=str, default="Dev-SP-256")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/train_sp_profile",
    )
    parser.add_argument("--skip-bm25", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    items = load_catalog(args.catalog)
    by_asin = {str(it["asin"]): it for it in items}
    exposure = load_exposure_matrix_csv(args.exposure_csv)

    train_sp_entries = []
    frozen_sft_entries = []
    unfrozen_entries = []
    teacher_failed_entries = []
    for it in items:
        if it.get("tag") == "train" and isinstance(it.get("user_persona"), Mapping) and it["user_persona"]:
            tid = str(it["asin"])
            ins = (it.get("instructions") or [{}])[0]
            e = {
                "source_item": it,
                "instruction_simple": str(ins.get("instruction_simple") or ""),
                "user_persona": it["user_persona"],
            }
            train_sp_entries.append(e)
            exp = exposure.get(tid, {})
            if exp.get("in_frozen_sft"):
                frozen_sft_entries.append(e)
            else:
                unfrozen_entries.append(e)
                if exp.get("sft_pool") == "teacher_failed_598":
                    teacher_failed_entries.append(e)

    pilot_entries = []
    if args.pilot_jsonl.is_file():
        for line in args.pilot_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = str(row["task_id"])
            pilot_entries.append({
                "source_item": by_asin[tid],
                "instruction_simple": str(row["instruction_simple"]),
                "user_persona": row["user_persona"],
            })

    extra_entries = []
    if args.extra_jsonl and args.extra_jsonl.is_file():
        for line in args.extra_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = str(row["task_id"])
            extra_entries.append({
                "source_item": by_asin[tid],
                "instruction_simple": str(row["instruction_simple"]),
                "user_persona": row["user_persona"],
            })

    search_engine = all_products = product_item_dict = product_prices = engine_module = None
    if not args.skip_bm25:
        os.environ["SHOPSIM_SEARCH_ROOT"] = str(args.search_root)
        os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx1g")
        sys.path[:0] = [str(args.upstream_root / "shop_env"), str(args.upstream_root / "shop_env/shop_env")]
        import web_agent_site.engine.engine as eng_mod
        engine_module = eng_mod
        all_products, product_item_dict, product_prices, _ = eng_mod.load_products(
            filepath=str(args.runtime_catalog), num_products=None, human_goals=True
        )
        search_engine = eng_mod.init_search_engine()
        print(f"Loaded Lucene + runtime catalog in {time.monotonic() - t0:.2f}s", flush=True)

    datasets = [
        ("Official-TRAIN-SP-3323", train_sp_entries),
        ("Frozen-SFT-2659", frozen_sft_entries),
        ("Unfrozen-664", unfrozen_entries),
        ("Teacher-Failed-598", teacher_failed_entries),
        ("Pilot-30", pilot_entries),
    ]
    if extra_entries:
        datasets.append((args.extra_name, extra_entries))

    # Avoid recomputing BM25 on subsets of Official-TRAIN-SP by caching search results!
    # Wait: even simpler, profile Official-TRAIN-SP-3323 once with search_engine, or cache per query!
    # Let's wrap _search_rank via memoization on get_top_n_product_from_keywords!
    if engine_module is not None:
        _q_cache: dict[str, list[dict[str, str]]] = {}
        def cached_top_n(q, se, ap, pid, pp):
            q_str = " ".join(q) if isinstance(q, (list, tuple)) else str(q)
            if q_str not in _q_cache:
                hits = se.search(q_str, k=150)
                _q_cache[q_str] = [{"asin": str(h.docid)} for h in hits if str(h.docid) in pid]
            return _q_cache[q_str]
        engine_module.get_top_n_product_from_keywords = cached_top_n

    profiles: dict[str, Any] = {}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for dname, dentries in datasets:
        t_ds = time.monotonic()
        prof = profile_dataset(
            dname,
            dentries,
            search_engine=search_engine,
            all_products=all_products,
            product_item_dict=product_item_dict,
            product_prices=product_prices,
            engine_module=engine_module,
        )
        per_task = prof.pop("per_task_diag")
        profiles[dname] = prof
        print(f"Profiled {dname} (n={len(dentries)}) in {time.monotonic() - t_ds:.2f}s", flush=True)
        if dname in ("Official-TRAIN-SP-3323", "Pilot-30", args.extra_name):
            csv_path = args.out_dir / f"per_task_diag_{dname.lower().replace('-', '_')}.csv.gz"
            if per_task:
                with gzip.open(csv_path, "wt", encoding="utf-8", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(per_task[0].keys()))
                    writer.writeheader()
                    for r in per_task:
                        row = dict(r)
                        row["persona_anomalies"] = "|".join(row["persona_anomalies"])
                        writer.writerow(row)

    summary_path = args.out_dir / "train_sp_profile_summary.json"
    summary_path.write_text(json.dumps(profiles, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Also write a flat comparison CSV table across datasets for easy reading
    table_rows = []
    for dname, prof in profiles.items():
        A = prof["A_structure"]
        B = prof["B_allocation"]
        C = prof["C_style_density"]
        D = prof["D_retrieval_bm25"]
        table_rows.append({
            "dataset": dname,
            "n": prof["task_count"],
            "multi_opt_pct": A["multi_opt_rate_pct"],
            "single_val_group_pct": A["has_single_val_group_pct"],
            "budget_v1_parsed_pct": A["budget_v1_parsed_pct"],
            "budget_v2_parsed_pct": A["budget_v2_parsed_pct"],
            "price_jump_v2_pct": A["opt_exceeds_budget_v2_pct"],
            "v1_clean_pct": A["v1_structurally_clean_pct"],
            "legacy_persona_opt_pct": B["legacy_stage0a_persona_pct"],
            "fixed_persona_opt_pct": B["fixed_priority_persona_pct"],
            "ortho_simple_only_pct": B["orthogonal_cue_pct"].get("simple_only", 0.0),
            "ortho_both_pct": B["orthogonal_cue_pct"].get("both_simple_and_persona", 0.0),
            "ortho_persona_only_pct": B["orthogonal_cue_pct"].get("persona_only", 0.0),
            "ortho_page_unique_only_pct": B["orthogonal_cue_pct"].get("page_unique_only", 0.0),
            "ortho_underspec_pct": B["orthogonal_cue_pct"].get("truly_underspecified", 0.0),
            "tasks_all_opts_in_simple_pct": B["tasks_with_all_opts_in_simple_pct"],
            "multi_val_opt_added_not_in_orig_pct": B["multi_val_opt_added_not_in_orig_pct"],
            "high_brand_title_only_pct": B["high_brand_pref_origin"]["injected_from_title_or_shop_only_pct"],
            "qty_kept_in_simple_pct": B["oneoff_quantity_migration"]["kept_in_simple_pct"],
            "qty_in_tags_pct": B["oneoff_quantity_migration"]["in_persona_tags_pct"],
            "orig_len_mean": C["orig_instruction_len"]["mean"],
            "simple_len_mean": C["simple_instruction_len"]["mean"],
            "comp_ratio_mean": C["compression_ratio"]["mean"],
            "kw_count_mean": C["recent_kw_count"]["mean"],
            "kw_len_mean": C["recent_kw_len"]["mean"],
            "kw_len_p90": C["recent_kw_len"]["p90"],
            "kw_gt14_pct": C["recent_kw_gt14_pct"],
            "kw_sku_copy_ge9_pct": C["recent_kw_sku_copy_ge9_pct"],
            "tag_count_mean": C["user_tag_count"]["mean"],
            "policy_chars_mean": C["rendered_policy_input_chars"]["mean"],
            "blind_inst_hit1": D.get("blind_inst_simple", {}).get("hit_at_1"),
            "blind_inst_hit20": D.get("blind_inst_simple", {}).get("hit_at_20"),
            "blind_kw0_hit1": D.get("blind_kw0", {}).get("hit_at_1"),
            "blind_kw0_hit20": D.get("blind_kw0", {}).get("hit_at_20"),
            "blind_comb_hit1": D.get("blind_inst_plus_kw0", {}).get("hit_at_1"),
            "blind_comb_hit20": D.get("blind_inst_plus_kw0", {}).get("hit_at_20"),
            "oracle_best_hit1": D.get("oracle_best_visible", {}).get("hit_at_1"),
            "oracle_best_hit20": D.get("oracle_best_visible", {}).get("hit_at_20"),
            "orig_single_hit1": D.get("orig_inst_single", {}).get("hit_at_1"),
            "orig_single_hit20": D.get("orig_inst_single", {}).get("hit_at_20"),
        })
    csv_summary = args.out_dir / "dataset_profile_comparison.csv"
    with csv_summary.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    print(f"Done in {time.monotonic() - t0:.2f}s. Wrote {summary_path} and {csv_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
