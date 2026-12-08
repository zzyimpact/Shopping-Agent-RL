#!/usr/bin/env python3
"""WP1: Official TRAIN-SP (3,323) Data Profile & Unified Comparison Script.

Produces structured JSON/CSV profiling tables covering:
  A. Task structure (domains, categories, goal_options, option groups, single-val groups,
     goal_attributes, pricing/budget/price-jump, structural quality defects).
  B. Instruction vs Persona information allocation under a single unified methodology
     (fixing the `兴趣偏好.商品属性偏好` nesting lookup bug), distinguishing exclusive vs
     redundant cues, semantic option types, one-off constraints vs long-term preferences,
     single-valid-option groups, and official spec-addition/underspecification patterns.
  C. Language style, verbosity, search-keyword length/SKU-copy distributions, tag/brand/attr
     densities, Persona noise/schema defects, and rendered Policy input length.
  D. Local CPU ShopSimulator/Lucene retrieval difficulty comparing blind fixed-strategy
     queries vs hindsight best-visible-query recall on a stratified TRAIN-SP sample + Pilot-30.
  E. Stratified case exports (excluding Hard-Slice-100) for qualitative inspection & few-shot design.

Strictly excludes TEST-1343, Fixed-128, Rem-TEST-116, and Fresh Holdout from item-level inspection.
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
import random
import re
import statistics
import sys
import time
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import (
    extract_core_tokens,
    extract_goal_options,
    inspect_catalog_item_quality,
    load_exposure_matrix_csv,
    load_manifest_ids,
    normalize_option_val,
    parse_budget_from_instruction,
)
from data.task_synthesis import render_policy_visible_input


# ---------------------------------------------------------------------------
# Unified Budget Parsing (Diagnostic: distinguish "no budget" vs "unparsed")
# ---------------------------------------------------------------------------

_BUDGET_SIGNAL_RE = re.compile(
    r"(预算|元|块钱|块|百元|千元|价位|价格|以内|以下|不超过|左右|上下|之间|不高于|控制在|花\d|大概\d|\d+-\d+|\d+到\d+|\d+~\d+)"
)

_EXTENDED_BUDGET_PATTERNS = (
    # Range: e.g. 200-300元, 100到200块, 50~80左右
    r"([0-9]+(?:\.[0-9]+)?)\s*(?:[-~～到至])\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块钱|块|左右|以内|之间)?",
    # Direct currency / unit
    r"(?:不超过|以内|以下|最多|预算[^\d]{0,6}|价格[^\d]{0,6}|价位[^\d]{0,6}|大概|约|控制在|不高于|低于|小于)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块钱|块)",
    # Budget keyword before number without unit: 预算300, 预算在500左右, 价格不超过200
    r"(?:预算|价位|价格)(?:在|大约|大概|约|不超过|控制在|最多|以内|以下|不高于)?\s*([0-9]+(?:\.[0-9]+)?)",
    # Chinese hundred/thousand phrases: 百元以内, 两百以内, 三百左右, 千元以内
    r"(一|两|二|三|四|五|六|七|八|九)?(百|千)(?:元|块)?(?:以内|以下|左右|上下|出头|多)?",
)

_ZH_NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def parse_budget_diagnostic(text: str) -> dict[str, Any]:
    """Return both v1 budget parse and extended diagnostic status."""
    text = str(text or "")
    v1_val = parse_budget_from_instruction(text)
    if v1_val is not None:
        return {"v1_budget": v1_val, "ext_budget": v1_val, "status": "parsed_v1"}

    # Try extended patterns
    ext_vals: list[float] = []
    # Range with budget/currency context
    for m in re.finditer(r"(?:预算|价格|价位|花费|控制在|大概|约|在)?\s*([0-9]+(?:\.[0-9]+)?)\s*[-~～到至]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块钱|块|左右|之间)", text):
        try:
            ext_vals.append(float(m.group(2)))
        except ValueError:
            pass
    for m in re.finditer(r"(?:预算|价位|价格)(?:在|大约|大概|约|不超过|控制在|最多|以内|以下|不高于|低于)?\s*([0-9]+(?:\.[0-9]+)?)", text):
        try:
            v = float(m.group(1))
            if v > 1.0:
                ext_vals.append(v)
        except ValueError:
            pass
    for m in re.finditer(r"([0-9]+(?:\.[0-9]+)?)\s*(?:以内|以下|左右|上下)", text):
        # Check nearby context isn't weight/size/dimension
        span_l = max(0, m.start() - 8)
        ctx = text[span_l : m.end() + 4]
        if not re.search(r"(克|g|kg|斤|两|毫升|ml|升|l|厘米|cm|mm|米|寸|岁|片|颗|粒|袋|瓶|盒|支|个|只|件|天|小时|度|瓦|w|v|ah|mah|毫安)", ctx, re.I):
            try:
                v = float(m.group(1))
                if v >= 5.0:
                    ext_vals.append(v)
            except ValueError:
                pass
    for m in re.finditer(r"(一|两|二|三|四|五|六|七|八|九)?(百|千)(?:元|块)?(?:以内|以下|左右|上下)", text):
        mult = _ZH_NUM.get(m.group(1) or "", 1)
        unit = 100.0 if m.group(2) == "百" else 1000.0
        ext_vals.append(mult * unit)

    if ext_vals:
        return {"v1_budget": None, "ext_budget": max(ext_vals), "status": "parsed_extended_only"}

    has_signal = bool(_BUDGET_SIGNAL_RE.search(text))
    if has_signal and re.search(r"(预算|价位|价格|块钱|百元|千元|便宜|性价比|不贵|实惠)", text):
        return {"v1_budget": None, "ext_budget": None, "status": "qualitative_or_unparsed_budget_phrase"}
    return {"v1_budget": None, "ext_budget": None, "status": "no_budget_mentioned"}


# ---------------------------------------------------------------------------
# Unified Persona Field Extraction & Option / Attribute Cue Classification
# ---------------------------------------------------------------------------

def _clean_str_val(v: Any) -> str:
    s = str(v or "").strip()
    s = re.sub(r"[,\s]+$", "", s).strip()
    return s


def _get_persona_blocks(persona: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract normalized semantic blocks from either official or synthesized persona."""
    if not isinstance(persona, Mapping):
        return {}
    p = {
        k: v for k, v in persona.items()
        if str(k) != "__reasoning__" and "用户id" not in str(k).lower() and str(k) != "用户ID"
    }
    beh = p.get("行为特征") if isinstance(p.get("行为特征"), Mapping) else {}
    ip = p.get("兴趣偏好") if isinstance(p.get("兴趣偏好"), Mapping) else {}
    # Support BOTH nested 兴趣偏好.商品属性偏好 (official + synthesized) AND top-level fallback
    attr_pref = ip.get("商品属性偏好") if isinstance(ip.get("商品属性偏好"), Mapping) else (
        p.get("商品属性偏好") if isinstance(p.get("商品属性偏好"), Mapping) else {}
    )
    size_pref = attr_pref.get("尺码偏好") if isinstance(attr_pref.get("尺码偏好"), Mapping) else {}
    kws = beh.get("最近14天搜索关键词") if isinstance(beh.get("最近14天搜索关键词"), list) else []
    brand_pref = ip.get("品牌偏好") if isinstance(ip.get("品牌偏好"), list) else []
    cat_pref = ip.get("类目偏好") if isinstance(ip.get("类目偏好"), Mapping) else {}
    demo = p.get("人口属性") if isinstance(p.get("人口属性"), Mapping) else {}
    tags = p.get("用户标签") if isinstance(p.get("用户标签"), list) else []
    tx = p.get("交易特征") if isinstance(p.get("交易特征"), Mapping) else (
        beh.get("交易特征") if isinstance(beh.get("交易特征"), Mapping) else {}
    )
    attr_pref_no_size = {k: v for k, v in attr_pref.items() if k != "尺码偏好"}
    return {
        "clean_persona": p,
        "behavior": beh,
        "interest": ip,
        "attr_pref": attr_pref,
        "attr_pref_no_size": attr_pref_no_size,
        "size_pref": size_pref,
        "keywords": [_clean_str_val(k) for k in kws if _clean_str_val(k)],
        "raw_keywords": [str(k) for k in kws],
        "brand_pref": brand_pref,
        "cat_pref": cat_pref,
        "demographics": demo,
        "tags": [_clean_str_val(t) for t in tags if _clean_str_val(t)],
        "raw_tags": [str(t) for t in tags],
        "tx": tx,
        "tx_misnested": ("交易特征" not in p) and isinstance(beh.get("交易特征"), Mapping),
    }


def _matches_text(opt_norm: str, tokens: list[str], haystack: str) -> bool:
    if not haystack:
        return False
    h = haystack.lower()
    if opt_norm and opt_norm in h:
        return True
    # Special handling for short size codes like S/M/L/XL/2XL/3XL/均码
    if re.fullmatch(r"(xs|s|m|l|xl|xxl|xxxl|2xl|3xl|4xl|5xl)", opt_norm):
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(opt_norm)}(?![a-z0-9])", h))
    return any(
        tok in h for tok in tokens
        if len(tok) >= 2 or any(ch.isdigit() for ch in tok)
    )


def _is_single_valid_option_in_group(opt_norm: str, cust_options: Mapping[str, Any] | None) -> bool:
    for vals in (cust_options or {}).values():
        if isinstance(vals, list):
            real_vals = [
                str(v.get("value", "")).strip().lower()
                for v in vals
                if isinstance(v, Mapping)
                and "勿拍" not in str(v.get("value", ""))
                and "测试" not in str(v.get("value", ""))
                and "补差" not in str(v.get("value", ""))
            ]
            if len(real_vals) == 1 and (opt_norm in real_vals[0] or real_vals[0] in opt_norm):
                return True
    return False


def classify_option_semantic_type(opt: str, group_name: str = "") -> str:
    """Roughly categorize a goal option into semantic buckets for allocation analysis."""
    g = str(group_name or "").lower()
    s = str(opt or "").strip().lower()
    if re.search(r"(尺码|鞋码|码数|身高|腰围|胸围|裤长|罩杯)", g) or re.fullmatch(
        r"(xxs|xs|s|m|l|xl|xxl|xxxl|2xl|3xl|4xl|5xl|均码|[34]\d(\.5)?码?|[12]\d0cm)", s
    ) or re.search(r"([34]\d码|\b[xsml]{1,3}\b|\d+xl|适合\d+[-~]\d+斤|均码)", s):
        return "size_apparel_shoe"
    if re.search(r"(颜色|色号|色彩)", g) or re.search(
        r"(黑|白|灰|红|蓝|绿|黄|粉|紫|棕|咖|米|杏|卡其|酒红|藏青|浅蓝|深蓝|银|金|透明|原木|胡桃|象牙|自然色)", s
    ):
        if not re.search(r"(\d+\s*(ml|l|g|kg|斤|片|支|瓶|袋|盒|包|颗|粒|个|只|条|米|cm|mm|w|v))", s):
            return "color_or_style"
    if re.search(r"(\d+\s*(ml|l|g|kg|克|千克|斤|两|毫升|升|片|支|瓶|袋|盒|包|颗|粒|个|只|条|件|双|套|副|罐|桶|听|份|本|册|卷|张|枚|组))", s):
        return "quantity_weight_volume_pack"
    if re.search(r"(\d+\s*(mm|cm|m|米|寸|英寸|w|瓦|v|伏|a|ah|mah|kwh|度|hz|gb|tb|核|档|层|格|孔|针|目|号|型|代|pro|max|plus|mini))", s):
        return "dimension_model_techspec"
    if re.search(r"(口味|香型|味道|香味)", g) or re.search(r"(原味|香辣|麻辣|五香|抹茶|草莓|巧克力|牛奶|清香|无香|桂花|玫瑰|薄荷)", s):
        return "flavor_scent"
    if re.search(r"(材质|面料)", g) or re.search(r"(纯棉|真皮|不锈钢|实木|胡桃木|硅胶|玻璃|陶瓷|钛|铝|碳纤维|亚麻|羊毛|真丝)", s):
        return "material"
    return "other_variant_or_combo"


def find_option_group_name(opt: str, cust_options: Mapping[str, Any] | None) -> str:
    ng = normalize_option_val(opt)
    for gname, vals in (cust_options or {}).items():
        if not isinstance(vals, list):
            continue
        for entry in vals:
            if isinstance(entry, Mapping) and entry.get("value") is not None:
                nv = normalize_option_val(str(entry["value"]))
                if nv == ng or ng in nv or nv in ng:
                    return str(gname)
    return ""


def analyze_option_cues_unified(
    opt: str,
    full_inst: str,
    simple_inst: str,
    persona: Mapping[str, Any] | None,
    cust_options: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Unified fine-grained option cue analysis across original instruction, simple_inst, and persona slots."""
    opt_norm = str(opt).lower().strip()
    tokens = extract_core_tokens(opt_norm) or [opt_norm]
    blocks = _get_persona_blocks(persona)

    in_orig = _matches_text(opt_norm, tokens, full_inst)
    in_simple = _matches_text(opt_norm, tokens, simple_inst)

    size_text = json.dumps(blocks.get("size_pref") or {}, ensure_ascii=False)
    kw_text = json.dumps(blocks.get("keywords") or [], ensure_ascii=False)
    attr_text = json.dumps(blocks.get("attr_pref_no_size") or {}, ensure_ascii=False)
    brand_text = json.dumps(blocks.get("brand_pref") or [], ensure_ascii=False)
    demo_text = json.dumps(blocks.get("demographics") or {}, ensure_ascii=False)
    tags_text = json.dumps(blocks.get("tags") or [], ensure_ascii=False)
    cat_text = json.dumps(blocks.get("cat_pref") or {}, ensure_ascii=False)
    full_persona_text = json.dumps(blocks.get("clean_persona") or {}, ensure_ascii=False)

    in_size = _matches_text(opt_norm, tokens, size_text)
    in_kw = _matches_text(opt_norm, tokens, kw_text)
    in_attr = _matches_text(opt_norm, tokens, attr_text)
    in_brand = _matches_text(opt_norm, tokens, brand_text)
    in_demo = _matches_text(opt_norm, tokens, demo_text)
    in_tags = _matches_text(opt_norm, tokens, tags_text)
    in_cat = _matches_text(opt_norm, tokens, cat_text)
    in_any_persona = in_size or in_kw or in_attr or in_brand or in_demo or in_tags or in_cat or _matches_text(opt_norm, tokens, full_persona_text)
    single_valid = _is_single_valid_option_in_group(opt_norm, cust_options)

    # Priority-ordered primary cue (unified, fixed nesting)
    if in_simple:
        primary_cue = "explicit_in_instruction_simple"
    elif in_size:
        primary_cue = "implicit_in_persona_size_pref"
    elif in_kw:
        primary_cue = "implicit_in_persona_recent_keywords"
    elif in_attr:
        primary_cue = "implicit_in_persona_attr_pref"
    elif in_brand:
        primary_cue = "implicit_in_persona_brand_pref"
    elif in_tags or in_demo:
        primary_cue = "implicit_in_persona_tags_or_demo"
    elif in_any_persona:
        primary_cue = "implicit_in_persona_other_fields"
    elif single_valid:
        primary_cue = "single_valid_option_in_group"
    else:
        primary_cue = "truly_underspecified"

    # Exclusive vs redundant taxonomy
    if in_simple and in_any_persona:
        allocation_role = "redundant_in_both_simple_and_persona"
    elif in_simple:
        allocation_role = "exclusive_in_instruction_simple"
    elif in_any_persona:
        allocation_role = "exclusive_in_persona"
    elif single_valid:
        allocation_role = "single_valid_option_unmentioned"
    else:
        allocation_role = "underspecified_missing"

    gname = find_option_group_name(opt, cust_options)
    sem_type = classify_option_semantic_type(opt, gname)

    return {
        "option": opt,
        "group_name": gname,
        "semantic_type": sem_type,
        "in_orig": in_orig,
        "in_simple": in_simple,
        "in_any_persona": in_any_persona,
        "in_size": in_size,
        "in_kw": in_kw,
        "in_attr": in_attr,
        "in_brand": in_brand,
        "in_tags": in_tags,
        "in_demo": in_demo,
        "single_valid_group": single_valid,
        "primary_cue": primary_cue,
        "allocation_role": allocation_role,
        "added_beyond_orig": (not in_orig) and (in_simple or in_any_persona),
    }


def analyze_attribute_cue_unified(
    attr: str,
    full_inst: str,
    simple_inst: str,
    persona: Mapping[str, Any] | None,
) -> dict[str, Any]:
    a_norm = str(attr or "").strip().lower()
    if not a_norm:
        return {"attribute": attr, "allocation_role": "empty", "in_orig": False, "in_simple": False, "in_persona": False}
    tokens = extract_core_tokens(a_norm) or [a_norm]
    blocks = _get_persona_blocks(persona)
    in_orig = _matches_text(a_norm, tokens, full_inst)
    in_simple = _matches_text(a_norm, tokens, simple_inst)
    persona_text = json.dumps(blocks.get("clean_persona") or {}, ensure_ascii=False)
    in_persona = _matches_text(a_norm, tokens, persona_text)
    in_kw = _matches_text(a_norm, tokens, json.dumps(blocks.get("keywords") or [], ensure_ascii=False))
    in_attr = _matches_text(a_norm, tokens, json.dumps(blocks.get("attr_pref") or {}, ensure_ascii=False))
    in_tags = _matches_text(a_norm, tokens, json.dumps(blocks.get("tags") or [], ensure_ascii=False))
    in_brand = _matches_text(a_norm, tokens, json.dumps(blocks.get("brand_pref") or [], ensure_ascii=False))

    if in_simple and in_persona:
        role = "redundant_in_both"
    elif in_simple:
        role = "exclusive_in_simple"
    elif in_persona:
        role = "exclusive_in_persona"
    else:
        role = "paraphrased_or_missing"

    return {
        "attribute": attr,
        "in_orig": in_orig,
        "in_simple": in_simple,
        "in_persona": in_persona,
        "in_kw": in_kw,
        "in_attr": in_attr,
        "in_tags": in_tags,
        "in_brand": in_brand,
        "allocation_role": role,
    }


# ---------------------------------------------------------------------------
# Quantile / Summary Helpers
# ---------------------------------------------------------------------------

def _quantiles(vals: Sequence[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "mean": None, "p10": None, "p25": None, "median": None, "p75": None, "p90": None, "min": None, "max": None}
    s = sorted(float(v) for v in vals)
    n = len(s)

    def q(p: float) -> float:
        idx = (n - 1) * p
        lo = math.floor(idx)
        hi = math.ceil(idx)
        if lo == hi:
            return s[lo]
        return s[lo] + (s[hi] - s[lo]) * (idx - lo)

    return {
        "n": n,
        "mean": round(sum(s) / n, 3),
        "p10": round(q(0.10), 3),
        "p25": round(q(0.25), 3),
        "median": round(q(0.50), 3),
        "p75": round(q(0.75), 3),
        "p90": round(q(0.90), 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
    }


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / max(1, den), 2)


# ---------------------------------------------------------------------------
# Core Dataset Profiler (Reusable across TRAIN-SP, Frozen SFT, Pilot-30, Dev-SP-256)
# ---------------------------------------------------------------------------

def profile_task_collection(
    name: str,
    items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute unified A/B/C profiling metrics over a list of single_persona catalog items."""
    n = len(items)
    domain_cnt = Counter()
    cat_cnt = Counter()
    n_opts_cnt = Counter()
    n_groups_cnt = Counter()
    n_attrs_cnt = Counter()
    quality_flag_cnt = Counter()

    orig_lens: list[int] = []
    simple_lens: list[int] = []
    comp_ratios: list[float] = []
    policy_chars: list[int] = []

    kw_counts: list[int] = []
    kw_lens: list[int] = []
    kw_gt14_items = 0
    kw_gt14_total = 0
    kw_sku_copy9_items = 0
    kw_total_count = 0

    tag_counts: list[int] = []
    brand_counts: list[int] = []
    brand_level_cnt = Counter()
    cat_pref_counts: list[int] = []
    style_counts: list[int] = []
    color_counts: list[int] = []
    material_counts: list[int] = []
    func_counts: list[int] = []
    size_nonempty_items = 0

    # Schema noise / defects
    has_uid_cnt = 0
    tx_misnested_cnt = 0
    trailing_comma_cnt = 0
    extra_top_keys_cnt = Counter()
    render_ok_cnt = 0

    # Pricing & budget
    budget_orig_status = Counter()
    budget_simple_status = Counter()
    budget_preserved_when_orig_present = 0
    orig_has_budget_cnt = 0
    opt_exceeds_budget_cnt = 0
    single_val_group_cnt = 0
    clean_cnt = 0
    price_mids: list[float] = []

    # Unified Option & Attribute Allocation
    opt_primary_cue_cnt = Counter()
    opt_alloc_role_cnt = Counter()
    opt_by_sem_type: dict[str, Counter[str]] = defaultdict(Counter)
    opt_by_sem_type_alloc: dict[str, Counter[str]] = defaultdict(Counter)
    opt_slot_hits = Counter()
    opt_total = 0
    opt_in_orig_cnt = 0
    opt_added_beyond_orig_cnt = 0
    opt_added_in_simple_cnt = 0
    opt_added_in_persona_only_cnt = 0
    opt_single_valid_total = 0
    opt_single_valid_in_persona_cnt = 0
    opt_single_valid_in_simple_cnt = 0
    opt_single_valid_unmentioned_cnt = 0

    attr_alloc_role_cnt = Counter()
    attr_slot_hits = Counter()
    attr_total = 0
    attr_in_orig_cnt = 0

    # Per-task persona necessity
    task_persona_carries_opt = 0
    task_persona_carries_attr = 0
    task_persona_carries_either = 0
    task_all_opts_in_simple = 0
    task_has_underspecified_opt = 0
    task_ratio_gt_072 = 0
    task_ratio_gt_085 = 0
    task_ratio_ge_100 = 0
    task_identical_inst = 0

    # Irrelevant / background info in persona (rough lexical check against title+attrs+opts+inst)
    kw_relevant_total = 0
    attr_pref_val_total = 0
    attr_pref_val_relevant = 0
    tag_total = 0
    tag_relevant = 0

    per_item_brief: list[dict[str, Any]] = []

    std_top_keys = {
        "用户ID", "注册时间", "注册渠道", "地区信息", "人口属性",
        "行为特征", "交易特征", "兴趣偏好", "用户标签", "最后更新时间",
    }

    for it in items:
        tid = str(it["asin"])
        domain = str(it.get("domain_zh") or "")
        cat = str(it.get("category") or "")
        domain_cnt[domain] += 1
        cat_cnt[cat] += 1

        qual = inspect_catalog_item_quality(it)
        n_opts_cnt[qual["n_goal_opts"]] += 1
        n_groups_cnt[qual["n_opt_groups"]] += 1
        n_attrs_cnt[qual["n_goal_attrs"]] += 1
        if qual["opt_exceeds_budget"]:
            opt_exceeds_budget_cnt += 1
        if qual["has_single_val_group"]:
            single_val_group_cnt += 1
        if qual["v1_structurally_clean"]:
            clean_cnt += 1
        for fl in qual["quality_flags"]:
            quality_flag_cnt[fl] += 1

        pricing = it.get("pricing") or []
        p_nums = []
        if isinstance(pricing, Sequence) and not isinstance(pricing, (str, bytes)):
            for p in pricing:
                try:
                    v = float(p)
                    if v > 0:
                        p_nums.append(v)
                except (TypeError, ValueError):
                    pass
        if p_nums:
            price_mids.append(sum(p_nums) / len(p_nums))

        ins = (it.get("instructions") or [{}])[0]
        full_inst = str(ins.get("instruction") or "").strip()
        simple_inst = str(ins.get("instruction_simple") or "").strip()
        goal_opts = extract_goal_options(ins)
        goal_attrs = [str(a).strip() for a in (ins.get("attributes") or []) if str(a).strip()]
        cust = it.get("customization_options") or {}
        persona = it.get("user_persona") if isinstance(it.get("user_persona"), Mapping) else {}

        orig_lens.append(len(full_inst))
        simple_lens.append(len(simple_inst))
        ratio = len(simple_inst) / max(1, len(full_inst))
        comp_ratios.append(ratio)
        if ratio > 0.72:
            task_ratio_gt_072 += 1
        if ratio > 0.85:
            task_ratio_gt_085 += 1
        if ratio >= 1.0:
            task_ratio_ge_100 += 1
        if simple_inst == full_inst:
            task_identical_inst += 1

        # Budget diagnostics
        b_orig = parse_budget_diagnostic(full_inst)
        b_simp = parse_budget_diagnostic(simple_inst)
        budget_orig_status[b_orig["status"]] += 1
        budget_simple_status[b_simp["status"]] += 1
        if b_orig["ext_budget"] is not None:
            orig_has_budget_cnt += 1
            if b_simp["ext_budget"] is not None:
                budget_preserved_when_orig_present += 1

        # Schema & style stats
        if "用户ID" in persona:
            has_uid_cnt += 1
        for k in persona.keys():
            if k not in std_top_keys:
                extra_top_keys_cnt[k] += 1
        p_raw_str = json.dumps(persona, ensure_ascii=False)
        if ', "' in p_raw_str and re.search(r'",\s*"', p_raw_str):
            pass
        if re.search(r',\s*"', p_raw_str):
            # Look specifically for string values ending with ", "
            pass
        if any(
            isinstance(v, str) and v.rstrip().endswith(",")
            for v in (
                list(persona.values())
                + (list(persona.get("地区信息", {}).values()) if isinstance(persona.get("地区信息"), Mapping) else [])
                + (list(persona.get("人口属性", {}).values()) if isinstance(persona.get("人口属性"), Mapping) else [])
            )
        ):
            trailing_comma_cnt += 1

        blocks = _get_persona_blocks(persona)
        if blocks.get("tx_misnested"):
            tx_misnested_cnt += 1

        kws = blocks.get("keywords") or []
        kw_counts.append(len(kws))
        kw_total_count += len(kws)
        item_has_gt14 = False
        item_has_sku_copy = False
        for kw in kws:
            kw_lens.append(len(kw))
            if len(kw) > 14:
                kw_gt14_total += 1
                item_has_gt14 = True
            kw_comp = re.sub(r"\s+", "", kw).lower()
            for opt in goal_opts:
                opt_comp = re.sub(r"[\s【】\[\]()（）]", "", str(opt)).lower()
                if len(opt_comp) >= 9 and opt_comp in kw_comp:
                    item_has_sku_copy = True
        if item_has_gt14:
            kw_gt14_items += 1
        if item_has_sku_copy:
            kw_sku_copy9_items += 1

        tags = blocks.get("tags") or []
        tag_counts.append(len(tags))
        brands = blocks.get("brand_pref") or []
        brand_counts.append(len(brands))
        for b in brands:
            if isinstance(b, Mapping):
                brand_level_cnt[_clean_str_val(b.get("偏好程度") or "")] += 1
        cat_pref_counts.append(len(blocks.get("cat_pref") or {}))

        ap = blocks.get("attr_pref") or {}
        st_l = [_clean_str_val(x) for x in (ap.get("风格") or []) if _clean_str_val(x)] if isinstance(ap.get("风格"), list) else []
        co_l = [_clean_str_val(x) for x in (ap.get("颜色") or []) if _clean_str_val(x)] if isinstance(ap.get("颜色"), list) else []
        ma_l = [_clean_str_val(x) for x in (ap.get("材质") or []) if _clean_str_val(x)] if isinstance(ap.get("材质"), list) else []
        fn_l = [_clean_str_val(x) for x in (ap.get("功能") or []) if _clean_str_val(x)] if isinstance(ap.get("功能"), list) else []
        style_counts.append(len(st_l))
        color_counts.append(len(co_l))
        material_counts.append(len(ma_l))
        func_counts.append(len(fn_l))

        sp_map = blocks.get("size_pref") or {}
        if any(_clean_str_val(v) for v in sp_map.values()):
            size_nonempty_items += 1

        # Rendered Policy input length
        try:
            msgs = render_policy_visible_input(simple_inst, persona)
            r_text = "\n".join(m["content"] for m in msgs)
            policy_chars.append(len(r_text))
            render_ok_cnt += 1
        except (ValueError, KeyError, TypeError):
            pass

        # Relevance vs background density in persona
        target_blob = f"{it.get('title', '')} {full_inst} {' '.join(goal_attrs)} {' '.join(goal_opts)} {cat}".lower()
        target_bigrams = {target_blob[i : i + 2] for i in range(len(target_blob) - 1) if re.match(r"[\u4e00-\u9fff]{2}", target_blob[i : i + 2])}
        for kw in kws:
            kw_bgs = {kw[i : i + 2] for i in range(len(kw) - 1) if re.match(r"[\u4e00-\u9fff]{2}", kw[i : i + 2])}
            if kw_bgs & target_bigrams:
                kw_relevant_total += 1
        for val in st_l + co_l + ma_l + fn_l:
            attr_pref_val_total += 1
            vl = val.lower()
            if vl in target_blob or any(vl[i : i + 2] in target_bigrams for i in range(max(0, len(vl) - 1))):
                attr_pref_val_relevant += 1
        for tg in tags:
            tag_total += 1
            tl = tg.lower()
            if tl in target_blob or any(tl[i : i + 2] in target_bigrams for i in range(max(0, len(tl) - 1))):
                tag_relevant += 1

        # Unified Option cue analysis
        item_opt_res = []
        item_persona_opt = False
        item_all_simple = bool(goal_opts)
        item_underspec = False
        for opt in goal_opts:
            opt_total += 1
            ores = analyze_option_cues_unified(opt, full_inst, simple_inst, persona, cust)
            item_opt_res.append(ores)
            opt_primary_cue_cnt[ores["primary_cue"]] += 1
            opt_alloc_role_cnt[ores["allocation_role"]] += 1
            opt_by_sem_type[ores["semantic_type"]][ores["primary_cue"]] += 1
            opt_by_sem_type_alloc[ores["semantic_type"]][ores["allocation_role"]] += 1
            for slot in ("in_simple", "in_size", "in_kw", "in_attr", "in_brand", "in_tags", "in_demo", "in_any_persona"):
                if ores[slot]:
                    opt_slot_hits[slot] += 1
            if ores["in_orig"]:
                opt_in_orig_cnt += 1
            if ores["added_beyond_orig"]:
                opt_added_beyond_orig_cnt += 1
                if ores["in_simple"]:
                    opt_added_in_simple_cnt += 1
                else:
                    opt_added_in_persona_only_cnt += 1
            if ores["single_valid_group"]:
                opt_single_valid_total += 1
                if ores["in_simple"]:
                    opt_single_valid_in_simple_cnt += 1
                elif ores["in_any_persona"]:
                    opt_single_valid_in_persona_cnt += 1
                else:
                    opt_single_valid_unmentioned_cnt += 1
            if ores["allocation_role"] == "exclusive_in_persona":
                item_persona_opt = True
            if not ores["in_simple"]:
                item_all_simple = False
            if ores["primary_cue"] == "truly_underspecified":
                item_underspec = True

        # Unified Attribute cue analysis
        item_persona_attr = False
        for attr in goal_attrs:
            attr_total += 1
            ares = analyze_attribute_cue_unified(attr, full_inst, simple_inst, persona)
            attr_alloc_role_cnt[ares["allocation_role"]] += 1
            if ares["in_orig"]:
                attr_in_orig_cnt += 1
            for slot in ("in_simple", "in_persona", "in_kw", "in_attr", "in_tags", "in_brand"):
                if ares.get(slot):
                    attr_slot_hits[slot] += 1
            if ares["allocation_role"] == "exclusive_in_persona":
                item_persona_attr = True

        if item_persona_opt:
            task_persona_carries_opt += 1
        if item_persona_attr:
            task_persona_carries_attr += 1
        if item_persona_opt or item_persona_attr:
            task_persona_carries_either += 1
        if item_all_simple:
            task_all_opts_in_simple += 1
        if item_underspec:
            task_has_underspecified_opt += 1

        per_item_brief.append({
            "task_id": tid,
            "domain_zh": domain,
            "category": cat,
            "n_goal_opts": len(goal_opts),
            "n_goal_attrs": len(goal_attrs),
            "orig_len": len(full_inst),
            "simple_len": len(simple_inst),
            "compression_ratio": round(ratio, 3),
            "n_keywords": len(kws),
            "max_kw_len": max((len(k) for k in kws), default=0),
            "has_sku_copy_kw": item_has_sku_copy,
            "opt_primary_cues": [o["primary_cue"] for o in item_opt_res],
            "opt_alloc_roles": [o["allocation_role"] for o in item_opt_res],
            "any_added_beyond_orig": any(o["added_beyond_orig"] for o in item_opt_res),
            "any_underspecified": item_underspec,
            "v1_clean": qual["v1_structurally_clean"],
            "quality_flags": qual["quality_flags"],
            "budget_orig_status": b_orig["status"],
            "budget_simple_status": b_simp["status"],
        })

    # Compute grouped option cue rates cleanly
    opt_persona_exclusive_rate = _pct(opt_alloc_role_cnt["exclusive_in_persona"], opt_total)
    opt_simple_exclusive_rate = _pct(opt_alloc_role_cnt["exclusive_in_instruction_simple"], opt_total)
    opt_redundant_rate = _pct(opt_alloc_role_cnt["redundant_in_both_simple_and_persona"], opt_total)
    opt_any_persona_primary_rate = _pct(
        sum(v for k, v in opt_primary_cue_cnt.items() if k.startswith("implicit_in_persona_")),
        opt_total,
    )

    return {
        "name": name,
        "count": n,
        "A_task_structure": {
            "domain_dist": dict(sorted(domain_cnt.items())),
            "domain_pct": {k: _pct(v, n) for k, v in sorted(domain_cnt.items())},
            "unique_categories": len(cat_cnt),
            "top_10_categories": cat_cnt.most_common(10),
            "n_goal_opts_dist": dict(sorted(n_opts_cnt.items())),
            "multi_opt_count": sum(v for k, v in n_opts_cnt.items() if k >= 2),
            "multi_opt_pct": _pct(sum(v for k, v in n_opts_cnt.items() if k >= 2), n),
            "n_opt_groups_dist": dict(sorted(n_groups_cnt.items())),
            "n_goal_attrs_dist": dict(sorted(n_attrs_cnt.items())),
            "single_val_group_count": single_val_group_cnt,
            "single_val_group_pct": _pct(single_val_group_cnt, n),
            "opt_exceeds_budget_count": opt_exceeds_budget_cnt,
            "opt_exceeds_budget_pct": _pct(opt_exceeds_budget_cnt, n),
            "price_mid_quantiles": _quantiles(price_mids),
            "v1_structurally_clean_count": clean_cnt,
            "v1_structurally_clean_pct": _pct(clean_cnt, n),
            "quality_flags": dict(sorted(quality_flag_cnt.items())),
            "budget_orig_status": dict(sorted(budget_orig_status.items())),
            "budget_simple_status": dict(sorted(budget_simple_status.items())),
            "budget_preserved_rate_when_orig_present_pct": _pct(budget_preserved_when_orig_present, orig_has_budget_cnt),
        },
        "B_information_allocation_unified": {
            "total_goal_options": opt_total,
            "option_primary_cue_counts": dict(sorted(opt_primary_cue_cnt.items())),
            "option_primary_cue_pct": {k: _pct(v, opt_total) for k, v in sorted(opt_primary_cue_cnt.items())},
            "option_primary_implicit_persona_total_pct": opt_any_persona_primary_rate,
            "option_allocation_role_counts": dict(sorted(opt_alloc_role_cnt.items())),
            "option_allocation_role_pct": {k: _pct(v, opt_total) for k, v in sorted(opt_alloc_role_cnt.items())},
            "option_exclusive_persona_pct": opt_persona_exclusive_rate,
            "option_exclusive_simple_pct": opt_simple_exclusive_rate,
            "option_redundant_both_pct": opt_redundant_rate,
            "option_slot_hit_pct": {k: _pct(v, opt_total) for k, v in sorted(opt_slot_hits.items())},
            "option_in_orig_pct": _pct(opt_in_orig_cnt, opt_total),
            "option_added_beyond_orig_count": opt_added_beyond_orig_cnt,
            "option_added_beyond_orig_pct": _pct(opt_added_beyond_orig_cnt, opt_total),
            "option_added_beyond_orig_in_simple_count": opt_added_in_simple_cnt,
            "option_added_beyond_orig_in_persona_only_count": opt_added_in_persona_only_cnt,
            "single_valid_option_handling": {
                "total": opt_single_valid_total,
                "in_simple_pct": _pct(opt_single_valid_in_simple_cnt, opt_single_valid_total),
                "in_persona_only_pct": _pct(opt_single_valid_in_persona_cnt, opt_single_valid_total),
                "unmentioned_pct": _pct(opt_single_valid_unmentioned_cnt, opt_single_valid_total),
            },
            "option_by_semantic_type_alloc_pct": {
                stype: {
                    "count": sum(cnts.values()),
                    **{role: _pct(v, sum(cnts.values())) for role, v in sorted(cnts.items())},
                }
                for stype, cnts in sorted(opt_by_sem_type_alloc.items())
            },
            "total_goal_attributes": attr_total,
            "attr_in_orig_pct": _pct(attr_in_orig_cnt, attr_total),
            "attr_allocation_role_counts": dict(sorted(attr_alloc_role_cnt.items())),
            "attr_allocation_role_pct": {k: _pct(v, attr_total) for k, v in sorted(attr_alloc_role_cnt.items())},
            "attr_slot_hit_pct": {k: _pct(v, attr_total) for k, v in sorted(attr_slot_hits.items())},
            "task_level_necessity": {
                "persona_carries_exclusive_opt_pct": _pct(task_persona_carries_opt, n),
                "persona_carries_exclusive_attr_pct": _pct(task_persona_carries_attr, n),
                "persona_carries_either_pct": _pct(task_persona_carries_either, n),
                "all_opts_already_in_simple_pct": _pct(task_all_opts_in_simple, n),
                "any_opt_underspecified_pct": _pct(task_has_underspecified_opt, n),
            },
        },
        "C_style_and_density": {
            "orig_instruction_len": _quantiles(orig_lens),
            "simple_instruction_len": _quantiles(simple_lens),
            "compression_ratio": _quantiles(comp_ratios),
            "compression_gt_072_pct": _pct(task_ratio_gt_072, n),
            "compression_gt_085_pct": _pct(task_ratio_gt_085, n),
            "compression_ge_100_pct": _pct(task_ratio_ge_100, n),
            "identical_inst_count": task_identical_inst,
            "rendered_policy_input_chars": _quantiles(policy_chars),
            "policy_render_ok_pct": _pct(render_ok_cnt, n),
            "search_keywords": {
                "count_per_task": _quantiles(kw_counts),
                "char_len_per_kw": _quantiles(kw_lens),
                "kw_gt14_of_all_kws_pct": _pct(kw_gt14_total, kw_total_count),
                "tasks_with_any_kw_gt14_pct": _pct(kw_gt14_items, n),
                "tasks_with_sku_verbatim_9plus_in_kw_pct": _pct(kw_sku_copy9_items, n),
                "kw_lexically_relevant_to_target_pct": _pct(kw_relevant_total, kw_total_count),
            },
            "user_tags": {
                "count_per_task": _quantiles(tag_counts),
                "tag_lexically_relevant_to_target_pct": _pct(tag_relevant, tag_total),
            },
            "brand_pref": {
                "count_per_task": _quantiles(brand_counts),
                "preference_level_dist": dict(sorted(brand_level_cnt.items())),
            },
            "cat_pref_count_per_task": _quantiles(cat_pref_counts),
            "attr_pref_counts": {
                "style": _quantiles(style_counts),
                "color": _quantiles(color_counts),
                "material": _quantiles(material_counts),
                "function": _quantiles(func_counts),
                "color_empty_tasks_pct": _pct(sum(1 for c in color_counts if c == 0), n),
                "size_pref_nonempty_tasks_pct": _pct(size_nonempty_items, n),
                "attr_pref_values_relevant_to_target_pct": _pct(attr_pref_val_relevant, attr_pref_val_total),
            },
            "schema_defects": {
                "has_user_id_field_pct": _pct(has_uid_cnt, n),
                "tx_misnested_in_behavior_count": tx_misnested_cnt,
                "trailing_comma_artifact_tasks_count": trailing_comma_cnt,
                "extra_nonstandard_top_keys": dict(extra_top_keys_cnt),
            },
        },
        "_per_item_brief": per_item_brief,
    }


# ---------------------------------------------------------------------------
# D. Local CPU Lucene Retrieval Difficulty (Blind Fixed vs Hindsight Best)
# ---------------------------------------------------------------------------

def _clean_inst_query(inst_simple: str) -> str:
    s = re.sub(
        r"(帮我找一下|帮我找一款|帮我找一个|帮我找|想买一款|想买个|想买|请帮我找|麻烦帮我推荐|推荐一款|求安利一款|求推荐|有没有|预算[^\s，。！？,]+|价格[^\s，。！？,]+|左右|以内|以下|以上|吗|呢|吧)",
        " ",
        str(inst_simple or ""),
    )
    s = re.sub(r"[，。！？、,.!?；;：:（）()【】\[\]\"'“”]", " ", s)
    return " ".join(s.split())


def run_retrieval_study_cpu(
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    catalog_runtime: Path,
    search_root: Path,
    upstream_root: Path,
) -> dict[str, Any]:
    """Run unified Lucene BM25 retrieval difficulty study across multiple task groups."""
    os.environ["SHOPSIM_SEARCH_ROOT"] = str(search_root)
    os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx512m -XX:MaxDirectMemorySize=256m")
    sys.path[:0] = [str(upstream_root / "shop_env"), str(upstream_root / "shop_env/shop_env")]

    import web_agent_site.engine.engine as engine_module
    import web_agent_site.envs.web_agent_text_env as env_module

    t0 = time.monotonic()
    # Initialize server once cleanly using any existing item
    orig_get_goals = env_module.get_goals
    first_group = next(iter(groups.values()))
    first_id = str(first_group[0]["asin"])

    def init_goal(products, prices, if_persona=False):
        sel = [p for p in products if str(p.get("asin")) == first_id]
        if not sel:
            sel = products[:1]
        tid0 = str(sel[0]["asin"])
        return orig_get_goals(sel, {tid0: prices[tid0]}, if_persona=False)

    env_module.get_goals = init_goal
    try:
        init_env = env_module.WebAgentTextEnv(
            observation_mode="text",
            file_path=str(catalog_runtime),
            if_persona=False,
        )
    finally:
        env_module.get_goals = orig_get_goals
    server = init_env.server
    init_env.close()
    boot_s = round(time.monotonic() - t0, 2)

    query_cache: dict[str, list[str]] = {}

    def bm25_rank(query: str, target_asin: str) -> int | None:
        q = str(query or "").strip()
        if not q:
            return None
        if q not in query_cache:
            prods = engine_module.get_top_n_product_from_keywords(
                q,
                server.search_engine,
                server.all_products,
                server.product_item_dict,
                server.product_prices,
            )
            query_cache[q] = [str(p.get("asin")) for p in prods]
        try:
            return query_cache[q].index(target_asin) + 1
        except ValueError:
            return None

    def summarize_ranks(ranks: Sequence[int | None], total: int) -> dict[str, Any]:
        found = [r for r in ranks if r is not None]
        return {
            "n": total,
            "hit_at_1_pct": _pct(sum(1 for r in found if r <= 1), total),
            "hit_at_3_pct": _pct(sum(1 for r in found if r <= 3), total),
            "hit_at_5_pct": _pct(sum(1 for r in found if r <= 5), total),
            "hit_at_10_pct": _pct(sum(1 for r in found if r <= 10), total),
            "hit_at_20_pct": _pct(sum(1 for r in found if r <= 20), total),
            "hit_at_50_pct": _pct(sum(1 for r in found if r <= 50), total),
            "recalled_top150_pct": _pct(len(found), total),
            "mrr": round(sum(1.0 / r for r in found) / max(1, total), 4),
            "median_rank_when_found": round(statistics.median(found), 1) if found else None,
        }

    group_reports: dict[str, Any] = {}
    for gname, gitems in groups.items():
        t_g = time.monotonic()
        r_s1_inst: list[int | None] = []
        r_s2_kw0: list[int | None] = []
        r_s3_merged: list[int | None] = []
        r_s4_fixed3: list[int | None] = []
        r_s5_hindsight_best: list[int | None] = []
        queries_per_task: list[int] = []
        per_task_rows: list[dict[str, Any]] = []

        for idx_it, it in enumerate(gitems, 1):
            tid = str(it["asin"])
            ins = (it.get("instructions") or [{}])[0]
            simple_inst = str(ins.get("instruction_simple") or "")
            blocks = _get_persona_blocks(it.get("user_persona"))
            kws = blocks.get("keywords") or []

            q_inst = _clean_inst_query(simple_inst)
            q_kw0 = kws[0] if kws else ""
            q_merged = f"{q_inst} {q_kw0}".strip()

            # Ordered fixed visible query sequence: inst_simple -> kw0 -> kw1 -> kw2
            ordered_vis: list[str] = []
            for q in [q_inst, *kws[:3]]:
                if q and q not in ordered_vis:
                    ordered_vis.append(q)
            queries_per_task.append(len(ordered_vis))

            rk_inst = bm25_rank(q_inst, tid)
            rk_kw0 = bm25_rank(q_kw0, tid) if q_kw0 else None
            rk_merged = bm25_rank(q_merged, tid)
            all_vis_ranks = [bm25_rank(q, tid) for q in ordered_vis]
            first3_valid = [r for r in all_vis_ranks[:3] if r is not None]
            all_valid = [r for r in all_vis_ranks if r is not None]

            rk_fixed3 = min(first3_valid) if first3_valid else None
            rk_best = min(all_valid) if all_valid else None

            r_s1_inst.append(rk_inst)
            r_s2_kw0.append(rk_kw0)
            r_s3_merged.append(rk_merged)
            r_s4_fixed3.append(rk_fixed3)
            r_s5_hindsight_best.append(rk_best)

            per_task_rows.append({
                "task_id": tid,
                "domain_zh": it.get("domain_zh"),
                "q_inst": q_inst,
                "q_kw0": q_kw0,
                "n_visible_queries": len(ordered_vis),
                "rank_S1_inst_only": rk_inst,
                "rank_S2_kw0_only": rk_kw0,
                "rank_S3_inst_plus_kw0": rk_merged,
                "rank_S4_fixed_first3_cumulative": rk_fixed3,
                "rank_S5_hindsight_best_visible": rk_best,
            })
            if idx_it % 500 == 0 or idx_it == len(gitems):
                print(f"  [Lucene {gname}] {idx_it}/{len(gitems)} ({time.monotonic()-t_g:.1f}s)", flush=True)

        total = len(gitems)
        group_reports[gname] = {
            "count": total,
            "avg_visible_queries_tested": round(sum(queries_per_task) / max(1, total), 2),
            "S1_blind_inst_simple_only": summarize_ranks(r_s1_inst, total),
            "S2_blind_first_persona_kw_only": summarize_ranks(r_s2_kw0, total),
            "S3_blind_inst_plus_kw0_merged": summarize_ranks(r_s3_merged, total),
            "S4_blind_fixed_3query_cumulative": summarize_ranks(r_s4_fixed3, total),
            "S5_hindsight_best_visible_query": summarize_ranks(r_s5_hindsight_best, total),
            "per_task": per_task_rows,
        }

    return {
        "protocol": "Real CPU ShopSimulator Lucene BM25 (Top-150 index lookup, identical engine & query cleaner)",
        "boot_time_s": boot_s,
        "total_time_s": round(time.monotonic() - t0, 2),
        "groups": group_reports,
    }


# ---------------------------------------------------------------------------
# E. Stratified Case Export (Excluding Hard-Slice-100)
# ---------------------------------------------------------------------------

def export_qualitative_cases(
    train_sp_items: Sequence[Mapping[str, Any]],
    hard_slice_ids: set[str],
    brief_by_id: Mapping[str, Mapping[str, Any]],
    *,
    seed: int = 20261208,
) -> dict[str, list[dict[str, Any]]]:
    """Export stratified official TRAIN-SP cases (excluding Hard-Slice-100) for qualitative study."""
    rng = random.Random(seed)
    eligible = [it for it in train_sp_items if str(it["asin"]) not in hard_slice_ids]

    def pack(it: Mapping[str, Any], tag: str) -> dict[str, Any]:
        tid = str(it["asin"])
        ins = (it.get("instructions") or [{}])[0]
        blocks = _get_persona_blocks(it.get("user_persona"))
        b = brief_by_id[tid]
        return {
            "case_tag": tag,
            "task_id": tid,
            "domain_zh": it.get("domain_zh"),
            "category": it.get("category"),
            "title": it.get("title"),
            "pricing": it.get("pricing"),
            "original_instruction": ins.get("instruction"),
            "instruction_simple": ins.get("instruction_simple"),
            "goal_attributes": ins.get("attributes") or [],
            "goal_options": extract_goal_options(ins),
            "compression_ratio": b["compression_ratio"],
            "opt_alloc_roles": b["opt_alloc_roles"],
            "keywords": blocks.get("keywords"),
            "size_pref": blocks.get("size_pref"),
            "brand_pref": blocks.get("brand_pref"),
            "attr_pref_no_size": blocks.get("attr_pref_no_size"),
            "demographics": blocks.get("demographics"),
            "tags": blocks.get("tags"),
            "quality_flags": b["quality_flags"],
        }

    # 1. Clean high-quality candidates across all 9 domains (for few-shot selection)
    clean_good = [
        it for it in eligible
        if brief_by_id[str(it["asin"])]["v1_clean"]
        and not brief_by_id[str(it["asin"])]["any_underspecified"]
        and not brief_by_id[str(it["asin"])]["any_added_beyond_orig"]
        and 0.25 <= brief_by_id[str(it["asin"])]["compression_ratio"] <= 0.72
        and "exclusive_in_persona" in brief_by_id[str(it["asin"])]["opt_alloc_roles"]
    ]
    rng.shuffle(clean_good)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in clean_good:
        dom = str(it.get("domain_zh") or "")
        if len(by_dom[dom]) < 3:
            by_dom[dom].append(pack(it, "clean_natural_split"))

    # 2. Official added-spec-beyond-original cases
    added_spec = [
        it for it in eligible
        if brief_by_id[str(it["asin"])]["v1_clean"]
        and brief_by_id[str(it["asin"])]["any_added_beyond_orig"]
    ]
    rng.shuffle(added_spec)

    # 3. Official reverse-lengthening or near-duplicate instruction_simple (ratio >= 0.90)
    high_ratio = [
        it for it in eligible
        if brief_by_id[str(it["asin"])]["v1_clean"]
        and brief_by_id[str(it["asin"])]["compression_ratio"] >= 0.90
    ]
    rng.shuffle(high_ratio)

    # 4. Official long search keywords (> 16 chars)
    long_kw = [
        it for it in eligible
        if brief_by_id[str(it["asin"])]["v1_clean"]
        and brief_by_id[str(it["asin"])]["max_kw_len"] >= 16
    ]
    rng.shuffle(long_kw)

    # 5. Official truly underspecified cases
    underspec = [
        it for it in eligible
        if brief_by_id[str(it["asin"])]["v1_clean"]
        and brief_by_id[str(it["asin"])]["any_underspecified"]
    ]
    rng.shuffle(underspec)

    return {
        "clean_natural_split_by_domain": [c for dom in sorted(by_dom) for c in by_dom[dom]],
        "official_added_spec_beyond_orig": [pack(it, "added_spec_beyond_orig") for it in added_spec[:15]],
        "official_high_ratio_or_reverse_len": [pack(it, "high_ratio") for it in high_ratio[:10]],
        "official_long_search_keywords": [pack(it, "long_kw") for it in long_kw[:10]],
        "official_underspecified": [pack(it, "underspecified") for it in underspec[:10]],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz",
    )
    parser.add_argument(
        "--catalog-runtime",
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
        "--manifest-dir",
        type=Path,
        default=WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/task-manifests",
    )
    parser.add_argument(
        "--train-exposure-csv",
        type=Path,
        default=PROJECT_ROOT / "experiments/results/phase2_preliminary/tables/01_train_3323_exposure_matrix.csv",
    )
    parser.add_argument(
        "--pilot-jsonl",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/pilot_30/pilot_30_tasks.jsonl",
    )
    parser.add_argument(
        "--hard-slice-json",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/governance/hard_slice_100_candidates.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments/phase2/stage0b_profile",
    )
    parser.add_argument("--retrieval-sample-n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args(argv)

    with gzip.open(args.catalog, "rt", encoding="utf-8") as fh:
        catalog_items = json.load(fh)
    by_asin = {str(it["asin"]): it for it in catalog_items}

    train_sp_ids = set(load_manifest_ids(args.manifest_dir / "train_single_persona.json"))
    exposure = load_exposure_matrix_csv(args.train_exposure_csv)
    hard_slice_ids = set(load_manifest_ids(args.hard_slice_json))

    train_sp_all = [by_asin[tid] for tid in sorted(train_sp_ids) if tid in by_asin]
    frozen_sft = [it for it in train_sp_all if exposure.get(str(it["asin"]), {}).get("in_frozen_sft")]
    unfrozen_all = [it for it in train_sp_all if not exposure.get(str(it["asin"]), {}).get("in_frozen_sft")]
    unfrozen_tf = [it for it in unfrozen_all if exposure.get(str(it["asin"]), {}).get("sft_pool") == "teacher_failed_598"]

    # Build catalog-compatible items for Pilot-30
    pilot_items: list[dict[str, Any]] = []
    for line in args.pilot_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        src = dict(by_asin[str(rec["task_id"])])
        ins0 = dict(src["instructions"][0])
        ins0["instruction_simple"] = rec["instruction_simple"]
        src["instructions"] = [ins0]
        src["user_persona"] = rec["user_persona"]
        pilot_items.append(src)

    print(f"Loaded TRAIN-SP={len(train_sp_all)}, FrozenSFT={len(frozen_sft)}, Unfrozen={len(unfrozen_all)}, Pilot30={len(pilot_items)}", flush=True)

    prof_train_all = profile_task_collection("official_TRAIN_SP_3323", train_sp_all)
    prof_frozen = profile_task_collection("official_Frozen_SFT_2659", frozen_sft)
    prof_unfrozen = profile_task_collection("official_Unfrozen_664", unfrozen_all)
    prof_unfrozen_tf = profile_task_collection("official_Teacher_Failed_598", unfrozen_tf)
    prof_pilot30 = profile_task_collection("stage0a_Pilot_30", pilot_items)

    brief_by_id = {r["task_id"]: r for r in prof_train_all["_per_item_brief"]}

    # Retrieval study: if retrieval_sample_n <= 0, run FULL TRAIN-SP (3,323) with zero sampling error!
    if args.retrieval_sample_n <= 0:
        sample_train_sp = list(train_sp_all)
        sample_frozen = list(frozen_sft)
        sample_unfrozen = list(unfrozen_all)
        sample_tf = list(unfrozen_tf)
    else:
        rng = random.Random(args.seed)
        by_stratum: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
        for it in train_sp_all:
            is_f = bool(exposure.get(str(it["asin"]), {}).get("in_frozen_sft"))
            by_stratum[(str(it.get("domain_zh") or ""), is_f)].append(it)
        sample_train_sp = []
        sample_frozen = []
        sample_unfrozen = []
        for (dom, is_f), bucket in sorted(by_stratum.items()):
            k = max(1, round(args.retrieval_sample_n * len(bucket) / len(train_sp_all)))
            bucket_copy = list(bucket)
            rng.shuffle(bucket_copy)
            chosen = bucket_copy[:k]
            sample_train_sp.extend(chosen)
            if is_f:
                sample_frozen.extend(chosen)
            else:
                sample_unfrozen.extend(chosen)
        sample_tf = [it for it in sample_unfrozen if exposure.get(str(it["asin"]), {}).get("sft_pool") == "teacher_failed_598"]

    print(f"Running CPU Lucene retrieval study on TRAIN-SP={len(sample_train_sp)} (frozen={len(sample_frozen)}, unfrozen={len(sample_unfrozen)}, tf={len(sample_tf)}) + Pilot-30={len(pilot_items)}...", flush=True)
    retrieval_study = run_retrieval_study_cpu(
        {
            "official_TRAIN_SP_3323" if args.retrieval_sample_n <= 0 else "official_TRAIN_SP_stratified_sample": sample_train_sp,
            "official_Frozen_SFT_2659" if args.retrieval_sample_n <= 0 else "official_Frozen_SFT_subsample": sample_frozen,
            "official_Unfrozen_664" if args.retrieval_sample_n <= 0 else "official_Unfrozen_subsample": sample_unfrozen,
            "official_Teacher_Failed_598" if args.retrieval_sample_n <= 0 else "official_Teacher_Failed_subsample": sample_tf,
            "stage0a_Pilot_30": pilot_items,
        },
        catalog_runtime=args.catalog_runtime,
        search_root=args.search_root,
        upstream_root=args.upstream_root,
    )

    qual_cases = export_qualitative_cases(train_sp_all, hard_slice_ids, brief_by_id, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    def strip_private(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    profile_summary = {
        "schema_version": "phase2-train-sp-profile-v1",
        "seed": args.seed,
        "scope_note": "Aggregate statistics cover official TRAIN-SP (3,323) and Pilot-30 (30). Item-level case exports strictly exclude Hard-Slice-100, TEST-1343, Fixed-128, and Fresh Holdout.",
        "cohorts": {
            "official_TRAIN_SP_3323": strip_private(prof_train_all),
            "official_Frozen_SFT_2659": strip_private(prof_frozen),
            "official_Unfrozen_664": strip_private(prof_unfrozen),
            "official_Teacher_Failed_598": strip_private(prof_unfrozen_tf),
            "stage0a_Pilot_30": strip_private(prof_pilot30),
        },
        "retrieval_study_summary": {
            "protocol": retrieval_study["protocol"],
            "boot_time_s": retrieval_study["boot_time_s"],
            "total_time_s": retrieval_study["total_time_s"],
            "groups": {
                g: {k: v for k, v in rep.items() if k != "per_task"}
                for g, rep in retrieval_study["groups"].items()
            },
        },
    }
    (args.out_dir / "official_train_sp_profile.json").write_text(
        json.dumps(profile_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "retrieval_study_details.json").write_text(
        json.dumps(retrieval_study, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "qualitative_cases_excl_hardslice.json").write_text(
        json.dumps(qual_cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Also save compact CSV comparison table across cohorts
    csv_path = args.out_dir / "cohort_comparison_table.csv"
    rows = []
    for cname, cdata in profile_summary["cohorts"].items():
        A = cdata["A_task_structure"]
        B = cdata["B_information_allocation_unified"]
        C = cdata["C_style_and_density"]
        rows.append({
            "cohort": cname,
            "n_tasks": cdata["count"],
            "multi_opt_pct": A["multi_opt_pct"],
            "single_val_group_pct": A["single_val_group_pct"],
            "opt_exceeds_budget_pct": A["opt_exceeds_budget_pct"],
            "v1_clean_pct": A["v1_structurally_clean_pct"],
            "opt_exclusive_simple_pct": B["option_exclusive_simple_pct"],
            "opt_redundant_both_pct": B["option_redundant_both_pct"],
            "opt_exclusive_persona_pct": B["option_exclusive_persona_pct"],
            "opt_primary_implicit_persona_pct": B["option_primary_implicit_persona_total_pct"],
            "opt_added_beyond_orig_pct": B["option_added_beyond_orig_pct"],
            "task_any_underspec_pct": B["task_level_necessity"]["any_opt_underspecified_pct"],
            "task_persona_carries_either_pct": B["task_level_necessity"]["persona_carries_either_pct"],
            "orig_len_mean": C["orig_instruction_len"]["mean"],
            "simple_len_mean": C["simple_instruction_len"]["mean"],
            "comp_ratio_mean": C["compression_ratio"]["mean"],
            "comp_ratio_median": C["compression_ratio"]["median"],
            "comp_gt_085_pct": C["compression_gt_085_pct"],
            "kw_count_mean": C["search_keywords"]["count_per_task"]["mean"],
            "kw_len_mean": C["search_keywords"]["char_len_per_kw"]["mean"],
            "kw_len_p90": C["search_keywords"]["char_len_per_kw"]["p90"],
            "tasks_kw_gt14_pct": C["search_keywords"]["tasks_with_any_kw_gt14_pct"],
            "tasks_kw_sku9_pct": C["search_keywords"]["tasks_with_sku_verbatim_9plus_in_kw_pct"],
            "tags_count_mean": C["user_tags"]["count_per_task"]["mean"],
            "policy_chars_mean": C["rendered_policy_input_chars"]["mean"],
        })
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Profile written to", args.out_dir)
    print(json.dumps(profile_summary["retrieval_study_summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
