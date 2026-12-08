"""Phase II `single -> single_persona` task assembly, GT protection, and automated validation.

Design principles (Stage 0A):
- Ground truth (`asin`, `category`, `attributes`, `instruction_options`, `pricing`, original
  `instruction`, `customization_options`) is preserved byte-for-byte and cryptographically verified.
- Semantic generation (splitting `instruction` -> `instruction_simple` + semantic persona fields)
  is performed by the subscription Agent; deterministic scaffolding assembles the full 9-block
  `user_persona` with zero `"用户ID"` leakage and clean schema nesting.
- Validation inspects the *actual rendered policy input* (`rollout.prompt.build_initial_messages`
  + `sanitize_persona` + `assert_no_evaluator_leakage`), not just raw JSON.
- Environment solvability (real CPU `WebAgentTextEnv` + Lucene oracle path) is recorded separately
  from semantic solvability (independent Agent semantic review).
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from typing import Any, Mapping, Sequence

from data.task_governance import (
    classify_goal_option_cue,
    extract_core_tokens,
    extract_goal_options,
    parse_budget_diagnostic,
    parse_budget_from_instruction,
)
from rollout.prompt import (
    PolicyContext,
    UPSTREAM_PERSONA_PROMPT,
    assert_no_evaluator_leakage,
    build_initial_messages,
    prompt_hash,
    sanitize_persona,
)
from rollout.protocol import build_reset_policy_observation


SYNTHESIS_SCHEMA_VERSION = "phase2-sp-synthesis-v2"

REQUIRED_PERSONA_TOP_KEYS = (
    "注册时间",
    "注册渠道",
    "地区信息",
    "人口属性",
    "行为特征",
    "交易特征",
    "兴趣偏好",
    "用户标签",
    "最后更新时间",
)

FORBIDDEN_PERSONA_KEYS = {
    "用户ID", "用户id", "用户编号", "用户标识", "账号ID", "账号id",
    "user_id", "userid", "userId", "account_id", "customer_id", "session_id",
    "$schema", "__reasoning__", "asin", "target_asin", "goal", "goal_options",
    "instruction_options", "price_upper", "reward",
}

_REGIONS = (
    ("浙江省", "杭州市", "西湖区"),
    ("广东省", "深圳市", "南山区"),
    ("江苏省", "苏州市", "工业园区"),
    ("上海市", "上海市", "徐汇区"),
    ("北京市", "北京市", "海淀区"),
    ("四川省", "成都市", "武侯区"),
    ("湖北省", "武汉市", "洪山区"),
    ("福建省", "厦门市", "思明区"),
    ("山东省", "青岛市", "市南区"),
    ("陕西省", "西安市", "雁塔区"),
)

_AGRI_INDUSTRIAL_REGIONS = (
    ("广东省", "佛山市", "顺德区"),
    ("山东省", "潍坊市", "寿光市"),
    ("浙江省", "嘉兴市", "海宁市"),
    ("江苏省", "南通市", "如皋市"),
    ("广东省", "湛江市", "麻章区"),
    ("山东省", "临沂市", "兰山区"),
)

_CHANNELS = ("App", "小程序", "App", "网页端")
_DEVICES = ("iOS手机", "安卓手机", "iOS手机", "安卓手机")
_PAYMENTS = ("支付宝", "微信支付")
_ACTIVE_WINDOWS = (
    [9, 10, 12, 20, 21],
    [12, 13, 21, 22, 23],
    [19, 20, 21, 22],
    [10, 11, 15, 20, 21],
    [8, 12, 18, 21, 22],
)


def ground_truth_fingerprint(item: Mapping[str, Any]) -> str:
    """SHA-256 over immutable ground-truth fields of a Catalog-Fine item."""
    ins = (item.get("instructions") or [{}])[0]
    canonical = {
        "asin": str(item.get("asin") or ""),
        "tag": str(item.get("tag") or ""),
        "domain_zh": str(item.get("domain_zh") or ""),
        "category": str(item.get("category") or ""),
        "title": str(item.get("title") or ""),
        "shop_name": str(item.get("shop_name") or ""),
        "pricing": item.get("pricing"),
        "attribute": item.get("attribute") or [],
        "customization_options": item.get("customization_options") or {},
        "instruction": ins.get("instruction") or "",
        "goal_attributes": ins.get("attributes") or [],
        "goal_options": ins.get("instruction_options") or [],
    }
    blob = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _infer_price_scale(item: Mapping[str, Any]) -> tuple[float, float]:
    pricing = item.get("pricing") or []
    nums: list[float] = []
    if isinstance(pricing, Sequence) and not isinstance(pricing, (str, bytes)):
        for p in pricing:
            try:
                val = float(p)
                if val > 0:
                    nums.append(val)
            except (TypeError, ValueError):
                pass
    ins = (item.get("instructions") or [{}])[0]
    budget = parse_budget_from_instruction(str(ins.get("instruction") or ""))
    if budget is not None:
        nums.append(budget)
    if not nums:
        return 50.0, 200.0
    lo, hi = min(nums), max(nums)
    return max(1.0, lo), max(lo + 10.0, hi)


def assemble_persona(
    source_item: Mapping[str, Any],
    semantic_core: Mapping[str, Any],
) -> dict[str, Any]:
    """Deterministically assemble a clean 9-block official-schema persona around Agent semantic fields."""
    task_id = str(source_item["asin"])
    seed = int(hashlib.sha256(f"persona-v1:{task_id}".encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed)

    domain_zh = str(source_item.get("domain_zh") or "")
    region_pool = _AGRI_INDUSTRIAL_REGIONS if domain_zh == "生产材料农用品" else _REGIONS
    prov, city, dist = region_pool[rng.randrange(len(region_pool))]
    reg_override = semantic_core.get("地区信息")
    if isinstance(reg_override, Mapping) and reg_override.get("省份") and reg_override.get("城市"):
        prov = str(reg_override["省份"])
        city = str(reg_override["城市"])
        dist = str(reg_override.get("区县") or dist)
    reg_year = rng.choice((2020, 2021, 2022, 2023))
    reg_month = rng.randint(1, 12)
    reg_day = rng.randint(1, 28)
    upd_month = rng.randint(1, 11)
    upd_day = rng.randint(1, 28)

    lo_price, hi_price = _infer_price_scale(source_item)
    pref_price = semantic_core.get("价格区间")
    if isinstance(pref_price, Mapping) and "最小值" in pref_price and "最大值" in pref_price:
        p_min = int(round(float(pref_price["最小值"])))
        p_max = int(round(float(pref_price["最大值"])))
    else:
        p_min = max(1, int(round(lo_price * 0.6)))
        p_max = max(p_min + 20, int(round(hi_price * 1.4)))

    avg_order = round(max(15.0, min(5000.0, (p_min + p_max) / 2.0)), 1)
    orders_90d = rng.randint(4, 18)
    spend_30d = round(avg_order * max(1, orders_90d // 3), 1)

    size_in = semantic_core.get("尺码偏好") if isinstance(semantic_core.get("尺码偏好"), Mapping) else {}
    size_pref = {
        "鞋码": str(size_in.get("鞋码") or ""),
        "上衣": str(size_in.get("上衣") or ""),
        "裤子": str(size_in.get("裤子") or ""),
        "裙装": str(size_in.get("裙装") or ""),
        "内衣": str(size_in.get("内衣") or ""),
    }

    brand_prefs = []
    for bp in semantic_core.get("品牌偏好") or []:
        if isinstance(bp, Mapping) and bp.get("品牌名称"):
            brand_prefs.append({
                "品牌名称": str(bp["品牌名称"]),
                "偏好程度": str(bp.get("偏好程度") or "中"),
            })

    persona = {
        "注册时间": f"{reg_year:04d}-{reg_month:02d}-{reg_day:02d}T{rng.randint(8, 22):02d}:{rng.randint(0, 59):02d}:00Z",
        "注册渠道": _CHANNELS[rng.randrange(len(_CHANNELS))],
        "地区信息": {
            "省份": prov,
            "城市": city,
            "区县": dist,
            "时区": "UTC+8",
        },
        "人口属性": {
            "性别": str(semantic_core.get("性别") or "女"),
            "年龄段": str(semantic_core.get("年龄段") or "25-34"),
            "消费等级": str(semantic_core.get("消费等级") or "中"),
            "会员等级": str(semantic_core.get("会员等级") or "黄金会员"),
        },
        "行为特征": {
            "日均浏览时长": rng.choice((900, 1200, 1500, 1800, 2100)),
            "近7天访问次数": rng.randint(5, 16),
            "活跃时间段": list(_ACTIVE_WINDOWS[rng.randrange(len(_ACTIVE_WINDOWS))]),
            "常用设备": str(semantic_core.get("常用设备") or _DEVICES[rng.randrange(len(_DEVICES))]),
            "最近14天搜索关键词": [str(k).strip() for k in (semantic_core.get("最近14天搜索关键词") or []) if str(k).strip()],
            "最近14天收藏商品": [],
            "最近14天加购商品": [],
            "最近14天关注店铺": [],
        },
        "交易特征": {
            "近30天消费金额": spend_30d,
            "近90天订单数": orders_90d,
            "平均客单价": avg_order,
            "复购率": round(rng.uniform(0.35, 0.78), 2),
            "支付方式偏好": _PAYMENTS[rng.randrange(len(_PAYMENTS))],
            "优惠券使用率": round(rng.uniform(0.20, 0.75), 2),
            "是否促销敏感": bool(semantic_core.get("是否促销敏感", lo_price < 200)),
        },
        "兴趣偏好": {
            "类目偏好": dict(semantic_core.get("类目偏好") or {}),
            "品牌偏好": brand_prefs,
            "商品属性偏好": {
                "价格区间": {"最小值": p_min, "最大值": p_max},
                "风格": [str(x) for x in (semantic_core.get("风格") or []) if str(x).strip()],
                "颜色": [str(x) for x in (semantic_core.get("颜色") or []) if str(x).strip()],
                "材质": [str(x) for x in (semantic_core.get("材质") or []) if str(x).strip()],
                "功能": [str(x) for x in (semantic_core.get("功能") or []) if str(x).strip()],
                "尺码偏好": size_pref,
            },
        },
        "用户标签": [str(x).strip() for x in (semantic_core.get("用户标签") or []) if str(x).strip()],
        "最后更新时间": f"2025-{upd_month:02d}-{upd_day:02d}T09:15:00Z",
    }
    return persona


def build_synthesized_catalog_item(
    source_item: Mapping[str, Any],
    *,
    instruction_simple: str,
    persona: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach `instruction_simple` and `user_persona` to a deep copy without mutating any GT field."""
    out = copy.deepcopy(dict(source_item))
    out["instructions"][0]["instruction_simple"] = str(instruction_simple).strip()
    out["user_persona"] = copy.deepcopy(dict(persona))
    if ground_truth_fingerprint(out) != ground_truth_fingerprint(source_item):
        raise AssertionError("Ground truth fingerprint changed during synthesis assembly")
    return out


def render_policy_visible_input(
    instruction_simple: str,
    persona: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Render the exact initial messages a shopping Agent receives under single_persona protocol."""
    clean_persona = sanitize_persona(persona)
    context = PolicyContext(
        scenario="single_persona",
        system_prompt=UPSTREAM_PERSONA_PROMPT,
        source="phase2-synthesis-validator",
        source_hash=prompt_hash(UPSTREAM_PERSONA_PROMPT),
        persona=clean_persona,
    )
    obs = build_reset_policy_observation(
        instruction_simple,
        scenario="single_persona",
        instruction_simple=instruction_simple,
    )
    messages = build_initial_messages(context, obs)
    assert_no_evaluator_leakage(messages)
    return messages


def _find_forbidden_keys_recursive(obj: Any, prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            path = f"{prefix}.{ks}" if prefix else ks
            if ks in FORBIDDEN_PERSONA_KEYS or "用户id" in ks.lower():
                hits.append(path)
            hits.extend(_find_forbidden_keys_recursive(v, path))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            hits.extend(_find_forbidden_keys_recursive(v, f"{prefix}[{idx}]"))
    return hits


def _longest_unjustified_title_copy(
    title: str,
    policy_text: str,
    original_instruction: str,
    goal_options: Sequence[str],
    min_len: int = 12,
) -> str | None:
    """Detect verbatim >= min_len title substrings in policy text that were NOT in original instruction/options."""
    clean_title = re.sub(r"\s+", "", str(title or "")).lower()
    clean_policy = re.sub(r"\s+", "", str(policy_text or "")).lower()
    allowed_src = re.sub(
        r"\s+", "", f"{original_instruction} {' '.join(goal_options)}"
    ).lower()
    if len(clean_title) < min_len:
        return None
    best = ""
    for start in range(len(clean_title) - min_len + 1):
        sub = clean_title[start : start + min_len]
        if sub in clean_policy and sub not in allowed_src:
            # Extend to full match length
            end = start + min_len
            while end < len(clean_title) and clean_title[start : end + 1] in clean_policy:
                end += 1
            cand = clean_title[start:end]
            if len(cand) > len(best):
                best = cand
    return best or None


def _check_attribute_cue(attr: str, inst_simple: str, persona_text: str) -> str:
    """Classify where a ground-truth attribute appears: simple, persona, or paraphrased/missing."""
    a_low = attr.strip().lower()
    if not a_low:
        return "empty"
    if a_low in inst_simple.lower():
        return "in_instruction_simple"
    if a_low in persona_text.lower():
        return "in_persona_literal"
    toks = [t for t in extract_core_tokens(a_low) if len(t) >= 2 or any(c.isdigit() for c in t)]
    if any(t in inst_simple.lower() for t in toks):
        return "in_instruction_simple_token"
    if any(t in persona_text.lower() for t in toks):
        return "in_persona_token"
    return "paraphrased_or_missing"


def validate_synthesized_task(
    source_item: Mapping[str, Any],
    *,
    instruction_simple: str,
    persona: Mapping[str, Any],
    allowed_source_ids: set[str] | None = None,
    forbidden_source_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Run automated multi-gate validation on a converted `single -> single_persona` task."""
    errors: list[str] = []
    warnings: list[str] = []

    task_id = str(source_item["asin"])
    ins = (source_item.get("instructions") or [{}])[0]
    full_inst = str(ins.get("instruction") or "").strip()
    simple_inst = str(instruction_simple or "").strip()
    goal_opts = extract_goal_options(ins)
    goal_attrs = [str(a).strip() for a in (ins.get("attributes") or []) if str(a).strip()]
    cust = source_item.get("customization_options") or {}

    # Gate 1: Ground-truth preservation & 9-block persona schema
    assembled = build_synthesized_catalog_item(
        source_item, instruction_simple=simple_inst, persona=persona
    )
    gt_before = ground_truth_fingerprint(source_item)
    gt_after = ground_truth_fingerprint(assembled)
    if gt_before != gt_after:
        errors.append("ground_truth_fingerprint_mismatch")

    missing_keys = [k for k in REQUIRED_PERSONA_TOP_KEYS if k not in persona]
    if missing_keys:
        errors.append(f"missing_persona_top_keys:{missing_keys}")
    if not isinstance(persona.get("交易特征"), Mapping):
        errors.append("transaction_block_not_dict")
    if not isinstance(persona.get("行为特征"), Mapping) or not (persona["行为特征"].get("最近14天搜索关键词") or []):
        errors.append("missing_recent_search_keywords")
    forbidden_hits = _find_forbidden_keys_recursive(persona)
    if forbidden_hits:
        errors.append(f"forbidden_persona_keys:{forbidden_hits}")

    # Gate 2: Rendered policy-visible input leakage check
    rendered_ok = False
    rendered_text = ""
    try:
        messages = render_policy_visible_input(simple_inst, persona)
        rendered_text = "\n".join(m["content"] for m in messages)
        rendered_ok = True
    except ValueError as exc:
        errors.append(f"policy_render_failed:{exc}")

    persona_json_text = json.dumps(persona, ensure_ascii=False)
    combined_visible = f"{simple_inst}\n{persona_json_text}"

    if task_id in combined_visible or task_id in rendered_text:
        errors.append("target_asin_leaked_in_policy_input")

    shop_name = str(source_item.get("shop_name") or "").strip()
    shop_core = re.sub(r"(官方旗舰店|旗舰店|专卖店|专营店|企业店|小店|店铺)$", "", shop_name).strip()
    if len(shop_name) >= 4 and shop_name in combined_visible and shop_name not in full_inst:
        errors.append(f"shop_name_leaked:{shop_name}")
    elif len(shop_core) >= 4 and shop_core in combined_visible and shop_core not in full_inst and all(shop_core not in a for a in goal_attrs):
        warnings.append(f"shop_brand_stem_appeared_in_policy:{shop_core}")

    verbatim_copy = _longest_unjustified_title_copy(
        str(source_item.get("title") or ""),
        combined_visible,
        full_inst,
        goal_opts,
        min_len=12,
    )
    if verbatim_copy:
        errors.append(f"verbatim_title_copy:{verbatim_copy}")

    # Gate 2b: Search-keyword naturalness & anti-overhinting (V2 calibrated on official TRAIN-SP 3,323:
    # official mean=12.2 chars, P75=14, P90=17, 37.7% tasks >14 chars -> soft warn >18, hard reject >22;
    # still strictly forbids verbatim >=9-char target SKU paste into search keywords).
    recent_kws = []
    if isinstance(persona.get("行为特征"), Mapping):
        recent_kws = [str(k).strip() for k in (persona["行为特征"].get("最近14天搜索关键词") or []) if str(k).strip()]
    too_long_kws = [kw for kw in recent_kws if len(kw) > 22]
    if too_long_kws:
        errors.append(f"search_keyword_too_long_overhint:{too_long_kws}")
    warn_long_kws = [kw for kw in recent_kws if 18 < len(kw) <= 22]
    if warn_long_kws:
        warnings.append(f"search_keyword_slightly_long:{warn_long_kws}")
    sku_copied_kws = []
    for kw in recent_kws:
        kw_compact = re.sub(r"\s+", "", kw).lower()
        for opt in goal_opts:
            opt_compact = re.sub(r"[\s【】\[\]()（）]", "", str(opt)).lower()
            if len(opt_compact) >= 9 and opt_compact in kw_compact:
                sku_copied_kws.append(f"{kw}<-{opt}")
    if sku_copied_kws:
        errors.append(f"search_keyword_copies_sku_verbatim:{sku_copied_kws}")

    # Soft check for answer-driven English brand/model tokens lifted from title but absent in original instruction
    title_str = str(source_item.get("title") or "")
    orig_and_attrs_low = f"{full_inst} {' '.join(goal_attrs)}".lower()
    title_model_tokens = set(re.findall(r"[a-zA-Z]{3,}[0-9]*|[a-zA-Z]+[0-9]{2,}", title_str))
    suspicious_novel_models: list[str] = []
    for tok in sorted(title_model_tokens):
        tl = tok.lower()
        if tl in ("pro", "max", "plus", "mini", "new", "diy", "ins", "usb", "led", "pvc", "abs", "tpu", "cpu", "gpu", "ram", "rom", "wifi", "bluetooth"):
            continue
        if tl not in orig_and_attrs_low and re.search(rf"(?<![a-z0-9]){re.escape(tl)}(?![a-z0-9])", combined_visible.lower()):
            suspicious_novel_models.append(tok)
    if suspicious_novel_models:
        warnings.append(f"potential_title_brand_or_model_addition:{suspicious_novel_models}")

    # Gate 3: Non-degenerate split check
    if len(simple_inst) < 8:
        errors.append("instruction_simple_too_short")
    if simple_inst == full_inst:
        errors.append("degenerate_identical_instruction")
    ratio = len(simple_inst) / max(1, len(full_inst))
    hard_ratio_cap = 0.90 if len(full_inst) < 35 else 0.85
    if ratio > hard_ratio_cap:
        errors.append(f"compression_ratio_too_high:{ratio:.3f}")
    elif ratio > 0.72 or ratio < 0.18:
        warnings.append(f"compression_ratio_outside_typical:{ratio:.3f}")

    # Gate 4: Cue recoverability for options & attributes + Persona necessity
    option_cues = [
        {"option": opt, "cue": classify_goal_option_cue(opt, simple_inst, persona, cust)}
        for opt in goal_opts
    ]
    underspecified_opts = [c["option"] for c in option_cues if c["cue"] == "truly_underspecified"]
    if underspecified_opts:
        errors.append(f"underspecified_goal_options:{underspecified_opts}")

    attr_cues = [
        {"attribute": attr, "cue": _check_attribute_cue(attr, simple_inst, persona_json_text)}
        for attr in goal_attrs
    ]
    n_opts_in_persona_only = sum(1 for c in option_cues if c["cue"].startswith("implicit_in_persona_"))
    n_attrs_in_persona_only = sum(1 for c in attr_cues if c["cue"].startswith("in_persona_"))
    if n_opts_in_persona_only == 0 and n_attrs_in_persona_only == 0:
        errors.append("persona_carries_no_stripped_constraint")

    paraphrased_attrs = [c["attribute"] for c in attr_cues if c["cue"] == "paraphrased_or_missing"]
    if paraphrased_attrs:
        warnings.append(f"attributes_paraphrased_check_semantically:{paraphrased_attrs}")

    # Budget consistency check (V2: explicit diagnostic status, never silently treats unparsed null as verified)
    orig_budget_diag = parse_budget_diagnostic(full_inst)
    simple_budget_diag = parse_budget_diagnostic(simple_inst)
    orig_budget = orig_budget_diag["budget"]
    simple_budget = simple_budget_diag["budget"]
    if orig_budget is not None and simple_budget is not None:
        if abs(orig_budget - simple_budget) / max(1.0, orig_budget) > 0.25:
            errors.append(f"budget_mismatch:orig={orig_budget}:simple={simple_budget}")
            budget_check_status = "mismatch_error"
        else:
            budget_check_status = "verified_match"
    elif orig_budget is not None and simple_budget is None:
        warnings.append(f"budget_dropped_or_unparsed_in_simple:orig={orig_budget}:simple_status={simple_budget_diag['status']}")
        budget_check_status = "orig_parsed_simple_unparsed_needs_review"
    elif orig_budget_diag["status"] == "qualitative_or_unparsed":
        warnings.append("orig_budget_unparsed_needs_semantic_review")
        budget_check_status = "orig_unparsed_needs_semantic_review"
    else:
        budget_check_status = "no_budget_in_orig"

    # Gate 5: Governance isolation check
    if allowed_source_ids is not None and task_id not in allowed_source_ids:
        errors.append("source_task_not_in_allowed_pool")
    if forbidden_source_ids is not None and task_id in forbidden_source_ids:
        errors.append("source_task_in_forbidden_pool")

    return {
        "task_id": task_id,
        "schema_version": SYNTHESIS_SCHEMA_VERSION,
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "ground_truth_sha256": gt_after,
        "policy_render_ok": rendered_ok,
        "policy_input_chars": len(rendered_text),
        "instruction_len": len(full_inst),
        "instruction_simple_len": len(simple_inst),
        "compression_ratio": round(ratio, 3),
        "n_goal_opts": len(goal_opts),
        "n_opts_implicit_in_persona": n_opts_in_persona_only,
        "n_attrs_in_persona_only": n_attrs_in_persona_only,
        "option_cues": option_cues,
        "attribute_cues": attr_cues,
        "orig_budget": orig_budget,
        "simple_budget": simple_budget,
        "orig_budget_status": orig_budget_diag["status"],
        "simple_budget_status": simple_budget_diag["status"],
        "budget_check_status": budget_check_status,
    }
