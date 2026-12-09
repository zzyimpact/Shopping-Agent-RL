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
    is_single_valid_option,
    parse_budget_detailed,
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


SYNTHESIS_SCHEMA_VERSION = "phase2-sp-synthesis-v1"
SYNTHESIS_SCHEMA_VERSION_V2 = "phase2-sp-synthesis-v2"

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
            "常用设备": _DEVICES[rng.randrange(len(_DEVICES))],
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


def build_generation_input(source_item: Mapping[str, Any], *, seq_id: str = "") -> dict[str, Any]:
    """Build Spec V2 generator input strictly excluding `asin`, `title`, and `shop_name`."""
    ins = (source_item.get("instructions") or [{}])[0]
    goal_opts = extract_goal_options(ins)
    cust = source_item.get("customization_options") or {}
    single_valid_opts = [opt for opt in goal_opts if is_single_valid_option(opt, cust)]
    group_overview: dict[str, dict[str, Any]] = {}
    for gname, vals in cust.items():
        if not isinstance(vals, list):
            continue
        real_vals = [
            str(v.get("value", "")).strip()
            for v in vals
            if isinstance(v, Mapping)
            and "勿拍" not in str(v.get("value", ""))
            and "测试" not in str(v.get("value", ""))
        ]
        group_overview[str(gname)] = {
            "n_valid_options": len(real_vals),
            "is_single_valid_group": len(real_vals) == 1,
            "sample_options": real_vals[:8],
        }
    return {
        "seq_id": seq_id,
        "domain_zh": str(source_item.get("domain_zh") or ""),
        "category": str(source_item.get("category") or ""),
        "pricing": source_item.get("pricing") or [],
        "original_instruction": str(ins.get("instruction") or ""),
        "goal_attributes": [str(a).strip() for a in (ins.get("attributes") or []) if str(a).strip()],
        "goal_options": goal_opts,
        "single_valid_options": single_valid_opts,
        "option_groups_overview": group_overview,
    }


def build_blind_review_input(
    source_item: Mapping[str, Any],
    *,
    instruction_simple: str,
    persona: Mapping[str, Any],
    seq_id: str = "",
    page_size: int = 50,
) -> dict[str, Any]:
    """Build strictly GT-free blind solvability review input.

    Guarantees:
    - NEVER reads `instruction_options`, `goal_options`, `original_instruction`, `title`, or `shop_name`.
    - Presents 100% of clickable options in every customization group (deterministically shuffled
      using `task_id` seed only). If a group exceeds `page_size`, all options are preserved across
      explicit pages (`option_groups_paged`) rather than truncated or GT-sampled.
    - Scope note: validates whether visible user requirements support a coherent, unambiguous option
      choice on this product's option structure; does NOT claim catalog-wide product uniqueness.
    """
    task_id = str(source_item["asin"])
    rng = random.Random(int(hashlib.sha256(f"blind-review-v2.1:{task_id}".encode("utf-8")).hexdigest()[:12], 16))
    cust = source_item.get("customization_options") or {}
    unlabeled_groups: dict[str, list[str]] = {}
    paged_groups: dict[str, list[list[str]]] = {}
    single_val_groups: list[str] = []

    for gname, vals in cust.items():
        if not isinstance(vals, list):
            continue
        opts = [
            str(v.get("value", "")).strip()
            for v in vals
            if isinstance(v, Mapping) and v.get("value") is not None
        ]
        real_opts = [o for o in opts if "勿拍" not in o and "测试" not in o]
        if len(real_opts) == 1:
            single_val_groups.append(str(gname))
        rng.shuffle(opts)
        unlabeled_groups[str(gname)] = opts
        if len(opts) > page_size:
            paged_groups[str(gname)] = [opts[i : i + page_size] for i in range(0, len(opts), page_size)]

    return {
        "seq_id": seq_id,
        "domain_zh": str(source_item.get("domain_zh") or ""),
        "category": str(source_item.get("category") or ""),
        "pricing_range_visible": source_item.get("pricing") or [],
        "instruction_simple": str(instruction_simple).strip(),
        "user_persona": sanitize_persona(persona),
        "single_valid_option_groups": single_val_groups,
        "unlabeled_option_groups": unlabeled_groups,
        **({"option_groups_paged": paged_groups} if paged_groups else {}),
    }


def compare_blind_judgment_to_gt(
    source_item: Mapping[str, Any],
    blind_judgment: Mapping[str, Any],
) -> dict[str, Any]:
    """Independent post-hoc comparator: reads GT ONLY AFTER blind reviewer finishes.

    WP6 strictness upgrade:
    - Uses exact normalized option matching (`normalize_option_val(a) == normalize_option_val(b)`)
      rather than loose bidirectional substring matching (`in`), preventing false positives such
      as `L` matching `XL` or `蓝色` matching `深蓝色`.
    - Tracks option-group membership from `customization_options`, flags extra wrong selections
      within a group (or unexpected multi-selection), and marks unmapped/indeterminate options
      explicitly instead of silently accepting them.
    """
    from data.task_governance import normalize_option_val

    ins = (source_item.get("instructions") or [{}])[0]
    goal_opts = extract_goal_options(ins)
    cust = source_item.get("customization_options") or {}

    # Build group -> normalized value set & normalized value -> matching group names
    group_norm_values: dict[str, set[str]] = {}
    val_to_groups: dict[str, list[str]] = {}
    for gname, entries in cust.items():
        if not isinstance(entries, list):
            continue
        norm_vals: set[str] = set()
        for entry in entries:
            val = entry.get("value") if isinstance(entry, Mapping) else entry
            nv = normalize_option_val(str(val or ""))
            if nv:
                norm_vals.add(nv)
                val_to_groups.setdefault(nv, [])
                if str(gname) not in val_to_groups[nv]:
                    val_to_groups[nv].append(str(gname))
        group_norm_values[str(gname)] = norm_vals

    def _opt_exact_match(a: str, b: str) -> bool:
        na, nb = normalize_option_val(a), normalize_option_val(b)
        return bool(na and nb and na == nb)

    # Support both v2.1 `candidate_options` (group -> list[str]) and legacy `predicted_options` (group -> str)
    cand_raw = blind_judgment.get("candidate_options")
    pred_raw = blind_judgment.get("predicted_options")
    selected_by_group: dict[str, list[str]] = {}
    all_selected: list[str] = []
    if isinstance(cand_raw, Mapping):
        for gname, v in cand_raw.items():
            vals = [str(x) for x in v if x] if isinstance(v, list) else ([str(v)] if v else [])
            selected_by_group[str(gname)] = vals
            all_selected.extend(vals)
    elif isinstance(pred_raw, Mapping):
        for gname, v in pred_raw.items():
            vals = [str(v)] if v else []
            selected_by_group[str(gname)] = vals
            all_selected.extend(vals)

    verdict = str(blind_judgment.get("verdict") or ("unique_match" if blind_judgment.get("blind_solvable") else "insufficient_info"))
    sv_conflict = bool(blind_judgment.get("single_val_conflict_detected", False))

    goal_norm_set = {normalize_option_val(g) for g in goal_opts if normalize_option_val(g)}

    grades = []
    all_gt_matched = True
    indeterminate_matches: list[str] = []
    for g in goal_opts:
        ng = normalize_option_val(g)
        is_sv = is_single_valid_option(g, cust)
        gt_groups = val_to_groups.get(ng, [])

        # Prefer group-scoped exact match when group keys match `customization_options`;
        # fall back to exact value match across selected_by_group if blind reviewer used anonymized group label
        # (e.g., `group_1` / `unlabeled_option_groups`), while still forbidding substring conflation.
        matched_in_gt_group = False
        extra_wrong_in_gt_group: list[str] = []
        if gt_groups and any(gg in selected_by_group for gg in gt_groups):
            for gg in gt_groups:
                if gg in selected_by_group:
                    svals = selected_by_group[gg]
                    if any(_opt_exact_match(s, g) for s in svals):
                        matched_in_gt_group = True
                    for s in svals:
                        ns = normalize_option_val(s)
                        if ns and ns not in goal_norm_set:
                            extra_wrong_in_gt_group.append(s)
            matched = matched_in_gt_group
        else:
            matched = any(_opt_exact_match(s, g) for s in all_selected)
            if not gt_groups and not is_sv:
                indeterminate_matches.append(g)

        if is_sv and not sv_conflict:
            st = "page_unique_matched" if matched else "page_unique_auto_resolved"
        elif is_sv and sv_conflict:
            st = "page_unique_conflict_flagged"
            all_gt_matched = False
        elif matched and extra_wrong_in_gt_group:
            st = "gt_matched_with_extra_wrong_options"
            all_gt_matched = False
        elif matched:
            st = "gt_in_blind_selection"
        else:
            st = "gt_missed_by_blind"
            all_gt_matched = False
        grade_entry: dict[str, Any] = {
            "goal_option": g,
            "goal_groups": gt_groups,
            "is_single_valid": is_sv,
            "status": st,
        }
        if extra_wrong_in_gt_group:
            grade_entry["extra_wrong_options"] = extra_wrong_in_gt_group
        grades.append(grade_entry)

    # Flag any extra selected values that are not in goal_norm_set (e.g. wrong selection in another group or multi-select)
    extra_wrong_options: list[dict[str, str]] = []
    for gname, vals in selected_by_group.items():
        for s in vals:
            ns = normalize_option_val(s)
            if not ns or ns in goal_norm_set:
                continue
            # Allow page-unique single-valid auto options only if they belong to a single-val group
            if is_single_valid_option(s, cust):
                continue
            extra_wrong_options.append({"group": gname, "selected": s})

    passed = (
        (verdict == "unique_match")
        and (not sv_conflict)
        and all_gt_matched
        and (not extra_wrong_options)
        and (not indeterminate_matches)
    )
    return {
        "blind_verdict": verdict,
        "single_val_conflict_detected": sv_conflict,
        "all_gt_matched": all_gt_matched,
        "extra_wrong_options": extra_wrong_options,
        "indeterminate_matches": indeterminate_matches,
        "passed": passed,
        "option_grades": grades,
    }


def _check_budget_consistency(full_inst: str, simple_inst: str) -> dict[str, Any]:
    b_orig = parse_budget_detailed(full_inst)
    b_simp = parse_budget_detailed(simple_inst)
    vo, vs = b_orig["value"], b_simp["value"]
    if vo is None and b_orig["status"] == "no_budget_mentioned":
        status = "no_budget_in_orig"
    elif vo is None and vs is None:
        status = "unparsed_both"
    elif vo is None:
        status = "unparsed_orig"
    elif vs is None:
        status = "unparsed_simple"
    elif abs(vo - vs) / max(1.0, vo) > 0.25:
        status = "mismatch"
    else:
        status = "verified_consistent"
    return {
        "status": status,
        "orig_budget": vo,
        "simple_budget": vs,
        "orig_parse_status": b_orig["status"],
        "simple_parse_status": b_simp["status"],
    }


def validate_synthesized_task(
    source_item: Mapping[str, Any],
    *,
    instruction_simple: str,
    persona: Mapping[str, Any],
    allowed_source_ids: set[str] | None = None,
    forbidden_source_ids: set[str] | None = None,
    spec_version: str = "v1",
) -> dict[str, Any]:
    """Run automated multi-gate validation on a converted `single -> single_persona` task."""
    is_v2 = spec_version == "v2"
    schema_ver = SYNTHESIS_SCHEMA_VERSION_V2 if is_v2 else SYNTHESIS_SCHEMA_VERSION
    errors: list[str] = []
    warnings: list[str] = []

    task_id = str(source_item["asin"])
    ins = (source_item.get("instructions") or [{}])[0]
    full_inst = str(ins.get("instruction") or "").strip()
    simple_inst = str(instruction_simple or "").strip()
    goal_opts = extract_goal_options(ins)
    goal_attrs = [str(a).strip() for a in (ins.get("attributes") or []) if str(a).strip()]
    cust = source_item.get("customization_options") or {}
    title = str(source_item.get("title") or "")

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
        title,
        combined_visible,
        full_inst,
        goal_opts,
        min_len=12,
    )
    if verbatim_copy:
        errors.append(f"verbatim_title_copy:{verbatim_copy}")

    # Gate 2b: Search-keyword naturalness & anti-overhinting + V2 anti-injection checks
    recent_kws = []
    if isinstance(persona.get("行为特征"), Mapping):
        recent_kws = [str(k).strip() for k in (persona["行为特征"].get("最近14天搜索关键词") or []) if str(k).strip()]
    kw_hard_cap = 20 if is_v2 else 14
    long_kws = [kw for kw in recent_kws if len(kw) > kw_hard_cap]
    if long_kws:
        errors.append(f"search_keyword_too_long_overhint:{long_kws}")
    elif is_v2:
        soft_long_kws = [kw for kw in recent_kws if len(kw) > 16]
        if soft_long_kws:
            warnings.append(f"search_keyword_gt16_soft_check:{soft_long_kws}")

    sku_copied_kws = []
    full_inst_compact = re.sub(r"[\s【】\[\]()（）]", "", full_inst).lower()
    for kw in recent_kws:
        kw_compact = re.sub(r"\s+", "", kw).lower()
        for opt in goal_opts:
            opt_compact = re.sub(r"[\s【】\[\]()（）]", "", str(opt)).lower()
            if len(opt_compact) >= 9 and opt_compact in kw_compact:
                if not is_v2 or opt_compact not in full_inst_compact:
                    sku_copied_kws.append(f"{kw}<-{opt}")
    if sku_copied_kws:
        errors.append(f"search_keyword_copies_sku_verbatim:{sku_copied_kws}")

    if is_v2:
        # Warn if a high-preference brand appears in title/shop but was NOT mentioned in original_instruction
        interest = persona.get("兴趣偏好") if isinstance(persona.get("兴趣偏好"), Mapping) else {}
        brands = interest.get("品牌偏好") if isinstance(interest.get("品牌偏好"), list) else []
        injected_brands = []
        for b in brands:
            if isinstance(b, Mapping) and str(b.get("偏好程度") or "").strip() == "高":
                bname = str(b.get("品牌名称") or "").strip()
                if bname and bname.lower() not in full_inst.lower() and (bname.lower() in title.lower() or bname.lower() in shop_name.lower()):
                    injected_brands.append(bname)
        if injected_brands:
            errors.append(f"unmentioned_target_brand_injected_as_high_pref:{injected_brands}")

        # Warn if one-off purchase quantity/count tokens are stuffed into long-term 用户标签
        tags = persona.get("用户标签") if isinstance(persona.get("用户标签"), list) else []
        qty_tag_pat = re.compile(r"(?:[0-9]+(?:\.[0-9]+)?\s*(?:片|袋|瓶|罐|盒|包|支|颗|个|条|件|双|套|g|kg|ml|l|斤|公斤)|本次|这次|先买一|单瓶试用)")
        qty_in_tags = [str(t) for t in tags if qty_tag_pat.search(str(t))]
        if qty_in_tags:
            warnings.append(f"oneoff_quantity_in_user_tags:{qty_in_tags}")
        long_tags = [str(t) for t in tags if len(str(t).strip()) > 12]
        if long_tags:
            warnings.append(f"verbose_user_tags_gt12:{long_tags}")

    # Gate 3: Non-degenerate split check
    if len(simple_inst) < 8:
        errors.append("instruction_simple_too_short")
    if simple_inst == full_inst:
        errors.append("degenerate_identical_instruction")
    ratio = len(simple_inst) / max(1, len(full_inst))
    if ratio > 0.85:
        errors.append(f"compression_ratio_too_high:{ratio:.3f}")
    elif ratio > 0.75 or ratio < 0.18:
        warnings.append(f"compression_ratio_outside_typical:{ratio:.3f}")

    # Gate 4: Cue recoverability for options & attributes + Persona necessity
    option_cues = [
        {
            "option": opt,
            "cue": classify_goal_option_cue(opt, simple_inst, persona, cust),
            "is_single_valid_group": is_single_valid_option(opt, cust),
        }
        for opt in goal_opts
    ]
    underspecified_opts = [c["option"] for c in option_cues if c["cue"] == "truly_underspecified"]
    if underspecified_opts:
        if is_v2:
            # In V2, lexical mismatch on paraphrased Chinese options is flagged as a high-priority warning
            # for Fidelity + Blind Solvability Review, rather than forcing literal SKU copy!
            warnings.append(f"lexical_cue_unmatched_check_blind_review:{underspecified_opts}")
        else:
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

    # Budget consistency check (V2 explicit status enum — never silently pass unparsed!)
    budget_check = _check_budget_consistency(full_inst, simple_inst)
    orig_budget = budget_check["orig_budget"]
    simple_budget = budget_check["simple_budget"]
    if budget_check["status"] == "mismatch":
        errors.append(f"budget_mismatch:orig={orig_budget}:simple={simple_budget}")
    elif is_v2 and budget_check["status"] in ("unparsed_simple", "unparsed_orig", "unparsed_both"):
        if budget_check["status"] == "unparsed_simple":
            errors.append(f"budget_dropped_in_simple:orig={orig_budget}")
        else:
            warnings.append(f"budget_check_{budget_check['status']}")

    # Gate 5: Governance isolation check
    if allowed_source_ids is not None and task_id not in allowed_source_ids:
        errors.append("source_task_not_in_allowed_pool")
    if forbidden_source_ids is not None and task_id in forbidden_source_ids:
        errors.append("source_task_in_forbidden_pool")

    return {
        "task_id": task_id,
        "schema_version": schema_ver,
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
        "budget_check_status": budget_check["status"],
    }
