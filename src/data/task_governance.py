"""Lightweight task governance, exposure tracking, near-duplicate clustering, and isolation checks.

Designed for Shopping-Agent-RL Phase II (Stage 0A):
- Preserves all historical assets and defective tasks with explicit quality flags (never deletes).
- Protects official TEST splits (TEST-SP 1,343, Rem-TEST-single 116) and demotes Fixed-128
  to a historical read-only anchor.
- Reserves disjoint source pools for Fresh Holdout, Pilot-30, Dev-SP-256 candidates,
  and screens Hard-Slice (~100) from never-student-trained official TRAIN-SP Teacher-all-failed tasks.
- Verifies task_id/ASIN disjointness, near-duplicate title-cluster isolation, historical
  exposure boundaries, and derived-task lineage conflicts.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
from typing import Any, Mapping, Sequence


GOVERNANCE_SCHEMA_VERSION = "phase2-task-governance-v2.1"

# Disjoint evaluation/holdout/pilot roles that must never overlap with each other or training.
EVAL_PROTECTED_ROLES = (
    "milestone_test_1343",
    "rem_test_single_116",
    "reserved_fresh_holdout_source",
    "pilot_30_source",
    "dev_sp_256_v1",
    "dev_sp_256_v1_1",
    "dev_sp_256_candidate_source",
    "hard_slice_candidate",
)

TRAIN_ROLES = (
    "train_pool_v2_official_sp",
    "train_pool_v2_single_unallocated",
)

ALL_GOVERNANCE_ROLES = (*EVAL_PROTECTED_ROLES, *TRAIN_ROLES)

# Roles whose source tasks must never have been touched by any Phase I training or Teacher run.
STRICT_UNTOUCHED_ROLES = (
    "reserved_fresh_holdout_source",
    "pilot_30_source",
    "dev_sp_256_v1",
    "dev_sp_256_v1_1",
    "dev_sp_256_candidate_source",
)


def normalize_title(title: str) -> str:
    """Normalize product title for exact/near-duplicate grouping."""
    text = re.sub(r"\s+", "", str(title or "").lower())
    return re.sub(r"[^\w\u4e00-\u9fff]", "", text)


def char_bigrams(text: str) -> set[str]:
    if len(text) <= 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    inter = len(left & right)
    if inter == 0:
        return 0.0
    return inter / (len(left) + len(right) - inter)


def normalize_option_val(val: str) -> str:
    return str(val).strip().replace("/", " | ").lower()


def parse_action_upstream(action: str) -> tuple[str, str | None]:
    """Upstream ShopSimulator engine.py greedy parse_action regex (V1 semantics)."""
    match = re.match(r"(.+)\[(.+)\]", action)
    if match is None:
        return action, None
    return match.group(1), match.group(2)


_CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000, "万": 10000}


def parse_chinese_number(text: str) -> float | None:
    """Parse simple Chinese numerals (e.g. 二十, 三百, 一万, 两千五百, 三百五十) into float."""
    s = str(text or "").strip()
    if not s:
        return None
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", s):
        return float(s)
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
    if num > 0 and section == 0 and total >= 10000:
        total += num * 1000
    elif num > 0 and section >= 100 and section % 100 == 0 and len(s) >= 2 and s[-2] in ("百", "千"):
        mul = 10 if s[-2] == "百" else 100
        total += section + num * mul
    else:
        total += section + num
    return float(total) if total > 0 else None


def parse_budget_detailed(text: str) -> dict[str, Any]:
    """V2 budget parser returning parsed value AND explicit status (never silently conflating null with pass)."""
    s = str(text or "")
    values: list[float] = []

    arabic_pats = (
        r"(?:不超过|以内|以下|最多|预算[^\d]{0,5}|价格[^\d]{0,5}|价位[^\d]{0,5}|大概|大约|约|控制在|接受在|在)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:多|几|余|来)?\s*(?:元|块钱|块|rmb|RMB)",
        r"(?:预算|价格|价位|预估价格|价格接受在|价格控制在|价格在|大概|大约)\s*(?:在|为|不超过|控制在|大概|大约|约|只有|也就)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:多|几|余|来)?(?:\s*(?:左右|以内|以下|元|块|的预算|出头|上下|之内|内))?",
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:多|几|余)?\s*(?:的预算|预算内|预算左右)",
    )
    for pat in arabic_pats:
        for match in re.finditer(pat, s):
            try:
                val = float(match.group(1))
            except ValueError:
                continue
            span = match.group(0)
            if 1990 <= val <= 2035 and not any(u in span for u in ("元", "块", "预算", "价格", "价位")):
                continue
            if val > 1.0:
                values.append(val)

    cn_num_re = r"[一二两三四五六七八九十百千万零〇]+"
    cn_pats = (
        rf"({cn_num_re})\s*(?:多|几|余|来)?\s*(?:元|块钱|块)",
        rf"(?:预算|价格|价位|不超过|控制在|大概|大约)\s*(?:在|为|不超过)?\s*({cn_num_re})\s*(?:多|几|余|来)?(?:\s*(?:左右|以内|以下|之内|内|出头|预算))?",
        rf"({cn_num_re})\s*(?:预算内|的预算|块预算|块钱出头)",
        rf"({cn_num_re})\s*(?:多|几|余|来)?\s*(?:左右|上下|以内|以下|之内|出头)",
    )
    for pat in cn_pats:
        for match in re.finditer(pat, s):
            val = parse_chinese_number(match.group(1))
            if val is not None and val > 1.0:
                values.append(val)

    has_price_cue = bool(re.search(r"(预算|价格|价位|元|块钱|块|左右|以内|以下|不超过|百|千|万|出头|花销|花费|价钱)", s))
    if values:
        return {"value": max(values), "status": "parsed", "has_price_cue": has_price_cue}
    return {
        "value": None,
        "status": "unparsed_with_price_cue" if has_price_cue else "no_budget_mentioned",
        "has_price_cue": has_price_cue,
    }


def parse_budget_from_instruction(text: str) -> float | None:
    return parse_budget_detailed(text)["value"]


def is_single_valid_option(opt: str, cust_options: Mapping[str, Any] | None) -> bool:
    """Return True if `opt` belongs to a customization option group with only 1 valid clickable value."""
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


def extract_core_tokens(opt_str: str) -> list[str]:
    text = opt_str.lower().strip()
    alnum = re.findall(
        r"[0-9]+(?:\.[0-9]+)?(?:mm|cm|m|ml|l|g|kg|w|v|寸|码|岁|阶|只|片|装|罐|瓶|袋|盒|包|支|颗|个|条|件|双|套|副|扇|米)?|[a-z]{1,6}",
        text,
    )
    zh = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    stop_zh = {
        "推荐", "适合", "分类", "颜色", "尺寸", "尺码", "规格", "款式",
        "默认", "常规", "标准", "收藏", "加购", "发货", "现货",
    }
    tokens: list[str] = []
    for tok in alnum:
        if (len(tok) >= 1 and not tok.isdigit()) or (tok.isdigit() and len(tok) >= 2):
            tokens.append(tok)
    for seg in zh:
        if seg not in stop_zh:
            tokens.append(seg)
            if len(seg) >= 3:
                for i in range(len(seg) - 1):
                    bg = seg[i : i + 2]
                    if bg not in stop_zh:
                        tokens.append(bg)
    # Add common metric unit equivalents (e.g. 2500g <-> 2.5kg, 1000ml <-> 1l).
    extra: list[str] = []
    for tok in tokens:
        m_g = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)g", tok)
        if m_g:
            val = float(m_g.group(1))
            if val >= 1000 and val % 100 == 0:
                kg = val / 1000.0
                kg_str = f"{kg:g}"
                extra.extend([f"{kg_str}kg", f"{kg_str}公斤"])
    tokens.extend(extra)
    return list(dict.fromkeys(tokens))


def _token_matches_text(tok: str, haystack: str) -> bool:
    """Match a cue token against text using ASCII alphanumeric boundaries to avoid false substrings.

    Prevents e.g. size 's' matching 'cos服', 'l' matching '30ml'/'xl', 'm' matching '10cm',
    or '1' matching '10'. Multi-character CJK tokens still match as substrings.
    """
    t = tok.strip().lower()
    if not t or not haystack:
        return False
    # Pure numeric token (e.g. '110', '46', '2.5'): anchor against adjacent digits so
    # '110' matches '110cm'/'110码', while '25' does NOT match '2025' and '100' does NOT match '1000'.
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", t):
        pattern = rf"(?<![0-9]){re.escape(t)}(?![0-9])"
        return bool(re.search(pattern, haystack))
    # Pure ASCII alphanumeric token containing letters (e.g. 's', 'm', 'l', 'xl', '2xl', '30ml', 'v30')
    if re.fullmatch(r"[a-z0-9]+(?:\.[a-z0-9]+)?", t):
        pattern = rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])"
        return bool(re.search(pattern, haystack))
    # Mixed or CJK token: if starts/ends with ASCII alnum, anchor those ends
    pat = re.escape(t)
    if re.match(r"[a-z0-9]", t):
        pat = rf"(?<![a-z0-9]){pat}"
    if re.search(r"[a-z0-9]$", t):
        pat = rf"{pat}(?![a-z0-9])"
    return bool(re.search(pat, haystack))


def classify_goal_option_cue(
    opt: str,
    inst_simple: str,
    persona: Mapping[str, Any] | None,
    cust_options: Mapping[str, Any] | None,
) -> str:
    """Classify where a goal option's cue appears in policy-visible single_persona inputs.

    Note: Lexical token matching is inherently heuristic for paraphrased Chinese options;
    uses ASCII alphanumeric boundary matching to eliminate short-token substring false positives
    (e.g. 'S' inside 'COS服', 'L' inside 'ml'/'XL').
    """
    opt_norm = str(opt).lower().strip()
    inst_low = (inst_simple or "").lower()
    persona_clean = {
        k: v for k, v in (persona or {}).items()
        if str(k) != "__reasoning__" and "用户id" not in str(k).lower() and str(k) != "用户ID"
    }
    behavior = persona_clean.get("行为特征")
    kw_list = behavior.get("最近14天搜索关键词", []) if isinstance(behavior, Mapping) else []
    kw_text = json.dumps(kw_list, ensure_ascii=False).lower()
    interest = persona_clean.get("兴趣偏好")
    attr_pref = (
        interest.get("商品属性偏好")
        if isinstance(interest, Mapping) and isinstance(interest.get("商品属性偏好"), Mapping)
        else persona_clean.get("商品属性偏好")
    )
    size_pref_val = attr_pref.get("尺码偏好", {}) if isinstance(attr_pref, Mapping) else {}
    size_pref = json.dumps(size_pref_val, ensure_ascii=False).lower()
    rest_persona = json.dumps(persona_clean, ensure_ascii=False).lower()

    tokens = extract_core_tokens(opt_norm) or [opt_norm]

    def matches_any(haystack: str) -> bool:
        if opt_norm and _token_matches_text(opt_norm, haystack):
            return True
        return any(
            _token_matches_text(tok, haystack) for tok in tokens
            if len(tok) >= 2 or any(ch.isdigit() for ch in tok)
        )

    if matches_any(inst_low):
        return "explicit_in_instruction_simple"
    if matches_any(size_pref):
        return "implicit_in_persona_size_pref"
    if matches_any(kw_text):
        return "implicit_in_persona_recent_keywords"
    if matches_any(rest_persona):
        return "implicit_in_persona_other_fields"

    for vals in (cust_options or {}).values():
        if isinstance(vals, list):
            real_vals = [
                str(v.get("value", "")).strip().lower()
                for v in vals
                if isinstance(v, Mapping)
                and "勿拍" not in str(v.get("value", ""))
                and "测试" not in str(v.get("value", ""))
            ]
            if len(real_vals) == 1 and (opt_norm in real_vals[0] or real_vals[0] in opt_norm):
                return "single_valid_option_in_group"
    return "truly_underspecified"


def extract_goal_options(ins: Mapping[str, Any]) -> list[str]:
    raw = ins.get("instruction_options") or []
    if isinstance(raw, Mapping):
        return [str(v) for v in raw.values()]
    return [str(v) for v in raw]


def inspect_catalog_item_quality(item: Mapping[str, Any]) -> dict[str, Any]:
    """Compute structural quality & difficulty features for one Catalog-Fine item."""
    instructions = item.get("instructions") or []
    ins = instructions[0] if instructions and isinstance(instructions[0], Mapping) else {}
    goal_opts = extract_goal_options(ins)
    goal_attrs = [str(a) for a in (ins.get("attributes") or [])]
    cust = item.get("customization_options") or {}

    clickable_vals: set[str] = set()
    clickable_by_group: dict[str, list[str]] = {}
    opt_to_price: dict[str, float] = {}
    for gname, vals in cust.items():
        if not isinstance(vals, list):
            continue
        g_norm = str(gname).lower()
        c_list: list[str] = []
        for entry in vals:
            if isinstance(entry, Mapping) and entry.get("value") is not None:
                nv = normalize_option_val(str(entry["value"]))
                c_list.append(nv)
                clickable_vals.add(nv)
                if entry.get("price") is not None:
                    try:
                        opt_to_price[nv] = float(entry["price"])
                    except (TypeError, ValueError):
                        pass
        clickable_by_group[g_norm] = c_list

    unmatched_opts: list[str] = []
    bracket_blocked_opts: list[str] = []
    matched_prices: list[float] = []
    for opt in goal_opts:
        ng = normalize_option_val(opt)
        matched_click = ng if ng in clickable_vals else next(
            (cv for cv in clickable_vals if ng in cv or cv in ng), None
        )
        if matched_click is None:
            unmatched_opts.append(opt)
        else:
            aname, aarg = parse_action_upstream(f"click[{matched_click}]")
            if aname != "click" or aarg != matched_click:
                bracket_blocked_opts.append(matched_click)
            if matched_click in opt_to_price:
                matched_prices.append(opt_to_price[matched_click])

    item_attr_set = {str(a).strip().lower() for a in (item.get("attribute") or [])}
    title_low = str(item.get("title") or "").lower()
    desc_low = str(item.get("full_description") or "").lower()
    unmatched_attrs = [
        a for a in goal_attrs
        if a.strip().lower() not in item_attr_set
        and a.strip().lower() not in title_low
        and a.strip().lower() not in desc_low
    ]

    persona = item.get("user_persona")
    has_persona = isinstance(persona, Mapping) and len(persona) > 0
    full_inst = str(ins.get("instruction") or "")
    simple_inst = str(ins.get("instruction_simple") or "")
    vis_inst = simple_inst if has_persona else full_inst
    verbal_budget = parse_budget_from_instruction(vis_inst) or parse_budget_from_instruction(full_inst)
    opt_exceeds_budget = verbal_budget is not None and any(p > verbal_budget for p in matched_prices)
    has_single_val_group = any(len(vals) == 1 for vals in clickable_by_group.values())

    # Detect upstream instruction <-> attributes column swap (189 TRAIN items in Catalog-Fine).
    cleaned_attrs = [a.strip() for a in goal_attrs]
    sent_markers = ("？", "。", "想买", "想找", "帮我", "需要找", "推荐吗", "需要一款", "需要适用于", "有没有")
    has_sentence_attr = any(any(m in a for m in sent_markers) for a in cleaned_attrs)
    short_comma_inst = (
        len(full_inst.strip()) <= 22
        and ("，" in full_inst or "," in full_inst)
        and not any(m in full_inst for m in ("买", "找", "要", "求", "选", "推荐", "预算", "元"))
    )
    has_inst_attr_swap = has_sentence_attr or (
        short_comma_inst and sum(len(a) for a in cleaned_attrs) > len(full_inst.strip())
    )
    has_empty_attr = (len(cleaned_attrs) == 0) or any(a == "" for a in cleaned_attrs)

    cue_classes: list[str] = []
    if has_persona:
        for opt in goal_opts:
            cue_classes.append(classify_goal_option_cue(opt, simple_inst, persona, cust))
    any_underspecified = "truly_underspecified" in cue_classes

    quality_flags: list[str] = []
    if not full_inst.strip():
        quality_flags.append("missing_instruction")
    if has_inst_attr_swap:
        quality_flags.append("instruction_attribute_swap")
    if has_empty_attr:
        quality_flags.append("empty_attribute_entry")
    if len(goal_opts) == 0:
        quality_flags.append("empty_goal_options")
    if unmatched_opts:
        quality_flags.append("unmatched_goal_option")
    if bracket_blocked_opts:
        quality_flags.append("bracket_blocked_goal_option")
    if unmatched_attrs:
        quality_flags.append("unmatched_goal_attribute")
    if any_underspecified:
        quality_flags.append("truly_underspecified_official_persona")

    return {
        "has_official_persona": has_persona,
        "n_goal_opts": len(goal_opts),
        "is_multi_opt": len(goal_opts) >= 2,
        "n_opt_groups": len(clickable_by_group),
        "n_goal_attrs": len(goal_attrs),
        "verbal_budget": verbal_budget,
        "opt_exceeds_budget": opt_exceeds_budget,
        "has_single_val_group": has_single_val_group,
        "has_empty_goal_opts": len(goal_opts) == 0,
        "has_unmatched_goal_opt": bool(unmatched_opts),
        "has_bracket_blocked_goal_opt": bool(bracket_blocked_opts),
        "has_unmatched_attr": bool(unmatched_attrs),
        "has_inst_attr_swap": has_inst_attr_swap,
        "has_empty_attr": has_empty_attr,
        "any_underspecified_official_persona": any_underspecified,
        "official_option_cues": cue_classes,
        "quality_flags": quality_flags,
        "v1_structurally_clean": (
            bool(full_inst.strip())
            and not has_inst_attr_swap
            and not has_empty_attr
            and len(goal_opts) > 0
            and not unmatched_opts
            and not bracket_blocked_opts
            and not unmatched_attrs
        ),
    }


def build_title_clusters(
    items: Sequence[Mapping[str, Any]],
    *,
    near_dup_jaccard: float = 0.80,
) -> dict[str, dict[str, Any]]:
    """Group items with identical or near-duplicate normalized titles (same category).

    Returns mapping ``task_id -> {"cluster_id": str, "cluster_size": int, "match_type": str}``.
    """
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    norm_titles = [normalize_title(str(it.get("title") or "")) for it in items]
    exact_groups: dict[str, list[int]] = defaultdict(list)
    by_category: dict[str, list[int]] = defaultdict(list)
    for idx, it in enumerate(items):
        nt = norm_titles[idx]
        if nt:
            exact_groups[nt].append(idx)
        by_category[str(it.get("category") or "")].append(idx)

    exact_linked: set[int] = set()
    for indices in exact_groups.values():
        if len(indices) > 1:
            base = indices[0]
            for other in indices[1:]:
                union(base, other)
            exact_linked.update(indices)

    # Near-duplicate grouping within each category using bigram inverted index + length filter.
    near_linked: set[int] = set()
    for indices in by_category.values():
        if len(indices) <= 1:
            continue
        # Deduplicate exact-title representatives before pairwise near-dup check.
        reps: list[int] = []
        seen_nt: set[str] = set()
        for idx in indices:
            nt = norm_titles[idx]
            if not nt or nt in seen_nt:
                continue
            seen_nt.add(nt)
            reps.append(idx)
        if len(reps) <= 1:
            continue
        bgs = {idx: char_bigrams(norm_titles[idx]) for idx in reps}
        # Rare/anchor bigram posting list to avoid O(m^2) on large categories.
        postings: dict[str, list[int]] = defaultdict(list)
        for idx in reps:
            for bg in bgs[idx]:
                postings[bg].append(idx)
        candidate_counts: dict[tuple[int, int], int] = defaultdict(int)
        for plist in postings.values():
            if len(plist) > 80:
                continue
            for i in range(len(plist)):
                a = plist[i]
                for j in range(i + 1, len(plist)):
                    b = plist[j]
                    pair = (a, b) if a < b else (b, a)
                    candidate_counts[pair] += 1
        for (a, b), shared in candidate_counts.items():
            la, lb = len(bgs[a]), len(bgs[b])
            if la == 0 or lb == 0:
                continue
            if min(la, lb) / max(la, lb) < near_dup_jaccard:
                continue
            if shared / (la + lb - shared) >= near_dup_jaccard:
                union(a, b)
                near_linked.add(a)
                near_linked.add(b)

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        clusters[find(idx)].append(idx)

    result: dict[str, dict[str, Any]] = {}
    for root, members in clusters.items():
        asins = sorted(str(items[i]["asin"]) for i in members)
        cid = f"tc_{hashlib.sha1(asins[0].encode('utf-8')).hexdigest()[:10]}"
        size = len(members)
        for i in members:
            tid = str(items[i]["asin"])
            if size == 1:
                mtype = "unique"
            elif i in exact_linked and i not in near_linked:
                mtype = "exact_title_dup"
            else:
                mtype = "near_or_exact_title_cluster"
            result[tid] = {
                "cluster_id": cid,
                "cluster_size": size,
                "match_type": mtype,
            }
    return result


def load_teacher_single_raw_ids(sqlite_paths: Sequence[Path]) -> set[str]:
    ids: set[str] = set()
    for db_path in sqlite_paths:
        if not db_path.exists():
            continue
        conn = sqlite3.connect(str(db_path))
        try:
            cur = conn.cursor()
            tables = {row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table in ("tasks", "attempts"):
                if table in tables:
                    cols = {row[1] for row in cur.execute(f"PRAGMA table_info({table})")}
                    if "task_id" in cols:
                        for (tid,) in cur.execute(f"SELECT DISTINCT task_id FROM {table} WHERE task_id IS NOT NULL"):
                            ids.add(str(tid))
        finally:
            conn.close()
    return ids


def load_teacher_sp_failure_profiles(
    sqlite_path: Path,
    *,
    filter_task_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read per-task attempt counts and last model-attempt failure mode from teacher_raw/single_persona."""
    profiles: dict[str, dict[str, Any]] = {}
    if not sqlite_path.exists():
        return profiles
    base_dir = sqlite_path.parent
    infra_statuses = {
        "provider_config_error",
        "infrastructure_interrupted",
        "environment_fatal_error",
    }
    conn = sqlite3.connect(str(sqlite_path))
    try:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT task_id, teacher_attempt, status, artifact_path, finished_at
            FROM attempts
            ORDER BY task_id, teacher_attempt, finished_at
            """
        ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            tid = str(row["task_id"])
            if filter_task_ids is not None and tid not in filter_task_ids:
                continue
            grouped[tid].append(dict(row))
        for tid, attempts in grouped.items():
            model_attempts = [a for a in attempts if str(a.get("status") or "") not in infra_statuses]
            target_attempts = model_attempts or attempts
            any_finished = False
            any_target_purchased = False
            last_bucket = "unknown"
            last_status = str(target_attempts[-1].get("status") or "")
            last_metrics: dict[str, Any] = {}

            for att in target_attempts:
                art_rel = att.get("artifact_path")
                if not art_rel:
                    continue
                art_path = base_dir / str(art_rel)
                if not art_path.is_file():
                    continue
                payload = json.loads(art_path.read_text(encoding="utf-8"))
                metrics = payload.get("reward_metrics") or {}
                tp = payload.get("terminal_purchase") or {}
                purchased_asin = str(tp.get("asin") or tp.get("purchased_asin") or "")
                if metrics.get("r_finish") == 1.0:
                    any_finished = True
                    if purchased_asin == tid:
                        any_target_purchased = True
                if att is target_attempts[-1]:
                    last_metrics = metrics
                    if metrics.get("r_finish") == 1.0:
                        if purchased_asin == tid:
                            last_bucket = "target_purchased_spec_or_price_fail"
                        else:
                            last_bucket = "wrong_item_purchased"
                    else:
                        last_bucket = f"process_fail:{att.get('status') or 'unfinished'}"

            profiles[tid] = {
                "n_teacher_sp_attempts": len(model_attempts),
                "any_finished": any_finished,
                "any_target_purchased": any_target_purchased,
                "last_failure_bucket": last_bucket,
                "last_status": last_status,
                "last_r_category": last_metrics.get("r_category"),
                "last_r_attribute": last_metrics.get("r_attribute"),
                "last_r_option": last_metrics.get("r_option"),
                "last_r_price": last_metrics.get("r_price"),
            }
    finally:
        conn.close()
    return profiles


def _proportional_quotas(counts: Mapping[str, int], target: int, *, min_per_key: int = 0) -> dict[str, int]:
    """Allocate integer quotas summing to target proportional to counts (largest remainder)."""
    keys = sorted(counts.keys())
    total = sum(counts.values())
    if total == 0 or target <= 0:
        return {k: 0 for k in keys}
    quotas = {k: min(min_per_key, counts[k]) for k in keys}
    remaining = target - sum(quotas.values())
    if remaining < 0:
        # Fallback if min_per_key * len(keys) > target
        quotas = {k: 0 for k in keys}
        remaining = target
    raw = {k: remaining * counts[k] / total for k in keys}
    for k in keys:
        quotas[k] += int(raw[k])
    left = target - sum(quotas.values())
    remainders = sorted(keys, key=lambda k: (-(raw[k] - int(raw[k])), -counts[k], k))
    for k in remainders:
        if left <= 0:
            break
        quotas[k] += 1
        left -= 1
    return quotas


def stratified_cluster_sample(
    candidates: Sequence[Mapping[str, Any]],
    *,
    target_n: int,
    domain_weights: Mapping[str, int],
    target_multi_opt_ratio: float,
    blocked_clusters: set[str],
    seed: int,
    min_per_domain: int = 0,
) -> list[dict[str, Any]]:
    """Deterministically sample cluster-disjoint tasks stratified by (domain_zh, is_multi_opt)."""
    rng = random.Random(seed)
    eligible = [dict(c) for c in candidates if c["title_cluster_id"] not in blocked_clusters]
    rng.shuffle(eligible)

    by_domain_multi: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_domain_multi[(str(row["domain_zh"]), bool(row["is_multi_opt"]))].append(row)

    domain_quotas = _proportional_quotas(domain_weights, target_n, min_per_key=min_per_domain)
    selected: list[dict[str, Any]] = []
    used_clusters = set(blocked_clusters)

    def pick_from_bucket(bucket: list[dict[str, Any]], count: int) -> int:
        taken = 0
        while bucket and taken < count:
            row = bucket.pop()
            cid = str(row["title_cluster_id"])
            if cid in used_clusters:
                continue
            used_clusters.add(cid)
            selected.append(row)
            taken += 1
        return taken

    # First pass: fulfill domain x multi_opt quotas.
    for domain in sorted(domain_quotas.keys()):
        dq = domain_quotas[domain]
        if dq <= 0:
            continue
        want_multi = round(dq * target_multi_opt_ratio)
        want_single = dq - want_multi
        got_multi = pick_from_bucket(by_domain_multi[(domain, True)], want_multi)
        got_single = pick_from_bucket(by_domain_multi[(domain, False)], want_single)
        shortfall = dq - (got_multi + got_single)
        if shortfall > 0:
            shortfall -= pick_from_bucket(by_domain_multi[(domain, False)], shortfall)
        if shortfall > 0:
            pick_from_bucket(by_domain_multi[(domain, True)], shortfall)

    # Second pass: top up any residual shortfall from remaining eligible pool.
    if len(selected) < target_n:
        for row in eligible:
            if len(selected) >= target_n:
                break
            cid = str(row["title_cluster_id"])
            if cid in used_clusters:
                continue
            used_clusters.add(cid)
            selected.append(row)

    blocked_clusters.update(used_clusters)
    return selected


def select_pilot_30_sources(
    candidates: Sequence[Mapping[str, Any]],
    *,
    domain_weights: Mapping[str, int],
    blocked_clusters: set[str],
    seed: int = 20261208,
) -> list[dict[str, Any]]:
    """Select 30 diverse Rem-TRAIN-single source tasks for the WP3 conversion pilot.

    Ensures:
    - All 9 domains covered (>= 2 per domain)
    - Mix of 1-opt (~19), 2-opt (~9), and >=3-opt (>=2)
    - Includes price-jump (`opt_exceeds_budget`) and single-value-group edge cases
    - Cluster-disjoint from all blocked clusters (TEST, official TRAIN-SP, Fresh Holdout)
    """
    rng = random.Random(seed)
    eligible = [dict(c) for c in candidates if c["title_cluster_id"] not in blocked_clusters]
    rng.shuffle(eligible)

    domain_quotas = _proportional_quotas(domain_weights, 30, min_per_key=2)
    selected: list[dict[str, Any]] = []
    used_clusters = set(blocked_clusters)
    domain_remaining = dict(domain_quotas)

    def try_take(row: dict[str, Any]) -> bool:
        cid = str(row["title_cluster_id"])
        dom = str(row["domain_zh"])
        if cid in used_clusters or domain_remaining.get(dom, 0) <= 0:
            return False
        used_clusters.add(cid)
        domain_remaining[dom] -= 1
        selected.append(row)
        return True

    # 1. Guarantee >= 2 tasks with >= 3 goal options (high-complexity multi-spec coverage).
    three_plus = [r for r in eligible if r["n_goal_opts"] >= 3]
    taken_3plus = 0
    for row in three_plus:
        if taken_3plus >= 2:
            break
        if try_take(row):
            taken_3plus += 1

    # 2. Guarantee >= 4 price-jump (opt_exceeds_budget) tasks across distinct domains.
    price_jump = [r for r in eligible if r["opt_exceeds_budget"] and r["n_goal_opts"] >= 2] + [
        r for r in eligible if r["opt_exceeds_budget"] and r["n_goal_opts"] == 1
    ]
    taken_pj = sum(1 for r in selected if r["opt_exceeds_budget"])
    pj_domains = {str(r["domain_zh"]) for r in selected if r["opt_exceeds_budget"]}
    for row in price_jump:
        if taken_pj >= 5:
            break
        if str(row["domain_zh"]) in pj_domains and taken_pj < 4:
            continue
        if try_take(row):
            taken_pj += 1
            pj_domains.add(str(row["domain_zh"]))

    # 3. Guarantee >= 2 single-value option group tasks (important UI edge case).
    single_val = [r for r in eligible if r["has_single_val_group"]]
    taken_sv = sum(1 for r in selected if r["has_single_val_group"])
    for row in single_val:
        if taken_sv >= 2:
            break
        if try_take(row):
            taken_sv += 1

    # 4. Fill remaining domain quotas targeting ~11 total multi-opt (~36.7%) and rich attributes.
    target_multi = 11
    current_multi = sum(1 for r in selected if r["is_multi_opt"])
    multi_pool = [r for r in eligible if r["is_multi_opt"]]
    for row in multi_pool:
        if current_multi >= target_multi:
            break
        if try_take(row):
            current_multi += 1

    # 5. Fill remaining slots with single-opt tasks (prefer varied attribute counts >= 2).
    single_pool = sorted(
        [r for r in eligible if not r["is_multi_opt"]],
        key=lambda r: (0 if r["n_goal_attrs"] >= 2 else 1),
    )
    for row in single_pool:
        if len(selected) >= 30:
            break
        try_take(row)

    # Final safety fallback if any domain had fewer single-opt candidates.
    for row in eligible:
        if len(selected) >= 30:
            break
        try_take(row)

    blocked_clusters.update(used_clusters)
    return selected


def select_hard_slice(
    never_trained_tf_records: Sequence[Mapping[str, Any]],
    *,
    target_n: int = 100,
    seed: int = 20261208,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Screen & select ~100 Hard-Slice tasks from never-student-trained Teacher-all-failed TRAIN-SP.

    Returns ``(selected_tasks, excluded_tasks_with_reasons)``.
    """
    clean_pool: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for rec in never_trained_tf_records:
        reasons: list[str] = []
        if rec.get("has_bracket_blocked_goal_opt"):
            reasons.append("v1_bracket_blocked_goal_option")
        if rec.get("has_unmatched_goal_opt"):
            reasons.append("unmatched_goal_option")
        if rec.get("has_unmatched_attr"):
            reasons.append("unmatched_goal_attribute")
        if rec.get("any_underspecified_official_persona"):
            reasons.append("truly_underspecified_official_persona")
        if rec.get("has_empty_goal_opts"):
            reasons.append("empty_goal_options")
        if rec.get("has_inst_attr_swap"):
            reasons.append("instruction_attribute_swap")
        if rec.get("has_empty_attr"):
            reasons.append("empty_attribute_entry")
        if reasons:
            excluded.append({
                "task_id": rec["task_id"],
                "domain_zh": rec["domain_zh"],
                "n_goal_opts": rec["n_goal_opts"],
                "exclusion_reasons": reasons,
                "disposition": "retained_in_train_pool_v2_with_quality_flags",
            })
        else:
            clean_pool.append(dict(rec))

    rng = random.Random(seed)
    rng.shuffle(clean_pool)

    # Stratify across all 9 domains and target ~45% multi-option + mix of Teacher failure buckets.
    domain_counts = Counter(str(r["domain_zh"]) for r in clean_pool)
    domain_quotas = _proportional_quotas(domain_counts, min(target_n, len(clean_pool)), min_per_key=4)

    by_key: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    for row in clean_pool:
        by_key[(str(row["domain_zh"]), bool(row["is_multi_opt"]))].append(row)

    # Within each bucket, sort to interleave failure buckets evenly (target_purchased vs wrong_item vs process_fail).
    for key, bucket in by_key.items():
        bucket.sort(key=lambda r: (
            0 if r.get("last_failure_bucket") == "target_purchased_spec_or_price_fail"
            else 1 if r.get("last_failure_bucket") == "wrong_item_purchased"
            else 2,
            -(r.get("n_teacher_sp_attempts") or 0),
            r["task_id"],
        ))
        # Interleave halves so sampling pulls both target-reached and wrong-item failures.
        mid = len(bucket) // 2
        interleaved: list[dict[str, Any]] = []
        left, right = bucket[:mid], bucket[mid:]
        for i in range(max(len(left), len(right))):
            if i < len(left):
                interleaved.append(left[i])
            if i < len(right):
                interleaved.append(right[i])
        by_key[key] = interleaved

    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    used_clusters: set[str] = set()

    def pull(bucket: list[dict[str, Any]], count: int) -> int:
        taken = 0
        while bucket and taken < count:
            row = bucket.pop(0)
            tid = str(row["task_id"])
            cid = str(row["title_cluster_id"])
            if tid in used_ids or cid in used_clusters:
                continue
            used_ids.add(tid)
            used_clusters.add(cid)
            selected.append(row)
            taken += 1
        return taken

    for domain in sorted(domain_quotas.keys()):
        dq = domain_quotas[domain]
        want_multi = round(dq * 0.45)
        want_single = dq - want_multi
        got_m = pull(by_key[(domain, True)], want_multi)
        got_s = pull(by_key[(domain, False)], want_single)
        shortfall = dq - (got_m + got_s)
        if shortfall > 0:
            shortfall -= pull(by_key[(domain, False)], shortfall)
        if shortfall > 0:
            pull(by_key[(domain, True)], shortfall)

    if len(selected) < min(target_n, len(clean_pool)):
        for row in clean_pool:
            if len(selected) >= target_n:
                break
            tid = str(row["task_id"])
            cid = str(row["title_cluster_id"])
            if tid in used_ids or cid in used_clusters:
                continue
            used_ids.add(tid)
            used_clusters.add(cid)
            selected.append(row)

    return selected, excluded


@dataclass
class IsolationReport:
    ok: bool
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violation_count": len(self.violations),
            "violations": self.violations,
            "checks": self.checks,
        }


def verify_governance_isolation(
    records: Sequence[Mapping[str, Any]],
    *,
    derived_tasks: Sequence[Mapping[str, Any]] | None = None,
) -> IsolationReport:
    """Verify task_id disjointness, title-cluster isolation, historical exposure, and derived lineage."""
    violations: list[str] = []
    checks: dict[str, dict[str, Any]] = {}

    # 1. Every task_id must appear once and carry a valid role.
    seen_ids: dict[str, str] = {}
    role_ids: dict[str, set[str]] = defaultdict(set)
    role_clusters: dict[str, set[str]] = defaultdict(set)
    by_id: dict[str, Mapping[str, Any]] = {}
    duplicate_ids: list[str] = []
    invalid_roles: list[str] = []

    for rec in records:
        tid = str(rec["task_id"])
        role = str(rec["governance_role"])
        if tid in seen_ids:
            duplicate_ids.append(tid)
        seen_ids[tid] = role
        by_id[tid] = rec
        if role not in ALL_GOVERNANCE_ROLES:
            invalid_roles.append(f"{tid}:{role}")
        role_ids[role].add(tid)
        role_clusters[role].add(str(rec["title_cluster_id"]))

    if duplicate_ids:
        violations.append(f"duplicate task_id in registry: {len(duplicate_ids)}")
    if invalid_roles:
        violations.append(f"invalid governance_role entries: {invalid_roles[:5]}")
    checks["unique_task_ids"] = {
        "passed": not duplicate_ids and not invalid_roles,
        "total_records": len(records),
        "duplicate_count": len(duplicate_ids),
    }

    # 2. Pairwise task_id disjointness across all roles (guaranteed if unique, double-check explicitly).
    id_overlaps: dict[str, int] = {}
    roles_present = sorted(role_ids.keys())
    for i, r1 in enumerate(roles_present):
        for r2 in roles_present[i + 1 :]:
            ov = len(role_ids[r1] & role_ids[r2])
            if ov:
                id_overlaps[f"{r1}__x__{r2}"] = ov
                violations.append(f"task_id overlap between {r1} and {r2}: {ov}")
    checks["pairwise_task_id_disjoint"] = {"passed": not id_overlaps, "overlaps": id_overlaps}

    # 3. Title-cluster isolation for all newly reserved/frozen Rem-TRAIN-single evaluation/holdout roles.
    cluster_pairs_to_enforce = [
        ("reserved_fresh_holdout_source", "milestone_test_1343"),
        ("reserved_fresh_holdout_source", "rem_test_single_116"),
        ("reserved_fresh_holdout_source", "pilot_30_source"),
        ("reserved_fresh_holdout_source", "dev_sp_256_v1"),
        ("reserved_fresh_holdout_source", "dev_sp_256_v1_1"),
        ("reserved_fresh_holdout_source", "dev_sp_256_candidate_source"),
        ("reserved_fresh_holdout_source", "hard_slice_candidate"),
        ("reserved_fresh_holdout_source", "train_pool_v2_official_sp"),
        ("reserved_fresh_holdout_source", "train_pool_v2_single_unallocated"),
        ("pilot_30_source", "milestone_test_1343"),
        ("pilot_30_source", "rem_test_single_116"),
        ("pilot_30_source", "dev_sp_256_v1"),
        ("pilot_30_source", "dev_sp_256_v1_1"),
        ("pilot_30_source", "dev_sp_256_candidate_source"),
        ("pilot_30_source", "hard_slice_candidate"),
        ("pilot_30_source", "train_pool_v2_official_sp"),
        ("pilot_30_source", "train_pool_v2_single_unallocated"),
        ("dev_sp_256_v1", "milestone_test_1343"),
        ("dev_sp_256_v1", "rem_test_single_116"),
        ("dev_sp_256_v1", "dev_sp_256_candidate_source"),
        ("dev_sp_256_v1", "hard_slice_candidate"),
        ("dev_sp_256_v1", "train_pool_v2_official_sp"),
        ("dev_sp_256_v1", "train_pool_v2_single_unallocated"),
        ("dev_sp_256_v1_1", "milestone_test_1343"),
        ("dev_sp_256_v1_1", "rem_test_single_116"),
        ("dev_sp_256_v1_1", "dev_sp_256_candidate_source"),
        ("dev_sp_256_v1_1", "hard_slice_candidate"),
        ("dev_sp_256_v1_1", "train_pool_v2_official_sp"),
        ("dev_sp_256_v1_1", "train_pool_v2_single_unallocated"),
        ("dev_sp_256_candidate_source", "milestone_test_1343"),
        ("dev_sp_256_candidate_source", "rem_test_single_116"),
        ("dev_sp_256_candidate_source", "hard_slice_candidate"),
        ("dev_sp_256_candidate_source", "train_pool_v2_official_sp"),
        ("dev_sp_256_candidate_source", "train_pool_v2_single_unallocated"),
        ("hard_slice_candidate", "train_pool_v2_official_sp"),
        ("hard_slice_candidate", "train_pool_v2_single_unallocated"),
    ]
    cluster_overlaps: dict[str, int] = {}
    for r1, r2 in cluster_pairs_to_enforce:
        ov = len(role_clusters.get(r1, set()) & role_clusters.get(r2, set()))
        if ov:
            cluster_overlaps[f"{r1}__x__{r2}"] = ov
            violations.append(f"title_cluster overlap between {r1} and {r2}: {ov}")
    checks["title_cluster_isolation"] = {
        "passed": not cluster_overlaps,
        "checked_pairs": len(cluster_pairs_to_enforce),
        "overlaps": cluster_overlaps,
    }

    # 4. Exposure hygiene rules.
    exposure_errors: list[str] = []
    for role in STRICT_UNTOUCHED_ROLES:
        for tid in role_ids.get(role, set()):
            rec = by_id[tid]
            if rec.get("official_split") != "train" or rec.get("has_official_persona"):
                exposure_errors.append(f"{role}:{tid}:not_rem_train_single")
            if rec.get("in_frozen_sft") or rec.get("in_grpo_u50") or rec.get("in_teacher_single_raw"):
                exposure_errors.append(f"{role}:{tid}:historical_exposure")
    for tid in role_ids.get("hard_slice_candidate", set()):
        rec = by_id[tid]
        if rec.get("in_frozen_sft") or rec.get("in_grpo_u50"):
            exposure_errors.append(f"hard_slice_candidate:{tid}:student_trained")
        if (
            rec.get("role_status") != "hard_slice_cluster_sibling_quarantine"
            and rec.get("sft_pool") != "teacher_failed_598"
        ):
            exposure_errors.append(f"hard_slice_candidate:{tid}:not_teacher_failed_598")
    if exposure_errors:
        violations.extend(exposure_errors[:10])
    checks["exposure_hygiene"] = {
        "passed": not exposure_errors,
        "error_count": len(exposure_errors),
        "sample_errors": exposure_errors[:10],
    }

    # 5. Derived-task lineage verification (optional, used whenever pilot/dev tasks are validated).
    derived_errors: list[str] = []
    if derived_tasks is not None:
        source_roles_seen: dict[str, set[str]] = defaultdict(set)
        for item in derived_tasks:
            src_id = str(item.get("source_task_id") or item.get("task_id") or "")
            d_role = str(item.get("derived_role") or "")
            if src_id not in by_id:
                derived_errors.append(f"unknown_source_task_id:{src_id}")
                continue
            reg_role = str(by_id[src_id]["governance_role"])
            source_roles_seen[src_id].add(d_role)
            if reg_role in ("milestone_test_1343", "rem_test_single_116", "reserved_fresh_holdout_source"):
                if d_role != reg_role:
                    derived_errors.append(f"protected_source_consumed:{src_id}:reg={reg_role}:derived={d_role}")
            if d_role == "pilot_30" and reg_role != "pilot_30_source":
                derived_errors.append(f"pilot_role_mismatch:{src_id}:reg={reg_role}")
            if d_role == "dev_sp_256" and reg_role not in (
                "dev_sp_256_v1",
                "dev_sp_256_v1_1",
                "dev_sp_256_candidate_source",
                "pilot_30_source",
            ):
                derived_errors.append(f"dev_role_mismatch:{src_id}:reg={reg_role}")
        for src_id, droles in source_roles_seen.items():
            if len(droles) > 1:
                derived_errors.append(f"multi_role_derived_conflict:{src_id}:{sorted(droles)}")
        if derived_errors:
            violations.extend(derived_errors[:10])
        checks["derived_lineage"] = {
            "passed": not derived_errors,
            "checked_derived": len(derived_tasks),
            "error_count": len(derived_errors),
            "sample_errors": derived_errors[:10],
        }

    return IsolationReport(ok=not violations, checks=checks, violations=violations)


def load_catalog(catalog_path: Path) -> list[dict[str, Any]]:
    if str(catalog_path).endswith(".gz"):
        with gzip.open(catalog_path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(catalog_path.read_text(encoding="utf-8"))


def load_manifest_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping) and "tasks" in payload:
        return [str(t["task_id"]) for t in payload["tasks"]]
    if isinstance(payload, list):
        return [str(t["task_id"] if isinstance(t, Mapping) else t) for t in payload]
    raise ValueError(f"Unexpected manifest structure in {path}")


def load_exposure_matrix_csv(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows[str(row["asin"])] = {
                "sft_pool": row["sft_pool"],
                "in_frozen_sft": row["in_frozen_sft"] == "True",
                "in_grpo_u50": row["in_any_grpo"] == "True",
                "in_teacher_single_raw": row["in_teacher_single_raw"] == "True",
                "n_teacher_sp_attempts": int(row["n_teacher_sp_attempts"] or 0),
                "never_trained_any_model": row["never_trained_any_model"] == "True",
            }
    return rows


def build_governance_state(
    *,
    catalog_path: Path,
    manifest_dir: Path,
    fixed128_path: Path,
    train_exposure_csv: Path,
    teacher_single_sqlite_paths: Sequence[Path],
    teacher_sp_sqlite_path: Path,
    fresh_holdout_reserve_n: int = 400,
    dev_primary_n: int = 256,
    dev_backup_n: int = 64,
    hard_slice_n: int = 100,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Build complete Phase II Stage 0A governance registry, candidate pools, and isolation report."""
    items = load_catalog(catalog_path)
    test_sp_ids = set(load_manifest_ids(manifest_dir / "test_single_persona.json"))
    train_sp_ids = set(load_manifest_ids(manifest_dir / "train_single_persona.json"))
    test_single_ids = set(load_manifest_ids(manifest_dir / "test_single.json"))
    train_single_ids = set(load_manifest_ids(manifest_dir / "train_single.json"))
    fixed128_ids = set(load_manifest_ids(fixed128_path))

    train_exposure = load_exposure_matrix_csv(train_exposure_csv)
    teacher_single_raw_ids = load_teacher_single_raw_ids(teacher_single_sqlite_paths)
    tf_task_ids = {
        tid for tid, exp in train_exposure.items() if exp["sft_pool"] == "teacher_failed_598"
    }
    teacher_sp_profiles = load_teacher_sp_failure_profiles(
        teacher_sp_sqlite_path, filter_task_ids=tf_task_ids
    )
    title_clusters = build_title_clusters(items, near_dup_jaccard=0.80)

    # Identify clusters present in official TEST or official TRAIN-SP so newly reserved pools stay cluster-clean.
    official_sp_or_test_clusters: set[str] = set()
    test_sp_domain_weights: Counter[str] = Counter()
    test_sp_multi_count = 0

    records: list[dict[str, Any]] = []
    for source_index, item in enumerate(items):
        tid = str(item["asin"])
        tag = str(item.get("tag") or "")
        official_split = "test" if tid in test_single_ids else "train"
        qual = inspect_catalog_item_quality(item)
        cluster_info = title_clusters[tid]
        cid = cluster_info["cluster_id"]

        exp = train_exposure.get(tid)
        if tid in test_sp_ids:
            sft_pool = "test_sp_1343"
            in_frozen_sft = False
            in_grpo_u50 = False
            in_teacher_single_raw = tid in teacher_single_raw_ids
            n_sp_attempts = 0
            official_sp_or_test_clusters.add(cid)
            test_sp_domain_weights[str(item.get("domain_zh") or "")] += 1
            if qual["is_multi_opt"]:
                test_sp_multi_count += 1
        elif tid in test_single_ids:
            sft_pool = "rem_test_single_116"
            in_frozen_sft = False
            in_grpo_u50 = False
            in_teacher_single_raw = tid in teacher_single_raw_ids
            n_sp_attempts = 0
            official_sp_or_test_clusters.add(cid)
        elif tid in train_sp_ids and exp is not None:
            sft_pool = exp["sft_pool"]
            in_frozen_sft = exp["in_frozen_sft"]
            in_grpo_u50 = exp["in_grpo_u50"]
            in_teacher_single_raw = exp["in_teacher_single_raw"] or (tid in teacher_single_raw_ids)
            n_sp_attempts = exp["n_teacher_sp_attempts"]
            official_sp_or_test_clusters.add(cid)
        else:
            sft_pool = "rem_train_single"
            in_frozen_sft = False
            in_grpo_u50 = False
            in_teacher_single_raw = tid in teacher_single_raw_ids
            n_sp_attempts = 0

        sp_prof = teacher_sp_profiles.get(tid, {})
        records.append({
            "task_id": tid,
            "source_index": source_index,
            "tag": tag,
            "official_split": official_split,
            "domain_zh": str(item.get("domain_zh") or ""),
            "category": str(item.get("category") or ""),
            "title": str(item.get("title") or ""),
            "title_cluster_id": cid,
            "title_cluster_size": cluster_info["cluster_size"],
            "title_cluster_match_type": cluster_info["match_type"],
            "sft_pool": sft_pool,
            "in_fixed128": tid in fixed128_ids,
            "in_frozen_sft": in_frozen_sft,
            "in_grpo_u50": in_grpo_u50,
            "in_teacher_sp_raw": n_sp_attempts > 0,
            "n_teacher_sp_attempts": n_sp_attempts,
            "in_teacher_single_raw": in_teacher_single_raw,
            "last_failure_bucket": sp_prof.get("last_failure_bucket"),
            "any_teacher_sp_target_purchased": sp_prof.get("any_target_purchased", False),
            **qual,
            "governance_role": "",
            "role_status": "",
            "role_notes": "",
        })

    # Verify manifest alignment against Catalog-Fine.
    assert len(records) == len(train_single_ids) + len(test_single_ids)

    # Identify clusters touched by official TEST, official TRAIN-SP, or historical teacher_raw/single.
    teacher_single_clusters = {
        rec["title_cluster_id"] for rec in records if rec["in_teacher_single_raw"]
    }
    test_multi_ratio = test_sp_multi_count / max(1, len(test_sp_ids))
    clean_rem_train_candidates = [
        rec for rec in records
        if rec["sft_pool"] == "rem_train_single"
        and not rec["in_teacher_single_raw"]
        and rec["v1_structurally_clean"]
        and rec["title_cluster_id"] not in official_sp_or_test_clusters
        and rec["title_cluster_id"] not in teacher_single_clusters
    ]

    # Allocate in strict priority order, blocking entire title clusters at each step:
    # 1) Fresh Holdout source reservation (strictly isolated first!)
    blocked_clusters = set(official_sp_or_test_clusters)
    fresh_holdout_selected = stratified_cluster_sample(
        clean_rem_train_candidates,
        target_n=fresh_holdout_reserve_n,
        domain_weights=test_sp_domain_weights,
        target_multi_opt_ratio=test_multi_ratio,
        blocked_clusters=blocked_clusters,
        seed=seed + 101,
        min_per_domain=15,
    )
    fresh_holdout_ids = {r["task_id"] for r in fresh_holdout_selected}

    # 2) Pilot-30 sources (diverse 30 tasks for WP3 conversion pilot)
    pilot_30_selected = select_pilot_30_sources(
        clean_rem_train_candidates,
        domain_weights=test_sp_domain_weights,
        blocked_clusters=blocked_clusters,
        seed=seed + 202,
    )
    pilot_30_ids = {r["task_id"] for r in pilot_30_selected}

    # 3) Dev-SP-256 candidate sources (256 primary + 64 stratified backup = 320 reserved, NOT generated/frozen!)
    # Sample primary (256) and backup (64) separately so BOTH cover all 9 domains proportionally.
    dev_primary_selected = stratified_cluster_sample(
        clean_rem_train_candidates,
        target_n=dev_primary_n,
        domain_weights=test_sp_domain_weights,
        target_multi_opt_ratio=test_multi_ratio,
        blocked_clusters=blocked_clusters,
        seed=seed + 303,
        min_per_domain=10,
    )
    dev_backup_selected = stratified_cluster_sample(
        clean_rem_train_candidates,
        target_n=dev_backup_n,
        domain_weights=test_sp_domain_weights,
        target_multi_opt_ratio=test_multi_ratio,
        blocked_clusters=blocked_clusters,
        seed=seed + 304,
        min_per_domain=3,
    )
    dev_primary_ids = {r["task_id"] for r in dev_primary_selected}
    dev_backup_ids = {r["task_id"] for r in dev_backup_selected}

    # 4) Hard-Slice (~100) from never-student-trained official TRAIN-SP Teacher-all-failed (533 pool)
    never_trained_tf = [
        rec for rec in records
        if rec["sft_pool"] == "teacher_failed_598"
        and not rec["in_frozen_sft"]
        and not rec["in_grpo_u50"]
    ]
    hard_slice_selected, hard_slice_excluded = select_hard_slice(
        never_trained_tf,
        target_n=hard_slice_n,
        seed=seed + 404,
    )
    hard_slice_ids = {r["task_id"] for r in hard_slice_selected}

    # Note: Fresh Holdout clusters must also stay disjoint from train_pool_v2_single_unallocated.
    # For any non-selected Rem-TRAIN-single item sharing a title cluster with Fresh Holdout,
    # pull it into Fresh Holdout quarantine (or note cluster reservation) — even better:
    # only sample Fresh Holdout from singleton clusters or block cluster siblings from training!
    # Let's check if any Fresh Holdout selected item has cluster_size > 1; if so, keep cluster_size==1
    # preference or quarantine siblings. Let's enforce singleton-or-quarantined cleanly right here:
    holdout_clusters = {r["title_cluster_id"] for r in fresh_holdout_selected}
    for rec in records:
        tid = rec["task_id"]
        if tid in test_sp_ids:
            rec["governance_role"] = "milestone_test_1343"
            rec["role_status"] = "protected_historical_anchor" if rec["in_fixed128"] else "protected_milestone_readonly"
            rec["role_notes"] = "Fixed-128 retired from daily accept/reject" if rec["in_fixed128"] else "Official TEST-SP milestone benchmark"
        elif tid in test_single_ids:
            rec["governance_role"] = "rem_test_single_116"
            rec["role_status"] = "protected_test_side_readonly"
            rec["role_notes"] = "Official TEST-side remaining single; excluded from train/dev expansion"
        elif tid in fresh_holdout_ids:
            rec["governance_role"] = "reserved_fresh_holdout_source"
            rec["role_status"] = "reserved_source_not_generated"
            rec["role_notes"] = "Isolated Fresh Holdout source; generation timing and final size TBD"
        elif rec["sft_pool"] == "rem_train_single" and rec["title_cluster_id"] in holdout_clusters:
            rec["governance_role"] = "reserved_fresh_holdout_source"
            rec["role_status"] = "reserved_cluster_sibling_quarantine"
            rec["role_notes"] = "Near-duplicate title sibling of Fresh Holdout source; quarantined from train/dev"
        elif tid in pilot_30_ids:
            rec["governance_role"] = "pilot_30_source"
            rec["role_status"] = "stage0a_pilot_selected"
            rec["role_notes"] = "WP3 30-task single->single_persona pilot source"
        elif tid in dev_primary_ids:
            rec["governance_role"] = "dev_sp_256_candidate_source"
            rec["role_status"] = "candidate_primary_not_generated"
            rec["role_notes"] = "Reserved primary candidate for Stage 0B Dev-SP-256 (awaiting pilot review)"
        elif tid in dev_backup_ids:
            rec["governance_role"] = "dev_sp_256_candidate_source"
            rec["role_status"] = "candidate_backup_not_generated"
            rec["role_notes"] = "Reserved stratified backup candidate for Stage 0B Dev-SP-256"
        elif tid in hard_slice_ids:
            rec["governance_role"] = "hard_slice_candidate"
            rec["role_status"] = "candidate_pending_cpu_env_verification"
            rec["role_notes"] = "Never-student-trained official TRAIN-SP Teacher-all-failed Hard-Slice"
        elif tid in train_sp_ids:
            rec["governance_role"] = "train_pool_v2_official_sp"
            rec["role_status"] = "available_train_pool"
            rec["role_notes"] = f"Official TRAIN-SP ({rec['sft_pool']}); preserved with quality/exposure flags"
        else:
            rec["governance_role"] = "train_pool_v2_single_unallocated"
            rec["role_status"] = "available_unallocated_single"
            rec["role_notes"] = "Unallocated Rem-TRAIN-single (includes historical teacher_raw/single & flagged items)"

    isolation = verify_governance_isolation(records)

    role_counts = Counter(r["governance_role"] for r in records)
    role_status_counts = Counter((r["governance_role"], r["role_status"]) for r in records)

    def summarize_subset(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(subset),
            "multi_opt_count": sum(1 for r in subset if r["is_multi_opt"]),
            "multi_opt_rate": round(sum(1 for r in subset if r["is_multi_opt"]) / max(1, len(subset)), 4),
            "n_goal_opts_dist": dict(sorted(Counter(r["n_goal_opts"] for r in subset).items())),
            "domain_dist": dict(sorted(Counter(r["domain_zh"] for r in subset).items())),
            "opt_exceeds_budget_count": sum(1 for r in subset if r["opt_exceeds_budget"]),
            "single_val_group_count": sum(1 for r in subset if r["has_single_val_group"]),
        }

    summary = {
        "schema_version": GOVERNANCE_SCHEMA_VERSION,
        "seed": seed,
        "catalog_total": len(records),
        "test_sp_reference_multi_opt_rate": round(test_multi_ratio, 4),
        "clean_untouched_rem_train_pool_size": len(clean_rem_train_candidates),
        "never_trained_teacher_failed_pool_size": len(never_trained_tf),
        "role_counts": dict(sorted(role_counts.items())),
        "role_status_counts": {f"{r}:{s}": c for (r, s), c in sorted(role_status_counts.items())},
        "pools": {
            "fresh_holdout_primary": summarize_subset([r for r in records if r["role_status"] == "reserved_source_not_generated"]),
            "fresh_holdout_quarantine_siblings": sum(1 for r in records if r["role_status"] == "reserved_cluster_sibling_quarantine"),
            "pilot_30_source": summarize_subset([r for r in records if r["governance_role"] == "pilot_30_source"]),
            "dev_sp_256_primary": summarize_subset([r for r in records if r["role_status"] == "candidate_primary_not_generated"]),
            "dev_sp_256_backup": summarize_subset([r for r in records if r["role_status"] == "candidate_backup_not_generated"]),
            "hard_slice_candidate": {
                **summarize_subset([r for r in records if r["governance_role"] == "hard_slice_candidate"]),
                "excluded_from_533_count": len(hard_slice_excluded),
                "failure_bucket_dist": dict(sorted(Counter(
                    str(r.get("last_failure_bucket") or "unknown")
                    for r in records if r["governance_role"] == "hard_slice_candidate"
                ).items())),
            },
        },
        "isolation_report": isolation.to_dict(),
    }

    return {
        "summary": summary,
        "records": records,
        "hard_slice_excluded": hard_slice_excluded,
        "isolation": isolation,
    }


DEFAULT_GOVERNANCE_REGISTRY_PATH = Path("experiments/phase2/governance/task_governance_registry.csv.gz")


class GovernanceLeakageViolation(ValueError):
    """Raised when a protected or unauthorized task_id attempts to enter SFT-V2."""


def load_governance_registry_index(
    registry_path: Path | str = DEFAULT_GOVERNANCE_REGISTRY_PATH,
) -> tuple[dict[str, dict[str, str]], str]:
    """Load the frozen Phase II governance registry CSV.GZ and return `(index_by_task_id, sha256)`."""
    path = Path(registry_path)
    raw_bytes = path.read_bytes()
    reg_sha = hashlib.sha256(raw_bytes).hexdigest()
    index: dict[str, dict[str, str]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            index[str(row["task_id"])] = dict(row)
    return index, reg_sha


REQUIRED_CONVERSION_PROOF_FIELDS = (
    "conversion_spec_version",
    "conversion_review_status",
    "conversion_manifest_sha256",
    "converted_task_sha256",
    "source_role",
)


def _validate_conversion_proof(task_id: str, proof: Mapping[str, Any] | None) -> str | None:
    """Return an error reason string if conversion proof is missing or invalid, else None."""
    if not isinstance(proof, Mapping):
        return "missing_conversion_proof_for_unallocated_single"
    for key in REQUIRED_CONVERSION_PROOF_FIELDS:
        val = proof.get(key)
        if not isinstance(val, str) or not val.strip():
            return f"invalid_conversion_proof_missing_{key}"
    if str(proof.get("conversion_review_status")).strip() != "approved":
        return f"conversion_proof_not_approved:{proof.get('conversion_review_status')}"
    if str(proof.get("source_role")).strip() != "train_pool_v2_single_unallocated":
        return f"conversion_proof_wrong_source_role:{proof.get('source_role')}"
    for sha_key in ("conversion_manifest_sha256", "converted_task_sha256"):
        sha_val = str(proof.get(sha_key) or "").strip()
        if len(sha_val) < 16 or not re.fullmatch(r"[0-9a-fA-F]+", sha_val):
            return f"conversion_proof_malformed_{sha_key}"
    if proof.get("task_id") is not None and str(proof["task_id"]).strip() != task_id:
        return "conversion_proof_task_id_mismatch"
    return None


def assert_sft_v2_task_ids_allowed(
    task_ids: Sequence[str],
    *,
    registry_path: Path | str = DEFAULT_GOVERNANCE_REGISTRY_PATH,
    allow_converted_single: bool = False,
    conversion_proofs: Mapping[str, Mapping[str, Any]] | None = None,
    expected_registry_sha256: str | None = None,
    forbid_version_a_touched: bool = True,
) -> dict[str, Any]:
    """Strict fail-closed Phase II governance gate for SFT-V2 candidates and training views.

    Rules:
      - Every task_id must exist in the frozen Phase II governance registry.
      - If `expected_registry_sha256` is supplied, registry SHA-256 must match verbatim.
      - Any task_id in EVAL_PROTECTED_ROLES (Dev, Hard-Slice + quarantined siblings, Pilot,
        Fresh Holdout, Milestone-TEST-1343, Rem-TEST-single) raises GovernanceLeakageViolation.
      - By default (`allow_converted_single=False`), ONLY `train_pool_v2_official_sp` is
        permitted as `single_persona` supervision.
      - Even when `allow_converted_single=True`, `train_pool_v2_single_unallocated` tasks are
        REJECTED fail-closed unless a valid, approved `conversion_proof` is supplied for each
        such task_id (a boolean flag alone NEVER admits unconverted TRAIN-single tasks!).
      - `available_unallocated_single_dev_rejected` and Version-A touched items are always rejected.
    """
    index, reg_sha = load_governance_registry_index(registry_path)
    if expected_registry_sha256 is not None and str(expected_registry_sha256).strip() != reg_sha:
        raise GovernanceLeakageViolation(
            f"GOVERNANCE_REGISTRY_SHA256_MISMATCH: expected={expected_registry_sha256}, actual={reg_sha}"
        )

    allowed_roles = {"train_pool_v2_official_sp"}
    if allow_converted_single:
        allowed_roles.add("train_pool_v2_single_unallocated")

    violations: list[dict[str, Any]] = []
    role_counts: Counter[str] = Counter()
    verified_converted_count = 0

    for raw_tid in task_ids:
        tid = str(raw_tid).strip()
        row = index.get(tid)
        if row is None:
            violations.append({"task_id": tid, "reason": "unknown_task_id_not_in_governance_registry"})
            continue
        role = str(row.get("governance_role") or "")
        status = str(row.get("role_status") or "")
        if role in EVAL_PROTECTED_ROLES:
            violations.append({"task_id": tid, "governance_role": role, "role_status": status, "reason": "protected_eval_or_holdout_role"})
            continue
        if role not in allowed_roles:
            violations.append({"task_id": tid, "governance_role": role, "role_status": status, "reason": "unauthorized_pool_for_single_persona_sft_v2"})
            continue
        if status == "available_unallocated_single_dev_rejected":
            violations.append({"task_id": tid, "governance_role": role, "role_status": status, "reason": "dev_rejected_single_forbidden"})
            continue
        if forbid_version_a_touched and "version_a" in str(row.get("role_notes") or "").lower():
            violations.append({"task_id": tid, "governance_role": role, "role_status": status, "reason": "version_a_touched_forbidden"})
            continue
        if role == "train_pool_v2_single_unallocated":
            proof = conversion_proofs.get(tid) if isinstance(conversion_proofs, Mapping) else None
            proof_err = _validate_conversion_proof(tid, proof)
            if proof_err is not None:
                violations.append({"task_id": tid, "governance_role": role, "role_status": status, "reason": proof_err})
                continue
            verified_converted_count += 1
        role_counts[role] += 1

    if violations:
        sample = violations[:5]
        raise GovernanceLeakageViolation(
            f"GOVERNANCE_LEAKAGE_VIOLATION: {len(violations)} disallowed task_id(s) detected; sample={sample}"
        )

    return {
        "status": "passed",
        "violation_count": 0,
        "checked_count": len(task_ids),
        "unique_task_count": len(set(str(t).strip() for t in task_ids)),
        "governance_registry_path": str(registry_path),
        "governance_registry_sha256": reg_sha,
        "allow_converted_single": bool(allow_converted_single),
        "verified_converted_single_count": verified_converted_count,
        "role_counts": dict(role_counts),
    }
