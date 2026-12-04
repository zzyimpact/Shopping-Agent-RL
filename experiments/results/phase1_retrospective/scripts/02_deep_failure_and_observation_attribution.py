#!/usr/bin/env python3
"""02_deep_failure_and_observation_attribution.py

Layer 3 deep cross-source empirical attribution joining:
- Upstream ground truth catalog: ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz
- Official TEST manifest: test_single_persona.json (1,343 tasks, 100% source_index aligned)
- Full verified replay JSONLs: replay_E0.jsonl, replay_E1.jsonl, replay_E3.jsonl (4,029 episodes)
- Search exposure table: phase1_final/replay_full/search_exposure.csv.gz (43,337 turns)
- Direct GRPO NVIDIA [506, 542) raw policy_observation turns (36 episodes, 427 turns — P0-D2a)

Outputs clean, mutually-exclusive (MECE) failure attribution tables, B1 spec observability &
multi-option price-jump trap quantification, B2 rank-decay & single-click commitment analysis,
Persona search-keyword utilization rates, and Direct GRPO D2a results.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
SHOP_RL_ROOT = REPO_ROOT.parent
CATALOG_PATH = SHOP_RL_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz"
TEST_MANIFEST_PATH = SHOP_RL_ROOT / "release-analysis-t004/test_single_persona.json"
REPLAY_DIR = (
    SHOP_RL_ROOT
    / "phase1-assets-intake/phase1-closeout-interim-v1/x/replay-full-and-pilot/replay-pilot-20261201/full"
)
SEARCH_EXPOSURE_PATH = REPO_ROOT / "experiments/results/phase1_final/replay_full/search_exposure.csv.gz"
DIRECT_36_DIR = (
    SHOP_RL_ROOT
    / "phase1-assets-intake/phase1-closeout-interim-v1/x/direct-grpo-from506-partial36"
    / "autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-grpo-direct-final-full-single_persona-seed1-from506/eval"
)
OUT_TABLES = REPO_ROOT / "experiments/results/phase1_retrospective/tables"


def parse_final_purchased(final_obs: str | None) -> tuple[str | None, dict[str, str]]:
    if not final_obs or "Purchased [SEP] asin [SEP]" not in final_obs:
        return None, {}
    m = re.search(
        r"Purchased \[SEP\] asin \[SEP\] ([^\s\[]+) \[SEP\] options \[SEP\] (\{.*?\}) \[SEP\]",
        final_obs,
    )
    if not m:
        return None, {}
    asin = m.group(1).strip()
    opt_raw = m.group(2).strip()
    try:
        opts = json.loads(opt_raw)
        if isinstance(opts, dict):
            return asin, {str(k): str(v) for k, v in opts.items()}
    except json.JSONDecodeError:
        pass
    return asin, {}


def parse_displayed_price(obs: str) -> float | None:
    # Matches single displayed price `价格: 158` or `价格: 158.0` (ignores `14.0 to 64.0`)
    m = re.search(r"\[SEP\] 价格:\s*([0-9]+(?:\.[0-9]+)?)\s*\[SEP\]", obs)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def parse_budget_from_instruction(text: str) -> float | None:
    # Extract budget numbers near 元 / 块 / 预算 / 以内 / 以下 / 左右 / 不超过
    patterns = [
        r"(?:不超过|以内|以下|最多|预算[^\d]{0,4}|大概|约)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块钱|块)",
        r"预算\s*([0-9]+(?:\.[0-9]+)?)",
    ]
    vals = []
    for pat in patterns:
        for m in re.finditer(pat, text):
            try:
                v = float(m.group(1))
                if v > 1.0:
                    vals.append(v)
            except ValueError:
                pass
    return max(vals) if vals else None


def extract_core_tokens(opt_str: str) -> list[str]:
    s = opt_str.lower().strip()
    # Extract alphanumeric chunks (sizes like 38, xl, 55mm, 3g, 500ml) + Chinese>=2-char segments
    alnum = re.findall(r"[0-9]+(?:\.[0-9]+)?(?:mm|cm|m|ml|l|g|kg|w|v|寸|码|岁|阶|只|片|装)?|[a-z]{1,6}", s)
    zh = re.findall(r"[\u4e00-\u9fff]{2,}", s)
    tokens = []
    stop_zh = {"推荐", "适合", "分类", "颜色", "尺寸", "尺码", "规格", "款式", "默认", "常规", "标准", "收藏", "加购", "发货", "现货"}
    for t in alnum:
        if len(t) >= 1 and not t.isdigit():
            tokens.append(t)
        elif t.isdigit() and len(t) >= 2:
            tokens.append(t)
    for z in zh:
        if z not in stop_zh:
            tokens.append(z)
            # Also add 2-char bigrams for long Chinese phrases so e.g. "满天星" matches inside longer text
            if len(z) >= 4:
                for i in range(len(z) - 1):
                    bg = z[i : i + 2]
                    if bg not in stop_zh:
                        tokens.append(bg)
    return list(dict.fromkeys(tokens))


def classify_goal_option_cue(
    opt: str,
    inst_simple: str,
    inst_full: str,
    persona: dict,
    cust_options: dict,
) -> str:
    opt_norm = opt.lower().strip()
    inst_s_low = inst_simple.lower()
    inst_f_low = inst_full.lower()

    # Serialize persona sub-sections without 用户ID
    persona_clean = {k: v for k, v in (persona or {}).items() if "用户id" not in k.lower() and k != "用户ID"}
    kw_text = json.dumps((persona_clean.get("行为特征") or {}).get("最近14天搜索关键词", []), ensure_ascii=False).lower()
    size_pref = json.dumps(
        ((persona_clean.get("商品属性偏好") or {}).get("尺码偏好", {})), ensure_ascii=False
    ).lower()
    rest_persona = json.dumps(persona_clean, ensure_ascii=False).lower()

    tokens = extract_core_tokens(opt_norm)
    if not tokens:
        tokens = [opt_norm]

    def matches_any(haystack: str) -> bool:
        if opt_norm in haystack:
            return True
        return any(tok in haystack for tok in tokens if len(tok) >= 2 or any(c.isdigit() for c in tok))

    if matches_any(inst_s_low):
        return "explicit_in_instruction_simple"
    if matches_any(size_pref):
        return "implicit_in_persona_size_pref"
    if matches_any(kw_text):
        return "implicit_in_persona_recent_keywords"
    if matches_any(rest_persona):
        return "implicit_in_persona_other_fields"

    # Check if the option group on the product page effectively has only 1 valid non-dummy choice
    for grp, vals in (cust_options or {}).items():
        if isinstance(vals, list):
            real_vals = [
                v.get("value", "")
                for v in vals
                if isinstance(v, dict) and "勿拍" not in str(v.get("value", "")) and "测试" not in str(v.get("value", ""))
            ]
            if len(real_vals) == 1:
                return "single_valid_option_on_page"

    if matches_any(inst_f_low):
        return "underspecified_lost_in_persona_projection"
    return "underspecified_even_in_full_instruction"


def parse_action_str(act: str) -> tuple[str, str]:
    m = re.match(r"^([a-zA-Z_]+)\[(.*)\]$", str(act).strip(), flags=re.DOTALL)
    if not m:
        return "malformed", str(act)
    return m.group(1).lower(), m.group(2).strip()


def has_consecutive_option_reclick(actions: list[str], product_ids_seen: set[str], min_run: int = 5) -> bool:
    nav = {"back to search", "< prev", "next >", "description", "features", "reviews", "buy now"}
    streak = 0
    for a in actions:
        kind, arg = parse_action_str(a)
        arg_l = arg.lower()
        if kind == "click" and arg_l not in nav and arg_l not in product_ids_seen and not re.fullmatch(r"\d{10,14}", arg_l):
            streak += 1
            if streak >= min_run:
                return True
        else:
            streak = 0
    return False


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)

    print("Loading catalog & test manifest...")
    with gzip.open(CATALOG_PATH, "rt", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(TEST_MANIFEST_PATH, "r", encoding="utf-8") as f:
        test_manifest = json.load(f)["tasks"]

    asin_to_item = {str(it["asin"]): it for it in catalog}
    task_gt = {}
    for row in test_manifest:
        tid = str(row["task_id"])
        src_idx = int(row["source_index"])
        item = catalog[src_idx]
        assert str(item["asin"]) == tid
        inst0 = item["instructions"][0]
        cust_opts = item.get("customization_options") or {}
        opt_to_price = {}
        for grp, opt_list in cust_opts.items():
            if isinstance(opt_list, list):
                for entry in opt_list:
                    if isinstance(entry, dict) and entry.get("value") is not None:
                        val_norm = str(entry["value"]).strip().replace("/", " | ").lower()
                        if entry.get("price") is not None:
                            try:
                                opt_to_price[val_norm] = float(entry["price"])
                            except (ValueError, TypeError):
                                pass
        goal_opts = [str(x) for x in (inst0.get("instruction_options") or inst0.get("options") or [])]
        goal_opt_prices = []
        for go in goal_opts:
            go_norm = go.strip().replace("/", " | ").lower()
            if go_norm in opt_to_price:
                goal_opt_prices.append(opt_to_price[go_norm])
        inst_simple = str(inst0.get("instruction_simple") or "")
        inst_full = str(inst0.get("instruction") or "")
        stated_budget = parse_budget_from_instruction(inst_simple)
        pricing = item.get("pricing") or []

        task_gt[tid] = {
            "task_id": tid,
            "source_index": src_idx,
            "domain": row["domain"],
            "category": row["category"],
            "title": str(item.get("title") or ""),
            "pricing": pricing,
            "n_cust_option_groups": len(cust_opts),
            "goal_options": goal_opts,
            "n_goal_options": len(goal_opts),
            "attributes": [str(x) for x in (inst0.get("attributes") or [])],
            "n_attributes": len(inst0.get("attributes") or []),
            "instruction_simple": inst_simple,
            "instruction_full": inst_full,
            "stated_budget": stated_budget,
            "user_persona": item.get("user_persona") or {},
            "cust_options": cust_opts,
            "opt_to_price": opt_to_price,
            "goal_opt_prices": goal_opt_prices,
        }

    # 1. Task-level Option Observability & Multi-Option Price-Trap Audit across all 1,343 TEST tasks
    cue_counter = Counter()
    task_trap_stats = {
        "total_test_tasks": len(task_gt),
        "tasks_with_2plus_cust_groups": 0,
        "tasks_with_2plus_goal_options": 0,
        "tasks_with_divergent_goal_opt_prices": 0,
        "tasks_where_any_goal_opt_exceeds_stated_budget": 0,
        "tasks_with_any_underspecified_goal_option": 0,
        "tasks_with_persona_only_goal_option": 0,
    }
    task_cue_flags = {}
    for tid, gt in task_gt.items():
        if gt["n_cust_option_groups"] >= 2:
            task_trap_stats["tasks_with_2plus_cust_groups"] += 1
        if gt["n_goal_options"] >= 2:
            task_trap_stats["tasks_with_2plus_goal_options"] += 1
            if len(gt["goal_opt_prices"]) >= 2 and (max(gt["goal_opt_prices"]) - min(gt["goal_opt_prices"]) >= 1.0):
                task_trap_stats["tasks_with_divergent_goal_opt_prices"] += 1
        if gt["stated_budget"] is not None and gt["goal_opt_prices"]:
            if max(gt["goal_opt_prices"]) > gt["stated_budget"] * 1.02:
                task_trap_stats["tasks_where_any_goal_opt_exceeds_stated_budget"] += 1

        cues = [
            classify_goal_option_cue(
                opt, gt["instruction_simple"], gt["instruction_full"], gt["user_persona"], gt["cust_options"]
            )
            for opt in gt["goal_options"]
        ]
        for c in cues:
            cue_counter[c] += 1
        has_under = any(c.startswith("underspecified") for c in cues)
        has_persona = any(c.startswith("implicit_in_persona") for c in cues)
        if has_under:
            task_trap_stats["tasks_with_any_underspecified_goal_option"] += 1
        if has_persona:
            task_trap_stats["tasks_with_persona_only_goal_option"] += 1
        task_cue_flags[tid] = {
            "cues": cues,
            "has_underspecified_opt": has_under,
            "has_persona_only_opt": has_persona,
            "has_opt_exceeding_stated_budget": bool(
                gt["stated_budget"] is not None
                and gt["goal_opt_prices"]
                and max(gt["goal_opt_prices"]) > gt["stated_budget"] * 1.02
            ),
        }

    pd.DataFrame(
        [{"cue_source": k, "goal_option_count": v, "share": round(v / max(1, sum(cue_counter.values())), 4)} for k, v in cue_counter.most_common()]
    ).to_csv(OUT_TABLES / "02_test1343_goal_option_cue_sources.csv", index=False)

    # Load search_exposure summary per (run, task_id)
    print("Loading search_exposure.csv.gz...")
    se = pd.read_csv(SEARCH_EXPOSURE_PATH)
    se["task_id"] = se["task_id"].astype(str)
    exp_map = {}
    for (run_code, tid), grp in se.groupby(["run", "task_id"]):
        shown = grp[grp["target_in_results"] == True]
        first_rank = int(shown["target_rank_global"].iloc[0]) if len(shown) > 0 else None
        best_rank = int(shown["target_rank_global"].min()) if len(shown) > 0 else None
        exp_map[(run_code, tid)] = {
            "target_exposed": len(shown) > 0,
            "first_rank_global": first_rank,
            "best_rank_global": best_rank,
            "n_search_pages": int((grp["page_type"] == "results").sum()),
        }

    # 2. Parse Full Replay JSONLs (E0, E1, E3) -> Exact MECE Funnel, B1 & B2 Deep Attribution
    mece_rows = []
    b1_detail_rows = []
    b2_rank_rows = []
    persona_kw_rows = []
    price_jump_events = []

    for run_code in ["E0", "E1", "E3"]:
        replay_file = REPLAY_DIR / f"replay_{run_code}.jsonl"
        print(f"Analyzing {replay_file.name}...")
        counter = Counter()
        b1_sub = Counter()
        rank_buckets = defaultdict(lambda: {"exposed": 0, "clicked_target": 0, "succ": 0, "bought_other_1click": 0})
        kw_used_cnt = 0
        kw_avail_cnt = 0

        with open(replay_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                tid = str(rec["task_id"])
                gt = task_gt[tid]
                flags = task_cue_flags[tid]
                exp = exp_map.get((run_code, tid), {"target_exposed": False, "first_rank_global": None, "best_rank_global": None})
                rm = rec["reward_metrics"]
                status = rec["status"]
                actions = rec["actions"]
                turns = rec["turns"]
                purchased_asin, purchased_opts = parse_final_purchased(rec.get("final_observation"))

                # Track product clicks, backtracking, detail views, search queries
                clicked_products = []
                search_queries = []
                n_back_prev_from_item = 0
                n_detail_subpage = 0
                on_target_prices = []
                left_target_after_price_jump = False
                left_target_any = False

                cur_item = None
                prev_target_price = None
                for t in turns:
                    obs_b = str(t.get("observation_before") or "")
                    act = str(t.get("action") or "")
                    if cur_item == tid:
                        p_disp = parse_displayed_price(obs_b)
                        if p_disp is not None:
                            on_target_prices.append(p_disp)
                            if prev_target_price is not None and p_disp > prev_target_price + 0.5:
                                price_jump_events.append((run_code, tid, prev_target_price, p_disp, status, rm["r_succ"]))
                            prev_target_price = p_disp
                    if not act:
                        continue
                    kind, arg = parse_action_str(act)
                    arg_l = arg.lower()

                    if kind == "search":
                        search_queries.append(arg)
                        if cur_item == tid:
                            left_target_any = True
                            if len(on_target_prices) >= 2 and on_target_prices[-1] > on_target_prices[0] + 0.5:
                                left_target_after_price_jump = True
                        cur_item = None
                    elif kind == "click":
                        if re.fullmatch(r"\d{10,14}", arg_l):
                            clicked_products.append(arg_l)
                            cur_item = arg_l
                            prev_target_price = None
                        elif arg_l in {"description", "features", "reviews"}:
                            n_detail_subpage += 1
                        elif arg_l in {"< prev", "back to search"}:
                            if cur_item is not None:
                                n_back_prev_from_item += 1
                            if cur_item == tid and arg_l in {"< prev", "back to search"}:
                                # Check if on subpage vs main item page: subpage obs doesn't have `Buy Now`
                                if "Buy Now" in obs_b:
                                    left_target_any = True
                                    if len(on_target_prices) >= 2 and on_target_prices[-1] > on_target_prices[0] + 0.5:
                                        left_target_after_price_jump = True
                                    cur_item = None

                # Check Persona recent search keyword overlap in first search query
                recent_kws = ((gt["user_persona"].get("行为特征") or {}).get("最近14天搜索关键词") or [])
                if recent_kws and search_queries:
                    kw_avail_cnt += 1
                    q0 = search_queries[0].lower()
                    # Extract >=2-char Chinese words from persona recent_kws not in instruction_simple
                    inst_s_low = gt["instruction_simple"].lower()
                    persona_exclusive_terms = [
                        w
                        for kw in recent_kws
                        for w in re.findall(r"[\u4e00-\u9fff]{2,}|[0-9]+[a-zA-Z]*", str(kw).lower())
                        if w not in inst_s_low
                    ]
                    if persona_exclusive_terms and any(
                        (w in q0 or any(w[i : i + 2] in q0 for i in range(max(1, len(w) - 1))))
                        for w in persona_exclusive_terms
                    ):
                        kw_used_cnt += 1

                clicked_target = tid in clicked_products
                distinct_products = list(dict.fromkeys(clicked_products))
                opt_reclick = has_consecutive_option_reclick(actions, set(distinct_products))

                # Rank bucket stats when target was exposed
                if exp["target_exposed"]:
                    rk = exp["first_rank_global"]
                    b_key = (
                        "Rank_01"
                        if rk == 1
                        else ("Rank_02_03" if rk <= 3 else ("Rank_04_10" if rk <= 10 else ("Rank_11_20" if rk <= 20 else "Rank_21_plus")))
                    )
                    rank_buckets[b_key]["exposed"] += 1
                    if clicked_target:
                        rank_buckets[b_key]["clicked_target"] += 1
                    if rm["r_succ"] == 1.0:
                        rank_buckets[b_key]["succ"] += 1
                    if not clicked_target and rm["r_finish"] == 1.0 and len(distinct_products) == 1:
                        rank_buckets[b_key]["bought_other_1click"] += 1

                # MECE Classification
                if rm["r_succ"] == 1.0:
                    if purchased_asin == tid:
                        cat_mece = "01_SUCCESS_TARGET"
                    else:
                        cat_mece = "02_SUCCESS_EQUIVALENT_NONTARGET"
                elif purchased_asin == tid:
                    # Bought exact target item, failed ONLY on r_option < 1!
                    n_sel = len(purchased_opts)
                    n_req = gt["n_goal_options"]
                    if n_sel == 0:
                        cat_mece = "03_B1_BOUGHT_TARGET_NO_OPT_SELECTED"
                    elif n_sel < n_req:
                        cat_mece = "04_B1_BOUGHT_TARGET_MISSING_OPT_GROUP"
                    else:
                        cat_mece = "05_B1_BOUGHT_TARGET_WRONG_OPT_VALUE"

                    # Further tag B1 root cause for E1/E3
                    b1_sub[
                        f"{cat_mece}__persona={flags['has_persona_only_opt']}__underspec={flags['has_underspecified_opt']}__pricetrap={flags['has_opt_exceeding_stated_budget']}"
                    ] += 1
                elif clicked_target:
                    # Visited target page, never bought target
                    if status in {"max_steps", "context_limit"} and opt_reclick:
                        cat_mece = "06_B1_TARGET_OPT_RECLICK_LOOP"
                    elif status in {"invalid_action", "malformed_action"}:
                        cat_mece = "07_B1_TARGET_INVALID_OR_MALFORMED"
                    elif left_target_after_price_jump:
                        cat_mece = "08_B1_LEFT_TARGET_AFTER_PRICE_JUMP"
                    else:
                        cat_mece = "09_B1_LEFT_TARGET_OTHER_OR_TIMEOUT"
                elif exp["target_exposed"]:
                    # Target appeared in search results, never clicked target!
                    if rm["r_finish"] == 0.0:
                        if status in {"max_steps", "context_limit"} and opt_reclick:
                            cat_mece = "10_TRAP_NONTARGET_OPT_RECLICK_LOOP"
                        elif status in {"invalid_action", "malformed_action"}:
                            cat_mece = "11_TRAP_PRETARGET_INVALID_OR_MALFORMED"
                        else:
                            cat_mece = "12_TRAP_SEARCH_OR_NAV_LOOP"
                    else:
                        # Bought a non-target item!
                        if rm["r_category"] == 1.0 and rm["r_attribute"] == 1.0 and rm["r_price"] == 1.0:
                            cat_mece = "13_B2_BOUGHT_EQUIV_SUBSTITUTE_SPEC_FAIL"
                        elif len(distinct_products) == 1:
                            # Single-click zero-comparison commitment! Check if bought item matched category & price
                            if rm["r_category"] == 1.0 and rm["r_price"] == 1.0:
                                cat_mece = "14_B2_SINGLE_CLICK_PLAUSIBLE_DISTRACTOR_NO_BACKTRACK"
                            else:
                                cat_mece = "15_B2_SINGLE_CLICK_POOR_CANDIDATE_SELECTION"
                        else:
                            cat_mece = "16_B2_MULTI_CLICK_COMPARED_BOUGHT_WRONG"
                else:
                    # Target NEVER appeared in any search results page
                    if rm["r_finish"] == 1.0:
                        if rm["r_category"] == 1.0 and rm["r_attribute"] == 1.0 and rm["r_price"] == 1.0:
                            cat_mece = "13_B2_BOUGHT_EQUIV_SUBSTITUTE_SPEC_FAIL"
                        else:
                            cat_mece = "17_RETRIEVAL_MISS_BOUGHT_NONTARGET"
                    else:
                        cat_mece = "18_RETRIEVAL_MISS_PROCESS_FAIL"

                counter[cat_mece] += 1

        for k, v in sorted(counter.items()):
            mece_rows.append({"model": run_code, "mece_category": k, "count": v, "pct_of_1343": round(v * 100.0 / 1343, 2)})
        for k, v in sorted(b1_sub.items()):
            b1_detail_rows.append({"model": run_code, "b1_subtype_flags": k, "count": v})
        for rk_key in ["Rank_01", "Rank_02_03", "Rank_04_10", "Rank_11_20", "Rank_21_plus"]:
            d = rank_buckets[rk_key]
            if d["exposed"] > 0:
                b2_rank_rows.append(
                    {
                        "model": run_code,
                        "first_exposed_rank_bucket": rk_key,
                        "n_exposed": d["exposed"],
                        "click_target_rate": round(d["clicked_target"] / d["exposed"], 4),
                        "r_succ_rate": round(d["succ"] / d["exposed"], 4),
                        "single_click_wrong_buy_rate": round(d["bought_other_1click"] / d["exposed"], 4),
                    }
                )
        persona_kw_rows.append(
            {
                "model": run_code,
                "tasks_with_persona_keywords_and_search": kw_avail_cnt,
                "used_persona_exclusive_term_in_first_search": kw_used_cnt,
                "utilization_rate": round(kw_used_cnt / max(1, kw_avail_cnt), 4),
            }
        )

    df_mece = pd.DataFrame(mece_rows)
    df_mece_piv = df_mece.pivot(index="mece_category", columns="model", values="count").fillna(0).astype(int).reset_index()
    for m in ["E0", "E1", "E3"]:
        df_mece_piv[f"{m}_pct"] = (df_mece_piv[m] * 100.0 / 1343.0).round(2)
    df_mece_piv.to_csv(OUT_TABLES / "02_mece_failure_decomposition_1343.csv", index=False)
    pd.DataFrame(b1_detail_rows).to_csv(OUT_TABLES / "02_b1_bought_target_cue_breakdown.csv", index=False)
    pd.DataFrame(b2_rank_rows).to_csv(OUT_TABLES / "02_search_rank_click_decay.csv", index=False)
    pd.DataFrame(persona_kw_rows).to_csv(OUT_TABLES / "02_persona_search_keyword_utilization.csv", index=False)

    # 3. Direct GRPO NVIDIA [506, 542) Raw Observation Analysis (Completing Teacher's P0-D2a!)
    d36_ep = [json.loads(line) for line in open(DIRECT_36_DIR / "episodes.jsonl", encoding="utf-8") if line.strip()]
    d36_resp_by_idx = defaultdict(list)
    with open(DIRECT_36_DIR / "responses.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            d36_resp_by_idx[int(r["manifest_index"])].append(r)

    d36_stats = Counter()
    for ep_row in d36_ep:
        midx = int(ep_row["manifest_index"])
        tid = str(ep_row["task_id"])
        turns = d36_resp_by_idx[midx]
        # Keep only last attempt if multiple attempts exist
        max_att = max(int(t.get("attempt", 1)) for t in turns) if turns else 1
        turns = [t for t in turns if int(t.get("attempt", 1)) == max_att]
        exposed = any(tid in str(t.get("policy_observation", "")) and "Total results:" in str(t.get("policy_observation", "")) for t in turns)
        clicked = any(parse_action_str(a) == ("click", tid.lower()) or parse_action_str(a) == ("click", tid) for a in ep_row["actions"])
        succ = ep_row["reward_metrics"]["r_succ"] == 1.0
        d36_stats["total"] += 1
        if succ:
            d36_stats["succ"] += 1
        if clicked:
            d36_stats["clicked_target"] += 1
        if not clicked and not succ:
            d36_stats["never_clicked_fail"] += 1
            if exposed:
                d36_stats["never_clicked_fail_target_exposed"] += 1
            else:
                d36_stats["never_clicked_fail_never_exposed"] += 1
        d36_stats[f"status_{ep_row['status']}"] += 1

    summary_json = {
        "catalog_test1343_option_and_price_trap_audit": task_trap_stats,
        "price_jump_events_observed_on_target_page": {
            m: {
                "n_events": sum(1 for x in price_jump_events if x[0] == m),
                "unique_tasks": len({x[1] for x in price_jump_events if x[0] == m}),
                "failed_rate_when_jumped": round(
                    float(np.mean([x[5] < 1.0 for x in price_jump_events if x[0] == m]))
                    if any(x[0] == m for x in price_jump_events)
                    else 0.0,
                    4,
                ),
            }
            for m in ["E0", "E1", "E3"]
        },
        "direct_grpo_from506_partial36_D2a_audit": dict(d36_stats),
    }
    with open(OUT_TABLES / "02_deep_attribution_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    print("\n=== 02 MECE Failure Decomposition (n=1343) ===")
    print(df_mece_piv.to_string(index=False))
    print("\n=== 02 Goal Option Cue Sources across TEST 1343 ===")
    print(pd.read_csv(OUT_TABLES / "02_test1343_goal_option_cue_sources.csv").to_string(index=False))
    print("\n=== 02 Search Rank Click Decay ===")
    print(pd.DataFrame(b2_rank_rows).to_string(index=False))
    print("\n=== 02 Persona Exclusive Search Keyword Utilization ===")
    print(pd.DataFrame(persona_kw_rows).to_string(index=False))
    print("\n=== 02 Summary JSON ===")
    print(json.dumps(summary_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
