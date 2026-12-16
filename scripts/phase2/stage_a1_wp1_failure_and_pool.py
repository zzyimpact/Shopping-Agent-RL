#!/usr/bin/env python3
"""Stage A1 WP-A1-1: Failure mechanism analysis (Dev-SP-256 V2.2, read-only diagnostics)
and legal training pool audit (train_pool_v2_official_sp + train_pool_v2_single_unallocated).

Strict Governance Boundary:
- Dev-SP-256 v1.1 traces are analyzed ONLY for statistical diagnostics and mechanism understanding.
- No Dev tasks, prefixes, corrections, or preference pairs are written to any training manifest.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
ENV_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment")
ENV_DATA = ENV_ROOT / "environment-data"
UPSTREAM_ROOT = ENV_DATA / "ShopSimulator"
RUNTIME_CATALOG = ENV_DATA / "catalog-fine-runtime.json"
DEV_OVERLAY = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"
PAIRED_CSV = REPO_ROOT / "experiments/phase2/v22_full_baseline/paired_dev256_v22_e0_vs_e1.csv"
NON_TARGET_AUDIT = REPO_ROOT / "experiments/phase2/v22_full_baseline/non_target_purchases_audit.json"
GOV_CSV = REPO_ROOT / "experiments/phase2/governance/task_governance_registry.csv.gz"
TRAIN_SP_DIAG_CSV = REPO_ROOT / "experiments/phase2/train_sp_profile/per_task_diag_official_train_sp_3323.csv.gz"
FROZEN_SFT_SEL = REPO_ROOT / "data/sft_frozen/single_persona_budgeted_v1/selection_manifest.json"
SP_SQLITE = REPO_ROOT / "data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151/state.sqlite"
SP_ACCEPTED_DIR = REPO_ROOT / "data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151/accepted"
RUNS_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/phase2-dev256-v2_2-runs")
E0_TURNS = RUNS_ROOT / "e0-base-dev256-v2_2/eval/turns.jsonl"
E1_TURNS = RUNS_ROOT / "e1-sft-dev256-v2_2/eval/turns.jsonl"

OUT_DIR = REPO_ROOT / "experiments/phase2/stage_a1/wp1_failure_and_pool"

PRICE_TERM_RE = re.compile(
    r"(?:价格|预算|价位|心理预期)?\s*\d+(?:\.\d+)?\s*(?:元|块|rmb|RMB)?\s*(?:以内|以下|左右|上下|内|附近|预算)?|"
    r"(?:以内|以下|左右|预算\d+)"
)
MISMATCH_CUES = [
    "不符合", "不匹配", "不是", "没有", "缺少", "超出", "超预算", "太贵", "贵了",
    "不对", "不一样", "不满足", "差异", "并非", "不太符合", "无该", "未提供",
    "返回", "重新搜索", "换一个", "换其他", "看看其他", "继续寻找", "查看其他",
]


def load_turns_by_task(path: Path) -> dict[str, list[dict[str, Any]]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            by_task[str(row["task_id"])].append(row)
    for tid in by_task:
        by_task[tid].sort(key=lambda x: x["turn"])
    return by_task


def extract_search_query(action: str | None) -> str | None:
    if not action:
        return None
    m = re.match(r"^search\[(.*)\]$", action.strip(), re.S)
    return m.group(1).strip() if m else None


def extract_click_target(action: str | None) -> str | None:
    if not action:
        return None
    m = re.match(r"^click\[(.*)\]$", action.strip(), re.S)
    return m.group(1).strip() if m else None


def extract_asins_from_clickables(avail: dict[str, Any] | None) -> list[str]:
    if not avail:
        return []
    clicks = avail.get("clickables") or []
    return [c for c in clicks if isinstance(c, str) and c.isdigit() and len(c) >= 10]


def extract_thought(raw_resp: str | None) -> str:
    if not raw_resp:
        return ""
    s = raw_resp.strip()
    idx = s.find("Action:")
    if idx != -1:
        s = s[:idx]
    s = re.sub(r"^Thought:\s*", "", s.strip())
    return s.strip()


def rank_bucket(rank: int | None) -> str:
    if rank is None:
        return "not_in_top150"
    if rank == 1:
        return "rank_1"
    if rank <= 5:
        return "rank_2_to_5"
    if rank <= 10:
        return "rank_6_to_10"
    if rank <= 20:
        return "rank_11_to_20"
    if rank <= 40:
        return "rank_21_to_40"
    return "rank_41_to_150"


def strip_price_terms(q: str) -> str:
    cleaned = PRICE_TERM_RE.sub(" ", q)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def load_lucene():
    os.environ["SHOPSIM_SEARCH_ROOT"] = str(ENV_DATA)
    os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx1g")
    sys.path[:0] = [str(UPSTREAM_ROOT / "shop_env"), str(UPSTREAM_ROOT / "shop_env/shop_env")]
    import web_agent_site.engine.engine as eng_mod

    all_products, product_item_dict, product_prices, _ = eng_mod.load_products(
        filepath=str(RUNTIME_CATALOG), num_products=None, human_goals=True
    )
    search_engine = eng_mod.init_search_engine()
    return eng_mod, search_engine, all_products, product_item_dict, product_prices


def lucene_rank(
    query: str,
    target_asin: str,
    eng_mod: Any,
    search_engine: Any,
    all_products: Any,
    product_item_dict: Any,
    product_prices: Any,
    cache: dict[tuple[str, str], int | None],
) -> int | None:
    if not query or not query.strip():
        return None
    key = (query.strip(), target_asin)
    if key in cache:
        return cache[key]
    top = eng_mod.get_top_n_product_from_keywords(
        query.strip().split(), search_engine, all_products, product_item_dict, product_prices
    )
    rank = None
    for i, p in enumerate(top):
        if str(p.get("asin")) == target_asin:
            rank = i + 1
            break
    cache[key] = rank
    return rank


def analyze_model_failures(
    model_label: str,
    paired_rows: list[dict[str, Any]],
    turns_by_task: dict[str, list[dict[str, Any]]],
    dev_by_task: dict[str, dict[str, Any]],
    catalog_by_asin: dict[str, dict[str, Any]],
    non_target_by_task: dict[str, dict[str, Any]],
    eng_mod: Any,
    search_engine: Any,
    all_products: Any,
    product_item_dict: Any,
    product_prices: Any,
    rank_cache: dict[tuple[str, str], int | None],
) -> dict[str, Any]:
    prefix = "e1" if model_label == "E1" else "e0"
    failed_records: list[dict[str, Any]] = []
    wrong_prod_records: list[dict[str, Any]] = []

    for row in paired_rows:
        tid = str(row["task_id"])
        r_succ = float(row[f"{prefix}_r_succ"])
        if r_succ >= 1.0:
            continue

        turns = turns_by_task.get(tid, [])
        dev_task = dev_by_task[tid]
        target_prod = catalog_by_asin.get(tid, {})

        # Inspect all executed searches & shown ASINs
        searches: list[dict[str, Any]] = []
        shown_asins_any_page: set[str] = set()
        shown_asins_first_search_p1: list[str] = []
        first_search_query: str | None = None
        best_shown_rank: int | None = None
        clicked_asins: list[str] = []
        clicked_asin_turns: list[dict[str, Any]] = []
        backtrack_after_product = 0
        reached_target = False
        first_target_turn: int | None = None

        current_product: str | None = None
        for t in turns:
            act = t.get("executed_action") or ""
            q = extract_search_query(act)
            if q is not None and t.get("sent_to_env"):
                asins_p1 = extract_asins_from_clickables(t.get("post_step_available_actions"))
                shown_asins_any_page.update(asins_p1)
                p1_rank = (asins_p1.index(tid) + 1) if tid in asins_p1 else None
                luc_r = lucene_rank(
                    q, tid, eng_mod, search_engine, all_products, product_item_dict, product_prices, rank_cache
                )
                searches.append({
                    "turn": t["turn"],
                    "query": q,
                    "p1_count": len(asins_p1),
                    "p1_rank": p1_rank,
                    "lucene_rank": luc_r,
                    "has_price_term": bool(PRICE_TERM_RE.search(q)),
                })
                if first_search_query is None:
                    first_search_query = q
                    shown_asins_first_search_p1 = asins_p1
                if p1_rank is not None:
                    best_shown_rank = p1_rank if best_shown_rank is None else min(best_shown_rank, p1_rank)
                current_product = None
            elif act == "click[next >]" and t.get("sent_to_env"):
                asins_pg = extract_asins_from_clickables(t.get("post_step_available_actions"))
                shown_asins_any_page.update(asins_pg)
            else:
                tgt = extract_click_target(act)
                if tgt and tgt.isdigit() and len(tgt) >= 10 and t.get("sent_to_env"):
                    clicked_asins.append(tgt)
                    current_product = tgt
                    if tgt == tid:
                        reached_target = True
                        if first_target_turn is None:
                            first_target_turn = t["turn"]
                    clicked_asin_turns.append({
                        "turn": t["turn"],
                        "asin": tgt,
                        "is_target": tgt == tid,
                        "thought": extract_thought(t.get("raw_model_response")),
                    })
                elif tgt in ("< prev", "back to search") and current_product is not None and t.get("sent_to_env"):
                    # Check if we are on product main page (not subpage)
                    snap = t.get("tracker_state_snapshot") or {}
                    if snap.get("page_type") in ("item", "product", None) or tgt == "back to search":
                        backtrack_after_product += 1
                    if tgt == "back to search":
                        current_product = None

        first_search_p1_rank = searches[0]["p1_rank"] if searches else None
        first_search_lucene_rank = searches[0]["lucene_rank"] if searches else None
        best_lucene_rank = min(
            (s["lucene_rank"] for s in searches if s["lucene_rank"] is not None), default=None
        )

        # Price-stripped query test on first search
        first_q_has_price = searches[0]["has_price_term"] if searches else False
        first_q_stripped = strip_price_terms(first_search_query) if first_search_query else ""
        stripped_lucene_rank = None
        if first_q_has_price and first_q_stripped and first_q_stripped != first_search_query:
            stripped_lucene_rank = lucene_rank(
                first_q_stripped, tid, eng_mod, search_engine, all_products, product_item_dict, product_prices, rank_cache
            )

        fine_outcome = row[f"{prefix}_fine_outcome"]
        purchased_asin = str(row[f"{prefix}_purchased_asin"] or "")
        status = row[f"{prefix}_status"]
        blind_kw0_rank = int(row["blind_kw0_rank"]) if row["blind_kw0_rank"] not in ("", "None", None) else None

        # Thought mismatch awareness check on wrong-product turns
        thought_noticed_mismatch = False
        thought_snippets_on_wrong_prod: list[str] = []
        last_buy_thought = ""
        in_wrong_prod = False
        for t in turns:
            act = t.get("executed_action") or ""
            tgt = extract_click_target(act)
            th = extract_thought(t.get("raw_model_response"))
            if tgt and tgt.isdigit() and len(tgt) >= 10:
                in_wrong_prod = (tgt != tid)
            elif in_wrong_prod:
                thought_snippets_on_wrong_prod.append(f"T{t['turn']}({act}): {th}")
                if any(cue in th for cue in MISMATCH_CUES):
                    thought_noticed_mismatch = True
                if act == "click[buy now]":
                    last_buy_thought = th
                if tgt == "back to search":
                    in_wrong_prod = False

        # Purchased product info & substitute/boundary signals
        purch_prod = catalog_by_asin.get(purchased_asin, {}) if purchased_asin else {}
        r_cat = float(row[f"{prefix}_r_cat"])
        r_att = float(row[f"{prefix}_r_att"])
        r_opt = float(row[f"{prefix}_r_opt"])
        r_price = float(row[f"{prefix}_r_price"])

        # Determine primary & secondary mechanism classification
        # Explicitly allow uncertainty & non-unique attribution via secondary_flags
        secondary_flags: list[str] = []
        possible_substitute = False
        if purchased_asin and purchased_asin != tid:
            # Check substitute / near-duplicate signals
            if r_cat >= 1.0 and r_price >= 1.0 and r_att >= 0.6 and r_opt >= 0.5:
                possible_substitute = True
                secondary_flags.append("high_overlap_possible_substitute")
            elif r_cat >= 1.0 and r_price >= 1.0 and r_att >= 0.75:
                possible_substitute = True
                secondary_flags.append("high_attr_possible_substitute")
            if r_price == 0.0:
                secondary_flags.append("purchased_price_violation")
            if r_cat < 1.0:
                secondary_flags.append("purchased_category_mismatch")
            if r_att < 0.5:
                secondary_flags.append("purchased_major_attr_mismatch")
            if r_opt == 0.0:
                secondary_flags.append("purchased_option_mismatch")

        target_shown_in_episode = tid in shown_asins_any_page
        target_in_first_p1 = first_search_p1_rank is not None
        target_in_first_p2 = (first_search_lucene_rank is not None and 21 <= first_search_lucene_rank <= 40)

        if fine_outcome == "wrong_product_purchase" or (purchased_asin and purchased_asin != tid):
            if reached_target:
                primary_mech = "reached_target_then_abandoned_to_wrong_buy"
            elif not target_shown_in_episode:
                if first_search_lucene_rank is not None and first_search_lucene_rank <= 20:
                    # Edge case: appeared in Lucene top 20 (maybe filtered or later search)
                    primary_mech = "recalled_but_not_visited_uncertain"
                elif target_in_first_p2:
                    primary_mech = "search_recall_page2_needs_pagination_or_rewrite"
                else:
                    primary_mech = "search_recall_deficit_needs_rewrite"
            else:
                # Target WAS visible on a search result page actually shown to the student!
                if thought_noticed_mismatch:
                    primary_mech = "recalled_noticed_mismatch_failed_recovery"
                else:
                    primary_mech = "recalled_missed_mismatch_or_poor_selection"
            if possible_substitute:
                secondary_flags.append("evaluate_substitute_ceiling")
        elif status == "terminal_unsuccessful" and purchased_asin == tid:
            # Bought target ASIN but failed on options or price
            if fine_outcome == "target_premature_buy_omitted_single_val_opt":
                primary_mech = "target_reached_omitted_single_val_opt"
            elif r_price == 0.0 and r_opt >= 1.0:
                primary_mech = "target_reached_price_jump_violation"
            elif r_price == 0.0 and r_opt < 1.0:
                primary_mech = "target_reached_opt_and_price_error"
            else:
                primary_mech = "target_reached_option_error"
        elif reached_target:
            if status == "context_limit":
                primary_mech = "target_reached_context_limit"
            elif row[f"{prefix}_max_steps_subtype"] == "subpage_inspect_loop":
                primary_mech = "target_reached_subpage_loop_timeout"
            else:
                primary_mech = "target_reached_other_timeout_or_abort"
        else:
            # Never reached target, did not purchase
            if target_shown_in_episode:
                primary_mech = "recalled_but_timeout_or_loop"
            else:
                primary_mech = "search_recall_deficit_timeout_or_loop"

        # Purchased rank in first search P1
        purch_rank_p1 = (
            (shown_asins_first_search_p1.index(purchased_asin) + 1)
            if purchased_asin and purchased_asin in shown_asins_first_search_p1
            else None
        )

        # Recoverability rating for wrong_product_purchase
        recoverability = "n/a"
        if purchased_asin and purchased_asin != tid:
            if reached_target:
                recoverability = "high_already_reached_target"
            elif target_shown_in_episode and best_shown_rank is not None:
                if possible_substitute:
                    recoverability = "low_or_ambiguous_substitute_boundary"
                elif best_shown_rank <= 5:
                    recoverability = "high_backtrack_top5_visible"
                elif best_shown_rank <= 10:
                    recoverability = "medium_backtrack_rank6_10_visible"
                else:
                    recoverability = "low_medium_rank11_20_needs_ranking_or_rewrite"
            else:
                if stripped_lucene_rank is not None and stripped_lucene_rank <= 5:
                    recoverability = "high_simple_price_strip_rewrite"
                elif best_lucene_rank is not None and best_lucene_rank <= 40:
                    recoverability = "medium_pagination_or_query_rewrite"
                else:
                    recoverability = "requires_semantic_query_rewrite"

        rec = {
            "model": model_label,
            "task_id": tid,
            "dev_seq": dev_task.get("dev_seq"),
            "domain_zh": row["domain_zh"],
            "quadrant": row["quadrant"],
            "status": status,
            "fine_outcome": fine_outcome,
            "primary_mechanism": primary_mech,
            "secondary_flags": secondary_flags,
            "possible_substitute": possible_substitute,
            "recoverability": recoverability,
            "blind_kw0_rank": blind_kw0_rank,
            "blind_kw0_bucket": rank_bucket(blind_kw0_rank),
            "first_search_query": first_search_query,
            "first_search_p1_rank": first_search_p1_rank,
            "first_search_lucene_rank": first_search_lucene_rank,
            "first_search_bucket": rank_bucket(first_search_lucene_rank),
            "first_q_has_price_term": first_q_has_price,
            "first_q_stripped": first_q_stripped if first_q_has_price else None,
            "stripped_lucene_rank": stripped_lucene_rank,
            "n_searches": len(searches),
            "n_unique_searches": int(row[f"{prefix}_n_unique_searches"]),
            "all_search_queries": [s["query"] for s in searches],
            "best_shown_rank": best_shown_rank,
            "best_lucene_rank": best_lucene_rank,
            "target_shown_in_episode": target_shown_in_episode,
            "reached_target": reached_target,
            "n_unique_products": int(row[f"{prefix}_n_unique_products"]),
            "backtrack_after_product": backtrack_after_product,
            "purchased_asin": purchased_asin or None,
            "purchased_rank_p1": purch_rank_p1,
            "r_cat": r_cat,
            "r_att": r_att,
            "r_opt": r_opt,
            "r_price": r_price,
            "thought_noticed_mismatch": thought_noticed_mismatch,
            "instruction_simple": dev_task.get("instruction_simple"),
            "target_title": target_prod.get("title"),
            "target_price": target_prod.get("price"),
            "goal_attributes": dev_task.get("goal_attributes"),
            "goal_options": dev_task.get("goal_options"),
            "purchased_title": purch_prod.get("title") if purch_prod else None,
            "purchased_price": purch_prod.get("price") if purch_prod else None,
            "last_buy_thought": last_buy_thought,
            "wrong_prod_thoughts": thought_snippets_on_wrong_prod[:6],
        }
        failed_records.append(rec)
        if purchased_asin and purchased_asin != tid:
            wrong_prod_records.append(rec)

    # Aggregate statistics
    mech_counts = Counter(r["primary_mechanism"] for r in failed_records)
    wp_mech_counts = Counter(r["primary_mechanism"] for r in wrong_prod_records)
    wp_recov_counts = Counter(r["recoverability"] for r in wrong_prod_records)
    wp_actual_rank_counts = Counter(r["first_search_bucket"] for r in wrong_prod_records)
    wp_blind_rank_counts = Counter(r["blind_kw0_bucket"] for r in wrong_prod_records)

    # Actual vs blind gap on wrong product purchases
    blind_top20_count = sum(1 for r in wrong_prod_records if r["blind_kw0_rank"] is not None and r["blind_kw0_rank"] <= 20)
    actual_first_top20_count = sum(1 for r in wrong_prod_records if r["first_search_p1_rank"] is not None)
    actual_any_shown_count = sum(1 for r in wrong_prod_records if r["target_shown_in_episode"])
    blind_top20_but_actual_miss = sum(
        1 for r in wrong_prod_records
        if (r["blind_kw0_rank"] is not None and r["blind_kw0_rank"] <= 20) and not r["target_shown_in_episode"]
    )
    price_strip_rescues_to_top5 = sum(
        1 for r in wrong_prod_records
        if (r["first_search_p1_rank"] is None or r["first_search_p1_rank"] > 5)
        and r["stripped_lucene_rank"] is not None and r["stripped_lucene_rank"] <= 5
    )
    price_strip_rescues_miss_to_top20 = sum(
        1 for r in wrong_prod_records
        if r["first_search_p1_rank"] is None
        and r["stripped_lucene_rank"] is not None and r["stripped_lucene_rank"] <= 20
    )

    return {
        "model": model_label,
        "total_failures": len(failed_records),
        "total_wrong_product_purchases": len(wrong_prod_records),
        "all_failure_mechanisms": dict(mech_counts.most_common()),
        "wrong_product_mechanisms": dict(wp_mech_counts.most_common()),
        "wrong_product_recoverability": dict(wp_recov_counts.most_common()),
        "wrong_product_actual_first_search_rank": dict(wp_actual_rank_counts),
        "wrong_product_blind_kw0_rank": dict(wp_blind_rank_counts),
        "wrong_product_reachability_gap": {
            "blind_kw0_in_top20": blind_top20_count,
            "actual_first_search_p1_top20": actual_first_top20_count,
            "actual_any_shown_page_in_episode": actual_any_shown_count,
            "blind_top20_but_student_never_saw_target": blind_top20_but_actual_miss,
            "actual_first_search_has_price_term": sum(1 for r in wrong_prod_records if r["first_q_has_price_term"]),
            "price_strip_improves_miss_to_top20": price_strip_rescues_miss_to_top20,
            "price_strip_improves_to_top5": price_strip_rescues_to_top5,
            "purchased_was_rank1_on_p1": sum(1 for r in wrong_prod_records if r["purchased_rank_p1"] == 1),
            "purchased_rank_lt_target_rank": sum(
                1 for r in wrong_prod_records
                if r["purchased_rank_p1"] is not None and r["first_search_p1_rank"] is not None
                and r["purchased_rank_p1"] < r["first_search_p1_rank"]
            ),
            "target_rank_lt_purchased_rank": sum(
                1 for r in wrong_prod_records
                if r["purchased_rank_p1"] is not None and r["first_search_p1_rank"] is not None
                and r["first_search_p1_rank"] < r["purchased_rank_p1"]
            ),
            "possible_substitute_flagged": sum(1 for r in wrong_prod_records if r["possible_substitute"]),
            "thought_noticed_mismatch_cue": sum(1 for r in wrong_prod_records if r["thought_noticed_mismatch"]),
        },
        "failed_records": failed_records,
        "wrong_prod_records": wrong_prod_records,
    }


def analyze_training_pool() -> dict[str, Any]:
    with gzip.open(GOV_CSV, "rt", encoding="utf-8") as f:
        gov_rows = list(csv.DictReader(f))
    gov_by_tid = {r["task_id"]: r for r in gov_rows}

    with gzip.open(TRAIN_SP_DIAG_CSV, "rt", encoding="utf-8") as f:
        diag_by_tid = {r["task_id"]: r for r in csv.DictReader(f)}

    # Inspect raw SP SQLite & accepted dir
    con = sqlite3.connect(SP_SQLITE)
    cur = con.cursor()
    attempts_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for aid, tid, scen, st, apath, start, fin, t_att in cur.execute(
        "SELECT attempt_id, task_id, scenario, status, artifact_path, started_at, finished_at, teacher_attempt FROM attempts"
    ):
        attempts_by_tid[str(tid)].append({
            "attempt_id": aid,
            "status": st,
            "teacher_attempt": t_att,
            "artifact_path": apath,
        })
    accepted_tids_sql = {str(r[0]) for r in cur.execute("SELECT task_id FROM accepted").fetchall()}
    con.close()

    accepted_files = [p for p in SP_ACCEPTED_DIR.glob("*.json")]
    accepted_tids_dir = set()
    for p in accepted_files:
        # filename usually contains task_id or read json
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            tid = str(d.get("task_id") or "")
            if tid:
                accepted_tids_dir.add(tid)
        except Exception:
            pass

    sel_data = json.loads(FROZEN_SFT_SEL.read_text(encoding="utf-8"))
    frozen_tids = {str(x["task_id"]) for x in (sel_data.get("selected") or sel_data.get("tasks") or []) if isinstance(x, dict) and "task_id" in x}
    if not frozen_tids:
        frozen_tids = {r["task_id"] for r in gov_rows if r["in_frozen_sft"] == "True"}

    # 1. Official SP legal train pool (3,222)
    sp_pool = [r for r in gov_rows if r["governance_role"] == "train_pool_v2_official_sp"]
    sp_sft = [r for r in sp_pool if r["in_frozen_sft"] == "True"]
    sp_non_sft = [r for r in sp_pool if r["in_frozen_sft"] != "True"]

    # Classify the 563 non-SFT official SP tasks by exact historical exposure
    non_sft_exposure = Counter()
    non_sft_detail_rows = []
    for r in sp_non_sft:
        tid = r["task_id"]
        atts = attempts_by_tid.get(tid, [])
        in_raw_acc = tid in accepted_tids_sql or tid in accepted_tids_dir
        in_grpo = r["in_grpo_u50"] == "True"
        n_att = len(atts)
        att_statuses = Counter(a["status"] for a in atts)
        if in_raw_acc:
            t_exp = "teacher_accepted_not_frozen"
        elif n_att > 0:
            t_exp = "teacher_attempted_all_failed"
        else:
            t_exp = "teacher_never_attempted"

        combo = f"{t_exp}|grpo={in_grpo}"
        non_sft_exposure[combo] += 1
        d = diag_by_tid.get(tid, {})
        non_sft_detail_rows.append({
            "task_id": tid,
            "domain_zh": r["domain_zh"],
            "teacher_exposure": t_exp,
            "n_teacher_attempts": n_att,
            "attempt_statuses": dict(att_statuses),
            "in_grpo_u50": in_grpo,
            "v1_structurally_clean": r["v1_structurally_clean"] == "True",
            "quality_flags": r["quality_flags"],
            "is_multi_opt": r["is_multi_opt"] == "True",
            "has_single_val_group": r["has_single_val_group"] == "True",
            "opt_exceeds_budget": r["opt_exceeds_budget"] == "True",
            "any_persona_only_opt": d.get("any_persona_only_opt") == "True",
            "any_underspecified": d.get("any_underspecified") == "True",
            "rank_blind_kw0": d.get("rank_blind_kw0"),
            "rank_blind_inst_simple": d.get("rank_blind_inst_simple"),
            "sft_pool_legacy": r["sft_pool"],
        })

    def summarize_slice(rows: list[dict[str, Any]], use_diag: bool = True) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        clean = sum(1 for r in rows if r["v1_structurally_clean"] == "True")
        multi_opt = sum(1 for r in rows if r["is_multi_opt"] == "True")
        single_val = sum(1 for r in rows if r["has_single_val_group"] == "True")
        price_jump = sum(1 for r in rows if r["opt_exceeds_budget"] == "True")
        grpo = sum(1 for r in rows if r["in_grpo_u50"] == "True")
        domains = Counter(r["domain_zh"] for r in rows)
        out: dict[str, Any] = {
            "n": n,
            "v1_clean": clean,
            "v1_clean_pct": round(100.0 * clean / n, 2),
            "is_multi_opt": multi_opt,
            "is_multi_opt_pct": round(100.0 * multi_opt / n, 2),
            "has_single_val_group": single_val,
            "has_single_val_group_pct": round(100.0 * single_val / n, 2),
            "opt_exceeds_budget": price_jump,
            "opt_exceeds_budget_pct": round(100.0 * price_jump / n, 2),
            "in_grpo_u50": grpo,
            "in_grpo_u50_pct": round(100.0 * grpo / n, 2),
            "domains": dict(domains.most_common()),
        }
        if use_diag:
            kw0_buckets = Counter()
            persona_only_opt = 0
            underspec = 0
            for r in rows:
                d = diag_by_tid.get(r["task_id"], {})
                rk_raw = d.get("rank_blind_kw0", "")
                rk = int(rk_raw) if rk_raw not in ("", "None", None) else None
                kw0_buckets[rank_bucket(rk)] += 1
                if d.get("any_persona_only_opt") == "True":
                    persona_only_opt += 1
                if d.get("any_underspecified") == "True":
                    underspec += 1
            out["any_persona_only_opt"] = persona_only_opt
            out["any_persona_only_opt_pct"] = round(100.0 * persona_only_opt / n, 2)
            out["any_underspecified"] = underspec
            out["any_underspecified_pct"] = round(100.0 * underspec / n, 2)
            out["blind_kw0_buckets"] = dict(kw0_buckets)
            hard_ret = sum(
                v for k, v in kw0_buckets.items() if k in ("rank_6_to_10", "rank_11_to_20", "rank_21_to_40", "rank_41_to_150", "not_in_top150")
            )
            out["blind_kw0_gt5"] = hard_ret
            out["blind_kw0_gt5_pct"] = round(100.0 * hard_ret / n, 2)
        return out

    # Check raw accepted vs frozen SFT difference (2,673 vs 2,659!)
    raw_acc_not_frozen = sorted(accepted_tids_sql - frozen_tids)
    raw_acc_not_frozen_roles = Counter(
        f"{gov_by_tid[t]['governance_role']}:{gov_by_tid[t]['role_status']}"
        for t in raw_acc_not_frozen if t in gov_by_tid
    )

    # 2. Unallocated TRAIN-single pool
    single_avail = [
        r for r in gov_rows
        if r["governance_role"] == "train_pool_v2_single_unallocated"
        and r["role_status"] == "available_unallocated_single"
    ]
    single_dev_rej = [
        r for r in gov_rows
        if r["governance_role"] == "train_pool_v2_single_unallocated"
        and r["role_status"] == "available_unallocated_single_dev_rejected"
    ]
    single_clean = [r for r in single_avail if r["v1_structurally_clean"] == "True"]
    single_clean_no_verA = [
        r for r in single_clean
        if r["in_stage0b_version_a_formal"] != "True"
        and r["in_stage0b_version_a_semantic_touched"] != "True"
        and r["in_stage0b_version_a_rejected"] != "True"
    ]
    single_with_teacher = [r for r in single_avail if r["in_teacher_single_raw"] == "True"]

    # Clean non-SFT subsets
    sp_non_sft_clean = [r for r in sp_non_sft if r["v1_structurally_clean"] == "True"]
    sp_non_sft_clean_no_underspec = [
        r for r in sp_non_sft_clean if diag_by_tid.get(r["task_id"], {}).get("any_underspecified") != "True"
    ]
    sp_sft_clean = [r for r in sp_sft if r["v1_structurally_clean"] == "True"]

    # High-value capability combinations in official SP (clean)
    def capability_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        c = Counter()
        for r in rows:
            d = diag_by_tid.get(r["task_id"], {})
            rk_raw = d.get("rank_blind_kw0", "")
            rk = int(rk_raw) if rk_raw not in ("", "None", None) else None
            c["total"] += 1
            if r["v1_structurally_clean"] == "True":
                c["clean"] += 1
            if r["is_multi_opt"] == "True":
                c["multi_opt"] += 1
            if r["opt_exceeds_budget"] == "True":
                c["price_jump"] += 1
            if r["has_single_val_group"] == "True":
                c["single_val"] += 1
            if d.get("any_persona_only_opt") == "True":
                c["persona_only_opt"] += 1
            if rk is None or rk >= 2:
                c["kw0_rank_ge2"] += 1
            if rk is None or rk >= 6:
                c["kw0_rank_ge6"] += 1
            if rk is None or rk >= 21:
                c["kw0_not_in_top20"] += 1
            if r["is_multi_opt"] == "True" and r["opt_exceeds_budget"] == "True":
                c["multi_opt_and_price_jump"] += 1
            if (r["is_multi_opt"] == "True") or (r["opt_exceeds_budget"] == "True") or (rk is None or rk >= 2):
                c["any_hard_dimension"] += 1
        return dict(c)

    return {
        "official_sp_total": len(sp_pool),
        "official_sp_frozen_sft": summarize_slice(sp_sft, use_diag=True),
        "official_sp_non_sft_563": summarize_slice(sp_non_sft, use_diag=True),
        "official_sp_non_sft_563_clean": summarize_slice(sp_non_sft_clean, use_diag=True),
        "official_sp_non_sft_563_clean_no_underspec_count": len(sp_non_sft_clean_no_underspec),
        "non_sft_563_historical_exposure": dict(non_sft_exposure.most_common()),
        "raw_sp_accepted_sql_count": len(accepted_tids_sql),
        "raw_sp_accepted_dir_count": len(accepted_tids_dir),
        "raw_sp_accepted_not_in_frozen_sft": {
            "count": len(raw_acc_not_frozen),
            "roles": dict(raw_acc_not_frozen_roles),
            "task_ids": raw_acc_not_frozen,
        },
        "capability_matrix_official_sp": {
            "all_3222": capability_counts(sp_pool),
            "sft_2659": capability_counts(sp_sft),
            "sft_clean": capability_counts(sp_sft_clean),
            "non_sft_563": capability_counts(sp_non_sft),
            "non_sft_clean": capability_counts(sp_non_sft_clean),
        },
        "unallocated_single_pool": {
            "available_unallocated_single": summarize_slice(single_avail, use_diag=False),
            "available_clean": summarize_slice(single_clean, use_diag=False),
            "available_clean_excluding_version_a": summarize_slice(single_clean_no_verA, use_diag=False),
            "available_with_historical_teacher_single": summarize_slice(single_with_teacher, use_diag=False),
            "dev_rejected_retained": len(single_dev_rej),
        },
        "non_sft_detail_rows": non_sft_detail_rows,
    }


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading catalog, Dev-256 overlay, paired CSV, and traces...", flush=True)
    with RUNTIME_CATALOG.open("r", encoding="utf-8") as f:
        catalog_list = json.load(f)
    catalog_by_asin = {str(p["asin"]): p for p in catalog_list}

    dev_by_task = {}
    with DEV_OVERLAY.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                dev_by_task[str(d["task_id"])] = d

    with PAIRED_CSV.open("r", encoding="utf-8") as f:
        paired_rows = list(csv.DictReader(f))

    non_target_raw = json.loads(NON_TARGET_AUDIT.read_text(encoding="utf-8"))
    non_target_by_task = {}
    if isinstance(non_target_raw, dict):
        for k, v in non_target_raw.items():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict) and "task_id" in item:
                        non_target_by_task[f"{k}:{item['task_id']}"] = item

    e0_turns = load_turns_by_task(E0_TURNS)
    e1_turns = load_turns_by_task(E1_TURNS)

    print("Initializing local Lucene search engine...", flush=True)
    eng_mod, search_engine, all_products, product_item_dict, product_prices = load_lucene()
    rank_cache: dict[tuple[str, str], int | None] = {}

    print("Analyzing E1 and E0 failures...", flush=True)
    e1_analysis = analyze_model_failures(
        "E1", paired_rows, e1_turns, dev_by_task, catalog_by_asin, non_target_by_task,
        eng_mod, search_engine, all_products, product_item_dict, product_prices, rank_cache
    )
    e0_analysis = analyze_model_failures(
        "E0", paired_rows, e0_turns, dev_by_task, catalog_by_asin, non_target_by_task,
        eng_mod, search_engine, all_products, product_item_dict, product_prices, rank_cache
    )

    # Both-Fail joint analysis (72 tasks)
    e1_by_tid = {r["task_id"]: r for r in e1_analysis["failed_records"]}
    e0_by_tid = {r["task_id"]: r for r in e0_analysis["failed_records"]}
    both_fail_tids = sorted(set(e1_by_tid) & set(e0_by_tid))
    both_fail_joint = Counter()
    both_fail_reach = Counter()
    both_fail_same_wrong_asin = 0
    for tid in both_fail_tids:
        r0, r1 = e0_by_tid[tid], e1_by_tid[tid]
        both_fail_joint[f"E0:{r0['primary_mechanism']} || E1:{r1['primary_mechanism']}"] += 1
        s0 = r0["target_shown_in_episode"]
        s1 = r1["target_shown_in_episode"]
        both_fail_reach[f"E0_saw={s0}|E1_saw={s1}"] += 1
        if r0["purchased_asin"] and r0["purchased_asin"] == r1["purchased_asin"] and r0["purchased_asin"] != tid:
            both_fail_same_wrong_asin += 1

    # Only-E0 (29 tasks) E1 failure breakdown
    only_e0_tids = [r["task_id"] for r in paired_rows if r["quadrant"] == "only_e0"]
    only_e0_e1_mechs = Counter(e1_by_tid[tid]["primary_mechanism"] for tid in only_e0_tids if tid in e1_by_tid)
    only_e0_e1_recov = Counter(e1_by_tid[tid]["recoverability"] for tid in only_e0_tids if tid in e1_by_tid)

    # Only-E1 (52 tasks) E0 failure breakdown
    only_e1_tids = [r["task_id"] for r in paired_rows if r["quadrant"] == "only_e1"]
    only_e1_e0_mechs = Counter(e0_by_tid[tid]["primary_mechanism"] for tid in only_e1_tids if tid in e0_by_tid)

    print("Analyzing legal training pools...", flush=True)
    pool_analysis = analyze_training_pool()

    # Save structured outputs
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "runtime_s": round(time.monotonic() - t0, 2),
        "governance_note": "Dev-SP-256 v1.1 used strictly for read-only failure mechanism statistics; zero Dev tasks enter training.",
        "e1_failures_summary": {k: v for k, v in e1_analysis.items() if k not in ("failed_records", "wrong_prod_records")},
        "e0_failures_summary": {k: v for k, v in e0_analysis.items() if k not in ("failed_records", "wrong_prod_records")},
        "both_fail_72": {
            "count": len(both_fail_tids),
            "target_visibility_matrix": dict(both_fail_reach),
            "same_wrong_asin_purchased_by_both": both_fail_same_wrong_asin,
            "e1_mechanisms_in_both_fail": dict(Counter(e1_by_tid[t]["primary_mechanism"] for t in both_fail_tids).most_common()),
            "e0_mechanisms_in_both_fail": dict(Counter(e0_by_tid[t]["primary_mechanism"] for t in both_fail_tids).most_common()),
            "top_joint_pairs": dict(both_fail_joint.most_common(15)),
        },
        "only_e0_29_e1_failure_breakdown": {
            "count": len(only_e0_tids),
            "e1_mechanisms": dict(only_e0_e1_mechs.most_common()),
            "e1_recoverability": dict(only_e0_e1_recov.most_common()),
        },
        "only_e1_52_e0_failure_breakdown": {
            "count": len(only_e1_tids),
            "e0_mechanisms": dict(only_e1_e0_mechs.most_common()),
        },
        "training_pool_audit": {k: v for k, v in pool_analysis.items() if k != "non_sft_detail_rows"},
    }

    (OUT_DIR / "wp1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "e1_failed_101_diagnostics.json").write_text(
        json.dumps(e1_analysis["failed_records"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "e0_failed_124_diagnostics.json").write_text(
        json.dumps(e0_analysis["failed_records"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "official_sp_non_sft_563_inventory.json").write_text(
        json.dumps(pool_analysis["non_sft_detail_rows"], ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
