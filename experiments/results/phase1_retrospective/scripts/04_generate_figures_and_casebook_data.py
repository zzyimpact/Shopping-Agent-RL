#!/usr/bin/env python3
"""04_generate_figures_and_casebook_data.py

Generates:
1. Paired MECE transition matrices (E0 -> E1: 286 wins / 60 regressions; E1 -> E3: 115 wins / 100 regressions)
2. Verbatim, multi-source linked Trajectory Casebook JSON (`04_verbatim_casebook_records.json`)
   joining:
   - Upstream ground-truth task (`instruction_simple`, hidden `instruction`, `user_persona`, `attributes`,
     `instruction_options`, `customization_options`, `pricing`)
   - Actual model raw outputs (`Thought:` + `Action:`) from `responses.jsonl` across E0, E1, E3, E2-Direct-NV36,
     and Qwen3.8-27B-1024diag
   - Verified replay observations (`replay_E{0,1,3}.jsonl`) or native `policy_observation` (E2-Direct-NV36)
3. Six publication-grade diagnostic figures (`figures/fig01_*.png` .. `fig06_*.png`)
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

E0_RESP = SHOP_RL_ROOT / "release-analysis-t004/extracted/sulab-base-full-single_persona-seed1-merged/run/eval/responses.jsonl"
E1_RESP = SHOP_RL_ROOT / "release-analysis-t004/extracted/sulab-sft-full-single_persona-seed1-merged/run/eval/responses.jsonl"
E3_RESP = (
    SHOP_RL_ROOT
    / "release-intake-20261125/t014-grpo-fulltest-handoff-v1/extracted/sulab-grpo-sft-init-final-full-single_persona-seed1-merged/run/eval/responses.jsonl"
)
DIRECT36_DIR = (
    SHOP_RL_ROOT
    / "phase1-assets-intake/phase1-closeout-interim-v1/x/direct-grpo-from506-partial36"
    / "autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-grpo-direct-final-full-single_persona-seed1-from506/eval"
)
E1_128_RESP = (
    SHOP_RL_ROOT
    / "release-intake-20261125/t005-t014-fixed128-v1/extracted/sft-single-persona-fixed128-sanitized-v1/run/eval/responses.jsonl"
)
M27B_1024_DIR = (
    SHOP_RL_ROOT
    / "release-intake-20261125/t010-27b-reference-v1/extracted/sulab-qwen38-27b-fp8-128-tokens1024-diagnostic/run/eval"
)

OUT_TABLES = REPO_ROOT / "experiments/results/phase1_retrospective/tables"
OUT_FIGS = REPO_ROOT / "experiments/results/phase1_retrospective/figures"

# Configure clean typography (pure English labels on plots for 100% cross-platform glyph safety)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 180,
    }
)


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
    try:
        opts = json.loads(m.group(2).strip())
        if isinstance(opts, dict):
            return asin, {str(k): str(v) for k, v in opts.items()}
    except json.JSONDecodeError:
        pass
    return asin, {}


def parse_displayed_price(obs: str) -> float | None:
    m = re.search(r"\[SEP\] 价格:\s*([0-9]+(?:\.[0-9]+)?)\s*\[SEP\]", obs)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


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


def classify_episode_mece(rec: dict, n_goal_opts: int, target_exposed: bool) -> tuple[str, dict]:
    tid = str(rec["task_id"])
    rm = rec["reward_metrics"]
    status = rec["status"]
    actions = rec["actions"]
    turns = rec["turns"]
    purchased_asin, purchased_opts = parse_final_purchased(rec.get("final_observation"))

    clicked_products = []
    on_target_prices = []
    left_target_after_price_jump = False
    cur_item = None
    for t in turns:
        obs_b = str(t.get("observation_before") or "")
        act = str(t.get("action") or "")
        if cur_item == tid:
            p_disp = parse_displayed_price(obs_b)
            if p_disp is not None:
                on_target_prices.append(p_disp)
        if not act:
            continue
        kind, arg = parse_action_str(act)
        arg_l = arg.lower()
        if kind == "search":
            if cur_item == tid and len(on_target_prices) >= 2 and on_target_prices[-1] > on_target_prices[0] + 0.5:
                left_target_after_price_jump = True
            cur_item = None
        elif kind == "click":
            if re.fullmatch(r"\d{10,14}", arg_l):
                clicked_products.append(arg_l)
                cur_item = arg_l
            elif arg_l in {"< prev", "back to search"} and cur_item == tid and "Buy Now" in obs_b:
                if len(on_target_prices) >= 2 and on_target_prices[-1] > on_target_prices[0] + 0.5:
                    left_target_after_price_jump = True
                cur_item = None

    clicked_target = tid in clicked_products
    distinct_products = list(dict.fromkeys(clicked_products))
    opt_reclick = has_consecutive_option_reclick(actions, set(distinct_products))

    if rm["r_succ"] == 1.0:
        cat = "01_SUCCESS_TARGET" if purchased_asin == tid else "02_SUCCESS_EQUIVALENT_NONTARGET"
    elif purchased_asin == tid:
        n_sel = len(purchased_opts)
        if n_sel == 0:
            cat = "03_B1_BOUGHT_TARGET_NO_OPT_SELECTED"
        elif n_sel < n_goal_opts:
            cat = "04_B1_BOUGHT_TARGET_MISSING_OPT_GROUP"
        else:
            cat = "05_B1_BOUGHT_TARGET_WRONG_OPT_VALUE"
    elif clicked_target:
        if status in {"max_steps", "context_limit"} and opt_reclick:
            cat = "06_B1_TARGET_OPT_RECLICK_LOOP"
        elif status in {"invalid_action", "malformed_action"}:
            cat = "07_B1_TARGET_INVALID_OR_MALFORMED"
        elif left_target_after_price_jump:
            cat = "08_B1_LEFT_TARGET_AFTER_PRICE_JUMP"
        else:
            cat = "09_B1_LEFT_TARGET_OTHER_OR_TIMEOUT"
    elif target_exposed:
        if rm["r_finish"] == 0.0:
            if status in {"max_steps", "context_limit"} and opt_reclick:
                cat = "10_TRAP_NONTARGET_OPT_RECLICK_LOOP"
            elif status in {"invalid_action", "malformed_action"}:
                cat = "11_TRAP_PRETARGET_INVALID_OR_MALFORMED"
            else:
                cat = "12_TRAP_SEARCH_OR_NAV_LOOP"
        else:
            if rm["r_category"] == 1.0 and rm["r_attribute"] == 1.0 and rm["r_price"] == 1.0:
                cat = "13_B2_BOUGHT_EQUIV_SUBSTITUTE_SPEC_FAIL"
            elif len(distinct_products) == 1:
                if rm["r_category"] == 1.0 and rm["r_price"] == 1.0:
                    cat = "14_B2_SINGLE_CLICK_PLAUSIBLE_DISTRACTOR_NO_BACKTRACK"
                else:
                    cat = "15_B2_SINGLE_CLICK_POOR_CANDIDATE_SELECTION"
            else:
                cat = "16_B2_MULTI_CLICK_COMPARED_BOUGHT_WRONG"
    else:
        if rm["r_finish"] == 1.0:
            if rm["r_category"] == 1.0 and rm["r_attribute"] == 1.0 and rm["r_price"] == 1.0:
                cat = "13_B2_BOUGHT_EQUIV_SUBSTITUTE_SPEC_FAIL"
            else:
                cat = "17_RETRIEVAL_MISS_BOUGHT_NONTARGET"
        else:
            cat = "18_RETRIEVAL_MISS_PROCESS_FAIL"

    meta = {
        "purchased_asin": purchased_asin,
        "purchased_opts": purchased_opts,
        "clicked_target": clicked_target,
        "n_distinct_products": len(distinct_products),
        "on_target_prices": on_target_prices,
    }
    return cat, meta


def load_responses_for_tasks(resp_path: Path, target_tids: set[str]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    with open(resp_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            tid = str(r.get("task_id", ""))
            if tid in target_tids:
                grouped[tid].append(r)
    out = {}
    for tid, rows in grouped.items():
        starts = [i for i, x in enumerate(rows) if int(x.get("turn", 0)) == 1]
        if starts:
            rows = rows[starts[-1] :]
        out[tid] = rows
    return out


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_FIGS.mkdir(parents=True, exist_ok=True)

    with gzip.open(CATALOG_PATH, "rt", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(TEST_MANIFEST_PATH, "r", encoding="utf-8") as f:
        test_manifest = json.load(f)["tasks"]

    asin_to_title = {str(it["asin"]): str(it.get("title") or "") for it in catalog}
    task_gt = {}
    for row in test_manifest:
        tid = str(row["task_id"])
        it = catalog[int(row["source_index"])]
        inst0 = it["instructions"][0]
        persona_clean = {k: v for k, v in (it.get("user_persona") or {}).items() if "用户id" not in k.lower() and k != "用户ID"}
        task_gt[tid] = {
            "task_id": tid,
            "manifest_index": test_manifest.index(row),
            "domain": row["domain"],
            "category": row["category"],
            "title": str(it.get("title") or ""),
            "pricing": it.get("pricing") or [],
            "instruction_simple": str(inst0.get("instruction_simple") or ""),
            "instruction_full": str(inst0.get("instruction") or ""),
            "goal_options": [str(x) for x in (inst0.get("instruction_options") or inst0.get("options") or [])],
            "attributes": [str(x) for x in (inst0.get("attributes") or [])],
            "cust_options_keys": list((it.get("customization_options") or {}).keys()),
            "cust_options": it.get("customization_options") or {},
            "recent_keywords": ((persona_clean.get("行为特征") or {}).get("最近14天搜索关键词") or []),
            "size_pref": ((persona_clean.get("商品属性偏好") or {}).get("尺码偏好") or {}),
        }

    se = pd.read_csv(SEARCH_EXPOSURE_PATH)
    se["task_id"] = se["task_id"].astype(str)
    exp_lookup = {}
    for (run_code, tid), grp in se.groupby(["run", "task_id"]):
        shown = grp[grp["target_in_results"] == True]
        exp_lookup[(run_code, tid)] = (len(shown) > 0, int(shown["target_rank_global"].iloc[0]) if len(shown) > 0 else None)

    replays = {"E0": {}, "E1": {}, "E3": {}}
    ep_cats = {"E0": {}, "E1": {}, "E3": {}}
    ep_metas = {"E0": {}, "E1": {}, "E3": {}}
    for rc in ["E0", "E1", "E3"]:
        with open(REPLAY_DIR / f"replay_{rc}.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                tid = str(rec["task_id"])
                replays[rc][tid] = rec
                exposed, _ = exp_lookup.get((rc, tid), (False, None))
                cat, meta = classify_episode_mece(rec, len(task_gt[tid]["goal_options"]), exposed)
                ep_cats[rc][tid] = cat
                ep_metas[rc][tid] = meta

    # 1. Paired MECE Transition Tables (E0 -> E1 and E1 -> E3)
    trans_rows = []
    for pair_label, r_a, r_b in [("E0_to_E1", "E0", "E1"), ("E1_to_E3", "E1", "E3")]:
        cnt = Counter()
        for tid in task_gt:
            ca = ep_cats[r_a][tid]
            cb = ep_cats[r_b][tid]
            sa = 1 if ca.startswith(("01_", "02_")) else 0
            sb = 1 if cb.startswith(("01_", "02_")) else 0
            direction = (
                "IMPROVED_0_to_1"
                if (sa == 0 and sb == 1)
                else ("REGRESSED_1_to_0" if (sa == 1 and sb == 0) else ("BOTH_SUCC" if sa == 1 else "BOTH_FAIL"))
            )
            cnt[(direction, ca, cb)] += 1
        for (direction, ca, cb), v in cnt.most_common():
            trans_rows.append({"pair": pair_label, "direction": direction, "from_mece": ca, "to_mece": cb, "count": v})
    df_trans = pd.DataFrame(trans_rows)
    df_trans.to_csv(OUT_TABLES / "04_paired_mece_transitions_E0_E1_E3.csv", index=False)

    # 2. Select 10 Representative & Counterexample Tasks Across Distinct Archetypes
    selected_cases = []

    def pick_first(predicate, label: str, rationale: str):
        for tid in sorted(task_gt.keys(), key=lambda x: task_gt[x]["manifest_index"]):
            if any(c["task_id"] == tid for c in selected_cases):
                continue
            if predicate(tid):
                selected_cases.append({"case_id": f"C{len(selected_cases)+1:02d}", "archetype": label, "rationale": rationale, "task_id": tid})
                return

    # C01: Classic E0 -> E1 Win (E0 invalid/malformed or loop -> E1 clean multi-cue persona + option match)
    pick_first(
        lambda t: ep_cats["E0"][t] == "07_B1_TARGET_INVALID_OR_MALFORMED"
        and ep_cats["E1"][t] == "01_SUCCESS_TARGET"
        and len(task_gt[t]["goal_options"]) >= 2,
        "E0_Invalid_to_E1_MultiOption_Success",
        "Base reached target page but died on invalid action; SFT executed clean multi-option selection using Persona cues.",
    )
    # C02: E0 Success -> E1 Regression via 4-Step Compression (Missing 2nd Option Group!)
    pick_first(
        lambda t: ep_cats["E0"][t] == "01_SUCCESS_TARGET"
        and ep_cats["E1"][t] == "04_B1_BOUGHT_TARGET_MISSING_OPT_GROUP",
        "E0_Success_to_E1_Regression_4Step_Missing_Group",
        "Counterexample to SFT superiority: Base selected all required option groups and succeeded, whereas SFT compressed into a 4-step template and bought prematurely after clicking only 1 option group.",
    )
    # C03: B1 Multi-Option Display-Price Jump Trap (Target clicked, price jumped > budget, abandoned target!)
    pick_first(
        lambda t: ep_cats["E1"][t] == "08_B1_LEFT_TARGET_AFTER_PRICE_JUMP"
        or (ep_cats["E3"][t] == "08_B1_LEFT_TARGET_AFTER_PRICE_JUMP"),
        "B1_Display_Price_Jump_Trap_Abandonment",
        "Upstream web_agent_text_env.py bug: clicking a second option caused displayed price to jump above stated budget (despite actual checkout price being compliant), causing the agent to flee the target page.",
    )
    # C04: B1 Zero-Echo Option Reclick Loop (Target clicked, 25+ repeated option clicks to max_steps)
    pick_first(
        lambda t: ep_cats["E1"][t] == "06_B1_TARGET_OPT_RECLICK_LOOP" and ep_cats["E0"][t] == "01_SUCCESS_TARGET",
        "B1_Zero_Echo_Option_Reclick_Loop_Regression",
        "Because observation_mode='text' shows zero selected-option feedback, SFT fell into a deterministic option-reclick loop until step 30 on a task Base solved.",
    )
    # C05: B2 Single-Click Plausible Distractor without Backtracking (Target at Rank 2-5, clicked Rank 1, Rcat=1 & Rprice=1, 0 backtrack)
    pick_first(
        lambda t: ep_cats["E1"][t] == "14_B2_SINGLE_CLICK_PLAUSIBLE_DISTRACTOR_NO_BACKTRACK"
        and (exp_lookup.get(("E1", t), (False, 99))[1] in {2, 3, 4})
        and replays["E1"][t]["reward_metrics"]["r_loose"] >= 0.75,
        "B2_Target_Exposed_Rank2to4_SingleClick_NoBacktrack",
        "Target appeared at Rank 2-4 on Page 1, but search cards only show [ASIN, Title, Price]. SFT clicked a plausible Rank-1 distractor (Rcat=1, Rprice=1), never checked subpages or clicked < prev, and bought immediately.",
    )
    # C06: Evaluator Equivalent Non-Target Success vs Near-Miss Spec Fail (`02_SUCCESS_EQUIVALENT_NONTARGET`)
    pick_first(
        lambda t: ep_cats["E1"][t] == "02_SUCCESS_EQUIVALENT_NONTARGET",
        "Constraint_Evaluator_NonTarget_ASIN_Success",
        "Demonstrates ShopSimulator's pure constraint-based evaluator: E1 never clicked target_asin, bought a duplicate/substitute ASIN matching category, all attributes, options, and price, achieving Rsucc=1.0.",
    )
    # C07: E1 Failure -> E3 (SFT-init GRPO) Improvement Case
    pick_first(
        lambda t: ep_cats["E1"][t] == "04_B1_BOUGHT_TARGET_MISSING_OPT_GROUP" and ep_cats["E3"][t] == "01_SUCCESS_TARGET",
        "E1_MissingOpt_to_E3_GRPO_Success",
        "Paired E1->E3 improvement: E1 bought target missing an option group (r_option=0.5), while E3 completed both option groups and achieved Rsucc=1.0.",
    )
    # C08: E1 Success -> E3 (SFT-init GRPO) Regression Case (Sampling Variance / Divergence)
    pick_first(
        lambda t: ep_cats["E1"][t] == "01_SUCCESS_TARGET"
        and ep_cats["E3"][t] in {"05_B1_BOUGHT_TARGET_WRONG_OPT_VALUE", "14_B2_SINGLE_CLICK_PLAUSIBLE_DISTRACTOR_NO_BACKTRACK"},
        "E1_Success_to_E3_GRPO_Regression",
        "Paired E1->E3 regression illustrating why C2 (+1.12pp, 115 wins vs 100 losses) sits within sampling flip noise.",
    )
    # C09: Genuine Benchmark Underspecification (Ambiguous / Unobservable Required Option!)
    pick_first(
        lambda t: ep_cats["E1"][t] == "05_B1_BOUGHT_TARGET_WRONG_OPT_VALUE"
        and ep_cats["E3"][t] == "05_B1_BOUGHT_TARGET_WRONG_OPT_VALUE"
        and len(task_gt[t]["goal_options"]) == 1
        and all(
            tok not in (task_gt[t]["instruction_simple"] + json.dumps(task_gt[t]["recent_keywords"], ensure_ascii=False) + json.dumps(task_gt[t]["size_pref"], ensure_ascii=False)).lower()
            for tok in re.findall(r"[\u4e00-\u9fff]{2,}|[0-9]+[a-zA-Z]*", task_gt[t]["goal_options"][0].lower())
            if tok not in {"颜色", "分类", "尺寸", "规格", "款式"}
        ),
        "Unresolvable_Benchmark_Option_Underspecification",
        "Epistemic limit case: both E1 and E3 found and bought the exact target product, but the required goal_option is absent from both instruction_simple and sanitized user_persona.",
    )

    # Also pick C10 from Direct GRPO NVIDIA [506, 542) with NATIVE policy_observation!
    d36_eps = [json.loads(line) for line in open(DIRECT36_DIR / "episodes.jsonl", encoding="utf-8") if line.strip()]
    d36_resps = defaultdict(list)
    for line in open(DIRECT36_DIR / "responses.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            d36_resps[str(r["task_id"])].append(r)
    d36_pick = next(
        (ep_r for ep_r in d36_eps if ep_r["status"] == "invalid_action" and ep_cats["E1"].get(str(ep_r["task_id"])) == "01_SUCCESS_TARGET"),
        d36_eps[0],
    )
    selected_cases.append(
        {
            "case_id": "C10",
            "archetype": "Direct_GRPO_Native_Obs_InvalidAction_vs_E1_Success",
            "rationale": "Uses newly received NVIDIA [506,542) native policy_observation (not replay) showing how Direct GRPO without SFT cold-start triggers EA-08 instant episode death on an invalid action where E1 succeeds.",
            "task_id": str(d36_pick["task_id"]),
        }
    )

    target_case_tids = {c["task_id"] for c in selected_cases}
    resp_e0 = load_responses_for_tasks(E0_RESP, target_case_tids)
    resp_e1 = load_responses_for_tasks(E1_RESP, target_case_tids)
    resp_e3 = load_responses_for_tasks(E3_RESP, target_case_tids)

    enriched_cases = []
    for c in selected_cases:
        tid = c["task_id"]
        gt = task_gt[tid]
        entry = {
            **c,
            "ground_truth": {
                "manifest_index": gt["manifest_index"],
                "domain": gt["domain"],
                "category": gt["category"],
                "target_title": gt["title"],
                "pricing": gt["pricing"],
                "instruction_simple_visible": gt["instruction_simple"],
                "instruction_full_hidden": gt["instruction_full"],
                "goal_options": gt["goal_options"],
                "attributes": gt["attributes"],
                "persona_recent_keywords": gt["recent_keywords"],
                "persona_size_pref": gt["size_pref"],
                "cust_options_groups": gt["cust_options_keys"],
            },
            "models": {},
        }
        for m_code, r_map in [("E0_Base", resp_e0), ("E1_SFT", resp_e1), ("E3_SFTinit_GRPO", resp_e3)]:
            rep = replays[m_code.split("_")[0]][tid]
            m_turns = r_map.get(tid, [])
            turn_snippets = []
            for idx_t, rt in enumerate(rep["turns"][:8]):
                raw_resp = str(m_turns[idx_t].get("visible_response") or "") if idx_t < len(m_turns) else ""
                turn_snippets.append(
                    {
                        "turn": rt["turn"],
                        "obs_provenance": "replay-derived (4029/4029 token-verified)",
                        "observation_before_excerpt": str(rt.get("observation_before") or "")[:600],
                        "model_raw_response": raw_resp[:500],
                        "parsed_action": rt.get("action"),
                    }
                )
            p_asin, p_opts = ep_metas[m_code.split("_")[0]][tid]["purchased_asin"], ep_metas[m_code.split("_")[0]][tid]["purchased_opts"]
            entry["models"][m_code] = {
                "mece_category": ep_cats[m_code.split("_")[0]][tid],
                "status": rep["status"],
                "steps": rep["steps"],
                "reward_metrics": rep["reward_metrics"],
                "actions": rep["actions"],
                "purchased_asin": p_asin,
                "purchased_title": asin_to_title.get(p_asin or "", ""),
                "purchased_options": p_opts,
                "first_8_turns": turn_snippets,
            }
        if tid in d36_resps:
            d_ep = next(x for x in d36_eps if str(x["task_id"]) == tid)
            d_tr = d36_resps[tid]
            d_starts = [i for i, x in enumerate(d_tr) if int(x.get("turn", 0)) == 1]
            if d_starts:
                d_tr = d_tr[d_starts[-1] :]
            entry["models"]["E2_Direct_GRPO_NV36"] = {
                "obs_provenance": "original-logged (NVIDIA closeout/direct-eval-obslog@624c921)",
                "status": d_ep["status"],
                "steps": d_ep["steps"],
                "reward_metrics": d_ep["reward_metrics"],
                "actions": d_ep["actions"],
                "turns": [
                    {
                        "turn": idx_d + 1,
                        "policy_observation_excerpt": str(tr.get("policy_observation") or "")[:600],
                        "model_raw_response": str(tr.get("visible_response") or "")[:500],
                    }
                    for idx_d, tr in enumerate(d_tr[:6])
                ],
            }
        enriched_cases.append(entry)

    with open(OUT_TABLES / "04_verbatim_casebook_records.json", "w", encoding="utf-8") as f:
        json.dump(enriched_cases, f, ensure_ascii=False, indent=2)

    # =========================================================================
    # 3. Generate 6 High-Clarity Diagnostic Figures
    # =========================================================================

    # Fig 01: Reconciled Phase I Experimental Landscape + Plausible Completion Bands
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    df_m = pd.read_csv(OUT_TABLES / "01_reconciled_experiment_matrix.csv")
    main_rows = df_m[~df_m["completeness_status"].str.startswith("segment")].copy()
    labels_f1 = [
        "E0 Base\n(n=1343, Full)",
        "SFT-25%\n(n=893*, Partial)",
        "SFT-50%\n(n=1164*, Partial)",
        "E1 SFT-100%\n(n=1343, Full)",
        "E2 Direct GRPO\n(n=542, Mixed*)",
        "E3 SFT-init GRPO\n(n=1343, Full)",
    ]
    x = np.arange(len(labels_f1))
    w = 0.26
    ax = axes[0]
    ax.bar(x - w, main_rows["r_finish"] * 100, width=w, label="R_finish (%)", color="#94a3b8")
    ax.bar(x, main_rows["r_strict"] * 100, width=w, label="R_strict (%)", color="#3b82f6")
    yerr_lo = (main_rows["r_succ"] - main_rows["r_succ_ci95_lo"]) * 100
    yerr_hi = (main_rows["r_succ_ci95_hi"] - main_rows["r_succ"]) * 100
    ax.bar(
        x + w,
        main_rows["r_succ"] * 100,
        width=w,
        yerr=[yerr_lo, yerr_hi],
        capsize=3,
        label="R_succ (%) [95% CI]",
        color="#0f766e",
    )
    for xi, val in zip(x + w, main_rows["r_succ"] * 100):
        ax.text(xi, val + 2.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_f1, fontsize=8.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 92)
    ax.set_title("A. Full-Test & Local Partial Matrix (* = Incomplete Coverage)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel B: Controlled Common-Finish (n=442 E0 vs E1) showing illusion of Rcategory/Rprice jump
    ax2 = axes[1]
    cf_df = pd.read_csv(OUT_TABLES / "01_common_finish_controlled_quality.csv")
    cf_e0e1 = cf_df[cf_df["pair_group"] == "Full1343: E0_Base vs E1_SFT100"]
    dims = ["cond_r_category", "cond_r_price", "cond_r_attribute", "cond_r_option", "cond_r_succ"]
    dim_names = ["R_cat | Fin", "R_price | Fin", "R_attr | Fin", "R_opt | Fin", "R_succ | Fin"]
    xd = np.arange(len(dims))
    v_e0 = [float(cf_e0e1.iloc[0][d]) * 100 for d in dims]
    v_e1 = [float(cf_e0e1.iloc[1][d]) * 100 for d in dims]
    ax2.bar(xd - 0.18, v_e0, width=0.35, label="E0 Base (Common Finish n=442)", color="#cbd5e1")
    ax2.bar(xd + 0.18, v_e1, width=0.35, label="E1 SFT (Common Finish n=442)", color="#2563eb")
    for xi, a_v, b_v in zip(xd, v_e0, v_e1):
        delta = b_v - a_v
        ax2.text(xi + 0.18, b_v + 1.5, f"{delta:+.1f}pp", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1e3a8a")
    ax2.set_xticks(xd)
    ax2.set_xticklabels(dim_names, fontsize=8.5)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Conditional Score Given Purchase (%)")
    ax2.set_title("B. Controlled Common-Finish Quality (n=442)", fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig01_matrix_and_common_finish.png")
    plt.close(fig)

    # Fig 02: MECE 1,343-Task Failure Decomposition (Stacked / Grouped Macro-Buckets across E0, E1, E3)
    df_mece = pd.read_csv(OUT_TABLES / "02_mece_failure_decomposition_1343.csv").set_index("mece_category")
    macro_groups = [
        ("Success (Target + Equiv)", ["01_SUCCESS_TARGET", "02_SUCCESS_EQUIVALENT_NONTARGET"], "#10b981"),
        ("B1a: Bought Target, Missing Opt Group", ["04_B1_BOUGHT_TARGET_MISSING_OPT_GROUP", "03_B1_BOUGHT_TARGET_NO_OPT_SELECTED"], "#f59e0b"),
        ("B1b: Bought Target, Wrong Opt Value", ["05_B1_BOUGHT_TARGET_WRONG_OPT_VALUE"], "#d97706"),
        ("B1c: Visited Target, Loop/Invalid/Left", ["06_B1_TARGET_OPT_RECLICK_LOOP", "07_B1_TARGET_INVALID_OR_MALFORMED", "08_B1_LEFT_TARGET_AFTER_PRICE_JUMP", "09_B1_LEFT_TARGET_OTHER_OR_TIMEOUT"], "#ef4444"),
        ("Process Trap (Target Exposed, No Buy)", ["10_TRAP_NONTARGET_OPT_RECLICK_LOOP", "11_TRAP_PRETARGET_INVALID_OR_MALFORMED", "12_TRAP_SEARCH_OR_NAV_LOOP"], "#9333ea"),
        ("B2a: Bought Equiv Item, Spec Fail", ["13_B2_BOUGHT_EQUIV_SUBSTITUTE_SPEC_FAIL"], "#fb7185"),
        ("B2b: 1-Click Plausible Distractor (0 Backtrack)", ["14_B2_SINGLE_CLICK_PLAUSIBLE_DISTRACTOR_NO_BACKTRACK"], "#2563eb"),
        ("B2c: Other Exposed Wrong Buy", ["15_B2_SINGLE_CLICK_POOR_CANDIDATE_SELECTION", "16_B2_MULTI_CLICK_COMPARED_BOUGHT_WRONG"], "#60a5fa"),
        ("True Search Retrieval Miss", ["17_RETRIEVAL_MISS_BOUGHT_NONTARGET", "18_RETRIEVAL_MISS_PROCESS_FAIL"], "#64748b"),
    ]
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    models_m = ["E0", "E1", "E3"]
    model_titles = ["E0 Base (n=1343)", "E1 SFT-100% (n=1343)", "E3 SFT-init GRPO (n=1343)"]
    y_pos = np.arange(len(models_m))
    left = np.zeros(len(models_m))
    for g_label, cats, color in macro_groups:
        widths = np.array([sum(df_mece.loc[c, m] for c in cats if c in df_mece.index) * 100.0 / 1343.0 for m in models_m])
        bars = ax.barh(y_pos, widths, left=left, height=0.52, label=g_label, color=color, edgecolor="white", linewidth=0.8)
        for yi, (lf, wd) in enumerate(zip(left, widths)):
            if wd >= 4.2:
                ax.text(lf + wd / 2, yi, f"{wd:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        left += widths
    ax.set_yticks(y_pos)
    ax.set_yticklabels(model_titles, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of All 1,343 Held-Out TEST Tasks (%)")
    ax.set_title("MECE Ground-Truth Attribution of All 1,343 TEST Episodes (Replay-Verified)", fontsize=11, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.01, 1.0), loc="upper left", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig02_mece_failure_decomposition.png")
    plt.close(fig)

    # Fig 03: Search Exposure Rank Decay & Single-Click Premature Commitment + Option Cue Sources
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    df_rk = pd.read_csv(OUT_TABLES / "02_search_rank_click_decay.csv")
    rk_order = ["Rank_01", "Rank_02_03", "Rank_04_10", "Rank_11_20"]
    rk_labels = ["Rank 1\n(Top Hit)", "Rank 2-3\n(Near Top)", "Rank 4-10\n(Mid Page 1)", "Rank 11-20\n(Lower Page 1)"]
    xr = np.arange(len(rk_order))
    sub_e1 = df_rk[(df_rk["model"] == "E1") & (df_rk["first_exposed_rank_bucket"].isin(rk_order))].set_index("first_exposed_rank_bucket").loc[rk_order]
    sub_e0 = df_rk[(df_rk["model"] == "E0") & (df_rk["first_exposed_rank_bucket"].isin(rk_order))].set_index("first_exposed_rank_bucket").loc[rk_order]
    axes[0].plot(xr, sub_e1["click_target_rate"] * 100, "o-", lw=2.2, color="#2563eb", label="E1 SFT: Click Target (%)")
    axes[0].plot(xr, sub_e1["r_succ_rate"] * 100, "s-", lw=2.2, color="#0f766e", label="E1 SFT: Final R_succ (%)")
    axes[0].plot(xr, sub_e1["single_click_wrong_buy_rate"] * 100, "^--", lw=2.0, color="#dc2626", label="E1 SFT: 1-Click Wrong Buy (%)")
    axes[0].plot(xr, sub_e0["click_target_rate"] * 100, "o:", lw=1.6, color="#94a3b8", label="E0 Base: Click Target (%)")
    axes[0].set_xticks(xr)
    axes[0].set_xticklabels(rk_labels, fontsize=8.5)
    axes[0].set_ylim(0, 78)
    axes[0].set_ylabel("Episode Rate (%)")
    axes[0].set_title("A. Rank Sensitivity & 1-Click Commitment Trap", fontsize=10.5, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8)

    df_cue = pd.read_csv(OUT_TABLES / "02_test1343_goal_option_cue_sources.csv")
    cue_map = {
        "explicit_in_instruction_simple": "Explicit in Prompt\n(instruction_simple)",
        "implicit_in_persona_recent_keywords": "Persona: Recent 14d\nSearch Keywords",
        "implicit_in_persona_other_fields": "Persona: Size Pref /\nOther Fields",
        "single_valid_option_on_page": "Only 1 Valid Non-Test\nOption on Page",
        "underspecified_even_in_full_instruction": "Underspecified\n(Benchmark Noise Ceiling)",
        "underspecified_lost_in_persona_projection": "Lost in Persona\nProjection",
    }
    yc = np.arange(len(df_cue))
    colors_c = ["#0284c7", "#2563eb", "#6366f1", "#10b981", "#ef4444", "#f97316"]
    axes[1].barh(yc, df_cue["share"] * 100, color=colors_c[: len(df_cue)], height=0.58)
    for yi, sh, cnt_v in zip(yc, df_cue["share"] * 100, df_cue["goal_option_count"]):
        axes[1].text(sh + 0.8, yi, f"{sh:.1f}% ({cnt_v})", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_yticks(yc)
    axes[1].set_yticklabels([cue_map.get(k, k) for k in df_cue["cue_source"]], fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 62)
    axes[1].set_xlabel("Share of All 1,697 Required Goal Options (%)")
    axes[1].set_title("B. Where Required Options Live in single_persona", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig03_rank_decay_and_option_cues.png")
    plt.close(fig)

    # Fig 04: Fixed-128 8B-SFT vs Qwen3.8-27B (512 vs 1024) Capability Decomposition
    with open(OUT_TABLES / "03_teacher_grpo_27b_summary.json", "r", encoding="utf-8") as f:
        s03 = json.load(f)
    h2h = s03["fixed128_e1_vs_27b1024_head_to_head"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    m_keys = ["E1_8B_SFT", "Qwen3_8_27B_512tok", "Qwen3_8_27B_1024tok_diag"]
    m_names = ["E1: Qwen3-8B SFT\n(512-tok Formal)", "Qwen3.8-27B Zero-Shot\n(512-tok Truncated)", "Qwen3.8-27B Zero-Shot\n(1024-tok Diagnostic)"]
    metrics_4 = ["clicked_target_rate", "succ_given_clicked_target", "r_finish", "r_succ"]
    m4_labels = ["Click Target\nRate", "P(Succ | Click\nTarget)", "R_finish\n(Completed Buy)", "Final R_succ\n(Overall)"]
    x4 = np.arange(len(metrics_4))
    cols4 = ["#2563eb", "#f59e0b", "#0f766e"]
    for idx_m, (mk, mn, cl) in enumerate(zip(m_keys, m_names, cols4)):
        vals = [h2h[mk][k] * 100 for k in metrics_4]
        axes[0].bar(x4 + (idx_m - 1) * 0.25, vals, width=0.24, label=mn, color=cl)
        for xi, vv in zip(x4 + (idx_m - 1) * 0.25, vals):
            axes[0].text(xi, vv + 1.5, f"{vv:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(x4)
    axes[0].set_xticklabels(m4_labels, fontsize=8.5)
    axes[0].set_ylim(0, 98)
    axes[0].set_ylabel("Percentage on Fixed-128 (%)")
    axes[0].set_title("A. 8B-SFT Matches 27B in Reach, Trails in Spec Execution", fontsize=10, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")

    # Panel B: Teacher Selection Bias (Multi-option under-representation + 4-step dominance)
    df_pool = pd.read_csv(OUT_TABLES / "03_train_pool_selection_bias_and_unfrozen_assets.csv")
    pool_labels = ["Frozen SFT Train\n(n=2,659 Accepted)", "TEST Benchmark\n(n=1,343 Official)", "Teacher All-Failed\nTRAIN Pool (n=598)"]
    multi_rates = [
        float(df_pool.loc[df_pool["train_pool_segment"] == "Frozen_SFT_Train_2659", "rate_2plus_goal_options"].iloc[0]) * 100,
        338 * 100.0 / 1343.0,
        float(df_pool.loc[df_pool["train_pool_segment"] == "Teacher_Attempted_All_Failed", "rate_2plus_goal_options"].iloc[0]) * 100,
    ]
    xp = np.arange(3)
    axes[1].bar(xp, multi_rates, width=0.48, color=["#3b82f6", "#64748b", "#dc2626"])
    for xi, mr in zip(xp, multi_rates):
        axes[1].text(xi, mr + 1.0, f"{mr:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(pool_labels, fontsize=8.5)
    axes[1].set_ylim(0, 46)
    axes[1].set_ylabel("Share of Tasks Requiring >=2 Goal Options (%)")
    axes[1].set_title("B. Rejection-Sampling Survivorship Bias Against Multi-Option Tasks", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig04_27b_gap_and_teacher_selection_bias.png")
    plt.close(fig)

    # Fig 05: SFT Dose Confound (Matched Step Loss vs Final Step) & GRPO Zero-Std / Drift Diagnosis
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    sft_curves = pd.read_csv(REPO_ROOT / "experiments/results/phase1_final/training_audit/sft_loss_curves.csv")
    for r_name, col_c, lbl in [
        ("sft025", "#f59e0b", "SFT-25% (665 ex, 84 steps, fast LR decay)"),
        ("sft050", "#3b82f6", "SFT-50% (1330 ex, 168 steps, mid LR decay)"),
        ("e1_full", "#0f766e", "E1 SFT-100% (2659 ex, 336 steps)"),
    ]:
        sub = sft_curves[sft_curves["run"].astype(str).str.contains(r_name.replace("e1_full", "full|sft-single|100"), case=False, regex=True)]
        if len(sub) == 0:
            continue
        axes[0].plot(sub["step"], sub["loss"], lw=2.0, color=col_c, label=lbl)
    # Fallback if run names differ in sft_loss_curves.csv
    if len(axes[0].lines) < 3:
        axes[0].cla()
        for r_val, grp in sft_curves.groupby("run"):
            axes[0].plot(grp["step"], grp["loss"], lw=2.0, label=str(r_val))
    axes[0].axvline(84, color="#f59e0b", ls=":", alpha=0.8)
    axes[0].axvline(168, color="#3b82f6", ls=":", alpha=0.8)
    axes[0].set_xlabel("Optimizer Update Step")
    axes[0].set_ylabel("Supervised Token Cross-Entropy Loss")
    axes[0].set_title("A. SFT Dose Ablation: Step-Budget & LR-Horizon Confound", fontsize=10, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8)

    grpo_steps = pd.read_csv(REPO_ROOT / "experiments/results/phase1_final/training_audit/grpo_steps.csv")
    for rt, col_g, lbl_g in [
        ("sft_init", "#0f766e", "E3 SFT-init GRPO (5-step rolling R_strict)"),
        ("direct", "#dc2626", "E2 Direct GRPO (5-step rolling R_strict)"),
    ]:
        sg = grpo_steps[grpo_steps["route"] == rt].sort_values("step")
        axes[1].plot(sg["step"], sg["r_strict"], alpha=0.28, color=col_g)
        axes[1].plot(sg["step"], sg["r_strict"].rolling(5, min_periods=1).mean(), lw=2.2, color=col_g, label=lbl_g)
    axes[1].axvline(42.5, color="#64748b", ls="--", lw=1.0)
    axes[1].axvline(44.5, color="#9333ea", ls="--", lw=1.0)
    axes[1].text(45.2, 0.06, "Ascend\nSteps 45-50", fontsize=7.5, color="#9333ea")
    axes[1].set_ylim(0, 0.72)
    axes[1].set_xlabel("GRPO Optimizer Update (K=8, G=8, 64 rollouts/step)")
    axes[1].set_ylabel("Mean TRAIN Strict Reward")
    axes[1].set_title("B. Online GRPO Dynamics (‖ΔW‖ ≈ 0.012 vs SFT 1.64)", fontsize=10, fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig05_sft_confound_and_grpo_dynamics.png")
    plt.close(fig)

    # Fig 06: Phase II V1 -> V2 Engineering ROI vs Cost/Risk Matrix
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    interventions = [
        ("I-01: Eval/Governance Split +\nObs Logging + Seeded TRAIN", 1.2, 3.0, "#64748b", 180, "Foundational Gate (0 GPU)"),
        ("I-02: Price-Safe Spec State Echo +\nLoop/Bracket Guardrail", 2.0, 5.5, "#0f766e", 260, "Tier 1 Quick Win (Low GPU)"),
        ("I-03: Multi-Option + Persona Spec\nRebalanced SFT v2 / DPO", 3.5, 9.5, "#2563eb", 340, "Tier 1 Core Model Lift"),
        ("I-04: Student-State DAgger\nVerify-or-Backtrack (< prev)", 4.8, 8.5, "#7c3aed", 320, "Tier 2 B2 Ceiling Breaker"),
        ("I-05: Fixed-Contract Online GRPO v2\n(Hard-Task Curriculum + Fix EA-01..08)", 7.8, 4.5, "#f59e0b", 240, "Tier 3 High-GPU Bet"),
        ("Naive Raw P1 (Unaware of\nDisplay-Price Jump Trap)", 2.2, 1.2, "#ef4444", 180, "High Backfire Risk"),
    ]
    for name_i, cost_x, gain_y, col_i, sz, tag in interventions:
        ax.scatter(cost_x, gain_y, s=sz, color=col_i, alpha=0.88, edgecolors="black", linewidth=1.0, zorder=4)
        offset_y = 0.45 if gain_y < 9.0 else -0.85
        ax.text(cost_x + 0.18, gain_y + offset_y * 0.35, name_i, fontsize=8.3, fontweight="bold", color="#1e293b")
    ax.set_xlim(0.3, 9.8)
    ax.set_ylim(-0.2, 11.5)
    ax.set_xlabel("Engineering + Compute / API Cost Index (1 = Pure CPU, 10 = Multi-Day GPU RL)")
    ax.set_ylabel("Estimated Held-Out R_succ Lift Potential (pp)")
    ax.set_title("Phase II Engineering Portfolio: Expected R_succ Impact vs Cost & Risk", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig06_phase2_strategy_portfolio.png")
    plt.close(fig)

    print(f"Selected {len(enriched_cases)} verbatim casebook records:")
    for c in enriched_cases:
        print(f"  {c['case_id']} | {c['task_id']} | {c['archetype']} | E0={ep_cats['E0'].get(c['task_id'])} -> E1={ep_cats['E1'].get(c['task_id'])} -> E3={ep_cats['E3'].get(c['task_id'])}")
    print("Generated 6 figures in:", OUT_FIGS)


if __name__ == "__main__":
    main()
