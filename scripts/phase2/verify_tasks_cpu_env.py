#!/usr/bin/env python3
"""Verify official or synthesized `single_persona` tasks in real local CPU ShopSimulator + Lucene.

Explicitly distinguishes *Environment Solvability* (loading in WebAgentTextEnv, Lucene BM25
search recall, legal clickable actions under upstream V1 parser, and real get_reward == 1.0)
from *Semantic Solvability* (checked separately by independent semantic review).

Never mutates frozen `catalog-fine-runtime.json`; synthesized overlays are applied strictly
in-memory on the loaded runtime server's product entry.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from env.evaluation_rng import local_rng, upstream_rng_scope
from rewards.shopsim_reward import metrics_from_environment
from rollout.prompt import assert_no_evaluator_leakage, build_initial_messages, PolicyContext, prompt_hash, sanitize_persona
from rollout.protocol import build_reset_policy_observation


def _normalize_opt(val: str) -> str:
    return str(val).strip().replace("/", " | ").lower()


def _extract_user_visible_queries(instruction_simple: str, persona: Mapping[str, Any] | None) -> list[str]:
    """Build realistic search queries solely from policy-visible instruction_simple and persona keywords."""
    queries: list[str] = []
    if isinstance(persona, Mapping):
        beh = persona.get("行为特征")
        if isinstance(beh, Mapping):
            for kw in beh.get("最近14天搜索关键词") or []:
                s = str(kw).strip()
                if s and s not in queries:
                    queries.append(s)
    # Strip boilerplate filler from instruction_simple for a natural user query.
    s_inst = re.sub(
        r"(帮我找一下|帮我找一款|帮我找|想买一款|想买个|想买|请帮我找|麻烦帮我推荐|推荐一款|求安利一款|有没有|预算[^\s，。！？,]+|价格[^\s，。！？,]+|左右|以内|以下|以上|吗|呢|吧)",
        " ",
        str(instruction_simple or ""),
    )
    s_inst = re.sub(r"[，。！？、,.!?；;：:（）()【】\[\]\"'“”]", " ", s_inst)
    s_inst = " ".join(s_inst.split())
    if s_inst and s_inst not in queries:
        queries.append(s_inst)
    return queries[:4]


def _extract_title_fallback_query(title: str) -> str:
    s = re.sub(r"[【】\[\]()（）/\\|·•,，。！？+]", " ", str(title or ""))
    tokens = [t for t in s.split() if t]
    return " ".join(tokens[:6]) or str(title or "")[:24]


def verify_single_task(
    *,
    server: Any,
    env_module: Any,
    engine_module: Any,
    goal_module: Any,
    orig_get_goals: Any,
    task_id: str,
    overlay: Mapping[str, Any] | None,
    seed: int,
) -> dict[str, Any]:
    """Run real CPU WebAgentTextEnv reset -> search -> click product -> click options -> buy now."""
    product = server.product_item_dict.get(task_id)
    if product is None:
        return {
            "task_id": task_id,
            "loaded": False,
            "env_solvable": False,
            "error": "task_id_absent_from_runtime_catalog",
        }

    # Preserve original runtime product entry cleanly and apply in-memory overlay if synthesized.
    orig_instructions = product.get("instructions")
    orig_persona = product.get("user_persona")
    if overlay is not None:
        patched_ins = [dict(orig_instructions[0])] if orig_instructions else [{}]
        patched_ins[0]["instruction_simple"] = str(overlay["instruction_simple"])
        product["instructions"] = patched_ins
        product["user_persona"] = dict(overlay["user_persona"])

    goal_rng = local_rng(seed, "goal", "single_persona", task_id)
    session_rng = local_rng(seed, "session", "single_persona", task_id)
    env = None
    try:
        with upstream_rng_scope(goal_rng, (engine_module, goal_module, env_module)):
            goals = orig_get_goals(
                [product],
                {task_id: server.product_prices[task_id]},
                if_persona=True,
            )
        if not goals:
            return {
                "task_id": task_id,
                "loaded": False,
                "env_solvable": False,
                "error": "get_goals_returned_empty",
            }
        goal = goals[0]
        server.goals = [goal]
        server.user_sessions.pop(0, None)
        server.user_sessions.pop("0", None)

        with upstream_rng_scope(session_rng, (engine_module, goal_module, env_module)):
            env = env_module.WebAgentTextEnv(
                observation_mode="text",
                server=server,
                if_persona=True,
            )
            obs, _ = env.reset(idx=0)

        inst_simple = str(getattr(env, "instruction_simple", "") or "")
        persona = getattr(env, "user_persona", None)
        if not isinstance(persona, Mapping):
            persona = goal.get("user_persona")

        # Confirm policy-visible rendering has zero evaluator leakage.
        clean_persona = sanitize_persona(persona) if isinstance(persona, Mapping) else {}
        ctx = PolicyContext(
            scenario="single_persona",
            system_prompt="cpu-env-verify",
            source="verify_tasks_cpu_env",
            source_hash=prompt_hash("cpu-env-verify"),
            persona=clean_persona,
        )
        reset_obs = build_reset_policy_observation(
            inst_simple or str(getattr(env, "instruction_text", "")),
            scenario="single_persona",
            instruction_simple=inst_simple or None,
        )
        messages = build_initial_messages(ctx, reset_obs)
        assert_no_evaluator_leakage(messages)

        # 1. Measure realistic BM25 recall using ONLY policy-visible queries (exact SimServer list-tokenization).
        # Explicitly separate blind fixed-query strategies from oracle best-of-visible-queries upper bound.
        def _rank_for_query(q_str: str) -> int | None:
            q_tokens = q_str.strip().split()
            if not q_tokens:
                return None
            top_products = engine_module.get_top_n_product_from_keywords(
                q_tokens,
                server.search_engine,
                server.all_products,
                server.product_item_dict,
                server.product_prices,
            )
            ranks = [i + 1 for i, p in enumerate(top_products) if str(p.get("asin")) == task_id]
            return ranks[0] if ranks else None

        visible_queries = _extract_user_visible_queries(inst_simple, clean_persona)
        beh = clean_persona.get("行为特征") if isinstance(clean_persona, Mapping) else {}
        kws = [str(k).strip() for k in (beh.get("最近14天搜索关键词") or []) if str(k).strip()] if isinstance(beh, Mapping) else []
        s_inst_q = re.sub(
            r"(帮我找一下|帮我找一款|帮我找|想买一款|想买个|想买|请帮我找|麻烦帮我推荐|推荐一款|求安利一款|求一款|有没有|预算[^\s，。！？,]+|价格[^\s，。！？,]+|左右|以内|以下|以上|吗|呢|吧)",
            " ",
            str(inst_simple or ""),
        )
        s_inst_q = " ".join(re.sub(r"[，。！？、,.!?；;：:（）()【】\[\]\"'“”]", " ", s_inst_q).split())
        kw0_q = kws[0] if kws else ""
        comb_q = f"{s_inst_q} {kw0_q}".strip()

        blind_inst_rank = _rank_for_query(s_inst_q) if s_inst_q else None
        blind_kw0_rank = _rank_for_query(kw0_q) if kw0_q else None
        blind_comb_rank = _rank_for_query(comb_q) if comb_q else None

        best_visible_query = None
        best_visible_rank = None
        for q in visible_queries:
            r = blind_kw0_rank if q == kw0_q else (blind_inst_rank if q == s_inst_q else _rank_for_query(q))
            if r is not None and (best_visible_rank is None or r < best_visible_rank):
                best_visible_rank = r
                best_visible_query = q

        # 2. Choose execution search query (visible query if in Top-150; else title fallback for oracle path).
        used_fallback_query = False
        exec_query = best_visible_query
        exec_rank = best_visible_rank
        if exec_query is None or (exec_rank is not None and exec_rank > 100):
            fb_q = _extract_title_fallback_query(str(product.get("Title") or product.get("title") or ""))
            fb_rank = _rank_for_query(fb_q)
            if fb_rank is not None and (exec_rank is None or fb_rank < exec_rank):
                exec_query = fb_q
                exec_rank = fb_rank
                used_fallback_query = True

        if exec_query is None:
            return {
                "task_id": task_id,
                "loaded": True,
                "env_solvable": False,
                "visible_queries_tried": visible_queries,
                "best_visible_bm25_rank": best_visible_rank,
                "error": "target_not_recalled_in_bm25",
            }

        # 3. Execute real environment trajectory under V1 upstream parse_action.
        actions_taken: list[str] = []
        with upstream_rng_scope(session_rng, (engine_module, goal_module, env_module)):
            search_act = f"search[{exec_query}]"
            actions_taken.append(search_act)
            obs, status, _ = env.step(search_act)

            # Page through results until target_asin appears in clickables (max 15 pages).
            found_clickable = False
            for _ in range(15):
                clickables = env.get_available_actions().get("clickables") or []
                if task_id in clickables:
                    found_clickable = True
                    break
                if "next >" not in clickables:
                    break
                actions_taken.append("click[next >]")
                obs, status, _ = env.step("click[next >]")

            if not found_clickable:
                return {
                    "task_id": task_id,
                    "loaded": True,
                    "env_solvable": False,
                    "best_visible_bm25_query": best_visible_query,
                    "best_visible_bm25_rank": best_visible_rank,
                    "used_fallback_query": used_fallback_query,
                    "oracle_actions": actions_taken,
                    "error": "target_not_found_in_search_pages",
                }

            click_prod = f"click[{task_id}]"
            actions_taken.append(click_prod)
            obs, status, _ = env.step(click_prod)

            goal_options = goal.get("goal_options") or []
            if isinstance(goal_options, Mapping):
                goal_opt_vals = [str(v) for v in goal_options.values()]
            else:
                goal_opt_vals = [str(v) for v in goal_options]

            option_step_errors: list[str] = []
            for gopt in goal_opt_vals:
                clickables_now = env.get_available_actions().get("clickables") or []
                clickable_map = {str(k).lower(): str(k) for k in clickables_now}
                ng = _normalize_opt(gopt)
                chosen = clickable_map.get(ng)
                if chosen is None:
                    # Try whitespace-trimmed exact match or substring fallback.
                    chosen = next((orig for low, orig in clickable_map.items() if low.strip() == ng.strip()), None)
                if chosen is None:
                    chosen = next((orig for low, orig in clickable_map.items() if ng in low or low in ng), None)
                if chosen is None:
                    option_step_errors.append(f"option_not_clickable:{gopt}")
                    continue
                act_str = f"click[{chosen}]"
                aname, aarg = engine_module.parse_action(act_str)
                if aname != "click" or str(aarg).lower() != chosen.lower():
                    option_step_errors.append(f"v1_parse_action_blocked:{chosen}")
                    continue
                actions_taken.append(act_str)
                obs, status, _ = env.step(act_str)

            buy_act = "click[buy now]"
            actions_taken.append(buy_act)
            obs, status, _ = env.step(buy_act)

        metrics = metrics_from_environment(status, alpha=1.0) if status.get("done") or status.get("over") else {}
        r_succ = float(metrics.get("r_succ", 0.0))
        return {
            "task_id": task_id,
            "loaded": True,
            "policy_leakage_free": True,
            "instruction_simple_loaded": inst_simple,
            "visible_queries_tried": visible_queries,
            "blind_inst_simple_bm25_rank": blind_inst_rank,
            "blind_kw0_bm25_rank": blind_kw0_rank,
            "blind_inst_plus_kw0_bm25_rank": blind_comb_rank,
            "best_visible_bm25_query": best_visible_query,
            "best_visible_bm25_rank": best_visible_rank,
            "visible_bm25_in_top20": best_visible_rank is not None and best_visible_rank <= 20,
            "used_fallback_query": used_fallback_query,
            "exec_bm25_query": exec_query,
            "exec_bm25_rank": exec_rank,
            "oracle_actions": actions_taken,
            "option_step_errors": option_step_errors,
            "oracle_done": bool(status.get("done") or status.get("over")),
            "oracle_reward_metrics": metrics,
            "env_solvable": (r_succ == 1.0 and not option_step_errors),
        }
    finally:
        if env is not None:
            env.close()
        if overlay is not None:
            product["instructions"] = orig_instructions
            if orig_persona is None:
                product.pop("user_persona", None)
            else:
                product["user_persona"] = orig_persona


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-json", required=True, type=Path,
                        help="JSON manifest with `tasks` list (or JSONL with task_id + optional instruction_simple/user_persona)")
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--catalog", type=Path,
                        default=WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json")
    parser.add_argument("--search-root", type=Path,
                        default=WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data")
    parser.add_argument("--upstream-root", type=Path,
                        default=WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/ShopSimulator")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--mode", choices=("official", "synthesized_overlay"), default="official")
    args = parser.parse_args(argv)

    os.environ["SHOPSIM_SEARCH_ROOT"] = str(args.search_root)
    os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xint -Xmx256m -XX:MaxDirectMemorySize=128m")
    sys.path[:0] = [str(args.upstream_root / "shop_env"), str(args.upstream_root / "shop_env/shop_env")]

    import web_agent_site.engine.engine as engine_module
    import web_agent_site.engine.goal as goal_module
    import web_agent_site.envs.web_agent_text_env as env_module

    # Load task specs from JSON or JSONL
    raw_text = args.tasks_json.read_text(encoding="utf-8").strip()
    if args.tasks_json.suffix == ".jsonl":
        task_entries = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw_text)
        task_entries = parsed["tasks"] if isinstance(parsed, Mapping) and "tasks" in parsed else parsed

    t0 = time.monotonic()
    # Initialize shared ShopSimulator server once using the first task_id.
    orig_get_goals = env_module.get_goals
    first_id = str(task_entries[0]["task_id"])
    first_entry = task_entries[0]

    def init_goal(products, prices, if_persona=False):
        sel = [p for p in products if str(p.get("asin")) == first_id]
        if args.mode == "synthesized_overlay" and sel:
            sel = [dict(sel[0])]
            ins = [dict(sel[0]["instructions"][0])]
            ins[0]["instruction_simple"] = first_entry["instruction_simple"]
            sel[0]["instructions"] = ins
            sel[0]["user_persona"] = first_entry["user_persona"]
        return orig_get_goals(sel, {first_id: prices[first_id]}, if_persona=if_persona)

    env_module.get_goals = init_goal
    try:
        init_env = env_module.WebAgentTextEnv(
            observation_mode="text",
            file_path=str(args.catalog),
            if_persona=True,
        )
    finally:
        env_module.get_goals = orig_get_goals
    server = init_env.server
    init_env.close()
    boot_s = round(time.monotonic() - t0, 2)

    results: list[dict[str, Any]] = []
    for idx, entry in enumerate(task_entries, 1):
        tid = str(entry["task_id"])
        overlay = (
            {
                "instruction_simple": entry["instruction_simple"],
                "user_persona": entry["user_persona"],
            }
            if args.mode == "synthesized_overlay"
            else None
        )
        res = verify_single_task(
            server=server,
            env_module=env_module,
            engine_module=engine_module,
            goal_module=goal_module,
            orig_get_goals=orig_get_goals,
            task_id=tid,
            overlay=overlay,
            seed=args.seed,
        )
        results.append(res)
        if idx % 10 == 0 or idx == len(task_entries):
            passed_so_far = sum(1 for r in results if r.get("env_solvable"))
            print(f"[{idx}/{len(task_entries)}] env_solvable={passed_so_far}/{idx}", flush=True)

    total_s = round(time.monotonic() - t0, 2)
    summary = {
        "mode": args.mode,
        "protocol": "WebAgentTextEnv(observation_mode='text', if_persona=True) + V1 upstream parse_action",
        "catalog_path": str(args.catalog),
        "seed": args.seed,
        "boot_time_s": boot_s,
        "total_time_s": total_s,
        "total_tasks": len(results),
        "loaded_count": sum(1 for r in results if r.get("loaded")),
        "env_solvable_count": sum(1 for r in results if r.get("env_solvable")),
        "visible_bm25_top20_count": sum(1 for r in results if r.get("visible_bm25_in_top20")),
        "visible_bm25_top1_count": sum(1 for r in results if r.get("best_visible_bm25_rank") == 1),
        "blind_inst_simple_top1_count": sum(1 for r in results if r.get("blind_inst_simple_bm25_rank") == 1),
        "blind_inst_simple_top20_count": sum(1 for r in results if r.get("blind_inst_simple_bm25_rank") is not None and r["blind_inst_simple_bm25_rank"] <= 20),
        "blind_kw0_top1_count": sum(1 for r in results if r.get("blind_kw0_bm25_rank") == 1),
        "blind_kw0_top20_count": sum(1 for r in results if r.get("blind_kw0_bm25_rank") is not None and r["blind_kw0_bm25_rank"] <= 20),
        "blind_comb_top1_count": sum(1 for r in results if r.get("blind_inst_plus_kw0_bm25_rank") == 1),
        "blind_comb_top20_count": sum(1 for r in results if r.get("blind_inst_plus_kw0_bm25_rank") is not None and r["blind_inst_plus_kw0_bm25_rank"] <= 20),
        "visible_bm25_recalled_count": sum(1 for r in results if r.get("best_visible_bm25_rank") is not None),
        "used_fallback_query_count": sum(1 for r in results if r.get("used_fallback_query")),
        "failed_task_ids": [r["task_id"] for r in results if not r.get("env_solvable")],
        "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
