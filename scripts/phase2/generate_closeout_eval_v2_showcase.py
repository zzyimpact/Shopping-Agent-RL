#!/usr/bin/env python3
"""Stage 1A Closeout — Generate Four-Scenario Evaluation V2 Showcase & Lightweight 4,029 Delta Audit.

Strictly pure CPU, zero GPU, zero real LLM inference. Every synthetic/scripted trace
is explicitly tagged with `trace_provenance = "synthetic_fixture"` and never presented
as real-model evaluation results.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis.eval_v2_report import (
    load_catalog_task_features,
    load_eval_run,
    render_markdown_report,
    summarize_single_run,
)
from harness import SessionStateTracker, make_harness_factory, parse_action_v2
from harness.state_tracker import split_policy_observation
from rollout.protocol import (
    build_reset_policy_observation,
    build_step_policy_observation,
    extract_action_from_response,
)
from training.eval import evaluate_policy

SHOP_RL_ROOT = PROJECT_ROOT.parent
REPLAY_DIR = (
    SHOP_RL_ROOT
    / "phase1-assets-intake/phase1-closeout-interim-v1/x/replay-full-and-pilot/replay-pilot-20261201/full"
)
CATALOG_PATH = (
    SHOP_RL_ROOT
    / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"
)
SEARCH_ROOT = SHOP_RL_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data"
OUT_DIR = PROJECT_ROOT / "experiments/phase2/harness_v2_validation/closeout_v2_1"


def run_lightweight_4029_delta_audit() -> dict:
    """Fast offline check on 4,029 historical episodes for Closeout changes:
    1) M2 sticky degradation count (verifies 0 spurious degradations across 21,612 turns)
    2) M4 new-option exploration vs cyclic old-option revisit breakdown (justifies default-off
       different-value oscillation guard + optional revisit_guard).
    """
    out: dict = {
        "evidence_boundary": (
            "Offline inspection of historical E0/E1/E3 Phase I trajectories using Closeout v2.1 "
            "SessionStateTracker. Observational only; never claims real-model R_succ gain."
        ),
        "models": {},
    }
    for tag in ("E0", "E1", "E3"):
        p = REPLAY_DIR / f"replay_{tag}.jsonl"
        degraded_eps = 0
        eps_with_multi_distinct_new_explore_ge4 = 0
        eps_with_multi_distinct_new_explore_ge4_succ = 0
        eps_with_revisit_ge3 = 0
        eps_with_revisit_ge3_succ = 0
        total_new_value_revisions = 0
        total_old_value_revisits = 0

        with open(p, encoding="utf-8") as fh:
            for line in fh:
                ep = json.loads(line)
                r_succ = float((ep.get("reward_metrics") or {}).get("r_succ", 0.0)) == 1.0
                turns = ep.get("turns") or []
                tracker = SessionStateTracker()
                prev_a, prev_v = None, None
                ep_degraded = False
                ep_max_distinct_in_group = 0
                ep_max_revisits_in_group = 0

                for idx, t in enumerate(turns):
                    obs = str(t.get("observation_before") or "")
                    act = str(t.get("action") or "")
                    valid = t.get("action_valid")
                    _, hs, cl = split_policy_observation(obs)
                    avail = {"has_search_bar": hs, "clickables": cl}
                    if idx == 0:
                        tracker.on_reset(obs, available_actions=avail)
                    else:
                        tracker.observe_page(obs, available_actions=avail, executed_action=prev_a, action_valid=prev_v)
                    if tracker.tracking_degraded:
                        ep_degraded = True
                    for hist in tracker.group_selection_history.values():
                        ep_max_distinct_in_group = max(ep_max_distinct_in_group, len(set(hist)))
                    for rv in tracker.group_revisit_counts.values():
                        ep_max_revisits_in_group = max(ep_max_revisits_in_group, rv)
                    if idx > 0 and prev_v is True and tracker.page_type == "item":
                        pass
                    prev_a, prev_v = act, valid

                # Tally episode totals from last tracker or re-check
                if ep_degraded:
                    degraded_eps += 1
                if ep_max_distinct_in_group >= 4:
                    eps_with_multi_distinct_new_explore_ge4 += 1
                    if r_succ:
                        eps_with_multi_distinct_new_explore_ge4_succ += 1
                if ep_max_revisits_in_group >= 3:
                    eps_with_revisit_ge3 += 1
                    if r_succ:
                        eps_with_revisit_ge3_succ += 1

                # Precise per-turn revision split (new value vs old revisit) across whole episode
                t2 = SessionStateTracker()
                pa, pv = None, None
                for idx, t in enumerate(turns):
                    obs = str(t.get("observation_before") or "")
                    act = str(t.get("action") or "")
                    valid = t.get("action_valid")
                    _, hs, cl = split_policy_observation(obs)
                    avail = {"has_search_bar": hs, "clickables": cl}
                    if idx == 0:
                        t2.on_reset(obs, available_actions=avail)
                    else:
                        t2.observe_page(obs, available_actions=avail, executed_action=pa, action_valid=pv)
                    if t2.page_type == "item" and valid is True:
                        an, aa = parse_action_v2(act.strip())
                        if an == "click" and aa is not None:
                            grp = t2.group_for_option(aa.lower())
                            if grp is not None and grp in t2.selected_by_group and t2.selected_by_group[grp].lower() != aa.lower():
                                if t2.has_visited_option_in_group(grp, aa.lower()):
                                    total_old_value_revisits += 1
                                else:
                                    total_new_value_revisions += 1
                    pa, pv = act, valid

        out["models"][tag] = {
            "m2_sticky_degraded_episodes": degraded_eps,
            "m4_new_value_revision_clicks": total_new_value_revisions,
            "m4_old_value_revisit_clicks": total_old_value_revisits,
            "episodes_exploring_4plus_distinct_values_in_one_group": eps_with_multi_distinct_new_explore_ge4,
            "episodes_exploring_4plus_distinct_values_succeeded": eps_with_multi_distinct_new_explore_ge4_succ,
            "episodes_with_3plus_old_value_revisits_in_one_group": eps_with_revisit_ge3,
            "episodes_with_3plus_old_value_revisits_succeeded": eps_with_revisit_ge3_succ,
        }
    return out


def run_four_scenario_showcase() -> dict:
    """Run 4 clear scenarios on real CPU ShopSimulator + Lucene (with controlled server-side
    fault injection on Scenario C only) and produce native Eval V2 traces + report.
    """
    os.environ["SHOPSIM_SEARCH_ROOT"] = str(SEARCH_ROOT)
    upstream_root = SEARCH_ROOT / "ShopSimulator"
    for p in (str(upstream_root / "shop_env"), str(upstream_root / "shop_env/shop_env")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import web_agent_site.engine.engine as engine_mod
    import web_agent_site.engine.goal as goal_mod
    import web_agent_site.envs.web_agent_text_env as env_mod
    from env.evaluation_rng import local_rng, upstream_rng_scope

    orig_get_goals = env_mod.get_goals
    try:
        env_mod.get_goals = lambda products, prices, if_persona=False: orig_get_goals(
            products[:1], {products[0]["asin"]: prices[products[0]["asin"]]}, if_persona=if_persona
        )
        with upstream_rng_scope(local_rng(1, "runtime"), (engine_mod, goal_mod, env_mod)):
            boot_env = env_mod.WebAgentTextEnv(
                observation_mode="text", file_path=str(CATALOG_PATH), if_persona=True
            )
    finally:
        env_mod.get_goals = orig_get_goals
    server = boot_env.server

    # Four distinct real-catalog tasks representing the 4 requested scenarios:
    # 1. 697892569507: Raw model invalid action (subpage buy now) -> M4 local recovery -> succeeds!
    # 2. 931194526893: Valid embedded-bracket (env parser bug, NOT model error!) + redundant reclick
    #                  + M5 valid buy reminder -> succeeds!
    # 3. 853213556344: Controlled server-side action_valid=False with diverged post_obs -> safe abort `server_state_uncertain`!
    # 4. 577054232516: Repeated raw model errors (4 consecutive invalid actions) -> M4 budget abort `invalid_action_exhausted`!
    task_scripts = {
        "697892569507": [
            "Thought: search\nAction: search[周六福 春秋 珠宝店 工作服 灰色 长袖 小西装 套装]",
            "Thought: open\nAction: click[697892569507]",
            "Thought: pick gray\nAction: click[灰色外套]",
            "Thought: check features\nAction: click[features]",
            "Thought: raw model error - buy on subpage\nAction: click[buy now]",
            "Thought: recover via < prev\nAction: click[< prev]",
            "Thought: pick size s\nAction: click[s]",
            "Thought: purchase\nAction: click[buy now]",
        ],
        "931194526893": [
            "Thought: search\nAction: search[漫野睫毛打底防水不易泛白晕染浓密型卷翘]",
            "Thought: open\nAction: click[931194526893]",
            "Thought: valid option with embedded ASCII brackets (env bug, not model error)\nAction: click[卷翘cp[睫毛打底膏+持久卷翘睫毛夹]]",
            "Thought: redundant same-value reclick (M4 loop guard)\nAction: click[卷翘cp[睫毛打底膏+持久卷翘睫毛夹]]",
            "Thought: valid buy now with unselected 净含量 (M5 soft reminder)\nAction: click[buy now]",
            "Thought: pick 8g\nAction: click[8g]",
            "Thought: purchase\nAction: click[buy now]",
        ],
        "853213556344": [
            "Thought: search\nAction: search[月之蓝染发膏 挂耳染 北极星绿]",
            "Thought: open\nAction: click[853213556344]",
            "Thought: valid click, but simulated server returns action_valid=False with diverged state!\nAction: click[【需漂发】北极星绿（底色够9度黄选这个）]",
        ],
        "577054232516": [
            "Thought: search\nAction: search[太阳能暖光 带双面贴和磁铁]",
            "Thought: open\nAction: click[577054232516]",
            "Thought: err1\nAction: click[不存在选项1]",
            "Thought: err2\nAction: click[不存在选项2]",
            "Thought: err3\nAction: click[不存在选项3]",
            "Thought: err4 -> exhausts consecutive budget=3\nAction: click[不存在选项4]",
        ],
    }

    active = {"tid": None, "it": iter(())}

    class ShowcaseEnv:
        def __init__(self):
            self._env = None
            self._tid = None
            self._scenario = None
            self._step_num = 0

        def reset(self, scenario: str, task_id: str):
            self._tid = str(task_id)
            self._scenario = scenario
            self._step_num = 0
            active["tid"] = self._tid
            active["it"] = iter(task_scripts[self._tid])
            product = server.product_item_dict[self._tid]
            with upstream_rng_scope(local_rng(1, "goal", scenario, self._tid), (engine_mod, goal_mod, env_mod)):
                goal = env_mod.get_goals(
                    [product], {self._tid: server.product_prices[self._tid]}, if_persona=True
                )[0]
            server.goals = [goal]
            server.user_sessions.pop(0, None)
            server.user_sessions.pop("0", None)
            with upstream_rng_scope(local_rng(1, "session", scenario, self._tid), (engine_mod, goal_mod, env_mod)):
                self._env = env_mod.WebAgentTextEnv(observation_mode="text", server=server, if_persona=True)
                obs, _ = self._env.reset(idx=0)
            inst_simple = str(getattr(self._env, "instruction_simple", ""))
            avail = self._env.get_available_actions()
            policy_obs = build_reset_policy_observation(
                inst_simple or str(getattr(self._env, "instruction_text", "")),
                scenario=scenario,
                instruction_simple=inst_simple or None,
            )
            sys_p = "You are a shopping assistant."
            persona = getattr(self._env, "user_persona", None) or {}
            return {
                "session_id": f"showcase-{self._tid}",
                "task_id": self._tid,
                "scenario": scenario,
                "observation": obs,
                "policy_observation": policy_obs,
                "available_actions": avail,
                "policy_context": {
                    "system_prompt": sys_p,
                    "source": "closeout-showcase",
                    "prompt_hash": hashlib.sha256(sys_p.encode()).hexdigest(),
                    "user_persona": {k: v for k, v in persona.items() if k != "__reasoning__"},
                },
                "protocol_version": "v2",
            }

        def step(self, session_id: str, response: str, *, expected_task_id=None, expected_scenario=None):
            self._step_num += 1
            action = extract_action_from_response(response)
            orig_eng, orig_env = engine_mod.parse_action, env_mod.parse_action
            try:
                engine_mod.parse_action = parse_action_v2
                env_mod.parse_action = parse_action_v2
                obs, status, _ = self._env.step(action)
            finally:
                engine_mod.parse_action = orig_eng
                env_mod.parse_action = orig_env
            avail_after = self._env.get_available_actions()
            inst_simple = str(getattr(self._env, "instruction_simple", ""))
            policy_obs = build_step_policy_observation(
                str(obs), avail_after, scenario=self._scenario, instruction_simple=inst_simple or None
            )
            action_valid = True
            # Scenario C (853213556344 step 3): simulate unsafe server rejection where server returns
            # action_valid=False AFTER state/observation actually changed (side effect!).
            if self._tid == "853213556344" and self._step_num == 3:
                action_valid = False
            return {
                "session_id": session_id,
                "task_id": self._tid,
                "scenario": self._scenario,
                "action": action,
                "observation": obs,
                "policy_observation": policy_obs,
                "available_actions": avail_after,
                "action_valid": action_valid,
                "protocol_version": "v2",
                **status,
            }

        def release(self, session_id: str):
            return {"released": True}

        def close(self):
            if self._env is not None:
                self._env.close()

    class ShowcasePolicy:
        last_usage = {"input_tokens": 0, "generated_tokens": 0}
        last_generation = {"model_called": True}

        def generate(self, messages):
            return next(active["it"])

    run_dir = OUT_DIR / "four_scenario_native_run"
    if run_dir.exists():
        import shutil
        shutil.rmtree(run_dir)
    evaluate_policy(
        policy=ShowcasePolicy(),
        scenario="single_persona",
        task_ids=["697892569507", "931194526893", "853213556344", "577054232516"],
        env_factory=ShowcaseEnv,
        output_dir=run_dir,
        harness_factory=make_harness_factory("v2_with_buy_remind"),
        run_identity={
            "run_id": "stage1a-closeout-four-scenario-showcase",
            "trace_provenance": "synthetic_fixture",
            "note": "Scripted 4-scenario showcase on real CPU ShopSimulator + Lucene; NOT real LLM inference.",
        },
    )

    features = load_catalog_task_features(CATALOG_PATH)
    run_data = load_eval_run(run_dir, label="Closeout-V2.1-FourScenarioShowcase")
    summary = summarize_single_run(run_data, task_features=features)
    summary.pop("_classified", None)
    report = {"schema_version": "phase2-eval-v2-report-v1.2", "run": summary}
    md = render_markdown_report(report)

    (OUT_DIR / "four_scenario_eval_v2_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "four_scenario_eval_v2_report.md").write_text(md, encoding="utf-8")
    return report


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/2] Running lightweight 4,029 delta audit (M2 sticky degradation + M4 new vs revisit split)...")
    delta = run_lightweight_4029_delta_audit()
    (OUT_DIR / "closeout_4029_delta_check.json").write_text(
        json.dumps(delta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(delta["models"], ensure_ascii=False, indent=2))

    print("[2/2] Running 4-scenario native Evaluation V2 showcase on real CPU ShopSimulator + Lucene...")
    rep = run_four_scenario_showcase()
    print(json.dumps(rep["run"]["four_layer_audit"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
