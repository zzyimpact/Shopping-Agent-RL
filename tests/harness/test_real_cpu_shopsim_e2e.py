"""Real pure-CPU ShopSimulator + Lucene end-to-end tests for Harness V2 (M1-M5) and V1 parity.

Uses the local Catalog-Fine runtime JSON and Lucene index (skipped cleanly if absent
on machines without local ShopSimulator assets). Zero GPU, zero paid API, zero LLM calls.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest

from analysis.eval_v2_report import compare_eval_runs, load_eval_run, render_markdown_report
from harness import make_harness_factory
from harness.normalizer import parse_action_v2
from rollout.protocol import build_reset_policy_observation, build_step_policy_observation
from training.eval import evaluate_policy
from training.rollout import AgentRollout
from tests.training.test_rollout import FakePolicy

CATALOG_PATH = Path(
    os.environ.get(
        "SHOPSIM_TEST_CATALOG",
        "/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json",
    )
)
SEARCH_ROOT = Path(
    os.environ.get(
        "SHOPSIM_SEARCH_ROOT",
        "/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data",
    )
)


class _LocalRealShopEnvClient:
    """In-process adapter exposing the exact same reset/step/release contract as TeacherEnvClient,
    backed by a real CPU `WebAgentTextEnv` + Lucene search engine.
    """

    def __init__(self, server, *, protocol_version: str = "v1"):
        self.server = server
        self.protocol_version = protocol_version
        self._env = None
        self._task_id = None
        self._scenario = None
        self._slot = 0

    def reset(self, scenario: str, task_id: str):
        import web_agent_site.envs.web_agent_text_env as env_mod
        from env.evaluation_rng import local_rng, upstream_rng_scope
        import web_agent_site.engine.engine as engine_mod
        import web_agent_site.engine.goal as goal_mod

        self._task_id = str(task_id)
        self._scenario = scenario
        product = self.server.product_item_dict[self._task_id]
        goal_rng = local_rng(1, "goal", scenario, self._task_id)
        sess_rng = local_rng(1, "session", scenario, self._task_id)
        with upstream_rng_scope(goal_rng, (engine_mod, goal_mod, env_mod)):
            goal = env_mod.get_goals(
                [product],
                {self._task_id: self.server.product_prices[self._task_id]},
                if_persona=(scenario == "single_persona"),
            )[0]
        self.server.goals = [goal]
        self.server.user_sessions.pop(0, None)
        self.server.user_sessions.pop("0", None)
        with upstream_rng_scope(sess_rng, (engine_mod, goal_mod, env_mod)):
            self._env = env_mod.WebAgentTextEnv(
                observation_mode="text",
                server=self.server,
                if_persona=(scenario == "single_persona"),
            )
            obs, _ = self._env.reset(idx=0)
        inst_simple = str(getattr(self._env, "instruction_simple", ""))
        policy_inst = inst_simple if (scenario == "single_persona" and inst_simple) else str(getattr(self._env, "instruction_text", ""))
        avail = self._env.get_available_actions()
        policy_obs = build_reset_policy_observation(
            policy_inst, scenario=scenario, instruction_simple=inst_simple or None
        )
        import hashlib
        sys_prompt = "You are a shopping agent."
        policy_ctx = {
            "system_prompt": sys_prompt,
            "source": "real-cpu-e2e-fixture",
            "prompt_hash": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest(),
        }
        if scenario == "single_persona":
            persona = getattr(self._env, "user_persona", None) or {}
            policy_ctx["user_persona"] = {k: v for k, v in persona.items() if k != "__reasoning__"}
        return {
            "session_id": f"real-cpu-{self._task_id}-{self.protocol_version}",
            "task_id": self._task_id,
            "scenario": scenario,
            "observation": obs,
            "policy_observation": policy_obs,
            "available_actions": avail,
            "policy_context": policy_ctx,
            "protocol_version": self.protocol_version,
        }

    def step(self, session_id: str, response: str, *, expected_task_id=None, expected_scenario=None):
        import web_agent_site.engine.engine as engine_mod
        import web_agent_site.envs.web_agent_text_env as env_mod
        from rollout.protocol import extract_action_from_response

        action = extract_action_from_response(response)
        orig_eng = engine_mod.parse_action
        orig_env = env_mod.parse_action
        active_parse = parse_action_v2 if self.protocol_version == "v2" else orig_eng
        aname, aarg = active_parse(action)
        avail_before = self._env.get_available_actions()
        clickable_before = set(getattr(self._env, "text_to_clickable", {}) or {})
        aname = str(aname)
        arg_low = str(aarg).lower() if aarg is not None else ""
        if aname not in {"search", "click"} or not arg_low:
            from env.teacher_env_client import TeacherEnvError
            raise TeacherEnvError("ShopSimulator HTTP 422: malformed_action", kind="invalid_action", status_code=422)
        action_valid = (
            (aname == "search" and bool(aarg))
            or (aname == "click" and arg_low != "search" and arg_low in clickable_before)
        )
        try:
            if self.protocol_version == "v2":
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
        return {
            "session_id": session_id,
            "task_id": self._task_id,
            "scenario": self._scenario,
            "action": action,
            "observation": obs,
            "policy_observation": policy_obs,
            "available_actions": avail_after,
            "action_valid": bool(action_valid),
            "protocol_version": self.protocol_version,
            **status,
        }

    def release(self, session_id: str):
        return {"released": True}

    def close(self):
        if self._env is not None:
            self._env.close()


@pytest.fixture(scope="module")
def real_shopsim_server():
    if not CATALOG_PATH.is_file() or not (SEARCH_ROOT / "indexes").is_dir():
        pytest.skip("Local Catalog-Fine runtime JSON or Lucene index not available")
    os.environ["SHOPSIM_SEARCH_ROOT"] = str(SEARCH_ROOT)
    try:
        import web_agent_site.engine.engine as engine_mod
        import web_agent_site.engine.goal as goal_mod
        import web_agent_site.envs.web_agent_text_env as env_mod
    except ImportError as exc:
        pytest.skip(f"Upstream ShopSimulator not importable: {exc}")
    from env.evaluation_rng import local_rng, upstream_rng_scope

    orig_get_goals = env_mod.get_goals
    try:
        # Load full catalog + Lucene once for the module, materializing just 1 dummy goal at startup.
        env_mod.get_goals = lambda products, prices, if_persona=False: orig_get_goals(
            products[:1], {products[0]["asin"]: prices[products[0]["asin"]]}, if_persona=if_persona
        )
        with upstream_rng_scope(local_rng(1, "runtime"), (engine_mod, goal_mod, env_mod)):
            env = env_mod.WebAgentTextEnv(
                observation_mode="text",
                file_path=str(CATALOG_PATH),
                if_persona=True,
            )
    finally:
        env_mod.get_goals = orig_get_goals
    return env.server


def test_real_cpu_embedded_bracket_option_fails_in_v1_and_succeeds_in_v2(real_shopsim_server):
    """Task 931194526893: valid option `卷翘cp[睫毛打底膏+持久卷翘睫毛夹]` + single-value group `8g`."""
    tid = "931194526893"
    actions_seq = [
        "Thought: search\nAction: search[漫野睫毛打底防水不易泛白晕染浓密型卷翘]",
        f"Thought: open item\nAction: click[{tid}]",
        "Thought: pick bracketed option\nAction: click[卷翘cp[睫毛打底膏+持久卷翘睫毛夹]]",
        "Thought: pick 8g\nAction: click[8g]",
        "Thought: buy\nAction: click[buy now]",
    ]

    # V1 freezes upstream greedy parser -> breaks with malformed_action at turn 3!
    res_v1 = AgentRollout(
        policy=FakePolicy(actions_seq),
        env_factory=lambda: _LocalRealShopEnvClient(real_shopsim_server, protocol_version="v1"),
        scenario="single_persona",
    ).run(tid)
    assert res_v1.status == "malformed_action"
    assert res_v1.reward_metrics["r_succ"] == 0.0

    # V2 protocol + Harness V2 -> parses embedded brackets, tracks both groups, succeeds r_succ=1.0!
    res_v2 = AgentRollout(
        policy=FakePolicy(actions_seq),
        env_factory=lambda: _LocalRealShopEnvClient(real_shopsim_server, protocol_version="v2"),
        scenario="single_persona",
        harness_factory=make_harness_factory("v2_default"),
    ).run(tid)
    assert res_v2.status == "success"
    assert res_v2.reward_metrics["r_succ"] == 1.0
    assert res_v2.intervention_counts == {"normalized_v2_bracket_parse": 1}
    assert res_v2.terminal_purchase is not None
    assert res_v2.terminal_purchase["purchased_asin"] == tid
    assert res_v2.terminal_purchase["purchased_options"] == {
        "颜色分类": "卷翘cp[睫毛打底膏+持久卷翘睫毛夹]",
        "净含量": "8g",
    }
    # Check M3 state echo transparently noted unselected single-valid group `净含量` without auto-select illusion
    echo_turn3 = res_v2.turn_traces[2]["post_step_observation_sent"]
    assert "净含量(未选中；仅1个可选项 '8g'，不会自动选中)" in echo_turn3
    assert "仅1个有效项" not in echo_turn3


def test_real_cpu_price_jump_reclick_invariance_subpage_recovery_and_m5(real_shopsim_server, tmp_path):
    """Task 697892569507 (Case C03): verifies upstream dict-order price invariance on reclick,
    legitimate same-group revision, subpage state preservation, M3 price-range anchor,
    M4 soft recovery, and M5 soft buy reminder on real CPU WebAgentTextEnv.
    """
    tid = "697892569507"

    # 1. Directly verify upstream WebAgentTextEnv behavior on: 灰色外套(452) -> s(1086) -> 灰色外套(repeat)
    raw_client = _LocalRealShopEnvClient(real_shopsim_server, protocol_version="v2")
    raw_client.reset("single_persona", tid)
    raw_client.step("s", "\nAction: search[周六福 春秋 珠宝店 工作服 灰色 长袖 小西装 套装]")
    item_init = raw_client.step("s", f"\nAction: click[{tid}]")
    assert "价格: 200.0 to 1086.0" in item_init["policy_observation"]
    p1 = raw_client.step("s", "\nAction: click[灰色外套]")
    assert "价格: 452" in p1["policy_observation"]
    p2 = raw_client.step("s", "\nAction: click[s]")
    assert "价格: 1086" in p2["policy_observation"]
    # Re-clicking 灰色外套 does NOT refresh displayed price back to 452 because Python dict keeps 尺码 last!
    p3 = raw_client.step("s", "\nAction: click[灰色外套]")
    assert p3["policy_observation"] == p2["policy_observation"]
    assert "价格: 1086" in p3["policy_observation"]
    # Legitimate same-group revision DOES mutate server session["options"]
    raw_client.step("s", "\nAction: click[灰色外套+裤子]")
    assert real_shopsim_server.user_sessions[0]["options"] == {"颜色分类": "灰色外套+裤子", "尺码": "s"}
    raw_client.close()

    # 2. Full V1 vs V2 paired evaluation using real CPU ShopSimulator + Evaluation V2 report
    v2_scripted_responses = [
        "Thought: search\nAction: search[周六福 春秋 珠宝店 工作服 灰色 长袖 小西装 套装]",
        f"Thought: open\nAction: click[{tid}]",
        "Thought: pick gray\nAction: click[灰色外套]",
        "Thought: accidental reclick gray\nAction: click[灰色外套]",             # M4 blocks redundant reclick
        "Thought: test legit revision\nAction: click[灰色外套+裤子]",            # M4 allows legit revision
        "Thought: revise back to gray\nAction: click[灰色外套]",                 # M4 allows legit revision
        "Thought: inspect features\nAction: click[features]",
        "Thought: accidental buy in subpage\nAction: click[buy now]",            # M4 soft recovers!
        "Thought: return to item\nAction: click[< prev]",                        # M2 preserves 灰色外套!
        "Thought: buy before size\nAction: click[buy now]",                      # M5 reminds once (尺码)!
        "Thought: pick size s\nAction: click[s]",                                # Price jumps to 1086 -> M3 anchors 200.0 to 1086.0!
        "Thought: confirm buy\nAction: click[buy now]",
    ]
    v1_dir = tmp_path / "eval_v1"
    v2_dir = tmp_path / "eval_v2"

    evaluate_policy(
        policy=FakePolicy(v2_scripted_responses),
        scenario="single_persona",
        task_ids=[tid],
        env_factory=lambda: _LocalRealShopEnvClient(real_shopsim_server, protocol_version="v1"),
        output_dir=v1_dir,
        run_identity={"run_id": "cpu-real-v1", "trace_provenance": "native"},
    )
    evaluate_policy(
        policy=FakePolicy(v2_scripted_responses),
        scenario="single_persona",
        task_ids=[tid],
        env_factory=lambda: _LocalRealShopEnvClient(real_shopsim_server, protocol_version="v2"),
        output_dir=v2_dir,
        harness_factory=make_harness_factory("v2_with_buy_remind"),
        run_identity={"run_id": "cpu-real-v2", "trace_provenance": "native"},
    )

    run_v1 = load_eval_run(v1_dir, label="RealCPU-V1")
    run_v2 = load_eval_run(v2_dir, label="RealCPU-V2")
    assert run_v1.episodes[0]["status"] == "invalid_action"
    assert run_v1.episodes[0]["reward_metrics"]["r_succ"] == 0.0

    ep_v2 = run_v2.episodes[0]
    assert ep_v2["status"] == "success"
    assert ep_v2["reward_metrics"]["r_succ"] == 1.0
    assert ep_v2["generation_count"] == 12
    assert ep_v2["steps"] == 9
    assert ep_v2["local_intervention_count"] == 3
    assert ep_v2["intervention_counts"] == {
        "blocked_redundant_reclick": 1,
        "soft_invalid_recovery": 1,
        "soft_buy_remind_once": 1,
    }
    assert ep_v2["terminal_purchase"]["purchased_options"] == {"颜色分类": "灰色外套", "尺码": "s"}
    # Confirm M3 price-range anchor appeared when size s jumped displayed price to 1086
    turns_v2 = run_v2.turns_by_task[tid]
    size_turn = next(t for t in turns_v2 if t.get("executed_action") == "click[s]")
    assert "[价格参考]" in size_turn["post_step_observation_sent"]
    assert "200.0 to 1086.0" in size_turn["post_step_observation_sent"]

    # Confirm Evaluation V2 paired report renders cleanly
    cmp = compare_eval_runs(run_v1, run_v2)
    assert cmp["paired_comparison"]["r_succ_fixed_count"] == 1
    assert cmp["candidate"]["harness_audit"]["total_local_interventions"] == 3
    md = render_markdown_report(cmp)
    assert "RealCPU-V2" in md
    assert "仅具描述性" in md or "descriptive only" in md


def test_real_cpu_fullwidth_bracket_normalization_succeeds_in_v2(real_shopsim_server):
    """Task 853213556344: real E0/E1/E3 malformed `click【需漂发】北极星绿（底色够9度黄选这个）`."""
    tid = "853213556344"
    actions_seq = [
        "Thought: search\nAction: search[月之蓝染发膏 挂耳染 北极星绿]",
        f"Thought: open\nAction: click[{tid}]",
        "Thought: pick green\nAction: click【需漂发】北极星绿（底色够9度黄选这个）",
        "Thought: buy\nAction: click[buy now]",
    ]
    res_v1 = AgentRollout(
        policy=FakePolicy(actions_seq),
        env_factory=lambda: _LocalRealShopEnvClient(real_shopsim_server, protocol_version="v1"),
        scenario="single_persona",
    ).run(tid)
    assert res_v1.status == "malformed_action"

    res_v2 = AgentRollout(
        policy=FakePolicy(actions_seq),
        env_factory=lambda: _LocalRealShopEnvClient(real_shopsim_server, protocol_version="v2"),
        scenario="single_persona",
        harness_factory=make_harness_factory("v2_default"),
    ).run(tid)
    assert res_v2.status == "success"
    assert res_v2.reward_metrics["r_succ"] == 1.0
    assert res_v2.intervention_counts == {"normalized_fullwidth_bracket": 1}
    assert res_v2.normalized_action_count == 1
