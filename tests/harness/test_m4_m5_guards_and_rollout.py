"""CPU mechanism tests for Harness V2 M4 (Loop Guard & Soft Recovery), M5 (Soft Buy Reminder),
and end-to-end AgentRollout dual-channel logging & budget invariants.
"""

from __future__ import annotations

import json

from harness import HarnessV2Config, ShopHarnessV2, make_harness_factory
from training.rollout import AgentRollout
from tests.training.test_rollout import FakeEnv, FakePolicy, step_payload


def _obs_footer(has_search: bool, clickables: list[str]) -> str:
    return f"\n\n搜索功能是否可用: {has_search}\n\n可点击的按钮: {json.dumps(clickables, ensure_ascii=False)}"


def _item_step_payload(
    *,
    price: str = "200.0 to 1086.0",
    groups: dict[str, list[str]] | None = None,
    done: bool = False,
    success: bool = False,
    valid: bool = True,
):
    groups = groups or {"颜色分类": ["灰色", "黑色"], "尺码": ["s", "m"]}
    parts = ["Instruction:", "买一件灰色S码外套", "Back to Search", "< Prev"]
    clickables = ["back to search", "< prev"]
    for gname, vals in groups.items():
        parts.append(gname)
        for v in vals:
            parts.append(v)
            clickables.append(v.lower())
    parts.extend(["冬季外套", f"价格: {price}", "店铺: 测试店", "Description", "Features", "Reviews", "Buy Now"])
    clickables.extend(["description", "features", "reviews", "buy now"])
    obs = " [SEP] ".join(parts) + _obs_footer(False, clickables)
    payload = step_payload(obs, done=done, success=success, valid=valid)
    payload["available_actions"] = {"has_search_bar": False, "clickables": clickables}
    if done:
        payload["purchase"] = {
            "asin": "1000000001",
            "category": "服饰",
            "name": "冬季外套",
            "price": 300.0,
            "options": {"颜色分类": "灰色", "尺码": "s"},
        }
    return payload


def _subpage_step_payload():
    clickables = ["back to search", "< prev"]
    obs = "Instruction: [SEP] 买外套 [SEP] Back to Search [SEP] < Prev [SEP] 特性说明" + _obs_footer(False, clickables)
    payload = step_payload(obs, done=False, valid=True)
    payload["available_actions"] = {"has_search_bar": False, "clickables": clickables}
    return payload


def _reset_payload():
    import hashlib
    sys_prompt = "You are a shopping agent."
    return {
        "session_id": "session-1",
        "task_id": "1000000001",
        "scenario": "single",
        "policy_observation": "买一件灰色S码外套" + _obs_footer(True, []),
        "available_actions": {"has_search_bar": True, "clickables": []},
        "policy_context": {
            "system_prompt": sys_prompt,
            "source": "unit-test-fixture",
            "prompt_hash": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest(),
        },
    }


class _CustomFakeEnv(FakeEnv):
    def reset(self, scenario, task_id):
        self.scenario = scenario
        self.task_id = task_id
        return _reset_payload()


def test_m4_soft_invalid_recovery_from_subpage_buy_now_and_dual_budget_accounting():
    env = _CustomFakeEnv([
        _item_step_payload(price="200.0 to 1086.0"),  # search -> pretend jump directly to item for test
        _subpage_step_payload(),                      # click[features]
        _item_step_payload(price="200.0 to 1086.0"),  # click[< prev]
        _item_step_payload(price="452.0"),            # click[灰色]
        _item_step_payload(price="1086.0", done=True, success=True),  # click[buy now]
    ])
    policy = FakePolicy([
        "Thought: search\nAction: search[外套]",
        "Thought: inspect features\nAction: click[features]",
        "Thought: oops buy from subpage\nAction: click[buy now]",      # locally intercepted!
        "Thought: go back first\nAction: click[< prev]",
        "Thought: select gray\nAction: click[灰色]",
        "Thought: buy\nAction: click[buy now]",
    ])
    res = AgentRollout(
        policy=policy,
        env_factory=lambda: env,
        scenario="single",
        max_action_steps=10,
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")

    assert res.status == "success"
    assert res.generation_count == 6  # 6 model generations consumed total budget
    assert res.steps == 5             # 5 actually sent to env
    assert res.local_intervention_count == 1
    assert res.intervention_counts == {"soft_invalid_recovery": 1}
    # Check turn 3 was locally intercepted with helpful subpage hint and NOT sent to env
    t3 = res.turn_traces[2]
    assert t3["turn"] == 3
    assert t3["env_step"] is None
    assert t3["sent_to_env"] is False
    assert t3["harness_intervention"] == "soft_invalid_recovery"
    assert "< prev" in t3["post_step_observation_sent"]
    assert "可点击的按钮" in t3["post_step_observation_sent"]


def test_m4_consecutive_and_total_intervention_budgets_enforce_termination():
    # Consecutive limit = 3 -> 4th consecutive invalid action terminates as invalid_action_exhausted
    env = _CustomFakeEnv([_item_step_payload()])
    policy = FakePolicy([
        "Thought: s\nAction: search[外套]",
        "Thought: bad1\nAction: click[不存在1]",
        "Thought: bad2\nAction: click[不存在2]",
        "Thought: bad3\nAction: click[不存在3]",
        "Thought: bad4\nAction: click[不存在4]",
    ])
    res = AgentRollout(
        policy=policy,
        env_factory=lambda: env,
        scenario="single",
        max_action_steps=30,
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")

    assert res.status == "invalid_action_exhausted"
    assert res.generation_count == 5
    assert res.steps == 1
    assert res.local_intervention_count == 3
    assert res.intervention_counts["soft_invalid_recovery"] == 3
    assert res.intervention_counts["soft_invalid_recovery_exhausted"] == 1


def test_m4_redundant_reclick_blocked_while_legit_same_group_revision_allowed():
    env = _CustomFakeEnv([
        _item_step_payload(price="200.0 to 1086.0"),  # search -> item
        _item_step_payload(price="452.0"),            # click[灰色]
        _item_step_payload(price="480.0"),            # click[黑色] (legit same-group revision!)
        _item_step_payload(price="480.0", done=True, success=True),  # click[buy now]
    ])
    policy = FakePolicy([
        "Thought: s\nAction: search[外套]",
        "Thought: select gray\nAction: click[灰色]",
        "Thought: repeat gray\nAction: click[灰色]",     # redundant reclick -> blocked locally!
        "Thought: change to black\nAction: click[黑色]",  # legit revision -> allowed!
        "Thought: buy\nAction: click[buy now]",
    ])
    res = AgentRollout(
        policy=policy,
        env_factory=lambda: env,
        scenario="single",
        max_action_steps=10,
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")

    assert res.status == "success"
    assert res.generation_count == 5
    assert res.steps == 4
    assert res.intervention_counts == {"blocked_redundant_reclick": 1}
    assert res.actions == ["search[外套]", "click[灰色]", "click[黑色]", "click[buy now]"]


def test_m5_soft_buy_remind_once_allows_second_buy_and_skips_near_turn_limit():
    # Part A: remind once on first buy now with unselected group, then allow second buy now unconditionally
    env = _CustomFakeEnv([
        _item_step_payload(price="200.0 to 1086.0"),
        _item_step_payload(price="452.0"),
        _item_step_payload(price="452.0", done=True, success=True),
    ])
    policy = FakePolicy([
        "Thought: s\nAction: search[外套]",
        "Thought: gray\nAction: click[灰色]",
        "Thought: buy now first\nAction: click[buy now]",   # reminded once (尺码 unselected)
        "Thought: buy anyway\nAction: click[buy now]",      # unconditionally allowed!
    ])
    res = AgentRollout(
        policy=policy,
        env_factory=lambda: env,
        scenario="single",
        max_action_steps=10,
        harness_factory=make_harness_factory("v2_with_buy_remind"),
    ).run("1000000001")

    assert res.status == "success"
    assert res.generation_count == 4
    assert res.steps == 3
    assert res.intervention_counts == {"soft_buy_remind_once": 1}
    assert "下单前提示" in res.turn_traces[2]["post_step_observation_sent"]

    # Part B: near turn limit (max_action_steps=3, buy now on turn 2 leaves only 1 turn < 2) -> MUST NOT block!
    env_near = _CustomFakeEnv([
        _item_step_payload(price="200.0 to 1086.0"),
        _item_step_payload(price="200.0 to 1086.0", done=True, success=True),
    ])
    policy_near = FakePolicy([
        "Thought: s\nAction: search[外套]",
        "Thought: buy before limit\nAction: click[buy now]",
    ])
    res_near = AgentRollout(
        policy=policy_near,
        env_factory=lambda: env_near,
        scenario="single",
        max_action_steps=3,
        harness_factory=make_harness_factory("v2_with_buy_remind"),
    ).run("1000000001")

    assert res_near.status == "success"
    assert res_near.steps == 2
    assert res_near.intervention_counts == {}
    assert res_near.turn_traces[1]["intervention_reason"] == "buy_remind_skipped_near_turn_limit"


def test_m4_total_intervention_budget_oscillation_repeat_search_and_m1_budget_isolation():
    # 1. Total blocking intervention budget (max_total_interventions=6) triggers even when non-consecutive
    env = _CustomFakeEnv([
        _item_step_payload(price="200.0 to 1086.0"),  # search -> item
        _item_step_payload(price="452.0"),            # click[灰色]
        _item_step_payload(price="480.0"),            # click[黑色]
        _item_step_payload(price="452.0"),            # click[灰色]
    ])
    policy = FakePolicy([
        "Thought: s\nAction: search[外套]",
        "Thought: bad1\nAction: click[错1]",
        "Thought: bad2\nAction: click[错2]",
        "Thought: valid1\nAction: click[灰色]",       # resets consecutive counter!
        "Thought: bad3\nAction: click[错3]",
        "Thought: bad4\nAction: click[错4]",
        "Thought: valid2\nAction: click[黑色]",       # resets consecutive counter!
        "Thought: bad5\nAction: click[错5]",
        "Thought: bad6\nAction: click[错6]",
        "Thought: valid3\nAction: click[灰色]",       # resets consecutive counter!
        "Thought: bad7\nAction: click[错7]",          # 7th total blocking intervention -> exhausted!
    ])
    res = AgentRollout(
        policy=policy,
        env_factory=lambda: env,
        scenario="single",
        max_action_steps=30,
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res.status == "invalid_action_exhausted"
    assert res.local_intervention_count == 6
    assert res.steps == 4
    assert res.generation_count == 11

    # 2. M1 unambiguous normalizations pass through and do NOT consume blocking intervention budget
    env_m1 = _CustomFakeEnv([
        _item_step_payload(price="200.0 to 1086.0"),
        _item_step_payload(price="452.0"),
        _item_step_payload(price="1086.0"),
        _item_step_payload(price="1086.0", done=True, success=True),
    ])
    policy_m1 = FakePolicy([
        "Thought: s\nAction: search[ 外套 ]",
        'Thought: c1\nAction: click["灰色"]',
        'Thought: c2\nAction: click["s"]',
        "Thought: b\nAction: click[buy now]（确认）",
    ])
    res_m1 = AgentRollout(
        policy=policy_m1,
        env_factory=lambda: env_m1,
        scenario="single",
        max_action_steps=10,
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res_m1.status == "success"
    assert res_m1.local_intervention_count == 0
    assert res_m1.normalized_action_count == 4
    assert res_m1.steps == 4
    assert res_m1.generation_count == 4

    # 3. Legitimate new-option exploration A->B->C->D->E->F is NEVER blocked (even when revisit_guard is ON!)
    six_colors = {"颜色分类": ["红", "橙", "黄", "绿", "青", "蓝"], "尺码": ["s", "m"]}
    env_explore = _CustomFakeEnv([
        _item_step_payload(price="100.0 to 600.0", groups=six_colors),
        _item_step_payload(price="100.0", groups=six_colors),
        _item_step_payload(price="200.0", groups=six_colors),
        _item_step_payload(price="300.0", groups=six_colors),
        _item_step_payload(price="400.0", groups=six_colors),
        _item_step_payload(price="500.0", groups=six_colors),
        _item_step_payload(price="600.0", groups=six_colors),
        _item_step_payload(price="600.0", groups=six_colors, done=True, success=True),
    ])
    policy_explore = FakePolicy([
        "Thought: s\nAction: search[外套]",
        "Thought: try 1\nAction: click[红]",
        "Thought: try 2\nAction: click[橙]",
        "Thought: try 3\nAction: click[黄]",
        "Thought: try 4\nAction: click[绿]",
        "Thought: try 5\nAction: click[青]",
        "Thought: try 6\nAction: click[蓝]",
        "Thought: buy\nAction: click[buy now]",
    ])
    res_explore = AgentRollout(
        policy=policy_explore,
        env_factory=lambda: env_explore,
        scenario="single",
        max_action_steps=15,
        harness_factory=make_harness_factory("v2_default", overrides={"option_oscillation_mode": "revisit_guard"}),
    ).run("1000000001")
    assert res_explore.status == "success"
    assert res_explore.intervention_counts == {}
    assert res_explore.steps == 8

    # 4. Optional `revisit_guard` intercepts repeated cyclic revisits A->B->A->B->A,
    #    while STILL allowing a brand-new value C right after the guard fires!
    three_colors = {"颜色分类": ["灰色", "黑色", "藏青"], "尺码": ["s", "m"]}
    env_osc = _CustomFakeEnv([
        _item_step_payload(price="200.0 to 1086.0", groups=three_colors),
        _item_step_payload(price="452.0", groups=three_colors),  # 灰色 (first visit)
        _item_step_payload(price="480.0", groups=three_colors),  # 黑色 (first visit)
        _item_step_payload(price="452.0", groups=three_colors),  # 灰色 (revisit 1 - allowed)
        _item_step_payload(price="480.0", groups=three_colors),  # 黑色 (revisit 2 - allowed)
        # next 灰色 is revisit 3 -> intercepted! Then 藏青 (brand-new value) -> allowed!
        _item_step_payload(price="490.0", groups=three_colors),  # 藏青 (new value!)
        _item_step_payload(price="490.0", groups=three_colors, done=True, success=True),
    ])
    policy_osc = FakePolicy([
        "Thought: s\nAction: search[外套]",
        "Thought: 1\nAction: click[灰色]",
        "Thought: 2\nAction: click[黑色]",
        "Thought: 3\nAction: click[灰色]",
        "Thought: 4\nAction: click[黑色]",
        "Thought: 5\nAction: click[灰色]",  # revisit 3 -> blocked_option_oscillation!
        "Thought: 6\nAction: click[藏青]",  # brand-new value -> allowed & resets consecutive counter!
        "Thought: buy\nAction: click[buy now]",
    ])
    res_osc = AgentRollout(
        policy=policy_osc,
        env_factory=lambda: env_osc,
        scenario="single",
        max_action_steps=15,
        harness_factory=make_harness_factory("v2_default", overrides={"option_oscillation_mode": "revisit_guard"}),
    ).run("1000000001")
    assert res_osc.status == "success"
    assert res_osc.intervention_counts == {"blocked_option_oscillation": 1}
    assert res_osc.steps == 7
    assert res_osc.generation_count == 8
