"""Stage 1A Closeout Quality Patch tests:
- M4 server-side rejection safety gates (verified safe recovery vs unsafe state abort vs infra error)
- Unified effective generation budget enforcement across HarnessV2Config, AgentRollout, and Eval CLI
- Strict V1 vs V2 protocol & Dev train_rng identity validation
- Four-layer Evaluation V2 decoupling (raw model errors vs interventions vs recovery vs system outcomes)
"""

from __future__ import annotations

import hashlib
import importlib
import json

import pytest

from analysis.eval_v2_report import load_eval_run, render_markdown_report, summarize_single_run
from env.evaluation_rng import rng_contract
from env.teacher_env_client import TeacherEnvError
from harness import make_harness_factory
from training.eval import evaluate_policy
from training.rollout import AgentRollout
from tests.training.test_rollout import FakePolicy, step_payload


def _footer(has_search: bool, clickables: list[str]) -> str:
    return f"\n\n搜索功能是否可用: {has_search}\n\n可点击的按钮: {json.dumps(clickables, ensure_ascii=False)}"


def _item_obs(price: str = "200.0 to 500.0", clickables: list[str] | None = None) -> tuple[str, dict]:
    cl = clickables or ["back to search", "< prev", "灰色", "黑色", "s", "m", "description", "features", "reviews", "buy now"]
    obs = (
        f"Instruction: [SEP] 买外套 [SEP] Back to Search [SEP] < Prev [SEP] 颜色分类 [SEP] 灰色 [SEP] 黑色 "
        f"[SEP] 尺码 [SEP] s [SEP] m [SEP] 外套 [SEP] 价格: {price} [SEP] 店铺: 测试店 [SEP] Buy Now"
        + _footer(False, cl)
    )
    return obs, {"has_search_bar": False, "clickables": cl}


class _ScriptedServerEnv:
    """Simulated env whose step responses can raise TeacherEnvError or return controlled payloads."""

    def __init__(self, responses):
        self._responses = iter(responses)
        self.released = False

    def reset(self, scenario, task_id):
        obs, avail = _item_obs()
        sys_p = "sys"
        return {
            "session_id": "s-patch",
            "task_id": str(task_id),
            "scenario": scenario,
            "policy_observation": obs,
            "available_actions": avail,
            "policy_context": {
                "system_prompt": sys_p,
                "source": "patch-test",
                "prompt_hash": hashlib.sha256(sys_p.encode()).hexdigest(),
            },
        }

    def step(self, session_id, response, *, expected_task_id=None, expected_scenario=None):
        nxt = next(self._responses)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def release(self, session_id):
        self.released = True
        return {"released": True}

    def close(self):
        pass


def test_server_422_malformed_recovers_safely_while_unknown_4xx_and_infra_do_not():
    obs, avail = _item_obs()
    ok_done = step_payload(obs, done=True, success=True, valid=True)
    ok_done["available_actions"] = avail

    # 1. HTTP 422 malformed_action (provably pre-step on server) -> safe recovery -> success
    env_422 = _ScriptedServerEnv([
        TeacherEnvError("ShopSimulator HTTP 422: malformed_action", kind="invalid_action", status_code=422, error_code="malformed_action"),
        ok_done,
    ])
    res_422 = AgentRollout(
        policy=FakePolicy([
            "Thought: pick\nAction: click[灰色]",
            "Thought: buy\nAction: click[buy now]",
        ]),
        env_factory=lambda: env_422,
        scenario="single",
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res_422.status == "success"
    assert res_422.intervention_counts == {"server_malformed_recovery": 1}
    assert res_422.turn_traces[0]["intervention_category"] == "m4_server_recovery"

    # 2. Unknown 400 invalid_action error (cannot prove env.step didn't run) -> MUST abort as server_state_uncertain!
    env_unk = _ScriptedServerEnv([
        TeacherEnvError("ShopSimulator HTTP 400: invalid_action", kind="invalid_action", status_code=400, error_code="invalid_action"),
    ])
    res_unk = AgentRollout(
        policy=FakePolicy(["Thought: pick\nAction: click[灰色]"]),
        env_factory=lambda: env_unk,
        scenario="single",
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res_unk.status == "server_state_uncertain"
    assert res_unk.intervention_counts == {"server_unsafe_rejection_abort": 1}
    assert res_unk.turn_traces[0]["intervention_category"] == "m4_server_unsafe_abort"

    # 3. Infrastructure error (timeout / 500) -> MUST raise, never disguised as policy failure!
    env_infra = _ScriptedServerEnv([
        TeacherEnvError("ShopSimulator endpoint unavailable", kind="infrastructure"),
    ])
    with pytest.raises(TeacherEnvError, match="unavailable"):
        AgentRollout(
            policy=FakePolicy(["Thought: pick\nAction: click[灰色]"]),
            env_factory=lambda: env_infra,
            scenario="single",
            harness_factory=make_harness_factory("v2_default"),
        ).run("1000000001")


def test_server_http200_invalid_step_verifies_state_invariance_and_never_retries_buy_now():
    obs_same, avail_same = _item_obs(price="200.0 to 500.0")
    obs_changed, avail_changed = _item_obs(price="452.0")

    ok_done = step_payload(obs_same, done=True, success=True, valid=True)
    ok_done["available_actions"] = avail_same

    # Case A: action_valid=False with IDENTICAL pre/post obs & clickables & done=False AND server_state_unchanged=True -> safe recovery!
    inv_unchanged = step_payload(obs_same, done=False, valid=False)
    inv_unchanged["available_actions"] = avail_same
    inv_unchanged["server_state_unchanged"] = True
    res_safe = AgentRollout(
        policy=FakePolicy(["Thought: try\nAction: click[灰色]", "Thought: buy\nAction: click[buy now]"]),
        env_factory=lambda: _ScriptedServerEnv([inv_unchanged, ok_done]),
        scenario="single",
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res_safe.status == "success"
    assert res_safe.intervention_counts == {"server_invalid_recovery": 1}
    # Valid button rejected by server MUST keep raw_action_class == "valid_exact" (not misattributed as model error)!
    assert res_safe.turn_traces[0]["raw_action_class"] == "valid_exact"
    assert res_safe.turn_traces[0]["execution_outcome"] == "server_rejected_valid_action"

    # Case A2: action_valid=False with identical visible page BUT server did NOT attest server_state_unchanged=True -> MUST abort safely!
    inv_unattested = step_payload(obs_same, done=False, valid=False)
    inv_unattested["available_actions"] = avail_same
    res_unattested = AgentRollout(
        policy=FakePolicy(["Thought: try\nAction: click[灰色]"]),
        env_factory=lambda: _ScriptedServerEnv([inv_unattested]),
        scenario="single",
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res_unattested.status == "server_state_uncertain"
    assert "server_did_not_attest_zero_internal_side_effects" in str(res_unattested.turn_traces[0]["intervention_reason"])

    # Case B: action_valid=False BUT post_obs diverged (side effect!) -> MUST abort as server_state_uncertain!
    inv_diverged = step_payload(obs_changed, done=False, valid=False)
    inv_diverged["available_actions"] = avail_changed
    res_div = AgentRollout(
        policy=FakePolicy(["Thought: try\nAction: click[灰色]"]),
        env_factory=lambda: _ScriptedServerEnv([inv_diverged]),
        scenario="single",
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res_div.status == "server_state_uncertain"
    assert "post_step_state_diverged" in str(res_div.turn_traces[0]["intervention_reason"])

    # Case C: action_valid=False on `click[buy now]` -> MUST NEVER auto-recover / retry purchase!
    inv_buy = step_payload(obs_same, done=False, valid=False)
    inv_buy["available_actions"] = avail_same
    inv_buy["action"] = "click[buy now]"
    res_buy = AgentRollout(
        policy=FakePolicy(["Thought: buy\nAction: click[buy now]"]),
        env_factory=lambda: _ScriptedServerEnv([inv_buy]),
        scenario="single",
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res_buy.status == "server_state_uncertain"
    assert "buy_now" in str(res_buy.turn_traces[0]["intervention_reason"])

    # Case D: action_valid=False with done=True -> MUST abort safely!
    inv_done = step_payload(obs_same, done=True, valid=False)
    inv_done["available_actions"] = avail_same
    res_done = AgentRollout(
        policy=FakePolicy(["Thought: try\nAction: click[灰色]"]),
        env_factory=lambda: _ScriptedServerEnv([inv_done]),
        scenario="single",
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res_done.status == "server_state_uncertain"


def test_strict_v1_v2_protocol_rng_and_budget_conflict_checks(tmp_path):
    from env.teacher_env_client import TeacherEnvClient
    eval_cli = importlib.import_module("scripts.eval_policy")
    env_ver = TeacherEnvClient().expected_environment_version

    # 1. V1 evaluator MUST reject a V2 server (prevents silent protocol contamination!)
    with pytest.raises(ValueError, match="protocol_version mismatch"):
        eval_cli.validate_eval_health(
            {"environment_version": env_ver, "status": "ok", "task_split": "test", "protocol_version": "v2"},
            expected_protocol_version="v1",
        )

    # 2. V1 evaluator MUST accept legacy V1 server that omits `protocol_version`
    eval_cli.validate_eval_health(
        {"environment_version": env_ver, "status": "ok", "task_split": "test"},
        expected_protocol_version="v1",
    )

    # 3. V2 evaluator MUST reject legacy/V1 server
    with pytest.raises(ValueError, match="protocol_version mismatch"):
        eval_cli.validate_eval_health(
            {"environment_version": env_ver, "status": "ok", "task_split": "train"},
            allow_dev_manifest=True,
            expected_protocol_version="v2",
        )

    # 4. Dev manifest health check enforces matching train_rng unless opted out
    with pytest.raises(ValueError, match="train_rng mismatch"):
        eval_cli.validate_eval_health(
            {"environment_version": env_ver, "status": "ok", "task_split": "train", "protocol_version": "v2"},
            allow_dev_manifest=True,
            expected_protocol_version="v2",
            expected_train_rng=rng_contract(1),
        )
    eval_cli.validate_eval_health(
        {
            "environment_version": env_ver,
            "status": "ok",
            "task_split": "train",
            "protocol_version": "v2",
            "train_rng": rng_contract(1),
        },
        allow_dev_manifest=True,
        expected_protocol_version="v2",
        expected_train_rng=rng_contract(1),
    )

    # 5. Conflicting generation budget (`harness_config.max_total_turns != max_action_steps`) MUST be rejected!
    bad_hcfg = tmp_path / "bad_harness.json"
    bad_hcfg.write_text(json.dumps({"max_total_turns": 12}), encoding="utf-8")
    cfg = eval_cli.parse_config([
        "--scenario", "single_persona",
        "--model-path", "/tmp/m",
        "--manifest", "/tmp/man.json",
        "--output-dir", str(tmp_path / "out"),
        "--harness", "v2_default",
        "--harness-config", str(bad_hcfg),
    ])
    with pytest.raises(ValueError, match="conflicting generation budget"):
        eval_cli._load_harness_overrides(cfg)


def test_eval_v2_four_layer_audit_separates_model_errors_interventions_recovery_and_outcomes(tmp_path):
    """Showcases all 4 required distinct scenarios in a single native Eval V2 run:
    - Task 1: Raw model error (invalid button) -> M4 local recovery -> model corrects -> succeeds
    - Task 2: Valid action intercepted by M4 redundant reclick & M5 soft buy reminder -> succeeds
              (neither redundant reclick nor M5 buy reminder counts as raw model invalid error!)
    - Task 3: Server returns action_valid=False with diverged post_obs -> safe abort `server_state_uncertain`
    """
    obs, avail = _item_obs()
    obs_p1, _ = _item_obs(price="452.0")
    ok_step = step_payload(obs_p1, done=False, valid=True)
    ok_step["available_actions"] = avail
    ok_done = step_payload(obs_p1, done=True, success=True, valid=True)
    ok_done["available_actions"] = avail
    ok_done["purchase"] = {"asin": "1000000001", "category": "c", "name": "n", "price": 100.0, "options": {"颜色分类": "灰色"}}

    obs_div, avail_div = _item_obs(price="999.0")
    unsafe_inv = step_payload(obs_div, done=False, valid=False)
    unsafe_inv["available_actions"] = avail_div

    envs = iter([
        _ScriptedServerEnv([ok_done]),             # Task 1: turn 1 invalid (local), turn 2 buy now (M5 reminded), turn 3 buy now (done)
        _ScriptedServerEnv([ok_step, ok_done]),    # Task 2: turn 1 灰色, turn 2 灰色(reclick blocked), turn 3 buy now(M5 reminded), turn 4 buy now(done)
        _ScriptedServerEnv([unsafe_inv]),          # Task 3: turn 1 server returns diverged invalid -> server_state_uncertain
    ])
    policy = FakePolicy([
        # Task 1
        "Thought: bad button\nAction: click[不存在按钮]",
        "Thought: fix and buy\nAction: click[buy now]",
        "Thought: confirm buy\nAction: click[buy now]",
        # Task 2
        "Thought: pick gray\nAction: click[灰色]",
        "Thought: repeat gray\nAction: click[灰色]",
        "Thought: buy first\nAction: click[buy now]",
        "Thought: confirm buy\nAction: click[buy now]",
        # Task 3
        "Thought: pick gray\nAction: click[灰色]",
    ])

    evaluate_policy(
        policy=policy,
        scenario="single",
        task_ids=["1000000001", "1000000002", "1000000003"],
        env_factory=lambda: next(envs),
        output_dir=tmp_path,
        harness_factory=make_harness_factory("v2_with_buy_remind"),
        run_identity={"run_id": "four-layer-demo", "trace_provenance": "synthetic_fixture"},
    )

    run = load_eval_run(tmp_path, label="FourLayerDemo")
    summary = summarize_single_run(run)
    fl = summary["four_layer_audit"]

    # Layer A: Model raw behavior
    mrb = fl["model_raw_behavior"]
    assert mrb["status"] == "ok"
    # Task 1 turn 1 (model_invalid_action) = 1 raw model error;
    # Task 3 turn 1 was a VALID button (`click[灰色]`) rejected by the server -> NOT misattributed as a raw model error!
    # Task 2 redundant reclick & M5 buy now are also NOT counted as raw model invalid/format errors!
    assert mrb["raw_model_error_turn_rate"]["numerator"] == 1
    assert mrb["uniform_raw_model_error_turn_rate"]["numerator"] == 1
    assert mrb["server_rejected_valid_action_turns"] == 1
    assert mrb["redundant_reclick_turns"] == 1
    assert mrb["valid_buy_with_unselected_turns"] == 2  # Task 1 turn 2 + Task 2 turn 3
    assert mrb["episodes_with_raw_model_error_rate"]["numerator"] == 1
    assert mrb["episodes_with_raw_model_error_rate"]["denominator"] == 3

    # Layer B: Harness interventions categorized cleanly
    hi = fl["harness_interventions"]
    assert hi["by_intervention_category"]["m4_local_invalid_recovery"] == 1
    assert hi["by_intervention_category"]["m4_local_loop_guard"] == 1
    assert hi["by_intervention_category"]["m4_server_unsafe_abort"] == 1
    assert hi["by_intervention_category"]["m5_soft_buy_reminder"] == 2

    # Layer C: Recovery dynamics distinguish next-turn valid vs progress vs eventual success
    mrd = fl["model_recovery_dynamics"]
    assert mrd["m4_recovery_opportunities"] == 2  # Task 1 invalid feedback + Task 2 reclick block
    assert mrd["m4_next_turn_valid_action_rate"]["rate"] == 1.0
    # After Task 1 invalid feedback -> turn 2 was M5 reminded (valid action, NOT yet env progress);
    # After Task 2 reclick block -> turn 3 was M5 reminded (valid action, NOT yet env progress).
    assert mrd["m4_next_turn_env_progress_rate"]["rate"] == 0.0
    assert mrd["m5_buy_remind_opportunities"] == 2
    assert mrd["m5_next_turn_env_progress_rate"]["rate"] == 1.0
    assert mrd["server_unsafe_abort_rate"] == {"numerator": 1, "denominator": 3, "rate": 0.3333, "status": "ok", "unit": "episodes"}

    # Layer D: System outcomes & cost separate invalid termination (0/3!) from model raw errors (1/3!)
    soc = fl["system_outcomes_and_cost"]
    assert soc["system_invalid_termination_rate"]["numerator"] == 0
    assert soc["system_server_unsafe_abort_rate"]["numerator"] == 1
    assert soc["mean_non_env_generation_turns"] > 0
    assert soc["mean_extra_recovery_turns"] == soc["mean_non_env_generation_turns"]

    md = render_markdown_report({"run": summary})
    assert "四层行为与系统解耦审计" in md
    assert "服务端不确定中止率" in md


def test_legacy_run_marks_four_layer_raw_error_as_not_computable(tmp_path):
    ep_path = tmp_path / "legacy_episodes.jsonl"
    ep_path.write_text(
        json.dumps({
            "task_id": "1000000001",
            "scenario": "single_persona",
            "status": "success",
            "actions": ["search[a]", "click[1000000001]", "click[buy now]"],
            "steps": 3,
            "reward_metrics": {
                "r_loose": 1.0, "r_strict": 1.0, "r_succ": 1.0, "r_finish": 1.0,
                "r_category": 1.0, "r_attribute": 1.0, "r_option": 1.0, "r_price": 1.0,
            },
        }) + "\n",
        encoding="utf-8",
    )
    run = load_eval_run(ep_path, label="legacy")
    summary = summarize_single_run(run)
    fl = summary["four_layer_audit"]
    assert fl["model_raw_behavior"]["status"] == "not_computable"
    assert fl["model_recovery_dynamics"]["status"] == "not_computable"
    md = render_markdown_report({"run": summary})
    assert "missing_native_raw_action_classification" in md
    assert "不视为零错误" in md


def test_v1_and_v2_uniform_raw_action_classification_parity():
    from rollout.harness_interface import NoOpV1Harness
    from harness import make_harness_factory

    obs, avail = _item_obs(clickables=["灰色", "卷翘cp[睫毛打底膏]", "buy now"])
    v1 = NoOpV1Harness()
    v2 = make_harness_factory("v2_default")()
    v1.on_reset(task_id="1", scenario="single", raw_observation=obs, available_actions=avail)
    v2.on_reset(task_id="1", scenario="single", raw_observation=obs, available_actions=avail)

    # 1. Repairable fullwidth bracket -> both V1 and V2 classify as model_format_repairable,
    #    while V1 still preserves strict Phase I termination behavior (send_to_env=False, malformed_action).
    d1_fw = v1.before_step(raw_response="Thought: x\nAction: click【灰色】", raw_extracted_action="click【灰色】", canonical=False, available_actions=avail)
    d2_fw = v2.before_step(raw_response="Thought: x\nAction: click【灰色】", raw_extracted_action="click【灰色】", canonical=False, available_actions=avail)
    assert d1_fw.raw_action_class == "model_format_repairable"
    assert d2_fw.raw_action_class == "model_format_repairable"
    assert d1_fw.send_to_env is False and d1_fw.terminate_status == "malformed_action"
    assert d2_fw.send_to_env is True and d2_fw.executed_action == "click[灰色]"

    # 2. Embedded bracket V1 parser bug -> both V1 and V2 classify as valid_env_parser_bug_bracket (not a model error!)
    act_br = "click[卷翘cp[睫毛打底膏]]"
    d1_br = v1.before_step(raw_response=f"Thought: x\nAction: {act_br}", raw_extracted_action=act_br, canonical=True, available_actions=avail)
    d2_br = v2.before_step(raw_response=f"Thought: x\nAction: {act_br}", raw_extracted_action=act_br, canonical=True, available_actions=avail)
    assert d1_br.raw_action_class == "valid_env_parser_bug_bracket"
    assert d2_br.raw_action_class == "valid_env_parser_bug_bracket"
    assert d1_br.send_to_env is True and d1_br.env_response_payload == f"Thought: x\nAction: {act_br}"

    # 3. Nonexistent button -> both V1 and V2 classify as model_invalid_action
    d1_inv = v1.before_step(raw_response="Thought: x\nAction: click[不存在]", raw_extracted_action="click[不存在]", canonical=True, available_actions=avail)
    d2_inv = v2.before_step(raw_response="Thought: x\nAction: click[不存在]", raw_extracted_action="click[不存在]", canonical=True, available_actions=avail)
    assert d1_inv.raw_action_class == "model_invalid_action"
    assert d2_inv.raw_action_class == "model_invalid_action"
