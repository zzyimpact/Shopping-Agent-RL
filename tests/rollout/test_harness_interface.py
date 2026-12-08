"""Tests for Evaluation V2 native logging and dual-channel HarnessHook interface (Stage 0A)."""

from __future__ import annotations

from dataclasses import dataclass
import json

from rollout.harness_interface import (
    HARNESS_INTERFACE_VERSION,
    HarnessIdentity,
    NOOP_V1_HARNESS_VERSION,
    NoOpV1Harness,
    TurnDecision,
    canonical_config_sha256,
)
from training.eval import evaluate_policy
from training.rollout import AgentRollout
from tests.training.test_rollout import FakeEnv, FakePolicy, step_payload


def _rich_step_payload(observation: str, *, done: bool = False, success: bool = False, valid: bool = True):
    payload = step_payload(observation, done=done, success=success, valid=valid)
    payload["available_actions"] = {"has_search_bar": False, "clickables": ["buy now", "红色"]}
    if done:
        payload["purchase"] = {
            "asin": "1234567890",
            "category": "服饰›上衣›T恤",
            "name": "纯棉T恤",
            "price": 88.0,
            "options": {"颜色": "红色"},
            "goal": "PRIVATE_SHOULD_NOT_LEAK",
        }
    return payload


def test_noop_v1_harness_produces_native_traces_and_zero_interventions(tmp_path):
    envs = iter([
        FakeEnv([
            _rich_step_payload("item page"),
            _rich_step_payload("done", done=True, success=True),
        ])
    ])
    policy = FakePolicy([
        "Thought: search\nAction: search[纯棉T恤]",
        "Thought: buy\nAction: click[buy now]",
    ])
    summary = evaluate_policy(
        policy=policy,
        scenario="single",
        task_ids=["1234567890"],
        env_factory=lambda: next(envs),
        output_dir=tmp_path,
        run_identity={"run_id": "fixture-v1", "dataset_id": "unit-fixture", "model_id": "fake-policy"},
    )
    assert summary["episodes"] == 1
    assert summary["metrics"]["r_succ"] == 1.0

    # Check eval_identity.json
    identity = json.loads((tmp_path / "eval_identity.json").read_text(encoding="utf-8"))
    assert identity["trace_provenance"] == "native"
    assert identity["run_id"] == "fixture-v1"
    assert identity["harness"]["harness_version"] == NOOP_V1_HARNESS_VERSION
    assert identity["harness"]["interface_version"] == HARNESS_INTERFACE_VERSION

    # Check episodes.jsonl has sanitized terminal_purchase & reward_detail, zero PRIVATE leakage
    ep_rows = [json.loads(line) for line in (tmp_path / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(ep_rows) == 1
    ep = ep_rows[0]
    assert "PRIVATE" not in json.dumps(ep)
    assert ep["trace_provenance"] == "native"
    assert ep["harness_version"] == NOOP_V1_HARNESS_VERSION
    assert ep["intervention_counts"] == {}
    assert ep["terminal_purchase"] == {
        "purchased_asin": "1234567890",
        "purchased_category": "服饰›上衣›T恤",
        "purchased_name": "纯棉T恤",
        "purchased_price": 88.0,
        "purchased_options": {"颜色": "红色"},
    }
    assert ep["reward_detail"]["r_type"] == 1.0

    # Check turns.jsonl captures raw & sent observations + dual-channel actions
    turns = [json.loads(line) for line in (tmp_path / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(turns) == 2
    assert turns[0]["policy_observation_raw"] == "Instruction: buy shoes"
    assert turns[0]["policy_observation_sent"] == "Instruction: buy shoes"
    assert turns[0]["raw_extracted_action"] == "search[纯棉T恤]"
    assert turns[0]["executed_action"] == "search[纯棉T恤]"
    assert turns[0]["harness_intervention"] == "none"
    assert turns[1]["step_done"] is True
    assert turns[1]["terminated_by"] == "success"


@dataclass
class _StubInterventionHarness:
    """Test-only stub proving Stage 1 Harness V2 hooks work without rewriting AgentRollout."""

    echoed: bool = False

    def identity(self) -> HarnessIdentity:
        return HarnessIdentity(
            harness_version="stub-v2-test",
            harness_config_sha256=canonical_config_sha256({"mode": "stub-v2"}),
            protocol_mode="v2-stub",
        )

    def on_reset(self, *, task_id, scenario, raw_observation, available_actions=None) -> str:
        return raw_observation

    def before_step(self, *, raw_response, raw_extracted_action, canonical, available_actions=None) -> TurnDecision:
        if raw_extracted_action == "click[bad]":
            return TurnDecision(
                raw_model_response=raw_response,
                raw_extracted_action=raw_extracted_action,
                harness_intervention="soft_invalid_recovery_stub",
                executed_action=None,
                send_to_env=False,
                local_feedback_observation="[stub feedback] 请点击合法按钮",
                intervention_reason="not_in_clickables",
                tracker_state_snapshot={"page": "item", "selected": {}},
            )
        if raw_extracted_action == 'click["buy now"]':
            return TurnDecision(
                raw_model_response=raw_response,
                raw_extracted_action=raw_extracted_action,
                harness_intervention="normalized_quotes_stub",
                executed_action="click[buy now]",
                env_response_payload="Action: click[buy now]",
                send_to_env=True,
                intervention_reason="stripped_quotes",
            )
        return TurnDecision(
            raw_model_response=raw_response,
            raw_extracted_action=raw_extracted_action,
            harness_intervention="none",
            executed_action=raw_extracted_action,
            env_response_payload=raw_response,
            send_to_env=True,
        )

    def after_step(self, *, executed_action, raw_observation, available_actions=None, action_valid=None) -> str:
        self.echoed = True
        return raw_observation + "\n[stub state]"

    def state_snapshot(self):
        return {"echoed": self.echoed}


def test_dual_channel_harness_hook_records_raw_vs_executed_and_local_recovery():
    env = FakeEnv([_rich_step_payload("done", done=True, success=True)])
    policy = FakePolicy([
        "Thought: try bad\nAction: click[bad]",
        'Thought: now buy\nAction: click["buy now"]',
    ])
    result = AgentRollout(
        policy=policy,
        env_factory=lambda: env,
        scenario="single",
        harness_factory=_StubInterventionHarness,
    ).run("1234567890")

    assert result.status == "success"
    assert result.harness_version == "stub-v2-test"
    assert result.intervention_counts == {
        "soft_invalid_recovery_stub": 1,
        "normalized_quotes_stub": 1,
    }
    assert len(result.turn_traces) == 2
    assert result.turn_traces[0]["raw_extracted_action"] == "click[bad]"
    assert result.turn_traces[0]["executed_action"] is None
    assert result.turn_traces[0]["harness_intervention"] == "soft_invalid_recovery_stub"
    assert result.turn_traces[1]["raw_extracted_action"] == 'click["buy now"]'
    assert result.turn_traces[1]["executed_action"] == "click[buy now]"
    assert result.turn_traces[1]["harness_intervention"] == "normalized_quotes_stub"
    assert env.responses == ["Action: click[buy now]"]
