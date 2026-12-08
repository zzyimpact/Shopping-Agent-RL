#!/usr/bin/env python3
"""Controlled pure-CPU fixture demonstration of Evaluation V2 native logging and dual-channel reporting.

Explicitly tagged `trace_provenance = "synthetic_fixture"` — zero GPU/model inference is run.
Demonstrates end-to-end flow:
  AgentRollout + HarnessHook -> evaluate_policy (episodes.jsonl, turns.jsonl, eval_identity.json)
  -> eval_v2_report (terminal metrics, shared-finished conditional, process metrics, dual-channel audit)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis.eval_v2_report import compare_eval_runs, load_eval_run, render_markdown_report
from env.teacher_env_client import EnvResult
from rollout.harness_interface import HarnessIdentity, TurnDecision, canonical_config_sha256
from rollout.prompt import UPSTREAM_PERSONA_PROMPT, prompt_hash
from training.eval import evaluate_policy


class _FixtureEnv:
    def __init__(self, steps: list[dict]):
        self._steps = iter(steps)
        self.closed = False

    def reset(self, scenario: str, task_id: str) -> EnvResult:
        return EnvResult(
            {
                "session_id": f"sess-{task_id}",
                "policy_observation": f"商品搜索页 (fixture task {task_id})\n\n搜索功能是否可用: True\n\n可点击的按钮: []",
                "available_actions": {"has_search_bar": True, "clickables": []},
                "policy_context": {
                    "system_prompt": UPSTREAM_PERSONA_PROMPT,
                    "source": "cpu-fixture-demo",
                    "prompt_hash": prompt_hash(UPSTREAM_PERSONA_PROMPT),
                    "user_persona": {"用户标签": ["测试画像"]},
                },
            },
            0.0,
        )

    def step(self, session_id: str, response: str, *, expected_task_id: str, expected_scenario: str) -> EnvResult:
        return EnvResult(next(self._steps), 0.0)

    def release(self, session_id: str) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class _FixturePolicy:
    def __init__(self, responses: list[str]):
        self._it = iter(responses)
        self.last_usage = {"input_tokens": 120, "generated_tokens": 24}

    def generate(self, messages):
        return next(self._it)


@dataclass
class _DemoRecoveryHookStub:
    """Test-only fixture stub showing how Stage 1 Harness V2 hooks log raw vs executed actions."""

    def identity(self) -> HarnessIdentity:
        return HarnessIdentity(
            harness_version="demo-dual-channel-stub",
            harness_config_sha256=canonical_config_sha256({"mode": "demo-stub"}),
            protocol_mode="v2-interface-demo",
        )

    def on_reset(self, *, task_id, scenario, raw_observation, available_actions=None) -> str:
        return raw_observation

    def before_step(self, *, raw_response, raw_extracted_action, canonical, available_actions=None) -> TurnDecision:
        if raw_extracted_action == 'click["buy now"]':
            return TurnDecision(
                raw_model_response=raw_response,
                raw_extracted_action=raw_extracted_action,
                harness_intervention="normalized_quotes_demo_stub",
                executed_action="click[buy now]",
                env_response_payload="Action: click[buy now]",
                send_to_env=True,
                intervention_reason="stripped_outer_quotes_in_demo_stub",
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
        return raw_observation

    def state_snapshot(self):
        return {"demo_stub": True}


def _step(obs: str, *, valid: bool = True, done: bool = False, succ: bool = False, asin: str = "1000000001", opts: dict | None = None):
    payload = {
        "policy_observation": obs,
        "available_actions": {"has_search_bar": False, "clickables": ["buy now", "< prev"]},
        "action_valid": valid,
        "done": done,
        "reward": 1.0 if succ else 0.0,
        "reward_detail": {
            "r_type": 1.0 if done else 0.0,
            "r_att": 1.0 if succ else (0.5 if done else 0.0),
            "r_option": 1.0 if succ else 0.0,
            "r_price": 1.0 if done else 0.0,
        },
    }
    if done:
        payload["purchase"] = {
            "asin": asin,
            "category": "家居家装›测试类目",
            "name": f"测试商品-{asin}",
            "price": 99.0,
            "options": opts or {"颜色": "白色", "尺码": "L"},
        }
    return payload


def main() -> int:
    out_dir = PROJECT_ROOT / "experiments/phase2/eval_v2_examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    task_ids = ["1000000001", "1000000002", "1000000003"]
    features = {
        "1000000001": {"domain_zh": "家居家装", "is_multi_opt": True, "n_opt_groups": 2, "opt_exceeds_budget": False},
        "1000000002": {"domain_zh": "服饰鞋包饰品", "is_multi_opt": True, "n_opt_groups": 2, "opt_exceeds_budget": True},
        "1000000003": {"domain_zh": "美妆个护健康", "is_multi_opt": False, "n_opt_groups": 1, "opt_exceeds_budget": False},
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dir_a = tmp_path / "v1_noop_fixture"
        dir_b = tmp_path / "dual_channel_stub_fixture"

        envs_a = iter([
            _FixtureEnv([_step("results"), _step("item"), _step("done", done=True, succ=True, asin="1000000001")]),
            _FixtureEnv([_step("results"), _step("item"), _step("invalid", valid=False)]),
            _FixtureEnv([_step("results"), _step("wrong"), _step("done", done=True, succ=False, asin="9999999999", opts={"颜色": "红"})]),
        ])
        evaluate_policy(
            policy=_FixturePolicy([
                "Thought: s\nAction: search[商品1]", "Thought: c\nAction: click[1000000001]", "Thought: b\nAction: click[buy now]",
                "Thought: s\nAction: search[商品2]", "Thought: c\nAction: click[1000000002]", 'Thought: b\nAction: click["buy now"]',
                "Thought: s\nAction: search[商品3]", "Thought: c\nAction: click[9999999999]", "Thought: b\nAction: click[buy now]",
            ]),
            scenario="single_persona",
            task_ids=task_ids,
            env_factory=lambda: next(envs_a),
            output_dir=dir_a,
            run_identity={"run_id": "cpu-fixture-v1-noop", "dataset_id": "synthetic-3-task-fixture", "trace_provenance": "synthetic_fixture"},
        )

        envs_b = iter([
            _FixtureEnv([_step("results"), _step("item"), _step("done", done=True, succ=True, asin="1000000001")]),
            _FixtureEnv([_step("results"), _step("item"), _step("done", done=True, succ=True, asin="1000000002")]),
            _FixtureEnv([_step("results"), _step("wrong"), _step("results"), _step("item"), _step("done", done=True, succ=True, asin="1000000003", opts={"颜色": "白"})]),
        ])
        evaluate_policy(
            policy=_FixturePolicy([
                "Thought: s\nAction: search[商品1]", "Thought: c\nAction: click[1000000001]", "Thought: b\nAction: click[buy now]",
                "Thought: s\nAction: search[商品2]", "Thought: c\nAction: click[1000000002]", 'Thought: b\nAction: click["buy now"]',
                "Thought: s\nAction: search[商品3]", "Thought: c\nAction: click[9999999999]", "Thought: back\nAction: click[< prev]",
                "Thought: c2\nAction: click[1000000003]", "Thought: b\nAction: click[buy now]",
            ]),
            scenario="single_persona",
            task_ids=task_ids,
            env_factory=lambda: next(envs_b),
            output_dir=dir_b,
            harness_factory=_DemoRecoveryHookStub,
            run_identity={"run_id": "cpu-fixture-interface-demo", "dataset_id": "synthetic-3-task-fixture", "trace_provenance": "synthetic_fixture"},
        )

        run_a = load_eval_run(dir_a, label="CPU-Fixture-V1-NoOp")
        run_b = load_eval_run(dir_b, label="CPU-Fixture-DualChannel-Demo")
        report = compare_eval_runs(run_a, run_b, task_features=features)

        import json
        (out_dir / "cpu_fixture_native_demo_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "cpu_fixture_native_demo_report.md").write_text(
            render_markdown_report(report), encoding="utf-8"
        )
        print("Wrote CPU fixture demo report cleanly (provenance=synthetic_fixture).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
