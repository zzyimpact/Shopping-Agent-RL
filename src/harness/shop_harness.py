"""ShopHarnessV2 — Modular Harness V2 implementing the `HarnessHook` contract.

Unifies M1 (conservative normalization), M2 (pure-observation session state
tracking), M3 (price-safe state echo), M4 (loop guard & soft invalid-action
recovery), and M5 (configurable soft buy reminder) behind the dual-channel
`HarnessHook` interface shared by `AgentRollout`, `evaluate_policy`, future
Teacher V2, GRPO, and offline trajectory re-projection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from harness.config import HarnessV2Config
from harness.guards import BudgetState, evaluate_guards
from harness.normalizer import normalize_action
from harness.state_echo import format_state_echo, inject_state_echo
from harness.state_tracker import SessionStateTracker
from rollout.harness_interface import HarnessIdentity, TurnDecision
from rollout.protocol import format_available_actions


@dataclass
class ShopHarnessV2:
    """Session-scoped Harness V2 implementation."""

    config: HarnessV2Config = field(default_factory=HarnessV2Config)
    tracker: SessionStateTracker = field(default_factory=SessionStateTracker)
    budget: BudgetState = field(default_factory=BudgetState)
    _current_turn: int = 0
    _max_turns: int = 30
    _last_raw_observation: str = ""
    _last_available_actions: dict[str, Any] | None = None

    def identity(self) -> HarnessIdentity:
        return self.config.identity()

    def on_reset(
        self,
        *,
        task_id: str,
        scenario: str,
        raw_observation: str,
        available_actions: Mapping[str, Any] | None = None,
    ) -> str:
        self.budget.reset()
        self._current_turn = 0
        self._max_turns = self.config.max_total_turns
        self._last_raw_observation = raw_observation
        self._last_available_actions = dict(available_actions) if isinstance(available_actions, Mapping) else None
        if self.config.enable_m2_state_tracker:
            self.tracker.on_reset(raw_observation, available_actions=available_actions)
        return raw_observation

    def before_step(
        self,
        *,
        raw_response: str,
        raw_extracted_action: str | None,
        canonical: bool,
        available_actions: Mapping[str, Any] | None = None,
        turn_index: int | None = None,
        max_turns: int | None = None,
    ) -> TurnDecision:
        if turn_index is not None:
            self._current_turn = turn_index
        else:
            self._current_turn += 1
        if max_turns is not None:
            self._max_turns = max_turns

        avail = available_actions if isinstance(available_actions, Mapping) else self._last_available_actions
        norm = normalize_action(
            raw_response=raw_response,
            raw_extracted_action=raw_extracted_action,
            available_actions=avail,
            enable_normalization=self.config.enable_m1_normalizer,
        )
        guard = evaluate_guards(
            norm=norm,
            tracker=self.tracker,
            budget=self.budget,
            config=self.config,
            available_actions=avail,
            turn_index=self._current_turn,
            max_turns=self._max_turns,
        )
        snap = self.state_snapshot()
        if not guard.send_to_env:
            return TurnDecision(
                raw_model_response=raw_response,
                raw_extracted_action=raw_extracted_action,
                harness_intervention=guard.harness_intervention,
                executed_action=None,
                env_response_payload=None,
                send_to_env=False,
                local_feedback_observation=guard.local_feedback_observation,
                terminate_status=guard.terminate_status,
                intervention_reason=guard.intervention_reason,
                tracker_state_snapshot=snap,
            )

        executed = norm.normalized_action or raw_extracted_action
        # When M1 normalized the action, send `\nAction: <executed>` because upstream
        # `shop_agent._extract_action_from_response` splits strictly on `"\nAction: "`.
        env_payload = f"\nAction: {executed}" if (norm.changed and executed) else raw_response
        return TurnDecision(
            raw_model_response=raw_response,
            raw_extracted_action=raw_extracted_action,
            harness_intervention=guard.harness_intervention,
            executed_action=executed,
            env_response_payload=env_payload,
            send_to_env=True,
            intervention_reason=guard.intervention_reason,
            tracker_state_snapshot=snap,
        )

    def after_step(
        self,
        *,
        executed_action: str,
        raw_observation: str,
        available_actions: Mapping[str, Any] | None = None,
        action_valid: bool | None = None,
    ) -> str:
        self._last_raw_observation = raw_observation
        self._last_available_actions = dict(available_actions) if isinstance(available_actions, Mapping) else None

        if action_valid is not False:
            self.budget.record_valid_env_progress()

        if self.config.enable_m2_state_tracker:
            self.tracker.observe_page(
                raw_observation,
                available_actions=available_actions,
                executed_action=executed_action,
                action_valid=action_valid if action_valid is not None else True,
            )
            echo = format_state_echo(self.tracker, self.config)
            return inject_state_echo(raw_observation, echo)
        return raw_observation

    def on_env_invalid_step(
        self,
        *,
        executed_action: str,
        raw_observation: str,
        available_actions: Mapping[str, Any] | None = None,
    ) -> tuple[bool, str | None, str]:
        """Fallback handler if server rejects an action with `action_valid=False` after passing before_step.

        Returns ``(should_continue, feedback_observation_or_None, status_or_intervention)``.
        """
        if not self.config.enable_m4_soft_invalid_recovery:
            return False, None, "invalid_action"

        self.budget.consecutive_blocking_interventions += 1
        self.budget.total_blocking_interventions += 1
        if (
            self.budget.consecutive_blocking_interventions > self.config.max_consecutive_interventions
            or self.budget.total_blocking_interventions > self.config.max_total_interventions
        ):
            return False, None, "invalid_action_exhausted"

        msg = (
            f'[操作不可执行] 环境拒绝了动作 "{executed_action}"，页面状态未变化。'
            "请从下方可点击按钮中选择一个合法操作。"
        )
        echo = format_state_echo(self.tracker, self.config) if self.config.enable_m2_state_tracker else None
        body = f"{msg}\n{echo}" if echo else msg
        avail = available_actions if isinstance(available_actions, Mapping) else self._last_available_actions
        if isinstance(avail, Mapping):
            feedback = body + format_available_actions(avail)
        else:
            feedback = raw_observation
        return True, feedback, "soft_invalid_recovery_env_fallback"

    def state_snapshot(self) -> dict[str, Any] | None:
        if not self.config.enable_m2_state_tracker:
            return {"budget": self.budget.snapshot()}
        snap = self.tracker.snapshot()
        snap["budget"] = self.budget.snapshot()
        return snap
