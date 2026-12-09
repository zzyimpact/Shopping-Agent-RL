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
from harness.normalizer import normalize_action, parse_action_v2
from harness.state_echo import format_state_echo, inject_state_echo
from harness.state_tracker import SessionStateTracker
from rollout.harness_interface import HarnessIdentity, TurnDecision
from rollout.protocol import format_available_actions


@dataclass(frozen=True)
class ServerRejectionDecision:
    """Explicit safety decision after a server-side action rejection or 4xx error."""

    should_continue: bool
    feedback_observation: str | None
    intervention_tag: str
    intervention_category: str
    terminate_status: str | None = None
    reason: str | None = None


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
                raw_action_class=guard.raw_action_class,
                intervention_category=guard.intervention_category,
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
            raw_action_class=guard.raw_action_class,
            intervention_category=guard.intervention_category,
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

    @staticmethod
    def _is_purchase_action(action: str) -> bool:
        name, arg = parse_action_v2(str(action).strip())
        return name == "click" and isinstance(arg, str) and arg.strip().lower() == "buy now"

    def _consume_server_recovery_budget(self) -> bool:
        """Consume blocking budget for a verified-safe server rejection; return True if still within budget."""
        self.budget.consecutive_blocking_interventions += 1
        self.budget.total_blocking_interventions += 1
        return not (
            self.budget.consecutive_blocking_interventions > self.config.max_consecutive_interventions
            or self.budget.total_blocking_interventions > self.config.max_total_interventions
        )

    def on_env_malformed_error(
        self,
        *,
        executed_action: str,
        status_code: int | None,
        error_code: str | None,
        raw_observation: str,
        available_actions: Mapping[str, Any] | None = None,
    ) -> ServerRejectionDecision:
        """Handle HTTP 4xx `TeacherEnvError(kind='invalid_action')` safely.

        ONLY HTTP 422 with explicit `error_code == 'malformed_action'` is provably rejected
        BEFORE `env.step()` executes on `remote_teacher_env_service.py` (zero side effects).
        Any other 4xx/unknown rejection cannot prove state invariance and MUST abort safely
        as `server_state_uncertain`.
        """
        if not self.config.enable_m4_soft_invalid_recovery:
            return ServerRejectionDecision(
                should_continue=False,
                feedback_observation=None,
                intervention_tag="none",
                intervention_category="none",
                terminate_status="malformed_action" if error_code == "malformed_action" else "invalid_action",
                reason="soft_recovery_disabled",
            )

        if status_code != 422 or error_code != "malformed_action" or not isinstance(available_actions, Mapping):
            self.tracker.mark_degraded("server_error_state_uncertain")
            return ServerRejectionDecision(
                should_continue=False,
                feedback_observation=None,
                intervention_tag="server_unsafe_rejection_abort",
                intervention_category="m4_server_unsafe_abort",
                terminate_status="server_state_uncertain",
                reason=f"unverified_server_error:status={status_code},code={error_code}",
            )

        if not self._consume_server_recovery_budget():
            return ServerRejectionDecision(
                should_continue=False,
                feedback_observation=None,
                intervention_tag="server_malformed_recovery_exhausted",
                intervention_category="m4_budget_exhausted",
                terminate_status="invalid_action_exhausted",
                reason="server_422_malformed_budget_exhausted",
            )

        msg = (
            f'[服务端格式拒绝] 服务端在执行前拒绝了格式不合法的动作 "{executed_action}"（HTTP 422 malformed_action），'
            "未改变当前页面状态。请按合法格式重新输出动作。"
        )
        echo = format_state_echo(self.tracker, self.config) if self.config.enable_m2_state_tracker else None
        body = f"{msg}\n{echo}" if echo else msg
        return ServerRejectionDecision(
            should_continue=True,
            feedback_observation=body + format_available_actions(available_actions),
            intervention_tag="server_malformed_recovery",
            intervention_category="m4_server_recovery",
            reason="verified_pre_step_422_malformed",
        )

    def on_env_invalid_step(
        self,
        *,
        executed_action: str,
        pre_observation: str,
        pre_available_actions: Mapping[str, Any] | None,
        post_observation: str,
        post_available_actions: Mapping[str, Any] | None,
        step_done: bool,
        server_state_unchanged: bool | None = None,
    ) -> ServerRejectionDecision:
        """Handle HTTP 200 `action_valid=False` ONLY when server & visible state invariance are strictly verified.

        WP6 safety hardening:
        - Identical visible page/buttons alone does NOT strictly prove zero internal server/RNG
          mutation when `env.step()` ran. Recovery is therefore allowed ONLY when the server
          explicitly attests `server_state_unchanged=True` (i.e., V2 pre-step skip before `env.step()`)
          AND all client-side safety gates pass (`done=False`, non-`buy now`, non-empty post state,
          byte-identical observation & available actions).
        - Otherwise, abort safely as `server_state_uncertain`.
        """
        if not self.config.enable_m4_soft_invalid_recovery:
            return ServerRejectionDecision(
                should_continue=False,
                feedback_observation=None,
                intervention_tag="none",
                intervention_category="none",
                terminate_status="invalid_action",
                reason="soft_recovery_disabled",
            )

        # Safety gate 1: never continue if environment reported terminal done/over
        if step_done:
            self.tracker.mark_degraded("server_invalid_step_done")
            return ServerRejectionDecision(
                should_continue=False,
                feedback_observation=None,
                intervention_tag="server_unsafe_rejection_abort",
                intervention_category="m4_server_unsafe_abort",
                terminate_status="server_state_uncertain",
                reason="server_reported_done_on_invalid_action",
            )

        # Safety gate 2: never auto-recover a rejected purchase action (`buy now`)
        if self._is_purchase_action(executed_action):
            self.tracker.mark_degraded("server_rejected_buy_now_uncertain")
            return ServerRejectionDecision(
                should_continue=False,
                feedback_observation=None,
                intervention_tag="server_unsafe_rejection_abort",
                intervention_category="m4_server_unsafe_abort",
                terminate_status="server_state_uncertain",
                reason="refuse_auto_recover_after_server_buy_now_rejection",
            )

        # Safety gate 3: require complete post-step observation & available_actions
        if not post_observation or not isinstance(post_available_actions, Mapping) or not isinstance(pre_available_actions, Mapping):
            self.tracker.mark_degraded("server_missing_post_state")
            return ServerRejectionDecision(
                should_continue=False,
                feedback_observation=None,
                intervention_tag="server_unsafe_rejection_abort",
                intervention_category="m4_server_unsafe_abort",
                terminate_status="server_state_uncertain",
                reason="missing_post_step_observation_or_available_actions",
            )

        # Safety gate 4: verify observed page & available actions are byte-for-byte unchanged
        if post_observation != pre_observation or dict(post_available_actions) != dict(pre_available_actions):
            self.tracker.mark_degraded("server_side_effect_on_invalid_action")
            return ServerRejectionDecision(
                should_continue=False,
                feedback_observation=None,
                intervention_tag="server_unsafe_rejection_abort",
                intervention_category="m4_server_unsafe_abort",
                terminate_status="server_state_uncertain",
                reason="post_step_state_diverged_despite_action_valid_false",
            )

        # Safety gate 5: require explicit server attestation that env.step/session/RNG was not mutated
        if server_state_unchanged is not True:
            self.tracker.mark_degraded("server_internal_state_unverified")
            return ServerRejectionDecision(
                should_continue=False,
                feedback_observation=None,
                intervention_tag="server_unsafe_rejection_abort",
                intervention_category="m4_server_unsafe_abort",
                terminate_status="server_state_uncertain",
                reason="server_did_not_attest_zero_internal_side_effects",
            )

        if not self._consume_server_recovery_budget():
            return ServerRejectionDecision(
                should_continue=False,
                feedback_observation=None,
                intervention_tag="server_invalid_recovery_exhausted",
                intervention_category="m4_budget_exhausted",
                terminate_status="invalid_action_exhausted",
                reason="server_invalid_budget_exhausted",
            )

        msg = (
            f'[服务端拒绝提示] 服务端在执行前拒绝了动作 "{executed_action}"（action_valid=False），'
            "服务端已确认未修改会话状态，且最新观测与可用按钮与执行前一致。请从下方可点击按钮中选择一个合法操作。"
        )
        echo = format_state_echo(self.tracker, self.config) if self.config.enable_m2_state_tracker else None
        body = f"{msg}\n{echo}" if echo else msg
        return ServerRejectionDecision(
            should_continue=True,
            feedback_observation=body + format_available_actions(post_available_actions),
            intervention_tag="server_invalid_recovery",
            intervention_category="m4_server_recovery",
            reason="verified_pre_step_server_invalid_unchanged",
        )

    def state_snapshot(self) -> dict[str, Any] | None:
        if not self.config.enable_m2_state_tracker:
            return {"budget": self.budget.snapshot()}
        snap = self.tracker.snapshot()
        snap["budget"] = self.budget.snapshot()
        return snap
