"""Dual-channel Harness Hook interface for Evaluation V2 and future Stage 1 Harness V2.

Stage 0A scope:
- Defines the versioned hook contract (`HarnessHook`, `HarnessIdentity`, `TurnDecision`)
  and the exact V1 pass-through implementation (`NoOpV1Harness`).
- Does NOT implement Harness V2 rules (M1-M5); Stage 1 will plug in a concrete
  `ShopHarnessV2` implementing this interface without changing `AgentRollout` or `evaluate_policy`.
- Strict boundary: hooks may only inspect policy-visible observations, available actions,
  and raw model responses; never evaluator-only goal/reward fields.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Mapping, Protocol


HARNESS_INTERFACE_VERSION = "harness-interface-v1"
NOOP_V1_HARNESS_VERSION = "v1-noop"


def canonical_config_sha256(config: Mapping[str, Any]) -> str:
    blob = json.dumps(dict(config), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class HarnessIdentity:
    harness_version: str
    harness_config_sha256: str
    interface_version: str = HARNESS_INTERFACE_VERSION
    protocol_mode: str = "v1"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class TurnDecision:
    """Dual-channel record separating raw model output from executed environment action."""

    raw_model_response: str
    raw_extracted_action: str | None
    harness_intervention: str = "none"
    executed_action: str | None = None
    env_response_payload: str | None = None
    send_to_env: bool = True
    local_feedback_observation: str | None = None
    terminate_status: str | None = None
    intervention_reason: str | None = None
    tracker_state_snapshot: dict[str, Any] | None = None
    # Evaluation V2 decoupling fields separating raw model behavior from Harness intervention.
    raw_action_class: str = "unknown"
    intervention_category: str = "none"


class HarnessHook(Protocol):
    """Minimal session-scoped hook contract shared across Eval, future GRPO, and Teacher V2."""

    def identity(self) -> HarnessIdentity:
        ...

    def on_reset(
        self,
        *,
        task_id: str,
        scenario: str,
        raw_observation: str,
        available_actions: Mapping[str, Any] | None = None,
    ) -> str:
        """Transform initial reset observation (must return raw_observation unchanged in V1)."""
        ...

    def before_step(
        self,
        *,
        raw_response: str,
        raw_extracted_action: str | None,
        canonical: bool,
        available_actions: Mapping[str, Any] | None = None,
    ) -> TurnDecision:
        """Inspect model response and decide whether to pass through, normalize, or intercept."""
        ...

    def after_step(
        self,
        *,
        executed_action: str,
        raw_observation: str,
        available_actions: Mapping[str, Any] | None = None,
        action_valid: bool | None = None,
    ) -> str:
        """Transform post-step observation (must return raw_observation unchanged in V1)."""
        ...

    def state_snapshot(self) -> dict[str, Any] | None:
        """Return optional policy-visible session state snapshot for trace logging."""
        ...


@dataclass
class NoOpV1Harness:
    """Strict Phase I V1 pass-through harness: zero observation edits, zero interventions."""

    _config: dict[str, Any] = field(default_factory=lambda: {"mode": "v1-noop"})

    def identity(self) -> HarnessIdentity:
        return HarnessIdentity(
            harness_version=NOOP_V1_HARNESS_VERSION,
            harness_config_sha256=canonical_config_sha256(self._config),
            interface_version=HARNESS_INTERFACE_VERSION,
            protocol_mode="v1",
        )

    def on_reset(
        self,
        *,
        task_id: str,
        scenario: str,
        raw_observation: str,
        available_actions: Mapping[str, Any] | None = None,
    ) -> str:
        return raw_observation

    def before_step(
        self,
        *,
        raw_response: str,
        raw_extracted_action: str | None,
        canonical: bool,
        available_actions: Mapping[str, Any] | None = None,
    ) -> TurnDecision:
        # Read-only uniform raw action classification for V1/V2 evaluation parity;
        # does NOT alter V1 execution, payload, or termination semantics in any way.
        from harness.normalizer import classify_raw_action_uniform

        if isinstance(available_actions, Mapping):
            raw_cls = classify_raw_action_uniform(
                raw_response=raw_response,
                raw_extracted_action=raw_extracted_action,
                available_actions=available_actions,
            )
        else:
            raw_cls = "valid_exact" if canonical else "model_format_unparseable"

        if not canonical:
            return TurnDecision(
                raw_model_response=raw_response,
                raw_extracted_action=raw_extracted_action,
                harness_intervention="none",
                executed_action=None,
                env_response_payload=None,
                send_to_env=False,
                terminate_status="malformed_action",
                raw_action_class=raw_cls,
                intervention_category="none",
            )
        return TurnDecision(
            raw_model_response=raw_response,
            raw_extracted_action=raw_extracted_action,
            harness_intervention="none",
            executed_action=raw_extracted_action,
            env_response_payload=raw_response,
            send_to_env=True,
            raw_action_class=raw_cls,
            intervention_category="none",
        )

    def after_step(
        self,
        *,
        executed_action: str,
        raw_observation: str,
        available_actions: Mapping[str, Any] | None = None,
        action_valid: bool | None = None,
    ) -> str:
        return raw_observation

    def state_snapshot(self) -> dict[str, Any] | None:
        return None
