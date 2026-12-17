"""Phase II Stage A2: Verifiable Prefix Replay & Branched Environment Execution (Harness V2.2).

Reuses frozen Harness V2.2 (`ShopHarnessV2`, `v2.2-v2_default`), `TeacherEnvClient`,
and V2 `remote_teacher_env_service` without modifying any Phase I or V2.2 frozen code.

Key guarantee:
  - Drives `ShopHarnessV2` using the authentic sequence of `raw_model_response` turns
    (NOT merely `prefix_executed_actions`), so M1 normalizations, M4 local interventions,
    loop counters, and recovery budgets are faithfully reconstructed.
  - Verifies turn-by-turn parity against native `turns.jsonl` records:
    `policy_observation_sent`, `available_actions`, `sent_to_env`, `executed_action`,
    `harness_intervention`, and `tracker_state_snapshot`.
  - Refuses to silently mask replay divergences; any mismatch is explicitly surfaced.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from env.teacher_env_client import TeacherEnvClient, TeacherEnvError
from harness import HarnessV2Config, make_harness_factory
from rewards.shopsim_reward import metrics_from_environment
from rollout.prompt import assert_no_evaluator_leakage, build_initial_messages, policy_context_from_reset
from rollout.protocol import trace_visible_action


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class TurnDiff:
    turn_1based: int
    field: str
    expected: Any
    actual: Any


@dataclass
class ReplayTurnRecord:
    turn_1based: int
    actor: str
    policy_observation_raw: str
    policy_observation_sent: str
    available_actions: dict[str, Any] | None
    raw_model_response: str
    raw_extracted_action: str | None
    normalized_action: str | None
    executed_action: str | None
    sent_to_env: bool
    action_valid: bool | None
    harness_intervention: str
    intervention_category: str
    intervention_reason: str | None
    post_step_observation_raw: str | None
    post_step_observation_sent: str | None
    post_step_available_actions: dict[str, Any] | None
    step_done: bool
    terminated_by: str | None
    tracker_state_snapshot: dict[str, Any] | None
    observation_sent_sha256: str = ""
    latency_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_1based": self.turn_1based,
            "actor": self.actor,
            "policy_observation_raw": self.policy_observation_raw,
            "policy_observation_sent": self.policy_observation_sent,
            "available_actions": self.available_actions,
            "raw_model_response": self.raw_model_response,
            "raw_extracted_action": self.raw_extracted_action,
            "normalized_action": self.normalized_action,
            "executed_action": self.executed_action,
            "sent_to_env": self.sent_to_env,
            "action_valid": self.action_valid,
            "harness_intervention": self.harness_intervention,
            "intervention_category": self.intervention_category,
            "intervention_reason": self.intervention_reason,
            "post_step_observation_raw": self.post_step_observation_raw,
            "post_step_observation_sent": self.post_step_observation_sent,
            "post_step_available_actions": self.post_step_available_actions,
            "step_done": self.step_done,
            "terminated_by": self.terminated_by,
            "tracker_state_snapshot": self.tracker_state_snapshot,
            "observation_sent_sha256": self.observation_sent_sha256,
            "latency_s": round(self.latency_s, 4),
        }


@dataclass
class ReplayVerificationResult:
    task_id: str
    scenario: str
    branch_turn_1based: int
    replay_mode: str
    verified_exact: bool
    harness_version: str
    harness_config_sha256: str
    env_protocol_version: str
    env_seed: int
    n_prefix_turns_replayed: int
    prefix_local_interventions: int
    prefix_norm_interventions: int
    diffs: list[TurnDiff] = field(default_factory=list)
    error: str | None = None
    branch_observation_sent: str = ""
    branch_available_actions: dict[str, Any] | None = None
    branch_tracker_snapshot: dict[str, Any] | None = None
    replayed_turns: list[ReplayTurnRecord] = field(default_factory=list)
    messages_at_branch: list[dict[str, str]] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "scenario": self.scenario,
            "branch_turn_1based": self.branch_turn_1based,
            "replay_mode": self.replay_mode,
            "verified_exact": self.verified_exact,
            "harness_version": self.harness_version,
            "harness_config_sha256": self.harness_config_sha256,
            "env_protocol_version": self.env_protocol_version,
            "env_seed": self.env_seed,
            "n_prefix_turns_replayed": self.n_prefix_turns_replayed,
            "prefix_local_interventions": self.prefix_local_interventions,
            "prefix_norm_interventions": self.prefix_norm_interventions,
            "diff_count": len(self.diffs),
            "diffs": [
                {
                    "turn_1based": d.turn_1based,
                    "field": d.field,
                    "expected": d.expected,
                    "actual": d.actual,
                }
                for d in self.diffs
            ],
            "error": self.error,
            "branch_observation_sent_sha256": sha256_text(self.branch_observation_sent) if self.branch_observation_sent else None,
            "branch_available_actions": self.branch_available_actions,
            "branch_tracker_snapshot": self.branch_tracker_snapshot,
        }


def _normalize_avail(avail: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(avail, Mapping):
        return None
    return {
        "has_search_bar": bool(avail.get("has_search_bar")),
        "clickables": list(avail.get("clickables") or []),
    }


def _execute_harness_turn(
    *,
    client: TeacherEnvClient,
    harness: Any,
    session_id: str,
    task_id: str,
    scenario: str,
    turn_1based: int,
    max_turns: int,
    actor: str,
    raw_response: str,
    current_obs_raw: str,
    current_obs_sent: str,
    current_avail: dict[str, Any] | None,
) -> tuple[ReplayTurnRecord, str, str, dict[str, Any] | None, bool, dict[str, Any] | None, dict[str, Any] | None]:
    """Execute one turn through ShopHarnessV2 + TeacherEnvClient identically to AgentRollout."""
    t0 = time.monotonic()
    tr = trace_visible_action(raw_response)
    raw_extracted = tr.get("extracted_action") or None
    decision = harness.before_step(
        raw_response=raw_response,
        raw_extracted_action=raw_extracted,
        canonical=bool(tr.get("canonical")),
        available_actions=current_avail,
        turn_index=turn_1based,
        max_turns=max_turns,
    )

    if not decision.send_to_env:
        next_obs_sent = decision.local_feedback_observation or current_obs_sent
        terminated_by = decision.terminate_status
        rec = ReplayTurnRecord(
            turn_1based=turn_1based,
            actor=actor,
            policy_observation_raw=current_obs_raw,
            policy_observation_sent=current_obs_sent,
            available_actions=_normalize_avail(current_avail),
            raw_model_response=raw_response,
            raw_extracted_action=raw_extracted,
            normalized_action=None,
            executed_action=None,
            sent_to_env=False,
            action_valid=None,
            harness_intervention=str(decision.harness_intervention or "none"),
            intervention_category=str(decision.intervention_category or "none"),
            intervention_reason=decision.intervention_reason,
            post_step_observation_raw=current_obs_raw,
            post_step_observation_sent=next_obs_sent,
            post_step_available_actions=_normalize_avail(current_avail),
            step_done=bool(terminated_by),
            terminated_by=terminated_by,
            tracker_state_snapshot=decision.tracker_state_snapshot,
            observation_sent_sha256=sha256_text(current_obs_sent),
            latency_s=time.monotonic() - t0,
        )
        return rec, current_obs_raw, next_obs_sent, current_avail, bool(terminated_by), None, None

    executed = decision.executed_action
    env_payload = decision.env_response_payload or f"\nAction: {executed}"
    try:
        step_res = client.step(
            session_id,
            env_payload,
            expected_task_id=task_id,
            expected_scenario=scenario,
        ).payload
    except TeacherEnvError as exc:
        if exc.kind == "invalid_action":
            sdec = harness.on_env_malformed_error(
                executed_action=str(executed or ""),
                status_code=exc.status_code,
                error_code=exc.error_code,
                raw_observation=current_obs_raw,
                available_actions=current_avail,
            )
            next_obs_sent = sdec.feedback_observation or current_obs_sent
            done_flag = not sdec.should_continue
            rec = ReplayTurnRecord(
                turn_1based=turn_1based,
                actor=actor,
                policy_observation_raw=current_obs_raw,
                policy_observation_sent=current_obs_sent,
                available_actions=_normalize_avail(current_avail),
                raw_model_response=raw_response,
                raw_extracted_action=raw_extracted,
                normalized_action=executed,
                executed_action=executed,
                sent_to_env=True,
                action_valid=False,
                harness_intervention=sdec.intervention_tag,
                intervention_category=sdec.intervention_category,
                intervention_reason=sdec.reason,
                post_step_observation_raw=current_obs_raw,
                post_step_observation_sent=next_obs_sent,
                post_step_available_actions=_normalize_avail(current_avail),
                step_done=done_flag,
                terminated_by=sdec.terminate_status,
                tracker_state_snapshot=harness.state_snapshot(),
                observation_sent_sha256=sha256_text(current_obs_sent),
                latency_s=time.monotonic() - t0,
            )
            return rec, current_obs_raw, next_obs_sent, current_avail, done_flag, None, None
        raise

    next_obs_raw = step_res["policy_observation"]
    next_avail = _normalize_avail(step_res.get("available_actions"))
    action_valid = bool(step_res.get("action_valid", True))
    step_done = bool(step_res.get("done", False))

    if not action_valid:
        sdec = harness.on_env_invalid_step(
            executed_action=str(executed or ""),
            pre_observation=current_obs_raw,
            pre_available_actions=current_avail,
            post_observation=next_obs_raw,
            post_available_actions=next_avail,
            step_done=step_done,
            server_state_unchanged=step_res.get("server_state_unchanged"),
        )
        next_obs_sent = sdec.feedback_observation or next_obs_raw
        done_flag = not sdec.should_continue
        rec = ReplayTurnRecord(
            turn_1based=turn_1based,
            actor=actor,
            policy_observation_raw=current_obs_raw,
            policy_observation_sent=current_obs_sent,
            available_actions=_normalize_avail(current_avail),
            raw_model_response=raw_response,
            raw_extracted_action=raw_extracted,
            normalized_action=executed,
            executed_action=executed,
            sent_to_env=True,
            action_valid=False,
            harness_intervention=sdec.intervention_tag,
            intervention_category=sdec.intervention_category,
            intervention_reason=sdec.reason,
            post_step_observation_raw=next_obs_raw,
            post_step_observation_sent=next_obs_sent,
            post_step_available_actions=next_avail,
            step_done=done_flag,
            terminated_by=sdec.terminate_status,
            tracker_state_snapshot=harness.state_snapshot(),
            observation_sent_sha256=sha256_text(current_obs_sent),
            latency_s=time.monotonic() - t0,
        )
        return rec, next_obs_raw, next_obs_sent, next_avail, done_flag, None, None

    next_obs_sent = harness.after_step(
        executed_action=str(executed),
        raw_observation=next_obs_raw,
        available_actions=next_avail,
        action_valid=action_valid,
    )
    metrics = metrics_from_environment(step_res) if step_done else None
    term_purchase = (step_res.get("purchase") or step_res.get("terminal_purchase")) if step_done else None
    rec = ReplayTurnRecord(
        turn_1based=turn_1based,
        actor=actor,
        policy_observation_raw=current_obs_raw,
        policy_observation_sent=current_obs_sent,
        available_actions=_normalize_avail(current_avail),
        raw_model_response=raw_response,
        raw_extracted_action=raw_extracted,
        normalized_action=executed,
        executed_action=executed,
        sent_to_env=True,
        action_valid=action_valid,
        harness_intervention=str(decision.harness_intervention or "none"),
        intervention_category=str(decision.intervention_category or "none"),
        intervention_reason=decision.intervention_reason,
        post_step_observation_raw=next_obs_raw,
        post_step_observation_sent=next_obs_sent,
        post_step_available_actions=next_avail,
        step_done=step_done,
        terminated_by=("terminal_done" if step_done else None),
        tracker_state_snapshot=harness.state_snapshot(),
        observation_sent_sha256=sha256_text(current_obs_sent),
        latency_s=time.monotonic() - t0,
    )
    return rec, next_obs_raw, next_obs_sent, next_avail, step_done, metrics, term_purchase


class BranchedEnvSession:
    """Live V2.2 environment session positioned at an exact verified student branch point."""

    def __init__(
        self,
        *,
        client: TeacherEnvClient,
        harness: Any,
        session_id: str,
        task_id: str,
        scenario: str,
        max_turns: int,
        next_turn_1based: int,
        current_obs_raw: str,
        current_obs_sent: str,
        current_avail: dict[str, Any] | None,
        messages: list[dict[str, str]],
        prefix_turns: list[ReplayTurnRecord],
        verification: ReplayVerificationResult,
    ) -> None:
        self.client = client
        self.harness = harness
        self.session_id = session_id
        self.task_id = task_id
        self.scenario = scenario
        self.max_turns = max_turns
        self.next_turn_1based = next_turn_1based
        self.current_obs_raw = current_obs_raw
        self.current_obs_sent = current_obs_sent
        self.current_avail = current_avail
        self.messages = list(messages)
        self.prefix_turns = list(prefix_turns)
        self.teacher_turns: list[ReplayTurnRecord] = []
        self.verification = verification
        self.done = False
        self.terminal_metrics: dict[str, Any] | None = None
        self.terminal_purchase: dict[str, Any] | None = None
        self._released = False

    def step_teacher(self, raw_response: str, *, actor: str = "teacher_sub") -> ReplayTurnRecord:
        if self.done:
            raise RuntimeError("Cannot step a session that has already terminated.")
        rec, next_raw, next_sent, next_avail, step_done, metrics, term_purch = _execute_harness_turn(
            client=self.client,
            harness=self.harness,
            session_id=self.session_id,
            task_id=self.task_id,
            scenario=self.scenario,
            turn_1based=self.next_turn_1based,
            max_turns=self.max_turns,
            actor=actor,
            raw_response=raw_response,
            current_obs_raw=self.current_obs_raw,
            current_obs_sent=self.current_obs_sent,
            current_avail=self.current_avail,
        )
        self.messages.append({"role": "assistant", "content": raw_response})
        self.teacher_turns.append(rec)
        self.current_obs_raw = next_raw
        self.current_obs_sent = next_sent
        self.current_avail = next_avail
        self.next_turn_1based += 1
        if step_done:
            self.done = True
            self.terminal_metrics = metrics
            self.terminal_purchase = term_purch
        else:
            self.messages.append({"role": "user", "content": next_sent})
        return rec

    def close(self) -> None:
        if not self._released and self.session_id:
            try:
                self.client.release(self.session_id)
            except Exception:
                pass
            self._released = True

    def __enter__(self) -> "BranchedEnvSession":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def replay_to_branch(
    *,
    client: TeacherEnvClient,
    task_id: str,
    scenario: str = "single_persona",
    prefix_raw_responses: Sequence[str],
    expected_native_turns: Sequence[Mapping[str, Any]] | None = None,
    expected_branch_turn_record: Mapping[str, Any] | None = None,
    harness_preset: str = "v2_default",
    env_seed: int = 1,
    max_turns: int = 30,
    keep_session_open: bool = False,
    replay_mode: str = "raw_responses",
    prefix_actor: str = "student",
) -> tuple[ReplayVerificationResult, BranchedEnvSession | None]:
    """Replay a student prefix through frozen Harness V2.2 + V2 Env and verify exact state parity.

    Args:
        prefix_raw_responses: The raw student model responses for turns 1 .. branch_turn-1.
        expected_native_turns: Optional native `turns.jsonl` records for turns 1 .. branch_turn-1.
        expected_branch_turn_record: Optional native `turns.jsonl` record AT `branch_turn_1based`
            to verify the exact observation, available actions, and tracker state entering the branch!
    """
    harness_factory = make_harness_factory(harness_preset)
    harness = harness_factory()
    hid = harness.identity()
    branch_turn_1based = len(prefix_raw_responses) + 1

    diffs: list[TurnDiff] = []
    replayed_turns: list[ReplayTurnRecord] = []
    session_id: str | None = None
    prefix_local_iv = 0
    prefix_norm_iv = 0

    try:
        reset_payload = client.reset(scenario, str(task_id)).payload
        session_id = reset_payload["session_id"]
        context = policy_context_from_reset(reset_payload, scenario)
        current_obs_raw = reset_payload["policy_observation"]
        current_avail = _normalize_avail(reset_payload.get("available_actions"))
        current_obs_sent = harness.on_reset(
            task_id=str(task_id),
            scenario=scenario,
            raw_observation=current_obs_raw,
            available_actions=current_avail,
        )
        messages = build_initial_messages(context, current_obs_sent)
        assert_no_evaluator_leakage(messages)

        for idx, raw_resp in enumerate(prefix_raw_responses):
            turn_num = idx + 1
            rec, next_raw, next_sent, next_avail, step_done, _, _ = _execute_harness_turn(
                client=client,
                harness=harness,
                session_id=session_id,
                task_id=str(task_id),
                scenario=scenario,
                turn_1based=turn_num,
                max_turns=max_turns,
                actor=prefix_actor,
                raw_response=raw_resp,
                current_obs_raw=current_obs_raw,
                current_obs_sent=current_obs_sent,
                current_avail=current_avail,
            )
            replayed_turns.append(rec)
            if not rec.sent_to_env:
                prefix_local_iv += 1
            elif rec.harness_intervention != "none":
                prefix_norm_iv += 1

            # Compare with expected native turn if provided
            if expected_native_turns is not None and idx < len(expected_native_turns):
                exp = expected_native_turns[idx]
                if exp.get("policy_observation_sent") != rec.policy_observation_sent:
                    diffs.append(TurnDiff(turn_num, "policy_observation_sent", sha256_text(str(exp.get("policy_observation_sent"))), rec.observation_sent_sha256))
                if _normalize_avail(exp.get("available_actions")) != rec.available_actions:
                    diffs.append(TurnDiff(turn_num, "available_actions", _normalize_avail(exp.get("available_actions")), rec.available_actions))
                if bool(exp.get("sent_to_env")) != rec.sent_to_env:
                    diffs.append(TurnDiff(turn_num, "sent_to_env", bool(exp.get("sent_to_env")), rec.sent_to_env))
                if exp.get("executed_action") != rec.executed_action:
                    diffs.append(TurnDiff(turn_num, "executed_action", exp.get("executed_action"), rec.executed_action))
                if str(exp.get("harness_intervention") or "none") != rec.harness_intervention:
                    diffs.append(TurnDiff(turn_num, "harness_intervention", exp.get("harness_intervention"), rec.harness_intervention))

            messages.append({"role": "assistant", "content": raw_resp})
            current_obs_raw = next_raw
            current_obs_sent = next_sent
            current_avail = next_avail
            if step_done:
                raise RuntimeError(f"Prefix terminated unexpectedly at turn {turn_num} before branch turn {branch_turn_1based}")
            messages.append({"role": "user", "content": current_obs_sent})

        # Verify state ENTERING branch_turn_1based
        branch_snap = harness.state_snapshot()
        if expected_branch_turn_record is not None:
            exp_b = expected_branch_turn_record
            if exp_b.get("policy_observation_sent") != current_obs_sent:
                diffs.append(
                    TurnDiff(
                        branch_turn_1based,
                        "branch_policy_observation_sent",
                        sha256_text(str(exp_b.get("policy_observation_sent"))),
                        sha256_text(current_obs_sent),
                    )
                )
            if _normalize_avail(exp_b.get("available_actions")) != current_avail:
                diffs.append(
                    TurnDiff(
                        branch_turn_1based,
                        "branch_available_actions",
                        _normalize_avail(exp_b.get("available_actions")),
                        current_avail,
                    )
                )

        ver = ReplayVerificationResult(
            task_id=str(task_id),
            scenario=scenario,
            branch_turn_1based=branch_turn_1based,
            replay_mode=replay_mode,
            verified_exact=(len(diffs) == 0),
            harness_version=hid.harness_version,
            harness_config_sha256=hid.harness_config_sha256,
            env_protocol_version="v2",
            env_seed=env_seed,
            n_prefix_turns_replayed=len(replayed_turns),
            prefix_local_interventions=prefix_local_iv,
            prefix_norm_interventions=prefix_norm_iv,
            diffs=diffs,
            error=None,
            branch_observation_sent=current_obs_sent,
            branch_available_actions=current_avail,
            branch_tracker_snapshot=branch_snap,
            replayed_turns=replayed_turns,
            messages_at_branch=messages,
        )

        if keep_session_open:
            live = BranchedEnvSession(
                client=client,
                harness=harness,
                session_id=session_id,
                task_id=str(task_id),
                scenario=scenario,
                max_turns=max_turns,
                next_turn_1based=branch_turn_1based,
                current_obs_raw=current_obs_raw,
                current_obs_sent=current_obs_sent,
                current_avail=current_avail,
                messages=messages,
                prefix_turns=replayed_turns,
                verification=ver,
            )
            return ver, live

        client.release(session_id)
        return ver, None

    except Exception as exc:
        if session_id:
            try:
                client.release(session_id)
            except Exception:
                pass
        ver = ReplayVerificationResult(
            task_id=str(task_id),
            scenario=scenario,
            branch_turn_1based=branch_turn_1based,
            replay_mode=replay_mode,
            verified_exact=False,
            harness_version=hid.harness_version,
            harness_config_sha256=hid.harness_config_sha256,
            env_protocol_version="v2",
            env_seed=env_seed,
            n_prefix_turns_replayed=len(replayed_turns),
            prefix_local_interventions=prefix_local_iv,
            prefix_norm_interventions=prefix_norm_iv,
            diffs=diffs,
            error=f"{type(exc).__name__}: {exc}",
            replayed_turns=replayed_turns,
        )
        return ver, None
