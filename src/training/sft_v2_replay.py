"""Phase II Stage A2 / A3.0: Verifiable Prefix Replay & Branched Environment Execution (Harness V2.2).

Reuses frozen Harness V2.2 (`ShopHarnessV2`, `v2.2-v2_default`), `TeacherEnvClient`,
and V2 `remote_teacher_env_service` without modifying any Phase I or V2.2 frozen code.

Stage A3.0 hard guarantees (WP-A3.0-2):
  1. Never returns misleading `verified_exact=True` when no expected native reference is provided.
     Explicitly reports `verification_status`:
       - `"verified_exact"`: reference turns AND branch reference provided, complete, and 0 diffs.
       - `"unverified_no_reference"`: replay succeeded without error, but no reference was given.
       - `"incomplete_reference"`: expected turn count != replayed prefix count, or critical fields missing.
       - `"mismatch"`: one or more verified fields diverged from the reference.
       - `"replay_error"`: runtime/environment/termination error during replay.
  2. Verifies turn-by-turn parity across raw responses, visible observations (raw & sent SHA-256),
     available actions, extracted/normalized/executed actions, `sent_to_env`, `action_valid`,
     Harness interventions, post-step observations/actions, AND full `tracker_state_snapshot`
     (repeat-search streak/query, bounce flag, blocking/normalization/invalid counters, selected
     options, price reference state, and remaining turn budget).
  3. Explicitly binds environment protocol version, Harness version/config SHA-256, seed, and
     max_turns, and explicitly lists `verified_fields` vs `unverifiable_fields` boundaries.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from env.teacher_env_client import TeacherEnvClient, TeacherEnvError
from harness import make_harness_factory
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
    verification_status: str
    harness_version: str
    harness_config_sha256: str
    env_protocol_version: str
    env_seed: int
    max_turns: int
    remaining_env_turn_budget: int
    n_prefix_turns_replayed: int
    prefix_local_interventions: int
    prefix_norm_interventions: int
    diffs: list[TurnDiff] = field(default_factory=list)
    error: str | None = None
    branch_observation_raw: str = ""
    branch_observation_sent: str = ""
    branch_available_actions: dict[str, Any] | None = None
    branch_tracker_snapshot: dict[str, Any] | None = None
    verified_fields: list[str] = field(default_factory=list)
    unverifiable_fields: list[str] = field(default_factory=list)
    replayed_turns: list[ReplayTurnRecord] = field(default_factory=list)
    messages_at_branch: list[dict[str, str]] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "scenario": self.scenario,
            "branch_turn_1based": self.branch_turn_1based,
            "replay_mode": self.replay_mode,
            "verified_exact": self.verified_exact,
            "verification_status": self.verification_status,
            "harness_version": self.harness_version,
            "harness_config_sha256": self.harness_config_sha256,
            "env_protocol_version": self.env_protocol_version,
            "env_seed": self.env_seed,
            "max_turns": self.max_turns,
            "remaining_env_turn_budget": self.remaining_env_turn_budget,
            "n_prefix_turns_replayed": self.n_prefix_turns_replayed,
            "prefix_local_interventions": self.prefix_local_interventions,
            "prefix_norm_interventions": self.prefix_norm_interventions,
            "verified_fields": list(self.verified_fields),
            "unverifiable_fields": list(self.unverifiable_fields),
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


def _canonical_tracker_snapshot(snap: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(snap, Mapping):
        return None
    out: dict[str, Any] = {}
    for k, v in snap.items():
        if isinstance(v, Mapping):
            out[str(k)] = _canonical_tracker_snapshot(v)
        elif isinstance(v, list):
            out[str(k)] = list(v)
        else:
            out[str(k)] = v
    return out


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
        snap = decision.tracker_state_snapshot or harness.state_snapshot()
        rec = ReplayTurnRecord(
            turn_1based=turn_1based,
            actor=actor,
            policy_observation_raw=current_obs_raw,
            policy_observation_sent=current_obs_sent,
            available_actions=_normalize_avail(current_avail),
            raw_model_response=raw_response,
            raw_extracted_action=decision.raw_extracted_action if getattr(decision, "raw_extracted_action", None) is not None else raw_extracted,
            normalized_action=None,
            executed_action=None,
            sent_to_env=False,
            action_valid=False,
            harness_intervention=str(decision.harness_intervention or "none"),
            intervention_category=str(decision.intervention_category or "none"),
            intervention_reason=decision.intervention_reason,
            post_step_observation_raw=current_obs_raw,
            post_step_observation_sent=next_obs_sent,
            post_step_available_actions=_normalize_avail(current_avail),
            step_done=bool(terminated_by),
            terminated_by=terminated_by,
            tracker_state_snapshot=snap,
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

    def current_tracker_snapshot(self) -> dict[str, Any]:
        return _canonical_tracker_snapshot(self.harness.state_snapshot()) or {}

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


def _compare_turn_against_expected(
    *,
    turn_num: int,
    rec: ReplayTurnRecord,
    exp: Mapping[str, Any],
    diffs: list[TurnDiff],
    verified_fields: set[str],
    unverifiable_fields: set[str],
) -> None:
    """Strictly compare one replayed turn against its expected reference record."""
    # Mandatory core fields — missing in reference is an incomplete_reference diff, never silently skipped
    for req_key in ("policy_observation_sent", "sent_to_env", "harness_intervention"):
        if req_key not in exp or exp.get(req_key) is None:
            diffs.append(TurnDiff(turn_num, f"missing_expected_field:{req_key}", "present", None))

    if exp.get("policy_observation_sent") is not None:
        verified_fields.add("turn.policy_observation_sent")
        if exp.get("policy_observation_sent") != rec.policy_observation_sent:
            diffs.append(
                TurnDiff(
                    turn_num,
                    "policy_observation_sent",
                    sha256_text(str(exp.get("policy_observation_sent"))),
                    rec.observation_sent_sha256,
                )
            )

    if "policy_observation_raw" in exp and exp.get("policy_observation_raw") is not None:
        verified_fields.add("turn.policy_observation_raw")
        if exp.get("policy_observation_raw") != rec.policy_observation_raw:
            diffs.append(
                TurnDiff(
                    turn_num,
                    "policy_observation_raw",
                    sha256_text(str(exp.get("policy_observation_raw"))),
                    sha256_text(rec.policy_observation_raw),
                )
            )
    else:
        unverifiable_fields.add("turn.policy_observation_raw")

    if "available_actions" in exp and exp.get("available_actions") is not None:
        verified_fields.add("turn.available_actions")
        if _normalize_avail(exp.get("available_actions")) != rec.available_actions:
            diffs.append(
                TurnDiff(
                    turn_num,
                    "available_actions",
                    _normalize_avail(exp.get("available_actions")),
                    rec.available_actions,
                )
            )
    else:
        diffs.append(TurnDiff(turn_num, "missing_expected_field:available_actions", "present", None))

    if "raw_model_response" in exp and exp.get("raw_model_response") is not None:
        verified_fields.add("turn.raw_model_response")
        if str(exp.get("raw_model_response")) != rec.raw_model_response:
            diffs.append(
                TurnDiff(
                    turn_num,
                    "raw_model_response",
                    sha256_text(str(exp.get("raw_model_response"))),
                    sha256_text(rec.raw_model_response),
                )
            )
    else:
        unverifiable_fields.add("turn.raw_model_response")

    if "raw_extracted_action" in exp:
        verified_fields.add("turn.raw_extracted_action")
        if (exp.get("raw_extracted_action") or None) != (rec.raw_extracted_action or None):
            diffs.append(TurnDiff(turn_num, "raw_extracted_action", exp.get("raw_extracted_action"), rec.raw_extracted_action))
    else:
        unverifiable_fields.add("turn.raw_extracted_action")

    if "normalized_action" in exp:
        verified_fields.add("turn.normalized_action")
        if (exp.get("normalized_action") or None) != (rec.normalized_action or None):
            diffs.append(TurnDiff(turn_num, "normalized_action", exp.get("normalized_action"), rec.normalized_action))
    else:
        unverifiable_fields.add("turn.normalized_action")

    if "executed_action" in exp:
        verified_fields.add("turn.executed_action")
        if (exp.get("executed_action") or None) != (rec.executed_action or None):
            diffs.append(TurnDiff(turn_num, "executed_action", exp.get("executed_action"), rec.executed_action))
    else:
        diffs.append(TurnDiff(turn_num, "missing_expected_field:executed_action", "present", None))

    if exp.get("sent_to_env") is not None:
        verified_fields.add("turn.sent_to_env")
        if bool(exp.get("sent_to_env")) != rec.sent_to_env:
            diffs.append(TurnDiff(turn_num, "sent_to_env", bool(exp.get("sent_to_env")), rec.sent_to_env))

    if "action_valid" in exp:
        verified_fields.add("turn.action_valid")
        if exp.get("action_valid") != rec.action_valid:
            diffs.append(TurnDiff(turn_num, "action_valid", exp.get("action_valid"), rec.action_valid))
    else:
        unverifiable_fields.add("turn.action_valid")

    if exp.get("harness_intervention") is not None:
        verified_fields.add("turn.harness_intervention")
        if str(exp.get("harness_intervention") or "none") != rec.harness_intervention:
            diffs.append(TurnDiff(turn_num, "harness_intervention", exp.get("harness_intervention"), rec.harness_intervention))

    if "intervention_category" in exp:
        verified_fields.add("turn.intervention_category")
        if str(exp.get("intervention_category") or "none") != rec.intervention_category:
            diffs.append(TurnDiff(turn_num, "intervention_category", exp.get("intervention_category"), rec.intervention_category))
    else:
        unverifiable_fields.add("turn.intervention_category")

    if "intervention_reason" in exp:
        verified_fields.add("turn.intervention_reason")
        if (exp.get("intervention_reason") or None) != (rec.intervention_reason or None):
            diffs.append(TurnDiff(turn_num, "intervention_reason", exp.get("intervention_reason"), rec.intervention_reason))
    else:
        unverifiable_fields.add("turn.intervention_reason")

    if "post_step_observation_sent" in exp and exp.get("post_step_observation_sent") is not None:
        verified_fields.add("turn.post_step_observation_sent")
        if exp.get("post_step_observation_sent") != rec.post_step_observation_sent:
            diffs.append(
                TurnDiff(
                    turn_num,
                    "post_step_observation_sent",
                    sha256_text(str(exp.get("post_step_observation_sent"))),
                    sha256_text(str(rec.post_step_observation_sent or "")),
                )
            )
    else:
        unverifiable_fields.add("turn.post_step_observation_sent")

    if "post_step_available_actions" in exp and exp.get("post_step_available_actions") is not None:
        verified_fields.add("turn.post_step_available_actions")
        if _normalize_avail(exp.get("post_step_available_actions")) != rec.post_step_available_actions:
            diffs.append(
                TurnDiff(
                    turn_num,
                    "post_step_available_actions",
                    _normalize_avail(exp.get("post_step_available_actions")),
                    rec.post_step_available_actions,
                )
            )
    else:
        unverifiable_fields.add("turn.post_step_available_actions")

    if "tracker_state_snapshot" in exp and exp.get("tracker_state_snapshot") is not None:
        verified_fields.add("turn.tracker_state_snapshot")
        exp_snap = _canonical_tracker_snapshot(exp.get("tracker_state_snapshot"))
        act_snap = _canonical_tracker_snapshot(rec.tracker_state_snapshot)
        if exp_snap != act_snap:
            diffs.append(TurnDiff(turn_num, "tracker_state_snapshot", exp_snap, act_snap))
    else:
        unverifiable_fields.add("turn.tracker_state_snapshot")


def replay_to_branch(
    *,
    client: TeacherEnvClient,
    task_id: str,
    scenario: str = "single_persona",
    prefix_raw_responses: Sequence[str],
    expected_native_turns: Sequence[Mapping[str, Any]] | None = None,
    expected_branch_turn_record: Mapping[str, Any] | None = None,
    expected_harness_config_sha256: str | None = None,
    expected_env_seed: int | None = None,
    harness_preset: str = "v2_default",
    env_seed: int = 1,
    max_turns: int = 30,
    keep_session_open: bool = False,
    replay_mode: str = "raw_responses",
    prefix_actor: str = "student",
) -> tuple[ReplayVerificationResult, BranchedEnvSession | None]:
    """Replay a student prefix through frozen Harness V2.2 + V2 Env and verify exact state parity.

    Strict Stage A3.0 verification semantics:
      - `verified_exact` is True ONLY when BOTH `expected_native_turns` (matching exact prefix length)
        AND `expected_branch_turn_record` (with `policy_observation_sent` & `available_actions`) are
        supplied AND every checked field matches with zero diffs and zero errors.
      - When no expected references are passed, returns `verified_exact=False` and
        `verification_status="unverified_no_reference"` (never masquerades as verified_exact!).
    """
    harness_factory = make_harness_factory(harness_preset)
    harness = harness_factory()
    hid = harness.identity()
    branch_turn_1based = len(prefix_raw_responses) + 1
    remaining_budget = max(0, int(max_turns) - branch_turn_1based + 1)

    diffs: list[TurnDiff] = []
    replayed_turns: list[ReplayTurnRecord] = []
    verified_fields: set[str] = set()
    unverifiable_fields: set[str] = set()
    session_id: str | None = None
    prefix_local_iv = 0
    prefix_norm_iv = 0

    has_prefix_ref = expected_native_turns is not None
    has_branch_ref = expected_branch_turn_record is not None
    incomplete_ref = False

    try:
        # Environment & Harness identity binding checks
        if expected_harness_config_sha256 is not None:
            verified_fields.add("config.harness_config_sha256")
            if str(expected_harness_config_sha256) != str(hid.harness_config_sha256):
                diffs.append(TurnDiff(0, "harness_config_sha256", expected_harness_config_sha256, hid.harness_config_sha256))
        else:
            unverifiable_fields.add("config.harness_config_sha256")

        if expected_env_seed is not None:
            verified_fields.add("config.env_seed")
            if int(expected_env_seed) != int(env_seed):
                diffs.append(TurnDiff(0, "env_seed", int(expected_env_seed), int(env_seed)))
        else:
            unverifiable_fields.add("config.env_seed")

        if has_prefix_ref and len(expected_native_turns) != len(prefix_raw_responses):
            incomplete_ref = True
            diffs.append(
                TurnDiff(
                    0,
                    "expected_native_turns_length",
                    len(expected_native_turns),
                    len(prefix_raw_responses),
                )
            )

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

            if has_prefix_ref and idx < len(expected_native_turns):
                exp = expected_native_turns[idx]
                if not isinstance(exp, Mapping):
                    incomplete_ref = True
                    diffs.append(TurnDiff(turn_num, "expected_turn_type", "Mapping", type(exp).__name__))
                else:
                    _compare_turn_against_expected(
                        turn_num=turn_num,
                        rec=rec,
                        exp=exp,
                        diffs=diffs,
                        verified_fields=verified_fields,
                        unverifiable_fields=unverifiable_fields,
                    )

            messages.append({"role": "assistant", "content": raw_resp})
            current_obs_raw = next_raw
            current_obs_sent = next_sent
            current_avail = next_avail
            if step_done:
                raise RuntimeError(f"Prefix terminated unexpectedly at turn {turn_num} before branch turn {branch_turn_1based}")
            messages.append({"role": "user", "content": current_obs_sent})

        # Verify state ENTERING branch_turn_1based (observation + available actions + tracker state + budget)
        branch_snap = _canonical_tracker_snapshot(harness.state_snapshot())

        if has_branch_ref:
            exp_b = expected_branch_turn_record
            if not isinstance(exp_b, Mapping):
                incomplete_ref = True
                diffs.append(TurnDiff(branch_turn_1based, "expected_branch_turn_record", "Mapping", type(exp_b).__name__))
            else:
                if exp_b.get("policy_observation_sent") is None:
                    incomplete_ref = True
                    diffs.append(TurnDiff(branch_turn_1based, "missing_expected_field:branch_policy_observation_sent", "present", None))
                else:
                    verified_fields.add("branch.policy_observation_sent")
                    if exp_b.get("policy_observation_sent") != current_obs_sent:
                        diffs.append(
                            TurnDiff(
                                branch_turn_1based,
                                "branch_policy_observation_sent",
                                sha256_text(str(exp_b.get("policy_observation_sent"))),
                                sha256_text(current_obs_sent),
                            )
                        )

                if exp_b.get("policy_observation_raw") is not None:
                    verified_fields.add("branch.policy_observation_raw")
                    if exp_b.get("policy_observation_raw") != current_obs_raw:
                        diffs.append(
                            TurnDiff(
                                branch_turn_1based,
                                "branch_policy_observation_raw",
                                sha256_text(str(exp_b.get("policy_observation_raw"))),
                                sha256_text(current_obs_raw),
                            )
                        )
                else:
                    unverifiable_fields.add("branch.policy_observation_raw")

                if exp_b.get("available_actions") is None:
                    incomplete_ref = True
                    diffs.append(TurnDiff(branch_turn_1based, "missing_expected_field:branch_available_actions", "present", None))
                else:
                    verified_fields.add("branch.available_actions")
                    if _normalize_avail(exp_b.get("available_actions")) != current_avail:
                        diffs.append(
                            TurnDiff(
                                branch_turn_1based,
                                "branch_available_actions",
                                _normalize_avail(exp_b.get("available_actions")),
                                current_avail,
                            )
                        )

                # Verify tracker state entering the branch point:
                # Prefer explicit `pre_step_tracker_state_snapshot` on expected_branch_turn_record;
                # otherwise fall back to last prefix turn's post-step `tracker_state_snapshot` (which IS
                # the exact harness state entering branch_turn_1based!).
                exp_branch_snap = exp_b.get("pre_step_tracker_state_snapshot")
                if exp_branch_snap is None and has_prefix_ref and len(expected_native_turns) == len(prefix_raw_responses) and len(expected_native_turns) > 0:
                    exp_branch_snap = expected_native_turns[-1].get("tracker_state_snapshot")
                if exp_branch_snap is not None:
                    verified_fields.add("branch.tracker_state_snapshot")
                    if _canonical_tracker_snapshot(exp_branch_snap) != branch_snap:
                        diffs.append(
                            TurnDiff(
                                branch_turn_1based,
                                "branch_tracker_state_snapshot",
                                _canonical_tracker_snapshot(exp_branch_snap),
                                branch_snap,
                            )
                        )
                else:
                    unverifiable_fields.add("branch.tracker_state_snapshot")

                if exp_b.get("env_seed") is not None:
                    verified_fields.add("branch.env_seed")
                    if int(exp_b["env_seed"]) != int(env_seed):
                        diffs.append(TurnDiff(branch_turn_1based, "branch_env_seed", int(exp_b["env_seed"]), int(env_seed)))

                if exp_b.get("turn") is not None or exp_b.get("turn_1based") is not None:
                    exp_bt = int(exp_b.get("turn") if exp_b.get("turn") is not None else exp_b.get("turn_1based"))
                    verified_fields.add("branch.turn_1based")
                    if exp_bt != branch_turn_1based:
                        diffs.append(TurnDiff(branch_turn_1based, "branch_turn_1based", exp_bt, branch_turn_1based))

        # Determine truthful verification_status (NEVER return verified_exact=True without reference!)
        missing_field_diffs = [d for d in diffs if d.field.startswith("missing_expected_field:") or d.field == "expected_native_turns_length"]
        if not has_prefix_ref and not has_branch_ref:
            verification_status = "unverified_no_reference"
            verified_exact = False
        elif not has_prefix_ref or not has_branch_ref:
            if diffs:
                verification_status = "incomplete_reference" if (incomplete_ref or missing_field_diffs) else "mismatch"
            else:
                verification_status = "incomplete_reference"
            verified_exact = False
        elif incomplete_ref or missing_field_diffs:
            verification_status = "incomplete_reference"
            verified_exact = False
        elif diffs:
            verification_status = "mismatch"
            verified_exact = False
        else:
            verification_status = "verified_exact"
            verified_exact = True

        # Clean up overlap between verified_fields and unverifiable_fields
        unverifiable_fields -= verified_fields

        ver = ReplayVerificationResult(
            task_id=str(task_id),
            scenario=scenario,
            branch_turn_1based=branch_turn_1based,
            replay_mode=replay_mode,
            verified_exact=verified_exact,
            verification_status=verification_status,
            harness_version=hid.harness_version,
            harness_config_sha256=hid.harness_config_sha256,
            env_protocol_version="v2",
            env_seed=int(env_seed),
            max_turns=int(max_turns),
            remaining_env_turn_budget=remaining_budget,
            n_prefix_turns_replayed=len(replayed_turns),
            prefix_local_interventions=prefix_local_iv,
            prefix_norm_interventions=prefix_norm_iv,
            diffs=diffs,
            error=None,
            branch_observation_raw=current_obs_raw,
            branch_observation_sent=current_obs_sent,
            branch_available_actions=current_avail,
            branch_tracker_snapshot=branch_snap,
            verified_fields=sorted(verified_fields),
            unverifiable_fields=sorted(unverifiable_fields),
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
            verification_status="replay_error",
            harness_version=hid.harness_version,
            harness_config_sha256=hid.harness_config_sha256,
            env_protocol_version="v2",
            env_seed=int(env_seed),
            max_turns=int(max_turns),
            remaining_env_turn_budget=remaining_budget,
            n_prefix_turns_replayed=len(replayed_turns),
            prefix_local_interventions=prefix_local_iv,
            prefix_norm_interventions=prefix_norm_iv,
            diffs=diffs,
            error=f"{type(exc).__name__}: {exc}",
            verified_fields=sorted(verified_fields),
            unverifiable_fields=sorted(unverifiable_fields),
            replayed_turns=replayed_turns,
        )
        return ver, None
