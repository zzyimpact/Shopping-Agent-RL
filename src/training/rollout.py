"""One local-policy episode; shared by evaluation and future online GRPO."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import time
from typing import Any, Callable, Mapping
import warnings

from env.teacher_env_client import TeacherEnvError
from rewards.shopsim_reward import METRIC_KEYS, metrics_from_environment
from rollout.harness_interface import HarnessHook, NoOpV1Harness
from rollout.prompt import (
    append_turn, assert_no_evaluator_leakage, build_initial_messages, policy_context_from_reset,
)
from rollout.protocol import trace_visible_action
from training.policy import GenerationConfig
from training.token_trace import TokenTrace


_SAFE_REWARD_DETAIL_KEYS = (
    "query_match", "category_match", "title_score",
    "num_attr_matches", "num_option_matches",
    "r_type", "r_att", "r_option", "r_price",
)


def _sanitize_terminal_purchase(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract only safe terminal purchase facts (never evaluator-only goal fields)."""
    purchase = payload.get("purchase")
    if not isinstance(purchase, Mapping):
        return None
    options = purchase.get("options")
    safe_options = (
        {str(k): str(v) for k, v in options.items()}
        if isinstance(options, Mapping)
        else {}
    )
    return {
        "purchased_asin": str(purchase.get("asin") or "") or None,
        "purchased_category": str(purchase.get("category") or "") or None,
        "purchased_name": str(purchase.get("name") or "") or None,
        "purchased_price": purchase.get("price"),
        "purchased_options": safe_options,
    }


def _sanitize_reward_detail(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    detail = payload.get("reward_detail")
    if not isinstance(detail, Mapping):
        return None
    return {k: detail[k] for k in _SAFE_REWARD_DETAIL_KEYS if k in detail}


@dataclass
class RolloutResult:
    task_id: str
    scenario: str
    status: str = "max_steps"
    messages: list[dict[str, str]] = field(default_factory=list)
    visible_responses: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    reward_metrics: dict[str, float] = field(default_factory=dict)
    steps: int = 0
    invalid_action_count: int = 0
    malformed_action_count: int = 0
    generation_count: int = 0
    input_tokens: int | None = None
    generated_tokens: int | None = None
    generation_time_s: float = 0.0
    environment_wait_s: float = 0.0
    wall_time_s: float = 0.0
    token_trace: TokenTrace | None = None
    context_limit_at_step: int | None = None
    final_input_tokens: int | None = None
    remaining_context_tokens: int | None = None
    # Phase II Evaluation V2 native provenance, terminal purchase, and dual-channel trace fields.
    trace_provenance: str = "native"
    harness_version: str = "v1-noop"
    harness_config_sha256: str = ""
    intervention_counts: dict[str, int] = field(default_factory=dict)
    local_intervention_count: int = 0
    normalized_action_count: int = 0
    effective_max_generation_turns: int = 30
    terminal_purchase: dict[str, Any] | None = None
    reward_detail: dict[str, Any] | None = None
    reset_observation_raw: str | None = None
    reset_observation_sent: str | None = None
    reset_available_actions: dict[str, Any] | None = None
    turn_traces: list[dict[str, Any]] = field(default_factory=list)

    @property
    def reward(self) -> float:
        return self.reward_metrics["r_alpha"]


def _payload(result: Any) -> Mapping[str, Any]:
    return result.payload if hasattr(result, "payload") else result


def _observation(payload: Mapping[str, Any]) -> str:
    # Same explicit policy-visible fields used by the teacher profiler.
    for key in ("policy_observation", "user_message"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    raise ValueError("environment missing policy_observation/user_message")


class AgentRollout:
    """Fresh environment session per trajectory, with no teacher storage/runtime."""

    def __init__(self, *, policy: Any, env_factory: Callable[[], Any], scenario: str,
                 reward_alpha: float = 1.0, max_action_steps: int = 30,
                 harness_factory: Callable[[], HarnessHook] | None = None) -> None:
        if scenario not in {"single", "single_persona"}:
            raise ValueError("unsupported scenario")
        if not 0.0 <= reward_alpha <= 1.0:
            raise ValueError("reward_alpha must be in [0, 1]")
        if max_action_steps < 1:
            raise ValueError("max_action_steps must be positive")
        self.policy, self.env_factory, self.scenario = policy, env_factory, scenario
        self.reward_alpha, self.max_action_steps = reward_alpha, max_action_steps
        self.harness_factory = harness_factory

    def run(self, task_id: str, *, sampling: GenerationConfig | None = None) -> RolloutResult:
        started = time.monotonic()
        harness: HarnessHook = self.harness_factory() if self.harness_factory else NoOpV1Harness()
        h_id = harness.identity()
        harness_cfg = getattr(harness, "config", None)
        harness_max_turns = getattr(harness_cfg, "max_total_turns", None)
        effective_max_turns = (
            min(self.max_action_steps, int(harness_max_turns))
            if isinstance(harness_max_turns, int) and harness_max_turns >= 1
            else self.max_action_steps
        )
        episode = RolloutResult(
            str(task_id),
            self.scenario,
            harness_version=h_id.harness_version,
            harness_config_sha256=h_id.harness_config_sha256,
            effective_max_generation_turns=effective_max_turns,
        )
        if sampling is not None:
            if not sampling.do_sample:
                raise ValueError("GRPO sampling must be stochastic")
            episode.token_trace = TokenTrace()
        episode.reward_metrics = {key: 0.0 for key in (*METRIC_KEYS, "r_alpha")}
        env = self.env_factory()
        session_id = None

        def env_call(name: str, *args: Any, **kwargs: Any) -> Any:
            tick = time.monotonic()
            try:
                return getattr(env, name)(*args, **kwargs)
            finally:
                episode.environment_wait_s += time.monotonic() - tick

        def _call_before_step(
            raw_response: str,
            raw_extracted_action: str | None,
            canonical: bool,
            available_actions: Mapping[str, Any] | None,
            turn_index: int,
        ):
            params = inspect.signature(harness.before_step).parameters
            kwargs: dict[str, Any] = {
                "raw_response": raw_response,
                "raw_extracted_action": raw_extracted_action,
                "canonical": canonical,
                "available_actions": available_actions,
            }
            if "turn_index" in params:
                kwargs["turn_index"] = turn_index
            if "max_turns" in params:
                kwargs["max_turns"] = effective_max_turns
            return harness.before_step(**kwargs)

        try:
            reset = _payload(env_call("reset", self.scenario, str(task_id)))
            session_id = reset.get("session_id")
            if not isinstance(session_id, str) or not session_id:
                raise ValueError("environment reset missing session_id")
            context = policy_context_from_reset(reset, self.scenario)
            reset_obs_raw = _observation(reset)
            reset_avail = reset.get("available_actions")
            current_avail = dict(reset_avail) if isinstance(reset_avail, Mapping) else None
            reset_obs_sent = harness.on_reset(
                task_id=str(task_id),
                scenario=self.scenario,
                raw_observation=reset_obs_raw,
                available_actions=current_avail,
            )
            episode.reset_observation_raw = reset_obs_raw
            episode.reset_observation_sent = reset_obs_sent
            episode.reset_available_actions = current_avail
            episode.messages = build_initial_messages(context, reset_obs_sent)
            assert_no_evaluator_leakage(episode.messages)
            current_obs_raw = reset_obs_raw
            current_obs_sent = reset_obs_sent
            turn_index = 0
            for _ in range(effective_max_turns):
                turn_index += 1
                tick = time.monotonic()
                if episode.token_trace is None:
                    response = self.policy.generate(episode.messages)
                else:
                    sample = episode.token_trace.sample_turn(self.policy, episode.messages, sampling)
                    if sample is None:
                        episode.status = "context_limit"
                        break
                    response = sample.text
                    if sample.context_window_cap:
                        episode.status = "context_limit"
                        episode.context_limit_at_step = episode.steps + 1
                        episode.final_input_tokens = sample.input_tokens
                        episode.remaining_context_tokens = sample.remaining_context_tokens
                        if response:
                            episode.visible_responses.append(response)
                            episode.messages.append({"role": "assistant", "content": response})
                        break  # Never parse/send a context-truncated GRPO action.
                episode.generation_time_s += time.monotonic() - tick
                # The generate path exposes hard-window outcomes; GRPO's separate
                # token-trace/sample path keeps its existing semantics.
                generation = (getattr(self.policy, "last_generation", {})
                              if episode.token_trace is None else {})
                episode.generation_count += int(generation.get("model_called", True))
                usage = getattr(self.policy, "last_usage", {})
                for name in ("input_tokens", "generated_tokens"):
                    if usage.get(name) is not None:
                        setattr(episode, name, (getattr(episode, name) or 0) + int(usage[name]))
                if not isinstance(response, str):
                    raise TypeError("policy.generate must return assistant text")
                if generation.get("context_limit"):
                    episode.status = "context_limit"
                    episode.context_limit_at_step = episode.steps + 1  # 1-based attempted action turn.
                    episode.final_input_tokens = generation["input_tokens_before_generation"]
                    episode.remaining_context_tokens = generation["remaining_context_tokens"]
                    if response:
                        episode.visible_responses.append(response)
                        episode.messages.append({"role": "assistant", "content": response})
                    episode.turn_traces.append({
                        "turn": turn_index,
                        "env_step": None,
                        "sent_to_env": False,
                        "policy_observation_raw": current_obs_raw,
                        "policy_observation_sent": current_obs_sent,
                        "available_actions": current_avail,
                        "raw_model_response": response,
                        "raw_extracted_action": None,
                        "raw_action_class": "context_limit_truncated",
                        "execution_outcome": "context_limit_truncated",
                        "harness_intervention": "none",
                        "intervention_category": "none",
                        "executed_action": None,
                        "action_valid": None,
                        "post_step_observation_raw": None,
                        "post_step_observation_sent": None,
                        "post_step_available_actions": None,
                        "step_done": False,
                        "terminated_by": "context_limit",
                        "tracker_state_snapshot": harness.state_snapshot(),
                    })
                    break  # Never parse or send a context-truncated action to ShopEnv.
                episode.visible_responses.append(response)
                trace = trace_visible_action(response)
                decision = _call_before_step(
                    raw_response=response,
                    raw_extracted_action=trace["extracted_action"] or None,
                    canonical=bool(trace["canonical"]),
                    available_actions=current_avail,
                    turn_index=turn_index,
                )
                if decision.harness_intervention != "none":
                    episode.intervention_counts[decision.harness_intervention] = (
                        episode.intervention_counts.get(decision.harness_intervention, 0) + 1
                    )
                if not decision.send_to_env:
                    if decision.local_feedback_observation is not None and not decision.terminate_status:
                        episode.local_intervention_count += 1
                        episode.messages = append_turn(episode.messages, response, decision.local_feedback_observation)
                        assert_no_evaluator_leakage(episode.messages)
                        episode.turn_traces.append({
                            "turn": turn_index,
                            "env_step": None,
                            "sent_to_env": False,
                            "policy_observation_raw": current_obs_raw,
                            "policy_observation_sent": current_obs_sent,
                            "available_actions": current_avail,
                            "raw_model_response": response,
                            "raw_extracted_action": decision.raw_extracted_action,
                            "raw_action_class": decision.raw_action_class,
                            "execution_outcome": "local_intercepted",
                            "harness_intervention": decision.harness_intervention,
                            "intervention_category": decision.intervention_category,
                            "intervention_reason": decision.intervention_reason,
                            "executed_action": None,
                            "action_valid": False,
                            "post_step_observation_raw": current_obs_raw,
                            "post_step_observation_sent": decision.local_feedback_observation,
                            "post_step_available_actions": current_avail,
                            "step_done": False,
                            "terminated_by": None,
                            "tracker_state_snapshot": decision.tracker_state_snapshot or harness.state_snapshot(),
                        })
                        current_obs_sent = decision.local_feedback_observation
                        continue
                    episode.messages.append({"role": "assistant", "content": response})
                    term_status = decision.terminate_status or "malformed_action"
                    episode.status = term_status
                    if term_status == "malformed_action":
                        episode.malformed_action_count += 1
                    elif term_status in {"invalid_action", "invalid_action_exhausted"}:
                        episode.invalid_action_count += 1
                    episode.turn_traces.append({
                        "turn": turn_index,
                        "env_step": None,
                        "sent_to_env": False,
                        "policy_observation_raw": current_obs_raw,
                        "policy_observation_sent": current_obs_sent,
                        "available_actions": current_avail,
                        "raw_model_response": response,
                        "raw_extracted_action": decision.raw_extracted_action,
                        "raw_action_class": decision.raw_action_class,
                        "execution_outcome": "terminated_pre_step",
                        "harness_intervention": decision.harness_intervention,
                        "intervention_category": decision.intervention_category,
                        "intervention_reason": decision.intervention_reason,
                        "executed_action": None,
                        "action_valid": False,
                        "post_step_observation_raw": None,
                        "post_step_observation_sent": None,
                        "post_step_available_actions": None,
                        "step_done": False,
                        "terminated_by": term_status,
                        "tracker_state_snapshot": decision.tracker_state_snapshot or harness.state_snapshot(),
                    })
                    break
                if decision.harness_intervention != "none":
                    episode.normalized_action_count += 1
                env_payload_text = decision.env_response_payload if decision.env_response_payload is not None else response
                try:
                    payload = _payload(env_call("step",
                        session_id, env_payload_text, expected_task_id=str(task_id),
                        expected_scenario=self.scenario,
                    ))
                except TeacherEnvError as exc:
                    if exc.kind != "invalid_action":
                        raise  # Infrastructure failures are not scored as policy failures.
                    malformed_handler = getattr(harness, "on_env_malformed_error", None)
                    if callable(malformed_handler):
                        srv_dec = malformed_handler(
                            executed_action=str(decision.executed_action or trace["extracted_action"]),
                            status_code=exc.status_code,
                            error_code=exc.error_code,
                            raw_observation=current_obs_raw,
                            available_actions=current_avail,
                        )
                        if srv_dec.intervention_tag != "none":
                            episode.intervention_counts[srv_dec.intervention_tag] = (
                                episode.intervention_counts.get(srv_dec.intervention_tag, 0) + 1
                            )
                        if srv_dec.should_continue and srv_dec.feedback_observation is not None:
                            episode.local_intervention_count += 1
                            episode.messages = append_turn(episode.messages, response, srv_dec.feedback_observation)
                            assert_no_evaluator_leakage(episode.messages)
                            err_raw_cls = (
                                decision.raw_action_class
                                if decision.raw_action_class not in {"", "unknown"}
                                else ("model_format_unparseable" if exc.error_code == "malformed_action" else "model_invalid_action")
                            )
                            episode.turn_traces.append({
                                "turn": turn_index,
                                "env_step": None,
                                "sent_to_env": True,
                                "policy_observation_raw": current_obs_raw,
                                "policy_observation_sent": current_obs_sent,
                                "available_actions": current_avail,
                                "raw_model_response": response,
                                "raw_extracted_action": decision.raw_extracted_action,
                                "raw_action_class": err_raw_cls,
                                "execution_outcome": (
                                    "server_rejected_422_malformed"
                                    if exc.status_code == 422 and exc.error_code == "malformed_action"
                                    else "server_rejected_4xx_error"
                                ),
                                "harness_intervention": srv_dec.intervention_tag,
                                "intervention_category": srv_dec.intervention_category,
                                "intervention_reason": srv_dec.reason or str(exc),
                                "executed_action": decision.executed_action,
                                "action_valid": False,
                                "post_step_observation_raw": current_obs_raw,
                                "post_step_observation_sent": srv_dec.feedback_observation,
                                "post_step_available_actions": current_avail,
                                "step_done": False,
                                "terminated_by": None,
                                "tracker_state_snapshot": harness.state_snapshot(),
                            })
                            current_obs_sent = srv_dec.feedback_observation
                            continue
                        term_status = srv_dec.terminate_status or "server_state_uncertain"
                        term_inv_tag = srv_dec.intervention_tag
                        term_inv_cat = srv_dec.intervention_category
                        term_reason = srv_dec.reason or str(exc)
                    else:
                        term_status = "invalid_action"
                        term_inv_tag = decision.harness_intervention
                        term_inv_cat = decision.intervention_category
                        term_reason = str(exc)
                    episode.messages.append({"role": "assistant", "content": response})
                    episode.status = term_status
                    if term_status in {"invalid_action", "invalid_action_exhausted"}:
                        episode.invalid_action_count += 1
                    elif term_status == "malformed_action":
                        episode.malformed_action_count += 1
                    err_raw_cls = (
                        decision.raw_action_class
                        if decision.raw_action_class not in {"", "unknown"}
                        else ("model_format_unparseable" if exc.error_code == "malformed_action" else "model_invalid_action")
                    )
                    episode.turn_traces.append({
                        "turn": turn_index,
                        "env_step": None,
                        "sent_to_env": True,
                        "policy_observation_raw": current_obs_raw,
                        "policy_observation_sent": current_obs_sent,
                        "available_actions": current_avail,
                        "raw_model_response": response,
                        "raw_extracted_action": decision.raw_extracted_action,
                        "raw_action_class": err_raw_cls,
                        "execution_outcome": (
                            "server_rejected_422_malformed"
                            if exc.status_code == 422 and exc.error_code == "malformed_action"
                            else "server_rejected_4xx_error"
                        ),
                        "harness_intervention": term_inv_tag,
                        "intervention_category": term_inv_cat,
                        "intervention_reason": term_reason,
                        "executed_action": decision.executed_action,
                        "action_valid": False,
                        "post_step_observation_raw": None,
                        "post_step_observation_sent": None,
                        "post_step_available_actions": None,
                        "step_done": False,
                        "terminated_by": term_status,
                        "tracker_state_snapshot": harness.state_snapshot(),
                    })
                    break
                executed_action = str(payload.get("action", decision.executed_action or trace["extracted_action"]))
                post_obs_raw = _observation(payload)
                post_avail_raw = payload.get("available_actions")
                post_avail = dict(post_avail_raw) if isinstance(post_avail_raw, Mapping) else None
                action_valid = payload.get("action_valid")
                post_obs_sent = harness.after_step(
                    executed_action=executed_action,
                    raw_observation=post_obs_raw,
                    available_actions=post_avail,
                    action_valid=action_valid if isinstance(action_valid, bool) else None,
                )
                step_done = bool(payload.get("done") or payload.get("over"))
                episode.actions.append(executed_action)
                episode.steps += 1
                terminated_by = None
                turn_raw_class = decision.raw_action_class
                turn_intervention = decision.harness_intervention
                turn_inv_cat = decision.intervention_category
                turn_reason = decision.intervention_reason
                turn_exec_outcome = "env_accepted"
                if action_valid is False:
                    # Preserve pre-step raw action classification! Never blame the model
                    # for a server-side rejection of a valid visible action.
                    if turn_raw_class in {"", "unknown"}:
                        turn_raw_class = "model_invalid_action"
                    turn_exec_outcome = (
                        "server_rejected_valid_action"
                        if turn_raw_class in {
                            "valid_exact",
                            "valid_env_parser_bug_bracket",
                            "valid_buy_with_unselected_groups",
                            "valid_but_redundant_reclick",
                            "valid_but_loop_repeat",
                        }
                        else "server_rejected_invalid_action"
                    )
                    env_invalid_handler = getattr(harness, "on_env_invalid_step", None)
                    if callable(env_invalid_handler):
                        handler_params = inspect.signature(env_invalid_handler).parameters
                        inv_kwargs: dict[str, Any] = {
                            "executed_action": executed_action,
                            "pre_observation": current_obs_raw,
                            "pre_available_actions": current_avail,
                            "post_observation": post_obs_raw,
                            "post_available_actions": post_avail,
                            "step_done": step_done,
                        }
                        if "server_state_unchanged" in handler_params:
                            srv_unchanged = payload.get("server_state_unchanged")
                            inv_kwargs["server_state_unchanged"] = (
                                bool(srv_unchanged) if isinstance(srv_unchanged, bool) else None
                            )
                        srv_dec = env_invalid_handler(**inv_kwargs)
                        if srv_dec.intervention_tag != "none":
                            episode.intervention_counts[srv_dec.intervention_tag] = (
                                episode.intervention_counts.get(srv_dec.intervention_tag, 0) + 1
                            )
                        turn_intervention = srv_dec.intervention_tag
                        turn_inv_cat = srv_dec.intervention_category
                        turn_reason = srv_dec.reason
                        if srv_dec.should_continue and srv_dec.feedback_observation is not None:
                            episode.local_intervention_count += 1
                            post_obs_sent = srv_dec.feedback_observation
                        else:
                            term_status = srv_dec.terminate_status or "server_state_uncertain"
                            episode.status = term_status
                            if term_status in {"invalid_action", "invalid_action_exhausted"}:
                                episode.invalid_action_count += 1
                            terminated_by = term_status
                    else:
                        episode.status = "invalid_action"
                        episode.invalid_action_count += 1
                        terminated_by = "invalid_action"
                elif step_done:
                    episode.reward_metrics = metrics_from_environment(payload, alpha=self.reward_alpha)
                    episode.terminal_purchase = _sanitize_terminal_purchase(payload)
                    episode.reward_detail = _sanitize_reward_detail(payload)
                    episode.status = ("success" if episode.reward_metrics["r_succ"] == 1.0
                                      else "terminal_unsuccessful")
                    terminated_by = episode.status
                episode.messages = append_turn(episode.messages, response, post_obs_sent)
                assert_no_evaluator_leakage(episode.messages)
                episode.turn_traces.append({
                    "turn": turn_index,
                    "env_step": episode.steps,
                    "sent_to_env": True,
                    "policy_observation_raw": current_obs_raw,
                    "policy_observation_sent": current_obs_sent,
                    "available_actions": current_avail,
                    "raw_model_response": response,
                    "raw_extracted_action": decision.raw_extracted_action,
                    "raw_action_class": turn_raw_class,
                    "execution_outcome": turn_exec_outcome,
                    "harness_intervention": turn_intervention,
                    "intervention_category": turn_inv_cat,
                    "intervention_reason": turn_reason,
                    "executed_action": executed_action,
                    "action_valid": action_valid,
                    "post_step_observation_raw": post_obs_raw,
                    "post_step_observation_sent": post_obs_sent,
                    "post_step_available_actions": post_avail,
                    "step_done": step_done,
                    "terminated_by": terminated_by,
                    "tracker_state_snapshot": harness.state_snapshot(),
                })
                current_obs_raw = post_obs_raw
                current_obs_sent = post_obs_sent
                current_avail = post_avail
                if terminated_by is not None:
                    break
            return episode
        finally:
            try:
                if session_id:
                    try:
                        env_call("release", session_id)
                    except Exception:
                        warnings.warn("ShopEnv session release failed", RuntimeWarning)
            finally:
                env.close()
                episode.wall_time_s = time.monotonic() - started
