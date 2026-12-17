"""Phase II Stage A2.2 / A3.0: Causal Visibility Three-View Architecture & Strict Whitelist Anti-Leakage Guards.

Explicitly separates three logical views for Teacher data production & auditing:
  1. Internal Case Store: Full research ground truth, task_id/ASIN, governance metadata,
     original student trajectory, terminal metrics, and branch replay metadata.
     NEVER exposed to a Decision Teacher.
  2. Decision View: Strictly whitelist-validated, anonymous-ID view containing ONLY causally
     visible context up to the branch point (user instruction/persona, authentic student visible
     history before branch, current observation_sent, available_actions, protocol rules).
  3. Audit View: Constructed strictly AFTER Teacher decisions are frozen, supporting both:
     - Blind Visible-Evidence Audit View (Decision View + Teacher transcript, NO ground truth)
     - Posterior Outcome Audit View (adds ground truth, reward metrics, original student comparison)

Stage A3.0 hardening (WP-A3.0-2):
  - Enforces a STRICT structural field whitelist (`ALLOWED_DECISION_VIEW_KEYS`,
    `ALLOWED_MESSAGE_KEYS`, `ALLOWED_AVAILABLE_ACTION_KEYS`) — unknown or unexpected keys fail
    closed rather than relying solely on a denylist.
  - Verifies exact native prefix consistency: alternating `system/user/assistant/.../user`,
    exact prefix turn count, exact match with `expected_prefix_messages`, `messages[-1]["content"]
    == current_observation_sent`, and absence of leaked branch student responses or future post-branch
    observations.
  - Strictly preserves legitimate product IDs inside visible search results and clickables WITHOUT
    any target-ID-dependent runtime side-channel.
  - Honestly labels shared-filesystem fresh-context subagent runs as `restricted_context_procedural`
    (never claims OS-level physical isolation).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

ISOLATION_LEVELS = (
    "enforced_physical_isolation",
    "restricted_context_procedural",
    "procedural_only",
    "no_isolation_privileged",
)

ALLOWED_DECISION_VIEW_KEYS = frozenset({
    "schema_version",
    "anon_case_id",
    "decision_mode",
    "scenario",
    "harness_version",
    "current_turn_1based",
    "max_total_turns",
    "remaining_env_turn_budget",
    "max_teacher_steps",
    "messages",
    "current_observation_sent",
    "current_observation_char_len",
    "current_observation_utf8_bytes",
    "current_observation_sha256",
    "current_available_actions",
    "protocol_reminder",
})

ALLOWED_MESSAGE_KEYS = frozenset({"role", "content"})
ALLOWED_AVAILABLE_ACTION_KEYS = frozenset({"has_search_bar", "clickables"})

FORBIDDEN_DECISION_KEYS = frozenset({
    "task_id",
    "target_asin",
    "asin",
    "target_title",
    "target_price",
    "target_catalog_info",
    "target_shown_in_episode",
    "first_p1_rank",
    "student_original_response_at_branch",
    "student_original_action_at_branch",
    "student_original_terminal_status",
    "student_original_terminal_purchase",
    "student_original_reward_metrics",
    "failure_mechanism",
    "a1_failure_mechanism",
    "review_rationale",
    "review_category",
    "decision_stage",
    "goal_options",
    "price_upper",
    "reward_metrics",
    "terminal_metrics",
    "terminal_purchase",
    "recommended_a2_config",
    "probe_stratum",
    "in_frozen_sft",
    "source_candidate_id",
    "governance_role",
    "governance_registry_sha256",
    "planned_configs",
})


class CausalLeakageError(ValueError):
    """Raised when forbidden, unknown, posterior, or future fields appear in a Decision View."""


def _walk_keys(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            full = f"{prefix}.{k}" if prefix else str(k)
            found.append((str(k), full))
            found.extend(_walk_keys(v, full))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            found.extend(_walk_keys(item, f"{prefix}[{i}]"))
    return found


def assert_decision_view_clean(
    decision_view: Mapping[str, Any],
    *,
    forbidden_task_id: str | None = None,
    expected_prefix_messages: Sequence[Mapping[str, str]] | None = None,
    expected_prefix_turn_count: int | None = None,
    forbidden_student_branch_response: str | None = None,
    forbidden_future_observations: Sequence[str] | None = None,
    allow_task_id_in_visible_messages: bool = True,
    enforce_strict_whitelist: bool = True,
) -> None:
    """Strictly verify that a Decision View conforms to the causal visibility whitelist.

    Checks:
      1. Recursive ban on `FORBIDDEN_DECISION_KEYS`.
      2. Strict top-level and nested structural key whitelist (`ALLOWED_DECISION_VIEW_KEYS`,
         `ALLOWED_MESSAGE_KEYS`, `ALLOWED_AVAILABLE_ACTION_KEYS`) so unknown/hidden keys fail closed.
      3. Non-message metadata fields never embed `forbidden_task_id`, while legitimate product IDs
         inside `messages`, `current_observation_sent`, and `current_available_actions` remain intact.
      4. Message structure strictly starts with `system`, alternates `user`/`assistant`, ends with
         `user`, and matches `current_observation_sent` verbatim.
      5. Exact prefix turn count / exact `expected_prefix_messages` parity when provided, and
         zero leakage of post-branch student response or future observations.
    """
    if not isinstance(decision_view, Mapping):
        raise CausalLeakageError("Decision View must be a mapping")

    # 1. Recursive forbidden-key ban (gives clearest error message for known sensitive fields)
    for key, full_path in _walk_keys(decision_view):
        if key in FORBIDDEN_DECISION_KEYS:
            raise CausalLeakageError(f"Forbidden key '{key}' found in Decision View at '{full_path}'")

    # 2. Strict structural field whitelist (fail-closed against ANY unlisted/hidden field)
    if enforce_strict_whitelist:
        unknown_top = sorted(set(str(k) for k in decision_view.keys()) - ALLOWED_DECISION_VIEW_KEYS)
        if unknown_top:
            raise CausalLeakageError(f"Unknown/non-whitelisted top-level key(s) in Decision View: {unknown_top}")

        raw_avail = decision_view.get("current_available_actions")
        if raw_avail is not None:
            if not isinstance(raw_avail, Mapping):
                raise CausalLeakageError("current_available_actions must be a mapping or None")
            unknown_avail = sorted(set(str(k) for k in raw_avail.keys()) - ALLOWED_AVAILABLE_ACTION_KEYS)
            if unknown_avail:
                raise CausalLeakageError(f"Unknown key(s) in current_available_actions: {unknown_avail}")

    # 3. Non-message metadata fields must never embed task_id
    if forbidden_task_id:
        tid = str(forbidden_task_id)
        for k, v in decision_view.items():
            if k in ("messages", "current_observation_sent", "current_available_actions"):
                if not allow_task_id_in_visible_messages and tid in json.dumps(v, ensure_ascii=False):
                    raise CausalLeakageError(f"task_id '{tid}' unexpectedly found in '{k}'")
                continue
            if tid in json.dumps(v, ensure_ascii=False):
                raise CausalLeakageError(f"task_id '{tid}' leaked into Decision View metadata field '{k}'")

    # 4. Strict message alternation & observation parity
    msgs = decision_view.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        raise CausalLeakageError("Decision View messages must be a list with >= 2 turns (system + user)")

    for idx, msg in enumerate(msgs):
        if not isinstance(msg, Mapping):
            raise CausalLeakageError(f"Message {idx} in Decision View must be a mapping")
        if enforce_strict_whitelist:
            unknown_mkeys = sorted(set(str(k) for k in msg.keys()) - ALLOWED_MESSAGE_KEYS)
            if unknown_mkeys:
                raise CausalLeakageError(f"Unknown key(s) in Decision View message[{idx}]: {unknown_mkeys}")
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(content, str):
            raise CausalLeakageError(f"Decision View message[{idx}].content must be a string")
        if idx == 0:
            if role != "system":
                raise CausalLeakageError("Decision View messages[0] must have role 'system'")
        else:
            expected_role = "user" if idx % 2 == 1 else "assistant"
            if role != expected_role:
                raise CausalLeakageError(
                    f"Decision View message[{idx}] role={role!r} breaks strict user/assistant alternation (expected {expected_role!r})"
                )

    if msgs[-1].get("role") != "user":
        raise CausalLeakageError("Decision View must end on current 'user' observation, not an assistant message")

    cur_obs = decision_view.get("current_observation_sent")
    if isinstance(cur_obs, str) and msgs[-1]["content"] != cur_obs:
        raise CausalLeakageError("Decision View messages[-1] does not match current_observation_sent verbatim")

    # 5. Exact prefix consistency & future-leakage guards
    assistant_msgs = [m for m in msgs if m.get("role") == "assistant"]
    if expected_prefix_turn_count is not None and len(assistant_msgs) != int(expected_prefix_turn_count):
        raise CausalLeakageError(
            f"Decision View assistant turn count {len(assistant_msgs)} != expected_prefix_turn_count {expected_prefix_turn_count}"
        )

    if expected_prefix_messages is not None:
        exp_list = [{"role": str(m["role"]), "content": str(m["content"])} for m in expected_prefix_messages]
        act_list = [{"role": str(m["role"]), "content": str(m["content"])} for m in msgs]
        if act_list != exp_list:
            raise CausalLeakageError("Decision View messages do not match verified native prefix verbatim")

    if forbidden_student_branch_response:
        resp_norm = forbidden_student_branch_response.strip()
        if resp_norm:
            # A leaked branch response would either appear as an extra trailing assistant message
            # (already blocked above) or overwrite the last assistant message. If expected_prefix_messages
            # was not passed, verify the student's post-branch response was not injected into any message
            # unless it was already present in an explicit expected_prefix_messages.
            if expected_prefix_messages is None:
                for idx, m in enumerate(msgs):
                    if m.get("role") == "assistant" and m.get("content", "").strip() == resp_norm:
                        raise CausalLeakageError(
                            f"Student's original branch response leaked into Decision View message[{idx}]"
                        )

    if forbidden_future_observations:
        prior_obs_set = (
            {str(m["content"]) for m in expected_prefix_messages if m.get("role") == "user"}
            if expected_prefix_messages is not None
            else set()
        )
        for fut_obs in forbidden_future_observations:
            fut_str = str(fut_obs or "")
            if not fut_str or fut_str in prior_obs_set:
                continue
            for idx, m in enumerate(msgs):
                if m.get("role") == "user" and m.get("content") == fut_str:
                    raise CausalLeakageError(f"Future post-branch observation leaked into Decision View message[{idx}]")


def build_internal_case_record(
    *,
    anon_case_id: str,
    source_candidate_id: str,
    task_id: str,
    scenario: str,
    governance_role: str,
    governance_registry_sha256: str,
    prefix_model: str,
    sample_k: int,
    env_seed: int,
    sampling_seed: int,
    harness_version: str,
    harness_config_sha256: str,
    branch_turn_1based: int,
    decision_stage: str,
    review_category: str,
    review_rationale: str,
    prefix_raw_responses: Sequence[str],
    prefix_messages_verified: Sequence[Mapping[str, str]],
    current_observation_sent: str,
    current_available_actions: Mapping[str, Any] | None,
    student_original_response_at_branch: str,
    student_original_action_at_branch: str | None,
    student_original_terminal_status: str | None,
    student_original_terminal_purchase: Mapping[str, Any] | None,
    student_original_reward_metrics: Mapping[str, Any] | None,
    target_catalog_info: Mapping[str, Any] | None = None,
    prefix_local_interventions: int = 0,
    planned_configs: Sequence[str] = (),
    prefix_turns_verified: Sequence[Mapping[str, Any]] | None = None,
    branch_tracker_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a complete Internal Case Store record (never exposed directly to Teacher)."""
    rec: dict[str, Any] = {
        "schema_version": "sft-v2-internal-case-v2",
        "anon_case_id": anon_case_id,
        "source_candidate_id": source_candidate_id,
        "task_id": str(task_id),
        "scenario": scenario,
        "governance_role": governance_role,
        "governance_registry_sha256": governance_registry_sha256,
        "prefix_model": prefix_model,
        "sample_k": int(sample_k),
        "env_seed": int(env_seed),
        "sampling_seed": int(sampling_seed),
        "harness_version": harness_version,
        "harness_config_sha256": harness_config_sha256,
        "branch_turn_1based": int(branch_turn_1based),
        "decision_stage": decision_stage,
        "review_category": review_category,
        "review_rationale": review_rationale,
        "prefix_local_interventions": int(prefix_local_interventions),
        "prefix_raw_responses": list(prefix_raw_responses),
        "prefix_messages_verified": [dict(m) for m in prefix_messages_verified],
        "branch_observation_sent": current_observation_sent,
        "branch_observation_sent_sha256": hashlib.sha256(current_observation_sent.encode("utf-8")).hexdigest(),
        "branch_available_actions": dict(current_available_actions) if isinstance(current_available_actions, Mapping) else None,
        "student_original_response_at_branch": student_original_response_at_branch,
        "student_original_action_at_branch": student_original_action_at_branch,
        "student_original_terminal_status": student_original_terminal_status,
        "student_original_terminal_purchase": dict(student_original_terminal_purchase) if isinstance(student_original_terminal_purchase, Mapping) else None,
        "student_original_reward_metrics": dict(student_original_reward_metrics) if isinstance(student_original_reward_metrics, Mapping) else None,
        "target_catalog_info": dict(target_catalog_info) if isinstance(target_catalog_info, Mapping) else None,
        "planned_configs": list(planned_configs),
    }
    if prefix_turns_verified is not None:
        rec["prefix_turns_verified"] = [dict(t) for t in prefix_turns_verified]
    if branch_tracker_snapshot is not None:
        rec["branch_tracker_snapshot"] = dict(branch_tracker_snapshot)
    return rec


def build_decision_view(
    internal_case: Mapping[str, Any],
    *,
    decision_mode: str,
    max_teacher_steps: int = 1,
    max_total_turns: int = 30,
) -> dict[str, Any]:
    """Project an Internal Case Store record into a strictly whitelist-validated Decision View."""
    branch_turn = int(internal_case["branch_turn_1based"])
    obs_sent = str(internal_case["branch_observation_sent"])
    prefix_msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in internal_case["prefix_messages_verified"]]
    raw_avail = internal_case.get("branch_available_actions")
    avail = (
        {"has_search_bar": bool(raw_avail.get("has_search_bar")), "clickables": list(raw_avail.get("clickables") or [])}
        if isinstance(raw_avail, Mapping)
        else None
    )

    view = {
        "schema_version": "sft-v2-decision-view-v2",
        "anon_case_id": str(internal_case["anon_case_id"]),
        "decision_mode": decision_mode,
        "scenario": str(internal_case["scenario"]),
        "harness_version": str(internal_case["harness_version"]),
        "current_turn_1based": branch_turn,
        "max_total_turns": int(max_total_turns),
        "remaining_env_turn_budget": max(1, int(max_total_turns) - branch_turn + 1),
        "max_teacher_steps": int(max_teacher_steps),
        "messages": prefix_msgs,
        "current_observation_sent": obs_sent,
        "current_observation_char_len": len(obs_sent),
        "current_observation_utf8_bytes": len(obs_sent.encode("utf-8")),
        "current_observation_sha256": hashlib.sha256(obs_sent.encode("utf-8")).hexdigest(),
        "current_available_actions": avail,
        "protocol_reminder": (
            "请仅基于上方用户需求、用户画像与截至当前轮的完整真实页面观测作出下一步决策。"
            "输出严格采用 'Thought: ...\\nAction: search[...]' 或 'Action: click[...]' 格式；"
            "Thought 简洁、真实、基于当前可见证据，不编造未见属性或将参考标价直接等同于最终结算价，"
            "严格区分用户当前显式硬约束与画像历史软偏好，不出现'步数充裕'等任务元信息。"
            "证据不足时可先核验或表达合理不确定性；若所有可见要求已充分满足，可直接下单收束。"
        ),
    }
    assert_decision_view_clean(
        view,
        forbidden_task_id=str(internal_case["task_id"]),
        expected_prefix_messages=prefix_msgs,
        expected_prefix_turn_count=len(internal_case.get("prefix_raw_responses") or []),
        forbidden_student_branch_response=str(internal_case.get("student_original_response_at_branch") or ""),
        enforce_strict_whitelist=True,
    )
    return view


def build_blind_audit_view(
    *,
    decision_view: Mapping[str, Any],
    teacher_run_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a Blind Visible-Evidence Audit View (NO task_id, NO target_asin, NO offline reward)."""
    sanitized_turns = []
    for t in teacher_run_record.get("teacher_turns") or []:
        sanitized_turns.append({
            "turn_1based": t.get("turn_1based"),
            "observation_sent": t.get("policy_observation_sent"),
            "observation_sent_sha256": t.get("observation_sent_sha256"),
            "available_actions": t.get("available_actions"),
            "raw_model_response": t.get("raw_model_response"),
            "normalized_action": t.get("normalized_action"),
            "executed_action": t.get("executed_action"),
            "sent_to_env": t.get("sent_to_env"),
            "action_valid": t.get("action_valid"),
            "harness_intervention": t.get("harness_intervention"),
            "post_step_observation_sent": t.get("post_step_observation_sent"),
            "step_done": t.get("step_done"),
            "obs_delivery_verified": t.get("obs_integrity_verified"),
        })
    return {
        "schema_version": "sft-v2-blind-audit-view-v2",
        "anon_case_id": decision_view["anon_case_id"],
        "config_type": teacher_run_record.get("config_type"),
        "isolation_level": teacher_run_record.get("isolation_level"),
        "prefix_messages": decision_view["messages"],
        "teacher_turns": sanitized_turns,
        "teacher_stop_status": teacher_run_record.get("stop_status"),
    }


def build_posterior_audit_view(
    *,
    internal_case: Mapping[str, Any],
    teacher_run_record: Mapping[str, Any],
    blind_audit_verdict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Posterior Outcome Audit View AFTER Teacher execution is frozen."""
    return {
        "schema_version": "sft-v2-posterior-audit-view-v2",
        "anon_case_id": internal_case["anon_case_id"],
        "source_candidate_id": internal_case["source_candidate_id"],
        "task_id": internal_case["task_id"],
        "governance_role": internal_case["governance_role"],
        "decision_stage": internal_case["decision_stage"],
        "review_category": internal_case["review_category"],
        "target_catalog_info": internal_case.get("target_catalog_info"),
        "student_original_action_at_branch": internal_case.get("student_original_action_at_branch"),
        "student_original_response_at_branch": internal_case.get("student_original_response_at_branch"),
        "student_original_terminal_purchase": internal_case.get("student_original_terminal_purchase"),
        "student_original_reward_metrics": internal_case.get("student_original_reward_metrics"),
        "config_type": teacher_run_record.get("config_type"),
        "isolation_level": teacher_run_record.get("isolation_level"),
        "teacher_turns_count": len(teacher_run_record.get("teacher_turns") or []),
        "teacher_first_action": (teacher_run_record.get("teacher_turns") or [{}])[0].get("executed_action"),
        "teacher_actions": [t.get("executed_action") for t in (teacher_run_record.get("teacher_turns") or [])],
        "teacher_interventions": [t.get("harness_intervention") for t in (teacher_run_record.get("teacher_turns") or [])],
        "teacher_done": teacher_run_record.get("env_done"),
        "teacher_terminal_purchase": teacher_run_record.get("terminal_purchase"),
        "teacher_terminal_metrics": teacher_run_record.get("terminal_metrics"),
        "teacher_stop_status": teacher_run_record.get("stop_status"),
        "blind_audit_verdict": dict(blind_audit_verdict) if isinstance(blind_audit_verdict, Mapping) else None,
    }
