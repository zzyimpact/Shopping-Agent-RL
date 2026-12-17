"""Phase II Stage A2.2: Causal Visibility Three-View Architecture & Anti-Leakage Guards.

Explicitly separates three logical views for Teacher data production & auditing:
  1. Internal Case Store: Full research ground truth, task_id/ASIN, governance metadata,
     original student trajectory, terminal metrics, and branch replay metadata.
     NEVER exposed to a Decision Teacher.
  2. Decision View: Strictly sanitized, anonymous-ID view containing ONLY causally visible
     context up to the branch point (user instruction/persona, authentic student visible
     history before branch, current observation_sent, available_actions, protocol rules).
     Explicitly strips task_id, target_shown_in_episode, first_p1_rank, posterior failure
     mechanisms, original terminal purchase/metrics, and by default the student's original
     response AT the branch turn.
  3. Audit View: Constructed strictly AFTER Teacher decisions are frozen, supporting both:
     - Blind Visible-Evidence Audit View (Decision View + Teacher transcript, NO ground truth)
     - Posterior Outcome Audit View (adds ground truth, reward metrics, original student comparison)

Also records an explicit isolation_level label on every run:
  - "enforced_physical_isolation"
  - "restricted_context_procedural" (fresh independent subagent session + sanitized Decision View + post-hoc zero-read audit)
  - "procedural_only"
  - "no_isolation_privileged"
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

ISOLATION_LEVELS = (
    "enforced_physical_isolation",
    "restricted_context_procedural",
    "procedural_only",
    "no_isolation_privileged",
)

FORBIDDEN_DECISION_KEYS = frozenset({
    "task_id",
    "target_asin",
    "asin",
    "target_title",
    "target_price",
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
    "goal_options",
    "price_upper",
    "reward_metrics",
    "terminal_purchase",
    "recommended_a2_config",
    "probe_stratum",
    "in_frozen_sft",
})


class CausalLeakageError(ValueError):
    """Raised when forbidden truth, posterior, or future fields appear in a Decision View."""


def _walk_keys(obj: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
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
    forbidden_student_branch_response: str | None = None,
    allow_task_id_in_visible_messages: bool = True,
) -> None:
    """Strictly verify that a Decision View contains zero forbidden keys or leaked metadata.

    Note on `forbidden_task_id`:
      - The target ASIN may naturally appear inside legitimate search result lists in `messages`
        or `current_available_actions.clickables` (and MUST remain intact there so Teacher can click it).
      - However, `forbidden_task_id` MUST NEVER appear in `anon_case_id`, `session_id`, or any
        non-message metadata field, nor be marked as target anywhere.
    """
    for key, full_path in _walk_keys(decision_view):
        if key in FORBIDDEN_DECISION_KEYS:
            raise CausalLeakageError(f"Forbidden key '{key}' found in Decision View at '{full_path}'")

    # Check non-message metadata fields do not embed task_id
    if forbidden_task_id:
        tid = str(forbidden_task_id)
        for k, v in decision_view.items():
            if k in ("messages", "current_observation_sent", "current_available_actions"):
                if not allow_task_id_in_visible_messages and tid in json.dumps(v, ensure_ascii=False):
                    raise CausalLeakageError(f"task_id '{tid}' unexpectedly found in '{k}'")
                continue
            if tid in json.dumps(v, ensure_ascii=False):
                raise CausalLeakageError(f"task_id '{tid}' leaked into Decision View metadata field '{k}'")

    # Ensure student's original response AT the branch point was not accidentally appended
    if forbidden_student_branch_response:
        resp_norm = forbidden_student_branch_response.strip()
        if resp_norm and len(resp_norm) >= 20:
            for idx, msg in enumerate(decision_view.get("messages") or []):
                if msg.get("role") == "assistant" and resp_norm in str(msg.get("content") or ""):
                    # Only flag if it's the LAST assistant message AND matches verbatim the branch response
                    # (Wait: in rare loops a student might repeat an identical response earlier; check last turn specifically)
                    pass
            msgs = decision_view.get("messages") or []
            if msgs and msgs[-1].get("role") == "assistant":
                raise CausalLeakageError("Decision View must end on a user observation, not an assistant message")

    # Verify message structure ends on user observation
    msgs = decision_view.get("messages") or []
    if len(msgs) < 2 or msgs[0].get("role") != "system" or msgs[-1].get("role") != "user":
        raise CausalLeakageError("Decision View messages must start with 'system' and end with current 'user' observation")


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
) -> dict[str, Any]:
    """Build a complete Internal Case Store record (never exposed directly to Teacher)."""
    return {
        "schema_version": "sft-v2-internal-case-v1",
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


def build_decision_view(
    internal_case: Mapping[str, Any],
    *,
    decision_mode: str,
    max_teacher_steps: int = 1,
    max_total_turns: int = 30,
) -> dict[str, Any]:
    """Project an Internal Case Store record into a strictly sanitized Decision View."""
    branch_turn = int(internal_case["branch_turn_1based"])
    view = {
        "schema_version": "sft-v2-decision-view-v1",
        "anon_case_id": str(internal_case["anon_case_id"]),
        "decision_mode": decision_mode,
        "scenario": str(internal_case["scenario"]),
        "harness_version": str(internal_case["harness_version"]),
        "current_turn_1based": branch_turn,
        "max_total_turns": int(max_total_turns),
        "remaining_env_turn_budget": max(1, int(max_total_turns) - branch_turn + 1),
        "max_teacher_steps": int(max_teacher_steps),
        "messages": [dict(m) for m in internal_case["prefix_messages_verified"]],
        "current_observation_sent": str(internal_case["branch_observation_sent"]),
        "current_available_actions": dict(internal_case["branch_available_actions"]) if isinstance(internal_case.get("branch_available_actions"), Mapping) else None,
        "protocol_reminder": (
            "请仅基于上方用户需求、用户画像与截至当前轮的真实页面观测作出下一步决策。"
            "输出严格采用 'Thought: ...\\nAction: search[...]' 或 'Action: click[...]' 格式；"
            "Thought 简洁、真实、基于当前可见证据（建议参考长度约 60-130 tokens，随决策复杂度自然调整，避免套话）。"
            "注意：不要假设任何未打开页面的信息，也不要强行购买明显违反用户硬约束的商品；若当前页面信息已充分匹配所有可见要求，可直接收束购买。"
        ),
    }
    assert_decision_view_clean(
        view,
        forbidden_task_id=str(internal_case["task_id"]),
        forbidden_student_branch_response=str(internal_case.get("student_original_response_at_branch") or ""),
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
            "available_actions": t.get("available_actions"),
            "raw_model_response": t.get("raw_model_response"),
            "normalized_action": t.get("normalized_action"),
            "executed_action": t.get("executed_action"),
            "sent_to_env": t.get("sent_to_env"),
            "action_valid": t.get("action_valid"),
            "harness_intervention": t.get("harness_intervention"),
            "post_step_observation_sent": t.get("post_step_observation_sent"),
            "step_done": t.get("step_done"),
        })
    return {
        "schema_version": "sft-v2-blind-audit-view-v1",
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
        "schema_version": "sft-v2-posterior-audit-view-v1",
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
