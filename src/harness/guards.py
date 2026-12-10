"""M4 (Loop Guard & Soft Invalid-Action Recovery) and M5 (Soft Buy Reminder).

Budget semantics:
- Every model generation consumes 1 turn toward `max_total_turns` (default 30),
  whether the action is sent to the environment or intercepted locally.
- Blocking local interventions (invalid action soft recovery, redundant reclick
  blocks, oscillation/repeat-search blocks) consume both:
    * `consecutive_blocking_interventions` (capped by `max_consecutive_interventions`, default 3)
    * `total_blocking_interventions` (capped by `max_total_interventions`, default 6)
- Unambiguous M1 normalizations that pass through and succeed on the environment
  do NOT consume blocking intervention budgets and reset consecutive counters.
- M5 `soft_remind_once` consumes 1 total turn and is logged under
  `soft_buy_remind_once`, but does not count as an invalid-action failure and is
  automatically skipped when too few turns remain to allow follow-up action.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Mapping

from harness.config import HarnessV2Config
from harness.normalizer import NormalizationResult
from harness.state_echo import format_state_echo, format_unselected_groups
from harness.state_tracker import SessionStateTracker
from rollout.protocol import format_available_actions


@dataclass
class BudgetState:
    consecutive_blocking_interventions: int = 0
    total_blocking_interventions: int = 0
    total_normalizations: int = 0
    total_buy_reminds: int = 0

    def reset(self) -> None:
        self.consecutive_blocking_interventions = 0
        self.total_blocking_interventions = 0
        self.total_normalizations = 0
        self.total_buy_reminds = 0

    def record_valid_env_progress(self) -> None:
        self.consecutive_blocking_interventions = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "consecutive_blocking_interventions": self.consecutive_blocking_interventions,
            "total_blocking_interventions": self.total_blocking_interventions,
            "total_normalizations": self.total_normalizations,
            "total_buy_reminds": self.total_buy_reminds,
        }


@dataclass(frozen=True)
class GuardEvaluation:
    send_to_env: bool
    harness_intervention: str
    intervention_reason: str | None = None
    local_feedback_observation: str | None = None
    terminate_status: str | None = None
    raw_action_class: str = "valid_exact"
    intervention_category: str = "none"


def classify_invalid_raw_action(norm: NormalizationResult) -> str:
    """Classify an invalid/unexecutable raw model action for Evaluation V2 auditing."""
    if norm.ambiguous:
        return "model_ambiguous_output"
    if norm.reason in {
        "empty_action",
        "unparseable_malformed",
        "empty_search_query",
        "empty_click_arg",
        "malformed_action",
        "multiline_search_refused",
    }:
        return "model_format_unparseable"
    if norm.reason == "embedded_bracket_blocked_without_m1":
        return "valid_env_parser_bug_bracket"
    return "model_invalid_action"


def classify_valid_raw_action_and_m1(norm: NormalizationResult) -> tuple[str, str]:
    """Return `(raw_action_class, intervention_category)` for a valid/normalized action."""
    if norm.harness_intervention == "none":
        return "valid_exact", "none"
    if norm.harness_intervention == "normalized_v2_bracket_parse":
        # Model emitted an exact legal clickable containing ASCII `[...]`; V1 parser bug, not a model error.
        return "valid_env_parser_bug_bracket", "m1_parser_compat"
    return "model_format_repairable", "m1_format_normalization"


def _build_local_feedback(
    message: str,
    *,
    tracker: SessionStateTracker,
    config: HarnessV2Config,
    available_actions: Mapping[str, Any] | None,
) -> str:
    """Attach reliable current state summary (when enabled) + current visible available_actions."""
    parts = [message]
    echo = format_state_echo(tracker, config) if config.enable_m2_state_tracker else None
    if echo:
        parts.append(echo)
    body = "\n".join(parts)
    if isinstance(available_actions, Mapping):
        return body + format_available_actions(available_actions)
    fallback_actions = {
        "has_search_bar": tracker.has_search_bar,
        "clickables": list(tracker.clickables),
    }
    return body + format_available_actions(fallback_actions)


def _format_invalid_feedback_text(norm: NormalizationResult, tracker: SessionStateTracker) -> str:
    reason = norm.reason
    arg = norm.action_arg or norm.raw_extracted_action or ""
    if reason == "search_bar_unavailable":
        return (
            "[操作不可执行] 当前页面没有搜索框，无法直接执行 search[...]；"
            "请先点击 back to search 返回搜索页，或从下方可点击按钮中选择操作。"
        )
    if norm.ambiguous:
        return (
            f"[操作存在歧义] 当前输出无法唯一确定单个合法动作（{reason}），页面状态未变化。"
            "请仅输出一个明确且严格对应下方按钮列表的动作。"
        )
    if reason in {"empty_action", "unparseable_malformed", "empty_search_query", "empty_click_arg"}:
        return (
            "[格式提示] 未检测到合法动作格式，页面状态未变化。"
            '请按 "Action: search[关键词]" 或 "Action: click[按钮名]" 格式输出，按钮名需严格对应下方列表。'
        )
    if tracker.page_type == "item_sub":
        return (
            f'[操作不可执行] 当前位于商品详情子页，不存在按钮 "{arg}"；'
            "请先执行 click[< prev] 返回商品主页，再选择规格或下单。"
        )
    return (
        f'[操作不可执行] 当前页面不存在按钮 "{arg}"，页面状态未变化。'
        "请从下方可点击按钮中选择一个合法操作。"
    )


def _consume_blocking_budget(
    budget: BudgetState,
    config: HarnessV2Config,
    *,
    exhaust_status: str,
) -> str | None:
    """Increment blocking intervention counters; return termination status if budget exceeded."""
    budget.consecutive_blocking_interventions += 1
    budget.total_blocking_interventions += 1
    if (
        budget.consecutive_blocking_interventions > config.max_consecutive_interventions
        or budget.total_blocking_interventions > config.max_total_interventions
    ):
        return exhaust_status
    return None


def evaluate_guards(
    *,
    norm: NormalizationResult,
    tracker: SessionStateTracker,
    budget: BudgetState,
    config: HarnessV2Config,
    available_actions: Mapping[str, Any] | None,
    turn_index: int | None = None,
    max_turns: int | None = None,
) -> GuardEvaluation:
    """Evaluate M4 (invalid soft recovery, loop guard) and M5 (soft buy reminder)."""
    # 1. Invalid / malformed / ambiguous action -> M4 soft recovery (or V1-like terminate if disabled)
    if not norm.valid_against_page or norm.normalized_action is None:
        raw_class = classify_invalid_raw_action(norm)
        is_malformed = norm.reason in {
            "empty_action",
            "unparseable_malformed",
            "empty_search_query",
            "empty_click_arg",
            "malformed_action",
            "embedded_bracket_blocked_without_m1",
            "ambiguous_multiple_actions",
            "multiline_search_refused",
        }
        if not config.enable_m4_soft_invalid_recovery:
            return GuardEvaluation(
                send_to_env=False,
                harness_intervention="none",
                intervention_reason=norm.reason,
                terminate_status="malformed_action" if is_malformed else "invalid_action",
                raw_action_class=raw_class,
                intervention_category="none",
            )

        term = _consume_blocking_budget(
            budget,
            config,
            exhaust_status="invalid_action_exhausted",
        )
        if term is not None:
            return GuardEvaluation(
                send_to_env=False,
                harness_intervention="soft_invalid_recovery_exhausted",
                intervention_reason=f"{norm.reason};budget_exhausted",
                terminate_status=term,
                raw_action_class=raw_class,
                intervention_category="m4_budget_exhausted",
            )

        feedback = _build_local_feedback(
            _format_invalid_feedback_text(norm, tracker),
            tracker=tracker,
            config=config,
            available_actions=available_actions,
        )
        return GuardEvaluation(
            send_to_env=False,
            harness_intervention="soft_invalid_recovery",
            intervention_reason=norm.reason,
            local_feedback_observation=feedback,
            raw_action_class=raw_class,
            intervention_category="m4_local_invalid_recovery",
        )

    base_raw_class, base_inv_cat = classify_valid_raw_action_and_m1(norm)

    # 2. M4 Loop Guards on valid actions (when M4 loop guard + M2 tracker are active)
    if config.enable_m4_loop_guard and config.enable_m2_state_tracker:
        # 2a. Repeated identical search guard (strict consecutive + provably no-progress alternating)
        if norm.action_name == "search" and norm.action_arg is not None:
            q_norm = re.sub(r"\s+", " ", norm.action_arg.strip().lower())
            is_consecutive_repeat = (
                tracker.last_search_query is not None
                and q_norm == tracker.last_search_query
                and tracker.consecutive_same_search >= config.repeat_search_limit
            )
            is_alternating_no_progress_repeat = (
                config.enable_m4_alternating_search_guard
                and tracker.page_type == "search"
                and tracker.search_bounced_via_back_to_search
                and tracker.no_progress_search_query is not None
                and q_norm == tracker.no_progress_search_query
                and tracker.no_progress_search_streak >= config.alternating_search_limit
            )
            if is_consecutive_repeat or is_alternating_no_progress_repeat:
                term = _consume_blocking_budget(budget, config, exhaust_status="loop_aborted")
                if term is not None:
                    return GuardEvaluation(
                        send_to_env=False,
                        harness_intervention="blocked_repeat_search_exhausted",
                        intervention_reason=(
                            "repeat_search_budget_exhausted"
                            if is_consecutive_repeat
                            else "alternating_search_budget_exhausted"
                        ),
                        terminate_status=term,
                        raw_action_class="valid_but_loop_repeat",
                        intervention_category="m4_budget_exhausted",
                    )
                if is_consecutive_repeat:
                    msg = (
                        f'[操作提示] 搜索词 "{norm.action_arg}" 已连续重复搜索，结果不会变化。'
                        "请更换关键词或查看其他操作。"
                    )
                    reason = "consecutive_identical_search"
                else:
                    msg = (
                        f'[操作提示] 搜索词 "{norm.action_arg}" 已多次重复搜索且期间未查看任何商品或翻页，'
                        "继续重复相同关键词只会返回完全相同的搜索结果。"
                        "请更换、精简或改写搜索关键词（如调整表述或单位）后再搜索。"
                    )
                    reason = "alternating_no_progress_search"
                feedback = _build_local_feedback(
                    msg,
                    tracker=tracker,
                    config=config,
                    available_actions=available_actions,
                )
                return GuardEvaluation(
                    send_to_env=False,
                    harness_intervention="blocked_repeat_search",
                    intervention_reason=reason,
                    local_feedback_observation=feedback,
                    raw_action_class="valid_but_loop_repeat",
                    intervention_category="m4_local_loop_guard",
                )

        # 2b. Item-page option guards (same-value redundant reclick vs revisit-only oscillation)
        if (
            norm.action_name == "click"
            and norm.action_arg is not None
            and tracker.page_type == "item"
            and not tracker.tracking_degraded
        ):
            grp = tracker.group_for_option(norm.action_arg)
            if grp is not None and grp in tracker.selected_by_group:
                cur_selected = tracker.selected_by_group[grp]
                if cur_selected.lower() == norm.action_arg.lower():
                    # Empirically verified on upstream WebAgentTextEnv & 8,173 historical reclicks:
                    # re-clicking an already-selected option produces 0/8,173 observation/price changes
                    # because Python dict preserves insertion order (`session["options"][grp] = val`).
                    should_block = config.enable_m4_redundant_reclick_guard and (
                        config.redundant_reclick_mode == "block_all_redundant"
                        or tracker.last_clicked_group == grp
                    )
                    if should_block:
                        term = _consume_blocking_budget(budget, config, exhaust_status="loop_aborted")
                        if term is not None:
                            return GuardEvaluation(
                                send_to_env=False,
                                harness_intervention="blocked_redundant_reclick_exhausted",
                                intervention_reason="redundant_reclick_budget_exhausted",
                                terminate_status=term,
                                raw_action_class="valid_but_redundant_reclick",
                                intervention_category="m4_budget_exhausted",
                            )
                        sel_json = json.dumps(dict(tracker.selected_by_group), ensure_ascii=False)
                        unsel_json = json.dumps(format_unselected_groups(tracker), ensure_ascii=False)
                        msg = (
                            f'[操作提示] 规格 "{cur_selected}" 在 "{grp}" 中已处于选中状态，'
                            f"重复点击不会改变已选规格或页面价格。当前已选: {sel_json} | 页面未选规格组: {unsel_json}；"
                            "如需修改请选择该组其他选项，或点击 buy now / < prev。"
                        )
                        feedback = _build_local_feedback(
                            msg,
                            tracker=tracker,
                            config=config,
                            available_actions=available_actions,
                        )
                        return GuardEvaluation(
                            send_to_env=False,
                            harness_intervention="blocked_redundant_reclick",
                            intervention_reason=f"already_selected:{grp}",
                            local_feedback_observation=feedback,
                            raw_action_class="valid_but_redundant_reclick",
                            intervention_category="m4_local_loop_guard",
                        )
                else:
                    # Different value in the same option group:
                    # - Exploring a brand-new value never selected before on this item is ALWAYS allowed.
                    # - Optional `revisit_guard` (OFF by default) only intercepts repeated revisits to
                    #   previously selected values (e.g. A->B->A->B->A), never new-option exploration.
                    if (
                        config.option_oscillation_mode == "revisit_guard"
                        and tracker.has_visited_option_in_group(grp, norm.action_arg)
                        and (tracker.group_revisit_counts.get(grp, 0) + 1) >= config.oscillation_revisit_limit
                    ):
                        term = _consume_blocking_budget(budget, config, exhaust_status="loop_aborted")
                        if term is not None:
                            return GuardEvaluation(
                                send_to_env=False,
                                harness_intervention="blocked_option_oscillation_exhausted",
                                intervention_reason="option_revisit_oscillation_budget_exhausted",
                                terminate_status=term,
                                raw_action_class="valid_but_loop_repeat",
                                intervention_category="m4_budget_exhausted",
                            )
                        msg = (
                            f'[操作提示] 已在规格组 "{grp}" 内多次反复切回已选过的旧选项，'
                            f'当前已选 "{cur_selected}"。如需尝试该组尚未查看的新选项仍可直接点击，'
                            "否则请继续选择其他未选规格组、购买或返回列表。"
                        )
                        feedback = _build_local_feedback(
                            msg,
                            tracker=tracker,
                            config=config,
                            available_actions=available_actions,
                        )
                        return GuardEvaluation(
                            send_to_env=False,
                            harness_intervention="blocked_option_oscillation",
                            intervention_reason=f"revisit_oscillation_limit:{grp}",
                            local_feedback_observation=feedback,
                            raw_action_class="valid_but_loop_repeat",
                            intervention_category="m4_local_loop_guard",
                        )

    # 3. M5 Soft Buy Reminder (configurable, non-blocking, bounded by turn limit; OFF by default)
    if (
        config.buy_guard_mode == "soft_remind_once"
        and config.enable_m2_state_tracker
        and norm.action_name == "click"
        and norm.action_arg is not None
        and norm.action_arg.lower() == "buy now"
        and tracker.page_type == "item"
        and not tracker.tracking_degraded
        and not tracker.buy_warned_for_current_item
    ):
        unselected = tracker.unselected_groups()
        if unselected:
            effective_max = max_turns if max_turns is not None else config.max_total_turns
            remaining_after = (
                effective_max - turn_index
                if turn_index is not None
                else config.min_remaining_turns_for_buy_remind
            )
            if remaining_after >= config.min_remaining_turns_for_buy_remind:
                tracker.buy_warned_for_current_item = True
                budget.total_buy_reminds += 1
                unsel_fmt = json.dumps(format_unselected_groups(tracker), ensure_ascii=False)
                msg = (
                    f"[下单前提示] 当前商品仍有未选规格组: {unsel_fmt}。"
                    "系统不会自动选中任何规格（即使某组仅有1个可选项）；"
                    "如用户需求涉及其中规格请先点击对应选项，"
                    "如确认无需选择这些规格并直接下单，请再次执行 click[buy now]。"
                )
                feedback = _build_local_feedback(
                    msg,
                    tracker=tracker,
                    config=config,
                    available_actions=available_actions,
                )
                return GuardEvaluation(
                    send_to_env=False,
                    harness_intervention="soft_buy_remind_once",
                    intervention_reason="unselected_page_option_groups",
                    local_feedback_observation=feedback,
                    raw_action_class="valid_buy_with_unselected_groups",
                    intervention_category="m5_soft_buy_reminder",
                )
            # Near turn limit: never block a valid purchase!
            return GuardEvaluation(
                send_to_env=True,
                harness_intervention=norm.harness_intervention,
                intervention_reason=(
                    f"{norm.reason};buy_remind_skipped_near_turn_limit"
                    if norm.harness_intervention != "none"
                    else "buy_remind_skipped_near_turn_limit"
                ),
                raw_action_class="valid_buy_with_unselected_groups",
                intervention_category=base_inv_cat,
            )

    # 4. Pass through to environment (possibly with M1 normalization)
    if norm.harness_intervention != "none":
        budget.total_normalizations += 1
    return GuardEvaluation(
        send_to_env=True,
        harness_intervention=norm.harness_intervention,
        intervention_reason=norm.reason if norm.harness_intervention != "none" else None,
        raw_action_class=base_raw_class,
        intervention_category=base_inv_cat,
    )
