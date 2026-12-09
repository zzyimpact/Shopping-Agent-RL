"""M1 — Conservative Action Normalization & V2 Outer-Boundary Action Parser.

Key invariants:
1. Shared outer-boundary parser (`parse_action_v2`) used by both Harness V2 client
   and the V2 remote environment service protocol, fixing the upstream greedy
   `(.+)\\[(.+)\\]` defect on valid options containing embedded ASCII `[...]`
   (e.g. `click[卷翘cp[睫毛打底膏+持久卷翘睫毛夹]]`).
2. Strictly conservative: fixes ONLY unambiguous syntactic/whitespace/bracket
   friction against the current page's visible `available_actions`.
3. Never guesses when multiple candidates match, when multiple actions appear in
   one response, or when an option is absent from `clickables`.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence

ACTION_PARSER_V2_VERSION = "outer-boundary-v2"

# Outer-boundary parser: anchors action name to `search|click` and outermost `[` ... `]`.
# Note: matching is anchored at start and end so nested `[...]` inside the argument stay intact.
_V2_ACTION_PATTERN = re.compile(r"^(search|click)\[(.*)\]$", re.DOTALL | re.IGNORECASE)
_UPSTREAM_V1_PATTERN = re.compile(r"(.+)\[(.+)\]")
# Detect multiple action commands whether separated by whitespace/punctuation OR
# directly adjacent after a closing bracket (e.g. `search[灰色]click[buy now]`,
# `click[a]click[b]`, `search[a]click【buy now】`).
_MULTI_ACTION_TOKEN_RE = re.compile(r"(?:^|[\s\n;,，；。\]】])(search|click)[\[\【]", re.IGNORECASE)
_ADJACENT_ACTION_RE = re.compile(r"[\]】]\s*(search|click)[\[\【]", re.IGNORECASE)
_OUTER_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),
    ("‘", "’"),
    ("`", "`"),
)


def parse_action_v2(action: str) -> tuple[str, str | None]:
    """Parse an action string using explicit outer action boundaries.

    Returns ``(action_name_lower, raw_argument)`` when anchored to
    ``search[...]`` or ``click[...]``, otherwise ``(str(action), None)``.
    Matches the tuple return shape of upstream ``engine.parse_action``.
    """
    text = str(action)
    match = _V2_ACTION_PATTERN.match(text)
    if match is None:
        return text, None
    return match.group(1).lower(), match.group(2)


def _upstream_v1_breaks(action: str, expected_name: str, expected_arg_low: str) -> bool:
    """Return True if upstream greedy `(.+)\\[(.+)\\]` fails to parse this legal action."""
    match = _UPSTREAM_V1_PATTERN.match(action)
    if match is None:
        return True
    name, arg = match.group(1), match.group(2)
    return name != expected_name or arg.lower() != expected_arg_low


def _fold_whitespace(text: str) -> str:
    return re.sub(r"[\s\u00a0\u3000]+", "", text).lower()


def _strip_outer_quotes_and_ws(text: str) -> str:
    cand = text.strip()
    changed = True
    while changed:
        changed = False
        for left, right in _OUTER_QUOTE_PAIRS:
            if len(cand) >= 2 and cand.startswith(left) and cand.endswith(right):
                cand = cand[len(left) : len(cand) - len(right)].strip()
                changed = True
    return cand


def _has_multiple_action_commands(text: str) -> bool:
    """Detect ambiguous multi-action outputs like `click[a] click[b]` or `search[a]click[b]`."""
    if _ADJACENT_ACTION_RE.search(text):
        return True
    hits = list(_MULTI_ACTION_TOKEN_RE.finditer(text))
    return len(hits) >= 2


def _extract_clickables(available_actions: Mapping[str, Any] | None) -> tuple[bool, list[str]]:
    if not isinstance(available_actions, Mapping):
        return False, []
    has_search = bool(available_actions.get("has_search_bar", False))
    raw_clickables = available_actions.get("clickables") or []
    if not isinstance(raw_clickables, Sequence) or isinstance(raw_clickables, (str, bytes)):
        return has_search, []
    clickables = [str(c) for c in raw_clickables if str(c).lower() != "search"]
    return has_search, clickables


def _match_clickable_exact_or_ws(
    candidate: str,
    clickables: list[str],
    clickable_by_lower: dict[str, str],
) -> tuple[str | None, str]:
    """Match a candidate string against clickables with zero guessing.

    Returns ``(canonical_clickable_or_None, match_kind)`` where ``match_kind`` is one of:
    - ``"exact"``
    - ``"exact_stripped_quotes"``
    - ``"unique_whitespace_fold"``
    - ``"ambiguous_whitespace"``
    - ``"unmatched"``
    """
    low = candidate.lower()
    if low in clickable_by_lower:
        return clickable_by_lower[low], "exact"

    stripped = _strip_outer_quotes_and_ws(candidate)
    if stripped and stripped.lower() in clickable_by_lower:
        return clickable_by_lower[stripped.lower()], "exact_stripped_quotes"

    folded_target = _fold_whitespace(stripped or candidate)
    if not folded_target:
        return None, "unmatched"

    matches = [c for c in clickables if _fold_whitespace(c) == folded_target]
    if len(matches) == 1:
        return matches[0], "unique_whitespace_fold"
    if len(matches) > 1:
        return None, "ambiguous_whitespace"
    return None, "unmatched"


@dataclass(frozen=True)
class NormalizationResult:
    """Structured result of M1 conservative action normalization."""

    raw_extracted_action: str | None
    normalized_action: str | None
    action_name: str | None
    action_arg: str | None
    valid_against_page: bool
    harness_intervention: str  # "none" or "normalized_*"
    reason: str
    changed: bool = False
    ambiguous: bool = False
    requires_v2_server_parser: bool = False


def extract_action_candidate(raw_response: str, raw_extracted_action: str | None = None) -> str:
    """Extract the raw action substring consistently with upstream `shop_agent`."""
    if raw_extracted_action is not None:
        return str(raw_extracted_action)
    normalized = str(raw_response).replace("\\n", "\n")
    marker = "\nAction: "
    if marker in normalized:
        return normalized.split(marker, 1)[1]
    return normalized


def normalize_action(
    *,
    raw_response: str,
    raw_extracted_action: str | None,
    available_actions: Mapping[str, Any] | None,
    enable_normalization: bool = True,
) -> NormalizationResult:
    """Conservatively parse and normalize a model action against visible `available_actions`.

    When `enable_normalization=False`, only performs exact parsing without syntactic
    repairs (useful for ablation or V2-minus-M1 tests).
    """
    extracted = extract_action_candidate(raw_response, raw_extracted_action)
    stripped_outer = extracted.strip()
    has_search, clickables = _extract_clickables(available_actions)
    clickable_by_lower: dict[str, str] = {}
    for item in clickables:
        low = item.lower()
        # Preserve first exact clickable key if duplicates exist (rare).
        if low not in clickable_by_lower:
            clickable_by_lower[low] = item

    # Missing Action: marker (e.g., generation truncated mid-Thought)
    normalized_resp = str(raw_response).replace("\\n", "\n")
    has_action_marker = "\nAction:" in normalized_resp or normalized_resp.lstrip().startswith("Action:")
    if not stripped_outer:
        return NormalizationResult(
            raw_extracted_action=raw_extracted_action,
            normalized_action=None,
            action_name=None,
            action_arg=None,
            valid_against_page=False,
            harness_intervention="none",
            reason="empty_action",
        )

    # Support missing space after `Action:` (e.g., `\nAction:click[buy now]`) ONLY when
    # raw_extracted_action fell back to full text because `\nAction: ` (with space) wasn't found.
    if not extracted.lower().startswith(("click", "search")) and has_action_marker:
        m_compact = re.search(r"(?:^|\n)Action:\s*(.+)$", normalized_resp, re.DOTALL)
        if m_compact and enable_normalization:
            stripped_outer = m_compact.group(1).strip()

    # 1. Try anchored outer-boundary parse: ^(search|click)\[(.*)\]$
    name, arg = parse_action_v2(stripped_outer)
    if name in {"search", "click"} and arg is not None:
        if name == "search":
            # Reject ambiguous multi-line / multi-action outputs even inside search[...]
            if "\n" in arg or _has_multiple_action_commands(stripped_outer):
                # Check whether there is a clean single-line search followed by trailing non-action text?
                # No: search queries are free-form, so multi-action text is strictly ambiguous.
                return NormalizationResult(
                    raw_extracted_action=raw_extracted_action,
                    normalized_action=None,
                    action_name="search",
                    action_arg=arg,
                    valid_against_page=False,
                    harness_intervention="none",
                    reason="ambiguous_multiple_actions" if _has_multiple_action_commands(stripped_outer) else "multiline_search_refused",
                    ambiguous=True,
                )
            query_clean = arg.strip()
            if not query_clean:
                return NormalizationResult(
                    raw_extracted_action=raw_extracted_action,
                    normalized_action=None,
                    action_name="search",
                    action_arg="",
                    valid_against_page=False,
                    harness_intervention="none",
                    reason="empty_search_query",
                )
            if not has_search:
                return NormalizationResult(
                    raw_extracted_action=raw_extracted_action,
                    normalized_action=f"search[{query_clean}]",
                    action_name="search",
                    action_arg=query_clean,
                    valid_against_page=False,
                    harness_intervention="none",
                    reason="search_bar_unavailable",
                )
            norm_act = f"search[{query_clean}]"
            changed = (norm_act != extracted)
            v2_needed = _upstream_v1_breaks(norm_act, "search", query_clean.lower())
            if changed and not enable_normalization:
                # Without M1, allow raw exact search if upstream accepts it.
                return NormalizationResult(
                    raw_extracted_action=raw_extracted_action,
                    normalized_action=extracted,
                    action_name="search",
                    action_arg=arg,
                    valid_against_page=not _upstream_v1_breaks(extracted, "search", arg.lower()),
                    harness_intervention="none",
                    reason="exact_search_no_m1",
                )
            intervention = "none"
            reason = "exact_valid_search"
            if v2_needed:
                intervention = "normalized_v2_bracket_parse"
                reason = "embedded_bracket_in_search"
            elif changed:
                intervention = "normalized_quotes_ws"
                reason = "trimmed_search_whitespace"
            return NormalizationResult(
                raw_extracted_action=raw_extracted_action,
                normalized_action=norm_act,
                action_name="search",
                action_arg=query_clean,
                valid_against_page=True,
                harness_intervention=intervention,
                reason=reason,
                changed=changed,
                requires_v2_server_parser=v2_needed,
            )

        # name == "click"
        if not arg.strip():
            return NormalizationResult(
                raw_extracted_action=raw_extracted_action,
                normalized_action=None,
                action_name="click",
                action_arg="",
                valid_against_page=False,
                harness_intervention="none",
                reason="empty_click_arg",
            )

        # First check exact lowercase match against clickables (works even with embedded `[...]`)!
        arg_low = arg.lower()
        if arg_low in clickable_by_lower:
            canonical_val = clickable_by_lower[arg_low]
            norm_act = f"click[{canonical_val}]"
            v2_needed = _upstream_v1_breaks(norm_act, "click", canonical_val.lower())
            changed = (norm_act != extracted)
            if v2_needed:
                if not enable_normalization:
                    return NormalizationResult(
                        raw_extracted_action=raw_extracted_action,
                        normalized_action=None,
                        action_name="click",
                        action_arg=arg,
                        valid_against_page=False,
                        harness_intervention="none",
                        reason="embedded_bracket_blocked_without_m1",
                    )
                return NormalizationResult(
                    raw_extracted_action=raw_extracted_action,
                    normalized_action=norm_act,
                    action_name="click",
                    action_arg=canonical_val,
                    valid_against_page=True,
                    harness_intervention="normalized_v2_bracket_parse",
                    reason="embedded_bracket_clickable",
                    changed=changed,
                    requires_v2_server_parser=True,
                )
            intervention = "none"
            reason = "exact_valid_click"
            if changed and enable_normalization:
                # Only outer whitespace or case difference from extracted
                if extracted.strip().lower() != norm_act.lower():
                    intervention = "normalized_quotes_ws"
                    reason = "trimmed_outer_whitespace"
            return NormalizationResult(
                raw_extracted_action=raw_extracted_action,
                normalized_action=norm_act,
                action_name="click",
                action_arg=canonical_val,
                valid_against_page=True,
                harness_intervention=intervention,
                reason=reason,
                changed=changed,
                requires_v2_server_parser=False,
            )

        # Reject multi-action outputs if whole string didn't exactly match a real clickable.
        if _has_multiple_action_commands(stripped_outer):
            return NormalizationResult(
                raw_extracted_action=raw_extracted_action,
                normalized_action=None,
                action_name="click",
                action_arg=arg,
                valid_against_page=False,
                harness_intervention="none",
                reason="ambiguous_multiple_actions",
                ambiguous=True,
            )

        if not enable_normalization:
            return NormalizationResult(
                raw_extracted_action=raw_extracted_action,
                normalized_action=None,
                action_name="click",
                action_arg=arg,
                valid_against_page=False,
                harness_intervention="none",
                reason="unmatched_click",
            )

        # Rule A & B: outer quotes / whitespace / unique whitespace-fold (fixes engine.py trailing space)
        matched_val, match_kind = _match_clickable_exact_or_ws(arg, clickables, clickable_by_lower)
        if matched_val is not None:
            norm_act = f"click[{matched_val}]"
            v2_needed = _upstream_v1_breaks(norm_act, "click", matched_val.lower())
            intervention = (
                "normalized_quotes_ws"
                if match_kind in {"exact", "exact_stripped_quotes"}
                else "normalized_whitespace_unique"
            )
            return NormalizationResult(
                raw_extracted_action=raw_extracted_action,
                normalized_action=norm_act,
                action_name="click",
                action_arg=matched_val,
                valid_against_page=True,
                harness_intervention=intervention,
                reason=match_kind,
                changed=True,
                requires_v2_server_parser=v2_needed,
            )
        if match_kind == "ambiguous_whitespace":
            return NormalizationResult(
                raw_extracted_action=raw_extracted_action,
                normalized_action=None,
                action_name="click",
                action_arg=arg,
                valid_against_page=False,
                harness_intervention="none",
                reason="ambiguous_whitespace_refused",
                ambiguous=True,
            )

        # No match under outer-boundary parse -> unmatched click
        return NormalizationResult(
            raw_extracted_action=raw_extracted_action,
            normalized_action=None,
            action_name="click",
            action_arg=arg,
            valid_against_page=False,
            harness_intervention="none",
            reason="unmatched_click",
        )

    # Below this point, stripped_outer did NOT match `^(search|click)\[(.*)\]$`.
    if not enable_normalization:
        return NormalizationResult(
            raw_extracted_action=raw_extracted_action,
            normalized_action=None,
            action_name=None,
            action_arg=None,
            valid_against_page=False,
            harness_intervention="none",
            reason="malformed_action",
        )

    # Reject multi-action ambiguity before any trailing-text or bracket repair.
    if _has_multiple_action_commands(stripped_outer):
        return NormalizationResult(
            raw_extracted_action=raw_extracted_action,
            normalized_action=None,
            action_name=None,
            action_arg=None,
            valid_against_page=False,
            harness_intervention="none",
            reason="ambiguous_multiple_actions",
            ambiguous=True,
        )

    # 2. Trailing text after closing `]` (e.g. `click[buy now]（确认购买）` or `click[buy now]\n已完成`)
    # Use greedy match up to the LAST `]` on the first line (or before trailing commentary) ONLY
    # when the candidate inside `[...]` uniquely matches a clickable AND trailing text has no second action.
    m_prefix_click = re.match(r"^click\[", stripped_outer, re.IGNORECASE)
    if m_prefix_click:
        # Try candidate closing positions from rightmost `]` leftward, stopping at first exact/unique match.
        # This handles both `click[buy now] (confirm)` and `click[item[sub]] (confirm)`.
        first_line_end = stripped_outer.find("\n")
        search_region = stripped_outer if first_line_end == -1 else stripped_outer[:first_line_end]
        close_positions = [i for i, ch in enumerate(search_region) if ch == "]"]
        for pos in reversed(close_positions):
            inner = search_region[6:pos]
            trailing = stripped_outer[pos + 1 :].strip()
            if not trailing:
                continue
            # Never strip if trailing looks like another action or malformed bracket continuation
            if _MULTI_ACTION_TOKEN_RE.search(" " + trailing) or re.match(r"^(search|click)[\[\【]", trailing, re.IGNORECASE):
                continue
            matched_val, match_kind = _match_clickable_exact_or_ws(inner, clickables, clickable_by_lower)
            if matched_val is not None:
                norm_act = f"click[{matched_val}]"
                v2_needed = _upstream_v1_breaks(norm_act, "click", matched_val.lower())
                return NormalizationResult(
                    raw_extracted_action=raw_extracted_action,
                    normalized_action=norm_act,
                    action_name="click",
                    action_arg=matched_val,
                    valid_against_page=True,
                    harness_intervention="normalized_trailing_text",
                    reason=f"stripped_trailing_text:{match_kind}",
                    changed=True,
                    requires_v2_server_parser=v2_needed,
                )

        # Mixed closing full-width bracket: `click[110cm （身高110-120 [体重 39-45]】`
        if stripped_outer.endswith("】"):
            inner_mixed = stripped_outer[6:-1]
            matched_val, match_kind = _match_clickable_exact_or_ws(inner_mixed, clickables, clickable_by_lower)
            if matched_val is not None:
                norm_act = f"click[{matched_val}]"
                v2_needed = _upstream_v1_breaks(norm_act, "click", matched_val.lower())
                return NormalizationResult(
                    raw_extracted_action=raw_extracted_action,
                    normalized_action=norm_act,
                    action_name="click",
                    action_arg=matched_val,
                    valid_against_page=True,
                    harness_intervention="normalized_fullwidth_bracket",
                    reason=f"mixed_closing_fullwidth_bracket:{match_kind}",
                    changed=True,
                    requires_v2_server_parser=v2_needed,
                )

    # 3. Trailing text after `search[...]` on a single line (only if trailing has no second action)
    m_prefix_search = re.match(r"^search\[([^\[\]\n]+)\](.+)$", stripped_outer, re.DOTALL | re.IGNORECASE)
    if m_prefix_search:
        query_inner = m_prefix_search.group(1).strip()
        trailing = m_prefix_search.group(2).strip()
        # Only strip trailing commentary when clearly separated by newline or punctuation (not mid-query bracket).
        if query_inner and trailing and (m_prefix_search.group(2).startswith(("\n", " ", "（", "(", "。", "，"))):
            if not _MULTI_ACTION_TOKEN_RE.search(" " + trailing) and not re.match(r"^(search|click)[\[\【]", trailing, re.IGNORECASE):
                if not has_search:
                    return NormalizationResult(
                        raw_extracted_action=raw_extracted_action,
                        normalized_action=f"search[{query_inner}]",
                        action_name="search",
                        action_arg=query_inner,
                        valid_against_page=False,
                        harness_intervention="none",
                        reason="search_bar_unavailable",
                    )
                return NormalizationResult(
                    raw_extracted_action=raw_extracted_action,
                    normalized_action=f"search[{query_inner}]",
                    action_name="search",
                    action_arg=query_inner,
                    valid_against_page=True,
                    harness_intervention="normalized_trailing_text",
                    reason="stripped_trailing_text_search",
                    changed=True,
                )

    # 4. Full-width Chinese brackets:
    #    Case 4a: `click【护眼推荐】配1.67...` -> option itself starts with `【...】`, model omitted outer `[` `]`.
    #    Case 4b: `click【buy now】` -> model typed `【】` instead of `[]`.
    #    Conservative rule: check both candidates; if BOTH exist in clickables -> refuse as ambiguous!
    if stripped_outer.lower().startswith("click【"):
        first_line = stripped_outer.splitlines()[0].strip()
        rest_full = first_line[5:].strip()  # keeps leading `【`
        candidates: list[tuple[str, str]] = []

        # Candidate 4a: full string starting with `【` (or stripping stray trailing `]`)
        cand_a_raw = rest_full[:-1].strip() if rest_full.endswith("]") else rest_full
        val_a, kind_a = _match_clickable_exact_or_ws(cand_a_raw, clickables, clickable_by_lower)
        if val_a is not None:
            candidates.append((val_a, f"missing_outer_brackets:{kind_a}"))

        # Candidate 4b: unwrapped `【...】` when entire expression is `click【xxx】`
        if rest_full.startswith("【") and rest_full.endswith("】"):
            cand_b_raw = rest_full[1:-1].strip()
            val_b, kind_b = _match_clickable_exact_or_ws(cand_b_raw, clickables, clickable_by_lower)
            if val_b is not None and val_b != val_a:
                candidates.append((val_b, f"fullwidth_for_ascii_brackets:{kind_b}"))

        if len(candidates) == 1:
            matched_val, reason_detail = candidates[0]
            norm_act = f"click[{matched_val}]"
            v2_needed = _upstream_v1_breaks(norm_act, "click", matched_val.lower())
            return NormalizationResult(
                raw_extracted_action=raw_extracted_action,
                normalized_action=norm_act,
                action_name="click",
                action_arg=matched_val,
                valid_against_page=True,
                harness_intervention="normalized_fullwidth_bracket",
                reason=reason_detail,
                changed=True,
                requires_v2_server_parser=v2_needed,
            )
        if len(candidates) > 1:
            return NormalizationResult(
                raw_extracted_action=raw_extracted_action,
                normalized_action=None,
                action_name="click",
                action_arg=rest_full,
                valid_against_page=False,
                harness_intervention="none",
                reason="ambiguous_fullwidth_bracket_refused",
                ambiguous=True,
            )

    # Full-width search: `search【关键词】`
    m_fw_search = re.match(r"^search【([^【】\n]+)】$", stripped_outer, re.IGNORECASE)
    if m_fw_search:
        query_fw = m_fw_search.group(1).strip()
        if query_fw:
            if not has_search:
                return NormalizationResult(
                    raw_extracted_action=raw_extracted_action,
                    normalized_action=f"search[{query_fw}]",
                    action_name="search",
                    action_arg=query_fw,
                    valid_against_page=False,
                    harness_intervention="none",
                    reason="search_bar_unavailable",
                )
            return NormalizationResult(
                raw_extracted_action=raw_extracted_action,
                normalized_action=f"search[{query_fw}]",
                action_name="search",
                action_arg=query_fw,
                valid_against_page=True,
                harness_intervention="normalized_fullwidth_bracket",
                reason="fullwidth_search_brackets",
                changed=True,
            )

    return NormalizationResult(
        raw_extracted_action=raw_extracted_action,
        normalized_action=None,
        action_name=None,
        action_arg=None,
        valid_against_page=False,
        harness_intervention="none",
        reason="unparseable_malformed",
    )


def classify_raw_action_uniform(
    *,
    raw_response: str,
    raw_extracted_action: str | None,
    available_actions: Mapping[str, Any] | None,
) -> str:
    """Pure read-only, cross-version raw action classifier for V1 and V2 parity.

    Uses ONLY the raw model response, extracted action, and pre-step policy-visible
    `available_actions` (zero GT, zero server execution outcome, zero side effects).
    """
    norm = normalize_action(
        raw_response=raw_response,
        raw_extracted_action=raw_extracted_action,
        available_actions=available_actions,
        enable_normalization=True,
    )
    if norm.valid_against_page:
        if norm.harness_intervention == "none":
            return "valid_exact"
        if norm.harness_intervention == "normalized_v2_bracket_parse":
            return "valid_env_parser_bug_bracket"
        return "model_format_repairable"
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
