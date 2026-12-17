"""Phase II Stage A2.4: SFT-V2 Master Pool, Selection Manifest Projection, Turn-Masked SFT & Template Contract.

Strictly isolated from Phase I frozen `src/training/sft_data.py`.
Implements:
  1. Stratified Master Pool record validation & provenance tracking (4 text tiers:
     raw_model_response, normalized_action, executed_action + obs_sent, supervised_content).
  2. Multi-view projection from shared native lineage (`derive_views_from_record`) with
     explicit duplicate-lineage guard in `load_sft_v2_selection_view` to prevent unintended
     double-weighting of derived views in the same training manifest.
  3. Phase II governance gate enforcement (`assert_sft_v2_task_ids_allowed`).
  4. Configurable Qwen3 template contract (`assistant_prefix_mode`:
     - `"empty_think_all_turns"` (default): prepends `<think>\n\n</think>\n\n` (masked -100)
       to every assistant turn, matching Stage D `TokenTrace` and inference generation head
       (NOTE: frozen V2.2 `eval_policy.py` strips empty think blocks from historical assistant
       turns, so we do NOT claim 100% token-for-token identity across all three paths).
     - `"no_think"`: Phase I compatible baseline mode for controlled ablations.
  5. Strict Turn-Masked SFT tokenization:
     - Authentic student error prefix turns remain verbatim in `input_ids` with `labels = -100`.
     - Rejects all-masked samples (`sum(turn_loss_mask) == 0`).
     - Rejects over-length samples explicitly (zero silent truncation) with statistics.
     - Verifies exact EOS (`<|im_end|>`) supervision count == supervised turn count and zero
       token-boundary straddling.
  6. Comprehensive view statistics reporting unique tasks, unique native lineages, sample counts,
     supervised turns, supervised tokens, total input tokens, Thought/Action/EOS breakdown, and
     nominal token supervision shares by sample_type, data_origin, and capability_tag.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from data.task_governance import (
    DEFAULT_GOVERNANCE_REGISTRY_PATH,
    assert_sft_v2_task_ids_allowed,
)
from rollout.prompt import assert_no_evaluator_leakage

ALLOWED_ROLES = {"system", "user", "assistant"}
ALLOWED_ASSISTANT_PREFIX_MODES = ("empty_think_all_turns", "no_think", "eval_policy_last_turn_only")
ALLOWED_REVIEW_STATUSES = (
    "full_supervision_candidate",
    "partial_supervision_candidate",
    "needs_repair",
    "diagnostic_only",
    "excluded",
)
TRAINABLE_REVIEW_STATUSES = frozenset({
    "full_supervision_candidate",
    "partial_supervision_candidate",
})
EMPTY_THINK_PREFIX = "<think>\n\n</think>\n\n"
ACTION_LINE_RE = re.compile(r"(Action:\s*)([^\n]+)$")


class OverLengthSampleError(ValueError):
    """Raised explicitly when an SFT-V2 sample exceeds max_length (zero silent truncation)."""

    def __init__(self, record_id: str, token_length: int, max_length: int) -> None:
        super().__init__(f"SFT-V2 sample '{record_id}' length {token_length} exceeds max_length={max_length}")
        self.record_id = record_id
        self.token_length = token_length
        self.max_length = max_length


@dataclass(frozen=True)
class SFTV2Example:
    record_id: str
    source_lineage_id: str
    task_id: str
    scenario: str
    sample_type: str
    data_origin: str
    review_status: str
    capability_tags: tuple[str, ...]
    messages: list[dict[str, str]]
    turn_loss_mask: list[bool]
    turn_records: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def canonicalize_m1_action_in_response(raw_response: str, normalized_action: str) -> tuple[str, bool]:
    """Replace ONLY the trailing Action line with M1 normalized_action when semantically equivalent."""
    text = raw_response.rstrip()
    m = ACTION_LINE_RE.search(text)
    if not m:
        return raw_response, False
    current_act = m.group(2).strip()
    target_act = normalized_action.strip()
    if current_act == target_act:
        return raw_response, False
    replaced = text[: m.start(2)] + target_act
    return replaced, True


def validate_sft_v2_record(record: Mapping[str, Any]) -> SFTV2Example:
    """Validate a master-pool JSON record and project it into an SFTV2Example."""
    record_id = str(record.get("record_id") or "").strip()
    source_lineage_id = str(record.get("source_lineage_id") or record_id).strip()
    task_id = str(record.get("task_id") or "").strip()
    scenario = str(record.get("scenario") or "single_persona").strip()
    sample_type = str(record.get("sample_type") or "").strip()
    data_origin = str(record.get("data_origin") or "").strip()
    review_status = str(record.get("review_status") or "").strip()

    if not record_id or not task_id:
        raise ValueError("SFT-V2 record missing record_id or task_id")
    if review_status not in ALLOWED_REVIEW_STATUSES:
        raise ValueError(f"Unsupported review_status={review_status!r} for {record_id}")

    raw_messages = record.get("messages")
    if not isinstance(raw_messages, list) or len(raw_messages) < 3:
        raise ValueError(f"SFT-V2 record {record_id} must have >=3 messages")

    messages: list[dict[str, str]] = []
    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, Mapping):
            raise ValueError(f"Message {idx} in {record_id} is not a dict")
        role = str(msg.get("role") or "")
        content = msg.get("content")
        if role not in ALLOWED_ROLES or not isinstance(content, str):
            raise ValueError(f"Invalid role/content at message {idx} in {record_id}")
        messages.append({"role": role, "content": content})

    if messages[0]["role"] != "system":
        raise ValueError(f"Record {record_id} must begin with system message")
    for idx, msg in enumerate(messages[1:], 1):
        expected_role = "user" if idx % 2 == 1 else "assistant"
        if msg["role"] != expected_role:
            raise ValueError(f"Record {record_id} breaks alternating user/assistant structure at index {idx}")

    # Trim trailing user observation if present (keep messages ending on last assistant turn for supervision check)
    assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if not assistant_indices:
        raise ValueError(f"Record {record_id} has no assistant turns")

    raw_mask = record.get("turn_loss_mask")
    if not isinstance(raw_mask, list) or len(raw_mask) != len(assistant_indices):
        raise ValueError(
            f"Record {record_id} turn_loss_mask length {len(raw_mask) if isinstance(raw_mask, list) else None} "
            f"!= assistant turn count {len(assistant_indices)}"
        )
    turn_loss_mask = [bool(x) for x in raw_mask]

    # Enforce 4-tier text fidelity on turn_records if provided
    turn_records = list(record.get("turn_records") or [])
    if turn_records and len(turn_records) == len(assistant_indices):
        for k, (msg_idx, trec) in enumerate(zip(assistant_indices, turn_records)):
            raw_resp = trec.get("raw_model_response")
            if not turn_loss_mask[k]:
                # Unsupervised prefix turn MUST keep raw student text verbatim (never rewrite history!)
                if isinstance(raw_resp, str) and messages[msg_idx]["content"] != raw_resp:
                    raise ValueError(
                        f"Record {record_id} modified masked prefix turn {k}; masked student history must remain verbatim"
                    )
            else:
                # Supervised turn: allow optional traceable M1 canonicalization ONLY when flagged
                if trec.get("action_canonicalized") and isinstance(raw_resp, str) and trec.get("normalized_action"):
                    expected_canon, _ = canonicalize_m1_action_in_response(raw_resp, str(trec["normalized_action"]))
                    if messages[msg_idx]["content"] != expected_canon:
                        raise ValueError(
                            f"Record {record_id} turn {k} flagged action_canonicalized=True but content mismatches normalized_action"
                        )

    assert_no_evaluator_leakage(messages)

    tags = tuple(str(t) for t in (record.get("capability_tags") or []))
    return SFTV2Example(
        record_id=record_id,
        source_lineage_id=source_lineage_id,
        task_id=task_id,
        scenario=scenario,
        sample_type=sample_type,
        data_origin=data_origin,
        review_status=review_status,
        capability_tags=tags,
        messages=messages,
        turn_loss_mask=turn_loss_mask,
        turn_records=turn_records,
        metadata={k: v for k, v in record.items() if k not in ("messages", "turn_loss_mask", "turn_records")},
    )


def derive_single_step_view_from_recovery(record: Mapping[str, Any], *, new_record_id: str) -> dict[str, Any]:
    """Derive a valid single-step patch view from a multi-step Teacher recovery record.

    Preserves `source_lineage_id` so manifests can detect and prevent unintended double-weighting.
    """
    ex = validate_sft_v2_record(record)
    first_sup_idx = next((i for i, flag in enumerate(ex.turn_loss_mask) if flag), None)
    if first_sup_idx is None:
        raise ValueError(f"Record {ex.record_id} has no supervised turn to derive single-step view")

    assistant_positions = [i for i, m in enumerate(ex.messages) if m["role"] == "assistant"]
    cutoff_msg_idx = assistant_positions[first_sup_idx]
    sliced_messages = [dict(m) for m in ex.messages[: cutoff_msg_idx + 1]]
    sliced_mask = [False] * first_sup_idx + [True]
    sliced_turns = [dict(t) for t in ex.turn_records[: first_sup_idx + 1]] if ex.turn_records else []

    derived = dict(record)
    derived["record_id"] = new_record_id
    derived["source_lineage_id"] = ex.source_lineage_id
    derived["derived_from_record_id"] = ex.record_id
    derived["sample_type"] = "single_step_patch_derived_from_delta"
    derived["messages"] = sliced_messages
    derived["turn_loss_mask"] = sliced_mask
    if sliced_turns:
        derived["turn_records"] = sliced_turns
    return derived


def load_sft_v2_selection_view(
    *,
    master_pool_jsonl: str | Path,
    selection_manifest_json: str | Path,
    registry_path: str | Path = DEFAULT_GOVERNANCE_REGISTRY_PATH,
    allow_converted_single: bool = False,
    allow_duplicate_lineage: bool = False,
) -> tuple[list[SFTV2Example], dict[str, Any]]:
    """Load a governed, quality-gated, deduplicated training view from Master Pool + selection_manifest."""
    pool_by_id: dict[str, dict[str, Any]] = {}
    with Path(master_pool_jsonl).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rid = str(rec["record_id"])
            if rid in pool_by_id:
                raise ValueError(f"Duplicate record_id in master pool: {rid}")
            pool_by_id[rid] = rec

    manifest = json.loads(Path(selection_manifest_json).read_text(encoding="utf-8"))
    selected_ids = manifest.get("selected_record_ids")
    if not isinstance(selected_ids, list) or not selected_ids:
        raise ValueError("selection_manifest must contain non-empty 'selected_record_ids'")

    examples: list[SFTV2Example] = []
    seen_records: set[str] = set()
    seen_lineages: set[str] = set()

    for rid in selected_ids:
        rid = str(rid)
        if rid in seen_records:
            raise ValueError(f"Duplicate record_id in selection_manifest: {rid}")
        if rid not in pool_by_id:
            raise KeyError(f"Selected record_id '{rid}' not found in master pool")
        seen_records.add(rid)

        ex = validate_sft_v2_record(pool_by_id[rid])
        if ex.review_status not in TRAINABLE_REVIEW_STATUSES:
            raise ValueError(
                f"Record '{rid}' has non-trainable review_status={ex.review_status!r}; "
                "refusing to project unapproved/diagnostic record into training view"
            )
        if not any(ex.turn_loss_mask):
            raise ValueError(f"Record '{rid}' has all-False turn_loss_mask; refusing zero-supervision sample")
        if not allow_duplicate_lineage and ex.source_lineage_id in seen_lineages:
            raise ValueError(
                f"Duplicate source_lineage_id '{ex.source_lineage_id}' detected in selection_manifest "
                f"(record '{rid}'); set allow_duplicate_lineage=True only for deliberate controlled experiments"
            )
        seen_lineages.add(ex.source_lineage_id)
        examples.append(ex)

    gov_report = assert_sft_v2_task_ids_allowed(
        [ex.task_id for ex in examples],
        registry_path=registry_path,
        allow_converted_single=allow_converted_single,
    )
    return examples, gov_report


def render_qwen3_messages_with_spans(
    messages: Sequence[Mapping[str, str]],
    turn_loss_mask: Sequence[bool],
    *,
    assistant_prefix_mode: str = "empty_think_all_turns",
) -> tuple[str, list[tuple[int, int]], list[dict[str, Any]]]:
    """Render Qwen3 chat text with exact character spans for supervised assistant turns.

    Returns:
      - rendered_text (truncated right after the final supervised assistant `<|im_end|>`)
      - supervised_spans: list of (char_lo, char_hi) covering `<content><|im_end|>` for each
        assistant turn where `turn_loss_mask[k] == True`
      - turn_span_details: per-supervised-turn breakdown of Thought / Action / EOS char spans
    """
    if assistant_prefix_mode not in ALLOWED_ASSISTANT_PREFIX_MODES:
        raise ValueError(f"Unsupported assistant_prefix_mode={assistant_prefix_mode!r}")

    assistant_count = sum(1 for m in messages if m["role"] == "assistant")
    if len(turn_loss_mask) != assistant_count:
        raise ValueError(f"turn_loss_mask length {len(turn_loss_mask)} != assistant_count {assistant_count}")
    if not any(turn_loss_mask):
        raise ValueError("SFT-V2 sample has all-masked assistant turns (zero supervision tokens)")

    parts: list[str] = []
    supervised_spans: list[tuple[int, int]] = []
    turn_span_details: list[dict[str, Any]] = []
    offset = 0
    a_idx = 0

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "assistant":
            is_last_assistant = (a_idx == assistant_count - 1)
            if assistant_prefix_mode == "empty_think_all_turns":
                prefix = EMPTY_THINK_PREFIX
            elif assistant_prefix_mode == "eval_policy_last_turn_only":
                prefix = EMPTY_THINK_PREFIX if is_last_assistant else ""
            else:
                prefix = ""
            header = f"<|im_start|>assistant\n{prefix}"
            block = header + content + "<|im_end|>\n"
            content_lo = offset + len(header)
            eos_hi = offset + len(block) - 1  # excludes trailing '\n', includes '<|im_end|>'
            if turn_loss_mask[a_idx]:
                supervised_spans.append((content_lo, eos_hi))
                act_idx = content.rfind("Action:")
                if act_idx != -1:
                    thought_span = (content_lo, content_lo + act_idx)
                    action_span = (content_lo + act_idx, content_lo + len(content))
                else:
                    thought_span = (content_lo, content_lo + len(content))
                    action_span = (content_lo + len(content), content_lo + len(content))
                eos_span = (content_lo + len(content), eos_hi)
                turn_span_details.append({
                    "assistant_turn_idx": a_idx,
                    "content_span": (content_lo, eos_hi),
                    "thought_span": thought_span,
                    "action_span": action_span,
                    "eos_span": eos_span,
                })
            a_idx += 1
        else:
            header = f"<|im_start|>{role}\n"
            block = header + content + "<|im_end|>\n"
        parts.append(block)
        offset += len(block)

    full_rendered = "".join(parts)
    # Trim sequence right after the last supervised assistant EOS so trailing unsupervised
    # observations or trailing masked turns do not waste compute.
    rendered = full_rendered[: supervised_spans[-1][1]]
    return rendered, supervised_spans, turn_span_details


def tokenize_sft_v2_example(
    tokenizer: Any,
    example: SFTV2Example,
    *,
    assistant_prefix_mode: str = "empty_think_all_turns",
    max_length: int = 32768,
    verify_native_no_think_parity: bool = True,
) -> dict[str, Any]:
    """Tokenize an SFTV2Example with exact Turn-Masked labels, EOS check, and Thought/Action stats."""
    rendered, supervised_spans, turn_details = render_qwen3_messages_with_spans(
        example.messages,
        example.turn_loss_mask,
        assistant_prefix_mode=assistant_prefix_mode,
    )

    if verify_native_no_think_parity and assistant_prefix_mode == "no_think" and hasattr(tokenizer, "apply_chat_template"):
        # Note: Qwen3's Jinja template injects `<think>\n\n</think>\n\n` ONLY on assistant turns
        # after the last user turn; appending a sentinel user turn matches Phase I `sft_data.py` behavior.
        msgs_for_native = list(example.messages)
        if msgs_for_native[-1]["role"] == "assistant":
            msgs_for_native.append({"role": "user", "content": ""})
        native_full = tokenizer.apply_chat_template(
            msgs_for_native, tokenize=False, add_generation_prompt=False
        )
        if not native_full.startswith(rendered):
            raise ValueError(f"Qwen native template diverged from renderer on {example.record_id}")
    elif verify_native_no_think_parity and assistant_prefix_mode == "eval_policy_last_turn_only" and hasattr(tokenizer, "apply_chat_template"):
        if example.messages[-1]["role"] == "assistant":
            native_full = tokenizer.apply_chat_template(
                list(example.messages), tokenize=False, add_generation_prompt=False
            )
            if not native_full.startswith(rendered):
                raise ValueError(f"Qwen native last-turn template diverged from renderer on {example.record_id}")

    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])

    if len(input_ids) > max_length:
        raise OverLengthSampleError(example.record_id, len(input_ids), max_length)

    labels = [-100] * len(input_ids)
    thought_tokens = 0
    action_tokens = 0
    eos_tokens = 0

    for tok_idx, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        matched_detail = None
        for det in turn_details:
            lo, hi = det["content_span"]
            if lo <= start and end <= hi:
                matched_detail = det
                break
            elif start < hi and end > lo:
                raise ValueError(
                    f"Token {tok_idx} ({start},{end}) straddles supervised span ({lo},{hi}) in {example.record_id}"
                )
        if matched_detail is not None:
            labels[tok_idx] = input_ids[tok_idx]
            t_lo, t_hi = matched_detail["thought_span"]
            a_lo, a_hi = matched_detail["action_span"]
            e_lo, e_hi = matched_detail["eos_span"]
            if e_lo <= start and end <= e_hi:
                eos_tokens += 1
            elif a_lo <= start and end <= a_hi:
                action_tokens += 1
            elif t_lo <= start and end <= t_hi:
                thought_tokens += 1
            else:
                # Token straddles Thought/Action boundary (e.g. '\nAction'); count toward action
                action_tokens += 1

    supervised_token_count = sum(1 for x in labels if x != -100)
    if supervised_token_count == 0:
        raise ValueError(f"SFT-V2 sample {example.record_id} produced 0 supervised tokens")

    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos_id is not None and eos_id >= 0:
        supervised_eos_count = sum(1 for x in labels if x == eos_id)
        if supervised_eos_count != len(supervised_spans):
            raise ValueError(
                f"EOS supervision count mismatch on {example.record_id}: "
                f"found {supervised_eos_count}, expected {len(supervised_spans)}"
            )

    return {
        "record_id": example.record_id,
        "source_lineage_id": example.source_lineage_id,
        "task_id": example.task_id,
        "sample_type": example.sample_type,
        "data_origin": example.data_origin,
        "capability_tags": list(example.capability_tags),
        "assistant_prefix_mode": assistant_prefix_mode,
        "input_ids": input_ids,
        "labels": labels,
        "stats": {
            "total_input_tokens": len(input_ids),
            "supervised_turns": len(supervised_spans),
            "total_assistant_turns": len(example.turn_loss_mask),
            "masked_prefix_turns": sum(1 for f in example.turn_loss_mask if not f),
            "supervised_tokens": supervised_token_count,
            "thought_tokens": thought_tokens,
            "action_tokens": action_tokens,
            "eos_tokens": eos_tokens,
        },
    }


def build_tokenized_view_and_stats(
    tokenizer: Any,
    examples: Sequence[SFTV2Example],
    *,
    assistant_prefix_mode: str = "empty_think_all_turns",
    max_length: int = 32768,
    fail_on_over_length: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Tokenize all examples in a view, explicitly rejecting over-length samples and reporting full statistics."""
    tokenized: list[dict[str, Any]] = []
    rejected_over_length: list[dict[str, Any]] = []

    for ex in examples:
        try:
            row = tokenize_sft_v2_example(
                tokenizer,
                ex,
                assistant_prefix_mode=assistant_prefix_mode,
                max_length=max_length,
            )
            tokenized.append(row)
        except OverLengthSampleError as exc:
            if fail_on_over_length:
                raise
            rejected_over_length.append({
                "record_id": exc.record_id,
                "task_id": ex.task_id,
                "token_length": exc.token_length,
                "max_length": exc.max_length,
            })

    total_sup_tokens = sum(r["stats"]["supervised_tokens"] for r in tokenized)
    total_input_tokens = sum(r["stats"]["total_input_tokens"] for r in tokenized)
    total_sup_turns = sum(r["stats"]["supervised_turns"] for r in tokenized)
    total_thought = sum(r["stats"]["thought_tokens"] for r in tokenized)
    total_action = sum(r["stats"]["action_tokens"] for r in tokenized)
    total_eos = sum(r["stats"]["eos_tokens"] for r in tokenized)

    by_sample_type: dict[str, dict[str, Any]] = {}
    by_origin: dict[str, dict[str, Any]] = {}
    by_capability: dict[str, dict[str, Any]] = {}

    for r in tokenized:
        st = r["sample_type"]
        org = r["data_origin"]
        sup_t = r["stats"]["supervised_tokens"]
        sup_turns = r["stats"]["supervised_turns"]
        for bucket, key in ((by_sample_type, st), (by_origin, org)):
            cur = bucket.setdefault(key, {"samples": 0, "supervised_turns": 0, "supervised_tokens": 0})
            cur["samples"] += 1
            cur["supervised_turns"] += sup_turns
            cur["supervised_tokens"] += sup_t
        for tag in r["capability_tags"]:
            cur = by_capability.setdefault(tag, {"samples": 0, "supervised_turns": 0, "supervised_tokens": 0})
            cur["samples"] += 1
            cur["supervised_turns"] += sup_turns
            cur["supervised_tokens"] += sup_t

    for bucket in (by_sample_type, by_origin, by_capability):
        for cur in bucket.values():
            cur["sample_share_pct"] = round(100.0 * cur["samples"] / max(1, len(tokenized)), 2)
            cur["nominal_supervised_token_share_pct"] = round(
                100.0 * cur["supervised_tokens"] / max(1, total_sup_tokens), 2
            )

    summary = {
        "assistant_prefix_mode": assistant_prefix_mode,
        "max_length": max_length,
        "unique_tasks": len(set(r["task_id"] for r in tokenized)),
        "unique_native_lineages": len(set(r["source_lineage_id"] for r in tokenized)),
        "actual_training_samples": len(tokenized),
        "rejected_over_length_count": len(rejected_over_length),
        "rejected_over_length_samples": rejected_over_length,
        "total_supervised_turns": total_sup_turns,
        "total_supervised_tokens": total_sup_tokens,
        "total_input_tokens": total_input_tokens,
        "thought_tokens": total_thought,
        "action_tokens": total_action,
        "eos_tokens": total_eos,
        "thought_token_pct": round(100.0 * total_thought / max(1, total_sup_tokens), 2),
        "action_token_pct": round(100.0 * total_action / max(1, total_sup_tokens), 2),
        "eos_token_pct": round(100.0 * total_eos / max(1, total_sup_tokens), 2),
        "nominal_weight_disclaimer": (
            "nominal_supervised_token_share_pct reflects direct per-token Loss coefficient share under "
            "TRL global-token-mean normalization, NOT measured parameter gradient norm contribution."
        ),
        "by_sample_type": by_sample_type,
        "by_data_origin": by_origin,
        "by_capability_tag": by_capability,
    }
    return tokenized, summary
