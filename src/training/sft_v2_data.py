"""Phase II Stage A2.4 / A3.0: Fail-Closed SFT-V2 Master Pool, Selection Manifest Projection,
Turn-Masked SFT & Template Contract.

Strictly isolated from Phase I frozen `src/training/sft_data.py`.

Stage A3.0 fail-closed hardening (WP-A3.0-4):
  1. Strict `turn_loss_mask` type & length checking: ONLY Python `bool` accepted (rejects
     `"false"`, `"true"`, `0`, `1`, `None`).
  2. Mandatory `turn_records` completeness & 4-tier text fidelity: missing, empty, or
     wrong-length `turn_records` fail closed (never silently skipped!).
  3. Explicit provenance without silent defaults: `source_lineage_id`, `task_id`, `scenario`,
     `sample_type`, `data_origin`, `review_status` must all be explicitly present (never
     silently defaulted).
  4. Strict native vs M1-canonicalized vs revised-Thought consistency:
     - Masked turns MUST match `raw_model_response` verbatim.
     - Unflagged supervised turns MUST match `raw_model_response` verbatim.
     - M1-canonicalized supervised turns MUST match `canonicalize_m1_action_in_response(...)`.
     - Thought-revised supervised turns MUST supply `revised_supervised_content`,
       `revision_reason`, `revision_origin`, `revision_audit_status == "approved"`, and preserve
       the exact executed/normalized trailing Action line.
  5. Preserves `audit_caveats`, `masked_turn_reasons`, and `verification_boundaries` across
     projection so minor-caveat or partial-mask qualifiers are never silently lost.
  6. Enforces `master_pool_sha256` and `governance_registry_sha256` hash bindings on
     `selection_manifest`, conversion-proof governance gate, formal-training approval check,
     duplicate `source_lineage_id` guard, AND same-task multi-sample / α-δ overlap telemetry.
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
ALLOWED_CAVEAT_CATEGORIES = frozenset({
    "style",
    "efficiency",
    "substantive_evidence",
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


class ManifestIntegrityError(ValueError):
    """Raised when selection_manifest hash bindings or formal approval gates fail."""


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
    audit_caveats: tuple[str, ...] = ()
    audit_caveats_structured: tuple[dict[str, Any], ...] = ()
    masked_turn_reasons: dict[str, str] = field(default_factory=dict)
    verification_boundaries: tuple[str, ...] = ()
    conversion_proof: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract_trailing_action(text: str) -> str | None:
    m = ACTION_LINE_RE.search(text.rstrip())
    return m.group(2).strip() if m else None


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


def _require_nonempty_str(record: Mapping[str, Any], key: str, record_id: str) -> str:
    val = record.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"SFT-V2 record '{record_id}' missing required non-empty string field '{key}' (no silent default)")
    return val.strip()


def validate_sft_v2_record(
    record: Mapping[str, Any],
    *,
    strict_provenance: bool = True,
) -> SFTV2Example:
    """Strictly validate a master-pool JSON record and project it into an SFTV2Example (fail-closed)."""
    if not isinstance(record, Mapping):
        raise ValueError("SFT-V2 record must be a mapping")

    record_id = _require_nonempty_str(record, "record_id", "<unknown>")
    source_lineage_id = _require_nonempty_str(record, "source_lineage_id", record_id)
    task_id = _require_nonempty_str(record, "task_id", record_id)
    scenario = _require_nonempty_str(record, "scenario", record_id)
    sample_type = _require_nonempty_str(record, "sample_type", record_id)
    data_origin = _require_nonempty_str(record, "data_origin", record_id)
    review_status = _require_nonempty_str(record, "review_status", record_id)

    if review_status not in ALLOWED_REVIEW_STATUSES:
        raise ValueError(f"Unsupported review_status={review_status!r} for {record_id}")

    # Check consistency between review_status and audit_record (if attached)
    audit_rec = record.get("audit_record")
    if audit_rec is not None:
        if not isinstance(audit_rec, Mapping):
            raise ValueError(f"Record {record_id} audit_record must be a mapping")
        ar_status = audit_rec.get("final_review_status")
        if ar_status is not None and str(ar_status).strip() != review_status:
            raise ValueError(
                f"Record {record_id} review_status={review_status!r} mismatches audit_record.final_review_status={ar_status!r}"
            )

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

    assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if not assistant_indices:
        raise ValueError(f"Record {record_id} has no assistant turns")

    # Strict boolean-only Turn-Mask check (rejects "false", "true", 0, 1, None!)
    raw_mask = record.get("turn_loss_mask")
    if not isinstance(raw_mask, list) or len(raw_mask) != len(assistant_indices):
        raise ValueError(
            f"Record {record_id} turn_loss_mask length {len(raw_mask) if isinstance(raw_mask, list) else None} "
            f"!= assistant turn count {len(assistant_indices)}"
        )
    turn_loss_mask: list[bool] = []
    for k, val in enumerate(raw_mask):
        if type(val) is not bool:
            raise ValueError(
                f"Record {record_id} turn_loss_mask[{k}] must be strictly Python bool, got {type(val).__name__} ({val!r})"
            )
        turn_loss_mask.append(val)

    # Strict mandatory turn_records validation (NEVER silently skip missing or wrong-length turn_records!)
    raw_turn_records = record.get("turn_records")
    if not isinstance(raw_turn_records, list) or len(raw_turn_records) != len(assistant_indices):
        raise ValueError(
            f"Record {record_id} missing or mismatched turn_records: "
            f"got {len(raw_turn_records) if isinstance(raw_turn_records, list) else type(raw_turn_records).__name__}, "
            f"expected {len(assistant_indices)}"
        )

    turn_records: list[dict[str, Any]] = []
    for k, (msg_idx, trec) in enumerate(zip(assistant_indices, raw_turn_records)):
        if not isinstance(trec, Mapping):
            raise ValueError(f"Record {record_id} turn_records[{k}] must be a mapping")
        if trec.get("turn_index") is not None and int(trec["turn_index"]) != k:
            raise ValueError(f"Record {record_id} turn_records[{k}] has mismatched turn_index={trec.get('turn_index')}")
        raw_resp = trec.get("raw_model_response")
        if not isinstance(raw_resp, str) or not raw_resp.strip():
            raise ValueError(f"Record {record_id} turn_records[{k}] missing non-empty raw_model_response")

        msg_content = messages[msg_idx]["content"]
        is_canon = bool(trec.get("action_canonicalized", False))
        is_revised = bool(trec.get("thought_revised", False))

        if not turn_loss_mask[k]:
            # Unsupervised prefix / masked detour turn MUST preserve authentic raw text verbatim!
            if is_canon or is_revised:
                raise ValueError(f"Record {record_id} turn {k} is masked (False) and must not be canonicalized or revised")
            if msg_content != raw_resp:
                raise ValueError(
                    f"Record {record_id} modified masked prefix turn {k}; masked student/detour history must remain verbatim"
                )
        else:
            if is_revised:
                rev_content = trec.get("revised_supervised_content")
                rev_reason = trec.get("revision_reason")
                rev_origin = trec.get("revision_origin")
                rev_audit = trec.get("revision_audit_status")
                if not isinstance(rev_content, str) or not rev_content.strip():
                    raise ValueError(f"Record {record_id} turn {k} thought_revised=True missing revised_supervised_content")
                if not isinstance(rev_reason, str) or not rev_reason.strip():
                    raise ValueError(f"Record {record_id} turn {k} thought_revised=True missing revision_reason")
                if not isinstance(rev_origin, str) or not rev_origin.strip():
                    raise ValueError(f"Record {record_id} turn {k} thought_revised=True missing revision_origin")
                if str(rev_audit or "").strip() != "approved":
                    raise ValueError(
                        f"Record {record_id} turn {k} thought_revised=True requires revision_audit_status='approved', got {rev_audit!r}"
                    )
                if msg_content != rev_content:
                    raise ValueError(
                        f"Record {record_id} turn {k} message content does not match revised_supervised_content"
                    )
                # Revised Thought must NEVER alter the real executed/normalized Action!
                expected_act = str(trec["normalized_action"]).strip() if (is_canon and trec.get("normalized_action")) else extract_trailing_action(raw_resp)
                actual_act = extract_trailing_action(rev_content)
                if expected_act and actual_act != expected_act:
                    raise ValueError(
                        f"Record {record_id} turn {k} thought revision altered Action ({actual_act!r} != {expected_act!r})"
                    )
            elif is_canon:
                if not trec.get("normalized_action"):
                    raise ValueError(f"Record {record_id} turn {k} action_canonicalized=True missing normalized_action")
                expected_canon, _ = canonicalize_m1_action_in_response(raw_resp, str(trec["normalized_action"]))
                if msg_content != expected_canon:
                    raise ValueError(
                        f"Record {record_id} turn {k} flagged action_canonicalized=True but content mismatches normalized_action"
                    )
            else:
                # Unflagged supervised turn MUST match raw_model_response verbatim (prevents silent edits!)
                if msg_content != raw_resp:
                    raise ValueError(
                        f"Record {record_id} turn {k} supervised content diverges from raw_model_response without "
                        "action_canonicalized=True or thought_revised=True provenance"
                    )

        turn_records.append(dict(trec))

    if strict_provenance and review_status in TRAINABLE_REVIEW_STATUSES:
        for req_k in ("source_pool", "harness_version"):
            _require_nonempty_str(record, req_k, record_id)
        if record.get("env_seed") is None or type(record.get("env_seed")) is bool:
            raise ValueError(f"Record {record_id} missing integer env_seed")

    assert_no_evaluator_leakage(messages)

    tags = tuple(str(t) for t in (record.get("capability_tags") or []))
    raw_caveats = record.get("audit_caveats") or (audit_rec.get("audit_caveats") if isinstance(audit_rec, Mapping) else None) or []
    audit_caveats = tuple(str(c) for c in raw_caveats if str(c).strip())
    raw_struct_caveats = (
        record.get("audit_caveats_structured")
        or (audit_rec.get("audit_caveats_structured") if isinstance(audit_rec, Mapping) else None)
        or []
    )
    audit_caveats_structured: list[dict[str, Any]] = []
    if raw_struct_caveats:
        if not isinstance(raw_struct_caveats, list):
            raise ValueError(f"Record {record_id} audit_caveats_structured must be a list")
        for cidx, item in enumerate(raw_struct_caveats):
            if not isinstance(item, Mapping):
                raise ValueError(f"Record {record_id} audit_caveats_structured[{cidx}] must be a mapping")
            cat = str(item.get("category") or "").strip()
            txt = str(item.get("text") or "").strip()
            if cat not in ALLOWED_CAVEAT_CATEGORIES:
                raise ValueError(
                    f"Record {record_id} audit_caveats_structured[{cidx}] unsupported category={cat!r}; "
                    f"allowed={sorted(ALLOWED_CAVEAT_CATEGORIES)}"
                )
            if not txt:
                raise ValueError(f"Record {record_id} audit_caveats_structured[{cidx}] missing non-empty 'text'")
            t_indices_raw = item.get("turn_indices")
            t_indices: list[int] = []
            if t_indices_raw is not None:
                if not isinstance(t_indices_raw, list):
                    raise ValueError(f"Record {record_id} audit_caveats_structured[{cidx}].turn_indices must be a list")
                for ti in t_indices_raw:
                    if type(ti) is bool or not isinstance(ti, int) or ti < 0 or ti >= len(turn_loss_mask):
                        raise ValueError(
                            f"Record {record_id} audit_caveats_structured[{cidx}] invalid turn index {ti!r}"
                        )
                    t_indices.append(ti)
            # Fail-closed substantive factual/evidence gate:
            # A substantive_evidence defect MUST NOT slip into trainable supervision as a minor caveat.
            if cat == "substantive_evidence" and review_status in TRAINABLE_REVIEW_STATUSES:
                if not t_indices or any(turn_loss_mask[ti] for ti in t_indices):
                    raise ValueError(
                        f"Record {record_id} has unresolved substantive_evidence defect in supervised turn(s) "
                        f"(turn_indices={t_indices}); substantive factual/constraint/causal errors cannot be "
                        "admitted merely as minor caveats—mask the affected turn(s) or downgrade to needs_repair"
                    )
            audit_caveats_structured.append({
                "category": cat,
                "text": txt,
                "turn_indices": t_indices,
                "resolved_by_mask": bool(t_indices and all(not turn_loss_mask[ti] for ti in t_indices)),
            })
    raw_mask_reasons = record.get("masked_turn_reasons") or (audit_rec.get("mask_reasons") if isinstance(audit_rec, Mapping) else None) or {}
    masked_turn_reasons = {str(k): str(v) for k, v in raw_mask_reasons.items()} if isinstance(raw_mask_reasons, Mapping) else {}
    raw_bounds = record.get("verification_boundaries") or []
    verification_boundaries = tuple(str(b) for b in raw_bounds if str(b).strip())
    conv_proof = dict(record["conversion_proof"]) if isinstance(record.get("conversion_proof"), Mapping) else None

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
        audit_caveats=audit_caveats,
        audit_caveats_structured=tuple(audit_caveats_structured),
        masked_turn_reasons=masked_turn_reasons,
        verification_boundaries=verification_boundaries,
        conversion_proof=conv_proof,
        metadata={k: v for k, v in record.items() if k not in ("messages", "turn_loss_mask", "turn_records")},
    )


def derive_single_step_view_from_recovery(record: Mapping[str, Any], *, new_record_id: str) -> dict[str, Any]:
    """Derive a valid single-step patch view from a multi-step Teacher recovery record.

    Preserves `source_lineage_id` and `audit_caveats` so manifests can detect and prevent
    unintended double-weighting and never drop review qualifiers.
    """
    ex = validate_sft_v2_record(record, strict_provenance=False)
    first_sup_idx = next((i for i, flag in enumerate(ex.turn_loss_mask) if flag), None)
    if first_sup_idx is None:
        raise ValueError(f"Record {ex.record_id} has no supervised turn to derive single-step view")

    assistant_positions = [i for i, m in enumerate(ex.messages) if m["role"] == "assistant"]
    cutoff_msg_idx = assistant_positions[first_sup_idx]
    sliced_messages = [dict(m) for m in ex.messages[: cutoff_msg_idx + 1]]
    sliced_mask = [False] * first_sup_idx + [True]
    sliced_turns = [dict(t) for t in ex.turn_records[: first_sup_idx + 1]]

    derived = dict(record)
    derived["record_id"] = new_record_id
    derived["source_lineage_id"] = ex.source_lineage_id
    derived["derived_from_record_id"] = ex.record_id
    derived["sample_type"] = "single_step_patch_derived_from_delta"
    derived["messages"] = sliced_messages
    derived["turn_loss_mask"] = sliced_mask
    derived["turn_records"] = sliced_turns
    if ex.audit_caveats:
        derived["audit_caveats"] = list(ex.audit_caveats)
    return derived


def load_sft_v2_selection_view(
    *,
    master_pool_jsonl: str | Path,
    selection_manifest_json: str | Path,
    registry_path: str | Path = DEFAULT_GOVERNANCE_REGISTRY_PATH,
    allow_converted_single: bool = False,
    allow_duplicate_lineage: bool = False,
    require_formal_approval: bool = False,
) -> tuple[list[SFTV2Example], dict[str, Any]]:
    """Load a governed, hash-bound, quality-gated, deduplicated training view from Master Pool + selection_manifest."""
    pool_path = Path(master_pool_jsonl)
    manifest_path = Path(selection_manifest_json)
    actual_pool_sha = sha256_file(pool_path)
    actual_manifest_sha = sha256_file(manifest_path)

    pool_by_id: dict[str, dict[str, Any]] = {}
    with pool_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rid = str(rec.get("record_id") or "").strip()
            if not rid:
                raise ValueError(f"Master pool line {line_no} missing record_id")
            if rid in pool_by_id:
                raise ValueError(f"Duplicate record_id in master pool: {rid}")
            pool_by_id[rid] = rec

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ManifestIntegrityError("selection_manifest must be a JSON object")

    # Hash binding verification (fail-closed if manifest specifies a hash that mismatches disk)
    declared_pool_sha = manifest.get("master_pool_sha256")
    if declared_pool_sha is not None and str(declared_pool_sha).strip() != actual_pool_sha:
        raise ManifestIntegrityError(
            f"MASTER_POOL_SHA256_MISMATCH: manifest declares {declared_pool_sha}, actual file is {actual_pool_sha}"
        )

    declared_reg_sha = manifest.get("governance_registry_sha256")

    if require_formal_approval:
        approval_status = str(manifest.get("approval_status") or "").strip()
        if approval_status != "approved_for_formal_training":
            raise ManifestIntegrityError(
                f"FORMAL_TRAINING_NOT_APPROVED: manifest approval_status={approval_status!r} "
                "(must be 'approved_for_formal_training')"
            )
        for req_mkey in ("data_version", "approved_by", "master_pool_sha256", "governance_registry_sha256"):
            val = manifest.get(req_mkey)
            if not isinstance(val, str) or not val.strip():
                raise ManifestIntegrityError(
                    f"FORMAL_TRAINING_MANIFEST_INCOMPLETE: missing required '{req_mkey}'"
                )

    selected_ids = manifest.get("selected_record_ids")
    if not isinstance(selected_ids, list) or not selected_ids:
        raise ValueError("selection_manifest must contain non-empty 'selected_record_ids'")

    examples: list[SFTV2Example] = []
    seen_records: set[str] = set()
    seen_lineages: set[str] = set()
    conversion_proofs: dict[str, Mapping[str, Any]] = {}

    for rid in selected_ids:
        rid = str(rid)
        if rid in seen_records:
            raise ValueError(f"Duplicate record_id in selection_manifest: {rid}")
        if rid not in pool_by_id:
            raise KeyError(f"Selected record_id '{rid}' not found in master pool")
        seen_records.add(rid)

        ex = validate_sft_v2_record(pool_by_id[rid], strict_provenance=True)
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
        if ex.conversion_proof is not None:
            conversion_proofs[ex.task_id] = ex.conversion_proof
        examples.append(ex)

    gov_report = assert_sft_v2_task_ids_allowed(
        [ex.task_id for ex in examples],
        registry_path=registry_path,
        allow_converted_single=allow_converted_single,
        conversion_proofs=conversion_proofs,
        expected_registry_sha256=(str(declared_reg_sha).strip() if declared_reg_sha else None),
    )

    # Also verify per-record governance_registry_sha256 if present on records
    actual_reg_sha = gov_report["governance_registry_sha256"]
    for ex in examples:
        rec_reg_sha = ex.metadata.get("governance_registry_sha256")
        if rec_reg_sha is not None and str(rec_reg_sha).strip() != actual_reg_sha:
            raise ManifestIntegrityError(
                f"Record '{ex.record_id}' governance_registry_sha256={rec_reg_sha} != registry {actual_reg_sha}"
            )

    gov_report["master_pool_path"] = str(pool_path)
    gov_report["master_pool_sha256"] = actual_pool_sha
    gov_report["master_pool_sha256_bound"] = declared_pool_sha is not None
    gov_report["selection_manifest_path"] = str(manifest_path)
    gov_report["selection_manifest_sha256"] = actual_manifest_sha
    gov_report["manifest_approval_status"] = manifest.get("approval_status", "unapproved_exploratory")
    gov_report["require_formal_approval"] = bool(require_formal_approval)
    return examples, gov_report


def render_qwen3_messages_with_spans(
    messages: Sequence[Mapping[str, str]],
    turn_loss_mask: Sequence[bool],
    *,
    assistant_prefix_mode: str = "empty_think_all_turns",
) -> tuple[str, list[tuple[int, int]], list[dict[str, Any]]]:
    """Render Qwen3 chat text with exact character spans for supervised assistant turns."""
    if assistant_prefix_mode not in ALLOWED_ASSISTANT_PREFIX_MODES:
        raise ValueError(f"Unsupported assistant_prefix_mode={assistant_prefix_mode!r}")

    assistant_count = sum(1 for m in messages if m["role"] == "assistant")
    if len(turn_loss_mask) != assistant_count:
        raise ValueError(f"turn_loss_mask length {len(turn_loss_mask)} != assistant_count {assistant_count}")
    for k, flag in enumerate(turn_loss_mask):
        if type(flag) is not bool:
            raise ValueError(f"turn_loss_mask[{k}] must be bool, got {type(flag).__name__}")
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

    has_revised_turn = any(bool(t.get("thought_revised")) for t in example.turn_records)

    return {
        "record_id": example.record_id,
        "source_lineage_id": example.source_lineage_id,
        "task_id": example.task_id,
        "sample_type": example.sample_type,
        "data_origin": example.data_origin,
        "review_status": example.review_status,
        "audit_caveats": list(example.audit_caveats),
        "audit_caveats_structured": list(example.audit_caveats_structured),
        "has_thought_revision": has_revised_turn,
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

    task_counts = Counter(r["task_id"] for r in tokenized)
    tasks_with_multiple = {tid: cnt for tid, cnt in sorted(task_counts.items()) if cnt > 1}
    lineage_counts = Counter(r["source_lineage_id"] for r in tokenized)
    review_status_counts = Counter(r["review_status"] for r in tokenized)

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

    # Stable projection hash binding tokenized input_ids + labels
    proj_hasher = hashlib.sha256()
    for r in tokenized:
        proj_hasher.update(
            json.dumps({"record_id": r["record_id"], "input_ids": r["input_ids"], "labels": r["labels"]}, separators=(",", ":")).encode("utf-8")
        )

    caveat_cat_counts: Counter[str] = Counter()
    samples_by_caveat_cat: dict[str, set[str]] = {"style": set(), "efficiency": set(), "substantive_evidence": set()}
    for r in tokenized:
        for item in r.get("audit_caveats_structured") or []:
            cat = str(item.get("category") or "")
            if cat:
                caveat_cat_counts[cat] += 1
                samples_by_caveat_cat.setdefault(cat, set()).add(r["record_id"])

    summary = {
        "assistant_prefix_mode": assistant_prefix_mode,
        "max_length": max_length,
        "unique_tasks": len(task_counts),
        "unique_native_lineages": len(lineage_counts),
        "actual_training_samples": len(tokenized),
        "duplicate_task_samples_count": len(tokenized) - len(task_counts),
        "tasks_with_multiple_samples": tasks_with_multiple,
        "full_supervision_samples": int(review_status_counts.get("full_supervision_candidate", 0)),
        "partial_supervision_samples": int(review_status_counts.get("partial_supervision_candidate", 0)),
        "samples_with_audit_caveats": sum(1 for r in tokenized if r["audit_caveats"]),
        "samples_with_thought_revision": sum(1 for r in tokenized if r["has_thought_revision"]),
        "audit_caveats_by_record": {r["record_id"]: r["audit_caveats"] for r in tokenized if r["audit_caveats"]},
        "caveat_counts_by_category": {
            "style": int(caveat_cat_counts.get("style", 0)),
            "efficiency": int(caveat_cat_counts.get("efficiency", 0)),
            "substantive_evidence_resolved_by_mask": int(caveat_cat_counts.get("substantive_evidence", 0)),
        },
        "samples_with_caveat_category": {
            "style": len(samples_by_caveat_cat["style"]),
            "efficiency": len(samples_by_caveat_cat["efficiency"]),
            "substantive_evidence_resolved_by_mask": len(samples_by_caveat_cat["substantive_evidence"]),
        },
        "rejected_over_length_count": len(rejected_over_length),
        "rejected_over_length_samples": rejected_over_length,
        "total_supervised_turns": total_sup_turns,
        "total_supervised_tokens": total_sup_tokens,
        "total_input_tokens": total_input_tokens,
        "input_to_supervised_token_ratio": round(total_input_tokens / max(1, total_sup_tokens), 2),
        "thought_tokens": total_thought,
        "action_tokens": total_action,
        "eos_tokens": total_eos,
        "thought_token_pct": round(100.0 * total_thought / max(1, total_sup_tokens), 2),
        "action_token_pct": round(100.0 * total_action / max(1, total_sup_tokens), 2),
        "eos_token_pct": round(100.0 * total_eos / max(1, total_sup_tokens), 2),
        "projected_view_sha256": proj_hasher.hexdigest(),
        "nominal_weight_disclaimer": (
            "nominal_supervised_token_share_pct reflects direct per-token Loss coefficient share under "
            "TRL global-token-mean normalization, NOT measured parameter gradient norm contribution."
        ),
        "by_sample_type": by_sample_type,
        "by_data_origin": by_origin,
        "by_capability_tag": by_capability,
    }
    return tokenized, summary
