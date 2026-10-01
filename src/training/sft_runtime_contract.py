"""Immutable runtime-view contracts for the budgeted single-persona SFT corpus."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


PINNED = {"torch": "2.8.0", "transformers": "4.57.6", "trl": "1.12.0",
          "peft": "0.19.1", "accelerate": "1.15.0", "datasets": "4.8.5"}
MODEL_METADATA_SHA256 = {
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}


DATASET_VERSION = "single_persona_budgeted_v1"
DATASET_SHA256 = "e61bb4515d07da9a1c589454b9bfeefd31c57ed306675ac809998c1040e6646c"
DATASET_COUNT = 2659
SANITIZER_VERSION = "persona-policy-sanitizer-v1"
PREPROCESSING_IDENTITY = "visible-messages-qwen-offsets-assistant-eos-v2"
EFFECTIVE_BATCH = 32
FORMAL_EPOCHS = 4
TOTAL_SUPERVISED_TOKENS = 922052

APPROVED_CANDIDATES: dict[int, dict[str, Any]] = {
    32768: {
        "label": "32k",
        "view_sha256": None,
        "selection_sha256": "3e68e4aad2ebd1c7a0f236c3d19d6a390792cbf3a34d8059740eb12d8544af72",
        "eligible_count": DATASET_COUNT,
        "excluded_count": 0,
        "max_model_input_tokens": 29430,
        "retained_supervised_tokens": TOTAL_SUPERVISED_TOKENS,
        "phase_a_accepted_id": "b5a98c22ba2448e1917e8a391fd695c3",
        "phase_a_task_id": "855105325191",
        "phase_a_supervised_tokens": 2496,
        "full_corpus": True,
    },
    16384: {
        "label": "16k",
        "view_sha256": "5468866a083bef513cd038c5c5d9b375a0ceb89e6061b823aba9507014f97d66",
        "selection_sha256": "293220f1258a514c332beac95bef5067c6c96d487ce6d5384a86626c16fe30ee",
        "eligible_count": 2643,
        "excluded_count": 16,
        "max_model_input_tokens": 16033,
        "retained_supervised_tokens": 898684,
        "phase_a_accepted_id": "a486aa30215646b2a1e8a285546e82a4",
        "phase_a_task_id": "844944976741",
        "phase_a_supervised_tokens": 1486,
    },
    12288: {
        "label": "12k",
        "view_sha256": "ebe2e77c7ab90d38bf5180c031135fb1f5a86e72da5bb090ce9ac9c64cad721e",
        "selection_sha256": "dfe216673dfebf3f210ab22af19f1dbd5e56d3ce53395363c01f14566ae35dae",
        "eligible_count": 2629,
        "excluded_count": 30,
        "max_model_input_tokens": 12282,
        "retained_supervised_tokens": 884768,
        "phase_a_accepted_id": "5a35ef7b07964d8393752db5b0228b88",
        "phase_a_task_id": "706896252104",
        "phase_a_supervised_tokens": 1026,
    },
}
def canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def formal_total_updates(eligible_count: int, effective_batch: int = EFFECTIVE_BATCH,
                         epochs: int = FORMAL_EPOCHS) -> int:
    """HF epoch semantics: ceil(microbatches / grad-accumulation) per epoch."""
    if min(eligible_count, effective_batch, epochs) <= 0:
        raise ValueError("formal update inputs must be positive")
    return math.ceil(eligible_count / effective_batch) * epochs


def candidate_for_cap(context_cap: int) -> dict[str, Any]:
    try:
        value = APPROVED_CANDIDATES[context_cap]
    except KeyError as exc:
        raise ValueError("UNAPPROVED_CONTEXT_CAP") from exc
    return {**value, "context_cap": context_cap,
            "formal_total_updates": formal_total_updates(value["eligible_count"])}


def _validated_canonical_payload(payload: Mapping[str, Any], hash_key: str,
                                 expected_hash: str | None = None) -> dict[str, Any]:
    body = dict(payload)
    actual = body.pop(hash_key, None)
    if not isinstance(actual, str) or canonical_hash(body) != actual:
        raise ValueError(f"{hash_key.upper()}_MISMATCH")
    if expected_hash is not None and actual != expected_hash:
        raise ValueError(f"{hash_key.upper()}_MISMATCH")
    return body


def validate_view_payload(payload: Mapping[str, Any], context_cap: int,
                          expected_hash: str | None = None) -> dict[str, Any]:
    candidate = candidate_for_cap(context_cap)
    if candidate.get("full_corpus"):
        raise ValueError("FULL_32K_USES_ORIGINAL_SELECTION_NOT_RUNTIME_VIEW")
    body = _validated_canonical_payload(payload, "view_sha256", expected_hash)
    identity = (
        body.get("parent_dataset_version"), body.get("parent_dataset_sha256"),
        body.get("parent_frozen_count"), body.get("persona_sanitizer_version"),
        body.get("context_cap"), body.get("eligibility_metric"),
        body.get("exclusion_policy"), body.get("trajectory_truncation"),
        body.get("eligible_count"), body.get("excluded_count"),
        body.get("max_model_input_tokens"), body.get("formal_total_updates"),
    )
    expected = (
        DATASET_VERSION, DATASET_SHA256, DATASET_COUNT, SANITIZER_VERSION,
        context_cap, "model_input_tokens", "whole_example", False,
        candidate["eligible_count"], candidate["excluded_count"],
        candidate["max_model_input_tokens"], candidate["formal_total_updates"],
    )
    if identity != expected:
        raise ValueError("SFT_VIEW_IDENTITY_MISMATCH")
    accounting = body.get("supervised_token_accounting")
    if not isinstance(accounting, Mapping) or (
            accounting.get("parent_total"), accounting.get("retained")) != (
                TOTAL_SUPERVISED_TOKENS, candidate["retained_supervised_tokens"]):
        raise ValueError("SFT_VIEW_SUPERVISED_TOKEN_ACCOUNTING_MISMATCH")
    if body.get("candidate_status") != "pending_gpu_admission":
        raise ValueError("SFT_VIEW_CANDIDATE_STATUS_MISMATCH")
    eligible = body.get("eligible_examples")
    excluded = body.get("excluded_examples")
    if not isinstance(eligible, list) or not isinstance(excluded, list):
        raise ValueError("SFT_VIEW_EXAMPLES_MISSING")
    if len(eligible) != candidate["eligible_count"] or len(excluded) != candidate["excluded_count"]:
        raise ValueError("SFT_VIEW_COUNT_MISMATCH")
    if any(int(row["model_input_tokens"]) > context_cap for row in eligible):
        raise ValueError("SFT_VIEW_INELIGIBLE_EXAMPLE")
    if any(int(row["model_input_tokens"]) <= context_cap for row in excluded):
        raise ValueError("SFT_VIEW_EXCLUSION_MISMATCH")
    return body


def validate_selection_payload(payload: Mapping[str, Any], context_cap: int,
                               view_sha256: str, expected_hash: str | None = None) -> dict[str, Any]:
    candidate = candidate_for_cap(context_cap)
    body = _validated_canonical_payload(payload, "selection_sha256", expected_hash)
    if candidate.get("full_corpus"):
        identity = (body.get("dataset_version"), body.get("scenario"),
                    body.get("persona_sanitizer_version"), body.get("count"))
        if identity != (DATASET_VERSION, "single_persona", SANITIZER_VERSION, 32):
            raise ValueError("ADMISSION_SELECTION_IDENTITY_MISMATCH")
    elif (body.get("dataset_version"), body.get("parent_dataset_sha256"),
          body.get("persona_sanitizer_version"), body.get("context_cap"),
          body.get("view_sha256"), body.get("eligibility_metric"), body.get("count")) != (
              DATASET_VERSION, DATASET_SHA256, SANITIZER_VERSION, context_cap,
              view_sha256, "model_input_tokens", 32):
        raise ValueError("ADMISSION_SELECTION_IDENTITY_MISMATCH")
    rows = body.get("examples")
    if not isinstance(rows, list) or len(rows) != 32 or len({r["accepted_id"] for r in rows}) != 32:
        raise ValueError("ADMISSION_SELECTION_COUNT_MISMATCH")
    longest = [row for row in rows if "longest" in row.get("selection_roles", [])]
    if len(longest) != 1 or longest[0].get("accepted_id") != candidate["phase_a_accepted_id"]:
        raise ValueError("ADMISSION_PHASE_A_IDENTITY_MISMATCH")
    longest_input_tokens = longest[0].get(
        "model_input_tokens", candidate["max_model_input_tokens"]
        if candidate.get("full_corpus") else longest[0].get("total_tokens", -1))
    if (int(longest_input_tokens), int(longest[0].get("supervised_tokens", -1))) != (
            candidate["max_model_input_tokens"], candidate["phase_a_supervised_tokens"]):
        raise ValueError("ADMISSION_PHASE_A_LENGTH_MISMATCH")
    if not candidate.get("full_corpus") and any(int(row["model_input_tokens"]) > context_cap for row in rows):
        raise ValueError("ADMISSION_SELECTION_EXCEEDS_CONTEXT_CAP")
    return body


def load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("expected JSON object")
    return value
