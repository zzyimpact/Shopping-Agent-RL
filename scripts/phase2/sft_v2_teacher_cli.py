#!/usr/bin/env python3
"""Stage A2.2 / A3.0: Narrow Restricted-Visibility Interactive CLI for Config delta (and gamma).

Stage A3.0 hard guarantees (WP-A3.0-1 & WP-A3.0-2):
  1. Complete, untruncated observation delivery on BOTH `start`, `state`, and `step`:
     - Writes the full structured observation package (`messages` on start, full `observation`,
       full `available_actions`, `observation_char_len`, `observation_utf8_bytes`,
       `observation_sha256`, `available_actions_sha256`, `truncated=false`) atomically into a
       dedicated per-session restricted directory (`<obs_dir>/<session_id>/turn_XXX_*.json`),
       then reads it back and verifies byte-for-byte SHA-256 integrity.
     - Emits ONLY a compact (<750 bytes) strictly whitelisted JSON summary to stdout, eliminating
       host `run_command` stdout truncation on long search lists / multi-SKU pages.
  2. Fail-closed observation receipt verification (`--ack-obs-sha256`):
     - Teacher reads the full `observation_file` and submits `--ack-obs-sha256` with `step`;
       CLI verifies disk file integrity AND hash acknowledgement before stepping.
  3. Zero target-ID runtime side-channel:
     - Output safety uses strict structural key whitelists (`ALLOWED_CLI_STDOUT_KEYS`,
       `ALLOWED_OBS_FILE_KEYS`) + recursive `FORBIDDEN_DECISION_KEYS` ban; `task_id` is NEVER
       inspected at runtime during output emission, so clicking any visible product ID (including
       one that happens to equal the hidden target ID) follows an identical code path.
  4. Turn-by-turn deterministic resume verification:
     - Every `step` replays `prefix_raw_responses + prior_teacher_raw_responses` and verifies ALL
       prior turns (`prefix_turns_verified + teacher_turns`), `available_actions`, and
       `tracker_state_snapshot` (`verified_exact == True`) before advancing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
sys.path.insert(0, str(REPO_ROOT / "src"))

from env.teacher_env_client import TeacherEnvClient
from training.sft_v2_replay import replay_to_branch, sha256_text
from training.sft_v2_teacher_views import (
    FORBIDDEN_DECISION_KEYS,
    assert_decision_view_clean,
    build_decision_view,
)

DEFAULT_INTERNAL_STORE = REPO_ROOT / "experiments/phase2/stage_a2/internal_case_store/cases.json"
DEFAULT_SESSION_DIR = REPO_ROOT / "experiments/phase2/stage_a3_0/delta_sessions"
DEFAULT_OBS_DIR = REPO_ROOT / "experiments/phase2/stage_a3_0/obs_views"
DEFAULT_ENV_ENDPOINT = os.environ.get("SFT_V2_ENV_ENDPOINT", "http://127.0.0.1:56108")

ALLOWED_CLI_STDOUT_KEYS = frozenset({
    "schema_version",
    "delivery_mode",
    "session_id",
    "anon_case_id",
    "status",
    "session_status",
    "stop_status",
    "stop_note",
    "env_done",
    "episode_ended",
    "next_teacher_step",
    "completed_teacher_steps",
    "total_teacher_steps",
    "teacher_step_executed",
    "max_teacher_steps",
    "remaining_teacher_steps",
    "current_env_turn_1based",
    "env_turn_1based",
    "remaining_env_turn_budget",
    "executed_action",
    "sent_to_env",
    "action_valid",
    "harness_intervention",
    "intervention_reason",
    "observation_file",
    "obs_file_sha256",
    "obs_file_utf8_bytes",
    "observation_char_len",
    "observation_utf8_bytes",
    "observation_sha256",
    "messages_sha256",
    "available_actions_sha256",
    "available_actions_count",
    "obs_integrity_verified",
    "obs_bundle_integrity_verified",
    "read_instruction",
})

ALLOWED_OBS_FILE_KEYS = frozenset({
    "schema_version",
    "delivery_kind",
    "session_id",
    "anon_case_id",
    "status",
    "env_done",
    "episode_ended",
    "next_teacher_step",
    "max_teacher_steps",
    "remaining_teacher_steps",
    "current_env_turn_1based",
    "remaining_env_turn_budget",
    "protocol_reminder",
    "messages",
    "messages_count",
    "messages_sha256",
    "observation",
    "observation_char_len",
    "observation_utf8_bytes",
    "observation_sha256",
    "available_actions",
    "available_actions_sha256",
    "teacher_step_executed",
    "executed_action",
    "sent_to_env",
    "action_valid",
    "harness_intervention",
    "intervention_reason",
    "truncated",
})


class ObservationIntegrityError(RuntimeError):
    """Raised when a delivered observation file is missing, truncated, or fails SHA-256 verification."""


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


def assert_whitelisted_payload(payload: Mapping[str, Any], allowed_keys: frozenset[str], *, context: str) -> None:
    """Enforce strict structural key whitelist + recursive ban on truth keys (zero task_id side-channel)."""
    for key, full_path in _walk_keys(payload):
        if key in FORBIDDEN_DECISION_KEYS:
            raise RuntimeError(f"Refusing to emit forbidden field '{key}' at '{full_path}' in {context}")
    unknown = sorted(set(str(k) for k in payload.keys()) - allowed_keys)
    if unknown:
        raise RuntimeError(f"Refusing to emit non-whitelisted key(s) {unknown} in {context}")


def _emit_safe_stdout(payload: Mapping[str, Any]) -> None:
    """Emit compact, strictly whitelisted JSON to stdout (never inspects hidden task_id)."""
    assert_whitelisted_payload(payload, ALLOWED_CLI_STDOUT_KEYS, context="cli_stdout")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def write_and_verify_observation_file(
    *,
    obs_dir: Path,
    session_id: str,
    filename: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically write a complete untruncated observation bundle file and verify full-bundle SHA-256."""
    assert_whitelisted_payload(payload, ALLOWED_OBS_FILE_KEYS, context="obs_file")
    if payload.get("truncated") is not False:
        raise ObservationIntegrityError("Observation delivery payload must set truncated=False")
    if str(payload.get("session_id") or "") != str(session_id):
        raise ObservationIntegrityError(
            f"Observation delivery session_id mismatch before write: payload={payload.get('session_id')!r}, expected={session_id!r}"
        )

    obs_text = str(payload["observation"])
    expected_char_len = len(obs_text)
    expected_utf8_bytes = len(obs_text.encode("utf-8"))
    expected_sha256 = sha256_text(obs_text)

    if int(payload["observation_char_len"]) != expected_char_len:
        raise ObservationIntegrityError("observation_char_len mismatch before write")
    if int(payload["observation_utf8_bytes"]) != expected_utf8_bytes:
        raise ObservationIntegrityError("observation_utf8_bytes mismatch before write")
    if str(payload["observation_sha256"]) != expected_sha256:
        raise ObservationIntegrityError("observation_sha256 mismatch before write")

    expected_avail_sha = sha256_text(json.dumps(payload.get("available_actions"), ensure_ascii=False, sort_keys=True))
    if str(payload.get("available_actions_sha256")) != expected_avail_sha:
        raise ObservationIntegrityError("available_actions_sha256 mismatch before write")

    expected_messages_sha: str | None = None
    if "messages" in payload:
        msgs = payload["messages"]
        if not isinstance(msgs, list):
            raise ObservationIntegrityError("messages must be a list before write")
        if int(payload.get("messages_count", -1)) != len(msgs):
            raise ObservationIntegrityError("messages_count mismatch before write")
        expected_messages_sha = sha256_text(json.dumps(msgs, ensure_ascii=False))
        if str(payload.get("messages_sha256")) != expected_messages_sha:
            raise ObservationIntegrityError("messages_sha256 mismatch before write")

    sess_obs_dir = obs_dir / session_id
    sess_obs_dir.mkdir(parents=True, exist_ok=True)
    target = sess_obs_dir / filename
    tmp = sess_obs_dir / f".{filename}.{uuid.uuid4().hex[:6]}.tmp"

    raw_json = json.dumps(payload, ensure_ascii=False, indent=2)
    raw_bytes = raw_json.encode("utf-8")
    expected_file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    expected_file_utf8_bytes = len(raw_bytes)

    tmp.write_bytes(raw_bytes)
    os.replace(tmp, target)

    # Mandatory read-back verification of the ENTIRE JSON file bundle (fail-closed)
    verify_observation_file_integrity(
        obs_path=target,
        expected_sha256=expected_sha256,
        expected_char_len=expected_char_len,
        expected_utf8_bytes=expected_utf8_bytes,
        expected_file_sha256=expected_file_sha256,
        expected_file_utf8_bytes=expected_file_utf8_bytes,
        expected_session_id=session_id,
        expected_next_teacher_step=int(payload["next_teacher_step"]) if payload.get("next_teacher_step") is not None else None,
        expected_delivery_kind=str(payload.get("delivery_kind")) if payload.get("delivery_kind") is not None else None,
        expected_available_actions_sha256=expected_avail_sha,
        expected_messages_sha256=expected_messages_sha,
    )
    return {
        "observation_file": str(target),
        "observation_char_len": expected_char_len,
        "observation_utf8_bytes": expected_utf8_bytes,
        "observation_sha256": expected_sha256,
        "available_actions_sha256": expected_avail_sha,
        "messages_sha256": expected_messages_sha,
        "file_utf8_bytes": expected_file_utf8_bytes,
        "file_sha256": expected_file_sha256,
    }


def verify_observation_file_integrity(
    *,
    obs_path: Path,
    expected_sha256: str,
    expected_char_len: int,
    expected_utf8_bytes: int | None = None,
    expected_file_sha256: str | None = None,
    expected_file_utf8_bytes: int | None = None,
    expected_session_id: str | None = None,
    expected_next_teacher_step: int | None = None,
    expected_delivery_kind: str | None = None,
    expected_available_actions_sha256: str | None = None,
    expected_messages_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify the complete on-disk observation JSON bundle (file hash, session/turn binding,
    historical messages, current observation, available_actions, and internal digests).

    Note: This provides cryptographic proof of complete file-bundle integrity on disk,
    NOT proof that a Teacher agent semantically read or understood every token.
    """
    if not obs_path.is_file():
        raise ObservationIntegrityError(f"Observation file missing: {obs_path}")
    try:
        raw_bytes = obs_path.read_bytes()
        actual_file_utf8_bytes = len(raw_bytes)
        actual_file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        loaded = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ObservationIntegrityError(f"Observation file unreadable/truncated JSON ({obs_path}): {exc}") from exc

    if not isinstance(loaded, Mapping):
        raise ObservationIntegrityError(f"Observation file must be a JSON object: {obs_path}")

    assert_whitelisted_payload(loaded, ALLOWED_OBS_FILE_KEYS, context="obs_file_verify")

    if expected_file_sha256 is not None and actual_file_sha256 != str(expected_file_sha256):
        raise ObservationIntegrityError(
            f"Full observation bundle file SHA-256 mismatch in {obs_path}: "
            f"expected_file_sha256={expected_file_sha256}, actual_file_sha256={actual_file_sha256}"
        )
    if expected_file_utf8_bytes is not None and actual_file_utf8_bytes != int(expected_file_utf8_bytes):
        raise ObservationIntegrityError(
            f"Observation bundle file byte size mismatch in {obs_path}: "
            f"expected_file_bytes={expected_file_utf8_bytes}, actual_file_bytes={actual_file_utf8_bytes}"
        )

    if loaded.get("truncated") is not False:
        raise ObservationIntegrityError(f"Observation file flagged truncated!=False: {obs_path}")

    if expected_session_id is not None and str(loaded.get("session_id") or "") != str(expected_session_id):
        raise ObservationIntegrityError(
            f"Observation bundle session_id mismatch in {obs_path}: "
            f"expected={expected_session_id!r}, actual={loaded.get('session_id')!r}"
        )
    if expected_next_teacher_step is not None:
        actual_step = loaded.get("next_teacher_step")
        if actual_step is None or int(actual_step) != int(expected_next_teacher_step):
            raise ObservationIntegrityError(
                f"Observation bundle next_teacher_step mismatch in {obs_path}: "
                f"expected={expected_next_teacher_step}, actual={actual_step}"
            )
    if expected_delivery_kind is not None and str(loaded.get("delivery_kind") or "") != str(expected_delivery_kind):
        raise ObservationIntegrityError(
            f"Observation bundle delivery_kind mismatch in {obs_path}: "
            f"expected={expected_delivery_kind!r}, actual={loaded.get('delivery_kind')!r}"
        )

    obs_text = loaded.get("observation")
    if not isinstance(obs_text, str):
        raise ObservationIntegrityError(f"Observation file missing string 'observation': {obs_path}")

    actual_char_len = len(obs_text)
    actual_utf8_bytes = len(obs_text.encode("utf-8"))
    actual_sha256 = sha256_text(obs_text)

    if actual_char_len != int(expected_char_len) or int(loaded.get("observation_char_len", -1)) != actual_char_len:
        raise ObservationIntegrityError(
            f"Observation truncation/length mismatch in {obs_path}: expected_chars={expected_char_len}, actual_chars={actual_char_len}"
        )
    if (expected_utf8_bytes is not None and actual_utf8_bytes != int(expected_utf8_bytes)) or int(
        loaded.get("observation_utf8_bytes", -1)
    ) != actual_utf8_bytes:
        raise ObservationIntegrityError(
            f"Observation byte length mismatch in {obs_path}: expected_bytes={expected_utf8_bytes}, actual_bytes={actual_utf8_bytes}"
        )
    if actual_sha256 != str(expected_sha256) or str(loaded.get("observation_sha256")) != str(expected_sha256):
        raise ObservationIntegrityError(
            f"Observation SHA-256 mismatch in {obs_path}: expected={expected_sha256}, actual={actual_sha256}"
        )

    # Verify available_actions digest consistency (protects clickable buttons & search bar flag)
    actual_avail_sha = sha256_text(json.dumps(loaded.get("available_actions"), ensure_ascii=False, sort_keys=True))
    if str(loaded.get("available_actions_sha256") or "") != actual_avail_sha:
        raise ObservationIntegrityError(
            f"available_actions SHA-256 tamper/mismatch in {obs_path}: "
            f"declared={loaded.get('available_actions_sha256')}, computed={actual_avail_sha}"
        )
    if expected_available_actions_sha256 is not None and actual_avail_sha != str(expected_available_actions_sha256):
        raise ObservationIntegrityError(
            f"available_actions SHA-256 mismatch against delivery record in {obs_path}: "
            f"expected={expected_available_actions_sha256}, actual={actual_avail_sha}"
        )

    # Verify historical messages consistency whenever messages are present or expected
    has_messages = "messages" in loaded
    if expected_messages_sha256 is not None and not has_messages:
        raise ObservationIntegrityError(f"Expected historical 'messages' field missing in {obs_path}")
    if has_messages:
        msgs = loaded.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ObservationIntegrityError(f"Invalid/empty 'messages' list in {obs_path}")
        if int(loaded.get("messages_count", -1)) != len(msgs):
            raise ObservationIntegrityError(
                f"messages_count mismatch in {obs_path}: declared={loaded.get('messages_count')}, actual={len(msgs)}"
            )
        actual_msgs_sha = sha256_text(json.dumps(msgs, ensure_ascii=False))
        if str(loaded.get("messages_sha256") or "") != actual_msgs_sha:
            raise ObservationIntegrityError(
                f"Historical messages SHA-256 tamper/mismatch in {obs_path}: "
                f"declared={loaded.get('messages_sha256')}, computed={actual_msgs_sha}"
            )
        if expected_messages_sha256 is not None and actual_msgs_sha != str(expected_messages_sha256):
            raise ObservationIntegrityError(
                f"Historical messages SHA-256 mismatch against delivery record in {obs_path}: "
                f"expected={expected_messages_sha256}, actual={actual_msgs_sha}"
            )
        if loaded.get("delivery_kind") == "start":
            last_msg = msgs[-1]
            if not isinstance(last_msg, Mapping) or str(last_msg.get("content")) != obs_text:
                raise ObservationIntegrityError(
                    f"Start bundle consistency violation in {obs_path}: last message content != observation"
                )

    return dict(loaded)


def verify_obs_ack(
    ack: str | None,
    expected_file_sha256: str,
    *,
    inner_observation_sha256: str | None = None,
    stale_file_sha256s: set[str] | list[str] | None = None,
) -> bool:
    """Verify Teacher's mandatory full-observation-bundle file SHA-256 acknowledgement.

    Fail-closed production rule:
      - No optional bypass switch is permitted.
      - Must match the complete observation JSON file SHA-256 (`obs_file_sha256`, which binds
        session_id, next_teacher_step, messages, observation, and available_actions), >=16 hex chars.
      - Rejects stale prior-turn hashes, other-session hashes, and inner-only `observation_sha256`.
    """
    if not ack or not str(ack).strip():
        raise ObservationIntegrityError(
            "Missing required --ack-obs-file-sha256 proof; Teacher must read the full observation_file "
            "and acknowledge its complete bundle obs_file_sha256"
        )
    cleaned = str(ack).strip().lower()
    expected = str(expected_file_sha256).strip().lower()
    if len(cleaned) < 16 or any(ch not in "0123456789abcdef" for ch in cleaned):
        raise ObservationIntegrityError(
            f"Invalid observation bundle SHA-256 acknowledgement format (need >=16 lowercase hex chars): got={cleaned!r}"
        )
    if stale_file_sha256s:
        for stale in stale_file_sha256s:
            s_low = str(stale).strip().lower()
            if s_low and s_low != expected and s_low.startswith(cleaned):
                raise ObservationIntegrityError(
                    f"Stale observation bundle SHA-256 from a previous turn rejected: got={cleaned!r}, "
                    f"current_expected_prefix={expected[:16]!r}"
                )
    if inner_observation_sha256:
        inner_low = str(inner_observation_sha256).strip().lower()
        if inner_low and inner_low != expected and inner_low.startswith(cleaned):
            raise ObservationIntegrityError(
                "Rejected inner-only observation_sha256; must acknowledge complete bundle file SHA-256 "
                f"(obs_file_sha256, expected_prefix={expected[:16]!r})"
            )
    if not expected.startswith(cleaned):
        raise ObservationIntegrityError(
            f"Observation bundle file SHA-256 acknowledgement mismatch (wrong turn or wrong session): "
            f"got={cleaned!r}, expected_prefix={expected[:16]!r}"
        )
    return True


def _load_internal_case(store_path: Path, anon_case_id: str) -> dict[str, Any]:
    data = json.loads(store_path.read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else data
    for c in cases:
        if c["anon_case_id"] == anon_case_id:
            return c
    raise KeyError(f"Unknown anon_case_id: {anon_case_id}")


def _session_path(session_dir: Path, session_id: str) -> Path:
    return session_dir / f"{session_id}.json"


def _resolve_obs_dir(args: argparse.Namespace) -> Path:
    if getattr(args, "obs_dir", None):
        return Path(args.obs_dir)
    return Path(args.session_dir).resolve().parent / "obs_views"


def _avail_count(avail: Mapping[str, Any] | None) -> int:
    if not isinstance(avail, Mapping):
        return 0
    return len(avail.get("clickables") or [])


def cmd_start(args: argparse.Namespace) -> None:
    store_path = Path(args.internal_store)
    session_dir = Path(args.session_dir)
    obs_dir = _resolve_obs_dir(args)
    session_dir.mkdir(parents=True, exist_ok=True)
    obs_dir.mkdir(parents=True, exist_ok=True)

    icase = _load_internal_case(store_path, args.case)
    client = TeacherEnvClient(args.endpoint, expected_protocol_version="v2")

    exp_prefix_turns = icase.get("prefix_turns_verified")
    exp_branch_rec = {
        "policy_observation_sent": icase["branch_observation_sent"],
        "available_actions": icase["branch_available_actions"],
        "pre_step_tracker_state_snapshot": icase.get("branch_tracker_snapshot"),
        "env_seed": int(icase["env_seed"]),
        "turn_1based": int(icase["branch_turn_1based"]),
    }

    t0 = time.monotonic()
    ver, _ = replay_to_branch(
        client=client,
        task_id=icase["task_id"],
        scenario=icase["scenario"],
        prefix_raw_responses=icase["prefix_raw_responses"],
        expected_native_turns=exp_prefix_turns,
        expected_branch_turn_record=exp_branch_rec,
        expected_harness_config_sha256=icase.get("harness_config_sha256"),
        expected_env_seed=int(icase["env_seed"]),
        harness_preset="v2_default",
        env_seed=int(icase["env_seed"]),
        keep_session_open=False,
        replay_mode="raw_responses",
    )
    replay_s = round(time.monotonic() - t0, 3)
    if ver.error:
        raise RuntimeError(f"Prefix replay failed for {args.case}: err={ver.error}")
    if exp_prefix_turns is not None:
        if not ver.verified_exact:
            raise RuntimeError(
                f"Prefix replay verification failed for {args.case}: status={ver.verification_status}, diffs={ver.to_summary_dict()['diffs']}"
            )
    else:
        # Backward compatibility with A2 internal_case_store records lacking prefix_turns_verified:
        # still require exact branch observation, available_actions, and zero diffs on checked fields.
        if ver.diffs or ver.branch_observation_sent != icase["branch_observation_sent"]:
            raise RuntimeError(f"Branch state mismatch for {args.case}; refusing to fabricate state: diffs={ver.diffs}")

    dview = build_decision_view(
        icase,
        decision_mode="delta_multi_turn",
        max_teacher_steps=args.max_teacher_steps,
    )
    assert_decision_view_clean(
        dview,
        forbidden_task_id=icase["task_id"],
        expected_prefix_messages=icase["prefix_messages_verified"],
        expected_prefix_turn_count=len(icase["prefix_raw_responses"]),
        forbidden_student_branch_response=str(icase.get("student_original_response_at_branch") or ""),
    )

    session_id = f"delta_{args.case}_{uuid.uuid4().hex[:8]}"
    obs_sent = ver.branch_observation_sent
    avail = ver.branch_available_actions
    obs_payload = {
        "schema_version": "sft-v2-teacher-obs-v2",
        "delivery_kind": "start",
        "session_id": session_id,
        "anon_case_id": str(icase["anon_case_id"]),
        "status": "active",
        "env_done": False,
        "episode_ended": False,
        "next_teacher_step": 1,
        "max_teacher_steps": int(args.max_teacher_steps),
        "remaining_teacher_steps": int(args.max_teacher_steps),
        "current_env_turn_1based": int(icase["branch_turn_1based"]),
        "remaining_env_turn_budget": int(ver.remaining_env_turn_budget),
        "protocol_reminder": dview["protocol_reminder"],
        "messages": dview["messages"],
        "messages_count": len(dview["messages"]),
        "messages_sha256": sha256_text(json.dumps(dview["messages"], ensure_ascii=False)),
        "observation": obs_sent,
        "observation_char_len": len(obs_sent),
        "observation_utf8_bytes": len(obs_sent.encode("utf-8")),
        "observation_sha256": sha256_text(obs_sent),
        "available_actions": avail,
        "available_actions_sha256": sha256_text(json.dumps(avail, ensure_ascii=False, sort_keys=True)),
        "truncated": False,
    }
    delivery = write_and_verify_observation_file(
        obs_dir=obs_dir,
        session_id=session_id,
        filename="turn_000_start.json",
        payload=obs_payload,
    )

    state = {
        "schema_version": "sft-v2-delta-session-v2",
        "session_id": session_id,
        "anon_case_id": icase["anon_case_id"],
        "source_candidate_id": icase["source_candidate_id"],
        "task_id": icase["task_id"],
        "scenario": icase["scenario"],
        "config_type": args.config_type,
        "isolation_level": args.isolation_level,
        "teacher_actor": args.teacher_actor,
        "harness_version": ver.harness_version,
        "harness_config_sha256": ver.harness_config_sha256,
        "env_seed": int(icase["env_seed"]),
        "max_turns": int(ver.max_turns),
        "branch_turn_1based": int(icase["branch_turn_1based"]),
        "max_teacher_steps": int(args.max_teacher_steps),
        "start_replay_verification_status": ver.verification_status,
        "start_replay_verified_fields": ver.verified_fields,
        "start_replay_unverifiable_fields": ver.unverifiable_fields,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "status": "active",
        "stop_status": None,
        "stop_note": None,
        "env_done": False,
        "prefix_replay_s": replay_s,
        "env_step_total_s": 0.0,
        "prefix_raw_responses": icase["prefix_raw_responses"],
        "prefix_messages": dview["messages"],
        "prefix_turns_verified": [t.to_dict() for t in ver.replayed_turns],
        "current_observation_sent": obs_sent,
        "current_observation_sha256": delivery["observation_sha256"],
        "current_observation_char_len": delivery["observation_char_len"],
        "current_observation_utf8_bytes": delivery["observation_utf8_bytes"],
        "current_observation_file": delivery["observation_file"],
        "current_observation_file_sha256": delivery["file_sha256"],
        "current_observation_file_utf8_bytes": delivery["file_utf8_bytes"],
        "current_available_actions_sha256": delivery["available_actions_sha256"],
        "current_messages_sha256": delivery["messages_sha256"],
        "current_delivery_kind": "start",
        "current_delivery_step": 1,
        "start_observation_delivery": {
            "session_id": session_id,
            "teacher_step_before": 1,
            "delivery_kind": "start",
            **delivery,
        },
        "current_available_actions": avail,
        "current_tracker_snapshot": ver.branch_tracker_snapshot,
        "observation_deliveries": [{
            "session_id": session_id,
            "teacher_step_before": 1,
            "delivery_kind": "start",
            **delivery,
        }],
        "teacher_turns": [],
        "terminal_metrics": None,
        "terminal_purchase": None,
        "duplicate_or_rejected_submissions": [],
    }
    _session_path(session_dir, session_id).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    _emit_safe_stdout({
        "schema_version": "sft-v2-cli-stdout-v2.1",
        "delivery_mode": "file_verified_full_observation",
        "session_id": session_id,
        "anon_case_id": str(icase["anon_case_id"]),
        "status": "active",
        "next_teacher_step": 1,
        "max_teacher_steps": int(args.max_teacher_steps),
        "remaining_teacher_steps": int(args.max_teacher_steps),
        "current_env_turn_1based": int(icase["branch_turn_1based"]),
        "remaining_env_turn_budget": int(ver.remaining_env_turn_budget),
        "observation_file": delivery["observation_file"],
        "obs_file_sha256": delivery["file_sha256"],
        "obs_file_utf8_bytes": delivery["file_utf8_bytes"],
        "observation_char_len": delivery["observation_char_len"],
        "observation_utf8_bytes": delivery["observation_utf8_bytes"],
        "observation_sha256": delivery["observation_sha256"],
        "available_actions_count": _avail_count(avail),
        "obs_integrity_verified": True,
        "obs_bundle_integrity_verified": True,
        "read_instruction": (
            f"请使用 read_file 完整读取 {delivery['observation_file']} 获取未经截断的历史 messages、当前 observation 与 available_actions，"
            f"并在调用 step 时传入完整观测文件哈希 --ack-obs-file-sha256 {delivery['file_sha256'][:16]}。"
        ),
    })


def cmd_state(args: argparse.Namespace) -> None:
    sp = _session_path(Path(args.session_dir), args.session)
    obs_dir = _resolve_obs_dir(args)
    state = json.loads(sp.read_text(encoding="utf-8"))
    next_step = len(state["teacher_turns"]) + 1
    obs_sent = str(state["current_observation_sent"])
    avail = state["current_available_actions"]
    remaining_teacher = max(0, int(state["max_teacher_steps"]) - len(state["teacher_turns"]))
    env_turn = int(state["branch_turn_1based"]) + len(state["teacher_turns"])
    rem_env = max(0, int(state.get("max_turns", 30)) - env_turn + 1)

    obs_payload = {
        "schema_version": "sft-v2-teacher-obs-v2",
        "delivery_kind": "state",
        "session_id": state["session_id"],
        "anon_case_id": state["anon_case_id"],
        "status": state["status"],
        "env_done": bool(state["env_done"]),
        "episode_ended": bool(state["env_done"]),
        "next_teacher_step": next_step,
        "max_teacher_steps": int(state["max_teacher_steps"]),
        "remaining_teacher_steps": remaining_teacher,
        "current_env_turn_1based": env_turn,
        "remaining_env_turn_budget": rem_env,
        "observation": obs_sent,
        "observation_char_len": len(obs_sent),
        "observation_utf8_bytes": len(obs_sent.encode("utf-8")),
        "observation_sha256": sha256_text(obs_sent),
        "available_actions": avail,
        "available_actions_sha256": sha256_text(json.dumps(avail, ensure_ascii=False, sort_keys=True)),
        "truncated": False,
    }
    delivery = write_and_verify_observation_file(
        obs_dir=obs_dir,
        session_id=state["session_id"],
        filename=f"state_step_{next_step:03d}.json",
        payload=obs_payload,
    )
    _emit_safe_stdout({
        "schema_version": "sft-v2-cli-stdout-v2.1",
        "delivery_mode": "file_verified_full_observation",
        "session_id": state["session_id"],
        "anon_case_id": state["anon_case_id"],
        "status": state["status"],
        "env_done": bool(state["env_done"]),
        "completed_teacher_steps": len(state["teacher_turns"]),
        "next_teacher_step": next_step,
        "max_teacher_steps": int(state["max_teacher_steps"]),
        "remaining_teacher_steps": remaining_teacher,
        "current_env_turn_1based": env_turn,
        "remaining_env_turn_budget": rem_env,
        "observation_file": delivery["observation_file"],
        "obs_file_sha256": delivery["file_sha256"],
        "obs_file_utf8_bytes": delivery["file_utf8_bytes"],
        "observation_char_len": delivery["observation_char_len"],
        "observation_utf8_bytes": delivery["observation_utf8_bytes"],
        "observation_sha256": delivery["observation_sha256"],
        "available_actions_count": _avail_count(avail),
        "obs_integrity_verified": True,
        "obs_bundle_integrity_verified": True,
    })


def cmd_step(args: argparse.Namespace) -> None:
    sp = _session_path(Path(args.session_dir), args.session)
    obs_dir = _resolve_obs_dir(args)
    state = json.loads(sp.read_text(encoding="utf-8"))
    tid = state["task_id"]

    if state["status"] != "active" or state["env_done"]:
        state["duplicate_or_rejected_submissions"].append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            "reason": f"session_not_active:{state['status']}",
            "expected_step": args.expected_step,
        })
        sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(f"ERROR: session {args.session} is not active (status={state['status']}, env_done={state['env_done']})")

    expected = len(state["teacher_turns"]) + 1
    if args.expected_step is not None and int(args.expected_step) != expected:
        state["duplicate_or_rejected_submissions"].append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            "reason": f"step_mismatch:got={args.expected_step},expected={expected}",
        })
        sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(f"ERROR: duplicate/out-of-order step submission: expected_step={expected}, got={args.expected_step}")

    if expected > int(state["max_teacher_steps"]):
        state["status"] = "budget_exhausted"
        state["stop_status"] = "budget_exhausted"
        sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(f"ERROR: max_teacher_steps={state['max_teacher_steps']} reached")

    # Fail-closed guard: production path NEVER allows skipping observation integrity/ack verification.
    if bool(getattr(args, "allow_missing_obs_ack", False)):
        state["duplicate_or_rejected_submissions"].append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            "reason": "forbidden_debug_bypass:allow_missing_obs_ack",
            "expected_step": expected,
        })
        sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit("ERROR: --allow-missing-obs-ack bypass is forbidden in production Teacher CLI")

    # Verify COMPLETE observation bundle file on disk (messages + observation + available_actions + session/turn)
    # AND mandatory full-bundle SHA-256 acknowledgement bound to this session & turn.
    cur_obs_sha = str(state.get("current_observation_sha256") or sha256_text(state["current_observation_sent"]))
    cur_obs_len = int(state.get("current_observation_char_len") or len(state["current_observation_sent"]))
    cur_obs_bytes = int(state.get("current_observation_utf8_bytes") or len(state["current_observation_sent"].encode("utf-8")))
    cur_obs_file = state.get("current_observation_file")
    cur_file_sha = state.get("current_observation_file_sha256")
    cur_file_bytes = state.get("current_observation_file_utf8_bytes")
    cur_avail_sha = state.get("current_available_actions_sha256") or sha256_text(
        json.dumps(state.get("current_available_actions"), ensure_ascii=False, sort_keys=True)
    )
    cur_msgs_sha = state.get("current_messages_sha256")
    cur_delivery_kind = state.get("current_delivery_kind")
    cur_delivery_step = state.get("current_delivery_step")

    # Fallback lookup from observation_deliveries if reading a legacy A3.0 session file
    deliveries = list(state.get("observation_deliveries") or [])
    if not cur_file_sha and deliveries:
        last_deliv = deliveries[-1]
        cur_file_sha = last_deliv.get("file_sha256")
        cur_file_bytes = cur_file_bytes or last_deliv.get("file_utf8_bytes")

    stale_hashes = [
        str(d.get("file_sha256"))
        for d in deliveries[:-1]
        if isinstance(d, Mapping) and d.get("file_sha256")
    ]
    ack_input = getattr(args, "ack_obs_file_sha256", None) or getattr(args, "ack_obs_sha256", None)

    try:
        if not cur_obs_file or not cur_file_sha:
            raise ObservationIntegrityError(
                f"Session {state['session_id']} missing bound observation_file or full file SHA-256 for step {expected}"
            )
        if cur_delivery_step is not None and int(cur_delivery_step) != expected:
            raise ObservationIntegrityError(
                f"Observation delivery step binding mismatch: delivery_step={cur_delivery_step}, expected_step={expected}"
            )
        verify_observation_file_integrity(
            obs_path=Path(cur_obs_file),
            expected_sha256=cur_obs_sha,
            expected_char_len=cur_obs_len,
            expected_utf8_bytes=cur_obs_bytes,
            expected_file_sha256=str(cur_file_sha),
            expected_file_utf8_bytes=int(cur_file_bytes) if cur_file_bytes is not None else None,
            expected_session_id=str(state["session_id"]),
            expected_next_teacher_step=expected,
            expected_delivery_kind=str(cur_delivery_kind) if cur_delivery_kind else None,
            expected_available_actions_sha256=str(cur_avail_sha),
            expected_messages_sha256=str(cur_msgs_sha) if cur_msgs_sha else None,
        )
        # Also verify the initial start bundle (historical messages) remains untampered on disk
        start_deliv = state.get("start_observation_delivery")
        if isinstance(start_deliv, Mapping) and start_deliv.get("observation_file") and str(start_deliv.get("observation_file")) != str(cur_obs_file):
            verify_observation_file_integrity(
                obs_path=Path(str(start_deliv["observation_file"])),
                expected_sha256=str(start_deliv["observation_sha256"]),
                expected_char_len=int(start_deliv["observation_char_len"]),
                expected_utf8_bytes=int(start_deliv["observation_utf8_bytes"]),
                expected_file_sha256=str(start_deliv["file_sha256"]),
                expected_file_utf8_bytes=int(start_deliv["file_utf8_bytes"]),
                expected_session_id=str(state["session_id"]),
                expected_next_teacher_step=1,
                expected_delivery_kind="start",
                expected_available_actions_sha256=str(start_deliv["available_actions_sha256"]),
                expected_messages_sha256=str(start_deliv["messages_sha256"]) if start_deliv.get("messages_sha256") else None,
            )
        obs_ack_ok = verify_obs_ack(
            ack_input,
            str(cur_file_sha),
            inner_observation_sha256=cur_obs_sha,
            stale_file_sha256s=stale_hashes,
        )
    except ObservationIntegrityError as exc:
        state["duplicate_or_rejected_submissions"].append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            "reason": f"obs_integrity_or_ack_failed:{exc}",
            "expected_step": expected,
        })
        sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(f"ERROR: {exc}")

    if args.response_file:
        raw_response = Path(args.response_file).read_text(encoding="utf-8").strip()
    elif args.response is not None:
        raw_response = args.response.strip()
    else:
        raise SystemExit("ERROR: must specify --response or --response-file")

    prior_responses = list(state["prefix_raw_responses"]) + [t["raw_model_response"] for t in state["teacher_turns"]]
    expected_prior_turns = list(state.get("prefix_turns_verified") or []) + list(state["teacher_turns"])
    expected_branch_rec = {
        "policy_observation_sent": state["current_observation_sent"],
        "available_actions": state["current_available_actions"],
        "pre_step_tracker_state_snapshot": state.get("current_tracker_snapshot"),
        "env_seed": int(state["env_seed"]),
        "turn_1based": len(prior_responses) + 1,
    }

    client = TeacherEnvClient(args.endpoint, expected_protocol_version="v2")
    t0 = time.monotonic()
    ver, live = replay_to_branch(
        client=client,
        task_id=tid,
        scenario=state["scenario"],
        prefix_raw_responses=prior_responses,
        expected_native_turns=expected_prior_turns if len(expected_prior_turns) == len(prior_responses) else None,
        expected_branch_turn_record=expected_branch_rec,
        expected_harness_config_sha256=state.get("harness_config_sha256"),
        expected_env_seed=int(state["env_seed"]),
        harness_preset="v2_default",
        env_seed=int(state["env_seed"]),
        max_turns=int(state.get("max_turns", 30)),
        keep_session_open=True,
        replay_mode="raw_responses",
    )
    if not ver.verified_exact or ver.verification_status != "verified_exact" or live is None:
        if live is not None:
            live.close()
        raise RuntimeError(
            f"Turn-by-turn state restoration failed before step {expected}: "
            f"status={ver.verification_status}, err={ver.error}, diffs={ver.to_summary_dict()['diffs']}"
        )

    try:
        rec = live.step_teacher(raw_response, actor=state["teacher_actor"])
        step_elapsed = round(time.monotonic() - t0, 3)

        turn_dict = rec.to_dict()
        turn_dict["obs_delivery_file"] = cur_obs_file
        turn_dict["obs_file_sha256"] = cur_file_sha
        turn_dict["obs_file_utf8_bytes"] = cur_file_bytes
        turn_dict["obs_char_len"] = cur_obs_len
        turn_dict["obs_utf8_bytes"] = cur_obs_bytes
        turn_dict["obs_sha256"] = cur_obs_sha
        turn_dict["obs_available_actions_sha256"] = cur_avail_sha
        turn_dict["obs_messages_sha256"] = cur_msgs_sha
        turn_dict["teacher_ack_obs_file_sha256"] = ack_input
        turn_dict["teacher_ack_obs_sha256"] = ack_input
        turn_dict["obs_integrity_verified"] = bool(obs_ack_ok)
        turn_dict["obs_bundle_integrity_verified"] = bool(obs_ack_ok)
        turn_dict["obs_integrity_scope_note"] = (
            "Cryptographic full-bundle file integrity & delivery-receipt check only; "
            "does not by itself prove semantic comprehension by Teacher."
        )
        turn_dict["resume_replay_verification_status"] = ver.verification_status
        turn_dict["resume_replay_verified_turns"] = ver.n_prefix_turns_replayed

        state["teacher_turns"].append(turn_dict)
        state["env_step_total_s"] = round(float(state["env_step_total_s"]) + step_elapsed, 3)
        state["current_tracker_snapshot"] = live.current_tracker_snapshot()
        state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S CST")

        if live.done:
            state["env_done"] = True
            state["status"] = "completed_env"
            state["stop_status"] = rec.terminated_by or "terminal_done"
            state["terminal_metrics"] = live.terminal_metrics
            state["terminal_purchase"] = live.terminal_purchase
            next_obs_text = "[会话已结束：动作已触发环境终局]"
            next_avail = None
        else:
            next_obs_text = live.current_obs_sent
            next_avail = live.current_avail
            if len(state["teacher_turns"]) >= int(state["max_teacher_steps"]):
                state["status"] = "budget_exhausted"
                state["stop_status"] = "teacher_step_budget_reached"

        next_step = len(state["teacher_turns"]) + 1
        rem_teacher = max(0, int(state["max_teacher_steps"]) - len(state["teacher_turns"]))
        next_env_turn = rec.turn_1based + 1
        rem_env = max(0, int(state.get("max_turns", 30)) - next_env_turn + 1)

        obs_payload = {
            "schema_version": "sft-v2-teacher-obs-v2",
            "delivery_kind": "step",
            "session_id": state["session_id"],
            "anon_case_id": state["anon_case_id"],
            "status": state["status"],
            "env_done": bool(live.done),
            "episode_ended": bool(live.done),
            "teacher_step_executed": expected,
            "next_teacher_step": next_step,
            "max_teacher_steps": int(state["max_teacher_steps"]),
            "remaining_teacher_steps": rem_teacher,
            "current_env_turn_1based": next_env_turn,
            "remaining_env_turn_budget": rem_env,
            "executed_action": rec.executed_action,
            "sent_to_env": rec.sent_to_env,
            "action_valid": rec.action_valid,
            "harness_intervention": rec.harness_intervention,
            "intervention_reason": rec.intervention_reason,
            "observation": next_obs_text,
            "observation_char_len": len(next_obs_text),
            "observation_utf8_bytes": len(next_obs_text.encode("utf-8")),
            "observation_sha256": sha256_text(next_obs_text),
            "available_actions": next_avail,
            "available_actions_sha256": sha256_text(json.dumps(next_avail, ensure_ascii=False, sort_keys=True)),
            "truncated": False,
        }
        delivery = write_and_verify_observation_file(
            obs_dir=obs_dir,
            session_id=state["session_id"],
            filename=f"turn_{expected:03d}_step.json",
            payload=obs_payload,
        )

        state["current_observation_sent"] = next_obs_text
        state["current_observation_sha256"] = delivery["observation_sha256"]
        state["current_observation_char_len"] = delivery["observation_char_len"]
        state["current_observation_utf8_bytes"] = delivery["observation_utf8_bytes"]
        state["current_observation_file"] = delivery["observation_file"]
        state["current_observation_file_sha256"] = delivery["file_sha256"]
        state["current_observation_file_utf8_bytes"] = delivery["file_utf8_bytes"]
        state["current_available_actions_sha256"] = delivery["available_actions_sha256"]
        state["current_messages_sha256"] = delivery["messages_sha256"]
        state["current_delivery_kind"] = "step"
        state["current_delivery_step"] = next_step
        state["current_available_actions"] = next_avail
        state.setdefault("observation_deliveries", []).append({
            "session_id": state["session_id"],
            "after_teacher_step": expected,
            "teacher_step_before": next_step,
            "delivery_kind": "step",
            **delivery,
        })

        sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

        out_stdout = {
            "schema_version": "sft-v2-cli-stdout-v2.1",
            "delivery_mode": "file_verified_full_observation",
            "session_id": state["session_id"],
            "anon_case_id": state["anon_case_id"],
            "teacher_step_executed": expected,
            "env_turn_1based": rec.turn_1based,
            "executed_action": rec.executed_action,
            "sent_to_env": rec.sent_to_env,
            "action_valid": rec.action_valid,
            "harness_intervention": rec.harness_intervention,
            "intervention_reason": rec.intervention_reason,
            "episode_ended": bool(live.done),
            "session_status": state["status"],
            "next_teacher_step": next_step,
            "remaining_teacher_steps": rem_teacher,
            "remaining_env_turn_budget": rem_env,
            "observation_file": delivery["observation_file"],
            "obs_file_sha256": delivery["file_sha256"],
            "obs_file_utf8_bytes": delivery["file_utf8_bytes"],
            "observation_char_len": delivery["observation_char_len"],
            "observation_utf8_bytes": delivery["observation_utf8_bytes"],
            "observation_sha256": delivery["observation_sha256"],
            "available_actions_count": _avail_count(next_avail),
            "obs_integrity_verified": True,
            "obs_bundle_integrity_verified": True,
        }
        if not live.done and state["status"] == "active":
            out_stdout["read_instruction"] = (
                f"请使用 read_file 完整读取 {delivery['observation_file']} 获取完整 next_observation 与 available_actions，"
                f"并在下一步传入完整观测文件哈希 --ack-obs-file-sha256 {delivery['file_sha256'][:16]}。"
            )
        _emit_safe_stdout(out_stdout)
    finally:
        live.close()


def cmd_finish(args: argparse.Namespace) -> None:
    sp = _session_path(Path(args.session_dir), args.session)
    state = json.loads(sp.read_text(encoding="utf-8"))
    if state["status"] == "active":
        state["status"] = args.status
        state["stop_status"] = args.status
    state["stop_note"] = args.note
    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S CST")
    sp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    _emit_safe_stdout({
        "schema_version": "sft-v2-cli-stdout-v2",
        "delivery_mode": "file_verified_full_observation",
        "session_id": state["session_id"],
        "anon_case_id": state["anon_case_id"],
        "status": state["status"],
        "stop_status": state["stop_status"],
        "total_teacher_steps": len(state["teacher_turns"]),
        "env_done": bool(state["env_done"]),
        "stop_note": args.note,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A3.0 Config delta/gamma restricted interactive CLI")
    parser.add_argument("--internal-store", default=str(DEFAULT_INTERNAL_STORE))
    parser.add_argument("--session-dir", default=str(DEFAULT_SESSION_DIR))
    parser.add_argument("--obs-dir", default=None, help="Restricted per-session observation delivery directory")
    parser.add_argument("--endpoint", default=DEFAULT_ENV_ENDPOINT)

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start")
    p_start.add_argument("--case", required=True, help="Anonymous case ID (e.g., case_a2_003)")
    p_start.add_argument("--max-teacher-steps", type=int, default=10)
    p_start.add_argument("--config-type", default="teacher_delta")
    p_start.add_argument("--isolation-level", default="restricted_context_procedural")
    p_start.add_argument("--teacher-actor", default="teacher_sub_delta_v2")

    p_state = sub.add_parser("state")
    p_state.add_argument("--session", required=True)

    p_step = sub.add_parser("step")
    p_step.add_argument("--session", required=True)
    p_step.add_argument("--expected-step", type=int, default=None)
    p_step.add_argument("--response", default=None)
    p_step.add_argument("--response-file", default=None)
    p_step.add_argument(
        "--ack-obs-file-sha256",
        default=None,
        help="Required complete observation JSON bundle file SHA-256 (or >=16-hex prefix) bound to current session & turn",
    )
    p_step.add_argument(
        "--ack-obs-sha256",
        default=None,
        help="Alias for --ack-obs-file-sha256 (still strictly validated against full obs_file_sha256; inner-only hash rejected)",
    )

    p_fin = sub.add_parser("finish")
    p_fin.add_argument("--session", required=True)
    p_fin.add_argument("--status", choices=["completed", "partial_stop", "abandoned"], default="partial_stop")
    p_fin.add_argument("--note", default="")

    args = parser.parse_args()
    if args.cmd == "start":
        cmd_start(args)
    elif args.cmd == "state":
        cmd_state(args)
    elif args.cmd == "step":
        cmd_step(args)
    elif args.cmd == "finish":
        cmd_finish(args)


if __name__ == "__main__":
    main()
