#!/usr/bin/env python3
"""Remote task-scoped ShopSimulator service。

每次 reset 只 materialize 当前 task goal，但商品加载与 Lucene retrieval 始终使用
完整 Catalog-Fine universe。服务仅绑定 127.0.0.1，供 SSH tunnel 使用。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any
import uuid

from flask import Flask, jsonify, request

# This file is copied to the remote CPU host by teacher_env_up.sh.  Importing
# the small helper is safe there because it has no simulator dependencies;
# keep the upstream parser itself as the execution source of truth below in V1.
try:
    from rollout.protocol import (
        POLICY_OBSERVATION_VERSION,
        PROFILER_PROTOCOL_VERSION,
        build_reset_policy_observation,
        build_step_policy_observation,
    )
    from harness.normalizer import ACTION_PARSER_V2_VERSION, parse_action_v2
except ModuleNotFoundError:  # remote service launched outside project venv
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from rollout.protocol import (  # type: ignore[no-redef]
        POLICY_OBSERVATION_VERSION,
        PROFILER_PROTOCOL_VERSION,
        build_reset_policy_observation,
        build_step_policy_observation,
    )
    from harness.normalizer import ACTION_PARSER_V2_VERSION, parse_action_v2  # type: ignore[no-redef]

app = Flask(__name__)
# ``active`` remains as a compatibility shim for the old endpoint unit tests;
# production requests use the isolated ``sessions`` table below.
active = {"env": None, "session_id": None, "task_id": None, "scenario": None}
settings = {}
sessions: dict[str, dict[str, object]] = {}
environment_lock = threading.RLock()
MAX_SESSIONS = 32
ENVIRONMENT_VERSION = "task-scoped-v3-multisession"


def _rng_scope(rng):
    if rng is None:
        return nullcontext()
    from env.evaluation_rng import upstream_rng_scope
    import web_agent_site.engine.engine as engine
    import web_agent_site.engine.goal as goal
    import web_agent_site.envs.web_agent_text_env as env_module
    return upstream_rng_scope(rng, (engine, goal, env_module))


def _protocol_version() -> str:
    return str(settings.get("protocol_version") or "v1")


def _action_parser_version() -> str:
    return ACTION_PARSER_V2_VERSION if _protocol_version() == "v2" else "upstream-greedy-v1"


@contextmanager
def _action_parser_scope(protocol_version: str):
    """Under protocol v2, temporarily bind upstream `parse_action` to `parse_action_v2`.

    Preserves V1 upstream greedy semantics byte-for-byte when `protocol_version != "v2"`,
    and never mutates upstream ShopSimulator source files on disk.
    """
    if protocol_version != "v2":
        yield
        return
    patched: list[tuple[Any, Any]] = []
    for mod_name in ("web_agent_site.engine.engine", "web_agent_site.envs.web_agent_text_env"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "parse_action"):
            patched.append((mod, getattr(mod, "parse_action")))
            setattr(mod, "parse_action", parse_action_v2)
    try:
        yield
    finally:
        for mod, original in patched:
            setattr(mod, "parse_action", original)


def _active_seed() -> int | None:
    if settings.get("task_split", "train") == "test":
        return settings.get("formal_eval_seed")
    return settings.get("train_seed")


def _test_rng(scope, scenario=None, task_id=None):
    seed = _active_seed()
    if seed is None:
        return None
    from env.evaluation_rng import local_rng
    return local_rng(seed, scope, scenario, task_id)


def _rng_metadata():
    seed = _active_seed()
    if seed is None:
        return {}
    from env.evaluation_rng import rng_contract
    if settings.get("task_split", "train") == "test":
        return {"evaluation_rng": rng_contract(seed)}
    return {"train_rng": rng_contract(seed)}


def _extract_yaml_system_prompt(path: Path) -> str:
    """Extract only a YAML ``system_prompt: |`` block.

    The pinned standard config has legacy malformed scalar keys (for example
    ``source:openai``), so parsing the whole file with PyYAML is deliberately
    avoided.  This parser is limited to the known block-scalar shape and
    rejects missing/ambiguous blocks instead of inventing a prompt.
    """

    lines = path.read_text(encoding="utf-8").splitlines()
    candidates = [i for i, line in enumerate(lines)
                  if line.strip().startswith("system_prompt:") and "|" in line]
    if len(candidates) != 1:
        raise RuntimeError(f"expected one system_prompt block in {path}")
    start = candidates[0]
    key_indent = len(lines[start]) - len(lines[start].lstrip())
    body: list[str] = []
    for line in lines[start + 1:]:
        nonempty = bool(line.strip())
        indent = len(line) - len(line.lstrip())
        if nonempty and indent <= key_indent:
            break
        body.append(line)
    nonempty_indents = [len(line) - len(line.lstrip()) for line in body if line.strip()]
    if not nonempty_indents:
        raise RuntimeError(f"empty system_prompt block in {path}")
    strip_indent = min(nonempty_indents)
    prompt = "\n".join(
        line[strip_indent:] if line.strip() else "" for line in body
    ).rstrip(" \t\n") + "\n"
    if not prompt.strip():
        raise RuntimeError(f"empty system_prompt block in {path}")
    return prompt


# 远程根目录：AutoDL 上为 /root；非 root 机器（如 sulab）用 SHOPRL_REMOTE_ROOT 指向迁移目录。
REMOTE_ROOT = Path(os.environ.get("SHOPRL_REMOTE_ROOT", "/root"))


def _system_prompt_for(scenario: str) -> tuple[str, str]:
    upstream_root = Path(os.environ.get("UPSTREAM_ROOT", str(REMOTE_ROOT / "ShopSimulator")))
    config_name = "persona" if scenario == "single_persona" else "standard"
    path = upstream_root / "single_eval/configs" / config_name / "qwen3_235b.yaml"
    return _extract_yaml_system_prompt(path), str(path)


def _safe_persona(value: Any) -> dict[str, Any]:
    """Keep only policy-visible persona fields; never expose evaluator data."""

    if not isinstance(value, dict):
        return {}
    forbidden = {
        "__reasoning__", "asin", "target_asin", "attribute", "attributes",
        "options", "instruction_options", "pricing", "price", "reward",
        "goal", "target_product", "target_option", "query", "category",
    }
    return {str(key): item for key, item in value.items() if str(key) not in forbidden}


def manifest_ids(path: Path, scenario: str, split: str) -> set[str]:
    tasks = json.loads(path.read_text(encoding="utf-8"))["tasks"]
    if not tasks or any(item.get("scenario") != scenario or item.get("official_split") != split
                        or not item.get("task_id") for item in tasks):
        raise ValueError(f"invalid official split manifest: {path}")
    ids = {str(item["task_id"]) for item in tasks}
    if len(ids) != len(tasks):
        raise ValueError(f"duplicate task IDs: {path}")
    return ids


def load_admission(manifests: Path) -> dict[str, dict[str, set[str]]]:
    # P2 full official pools, never the sampled eval_128 or SFT manifests.
    pools = {split: {scenario: manifest_ids(manifests / f"{split}_{scenario}.json", scenario, split)
                     for scenario in ("single", "single_persona")} for split in ("train", "test")}
    for scenario in ("single", "single_persona"):
        if pools["train"][scenario] & pools["test"][scenario]:
            raise ValueError(f"official train/test overlap: {scenario}")
    return pools


def _memory_metrics() -> dict[str, int | None]:
    rss = None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError):
        pass
    cgroup = None
    for path in (Path("/sys/fs/cgroup/memory.current"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            cgroup = int(path.read_text().strip())
            break
        except (OSError, ValueError):
            continue
    return {"process_rss_bytes": rss, "cgroup_memory_current_bytes": cgroup}


def _goal_slots(goal: object, slot: int) -> list[object | None]:
    goals: list[object | None] = [None] * int(settings.get("max_sessions", MAX_SESSIONS))
    goals[slot] = goal
    return goals


def _bind_server_slot(session: dict[str, object]) -> None:
    server = settings.get("server")
    if server is None:
        raise RuntimeError("shared ShopSimulator server is not initialized")
    server.goals = _goal_slots(session["goal"], int(session["slot"]))


def _close_session(session_id: str, session: dict[str, object]) -> None:
    env = session.get("env")
    try:
        server = settings.get("server")
        slot = int(session["slot"])
        if server is not None:
            sessions_map = getattr(server, "user_sessions", {})
            sessions_map.pop(slot, None)
            sessions_map.pop(str(slot), None)
    finally:
        if env is not None:
            env.close()
        sessions.pop(session_id, None)


def close_active() -> None:
    """Close the legacy shim and all sessions during shutdown/error cleanup."""
    with environment_lock:
        for session_id, session in list(sessions.items()):
            _close_session(session_id, session)
        if active["env"] is not None:
            active["env"].close()
        active.update({"env": None, "session_id": None, "task_id": None, "scenario": None})


def _rng_mode() -> str:
    if settings.get("task_split", "train") == "test":
        return "test_eval_rng"
    if settings.get("train_seed") is not None:
        return "train_seed_rng"
    return "unseeded_train"


def _file_sha256_or_none(path: Path | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@app.get("/health")
def health():
    with environment_lock:
        metrics = _memory_metrics()
        custom_ids = settings.get("custom_ids")
        dev_overlay_id = settings.get("dev_overlay_identity") or {}
        return jsonify({
        "status": "ok", "mode": "task_scoped_multisession",
        "shared_runtime": True,
        "task_split": settings.get("task_split", "train"),
        "catalog": str(settings["catalog"]), "search_root": str(settings["search_root"]),
        "catalog_sha256": settings.get("catalog_sha256"),
        "custom_manifest_sha256": settings.get("custom_manifest_sha256"),
        "custom_manifest_task_count": len(custom_ids.get("single_persona", ())) if isinstance(custom_ids, dict) else None,
        "dev_overlay_count": dev_overlay_id.get("task_count"),
        "dev_overlay_file_sha256": dev_overlay_id.get("dataset_file_sha256"),
        "dev_overlay_task_ids_sha256": dev_overlay_id.get("task_ids_sha256"),
        "dev_overlay_visible_content_sha256": dev_overlay_id.get("policy_visible_content_sha256"),
        "dev_overlay_gt_fingerprints_sha256": dev_overlay_id.get("gt_fingerprints_sha256"),
        "source_fingerprint": settings["source_fingerprint"],
        "runtime_loaded": settings.get("server") is not None,
        "environment_version": ENVIRONMENT_VERSION,
        "protocol_version": _protocol_version(),
        "action_parser_version": _action_parser_version(),
        "rng_mode": _rng_mode(),
        "single_threaded": bool(settings.get("single_threaded", False)),
        "policy_observation_version": POLICY_OBSERVATION_VERSION,
        "profiler_protocol_version": PROFILER_PROTOCOL_VERSION,
        "active_sessions": len(sessions), "max_sessions": int(settings.get("max_sessions", MAX_SESSIONS)),
        **_rng_metadata(),
        **metrics,
        })


@app.post("/reset")
def reset():
    body = request.get_json(silent=True) or {}
    scenario, task_id = body.get("scenario"), str(body.get("task_id", ""))
    if scenario not in {"single", "single_persona"}:
        return jsonify({"error": "invalid scenario"}), 400
    task_split = settings.get("task_split", "train")
    allowed_ids = settings.get("custom_ids", {}).get(scenario) if settings.get("custom_ids") else settings[f"{task_split}_ids"][scenario]
    if task_id not in allowed_ids:
        return jsonify({"error": f"task_id is not in frozen {task_split.upper()} manifest"}), 400
    with environment_lock:
        if len(sessions) >= int(settings.get("max_sessions", MAX_SESSIONS)):
            return jsonify({"error": "session capacity exhausted"}), 503
        slot = next((i for i in range(int(settings.get("max_sessions", MAX_SESSIONS)))
                     if all(int(item["slot"]) != i for item in sessions.values())), None)
        if slot is None:
            return jsonify({"error": "session capacity exhausted"}), 503
        try:
            import web_agent_site.envs.web_agent_text_env as env_module
            original_get_goals = settings.get("original_get_goals") or env_module.get_goals
            goal_rng = _test_rng("goal", scenario, task_id)
            session_rng = _test_rng("session", scenario, task_id)

            def task_goals(products, prices, if_persona=False):
                with _rng_scope(goal_rng):
                    return original_get_goals(products, prices, if_persona=if_persona)

            def _with_dev_overlay(product_obj):
                overlays = settings.get("dev_overlays")
                if not overlays or task_id not in overlays:
                    return product_obj
                from data.phase2_dataset_loader import apply_synthesized_overlay_to_product
                return apply_synthesized_overlay_to_product(
                    product_obj, overlays[task_id], verify_gt_sha256=True
                )

            def current_task_goal(products, prices, if_persona=False):
                selected = [product for product in products if str(product.get("asin")) == task_id]
                if len(selected) != 1:
                    raise RuntimeError(f"task product not unique: {task_id}")
                patched = _with_dev_overlay(selected[0])
                return task_goals([patched], {task_id: prices[task_id]}, if_persona=if_persona)

            server = settings.get("server")
            if server is None:
                env_module.get_goals = current_task_goal
                try:
                    with _rng_scope(_test_rng("runtime")):
                        env = env_module.WebAgentTextEnv(
                            observation_mode="text", file_path=str(settings["catalog"]),
                            if_persona=scenario == "single_persona",
                        )
                finally:
                    env_module.get_goals = original_get_goals
                server = env.server
                settings["server"] = server
                settings["original_get_goals"] = original_get_goals
                goal = server.goals[0]
            else:
                product = server.product_item_dict.get(task_id)
                if product is None:
                    return jsonify({"error": "task product absent from Catalog-Fine"}), 500
                patched = _with_dev_overlay(product)
                goal = task_goals(
                    [patched], {task_id: server.product_prices[task_id]},
                    if_persona=scenario == "single_persona",
                )[0]
                server.goals = _goal_slots(goal, int(slot))
                server.user_sessions.pop(slot, None)
                server.user_sessions.pop(str(slot), None)
                with _rng_scope(session_rng):
                    env = env_module.WebAgentTextEnv(
                        observation_mode="text", server=server,
                        if_persona=scenario == "single_persona",
                    )
            session_id = uuid.uuid4().hex
            session = {"env": env, "session_id": session_id, "task_id": task_id,
                       "scenario": scenario, "slot": int(slot), "goal": goal, "rng": session_rng}
            sessions[session_id] = session
            _bind_server_slot(session)
            with _rng_scope(session_rng):
                observation, _ = env.reset(idx=int(slot))
            # single_eval supplies the policy prompt from its scenario YAML.
            # Do not silently substitute the environment template.
            system_prompt, prompt_source = _system_prompt_for(scenario)
            instruction_simple = str(getattr(env, "instruction_simple", ""))
            policy_instruction = (
                instruction_simple if scenario == "single_persona" and instruction_simple
                else str(getattr(env, "instruction_text", ""))
            )
            available_actions = env.get_available_actions()
            policy_observation = build_reset_policy_observation(
                policy_instruction, scenario=scenario,
                instruction_simple=instruction_simple or None,
            )
            policy_context = {
                "system_prompt": system_prompt,
                "source": prompt_source,
                "prompt_hash": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
                "policy_observation_version": POLICY_OBSERVATION_VERSION,
                "profiler_protocol_version": PROFILER_PROTOCOL_VERSION,
            }
            if scenario == "single_persona":
                persona = getattr(env, "user_persona", None)
                if not isinstance(persona, dict):
                    persona = (env.server.goals[int(slot)] or {}).get("user_persona")
                safe_p = _safe_persona(persona)
                if settings.get("custom_ids") and (not instruction_simple or not safe_p):
                    raise RuntimeError(
                        f"custom single_persona task {task_id} missing synthesized instruction_simple/user_persona overlay"
                    )
                policy_context["user_persona"] = safe_p
            return jsonify({
                "session_id": session_id, "task_id": task_id, "scenario": scenario,
                "internal_slot": int(slot),
                # ``observation`` remains raw diagnostic state for compatibility;
                # only ``policy_observation`` is intended for the teacher.
                "observation": observation, "raw_observation": observation,
                "policy_observation": policy_observation,
                "available_actions": available_actions,
                "instruction": getattr(env, "instruction_text", ""),
                "instruction_simple": instruction_simple,
                "policy_context": policy_context,
                "environment_version": ENVIRONMENT_VERSION,
                "protocol_version": _protocol_version(),
                "action_parser_version": _action_parser_version(),
                "policy_observation_version": POLICY_OBSERVATION_VERSION,
                "profiler_protocol_version": PROFILER_PROTOCOL_VERSION,
                "reward_deviation_version": "query-match-false-v1",
                **_rng_metadata(),
            })
        except Exception as exc:
            if 'session_id' in locals() and session_id in sessions:
                _close_session(session_id, sessions[session_id])
            app.logger.exception("reset failed")
            return jsonify({"error": f"reset failed: {type(exc).__name__}"}), 500


@app.post("/step")
def step():
    body = request.get_json(silent=True) or {}
    session_id = body.get("session_id")
    response = body.get("response")
    if not isinstance(response, str):
        return jsonify({"error": "response must be text"}), 400
    with environment_lock:
        # Resolve the session while holding the same lock as release/reset.
        # A lookup performed before the lock could otherwise let a step run on
        # an env that another request has already released.
        session = sessions.get(str(session_id)) if isinstance(session_id, str) else None
        # Compatibility path for the old endpoint unit tests that inject
        # ``active``; production requests always use ``sessions``.
        if session is None and body.get("session_id") == active.get("session_id") and active.get("env") is not None:
            session = {"env": active["env"], "session_id": active["session_id"],
                       "task_id": active.get("task_id"), "scenario": active.get("scenario", "single"),
                       "slot": 0, "goal": getattr(active["env"], "goal", {})}
        if session is None or session.get("env") is None:
            return jsonify({"error": "unknown or expired session"}), 409
        try:
            from shop_agent import _extract_action_from_response
            from web_agent_site.engine.engine import parse_action as upstream_parse_action
            env = session["env"]
            if session_id in sessions:
                _bind_server_slot(session)
            proto_ver = _protocol_version()
            active_parse_action = parse_action_v2 if proto_ver == "v2" else upstream_parse_action
            action = _extract_action_from_response(response.replace("\\n", "\n"))
            action_name, action_arg = active_parse_action(action)
            available_before = env.get_available_actions()
            clickable_before = set(getattr(env, "text_to_clickable", {}) or {})
            action_name = str(action_name)
            action_arg_text = str(action_arg) if action_arg is not None else ""
            normalized_arg = action_arg_text.lower()
            if action_name not in {"search", "click"} or not normalized_arg:
                return jsonify({"error": "malformed_action"}), 422
            action_valid = ((action_name == "search" and bool(action_arg)) or
                            (action_name == "click" and normalized_arg != "search" and normalized_arg in clickable_before))
            env_step_skipped = False
            server_state_unchanged = False
            if proto_ver == "v2" and not action_valid:
                # Provable zero-side-effect pre-step rejection under V2 protocol:
                # do NOT invoke env.step(), browser, session state, or session RNG.
                observation = str(getattr(env, "observation", ""))
                status = {"reward": 0.0, "done": False}
                available_after = available_before
                env_step_skipped = True
                server_state_unchanged = True
            else:
                with _rng_scope(session.get("rng")), _action_parser_scope(proto_ver):
                    observation, status, _ = env.step(action)
                available_after = env.get_available_actions()
            instruction_simple = str(getattr(env, "instruction_simple", ""))
            policy_observation = build_step_policy_observation(
                str(observation), available_after, scenario=str(session["scenario"]),
                instruction_simple=instruction_simple or None,
            )
            step_resp = {
                "session_id": session_id, "task_id": session.get("task_id"),
                "scenario": session.get("scenario"), "internal_slot": session.get("slot"),
                "action": action, "observation": observation, "raw_observation": observation,
                "policy_observation": policy_observation, "available_actions": available_after,
                "pre_step_available_actions": available_before, "post_step_available_actions": available_after,
                "action_valid": bool(action_valid), "policy_observation_version": POLICY_OBSERVATION_VERSION,
                "profiler_protocol_version": PROFILER_PROTOCOL_VERSION,
                "environment_version": ENVIRONMENT_VERSION,
                "protocol_version": proto_ver,
                "action_parser_version": _action_parser_version(),
                **status,
            }
            if proto_ver == "v2":
                step_resp["env_step_skipped"] = env_step_skipped
                step_resp["server_state_unchanged"] = server_state_unchanged
            return jsonify(step_resp)
        except Exception as exc:
            app.logger.exception("step failed")
            return jsonify({"error": f"step failed: {type(exc).__name__}"}), 500


@app.post("/release")
def release():
    body = request.get_json(silent=True) or {}
    session_id = body.get("session_id")
    with environment_lock:
        if isinstance(session_id, str) and session_id in sessions:
            _close_session(session_id, sessions[session_id])
        elif session_id == active.get("session_id"):
            active.update({"env": None, "session_id": None, "task_id": None, "scenario": None})
    return jsonify({"released": True, "session_id": session_id})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default=REMOTE_ROOT / "data/shopsim/catalog-fine-runtime.json", type=Path)
    parser.add_argument("--search-root", default=REMOTE_ROOT / "data/shopsim/search_engine", type=Path)
    parser.add_argument("--manifests", default=REMOTE_ROOT / "data/shopsim/manifests", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=5100, type=int)
    parser.add_argument("--task-split", choices=("train", "test"), default="train")
    parser.add_argument("--eval-seed", type=int, help="required TEST-only formal evaluation base seed")
    parser.add_argument("--train-seed", type=int, help="optional PB-03 deterministic TRAIN/Dev base seed")
    parser.add_argument("--protocol-version", choices=("v1", "v2"), default="v1",
                        help="v1 preserves frozen Phase I greedy parser; v2 enables outer-boundary parser")
    parser.add_argument("--custom-manifest", type=Path,
                        help="optional explicit Dev/Smoke task manifest JSON/JSONL for isolated non-TEST eval")
    parser.add_argument("--dev-overlay", type=Path,
                        help="optional Phase II synthesized single_persona JSONL overlay (auto-detected if --custom-manifest is a synthesized JSONL)")
    parser.add_argument("--single-threaded", action=argparse.BooleanOptionalAction, default=None,
                        help="run Flask single-threaded to prevent Pyserini JNI thread leaks (default True for v2)")
    parser.add_argument("--source-fingerprint", default="unknown")
    parser.add_argument("--max-sessions", default=MAX_SESSIONS, type=int)
    args = parser.parse_args()
    if args.task_split == "test":
        from env.evaluation_rng import rng_contract
        try:
            rng_contract(args.eval_seed)
        except ValueError as exc:
            parser.error(str(exc))
        if args.train_seed is not None:
            parser.error("--train-seed cannot be used with --task-split test")
    elif args.eval_seed is not None:
        parser.error("--eval-seed is TEST-only; TRAIN RNG semantics are unchanged")
    if args.train_seed is not None:
        from env.evaluation_rng import rng_contract
        try:
            rng_contract(args.train_seed)
        except ValueError as exc:
            parser.error(str(exc))
    pools = load_admission(args.manifests)
    custom_ids: dict[str, set[str]] | None = None
    dev_overlays: dict[str, dict[str, object]] | None = None
    dev_overlay_identity: dict[str, object] | None = None
    if args.custom_manifest is not None:
        if args.task_split == "test":
            parser.error("--custom-manifest cannot override frozen TEST admission")
        raw_text = args.custom_manifest.read_text(encoding="utf-8")
        if args.custom_manifest.suffix == ".jsonl":
            entries = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        else:
            parsed = json.loads(raw_text)
            entries = parsed.get("tasks", parsed) if isinstance(parsed, dict) else parsed
        ids = {str(item["task_id"] if isinstance(item, dict) else item) for item in entries}
        # Protect frozen TEST split: custom manifest must never expose TEST tasks under train split.
        test_union = pools["test"]["single"] | pools["test"]["single_persona"]
        if ids & test_union:
            parser.error("--custom-manifest overlaps frozen TEST split")
        custom_ids = {"single": set(ids), "single_persona": set(ids)}
    overlay_path = args.dev_overlay
    if overlay_path is None and args.custom_manifest is not None and args.custom_manifest.suffix == ".jsonl":
        # Auto-enable overlay when --custom-manifest is a Phase II synthesized JSONL.
        first_line = next((ln for ln in args.custom_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()), "")
        if first_line:
            sample_row = json.loads(first_line)
            if isinstance(sample_row, dict) and "instruction_simple" in sample_row and "user_persona" in sample_row:
                overlay_path = args.custom_manifest
    if overlay_path is not None:
        if args.task_split == "test":
            parser.error("--dev-overlay cannot be used with frozen TEST split")
        from data.phase2_dataset_loader import compute_dataset_identity, load_phase2_dataset
        overlay_records = load_phase2_dataset(overlay_path)
        dev_overlays = {str(r["task_id"]): r for r in overlay_records}
        dev_overlay_identity = compute_dataset_identity(overlay_path)
        test_union = pools["test"]["single"] | pools["test"]["single_persona"]
        if set(dev_overlays) & test_union:
            parser.error("--dev-overlay overlaps frozen TEST split")
    upstream_root = Path(os.environ.get("UPSTREAM_ROOT", str(REMOTE_ROOT / "ShopSimulator")))
    sys.path[:0] = [str(upstream_root / "shop_env"), str(upstream_root / "shop_env/shop_env")]
    os.environ["SHOPSIM_SEARCH_ROOT"] = str(args.search_root)
    default_jvm_opts = "-Xmx512m -XX:MaxDirectMemorySize=128m" if args.protocol_version == "v2" else "-Xmx96m -XX:MaxDirectMemorySize=96m"
    os.environ.setdefault("JAVA_TOOL_OPTIONS", default_jvm_opts)
    use_single_threaded = (
        args.single_threaded
        if args.single_threaded is not None
        else (args.protocol_version == "v2")
    )
    settings.update({
        "catalog": args.catalog, "search_root": args.search_root,
        "catalog_sha256": _file_sha256_or_none(args.catalog),
        "custom_manifest_sha256": _file_sha256_or_none(args.custom_manifest),
        "single_threaded": bool(use_single_threaded),
        "source_fingerprint": args.source_fingerprint,
        "max_sessions": max(1, min(int(args.max_sessions), MAX_SESSIONS)),
        "task_split": args.task_split,
        "formal_eval_seed": args.eval_seed,
        "train_seed": args.train_seed,
        "protocol_version": args.protocol_version,
        "custom_ids": custom_ids,
        "dev_overlays": dev_overlays,
        "dev_overlay_identity": dev_overlay_identity,
        "train_ids": pools["train"], "test_ids": pools["test"],
    })
    app.run(host=args.host, port=args.port, threaded=not use_single_threaded, use_reloader=False)


if __name__ == "__main__":
    main()
