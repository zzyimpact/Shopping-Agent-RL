#!/usr/bin/env python3
"""Evaluate Base or PEFT policy using a fixed test task manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import subprocess
from dataclasses import asdict
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from env.teacher_env_client import TeacherEnvClient
from env.evaluation_rng import ENVIRONMENT_RNG_STRATEGY, rng_contract
from harness import HARNESS_PRESET_NAMES, build_harness, make_harness_factory
from training.eval import (SAMPLING_SEED_STRATEGY, completed_rows, episode_seed,
                           evaluate_policy, load_task_ids)
from training.few_shot import FEW_SHOT_FORMAT_VERSION, FewShotPolicy, select_demonstrations
from training.policy import CONTEXT_BOUNDARY_STRATEGY, GenerationConfig, QwenPolicy
from training.runtime import load_config, model_metadata, prepare_run, sha256_file, append_metrics


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="small YAML override of configs/training/defaults.yaml")
    parser.add_argument("--scenario", choices=("single", "single_persona"))
    parser.add_argument("--model-path")
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--adapter", dest="adapter_path")
    parser.add_argument("--manifest", dest="task_manifest")
    parser.add_argument("--endpoint")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", action="store_true",
                        help="resume an existing compatible eval directory from episodes.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="validate files/config only; no model, GPU, or environment calls")
    parser.add_argument("--fixed-128", action="store_true", help="enforce P2 frozen subset hash and Base evaluation defaults")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--start-index", type=int,
                        help="分片：只跑清单第 start_index 题起的任务，题号与种子不变；不传时 run 身份不变")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--few-shot-data", help="少样本基线：冻结的 SFT train.jsonl（只含 TRAIN 任务）")
    parser.add_argument("--few-shot-k", type=int, help="少样本示范条数；不传则为零样本")
    parser.add_argument("--few-shot-seed", type=int, help="示范抽样种子，默认 1")
    parser.add_argument("--harness", choices=HARNESS_PRESET_NAMES,
                        help="Phase II Harness preset (default omitted = V1 NoOpV1Harness)")
    parser.add_argument("--harness-config", type=str,
                        help="optional JSON file overriding Harness V2 config fields")
    parser.add_argument("--allow-dev-manifest", action="store_true", default=None,
                        help="allow non-TEST Dev/Smoke manifests (forbidden with --formal-evaluation/--fixed-128)")
    parser.add_argument("--allow-unseeded-dev-env", action="store_true", default=None,
                        help="opt-out of strict --train-seed RNG matching on Dev endpoints (debug only)")
    parser.add_argument("--backend", choices=("torch", "mlx"), default=None,
                        help="inference backend (default omitted = torch CUDA; mlx = Apple Silicon Metal GPU for Phase II local Dev)")
    parser.add_argument("--disable-prefix-cache", action="store_true", default=None,
                        help="disable MLX incremental prefix KV-cache reuse across turns")
    parser.add_argument("--thermal-rest-interval-s", type=float, default=None,
                        help="optional monotonic GPU active interval (seconds) between complete episodes before thermal rest")
    parser.add_argument("--thermal-rest-duration-s", type=float, default=None,
                        help="optional GPU cool-down rest duration (seconds) when thermal rest triggers")
    reward = parser.add_mutually_exclusive_group()
    reward.add_argument("--reward", choices=("strict", "loose"))
    reward.add_argument("--alpha", type=float)
    args = vars(parser.parse_args(argv))
    config = load_config(args.pop("config"))
    reward_name, alpha = args.pop("reward"), args.pop("alpha")
    for key in ("max_new_tokens", "do_sample", "temperature", "top_p"):
        value = args.pop(key)
        if value is not None:
            config["generation"][key] = value
    config.update({key: value for key, value in args.items() if value is not None})
    config["reward_alpha"] = (alpha if alpha is not None else
                              {"strict": 1.0, "loose": 0.0}[reward_name] if reward_name else
                              config.get("reward_alpha", 1.0))
    config["mode"] = "eval"
    config.pop("sft")
    if config.get("few_shot_k") or config.get("few_shot_data"):
        if not (config.get("few_shot_k") and config.get("few_shot_data")):
            parser.error("--few-shot-data 与 --few-shot-k 必须同时给出")
        if config.get("adapter_path"):
            parser.error("少样本基线只用于基础模型，不与 --adapter 同用")
        config.setdefault("few_shot_seed", 1)
        config["few_shot_format"] = FEW_SHOT_FORMAT_VERSION
    config.setdefault("endpoint", "http://127.0.0.1:5500")
    for key in ("scenario", "model_path", "task_manifest", "output_dir"):
        if not config.get(key):
            parser.error(f"{key} required via CLI or config")
    if config["scenario"] not in {"single", "single_persona"} or not 0 <= config["reward_alpha"] <= 1:
        parser.error("invalid scenario or reward_alpha")
    config["generation"] = asdict(GenerationConfig(**config["generation"]))
    config.setdefault("base_seed", config["seed"])
    config.setdefault("sampling_seed_strategy", SAMPLING_SEED_STRATEGY)
    config.setdefault("use_model_defaults", False)
    if config.get("harness_config") and (not config.get("harness") or config.get("harness") == "v1"):
        parser.error("--harness-config requires a V2 --harness preset")
    return config


FIXED_IDS_HASH = {
    "single": "2bddabe94e2367fff581c771b2bee9d602906e5aa07e83be51a8c69624bd9155",
    "single_persona": "68db6d538a6c06efe0e181957499bef470be73b01ae77ad2eb48174864ba3410",
}
FORMAL_GENERATION = asdict(GenerationConfig(
    do_sample=True, temperature=0.7, top_p=0.8, top_k=20, min_p=0.0))


def validate_fixed_128_contract(config, tasks, ids_hash):
    """Validate frozen TEST identity; adapters are valid lineage variants."""
    scenario = config["scenario"]
    if len(tasks) != 128 or ids_hash != FIXED_IDS_HASH[scenario]:
        raise ValueError("fixed-128 manifest differs from frozen P2 task IDs/order")
    if not config.get("formal_evaluation"):
        raise ValueError("fixed-128 requires the frozen formal evaluation contract")


def validate_seed_contract(config):
    if config.get("sampling_seed_strategy") != SAMPLING_SEED_STRATEGY:
        raise ValueError("evaluation requires per_episode_manifest_index_v1 seed strategy")
    episode_seed(config["base_seed"], 0)
    if config["seed"] != config["base_seed"]:
        raise ValueError("evaluation seed must equal base_seed")
    if config.get("use_model_defaults") is not False:
        raise ValueError("evaluation requires use_model_defaults=false")


def _load_harness_overrides(config):
    cfg_path = config.get("harness_config")
    raw: dict = {}
    if cfg_path:
        loaded = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("harness_config must be a JSON object")
        raw = dict(loaded)
    max_steps = int(config.get("max_action_steps", 30))
    if "max_total_turns" in raw and int(raw["max_total_turns"]) != max_steps:
        raise ValueError(
            f"conflicting generation budget: harness_config.max_total_turns={raw['max_total_turns']} "
            f"!= eval max_action_steps={max_steps}"
        )
    # Keep HarnessV2Config.max_total_turns aligned with the single authoritative eval budget.
    if config.get("harness") and config["harness"] != "v1":
        raw.setdefault("max_total_turns", max_steps)
    return raw or None


def _resolve_harness_factory(config):
    preset = config.get("harness")
    if not preset or preset == "v1":
        return None
    overrides = _load_harness_overrides(config)
    return make_harness_factory(preset, overrides=overrides)


def _expected_protocol_version(config) -> str:
    harness_factory = _resolve_harness_factory(config)
    return harness_factory().identity().protocol_mode if harness_factory is not None else "v1"


def validate_inputs(config):
    allow_dev = bool(config.get("allow_dev_manifest"))
    if allow_dev and (config.get("formal_evaluation") or config.get("fixed_128")):
        raise ValueError("--allow-dev-manifest cannot be used with formal_evaluation or --fixed-128")
    if config.get("harness") and config["harness"] != "v1" and (config.get("formal_evaluation") or config.get("fixed_128")):
        raise ValueError("Harness V2 cannot be used with frozen Phase I formal_evaluation or --fixed-128")
    if config.get("backend") == "mlx" and (config.get("formal_evaluation") or config.get("fixed_128")):
        raise ValueError("MLX local backend cannot be used with frozen Phase I formal_evaluation or --fixed-128")
    tasks = load_task_ids(
        config["task_manifest"],
        scenario=config["scenario"],
        split=None if allow_dev else "test",
    )
    ids_hash = hashlib.sha256("\n".join(tasks).encode()).hexdigest()
    validate_seed_contract(config)
    episode_seed(config["base_seed"], len(tasks) - 1)
    if config["fixed_128"]:
        validate_fixed_128_contract(config, tasks, ids_hash)
    if config.get("formal_evaluation"):
        if (config["seed"] != 1 or config["max_action_steps"] != 30
                or config["generation"] != FORMAL_GENERATION or config["reward_alpha"] != 1.0
                or config.get("environment_rng_strategy") != ENVIRONMENT_RNG_STRATEGY
                or config.get("context_boundary_strategy") != CONTEXT_BOUNDARY_STRATEGY
                or config.get("diagnostic_only") or config.get("merge_into_formal_results") is False):
            raise ValueError("formal evaluation requires frozen non-thinking sampling/512/32768, seed=1, 30 steps, strict reward")
    tokenizer = config["tokenizer_path"] or config["model_path"]
    for root, name in ((config["model_path"], "config.json"),
                       (config["model_path"], "model.safetensors.index.json"),
                       (tokenizer, "tokenizer_config.json")):
        if not (Path(root) / name).is_file():
            raise ValueError(f"missing local model/tokenizer metadata: {Path(root) / name}")
    inputs = {"task_manifest_sha256": sha256_file(config["task_manifest"]), "task_ids_sha256": ids_hash,
              "task_count": len(tasks), **model_metadata(config["model_path"], tokenizer)}
    if config.get("harness") and config["harness"] != "v1":
        probe = build_harness(config["harness"], overrides=_load_harness_overrides(config))
        inputs["harness_identity"] = probe.identity().to_dict()
        if config.get("harness_config"):
            inputs["harness_config_sha256_file"] = sha256_file(config["harness_config"])
    if config.get("few_shot_k"):
        demos = few_shot_demonstrations(config, tasks)
        inputs.update(few_shot_data_sha256=sha256_file(config["few_shot_data"]),
                      few_shot_task_ids=[d["task_id"] for d in demos])
    return tasks, inputs


def few_shot_demonstrations(config, eval_task_ids):
    """确定性选取示范，并保证与被评测任务不相交。"""
    demos = select_demonstrations(config["few_shot_data"], k=config["few_shot_k"],
                                  seed=config["few_shot_seed"], exclude_task_ids=eval_task_ids)
    if {d["task_id"] for d in demos} & set(eval_task_ids):
        raise ValueError("few-shot demonstration overlaps evaluated tasks")
    return demos


def prepare_eval_run(config, inputs, *, resume):
    root = Path(config["output_dir"]).resolve()
    reject_invalidated_run(root)
    if not resume:
        root = prepare_run(root, config=config, inputs=inputs)
        (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        return root
    previous = json.loads((root / "run_manifest.json").read_text())
    if previous["identity"] != {"config": config, "inputs": inputs}:
        raise ValueError("evaluation resume config/manifest/model identity mismatch")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    if previous["git_commit"] != commit:
        raise ValueError("evaluation resume requires the original project commit")
    validate_seed_contract(config)
    append_metrics(root / "metrics.jsonl", {"event": "eval_resume", "git_commit": commit})
    return root


def reject_invalidated_run(root):
    if (Path(root) / "abort_status.json").exists():
        raise ValueError("ABORTED_CONTEXT_BOUNDARY_SEMANTICS: DO NOT RESUME or reuse this output directory")
    if (Path(root) / "invalidation.json").exists():
        raise ValueError("INVALIDATED_BY_GENERATION_CONTRACT: DO NOT RESUME or reuse this output directory")
    if (Path(root) / "audit_status.json").exists():
        raise ValueError("PAUSED_FOR_BASELINE_SEMANTICS_AUDIT: DO NOT RESUME or reuse this output directory")


def validate_eval_health(health, *, base_seed=None, allow_dev_manifest=False,
                         expected_protocol_version="v1", expected_train_rng=None):
    if health.get("environment_version") != "task-scoped-v3-multisession":
        raise ValueError("incompatible environment protocol")
    if health.get("status") != "ok":
        raise ValueError("evaluation endpoint is not healthy")
    if not allow_dev_manifest and health.get("task_split") != "test":
        raise ValueError("evaluation requires a healthy explicit TEST-only endpoint; use port 5200")
    if allow_dev_manifest and health.get("task_split") == "test":
        raise ValueError("--allow-dev-manifest must not run against a TEST-only endpoint")
    # Legacy V1 endpoints may omit `protocol_version`; treat missing as "v1" so Phase I
    # compatibility is preserved while explicitly rejecting V1 evaluator -> V2 server mismatches!
    observed_proto = health.get("protocol_version", "v1")
    if expected_protocol_version is not None and observed_proto != expected_protocol_version:
        raise ValueError(
            f"environment protocol_version mismatch: expected {expected_protocol_version!r}, "
            f"got {observed_proto!r}"
        )
    if base_seed is not None and health.get("evaluation_rng") != rng_contract(base_seed):
        raise ValueError("evaluation endpoint RNG strategy/base seed mismatch")
    if expected_train_rng is not None and health.get("train_rng") != expected_train_rng:
        raise ValueError(
            "Dev evaluation endpoint train_rng mismatch: start the service with matching "
            "--train-seed <seed> (or pass --allow-unseeded-dev-env for debug-only runs)"
        )


def restore_sigint():
    """非交互 bash 用 & 启动的进程继承“忽略 SIGINT”；恢复默认处理，kill -INT 才能保存进度后退出（T-015）。"""
    signal.signal(signal.SIGINT, signal.default_int_handler)


def main(argv=None) -> int:
    restore_sigint()
    config = parse_config(argv)
    resume, dry_run = config.pop("resume"), config.pop("dry_run")
    thermal_rest_interval_s = config.pop("thermal_rest_interval_s", None)
    thermal_rest_duration_s = config.pop("thermal_rest_duration_s", None)
    reject_invalidated_run(config["output_dir"])
    task_ids, inputs = validate_inputs(config)
    if dry_run:
        print(json.dumps({"event": "dry_run", "config": config, "inputs": inputs,
                          "model_loaded": False, "environment_checked": False}, ensure_ascii=False, indent=2))
        return 0
    # Validate existing results before loading any weights. No environment is replayed.
    if resume:
        completed_rows(Path(config["output_dir"]) / "eval/episodes.jsonl", task_ids, config["scenario"],
                       base_seed=config["base_seed"], start_index=config.get("start_index", 0))
    with TeacherEnvClient(config["endpoint"]) as env:
        health = env.health().payload
    harness_factory = _resolve_harness_factory(config)
    expected_proto = _expected_protocol_version(config)
    allow_dev = bool(config.get("allow_dev_manifest"))
    expected_train_rng = (
        rng_contract(config["base_seed"])
        if allow_dev and not config.get("allow_unseeded_dev_env")
        else None
    )
    validate_eval_health(
        health,
        base_seed=config["base_seed"] if config.get("formal_evaluation") else None,
        allow_dev_manifest=allow_dev,
        expected_protocol_version=expected_proto,
        expected_train_rng=expected_train_rng,
    )
    print(json.dumps({"event": "environment_health", "health": health}), flush=True)
    backend = config.get("backend", "torch")
    if backend == "mlx":
        import mlx.core as mx
        from training.mlx_policy import MLXQwenPolicy
        if mx.default_device().type != mx.DeviceType.gpu:
            raise ValueError(f"MLX evaluator requires Apple Metal GPU; got {mx.default_device()}")
        root = prepare_eval_run(config, inputs, resume=resume)
        mx.random.seed(config["seed"])
        print(json.dumps({"event": "model_loading", "backend": "mlx", "path": config["model_path"], "run": str(root)}), flush=True)
        policy = MLXQwenPolicy(
            config["model_path"],
            generation=GenerationConfig(**config["generation"]),
            enable_prefix_cache=not bool(config.get("disable_prefix_cache")),
        )
        backend_meta = policy.runtime_metadata
    else:
        import torch
        from transformers import set_seed
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("formal evaluator requires one visible CUDA GPU; no CPU fallback")
        root = prepare_eval_run(config, inputs, resume=resume)
        set_seed(config["seed"])
        print(json.dumps({"event": "model_loading", "backend": "torch", "path": config["model_path"], "run": str(root)}), flush=True)
        policy = QwenPolicy(config["model_path"], tokenizer_path=config["tokenizer_path"] or config["model_path"],
                           adapter_path=config["adapter_path"], generation=GenerationConfig(**config["generation"]),
                           device_map={"": 0})
        backend_meta = {"backend": "torch-cuda"}
    if config.get("few_shot_k"):
        demos = few_shot_demonstrations(config, task_ids)
        if [d["task_id"] for d in demos] != inputs["few_shot_task_ids"]:
            raise ValueError("few-shot demonstrations changed since validation")
        policy = FewShotPolicy(policy, demos)
    run_id_meta = {
        "task_manifest": str(config["task_manifest"]),
        "task_manifest_sha256": inputs["task_manifest_sha256"],
        "model_path": str(config["model_path"]),
        "adapter_path": str(config["adapter_path"]) if config.get("adapter_path") else None,
        "inference_backend": backend_meta,
        "generation_config": config["generation"],
        "diagnostic_only": True if backend == "mlx" else bool(config.get("diagnostic_only", False)),
        "merge_into_formal_results": False if backend == "mlx" else bool(config.get("merge_into_formal_results", True)),
        "env_protocol_version": health.get("protocol_version", "v1"),
        "env_action_parser_version": health.get("action_parser_version", "upstream-greedy-v1"),
        "env_rng_mode": health.get("rng_mode", "unknown"),
        "env_train_rng": health.get("train_rng"),
        "env_evaluation_rng": health.get("evaluation_rng"),
        "env_single_threaded": health.get("single_threaded"),
        "env_catalog_sha256": health.get("catalog_sha256"),
        "env_custom_manifest_sha256": health.get("custom_manifest_sha256"),
        "env_dev_overlay_count": health.get("dev_overlay_count"),
        "env_dev_overlay_file_sha256": health.get("dev_overlay_file_sha256"),
        "env_dev_overlay_task_ids_sha256": health.get("dev_overlay_task_ids_sha256"),
        "env_dev_overlay_visible_content_sha256": health.get("dev_overlay_visible_content_sha256"),
        "env_dev_overlay_gt_fingerprints_sha256": health.get("dev_overlay_gt_fingerprints_sha256"),
        "env_source_fingerprint": health.get("source_fingerprint"),
    }
    summary = evaluate_policy(policy=policy, scenario=config["scenario"], task_ids=task_ids,
                              env_factory=lambda: TeacherEnvClient(
                                  config["endpoint"],
                                  expected_evaluation_rng=(
                                      rng_contract(config["base_seed"]) if config.get("formal_evaluation") else None
                                  ),
                                  expected_protocol_version=expected_proto,
                                  expected_train_rng=expected_train_rng,
                              ),
                              reward_alpha=config["reward_alpha"],
                              max_action_steps=config["max_action_steps"], output_dir=root / "eval", resume=resume,
                              base_seed=config["base_seed"], start_index=config.get("start_index", 0),
                              harness_factory=harness_factory,
                              run_identity=run_id_meta,
                              thermal_rest_interval_s=thermal_rest_interval_s,
                              thermal_rest_duration_s=thermal_rest_duration_s,
                              sampling_seed_strategy=config["sampling_seed_strategy"])
    append_metrics(root / "metrics.jsonl", {"event": "eval", **summary})
    print(json.dumps({"event": "summary", **summary}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
