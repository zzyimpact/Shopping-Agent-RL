#!/usr/bin/env python3
"""Evaluate Base or PEFT policy using a fixed test task manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from env.teacher_env_client import TeacherEnvClient
from env.evaluation_rng import ENVIRONMENT_RNG_STRATEGY, rng_contract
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
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--few-shot-data", help="少样本基线：冻结的 SFT train.jsonl（只含 TRAIN 任务）")
    parser.add_argument("--few-shot-k", type=int, help="少样本示范条数；不传则为零样本")
    parser.add_argument("--few-shot-seed", type=int, help="示范抽样种子，默认 1")
    parser.add_argument("--policy-endpoint", help="T-010 强模型参考：vLLM OpenAI 兼容服务地址；--model-path 仍指向本地快照（记录元数据）")
    parser.add_argument("--served-model", help="与 --policy-endpoint 同用：vLLM 的 --served-model-name")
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
    if bool(config.get("policy_endpoint")) != bool(config.get("served_model")):
        parser.error("--policy-endpoint 与 --served-model 必须同时给出")
    if config.get("policy_endpoint") and (config.get("adapter_path") or config.get("few_shot_k")):
        parser.error("强模型参考只做零样本，不与 --adapter 或少样本同用")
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


def validate_inputs(config):
    tasks = load_task_ids(config["task_manifest"], scenario=config["scenario"], split="test")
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


def validate_eval_health(health, *, base_seed=None):
    if health.get("environment_version") != "task-scoped-v3-multisession":
        raise ValueError("incompatible environment protocol")
    if health.get("status") != "ok" or health.get("task_split") != "test":
        raise ValueError("evaluation requires a healthy explicit TEST-only endpoint; use port 5200")
    if base_seed is not None and health.get("evaluation_rng") != rng_contract(base_seed):
        raise ValueError("evaluation endpoint RNG strategy/base seed mismatch")


def main(argv=None) -> int:
    config = parse_config(argv)
    resume, dry_run = config.pop("resume"), config.pop("dry_run")
    reject_invalidated_run(config["output_dir"])
    task_ids, inputs = validate_inputs(config)
    if dry_run:
        print(json.dumps({"event": "dry_run", "config": config, "inputs": inputs,
                          "model_loaded": False, "environment_checked": False}, ensure_ascii=False, indent=2))
        return 0
    # Validate existing results before loading any weights. No environment is replayed.
    if resume:
        completed_rows(Path(config["output_dir"]) / "eval/episodes.jsonl", task_ids, config["scenario"],
                       base_seed=config["base_seed"])
    with TeacherEnvClient(config["endpoint"]) as env:
        health = env.health().payload
    validate_eval_health(health, base_seed=config["base_seed"] if config.get("formal_evaluation") else None)
    print(json.dumps({"event": "environment_health", "health": health}), flush=True)
    import torch
    from transformers import set_seed
    remote = config.get("policy_endpoint")
    if not remote and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise ValueError("formal evaluator requires one visible CUDA GPU; no CPU fallback")
    root = prepare_eval_run(config, inputs, resume=resume)
    set_seed(config["seed"])
    print(json.dumps({"event": "model_loading", "path": config["model_path"], "run": str(root)}), flush=True)
    if remote:  # 采样在 vLLM 服务端进行，不受本地 per-episode 种子控制（见 deviations）
        from training.remote_policy import OpenAICompatPolicy
        policy = OpenAICompatPolicy(remote, config["served_model"], GenerationConfig(**config["generation"]))
    else:
        policy = QwenPolicy(config["model_path"], tokenizer_path=config["tokenizer_path"] or config["model_path"],
                            adapter_path=config["adapter_path"], generation=GenerationConfig(**config["generation"]),
                            device_map={"": 0})
    if config.get("few_shot_k"):
        demos = few_shot_demonstrations(config, task_ids)
        if [d["task_id"] for d in demos] != inputs["few_shot_task_ids"]:
            raise ValueError("few-shot demonstrations changed since validation")
        policy = FewShotPolicy(policy, demos)
    summary = evaluate_policy(policy=policy, scenario=config["scenario"], task_ids=task_ids,
                              env_factory=lambda: TeacherEnvClient(config["endpoint"], expected_evaluation_rng=(
                                  rng_contract(config["base_seed"]) if config.get("formal_evaluation") else None)),
                              reward_alpha=config["reward_alpha"],
                              max_action_steps=config["max_action_steps"], output_dir=root / "eval", resume=resume,
                              base_seed=config["base_seed"], sampling_seed_strategy=config["sampling_seed_strategy"])
    append_metrics(root / "metrics.jsonl", {"event": "eval", **summary})
    print(json.dumps({"event": "summary", **summary}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
