#!/usr/bin/env python3
"""T-011：独立 MPS 轨迹测速；复用正式 rollout，不产出正式实验结论。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from env.teacher_env_client import TeacherEnvClient
from training.eval import evaluate_policy, load_task_ids
from training.policy import QwenPolicy
from training.runtime import dependency_versions, load_config, model_metadata, sha256_file
from eval_policy import validate_eval_health
from training.policy import GenerationConfig


def select_samples(rows, task_ids):
    """按历史最终上下文长度分三层，每层取 1/4、3/4 位置；不看奖励。"""
    if len(rows) < 6 or len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("历史轨迹至少六条且 task_id 唯一")
    ordered = sorted(rows, key=lambda r: (r["full_trajectory_tokens"], r["task_id"]))
    selected = []
    for i, label in enumerate(("short", "medium", "long")):
        group = ordered[len(ordered)*i//3:len(ordered)*(i+1)//3]
        for position in (len(group)//4, 3*len(group)//4):
            row = group[position]
            selected.append({"task_id": row["task_id"], "stratum": label,
                             "weight": len(group)/len(ordered),
                             "original_manifest_index": task_ids.index(row["task_id"]),
                             "reference_tokens": row["full_trajectory_tokens"],
                             "reference_steps": row["steps"]})
    return selected


def extrapolate(rows):
    result = {}
    for model in ("base", "sft"):
        strata = {}
        for label in ("short", "medium", "long"):
            group = [r for r in rows if r["model"] == model and r["stratum"] == label]
            if len(group) != 2:
                break
            times = [r["wall_time_s"] for r in group]
            strata[label] = {"mean_s": sum(times)/len(times), "min_s": min(times),
                              "max_s": max(times), "weight": group[0]["weight"]}
        if len(strata) == 3:
            result[model] = {"strata": strata, **{
                key: 1343*sum(s[field]*s["weight"] for s in strata.values())/3600
                for key, field in (("hours", "mean_s"), ("sample_low_hours", "min_s"),
                                   ("sample_high_hours", "max_s"))}}
    if len(result) == 2:
        result["total_hours_2686"] = result["base"]["hours"] + result["sft"]["hours"]
    result["caveat"] = "历史128题长度分层作为全量代理；上下界仅样本敏感性，非置信区间；含SSH环境延迟，不含安装下载及模型加载。"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--endpoint", default="http://127.0.0.1:55201")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--models", nargs="+", choices=("base", "sft"), default=["base", "sft"],
                   help="可只测 SFT，自身历史长度分层不必沿用 Base")
    args = p.parse_args()
    tasks = load_task_ids(args.manifest, scenario="single_persona", split="test")
    refs = [json.loads(line) for line in Path(args.reference).read_text().splitlines()]
    samples = select_samples(refs, tasks)
    generation = load_config(Path(__file__).resolve().parents[1]/"configs/training/eval_formal.yaml")["generation"]
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    plan = {"diagnostic_only": True, "merge_into_formal_results": False,
            "backend": "pytorch-2.14.1-mps-bfloat16", "generation": generation,
            "manifest_sha256": sha256_file(args.manifest),
            "reference_sha256": sha256_file(args.reference), "samples": samples}
    plan_file = root / "plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise ValueError("测速计划变化，请使用新目录")
    plan_file.write_text(json.dumps(plan, ensure_ascii=False, indent=2)+"\n")
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    import torch
    import httpx
    if torch.__version__.split("+")[0] != "2.14.1":
        raise RuntimeError("本机长上下文测速要求 torch==2.14.1；旧版 MPS 已实测 OOM")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS GPU 不可用；不退回 CPU")
    torch.set_num_threads(8)
    torch.mps.set_per_process_memory_fraction(0.8)
    def env_factory():
        return TeacherEnvClient(args.endpoint, client=httpx.Client(timeout=180, trust_env=False))

    with env_factory() as env:
        validate_eval_health(env.health().payload, base_seed=1)
    metadata = {"dependencies": dependency_versions(), "torch": torch.__version__,
                **model_metadata(args.model_path, args.model_path),
                "adapter_sha256": sha256_file(Path(args.adapter)/"adapter_model.safetensors")}
    runtime_file = root/"runtime.json"
    if runtime_file.exists() and json.loads(runtime_file.read_text()) != metadata:
        raise ValueError("测速模型、adapter 或依赖变化，请使用新目录")
    runtime_file.write_text(json.dumps(metadata, indent=2)+"\n")
    measurements = []
    for name, adapter in (("base", None), ("sft", args.adapter)):
        if name not in args.models:
            continue
        started = time.monotonic()
        policy = QwenPolicy(args.model_path, adapter_path=adapter, device_map={"": "mps"},
                            generation=GenerationConfig(**generation))
        torch.mps.synchronize()
        print(json.dumps({"event": "loaded", "model": name, "seconds": time.monotonic()-started}), flush=True)
        for sample in samples:
            out = root/name/sample["task_id"]
            # 每题独立调用，base_seed 使用原完整清单索引，保持 episode_seed。
            evaluate_policy(policy=policy, scenario="single_persona", task_ids=[sample["task_id"]],
                            env_factory=env_factory,
                            output_dir=out, resume=(out/"episodes.jsonl").exists(),
                            base_seed=1+sample["original_manifest_index"], max_action_steps=30)
            row = json.loads((out/"episodes.jsonl").read_text().splitlines()[0])
            measurements.append({**sample, **row, "model": name})
            (root/"measurements.json").write_text(json.dumps(measurements, indent=2)+"\n")
            (root/"estimate.json").write_text(json.dumps(extrapolate(measurements), ensure_ascii=False, indent=2)+"\n")
        del policy
        import gc
        gc.collect()
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
