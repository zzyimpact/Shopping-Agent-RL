#!/usr/bin/env python3
"""跨后端合并同一逻辑评测的分段（Phase I 收尾：Direct GRPO 的 Ascend 前缀 + sulab NVIDIA 续评）。

规则在启动续评前写定，见 collab/phase1-closeout/STATUS.md 2026-12-01 ~19:30「Direct 跨后端合并规则」条：
- 各段 config 只允许 PATH_KEYS（机器相关路径）与 output_dir/start_index 不同，inputs 只允许
  model_path/tokenizer_path 不同；
- 每段给出实际加载的 adapter 目录，其 adapter_model.safetensors 的 SHA-256 必须等于 --adapter-sha256；
- --manifest 的 SHA-256 必须等于各段记录的 task_manifest_sha256；
- 通过后把路径字段换成规范值，写入只读视图，交给 merge_eval_shards.merge() 按原规则合并
  （覆盖、题序、逐题种子、按起点归属取舍，不看得分），指标从逐题记录重算；
- merge.json 另记各段真实目录、后端标签、代码版本、依赖版本、原始路径与分段指标。原分段不改。

用法：merge_cross_backend_eval.py --output-dir OUT --manifest TEST.json --adapter-sha256 HEX \\
        --part DIR BACKEND ADAPTER_DIR [--part ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from merge_eval_shards import merge, read_jsonl
from training.eval import evaluation_summary
from training.runtime import sha256_file

PATH_KEYS = ("model_path", "adapter_path", "task_manifest")
INPUT_PATH_KEYS = ("model_path", "tokenizer_path")
RULE_REF = "collab/phase1-closeout/STATUS.md#2026-12-01-1930-direct-merge-rule"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_view(part: Path, view: Path, *, manifest: Path, manifest_sha: str, adapter_sha: str) -> dict:
    """核对一段并写出路径规范化的视图目录，返回该段的来源记录。"""
    recorded = json.loads((part / "run_manifest.json").read_text())
    config = json.loads((part / "config.json").read_text())
    if recorded["identity"]["config"] != config:
        raise ValueError(f"{part}: config.json differs from run_manifest identity")
    inputs = recorded["identity"]["inputs"]
    if inputs.get("task_manifest_sha256") != manifest_sha:
        raise ValueError(f"{part}: task manifest sha256 differs from --manifest")
    canonical = {"model_path": f"<base model: inputs.model_config_sha256={inputs['model_config_sha256']}>",
                 "adapter_path": f"<adapter_model.safetensors sha256={adapter_sha}>",
                 "task_manifest": str(manifest)}
    norm_config = {**config, **{k: canonical[k] for k in PATH_KEYS if k in config}}
    norm_inputs = {**inputs, **{k: canonical["model_path"] for k in INPUT_PATH_KEYS if k in inputs}}
    view.mkdir()
    (view / "eval").symlink_to((part / "eval").resolve())
    (view / "config.json").write_text(json.dumps(norm_config))
    (view / "run_manifest.json").write_text(json.dumps(
        {"identity": {"config": norm_config, "inputs": norm_inputs}, "git_commit": recorded["git_commit"]}))
    for name in ("abort_status.json", "invalidation.json", "audit_status.json"):
        if (part / name).exists():  # 与 merge() 内的检查一致，但它只看得到视图目录
            raise ValueError(f"{part}: invalidated run ({name})")
    return {"dir": str(part), "git_commit": recorded["git_commit"], "git_dirty": recorded.get("git_dirty"),
            "dependencies": recorded.get("dependencies"),
            "original_paths": {k: config.get(k) for k in (*PATH_KEYS, "output_dir")},
            "original_input_paths": {k: inputs.get(k) for k in INPUT_PATH_KEYS}}


def merge_cross_backend(parts: list[tuple[Path, str, Path]], output: Path, *, manifest: Path,
                        adapter_sha256: str) -> dict:
    manifest_sha = sha256_file(manifest)
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        views = []
        for i, (part, backend, adapter_dir) in enumerate(parts):
            actual = file_sha256(Path(adapter_dir) / "adapter_model.safetensors")
            if actual != adapter_sha256:
                raise ValueError(f"{part}: adapter sha256 {actual} != {adapter_sha256}")
            view = Path(tmp) / f"part{i}"
            record = normalized_view(Path(part), view, manifest=manifest, manifest_sha=manifest_sha,
                                     adapter_sha=adapter_sha256)
            records.append({**record, "backend": backend, "adapter_checked_at": str(adapter_dir),
                            "adapter_sha256": actual})
            views.append(view)
        summary = merge(views, output)
    meta = json.loads((output / "merge.json").read_text())
    by_view = {Path(s["dir"]).name: s for s in meta["sources"]}
    episodes = read_jsonl(output / "eval/episodes.jsonl")
    for i, record in enumerate(records):
        source = by_view[f"part{i}"]
        lo, hi = source["range"]
        rows = [r for r in episodes if lo <= r["manifest_index"] < hi]
        seg = evaluation_summary(rows, scenario=summary["scenario"], reward_alpha=summary["reward_alpha"],
                                 expected=hi - lo, invocation_s=0.0, errors=[])
        record.update(range=source["range"], episodes_sha256=source["episodes_sha256"],
                      segment_metrics=seg["metrics"], segment_status_counts=seg["status_counts"])
    records.sort(key=lambda r: r["range"][0])
    meta["sources"] = records
    meta["cross_backend"] = {"backends": sorted({r["backend"] for r in records}), "rule": RULE_REF,
                             "normalized_config_keys": list(PATH_KEYS),
                             "normalized_input_keys": list(INPUT_PATH_KEYS),
                             "note": "mixed-backend 评测：同一 adapter、清单、逐题种子与评测配置，"
                                     "不同设备段不保证逐 token 一致；不是同设备严格复现"}
    (output / "merge.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--part", nargs=3, action="append", required=True,
                        metavar=("DIR", "BACKEND", "ADAPTER_DIR"))
    args = parser.parse_args(argv)
    parts = [(Path(d), b, Path(a)) for d, b, a in args.part]
    summary = merge_cross_backend(parts, args.output_dir, manifest=args.manifest.resolve(),
                                  adapter_sha256=args.adapter_sha256)
    print(json.dumps({k: summary[k] for k in ("episodes", "complete", "metrics")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
