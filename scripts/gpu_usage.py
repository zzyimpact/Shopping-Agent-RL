#!/usr/bin/env python3
"""统计各 run 的 GPU 用时（论文“实验资源”一节用），输出 Markdown。只读 run 目录，不碰 GPU。

用法：python3 scripts/gpu_usage.py <runs 目录> > experiments/compute_usage.md
口径（每个 run 都是单卡）：
- 评测：episodes.jsonl 里各题 wall_time_s 之和（含生成与环境等待，不含模型加载、中断与排队）。
- SFT：metrics.jsonl 里 HF Trainer 的 train_runtime。
- GRPO：metrics.jsonl 里已完成各步的 rollout_wall_s + update_wall_s 之和（不含启动与保存）。
- 其他（早期准入/诊断，无结构化计时）：目录内文件最早与最晚修改时间之差，标“近似”。
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

FORMAL = {  # run 名 → 论文中的用途
    "sft-single-persona-full32k-4epochs-v1": "E1 SFT 训练",
    "base-single-persona-fixed128-sanitized-post32k-v1": "E0 fixed128 评测",
    "sft-single-persona-fixed128-sanitized-v1": "E1 fixed128 评测",
    "sulab-base-full-single_persona-seed1": "E0 完整测试集（主运行）",
    "sulab-base-full-single_persona-seed1-from823": "E0 完整测试集（分片）",
    "sulab-sft-full-single_persona-seed1": "E1 完整测试集（主运行）",
    "sulab-sft-full-single_persona-seed1-from860": "E1 完整测试集（分片）",
    "sulab-fewshot2-128-single_persona-seed1": "少样本基线 fixed128",
    "sulab-qwen38-27b-fp8-128-single_persona-seed1": "27B 强参照 fixed128（vLLM）",
    "sulab-qwen38-27b-fp8-128-tokens1024-diagnostic": "27B 放宽 1024 token 诊断（vLLM）",
    "project-grpo-g8k8-u50-v1-direct-single_persona-seed1": "GRPO Direct（G8/K8/50）",
    "project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1": "GRPO SFT-init（G8/K8/50）",
}
HARDWARE = {"AutoDL": "RTX PRO 6000 96 GB", "sulab": "RTX 4090 D 48 GB"}


def jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # 正在写的末行
                pass
    return rows


def machine(run: Path) -> str:
    try:
        model = json.loads((run / "run_manifest.json").read_text())["identity"]["config"].get("model_path") or ""
    except (OSError, KeyError, json.JSONDecodeError):
        model = ""
    if model.startswith("/home/sulabuser") or run.name.startswith(("sulab-", "project-grpo")):
        return "sulab"
    return "AutoDL"


def measure(run: Path) -> tuple[float, str, str]:
    """返回（秒、口径、进度说明）。"""
    episodes = jsonl(run / "eval/episodes.jsonl")
    if episodes:
        return sum(r.get("wall_time_s", 0) for r in episodes), "各题用时之和", f"{len(episodes)} 题"
    metrics = jsonl(run / "metrics.jsonl")
    runtime = [r["train_runtime"] for r in metrics if r.get("event") == "sft" and "train_runtime" in r]
    if runtime:
        return runtime[-1], "train_runtime", ""
    steps = {}
    for r in metrics:
        if r.get("event") == "rollout":
            steps.setdefault(r["update_index"] + 1, {})["rollout"] = r["rollout_wall_s"]
        elif r.get("event") == "update":
            steps.setdefault(r["step"], {})["update"] = r["update_wall_s"]
    done = [s for s in steps.values() if "rollout" in s and "update" in s]
    if done:
        return sum(s["rollout"] + s["update"] for s in done), "各步 rollout+update 之和", f"{len(done)} 步"
    times = [p.stat().st_mtime for p in run.rglob("*") if p.is_file()]
    return (max(times) - min(times) if times else 0.0), "近似（文件时间）", ""


def main(argv=None) -> int:
    runs = Path((argv or sys.argv[1:])[0])
    rows = []
    for run in sorted(p for p in runs.iterdir() if p.is_dir()):
        if run.name.endswith("-merged"):
            continue  # 合并目录只是拼接，不另计
        seconds, method, progress = measure(run)
        rows.append((run.name in FORMAL, machine(run), run.name, FORMAL.get(run.name, "工程准入/诊断"),
                     seconds / 3600, method, progress))
    now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    print(f"# GPU 用时统计\n\n由 `scripts/gpu_usage.py` 生成（{now}），口径见脚本说明；每个 run 都是单卡，"
          "1 小时即 1 GPU 小时。仍在运行的 run 只统计到生成时刻。\n")
    print("| 机器 | GPU |\n|---|---|")
    for name, gpu in HARDWARE.items():
        print(f"| {name} | {gpu} |")
    for formal, title in ((True, "正式实验"), (False, "工程准入与诊断")):
        print(f"\n## {title}\n\n| run | 用途 | 机器 | GPU 小时 | 口径 | 进度 |\n|---|---|---|---:|---|---|")
        for f, m, name, use, hours, method, progress in rows:
            if f == formal:
                shown = "未记录" if method.startswith("近似") and hours < 0.05 else f"{hours:.1f}"
                print(f"| `{name}` | {use} | {m} | {shown} | {method} | {progress} |")
    print("\n## 合计（GPU 小时）\n\n| 类别 | AutoDL | sulab | 合计 |\n|---|---:|---:|---:|")
    for formal, title in ((True, "正式实验"), (False, "工程准入与诊断")):
        by = {m: sum(r[4] for r in rows if r[0] == formal and r[1] == m) for m in HARDWARE}
        print(f"| {title} | {by['AutoDL']:.1f} | {by['sulab']:.1f} | {sum(by.values()):.1f} |")
    total = {m: sum(r[4] for r in rows if r[1] == m) for m in HARDWARE}
    print(f"| 全部 | {total['AutoDL']:.1f} | {total['sulab']:.1f} | {sum(total.values()):.1f} |")
    print("\n## 未计入\n\n"
          "- 模型加载、vLLM 容器启动、等卡排队，以及因中断丢弃、之后重跑的题；`-merged` 合并目录（只是拼接）。\n"
          "- T-012 Liger 正确性检查（sulab，分钟级，没有 run 目录）。\n"
          "- T-011 Mac MPS 测速（不是 GPU，见 `docs/MAC_EVAL_BENCHMARK.md`）；教师轨迹采集走付费 API，不占本项目 GPU。\n"
          "- 仍在运行的 GRPO 与完整测试集只统计到生成时刻，跑完后重新生成本文件。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
