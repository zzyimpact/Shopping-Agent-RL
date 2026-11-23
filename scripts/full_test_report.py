#!/usr/bin/env python3
"""T-004/T-013 完整测试集交接报告：E0 / E1 合并后的结果汇总、置信区间、按领域拆分、运行清单与审计。

只读合并目录及 merge.json 指向的各段目录，输出中文 Markdown 与 JSON，不加载模型、不连接环境：

    python3 scripts/full_test_report.py --run E0=<base 合并目录> --run E1=<sft 合并目录> \\
        --task-manifest <test_single_persona.json> --out-md report.md --out-json report.json

置信区间：按题配对自助法（10000 次，种子 0），两模型共用同一组重抽样下标；r_succ 另做精确 McNemar 检验。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import comb
from pathlib import Path
import random

METRICS = ("r_succ", "r_strict", "r_loose", "r_finish", "r_category", "r_attribute", "r_option", "r_price")
CONFIG_KEYS = ("generation", "seed", "base_seed", "max_action_steps", "reward_alpha", "formal_evaluation",
               "sampling_seed_strategy", "environment_rng_strategy", "context_boundary_strategy",
               "upstream_reference_commit", "fixed_128")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap(columns: list[list[float]], n: int = 10000, seed: int = 0) -> list[list[float]]:
    """columns 等长；返回每列的重抽样均值序列（共用下标，便于配对差）。"""
    rng, size = random.Random(seed), len(columns[0])
    out = [[] for _ in columns]
    for _ in range(n):
        idx = [rng.randrange(size) for _ in range(size)]
        for k, col in enumerate(columns):
            out[k].append(sum(col[i] for i in idx) / size)
    return out


def ci(values: list[float]) -> tuple[float, float]:
    s = sorted(values)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


def mcnemar(b: int, c: int) -> float:
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def audit(name: str, merged: Path, tasks: list[dict], segments_root: Path | None = None) -> tuple[dict, list[dict]]:
    rows = jsonl(merged / "eval/episodes.jsonl")
    summary = json.loads((merged / "eval/summary.json").read_text())
    merge = json.loads((merged / "merge.json").read_text())
    config = json.loads((merged / "config.json").read_text())
    ids = [t["task_id"] for t in tasks]
    checks = {
        "summary_complete": summary["complete"] and summary["episodes"] == len(tasks),
        "manifest_index_0_to_n_once": sorted(r["manifest_index"] for r in rows) == list(range(len(tasks))),
        "task_order_matches_manifest": [r["task_id"] for r in sorted(rows, key=lambda r: r["manifest_index"])] == ids,
        "episode_seed_is_index_plus_base": all(r["episode_seed"] == r["manifest_index"] + config["base_seed"] for r in rows),
        "metrics_equal_episode_means": all(abs(sum(r["reward_metrics"][m] for r in rows) / len(rows)
                                               - summary["metrics"][m]) < 1e-9 for m in METRICS),
        "task_ids_sha256_matches": hashlib.sha256("\n".join(ids).encode()).hexdigest()
                                   == merge["inputs"]["task_ids_sha256"],
    }
    segments = []
    for src in merge["sources"]:
        d = Path(src["dir"])
        if segments_root:  # Release 解压后的布局：<root>/<运行名>/run/
            d = segments_root / d.name / "run"
        manifest = json.loads((d / "run_manifest.json").read_text())
        seg_rows = jsonl(d / "eval/episodes.jsonl")
        lo, hi = src["range"]
        events = Counter(e.get("event") for e in jsonl(d / "metrics.jsonl"))
        segments.append({
            "dir": Path(src["dir"]).name, "range": [lo, hi], "git_commit": src["git_commit"][:7],
            "git_dirty": manifest.get("git_dirty"), "episodes_recorded": len(seg_rows),
            "episodes_used": sum(lo <= r["manifest_index"] < hi for r in seg_rows),
            "episodes_discarded_beyond_range": sum(r["manifest_index"] >= hi for r in seg_rows),
            "episodes_sha256_matches": sha256(d / "eval/episodes.jsonl") == src["episodes_sha256"],
            "starts": events.get("start", 0) + events.get("eval_start", 0),
            "resumes": events.get("eval_resume", 0) + events.get("resume", 0),
            "errors": [e.get("error_type") for e in jsonl(d / "eval/errors.jsonl")],
        })
    checks["segment_episodes_sha256_match"] = all(s["episodes_sha256_matches"] for s in segments)
    info = {"name": name, "dir": (merged.parent if merged.name == "run" else merged).name, "config": {k: config.get(k) for k in CONFIG_KEYS},
            "adapter_path": config.get("adapter_path"), "inputs": merge["inputs"],
            "summary": {k: summary[k] for k in ("episodes", "complete", "status_counts", "metrics")},
            "diagnostics": summary["diagnostics"], "segments": segments, "checks": checks}
    return info, sorted(rows, key=lambda r: r["manifest_index"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="NAME=合并目录，恰好两个（先基线）")
    ap.add_argument("--task-manifest", required=True, type=Path)
    ap.add_argument("--segments-root", type=Path, help="分段目录所在根（Release 解压目录）；缺省用 merge.json 里的绝对路径")
    ap.add_argument("--out-md", required=True, type=Path)
    ap.add_argument("--out-json", required=True, type=Path)
    args = ap.parse_args(argv)
    doc = json.loads(args.task_manifest.read_text())
    tasks = doc.get("tasks", doc) if isinstance(doc, dict) else doc
    runs = [item.partition("=")[::2] for item in args.run]
    infos, rows = zip(*(audit(n, Path(p), tasks, args.segments_root) for n, p in runs))
    (a, b), (ra, rb) = [i["name"] for i in infos], rows
    report = {"task_manifest_sha256": sha256(args.task_manifest), "runs": list(infos), "metrics": {}}

    lines = [f"# 完整测试集结果：{a} 与 {b}（single_persona，{len(tasks)} 题）", "",
             "由 `scripts/full_test_report.py` 生成，只读评测产物。置信区间为按题配对自助法 95% 区间"
             "（10000 次，种子 0）；Δ 为两者之差。", "", "## 主要结果", "",
             f"| 指标 | {a} | {a} 95% CI | {b} | {b} 95% CI | Δ ({b}−{a}) | Δ 95% CI |", "|---|---:|---|---:|---|---:|---|"]
    cols = [[r["reward_metrics"][m] for r in rs] for m in METRICS for rs in (ra, rb)]
    boot = bootstrap(cols)  # 所有指标共用同一组重抽样下标
    for k, m in enumerate(METRICS):
        ca, cb = cols[2 * k], cols[2 * k + 1]
        sa, sb = boot[2 * k], boot[2 * k + 1]
        diff = [y - x for x, y in zip(sa, sb)]
        ma, mb = sum(ca) / len(ca), sum(cb) / len(cb)
        report["metrics"][m] = {a: ma, b: mb, f"{a}_ci": ci(sa), f"{b}_ci": ci(sb), "delta": mb - ma, "delta_ci": ci(diff)}
        f = lambda x: f"[{x[0]:.3f}, {x[1]:.3f}]"
        lines.append(f"| {m} | {ma:.3f} | {f(ci(sa))} | {mb:.3f} | {f(ci(sb))} | {mb - ma:+.3f} | {f(ci(diff))} |")
    succ = [(x["reward_metrics"]["r_succ"] >= 1, y["reward_metrics"]["r_succ"] >= 1) for x, y in zip(ra, rb)]
    only_a, only_b = sum(x and not y for x, y in succ), sum(y and not x for x, y in succ)
    report["mcnemar_r_succ"] = {"both": sum(x and y for x, y in succ), f"only_{a}": only_a, f"only_{b}": only_b,
                                "p_exact": mcnemar(only_a, only_b)}
    lines += ["", f"r_succ 配对比较：两者都成功 {report['mcnemar_r_succ']['both']} 题，只有 {a} 成功 {only_a} 题，"
              f"只有 {b} 成功 {only_b} 题；精确 McNemar 检验 p = {report['mcnemar_r_succ']['p_exact']:.2e}。", "",
              "## 终止状态", "", f"| 状态 | {a} | {b} |", "|---|---:|---:|"]
    statuses = sorted(set(infos[0]["summary"]["status_counts"]) | set(infos[1]["summary"]["status_counts"]))
    for s in statuses:
        lines.append(f"| {s} | {infos[0]['summary']['status_counts'].get(s, 0)} | {infos[1]['summary']['status_counts'].get(s, 0)} |")

    lines += ["", "## 按领域（r_succ）", "", f"| 领域 | 题数 | {a} | {b} | Δ |", "|---|---:|---:|---:|---:|"]
    by = defaultdict(list)
    for t, x, y in zip(tasks, ra, rb):
        by[t.get("domain", "")].append((x["reward_metrics"]["r_succ"], y["reward_metrics"]["r_succ"]))
    report["by_domain_r_succ"] = {}
    for d, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        ma, mb = sum(x for x, _ in v) / len(v), sum(y for _, y in v) / len(v)
        report["by_domain_r_succ"][d] = {"n": len(v), a: ma, b: mb}
        lines.append(f"| {d} | {len(v)} | {ma:.3f} | {mb:.3f} | {mb - ma:+.3f} |")

    lines += ["", "## 运行诊断", "", f"| 项目 | {a} | {b} |", "|---|---:|---:|"]
    for k in ("mean_steps", "mean_generated_tokens", "mean_input_tokens", "mean_wall_time_s",
              "trajectories_per_hour", "generation_tokens_per_second", "invalid_action_count",
              "malformed_action_count", "context_limit_count", "max_steps_count"):
        lines.append(f"| {k} | {infos[0]['diagnostics'][k]:.2f} | {infos[1]['diagnostics'][k]:.2f} |")

    lines += ["", "## 评测配置", "", "两个模型的评测配置相同（下表取自合并目录的 config.json）：", "", "```json",
              json.dumps(infos[0]["config"], ensure_ascii=False, indent=2), "```", "",
              f"- 任务清单 sha256 `{report['task_manifest_sha256']}`，题号列表 sha256 `{infos[0]['inputs']['task_ids_sha256']}`。",
              f"- 基础模型 Qwen3-8B，config / index / tokenizer_config sha256："
              f"`{infos[0]['inputs']['model_config_sha256'][:16]}…` / `{infos[0]['inputs']['model_index_sha256'][:16]}…` / "
              f"`{infos[0]['inputs']['tokenizer_config_sha256'][:16]}…`。"]
    for i in infos:
        lines.append(f"- {i['name']} adapter：`{i['adapter_path'] or '无（基础模型）'}`。")
    same = all(infos[0]["config"][k] == infos[1]["config"][k] for k in CONFIG_KEYS)
    lines.append(f"- 两者配置一致：{'是' if same else '否'}。")

    lines += ["", "## 运行清单与审计", ""]
    for i in infos:
        lines += [f"### {i['name']}（`{i['dir']}`）", "",
                  "| 分段目录 | 题号区间 | 代码 | dirty | 记录题数 | 采用 | 越界丢弃 | 启动/续跑 | errors.jsonl | sha256 一致 |",
                  "|---|---|---|---|---:|---:|---:|---|---|---|"]
        for s in i["segments"]:
            errs = ", ".join(f"{k}×{v}" for k, v in Counter(s["errors"]).items()) or "无"
            lines.append(f"| `{s['dir']}` | [{s['range'][0]}, {s['range'][1]}) | `{s['git_commit']}` | {s['git_dirty']} | "
                         f"{s['episodes_recorded']} | {s['episodes_used']} | {s['episodes_discarded_beyond_range']} | "
                         f"{s['starts']}/{s['resumes']} | {errs} | {s['episodes_sha256_matches']} |")
        lines += ["", "| 审计项 | 结果 |", "|---|---|"] + [f"| {k} | {'通过' if v else '**未通过**'} |" for k, v in i["checks"].items()] + [""]
    report["all_checks_pass"] = all(all(i["checks"].values()) for i in infos) and same
    lines.append(f"全部审计项{'通过' if report['all_checks_pass'] else '**未全部通过**'}。")
    args.out_md.write_text("\n".join(lines) + "\n")
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"all_checks_pass={report['all_checks_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
