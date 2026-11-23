#!/usr/bin/env python3
"""T-005/T-014/T-013 固定 128 题交接报告：多个模型的结果、配对比较、训练摘要、运行清单与审计。

只读评测目录（及可选的 SFT 训练目录），输出中文 Markdown 与 JSON，不加载模型、不连接环境：

    python3 scripts/fixed128_report.py --task-manifest eval_128_single_persona.json \\
        --run E0=<目录> --run SFT-25=<目录> ... --compare E0:SFT-25 ... \\
        --train SFT-25=<训练目录> ... --out-md report.md --out-json report.json

置信区间：按题自助法 95% 区间（10000 次，种子 0），所有模型、所有指标共用同一组重抽样下标，
配对差直接取同一次重抽样的差；r_succ 另做精确 McNemar 检验。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from full_test_report import CONFIG_KEYS, METRICS, bootstrap, ci, jsonl, mcnemar, sha256

DIAGNOSTICS = ("mean_steps", "mean_generated_tokens", "mean_input_tokens", "mean_wall_time_s",
               "invalid_action_count", "malformed_action_count", "context_limit_count", "max_steps_count")
# 评测配置中随运行而变、不影响评测语义的键
VOLATILE = {"model_path", "tokenizer_path", "adapter_path", "output_dir", "task_manifest", "endpoint"}


def fmt_ci(x) -> str:
    return f"[{x[0]:.3f}, {x[1]:.3f}]"


def audit_eval(name: str, d: Path, tasks: list[dict], manifest_sha: str) -> tuple[dict, list[dict]]:
    rows = sorted(jsonl(d / "eval/episodes.jsonl"), key=lambda r: r["manifest_index"])
    summary = json.loads((d / "eval/summary.json").read_text())
    config = json.loads((d / "config.json").read_text())
    manifest = json.loads((d / "run_manifest.json").read_text())
    inputs = manifest["identity"]["inputs"]
    ids = [t["task_id"] for t in tasks]
    events = Counter(e.get("event") for e in jsonl(d / "metrics.jsonl"))
    checks = {
        "summary_complete": summary["complete"] and summary["episodes"] == len(tasks),
        "manifest_index_0_to_n_once": [r["manifest_index"] for r in rows] == list(range(len(tasks))),
        "task_order_matches_manifest": [r["task_id"] for r in rows] == ids,
        "episode_seed_is_index_plus_base": all(r["episode_seed"] == r["manifest_index"] + config["base_seed"] for r in rows),
        "metrics_equal_episode_means": all(abs(sum(r["reward_metrics"][m] for r in rows) / len(rows)
                                               - summary["metrics"][m]) < 1e-9 for m in METRICS),
        "task_ids_sha256_matches": hashlib.sha256("\n".join(ids).encode()).hexdigest() == inputs["task_ids_sha256"],
        "task_manifest_sha256_matches": inputs["task_manifest_sha256"] == manifest_sha,
    }
    info = {"name": name, "dir": d.parent.name if d.name == "run" else d.name,
            "git_commit": manifest["git_commit"][:7], "git_dirty": manifest["git_dirty"],
            "dependencies": manifest.get("dependencies"), "adapter_path": config.get("adapter_path"),
            "config": {k: config.get(k) for k in CONFIG_KEYS}, "config_full": config, "inputs": inputs,
            "starts": events.get("start", 0) + events.get("eval_start", 0),
            "resumes": events.get("eval_resume", 0) + events.get("resume", 0),
            "errors": [e.get("error_type") for e in jsonl(d / "eval/errors.jsonl")],
            "summary": {k: summary[k] for k in ("episodes", "complete", "status_counts", "metrics")},
            "diagnostics": summary["diagnostics"], "checks": checks}
    return info, rows


def train_summary(name: str, d: Path) -> dict:
    manifest = json.loads((d / "run_manifest.json").read_text())
    cfg, inputs = manifest["identity"]["config"], manifest["identity"]["inputs"]
    contract = cfg.get("sft_runtime_contract", {})
    rows = [r for r in jsonl(d / "metrics.jsonl") if r.get("event") == "sft"]
    logged = [{"step": r["step"], "loss": r["loss"], "mean_token_accuracy": r.get("mean_token_accuracy")}
              for r in rows if "loss" in r]
    final = next((r for r in reversed(rows) if "train_loss" in r), {})
    starts = [r for r in jsonl(d / "metrics.jsonl") if r.get("event") == "start"]
    return {"name": name, "dir": d.parent.name if d.name == "run" else d.name,
            "git_commit": manifest["git_commit"][:7], "git_dirty": manifest["git_dirty"],
            "contract": contract.get("name"), "selected_count": inputs.get("selected_count"),
            "selection_manifest_sha256": inputs.get("selection_manifest_sha256"),
            "formal_total_updates": contract.get("formal_total_updates"), "sft": cfg.get("sft"),
            "final_step": final.get("step"), "train_loss": final.get("train_loss"),
            "train_runtime_h": (final.get("train_runtime") or 0) / 3600, "num_tokens": final.get("num_tokens"),
            "final_mean_token_accuracy": final.get("mean_token_accuracy"), "logged": logged,
            "starts": len(starts), "resumed_from": [s.get("resume_from_checkpoint") for s in starts if s.get("resume_from_checkpoint")],
            "complete": (d / "checkpoints/final/adapter_config.json").is_file()
                        and final.get("step") == contract.get("formal_total_updates")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="NAME=评测目录（按表格顺序）")
    ap.add_argument("--compare", action="append", default=[], help="A:B，报告 B−A 的配对差")
    ap.add_argument("--train", action="append", default=[], help="NAME=SFT 训练目录（可选）")
    ap.add_argument("--exempt", action="append", default=[],
                    help="NAME：不参与基础模型与核心评测配置一致性检查（如强模型参考、诊断运行），逐题审计照做")
    ap.add_argument("--task-manifest", required=True, type=Path)
    ap.add_argument("--title", default="固定 128 题结果")
    ap.add_argument("--out-md", required=True, type=Path)
    ap.add_argument("--out-json", required=True, type=Path)
    args = ap.parse_args(argv)
    doc = json.loads(args.task_manifest.read_text())
    tasks = doc.get("tasks", doc) if isinstance(doc, dict) else doc
    manifest_sha = sha256(args.task_manifest)
    runs = [item.partition("=")[::2] for item in args.run]
    infos, rows = zip(*(audit_eval(n, Path(p), tasks, manifest_sha) for n, p in runs))
    names = [i["name"] for i in infos]
    pos = {n: k for k, n in enumerate(names)}
    report = {"task_manifest_sha256": manifest_sha, "task_count": len(tasks), "runs": [], "metrics": {},
              "comparisons": [], "training": []}

    cols = [[r["reward_metrics"][m] for r in rows[k]] for k in range(len(names)) for m in METRICS]
    boot = bootstrap(cols)  # 所有模型、所有指标共用同一组重抽样下标
    col = lambda k, m: k * len(METRICS) + METRICS.index(m)
    for k, n in enumerate(names):
        report["metrics"][n] = {m: {"mean": sum(cols[col(k, m)]) / len(tasks), "ci": ci(boot[col(k, m)])} for m in METRICS}

    lines = [f"# {args.title}（single_persona，{len(tasks)} 题）", "",
             "由 `scripts/fixed128_report.py` 生成，只读评测产物。括号内为按题自助法 95% 区间（10000 次，种子 0），"
             "所有模型共用同一组重抽样下标。128 题的 r_succ 标准误约 0.03–0.04，相差 0.05 以内的结果不应解读为差异。", "",
             "## 主要结果", "", "| 模型 | " + " | ".join(METRICS) + " |", "|---|" + "---:|" * len(METRICS)]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(f"{report['metrics'][n][m]['mean']:.3f}" for m in METRICS) + " |")
    lines += ["", "| 模型 | r_succ 95% CI | r_strict 95% CI | r_loose 95% CI | r_finish 95% CI |", "|---|---|---|---|---|"]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(fmt_ci(report["metrics"][n][m]["ci"]) for m in METRICS[:4]) + " |")

    if args.compare:
        lines += ["", "## 配对比较", "", "Δ = B − A，区间为配对自助法 95% 区间；McNemar 为 r_succ 精确检验（只看两者结果不同的题）。", "",
                  "| A → B | Δ r_succ | 95% CI | Δ r_strict | 95% CI | Δ r_loose | 95% CI | Δ r_finish | 95% CI | 仅 A 成功 | 仅 B 成功 | McNemar p |",
                  "|---|---:|---|---:|---|---:|---|---:|---|---:|---:|---:|"]
    for item in args.compare:
        a, b = item.split(":")
        ka, kb = pos[a], pos[b]
        entry = {"a": a, "b": b}
        cells = []
        for m in METRICS:
            diff = [y - x for x, y in zip(boot[col(ka, m)], boot[col(kb, m)])]
            delta = report["metrics"][b][m]["mean"] - report["metrics"][a][m]["mean"]
            entry[m] = {"delta": delta, "ci": ci(diff)}
            if m in METRICS[:4]:
                cells += [f"{delta:+.3f}", fmt_ci(ci(diff))]
        succ = [(x["reward_metrics"]["r_succ"] >= 1, y["reward_metrics"]["r_succ"] >= 1) for x, y in zip(rows[ka], rows[kb])]
        only_a, only_b = sum(x and not y for x, y in succ), sum(y and not x for x, y in succ)
        entry["mcnemar_r_succ"] = {"both": sum(x and y for x, y in succ), "only_a": only_a, "only_b": only_b,
                                   "p_exact": mcnemar(only_a, only_b)}
        report["comparisons"].append(entry)
        lines.append(f"| {a} → {b} | " + " | ".join(cells) + f" | {only_a} | {only_b} | {entry['mcnemar_r_succ']['p_exact']:.3g} |")

    if args.train:
        trains = [train_summary(n, Path(p)) for n, p in (t.partition("=")[::2] for t in args.train)]
        report["training"] = trains
        lines += ["", "## SFT 训练", "", "超参数相同（LoRA r 8 / α 16，q/k/v/o，学习率 1e-5，有效批量 32，4 轮，上下文 32768），只改训练数据量。", "",
                  "| 模型 | 合同 | 样本数 | 更新步数 | 完成 | 最终 train_loss | 末次记录 loss | 末次 token 准确率 | 训练 token | 用时 (h) | 代码 | 训练目录 |",
                  "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|"]
        for t in trains:
            last = t["logged"][-1] if t["logged"] else {}
            lines.append(f"| {t['name']} | {t['contract']} | {t['selected_count']} | {t['formal_total_updates']} | "
                         f"{'是' if t['complete'] else '**否**'} | {t['train_loss']:.4f} | {last.get('loss', float('nan')):.4f} | "
                         f"{t['final_mean_token_accuracy']:.4f} | {t['num_tokens'] / 1e6:.1f}M | {t['train_runtime_h']:.2f} | "
                         f"`{t['git_commit']}`{'（dirty）' if t['git_dirty'] else ''} | `{t['dir']}` |")
        steps = sorted({r["step"] for t in trains for r in t["logged"]})
        lines += ["", "训练 loss（每 10 步记录一次）：", "", "| 步 | " + " | ".join(t["name"] for t in trains) + " |",
                  "|---:|" + "---:|" * len(trains)]
        for s in steps:
            vals = [next((f"{r['loss']:.4f}" for r in t["logged"] if r["step"] == s), "") for t in trains]
            lines.append(f"| {s} | " + " | ".join(vals) + " |")

    lines += ["", "## 终止状态", "", "| 状态 | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for s in sorted({s for i in infos for s in i["summary"]["status_counts"]}):
        lines.append(f"| {s} | " + " | ".join(str(i["summary"]["status_counts"].get(s, 0)) for i in infos) + " |")

    lines += ["", "## 按领域（r_succ）", "", "| 领域 | 题数 | " + " | ".join(names) + " |", "|---|---:|" + "---:|" * len(names)]
    by = defaultdict(list)
    for k, t in enumerate(tasks):
        by[t.get("domain", "")].append(k)
    report["by_domain_r_succ"] = {}
    for d, idx in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        vals = {n: sum(rows[pos[n]][k]["reward_metrics"]["r_succ"] for k in idx) / len(idx) for n in names}
        report["by_domain_r_succ"][d] = {"n": len(idx), **vals}
        lines.append(f"| {d} | {len(idx)} | " + " | ".join(f"{vals[n]:.3f}" for n in names) + " |")

    lines += ["", "## 运行诊断", "", "| 项目 | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for key in DIAGNOSTICS:
        lines.append(f"| {key} | " + " | ".join(f"{i['diagnostics'].get(key, float('nan')):.2f}" for i in infos) + " |")

    base = infos[0]["config_full"]
    lines += ["", "## 评测配置", "", f"下表取自 {names[0]} 的 config.json；其余模型与它的差异（路径类键除外）逐个列在后面。", "", "```json",
              json.dumps(infos[0]["config"], ensure_ascii=False, indent=2), "```", "",
              f"- 任务清单 sha256 `{manifest_sha}`，题号列表 sha256 `{infos[0]['inputs']['task_ids_sha256']}`。",
              f"- 基础模型 Qwen3-8B，config / index / tokenizer_config sha256：`{infos[0]['inputs']['model_config_sha256'][:16]}…` / "
              f"`{infos[0]['inputs']['model_index_sha256'][:16]}…` / `{infos[0]['inputs']['tokenizer_config_sha256'][:16]}…`。"]
    checked = [i for i in infos if i["name"] not in args.exempt]
    same_model = all(i["inputs"][k] == infos[0]["inputs"][k] for i in checked
                     for k in ("model_config_sha256", "model_index_sha256", "tokenizer_config_sha256"))
    if args.exempt:
        lines.append(f"- 不参与下面两项一致性检查（另换基础模型或改了评测配置，逐题审计照做）：{', '.join(args.exempt)}。")
    lines.append(f"- {'其余' if args.exempt else '所有'}模型的基础模型文件 sha256 一致：{'是' if same_model else '**否**'}。")
    same_cfg = True
    for i in infos:
        diff = sorted(k for k in set(base) | set(i["config_full"])
                      if k not in VOLATILE and base.get(k) != i["config_full"].get(k))
        i["config_diff_vs_first"] = {k: i["config_full"].get(k) for k in diff}
        if i["name"] not in args.exempt:
            same_cfg &= all(i["config"][k] == infos[0]["config"][k] for k in CONFIG_KEYS)
        lines.append(f"- {i['name']}：adapter `{i['adapter_path'] or '无（基础模型）'}`；"
                     f"与 {names[0]} 不同的配置键：{', '.join(f'`{k}`' for k in diff) or '无'}。")
    lines.append(f"- 核心评测配置（{', '.join(CONFIG_KEYS)}）{'除豁免运行外' if args.exempt else ''}全部一致："
                 f"{'是' if same_cfg else '**否**'}。")

    lines += ["", "## 运行清单与审计", "",
              "| 模型 | 目录 | 代码 | dirty | 启动/续跑 | errors.jsonl | " + " | ".join(infos[0]["checks"]) + " |",
              "|---|---|---|---|---|---|" + "---|" * len(infos[0]["checks"])]
    for i in infos:
        errs = ", ".join(f"{k}×{v}" for k, v in Counter(i["errors"]).items()) or "无"
        lines.append(f"| {i['name']} | `{i['dir']}` | `{i['git_commit']}` | {i['git_dirty']} | {i['starts']}/{i['resumes']} | {errs} | "
                     + " | ".join("通过" if v else "**未通过**" for v in i["checks"].values()) + " |")
    report["all_checks_pass"] = all(all(i["checks"].values()) for i in infos) and same_cfg and same_model
    lines += ["", f"全部审计项{'通过' if report['all_checks_pass'] else '**未全部通过**'}。"]
    for i in infos:
        i.pop("config_full")
    report["runs"] = list(infos)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n")
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"all_checks_pass={report['all_checks_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
