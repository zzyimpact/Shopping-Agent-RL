#!/usr/bin/env python3
"""教师模型参考上限：统计正式采集中每个任务“第一次尝试”的 8 项指标与错误分布。

只读一个正式采集 run 目录（state.sqlite + attempts/*.json），不调用 API、
不连接环境。取 Pass A 中 attempt_ordinal=1 的尝试，相当于教师在这些 TRAIN
任务上“一次机会”的表现；基础设施中断（API/环境故障、取消）不计入分母。

注意：这些是 TRAIN 任务，与学生模型的 TEST 评测不是同一批题，只能作为
“同分布参考上限”。若要严格同题对比，需另花 API 额度让教师跑 fixed-128。

    python scripts/teacher_reference.py \
        --run-root /root/data/shopsim/teacher_raw/single_persona/formal-20260909T035508Z-17af7151 \
        --output /root/runs/shopsim-rl/analysis/teacher_reference_single_persona.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sqlite3
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis.error_taxonomy import classify_episode, summarize
from rewards.shopsim_reward import METRIC_KEYS

INFRA_STATUSES = {"infrastructure_interrupted", "provider_config_error", "provider_model_mismatch",
                  "environment_fatal_error", "cancelled", "in_progress"}
# 教师空回复按格式错误计，其余教师侧失败按“未购买”处理。
STATUS_ALIASES = {"teacher_empty_response": "malformed_action", "teacher_failure": "max_steps"}


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    if not total:
        return None
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centre - half, centre + half


def first_attempts(run_root: Path) -> tuple[list[dict], dict[str, int]]:
    db = sqlite3.connect(run_root / "state.sqlite")
    rows = db.execute("SELECT attempt_id, task_id, status, artifact_path, teacher_attempt "
                      "FROM attempts ORDER BY rowid").fetchall()
    chosen: dict[str, dict] = {}
    skipped = {"infrastructure": 0, "not_pass_a_first": 0}
    for _attempt_id, task_id, status, artifact_path, _ordinal in rows:
        if status in INFRA_STATUSES:
            skipped["infrastructure"] += 1
            continue
        record = json.loads((run_root / artifact_path).read_text(encoding="utf-8"))
        work = record.get("formal_work") or {}
        if work.get("pass") != "A" or work.get("attempt_ordinal") != 1 or task_id in chosen:
            skipped["not_pass_a_first"] += 1
            continue
        chosen[task_id] = {
            "task_id": task_id, "status": STATUS_ALIASES.get(record.get("status", status), record.get("status", status)),
            "actions": record.get("actions") or [],
            "reward_metrics": {k: float((record.get("reward_metrics") or {}).get(k, 0.0)) for k in METRIC_KEYS},
            "teacher_model": (record.get("teacher_config") or {}).get("model"),
        }
    return list(chosen.values()), skipped


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    episodes, skipped = first_attempts(Path(args.run_root))
    if not episodes:
        raise ValueError("no Pass A first attempts found")
    n = len(episodes)
    metrics = {k: sum(e["reward_metrics"][k] for e in episodes) / n for k in METRIC_KEYS}
    successes = sum(e["reward_metrics"]["r_succ"] == 1.0 for e in episodes)
    result = {
        "run_root": str(Path(args.run_root).resolve()), "split": "train", "attempt": "pass_a_first",
        "episodes": n, "skipped": skipped,
        "teacher_models": sorted({str(e["teacher_model"]) for e in episodes}),
        "metrics": metrics, "r_succ_wilson95": wilson(successes, n),
        "error_analysis": summarize(classify_episode(e) for e in episodes),
        "caveat": "TRAIN tasks, not the TEST fixed-128/full test; same-distribution reference only.",
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("episodes", "skipped", "teacher_models", "metrics",
                                             "r_succ_wilson95")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
