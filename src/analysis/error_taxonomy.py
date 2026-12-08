"""购物智能体失败轨迹的分类体系（离线分析，只读 episodes.jsonl）。

每条 episode 归入且只归入一个主类别（primary），便于做成分布表；同时保留
全部维度标记（flags），便于统计“属性和规格同时错”这类组合。

主类别按“越早发生越优先”的顺序判定：

1. 过程失败（没有买到东西）
   - ``format_error``      输出不符合 ``Thought/Action`` 格式（malformed_action）
   - ``invalid_action``    动作格式对，但不在当前页面的可选操作里
   - ``context_limit``     对话过长，超出上下文窗口
   - ``step_limit_loop``   用满 30 步仍未购买，且出现重复动作循环
   - ``step_limit_wander`` 用满 30 步仍未购买，没有明显循环（搜索/浏览效率低）
2. 结果失败（买了，但买错）
   - ``wrong_category``    类目错误（r_category=0），属性/规格无从谈起
   - ``attribute_mismatch`` 类目对，属性未全部满足
   - ``option_mismatch``   类目、属性都对，规格（颜色/尺码等）未全部选对
   - ``over_budget``       其余都对，只是价格超出预算
   - ``other_unsuccessful`` 各分项都满分但 r_succ 仍为 0（评分实现的边角情况）
3. ``success``

只依赖评测已写出的公开字段（status、actions、reward_metrics 等），不读取
evaluator-only 的目标商品信息。
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from rewards.shopsim_reward import METRIC_KEYS

PROCESS_CATEGORIES = ("format_error", "invalid_action", "context_limit",
                      "step_limit_loop", "step_limit_wander")
OUTCOME_CATEGORIES = ("wrong_category", "attribute_mismatch", "option_mismatch",
                      "over_budget", "other_unsuccessful")
CATEGORIES = ("success", *OUTCOME_CATEGORIES, *PROCESS_CATEGORIES)

CATEGORY_LABELS_ZH = {
    "success": "成功",
    "wrong_category": "类目错误",
    "attribute_mismatch": "属性不符",
    "option_mismatch": "规格选错",
    "over_budget": "超出预算",
    "other_unsuccessful": "其他（分项满分但未成功）",
    "format_error": "输出格式错误",
    "invalid_action": "无效动作",
    "context_limit": "超出上下文",
    "step_limit_loop": "步数耗尽（重复循环）",
    "step_limit_wander": "步数耗尽（无明显循环）",
}

# 连续或总计重复同一动作达到该次数，视为陷入循环。
LOOP_REPEAT_THRESHOLD = 3


def _action_kind(action: str) -> str:
    action = action.strip().lower()
    return "search" if action.startswith("search[") else "click" if action.startswith("click[") else "other"


def behavior_flags(actions: Sequence[str]) -> dict[str, Any]:
    """从动作序列提取与成败无关的行为特征。"""
    normalized = [a.strip() for a in actions]
    counts = Counter(normalized)
    max_repeat = max(counts.values(), default=0)
    longest_run = run = 0
    for index, action in enumerate(normalized):
        run = run + 1 if index and action == normalized[index - 1] else 1
        longest_run = max(longest_run, run)
    kinds = Counter(_action_kind(a) for a in normalized)
    return {
        "steps": len(normalized),
        "search_count": kinds["search"],
        "click_count": kinds["click"],
        "distinct_searches": len({a for a in normalized if _action_kind(a) == "search"}),
        "max_repeat_of_one_action": max_repeat,
        "longest_identical_run": longest_run,
        "looping": max_repeat >= LOOP_REPEAT_THRESHOLD,
        "never_searched": kinds["search"] == 0,
    }


def outcome_flags(metrics: Mapping[str, float]) -> dict[str, bool]:
    """购买后各维度是否满足；未购买时全部为 False。"""
    finished = metrics.get("r_finish", 0.0) == 1.0
    return {
        "finished": finished,
        "category_ok": finished and metrics.get("r_category", 0.0) == 1.0,
        "attribute_ok": finished and metrics.get("r_attribute", 0.0) >= 1.0,
        "option_ok": finished and metrics.get("r_option", 0.0) >= 1.0,
        "price_ok": finished and metrics.get("r_price", 0.0) == 1.0,
    }


def classify_episode(row: Mapping[str, Any]) -> dict[str, Any]:
    """把一条 episodes.jsonl 记录归入主类别，并附带全部标记。"""
    status = str(row.get("status", ""))
    metrics = {key: float((row.get("reward_metrics") or {}).get(key, 0.0)) for key in METRIC_KEYS}
    behavior = behavior_flags([str(a) for a in row.get("actions") or []])
    outcome = outcome_flags(metrics)
    if metrics["r_succ"] == 1.0 or status == "success":
        primary = "success"
    elif status == "malformed_action":
        primary = "format_error"
    elif status in {"invalid_action", "invalid_action_exhausted", "server_state_uncertain"}:
        primary = "invalid_action"
    elif status == "loop_aborted":
        primary = "step_limit_loop"
    elif status == "context_limit":
        primary = "context_limit"
    elif not outcome["finished"]:
        # max_steps 以及其他未购买即结束的情况。
        primary = "step_limit_loop" if behavior["looping"] else "step_limit_wander"
    elif not outcome["category_ok"]:
        primary = "wrong_category"
    elif not outcome["attribute_ok"]:
        primary = "attribute_mismatch"
    elif not outcome["option_ok"]:
        primary = "option_mismatch"
    elif not outcome["price_ok"]:
        primary = "over_budget"
    else:
        primary = "other_unsuccessful"
    mismatches = [name for name, ok in (("category", outcome["category_ok"]),
                                        ("attribute", outcome["attribute_ok"]),
                                        ("option", outcome["option_ok"]),
                                        ("price", outcome["price_ok"]))
                  if outcome["finished"] and not ok]
    return {"task_id": str(row.get("task_id")), "status": status, "primary": primary,
            "mismatched_dimensions": mismatches, **behavior, **outcome,
            "r_strict": metrics["r_strict"], "r_loose": metrics["r_loose"]}


def load_episodes(path: str | Path) -> list[dict[str, Any]]:
    """读取评测输出目录（或 episodes.jsonl 文件本身）。"""
    path = Path(path)
    if path.is_dir():
        path = path / "eval" / "episodes.jsonl" if (path / "eval" / "episodes.jsonl").exists() else path / "episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"no episodes in {path}")
    ids = [str(r["task_id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate task_id in {path}")
    return rows


def summarize(classified: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    items = list(classified)
    total = len(items)
    primary = Counter(item["primary"] for item in items)
    finished = [item for item in items if item["finished"]]
    combos = Counter("+".join(item["mismatched_dimensions"]) for item in finished
                     if item["mismatched_dimensions"])

    def mean(key: str, subset: Sequence[Mapping[str, Any]]) -> float | None:
        return sum(float(x[key]) for x in subset) / len(subset) if subset else None

    return {
        "episodes": total,
        "primary_counts": {name: primary.get(name, 0) for name in CATEGORIES},
        "primary_rates": {name: primary.get(name, 0) / total for name in CATEGORIES} if total else {},
        "process_failure_rate": sum(primary[c] for c in PROCESS_CATEGORIES) / total if total else None,
        "outcome_failure_rate": sum(primary[c] for c in OUTCOME_CATEGORIES) / total if total else None,
        # 买到东西的 episode 中各维度的失败比例（可多选）。
        "finished_mismatch_rates": {
            dim: (sum(dim in x["mismatched_dimensions"] for x in finished) / len(finished)) if finished else None
            for dim in ("category", "attribute", "option", "price")},
        "finished_mismatch_combinations": dict(combos.most_common()),
        "looping_rate": mean("looping", items),
        "never_searched_rate": mean("never_searched", items),
        "mean_steps": mean("steps", items),
        "mean_distinct_searches": mean("distinct_searches", items),
    }


def transition_matrix(before: Sequence[Mapping[str, Any]],
                      after: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """同一批任务上两种方法（如 Base→SFT）的类别迁移，只统计共同任务。"""
    left = {x["task_id"]: x["primary"] for x in before}
    right = {x["task_id"]: x["primary"] for x in after}
    common = sorted(set(left) & set(right))
    matrix = Counter((left[t], right[t]) for t in common)
    return {
        "common_tasks": len(common),
        "fixed": sum(left[t] != "success" and right[t] == "success" for t in common),
        "broken": sum(left[t] == "success" and right[t] != "success" for t in common),
        "matrix": {f"{a}->{b}": n for (a, b), n in sorted(matrix.items())},
    }


def markdown_report(summaries: Mapping[str, Mapping[str, Any]],
                    transitions: Mapping[str, Mapping[str, Any]] | None = None) -> str:
    """多个方法并排的中文 Markdown 表，可直接放进论文草稿。"""
    names = list(summaries)
    lines = ["# 错误分析", "", "## 主类别分布（占全部 episode 的比例）", "",
             "| 类别 | " + " | ".join(names) + " |",
             "|---|" + "---:|" * len(names)]
    for category in CATEGORIES:
        cells = []
        for name in names:
            s = summaries[name]
            cells.append(f"{s['primary_rates'][category]:.1%} ({s['primary_counts'][category]})")
        lines.append(f"| {CATEGORY_LABELS_ZH[category]} | " + " | ".join(cells) + " |")
    lines += ["", "## 行为与维度指标", "", "| 指标 | " + " | ".join(names) + " |",
              "|---|" + "---:|" * len(names)]

    def fmt(value: Any, pct: bool = True) -> str:
        return "—" if value is None else (f"{value:.1%}" if pct else f"{value:.2f}")

    rows = [("过程失败率", "process_failure_rate", True), ("结果失败率", "outcome_failure_rate", True),
            ("重复循环比例", "looping_rate", True), ("从未搜索比例", "never_searched_rate", True),
            ("平均步数", "mean_steps", False), ("平均不同搜索词数", "mean_distinct_searches", False)]
    for label, key, pct in rows:
        lines.append(f"| {label} | " + " | ".join(fmt(summaries[n][key], pct) for n in names) + " |")
    for dim, label in (("category", "已购买中类目错"), ("attribute", "已购买中属性错"),
                       ("option", "已购买中规格错"), ("price", "已购买中超预算")):
        lines.append(f"| {label} | " + " | ".join(
            fmt(summaries[n]["finished_mismatch_rates"][dim]) for n in names) + " |")
    if transitions:
        lines += ["", "## 方法间迁移（同一批任务）", ""]
        for label, t in transitions.items():
            lines.append(f"- **{label}**：共同任务 {t['common_tasks']}，修复 {t['fixed']}，退化 {t['broken']}")
    return "\n".join(lines) + "\n"
