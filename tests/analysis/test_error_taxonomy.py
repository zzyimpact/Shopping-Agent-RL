import json

import pytest

from analysis.error_taxonomy import (CATEGORIES, behavior_flags, classify_episode, load_episodes,
                                     markdown_report, summarize, transition_matrix)
from scripts.analyze_errors import main


def metrics(**values):
    base = dict.fromkeys(("r_loose", "r_strict", "r_succ", "r_finish", "r_category",
                          "r_attribute", "r_option", "r_price"), 0.0)
    base.update(values)
    return base


def row(task_id, status, actions=(), **reward):
    return {"task_id": task_id, "scenario": "single_persona", "status": status,
            "actions": list(actions), "reward_metrics": metrics(**reward)}


BOUGHT = dict(r_finish=1.0, r_category=1.0, r_attribute=1.0, r_option=1.0, r_price=1.0)


@pytest.mark.parametrize("episode, expected", [
    (row("s", "success", r_succ=1.0, **BOUGHT), "success"),
    (row("f", "malformed_action"), "format_error"),
    (row("i", "invalid_action"), "invalid_action"),
    (row("c", "context_limit"), "context_limit"),
    (row("l", "max_steps", ["click[A]"] * 3), "step_limit_loop"),
    (row("w", "max_steps", ["search[a]", "click[A]", "search[b]"]), "step_limit_wander"),
    (row("cat", "terminal_unsuccessful", **{**BOUGHT, "r_category": 0.0}), "wrong_category"),
    (row("att", "terminal_unsuccessful", **{**BOUGHT, "r_attribute": 0.5, "r_option": 0.0}),
     "attribute_mismatch"),
    (row("opt", "terminal_unsuccessful", **{**BOUGHT, "r_option": 0.5}), "option_mismatch"),
    (row("pri", "terminal_unsuccessful", **{**BOUGHT, "r_price": 0.0}), "over_budget"),
    (row("odd", "terminal_unsuccessful", **BOUGHT), "other_unsuccessful"),
])
def test_primary_category_priority(episode, expected):
    assert classify_episode(episode)["primary"] == expected


def test_all_mismatched_dimensions_are_kept():
    result = classify_episode(row("x", "terminal_unsuccessful",
                                  **{**BOUGHT, "r_attribute": 0.5, "r_option": 0.0, "r_price": 0.0}))
    assert result["primary"] == "attribute_mismatch"
    assert result["mismatched_dimensions"] == ["attribute", "option", "price"]
    # 未购买时不判维度错误。
    assert classify_episode(row("y", "max_steps"))["mismatched_dimensions"] == []


def test_behavior_flags():
    flags = behavior_flags(["search[a]", "click[A]", "click[A]", "search[a]", "click[A]"])
    assert flags["search_count"] == 2 and flags["distinct_searches"] == 1
    assert flags["longest_identical_run"] == 2 and flags["max_repeat_of_one_action"] == 3
    assert flags["looping"] and not flags["never_searched"]


def test_summary_and_transitions():
    base = [classify_episode(row("1", "max_steps")),
            classify_episode(row("2", "success", r_succ=1.0, **BOUGHT))]
    sft = [classify_episode(row("1", "success", r_succ=1.0, **BOUGHT)),
           classify_episode(row("2", "terminal_unsuccessful", **{**BOUGHT, "r_option": 0.0}))]
    summary = summarize(sft)
    assert set(summary["primary_counts"]) == set(CATEGORIES)
    assert summary["primary_counts"]["success"] == 1
    assert summary["finished_mismatch_rates"]["option"] == 0.5
    t = transition_matrix(base, sft)
    assert (t["common_tasks"], t["fixed"], t["broken"]) == (2, 1, 1)
    report = markdown_report({"Base": summarize(base), "SFT": summary}, {"Base → SFT": t})
    assert "| 规格选错 |" in report and "修复 1，退化 1" in report


def test_cli_writes_outputs(tmp_path):
    for name, rows in {"base": [row("1", "max_steps")],
                       "sft": [row("1", "success", r_succ=1.0, **BOUGHT)]}.items():
        (tmp_path / name / "eval").mkdir(parents=True)
        (tmp_path / name / "eval" / "episodes.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "out"
    assert main(["--run", f"Base={tmp_path / 'base'}", "--run", f"SFT={tmp_path / 'sft'}",
                 "--compare", "Base:SFT", "--output-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["transitions"]["Base → SFT"]["fixed"] == 1
    assert len((out / "classified.jsonl").read_text().splitlines()) == 2


def test_duplicate_tasks_rejected(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(row("1", "max_steps")) + "\n" + json.dumps(row("1", "max_steps")) + "\n")
    with pytest.raises(ValueError):
        load_episodes(path)
