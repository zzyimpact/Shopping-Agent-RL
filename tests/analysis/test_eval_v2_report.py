"""Unit tests for Evaluation V2 CPU analytics engine (native, legacy, replay, and paired diff)."""

from __future__ import annotations

import json

from analysis.eval_v2_report import (
    compare_eval_runs,
    load_eval_run,
    mcnemar_exact_p,
    render_markdown_report,
    summarize_single_run,
)
from training.eval import evaluate_policy
from tests.training.test_rollout import FakeEnv, FakePolicy, step_payload


def _ep_step(obs: str, *, done: bool = False, success: bool = False, valid: bool = True, asin: str = "1000000001"):
    p = step_payload(obs, done=done, success=success, valid=valid)
    p["available_actions"] = {"has_search_bar": False, "clickables": ["buy now"]}
    if done:
        p["purchase"] = {
            "asin": asin,
            "category": "cat",
            "name": "item",
            "price": 50.0,
            "options": {"颜色": "黑", "尺码": "L"},
        }
    return p


def test_native_eval_v2_run_loading_and_paired_comparison(tmp_path):
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"

    # Run A: t1 succeeds, t2 fails on wrong first click without backtrack
    envs_a = iter([
        FakeEnv([
            _ep_step("results"),
            _ep_step("item"),
            _ep_step("done", done=True, success=True, asin="1000000001"),
        ]),
        FakeEnv([
            _ep_step("results"),
            _ep_step("wrong item"),
            _ep_step("done", done=True, success=False, asin="9999999999"),
        ]),
    ])
    evaluate_policy(
        policy=FakePolicy([
            "Thought: s\nAction: search[a]", "Thought: c\nAction: click[1000000001]", "Thought: b\nAction: click[buy now]",
            "Thought: s\nAction: search[b]", "Thought: c\nAction: click[9999999999]", "Thought: b\nAction: click[buy now]",
        ]),
        scenario="single",
        task_ids=["1000000001", "1000000002"],
        env_factory=lambda: next(envs_a),
        output_dir=run_a,
        run_identity={"run_id": "fixture-A", "trace_provenance": "synthetic_fixture"},
    )

    # Run B: t1 fails (regression!), t2 backtracks from wrong click and succeeds (recovery!)
    envs_b = iter([
        FakeEnv([
            _ep_step("results"),
            _ep_step("item"),
            _ep_step("done", done=True, success=False, asin="1000000001"),
        ]),
        FakeEnv([
            _ep_step("results"),
            _ep_step("wrong item"),
            _ep_step("results"),
            _ep_step("right item"),
            _ep_step("done", done=True, success=True, asin="1000000002"),
        ]),
    ])
    evaluate_policy(
        policy=FakePolicy([
            "Thought: s\nAction: search[a]", "Thought: c\nAction: click[1000000001]", "Thought: b\nAction: click[buy now]",
            "Thought: s\nAction: search[b]", "Thought: c\nAction: click[9999999999]",
            "Thought: back\nAction: click[< prev]", "Thought: c2\nAction: click[1000000002]",
            "Thought: b\nAction: click[buy now]",
        ]),
        scenario="single",
        task_ids=["1000000001", "1000000002"],
        env_factory=lambda: next(envs_b),
        output_dir=run_b,
        run_identity={"run_id": "fixture-B", "trace_provenance": "synthetic_fixture"},
    )

    data_a = load_eval_run(run_a, label="Fixture-A")
    data_b = load_eval_run(run_b, label="Fixture-B")
    assert data_a.provenance == "synthetic_fixture"
    assert data_b.provenance == "synthetic_fixture"
    assert len(data_b.turns_by_task["1000000002"]) == 5

    features = {
        "1000000001": {"domain_zh": "家居家装", "is_multi_opt": True, "n_opt_groups": 2, "opt_exceeds_budget": False},
        "1000000002": {"domain_zh": "服饰鞋包饰品", "is_multi_opt": False, "n_opt_groups": 1, "opt_exceeds_budget": True},
    }
    report = compare_eval_runs(data_a, data_b, task_features=features)
    pc = report["paired_comparison"]
    assert pc["common_tasks"] == 2
    assert pc["recovered_task_ids"] == ["1000000002"]
    assert pc["regressed_task_ids"] == ["1000000001"]
    assert pc["shared_finished_conditional"]["common_finished_count"] == 2
    assert report["candidate"]["process_metrics"]["backtrack_rate_given_wrong_first_click"] == {
        "numerator": 1, "denominator": 1, "rate": 1.0
    }
    assert report["candidate"]["process_metrics"]["recovery_rate_given_wrong_first_click"] == {
        "numerator": 1, "denominator": 1, "rate": 1.0
    }
    md = render_markdown_report(report)
    assert "synthetic_fixture" in md
    assert "1000000001" in md


def test_mcnemar_exact_p_sanity():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(10, 0) < 0.005
    assert mcnemar_exact_p(5, 5) == 1.0
