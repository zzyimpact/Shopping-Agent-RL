"""验证测速抽样不依赖奖励，估算使用分层权重且不把缺失模型计为零。"""
import runpy
from pathlib import Path

import pytest


@pytest.fixture
def benchmark(monkeypatch):
    scripts = Path(__file__).resolve().parents[2]/"scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return runpy.run_path(str(scripts/"benchmark_mac_eval.py"))


def test_samples_preserve_full_manifest_indices_and_cover_length(benchmark):
    rows = [{"task_id": str(i), "full_trajectory_tokens": i*100,
             "steps": i, "reward_metrics": {"r_succ": i % 2}} for i in range(12)]
    tasks = [str(i) for i in reversed(range(12))]
    samples = benchmark["select_samples"](rows, tasks)
    assert [s["task_id"] for s in samples] == ["1", "3", "5", "7", "9", "11"]
    assert [s["original_manifest_index"] for s in samples] == [10, 8, 6, 4, 2, 0]
    for r in rows:
        r["reward_metrics"] = {"r_succ": 999}
    assert benchmark["select_samples"](list(reversed(rows)), tasks) == samples


def test_estimate_uses_population_weights_and_requires_both_models(benchmark):
    rows = [{"model": model, "stratum": label, "wall_time_s": seconds,
             "weight": weight}
            for model in ("base", "sft")
            for label, seconds, weight in (("short", 10, .2), ("medium", 20, .3), ("long", 100, .5))
            for _ in range(2)]
    result = benchmark["extrapolate"](rows)
    assert result["total_hours_2686"] == pytest.approx(2*1343*58/3600)
    assert "total_hours_2686" not in benchmark["extrapolate"](rows[:-1])
