"""Unit tests for Stage A4c WP-A4c.3 opt-in local GPU thermal rest mechanism."""
from __future__ import annotations

import json
from pathlib import Path

from training.eval import evaluate_policy
from tests.training.test_rollout import FakeEnv, FakePolicy, step_payload


class _FakeClock:
    def __init__(self, step_s: float = 0.0) -> None:
        self.t = 0.0
        self.step_s = step_s

    def now(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _make_success_env_factory(clock: _FakeClock, episode_wall_s: float):
    def factory():
        clock.advance(episode_wall_s)
        return FakeEnv([
            step_payload("Bought", done=True, success=True),
        ])
    return factory


def test_thermal_rest_triggers_only_between_complete_episodes_and_preserves_seeds(tmp_path: Path):
    clock = _FakeClock()
    sleeps: list[float] = []

    def fake_sleep(dur: float) -> None:
        sleeps.append(dur)
        clock.advance(dur)

    task_ids = [f"10000000000{i}" for i in range(5)]
    # Each episode advances clock by 1000s; threshold=1800s -> rests after ep 2 (2000s) and ep 4 (2000s),
    # NEVER after final ep 5!
    out_dir = tmp_path / "eval_with_rest"
    summary = evaluate_policy(
        policy=FakePolicy(["Thought: ok\nAction: click[buy now]"] * 10),
        scenario="single_persona",
        task_ids=task_ids,
        env_factory=_make_success_env_factory(clock, episode_wall_s=1000.0),
        output_dir=out_dir,
        base_seed=1,
        thermal_rest_interval_s=1800.0,
        thermal_rest_duration_s=300.0,
        sleep_fn=fake_sleep,
        clock_fn=clock.now,
    )

    assert summary["episodes"] == 5
    assert summary["complete"] is True
    assert sleeps == [300.0, 300.0]
    assert summary["thermal_rest"]["rest_count"] == 2
    assert summary["thermal_rest"]["cumulative_rest_s"] == 600.0

    eps = [json.loads(ln) for ln in (out_dir / "episodes.jsonl").read_text().splitlines() if ln.strip()]
    assert [e["manifest_index"] for e in eps] == [0, 1, 2, 3, 4]
    assert [e["episode_seed"] for e in eps] == [1, 2, 3, 4, 5]

    rest_log = [json.loads(ln) for ln in (out_dir / "thermal_rest_log.jsonl").read_text().splitlines() if ln.strip()]
    ends = [r for r in rest_log if r["event"] == "thermal_rest_end"]
    assert [r["completed_episodes"] for r in ends] == [2, 4]
    assert [r["last_completed_manifest_index"] for r in ends] == [1, 3]
    assert (out_dir / "thermal_rest_summary.json").is_file()


def test_thermal_rest_disabled_by_default_has_zero_side_effects(tmp_path: Path):
    clock = _FakeClock()
    task_ids = ["200000000001", "200000000002"]
    out_dir = tmp_path / "eval_no_rest"
    summary = evaluate_policy(
        policy=FakePolicy(["Thought: ok\nAction: click[buy now]"] * 4),
        scenario="single_persona",
        task_ids=task_ids,
        env_factory=_make_success_env_factory(clock, episode_wall_s=2000.0),
        output_dir=out_dir,
        base_seed=1,
        clock_fn=clock.now,
    )
    assert summary["episodes"] == 2
    assert "thermal_rest" not in summary
    assert not (out_dir / "thermal_rest_log.jsonl").exists()
    assert not (out_dir / "thermal_rest_summary.json").exists()
