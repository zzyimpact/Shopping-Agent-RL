"""P0 的纯 CPU 契约：计数、边界、默认关闭和异常清理。"""
from contextlib import nullcontext
from dataclasses import asdict
from types import SimpleNamespace
import random
import sys

import pytest

from training.performance import PerformanceRecorder, PerformanceTrainerMixin
from training.policy import PolicySample
from training.rollout import AgentRollout
from tests.training.test_grpo import SamplingPolicy, SAMPLE, SEARCH, BUY
from tests.training.test_rollout import FakeEnv, step_payload
from scripts.train_grpo import parse_config


def test_token_accounting_and_disabled_parity():
    results = []
    for enabled in (False, True):
        policy = SamplingPolicy([
            PolicySample(SEARCH, [81, 99], [-.2, -.3]),
            PolicySample(BUY, [90, 99], [-.4, -.5]),
        ])
        if enabled:
            policy.performance = PerformanceRecorder("wall", SimpleNamespace(type="cpu"))
        before = random.getstate()
        env = FakeEnv([step_payload("observation"), step_payload("terminal", done=True, success=True)])
        episode = AgentRollout(policy=policy, env_factory=lambda: env, scenario="single_persona").run("task", sampling=SAMPLE)
        assert random.getstate() == before
        assert "profiling" not in asdict(episode)  # 不改变 evaluator 的 dataclass 输出。
        assert env.closed and env.released == ["session-1"]
        results.append((episode, policy))
    off, on = [r[0] for r in results]
    for name in ("prompt_ids", "completion_ids", "logprobs", "env_mask"):
        assert getattr(off.token_trace, name) == getattr(on.token_trace, name)
    assert off.messages == on.messages and off.reward == on.reward
    assert results[0][1].inputs == results[1][1].inputs
    assert not hasattr(off, "profiling")
    p = on.profiling
    assert p["sampled_policy_tokens"] == 4
    assert p["environment_inserted_tokens"] == 3
    assert p["completion_tokens"] == 7
    assert p["final_trajectory_tokens"] == 9
    assert p["per_turn_prefix_tokens"] == [2, 7]
    assert p["cumulative_prefix_tokens"] == 9 and p["max_prefix_tokens"] == 7
    assert p["per_turn_effective_generation_budget"] == [8, 8]
    assert p["agent_turns"] == 2
    assert all(isinstance(p[k], float) and p[k] >= 0 for k in p if k.endswith(("_s", "seconds")))


def test_capped_turn_is_counted_without_action():
    policy = SamplingPolicy([PolicySample(SEARCH, [81, 99], [-.2, -.3], context_window_cap=True)])
    policy.performance = PerformanceRecorder("wall", SimpleNamespace(type="cpu"))
    env = FakeEnv([])
    episode = AgentRollout(policy=policy, env_factory=lambda: env, scenario="single_persona").run("t", sampling=SAMPLE)
    assert episode.status == "context_limit" and not env.responses
    assert episode.profiling["agent_turns"] == 1
    assert episode.profiling["sampled_policy_tokens"] == 2
    assert episode.profiling["generation_wall_s"] > 0


def test_no_budget_does_not_add_turn_or_observation():
    from dataclasses import replace
    from training.token_trace import TokenTrace
    trace = TokenTrace(prompt_ids=[1, 2], completion_ids=[3, 4], logprobs=[-.1, -.2], env_mask=[1, 1], profiling_enabled=True)
    policy = SamplingPolicy([])
    assert trace.sample_turn(policy, [{"content": "observation"}], replace(SAMPLE, max_new_tokens=2, max_context_tokens=7)) is None
    assert trace.completion_ids == [3, 4] and trace.turn_prefix_tokens == []


def test_cuda_events_are_resolved_only_at_boundaries(monkeypatch):
    calls = []
    class Event:
        def __init__(self, **kwargs): calls.append("event")
        def record(self): calls.append("record")
        def elapsed_time(self, end):
            assert "sync" in calls
            return 2.5
    cuda = SimpleNamespace(Event=Event, device=lambda device: nullcontext(),
        synchronize=lambda device: calls.append("sync"),
        memory_allocated=lambda device: 10, memory_reserved=lambda device: 20,
        max_memory_allocated=lambda device: 30, max_memory_reserved=lambda device: 40,
        reset_peak_memory_stats=lambda device: calls.append("reset"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    recorder = PerformanceRecorder("cuda", SimpleNamespace(type="cuda"))
    recorder.begin_memory("rollout")
    with recorder.scope("model_generate"):
        assert "sync" not in calls
    assert "sync" not in calls
    recorder.resolve_events()
    recorder.end_memory("rollout")
    recorder.begin_memory("update")
    with recorder.scope("backward"):
        pass
    recorder.resolve_events()
    recorder.end_memory("update")
    assert calls.count("sync") == calls.count("reset") == 2
    assert recorder.elapsed == {"model_generate": .0025, "backward": .0025}
    assert recorder.memory["rollout"]["peak_allocated_bytes"] == 30
    assert recorder.memory["update"]["entry_reserved_bytes"] == 20
    assert recorder.report()["model_output_logits"] == []
    calls.clear()
    recorder = PerformanceRecorder("wall", SimpleNamespace(type="cuda"))
    with recorder.scope("backward"):
        pass
    recorder.resolve_events()
    assert calls == []  # wall 无 Event，也无 synchronize。


def test_wrappers_delegate_once_and_restore_after_exception():
    calls = []
    class Accelerator:
        def backward(self, value):
            calls.append(value)
            raise RuntimeError("backward failure")
    class Base:
        def training_step(self, value): return self.accelerator.backward(value)
    class Trainer(PerformanceTrainerMixin, Base):
        pass
    trainer = Trainer()
    trainer.accelerator = Accelerator()
    trainer._shop_perf = PerformanceRecorder("wall", SimpleNamespace(type="cpu"))
    with pytest.raises(RuntimeError, match="backward failure"):
        trainer.training_step(123)
    assert calls == [123] and "backward" not in vars(trainer.accelerator)
    assert trainer._shop_perf.wall["backward"] >= 0
    trainer._shop_perf = None
    with pytest.raises(RuntimeError):
        trainer.training_step(456)
    assert calls == [123, 456]


def test_cli_default_does_not_change_manifest_config():
    args = ["--scenario", "single_persona", "--model-path", "unused", "--train-task-manifest", "unused", "--output-dir", "unused"]
    config, _, _ = parse_config(args)
    assert "performance_profiling" not in config
    config, _, _ = parse_config(args + ["--performance-profiling", "wall"])
    assert config["performance_profiling"] == "wall"
    with pytest.raises(SystemExit):
        parse_config(args + ["--scenario", "single", "--performance-profiling", "cuda"])


def test_summary_accepts_legacy_and_preserves_boundaries(tmp_path):
    import json
    from scripts.summarize_grpo_performance import summarize
    path = tmp_path / "metrics.jsonl"
    rows = []
    for step in (1, 2, 3, 4):
        rows += [dict(event="rollout", update_index=step-1, rollout_wall_s=100.,
                      generation_wall_s=90., environment_wait_s=9.),
                 dict(event="update", step=step, update_wall_s=float(step))]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    result = summarize(path)
    assert result["measured_updates"] == 3
    assert result["legacy_seconds_per_group"]["median"] == 103.
    assert result["updates_including_warmup"][0]["instrumented_seconds_per_group"] is None
    rows.append(rows[-1])
    path.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="duplicate"):
        summarize(path)


def test_enabled_g8_collect_preserves_contiguous_order_and_masks():
    from training.grpo import GRPOSpec, collect_online_batch
    metadata = tuple(dict(task_id="task", scenario="single_persona", schedule_index=7) for _ in range(8))
    trainer = SimpleNamespace(_shop_batch=metadata, state=SimpleNamespace(global_step=0),
                              _shop_perf=PerformanceRecorder("wall", SimpleNamespace(type="cpu")))
    policy = SamplingPolicy([PolicySample(BUY, [81, 99], [-.2, -.3]) for _ in range(8)])
    envs = []
    def factory():
        env = FakeEnv([step_payload("terminal", done=True, success=True)])
        envs.append(env)
        return env
    result = collect_online_batch([""] * 8, trainer, policy=policy, env_factory=factory,
        scenario="single_persona", sampling=SAMPLE,
        spec=GRPOSpec(num_generations=8, task_groups_per_update=1, per_device_train_batch_size=1),
        reward_alpha=1., max_action_steps=30)
    assert trainer._shop_last_metrics["schedule_indices"] == [7] * 8
    assert result["env_mask"] == [[1, 1]] * 8 and result["rollout_reward"] == [1.] * 8
    assert len(envs) == len(policy.inputs) == 8
    assert all(e.closed and len(e.responses) == 1 and e.released for e in envs)
    p = trainer._shop_last_metrics["performance"]
    assert p["sampled_policy_positions"] == p["completion_positions"] == 16
    assert p["environment_positions"] == 0 and p["sampled_token_density"] == 1.


def test_summary_refuses_performance_comparison_when_workload_changes():
    from copy import deepcopy
    from scripts.summarize_grpo_performance import compare
    base = dict(path="a", excluded_warmup_updates=0, legacy_seconds_per_group={"median": 100.},
                updates_including_warmup=[dict(step=1, task_ids=["t"], schedule_indices=[0],
                sampled_policy_tokens=10, reward_mean=.5, r_strict=.5)])
    new = deepcopy(base)
    new["legacy_seconds_per_group"]["median"] = 110.
    assert compare(base, new)["median_wall_change_fraction"] == pytest.approx(.1)
    new["updates_including_warmup"][0]["task_ids"] = ["different"]
    assert compare(base, new)["median_wall_change_fraction"] is None
