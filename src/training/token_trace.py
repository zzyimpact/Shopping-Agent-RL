"""Append-only token ownership for one ShopSimulator trajectory."""

from __future__ import annotations

from dataclasses import dataclass, field
import time

from training.policy import GenerationConfig, PolicySample


@dataclass
class TokenTrace:
    prompt_ids: list[int] = field(default_factory=list)
    completion_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    env_mask: list[int] = field(default_factory=list)
    profiling_enabled: bool = False
    turn_prefix_tokens: list[int] = field(default_factory=list)
    turn_generation_budgets: list[int] = field(default_factory=list)
    turn_sampling_seconds: list[float] = field(default_factory=list)
    prefix_construction_seconds: float = 0.0

    @property
    def sampled_token_count(self) -> int:
        return sum(self.env_mask)

    @property
    def environment_token_count(self) -> int:
        return len(self.env_mask) - self.sampled_token_count

    @property
    def completion_token_count(self) -> int:
        return len(self.completion_ids)

    @property
    def cumulative_prefix_tokens(self) -> int:
        return sum(self.turn_prefix_tokens)

    @property
    def max_prefix_tokens(self) -> int:
        return max(self.turn_prefix_tokens, default=0)

    def profiling_summary(self) -> dict[str, object]:
        return {
            "agent_turns": len(self.turn_prefix_tokens),
            "sampled_policy_tokens": self.sampled_token_count,
            "environment_inserted_tokens": self.environment_token_count,
            "completion_tokens": self.completion_token_count,
            "prompt_tokens": len(self.prompt_ids),
            "final_trajectory_tokens": len(self.prompt_ids) + self.completion_token_count,
            "prefix_construction_cpu_wall_s": self.prefix_construction_seconds,
            "cumulative_prefix_tokens": self.cumulative_prefix_tokens,
            "max_prefix_tokens": self.max_prefix_tokens,
            "per_turn_prefix_tokens": list(self.turn_prefix_tokens),
            "per_turn_effective_generation_budget": list(self.turn_generation_budgets),
            "sampling_call_seconds": sum(self.turn_sampling_seconds),
        }

    def add(self, ids, logprobs, *, generated: bool) -> None:
        if len(ids) != len(logprobs):
            raise ValueError("token/logprob alignment mismatch")
        self.completion_ids.extend(ids)
        self.logprobs.extend(logprobs)
        self.env_mask.extend([int(generated)] * len(ids))

    def sample_turn(self, policy, messages, sampling: GenerationConfig) -> PolicySample | None:
        prefix_started = time.perf_counter() if self.profiling_enabled else None
        if not self.prompt_ids:
            self.prompt_ids = policy.prompt_token_ids(messages, sampling)
            inserted = []
        else:
            inserted = policy.observation_token_ids(
                messages[-1]["content"], previous_token=self.completion_ids[-1], sampling=sampling,
            )
        prefix = self.prompt_ids + self.completion_ids + inserted
        if prefix_started is not None:
            self.prefix_construction_seconds += time.perf_counter() - prefix_started
        if len(prefix) >= sampling.max_context_tokens:
            if not self.completion_ids:
                raise ValueError("initial prompt exceeds context budget")
            return None  # End episode; never append a trailing observation with no next sample.
        if self.profiling_enabled:
            self.turn_prefix_tokens.append(len(prefix))
            self.turn_generation_budgets.append(min(sampling.max_new_tokens, sampling.max_context_tokens - len(prefix)))
        started = time.perf_counter() if self.profiling_enabled else None
        sample = policy.sample(prefix, sampling=sampling)
        if started is not None:
            self.turn_sampling_seconds.append(time.perf_counter() - started)
        if len(prefix) + len(sample.token_ids) > sampling.max_context_tokens:
            raise ValueError("sampling backend exceeded context budget")
        self.add(inserted, [0.0] * len(inserted), generated=False)
        self.add(sample.token_ids, sample.logprobs, generated=True)
        return sample
