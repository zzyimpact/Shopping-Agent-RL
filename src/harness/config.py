"""Versioned configuration and named presets for Harness V2 (M1-M5).

All switches are explicit and hashed into `harness_config_sha256` so every run
records an unambiguous, reproducible harness identity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping

from rollout.harness_interface import (
    HARNESS_INTERFACE_VERSION,
    HarnessIdentity,
    canonical_config_sha256,
)

HARNESS_V2_VERSION = "v2.2"
HARNESS_OFFICIAL_DEFAULT_PRESET = "v2_default"
HARNESS_V2_1_FROZEN_TAG = "phase2-wp6-v2.1"
HARNESS_V2_1_FROZEN_COMMIT = "fd79f4d"

RedundantReclickMode = Literal["block_all_redundant", "block_consecutive_only"]
OptionOscillationMode = Literal["off", "revisit_guard"]
BuyGuardMode = Literal["off", "soft_remind_once"]


@dataclass(frozen=True)
class HarnessV2Config:
    """Immutable modular configuration for ShopHarnessV2.

    Strict boundary: every switch controls policy-visible mechanics only; no
    option reads or accesses evaluator ground truth.
    """

    preset_name: str = "v2_default"
    harness_version: str = HARNESS_V2_VERSION
    protocol_mode: Literal["v1", "v2"] = "v2"

    # M1: Conservative action normalization & outer-boundary parser
    enable_m1_normalizer: bool = True

    # M2: Pure-observation page parser & session state tracker
    enable_m2_state_tracker: bool = True

    # M3: Price-safe minimal state echo (requires M2)
    enable_m3_state_echo: bool = True
    enable_m3_price_anchor: bool = True

    # M4: Loop guard & soft invalid-action recovery
    # Blocking budget semantics (strictly consistent across code, tests, and docs):
    # - `max_total_turns`: hard cap on total model generations (local interceptions also count).
    # - `max_consecutive_interventions` (default 3): up to 3 consecutive local/safe-server
    #   recovery feedbacks are allowed; the 4th consecutive blocking intervention aborts.
    # - `max_total_interventions` (default 6): up to 6 total blocking recovery feedbacks per
    #   episode are allowed; the 7th blocking intervention aborts.
    enable_m4_loop_guard: bool = True
    enable_m4_redundant_reclick_guard: bool = True
    redundant_reclick_mode: RedundantReclickMode = "block_all_redundant"
    # Different-value option oscillation guard is separated from same-value redundant reclick
    # protection and defaults to "off" so legitimate multi-option exploration is never blocked.
    # When set to "revisit_guard", blocks ONLY repeated revisits to previously selected values
    # (e.g. A->B->A->B->A), never first-time exploration of new values (A->B->C->D->E).
    option_oscillation_mode: OptionOscillationMode = "off"
    oscillation_revisit_limit: int = 3
    repeat_search_limit: int = 2
    # Provably no-progress alternating search guard (added in v2.2 based on WP6 S23/S12/Rep-64):
    # intercepts `search[Q] -> click[back to search] -> search[Q]` ONLY when zero products were
    # inspected and zero pagination occurred between identical searches.
    enable_m4_alternating_search_guard: bool = True
    alternating_search_limit: int = 2
    enable_m4_soft_invalid_recovery: bool = True
    max_total_turns: int = 30
    max_consecutive_interventions: int = 3
    max_total_interventions: int = 6

    # M5: Configurable non-blocking pre-purchase reminder (requires M2; OFF by default)
    buy_guard_mode: BuyGuardMode = "off"
    min_remaining_turns_for_buy_remind: int = 2

    def __post_init__(self) -> None:
        if self.protocol_mode not in {"v1", "v2"}:
            raise ValueError(f"unsupported protocol_mode: {self.protocol_mode!r}")
        if self.redundant_reclick_mode not in {"block_all_redundant", "block_consecutive_only"}:
            raise ValueError(f"unsupported redundant_reclick_mode: {self.redundant_reclick_mode!r}")
        if self.option_oscillation_mode not in {"off", "revisit_guard"}:
            raise ValueError(f"unsupported option_oscillation_mode: {self.option_oscillation_mode!r}")
        if self.buy_guard_mode not in {"off", "soft_remind_once"}:
            raise ValueError(f"unsupported buy_guard_mode: {self.buy_guard_mode!r}")
        if self.max_total_turns < 1:
            raise ValueError("max_total_turns must be >= 1")
        if self.max_consecutive_interventions < 1:
            raise ValueError("max_consecutive_interventions must be >= 1")
        if self.max_total_interventions < 1:
            raise ValueError("max_total_interventions must be >= 1")
        if self.oscillation_revisit_limit < 2:
            raise ValueError("oscillation_revisit_limit must be >= 2")
        if self.repeat_search_limit < 1:
            raise ValueError("repeat_search_limit must be >= 1")
        if self.alternating_search_limit < 1:
            raise ValueError("alternating_search_limit must be >= 1")
        if self.min_remaining_turns_for_buy_remind < 1:
            raise ValueError("min_remaining_turns_for_buy_remind must be >= 1")
        if (self.enable_m3_state_echo or self.enable_m3_price_anchor) and not self.enable_m2_state_tracker:
            raise ValueError("M3 state echo / price anchor requires enable_m2_state_tracker=True")
        if self.buy_guard_mode != "off" and not self.enable_m2_state_tracker:
            raise ValueError("M5 buy_guard_mode requires enable_m2_state_tracker=True")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_sha256(self) -> str:
        return canonical_config_sha256(self.to_dict())

    def identity(self) -> HarnessIdentity:
        return HarnessIdentity(
            harness_version=f"{self.harness_version}-{self.preset_name}",
            harness_config_sha256=self.config_sha256(),
            interface_version=HARNESS_INTERFACE_VERSION,
            protocol_mode=self.protocol_mode,
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "HarnessV2Config":
        preset = data.get("preset_name")
        base: dict[str, Any] = {}
        if isinstance(preset, str) and preset in HARNESS_V2_PRESET_CONFIGS:
            base = HARNESS_V2_PRESET_CONFIGS[preset].to_dict()
        merged = {**base, **dict(data)}
        return cls(**merged)


# Named presets for reproducible Phase II experiments (Harness V2.2).
# Historical WP6 V2.1 runs remain strictly reproducible via tag `phase2-wp6-v2.1` (`fd79f4d`).
#
# - `v2_default` (OFFICIAL Harness V2.2 default; M5 OFF, option_oscillation_mode="off"):
#     M1 + M2 + M3 (truthful single-value UI wording + price-range anchor) + M4
#     (same-value redundant reclick + consecutive & provably no-progress alternating search
#      + soft invalid recovery).
# - `v2_minimal_guard` (zero normal-turn observation distribution shift):
#     M1 normalizer + M2 tracker + M4 loop/invalid soft recovery; M3 & M5 off.
# - `v2_with_buy_remind` (research-only opt-in with M5 enabled; NOT default):
#     Same as `v2_default` plus M5 `soft_remind_once` (bounded by remaining-turn guard).
HARNESS_V2_PRESET_CONFIGS: dict[str, HarnessV2Config] = {
    "v2_minimal_guard": HarnessV2Config(
        preset_name="v2_minimal_guard",
        enable_m1_normalizer=True,
        enable_m2_state_tracker=True,
        enable_m3_state_echo=False,
        enable_m3_price_anchor=False,
        enable_m4_loop_guard=True,
        enable_m4_soft_invalid_recovery=True,
        buy_guard_mode="off",
    ),
    "v2_default": HarnessV2Config(
        preset_name="v2_default",
        enable_m1_normalizer=True,
        enable_m2_state_tracker=True,
        enable_m3_state_echo=True,
        enable_m3_price_anchor=True,
        enable_m4_loop_guard=True,
        enable_m4_soft_invalid_recovery=True,
        buy_guard_mode="off",
    ),
    "v2_with_buy_remind": HarnessV2Config(
        preset_name="v2_with_buy_remind",
        enable_m1_normalizer=True,
        enable_m2_state_tracker=True,
        enable_m3_state_echo=True,
        enable_m3_price_anchor=True,
        enable_m4_loop_guard=True,
        enable_m4_soft_invalid_recovery=True,
        buy_guard_mode="soft_remind_once",
    ),
}
