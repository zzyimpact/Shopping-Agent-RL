"""Harness V2 public API: modular presets, factory, and shared parsers."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from harness.config import (
    HARNESS_OFFICIAL_DEFAULT_PRESET,
    HARNESS_V2_1_FROZEN_COMMIT,
    HARNESS_V2_1_FROZEN_TAG,
    HARNESS_V2_PRESET_CONFIGS,
    HARNESS_V2_VERSION,
    HarnessV2Config,
)
from harness.normalizer import (
    ACTION_PARSER_V2_VERSION,
    NormalizationResult,
    normalize_action,
    parse_action_v2,
)
from harness.shop_harness import ShopHarnessV2
from harness.state_echo import format_state_echo, inject_state_echo
from harness.state_tracker import (
    ParsedItemPage,
    PriceInfo,
    SessionStateTracker,
    classify_page_type,
    parse_item_page,
    split_policy_observation,
)
from rollout.harness_interface import HarnessHook, NoOpV1Harness

HARNESS_PRESET_NAMES = ("v1", *HARNESS_V2_PRESET_CONFIGS.keys())


def build_harness(
    preset: str = "v1",
    *,
    overrides: Mapping[str, Any] | None = None,
) -> HarnessHook:
    """Instantiate a single session-scoped harness from preset name and optional overrides."""
    if preset == "v1":
        if overrides:
            raise ValueError("v1 preset does not accept Harness V2 overrides")
        return NoOpV1Harness()
    if preset not in HARNESS_V2_PRESET_CONFIGS:
        raise ValueError(f"unknown harness preset {preset!r}; expected one of {HARNESS_PRESET_NAMES}")
    base = HARNESS_V2_PRESET_CONFIGS[preset].to_dict()
    if overrides:
        base.update(dict(overrides))
    return ShopHarnessV2(config=HarnessV2Config(**base))


def make_harness_factory(
    preset: str = "v1",
    *,
    overrides: Mapping[str, Any] | None = None,
) -> Callable[[], HarnessHook]:
    """Return a zero-argument factory creating fresh per-episode harness instances."""
    # Eagerly validate config at factory creation time.
    build_harness(preset, overrides=overrides)
    frozen_overrides = dict(overrides) if overrides else None
    return lambda: build_harness(preset, overrides=frozen_overrides)


__all__ = [
    "ACTION_PARSER_V2_VERSION",
    "HARNESS_OFFICIAL_DEFAULT_PRESET",
    "HARNESS_PRESET_NAMES",
    "HARNESS_V2_1_FROZEN_COMMIT",
    "HARNESS_V2_1_FROZEN_TAG",
    "HARNESS_V2_PRESET_CONFIGS",
    "HARNESS_V2_VERSION",
    "HarnessV2Config",
    "NormalizationResult",
    "ParsedItemPage",
    "PriceInfo",
    "SessionStateTracker",
    "ShopHarnessV2",
    "build_harness",
    "classify_page_type",
    "format_state_echo",
    "inject_state_echo",
    "make_harness_factory",
    "normalize_action",
    "parse_action_v2",
    "parse_item_page",
    "split_policy_observation",
]
