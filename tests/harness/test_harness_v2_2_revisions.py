"""Harness V2.2 mechanism, compatibility, and real-ShopSim regression tests.

Covers:
1. V2.2 version identity, official defaults (`v2_default`, M5 OFF, oscillation OFF),
   and official local MLX evaluation config (`configs/experiments/phase2_dev_mlx_v2_2.yaml`).
2. M3 truthful single-value & unselected option group wording (no auto-selection illusion,
   no mandatory all-selection, compact when all groups selected, conservative when degraded).
3. M4 provably no-progress alternating search protection (`search[Q] <-> back to search`)
   with soft recovery, budget exhaustion, and strict non-false-positive guarantees on
   product inspection, pagination, query changes, and single bounce-and-return.
4. Real CPU ShopSimulator + Dev-SP-256 v1.1 Overlay regression on WP6 cases S28, S08, and S23.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

import pytest

from data.phase2_dataset_loader import compute_dataset_identity, load_phase2_dataset
from harness import (
    HARNESS_OFFICIAL_DEFAULT_PRESET,
    HARNESS_V2_VERSION,
    HarnessV2Config,
    build_harness,
    make_harness_factory,
)
from harness.state_echo import format_state_echo
from harness.state_tracker import SessionStateTracker
from training.rollout import AgentRollout
from tests.harness.test_m4_m5_guards_and_rollout import (
    _CustomFakeEnv,
    _item_step_payload,
    _obs_footer,
)
from tests.training.test_rollout import FakePolicy, step_payload

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_32_JSONL = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_smoke_32_v1.1.jsonl"
CATALOG_PATH = Path(
    os.environ.get(
        "SHOPSIM_TEST_CATALOG",
        "/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json",
    )
)
SEARCH_ROOT = Path(
    os.environ.get(
        "SHOPSIM_SEARCH_ROOT",
        "/Users/zzy/Desktop/Coding/shop-rl/mac-mps-direct-grpo-1000-1343/environment/environment-data",
    )
)


def _search_step_payload() -> dict:
    obs = "Instruction: [SEP] 买鱼肝油" + _obs_footer(True, [])
    p = step_payload(obs, done=False, valid=True)
    p["available_actions"] = {"has_search_bar": True, "clickables": []}
    return p


def _results_step_payload(page: int = 1) -> dict:
    clickables = ["back to search", "next >", "1000000001", "1000000002"]
    if page > 1:
        clickables.insert(1, "< prev")
    obs = (
        f"Instruction: [SEP] 买鱼肝油 [SEP] Back to Search [SEP] Page {page} (Total results: 20) "
        "[SEP] 1000000001 [SEP] 鱼肝油A [SEP] 180.0"
        + _obs_footer(False, clickables)
    )
    p = step_payload(obs, done=False, valid=True)
    p["available_actions"] = {"has_search_bar": False, "clickables": clickables}
    return p


def test_v2_2_version_identity_official_default_and_mlx_eval_config():
    assert HARNESS_V2_VERSION == "v2.2"
    assert HARNESS_OFFICIAL_DEFAULT_PRESET == "v2_default"

    h_default = build_harness("v2_default")
    ident = h_default.identity()
    assert ident.harness_version == "v2.2-v2_default"
    assert ident.protocol_mode == "v2"
    assert h_default.config.buy_guard_mode == "off"
    assert h_default.config.option_oscillation_mode == "off"
    assert h_default.config.enable_m3_state_echo is True
    assert h_default.config.enable_m3_price_anchor is True
    assert h_default.config.enable_m4_redundant_reclick_guard is True
    assert h_default.config.enable_m4_alternating_search_guard is True
    assert h_default.config.alternating_search_limit == 2

    # V1 frozen contract stays intact
    h_v1 = build_harness("v1")
    assert h_v1.identity().harness_version == "v1-noop"
    assert h_v1.identity().protocol_mode == "v1"

    # Official local MLX Dev config resolves cleanly to V2.2 default with M5 OFF
    eval_cli = importlib.import_module("scripts.eval_policy")
    cfg = eval_cli.parse_config([
        "--config", str(REPO_ROOT / "configs/experiments/phase2_dev_mlx_v2_2.yaml"),
        "--model-path", "/tmp/fake-model",
        "--manifest", str(SMOKE_32_JSONL),
        "--output-dir", "/tmp/fake-out",
    ])
    assert cfg["harness"] == "v2_default"
    assert cfg["backend"] == "mlx"
    assert cfg["allow_dev_manifest"] is True
    assert cfg["diagnostic_only"] is True
    assert cfg["merge_into_formal_results"] is False
    hf = eval_cli._resolve_harness_factory(cfg)
    assert hf is not None
    inst = hf()
    assert inst.identity().harness_version == "v2.2-v2_default"
    assert inst.config.buy_guard_mode == "off"


def test_m3_truthful_wording_single_multi_selected_and_all_selected():
    groups = {"颜色分类": ["潮涌t恤"], "尺码": ["s", "m", "l"]}
    p_init = _item_step_payload(price="28.0 to 35.0", groups=groups)
    p_sel1 = _item_step_payload(price="30.0", groups=groups)
    p_sel2 = _item_step_payload(price="30.0", groups=groups)

    tracker = SessionStateTracker()
    tracker.observe_page(p_init["policy_observation"], available_actions=p_init["available_actions"])
    cfg = HarnessV2Config()

    echo_0 = format_state_echo(tracker, cfg)
    assert echo_0 is not None
    assert "颜色分类(未选中；仅1个可选项 '潮涌t恤'，不会自动选中)" in echo_0
    assert "尺码(未选中)" in echo_0
    assert "[规格说明]" in echo_0
    assert "系统不会自动选中任何规格" in echo_0
    assert "未涉及的页面规格组无需强行选择" in echo_0
    assert "必选" not in echo_0

    # Select multi-value group `尺码` -> single-value `颜色分类` still clearly marked unselected
    tracker.observe_page(
        p_sel1["policy_observation"],
        available_actions=p_sel1["available_actions"],
        executed_action="click[l]",
        action_valid=True,
    )
    echo_1 = format_state_echo(tracker, cfg)
    assert echo_1 is not None
    assert '"尺码": "l"' in echo_1
    assert "颜色分类(未选中；仅1个可选项 '潮涌t恤'，不会自动选中)" in echo_1
    assert "[规格说明]" in echo_1
    assert "[价格参考]" in echo_1

    # Select remaining group `颜色分类` -> unselected list empty and [规格说明] omitted cleanly
    tracker.observe_page(
        p_sel2["policy_observation"],
        available_actions=p_sel2["available_actions"],
        executed_action="click[潮涌t恤]",
        action_valid=True,
    )
    echo_2 = format_state_echo(tracker, cfg)
    assert echo_2 is not None
    assert "未选规格组: []" in echo_2
    assert "[规格说明]" not in echo_2


def test_m4_alternating_no_progress_search_intercepts_recovers_and_exhausts():
    # Part A: S23-style alternating loop -> intercepted on 3rd identical search, then recovers on rewritten query
    env = _CustomFakeEnv([
        _results_step_payload(page=1),  # 1st search[0.8L 鱼肝油]
        _search_step_payload(),         # back to search (no progress)
        _results_step_payload(page=1),  # 2nd search[0.8L 鱼肝油] (allowed once in case of accidental bounce)
        _search_step_payload(),         # back to search (still no progress!)
        # 3rd search[0.8l  鱼肝油] (case/whitespace variant) -> INTERCEPTED locally!
        _results_step_payload(page=1),  # rewritten search[800ml 鱼肝油] -> allowed!
        _item_step_payload(price="180.0"),
        _item_step_payload(price="180.0", done=True, success=True),
    ])
    policy = FakePolicy([
        "Thought: s1\nAction: search[0.8L 鱼肝油]",
        "Thought: b1\nAction: click[back to search]",
        "Thought: s2\nAction: search[0.8L 鱼肝油]",
        "Thought: b2\nAction: click[back to search]",
        "Thought: s3\nAction: search[0.8l  鱼肝油]",   # intercepted!
        "Thought: rewrite\nAction: search[800ml 鱼肝油]",  # passes & resets consecutive budget!
        "Thought: open\nAction: click[1000000001]",
        "Thought: buy\nAction: click[buy now]",
    ])
    res = AgentRollout(
        policy=policy,
        env_factory=lambda: env,
        scenario="single",
        max_action_steps=20,
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")

    assert res.status == "success"
    assert res.generation_count == 8
    assert res.steps == 7
    assert res.intervention_counts == {"blocked_repeat_search": 1}
    t5 = res.turn_traces[4]
    assert t5["sent_to_env"] is False
    assert t5["harness_intervention"] == "blocked_repeat_search"
    assert t5["intervention_reason"] == "alternating_no_progress_search"
    assert t5["raw_action_class"] == "valid_but_loop_repeat"
    assert t5["intervention_category"] == "m4_local_loop_guard"
    assert "更换、精简或改写搜索关键词" in t5["post_step_observation_sent"]

    # Part B: Stubborn model repeating same alternating query past consecutive limit -> loop_aborted
    env_ex = _CustomFakeEnv([
        _results_step_payload(page=1),
        _search_step_payload(),
        _results_step_payload(page=1),
        _search_step_payload(),
    ])
    policy_ex = FakePolicy([
        "Thought: s1\nAction: search[0.8L 鱼肝油]",
        "Thought: b1\nAction: click[back to search]",
        "Thought: s2\nAction: search[0.8L 鱼肝油]",
        "Thought: b2\nAction: click[back to search]",
        "Thought: s3\nAction: search[0.8L 鱼肝油]",  # blocked 1
        "Thought: s4\nAction: search[0.8L 鱼肝油]",  # blocked 2
        "Thought: s5\nAction: search[0.8L 鱼肝油]",  # blocked 3
        "Thought: s6\nAction: search[0.8L 鱼肝油]",  # 4th consecutive -> loop_aborted!
    ])
    res_ex = AgentRollout(
        policy=policy_ex,
        env_factory=lambda: env_ex,
        scenario="single",
        max_action_steps=30,
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")

    assert res_ex.status == "loop_aborted"
    assert res_ex.steps == 4
    assert res_ex.generation_count == 8
    assert res_ex.intervention_counts == {
        "blocked_repeat_search": 3,
        "blocked_repeat_search_exhausted": 1,
    }
    assert res_ex.turn_traces[-1]["intervention_reason"] == "alternating_search_budget_exhausted"


def test_m4_alternating_search_does_not_false_block_legitimate_exploration():
    # 1. Legitimate re-search after inspecting items (Rep-64 942927624257 pattern)
    env_items = _CustomFakeEnv([
        _results_step_payload(page=1),  # search[Q]
        _item_step_payload(),           # click[1000000001] (real progress!)
        _search_step_payload(),         # click[back to search] from item
        _results_step_payload(page=1),  # search[Q] again
        _item_step_payload(),           # click[1000000002] (real progress!)
        _search_step_payload(),         # click[back to search] from item
        _results_step_payload(page=1),  # 3rd search[Q] -> MUST STILL BE ALLOWED!
        _item_step_payload(),
        _item_step_payload(done=True, success=True),
    ])
    policy_items = FakePolicy([
        "Thought: s1\nAction: search[电动水上卡丁车]",
        "Thought: check 1\nAction: click[1000000001]",
        "Thought: back\nAction: click[back to search]",
        "Thought: s2\nAction: search[电动水上卡丁车]",
        "Thought: check 2\nAction: click[1000000002]",
        "Thought: back\nAction: click[back to search]",
        "Thought: s3\nAction: search[电动水上卡丁车]",
        "Thought: open\nAction: click[1000000001]",
        "Thought: buy\nAction: click[buy now]",
    ])
    res_items = AgentRollout(
        policy=policy_items,
        env_factory=lambda: env_items,
        scenario="single",
        max_action_steps=20,
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res_items.status == "success"
    assert res_items.intervention_counts == {}

    # 2. Pagination (`next >`) before `back to search` resets no-progress streak
    env_page = _CustomFakeEnv([
        _results_step_payload(page=1),  # search[Q]
        _results_step_payload(page=2),  # click[next >] (progress!)
        _search_step_payload(),         # click[back to search]
        _results_step_payload(page=1),  # search[Q]
        _results_step_payload(page=2),  # click[next >] (progress!)
        _search_step_payload(),         # click[back to search]
        _results_step_payload(page=1),  # 3rd search[Q] -> MUST STILL BE ALLOWED!
        _item_step_payload(),
        _item_step_payload(done=True, success=True),
    ])
    policy_page = FakePolicy([
        "Thought: s1\nAction: search[鱼肝油]",
        "Thought: p2\nAction: click[next >]",
        "Thought: b1\nAction: click[back to search]",
        "Thought: s2\nAction: search[鱼肝油]",
        "Thought: p2\nAction: click[next >]",
        "Thought: b2\nAction: click[back to search]",
        "Thought: s3\nAction: search[鱼肝油]",
        "Thought: open\nAction: click[1000000001]",
        "Thought: buy\nAction: click[buy now]",
    ])
    res_page = AgentRollout(
        policy=policy_page,
        env_factory=lambda: env_page,
        scenario="single",
        max_action_steps=20,
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res_page.status == "success"
    assert res_page.intervention_counts == {}

    # 3. Intervening different query resets no-progress streak (Q1 -> Q2 -> Q1 allowed)
    env_diff = _CustomFakeEnv([
        _results_step_payload(page=1),  # search[Q1]
        _search_step_payload(),         # back
        _results_step_payload(page=1),  # search[Q2]
        _search_step_payload(),         # back
        _results_step_payload(page=1),  # search[Q1] -> allowed!
        _item_step_payload(),
        _item_step_payload(done=True, success=True),
    ])
    policy_diff = FakePolicy([
        "Thought: q1\nAction: search[鱼肝油 0.8L]",
        "Thought: b1\nAction: click[back to search]",
        "Thought: q2\nAction: search[鱼肝油 800ml]",
        "Thought: b2\nAction: click[back to search]",
        "Thought: q1 again\nAction: search[鱼肝油 0.8L]",
        "Thought: open\nAction: click[1000000001]",
        "Thought: buy\nAction: click[buy now]",
    ])
    res_diff = AgentRollout(
        policy=policy_diff,
        env_factory=lambda: env_diff,
        scenario="single",
        max_action_steps=20,
        harness_factory=make_harness_factory("v2_default"),
    ).run("1000000001")
    assert res_diff.status == "success"
    assert res_diff.intervention_counts == {}


def test_real_shopsim_v2_2_regression_on_wp6_cases_s28_s08_and_s23():
    """Verify V2.2 mechanics on real ShopSimulator + Dev-SP-256 v1.1 Overlay for S28, S08, and S23."""
    if not CATALOG_PATH.is_file() or not (SEARCH_ROOT / "indexes").is_dir():
        pytest.skip("Local Catalog-Fine runtime JSON or Lucene index not available")
    pytest.importorskip("flask")
    try:
        import web_agent_site.envs.web_agent_text_env  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"Upstream ShopSimulator not importable: {exc}")

    os.environ["SHOPSIM_SEARCH_ROOT"] = str(SEARCH_ROOT)
    os.environ.setdefault("UPSTREAM_ROOT", str(SEARCH_ROOT / "ShopSimulator"))
    service = importlib.import_module("scripts.remote_teacher_env_service")
    from tests.harness.test_wp6_dev_overlay_e2e import _FlaskEnvClientAdapter

    saved_settings = dict(service.settings)
    smoke_records = load_phase2_dataset(SMOKE_32_JSONL)
    overlay_map = {r["task_id"]: r for r in smoke_records}
    overlay_id = compute_dataset_identity(SMOKE_32_JSONL)

    try:
        service.settings.update({
            "catalog": CATALOG_PATH,
            "search_root": SEARCH_ROOT,
            "catalog_sha256": service._file_sha256_or_none(CATALOG_PATH),
            "custom_manifest_sha256": service._file_sha256_or_none(SMOKE_32_JSONL),
            "single_threaded": True,
            "source_fingerprint": "v2-2-real-regression",
            "max_sessions": 4,
            "task_split": "train",
            "formal_eval_seed": None,
            "train_seed": 1,
            "protocol_version": "v2",
            "custom_ids": {"single": set(overlay_map), "single_persona": set(overlay_map)},
            "dev_overlays": overlay_map,
            "dev_overlay_identity": overlay_id,
        })

        # Case 1: S28 (815457457947) — truthful single-value M3 echo without auto-select illusion
        res_s28 = AgentRollout(
            policy=FakePolicy([
                "Thought: search\nAction: search[亚运会潮涌色透气T恤]",
                "Thought: open\nAction: click[815457457947]",
                "Thought: pick L\nAction: click[l]",
                "Thought: pick single-val color\nAction: click[潮涌t恤]",
                "Thought: buy\nAction: click[buy now]",
            ]),
            env_factory=lambda: _FlaskEnvClientAdapter(service.app),
            scenario="single_persona",
            max_action_steps=15,
            harness_factory=make_harness_factory("v2_default"),
        ).run("815457457947")
        assert res_s28.status == "success"
        assert res_s28.reward_metrics["r_succ"] == 1.0
        obs_after_open = res_s28.turn_traces[1]["post_step_observation_sent"]
        assert "不会自动选中" in obs_after_open
        assert "潮涌t恤" in obs_after_open
        assert "仅1个有效项" not in obs_after_open
        assert "未选规格组: []" in res_s28.turn_traces[3]["post_step_observation_sent"]

        # Case 2: S08 (862204127062) — M5 OFF by default, so clicking buy now after target option
        # succeeds at ¥52 without forcing extra single-value `1瓶` (which would jump to ¥480!)
        res_s08 = AgentRollout(
            policy=FakePolicy([
                "Thought: search\nAction: search[齐鲁犬瘟热疫苗 10头装 50元]",
                "Thought: open\nAction: click[862204127062]",
                "Thought: pick vaccine\nAction: click[齐鲁犬瘟热   犬瘟【1瓶】10头份]",
                "Thought: buy directly\nAction: click[buy now]",
            ]),
            env_factory=lambda: _FlaskEnvClientAdapter(service.app),
            scenario="single_persona",
            max_action_steps=15,
            harness_factory=make_harness_factory("v2_default"),
        ).run("862204127062")
        assert res_s08.status == "success"
        assert res_s08.reward_metrics["r_succ"] == 1.0
        assert res_s08.intervention_counts == {}
        assert "未涉及的页面规格组无需强行选择" in res_s08.turn_traces[2]["post_step_observation_sent"]

        # Case 3: S23 (719915979132) — alternating search loop intercepted, rewritten query succeeds!
        res_s23 = AgentRollout(
            policy=FakePolicy([
                "Thought: s1\nAction: search[鲜橙味鱼肝油 0.8L 200元]",
                "Thought: b1\nAction: click[back to search]",
                "Thought: s2\nAction: search[鲜橙味鱼肝油 0.8L 200元]",
                "Thought: b2\nAction: click[back to search]",
                "Thought: s3\nAction: search[鲜橙味鱼肝油 0.8L 200元]",  # M4 intercepts!
                "Thought: rewrite\nAction: search[鲜橙味鱼肝油 800ml]",
                "Thought: open\nAction: click[719915979132]",
                "Thought: pick\nAction: click[800ml]",
                "Thought: buy\nAction: click[buy now]",
            ]),
            env_factory=lambda: _FlaskEnvClientAdapter(service.app),
            scenario="single_persona",
            max_action_steps=20,
            harness_factory=make_harness_factory("v2_default"),
        ).run("719915979132")
        assert res_s23.status == "success"
        assert res_s23.reward_metrics["r_succ"] == 1.0
        assert res_s23.intervention_counts == {"blocked_repeat_search": 1}
        assert res_s23.turn_traces[4]["intervention_reason"] == "alternating_no_progress_search"
    finally:
        service.settings.clear()
        service.settings.update(saved_settings)
