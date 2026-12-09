"""Protocol version V1 vs V2 tests for remote_teacher_env_service and eval_policy CLI."""

from __future__ import annotations

import importlib
import json
import sys
import types

import pytest

from harness.normalizer import ACTION_PARSER_V2_VERSION


@pytest.fixture()
def service_module():
    pytest.importorskip("flask")
    service = importlib.import_module("scripts.remote_teacher_env_service")
    saved_settings = dict(service.settings)
    saved_active = dict(service.active)
    service.active.update({"env": None, "session_id": None, "task_id": None, "scenario": None})
    try:
        yield service
    finally:
        service.settings.clear()
        service.settings.update(saved_settings)
        service.active.clear()
        service.active.update(saved_active)


class _BracketEnv:
    def __init__(self, clickables: list[str], engine_mod):
        self.text_to_clickable = {c.lower(): object() for c in clickables}
        self._engine_mod = engine_mod
        self.parsed_in_step = None

    def get_available_actions(self):
        return {"has_search_bar": False, "clickables": list(self.text_to_clickable)}

    def step(self, action):
        # Mirrors upstream WebAgentTextEnv.step calling web_agent_site.engine.engine.parse_action
        self.parsed_in_step = self._engine_mod.parse_action(action)
        return "page [SEP] ok", {"done": False, "reward": 0.0}, None


def _install_upstream_greedy_modules(monkeypatch):
    import re
    shop_agent = types.ModuleType("shop_agent")
    shop_agent._extract_action_from_response = lambda response: response.split("Action: ", 1)[-1]
    engine = types.ModuleType("web_agent_site.engine.engine")

    def greedy_parse(action):
        m = re.match(r"(.+)\[(.+)\]", action)
        return (m.group(1), m.group(2)) if m else (action, None)

    engine.parse_action = greedy_parse
    monkeypatch.setitem(sys.modules, "shop_agent", shop_agent)
    monkeypatch.setitem(sys.modules, "web_agent_site.engine.engine", engine)
    return engine


def test_service_v1_preserves_greedy_malformed_and_v2_accepts_embedded_brackets(service_module, monkeypatch):
    engine_mod = _install_upstream_greedy_modules(monkeypatch)
    opt = "卷翘cp[睫毛打底膏+持久卷翘睫毛夹]"
    env = _BracketEnv([opt, "buy now"], engine_mod)
    service_module.settings.update({
        "catalog": "/tmp/cat.json",
        "search_root": "/tmp/idx",
        "source_fingerprint": "fp",
        "task_split": "train",
    })
    service_module.active.update({"env": env, "session_id": "s1", "scenario": "single", "task_id": "t1"})

    # V1 default: greedy regex breaks on embedded `[` -> 422 malformed_action
    service_module.settings["protocol_version"] = "v1"
    with service_module.app.test_client() as client:
        h1 = client.get("/health").get_json()
        assert h1["protocol_version"] == "v1"
        assert h1["action_parser_version"] == "upstream-greedy-v1"
        r1 = client.post("/step", json={
            "session_id": "s1",
            "response": f"Thought: pick\nAction: click[{opt}]",
        })
        assert r1.status_code == 422
        assert r1.get_json()["error"] == "malformed_action"

    # V2 protocol: outer-boundary parser succeeds AND scopes upstream parse_action inside env.step
    service_module.settings["protocol_version"] = "v2"
    service_module.settings["train_seed"] = 1
    service_module.settings["single_threaded"] = True
    with service_module.app.test_client() as client:
        h2 = client.get("/health").get_json()
        assert h2["protocol_version"] == "v2"
        assert h2["action_parser_version"] == ACTION_PARSER_V2_VERSION
        assert h2["rng_mode"] == "train_seed_rng"
        assert h2["single_threaded"] is True
        from env.evaluation_rng import rng_contract
        assert h2["train_rng"] == rng_contract(1)
        r2 = client.post("/step", json={
            "session_id": "s1",
            "response": f"Thought: pick\nAction: click[{opt}]",
        })
        assert r2.status_code == 200
        body = r2.get_json()
        assert body["action_valid"] is True
        assert body["protocol_version"] == "v2"
        assert body["action_parser_version"] == ACTION_PARSER_V2_VERSION
        assert body["env_step_skipped"] is False
        assert body["server_state_unchanged"] is False
        assert env.parsed_in_step == ("click", opt)

        # V2 invalid click skips env.step() completely and attests server_state_unchanged=True
        env.observation = "page [SEP] unchanged"
        env.parsed_in_step = None
        r2_inv = client.post("/step", json={
            "session_id": "s1",
            "response": "Thought: bad\nAction: click[不存在按钮]",
        })
        assert r2_inv.status_code == 200
        body_inv = r2_inv.get_json()
        assert body_inv["action_valid"] is False
        assert body_inv["env_step_skipped"] is True
        assert body_inv["server_state_unchanged"] is True
        assert env.parsed_in_step is None  # env.step() was NEVER invoked!

    # Confirm upstream module parse_action was cleanly restored after `_action_parser_scope` exited!
    assert engine_mod.parse_action(f"click[{opt}]")[0] == "click[卷翘cp"


def test_eval_policy_cli_v1_identity_unchanged_and_v2_blocks_formal_eval(tmp_path):
    eval_cli = importlib.import_module("scripts.eval_policy")
    # Default V1 parse should NOT inject harness keys into config (preserves Phase I resume identity)
    cfg_v1 = eval_cli.parse_config([
        "--scenario", "single_persona",
        "--model-path", "/tmp/model",
        "--manifest", "/tmp/m.json",
        "--output-dir", str(tmp_path / "out"),
    ])
    assert "harness" not in cfg_v1
    assert "harness_config" not in cfg_v1
    assert "allow_dev_manifest" not in cfg_v1

    # V2 preset + formal_evaluation must be rejected
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "tasks": [{"task_id": "1000000001", "scenario": "single_persona", "official_split": "test"}]
    }), encoding="utf-8")
    cfg_v2 = eval_cli.parse_config([
        "--scenario", "single_persona",
        "--model-path", "/tmp/model",
        "--manifest", str(manifest),
        "--output-dir", str(tmp_path / "out2"),
        "--harness", "v2_default",
    ])
    cfg_v2["formal_evaluation"] = True
    with pytest.raises(ValueError, match="Harness V2 cannot be used with frozen Phase I"):
        eval_cli.validate_inputs(cfg_v2)
