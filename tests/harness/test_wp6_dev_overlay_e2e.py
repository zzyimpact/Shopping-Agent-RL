"""WP6 CPU end-to-end integration test: Dev-SP-256/Smoke-32 v1.1 overlay + remote_teacher_env_service (V1 & V2) + Harness V2 + Eval V2."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

import pytest

from analysis.eval_v2_report import compare_eval_runs, load_eval_run, summarize_single_run
from data.phase2_dataset_loader import (
    compute_dataset_identity,
    load_phase2_dataset,
    load_smoke_subset,
)
from env.evaluation_rng import rng_contract
from harness import make_harness_factory
from training.eval import evaluate_policy, load_task_ids
from tests.training.test_rollout import FakePolicy

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_256_JSONL = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"
DEV_256_MANIFEST = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1_manifest.json"
SMOKE_32_JSONL = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_smoke_32_v1.1.jsonl"
SMOKE_32_MANIFEST = REPO_ROOT / "experiments/phase2/dev_sp_256/dev_smoke_32_v1.1_manifest.json"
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


def test_dev_and_smoke_v11_identity_and_loader_alignment():
    assert DEV_256_JSONL.is_file() and SMOKE_32_JSONL.is_file()

    # load_task_ids supports both JSONL and manifest JSON for Dev datasets
    ids_256_jsonl = load_task_ids(DEV_256_JSONL, scenario="single_persona", split=None)
    ids_256_man = load_task_ids(DEV_256_MANIFEST, scenario="single_persona", split=None)
    assert len(ids_256_jsonl) == 256
    assert ids_256_jsonl == ids_256_man

    ids_32_jsonl = load_task_ids(SMOKE_32_JSONL, scenario="single_persona", split=None)
    ids_32_man = load_task_ids(SMOKE_32_MANIFEST, scenario="single_persona", split=None)
    smoke_from_256 = load_smoke_subset(DEV_256_JSONL, SMOKE_32_MANIFEST)
    smoke_direct = load_phase2_dataset(SMOKE_32_JSONL)
    assert len(ids_32_jsonl) == 32
    assert ids_32_jsonl == ids_32_man == [r["task_id"] for r in smoke_from_256]
    # Content of Smoke-32 JSONL matches Dev-SP-256 v1.1 subset exactly on visible prompt & persona
    for a, b in zip(smoke_from_256, smoke_direct):
        assert a["task_id"] == b["task_id"]
        assert a["instruction_simple"] == b["instruction_simple"]
        assert a["user_persona"] == b["user_persona"]
        assert a["ground_truth_sha256"] == b["ground_truth_sha256"]

    id256 = compute_dataset_identity(DEV_256_JSONL, manifest_path=DEV_256_MANIFEST)
    id32 = compute_dataset_identity(SMOKE_32_JSONL, manifest_path=SMOKE_32_MANIFEST)
    assert id256["task_ids_sha256"] == "73265b788293f3b8c1d7d7e57f7601b2e90236d73e158ba61348222aad497fa7"
    assert id256["dataset_file_sha256"] == "48b4ca7832826e447962824097e5f9756d4286a58be4edcd70ef28edfa50b424"
    assert id32["task_ids_sha256"] == "4e0b4758235ceefce3deb7d937b3700bd6fe3f41ff26eb0e2df0cb9433821874"
    assert id32["dataset_file_sha256"] == "681d63bff773f64a9720e7858dc1b3a3832c484e3b61e467b14a49c82f498f92"


class _FlaskEnvClientAdapter:
    """Wraps Flask test_client on `remote_teacher_env_service.app` as an AgentRollout env client."""

    def __init__(self, app):
        self._app = app
        self._client = app.test_client()

    def health(self):
        resp = self._client.get("/health")
        assert resp.status_code == 200
        return resp.get_json()

    def reset(self, scenario: str, task_id: str):
        resp = self._client.post("/reset", json={"scenario": scenario, "task_id": str(task_id)})
        assert resp.status_code == 200, resp.get_data(as_text=True)
        return resp.get_json()

    def step(self, session_id: str, response: str, *, expected_task_id=None, expected_scenario=None):
        resp = self._client.post("/step", json={"session_id": session_id, "response": response})
        if resp.status_code == 422:
            from env.teacher_env_client import TeacherEnvError
            body = resp.get_json() or {}
            raise TeacherEnvError(
                f"HTTP 422: {body.get('error')}",
                kind="invalid_action",
                status_code=422,
                error_code=str(body.get("error") or ""),
            )
        assert resp.status_code == 200, resp.get_data(as_text=True)
        return resp.get_json()

    def release(self, session_id: str):
        resp = self._client.post("/release", json={"session_id": session_id})
        assert resp.status_code == 200
        return resp.get_json()

    def close(self):
        self._client.__exit__(None, None, None)


def test_real_cpu_dev_overlay_service_v1_vs_v2_and_resume_e2e(tmp_path: Path):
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
    saved_settings = dict(service.settings)
    saved_sessions = dict(service.sessions)

    smoke_records = load_phase2_dataset(SMOKE_32_JSONL)
    overlay_map = {r["task_id"]: r for r in smoke_records}
    overlay_id = compute_dataset_identity(SMOKE_32_JSONL)
    smoke_ids = set(overlay_map)

    try:
        service.settings.update({
            "catalog": CATALOG_PATH,
            "search_root": SEARCH_ROOT,
            "catalog_sha256": service._file_sha256_or_none(CATALOG_PATH),
            "custom_manifest_sha256": service._file_sha256_or_none(SMOKE_32_JSONL),
            "single_threaded": True,
            "source_fingerprint": "wp6-cpu-e2e-test",
            "max_sessions": 4,
            "task_split": "train",
            "formal_eval_seed": None,
            "train_seed": 1,
            "protocol_version": "v1",
            "custom_ids": {"single": set(smoke_ids), "single_persona": set(smoke_ids)},
            "dev_overlays": overlay_map,
            "dev_overlay_identity": overlay_id,
        })

        # 1. Verify /health exposes overlay identity, catalog hash, and train_rng
        client = _FlaskEnvClientAdapter(service.app)
        h1 = client.health()
        assert h1["protocol_version"] == "v1"
        assert h1["dev_overlay_count"] == 32
        assert h1["dev_overlay_file_sha256"] == overlay_id["dataset_file_sha256"]
        assert h1["dev_overlay_visible_content_sha256"] == overlay_id["policy_visible_content_sha256"]
        assert h1["train_rng"] == rng_contract(1)

        # 2. Verify /reset serves synthesized instruction_simple & sanitized persona (not original single instruction)
        s01 = smoke_records[0]  # D001 / 841425582369
        s02 = smoke_records[1]  # D004 / 853037010836
        r_a = client.reset("single_persona", s01["task_id"])
        assert r_a["instruction_simple"] == s01["instruction_simple"]
        assert s01["instruction_simple"] in r_a["policy_observation"]
        assert r_a["policy_context"]["user_persona"] == s01["user_persona"]
        assert "__reasoning__" not in r_a["policy_context"]["user_persona"]
        assert "用户ID" not in r_a["policy_context"]["user_persona"]
        # Original catalog product must remain unmutated!
        raw_cat_prod = service.settings["server"].product_item_dict[s01["task_id"]]
        assert raw_cat_prod["instructions"][0].get("instruction_simple") != s01["instruction_simple"]
        goal_a_price_upper = service.sessions[r_a["session_id"]]["goal"]["price_upper"]
        client.release(r_a["session_id"])

        # 3. Verify task-level RNG determinism independent of intervening tasks
        r_other = client.reset("single_persona", s02["task_id"])
        client.release(r_other["session_id"])
        r_b = client.reset("single_persona", s01["task_id"])
        goal_b_price_upper = service.sessions[r_b["session_id"]]["goal"]["price_upper"]
        assert goal_a_price_upper == goal_b_price_upper
        assert r_a["policy_observation"] == r_b["policy_observation"]
        client.release(r_b["session_id"])
        client.close()

        # 4. Run real V1 vs V2 comparison on S02 (853037010836, 1 goal option) with scripted mistake + recovery
        # S02 goal option & visible search keyword
        kw_s02 = s02["user_persona"]["行为特征"]["最近14天搜索关键词"][0]
        opt_s02 = s02["goal_options"][0]

        # V1 run: hits invalid button on item page -> immediately dies with invalid_action (r_succ=0)
        service.settings["protocol_version"] = "v1"
        v1_dir = tmp_path / "run_v1"
        evaluate_policy(
            policy=FakePolicy([
                f"Thought: search\nAction: search[{kw_s02}]",
                f"Thought: open\nAction: click[{s02['task_id']}]",
                "Thought: wrong button\nAction: click[不存在的按钮]",
            ]),
            scenario="single_persona",
            task_ids=[s02["task_id"]],
            env_factory=lambda: _FlaskEnvClientAdapter(service.app),
            output_dir=v1_dir,
            harness_factory=None,
            run_identity={"run_id": "wp6-cpu-e2e-v1", "trace_provenance": "cpu_scripted_e2e"},
        )

        # V2 run: same invalid button -> M4 local recovery -> selects real option -> buys -> r_succ=1.0!
        service.settings["protocol_version"] = "v2"
        v2_dir = tmp_path / "run_v2"
        evaluate_policy(
            policy=FakePolicy([
                f"Thought: search\nAction: search[{kw_s02}]",
                f"Thought: open\nAction: click[{s02['task_id']}]",
                "Thought: wrong button\nAction: click[不存在的按钮]",
                f"Thought: fix and pick option\nAction: click[{opt_s02}]",
                "Thought: buy\nAction: click[buy now]",
            ]),
            scenario="single_persona",
            task_ids=[s02["task_id"]],
            env_factory=lambda: _FlaskEnvClientAdapter(service.app),
            output_dir=v2_dir,
            harness_factory=make_harness_factory("v2_default"),
            run_identity={"run_id": "wp6-cpu-e2e-v2", "trace_provenance": "cpu_scripted_e2e"},
        )

        # 5. Verify resume on V2 dir skips already-completed S02 cleanly
        evaluate_policy(
            policy=FakePolicy([]),
            scenario="single_persona",
            task_ids=[s02["task_id"]],
            env_factory=lambda: _FlaskEnvClientAdapter(service.app),
            output_dir=v2_dir,
            resume=True,
            harness_factory=make_harness_factory("v2_default"),
            run_identity={"run_id": "wp6-cpu-e2e-v2", "trace_provenance": "cpu_scripted_e2e"},
        )

        # 6. Verify Evaluation V2 four-layer parity & paired comparison
        run_v1 = load_eval_run(v1_dir, label="V1-E2E")
        run_v2 = load_eval_run(v2_dir, label="V2-E2E")
        cmp = compare_eval_runs(run_v1, run_v2)
        assert cmp["baseline"]["terminal_metrics"]["r_succ"] == 0.0
        assert cmp["candidate"]["terminal_metrics"]["r_succ"] == 1.0
        assert cmp["paired_comparison"]["recovered_task_ids"] == [s02["task_id"]]
        # Both V1 and V2 uniformly classify the exact same raw model invalid button as 1 raw model error!
        assert cmp["baseline"]["four_layer_audit"]["model_raw_behavior"]["uniform_raw_model_error_turn_rate"]["numerator"] == 1
        assert cmp["candidate"]["four_layer_audit"]["model_raw_behavior"]["uniform_raw_model_error_turn_rate"]["numerator"] == 1
        assert cmp["baseline"]["four_layer_audit"]["system_outcomes_and_cost"]["system_invalid_termination_rate"]["numerator"] == 1
        assert cmp["candidate"]["four_layer_audit"]["system_outcomes_and_cost"]["system_invalid_termination_rate"]["numerator"] == 0
        assert cmp["candidate"]["four_layer_audit"]["model_recovery_dynamics"]["m4_next_turn_raw_valid_rate"]["rate"] == 1.0
        assert cmp["candidate"]["four_layer_audit"]["model_recovery_dynamics"]["m4_next_turn_env_accepted_rate"]["rate"] == 1.0
    finally:
        service.close_active()
        service.settings.clear()
        service.settings.update(saved_settings)
        service.sessions.clear()
        service.sessions.update(saved_sessions)
