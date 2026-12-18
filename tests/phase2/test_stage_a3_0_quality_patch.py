"""Stage A3.0 comprehensive regression tests for WP-A3.0-1, WP-A3.0-2, and WP-A3.0-4.

Covers:
  - WP-A3.0-1: Teacher CLI full-observation file delivery, zero truncation across long search lists,
    long product pages, multi-SKU pages, ultra-long (>40KB) observations, `start` + multi-turn `step`,
    truncation/tampering/ack detection, and target-ID click symmetry (zero side-channel).
  - WP-A3.0-2: Verifiable prefix replay distinguishing `verified_exact` vs `unverified_no_reference`
    vs `incomplete_reference` vs `mismatch` (including tracker internal state counters), plus strict
    structural whitelist & anti-leakage guards on Decision Views.
  - WP-A3.0-4: Fail-closed SFT-V2 data admission gates covering non-boolean Turn-Mask, wrong mask
    length, missing/inconsistent turn_records, native vs revised text consistency, missing lineage,
    non-trainable review status, illegal/unproven converted tasks, manifest/pool/registry hash
    mismatches, duplicate lineage views, over-length zero silent truncation, audit caveat
    preservation, and unauthorized formal training invocation blocking.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts/phase2"))

import sft_v2_teacher_cli as cli
from data.task_governance import (
    DEFAULT_GOVERNANCE_REGISTRY_PATH,
    GovernanceLeakageViolation,
    assert_sft_v2_task_ids_allowed,
)
from training.sft_v2 import FormalTrainingAuthorizationError, assert_formal_training_authorized
from training.sft_v2_data import (
    ManifestIntegrityError,
    OverLengthSampleError,
    build_tokenized_view_and_stats,
    derive_single_step_view_from_recovery,
    load_sft_v2_selection_view,
    sha256_file,
    tokenize_sft_v2_example,
    validate_sft_v2_record,
)
from training.sft_v2_replay import replay_to_branch, sha256_text
from training.sft_v2_teacher_views import CausalLeakageError, assert_decision_view_clean

REGISTRY_PATH = REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH
QWEN3_TOKENIZER_PATH = Path("/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e0-base-mlx-q8")


class _FakeEnvResp:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload


class _MockTeacherEnvClient:
    """Deterministic in-memory V2 env client supporting long search lists, multi-SKU & ultra-long pages."""

    def __init__(self, pages: dict[str, tuple[str, dict[str, Any], bool]]) -> None:
        self.pages = pages
        self.step_idx = 0
        self.released: list[str] = []

    def reset(self, scenario: str, task_id: str) -> _FakeEnvResp:
        from rollout.prompt import prompt_hash

        obs, avail, _ = self.pages["reset"]
        sys_prompt = "你正在进行一次网上购物模拟，请输出 Thought 和 Action。"
        return _FakeEnvResp({
            "session_id": "mock_sess_1",
            "policy_context": {
                "system_prompt": sys_prompt,
                "source": "mock_test",
                "prompt_hash": prompt_hash(sys_prompt),
                "user_persona": {"偏好": "测试"},
            },
            "policy_observation": obs,
            "available_actions": avail,
            "protocol_version": "v2",
        })

    def step(self, session_id: str, payload: str, *, expected_task_id: str, expected_scenario: str) -> _FakeEnvResp:
        self.step_idx += 1
        key = f"step_{self.step_idx}"
        if key not in self.pages:
            key = "terminal"
        obs, avail, done = self.pages[key]
        out: dict[str, Any] = {
            "policy_observation": obs,
            "available_actions": avail,
            "action_valid": True,
            "done": done,
        }
        if done:
            out["reward_metrics"] = {"r_succ": 1.0, "r_finish": 1.0}
            out["purchase"] = {"asin": expected_task_id, "price": 88.0}
        return _FakeEnvResp(out)

    def release(self, session_id: str) -> None:
        self.released.append(session_id)


def _make_base_record(
    *,
    record_id: str = "rec_a3_001",
    source_lineage_id: str = "lin_a3_001",
    task_id: str = "801190962445",
    review_status: str = "full_supervision_candidate",
    turn_loss_mask: list[Any] | None = None,
) -> dict[str, Any]:
    r0 = "Thought: 搜索白酒。\nAction: search[白酒]"
    r1 = "Thought: 进入详情页。\nAction: click[801190962445]"
    r2 = "Thought: 选择500ml并核对参考标价。\nAction: click[500ml]"
    r3 = "Thought: 综合可见证据判断满足条件，下单。\nAction: click[buy now]"
    return {
        "record_id": record_id,
        "source_lineage_id": source_lineage_id,
        "task_id": task_id,
        "scenario": "single_persona",
        "source_pool": "train_pool_v2_official_sp",
        "harness_version": "v2.2-v2_default",
        "env_seed": 1,
        "sample_type": "multi_step_recovery",
        "data_origin": "teacher_delta",
        "review_status": review_status,
        "capability_tags": ["C_pre_purchase_decision"],
        "audit_caveats": [],
        "messages": [
            {"role": "system", "content": "你正在进行一次网上购物模拟。"},
            {"role": "user", "content": "找一瓶500ml白酒。\n\n搜索功能是否可用: True\n\n可点击的按钮: []"},
            {"role": "assistant", "content": r0},
            {"role": "user", "content": "商品列表: 801190962445 桂林白酒 89元。\n\n可点击的按钮: [\"801190962445\"]"},
            {"role": "assistant", "content": r1},
            {"role": "user", "content": "详情页: 801190962445 未选: 500ml。\n\n可点击的按钮: [\"500ml\", \"buy now\"]"},
            {"role": "assistant", "content": r2},
            {"role": "user", "content": "详情页: 已选500ml。\n\n可点击的按钮: [\"buy now\"]"},
            {"role": "assistant", "content": r3},
        ],
        "turn_loss_mask": [False, False, True, True] if turn_loss_mask is None else turn_loss_mask,
        "turn_records": [
            {"turn_index": 0, "actor": "student_e1", "raw_model_response": r0, "action_canonicalized": False, "harness_intervention": "none"},
            {"turn_index": 1, "actor": "student_e1", "raw_model_response": r1, "action_canonicalized": False, "harness_intervention": "none"},
            {"turn_index": 2, "actor": "teacher_delta", "raw_model_response": r2, "action_canonicalized": False, "harness_intervention": "none"},
            {"turn_index": 3, "actor": "teacher_delta", "raw_model_response": r3, "action_canonicalized": False, "harness_intervention": "none"},
        ],
    }


# ---------------------------------------------------------------------------
# WP-A3.0-1 Tests: Teacher CLI Full Observation Delivery & Integrity
# ---------------------------------------------------------------------------

def test_cli_full_observation_delivery_long_pages_and_truncation_detection(tmp_path: Path):
    obs_dir = tmp_path / "obs_views"
    long_search_list = " [SEP] ".join(
        [f"{700000000000 + i} [SEP] 某品牌测试商品超长标题第{i}号详情关键词描述文本 [SEP] {50 + i}.0 to {150 + i}.0" for i in range(40)]
    )
    long_detail = "商品长详情页内容 " + ("材质说明/尺寸参数/售后说明/规格细节 " * 300)
    multi_sku = "颜色分类 [SEP] " + " [SEP] ".join(f"{i:02d}款【网格玉石规格选项】(非加热)" for i in range(30))
    ultra_long = "超长观测负载 " + ("中文商品与规格详细信息区块-" * 1800)  # > 40KB UTF-8
    assert len(ultra_long.encode("utf-8")) > 40000

    for name, obs_text in [
        ("long_search_list", long_search_list),
        ("long_detail_page", long_detail),
        ("multi_sku_page", multi_sku),
        ("ultra_long_40kb", ultra_long),
    ]:
        payload = {
            "schema_version": "sft-v2-teacher-obs-v2",
            "delivery_kind": "step",
            "session_id": f"sess_{name}",
            "anon_case_id": "case_test_001",
            "status": "active",
            "env_done": False,
            "episode_ended": False,
            "next_teacher_step": 1,
            "max_teacher_steps": 8,
            "remaining_teacher_steps": 8,
            "current_env_turn_1based": 3,
            "remaining_env_turn_budget": 28,
            "observation": obs_text,
            "observation_char_len": len(obs_text),
            "observation_utf8_bytes": len(obs_text.encode("utf-8")),
            "observation_sha256": sha256_text(obs_text),
            "available_actions": {"has_search_bar": False, "clickables": ["back to search", "700000000000"]},
            "available_actions_sha256": sha256_text(
                json.dumps({"has_search_bar": False, "clickables": ["back to search", "700000000000"]}, ensure_ascii=False, sort_keys=True)
            ),
            "truncated": False,
        }
        delivery = cli.write_and_verify_observation_file(
            obs_dir=obs_dir,
            session_id=f"sess_{name}",
            filename="turn_001_step.json",
            payload=payload,
        )
        obs_path = Path(delivery["observation_file"])
        loaded = cli.verify_observation_file_integrity(
            obs_path=obs_path,
            expected_sha256=delivery["observation_sha256"],
            expected_char_len=delivery["observation_char_len"],
            expected_utf8_bytes=delivery["observation_utf8_bytes"],
            expected_file_sha256=delivery["file_sha256"],
            expected_file_utf8_bytes=delivery["file_utf8_bytes"],
            expected_session_id=f"sess_{name}",
            expected_next_teacher_step=1,
            expected_delivery_kind="step",
            expected_available_actions_sha256=delivery["available_actions_sha256"],
        )
        assert loaded["observation"] == obs_text
        assert loaded["truncated"] is False

    # Simulate truncated/tampered observation file on disk -> MUST raise ObservationIntegrityError
    tampered_path = obs_dir / "sess_ultra_long_40kb" / "turn_001_step.json"
    tampered_obj = json.loads(tampered_path.read_text(encoding="utf-8"))
    orig_sha = tampered_obj["observation_sha256"]
    orig_len = tampered_obj["observation_char_len"]
    orig_file_sha = hashlib.sha256(tampered_path.read_bytes()).hexdigest()
    tampered_obj["observation"] = tampered_obj["observation"][:500]  # silent truncation!
    tampered_path.write_text(json.dumps(tampered_obj, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(cli.ObservationIntegrityError, match="truncation/length mismatch"):
        cli.verify_observation_file_integrity(
            obs_path=tampered_path,
            expected_sha256=orig_sha,
            expected_char_len=orig_len,
        )

    # Verify full-bundle obs_file_sha256 ack enforcement (missing, wrong, inner-only, stale rejected)
    with pytest.raises(cli.ObservationIntegrityError, match="Missing required --ack-obs-file-sha256"):
        cli.verify_obs_ack(None, orig_file_sha)
    with pytest.raises(cli.ObservationIntegrityError, match="mismatch"):
        cli.verify_obs_ack("deadbeef12345678", orig_file_sha)
    with pytest.raises(cli.ObservationIntegrityError, match="inner-only observation_sha256"):
        cli.verify_obs_ack(orig_sha[:16], orig_file_sha, inner_observation_sha256=orig_sha)
    assert cli.verify_obs_ack(orig_file_sha[:16], orig_file_sha, inner_observation_sha256=orig_sha) is True


def test_cli_start_multi_step_and_target_id_click_symmetry(tmp_path: Path, monkeypatch, capsys):
    """End-to-end CLI start -> step (clicking hidden target ID!) -> step (buy now) with zero side-channel."""
    hidden_target_id = "749253634247"
    other_id = "808384136220"

    long_list_obs = (
        f"Instruction: [SEP] 买陈酿上海老窖 [SEP] Page 1 [SEP] "
        f"{hidden_target_id} [SEP] 神仙大曲 上海老窖1608五年陈酿 [SEP] 80.0 to 302.0 [SEP] "
        f"{other_id} [SEP] 其他白酒 [SEP] 268.0 [SEP] " + ("额外列表项 " * 500)
    )
    list_avail = {"has_search_bar": False, "clickables": ["back to search", hidden_target_id, other_id]}
    detail_obs = "商品详情: 规格描述 46度上海老窖4瓶礼盒装 价格: 80.0 to 302.0 " + ("详细说明 " * 300)
    detail_avail = {"has_search_bar": False, "clickables": ["< prev", "46度上海老窖4瓶礼盒装", "buy now"]}

    pages = {
        "reset": ("WebShop [SEP] 买陈酿上海老窖 [SEP] Search", {"has_search_bar": True, "clickables": ["search"]}, False),
        "step_1": (long_list_obs, list_avail, False),
        "step_2": (detail_obs, detail_avail, False),
        "step_3": ("Thank you for shopping!", {"has_search_bar": False, "clickables": []}, True),
    }

    def _fake_client_factory(*args, **kwargs):
        return _MockTeacherEnvClient(pages)

    monkeypatch.setattr(cli, "TeacherEnvClient", _fake_client_factory)

    # First run replay once to capture exact expected prefix state
    ver0, _ = replay_to_branch(
        client=_MockTeacherEnvClient(pages),
        task_id=hidden_target_id,
        scenario="single_persona",
        prefix_raw_responses=["Thought: 搜索。\nAction: search[上海老窖]"],
        harness_preset="v2_default",
        env_seed=1,
    )
    # Without reference, verified_exact MUST be False!
    assert ver0.verified_exact is False
    assert ver0.verification_status == "unverified_no_reference"

    store_path = tmp_path / "internal_store.json"
    store_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "anon_case_id": "case_sym_001",
                        "source_candidate_id": "cand_sym_001",
                        "task_id": hidden_target_id,
                        "scenario": "single_persona",
                        "harness_version": ver0.harness_version,
                        "harness_config_sha256": ver0.harness_config_sha256,
                        "env_seed": 1,
                        "branch_turn_1based": 2,
                        "prefix_raw_responses": ["Thought: 搜索。\nAction: search[上海老窖]"],
                        "prefix_messages_verified": ver0.messages_at_branch,
                        "prefix_turns_verified": [t.to_dict() for t in ver0.replayed_turns],
                        "branch_observation_sent": ver0.branch_observation_sent,
                        "branch_available_actions": ver0.branch_available_actions,
                        "branch_tracker_snapshot": ver0.branch_tracker_snapshot,
                        "student_original_response_at_branch": "Thought: 乱点\nAction: click[808384136220]",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    sess_dir = tmp_path / "sessions"
    obs_dir = tmp_path / "obs_views"

    # 1. start
    cli.cmd_start(SimpleNamespace(
        internal_store=str(store_path),
        session_dir=str(sess_dir),
        obs_dir=str(obs_dir),
        endpoint="http://mock",
        case="case_sym_001",
        max_teacher_steps=6,
        config_type="teacher_delta",
        isolation_level="restricted_context_procedural",
        teacher_actor="teacher_test",
    ))
    start_stdout = capsys.readouterr().out
    assert len(start_stdout.encode("utf-8")) < 1500  # compact stdout never triggers tool truncation!
    start_obj = json.loads(start_stdout)
    sid = start_obj["session_id"]
    assert start_obj["obs_integrity_verified"] is True
    assert Path(start_obj["observation_file"]).is_file()
    # Full untruncated observation is in the file!
    obs0 = json.loads(Path(start_obj["observation_file"]).read_text(encoding="utf-8"))
    assert len(obs0["observation"]) == start_obj["observation_char_len"]
    assert "task_id" not in obs0

    # 2. step 1: clicking the hidden target_id MUST succeed cleanly with ZERO safety guard error!
    cli.cmd_step(SimpleNamespace(
        session_dir=str(sess_dir),
        obs_dir=str(obs_dir),
        endpoint="http://mock",
        session=sid,
        expected_step=1,
        response=f"Thought: 第一条高度匹配，点击核验。\nAction: click[{hidden_target_id}]",
        response_file=None,
        ack_obs_file_sha256=start_obj["obs_file_sha256"][:16],
        ack_obs_sha256=None,
    ))
    step1_stdout = capsys.readouterr().out
    assert len(step1_stdout.encode("utf-8")) < 1800
    step1_obj = json.loads(step1_stdout)
    assert step1_obj["executed_action"] == f"click[{hidden_target_id}]"
    assert step1_obj["action_valid"] is True
    assert step1_obj["obs_integrity_verified"] is True
    assert step1_obj["obs_bundle_integrity_verified"] is True

    # 3. step 2: missing ack, stale step-1 ack, inner-only observation_sha256, and debug bypass MUST ALL fail closed!
    with pytest.raises(SystemExit, match="Missing required --ack-obs-file-sha256"):
        cli.cmd_step(SimpleNamespace(
            session_dir=str(sess_dir),
            obs_dir=str(obs_dir),
            endpoint="http://mock",
            session=sid,
            expected_step=2,
            response="Thought: 购买。\nAction: click[buy now]",
            response_file=None,
            ack_obs_file_sha256=None,
            ack_obs_sha256=None,
        ))
    with pytest.raises(SystemExit, match="Stale observation bundle SHA-256"):
        cli.cmd_step(SimpleNamespace(
            session_dir=str(sess_dir),
            obs_dir=str(obs_dir),
            endpoint="http://mock",
            session=sid,
            expected_step=2,
            response="Thought: 购买。\nAction: click[buy now]",
            response_file=None,
            ack_obs_file_sha256=start_obj["obs_file_sha256"][:16],
            ack_obs_sha256=None,
        ))
    with pytest.raises(SystemExit, match="inner-only observation_sha256"):
        cli.cmd_step(SimpleNamespace(
            session_dir=str(sess_dir),
            obs_dir=str(obs_dir),
            endpoint="http://mock",
            session=sid,
            expected_step=2,
            response="Thought: 购买。\nAction: click[buy now]",
            response_file=None,
            ack_obs_file_sha256=step1_obj["observation_sha256"][:16],
            ack_obs_sha256=None,
        ))
    with pytest.raises(SystemExit, match="bypass is forbidden"):
        cli.cmd_step(SimpleNamespace(
            session_dir=str(sess_dir),
            obs_dir=str(obs_dir),
            endpoint="http://mock",
            session=sid,
            expected_step=2,
            response="Thought: 购买。\nAction: click[buy now]",
            response_file=None,
            ack_obs_file_sha256=step1_obj["obs_file_sha256"][:16],
            ack_obs_sha256=None,
            allow_missing_obs_ack=True,
        ))

    # 4. step 2 with valid full-bundle file SHA-256 ack -> completes terminal buy now & verifies turn-by-turn resume!
    cli.cmd_step(SimpleNamespace(
        session_dir=str(sess_dir),
        obs_dir=str(obs_dir),
        endpoint="http://mock",
        session=sid,
        expected_step=2,
        response="Thought: 信息充分，直接购买。\nAction: click[buy now]",
        response_file=None,
        ack_obs_file_sha256=step1_obj["obs_file_sha256"][:16],
        ack_obs_sha256=None,
    ))
    step2_obj = json.loads(capsys.readouterr().out)
    assert step2_obj["episode_ended"] is True
    assert step2_obj["session_status"] == "completed_env"
    # Verify internal session state recorded full turn-by-turn verified resume & bundle integrity
    saved_state = json.loads((sess_dir / f"{sid}.json").read_text(encoding="utf-8"))
    assert all(t["resume_replay_verification_status"] == "verified_exact" for t in saved_state["teacher_turns"])
    assert all(t["obs_bundle_integrity_verified"] is True for t in saved_state["teacher_turns"])


def test_cli_full_bundle_tamper_messages_available_actions_and_cross_session(tmp_path: Path, monkeypatch, capsys):
    """WP1.1 A3.1-Prep regression: tampering historical `messages` (even when `observation` is untouched,
    as in Case 003), tampering `available_actions`, cross-session ack replay, and CLI bypass flag rejection."""
    obs_text = "Short current observation (595B style) with key titles in historical messages."
    avail = {"has_search_bar": False, "clickables": ["< prev", "buy now"]}
    hist_msgs = [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "历史搜索列表里包含关键商品标题：桂林老三花52度米香型白酒"},
        {"role": "assistant", "content": "Thought: 查看商品。\nAction: click[801190962445]"},
        {"role": "user", "content": obs_text},
    ]
    payload = {
        "schema_version": "sft-v2-teacher-obs-v2",
        "delivery_kind": "start",
        "session_id": "sess_case003_a",
        "anon_case_id": "case_a2_003",
        "status": "active",
        "env_done": False,
        "episode_ended": False,
        "next_teacher_step": 1,
        "max_teacher_steps": 6,
        "remaining_teacher_steps": 6,
        "current_env_turn_1based": 3,
        "remaining_env_turn_budget": 28,
        "messages": hist_msgs,
        "messages_count": len(hist_msgs),
        "messages_sha256": sha256_text(json.dumps(hist_msgs, ensure_ascii=False)),
        "observation": obs_text,
        "observation_char_len": len(obs_text),
        "observation_utf8_bytes": len(obs_text.encode("utf-8")),
        "observation_sha256": sha256_text(obs_text),
        "available_actions": avail,
        "available_actions_sha256": sha256_text(json.dumps(avail, ensure_ascii=False, sort_keys=True)),
        "truncated": False,
    }
    obs_dir = tmp_path / "obs_views"
    deliv_a = cli.write_and_verify_observation_file(
        obs_dir=obs_dir,
        session_id="sess_case003_a",
        filename="turn_000_start.json",
        payload=payload,
    )
    # Build a second session with IDENTICAL observation & messages -> MUST yield a different file_sha256!
    payload_b = dict(payload, session_id="sess_case003_b")
    deliv_b = cli.write_and_verify_observation_file(
        obs_dir=obs_dir,
        session_id="sess_case003_b",
        filename="turn_000_start.json",
        payload=payload_b,
    )
    assert deliv_a["observation_sha256"] == deliv_b["observation_sha256"]
    assert deliv_a["file_sha256"] != deliv_b["file_sha256"]
    # Cross-session ack MUST fail!
    with pytest.raises(cli.ObservationIntegrityError, match="wrong turn or wrong session"):
        cli.verify_obs_ack(deliv_b["file_sha256"][:16], deliv_a["file_sha256"])

    # 1. Tamper ONLY historical messages[1] (leaving current `observation` completely untouched!) -> MUST fail!
    p_a = Path(deliv_a["observation_file"])
    orig_bytes = p_a.read_bytes()
    tampered_msgs = json.loads(orig_bytes.decode("utf-8"))
    tampered_msgs["messages"][1]["content"] = "被篡改的历史商品列表"
    p_a.write_text(json.dumps(tampered_msgs, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(cli.ObservationIntegrityError, match="Full observation bundle file SHA-256 mismatch"):
        cli.verify_observation_file_integrity(
            obs_path=p_a,
            expected_sha256=deliv_a["observation_sha256"],
            expected_char_len=deliv_a["observation_char_len"],
            expected_utf8_bytes=deliv_a["observation_utf8_bytes"],
            expected_file_sha256=deliv_a["file_sha256"],
            expected_file_utf8_bytes=deliv_a["file_utf8_bytes"],
            expected_session_id="sess_case003_a",
            expected_next_teacher_step=1,
            expected_available_actions_sha256=deliv_a["available_actions_sha256"],
            expected_messages_sha256=deliv_a["messages_sha256"],
        )
    # Even without expected_file_sha256, internal messages_sha256 consistency check MUST catch it!
    with pytest.raises(cli.ObservationIntegrityError, match="Historical messages SHA-256 tamper"):
        cli.verify_observation_file_integrity(
            obs_path=p_a,
            expected_sha256=deliv_a["observation_sha256"],
            expected_char_len=deliv_a["observation_char_len"],
            expected_utf8_bytes=deliv_a["observation_utf8_bytes"],
        )

    # 2. Tamper ONLY available_actions (leaving observation and messages untouched!) -> MUST fail!
    p_a.write_bytes(orig_bytes)
    tampered_avail = json.loads(orig_bytes.decode("utf-8"))
    tampered_avail["available_actions"]["clickables"].append("999999999999")
    p_a.write_text(json.dumps(tampered_avail, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(cli.ObservationIntegrityError, match="available_actions SHA-256 tamper"):
        cli.verify_observation_file_integrity(
            obs_path=p_a,
            expected_sha256=deliv_a["observation_sha256"],
            expected_char_len=deliv_a["observation_char_len"],
            expected_utf8_bytes=deliv_a["observation_utf8_bytes"],
        )

    # 3. Verify --allow-missing-obs-ack is completely removed from production CLI parser
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/phase2/sft_v2_teacher_cli.py"),
            "step",
            "--session", "sess_fake",
            "--response", "Thought: x\nAction: click[buy now]",
            "--allow-missing-obs-ack",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "unrecognized arguments: --allow-missing-obs-ack" in proc.stderr


# ---------------------------------------------------------------------------
# WP-A3.0-2 Tests: Exact Replay Status Distinction & Decision View Whitelist
# ---------------------------------------------------------------------------

def test_replay_distinguishes_verified_vs_unverified_incomplete_and_tracker_mismatch():
    pages = {
        "reset": ("WebShop [SEP] 找商品 [SEP] Search", {"has_search_bar": True, "clickables": ["search"]}, False),
        "step_1": ("Page 1 [SEP] 111 商品A 50.0", {"has_search_bar": False, "clickables": ["111"]}, False),
    }
    raw_pref = ["Thought: 搜索\nAction: search[商品A]"]

    # 1. No reference -> MUST NOT claim verified_exact=True
    ver_noref, _ = replay_to_branch(
        client=_MockTeacherEnvClient(pages),
        task_id="111",
        prefix_raw_responses=raw_pref,
    )
    assert ver_noref.verified_exact is False
    assert ver_noref.verification_status == "unverified_no_reference"

    # 2. Complete reference -> verified_exact=True
    ref_turns = [t.to_dict() for t in ver_noref.replayed_turns]
    ref_branch = {
        "policy_observation_sent": ver_noref.branch_observation_sent,
        "available_actions": ver_noref.branch_available_actions,
        "pre_step_tracker_state_snapshot": ver_noref.branch_tracker_snapshot,
        "env_seed": 1,
        "turn_1based": 2,
    }
    ver_ok, _ = replay_to_branch(
        client=_MockTeacherEnvClient(pages),
        task_id="111",
        prefix_raw_responses=raw_pref,
        expected_native_turns=ref_turns,
        expected_branch_turn_record=ref_branch,
        expected_harness_config_sha256=ver_noref.harness_config_sha256,
        expected_env_seed=1,
    )
    assert ver_ok.verified_exact is True
    assert ver_ok.verification_status == "verified_exact"
    assert "turn.tracker_state_snapshot" in ver_ok.verified_fields
    assert "branch.tracker_state_snapshot" in ver_ok.verified_fields

    # 3. Wrong expected_native_turns length -> incomplete_reference
    ver_len, _ = replay_to_branch(
        client=_MockTeacherEnvClient(pages),
        task_id="111",
        prefix_raw_responses=raw_pref,
        expected_native_turns=[],
        expected_branch_turn_record=ref_branch,
    )
    assert ver_len.verified_exact is False
    assert ver_len.verification_status == "incomplete_reference"

    # 4. Tampered tracker internal state counter (no_progress_search_streak) -> mismatch!
    bad_branch = dict(ref_branch)
    bad_snap = dict(ref_branch["pre_step_tracker_state_snapshot"])
    bad_snap["no_progress_search_streak"] = 99
    bad_branch["pre_step_tracker_state_snapshot"] = bad_snap
    ver_snap, _ = replay_to_branch(
        client=_MockTeacherEnvClient(pages),
        task_id="111",
        prefix_raw_responses=raw_pref,
        expected_native_turns=ref_turns,
        expected_branch_turn_record=bad_branch,
    )
    assert ver_snap.verified_exact is False
    assert ver_snap.verification_status == "mismatch"
    assert any(d.field == "branch_tracker_state_snapshot" for d in ver_snap.diffs)


def test_decision_view_strict_whitelist_and_future_leakage_guards():
    obs1 = "列表包含 801190962445 桂林白酒"
    clean = {
        "schema_version": "sft-v2-decision-view-v2",
        "anon_case_id": "case_a2_001",
        "decision_mode": "delta_multi_turn",
        "scenario": "single_persona",
        "harness_version": "v2.2-v2_default",
        "current_turn_1based": 2,
        "max_total_turns": 30,
        "remaining_env_turn_budget": 29,
        "max_teacher_steps": 8,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "找白酒"},
            {"role": "assistant", "content": "Thought: 搜索。\nAction: search[白酒]"},
            {"role": "user", "content": obs1},
        ],
        "current_observation_sent": obs1,
        "current_available_actions": {"has_search_bar": False, "clickables": ["801190962445"]},
    }
    assert_decision_view_clean(
        clean,
        forbidden_task_id="801190962445",
        expected_prefix_messages=clean["messages"],
        expected_prefix_turn_count=1,
        forbidden_student_branch_response="Thought: 学生分叉点响应\nAction: click[999]",
        forbidden_future_observations=["未来详情页观测内容"],
    )

    # Unknown unlisted top-level field MUST fail closed under strict whitelist
    with pytest.raises(CausalLeakageError, match="Unknown/non-whitelisted"):
        assert_decision_view_clean({**clean, "secret_hint": "buy_first"})

    # Unknown key inside message dict MUST fail closed
    bad_msg = dict(clean)
    bad_msg["messages"] = [*clean["messages"][:-1], {"role": "user", "content": obs1, "is_target": True}]
    with pytest.raises(CausalLeakageError, match="Unknown key"):
        assert_decision_view_clean(bad_msg)

    # Future observation injected MUST fail closed
    fut_obs = "未来详情页观测内容"
    bad_fut = dict(clean)
    bad_fut["messages"] = [*clean["messages"][:-1], {"role": "user", "content": fut_obs}]
    bad_fut["current_observation_sent"] = fut_obs
    with pytest.raises(CausalLeakageError, match="Future post-branch observation"):
        assert_decision_view_clean(bad_fut, forbidden_future_observations=[fut_obs])

    # Leaked student branch response MUST fail closed
    branch_resp = "Thought: 学生分叉点错误响应\nAction: click[999]"
    bad_resp = dict(clean)
    bad_resp["messages"] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "找白酒"},
        {"role": "assistant", "content": branch_resp},
        {"role": "user", "content": obs1},
    ]
    with pytest.raises(CausalLeakageError, match="original branch response leaked"):
        assert_decision_view_clean(bad_resp, forbidden_student_branch_response=branch_resp)

    # Prefix message mismatch MUST fail closed
    with pytest.raises(CausalLeakageError, match="do not match verified native prefix"):
        assert_decision_view_clean(clean, expected_prefix_messages=clean["messages"][:2])


# ---------------------------------------------------------------------------
# WP-A3.0-4 Tests: Fail-Closed SFT-V2 Admission Gates & Formal Training Guard
# ---------------------------------------------------------------------------

def test_sft_v2_fail_closed_validation_edge_cases(tmp_path: Path):
    # 1. Non-boolean Turn-Mask ("false", 1, 0, None) MUST be rejected!
    for bad_mask in (
        ["false", False, True, True],
        [0, 0, 1, 1],
        [False, None, True, True],
    ):
        with pytest.raises(ValueError, match="strictly Python bool"):
            validate_sft_v2_record(_make_base_record(turn_loss_mask=bad_mask))

    # 2. Wrong mask length MUST be rejected
    with pytest.raises(ValueError, match="turn_loss_mask length"):
        validate_sft_v2_record(_make_base_record(turn_loss_mask=[False, True]))

    # 3. Missing / empty / wrong-length turn_records MUST be rejected (never silently skipped!)
    for bad_tr in (None, [], _make_base_record()["turn_records"][:2]):
        rec = _make_base_record()
        rec["turn_records"] = bad_tr
        with pytest.raises(ValueError, match="missing or mismatched turn_records"):
            validate_sft_v2_record(rec)

    # 4. Unflagged modification of supervised text MUST be rejected
    rec_silent = _make_base_record()
    rec_silent["messages"][6]["content"] = "Thought: 偷偷修改了Thought但没打标。\nAction: click[500ml]"
    with pytest.raises(ValueError, match="diverges from raw_model_response"):
        validate_sft_v2_record(rec_silent)

    # 5. Thought revision altering Action OR unapproved MUST be rejected; approved preserving Action succeeds!
    rec_rev_bad_act = _make_base_record()
    rev_bad = "Thought: 修订后Thought。\nAction: click[buy now]"
    rec_rev_bad_act["messages"][6]["content"] = rev_bad
    rec_rev_bad_act["turn_records"][2].update({
        "thought_revised": True,
        "revised_supervised_content": rev_bad,
        "revision_reason": "test",
        "revision_origin": "stage_a3_0_patch",
        "revision_audit_status": "approved",
    })
    with pytest.raises(ValueError, match="altered Action"):
        validate_sft_v2_record(rec_rev_bad_act)

    rec_rev_ok = _make_base_record()
    rev_good = "Thought: 经核验页面参考标价并结合区间价审慎判断，先显式选择500ml。\nAction: click[500ml]"
    rec_rev_ok["messages"][6]["content"] = rev_good
    rec_rev_ok["turn_records"][2].update({
        "thought_revised": True,
        "revised_supervised_content": rev_good,
        "revision_reason": "价格认知校准",
        "revision_origin": "stage_a3_0_patch",
        "revision_audit_status": "approved",
    })
    ex_rev = validate_sft_v2_record(rec_rev_ok)
    assert ex_rev.record_id == "rec_a3_001"

    # 6. Missing source_lineage_id MUST fail (no silent default to record_id!)
    rec_nolin = _make_base_record()
    del rec_nolin["source_lineage_id"]
    with pytest.raises(ValueError, match="source_lineage_id"):
        validate_sft_v2_record(rec_nolin)

    # 7. audit_record status mismatch MUST fail
    rec_am = _make_base_record(review_status="full_supervision_candidate")
    rec_am["audit_record"] = {"final_review_status": "needs_repair"}
    with pytest.raises(ValueError, match="mismatches audit_record"):
        validate_sft_v2_record(rec_am)

    # 8. Manifest pool hash mismatch & registry hash mismatch MUST fail closed
    pool_path = tmp_path / "pool.jsonl"
    rec_good = _make_base_record()
    rec_good["audit_caveats"] = ["mild_subpage_check_overhead"]
    pool_path.write_text(json.dumps(rec_good, ensure_ascii=False) + "\n", encoding="utf-8")
    real_pool_sha = sha256_file(pool_path)
    real_reg_sha = sha256_file(REGISTRY_PATH)

    m_bad_pool = tmp_path / "m_bad_pool.json"
    m_bad_pool.write_text(
        json.dumps({"selected_record_ids": ["rec_a3_001"], "master_pool_sha256": "0" * 64}),
        encoding="utf-8",
    )
    with pytest.raises(ManifestIntegrityError, match="MASTER_POOL_SHA256_MISMATCH"):
        load_sft_v2_selection_view(master_pool_jsonl=pool_path, selection_manifest_json=m_bad_pool, registry_path=REGISTRY_PATH)

    m_bad_reg = tmp_path / "m_bad_reg.json"
    m_bad_reg.write_text(
        json.dumps({"selected_record_ids": ["rec_a3_001"], "master_pool_sha256": real_pool_sha, "governance_registry_sha256": "f" * 64}),
        encoding="utf-8",
    )
    with pytest.raises(GovernanceLeakageViolation, match="GOVERNANCE_REGISTRY_SHA256_MISMATCH"):
        load_sft_v2_selection_view(master_pool_jsonl=pool_path, selection_manifest_json=m_bad_reg, registry_path=REGISTRY_PATH)

    # 9. Unapproved manifest under require_formal_approval=True MUST fail closed
    m_unapproved = tmp_path / "m_unapproved.json"
    m_unapproved.write_text(
        json.dumps({
            "selected_record_ids": ["rec_a3_001"],
            "master_pool_sha256": real_pool_sha,
            "governance_registry_sha256": real_reg_sha,
            "approval_status": "pilot_engineering_verification_only_not_frozen_for_training",
        }),
        encoding="utf-8",
    )
    with pytest.raises(ManifestIntegrityError, match="FORMAL_TRAINING_NOT_APPROVED"):
        load_sft_v2_selection_view(
            master_pool_jsonl=pool_path,
            selection_manifest_json=m_unapproved,
            registry_path=REGISTRY_PATH,
            require_formal_approval=True,
        )

    # 10. Exploratory dry-run succeeds and preserves audit_caveats!
    exs, gov = load_sft_v2_selection_view(
        master_pool_jsonl=pool_path,
        selection_manifest_json=m_unapproved,
        registry_path=REGISTRY_PATH,
        require_formal_approval=False,
    )
    assert len(exs) == 1
    assert exs[0].audit_caveats == ("mild_subpage_check_overhead",)
    assert gov["master_pool_sha256_bound"] is True

    # 11. Formal training authorization guard blocks unauthorized calls cleanly
    with pytest.raises(FormalTrainingAuthorizationError, match="FORMAL_TRAINING_BLOCKED"):
        assert_formal_training_authorized(
            dry_run=False,
            authorize_formal_training=False,
            manifest_approval_status="approved_for_formal_training",
        )
    with pytest.raises(FormalTrainingAuthorizationError, match="FORMAL_TRAINING_BLOCKED"):
        assert_formal_training_authorized(
            dry_run=False,
            authorize_formal_training=True,
            manifest_approval_status="pilot_engineering_verification_only_not_frozen_for_training",
        )
    # Also verify CLI entrypoint blocks non-dry-run unauthorized call with non-zero exit
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/phase2/train_sft_v2.py"),
            "--master-pool", str(pool_path),
            "--selection-manifest", str(m_unapproved),
            "--tokenizer-path", str(QWEN3_TOKENIZER_PATH),
            "--output-dir", str(tmp_path / "out_unauth"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "FORMAL_TRAINING_BLOCKED" in proc.stderr


@pytest.mark.skipif(not QWEN3_TOKENIZER_PATH.exists(), reason="Local Qwen3 tokenizer not available")
def test_sft_v2_audit_caveats_and_overlength_stats_preserved():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(QWEN3_TOKENIZER_PATH), local_files_only=True)
    rec = _make_base_record()
    rec["audit_caveats"] = ["mild_subpage_check_overhead"]
    ex = validate_sft_v2_record(rec)
    rows, stats = build_tokenized_view_and_stats(tok, [ex], max_length=32768)
    assert stats["samples_with_audit_caveats"] == 1
    assert stats["audit_caveats_by_record"]["rec_a3_001"] == ["mild_subpage_check_overhead"]
    assert stats["input_to_supervised_token_ratio"] > 1.0
    assert len(stats["projected_view_sha256"]) == 64

    with pytest.raises(OverLengthSampleError):
        tokenize_sft_v2_example(tok, ex, max_length=16)


def test_sft_v2_structured_caveat_gate_blocks_unresolved_substantive_evidence():
    """WP1.3 regression: substantive_evidence defects cannot pass supervision as minor caveats."""
    # Unmasked turn 2 carrying substantive_evidence -> MUST fail closed!
    rec_bad = _make_base_record(review_status="full_supervision_candidate", turn_loss_mask=[False, False, True, True])
    rec_bad["audit_caveats_structured"] = [
        {"category": "substantive_evidence", "text": "单组参考价过度断言符合硬预算", "turn_indices": [2]}
    ]
    with pytest.raises(ValueError, match="unresolved substantive_evidence defect"):
        validate_sft_v2_record(rec_bad)

    # Once turn 2 is masked (False) and downgraded to partial, validation succeeds cleanly alongside efficiency/style caveats!
    rec_fixed = _make_base_record(review_status="partial_supervision_candidate", turn_loss_mask=[False, False, False, True])
    rec_fixed["audit_caveats_structured"] = [
        {"category": "substantive_evidence", "text": "单组参考价过度断言符合硬预算（已掩码T2）", "turn_indices": [2]},
        {"category": "efficiency", "text": "额外子页核验开销", "turn_indices": [3]},
        {"category": "style", "text": "轻微措辞略显生硬", "turn_indices": [3]},
    ]
    ex = validate_sft_v2_record(rec_fixed)
    assert len(ex.audit_caveats_structured) == 3
    assert ex.audit_caveats_structured[0]["resolved_by_mask"] is True
    assert ex.audit_caveats_structured[1]["category"] == "efficiency"
    assert ex.audit_caveats_structured[2]["category"] == "style"
