import hashlib
import json
from pathlib import Path

import pytest

import scripts.run_sft_gpu_admission as admission
from scripts.prepare_sft_gpu_admission import _write_immutable, select
from training.sft import SFT_ATTENTION_BACKEND
from training.sft_runtime_contract import (
    APPROVED_CANDIDATES, DATASET_SHA256, candidate_for_cap, canonical_hash,
    formal_total_updates, validate_selection_payload as validate_bound_selection,
    validate_view_payload,
)
from scripts.run_sft_gpu_admission import (
    phase_plan, run_phase_sequence, validate_cuda, validate_dataset_identity,
    validate_dependency_version, validate_output_path, validate_success_report,
)


ROOT = Path(__file__).parents[2]
OLD_SELECTION = ROOT / "configs/admission/single_persona_sft_gpu_admission_selection.json"
EXPECTED_OLD_SELECTION_HASH = "3e68e4aad2ebd1c7a0f236c3d19d6a390792cbf3a34d8059740eb12d8544af72"


def artifacts(cap):
    label = candidate_for_cap(cap)["label"]
    view = json.loads((ROOT / f"configs/sft_views/single_persona_budgeted_v1_{label}.json").read_text())
    selection = json.loads((ROOT / f"configs/admission/single_persona_sft_gpu_admission_selection_{label}.json").read_text())
    return view, selection


@pytest.mark.parametrize("cap,count,excluded,max_tokens,phase_a,sup", [
    (16384, 2643, 16, 16033, "a486aa30215646b2a1e8a285546e82a4", 1486),
    (12288, 2629, 30, 12282, "5a35ef7b07964d8393752db5b0228b88", 1026),
])
def test_view_and_selection_contracts(cap, count, excluded, max_tokens, phase_a, sup):
    candidate = candidate_for_cap(cap)
    view, selection = artifacts(cap)
    validate_view_payload(view, cap, candidate["view_sha256"])
    validate_bound_selection(selection, cap, candidate["view_sha256"],
                             candidate["selection_sha256"])
    plan = phase_plan(selection)
    assert (view["eligible_count"], view["excluded_count"],
            view["max_model_input_tokens"]) == (count, excluded, max_tokens)
    assert view["eligibility_metric"] == "model_input_tokens"
    assert view["trajectory_truncation"] is False
    assert view["candidate_status"] == "pending_gpu_admission"
    assert view["supervised_token_accounting"]["retained"] == candidate["retained_supervised_tokens"]
    assert len(selection["examples"]) == 32
    assert plan["A"] == [phase_a]
    longest = next(row for row in selection["examples"] if "longest" in row["selection_roles"])
    assert (longest["model_input_tokens"], longest["supervised_tokens"]) == (max_tokens, sup)
    assert {row["accepted_id"] for row in selection["examples"]} <= set(view["eligible_accepted_ids"])
    assert all(row["model_input_tokens"] <= cap for row in view["eligible_examples"])
    assert all(row["model_input_tokens"] > cap for row in view["excluded_examples"])


def test_view_and_selection_hashes_are_canonical_and_separate():
    identities = []
    for cap in (16384, 12288):
        view, selection = artifacts(cap)
        view_hash = view.pop("view_sha256")
        selection_hash = selection.pop("selection_sha256")
        assert canonical_hash(view) == view_hash
        assert canonical_hash(selection) == selection_hash
        identities.append((view_hash, selection_hash))
    assert identities[0][0] != identities[1][0]
    assert identities[0][1] != identities[1][1]
    old = json.loads(OLD_SELECTION.read_text())
    assert old["selection_sha256"] == EXPECTED_OLD_SELECTION_HASH
    assert canonical_hash({k: v for k, v in old.items() if k != "selection_sha256"}) == EXPECTED_OLD_SELECTION_HASH


def test_immutable_artifact_writer_refuses_collision(tmp_path):
    path = tmp_path / "view.json"
    _write_immutable(path, {"cap": 16384})
    _write_immutable(path, {"cap": 16384})
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _write_immutable(path, {"cap": 12288})


def test_selection_algorithm_uses_model_input_tokens_and_is_order_independent():
    rows = [{"accepted_id": f"a{i:03}", "task_id": f"t{i:03}",
             "model_input_tokens": 3000 + i, "total_tokens": 999999 - i,
             "supervised_tokens": 200 + i, "source_path": f"a{i:03}.json",
             "source_sha256": "h"} for i in range(100)]
    assert select(rows) == select(list(reversed(rows)))
    longest = next(row for row in select(rows) if "longest" in row["selection_roles"])
    assert longest["accepted_id"] == "a099"
    with pytest.raises(ValueError, match="model_input_tokens"):
        select([{"accepted_id": str(i), "total_tokens": i} for i in range(32)])


def test_update_horizon_derived_from_current_contract():
    assert formal_total_updates(2643, 32, 4) == 332
    assert formal_total_updates(2629, 32, 4) == 332
    assert all(candidate_for_cap(cap)["formal_total_updates"] == 332 for cap in APPROVED_CANDIDATES)


def test_mismatched_cap_view_and_selection_fail_closed():
    view16, selection16 = artifacts(16384)
    candidate12 = candidate_for_cap(12288)
    with pytest.raises(ValueError):
        validate_view_payload(view16, 12288, candidate12["view_sha256"])
    with pytest.raises(ValueError):
        validate_bound_selection(selection16, 12288, candidate12["view_sha256"],
                                 candidate12["selection_sha256"])
    with pytest.raises(ValueError, match="UNAPPROVED_CONTEXT_CAP"):
        candidate_for_cap(8192)


def test_no_gpu_fails_fast():
    class Cuda:
        device_count = staticmethod(lambda: 0)
        is_available = staticmethod(lambda: False)
        is_bf16_supported = staticmethod(lambda: False)
    class Torch:
        cuda = Cuda()
    with pytest.raises(RuntimeError, match="USER_GPU_NOT_AVAILABLE"):
        validate_cuda(Torch())


def test_cuda_dependency_versions_and_phase_order():
    validate_dependency_version("torch", "2.8.0+cu128", "2.8.0")
    validate_dependency_version("transformers", "4.57.6", "4.57.6")
    called = []
    def fail():
        called.append("A")
        raise RuntimeError("oom")
    with pytest.raises(RuntimeError, match="oom"):
        run_phase_sequence(fail, lambda: called.append("B"), lambda: called.append("C"))
    assert called == ["A"]


def test_effective_batch_and_no_external_service_path():
    source = (ROOT / "scripts/run_sft_gpu_admission.py").read_text()
    assert '"microbatch": 1, "gradient_accumulation": 32, "effective_batch": 32' in source
    assert "teacher_env" not in source and "collect_teacher" not in source
    assert SFT_ATTENTION_BACKEND == "sdpa"
    assert "attn_implementation=SFT_ATTENTION_BACKEND" in source


def test_dataset_hash_and_sanitizer_mismatch_fail(tmp_path, monkeypatch):
    train = tmp_path / "train.jsonl"
    train.write_text("wrong")
    manifest = {"dataset_version": "single_persona_budgeted_v1", "frozen_count": 2659,
                "dataset_content_sha256": "wrong", "persona_sanitizer_version": "wrong"}
    with pytest.raises(RuntimeError, match="FROZEN_DATASET_IDENTITY_MISMATCH"):
        validate_dataset_identity(manifest, train)
    digest = hashlib.sha256(b"wrong").hexdigest()
    monkeypatch.setattr(admission, "DATASET_SHA256", digest)
    manifest.update(dataset_content_sha256=digest)
    with pytest.raises(RuntimeError, match="PERSONA_SANITIZER_VERSION_MISMATCH"):
        validate_dataset_identity(manifest, train)


def test_checkpoint_output_path_and_shell_identity_are_safe():
    validate_output_path(admission.RUNTIME_RUNS / "bounded-admission")
    with pytest.raises(RuntimeError, match="UNSAFE_ADMISSION_OUTPUT_PATH"):
        validate_output_path(Path("/tmp/not-a-project-run"))
    shell = (ROOT / "scripts/run_sft_gpu_admission.sh").read_text()
    assert "UNAPPROVED_CONTEXT_CAP" in shell
    assert "single-persona-${LABEL}-v1" in shell
    assert "OUTPUT_DIR_ALREADY_EXISTS_REFUSING_OVERWRITE" in shell


def test_success_report_schema_requires_bound_contract_and_real_update():
    report = {key: {} for key in ("candidate_runtime", "phase_a", "phase_b", "checkpoint")}
    report.update(status="PASS", dataset_version="v", dataset_sha256="h", context_cap=16384,
                  view_sha256="v", selection_sha256="s", sanitizer_version="p",
                  phase_c={"examples_processed": 32, "optimizer_step": 1,
                           "effective_batch": 32, "lora_changed": True})
    validate_success_report(report)
    del report["view_sha256"]
    with pytest.raises(RuntimeError, match="ADMISSION_REPORT_SCHEMA_INCOMPLETE"):
        validate_success_report(report)


def test_frozen_corpus_remains_immutable():
    dataset = ROOT / "data/sft_frozen/single_persona_budgeted_v1"
    manifest = json.loads((dataset / "manifest.json").read_text())
    assert manifest["frozen_count"] == 2659
    assert hashlib.sha256((dataset / "train.jsonl").read_bytes()).hexdigest() == DATASET_SHA256


def test_formal_sft_requires_explicit_matching_admission_contract(tmp_path):
    from scripts.train_sft import parse_config
    args = ["--config", str(ROOT / "configs/experiments/single_persona_sft.yaml"),
            "--model-path", "/model", "--selection-manifest", "/selection",
            "--accepted-root", "/accepted", "--train-task-manifest", "/train",
            "--output-dir", str(tmp_path / "out")]
    with pytest.raises(SystemExit):
        parse_config(args)
    view = ROOT / "configs/sft_views/single_persona_budgeted_v1_16k.json"
    bad_report = tmp_path / "bad-report.json"
    bad_report.write_text(json.dumps({"status": "PASS", "context_cap": 16384}))
    bound = [*args]
    bound[bound.index("/selection")] = str(view)
    bound += ["--context-cap", "16384", "--sft-view", str(view),
              "--gpu-admission-report", str(bad_report)]
    with pytest.raises(SystemExit):
        parse_config(bound)
