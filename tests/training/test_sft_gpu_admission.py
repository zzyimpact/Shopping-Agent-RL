import hashlib
import json
from pathlib import Path

import pytest

import scripts.run_sft_gpu_admission as admission
from scripts.prepare_sft_gpu_admission import _write_immutable, select
from training.sft import SFT_ATTENTION_BACKEND
from training.sft_diagnostics import (
    OperationRecorder, build_phase_a_metadata, capture_exception_diagnostics, cuda_memory_snapshot,
    decoder_training_gc_provenance,
    runtime_logits_metadata, runtime_model_provenance, theoretical_logits_metadata,
)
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


def test_original_full_32k_contract_is_explicit_and_derived():
    candidate = candidate_for_cap(32768)
    assert candidate["full_corpus"] is True
    assert candidate["view_sha256"] is None
    assert candidate["selection_sha256"] == EXPECTED_OLD_SELECTION_HASH
    assert (candidate["eligible_count"], candidate["excluded_count"],
            candidate["max_model_input_tokens"], candidate["phase_a_accepted_id"],
            candidate["phase_a_task_id"], candidate["phase_a_supervised_tokens"]) == (
                2659, 0, 29430, "b5a98c22ba2448e1917e8a391fd695c3", "855105325191", 2496)
    assert candidate["formal_total_updates"] == formal_total_updates(2659, 32, 4) == 336
    with pytest.raises(ValueError, match="FULL_32K"):
        validate_view_payload({}, 32768)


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
    assert candidate_for_cap(16384)["formal_total_updates"] == 332
    assert candidate_for_cap(12288)["formal_total_updates"] == 332
    assert candidate_for_cap(32768)["formal_total_updates"] == formal_total_updates(2659, 32, 4) == 336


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


def test_32k_reduced_view_mismatch_fails_closed():
    view16, selection16 = artifacts(16384)
    with pytest.raises(ValueError, match="FULL_32K"):
        validate_view_payload(view16, 32768)
    with pytest.raises(ValueError):
        validate_bound_selection(selection16, 32768, "wrong", EXPECTED_OLD_SELECTION_HASH)


def test_original_selection_validates_against_full_32k_contract():
    selection = json.loads(OLD_SELECTION.read_text())
    validated = validate_bound_selection(selection, 32768, None, EXPECTED_OLD_SELECTION_HASH)
    longest = next(row for row in validated["examples"] if "longest" in row["selection_roles"])
    assert (longest["accepted_id"], longest["task_id"], longest["total_tokens"],
            longest["supervised_tokens"]) == (
                "b5a98c22ba2448e1917e8a391fd695c3", "855105325191", 29741, 2496)
    assert "eligible_count" not in selection


def test_phase_metadata_accepts_original_total_tokens_field():
    value = build_phase_a_metadata(
        accepted_id="a", selection_row={"task_id": "t", "total_tokens": 14,
                                         "supervised_tokens": 3, "action_steps": 1},
        source_record={}, input_ids=list(range(10)), labels=[-100] * 7 + [1, 2, 3],
        context_cap=32768, view_sha256=None, selection_sha256="s",
        model_config=type("Config", (), {"vocab_size": 100, "hidden_size": 8,
                                          "num_hidden_layers": 2, "num_attention_heads": 2,
                                          "num_key_value_heads": 2})())
    assert value["total_tokens"] == value["rendered_tokens"] == 14


def test_full_32k_runner_uses_original_selection_filename():
    source = (ROOT / "scripts/run_sft_gpu_admission.py").read_text()
    assert 'single_persona_sft_gpu_admission_selection.json' in source
    assert 'single_persona_sft_gpu_admission_selection_{label}.json' in source


def test_original_selection_rows_work_with_metadata_without_mutation():
    from types import SimpleNamespace
    selection = json.loads(OLD_SELECTION.read_text())
    before = canonical_hash(selection)
    config = SimpleNamespace(vocab_size=100, hidden_size=8, num_hidden_layers=2,
                             num_attention_heads=2, num_key_value_heads=2)
    for row in selection["examples"]:
        assert "action_steps" not in row and "rendered_tokens" not in row
        metadata = build_phase_a_metadata(
            accepted_id=row["accepted_id"], selection_row=row,
            source_record={"actions": ["a", "b"]}, input_ids=[1, 2], labels=[-100, 2],
            context_cap=32768, view_sha256=None, selection_sha256=EXPECTED_OLD_SELECTION_HASH,
            model_config=config)
        assert metadata["rendered_tokens"] == row["total_tokens"]
        assert metadata["action_steps"] == 2
    assert canonical_hash(selection) == before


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
    assert 'prior.get("status") != "FAIL"' in (ROOT / "scripts/run_sft_gpu_admission.py").read_text()
    assert "output.mkdir(parents=True, exist_ok=True)" in (ROOT / "scripts/run_sft_gpu_admission.py").read_text()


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


class FakeCuda:
    class OutOfMemoryError(RuntimeError):
        pass

    @staticmethod
    def is_available(): return True
    @staticmethod
    def memory_allocated(): return 11
    @staticmethod
    def memory_reserved(): return 22
    @staticmethod
    def max_memory_allocated(): return 33
    @staticmethod
    def max_memory_reserved(): return 44
    @staticmethod
    def mem_get_info(): return (55, 66)
    @staticmethod
    def reset_peak_memory_stats(): return None
    @staticmethod
    def memory_stats(): return {"allocated_bytes.all.current": 11}
    @staticmethod
    def memory_summary(): return "CUDA MEMORY SUMMARY"


class FakeTorch:
    cuda = FakeCuda()


def json_writer(path, report):
    path.write_text(json.dumps(report))


def test_memory_snapshots_are_byte_exact_and_json_serializable():
    snapshot = cuda_memory_snapshot(FakeTorch())
    assert snapshot == {"available": True, "memory_allocated": 11, "memory_reserved": 22,
                        "max_memory_allocated": 33, "max_memory_reserved": 44,
                        "mem_get_info_free": 55, "mem_get_info_total": 66}
    json.dumps(snapshot)


def test_forward_failure_records_operation_last_marker_metadata_and_traceback(tmp_path):
    report = {"phase_a": {"status": "RUNNING", "accepted_id": "a", "task_id": "t",
                          "model_input_tokens": 12, "supervised_tokens": 3}}
    recorder = OperationRecorder(report, tmp_path / "report.json", json_writer, FakeTorch())
    recorder.marker("PHASE_A_COLLATE_START", operation="phase_a_collate")
    recorder.marker("PHASE_A_COLLATE_DONE", completed=True)
    recorder.marker("PHASE_A_DEVICE_TRANSFER_START", operation="phase_a_device_transfer")
    recorder.marker("PHASE_A_DEVICE_TRANSFER_DONE", completed=True)
    recorder.marker("PHASE_A_FORWARD_WITH_LOSS_START", operation="phase_a_forward_with_loss")
    assert recorder.diagnostics["markers"] == [
        "PHASE_A_COLLATE_START", "PHASE_A_COLLATE_DONE",
        "PHASE_A_DEVICE_TRANSFER_START", "PHASE_A_DEVICE_TRANSFER_DONE",
        "PHASE_A_FORWARD_WITH_LOSS_START",
    ]
    error = FakeCuda.OutOfMemoryError("CUDA out of memory")
    recorder.record_failure(error, failure_phase="A", traceback_text="full traceback sentinel")
    persisted = json.loads((tmp_path / "report.json").read_text())
    assert persisted["failure_operation"] == "phase_a_forward_with_loss"
    assert persisted["last_completed_marker"] == "PHASE_A_DEVICE_TRANSFER_DONE"
    assert persisted["phase_a"]["accepted_id"] == "a"
    assert persisted["phase_a"]["status"] == "FAIL"
    assert persisted["traceback"] == "full traceback sentinel"
    assert persisted["memory_at_failure"]["memory_allocated"] == 11
    assert persisted["cuda_memory_stats"]["allocated_bytes.all.current"] == 11
    assert persisted["cuda_memory_summary"] == "CUDA MEMORY SUMMARY"


def test_backward_failure_records_backward_and_loss_as_last_completed(tmp_path):
    report = {"phase_a": {"status": "RUNNING", "metadata_survives": True}}
    recorder = OperationRecorder(report, tmp_path / "report.json", json_writer, FakeTorch())
    recorder.marker("PHASE_A_FORWARD_WITH_LOSS_START", operation="phase_a_forward_with_loss")
    recorder.marker("PHASE_A_FORWARD_WITH_LOSS_DONE", completed=True)
    recorder.marker("PHASE_A_LOSS_OBSERVED", completed=True)
    recorder.marker("PHASE_A_BACKWARD_START", operation="phase_a_backward")
    recorder.record_failure(RuntimeError("backward failed"), failure_phase="A",
                            traceback_text="backward traceback")
    assert report["failure_operation"] == "phase_a_backward"
    assert report["last_completed_marker"] == "PHASE_A_LOSS_OBSERVED"
    assert report["phase_a"]["metadata_survives"] is True


def test_diagnostic_helpers_never_mask_primary_exception():
    class BrokenCuda(FakeCuda):
        @staticmethod
        def memory_allocated(): raise RuntimeError("snapshot broke")
        @staticmethod
        def memory_stats(): raise RuntimeError("stats broke")
        @staticmethod
        def memory_summary(): raise RuntimeError("summary broke")
    class BrokenTorch:
        cuda = BrokenCuda()
    snapshot = cuda_memory_snapshot(BrokenTorch())
    assert snapshot["diagnostic_error"].endswith("snapshot broke")
    primary = BrokenCuda.OutOfMemoryError("CUDA out of memory PRIMARY")
    captured = capture_exception_diagnostics(primary, BrokenTorch(), traceback_text="primary traceback")
    assert captured["exception_message"] == "CUDA out of memory PRIMARY"
    assert captured["traceback"] == "primary traceback"
    assert set(captured["secondary_diagnostic_errors"]) == {"memory_stats", "memory_summary"}


def test_report_persistence_failure_does_not_interrupt_operation():
    def broken_writer(_path, _report):
        raise OSError("disk diagnostic failure")
    report = {}
    recorder = OperationRecorder(report, Path("unused"), broken_writer, FakeTorch())
    recorder.marker("MODEL_LOAD_START", operation="model_load")
    assert report["diagnostics"]["current_operation"] == "model_load"
    assert report["diagnostics"]["persistence_errors"] == ["OSError: disk diagnostic failure"]


def test_runtime_and_theoretical_logits_metadata_are_distinct():
    theoretical = theoretical_logits_metadata(model_input_tokens=10, vocab_size=100)
    assert theoretical == {"classification": "THEORETICAL",
                           "theoretical_full_logits_elements": 1000,
                           "theoretical_full_logits_bytes_bf16": 2000,
                           "theoretical_full_logits_bytes_fp32": 4000}
    assert runtime_logits_metadata(object()) == {"logits_metadata_available": False}
    class Logits:
        shape = (1, 10, 100)
        dtype = "torch.bfloat16"
        def numel(self): return 1000
        def element_size(self): return 2
    runtime = runtime_logits_metadata(type("Outputs", (), {"logits": Logits()})())
    assert runtime["logits_metadata_available"] is True
    assert runtime["estimated_logits_bytes"] == 2000


def test_phase_a_metadata_is_complete_before_compute():
    class Config:
        vocab_size = 100
        hidden_size = 64
        num_hidden_layers = 8
        num_attention_heads = 4
        num_key_value_heads = 2
    value = build_phase_a_metadata(
        accepted_id="a", selection_row={"task_id": "t", "rendered_tokens": 14,
                                         "action_steps": 5},
        source_record={"teacher_config": {"model": "teacher", "reasoning_effort": "high"},
                       "formal_work": {"source": "primary"}},
        input_ids=list(range(12)), labels=[-100] * 9 + [1, 2, 3], context_cap=12288,
        view_sha256="view", selection_sha256="selection", model_config=Config())
    assert value["status"] == "RUNNING"
    assert {"context_cap", "view_sha256", "selection_sha256", "accepted_id", "task_id",
            "model_input_tokens", "total_tokens", "supervised_tokens", "action_steps",
            "teacher_model", "reasoning_effort", "source"} <= set(value)
    assert value["logits_runtime"] == {"logits_metadata_available": False}
    assert value["logits_theoretical"]["classification"] == "THEORETICAL"


def test_runtime_attention_requested_and_config_fields_are_distinct():
    class Parameter:
        dtype = "torch.bfloat16"
        requires_grad = False
        def numel(self): return 10
    class Config:
        _name_or_path = "/model"
        model_type = "qwen3"
        _attn_implementation = "sdpa-runtime"
        use_cache = False
    class Model:
        config = Config()
        is_gradient_checkpointing = True
        peft_config = {}
        def parameters(self): return [Parameter()]
    class SDP:
        flash_sdp_enabled = staticmethod(lambda: True)
        mem_efficient_sdp_enabled = staticmethod(lambda: True)
        math_sdp_enabled = staticmethod(lambda: True)
    class Backends:
        cuda = SDP()
    class Torch:
        backends = Backends()
    value = runtime_model_provenance(Model(), Torch(), requested_dtype="torch.bfloat16",
                                     requested_attention_backend="sdpa-requested",
                                     requested_lora={"r": 8})
    assert value["requested_attention_backend"] == "sdpa-requested"
    assert value["model_config_attention_backend"] == "sdpa-runtime"
    assert value["actual_sdpa_kernel_proven"] is False


def test_decoder_training_gc_provenance_tracks_actual_forward_object():
    class Layer:
        gradient_checkpointing = True
        training = False
    class Decoder:
        layers = [Layer(), Layer()]
    class Base:
        model = Decoder()
        training = False
    class Peft:
        training = False
        config = type("Config", (), {"use_cache": False})()
        def get_base_model(self): return Base()
    before = decoder_training_gc_provenance(Peft())
    assert before["forward_object_training"] is False
    assert before["decoder_layer0_training"] is False
    assert before["decoder_last_gradient_checkpointing"] is True
    Peft.training = True
    Base.training = True
    for layer in Decoder.layers: layer.training = True
    after = decoder_training_gc_provenance(Peft())
    assert after["forward_object_training"] is True
    assert after["all_decoder_layers_training_unique_values"] == [True]
    assert after["all_decoder_layers_gc_unique_values"] == [True]


def test_instrumentation_keeps_contracts_and_forbidden_optimizations_absent():
    for cap, view_hash, selection_hash in (
        (16384, "5468866a083bef513cd038c5c5d9b375a0ceb89e6061b823aba9507014f97d66",
         "293220f1258a514c332beac95bef5067c6c96d487ce6d5384a86626c16fe30ee"),
        (12288, "ebe2e77c7ab90d38bf5180c031135fb1f5a86e72da5bb090ce9ac9c64cad721e",
         "dfe216673dfebf3f210ab22af19f1dbd5e56d3ce53395363c01f14566ae35dae")):
        view, selection = artifacts(cap)
        assert view["view_sha256"] == view_hash
        assert selection["selection_sha256"] == selection_hash
    source = (ROOT / "scripts/run_sft_gpu_admission.py").read_text()
    for forbidden in ("flash_attention_2", "logits_to_keep", "load_in_8bit", "cpu_offload"):
        assert forbidden not in source
    assert 'if not (phase == "A" and args.phase_a_diagnostic_only):' in source


def test_phase_a_failure_prevents_later_phases_and_optimizer_step():
    called = []
    def phase_a():
        called.append("A")
        raise RuntimeError("phase A failed")
    with pytest.raises(RuntimeError, match="phase A failed"):
        run_phase_sequence(phase_a, lambda: called.append("B"),
                           lambda: called.append("optimizer.step"))
    assert called == ["A"]


def test_required_markers_and_diagnostic_only_stop_are_wired_before_optimizer():
    source = (ROOT / "scripts/run_sft_gpu_admission.py").read_text()
    for marker in (
        "MODEL_LOAD_START", "MODEL_LOAD_DONE", "TRAINER_BUILD_START", "TRAINER_BUILD_DONE",
        "PHASE_A_COLLATE_START", "PHASE_A_COLLATE_DONE", "PHASE_A_DEVICE_TRANSFER_START",
        "PHASE_A_DEVICE_TRANSFER_DONE", "PHASE_A_FORWARD_WITH_LOSS_START",
        "PHASE_A_FORWARD_WITH_LOSS_DONE", "PHASE_A_LOSS_OBSERVED",
        "PHASE_A_BACKWARD_START", "PHASE_A_BACKWARD_DONE", "PHASE_A_GRAD_CHECK_START",
        "PHASE_A_GRAD_CHECK_DONE",
    ):
        assert marker in source
    stop = source.index('if args.phase_a_diagnostic_only:')
    optimizer = source.index('optimizer = torch.optim.AdamW')
    assert stop < optimizer
    shell = (ROOT / "scripts/run_sft_gpu_admission.sh").read_text()
    assert "DIAGNOSTIC_MODE_REQUIRES_12K" in shell
    train_call = source.index("model.train()")
    forward_call = source.index("outputs = model(**batch)")
    assert train_call < forward_call
