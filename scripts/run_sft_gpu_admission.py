#!/usr/bin/env python3
"""Bounded, fail-fast SFT GPU admission for single_persona.

This is not formal SFT. It executes one real 32-example optimizer update and
stores only a test-only checkpoint/report.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_RUNS = (ROOT.parent / "runs").resolve()
sys.path.insert(0, str(ROOT / "src"))
from training.sft_runtime_contract import (
    DATASET_COUNT, DATASET_SHA256, DATASET_VERSION, SANITIZER_VERSION,
    candidate_for_cap, canonical_hash, validate_selection_payload as validate_bound_selection,
    validate_view_payload,
)
from training.sft_diagnostics import (
    OperationRecorder, build_phase_a_metadata, decoder_training_gc_provenance,
    runtime_logits_metadata, runtime_model_provenance,
)
PINNED = {"torch": "2.8.0", "transformers": "4.57.6", "trl": "1.12.0",
          "peft": "0.19.1", "accelerate": "1.15.0", "datasets": "4.8.5"}
MODEL_METADATA_SHA256 = {
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}


def validate_dependency_version(package: str, actual: str, expected: str) -> None:
    # CUDA PyTorch wheels use a PEP 440 local suffix (for example +cu128).
    # The frozen API/runtime contract pins the upstream release 2.8.0 while
    # retaining the CUDA build identifier as report provenance.
    normalized = actual.split("+", 1)[0] if package == "torch" else actual
    if normalized != expected:
        raise RuntimeError(f"PINNED_DEPENDENCY_MISMATCH:{package}:{actual}")


def phase_plan(selection: dict) -> dict[str, list[str]]:
    rows = selection["examples"]
    longest = [row for row in rows if "longest" in row["selection_roles"]]
    stratified = [row for row in rows if any(x in row["selection_roles"] for x in ("p50", "p90", "p99"))]
    if (len(longest) != 1 or len(rows) != 32 or len({row["accepted_id"] for row in rows}) != 32
            or any(sum(label in row["selection_roles"] for row in rows) != 1
                   for label in ("p50", "p90", "p99"))):
        raise ValueError("selection must contain one longest and p50/p90/p99 strata")
    return {"A": [longest[0]["accepted_id"]],
            "B": [row["accepted_id"] for row in stratified],
            "C": [row["accepted_id"] for row in rows]}


def validate_cuda(torch_module) -> None:
    count = torch_module.cuda.device_count()
    if count != 1:
        raise RuntimeError("USER_GPU_NOT_AVAILABLE" if count == 0 else "EXPECTED_EXACTLY_ONE_GPU")
    if not torch_module.cuda.is_available():
        raise RuntimeError("USER_GPU_NOT_AVAILABLE")
    if not torch_module.cuda.is_bf16_supported():
        raise RuntimeError("BF16_UNSUPPORTED")


def run_phase_sequence(run_a, run_b, run_c) -> dict:
    """Execute admission phases in fail-closed order; exceptions stop the chain."""
    result = {"phase_a": run_a()}
    result["phase_b"] = run_b()
    result["phase_c"] = run_c()
    return result


def validate_selection_payload(selection: dict, *, context_cap: int, view_sha256: str,
                               expected_hash: str) -> None:
    validate_bound_selection(selection, context_cap, view_sha256, expected_hash)
    phase_plan(selection)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _hash_lora(model) -> str:
    import torch
    digest = hashlib.sha256()
    found = 0
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and "lora_" in name.lower():
            value = parameter.detach().cpu().contiguous()
            digest.update(name.encode()); digest.update(str(tuple(value.shape)).encode())
            digest.update(value.numpy().tobytes()); found += 1
    if not found:
        raise RuntimeError("NO_TRAINABLE_LORA_PARAMETERS")
    return digest.hexdigest()


def _memory(torch) -> dict[str, int]:
    return {"allocated": int(torch.cuda.max_memory_allocated()),
            "reserved": int(torch.cuda.max_memory_reserved())}


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def validate_output_path(output: Path) -> None:
    if output.resolve().parent != RUNTIME_RUNS or output.resolve() == RUNTIME_RUNS:
        raise RuntimeError("UNSAFE_ADMISSION_OUTPUT_PATH")


def validate_dataset_identity(manifest: dict, train_jsonl: Path) -> None:
    if (manifest.get("dataset_version"), manifest.get("frozen_count"),
            manifest.get("dataset_content_sha256")) != (DATASET_VERSION, DATASET_COUNT, DATASET_SHA256):
        raise RuntimeError("FROZEN_DATASET_IDENTITY_MISMATCH")
    if _sha256(train_jsonl) != DATASET_SHA256:
        raise RuntimeError("FROZEN_DATASET_CONTENT_HASH_MISMATCH")
    if manifest.get("persona_sanitizer_version") != SANITIZER_VERSION:
        raise RuntimeError("PERSONA_SANITIZER_VERSION_MISMATCH")


def validate_success_report(report: dict) -> None:
    required = {"status", "dataset_version", "dataset_sha256", "context_cap", "view_sha256",
                "selection_sha256",
                "sanitizer_version", "candidate_runtime", "phase_a", "phase_b", "phase_c", "checkpoint"}
    if report.get("status") != "PASS" or not required.issubset(report):
        raise RuntimeError("ADMISSION_REPORT_SCHEMA_INCOMPLETE")
    if (report["phase_c"].get("examples_processed"), report["phase_c"].get("optimizer_step"),
            report["phase_c"].get("effective_batch"), report["phase_c"].get("lora_changed")) != (32, 1, 32, True):
        raise RuntimeError("ADMISSION_REPORT_PHASE_C_INCOMPLETE")


def _preflight(args, dataset: Path, view_path: Path, selection: Path, output: Path) -> dict:
    candidate = candidate_for_cap(args.context_cap)
    validate_output_path(output)
    if output.exists() and any(output.iterdir()):
        report_path = output / "sft_gpu_admission.json"
        prior = json.loads(report_path.read_text()) if report_path.is_file() else {}
        if prior.get("status") != "FAIL":
            raise RuntimeError("OUTPUT_DIR_NOT_EMPTY_REFUSING_OVERWRITE")
    required_paths = [dataset / "manifest.json", dataset / "train.jsonl", selection]
    if not candidate.get("full_corpus"):
        required_paths.append(view_path)
    for path in required_paths:
        if not path.is_file():
            raise RuntimeError(f"MISSING_REQUIRED_ARTIFACT:{path}")
    manifest = json.loads((dataset / "manifest.json").read_text())
    validate_dataset_identity(manifest, dataset / "train.jsonl")
    view = None
    if candidate.get("full_corpus"):
        view = {"artifact_type": "original_full_corpus", "eligible_count": DATASET_COUNT,
                "eligible_accepted_ids": None, "view_sha256": None}
    else:
        view = json.loads(view_path.read_text())
        validate_view_payload(view, args.context_cap, candidate["view_sha256"])
    selected = json.loads(selection.read_text())
    validate_selection_payload(selected, context_cap=args.context_cap,
                               view_sha256=candidate["view_sha256"],
                               expected_hash=candidate["selection_sha256"])
    if not candidate.get("full_corpus"):
        eligible_ids = set(view["eligible_accepted_ids"])
    else:
        eligible_ids = {row["accepted_id"] for row in selected["examples"]}
    if any(row["accepted_id"] not in eligible_ids for row in selected["examples"]):
        raise RuntimeError("ADMISSION_SELECTION_NOT_IN_SFT_VIEW")
    if candidate.get("full_corpus"):
        if candidate["eligible_count"] != DATASET_COUNT or candidate["excluded_count"] != 0:
            raise RuntimeError("FULL_32K_ELIGIBLE_COUNT_MISMATCH")
        if selected.get("view_sha256") is not None:
            raise RuntimeError("FULL_32K_MUST_NOT_BIND_REDUCED_VIEW")
    accepted_root = (ROOT / "data/teacher_raw/single_persona" /
                     str(manifest["source_run_id"]) / "accepted").resolve()
    for row in selected["examples"]:
        source = (accepted_root / row["source_path"]).resolve()
        if source.parent != accepted_root or not source.is_file() or _sha256(source) != row["source_sha256"]:
            raise RuntimeError(f"SOURCE_ARTIFACT_HASH_MISMATCH:{row['accepted_id']}")
    dependencies = {}
    for package, expected in PINNED.items():
        actual = importlib.metadata.version(package)
        validate_dependency_version(package, actual, expected)
        dependencies[package] = actual
    model_root = Path(args.model_path).resolve()
    for name, expected in MODEL_METADATA_SHA256.items():
        path = model_root / name
        if not path.is_file():
            raise RuntimeError(f"MODEL_METADATA_MISSING:{name}")
        if _sha256(path) != expected:
            raise RuntimeError(f"MODEL_IDENTITY_MISMATCH:{name}")
    index = json.loads((model_root / "model.safetensors.index.json").read_text())
    if not all((model_root / name).is_file() for name in set(index.get("weight_map", {}).values())):
        raise RuntimeError("MODEL_WEIGHT_SHARD_MISSING")
    import torch
    validate_cuda(torch)
    disk_root = output.parent if output.parent.exists() else ROOT
    if shutil.disk_usage(disk_root).free < 10 * 1024**3:
        raise RuntimeError("INSUFFICIENT_DISK_SPACE")
    return {"manifest": manifest, "view": view, "selection": selected,
            "accepted_root": accepted_root, "dependencies": dependencies, "candidate": candidate}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--context-cap", required=True, type=int, choices=(32768, 16384, 12288))
    parser.add_argument("--dataset", default=str(ROOT / "data/sft_frozen" / DATASET_VERSION))
    parser.add_argument("--view")
    parser.add_argument("--selection")
    parser.add_argument("--output-dir")
    parser.add_argument("--phase-a-diagnostic-only", action="store_true")
    args = parser.parse_args(argv)
    if args.phase_a_diagnostic_only and args.context_cap != 12288:
        parser.error("Phase A diagnostic-only mode is approved only for context cap 12288")
    candidate = candidate_for_cap(args.context_cap)
    label = candidate["label"]
    args.view = args.view or str(ROOT / "configs/sft_views" / f"single_persona_budgeted_v1_{label}.json")
    default_selection = ("single_persona_sft_gpu_admission_selection.json"
                         if candidate.get("full_corpus")
                         else f"single_persona_sft_gpu_admission_selection_{label}.json")
    args.selection = args.selection or str(ROOT / "configs/admission" / default_selection)
    args.output_dir = args.output_dir or str(RUNTIME_RUNS /
                                             f"sft-gpu-admission-single-persona-{label}-v1")
    dataset, view_path, selection, output = map(
        lambda x: Path(x).resolve(), (args.dataset, args.view, args.selection, args.output_dir))
    current_phase = "model_load"
    try:
        context = _preflight(args, dataset, view_path, selection, output)
    except Exception as exc:
        traceback_text = traceback.format_exc()
        try:
            validate_output_path(output)
            if not output.exists():
                output.mkdir(parents=True)
                _write_report(output / "sft_gpu_admission.json", {
                    "status": "FAIL", "failure_phase": "preflight",
                    "failure_operation": "preflight", "last_completed_marker": None,
                    "failure_reason": str(exc), "exception_type": type(exc).__name__,
                    "exception_message": str(exc), "traceback": traceback_text,
                    "memory_at_failure": {"available": False}})
        except Exception:
            pass
        print(f"SFT_GPU_ADMISSION: FAIL\nFAILURE_PHASE: preflight\nFAILURE_REASON: {exc}")
        return 2
    # A retry may reuse a directory containing only a prior FAIL report. The
    # shell preflight has already rejected PASS/running/unknown directories.
    output.mkdir(parents=True, exist_ok=True)
    print("SFT_GPU_ADMISSION_PREFLIGHT: PASS", flush=True)
    report = {"status": "running", "dataset_version": DATASET_VERSION,
              "dataset_sha256": DATASET_SHA256, "context_cap": args.context_cap,
              "view_sha256": candidate["view_sha256"],
              "selection_sha256": candidate["selection_sha256"],
              "sanitizer_version": SANITIZER_VERSION, "dependencies": context["dependencies"],
              "attention_backend": "sdpa",
              "actual_sdpa_kernel_proven": False,
              "run_mode": ("phase_a_diagnostic_only" if args.phase_a_diagnostic_only
                           else "bounded_admission"),
              "candidate_runtime": {
                  "microbatch": 1, "gradient_accumulation": 32, "effective_batch": 32,
                  "max_length": args.context_cap,
                  "formal_total_updates": candidate["formal_total_updates"]}}
    report_path = output / "sft_gpu_admission.json"
    _write_report(report_path, report)
    torch_module = None
    recorder = None
    try:
        import torch
        torch_module = torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
        sys.path.insert(0, str(ROOT / "src"))
        from training.sft_data import project_messages, tokenize_with_assistant_mask
        from training.sft import SFT_ATTENTION_BACKEND, SFTConfigSpec, build_sft_trainer
        recorder = OperationRecorder(report, report_path, _write_report, torch)
        set_seed(1)
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True, local_files_only=True)
        rows = []
        source_records = {}
        by_id = {row["accepted_id"]: row for row in context["selection"]["examples"]}
        for accepted_id in [x for phase in ("A", "B", "C") for x in phase_plan(context["selection"])[phase]]:
            source = context["accepted_root"] / by_id[accepted_id]["source_path"]
            record = json.loads(source.read_text())
            source_records[accepted_id] = record
            encoded = tokenize_with_assistant_mask(tokenizer, project_messages(record),
                                                   max_length=args.context_cap)
            rows.append({"accepted_id": accepted_id, **encoded})
        unique = {row["accepted_id"]: row for row in rows}
        longest = unique[candidate["phase_a_accepted_id"]]
        if (len(longest["input_ids"]), sum(x != -100 for x in longest["labels"]),
                str(by_id[candidate["phase_a_accepted_id"]]["task_id"])) != (
                candidate["max_model_input_tokens"], candidate["phase_a_supervised_tokens"],
                candidate["phase_a_task_id"]):
            raise RuntimeError("ADMISSION_PHASE_A_RUNTIME_IDENTITY_MISMATCH")
        requested_lora = {
            "r": 8, "lora_alpha": 16, "lora_dropout": 0.0,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "task_type": "CAUSAL_LM",
        }
        current_phase = "model_load"
        recorder.marker("MODEL_LOAD_START", operation="model_load")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.bfloat16, attn_implementation=SFT_ATTENTION_BACKEND,
            local_files_only=True)
        report["runtime_model_provenance_after_model_load"] = runtime_model_provenance(
            model, torch, requested_dtype="torch.bfloat16",
            requested_attention_backend=SFT_ATTENTION_BACKEND, requested_lora=requested_lora)
        recorder.marker("MODEL_LOAD_DONE", completed=True)
        recorder.snapshot("after_model_load")
        current_phase = "trainer_build"
        recorder.marker("TRAINER_BUILD_START", operation="trainer_build")
        spec = SFTConfigSpec(output_dir=output, num_train_epochs=4, learning_rate=1e-5,
                             effective_batch_size=32, per_device_train_batch_size=1,
                             gradient_accumulation_steps=32, max_length=args.context_cap, lora_r=8,
                             lora_alpha=16, target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
                             lora_dropout=0.0, gradient_checkpointing=True, save_steps=1, logging_steps=1)
        trainer = build_sft_trainer(model=model, tokenizer=tokenizer,
                                    train_dataset=Dataset.from_list([{k: v for k, v in row.items() if k != "accepted_id"}
                                                                      for row in unique.values()]), config=spec)
        model = trainer.model
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        report["training_state_before_explicit_train"] = decoder_training_gc_provenance(model)
        model.train()
        report["training_state_after_explicit_train"] = decoder_training_gc_provenance(model)
        report["runtime_model_provenance"] = runtime_model_provenance(
            model, torch, requested_dtype="torch.bfloat16",
            requested_attention_backend=SFT_ATTENTION_BACKEND, requested_lora=requested_lora)
        recorder.marker("TRAINER_BUILD_DONE", completed=True)
        recorder.snapshot("after_trainer_build")

        def run_one(accepted_id: str, phase: str) -> dict:
            row = unique[accepted_id]
            if phase == "A":
                source_record = source_records[accepted_id]
                selection_row = by_id[accepted_id]
                report["phase_a"] = build_phase_a_metadata(
                    accepted_id=accepted_id, selection_row=selection_row,
                    source_record=source_record, input_ids=row["input_ids"], labels=row["labels"],
                    context_cap=args.context_cap, view_sha256=candidate["view_sha256"],
                    selection_sha256=candidate["selection_sha256"], model_config=model.config)
                recorder.persist()
                recorder.snapshot("before_phase_a")
                recorder.reset_peak("immediately_before_phase_a_collate", "before_phase_a")
                recorder.marker("PHASE_A_COLLATE_START", operation="phase_a_collate")
            else:
                torch.cuda.reset_peak_memory_stats()
            model.zero_grad(set_to_none=True)
            batch = trainer.data_collator([{k: v for k, v in row.items() if k != "accepted_id"}])
            if phase == "A":
                recorder.marker("PHASE_A_COLLATE_DONE", completed=True)
                recorder.snapshot("after_collate")
                recorder.marker("PHASE_A_DEVICE_TRANSFER_START", operation="phase_a_device_transfer")
            batch = {key: value.to(model.device) for key, value in batch.items()}
            if phase == "A":
                recorder.marker("PHASE_A_DEVICE_TRANSFER_DONE", completed=True)
                recorder.snapshot("after_device_transfer")
                recorder.snapshot("immediately_before_forward_with_loss")
                recorder.marker("PHASE_A_FORWARD_WITH_LOSS_START",
                                operation="phase_a_forward_with_loss")
            started = time.monotonic(); forward_start = time.monotonic()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(**batch)
            forward = time.monotonic() - forward_start
            if phase == "A":
                report["phase_a"]["logits_runtime"] = runtime_logits_metadata(outputs)
                recorder.snapshot("immediately_after_forward_with_loss")
                recorder.marker("PHASE_A_FORWARD_WITH_LOSS_DONE", completed=True)
            loss = outputs.loss
            if phase == "A":
                report["phase_a"]["loss"] = float(loss.detach().cpu())
                recorder.marker("PHASE_A_LOSS_OBSERVED", completed=True)
            if not torch.isfinite(loss):
                raise RuntimeError("NONFINITE_LOSS")
            if phase == "A":
                recorder.snapshot("immediately_before_backward")
                recorder.marker("PHASE_A_BACKWARD_START", operation="phase_a_backward")
            backward_start = time.monotonic()
            loss.backward()
            backward = time.monotonic() - backward_start
            if phase == "A":
                recorder.snapshot("immediately_after_backward")
                recorder.marker("PHASE_A_BACKWARD_DONE", completed=True)
                recorder.marker("PHASE_A_GRAD_CHECK_START", operation="phase_a_grad_check")
            finite_grad = all(parameter.grad is None or torch.isfinite(parameter.grad).all().item()
                               for parameter in model.parameters())
            if not finite_grad:
                raise RuntimeError("NONFINITE_GRADIENT")
            if phase == "A":
                recorder.marker("PHASE_A_GRAD_CHECK_DONE", completed=True)
            item = {"phase": phase, "accepted_id": accepted_id,
                    "rendered_tokens": int(by_id[accepted_id].get("rendered_tokens", by_id[accepted_id].get("total_tokens"))),
                    "model_input_tokens": len(row["input_ids"]),
                    "supervised_tokens": int(sum(x != -100 for x in row["labels"])),
                    "loss": float(loss.detach().cpu()), "grad_finite": finite_grad,
                    "forward_seconds": forward, "backward_seconds": backward,
                    "phase_seconds": time.monotonic() - started, **_memory(torch)}
            model.zero_grad(set_to_none=True)
            # Preserve the pre-instrumentation bounded-admission cleanup, but
            # never alter allocator state in the diagnostic-only Phase A run.
            if not (phase == "A" and args.phase_a_diagnostic_only):
                torch.cuda.empty_cache()
            if phase == "A":
                report["phase_a"].update(item)
                report["phase_a"]["status"] = "PASS"
                recorder.persist()
            return item
        phases = {"A": [phase_plan(context["selection"])["A"][0]],
                  "B": phase_plan(context["selection"])["B"]}
        current_phase = "A"
        print("SFT_GPU_ADMISSION_PHASE_A: START", flush=True)
        run_one(phases["A"][0], "A")
        _write_report(report_path, report)
        print("SFT_GPU_ADMISSION_PHASE_A: PASS", flush=True)
        if args.phase_a_diagnostic_only:
            report.update({"status": "DIAGNOSTIC_PHASE_A_PASS", "admission_pass": False,
                           "phase_b": {"status": "NOT_RUN"}, "phase_c": {"status": "NOT_RUN"}})
            _write_report(report_path, report)
            print("SFT_GPU_DIAGNOSTIC_PHASE_A: PASS")
            print("ADMISSION_PASS: NO")
            return 0
        current_phase = "B"
        print("SFT_GPU_ADMISSION_PHASE_B: START", flush=True)
        report["phase_b"] = [run_one(accepted_id, "B") for accepted_id in phases["B"]]
        _write_report(report_path, report)
        print("SFT_GPU_ADMISSION_PHASE_B: PASS", flush=True)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5,
                                      betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda step: max(0.0, 1.0 - step / candidate["formal_total_updates"]))
        current_phase = "C"
        print("SFT_GPU_ADMISSION_PHASE_C: START", flush=True)
        torch.cuda.reset_peak_memory_stats()
        before = _hash_lora(model); started = time.monotonic(); total_tokens = model_input_tokens = total_supervised = 0
        micro_losses = []
        optimizer.zero_grad(set_to_none=True)
        for row in [unique[x["accepted_id"]] for x in context["selection"]["examples"]]:
            batch = trainer.data_collator([{k: v for k, v in row.items() if k != "accepted_id"}])
            batch = {key: value.to(model.device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            if not torch.isfinite(loss): raise RuntimeError("NONFINITE_LOSS")
            micro_losses.append(float(loss.detach().cpu()))
            (loss / 32).backward()
            total_tokens += int(by_id[row["accepted_id"]].get("rendered_tokens", by_id[row["accepted_id"]].get("total_tokens")))
            model_input_tokens += len(row["input_ids"])
            total_supervised += sum(x != -100 for x in row["labels"])
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all().item() for g in grads): raise RuntimeError("NONFINITE_GRADIENT")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not _finite(grad_norm): raise RuntimeError("NONFINITE_GRAD_NORM")
        used_lr = optimizer.param_groups[0]["lr"]; optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        after = _hash_lora(model)
        if before == after: raise RuntimeError("LORA_PARAMETERS_DID_NOT_CHANGE")
        checkpoint = output / "checkpoint-1"; checkpoint.mkdir()
        model.save_pretrained(checkpoint / "adapter"); tokenizer.save_pretrained(checkpoint / "tokenizer")
        torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt"); torch.save(scheduler.state_dict(), checkpoint / "scheduler.pt")
        (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 1, "effective_batch": 32}, indent=2) + "\n")
        (checkpoint / "admission_lineage.json").write_text(json.dumps({
            "dataset_version": DATASET_VERSION, "dataset_sha256": DATASET_SHA256,
            "context_cap": args.context_cap, "view_sha256": candidate["view_sha256"],
            "selection_sha256": candidate["selection_sha256"], "sanitizer_version": SANITIZER_VERSION,
            "model_path": str(Path(args.model_path).resolve()), "candidate_runtime": report["candidate_runtime"],
        }, indent=2) + "\n")
        report["phase_c"] = {"examples_processed": 32, "rendered_tokens": total_tokens,
                              "model_input_tokens": model_input_tokens,
                              "total_supervised_tokens": total_supervised, "effective_batch": 32,
                              "optimizer_step": 1, "loss_finite": True, "grad_finite": True,
                              "loss": sum(micro_losses) / len(micro_losses),
                              "grad_norm": grad_norm, "learning_rate_used": used_lr,
                              "learning_rate_after_scheduler_step": optimizer.param_groups[0]["lr"],
                              "scheduler_horizon_updates": candidate["formal_total_updates"],
                              "wall_seconds": time.monotonic() - started,
                              "lora_changed": True, "lora_sha256_before": before,
                              "lora_sha256_after": after, **_memory(torch)}
        report.update({"status": "PASS", "checkpoint": str(checkpoint)})
        validate_success_report(report)
        _write_report(report_path, report)
        print("SFT_GPU_ADMISSION: PASS")
        print(json.dumps({"longest_model_input_tokens": report["phase_a"]["model_input_tokens"],
                          "longest_rendered_tokens": report["phase_a"]["rendered_tokens"],
                          "longest_peak_allocated": report["phase_a"]["allocated"],
                          "longest_peak_reserved": report["phase_a"]["reserved"],
                          "update_wall_seconds": report["phase_c"]["wall_seconds"],
                          "effective_batch": 32, "loss_finite": True,
                          "grad_norm": report["phase_c"]["grad_norm"],
                          "lora_changed": True, "checkpoint": str(checkpoint)}, indent=2))
        return 0
    except Exception as exc:
        traceback_text = traceback.format_exc()
        if recorder is not None:
            recorder.record_failure(exc, failure_phase=current_phase, traceback_text=traceback_text)
        else:
            report.update({"status": "FAIL", "failure_phase": current_phase,
                           "failure_operation": current_phase,
                           "last_completed_marker": None,
                           "failure_reason": str(exc), "exception_type": type(exc).__name__,
                           "exception_message": str(exc), "traceback": traceback_text})
            _write_report(report_path, report)
        print(f"SFT_GPU_ADMISSION: FAIL\nFAILURE_PHASE: {current_phase}\n"
              f"FAILURE_OPERATION: {report.get('failure_operation')}\n"
              f"LAST_COMPLETED_MARKER: {report.get('last_completed_marker')}\n"
              f"FAILURE_REASON: {exc}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
