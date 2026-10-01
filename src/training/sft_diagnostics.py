"""Low-overhead, fail-safe diagnostics for bounded SFT Phase A execution."""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def cuda_memory_snapshot(torch_module: Any) -> dict[str, Any]:
    """Return a JSON-safe snapshot; diagnostics never raise into the workload."""
    try:
        cuda = torch_module.cuda
        if not cuda.is_available():
            return {"available": False}
        free, total = cuda.mem_get_info()
        return {
            "available": True,
            "memory_allocated": int(cuda.memory_allocated()),
            "memory_reserved": int(cuda.memory_reserved()),
            "max_memory_allocated": int(cuda.max_memory_allocated()),
            "max_memory_reserved": int(cuda.max_memory_reserved()),
            "mem_get_info_free": int(free),
            "mem_get_info_total": int(total),
        }
    except Exception as exc:  # diagnostics must never replace the primary operation
        return {"available": False, "diagnostic_error": f"{type(exc).__name__}: {exc}"}


def _is_cuda_oom(exc: BaseException, torch_module: Any | None) -> bool:
    try:
        oom_type = torch_module.cuda.OutOfMemoryError if torch_module is not None else ()
        if oom_type and isinstance(exc, oom_type):
            return True
    except Exception:
        pass
    return "cuda" in str(exc).lower() and "out of memory" in str(exc).lower()


def capture_exception_diagnostics(exc: BaseException, torch_module: Any | None,
                                  *, traceback_text: str | None = None) -> dict[str, Any]:
    """Capture the original exception first, then optional CUDA OOM diagnostics."""
    result: dict[str, Any] = {
        "exception_type": type(exc).__name__,
        "exception_message": str(exc),
        "traceback": traceback_text if traceback_text is not None else traceback.format_exc(),
        "memory_at_failure": (cuda_memory_snapshot(torch_module)
                              if torch_module is not None else {"available": False}),
        "cuda_oom": _is_cuda_oom(exc, torch_module),
    }
    if result["cuda_oom"] and torch_module is not None:
        secondary: dict[str, str] = {}
        try:
            result["cuda_memory_stats"] = _json_safe(torch_module.cuda.memory_stats())
        except Exception as diagnostic_exc:
            secondary["memory_stats"] = f"{type(diagnostic_exc).__name__}: {diagnostic_exc}"
        try:
            result["cuda_memory_summary"] = str(torch_module.cuda.memory_summary())
        except Exception as diagnostic_exc:
            secondary["memory_summary"] = f"{type(diagnostic_exc).__name__}: {diagnostic_exc}"
        if secondary:
            result["secondary_diagnostic_errors"] = secondary
    return result


class OperationRecorder:
    """Persist markers and snapshots synchronously so an OOM leaves causal state."""

    def __init__(self, report: dict[str, Any], report_path: Path,
                 writer: Callable[[Path, dict[str, Any]], None], torch_module: Any | None = None):
        self.report = report
        self.report_path = report_path
        self.writer = writer
        self.torch_module = torch_module
        diagnostics = report.setdefault("diagnostics", {})
        diagnostics.setdefault("markers", [])
        diagnostics.setdefault("memory_snapshots", {})
        diagnostics.setdefault("peak_resets", [])
        diagnostics.setdefault("last_completed_marker", None)
        diagnostics.setdefault("current_operation", None)

    @property
    def diagnostics(self) -> dict[str, Any]:
        return self.report["diagnostics"]

    def persist(self) -> None:
        try:
            self.writer(self.report_path, self.report)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.diagnostics.setdefault("persistence_errors", []).append(error)
            print(f"DIAGNOSTIC_PERSISTENCE_ERROR: {error}", flush=True)

    def marker(self, name: str, *, operation: str | None = None, completed: bool = False) -> None:
        if operation is not None:
            self.diagnostics["current_operation"] = operation
        self.diagnostics["markers"].append(name)
        if completed:
            self.diagnostics["last_completed_marker"] = name
            self.diagnostics["current_operation"] = None
        print(name, flush=True)
        self.persist()

    def snapshot(self, name: str) -> dict[str, Any]:
        value = (cuda_memory_snapshot(self.torch_module) if self.torch_module is not None
                 else {"available": False})
        self.diagnostics["memory_snapshots"][name] = value
        if value.get("available"):
            gib = 1024 ** 3
            print(f"CUDA_MEMORY_SNAPSHOT {name}: allocated={value['memory_allocated']/gib:.3f} GiB "
                  f"reserved={value['memory_reserved']/gib:.3f} GiB "
                  f"free={value['mem_get_info_free']/gib:.3f} GiB", flush=True)
        self.persist()
        return value

    def reset_peak(self, location: str, baseline_snapshot: str) -> None:
        event: dict[str, Any] = {"location": location, "baseline_snapshot": baseline_snapshot}
        try:
            self.torch_module.cuda.reset_peak_memory_stats()
            event["status"] = "DONE"
        except Exception as exc:
            event["status"] = "ERROR"
            event["diagnostic_error"] = f"{type(exc).__name__}: {exc}"
        self.diagnostics["peak_resets"].append(event)
        self.persist()

    def record_failure(self, exc: BaseException, *, failure_phase: str,
                       traceback_text: str | None = None) -> None:
        failure_operation = self.diagnostics.get("current_operation") or "unknown"
        details = capture_exception_diagnostics(
            exc, self.torch_module, traceback_text=traceback_text)
        self.report.update({
            "status": "FAIL",
            "failure_phase": failure_phase,
            "failure_operation": failure_operation,
            "last_completed_marker": self.diagnostics.get("last_completed_marker"),
            "failure_reason": str(exc),
            **details,
        })
        phase_key = f"phase_{failure_phase.lower()}"
        if isinstance(self.report.get(phase_key), dict):
            self.report[phase_key]["status"] = "FAIL"
        self.diagnostics["memory_snapshots"]["at_failure"] = details["memory_at_failure"]
        self.persist()


def theoretical_logits_metadata(*, model_input_tokens: int, vocab_size: int) -> dict[str, Any]:
    elements = int(model_input_tokens) * int(vocab_size)
    return {
        "classification": "THEORETICAL",
        "theoretical_full_logits_elements": elements,
        "theoretical_full_logits_bytes_bf16": elements * 2,
        "theoretical_full_logits_bytes_fp32": elements * 4,
    }


def build_phase_a_metadata(*, accepted_id: str, selection_row: Mapping[str, Any],
                           source_record: Mapping[str, Any], input_ids: list[int],
                           labels: list[int], context_cap: int, view_sha256: str,
                           selection_sha256: str, model_config: Any) -> dict[str, Any]:
    teacher = source_record.get("teacher_config", {})
    formal_work = source_record.get("formal_work", {})
    model_input_tokens = len(input_ids)
    vocab_size = int(model_config.vocab_size)
    rendered_tokens = selection_row.get("rendered_tokens", selection_row.get("total_tokens"))
    if rendered_tokens is None:
        raise KeyError("rendered_tokens")
    return {
        "status": "RUNNING",
        "accepted_id": accepted_id,
        "task_id": str(selection_row["task_id"]),
        "context_cap": int(context_cap),
        "view_sha256": view_sha256,
        "selection_sha256": selection_sha256,
        "model_input_tokens": model_input_tokens,
        "total_tokens": int(rendered_tokens),
        "rendered_tokens": int(rendered_tokens),
        "supervised_tokens": sum(label != -100 for label in labels),
        "action_steps": (int(selection_row["action_steps"]) if "action_steps" in selection_row
                         else len(source_record["actions"])),
        "teacher_model": teacher.get("model"),
        "reasoning_effort": teacher.get("reasoning_effort"),
        "source": formal_work.get("source"),
        "static_model_metadata": {
            "vocab_size": vocab_size,
            "hidden_size": int(model_config.hidden_size),
            "num_hidden_layers": int(model_config.num_hidden_layers),
            "num_attention_heads": int(model_config.num_attention_heads),
            "num_key_value_heads": int(model_config.num_key_value_heads),
        },
        "logits_runtime": {"logits_metadata_available": False},
        "logits_theoretical": theoretical_logits_metadata(
            model_input_tokens=model_input_tokens, vocab_size=vocab_size),
    }


def runtime_logits_metadata(outputs: Any) -> dict[str, Any]:
    logits = getattr(outputs, "logits", None)
    if logits is None:
        return {"logits_metadata_available": False}
    return {
        "logits_metadata_available": True,
        "shape": [int(value) for value in logits.shape],
        "dtype": str(logits.dtype),
        "numel": int(logits.numel()),
        "estimated_logits_bytes": int(logits.numel()) * int(logits.element_size()),
    }


def runtime_model_provenance(model: Any, torch_module: Any, *, requested_dtype: str,
                             requested_attention_backend: str,
                             requested_lora: Mapping[str, Any]) -> dict[str, Any]:
    config = model.config
    parameters = list(model.parameters())
    dtypes = sorted({str(parameter.dtype) for parameter in parameters})
    runtime_lora: dict[str, Any] = {}
    peft_config = getattr(model, "peft_config", {})
    if isinstance(peft_config, Mapping):
        for adapter_name, adapter in peft_config.items():
            runtime_lora[str(adapter_name)] = {
                "r": getattr(adapter, "r", None),
                "lora_alpha": getattr(adapter, "lora_alpha", None),
                "lora_dropout": getattr(adapter, "lora_dropout", None),
                "target_modules": _json_safe(getattr(adapter, "target_modules", None)),
                "task_type": str(getattr(adapter, "task_type", None)),
            }
    provenance: dict[str, Any] = {
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "config_class": f"{type(config).__module__}.{type(config).__name__}",
        "model_name_or_path": getattr(config, "_name_or_path", None),
        "model_type": getattr(config, "model_type", None),
        "requested_dtype": requested_dtype,
        "actual_parameter_dtypes": dtypes,
        "requested_attention_backend": requested_attention_backend,
        "model_config_attention_backend": getattr(config, "_attn_implementation", None),
        "actual_sdpa_kernel_proven": False,
        "gradient_checkpointing": bool(getattr(model, "is_gradient_checkpointing", False)),
        "model_config_use_cache": getattr(config, "use_cache", None),
        "requested_lora_config": _json_safe(requested_lora),
        "runtime_lora_config": runtime_lora,
        "trainable_parameter_count": sum(p.numel() for p in parameters if p.requires_grad),
        "total_parameter_count": sum(p.numel() for p in parameters),
    }
    sdp: dict[str, Any] = {}
    for name in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled"):
        try:
            sdp[name] = bool(getattr(torch_module.backends.cuda, name)())
        except Exception as exc:
            sdp[name] = {"diagnostic_error": f"{type(exc).__name__}: {exc}"}
    provenance["sdp_backend_flags"] = sdp
    return provenance


def decoder_training_gc_provenance(model: Any) -> dict[str, Any]:
    """Inspect the actual PEFT forward object and its Qwen decoder layers."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    decoder = getattr(base, "model", None)
    layers = list(getattr(decoder, "layers", ())) if decoder is not None else []
    return {
        "forward_object_type": f"{type(model).__module__}.{type(model).__name__}",
        "forward_object_identity": f"{type(model).__qualname__}@{id(model)}",
        "forward_object_training": bool(getattr(model, "training", False)),
        "trainer_model_training": bool(getattr(model, "training", False)),
        "peft_wrapper_present": hasattr(model, "get_base_model"),
        "base_model_type": f"{type(base).__module__}.{type(base).__name__}",
        "base_model_training": bool(getattr(base, "training", False)),
        "decoder_layer_count": len(layers),
        "decoder_layer0_training": bool(layers[0].training) if layers else None,
        "decoder_last_training": bool(layers[-1].training) if layers else None,
        "all_decoder_layers_training_unique_values": sorted({bool(layer.training) for layer in layers}),
        "decoder_layer0_gradient_checkpointing": (bool(getattr(layers[0], "gradient_checkpointing", False))
                                                  if layers else None),
        "decoder_last_gradient_checkpointing": (bool(getattr(layers[-1], "gradient_checkpointing", False))
                                                if layers else None),
        "all_decoder_layers_gc_unique_values": sorted(
            {bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers}),
        "model_config_use_cache": getattr(getattr(model, "config", None), "use_cache", None),
    }
