"""Phase II Stage A2.4: SFT-V2 Training Interface, Dual Initialization & Loss Normalization Verification.

Strictly isolated from Phase I frozen `src/training/sft.py` and `scripts/train_sft.py`.
Supports:
  - Explicit `init_mode`:
      1. `base_fresh_lora`: E0 Base + fresh LoRA adapter
      2. `adapter_continue`: E0 Base + existing trainable LoRA adapter (`PeftModel.from_pretrained(..., is_trainable=True)`),
         explicitly passing `peft_config=None` to `SFTTrainer` to prevent double-wrapped PEFT bugs!
      3. `merged_base_fresh_lora`: merge existing adapter into base weights first, then attach fresh LoRA
         (for controlled experiments expanding `target_modules` e.g. to MLP layers).
  - Preserves TRL 1.12.0 global valid-token mean normalization (`num_items_in_batch`) across
    gradient accumulation steps; never overrides `compute_loss` silently.
  - Provides lightweight CPU / tiny-model end-to-end DataLoader + Collator + Trainer +
    Gradient Accumulation integration verification (`run_tiny_cpu_integration_check`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

ALLOWED_INIT_MODES = ("base_fresh_lora", "adapter_continue", "merged_base_fresh_lora")


class FormalTrainingAuthorizationError(PermissionError):
    """Raised fail-closed when formal SFT-V2 training is invoked without explicit authorization & approved manifest."""


def assert_formal_training_authorized(
    *,
    dry_run: bool,
    authorize_formal_training: bool,
    manifest_approval_status: str | None,
) -> None:
    """Strictly separate exploratory `--dry-run` preflight from authorized formal training."""
    if dry_run:
        return
    if not authorize_formal_training:
        raise FormalTrainingAuthorizationError(
            "FORMAL_TRAINING_BLOCKED: Refusing to start SFT-V2 training without explicit "
            "--authorize-formal-training flag (use --dry-run for exploratory preflight)."
        )
    if str(manifest_approval_status or "").strip() != "approved_for_formal_training":
        raise FormalTrainingAuthorizationError(
            f"FORMAL_TRAINING_BLOCKED: selection_manifest approval_status={manifest_approval_status!r} "
            "is not 'approved_for_formal_training'."
        )


@dataclass(frozen=True)
class SFTV2ConfigSpec:
    output_dir: Path
    init_mode: str = "base_fresh_lora"
    base_model_path: str = ""
    init_adapter_path: str | None = None
    assistant_prefix_mode: str = "empty_think_all_turns"
    num_train_epochs: float = 2.0
    learning_rate: float = 1e-5
    warmup_ratio: float = 0.0
    warmup_steps: int = 0
    effective_batch_size: int = 32
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 32
    max_length: int = 32768
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    gradient_checkpointing: bool = True
    activation_offloading: bool = False
    save_strategy: str = "steps"
    save_steps: int = 100
    logging_steps: int = 10
    max_steps: int = -1
    seed: int = 1

    def validate(self) -> None:
        if self.init_mode not in ALLOWED_INIT_MODES:
            raise ValueError(f"Unsupported init_mode={self.init_mode!r}; expected one of {ALLOWED_INIT_MODES}")
        if self.init_mode in ("adapter_continue", "merged_base_fresh_lora") and not self.init_adapter_path:
            raise ValueError(f"init_mode={self.init_mode!r} requires init_adapter_path")
        if self.init_mode == "base_fresh_lora" and self.init_adapter_path:
            raise ValueError("init_mode='base_fresh_lora' must not set init_adapter_path")
        if self.per_device_train_batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("microbatch and gradient_accumulation_steps must be >= 1")
        if self.per_device_train_batch_size * self.gradient_accumulation_steps != self.effective_batch_size:
            raise ValueError("per_device_train_batch_size * gradient_accumulation_steps must equal effective_batch_size")
        if self.lora_r < 1 or self.lora_alpha < 1 or not self.target_modules:
            raise ValueError("Valid LoRA r, alpha, and non-empty target_modules are required")
        if self.lora_dropout < 0.0 or self.lora_dropout >= 1.0:
            raise ValueError("lora_dropout must be in [0.0, 1.0)")
        if self.save_strategy not in ("steps", "epoch", "no"):
            raise ValueError(f"Unsupported save_strategy={self.save_strategy!r}")
        if self.max_steps != -1 and self.max_steps < 1:
            raise ValueError("max_steps must be -1 or >= 1")
        if self.warmup_ratio < 0.0 or self.warmup_ratio >= 1.0:
            raise ValueError("warmup_ratio must be in [0.0, 1.0)")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        if min(self.num_train_epochs, self.learning_rate, self.max_length, self.save_steps, self.logging_steps) <= 0:
            raise ValueError("num_train_epochs, learning_rate, max_length, save_steps, logging_steps must be positive")


def prepare_sft_v2_model(
    base_model: Any,
    config: SFTV2ConfigSpec,
) -> tuple[Any, Any | None, dict[str, Any]]:
    """Apply `config.init_mode` to `base_model`, returning `(model_for_trainer, peft_config_or_none, init_report)`.

    Critical safety invariant:
      - In `adapter_continue` mode, `PeftModel.from_pretrained(..., is_trainable=True)` already
        wraps the model with LoRA, so `peft_config` returned to `SFTTrainer` MUST be `None`
        to prevent double-PEFT nesting!
      - In `merged_base_fresh_lora` mode, the existing adapter is merged & unloaded first, then
        a fresh `LoraConfig` is returned for `SFTTrainer` (or applied cleanly).
    """
    config.validate()
    from peft import LoraConfig, PeftModel

    fresh_lora = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        task_type="CAUSAL_LM",
    )

    if config.init_mode == "base_fresh_lora":
        base_model.config.use_cache = False
        return base_model, fresh_lora, {
            "init_mode": "base_fresh_lora",
            "peft_wrapped_before_trainer": False,
            "pass_peft_config_to_trainer": True,
            "target_modules": list(config.target_modules),
            "lora_r": config.lora_r,
            "lora_alpha": config.lora_alpha,
        }

    adapter_dir = str(config.init_adapter_path)
    if config.init_mode == "adapter_continue":
        peft_model = PeftModel.from_pretrained(
            base_model,
            adapter_dir,
            is_trainable=True,
            local_files_only=True,
        )
        # Verify loaded adapter config matches requested target_modules, rank & alpha
        active_cfg = peft_model.peft_config.get("default") or next(iter(peft_model.peft_config.values()))
        loaded_r = int(getattr(active_cfg, "r", -1))
        loaded_alpha = float(getattr(active_cfg, "lora_alpha", -1))
        loaded_dropout = float(getattr(active_cfg, "lora_dropout", -1))
        loaded_targets = set(getattr(active_cfg, "target_modules", []) or [])
        req_targets = set(config.target_modules)
        if loaded_r != config.lora_r or int(loaded_alpha) != int(config.lora_alpha) or loaded_targets != req_targets:
            raise ValueError(
                f"adapter_continue config mismatch: loaded(r={loaded_r}, alpha={loaded_alpha}, targets={sorted(loaded_targets)}) "
                f"!= requested(r={config.lora_r}, alpha={config.lora_alpha}, targets={sorted(req_targets)}). "
                "Use init_mode='merged_base_fresh_lora' when changing LoRA rank, alpha, or target_modules."
            )
        trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in peft_model.parameters())
        non_lora_trainable = [n for n in trainable_names if "lora_" not in n]
        if trainable_params <= 0 or non_lora_trainable:
            raise ValueError(
                f"adapter_continue trainable parameter check failed: trainable_params={trainable_params}, "
                f"non_lora_trainable={non_lora_trainable[:5]}"
            )
        peft_model.config.use_cache = False
        return peft_model, None, {
            "init_mode": "adapter_continue",
            "init_adapter_path": adapter_dir,
            "peft_wrapped_before_trainer": True,
            "pass_peft_config_to_trainer": False,
            "verified_r": loaded_r,
            "verified_lora_alpha": loaded_alpha,
            "verified_lora_dropout": loaded_dropout,
            "verified_target_modules": sorted(loaded_targets),
            "trainable_param_tensors": len(trainable_names),
            "trainable_param_count": trainable_params,
            "total_param_count": total_params,
            "trainable_param_pct": round(100.0 * trainable_params / total_params, 4) if total_params else 0.0,
            "non_lora_trainable_count": len(non_lora_trainable),
        }

    # merged_base_fresh_lora
    peft_tmp = PeftModel.from_pretrained(
        base_model,
        adapter_dir,
        is_trainable=False,
        local_files_only=True,
    )
    merged = peft_tmp.merge_and_unload()
    merged.config.use_cache = False
    return merged, fresh_lora, {
        "init_mode": "merged_base_fresh_lora",
        "init_adapter_path": adapter_dir,
        "merged_and_unloaded": True,
        "peft_wrapped_before_trainer": False,
        "pass_peft_config_to_trainer": True,
        "target_modules": list(config.target_modules),
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
    }


def make_sft_v2_data_collator(pad_token_id: int):
    """Explicit Turn-Masked padding collator preserving -100 labels and attention_mask."""
    import torch

    def collate(features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids = []
        batch_labels = []
        batch_attention_mask = []
        for f in features:
            ids = list(f["input_ids"])
            labs = list(f["labels"])
            if len(ids) != len(labs):
                raise ValueError("Collator received mismatched input_ids and labels lengths")
            pad_n = max_len - len(ids)
            batch_input_ids.append(ids + [pad_token_id] * pad_n)
            batch_labels.append(labs + [-100] * pad_n)
            batch_attention_mask.append([1] * len(ids) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
        }

    return collate


def build_sft_v2_trainer(
    *,
    base_model: Any,
    tokenizer: Any,
    train_dataset: Any,
    config: SFTV2ConfigSpec,
    use_cpu: bool = False,
    callbacks: Sequence[Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build a verified SFT-V2 Trainer preserving TRL/HF global valid-token mean normalization."""
    import json
    import time
    import torch

    config.validate()
    if not len(train_dataset):
        raise ValueError("SFT-V2 requires a non-empty tokenized train_dataset")
    for row in train_dataset:
        if "input_ids" not in row or "labels" not in row:
            raise ValueError("SFT-V2 rows must include pretokenized input_ids and labels")
        if len(row["input_ids"]) != len(row["labels"]):
            raise ValueError("SFT-V2 row input_ids/labels length mismatch")
        if len(row["input_ids"]) > config.max_length:
            raise ValueError("SFT-V2 row exceeds max_length (zero silent truncation)")
        if not any(x != -100 for x in row["labels"]):
            raise ValueError("SFT-V2 row has zero supervised labels (all -100)")

    model_for_trainer, peft_cfg, init_report = prepare_sft_v2_model(base_model, config)

    # Prefer TRL SFTTrainer when available; fall back explicitly only if requested in minimal CPU checks
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    base_collator = make_sft_v2_data_collator(pad_id)
    microbatch_telemetry: list[dict[str, int]] = []

    def instrumented_collator(features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        batch = base_collator(features)
        sup_toks = int((batch["labels"] != -100).sum().item())
        inp_toks = int(batch["attention_mask"].sum().item())
        seq_lens = [int(row.sum().item()) for row in batch["attention_mask"]]
        microbatch_telemetry.append({
            "samples": len(features),
            "supervised_tokens": sup_toks,
            "input_tokens": inp_toks,
            "max_seq_len": max(seq_lens) if seq_lens else 0,
            "min_seq_len": min(seq_lens) if seq_lens else 0,
        })
        return batch

    telemetry_path = config.output_dir / "optimizer_steps.jsonl"

    dataset_len = len(train_dataset)

    class SFTV2StepTelemetryCallback(TrainerCallback):
        def __init__(self) -> None:
            self._t0 = time.monotonic()
            self._last_mb_idx = 0
            self._remaining_in_epoch = dataset_len
            self._cum_samples = 0
            self._cum_sup_tokens = 0
            self._cum_inp_tokens = 0

        def on_train_begin(self, args, state, control, **kwargs):
            self._t0 = time.monotonic()
            self._last_mb_idx = len(microbatch_telemetry)
            self._remaining_in_epoch = dataset_len
            self._cum_samples = 0
            self._cum_sup_tokens = 0
            self._cum_inp_tokens = 0

        def on_epoch_begin(self, args, state, control, **kwargs):
            self._remaining_in_epoch = dataset_len

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return
            # Only emit optimizer-step logs (skip final summary-only log without loss)
            if "loss" not in logs:
                return
            # Slice exact FIFO microbatches for this optimizer step (immune to DataLoader 1-batch prefetch!)
            target_samples = min(config.effective_batch_size, max(1, self._remaining_in_epoch))
            avail = microbatch_telemetry[self._last_mb_idx :]
            chunk = []
            acc = 0
            for item in avail:
                if acc >= target_samples:
                    break
                chunk.append(item)
                acc += item["samples"]
            self._last_mb_idx += len(chunk)
            self._remaining_in_epoch = max(0, self._remaining_in_epoch - acc)
            step_samples = sum(x["samples"] for x in chunk)
            step_sup = sum(x["supervised_tokens"] for x in chunk)
            step_inp = sum(x["input_tokens"] for x in chunk)
            self._cum_samples += step_samples
            self._cum_sup_tokens += step_sup
            self._cum_inp_tokens += step_inp
            peak_mb = (
                round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                if (not use_cpu and torch.cuda.is_available())
                else 0.0
            )
            record = {
                "global_step": int(state.global_step),
                "epoch": float(logs.get("epoch", state.epoch or 0.0)),
                "loss": float(logs["loss"]),
                "learning_rate": float(logs.get("learning_rate", 0.0)),
                "grad_norm": float(logs["grad_norm"]) if logs.get("grad_norm") is not None else None,
                "samples_in_step": step_samples,
                "cumulative_samples": self._cum_samples,
                "supervised_tokens_in_step": step_sup,
                "cumulative_supervised_tokens": self._cum_sup_tokens,
                "input_tokens_in_step": step_inp,
                "cumulative_input_tokens": self._cum_inp_tokens,
                "max_seq_len_in_step": max((x["max_seq_len"] for x in chunk), default=0),
                "cuda_max_memory_allocated_mb": peak_mb,
                "wall_time_s": round(time.monotonic() - self._t0, 3),
            }
            telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            with telemetry_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    use_gc = bool(config.gradient_checkpointing and (not use_cpu))
    use_sync_offload = bool(config.activation_offloading and (not use_cpu))
    # CRITICAL LOSSLESS INVARIANT (INC-A4b-001):
    # TRL 1.12.0's built-in async-stream `OffloadActivations` (`activation_offloading=True`)
    # silently corrupts BF16 backward gradients on Qwen3-8B CUDA when paired with
    # `gradient_checkpointing(use_reentrant=False)` (cos_sim=0.3921 vs exact PyTorch CE).
    # We therefore ALWAYS disable TRL's async activation_offloading and, when offloading is
    # requested on GPU, attach PyTorch's synchronous `torch.autograd.graph.save_on_cpu`.
    sft_args = SFTConfig(
        output_dir=str(config.output_dir / "checkpoints"),
        num_train_epochs=config.num_train_epochs,
        max_steps=config.max_steps,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        use_cpu=use_cpu,
        bf16=not use_cpu,
        fp16=False,
        seed=config.seed,
        data_seed=config.seed,
        dataloader_pin_memory=not use_cpu,
        gradient_checkpointing=use_gc,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_gc else None,
        activation_offloading=False,
        remove_unused_columns=False,
        assistant_only_loss=False,
        completion_only_loss=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=None,
        packing=False,
        padding_free=False,
        report_to="none",
        save_strategy=config.save_strategy,
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        warmup_ratio=config.warmup_ratio,
        warmup_steps=config.warmup_steps,
        max_grad_norm=1.0,
    )

    all_callbacks = [SFTV2StepTelemetryCallback()] + list(callbacks or [])
    trainer = SFTTrainer(
        model=model_for_trainer,
        args=sft_args,
        train_dataset=train_dataset,
        data_collator=instrumented_collator,
        processing_class=tokenizer,
        peft_config=peft_cfg,
        callbacks=all_callbacks,
    )
    if use_sync_offload:
        trainer.maybe_activation_offload_context = torch.autograd.graph.save_on_cpu(pin_memory=True)
    init_report["trainer_class"] = type(trainer).__name__
    init_report["model_accepts_loss_kwargs"] = bool(getattr(trainer, "model_accepts_loss_kwargs", False))
    init_report["save_strategy"] = config.save_strategy
    init_report["logging_steps"] = config.logging_steps
    init_report["max_steps"] = config.max_steps
    def _enum_str(val: Any, default: str) -> str:
        if val is None:
            return default
        return str(getattr(val, "value", val))

    init_report["activation_offloading"] = use_sync_offload
    init_report["activation_offloading_backend"] = (
        "pytorch_sync_save_on_cpu" if use_sync_offload else "disabled"
    )
    init_report["trl_async_activation_offloading"] = False
    init_report["warmup_ratio"] = float(config.warmup_ratio)
    init_report["warmup_steps"] = int(config.warmup_steps)
    init_report["weight_decay"] = float(getattr(trainer.args, "weight_decay", 0.0))
    init_report["lr_scheduler_type"] = _enum_str(getattr(trainer.args, "lr_scheduler_type", None), "linear")
    init_report["optim"] = _enum_str(getattr(trainer.args, "optim", None), "adamw_torch")
    init_report["max_grad_norm"] = float(getattr(trainer.args, "max_grad_norm", 1.0))
    init_report["trl_loss_type"] = _enum_str(getattr(trainer.args, "loss_type", None), "chunked_nll_default")
    return trainer, init_report
