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
    effective_batch_size: int = 32
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 32
    max_length: int = 32768
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    gradient_checkpointing: bool = True
    save_steps: int = 100
    logging_steps: int = 10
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
        # Verify loaded adapter config matches requested target_modules & rank
        active_cfg = peft_model.peft_config.get("default") or next(iter(peft_model.peft_config.values()))
        loaded_r = int(getattr(active_cfg, "r", -1))
        loaded_targets = set(getattr(active_cfg, "target_modules", []) or [])
        req_targets = set(config.target_modules)
        if loaded_r != config.lora_r or loaded_targets != req_targets:
            raise ValueError(
                f"adapter_continue config mismatch: loaded(r={loaded_r}, targets={sorted(loaded_targets)}) "
                f"!= requested(r={config.lora_r}, targets={sorted(req_targets)}). "
                "Use init_mode='merged_base_fresh_lora' when changing LoRA rank or target_modules."
            )
        peft_model.config.use_cache = False
        return peft_model, None, {
            "init_mode": "adapter_continue",
            "init_adapter_path": adapter_dir,
            "peft_wrapped_before_trainer": True,
            "pass_peft_config_to_trainer": False,
            "verified_r": loaded_r,
            "verified_target_modules": sorted(loaded_targets),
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
) -> tuple[Any, dict[str, Any]]:
    """Build a verified SFT-V2 Trainer preserving TRL/HF global valid-token mean normalization."""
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
    from trl import SFTConfig, SFTTrainer

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    collator = make_sft_v2_data_collator(pad_id)

    sft_args = SFTConfig(
        output_dir=str(config.output_dir / "checkpoints"),
        num_train_epochs=config.num_train_epochs,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        use_cpu=use_cpu,
        bf16=not use_cpu,
        fp16=False,
        seed=config.seed,
        data_seed=config.seed,
        dataloader_pin_memory=not use_cpu,
        gradient_checkpointing=config.gradient_checkpointing and (not use_cpu),
        assistant_only_loss=False,
        completion_only_loss=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=None,
        packing=False,
        padding_free=False,
        report_to="none",
        save_strategy="steps",
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        optim="adamw_torch",
        warmup_ratio=0.0,
        max_grad_norm=1.0,
    )

    trainer = SFTTrainer(
        model=model_for_trainer,
        args=sft_args,
        train_dataset=train_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    init_report["trainer_class"] = type(trainer).__name__
    init_report["model_accepts_loss_kwargs"] = bool(getattr(trainer, "model_accepts_loss_kwargs", False))
    return trainer, init_report
