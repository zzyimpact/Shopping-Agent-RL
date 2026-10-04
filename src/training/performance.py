"""P0 只观测包装；不持有计算图，不读取 tensor 数值，不使用 RNG。"""
from contextlib import contextmanager
from time import perf_counter

PROTOCOL = "grpo-p0-v1"
UNAVAILABLE = "NOT_SEPARATELY_MEASURABLE_WITH_CURRENT_INSTRUMENTATION"


class PerformanceRecorder:
    """wall 无主动同步；cuda 只在阶段末同步、读取事件，不逐小段同步。"""

    def __init__(self, mode, device):
        if mode not in {"wall", "cuda"}:
            raise ValueError("performance mode must be wall or cuda")
        self.mode, self.device = mode, device
        self.cuda = None
        if getattr(device, "type", None) == "cuda":
            import torch
            self.cuda = torch.cuda
        self.reset()

    def reset(self):
        self.wall = {}
        self.events = []
        self.elapsed = {}
        self.shapes = []
        self.memory = {}
        self.sync_wait_s = 0.0
        self.started = perf_counter()

    def start(self, name, *, gpu=True):
        events = None
        if gpu and self.cuda is not None and self.mode == "cuda":
            with self.cuda.device(self.device):
                events = (self.cuda.Event(enable_timing=True), self.cuda.Event(enable_timing=True))
                events[0].record()
        return name, perf_counter(), events

    def stop(self, token):
        name, started, events = token
        seconds = perf_counter() - started
        if events is not None:
            events[1].record()
            self.events.append((name, *events))
        self.wall[name] = self.wall.get(name, 0.0) + seconds

    @contextmanager
    def scope(self, name, *, gpu=True):
        token = self.start(name, gpu=gpu)
        try:
            yield
        finally:
            self.stop(token)

    def resolve_events(self):
        if not self.events:
            return
        started = perf_counter()
        self.cuda.synchronize(self.device)
        self.sync_wait_s += perf_counter() - started
        for name, start, end in self.events:
            self.elapsed[name] = self.elapsed.get(name, 0.0) + start.elapsed_time(end) / 1000
        self.events.clear()

    def begin_memory(self, phase):
        if self.cuda is None:
            return
        self.memory[phase] = {
            "entry_allocated_bytes": self.cuda.memory_allocated(self.device),
            "entry_reserved_bytes": self.cuda.memory_reserved(self.device),
        }
        self.cuda.reset_peak_memory_stats(self.device)

    def end_memory(self, phase):
        if self.cuda is not None:
            self.memory[phase].update(
                peak_allocated_bytes=self.cuda.max_memory_allocated(self.device),
                peak_reserved_bytes=self.cuda.max_memory_reserved(self.device),
            )

    def observe_logits(self, module, inputs, output):
        logits = getattr(output, "logits", None)
        if logits is not None:
            # 只读元数据；不 clone/detach/cpu，也不保存 tensor。
            self.shapes.append({"shape": list(logits.shape), "dtype": str(logits.dtype),
                                "elements_calculated": logits.numel(),
                                "bytes_calculated": logits.numel() * logits.element_size()})

    def report(self):
        return {
            "performance_protocol_version": PROTOCOL,
            "mode": self.mode,
            "cpu_wall_s": dict(self.wall),
            "cuda_stream_elapsed_s": dict(self.elapsed),
            "boundary_sync_wait_s": self.sync_wait_s,
            "memory": self.memory,
            "model_output_logits": self.shapes,
            "evidence": {
                "cpu_wall_s": "MEASURED",
                "cuda_stream_elapsed_s": ("MEASURED" if self.cuda is not None and self.mode == "cuda"
                                          else "NOT_ENABLED_OR_NO_CUDA"),
                "memory": "MEASURED" if self.cuda is not None else "NOT_AVAILABLE_ON_CPU",
                "model_output_logits.shape_dtype": "MEASURED",
                "model_output_logits.elements_bytes": "CALCULATED",
                "residual_timers_and_padded_position_counts": "CALCULATED",
                "completion_token_ownership": "SOURCE-DERIVED: TokenTrace.env_mask",
                "logprob_all_padded_completion_positions": "SOURCE-DERIVED: TRL 1.12.0",
            },
            "limitations": {name: UNAVAILABLE for name in (
                "prefill_vs_autoregressive_decode", "decoder_vs_lm_head",
                "actual_gpu_memory_traffic", "pure_kernel_busy_time")},
        }


class PerformanceTrainerMixin:
    """仅包围原方法；版本钉住的私有边界只用于观测，没有复制 TRL 实现。"""

    def _prepare_inputs(self, *args, **kwargs):
        perf = getattr(self, "_shop_perf", None)
        if perf is None:
            return super()._prepare_inputs(*args, **kwargs)
        # 含 rollout；不建跨 rollout 同步点的 CUDA 事件。
        with perf.scope("prepare_inputs_inclusive", gpu=False):
            return super()._prepare_inputs(*args, **kwargs)

    def _compute_loss(self, model, inputs, *args, **kwargs):
        perf = getattr(self, "_shop_perf", None)
        if perf is None:
            return super()._compute_loss(model, inputs, *args, **kwargs)
        shape = list(inputs["completion_ids"].shape)
        self._shop_completion_shapes.append(shape)
        with perf.scope("loss_inclusive"):
            return super()._compute_loss(model, inputs, *args, **kwargs)

    def _get_per_token_logps_and_entropies(self, model, *args, **kwargs):
        perf = getattr(self, "_shop_perf", None)
        if perf is None:
            return super()._get_per_token_logps_and_entropies(model, *args, **kwargs)
        # hook 仅在此 forward 作用域启用；generate 和 backward 重计算不重复计数。
        forward_tokens = []
        def before_forward(module, inputs):
            forward_tokens.append(perf.start("model_forward"))
        def after_forward(module, inputs, output):
            perf.stop(forward_tokens.pop())
            perf.observe_logits(module, inputs, output)
        before = model.register_forward_pre_hook(before_forward)
        handle = model.register_forward_hook(after_forward)
        try:
            with perf.scope("forward_logprob_entropy"):
                return super()._get_per_token_logps_and_entropies(model, *args, **kwargs)
        finally:
            handle.remove()
            before.remove()

    def training_step(self, *args, **kwargs):
        perf = getattr(self, "_shop_perf", None)
        if perf is None:
            return super().training_step(*args, **kwargs)
        original = self.accelerator.backward
        # 恢复实例属性存在性，防止持久改变 Accelerate 的方法查找。
        had_attribute = "backward" in vars(self.accelerator)
        def backward(*back_args, **back_kwargs):
            with perf.scope("backward"):
                return original(*back_args, **back_kwargs)
        self.accelerator.backward = backward
        try:
            return super().training_step(*args, **kwargs)
        finally:
            if had_attribute:
                self.accelerator.backward = original
            else:
                del self.accelerator.backward

    def _save_checkpoint(self, *args, **kwargs):
        perf = getattr(self, "_shop_perf", None)
        if perf is None:
            return super()._save_checkpoint(*args, **kwargs)
        from pathlib import Path
        from training.runtime import append_metrics
        started = perf_counter()
        result = super()._save_checkpoint(*args, **kwargs)
        append_metrics(Path(self.args.output_dir).parent / "metrics.jsonl", {
            "event": "performance_checkpoint", "step": self.state.global_step,
            "performance_protocol_version": PROTOCOL,
            "checkpoint_cpu_wall_s": perf_counter() - started,
        })
        return result
