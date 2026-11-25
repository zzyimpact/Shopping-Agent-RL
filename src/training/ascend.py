"""单卡 Direct GRPO 的显式 Ascend 迁移入口。"""

import json
import os
import random
from pathlib import Path


def selected():
    return os.environ.get("SHOPRL_DEVICE") == "npu"


def device(torch):
    if selected():
        import torch_npu
        backend = torch.npu
        name = "npu"
    else:
        backend = torch.cuda
        name = "cuda"
    if not backend.is_available() or backend.device_count() != 1:
        raise RuntimeError(f"需要恰好一个可见 {name} 设备")
    return f"{name}:0"


def chunked_mode():
    return selected() and os.environ.get("SHOPRL_NPU_LOSS") == "liger-eager"


def offload_hidden_states(hidden_size):
    """将长序列 checkpoint 的隐藏状态逐个搬到主存，反向时恢复相同字节。"""
    import torch
    def pack(t):
        if t.device.type == "npu" and t.ndim == 3 and t.shape[-1] == hidden_size and t.shape[1] >= 2048:
            return (t.device, t.detach().to("cpu"))
        return t.detach()

    def unpack(obj):
        if isinstance(obj, tuple):
            device, host = obj
            return host.to(device)
        return obj

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def attach_chunked_loss(trainer):
    from shoprl_liger.grpo_loss import LigerFusedLinearGRPOLoss
    from trl.models.utils import _ForwardRedirection
    if trainer.beta != 0 or trainer.loss_type != "grpo" or trainer.model.lm_head.weight.requires_grad:
        raise RuntimeError("分块后端仅支持冻结 LM head 的正式 Direct 配置")
    trainer.liger_loss = LigerFusedLinearGRPOLoss(
        beta=trainer.beta, compiled=False, use_ref_model=False,
        epsilon_low=trainer.epsilon_low, epsilon_high=trainer.epsilon_high,
        loss_type=trainer.loss_type, temperature=trainer.temperature,
        max_completion_length=trainer.max_completion_length,
        importance_sampling_level=trainer.importance_sampling_level,
    )
    trainer._forward_redirection = _ForwardRedirection()
    trainer.use_liger_kernel = True


def restore_rng(trainer, checkpoint):
    import numpy as np
    import torch
    from transformers.trainer import safe_globals
    with safe_globals():
        state = torch.load(Path(checkpoint) / "rng_state.pth", map_location="cpu", weights_only=True)
    if "npu" in state:
        return False  # 后续同设备恢复继续使用原 Trainer 实现。
    if not {"python", "numpy", "cpu", "cuda"} <= state.keys():
        raise ValueError("未知的跨设备 RNG 格式")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    seed = trainer.args.seed + trainer.state.global_step
    torch.npu.manual_seed(seed)
    print(json.dumps({"event": "cuda_to_npu_rng", "seed": seed, "step": trainer.state.global_step}), flush=True)
    return True


def verify_loaded(trainer, checkpoint):
    """比较 HF 已加载的实际权重、动量、参数顺序和 scheduler，不改写状态。"""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    p = Path(checkpoint)
    state = json.loads((p / "trainer_state.json").read_text())
    step = state["global_step"]
    model = trainer.accelerator.unwrap_model(trainer.model)
    adapter = get_peft_model_state_dict(model)
    saved = load_file(str(p / "adapter_model.safetensors"))
    if saved.keys() != adapter.keys() or any(not torch.equal(v, adapter[k].detach().cpu()) for k,v in saved.items()):
        raise ValueError("恢复后的 LoRA 与 checkpoint 不一致")
    opt = torch.load(p / "optimizer.pt", weights_only=True, map_location="cpu")
    sched = torch.load(p / "scheduler.pt", weights_only=True, map_location="cpu")
    actual = trainer.optimizer
    if trainer.lr_scheduler.last_epoch != step or sched["last_epoch"] != step:
        raise ValueError("scheduler 游标不一致")
    names = {id(param): name for name, param in model.named_parameters()}
    expected_order = [f"model.layers.{layer}.self_attn.{proj}.lora_{side}.default.weight"
                      for layer in range(36) for proj in ("q_proj","k_proj","v_proj","o_proj") for side in ("A","B")]
    ordered = []
    for group, saved_group, lr in zip(actual.param_groups, opt["param_groups"], sched["_last_lr"], strict=True):
        if group["lr"] != lr or saved_group["lr"] != lr:
            raise ValueError("AdamW LR 不一致")
        for param, key in zip(group["params"], saved_group["params"], strict=True):
            ordered.append(names[id(param)])
            current, old = actual.state[param], opt["state"][key]
            for moment in ("exp_avg", "exp_avg_sq"):
                v = current[moment]
                if v.device.type != "npu" or v.dtype != old[moment].dtype or not torch.equal(v.cpu(), old[moment]):
                    raise ValueError(f"AdamW {key} {moment} 未连续")
            if current["step"].item() != step or old["step"].item() != step:
                raise ValueError("AdamW step 不一致")
    if len(ordered) != len(expected_order) or any(not n.endswith(e) for n,e in zip(ordered,expected_order)):
        raise ValueError("LoRA 参数顺序与正式 Qwen3-8B 不一致")
    if trainer.args.device.type != "npu" or state["max_steps"] != trainer.args.max_steps:
        raise ValueError("实际设备或 horizon 不一致")
    print(json.dumps({"event":"resume_state_checked","step":step,"moments":len(ordered),
                      "loss_backend":os.getenv("SHOPRL_NPU_LOSS"),"attention":model.config._attn_implementation}), flush=True)
