#!/usr/bin/env python3
"""T-011：在小模型上对比 TRL 1.12 GRPO 的标准损失路径与 Liger 融合损失路径（需要 GPU）。

用随机初始化的小 Qwen3（保留真实词表 151936，使 logits 显存真实）+ LoRA（q/k/v/o），
对同一份多轮输入（含观察 token 掩码 tool_mask）分别计算损失与 LoRA 梯度，检查：

1. 两条路径的 loss 与梯度一致（梯度累积步数 1 和 >1 都检查，防止归一化方式不同悄悄改变有效学习率）。
   两条路径各用一份独立构建的模型（同一随机种子）：transformers 在 use_liger_kernel=True 时还会把
   RMSNorm、RoPE、SwiGLU 等换成 Liger 内核，共用一个模型对象会让标准路径也跑在替换后的内核上；
2. 去掉 tool_mask 后 Liger 路径的梯度改变（证明掩码确实生效）。注意不能看 loss 值：在线策略下
   概率比恒为 1，每条序列的损失就是 -advantage，与掩掉哪些 token 无关；
3. Liger 路径的峰值显存低于标准路径。

不连接 ShopEnv，不读训练数据，几分钟内结束。示例：

    CUDA_VISIBLE_DEVICES=GPU-xxxx python scripts/check_liger_grpo.py \
        --tokenizer <Qwen3-8B 目录> --tokens 1024 --accum 1 4

另有真实模型探针（--model-path）：加载真实 Qwen3-8B（bf16）+ 与项目相同的 LoRA，开梯度检查点，
把一条接近 32K 上下文上限的合成序列送进 Liger 路径做一次前向与反向，报告峰值显存（最坏情况，确定性）：

    CUDA_VISIBLE_DEVICES=GPU-xxxx python scripts/check_liger_grpo.py \
        --tokenizer <Qwen3-8B 目录> --model-path <Qwen3-8B 目录> --prompt 1500 --tokens 31000
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile


def build_model(vocab: int, hidden: int, layers: int, seed: int):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    config = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden * 3,
                         num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=hidden // 4, max_position_embeddings=32768, tie_word_embeddings=False)
    model = Qwen3ForCausalLM(config).to("cuda", torch.float32)
    # init_lora_weights=False：A、B 都随机，梯度不为零，便于比较。
    lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      lora_dropout=0.0, init_lora_weights=False, task_type="CAUSAL_LM")
    return get_peft_model(model, lora)


def load_real_model(path: str):
    """与 src/training/grpo.py 的 Direct GRPO 相同：bf16 基座 + LoRA q/k/v/o（r=8，alpha=16），梯度检查点。"""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).to("cuda")
    lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      lora_dropout=0.0, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    return model


def real_model_probe(args, tokenizer) -> int:
    import torch

    model = load_real_model(args.model_path)
    weights_gib = torch.cuda.memory_allocated() / 2**30
    inputs = make_inputs(model.config.vocab_size, args.prompt, args.tokens, args.seed)
    inputs = {k: v[:1] if v.dim() else v for k, v in inputs.items()}  # 正式 GRPO 的 microbatch 为 1
    inputs["num_items_in_batch"] = (inputs["completion_mask"] * inputs["tool_mask"]).sum().float()
    report = {"mode": "real_model_probe", "model_path": args.model_path, "prompt_tokens": args.prompt,
              "completion_tokens": args.tokens, "total_tokens": args.prompt + args.tokens,
              "weights_gib": round(weights_gib, 2),
              "card_total_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)}
    with tempfile.TemporaryDirectory() as out:
        trainer = build_trainer(model, tokenizer, liger=True, accum=1, tokens=args.tokens, out=out)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        try:
            loss = trainer.compute_loss(model, inputs)
            loss.backward()
            torch.cuda.synchronize()
            report.update(loss=float(loss.detach()), oom=False)
        except torch.OutOfMemoryError as exc:
            report.update(oom=True, error=str(exc).split(". ")[0])
    report["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    report["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    report["passed"] = not report["oom"]
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


def build_trainer(model, tokenizer, *, liger: bool, accum: int, tokens: int, out: str):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    # 与 src/training/grpo.py 的正式设置一致的部分：loss_type=grpo、beta=0、scale_rewards=group、epsilon=0.2、temperature=1。
    args = GRPOConfig(output_dir=out, use_liger_kernel=liger, loss_type="grpo", beta=0.0, scale_rewards="group",
                      epsilon=0.2, temperature=1.0, num_generations=2, per_device_train_batch_size=2,
                      gradient_accumulation_steps=accum, steps_per_generation=accum, num_iterations=1,
                      max_completion_length=tokens, use_vllm=False, bf16=False, fp16=False,
                      disable_dropout=True, report_to="none", gradient_checkpointing=False)
    trainer = GRPOTrainer(model=model, reward_funcs=lambda completions, **kw: [0.0] * len(completions),
                          args=args, train_dataset=Dataset.from_dict({"prompt": ["x"] * 4}),
                          processing_class=tokenizer)
    trainer.current_gradient_accumulation_steps = accum
    return trainer


def make_inputs(vocab: int, prompt: int, tokens: int, seed: int):
    import torch

    g = torch.Generator().manual_seed(seed)
    batch = 2
    completion_ids = torch.randint(0, vocab, (batch, tokens), generator=g)
    # 模拟多轮轨迹：每 128 个 token 中后 96 个是环境观察（tool_mask=0），只有前 32 个是模型生成。
    tool_mask = ((torch.arange(tokens) % 128) < 32).long().expand(batch, tokens).clone()
    completion_mask = torch.ones(batch, tokens, dtype=torch.long)
    completion_mask[1, -tokens // 8:] = 0  # 第二条较短，带右侧 padding
    inputs = {
        "prompt_ids": torch.randint(0, vocab, (batch, prompt), generator=g),
        "prompt_mask": torch.ones(batch, prompt, dtype=torch.long),
        "completion_ids": completion_ids, "completion_mask": completion_mask, "tool_mask": tool_mask,
        "advantages": torch.tensor([1.0, -0.5]),
    }
    inputs["num_items_in_batch"] = (completion_mask * tool_mask).sum().float()
    return {k: v.to("cuda") for k, v in inputs.items()}


def loss_and_grads(trainer, model, inputs):
    import torch

    model.train()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    loss = trainer.compute_loss(model, inputs)
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
    return float(loss.detach()), grads, peak


def grad_diff(a, b) -> float:
    if a.keys() != b.keys():
        return float("inf")
    scale = max(float(g.abs().max()) for g in a.values()) or 1.0
    return max(float((a[k] - b[k]).abs().max()) for k in a) / scale


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tokens", type=int, default=1024, help="completion 长度（含观察 token）")
    ap.add_argument("--prompt", type=int, default=64)
    ap.add_argument("--accum", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--vocab", type=int, default=151936)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--model-path", help="真实模型探针：只跑 Liger 路径，报告峰值显存")
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit("需要 GPU：Liger 是 Triton 内核")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if args.model_path:
        return real_model_probe(args, tokenizer)
    inputs = make_inputs(args.vocab, args.prompt, args.tokens, args.seed)
    report, ok = {"tokens": args.tokens, "vocab": args.vocab, "checks": []}, True
    with tempfile.TemporaryDirectory() as out:
        for accum in args.accum:
            m_std_model = build_model(args.vocab, args.hidden, args.layers, args.seed)
            m_lig_model = build_model(args.vocab, args.hidden, args.layers, args.seed)
            std = build_trainer(m_std_model, tokenizer, liger=False, accum=accum, tokens=args.tokens, out=out)
            lig = build_trainer(m_lig_model, tokenizer, liger=True, accum=accum, tokens=args.tokens, out=out)
            l_std, g_std, m_std = loss_and_grads(std, m_std_model, inputs)
            l_lig, g_lig, m_lig = loss_and_grads(lig, m_lig_model, inputs)
            loss_rel = abs(l_std - l_lig) / max(abs(l_std), 1e-12)
            gdiff = grad_diff(g_std, g_lig)
            same = loss_rel <= args.rtol and gdiff <= args.rtol
            ok &= same and m_lig < m_std
            report["checks"].append({"accum": accum, "loss_standard": l_std, "loss_liger": l_lig,
                                     "loss_rel_diff": loss_rel, "grad_max_rel_diff": gdiff,
                                     "peak_mib_standard": m_std / 2**20, "peak_mib_liger": m_lig / 2**20,
                                     "match": same, "liger_lower_peak": m_lig < m_std})
        no_mask = {k: v for k, v in inputs.items() if k != "tool_mask"}
        no_mask["num_items_in_batch"] = no_mask["completion_mask"].sum().float()
        _, g_nomask_lig, _ = loss_and_grads(lig, m_lig_model, no_mask)
        _, g_nomask_std, _ = loss_and_grads(std, m_std_model, no_mask)
        mask_effect = grad_diff(g_lig, g_nomask_lig)
        mask_used = mask_effect > 1e-2
        nomask_match = grad_diff(g_nomask_std, g_nomask_lig) <= args.rtol
        ok &= mask_used and nomask_match
        report["tool_mask_grad_effect_liger"] = mask_effect
        report["tool_mask_changes_liger_grads"] = mask_used
        report["no_mask_paths_match"] = nomask_match
    report["passed"] = bool(ok)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
