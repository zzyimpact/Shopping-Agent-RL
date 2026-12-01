import os, sys
from transformers import AutoTokenizer
from training.sft_data import tokenize_with_assistant_mask
from training.policy import QwenPolicy, GenerationConfig
tok = AutoTokenizer.from_pretrained(os.environ["QWEN_TOKENIZER_PATH"], local_files_only=True)
msgs = [{"role":"system","content":"SYS"},{"role":"user","content":"OBS1"},
        {"role":"assistant","content":"Thought: a\nAction: search[x]"},{"role":"user","content":"OBS2"}]
# (a) SFT: 训练序列（以最后 assistant EOS 结尾），取第二段 + 生成目标
sft = tokenize_with_assistant_mask(tok, msgs + [{"role":"assistant","content":"Thought: b\nAction: click[y]"},{"role":"user","content":"OBS3"}])
print("=== SFT training text ===")
print(repr(tok.decode(sft["input_ids"])))
# (b) eval: 第 2 回合的生成输入（text-only 全量重渲染）
ev = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
print("=== EVAL turn-2 prompt ===")
print(repr(ev))
# (c) GRPO: append-only token 流（第 1 回合采样文本 + EOS，然后插入观察）
pol = QwenPolicy(model=object(), tokenizer=tok)
cfg = GenerationConfig(do_sample=True)
p = pol.prompt_token_ids(msgs[:2], cfg)
gen = tok("Thought: a\nAction: search[x]", add_special_tokens=False)["input_ids"] + [tok.convert_tokens_to_ids("<|im_end|>")]
obs = pol.observation_token_ids("OBS2", previous_token=gen[-1], sampling=cfg)
print("=== GRPO turn-2 conditioning ===")
print(repr(tok.decode(p+gen+obs)))
print("eval==grpo:", tok.decode(p+gen+obs)==ev)
