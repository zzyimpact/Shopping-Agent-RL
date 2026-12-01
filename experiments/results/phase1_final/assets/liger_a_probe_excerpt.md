# Liger A：真实 8B 32500-token 最坏情况显存探针（摘录）

学生补取清单中“Liger A 32500-token 探针原始 console”一项。sulab 上没有该输出的文件：探针在 `/tmp` 下运行，输出经 `grep | tail` 只打印到终端。唯一留存是老师侧 yb 上的 Claude 会话记录。这里只摘录该次调用的命令与完整终端输出，不交付整份会话记录。

## 来源

| 项 | 值 |
|---|---|
| 会话记录 | yb `~/.claude/projects/-data-ubuntu-hongfei-1-Shopping-Agent-RL/fcc649ca-dc50-422c-8dc9-ed4f374c99fb.jsonl`，第 1810 行为调用，第 1811 行为结果 |
| 时间 | 调用 2026-11-20T03:04:51Z，结果 2026-11-20T03:05:46Z（UTC） |
| 设备 | sulab RTX 4090 D，GPU-14e198c1（运行前空闲 47.1 GiB） |
| 脚本 | `scripts/check_liger_grpo.py`。运行时用的是本机工作树版本（scp 到 sulab）；该版本之后在 `7ee5d65`（2026-11-20 04:16Z）提交，提交前可能还有改动，**未逐字核对** |
| 后续记录 | `7ee5d65` “Add real-model Liger memory probe and record sulab admission (T-011)” |

## 命令

```bash
scp -q scripts/check_liger_grpo.py sulab:yanhongfei/shop-rl/check_liger_grpo.py && \
timeout 900 ssh -o BatchMode=yes sulab 'source ~/yanhongfei/shop-rl/shoprl_env.sh; G=GPU-14e198c1-8b10-57cc-af5c-81246f88a3e5;
  CUDA_VISIBLE_DEVICES=$G $PY -c "import torch;print(\"卡4 空闲\",round(torch.cuda.mem_get_info(0)[0]/2**30,1),\"GiB\")";
  cd /tmp; CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True timeout 850 \
  $PY ~/yanhongfei/shop-rl/check_liger_grpo.py --tokenizer $MODEL --model-path $MODEL --prompt 1500 --tokens 31000 2>&1 \
  | grep -vE "Warning|warn\(|^\s*$|Backend impl|Loading checkpoint" | tail -25'
```

## 终端输出（原样）

```text
卡4 空闲 47.1 GiB
{
  "mode": "real_model_probe",
  "model_path": "/home/sulabuser/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218",
  "prompt_tokens": 1500,
  "completion_tokens": 31000,
  "total_tokens": 32500,
  "weights_gib": 15.29,
  "card_total_gib": 47.42,
  "loss": -1.0,
  "oom": false,
  "peak_allocated_gib": 30.46,
  "peak_reserved_gib": 30.75,
  "passed": true
}
```

## 局限

- 输出被 `grep -v` 过滤、`tail -25` 截断，过滤掉的 warning 行无法恢复。
- 未保存逐步日志或 profiler 数据。脚本版本只能确定在 `13a103d` 与 `7ee5d65` 之间。
