# sulab 运行脚本

sulab（4 × RTX 4090 D，与他人共用）上评测用的脚本，部署在 `~/yanhongfei/shop-rl/`，从那里运行。
仓库里的是存档与修改的源头：改动先在这里提交，再复制到 sulab；**正在运行的脚本不要覆盖**（bash 边读边执行）。

| 脚本 | 用途 |
|---|---|
| `shoprl_env.sh` | 公共环境变量（路径、conda Python、模型与 adapter） |
| `run_queue.sh` | T-004/T-007 评测队列：等 infomall 结束、无 GPU 容器、整卡空闲后按 UUID 绑卡并行跑 |
| `run_shards.sh` | T-004 分片：在空卡上用 `--start-index` 跑后段题，主运行到切点后 SIGINT 停下 |
| `t010_cleanup.sh` | T-010 评测结束后删除 vLLM 容器 |
| `run_27b_diagnostic.sh` | T-010 诊断：27B 放宽 max_new_tokens=1024，等卡、起 vLLM、跑完删容器 |
| `merge_when_done.sh` | T-004：主运行停在切点、分片完成后，用 `code-merge` 检出的合并脚本自动合并；只等待，不启停评测 |
| `run_grpo_direct.sh` | T-014：老师授权（2 卡训练、2 卡评测，先 Direct）后，等 27B 诊断占好卡、另一张卡空出 ≥ 45 GiB 时单卡启动 Direct 路线（`code-grpo`@7ebcdc6）；只启动一次，不重试，不启动 SFT-init |

约定（collab/README.md 红线 9）：不调用 `nvidia-smi`，用 `torch.cuda.mem_get_info` 查剩余显存；按 GPU UUID 绑卡；不抢他人排队任务的卡。
