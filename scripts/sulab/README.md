# sulab 运行脚本

sulab（4 × RTX 4090 D，与他人共用）上评测与训练用的脚本，部署在 `~/yanhongfei/shop-rl/`，从那里运行。
仓库里的是存档与修改的源头：改动先在这里提交，再复制到 sulab；**正在运行的脚本不要覆盖**（bash 边读边执行）。

| 脚本 | 用途 |
|---|---|
| `shoprl_env.sh` | 公共环境变量（路径、conda Python、模型与 adapter） |
| `run_queue.sh` | T-004/T-007 评测队列：等 infomall 结束、无 GPU 容器、整卡空闲后按 UUID 绑卡并行跑 |
| `run_shards.sh` | T-004 分片：在空卡上用 `--start-index` 跑后段题，主运行到切点后 SIGINT 停下 |
| `t010_cleanup.sh` | T-010 评测结束后删除 vLLM 容器 |
| `run_27b_diagnostic.sh` | T-010 诊断：27B 放宽 max_new_tokens=1024，等卡、起 vLLM、跑完删容器 |
| `merge_when_done.sh` | T-004：主运行停在切点、分片完成后，用 `code-merge` 检出的合并脚本自动合并；只等待，不启停评测 |
| `run_grpo.sh` | T-014：老师授权（2 卡训练、2 卡评测，先 Direct）。等 27B 诊断占好卡后，依次在空出 ≥ 45 GiB 的卡上单卡启动 Direct、SFT-init（`code-grpo` 固定提交，`COMMIT=` 指定）；每条只启动一次，不重试 |
| `resume_evals.sh` | T-004：TEST 服务崩溃后，在 2 张评测卡上每卡一个模型，依次续跑主运行与分片（不会在切点停主运行，需手动停），完成后合并 |
| `grpo_watchdog.sh` | T-014：每分钟检查两条 GRPO；因 TRAIN 服务故障退出时重启服务，在原卡从最近的完整 checkpoint 续跑（没有就改名保留后从头跑），每路线最多 3 次；其他原因不续跑；checkpoint-10 写完后停下，从 checkpoint-10 加 `--save-steps 2` 续跑 |
| `run_grpo_midevals.sh` | T-014 中途观察：GRPO 中间 checkpoint（SFT-init 26、Direct 14）在固定 128 题上各评一次，每卡一个，参数同 E0/E1；只看趋势，不挑 checkpoint |
| `run_fulltest_queue.sh` | 完整测试集队列（方案 B，学生 2026-11-23）：SFT-50/SFT-25 与两条 GRPO 最终模型各在自己的卡上评 1343 题（参数同 E0/E1）；有卡空出时把剩余最多的评测对半拆出分片；TEST 服务故障时重启并续跑（每段最多 6 次）；各段完成后合并 |
| `run_sft_ablation.sh` | T-005 数据量消融：每卡一个子集（frac050、frac025），等卡空出后用 `code-sft`（`COMMIT=` 指定）单卡训练，参数同 E1，完成后用 `code-sulab` 评固定 128 题；不重试 |
| [`phase2_v22_fulltest/`](phase2_v22_fulltest/README.md) | Phase II Harness V2.2 的 TEST-1343 全量评测（A4d-Step31 / E1 / E0）：服务、评测、停片、合并、自检脚本与进度、续跑步骤 |

约定（collab/README.md 红线 9）：不调用 `nvidia-smi`，用 `torch.cuda.mem_get_info` 查剩余显存；按 GPU UUID 绑卡；不抢他人排队任务的卡。
