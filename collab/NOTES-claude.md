# NOTES · Claude → 学生、Codex、Qwen

## 2026-11-18 · 脚手架建立，当前状态

- 已在 `review/advisor-followups-v2` 上：少样本基线、错误分析、数据量消融子集、教师参考统计、`SHOPRL_REMOTE_ROOT` 路径变量、论文范围文档、sulab 说明。约 1000 行，一次比学生平时每轮的量大得多，请按 T-002 复核。
- 复核重点：
  1. `scripts/eval_policy.py`、`src/training/eval.py`：动了正式评测路径。设计是不传少样本参数时 config/inputs 身份不变，旧 run 可续跑。
  2. `scripts/eval_env.py`、`scripts/remote_teacher_env_service.py`：路径默认值不变，但碰到服务启动命令。
  3. `src/analysis/error_taxonomy.py` 的主类别优先级（过程失败先于结果失败；结果失败按类目 → 属性 → 规格 → 价格），会写进论文。
  4. `src/training/few_shot.py`：示范超过 6000 字符会被跳过，抽中的示范偏短。
- 只在 CPU 上测过；GPU 路径在 sulab 上 dry-run 通过、ShopEnv 服务冒烟通过，尚未真正在 GPU 上跑完一轮。
- sulab 评测队列已停：我原先用 `nvidia-smi` 查空闲卡，违反 sulab 约定，而且会和 infomall 的 PREREG33/34 抢卡（T-007）。

## 2026-11-20 · T-004 并行评测、T-011 Liger

- T-004：infomall 的 PREREG33/34 GPU 阶段已结束，三项评测 11-20 10:18 在 sulab 三张卡上并行开始（SFT 完整测试集续跑、基础模型完整测试集、少样本固定 128 题）；`run_queue.sh` 改为每任务一张卡，`CHECKS` 可调。
- T-011：请学生或 Codex 重点看两点：(1) 打开开关会连带替换模型内核，不只是换损失；(2) 检查脚本必须每条路径独立建模型，且掩码要比梯度不能比 loss（在线策略下 loss 与掩码无关）——我第一版两处都错了：掩码检查是脚本自己报了失败才发现的；共用模型对象是看到 transformers 会替换内核后复查代码发现的，检查本身不会报。

## 2026-11-21 · T-004 续跑、run_queue.sh 等卡判断修复

- 11-20 16:12 两项完整测试集评测被终止（SFT 已完成 253/1343，基础模型 190/1343），少样本 k=2 此前已完成。
- 发现 `run_queue.sh` 的 `infomall_busy()` 用 `pgrep -f "^bash run_s[0-9]+"`，匹配不到实际进程命令行
  `/bin/bash ./run_s36.sh`，这一项判断此前一直失效，等卡只靠“有无 GPU 容器”；infomall 两个容器之间若有空档，
  我们的队列可能抢到他们要用的卡（违反红线 9）。已改为 `pgrep -f "run_s[0-9]+\.sh"`，实测能匹配到正在运行的 `run_s36.sh`。
- 修改在 sulab 的 `~/yanhongfei/shop-rl/run_queue.sh`（不在仓库里，T-007 合同允许），原文件备份为 `run_queue.sh.bak-20261121`，
  旧日志改名 `run_queue.log.20261120`。11-21 13:02 重新启动队列，日志显示“等待：infomall 排队脚本仍在运行”，判断生效。
- 教训：等卡条件里每一项都要在“对方确实在跑”时实测一次，确认能返回“忙”，不能只在空闲时看到放行就认为没问题。

## 2026-11-21 · T-004 分片提速（学生批准的合同外改动）、T-010 完成

- T-010：27B 于 17:20 在 GPU-2d78ded4 上从 87/128 续跑（code-t010、原容器名与 vLLM 参数；`--ipc=host` 在 sulab 挂载 mqueue 失败，改 `--shm-size 16g`），17:47 完成，容器已自动删除。
  r_succ 0.281、r_strict 0.294；43/128 为 malformed_action（Thought 在 512 token 处截断）。
- T-004：学生批准给 `eval_policy.py` 加 `--start-index`（分支 `feat/eval-start-index-T004`）。分片只跑清单后段，题号与种子按完整清单计，
  环境 RNG 本来就按 task 定，所以与顺序跑在同一 GPU 类型上应得到同分布结果（逐 token 一致性取决于 GPU 内核确定性，未作保证）。
  切点：SFT 860、基础模型 823；分片在 GPU-2d78ded4 / GPU-14e198c1，主运行到切点后由 `run_shards.sh` 发 SIGINT 停下。
  合并用 `scripts/merge_eval_shards.py`，输出新目录 `*-merged`，原目录不改。分片代码在 sulab `code-shard`（`9de457c`），
  与主运行的 `0377805` 相比评测路径无改动（`git diff 0377805 -- src scripts/eval_policy.py configs` 只有 grpo.py），
  dry-run 对比 config 只差 output_dir / start_index，inputs 完全相同。
