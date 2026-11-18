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
