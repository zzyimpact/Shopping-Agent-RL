# PLAN · 唯一任务清单与决策记录

> 学生、Claude、Codex、Qwen 共享的**唯一任务事实源**。学生拍板任务、边界与优先级；agent 认领、更新状态、署名。
> 状态：`Backlog → In progress → Review → Done`。每条任务用 `T-<编号>`，交接与提交说明里引用它。
>
> 格式约束：看板每行恰好 5 列，行间不留空行，单元格里的 `|` 要转义成 `\|`；任务合同写在看板下方。

## 状态看板

| ID | 任务 | 状态 | 负责 → 复核 | 关联提交 / 备注 |
| --- | --- | --- | --- | --- |
| T-001 | 搭建协作脚手架（`collab/` + `tools/handoff.py`） | Review | Claude → 学生 | 移植自 infomall-homogenization；验证改为测试、冻结合同、记录只追加、产物、密钥、代码增量 |
| T-002 | 复核 `review/advisor-followups-v2` 的改动（少样本、错误分析、子集、教师参考、路径变量） | Backlog | 学生 / Codex | 约 1000 行，重点见 NOTES-claude 2026-11-18 |
| T-003 | 少样本基线 k=2，固定 128 题 | Backlog | Claude | sulab；等卡规则见 T-007 |
| T-004 | E0、E1 完整测试集（1343 题） | Backlog | Claude | sulab 或 AutoDL；各约 10–20 小时 |
| T-005 | 数据量消融：25% / 50% 子集 SFT + 固定 128 题评测 | Backlog | 学生（触发训练）→ Claude（评测） | AutoDL 96 GB；子集用 `scripts/make_sft_subsets.py` |
| T-006 | 教师参考上限 | Backlog | Claude | 需要 Mac 上完整的采集目录（`state.sqlite` + `attempts/`） |
| T-007 | sulab 评测队列改为合规的等卡方式 | In progress | Claude | 不调 `nvidia-smi`、按 UUID、给 infomall 的 PREREG33/34 让路 |
| T-008 | GRPO P0 性能观测（未提交的 instrumentation） | In progress | 学生 | AutoDL `code/` 工作区，分支 `p0/grpo-throughput-instrumentation` |
| T-009 | 与导师确认 GRPO 决策日期与降级档位 | Backlog | 学生 | 见 `docs/THESIS_SCOPE_AND_PLAN.md` 第 4 节 |

## 任务合同

### T-003 少样本基线

```text
Goal:       基础模型 + 2 条训练集示范，在固定 128 题上按正式评测合同跑一次。
Allowed:    在 sulab 运行 scripts/eval_policy.py（--few-shot-data/--few-shot-k 2）；写结果文档。
Must reuse: configs/training/eval_formal.yaml、固定 128 题清单、冻结的 train.jsonl。
Forbidden:  改评测代码或生成参数；在他人排队任务需要的卡上运行。
Expected:   runs/sulab-fewshot2-128-single_persona-seed1/ 与 analyze_errors.py 报告。
Acceptance: summary.json complete=true；run_manifest 里 few_shot_task_ids 与 dry-run 一致。
```

### T-007 sulab 等卡方式

```text
Goal:       评测队列只在“无他人 GPU 任务排队、且某张卡空闲”时启动，按 UUID 绑卡。
Allowed:    修改 sulab 上的 ~/yanhongfei/shop-rl/run_queue.sh。
Forbidden:  调用 nvidia-smi；使用 --gpus all；动别人的进程或容器。
Acceptance: 学生确认等待条件；队列日志能看出等待原因。
```

## 待拍板

- `review/advisor-followups-v2` 是否合入 `main`（依赖 T-002）。
- E0/E1 完整测试集放在 sulab（省钱，但要等卡）还是 AutoDL（快，按小时计费）。
- AutoDL 上 sulab 的公钥何时删除。

## Decision Log

- 2026-11-18 · 毕业论文范围以开题审核表为准：single_persona，E0/E1 必做，GRPO 视条件而定（学生确认）；见 `docs/THESIS_SCOPE_AND_PLAN.md`。
- 2026-11-18 · sulab 只跑评测类任务；训练（SFT 消融、GRPO）留在 AutoDL 96 GB 卡上，不写多卡并行。
- 2026-11-18 · 模型用 sulab 共享缓存里的 Qwen3-8B（快照 `b968826d`），三个元数据文件哈希与项目锁定值一致。
