# 协作脚手架 · 学生 ⇄ Claude ⇄ Codex ⇄ Qwen

几个 AI 不能靠“记忆”协作，只能靠**共享事实源**交接。这个目录就是那层事实源：谁都能读、谁都能写、
每一轮都留下书面痕迹。移植自 `GMyhf/infomall-homogenization/collab`，按本项目（训练与评测系统，
不是论文稿）改写；任务格式与汇报格式沿用 `WORKFLOW.md` §18–19，决策边界沿用 §2。

## 角色

| 角色 | 主要职责 | 不做什么 |
| --- | --- | --- |
| **学生**（拍板） | 定任务与边界、逐轮审 prompt 与回复、决定实验与优先级、**亲自触发** GPU 训练与付费 API | — |
| **Claude**（实现 / 运行） | 按任务合同实现、写测试；在 sulab 准备与运行评测、做分析、写结果文档 | 不越出任务的 Allowed 范围；不改冻结合同；不替学生启动正式 SFT/GRPO 或付费采集 |
| **Codex**（审查 / 红队） | 审代码与判定逻辑，对照任务合同查越界与防御性堆砌；写会失败的测试；核对文档数字的出处 | 不直接改实验结论和文档里的结果数字 |
| **Qwen**（Qoder，第二实现 / 复核） | 学生指定的小任务实现；对 Claude 的改动做第二视角复核 | 同 Claude 的禁止项；改动由 Claude 或 Codex 复核 |

谁实现、谁复核由学生在 PLAN 里写定；**实现方和复核方不能是同一个**。

## 文件职责

| 文件 | 作用 | 谁写 |
| --- | --- | --- |
| `PLAN.md` | 唯一任务清单 + 任务合同 + 决策记录 | 学生拍板；agent 更新状态 |
| `HANDOFF.md` | 交接日志：每次“我做完了，轮到你”追加一条 | 交接方 |
| `NOTES-claude.md` / `NOTES-codex.md` / `NOTES-qwen.md` | 各自留给其他方的话 | 只有本人 |
| `review-input.md` | 脚本生成的 review 包（**不入库**） | `tools/handoff.py` |

> git 是最硬的桥梁，`tools/handoff.py --verify` 是最硬的仲裁。文档负责“为什么”和“接下来”；
> 结果数字只认各 run 的 `eval/summary.json`、`run_manifest.json` 等产物。

## 一轮标准循环

```
1. 学生：在 PLAN.md 加一条任务（T-<编号>），按任务合同写清 Goal / Allowed / Forbidden / Acceptance，指定实现方与复核方
2. 实现方：认领（状态 In progress，署名）→ 做 → python3 tools/handoff.py --verify → 小步提交
   → 写自己的 NOTES → 在 HANDOFF.md 按汇报格式追加一条 → python3 tools/handoff.py --from <我> --to <对方>
3. 学生：审 HANDOFF 与 review 包，把 collab/review-input.md 交给复核方（或让对方直接读仓库）
4. 复核方：意见写进自己的 NOTES；能直接修的小问题就修 + 提交 + --verify → 在 HANDOFF.md 交回
5. 双方无异议、验证通过、学生认可 → PLAN.md 标 Done；有决策就写进 Decision Log
```

## 硬约束

- 开工前在 `PLAN.md` 认领并署名；**不要两个 agent 同时改同一文件的同一段**。
- 一个任务只做合同里写的事。发现合同外的问题，写进 NOTES 或 PLAN 的“待拍板”，不顺手改。
- 小步提交，提交说明沿用项目现有风格，写明任务号。
- **交回时附一次真正跑完的 `--verify` 输出**，不接受“我觉得没问题”。
- 交付后回来销账：把它回答掉的“待拍板”逐条改成带出处的已决记录，不删原问题。

## 本项目红线（审查时必查）

1. **冻结合同**：`DESIGN.md` 的 `[FROZEN]`、固定 128 题哈希、数据集与模型哈希、正式评测生成参数、种子与 RNG 策略、
   画像脱敏版本，改动必须由学生拍板（`--verify --ack-frozen T-编号`）。
2. **训练/测试隔离**：TEST 任务不得进入 SFT 数据、少样本示范或任何训练输入；评分专用字段不得进入模型可见消息。
3. **实验记录只追加**：`experiments/deviations.md` 只追加；`experiments/datasets/*.json` 不改，改数据就新建版本。
4. **续跑身份不变**：新增参数不传时，旧 run 的 config / inputs 身份不变，`--resume` 照常可用。
5. **最小改动**：优先复用；不写层层 try/except、重复校验和为假想场景准备的分支。`--verify` 报告非测试代码净增行数和新增宽泛 except。
6. **昂贵操作由学生触发**：agent 只准备命令；正式 SFT/GRPO、付费教师采集、删除 checkpoint 都要学生亲自执行或明确授权。
7. **不入库**：数据、checkpoint、run 目录、sqlite、模型权重不进 git（`--verify` 检查）。
8. **密钥**：API key、服务器口令只从文件或环境读，不打印、不写日志、不入库（`--verify` 扫描）。
9. **sulab**：与他人共用。不调用 `nvidia-smi`（查空闲用 `torch.cuda.mem_get_info`），按 GPU UUID 指定卡；
   模型用共享缓存 `~/.cache/huggingface/hub`；环境用 conda（`uv` 被禁用）；不抢正在排队的他人任务所需的卡。

## 生成 review 包

```bash
python3 tools/handoff.py --from claude --to codex --base origin/main
python3 tools/handoff.py --from qwen --to claude --range HEAD~1..HEAD --verify
python3 tools/handoff.py --verify                          # 只跑验证
python3 tools/handoff.py --verify --python <训练环境的 python>   # 用装了 torch 的环境跑全部测试
```

生成 `collab/review-input.md`：提交与改动摘要、文档里增删的数字、交接方 NOTES 的最近一节、PLAN 里未完成的任务、
本项目检查清单、验证结果和 diff。
