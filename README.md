# Shopping Agent RL

基于 [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) 的 Qwen3-8B 购物智能体 post-training 项目，覆盖 teacher trajectory collection、成功轨迹筛选、SFT、真实多步 online GRPO 和 held-out evaluation。当前只推进 `single_persona` 场景；`single` 场景暂缓。

**2026-12-01 老师 Agent 接收入口**　[Phase I 最终资产与续评说明](collab/PHASE1_FINAL_HANDOFF.md) · [新旧 Release 附件索引](collab/PHASE1_RELEASE_ASSETS.tsv)

## 当前状态（2026-11-28）

- Teacher 数据已冻结：`single_persona_budgeted_v1`，共 **2659** 条 SFT 样本。
- Qwen3-8B Base、正式 SFT、SFT-init GRPO 已完成同一批 **1343 道 TEST 题**的正式评测。
- Direct GRPO 已在同一个 run 中完成 **50/50 optimizer updates**，并导出 final adapter 与完整 checkpoint-50。
- Direct GRPO 的正式 full-test 尚未完成：现有 **506/1343** 个连续有效结果，`summary.complete=false`。远程评测已按计划在 2026-11-28 23:45 停止，下一恢复点为 `manifest_index=506`、`episode_seed=507`、`task_id=941032515498`。
- 训练权重、checkpoint、训练记录及最新 506 题评测产物均已取回本机并校验；原 Ascend 服务器不再需要保留。

**Direct GRPO 的 506 题指标只是部分进度，不是最终 full-test 结果，也不能据此断言其优于或劣于其他模型。**

## 已完成的正式 full-test 结果

以下结果均使用相同的 TEST manifest、逐题随机种子调度、evaluator、strict reward 和生成合同；百分比为 `100 × metric`。

| 模型 | 完成题数 | Rloose | Rstrict | Rsucc | Rfinish | Rcategory | Rattribute | Roption | Rprice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1343 | 25.23 | 11.70 | 10.28 | 40.28 | 39.91 | 26.27 | 12.50 | 37.23 |
| SFT | 1343 | 53.71 | 31.52 | 27.10 | 77.44 | 76.43 | 56.44 | 33.87 | 71.11 |
| SFT-init GRPO | 1343 | 54.50 | 33.08 | 28.22 | 76.62 | 75.99 | 57.16 | 35.01 | 71.26 |

这些都是单 seed 结果，不构成训练稳定性的证明。SFT-init GRPO 相对 SFT 的 Rsucc 差异在此前配对分析中不显著，详见 `experiments/results/t014_grpo_fulltest/`。

## Direct GRPO 当前部分结果

Direct GRPO 的 506 题部分 summary 为：

| 完成题数 | complete | Rloose | Rstrict | Rsucc | Rfinish | Rcategory | Rattribute | Roption | Rprice |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 506 | false | 26.82 | 12.68 | 11.07 | 42.89 | 41.80 | 28.89 | 13.57 | 39.33 |

人工停止产生了一条 `KeyboardInterrupt` 记录，`infrastructure_errors=0`；被中断的当前题没有计为模型失败。剩余 **837** 题必须沿用原评测合同完成后，才能生成最终八项指标及模型对照。

## Direct GRPO 训练与恢复血统

正式 run：

```text
project-grpo-g8k8-u50-v1-direct-single_persona-seed1
```

核心配置为 Base 初始化、G=8、K=8、50 updates、strict reward、组内归一化、beta=0、LR=1e-6、LoRA rank=8、训练采样温度 1.0、每次最多生成 512 tokens、32K context。

- 前 42 次 updates 在 NVIDIA 环境完成；第 43–44 次在既有 NVIDIA 续训环境完成。
- 第 45–50 次在 Ascend 910B4 上从完整 checkpoint-44 继续，恢复 optimizer、scheduler、trainer、task schedule 和 RNG 状态，不是 warm start。
- Ascend 续训采用 `liger-eager + SDPA` 及主存 saved-tensor offload；设备、随机流和 kernel 差异已记录，不能声称与 CUDA 逐 bit 一致。
- 第 45–50 个 checkpoint 均按 `save_steps=1` 保存完整恢复状态；Ascend 上六步实际耗时约 12 小时 07 分。
- Final adapter SHA-256：`52027b0d13c0c63703ab58c4abdf0375aecfcd0b1ae074a788fa204ff6ba27b0`。

Ascend 适配代码保留在 `ascend/direct-grpo-44` 分支（`dd1d8f38dd6bcfcefb5a5355ded24af5fb5362b2`），没有覆盖 main 上尚未合并的适配工作。

## 正式评测合同

`configs/training/eval_formal.yaml` 固定非思考采样、temperature=0.7、top_p=0.8、top_k=20、max_new_tokens=512、context=32768、最多 30 个 action steps、seed=1 和 strict reward。续评必须复用相同 manifest、逐题 seed、action/observation contract 和指标计算方式；不得为缩短运行时间改变采样预算或评测语义。

## 产物与交接

- `collab/HANDOFF.md`：最新执行记录、验证结果和后续接手方式。
- `collab/PLAN.md`：任务状态与决策记录。
- `experiments/deviations.md`：数据集、训练、设备和运行偏差。
- `experiments/results/`：已完成实验的正式报告。
- `scripts/train_grpo.py`、`scripts/eval_policy.py`：正式训练与评测入口。
- `configs/training/`：训练及评测配置。

本机最终交接根目录为 `/Users/zzy/Desktop/Coding/shop-rl/direct-grpo-ascend-20261126/`，其中 `HANDOFF.json` 记录 final adapter、checkpoint-50、506 题完整前缀、校验和和下一题位置。模型权重、checkpoint 和逐题运行数据不提交到 Git。

项目原始设计与长期目标见 [DESIGN.md](DESIGN.md)，执行边界见 [WORKFLOW.md](WORKFLOW.md)，毕业论文范围见 [docs/THESIS_SCOPE_AND_PLAN.md](docs/THESIS_SCOPE_AND_PLAN.md)。
