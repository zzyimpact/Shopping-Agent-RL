# Phase I 最终资产交接 · 2026-12-01

**老师 Agent 从这里接手。** `single_persona` 的两条 GRPO 训练均已完成 50/50 updates。Direct 直接使用 final adapter 续评。11 月 25 日停机文档中从 checkpoint-42 续训的指令已过期。最新交接共 13 个附件，277,762,750 字节；五个旧 Release 的 60 个附件沿用原址。[本次 Release](https://github.com/zzyimpact/Shopping-Agent-RL/releases/tag/phase1-final-audit-handoff-v1) · [全部 73 个附件的索引](PHASE1_RELEASE_ASSETS.tsv)

## 剩余工作

以下区间均为完整 TEST 清单的零基下标，右端不含。按逐题记录核对了区间与数量。

| 实验 | 已有产物 | 接手位置 |
| --- | --- | --- |
| Base、正式 SFT、SFT-init GRPO | 各 1343/1343，均有逐题结果 | 前两项在 T-004，后者在 T-014；成品取 `-merged`，原始分片亦保留 |
| Direct GRPO | [0,506)，剩 837 题 | 下一题 index 506、seed 507、task_id `941032515498` |
| SFT-25% | 665 条训练、fixed-128 完成；full-test 893/1343 | 已有 [0,863)、[1090,1120)；补 [863,1090)、[1120,1343)，合计 450 题 |
| SFT-50% | 1330 条训练、fixed-128 完成；full-test 1164/1343 | 补 [1164,1343)，共 179 题 |
| 辅助实验 | Few-shot、27B fixed-128、27B 1024-token 诊断及历史准入已归档 | 各自合同与原始运行见下表 |

## Direct 续评入口

在新的接收目录执行下载。私有仓库需要接收者自己的读取权限。以下仅取评测启动所需的两个包。其余附件可按 TSV 的 tag 和原名用同一个 `gh release download -p` 命令获取；所有 tar 包均可独立解压。

```bash
repo=zzyimpact/Shopping-Agent-RL
tag=phase1-final-audit-handoff-v1
gh release download "$tag" -R "$repo" -p direct-grpo-final-adapter.tar.gz \
  -p direct-grpo-fulltest-partial-and-ascend-logs.tar.gz -p SHA256SUMS
awk '$2=="direct-grpo-final-adapter.tar.gz" || $2=="direct-grpo-fulltest-partial-and-ascend-logs.tar.gz"' SHA256SUMS | sha256sum -c -
tar -xzf direct-grpo-final-adapter.tar.gz
tar -xzf direct-grpo-fulltest-partial-and-ascend-logs.tar.gz
sha256sum training/final/adapter_model.safetensors
```

- adapter 权重 SHA-256 为 `52027b0d13c0c63703ab58c4abdf0375aecfcd0b1ae074a788fa204ff6ba27b0`。Qwen/Qwen3-8B revision 为 `b968826d9c46dd6066d109eabc6255188de91218`。模型元信息指纹在 `fulltest/run_manifest.json` 的 `identity.inputs`，五个公开权重分片的哈希在迁移包 `ascend-migration/model-assets/weights.sha256`。
- 快照根目录为 `remote-final-20261128-2345/`。使用 `manifests/test_single_persona.json`（1343 个唯一 ID，SHA-256 `610997d5cf8fadf611caf14fc8155a60d7ccbaae6391520d69b388f8270d3b09`）、`configs/eval_formal.yaml` 和 `fulltest/config.json`。采样为非思考模式，temperature 0.7、top_p 0.8、top_k 20、min_p 0、512 新 tokens、32768 上下文、最多 30 actions、strict reward。每题 seed = 1 + manifest_index。
- `fulltest/eval/` 有 506 条已完成 episodes（动作、终局、逐题指标）、6080 条逐轮 responses（raw_text、token_ids 等）、一条人工停止 error 和 `complete=false` 的 summary。原 TEST 服务日志、evaluator 控制台、停止事件在 `logs/`。未落盘的中断题从头执行。
- 原 evaluator 为 `ascend/direct-grpo-44@dd1d8f38dd6bcfcefb5a5355ded24af5fb5362b2`。该版本在未设置 `SHOPRL_DEVICE=npu` 时走 CUDA，并要求每个进程只看见一张卡。sulab 可沿用 `scripts/sulab/shoprl_env.sh` 的模型和 TEST 服务设置。换后端或目录时保留原快照，使用完整清单、新输出目录和 `--start-index 506`。新分片可以先加 `--dry-run` 验证输入。原位 `--resume` 会比对原 commit、config、输入和路径，只适用于身份匹配的工作副本。
- NVIDIA 新分片的参数骨架如下。变量分别指向接收根目录、sulab 已有 Base 目录、新的可写分片目录。在上面的原 evaluator checkout 中运行并沿用训练环境解释器。启动前确认 TEST health 的 split、环境指纹和任务级 RNG。保留新后端的代码、环境、逐题 seed 与指纹。现有 merge 工具对跨路径身份有校验，由接手方验收合并合同后才发布 1343 题总结果。

```bash
python scripts/eval_policy.py --config configs/training/eval_formal.yaml \
  --scenario single_persona --model-path "$BASE" --adapter "$RECEIVED/training/final" \
  --manifest "$RECEIVED/remote-final-20261128-2345/manifests/test_single_persona.json" \
  --endpoint http://127.0.0.1:5200 --seed 1 --reward strict \
  --start-index 506 --output-dir "$NEW_SHARD"
```

## 原始数据和血统

**Teacher。** `teacher-raw-collection.tar.gz` 保留 `data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151/` 的完整逻辑目录，包括空的 `logs/`。原 WAL 为零字节，独立快照保留原数据库字节，略去运行时 WAL/SHM。`PRAGMA integrity_check` 返回 `ok`。已双向对齐数据库和目录中的 5997 个 attempt 路径及 2673 个 accepted 路径。原 summary 记载 Pass A 覆盖 3000/3000、4051 次 genuine attempts、1241 retries、26905 次 API 调用，以及输入/输出 token 数。attempt 文件还覆盖基础设施中断、provider 配置错误、非成功终局及筛选拒绝等状态。冻结 manifest 记载 B/C 未执行、预算用尽。旧 Release 中找到成功样本的筛选清单，未找到该完整原始目录；此前每台机器具体获得过多少 Teacher 原始文件无法从 Release 反推。

Teacher 已存字段含逐尝试模型配置、可见回复、messages、动作、raw/policy observations、奖励、终止、重试和 API 诊断；中断尝试以实际落盘字段为准。采集起始代码为 `131e10e429030e21414b201243f8efecce073b3a`，运行 manifest 保存 system prompt、策略及环境哈希。原模型与请求语义以各 attempt 为准。提示词入口见 `src/rollout/upstream_prompt.py`、环境包的 `single_eval/configs/persona/` 及 `configs/teacher/formal_collection_p3b_v1_1.yaml`。

**冻结数据。** `teacher-frozen-and-selection.tar.gz` 包含原 `train.jsonl`、manifest、selection_manifest、stats、token_length_stats 和两份 persona 任务清单。2659 行的文件哈希与冻结记录一致，为 `e61bb4515d07da9a1c589454b9bfeefd31c57ed306675ac809998c1040e6646c`。冻结 manifest 列出的 2673 个源文件哈希已逐个匹配原 accepted。14 个最终排除样本的原文仍在 accepted，筛选依据见冻结记录与 `scripts/freeze_sft_dataset.py`。子集运行使用 T-005 输入包中原始的两份 selection_manifest，结合 accepted 可定位每条样本。

**Direct 训练。** 正式 run 为 `project-grpo-g8k8-u50-v1-direct-single_persona-seed1`。sulab NVIDIA 完成 1–42，RTX-4 NVIDIA 完成 43–44，Ascend 910B4 完成 45–50。训练初始 commit `20e5c4a`，NVIDIA 续训 `2e2d75c`，Ascend `dd1d8f3`。RTX-4 的 checkpoint-44 已按迁移时的逐文件哈希核对；checkpoint-50 有 optimizer、scheduler、trainer_state、RNG、training_args、adapter 与 tokenizer，final 权重和 checkpoint 权重哈希一致。

最终快照的 `run/metrics.jsonl` 保留从头至尾的追加记录，包含 RTX-4 metrics 的完整字节前缀。可查 task_ids、schedule_indices、聚合 reward、组内标准差统计、吞吐、loss、grad_norm、resume。400 组调度位于迁移包 `ascend-migration/task-manifests/schedule.json`，项目 JSON 指纹 `5678365c184055673da4c2dcbb42bf26c3d5ae2de98ee4eaa4004918ead7b16f`。运行现场记录包含首次 Ascend 第 45 步完成但未落盘、第 46 步采样时 JVM 崩溃、从 44 重算、改为每步保存及 Java 解释执行。NPU 使用重新初始化的设备 RNG（seed 45）、SDPA、liger-eager 和保留 dtype 的主存 offload。原始追加事件保留所有尝试；最终有效步数取 trainer_state 的 50。部署脚本、异常现场和包版本在两个补充包内。

**环境。** `shopsimulator-replay-inputs.tar.gz` 提供补丁版上游程序及 TRAIN/TEST × single/single_persona 四份服务清单。原始 task/persona 可用清单的 `source_index` 与上游原始数据关联。source fingerprint 为 `2c8373d721766f0c1c5c98292bc59bbea2f6bbaef139eb20ac00fb09fd5ef67b`。原始 gzip 与 TEST 元数据的 SHA-256 `f51c33217061479f9c95a1068621fcd38e4883ae3d2f6a1627037bea934f2125` 一致；已另核对上游 Git blob 与本机字节。sulab 既有 runtime catalog、23421 文档的 Lucene 索引可按包内 `external-files.sha256` 检查；重建入口 `scripts/build_catalog_fine_index.py` 和迁移 HANDOFF 亦在。详细上游版本与数值偏差见 `experiments/deviations.md`。[固定版本的原始数据](https://github.com/ShopAgent-Team/ShopSimulator/blob/51bb26012cee31aea7ac26177c5ffe807026ac07/shop_env/data/fine_items_eval_train_all.json.gz)

## 其他实验与资产分类

| 所在位置 | 内容与入口 |
| --- | --- |
| GitHub 已有 | `t004-full-test-v1` 收录 Base/SFT full-test、分片和 merged、TEST 清单、SFT final adapter、服务日志。 |
| GitHub 已有 | `t005-t014-fixed128-v1` 收录正式 SFT 及两个子集训练、Base/SFT/子集/Few-shot 和两条 GRPO 中途 fixed-128、输入和操作脚本。 |
| GitHub 已有 | `t010-27b-reference-v1` 收录 27B 参考、独立 1024-token 诊断及 ops。`records-admission-early-evals-v1` 收录早期失败/作废评测、SFT/GRPO 显存准入、Liger B、checkpoint/resume 证据。 |
| GitHub 已有 | `t014-grpo-fulltest-handoff-v1` 收录 Direct 至 42、SFT-init 至 50 和完整 TEST、SFT-25/50 部分 TEST、队列和服务日志。SFT-25 取 `sulab-sft025-full-single_persona-seed1` 与 `-from1090`，SFT-50 取 `sulab-sft050-full-single_persona-seed1`。目录内用 `run/eval/`，保留各自分片起点。 |
| 本机已有并新增上传 | 本次 11 个独立 tar 包、逐文件来源索引与 SHA256SUMS。历史 Teacher 诊断、未提交的 T-004 分析草稿和生成脚本（原工作树 `3070dcd`）、早期 CPU/真实 rollout 预检分别保留。Mac MPS 工作树的差异与归档的 `mps-adaptation.patch` 哈希相同；两次中断、0 题完成。MLX 只有调研记录。P0 instrumentation 的原提交 `2b503381e53b55a58e80b30ab882f7fcbf6a76e1` 在独立分支 `p0/grpo-throughput-instrumentation`。 |
| 本机保留，未另上传 | 已被最终逐行文件覆盖的早期镜像、公开 Base、安装包、虚拟环境等。历史 `data/teacher_raw/single/formal-*` 是另一场景的两次正式采集，本轮仅转移与 persona 工作有关的早期跨场景诊断。 |

[历史归档、文件清单和未打包大件记录](../experiments/archive/INDEX.md) · [各实验已有报告和错误分析](../experiments/results) · [新旧附件名称、来源、大小、SHA-256、解包入口和完整范围](PHASE1_RELEASE_ASSETS.tsv)

## 补取清单及审计限制

| 资产 / 最后已知位置 | 对剩余评测的影响 | 审计影响及是否开机 |
| --- | --- | --- |
| AutoDL 的 T-008 P0 性能原始运行。历史根目录为 `/root/autodl-tmp/shop-rl-eval/runs/`，已知 run `p0-grpo-persona-20261004-161129/{cuda,off,wall}`；含 metrics、控制台、OOM 与保存点。 | 无 | 研究 P0 GPU 原始 profile 时需要从 RTX-4 或另一备份补取。目前有代码和历史读数，完整原始包未定位。 |
| Ascend 的 checkpoint-45 至 49，历史位置 `/home/ma-user/work/shoprl/work/run/checkpoints/`。资料记载成功续训后逐步保存；当前远端留存未知。 | 无，已交 44、50 和 final | 仅逐步对照权重与优化器时需要。若无其他备份且旧盘已释放，中间权重可能无法找回。 |
| 两条正式 GRPO 的逐轨迹文本、逐条 reward/advantage、完整 observation 与采样 token 路径 | 无 | 正式训练入口关闭 `log_completions`，落盘为 rollout/update 汇总。现有包内没有完整逐轨迹训练集，开机也不能还原当次未记录的数据。小规模 admission 和预检另按其实际文件使用。 |
| 正式学生 TEST 的逐步页面、实际渲染 prompt history、可选动作原文 | 无 | episodes/responses 可做逐题与动作对照；未保存的当场 Observation 原文可能永久缺失。可用原任务、服务日志和环境重放作辅助，需注明来源。Teacher 的 raw_observations 单独保存在原始包。 |
| Liger A 的 32500-token 探针原始 console，最后记录在老师侧 sulab，具体文件路径未知；老师 Mac 的 T-011 原始测速目录（项目内 `runs/mac-mps-benchmark-v{1,2}/`、`runs/mac-mps-sft-length-benchmark-v1/`、`runs/mac-mps-combined-estimate.json`、`data/mac-benchmark/probe-torch214.log`）。 | 无 | 原报告和相应代码已在 Git。工程细查时先查老师侧原目录，不需要 AutoDL 或 Ascend。 |
| Teacher 供应商货币账单、未返回的模型输出、采集目录外独立 error 日志 | 无 | 已交 token/API/retries 和 attempt 内错误；该运行的 `logs/` 为空。未定位独立金额账单；当时未返回的输出无法补回。位置未知。 |

**共享与校验。** 独立附件 `files.tsv.gz` 覆盖 9364 个文件成员，列出包内路径、来源、字节数和 SHA-256。`PROJECT/` 指本机 `/Users/zzy/Desktop/Coding/shop-rl/`，`MIGRATION/` 指 `/Users/zzy/Projects/ascend-migration/`。本次逐包读取并与暂存文件比对。正式 Teacher、评测和训练数值文件保持原字节。共享副本隐去 4 个补丁文件头的作者邮箱及 1 份 Mac 硬件日志的设备标识；修改前后哈希均在逐文件索引。最终快照包重新封装了 50 个原始文件，省略 macOS 资源元数据；原顶层 `HANDOFF.json` 随迁移包提供。本机原件保留。旧 Release 按已有归档记录和 GitHub 附件元数据索引。本轮未启动训练、评测或远程实验主机。
