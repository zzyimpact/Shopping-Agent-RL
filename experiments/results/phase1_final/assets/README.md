# Phase I 资产盘点与交付清单（WP05 §3–4 草稿）

> 状态：**资产已全部发布并完成学生侧接收验收（2026-12-12，见 §0a）**。以下第 1–8 节为 2026-12-01 盘点时的记录。sulab 只读盘点，没有上传或改动任何文件。新 Release 尚未创建，数值以本文件生成时为准。补评完成后需要按第 7 节重新执行一次盘点。

本目录：

| 文件 | 内容 |
|---|---|
| `README.md` | 本说明：方法、分类结果、老师侧独有资产、缺口、拆包与上传方案、学生接收说明草稿 |
| `sulab_inventory.csv` | sulab 盘点表，189 行：`runs/` 的每个运行目录、`logs/` 的每个文件、项目根目录的每个文件，以及代码、环境、缓存和暂存目录等目录级条目，并附与 Release、归档或 Git 的比对结果 |
| `master_artifact_manifest.csv` | 总资产清单，110 行：已发布的 87 个附件（R001–R073 为 12-01 盘点时的 6 个 Release；R074–R079 为 12-04 阶段性 Release `phase1-closeout-interim-v1`；R080–R084 为 12-12 最终 Release；R085–R087 为 12-12 Mac 测速补交）和待交付、可重建或不回传的逻辑资产（N001–N023）。字段按 05 文件 §4 |

## 0a. 更新（2026-12-12）：最终 Closeout Release

补评完成后已发布 `phase1-final-closeout-v1`（5 个附件，R080–R084，tag 指向 `953bd8d`），即下文第 6 节的 P1、P2 和 P4 最终版；P3 已在 12-04 发布。

| 附件 | 对应 | 文件 | 原始 → 压缩 |
|---|---|---:|---|
| `direct-grpo-final-fulltest-1343.tar.gz` | P1：N001–N003、N009 | 43 | 123,299,282 → 9,583,518 B |
| `sft-subsets-fulltest-1343.tar.gz` | P2：N004–N008 | 35 | 155,286,774 → 11,788,533 B |
| `phase1-final-analysis.tar.gz` | P4：N017 | 127 | 28,038,643 → 10,046,946 B |
| `files.tsv.gz`、`SHA256SUMS` | 逐文件索引 205 行、包级哈希 | — | — |

上传后从远端重新下载：包级 4/4、逐文件 205/205 一致。**学生回执（2026-12-12）**：已接收至学生本机 `/Users/zzy/Desktop/Coding/shop-rl/phase1-assets-intake/phase1-final-closeout-v1/`，附件级 `SHA256SUMS` 4/4 PASS（全 5 附件对照 `PHASE1_RELEASE_ASSETS.tsv` 5/5 PASS），`files.tsv.gz` 包内逐文件 205/205 PASS（0 缺失、0 额外、0 重复），三组完整 1,343 题评测与指标复算验收通过；全部 84/84 个已发布附件现均已 `RECEIVED_VERIFIED`，已满足老师侧清理暂存目录（sulab `handoff-final-20261212/`、yb `final-20261212/`）与关闭 TEST 服务的条件。被取代的旧附件：t014 的 SFT-25/50 三个部分运行，以及 12-04 阶段性 Release 的 Direct 36 题快照（R077）和诊断大表（R076）。`sulab_inventory.csv` 仍是 12-01 的盘点，没有重采；本轮新增文件以 `files.tsv.gz` 为准。

**补交（2026-12-12）**：N016 的 T-011 Mac 测速原件已在老师 MacBook Pro 上找到，发布为 `phase1-mac-benchmark-v1`（3 个附件，R085–R087，89 文件 / 1,273,152 B，tag 指向 `e1f360f`）。从远端重新下载：包级 2/2、逐文件 89/89 一致，并与 Mac 原件哈希一致。**学生回执（2026-12-12）**：已接收至学生本机 `/Users/zzy/Desktop/Coding/shop-rl/phase1-assets-intake/phase1-mac-benchmark-v1/`（解压目录设只读保护），`SHA256SUMS` 2/2 PASS（全 3 附件对照 TSV 3/3 PASS）、`files.tsv.gz` 逐文件 89/89 PASS（0 缺失、0 额外、0 重复），R085–R087 与 N016 已登记为 `RECEIVED_VERIFIED`（全部 9 个 Releases 共 87/87 附件均已 `RECEIVED_VERIFIED`）。本批数据严格标注为 `diagnostic_only`，不与正式评测合并；包内含 TEST 题目清单与轨迹，严禁用于训练或调参。

## 0. 更新（2026-12-04）：阶段性 Release

学生侧要求在等待 GPU 再授权期间先发布已成形资产，已发布 `phase1-closeout-interim-v1`（6 个附件，R074–R079，tag 指向 `6dcf440`），即下文第 6 节 P3 的全部内容和 P4 中已就绪的部分：

| 附件 | 对应 | 原始 → 压缩 |
|---|---|---|
| `teacher-side-history.tar.gz` | P3：N010、N011、N013、N014（164 文件） | 701,475,289 → 355,827,308 B |
| `replay-full-and-pilot.tar.gz` | P4：N018（`replay-pilot-20261201/` 全目录，26 文件） | 114,215,670 → 13,701,333 B |
| `phase1-final-diagnosis-large-tables.tar.gz` | P4：N017 中未入 Git 的 3 个大表（当前版） | 11,819,184 → 1,251,159 B |
| `direct-grpo-from506-partial36.tar.gz` | P1 的阶段快照：N002、N003 的 12-01 停机版本 | 1,869,817 → 162,566 B |
| `SHA256SUMS`、`files.tsv.gz` | 包级哈希与 206 行逐文件索引 | — |

在 sulab 只读打包（暂存 `~/yanhongfei/shop-rl/handoff-interim-20261204/`），经 jensen（`~/handoff-interim-20261204/`）上传；打包前密钥扫描无命中；上传后从远端重新下载，`sha256sum -c` 4/4 OK。**学生回执（2026-12-04）**：本 Release 包级 4/4、逐文件 206/206 OK，并确认此前 73 个附件均已本地校验，79/79 记为 `RECEIVED_VERIFIED`；两处暂存副本与 sulab 根目录的临时打包脚本已于 11:05 前后删除（源目录未动）。Liger A 摘录已在 Git（`liger_a_probe_excerpt.md`），未重复打包。第 6 节的 P1、P2 与 P4 最终版仍待补评完成后发布；届时 tag 可另起，本 Release 中的 Direct 36 题快照与诊断大表视为被取代。

## 1. 盘点方法

- **数据来源**：sulab `~/yanhongfei/shop-rl/`（含 `autodl-root/root/` 的 AutoDL 镜像与 `$EVAL=…/autodl-tmp/shop-rl-eval`）、yb 本机 `/data/ubuntu/hongfei_1/phase1-closeout/{recv,sulab-partial-20261201}`、仓库 `experiments/archive/*/files.tsv`、`index.json` 与 `collab/PHASE1_RELEASE_ASSETS.tsv`。
- **sulab 侧操作**：`ls`、`du`、`find -printf`（大小和 mtime）、`stat`、`head`、`sha256sum`。用 `sha256sum` 逐文件计算了 `runs/` 下除两条正式 GRPO 训练目录外的全部文件（632 个，均小于 1 GB）、`logs/` 的 44 个文件和根目录 76 个文件。两条 GRPO 目录合计 4.2 GB，只比对了文件数和逐文件大小。
- **比对规则**：
  - 运行目录按 `run/<相对路径>` 对应归档 `files.tsv`，逐文件比对 sha256；未现算哈希的目录只比对大小。
  - 日志、脚本先在全部归档 `files.tsv` 中按 sha256 查找，未找到再与仓库工作树中的文件按 sha256 比对。
  - 暂存目录中的 tar.gz 与 `PHASE1_RELEASE_ASSETS.tsv` 比对大小。
- **只读边界的说明**：为确认代码版本，在 sulab 的 9 个 `code*` 目录执行过 `git rev-parse`、`git branch --show-current` 和 `git status --porcelain`。三者都不改工作树，但 `git status` 可能刷新 `.git/index` 的 stat 缓存。此外，没有写入、移动或删除任何文件，没有启动长驻进程，没有使用 GPU。
- **连接情况**：盘点期间 sulab SSH 多次超时（banner exchange timeout）。`sulab-fewshot2-128-single_persona-seed1` 因此未能现算哈希，改用大小比对（6/6 一致）。
- **中间文件**：采集结果保存在本会话的 scratchpad，生成脚本为 `build.py` 和 `build_manifest.py`。scratchpad 不是持久位置，正式归档时应在打包环节重新生成逐文件 `files.tsv`。

## 2. 分类结果（sulab）

| 分类 | 行数 | 字节（可计数部分） | 含义 |
|---|---:|---:|---|
| `IN_RELEASE_VERIFIED` | 110 | 6.38 GB | 已在旧 Release，且 sha256 或大小一致 |
| `IN_RELEASE_SUPERSEDED` | 3 | 56 MB | 已在 t014 Release，但 sulab 原目录在 12-01 继续追加，旧附件只是部分结果 |
| `NEW_IN_PROGRESS` | 11 | 34 MB | 本轮 12-01 新增，补评尚未完成 |
| `SULAB_ONLY` | 33 | 700 MB | 老师侧独有，不在任何 Release、归档或 Git 中，需要补归档 |
| `TEACHER_LOCAL_ONLY` | 1 | — | 只存在于 yb 本机：Liger A 探针 console |
| `IN_GIT` | 4 | — | 与仓库文件一致 |
| `REBUILDABLE` | 25 | 另有约 45 GB 模型缓存 | 公开基座、代码 bundle 与工作副本、catalog/索引、conda 环境、wheel |
| `DO_NOT_TRANSFER` | 2 | — | 其他人的 HF 模型缓存、服务 pid/lock |

### 已在 Release 的覆盖

- **运行目录**：`runs/` 下共 50 个，其中 39 个与旧 Release 一致；其余 11 个为 3 个已被取代的 SFT 目录、1 个本轮新增分片和 7 个 P0 目录。
  - 36 个按逐文件 sha256 比对，`files.tsv` 中的全部文件均一致。
  - 3 个只比对了逐文件大小：`project-grpo-g8k8-u50-v1-{direct,sft-init}`（1.84 GB 和 2.32 GB）和 `sulab-fewshot2-128`（SSH 超时）。
  - 与归档相比，sulab 没有多出文件，也没有缺少文件。这些目录包含训练 checkpoint（含 optimizer）、adapter、逐题 episodes 和逐轮 responses。
- **`logs/`**：44 个文件中 35 个与归档的 `logs/` 条目 sha256 一致。
- **根目录脚本和日志**：32 个与 ops 或 services 归档的 sha256 一致，3 个与仓库 `scripts/` 一致。
- **暂存目录**：`handoff-t004/`、`handoff-t005-t014/`、`handoff-t010-records/`、`handoff-t014/` 的 `release*/` 子目录中，tar.gz 与 Release 附件的大小全部一致。这些是重复副本。
- **学生原件副本**：
  - `received/phase1-final-audit-handoff-v1/`（73 MB）是学生 Release 中 adapter 和 Direct 506 题包的部署副本。
  - `code/data/{teacher_raw,sft_frozen}` 是学生 Teacher 包的子集镜像。sulab 上只有 accepted 和 manifest，`state.sqlite` 为 0 字节。
  - 两者都不回传。
- **六个 Release 合计**：73 个附件，5,120,879,767 字节。其中学生上传的 `phase1-final-audit-handoff-v1` 有 13 个附件，计为 `RECEIVED_VERIFIED`。其余 60 个由老师侧上传，没有学生本地回执，计为 `RECEIPT_PENDING`。

## 3. 老师侧独有资产（待归档）

| 资产 | 位置 | 文件 / 字节 | 说明 |
|---|---|---|---|
| **T-008 P0 GRPO 吞吐实测** `p0-grpo-persona-20261004-161129` | sulab `$EVAL/runs/` | 117 个 / 696,085,423 | off、wall、cuda 三种模式各有 metrics、console、run_manifest、checkpoint（cuda 1–4 步加 final，off 和 wall 各 1 步，共 6 份 optimizer.pt），另有 `performance-summary.json` 和代码指纹。**学生补取清单记为“AutoDL 原始包未定位”，实际在 sulab 的 AutoDL 镜像中**（2026-11-18 由 `sync_autodl.sh` 从 AutoDL rsync） |
| P0 启动尝试 | 同上 | 20 个 / 10,494 | 5 个只有代码指纹的中止目录。`p0-grpo-persona-2b50338` 因未指定单卡 `CUDA_VISIBLE_DEVICES` 报 ValueError |
| P0 运行代码 | `$EVAL/code/` 中 11 个未提交文件 | — | **已核对**：11/11 与 `origin/p0/grpo-throughput-instrumentation@2b50338` 逐字节一致，Git 可重建，不需上传 |
| 零散日志 | `$EVAL/logs/`、根目录、`code/` | 约 5.3 MB | 各文件如下。前四个只在 sulab，有一定审计价值 |

零散日志明细：

- `mac-benchmark-test-5201.log`（41,826 B）：T-011 Mac 测速期间 sulab TEST 服务的日志。
- `shop_env_train_5100_sulab.log`（55,156 B）：Liger B admission 的 TRAIN 服务日志。
- `base-single-persona-fixed128-sanitized-v1.log`（4,160 B）：AutoDL 早期首次尝试，endpoint unavailable。
- `command-paste-error-20260929.txt`（1,113 B）。
- `shop_agent.log`（4,217,849 B）：11-22 至 11-25 的 Flask 请求日志。
- `code/shop_agent.log`（约 0.95 MB）：9 月的请求日志。
- 未进归档的根目录运维文件 22 个，约 0.1 MB，例如 `archive_t0*.sh/log`、`run_grpo_fulltest.*`、`sync_autodl.*`、`install_envs.*`、`teacher-req.txt`、`train-req.txt`、`environment-20261120.json` 和 `index-before-t014.json`。

**Liger A 32500-token 探针 console**

- 已在 sulab 的全部日志、项目目录和 `/tmp` 中查找：**sulab 上没有该文件**。探针于 2026-11-20 11:04 前后在 sulab `/tmp` 下运行，输出经 `grep -v | tail -25` 只到终端。
- **唯一现存记录**在 yb 本机的 Claude Code 会话 `~/.claude/projects/-data-ubuntu-hongfei-1-Shopping-Agent-RL/fcc649ca-dc50-422c-8dc9-ed4f374c99fb.jsonl` 第 1809–1810 行（2026-11-20T03:04:51Z）。其中有完整命令和 JSON 输出：
  - prompt 1500 + completion 31000 = 32500 tokens；
  - weights 15.29 GiB；
  - `peak_allocated_gib` 30.46，`peak_reserved_gib` 30.75；
  - `oom: false`、`passed: true`；
  - 模型为 `Qwen3-8B@b968826d`，GPU 为 `GPU-14e198c1`，`expandable_segments:True`。
- 建议只把这段命令和输出摘录为小文本放进 P3。整份会话含无关内容，不交付。被 grep 过滤掉的 stderr 已无法复原。

**合计**：约 701.5 MB 原始字节。P0 运行占 99%，压缩后约 270 MB。估算依据是同结构的 admission 包：263 MB 压缩到 100.6 MB，154.8 MB 压缩到 59.7 MB，比例约 0.385。

## 4. 本轮（12-01）新增资产与归档范围

| 资产 | 位置 | 当前状态 | 交付时归档 |
|---|---|---|---|
| Direct NVIDIA 分片 `sulab-grpo-direct-final-full-single_persona-seed1-from506` | sulab `$EVAL/runs/`；yb `sulab-partial-20261201/` | 36/837（[506,542)），6 个文件 1,623,723 B，responses 每轮带 `policy_observation` | 完整分片（可能分多段）、evaluator 日志、按预定规则生成的 1343 题 mixed-backend 合并目录、合并校验报告；Ascend [0,506) 学生已持有，只引用 R001 |
| SFT-25 两段（主段与 `-from1090`） | sulab；yb 备份 | 903/1090 + 76/253 | 两段完整原始分片、1343 题合并、三段日志；t014 旧附件标为已取代 |
| SFT-50 `sulab-sft050-full-single_persona-seed1` | sulab；yb 备份 | 1206/1343 | 完整目录与日志 |
| 队列与段表 | sulab 根目录 | `run_fulltest_queue.sh`（与仓库一致）、`.log`（含 21:38 停机）、`fulltest_jobs.tsv` 和 `.bak-20261201`、`.sh.bak-20261125`（=t014-fulltest-ops 归档版） | 全部 |
| `external-files.sha256` | sulab 根目录 | 部署时从学生包复制，核对 20/20 | 放进 ops |
| TEST 服务日志 `logs/shop_env_test_5200.log` | sulab | 16,253,275 B（22:01，重放试点仍在写）。已核对 t014 归档的 15,690,331 B 是它的字节前缀。**本机还没有 12-01 副本** | 最终快照 |
| `code-direct/`（624c921） | sulab；yb `wt-direct` | commit 已在 `origin/closeout/direct-eval-obslog` | 只记录 commit 和 dirty 状态（只有未跟踪的 `data` 链接）；`direct-eval-obslog.bundle` 不需上传 |
| `received/` | sulab | 学生原件副本 | 不回传 |
| 本机 `recv/<tag>/` | yb | 6 个 Release 的下载和解包副本（约 12.5 GB） | 不回传，接收确认前保留 |
| 分析产物 `experiments/results/phase1_final/` | 仓库 | 约 21 MB，压缩后约 6.6 MB。`diagnosis/` 中 3 个大表（`badcase_bank.jsonl` 9.5 MB 等）未入 Git | 小文件进 Git；大表、长表进 P4 |
| 重放试点 `replay-pilot-20261201/` | sulab（3.3 MB） | 另一子 Agent 进行中 | 交回后进 P4 |

## 5. 缺口与限制

1. **T-011 Mac 原始测速目录**（`runs/mac-mps-benchmark-v{1,2}/`、`mac-mps-sft-length-benchmark-v1/`、`mac-mps-combined-estimate.json`、`data/mac-benchmark/probe-torch214.log`）：sulab 上没有。**位置在老师 Mac，未访问。** sulab 只有对应的服务日志 `mac-benchmark-test-5201.log`。
2. **Liger A console**：sulab 上没有。只有 yb 会话记录中的摘录，见第 3 节。
3. **P0 的 OOM 记录**：sulab 镜像中的 P0 目录没有 OOM 文件。学生说明中提到的 OOM 可能在 AutoDL 的其他目录，AutoDL 未开机，未访问。
4. **Ascend checkpoint-45 至 49**：sulab 和本机都没有，沿用学生补取清单的结论。
5. **正式 GRPO 逐轨迹文本，以及历史评测的 Observation 原文**：训练时未落盘，盘点无法补回。Direct 续评分片从 506 题起开始记录 Observation。
6. **未现算哈希的目录**：两条 GRPO 训练目录（共 4.2 GB）和 fewshot2 只比对了大小。逐文件 sha256 已在归档 `files.tsv` 中，学生解包后可以自行逐文件校验。
7. **conda 环境**：没有 du，避免遍历大目录。版本以 `experiments/archive/environment*.json` 为准。
8. **sulab 的 HF 缓存**：其中约 70 个模型属于实验室其他项目，不在本项目范围内，不传输。
9. **未发现密钥**：`.env.teacher.example` 只是模板。打包前仍需按 05 §5 再做一次密钥扫描。

## 6. 最终新上传总量估算与 Release 拆包方案

| 包 | 建议 tag 与附件 | 内容 | 估计大小（tar.gz） |
|---|---|---|---:|
| **P1 Direct 完整 full-test** | `phase1-final-closeout-v1`，`direct-grpo-final-fulltest-1343.tar.gz` | NVIDIA 全部原始分片、mixed-backend 合并目录（1343）、合并校验与来源映射、evaluator 日志、code-direct 提交信息、本轮 ops（队列、段表、external-files）、TEST 服务日志最终快照。依赖 R001（Ascend 分片）和 R005（adapter），学生已持有 | 约 6–9 MB（含服务日志约 1.5 MB） |
| **P2 SFT-25/50 完整 full-test** | 同一 tag，`sft-subsets-fulltest-1343.tar.gz`（也可拆成 sft025 和 sft050 两个附件） | SFT-25 两段完整分片与合并 1343、SFT-50 完整目录、三段日志、合并校验 | 约 9–11 MB |
| **P3 老师侧独有历史资产** | 同一 tag，`teacher-side-history.tar.gz` | P0 运行 7 个目录（附逐文件 files.tsv）、零散日志与运维文件、Liger A console 摘录 | 约 270 MB（若 checkpoint 压缩比不如预期，上限约 700 MB） |
| **P4 分析包** | 同一 tag，`phase1-final-analysis.tar.gz` | `experiments/results/phase1_final/` 的完整快照（含未入 Git 的大表）、重放试点产物、本清单最终版 | 约 7–12 MB |
| 校验 | `SHA256SUMS`、`files.tsv.gz` | 附件哈希与逐文件索引 | <1 MB |

- **新上传总量约 300 MB**（上限约 730 MB）。每个附件都远小于 GitHub 单附件 2 GiB 的限制，不需要分卷。
- 既有 73 个附件（5.12 GB）沿用原址，不重复上传。t014 中的三个 SFT 部分附件保留，在清单中标为“已被取代”。

**传输与上传惯例**（见 `collab/HANDOFF.md` t013/t014 条目和本项目记忆）：

- sulab 到 yb 直连很慢，约 150–500 KB/s。大附件应在 sulab 打包，经内网推到 jensen（`rocky@10.129.81.235`；t014 时 471 MB 用了 12 s），再在 jensen 上执行 `gh release create/upload`。上传前确认 jensen 的 gh 登录。上传前在 jensen 上执行 `sha256sum -c`，上传后核对附件大小。
- P2 和 P4 较小，也可以从 yb 直接上传。yb 已有 SFT 部分备份，最终版仍需从 sulab 取。
- 打包、上传需要在 sulab 写文件，并且需要主 Agent 或老师授权。本盘点没有执行这些操作。

## 7. 交付前需要重做的步骤

1. 补评完成后，重新采集 `runs/` 中四个补评目录、`logs/` 和根目录的 sha256，并更新 `sulab_inventory.csv`，复用 scratchpad 中的 `build.py` 逻辑。
2. 生成 Direct 和 SFT-25 的合并目录后，在 `master_artifact_manifest.csv` 中填写 N001、N004 的实际文件、字节数和 sha256。将 `delivery_status` 从 `IN_PROGRESS`/`NOT_STARTED` 改为 `PUBLISHED`（上传并在远端核对之后）。
3. 学生接收后，凭学生提供的 `sha256sum -c` 输出或回执文件，把相应行的 `receipt_status` 改为 `RECEIVED_VERIFIED`。在此之前，不删除老师侧的唯一副本，尤其是 sulab 上的 P0 目录。

## 8. 学生接收说明（草稿）

```bash
# 在学生自己的机器上；需要对私有仓库有读权限
repo=zzyimpact/Shopping-Agent-RL
tag=phase1-final-closeout-v1          # 实际 tag 以发布时为准
dest=~/shop-rl-assets/releases/$tag
mkdir -p "$dest" && cd "$dest"
gh release download "$tag" -R "$repo" --skip-existing
sha256sum -c SHA256SUMS | tee receipt-$(date +%Y%m%d).txt   # 全部 OK 才继续
# 解包到独立目录，不覆盖已有原件
for f in *.tar.gz; do
  d=~/shop-rl-assets/extracted/$tag/${f%.tar.gz}
  [ -e "$d" ] && { echo "skip existing $d"; continue; }
  mkdir -p "$d" && tar -xzf "$f" -C "$d"
done
chmod -R a-w ~/shop-rl-assets/extracted/$tag
# 把 receipt-*.txt 回传给老师侧，作为 RECEIVED_VERIFIED 证据
```

- 旧 Release 的附件可以用同样的命令获取，只需替换 `tag`。tag 与附件名见 `master_artifact_manifest.csv` 的 `release_tag` 和 `asset_name` 列。
- 学生已经持有的 `phase1-final-audit-handoff-v1` 原件不需要重新下载。
- Direct 合并结果要和学生手中的 Ascend 分片（R001）一起使用。合并包内的来源映射写明了每题属于哪一段。
