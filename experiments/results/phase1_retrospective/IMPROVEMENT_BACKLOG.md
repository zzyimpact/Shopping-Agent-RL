# Phase II 结构化工程问题与改进候选库（IMPROVEMENT BACKLOG）

> 本候选库基于 Phase I 代码审计、4,029 题验证重放原文、Direct GRPO 542 题阶段评测及全库 23,421 商品底层数据分析构建，直接支撑后续开发 Agent 按优先级闭环认领任务。
> **优先级定义**：`P0` = 零/极低算力的基础设施、防泄漏治理与高危陷阱修复（前置必做）；`P1` = 高证据置信度、高投资回报比（ROI）的首轮 V1→V2 核心改进；`P2` = 突破中远期上限（B2 搜索排序与跨商品回退）的第二轮迭代；`P3` = 高算力成本或待前置验证后再决定是否启动的探索项。

---

## 一、 候选库全景速查表

| ID | 问题/改进项名称 | 针对核心瓶颈 | 影响面（占 TEST 1,343） | 根因置信度 | 工程+算力成本 | 优先级 | 当前状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **PB-01** | 数据集防泄漏切分治理（TRAIN-Dev / Regression / Holdout） | 评测可信度治理 | 100% 后续实验 | Confirmed (高) | 纯 CPU（<2h） | **P0** | Proposed |
| **PB-02** | 原生 `policy_observation` + 终局明细全量落盘与身份哈希加固 | `EV-05` / `TR-08` / `EA-09` | 100% 训练与评测运行 | Confirmed (高) | 纯代码（<3h） | **P0** | Proposed |
| **PB-03** | TRAIN 环境确定性价格种子（消除组内 `price_upper` 漂移）与 JVM 单线程化 | `EA-03` / `TR-04` / `EA-05` | 98.2% GRPO 组 / 66.9% TRAIN 题 | Confirmed (高) | 纯代码（<4h） | **P0** | Proposed |
| **PB-04** | Qwen3 空 `<think>` 三端契约统一（离线 NLL 辨别 + 渲染对齐） | `EA-01` / `EA-02` | 100% SFT / GRPO / Eval | Confirmed (机制) / Medium (幅度) | 10min 单卡探针 + 代码 | **P0** | Proposed |
| **PB-05** | **价格安全的**规格状态回显 + 连点阻断 + 单值占位组/括号规范化（Harness V2） | `B1` (`03,04,06,07,08`) + `10_TRAP` | 直接覆盖 ~253 题（18.8%） | Confirmed (高) | 低（代码 + Dev 评测） | **P1** | Proposed |
| **PB-06** | 无效动作软恢复模式（对齐系统提示词第 3 条，解除单次误点即死） | `EA-08` (`07_B1`, `11_TRAP`) | E1 79 题 (5.9%) / E0 417 题 (31.0%) | Confirmed (高) | 低（配置开关 + Dev 评测） | **P1** | Proposed |
| **PB-07** | 多规格重平衡 + Persona 隐式规格显式推理 SFT v2 / 现成偏好对 DPO | `04_B1` (89题) + `05_B1` (59题) + `13_B2` (54题) | 202 题（15.0%） | Confirmed (高) | 中（复用现成数据 + ~2h 单卡 SFT/DPO） | **P1** | Proposed |
| **PB-08** | SFT 门控参数化重构（解除硬编码 2,659 条限制，保留防泄漏与 32K 校验） | 限制迭代的技术债 | 全部 SFT v2+ 训练 | Confirmed (高) | 纯代码（<2h） | **P1** | Proposed |
| **PB-09** | 学生状态反事实续写（DAgger）：跨商品详情核验与 `< prev` 回退数据生产 | `14_B2` (242题) + `15_B2` (69题) | 311 题（23.2%，第一大瓶颈） | Confirmed (高) | 中（少量 API 续写 + SFT v2） | **P2** | Proposed |
| **PB-10** | 首轮搜索查询高精度化（融合 Persona 近 14 天搜索词消解品牌偏置） | `B2` 排序衰减 + `17_RETRIEVAL` (112题) | Rank>1 曝光 638 题 + 未召回 188 题 | Medium-High | 低–中（Prompt/SFT 查询强化） | **P2** | Proposed |
| **PB-11** | 环境属性可达性评估（`show_attrs=True` 新协议分支实验，与历史严格分表） | 详情页结构化 `Attributes` 不可达 | 细粒度属性核验题 | Confirmed (代码) | 低（仅限 V2 新协议赛道） | **P3** | Exploratory |
| **PB-12** | 课程化与高方差采样的 Online GRPO v2 + Batch/KV-Cache 吞吐优化 | `TR-05` / `TR-07` / `CL-12` / `EA-18` | RL 阶段泛化增益与 3–5× 提速 | Medium-High | 高（代码重构 + 数十卡时 GPU） | **P3** | Gated |

---

## 二、 逐项工程规格详表

### PB-01：数据集防泄漏切分治理（建立 `TRAIN-Dev-500`、回归集与历史基准隔离）
- **问题描述**：当前 `test_single_persona.json`（1,343 题）已被用于全量重放、18 类细粒度失败拆解与真实 Badcase 查看。若后续直接以 TEST-1343 上的指标涨跌作为调参/改规则的选择器，TEST 将退化为隐式验证集，丧失独立泛化证明力。
- **实际证据**：`train_single_persona.json`（3,323 题）中，冻结 SFT 仅使用了 2,659 题，尚有 **664 道从未进入 SFT 权重的官方 TRAIN 题**（含 598 道 Teacher 失败的高难多规格富集题 + 52 道从未尝试的 Reserve 题 + 14 道冻结门剔除题，`03_train_pool_selection_bias_and_unfrozen_assets.csv`）。
- **影响范围**：决定整个 Phase II 所有改进结论的学术与工程合法性。
- **根因及置信度**：评测治理结构性要求（Confirmed，100%）。
- **改进设计**：
  1. 从未进入 SFT 权重的 664 道 TRAIN 题 + 分层抽样的部分已冻结题中，构建 **零 TEST 接触的开发诊断集 `dev_single_persona_v2.json`（如 500 题，单卡评测仅需 ~18 分钟）**，专供 Harness 规则调优、Prompt 迭代与 checkpoint 挑选；
  2. 将 `fixed-128` 保留为快速烟雾回归集（监控无崩坏），将 `TEST-1343` 严格降级为**里程碑只读冻结基准（Milestone Read-Only Benchmark）**——仅在整轮 V2 方案于 Dev 上定型后运行一次，禁止根据 TEST 结果二次回调规则；
  3. 若需发表级全新盲测，可从 `Catalog-Fine` 剩余非 TRAIN/非 TEST 条目（`23421 - 3323 - 1343 = 18,755` 个商品，须先核查是否有完整 `instructions` 与 `user_persona`）切出 `Fresh Holdout`。
- **工程成本**：纯 CPU 脚本（< 2 小时），0 GPU，0 API。
- **验证方式**：SHA-256 清单核验 `Dev ∩ TEST = ∅`，且训练数据 `SFT_v2_train ∩ Dev = ∅`。

---

### PB-02：全链路原生观测、终局购买明细与训练轨迹落盘 + 模型哈希绑定
- **问题描述**：① 历史 `eval_policy.py`（`main` 分支）未落盘每轮 `policy_observation` 及终局购买的 `asin/options/reward_detail`（`EV-05`），迫使事后耗费数小时重放；② `train_grpo.py` / `src/training/grpo.py` 未落盘 3,200 条在线轨迹的动作与逐组奖励（`TR-08`），使训练期成为黑盒；③ `run_manifest.json` 未记录 LoRA `adapter_model.safetensors` 的 SHA-256（`EA-09`）。
- **实际证据**：`origin/closeout/direct-eval-obslog@624c921` 已验证在 `responses.jsonl` 增加 `policy_observation` 仅需数行代码且 427/427 轮与重放逐字一致；`grpo.py:173` 中 `AgentRollout` 原本已返回完整 `RolloutResult`，只是在聚合后被丢弃。
- **影响范围**：100% 后续训练与评测的可观测性、断点排障与一键自动诊断。
- **改进设计与挂载点**：
  - 合并 `624c921` 的观测日志能力至研究/开发基线，并在 `episodes.jsonl` 增记终局 `purchased_asin`、`purchased_options` 与 `reward_detail`（不影响旧 run `--resume` 身份，`EA-09` 兼容）；
  - 在 `src/training/grpo.py:collect_online_batch` 追加落盘 `train_episodes.jsonl`（每行含 `step, group_idx, task_id, status, actions, reward_metrics`）；
  - 在 `scripts/eval_policy.py` 写入 `adapter_sha256` 与服务 `source_fingerprint`。
- **工程成本**：纯代码 < 3 小时，磁盘增量极小（1343 题压缩后 ~15 MB）。

---

### PB-03：TRAIN 环境确定性价格种子（消除 98.2% 组内预算漂移）与服务单线程化
- **问题描述**：① `remote_teacher_env_service.py` 仅在 `--task-split test` 时启用 `evaluation_rng`，导致 TRAIN 模式下 66.9%（2,224/3,323）区间价商品随重启漂移（`TR-04`），且同一 GRPO 组 `G=8` 个副本每次 `/reset` 独立随机抽取隐藏 `price_upper`，**98.19% 的组内 8 条轨迹面对不同的隐藏预算上限（平均每组 4.1 个不同值）**（`EA-03`）；② Flask `threaded=True` 叠加 Pyserini JNI 调用导致 `JavaThread` 泄漏，约 26 小时触发一次 JVM `SIGSEGV`（`EA-05`）。
- **实际证据**：`03_teacher_grpo_27b_summary.json` 精确模拟证实 `prob_G8_group_has_divergent_price_upper = 0.9819`；`hs_err_pid*.log` 显示崩溃时累积 ~3,470 个 JNI 线程。
- **改进设计与挂载点**：
  - `scripts/remote_teacher_env_service.py:62-74, 252-296, 442`：允许 `--task-split train --eval-seed 1`（或 `--train-seed 1`），复用 `src/env/evaluation_rng.py` 的 `(seed, "runtime")` 固定全库 `product_prices`，并用 `(seed, "goal", scenario, task_id)` 固定任务级 `price_upper`——确保同组 8 个副本面对**完全相同的真实商品价与隐藏预算上限**；
  - `scripts/remote_teacher_env_service.py:448, 457`：由于所有操作原本就受全局 `environment_lock` 串行化，直接设 `threaded=False`（或使用单一专属 worker 线程消费请求队列与 JNI 交互），并将 JVM `-Xmx96m` 提升至 `-Xmx512m`。
- **工程成本**：纯代码 < 4 小时，CPU 单元测试 + 1000 次请求线程数稳态验证即可验收。

---

### PB-04：Qwen3 空 `<think>` 块三端渲染契约统一（含 10 分钟离线 NLL 辨别实验）
- **问题描述**：SFT 训练序列全无 `<think>\n\n</think>\n\n`（`sft_data.py:180-200`），评测 `QwenPolicy.generate` 仅在当前生成轮末尾注入 `<think>\n\n</think>\n\n`（历史轮重渲染后消失，`EA-01`），而 GRPO `TokenTrace` 在所有历史与当前轮均保留 `<think>\n\n</think>\n\n`（`EA-02`）。
- **实际证据**：`experiments/results/phase1_final/engineering_audit/probes/format_probe.out.txt` 已在真实 Qwen3-8B tokenizer 上逐 token 证实三者分叉；实际性能损耗幅度未知。
- **改进设计与验证**：
  1. 先在 GPU 可用时跑 10 分钟离线 Teacher-Forcing NLL 对比探针：在同一批 SFT 验证样本上比较 E1 模型在“带空 `<think>` 前缀”与“不带空 `<think>` 前缀”下首词 `Thought:` 及动作 token 的交叉熵与 top-1 一致率；
  2. 在 V2 新训练/评测协议版本中统一三端格式（推荐统一采用与 Qwen3 官方 `enable_thinking=False` 推理一致的渲染，或统一用 `TokenTrace` 追加流避免历史重渲染偏移）。

---

### PB-05：价格安全的规格状态回显 + 连点阻断 + 单值占位组/括号规范化（Agent Harness V2）
- **问题描述**：`observation_mode="text"` 在点击规格后零状态回显，且多规格商品点击后显示价格会被最后所点规格的 `option_to_price` 单独覆盖（`web_agent_text_env.py:519-526`），叠加内嵌 `[]`/`【】` 语法摩擦与单值 `"其它"` 占位规格组，在 E1 中造成大规模目标页非智力型损耗。
- **实际证据与精确可触达池（`02_mece_failure_decomposition_1343.csv` + `CASEBOOK.md`）**：
  - `06_B1_TARGET_OPT_RECLICK_LOOP`：44 题 + `10_TRAP_NONTARGET_OPT_RECLICK_LOOP`：61 题（合计 **105 题**连点死循环）；
  - `03_B1_BOUGHT_TARGET_NO_OPT_SELECTED`：**23 题**未选规格即买；
  - `04_B1_BOUGHT_TARGET_MISSING_OPT_GROUP`：**89 题**漏选第二规格组（含 Case `C11` 单值 `"其它"` 占位规格组）；
  - `07_B1` + `11_TRAP` 中引号、`click【...】`、大小写空白微差：**~20 题**；
  - **关键反噬证据（本轮核心修正！）**：在 **335/1343（24.9%）** 的 TEST 题中目标规格标价超口头预算，Case `C03 (697892569507)` 与 `C04 (846990365245)` 证明一旦模型补选第二规格看到显示价格跳涨，会立刻点 `< prev` 逃离已选对的目标商品！且在零微调 SFT 模型上注入大段陌生中文警告存在 OOD 格式风险。
- **改进设计（修正原 `phase2_proposal.md` P1 的三大缺陷）**：
  1. **确定性零 OOD 动作规范化层（客户端预处理器，`src/rollout/protocol.py` / `rollout.py`）**：
     - 对 `click【xxx】` 自动修复为 `click[【xxx】]`；对不在 `clickables` 中的点击做去首尾引号/空白/大小写唯一精确匹配；
     - 对详情页上**仅含唯一非测试选项（如 `['其它']` 或单规格值）的未选规格组**，或在评测协议允许时通过客户端状态追踪显式提示。
  2. **价格安全的极简规格状态回显（Price-Safe Minimal State Echo）**：
     - 在详情页观测中解析规格组映射，维护 `selected_by_group`；追加紧凑结构化状态行：
       `当前已选规格: {"颜色分类": "灰色外套", "尺码": "s"} | 待选规格组: []`
     - **防价格跳变反噬保护**：当检测到多规格组商品点击第二规格后页面 `价格:` 相比首屏区间下限或前一规格发生跳升时，同步附注客观环境事实说明（或保持首屏原始价格区间显示 `商品区间价: 200.0 to 1086.0（单项标价仅供参考）`），消除虚假超预算恐慌！
     - **更优协同方式**：将该状态回显同步织入 **PB-07（SFT v2 训练数据重投影）**，彻底消除零样本 OOD 格式偏移！
  3. **连点死循环硬熔断**：同一页面重复点击同一已选规格第 2 次时本地拦截并提示“该规格已在已选列表中，请检查待选规格组或点击 buy now / < prev”。
- **验证方式**：在 `TRAIN-Dev-500` 上做消融对照（① 仅动作规范化；② +连点阻断与状态回显无重训；③ +防价格跳变说明；④ 配合 SFT v2 同分布微调），监控 `06_B1`、`04_B1` 下降率及 `08_B1_LEFT_TARGET_AFTER_PRICE_JUMP` 是否零增长。

---

### PB-06：无效动作软恢复模式（修复 `EA-08` 提示词与代码契约冲突）
- **问题描述**：系统提示词规则 3 明确告知模型*“如果操作不可执行，则页面不会有任何变化”*，但 `src/training/rollout.py:164-167` 在单次 `action_valid == False` 时立即 `break` 判死刑（全 0 分）。如 Case `C01`（E0）与 `C10`（Direct GRPO）所示，模型点进 `description`/`features` 认真核对属性后习惯性点 `click[buy now]`（忘了先点 `< prev` 回商品主页），本只需 1 步提示即可恢复，却直接得 0 分。
- **影响范围**：E0 高达 417 题（31.0%），E2 Direct 达 30.6%–36.1%，E1 仍有 79 题（5.9%，含 29 题已到达目标页的 `07_B1`）。同时这也是 SFT/RL 智能体不敢点 `features`/`description` 子页的重要制度性惩罚源。
- **改进设计**：
  - 在评测合同分轨下：保留原冻结严格评测模式用于 Phase I 横向可比，同时在 `AgentRollout` 新增 `invalid_action_policy = "feedback_continue"`（V2 Agent 模式，对齐上游 `WebAgentTextEnv.step` 原生语义与系统提示词规则 3），返回当前页面及合法 `可点击的按钮` 提示并扣减 1 步预算（30 步上限不变）；
  - 在线 RL 训练期开启软恢复或对无效动作施加小额步惩罚，避免探索子页时瞬间梯度归零。

---

### PB-07：多规格重平衡 + Persona 隐式规格显式推理的 SFT v2 与现成偏好对 DPO
- **问题描述**：
  1. **训练集严重生存偏差**：`single_persona_budgeted_v1`（2,659 条）中 `>=2` 目标规格题仅占 **18.95%**（TEST 为 **25.17%**，Teacher 失败池高达 **37.29%**），且 70.8% 为 4 步单规格轨迹，导致 E1 出现 `04_B1`（89 题漏规格组）与压缩式 `Thought`（均 91 tokens）；
  2. **跨字段隐式规格对齐不足**：TEST 全部目标规格中 **41.1%（影响 633 题 = 47.1%）** 仅藏在 `user_persona`（`最近14天搜索关键词` 占 34.5%，`尺码偏好` 等占 6.6%，见 `02_test1343_goal_option_cue_sources.csv`）。Fixed-128 对照证明：27B-1024 在 `clicked_target_rate` 上与 8B-SFT 持平（50.0% vs 51.6%），却凭 `P(Succ | Click Target)` **76.6% vs 53.0%（+23.5pp）** 大幅胜出！
- **零成本现成资产与低成本增量数据**：
  1. **现成零成本资产（已在磁盘）**：
     - 冻结集中已有的 **504 条双/多规格成功轨迹** + **151 条查看详情子页成功轨迹** + **140 条回退/改写搜索成功轨迹**；
     - `state.sqlite` 中现成的 **178 组同题 `(failed_attempt, succeeded_retry)` 天然偏好对**（其中 164 组为 `terminal_unsuccessful` 买错规格/商品 → 重试买对！可直接构造 Step-level / Trajectory-level DPO 或对比 SFT 数据！）；
  2. **低成本定向补采（仅针对 598 道 Teacher 失败的多规格富集 TRAIN 题）**：在修复显示价格说明与状态回显后，对这 ~300–500 道多规格难题补采结构化显式核对示范（要求 `Thought` 逐项核对 `指令明示约束 + Persona 搜索词/尺码偏好 + 页面全部规格组`）。
- **工程与算力成本**：单卡 4090D / PRO 6000 训练 LoRA SFT v2 / DPO 仅需 **1.5–3 小时**（远低于 50–90 小时的在线 GRPO！），预期直接攻克 `04_B1 (89)` + `05_B1 (59)` + `13_B2 (54)` = **202 道题（15.0% 全集）** 的核心症结。

---

### PB-08：SFT 训练门控参数化（解耦 `sft_formal_gate.py` 硬编码常量）
- **问题描述**：`src/training/sft_formal_gate.py:92-145` 与 `sft_runtime_contract.py:21-29` 将 `2659` 样本数与 Phase I `DATASET_SHA256` 写死在 `single_persona` 训练入口，阻碍任何 SFT v2 重平衡或扩充数据集实验。
- **改进设计**：保持默认无参调用时 100% 兼容 Phase I 冻结校验（不触碰红线），新增 `--dataset-manifest <path>` 参数化门控：自动校验 ① `task_id` 100% 属于 `TRAIN` 且与 `TEST` / `Dev` 零交集；② `persona-policy-sanitizer-v1` 零 `"用户ID"` 及目标 ID 泄漏；③ 32K 零截断与 `labels` 边界对齐。

---

### PB-09：学生状态反事实续写（Student-State DAgger）攻克 `14_B2` 单点直买零回退瓶颈
- **问题描述**：全系统第一大单一失败桶是 **`14_B2_SINGLE_CLICK_PLAUSIBLE_DISTRACTOR_NO_BACKTRACK`（242 题 = 18.02%）**：目标排在第 2–15 名，首屏第 1 名干扰项标题与价格区间完全合理（`r_category=1, r_price=1`）；由于冻结 Teacher 数据中 **97.5% 首点即目标**，学生从未见过“点进第 1 个商品发现细粒度属性/规格不符 → 点 `< prev` 返回列表 → 点验第 2/3 个候选”的恢复轨迹！连 27B 零样本的多商品点验率也仅有 13.3%，导致两者的 `clicked_target_rate` 共同卡在 ~50% 天花板。
- **改进设计（为什么不能靠普通 Teacher 从头采样？）**：
  - 若让 Teacher 从 Turn 1 重新采样，Teacher 高概率又会直接点中目标，继续产出单点直达轨迹；
  - **正确做法（On-Policy Prefix DAgger）**：在 TRAIN 集上取 E1 学生模型点进**非目标候选商品详情页**的真实中间状态 `(Turn 1..2)` 作为强制前缀，让强 Teacher（或带离线真值引导、但生成自然推理链的专家策略）从该非目标详情页开始续写：查看 `features`/规格 → 在 `Thought` 中指出哪项 Persona 需求不匹配 → 执行 `click[< prev]` → 在结果列表选择下一高匹配候选直至买对！
  - 仅需 **400–600 条**此类反事实回退恢复轨迹混入 SFT v2，即可教会 8B 模型何时该怀疑当前候选并执行 `< prev`。

---

### PB-10：首轮搜索查询的排位精度优化（Rank-1 Precision Engineering）
- **问题描述**：`02_search_rank_click_decay.csv` 揭示：在目标曝光的前提下，目标排在 **Rank 1** 时 E1 成功率达 **39.41%**，排在 **Rank 2–3** 降至 **30.80%**，排在 **Rank 4–10** 降至 **25.00%**，排在 **Rank 11–20** 暴跌至 **15.25%**，另有 **188 题（14.0%）** 目标完全未进前 20/150。虽然 E1 首轮查询已使用 Persona 词的比例达 95.8%，但常混入泛化品牌偏好（如 Persona 写偏好 COS/UR，实际目标是周六福工作服西装）或价格数字词（`"500元以内"` 在 Lucene BM25 中反而匹配大量标题含促销字样的杂牌商品，稀释核心品类+属性词权重！）。
- **改进设计**：利用本机 CPU 可直接调用的离线 Lucene 索引（零 GPU、零 API！），对 TRAIN 任务做 **BM25 查询词消融分析**：量化“剔除预算数字词 (`500元以内`)”、“优先提取 `最近14天搜索关键词` 中的名词短语 vs `兴趣偏好.品牌偏好`”对 `Recall@1` / `MRR@20` 的真实提升，再固化为查询构造准则与训练示范。

---

### PB-11 & PB-12：环境协议扩展（`show_attrs`）与下一代 Online RL（GRPO v2 启动门禁）
- **PB-11（`show_attrs=True` 探索）**：`web_agent_text_env.py:112` 默认隐藏结构化 `Attributes` 子页，仅能作为“环境增强新赛道”单独汇报，绝不可与标准 `ShopSimulator` 协议混比。
- **PB-12（Online GRPO v2 启动前置条件——未满足前严禁盲目烧卡！）**：
  Phase I 的 50 步 GRPO 之所以耗费近百卡时仅产生 `‖ΔW‖_F ≈ 0.012`（`+1.12pp, p=0.34`），是因为五大结构性失血点并存。**只有在完成以下 5 项前置改造后，才值得启动 Phase II Online RL**：
  1. 已完成 **PB-02 / PB-03 / PB-04 / PB-06**（日志齐全、TRAIN `price_upper` 确定性固定、`<think>` 对齐、子页误点软恢复）；
  2. 已完成 **PB-05 + PB-07 + PB-09**（SFT v2 冷启动基座已具备多规格勾选与 `< prev` 回退动作原语——RL 只能放大已有概率质量的组合动作，很难在 30 步稀疏奖励下从零发明回退比价策略！）；
  3. **难度过滤课程调度**：从 TRAIN 池剔除 SFT v2 `8/8` 全对的简单题（消除 80.5% 简单重叠题导致的零方差浪费）与真实欠定不可解题，聚焦 `0.125 <= p_succ <= 0.75` 的多规格/Rank 2–10 高信息量任务；
  4. **损失与奖励塑形修正**：采用序列级或固定步数归一化替代长轨迹惩罚型逐 token 平均（`EA-06`），评估引入微弱中间信号或 `Ralpha (alpha=0.7)` 缓解纯二元/乘积稀疏性，并合理放大有效更新步长/预算（如 `lr=3e-6..5e-6` 或 `num_iterations=2` 带真实 PPO clip）；
  5. **Rollout 工程加速**：启用跨轮 `past_key_values` 增量推理 + 同组 `G=8` batch generation（利用已有 `MAX_SESSIONS=32`），将单步 rollout 耗时压缩 3–5 倍。
