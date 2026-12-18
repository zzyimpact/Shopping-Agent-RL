# Phase II — Stage A3.1-Prep：Student State Expansion & Final Quality Fixes 权威报告

- **阶段身份**：Phase II — **A3.1-Prep（WP1 遗留质量小修 + WP2 真实 E1 学生状态扩展 + WP3 原生轨迹验真与候选状态盘点）**
- **基线提交**：`main@d8ae1a2`（基于 Stage A3.0 收尾基线，零修改 Phase I 冻结合同、Phase II 冻结数据划分、Harness V2.2 冻结基线与既有 A1/A2/A3.0 只读原生资产）
- **当前停止门禁**：**STOPPED AT A3.1-PREP REVIEW GATE**（未启动 α/δ/γ 正式 Teacher 生产、历史 Tier 1 批量审核、A3.2 扩量或 A4a 训练；未自主冻结 A3.1 正式配额与 SFT-V2 训练配比）
- **核心结论速览**：
  1. **WP1 遗留质量闭环**：Teacher CLI v2.1 将完整观测 JSON 文件 SHA-256（`obs_file_sha256`）与 `session_id`、`next_teacher_step`、`messages`、`observation`、`available_actions` 强制绑定，彻底移除生产路径 `--allow-missing-obs-ack` 跳过开关（`14/14` 专项单测通过）；独立复核并单轮掩码 Case 012 回归轨 Teacher T0（`full -> partial`，不改写原生输出）；建立三类结构化 Caveat（`style` / `efficiency` / `substantive_evidence`）代码级 fail-closed 门禁，并定向拦截了 `a1_self_hv_011` T3 与 `a1_self_hv_019` T6 两处实质事实/约束错误。
  2. **WP2 真实学生状态扩展（本地 Apple M5 Pro GPU, MLX 8-bit）**：在 rollout 前冻结首批 120 题 + 预留 30 题合法官方 SP 清单（60% 非冻结 SFT + 40% 冻结 SFT，含 `reserve_52` 零历史 Teacher 尝试池，全 9 类目均衡，与 A1-48 及同簇零重叠，`0` 治理违规）。首批 120 题完成后获得 `53` 道独立失败题（略低于 `~55` 参考线且 `G_query_rewrite` 仅 10 题），按授权自动触发预冻结 30 题补充，最终完成 **`150/150` 独立任务 K=1 采样（总耗时 `50.85 min`，`0` 基础设施异常，峰值显存 `13.40 GB`）**。
  3. **WP3 验真与候选供给盘点**：全量 150 轨（`803` 生成轮）完整性、零治理违规、零真值泄漏与 Harness V2.2 哈希 `100%` 校验通过；抽检 16 例 A/B/C/G 优先候选均在本地 CPU 达成 **`16/16 verified_exact`** 精确前缀重放。新增 **`67` 道独立失败任务（`104` 个初步候选分叉点：`A=24 / B=37 / C=28 / G=15`）**、**`83` 道独立成功任务（含 `78` 例果断直购、`40` 例非平凡成功行为，均标注为未经审核的盘点候选）**；叠加 A1 剩余未用 **`18` 道独立失败任务**后，合计形成 **`85` 道全新可用独立失败任务池**，为后续 A3.1 正式生产方案讨论提供充分实证基础。

---

## 一、WP1：极小范围遗留质量修正（不扩展为大规模重构）

### 1.1 完整观测包全文件哈希验真（`scripts/phase2/sft_v2_teacher_cli.py`）

针对 Stage A3.0 审核指出的 `verify_observation_file_integrity()` 仅校验内部 `observation` 字段、未对完整 JSON 文件内的历史 `messages` 与 `available_actions` 实施同等强度防篡改校验（在 Case 003 中当前观测仅 595 字节而完整文件达 10,914 字节，商品标题位于历史 `messages` 中），完成以下小范围加固：

1. **全文件 SHA-256 绑定会话、轮次与交付记录**：
   - `write_and_verify_observation_file()` 在原子写盘后回读整文件字节流，计算并校验 `file_sha256`（完整观测 JSON 包哈希）与 `file_utf8_bytes`，同时校验内部 `observation_sha256`、`available_actions_sha256` 与 `messages_sha256`（及 `messages_count`、启动包末条消息与 `observation` 一致性）。
   - `cmd_start` 与 `cmd_step` 将 `current_observation_file_sha256`、`current_observation_file_utf8_bytes`、`current_available_actions_sha256`、`current_messages_sha256`、`current_delivery_kind`、`current_delivery_step` 与初始 `start_observation_delivery` 持久绑定至会话状态。
2. **步进前全包完整性校验与防旧/跨会话绕过**：
   - 每次 `step` 执行前，必须校验**当前待执行轮完整观测文件**以及**初始 `turn_000_start.json` 历史消息包**的磁盘字节 SHA-256、白名单键名、会话 ID、轮次绑定与内部摘要一致性。
   - `verify_obs_ack()` 要求显式传入 `--ack-obs-file-sha256`（`--ack-obs-sha256` 仅保留作兼容别名，同样强制比对完整 `obs_file_sha256`），拒绝缺失值、格式非法值（少于 16 位小写十六进制）、**仅传入内部 `observation_sha256`**、**旧轮次 `obs_file_sha256`** 以及**其他会话的 `obs_file_sha256`**（即使两会话 `observation` 文本完全相同，因 `session_id` 不同文件哈希亦必然不同）。
3. **禁止生产路径跳过校验**：
   - 从 `sft_v2_teacher_cli.py` 命令行参数解析器中彻底移除 `--allow-missing-obs-ack`；在 `cmd_step` 内部亦保留编程调用级 fail-closed 拒绝，杜绝任何调试开关绕过。
4. **交付方式与证明边界诚实声明**：
   - 继续保持全量文件交付方案，未启用短观测内联混合优化；
   - 在代码与每轮记录（`obs_integrity_scope_note`）中明确区分：**完整文件 SHA-256 提供的是密码学级“磁盘文件未截断/未篡改且交付回执绑定当前会话轮次”的完整性证明，而非 Teacher 语义层面已逐字阅读并正确理解所有信息的证明**（语义理解仍须由独立盲审与过程质量规范校验）。
5. **回归测试覆盖**：
   - 在 [`tests/phase2/test_stage_a3_0_quality_patch.py`](../../tests/phase2/test_stage_a3_0_quality_patch.py) 新增完整正常/篡改回归测试，实测拦截：仅篡改历史 `messages[1]`（`observation` 完全不变，模拟 Case 003）、仅篡改 `available_actions`、提交内部 `observation_sha256`、重放上一轮旧文件哈希、跨会话哈希重放，以及命令行/代码传入 `--allow-missing-obs-ack`。`test_stage_a3_0_quality_patch.py` + `test_sft_v2_engineering.py` 全部通过（**`14/14 passed`**）。

### 1.2 Case 012 新回归轨（`delta_case_a2_012_47f04862`）审核修正

依据完整原生观测（`experiments/phase2/stage_a3_0/obs_views/delta_case_a2_012_47f04862/turn_000_start.json`）与原生会话记录（`delta_case_a2_012_47f04862.json`，只读未改）独立复核全部 6 轮 Teacher 决策：

- **Teacher T0（assistant 3 / env turn 4）**：
  - **Action 判定（正确）**：`click[500ml]` 显式补全未选单值规格组，完全合理。
  - **Thought 判定（证据不足，违反准则 3）**：页面当时仅选中 `规格描述`，总净含量 `500ml` 尚未点击，页面明确警示“仅展示单个规格组的参考标价，并非叠加总价或最终结算价”，但 Thought 仍断言 `单项参考标价为89元（商品区间价89.0至246.0元），符合用户当前不超过100元的预算与包装要求`（随后点击 `500ml` 页面即跳价至 `246` 元）。
  - **处理方式**：**严禁修改原生 Teacher 文本**；在非破坏性修订账本 `rev2.1` 中将 Teacher T0（assistant 3）显式掩码（`turn_loss_mask[3] = False`），将该轨由 `full_supervision_candidate` 降级为 `partial_supervision_candidate`（保留干净的 Teacher T1–T5 局部监督，含 T1/T5 正确的价格不确定性表达），不再将其无限定地称为“零瑕疵完整监督标杆”；同时保留其 T1–T4 连续核验空 `features` 与 `description` 子页的 4 步效率 Caveat，并将母库中仅监督 T0 的派生单步视图同步降级为 `needs_repair`。

### 1.3 三类 Caveat 最小结构化门禁与定向检查

在 [`src/training/sft_v2_data.py`](../../src/training/sft_v2_data.py) 新增结构化三类 Caveat 分类与代码级 fail-closed 门禁（向后兼容旧 `audit_caveats`）：

| Caveat 类别 | 定义边界 | 监督准入规则 |
|---|---|---|
| `style` | 表达风格、轻微措辞修饰、单规格组未重复申明非结算价、可追溯 M1 格式去引号 | 允许标注保留并进入监督 |
| `efficiency` | 行为效率类（如多 1–4 步有界子页核验、有界比价或重搜，无元任务泄漏与事实错误） | 允许标注保留，供后续配比控制 |
| `substantive_evidence` | 实质事实、用户显式硬约束或价格/因果证据错误 | **fail-closed 禁止作为轻微 caveat 直接放行**；代码门禁强制要求对应轮次已掩码（`turn_loss_mask[k] == False`）或整轨降级 `needs_repair` |

对 A3.0 试点入选 22 条记录中的 15 条带 Caveat 记录进行定向核查（不启动新一轮全量复审），共定位 **3 处实质事实/约束/证据缺陷**并全部以单轮掩码处理（零原生文本改写）：
1. `sftv2_a3_0_reg_delta_case_a2_012`（assistant 3 / Teacher T0）：价格过度断言 → 掩码 T0，`full -> partial`；
2. `sftv2_a1self_a1_self_hv_011`（assistant 3）：页面标题为 `适配Doiiz多自在`（第三方适配刷头），Thought 误述为 `品牌为多自在` → 单轮掩码 T3（保留干净的 T2/T4/T5，维持 `partial`）；
3. `sftv2_a1self_a1_self_hv_019`（assistant 6）：用户显式预算 `1600元以内`、商品售价 `1598元`，Thought 混写为 `符合预算（1598元以内）` → 单轮掩码 T6 并恢复该轮原生未改写文本，`full -> partial`（保留干净的 T0–T5）。

其余 12 条带 Caveat 记录经逐条核验均属于 `style`（共 14 项 / 12 样本）或 `efficiency`（共 5 项 / 4 样本）；其中 `sftv2_a2_delta_case_a2_010` 将标题 `德国超皇007` 对应 `德国进口` 归为轻度电商标题简称映射（`style`），并显式标注供后续复核参考。

### 1.4 修订试点投影（`rev2.1`）vs A3.0（`rev2`）CPU Dry-Run 对比

所有修订产物落盘于独立目录 [`experiments/phase2/stage_a3_1_prep/wp1_quality_fixes/`](../../experiments/phase2/stage_a3_1_prep/wp1_quality_fixes/)，原 A3.0 `stage_a3_0/` 目录保持 100% 只读未改。执行 `scripts/phase2/train_sft_v2.py --dry-run` 对比如下：

| 指标 | A3.0 试点视图（`rev2`） | A3.1-Prep 修订视图（`rev2.1`） | 差值（`rev2.1 − rev2`） |
|---|---:|---:|---:|
| 独立任务 / 训练样本 / 原生谱系 | 22 / 22 / 22 | 22 / 22 / 22 | 0 |
| `full_supervision_candidate` | 11 | **9** | **-2**（Case 012 reg、`hv_019` 降级） |
| `partial_supervision_candidate` | 11 | **13** | **+2** |
| 有效监督轮数 | 75 | **72** | **-3** |
| 有效监督 Token 数 | 9,523 | **9,111** | **-412** |
| 总输入 Token 数 | 123,751 | **123,317** | **-434** |
| 输入/监督 Token 比 | 12.99× | **13.53×** | +0.54× |
| 结构化 Caveat 分布（条 / 样本） | 未分三类（15 样本） | `style` 14(12) / `efficiency` 5(4) / `substantive_evidence` 3(3, **100% 已掩码**) | 未掩码实质缺陷 = **0** |
| 治理违规 / 超长拒绝 | 0 / 0 | **0 / 0** | 0 |

---

## 二、WP2：真实 E1 学生状态扩展（任务治理与 Apple M5 Pro GPU 采样）

### 2.1 推理与环境配置（完全延续 A1 已验证 E1 路径）

| 配置项 | 实测落盘身份 |
|---|---|
| 模型与量化 | `Qwen3-8B` + Phase I 正式 E1 LoRA 合并后 MLX 8-bit（`group_size=64`，`/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-mlx-q8`，`adapter_model_sha256=7669546d...`，`mlx_index_sha256=7a677413...`） |
| 运行栈与硬件 | Apple M5 Pro（24 GB 统一内存），`.venv-mlx-gpu`（`mlx 0.32.5`, `mlx-lm 0.32.2`, `enable_prefix_cache=True`） |
| 解码参数 | `temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, do_sample=True, max_new_tokens=512, max_context_tokens=32768, enable_thinking=False` |
| Harness 与环境 | 冻结 Harness V2.2 `v2.2-v2_default`（M5 关闭，`harness_config_sha256=7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9`）；本地单线程 V2 CPU ShopSimulator（`--protocol-version v2 --train-seed 1`，不挂载 Dev Overlay） |
| 采样与预算 | `K=1` / 题，`max_action_steps=30`，`env_seed=1`，`sampling_seed = 2001 + manifest_index`；使用零行为改动 `TimedPolicyProxy` 记录逐轮推理耗时与 Token 消耗 |

### 2.2 任务选择、历史接触分层与前置冻结治理

从官方合法训练池 `train_pool_v2_official_sp`（`available_train_pool`）中，严格剔除：A1 48 道探针题（`48`）、A1 同标题簇兄弟题（`1`）、结构不洁题、`any_underspecified=True` 题，以及注册表带 `quality_flags=truly_underspecified_official_persona` 的 `16` 道题，在剩余 `2,862` 道高洁净未探针官方 SP 池中，于 rollout 启动前以固定种子 `20261218` 冻结 **首批 120 题**（[`batch1_manifest_120.json`](../../experiments/phase2/stage_a3_1_prep/wp2_manifests/batch1_manifest_120.json)）与 **预留 30 题**（[`reserve_manifest_30.json`](../../experiments/phase2/stage_a3_1_prep/wp2_manifests/reserve_manifest_30.json)）：

- **严格 60% 非冻结 SFT + 40% 冻结 SFT 分层**，且明确区分历史接触来源、避免扎堆历史 Teacher 全败极端难题：
  - **非冻结 SFT（`90/150 = 60.0%`：Batch-1 `72` + Reserve `18`）**：
    - `reserve_52` 零历史 Teacher 尝试池（`in_teacher_sp_raw=False, n_teacher_sp_attempts=0`）：`18 + 6 = 24` 题；
    - `gate_rejected_14`（历史 Teacher V1 成功仅因 Phase I 门禁未入训）：`6 + 2 = 8` 题；
    - `teacher_failed_598`（限定历史尝试 `<= 5` 次，规避 >10 次极端死题，按多规格/跳价、中难检索 rank≥2/None、rank=1 均衡抽取）：`48 + 10 = 58` 题（仅占 150 题的 `38.7%`）。
  - **冻结 SFT 合法训练池（`60/150 = 40.0%`：Batch-1 `48` + Reserve `12`）**：按多规格/跳价（`23`）、中难检索（`19`）、rank=1 常规（`18`）均衡抽取；全量 150 题仅 `9` 题曾入 `grpo_u50`（`6.0%`），其余 `141` 题（`94.0%`）未接触 RL。
- **全类目与难度均衡**：9 大中文类目每类 `13–21` 题；含多规格 `46` 题、价格跳变风险 `55` 题、单值规格组 `44` 题、仅画像规格 `56` 题、blind_kw0 rank=1 / 2–5 / ≥6或缺失 分别为 `84 / 37 / 29` 题。
- **治理校验**：经 `assert_sft_v2_task_ids_allowed` 验证，150 题 **`0` 治理违规**（`0` Dev/Test/Holdout/Hard-Slice/Pilot-30/single-unallocated）、`0` 重复任务、`0` 重复 `title_cluster_id`、`0` 与 A1-48 及同簇重叠。

### 2.3 冒烟、首批与预留批次执行实况

| 阶段 | 题量 | 成功 / 失败 | 基础设施异常 | 总耗时 | 均耗 / 轨 | 峰值显存 | 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| 基础设施冒烟（Batch-1 前 8 题） | 8 | 4 / 4 | 0 | 2.37 min | 17.8 s | 10.51 GB | 计入 Batch-1 120 题配额内，逐轮字段校验通过 |
| Batch-1 续跑（剩余 112 题） | 112 | 63 / 49 | 0 | 39.32 min | 21.1 s | 13.40 GB | 首批 120 题合计：67 胜 / **53 败**（`55.83%`） |
| 触发预留 Reserve-30 | 30 | 16 / 14 | 0 | 9.17 min | 18.3 s | 11.24 GB | 因首批仅 53 败（< 55 参考线）且 G 类仅 10 题，按授权自动启用 |
| **总计（WP2 完整采集）** | **150** | **83 / 67** | **0** | **50.85 min** | **20.34 s** | **13.40 GB** | `177.0` 轨/小时；完成后已关闭 56112 环境服务，零残留进程 |

---

## 三、WP3：原生轨迹验真、全面统计与初步候选状态盘点

### 3.1 全量原生轨迹验真

核查报告落盘于 [`native_integrity_verification.json`](../../experiments/phase2/stage_a3_1_prep/wp3_inventory_150/native_integrity_verification.json)：
- `150/150` 独立任务全部完成，`0` 缺失、`0` 重复、`0` 计划外任务、`0` 基础设施异常；
- `803` 个生成轮全部具备完整 `raw_model_response`、`raw_extracted_action`、`normalized_action`、`executed_action`、`policy_observation_raw/sent`、`available_actions`、`tracker_state_snapshot` 与 `turn_gen_time_s`；
- `150/150` `harness_config_sha256` 严格匹配冻结 V2.2（`7b12670c...`）；`0` 评测真值/目标泄露（`assert_no_evaluator_leakage`）；`0` 治理违规；
- **优先候选 CPU 精确重放抽检**：对覆盖 A/B/C/G 四类的 **16 例优先候选**在真实本地 CPU V2 环境中执行 `replay_to_branch(..., replay_mode="raw_responses")`，结果 **`16/16 verified_exact`**（单例重放 `0.023–0.062s`，`0` 字段差异）。

### 3.2 核心汇总统计与分源分层表现

#### （1）总体指标、长度与延迟
- **成功率与终局状态**：`83/150 = 55.33%` 成功，`67/150 = 44.67%` 策略失败（`0` 基础设施失败）；状态分布：`success=83`、`terminal_unsuccessful=64`、`max_steps=2`、`loop_aborted=1`；均值 `R_finish=0.9800`、`R_option=0.6267`、`R_price=0.9000`。
- **步数分布**：环境执行步数中位 `4.0`、均值 `5.21`、P90 `7.0`、P95 `10.0`、最大 `30`（4 步占 `98/150 = 65.3%`，5 步占 `29/150 = 19.3%`）；模型生成轮数均值 `5.35`（总计 `803` 轮）。
- **长度与耗时**：单轮 Thought 长度中位 `96` 字 / 均值 `99.9` 字（P95 `158`）；Action 长度中位 `19` 字 / 均值 `18.8` 字；单轮生成 Token 均值 `86.87`；单轨总输入 Token 均值 `23,496.5`；单轮 GPU 推理延迟中位 `3.59s` / 均值 `3.77s` / P95 `5.93s`；单轨总耗时中位 `15.77s` / 均值 `20.34s`（其中环境等待仅 `0.15s/轨`）；峰值显存中位 `9.77 GB` / P95 `10.60 GB` / 最大 `13.40 GB`。
- **Harness 干预与交互行为**：本地干预触发 `8` 轨共 `22` 次（`soft_invalid_recovery=10`、`blocked_repeat_search=10`、`blocked_redundant_reclick=1`、`blocked_repeat_search_exhausted=1`），`M1` 规范化 `0` 次；重复搜索 `10` 轨（`24` 次）、多词查询改写 `7` 轨、回退 `17` 轨（`51` 次）、多商品浏览 `10` 轨、子页访问仅 `2` 轨（`4` 次）——**再次印证 E1 高度倾向 4–5 步快速收束、极少主动回退改写或多品对比的固有行为分布**。

#### （2）按历史来源与难度分层成功率

| 维度与分组 | 题数 | 成功 | 失败 | 成功率 | 均步数 | 均耗时 (s) |
|---|---:|---:|---:|---:|---:|---:|
| **非冻结 SFT 合计** | **90** | **42** | **48** | **46.67%** | 5.44 | 21.89 |
| ↳ `reserve_52`（零历史 Teacher 尝试） | 24 | 16 | 8 | 66.67% | 4.46 | 15.74 |
| ↳ `gate_rejected_14`（Teacher V1 曾胜） | 8 | 7 | 1 | 87.50% | 4.12 | 15.85 |
| ↳ `teacher_failed_598`（历史 Teacher 失败） | 58 | 19 | 39 | **32.76%** | 6.03 | 25.26 |
| **冻结 SFT 合计（`frozen_sft_2659`）** | **60** | **41** | **19** | **68.33%** | 4.85 | 18.02 |
| 多规格 (`multi_opt`) vs 单规格 (`single_opt`) | 46 / 104 | 19 / 64 | 27 / 40 | **41.30%** vs 61.54% | 5.85 / 4.92 | 22.56 / 19.36 |
| 跳价风险 (`opt_exceeds_budget`) vs 无跳价 | 55 / 95 | 27 / 56 | 28 / 39 | **49.09%** vs 58.95% | 5.42 / 5.08 | 22.12 / 19.31 |
| 仅画像规格 (`persona_only_opt`) vs 显式/无 | 56 / 94 | 26 / 57 | 30 / 37 | **46.43%** vs 60.64% | 5.62 / 4.96 | 22.84 / 18.85 |
| 盲搜排名 `rank=1` / `2–5` / `≥6或未召回` | 84 / 37 / 29 | 53 / 20 / 10 | 31 / 17 / 19 | **63.10% / 54.05% / 34.48%** | 5.44 / 4.70 / 5.17 | 21.61 / 17.35 / 20.48 |

> **关键发现**：未接触过历史 SFT 与历史 Teacher 的 `reserve_52` 池上，E1 取得 `66.67% (16/24)` 成功率，与 `frozen_sft_2659`（`68.33%`）非常接近；真正拉低非冻结池整体成功率的是 `teacher_failed_598`（`32.76%`, 贡献 `39/67 = 58.2%` 的独立失败任务），而 `frozen_sft_2659` 在检索困难（`sft_seen_retrieval_mid_hard` 仅 `42.11%`）与多规格切片仍稳定暴露 `19` 道残余失败任务。

#### （3）失败机理分布（67 道独立失败任务）
- `target_reached_option_error`（到达目标商品后错选/漏选规格）：**26 题（38.8%）**
- `wrong_product_target_visible_on_p1`（目标已在列表可见却误买错品）：**22 题（32.8%）**
- `wrong_product_search_recall_miss`（首搜未召回目标且随后误买错品）：**15 题（22.4%）**
- `recalled_but_timeout_or_loop`（已召回但循环/超时未收束）：**2 题（3.0%）**
- `reached_target_then_abandoned`（已到目标后误弃改买错品）：**1 题（1.5%）**
- `target_reached_timeout_or_abort`（到达目标后超时/中止）：**1 题（1.5%）**

#### （4）与 Stage A1 E1 探针的描述性对比（口径差异声明）
> **严谨口径声明**：本轮为严格 `K=1` 采样且任务构成更均衡（60%/40% 含 `reserve_52` 与 `gate_rejected_14`），而 A1 为 48 题高难偏置池（67% 非 SFT 偏 `teacher_failed`）且 24 题执行了 `K=1..4`。**以下对比仅供描述性参考，不得由本轮 `K=1` 样本推断 Pass@4。**

| 指标 | Stage A1 E1（48 题 K=1 / 120 轨 K=1..4） | Stage A3.1-Prep E1（150 题 K=1） |
|---|---|---|
| Pass@1 成功率 | 43.75%（21/48） | 55.33%（83/150） |
| 均环境步数 / 均生成 Token / 均 Thought 字数 | 5.88 步 / 83.3 tok / 98.7 字 | 5.21 步 / 86.9 tok / 99.9 字 |
| 均单轨耗时 / 吞吐 / 峰值显存上限 | 22.15 s / 162.5 轨/h / 13.04 GB | 20.34 s / 177.0 轨/h / 13.40 GB |

### 3.3 初步候选分叉状态盘点（严格区分候选分叉点数 vs 独立任务数）

> **非认证声明**：[`preliminary_candidate_state_catalog.json`](../../experiments/phase2/stage_a3_1_prep/wp3_inventory_150/preliminary_candidate_state_catalog.json) 为初步机械盘点目录，离线 target 位置仅用于后验案例归类，绝未注入学生推理或 Teacher 决策视图；所有候选均标注 `preliminary_candidate_unaudited` 或 `unaudited_student_success_inventory_only`，**未认证为正式 SFT-V2 监督数据**。

| 候选状态类别 | 候选分叉点 / 条目数 | 覆盖独立任务数 | 来源与典型形态说明 |
|---|---:|---:|---|
| **A：列表页精准选品（`A_list_selection`）** | 24 | **24** | 22 例目标已在首屏可见却误点错品 + 2 例已召回却循环超时 |
| **B：错品识别及恢复（`B_item_verification_recovery`）** | 37 | **37** | 22 例入错品页需识别 `< prev` 切回首屏目标 + 15 例入错品页需否定并回退重搜（与 A/G 共享同一来源任务时已保留统一 `task_id`） |
| **C：购前规格/属性/价格/停止决策（`C_pre_purchase_decision`）** | 28 | **28** | 26 例已达目标但规格漏选/错选 + 1 例到目标后误弃 + 1 例到目标后中止 |
| **G：查询改写（`G_query_rewrite`）** | 15 | **15** | 15 例首搜含价格词等噪声致 Lucene 未召回目标（如 `search[美式黑咖啡浓缩咖啡液 隅田川 30元]`），需回退改写 |
| **合理学生原动作对照（失败轨内部）** | 79 轮 | **52** | 明确体现“终局失败 ≠ 前序每步都错”（如 `713828674756` 前 3 轮搜品与进目标页完全正确，仅后段规格决策失误） |
| **无法确定合理分叉点的诊断案例** | 0 | **0** | 全部 67 例失败轨均具明确机械分叉定位；其中 3 例非终局中止轨（`692829827282` 等）在正式生产前仍建议人工复核具体截断轮 |
| **失败候选分叉点合计（去重任务）** | **104** | **67** | 一道任务允许挂载多个分叉点（如误买错品同时提供 A 列表选品与 B 错品回退），正式生产须按 `task_id` / `source_lineage_id` 避免重复加权 |

### 3.4 新增 83 条成功轨迹的保留价值盘点（防过度探索的关键来源）

83 条独立成功轨迹（未经语义审核，**暂不直接入训**）呈现出高价值的“果断收束 + 必要核验”谱系：
- **首屏直接精准选品（`76` 题）**：其中 **`35` 题为首屏非第一位（`rank >= 2`）一次精准选中目标**，覆盖全 9 个类目，具备极佳的列表判别多样性；
- **必要规格/跳价显式选择（`47` 题）**：命中多规格、价格跳变风险或单值规格组且显式选对规格；
- **证据充分时果断直购（`78` 题）**：`<= 5` 步、零子页/零回退/零干预干净收束，是后续防止 Teacher 过度探索（抑制多余子页查验与冗余比价）的核心负偏置对照候选；
- **非平凡真实成功行为（`40` 题，含 `5` 题强多步恢复/改写）**：
  - 错首品/超预算规格主动回退恢复并多品对比：`913163124438`（`reserve_52` 零接触题，10 步：选十支装见 168 元超 60 元预算 → 返回对比他品 → 回到目标改选一支装下单）、`837987833992`（7 步：遇 299 元超 190 元预算错品退回改选目标）；
  - 查询改写成功：`683543218488`（7 步）、`803661820028`（6 步）、`928006558580`（9 步：重复搜索触发 Harness M4 `blocked_repeat_search` 软拦截后，成功补全型号 `JT042` 命中并完成双规格下单——亦证明学生成功轨前段可能含冗余动作，须经局部掩码与语义审核，绝不可整轨直入监督）。

---

## 四、面向后续 A3.1 正式生产的可决策证据（逐项回答 §5.4 八项问题）

1. **新增采样实际获得多少独立失败任务和潜在高价值错误前缀？**
   - 本轮 150 道新合法独立任务共获得 **`67` 道独立失败任务**、**`104` 个初步候选分叉点**（含 `16/16` CPU 精确重放抽检通过）；叠加 A1 未用 `18` 道独立失败任务后，总计可动用 **`85` 道独立未用失败任务**。
2. **A/B/C/G 各行为类别的供给如何？**
   - 新增 67 败题分布为：**`A=24`、`B=37`、`C=28`、`G=15`**（注：22 道“首屏可见却买错品”任务同时提供 A 与 B 两类分叉点；15 道“首搜漏召回买错品”任务同时提供 G 与 B 两类分叉点，正式选点时须按独立任务互斥分配以避免同题冲突）。
3. **首屏精准选品与直接收束对照是否具备足够多样性？**
   - **充分**。83 道新增成功任务中，有 `76` 道首屏直选正确商品（含 `35` 道非首位 `rank >= 2` 精准选品）、`78` 道 `<= 5` 步果断直购无过度探索、`47` 道多规格/跳价显式选择，覆盖全部 9 个商品类目与 `frozen_sft`/`reserve_52`/`teacher_failed` 多来源。
4. **新增成功轨迹中是否存在值得审核的非平凡行为？**
   - **存在**。共识别 `40` 道含非平凡特征的成功轨迹（含 `35` 道首屏非 Top-1 精准选品、`3` 道多词查询改写成功、`2` 道错品/超预算回退并多品对比成功、`1` 道 M4 拦截后改写恢复成功）。如前所述，`913163124438` 与 `928006558580` 等案例前段仍可能含绕路或重复搜，建议作为后续局部语义审核与 Turn-Mask 候选，不直接整轨入训。
5. **原有 18 道剩余失败任务能如何补充新数据？**
   - 经精确对账，Stage A1 共 38 道 E0/E1 失败题，A2 试点使用 20 道，剩余 **18 道未用独立失败任务**（其中 `14` 道含 E1 失败、`15` 道已在 `wp4_curated_error_prefixes_for_a2.json` 中完成前缀建档，另 `3` 道为 A1 E0 独有失败）。按失败机理分布为：`wrong_product_target_visible_on_p1=8`、`wrong_product_search_recall_miss=4`、`recalled_but_timeout_or_loop=2`、`target_reached_option_error=2`、`search_recall_deficit_timeout=1`、`target_reached_subpage_loop_timeout=1`。这 18 题可直接将 **`G_query_rewrite`（含召回缺失）独立任务供给从 `15` 扩充至 `20`**（+5 题），并补齐 1 例宝贵的子页死循环停止案例（本轮新增 E1 150 题中子页循环为 0 例）。
6. **哪些前缀适合未来 α，哪些更适合 δ，哪些需要进一步讨论？**
   - **较适合 α（单步纠偏）**：目标已到达且仅差关键规格/购前决策的 `C` 类（`26` 题中的单步补选/改选场景）与首屏目标清晰可见的 `A` 类（`22` 题），单步即可给出精准决策示范且上下文成本最低；
   - **较适合 δ（多步闭环恢复）**：必须先否定错品再返回列表或改写搜索的 `B` 类（`37` 题）与 `G` 类查询改写（`15` 题 + A1 剩余 `5` 题），以及到达目标后误弃/超时的 `4` 题，需要真实多步环境反馈闭环验证能否最终买对；
   - **需后续讨论裁决**：对同一道“首屏可见但买错品”任务（22 题），究竟采用列表页 `A` 点做 α/δ，还是错品页 `B` 点做 δ（以及是否允许同任务分源不重复入训的消融对照），建议留待正式生产配额讨论决定。
7. **是否还有明确的行为类别供给缺口？**
   - **两处温和结构性缺口需诚实披露**：
     1. **E1 自身产生的“到达目标后子页死循环（`target_reached_subpage_loop_timeout`）”极少**（本轮 150 题为 `0` 例，仅 A1 剩余 18 题中存 `1` 例；该病理在 V2.2 全量基线中主要出现在 E0 上）；
     2. **高难 `G_query_rewrite` 绝对题量相对最紧**（本轮 15 题 + A1 剩余 5 题 = `20` 题，虽已足够支撑首轮 A3.1 生产，但若后续 A3.2 计划大规模强化查询改写，可能需要针对 `blind_kw0_rank >= 6/None` 切片做定向补充）。
   - 其余 `A`/`B`/`C` 及“果断收束/首屏直选对照”供给均已十分充裕。
8. **本轮实际时间和资源消耗如何？**
   - 纯本地 Apple M5 Pro GPU 推理共耗时 **`50.85 min`**（150 题，`20.34 s/轨`，`177.0` 轨/小时，`0` 基础设施异常，峰值显存 `13.40 GB / 24 GB`）；CPU 精确重放 16 例抽检耗时 `< 1s`；全流程未消耗任何外部付费 API 或远端 GPU 算力。

---

## 五、回归测试、资产保护与未决事项

- **资产与合同保护**：Phase I 冻结合同、Phase II 冻结数据划分、Harness V2.2（`src/harness/`）及 A1/A2/A3.0 全部原生资产均保持只读未改；本轮新增 150 题治理违规 `0`；本地环境服务与 GPU 推理进程已完全关闭。
- **需留待用户与讨论助手裁决的开放事项（本轮未自主冻结）**：
  1. A3.1 正式 Teacher 生产总题量、α / δ / γ 各自配额与 A/B/C/G 行为覆盖比例；
  2. 对同时具备 A 与 B 分叉点（22 题）或 G 与 B 分叉点（15 题）的失败任务，最终优先取哪一分叉点；
  3. 本轮新增 83 道成功轨迹中“果断直购/非平凡成功”是否纳入语义审核队列，及其与历史高质量成功轨迹、新增 Teacher 轨迹在 SFT-V2 中的最终训练配比；
  4. 对于 `a2_delta_case_a2_010`（“德国超皇007”对应“德国进口”）这类轻微电商标题简称映射，后续正式生产是否维持 `style` 口径或进一步收紧为 `substantive_evidence`。

**本轮严格停止于 A3.1-Prep Review Gate，等待用户与讨论助手审阅并下达下一阶段授权。**
