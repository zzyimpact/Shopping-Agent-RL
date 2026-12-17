# Phase II Stage A3.0：工程质量补丁与试点数据复审综合报告

> **文档状态**：Stage A3.0 完整工程与研究验收主报告（停驻于 **A3.0 Review Gate**，未经负责人后续授权，不启动 A3.1 首批正式生产、A3.2 扩量生产或 A4a 训练）。  
> **基准接管点**：`main@1326bc2`（Stage A2 提交）；本轮零付费 API 调用、零远程 GPU 启动、零新增大规模 E0/E1 本地 rollout；Phase I 冻结合同、Phase II 冻结数据划分、Harness V2.2 冻结基线与全部 A1/A2 原生实验资产均保持只读未改。  
> **关联权威文档**：
> - Teacher 语义质量规范：[`TEACHER_SEMANTIC_QUALITY_SPEC.md`](TEACHER_SEMANTIC_QUALITY_SPEC.md)
> - A3 正式生产前决策备忘录：[`A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md`](A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md)
> - 修订后的 SFT-V2 工程合同（Rev 1.1）：[`SFT_V2_ENGINEERING_CONTRACT.md`](SFT_V2_ENGINEERING_CONTRACT.md)

---

## 一、对八项停止线验收问题的直接回答

| # | A3.0 停止线验收问题 | 实证回答 |
| --- | --- | --- |
| **1** | **Teacher 是否能够可靠获得完整观测？** | **是。** 定位到 A2 全部 `13/13` δ 会话在 `start` 且 `9/12` 正式会话在 `step` 均遭遇 `run_command` stdout 中段截断。新架构改用每会话受限目录 `obs_views/<session_id>/turn_XXX_*.json` 原子写入 + 写后回读 SHA-256 校验 + 紧凑 stdout（`<750 bytes`）+ `step` 强制 `--ack-obs-sha256`。在 3 例真实订阅 Agent 回归（`case_a2_003`、`005`、`012`）中，`transcript_full.jsonl` 实证 **0 次工具输出截断**、**100% `observation_file` 经 `read_file` 完整读毕（`4/4`、`9/9`、`7/7`）** 且每步通过 SHA-256 确认；`case_a2_003` 从 5 步绕路收敛为 3 步零瑕疵直达（`r_succ=1.0`）。 |
| **2** | **精确重放是否能够区分真正的验真通过与缺失验证证明？** | **是。** `sft_v2_replay.py` 彻底消除“无参考时因 `diffs==[]` 返回 `verified_exact=True`”的误导行为，显式区分 `verified_exact` / `unverified_no_reference` / `incomplete_reference` / `mismatch` / `replay_error`。重跑全部 45 前缀（原始分叉点 + 修订分叉点）：**`45/45` 原始与 `45/45` 修订分叉点均达 `verified_exact`**，逐轮及分叉点校验覆盖 **22 项字段**（含完整 `tracker_state_snapshot`、预算、干预与 seed/config SHA-256），唯一历史不可得字段（`turn.normalized_action`）显式记入 `unverifiable_fields`。 |
| **3** | **已发现的主要因果隔离和信息泄漏风险是否获得处理？** | **是（在共享文件系统边界内达到受限上下文流程隔离上限）。** `sft_v2_teacher_views.py` 改为严格结构化字段白名单（未知键 fail-closed），补齐原生前缀一致性与未来观测/分叉学生响应防泄漏校验；`sft_v2_teacher_cli.py` **彻底移除对隐藏 `task_id` 的运行时字符串扫描**，改用纯结构化键名白名单序列化，彻底消除点击 target ID 时的侧信道风险；3 例回归 Teacher 与 2 个独立盲审子代理转录审计 **`5/5` 零越界**，如实标注为 `restricted_context_procedural`（不宣称 OS 级物理隔离）。 |
| **4** | **A2 试点中的价格、属性、persona 及元任务语义问题如何修正？** | **已建立 11 条正式规范并完成全量 38 条轨迹独立盲审复审。** 在不篡改 A2 原生资产的前提下，严格按新规范产生 `9` 项降级/收紧调整（`alpha 012/017/018` 与 `a1_self_hv_014` 降级 `needs_repair`；`delta 012/017` 从 `full` 降为 `partial`；`delta 010` 与 `a1_self_hv_023` 收紧掩码；`a1_self_hv_043` 降为 `partial`），并对 `case_a2_003/005/012` 在原分叉点做有限 CLI v2 回归（`3/3` 通过独立盲审，其中 `003` 零瑕疵、`005/012` 保留显式效率 `audit_caveats`）。 |
| **5** | **SFT-V2 数据准入是否具备可靠的 fail-closed 门禁？** | **是。** 补齐 `turn_loss_mask` 严禁非布尔值（拒绝 `"false"`/`0`/`1`/`None`）、`turn_records` 缺失/错长禁止静默跳过、未打标修改监督文本拦截、无 `source_lineage_id` 拒绝静默回退、无审批 `conversion_proof` 拒绝放行 `TRAIN-single`、`master_pool_sha256`/`governance_registry_sha256` 强绑定、以及 `train_sft_v2.py` 非 dry-run 未授权强制拦截（`FORMAL_TRAINING_BLOCKED`）。新增 12 项全覆盖自动化测试全部通过。 |
| **6** | **修订后试点母库和训练视图的实际质量与构成如何？** | 修订母库 `master_pool_rev2.jsonl` 共 `48` 条。严格复审原 A2 资产视图为 **`22` 样本（`22` 独立题，`8` 完整 + `14` 局部，`63` 有效轮 / `8,021` 有效 Token，输入/监督比 `14.61×`）**；纳入 3 条 CLI v2 回归后的修订视图为 **`22` 样本（`22` 独立题，`11` 完整 + `11` 局部，`75` 有效轮 / `9,523` 有效 Token，输入/监督比 `12.99×`，`15` 条显式保留 `audit_caveats`）**，均实现 `0` 重复任务、`0` 超长、`0` 治理违规。 |
| **7** | **是否保持冻结环境、评测协议及数据治理合同不变？** | **是。** `tools/handoff.py --verify` 实证：冻结合同未改动、实验记录只追加通过、数据/权重产物未混入、密钥 0 发现、相对 HEAD 0 回归（`407 passed`）。 |
| **8** | **正式启动 A3 数据生产之前还有哪些需要项目负责人裁决的研究问题？** | 已在 [`A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md`](A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md) 整理 7 项待裁决决策（新学生 rollout 补给策略、A/B/C/G 与直接收束配额、α/δ 边界与同源派生规则、历史 Tier 1 审核深度、是否接受单模型家族盲审局限、A3.1 参考批次规模确认、CLI 效率优化优先级）。 |

---

## 二、WP-A3.0-1：Teacher CLI 完整观测修复与回归实证

### 2.1 截断根因定位（经 A2 全量 13 份 δ 转录实证）
逐条审计 Stage A2 全部 13 份 δ 子代理原始会话转录（`transcript.jsonl`）发现，**观测截断并非偶发于 `case_a2_003` 与 `case_a2_009`，而是系统性发生于全部 `13/13` δ 会话**：
1. **根因链条**：`sft_v2_teacher_cli.py` 将完整 `messages`（含系统提示词 ~1.3KB + 用户画像 ~1.5KB + 20 条商品搜索页 ~2.5KB）与重复的 `current_observation` 及缩进 JSON 格式 `available_actions` 直接打印到 stdout（`start` 约 `10–15 KB`，`step` 返回搜索列表时约 `3.5–4.5 KB`）。宿主 Agent 的 `run_command` 工具在输出超过约 `3–4 KB` 时会自动截断中段内容（`<truncated N bytes>`），并在更大输出时转储至外置临时文件；由于盲决策子代理严格遵守“禁止读取任何其他文件”的隔离指令，导致其在 `case_a2_003` 中完全丢失 `start` 中段的 `6,222 bytes`（包含首页第 1 条目标商品 `749253634247`），且 `9/12` 正式会话在 `step` 接收搜索列表时也发生中段截断（如 `case_a2_003` step 6 截断 `179 bytes`）。
2. **必须同时修复 `start`、`state` 与 `step`**：单改 `start` 无法消除 `step` 返回长搜索页或多 SKU 详情页时的中段截断。

### 2.2 修复实现（`scripts/phase2/sft_v2_teacher_cli.py` v2）
- **受限独立目录文件交付**：每次 `start`/`state`/`step` 将完整未经截断的观测包（`messages`、`observation`、`available_actions`、`observation_char_len`、`observation_utf8_bytes`、`observation_sha256`、`available_actions_sha256`、`truncated: false`）以 `tmp → os.replace` 原子写入 `<obs_dir>/<session_id>/turn_XXX_*.json`，随后立即执行**写后回读 SHA-256 与字节长度校验**，杜绝静默截断。
- **紧凑永不截断的 stdout**：CLI stdout 严格限制在 `ALLOWED_CLI_STDOUT_KEYS` 白名单内（实测 `<750 bytes`），仅返回状态摘要、文件路径与 SHA-256 校验值。
- **强闭环阅读证明（`--ack-obs-sha256`）**：Teacher 必须使用 `read_file` 完整读取 `observation_file`（支持最大 `46,080 bytes/次` 与显式分片读取，无静默中段截断），并在 `step` 提交对应 `--ack-obs-sha256`（前 16 位或完整 64 位）；CLI 在推进前同时复核磁盘观测文件未被篡改/截断与哈希确认一致。
- **零隐藏真值侧信道**：彻底删除旧版 `_emit_safe(..., forbidden_task_id=...)` 对隐藏 `task_id` 的运行时字符串扫描，改为纯结构化白名单键名校验（`ALLOWED_CLI_STDOUT_KEYS` / `ALLOWED_OBS_FILE_KEYS` + `FORBIDDEN_DECISION_KEYS` 递归禁令）；隐藏 `task_id` 永不进入输出路径，点击目标商品与点击普通商品执行 100% 相同代码路径。

### 2.3 单元测试与 3 例真实环境 δ 回归结果
- **自动化测试（[`test_stage_a3_0_quality_patch.py`](../../tests/phase2/test_stage_a3_0_quality_patch.py)）**：完整覆盖长搜索列表（40 项）、长商品详情页、多规格详情页（30 选项）、超长观测（`>40 KB` UTF-8）、`start` + 多轮 `step`、磁盘截断/篡改检测、缺失/错误 `--ack-obs-sha256` 拦截以及点击隐藏 `task_id` 零误拦与对称性。
- **真实订阅 Agent 回归（[`regression_3_isolation_and_delivery_audit.json`](../../experiments/phase2/stage_a3_0/regression_3_isolation_and_delivery_audit.json)）**：

| 回归案例 | 新 Session ID | 步数（对比 A2 旧版） | 终局 `r_succ` | 完整转录工具截断数 | `observation_file` 实读/交付 | 全步 SHA-256 确认 & 逐轮重放精确 | 隔离越界 | 子代理耗时 / 环境耗时 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`case_a2_003`** *(WP-A3.0-1 必选)* | `delta_case_a2_003_3a89fb1a` | **3 步** *(旧版 5 步绕路)* | `1.0` | **0** | **4 / 4** | **100% (`3/3`)** | **0** | `85.0s` / `0.644s` |
| **`case_a2_005`** *(元指令/多SKU回归)* | `delta_case_a2_005_1e8c6957` | **8 步** *(旧版 8 步含元词)* | `1.0` | **0** | **9 / 9** | **100% (`8/8`)** | **0** | `161.0s` / `0.832s` |
| **`case_a2_012`** *(价格认知回归)* | `delta_case_a2_012_47f04862` | **6 步** *(旧版 2 步过断)* | `1.0` | **0** | **7 / 7** | **100% (`6/6`)** | **0** | `143.0s` / `0.476s` |

> **关键观察**：`case_a2_003` 修复效果立竿见影——完整读取 `turn_000_start.json` 后直接命中首位 `749253634247` 并 3 步干净收束；`case_a2_005` 彻底消除“步数充裕”且规范表述参考标价；`case_a2_012` 彻底消除购前过度价格断言，但也展示了加强认知审慎提示后可能带来更保守的子页查验开销（`features` + `description` 共多 4 步），这一效率权衡值得在 A3 提示设计中持续跟踪。

---

## 三、WP-A3.0-2：精确重放与三视图隔离强化

### 3.1 `sft_v2_replay.py` 严格验真边界与 45 前缀重跑结果
- 改进后的 `replay_to_branch` 在无参考输入时强制返回 `verified_exact=False, verification_status="unverified_no_reference"`；在轮数不匹配或缺失关键字段时返回 `incomplete_reference`；在任何字段（包括完整 `tracker_state_snapshot`、干预、动作、观测、seed、Harness 配置哈希）不一致时返回 `mismatch`。
- 实证补丁收益：首次运行新验真器即在 `case_a2_003`（Turn 2 M4 本地干预）暴露旧版 `sft_v2_replay.py` 将本地拦截轮 `action_valid` 误记为 `None`（而冻结 `rollout.py:299` 记为 `False`），已立即对齐修复。
- 45 前缀全量重跑（[`prefix_45_replay_verification_v2.json`](../../experiments/phase2/stage_a3_0/prefix_45_replay_verification_v2.json)，耗时 `2.542s`）：
  - **原始分叉点精确验真**：**`45 / 45`**（`verified_exact`）；
  - **修订分叉点精确验真**：**`45 / 45`**（`verified_exact`，其中 9 例分叉点经修订移动）；
  - **22 项已验证字段（全部 `45/45` 覆盖）**：含 `config.env_seed`、`config.harness_config_sha256`、`branch.{policy_observation_raw, policy_observation_sent, available_actions, tracker_state_snapshot, env_seed, turn_1based}` 及逐轮 `turn.{raw_model_response, raw_extracted_action, executed_action, sent_to_env, action_valid, harness_intervention, intervention_category, intervention_reason, policy_observation_raw, policy_observation_sent, available_actions, post_step_observation_sent, post_step_available_actions, tracker_state_snapshot}`；
  - **内部状态覆盖实测**：含 `2` 例本地拦截前缀、`2` 例搜索折返标记、`9` 例分叉时已选规格状态、`5` 例分叉时已触发价格跳变检测状态；
  - **显式不可验证历史边界**：`turn.normalized_action`（`45/45`），因 A1 原生 `turns.jsonl` 未单列该键（由 `raw_extracted_action`、`executed_action` 与 `harness_intervention` 联合记录），绝不虚称已单独验证。
- δ CLI `cmd_step` 现于每轮恢复时将 `prefix_turns_verified + teacher_turns` 全序列及 `current_tracker_snapshot` 传入 `replay_to_branch`，强制要求 `verified_exact == True` 方可推进下一步。

### 3.2 三视图防泄漏强化与隔离等级诚实标注
- `sft_v2_teacher_views.py` 升级为严格结构化键名白名单（`ALLOWED_DECISION_VIEW_KEYS` / `ALLOWED_MESSAGE_KEYS` / `ALLOWED_AVAILABLE_ACTION_KEYS`），填补了旧版检测分叉点学生响应的 `pass` 空缺，并新增未来观测防混入与原生前缀精确一致校验。
- 隔离等级继续诚实标注为 **`restricted_context_procedural`**：通过全新独立子代理会话 + 脱敏观测文件 + 事后全量转录工具调用审计实现流程隔离（本轮新增 3 名回归 Teacher + 2 名独立盲审员共计 `5/5` 零越界读取），**不将其宣称为 OS 级物理隔离**。

---

## 四、WP-A3.0-3：语义规范与全量 A2 试点（含 5 条 A1 自采 + 3 条 A3.0 回归）复审

依据新确立的 [`TEACHER_SEMANTIC_QUALITY_SPEC.md`](TEACHER_SEMANTIC_QUALITY_SPEC.md)，由两名全新隔离上下文的独立盲审子代理（各自仅读取规范文档与脱敏盲审视图，事后转录审计 `0` 越界）完成了全部 **38 条轨迹**的逐轮复审（完整账本见 [`quality_audit_ledger_rev2.json`](../../experiments/phase2/stage_a3_0/quality_audit_ledger_rev2.json)）。

### 4.1 重点核查案例与 9 项审核降级/收紧清单

| 案例 ID | 来源组 | A2 Rev1 原判 | A3.0 Rev2 修订结论 | 核心依据与修正说明 |
| --- | :---: | :---: | :---: | --- |
| **`case_a2_012`** | A2 α | `partial` | **`needs_repair`** *(降级)* | 双规格组（89–246 元）且有 `[价格参考]` 警示下，未选 `500ml` 即断言“89 元满足不超 100 元”，违反准则 3。 |
| **`case_a2_012`** | A2 δ | `full` | **`partial`** *(仅监 `[0]`，掩码 `[1]`)* | 第 1 轮选 `500ml` 跳价至 246 元后仍作确定性购前断言“未超 100 元预算”，违反准则 3（不因事后实付 96.58 元满分而放行）。 |
| **`case_a2_017`** | A2 α | `partial` | **`needs_repair`** *(降级)* | 丢弃“羊毛”并将其模糊弱化为“羊毛/绒感”，未诚实揭示页面仅标“羊羔绒/摇粒绒”且遗漏材质核验，违反准则 4。 |
| **`case_a2_017`** | A2 δ | `full` | **`partial`** *(监 `[0,1,3]`，掩码 `[2,4]`)* | 第 2、4 轮在无页面确证下将“羊羔绒/摇粒绒”断言为“契合羊毛牛仔外衣 / 材质完全匹配”，违反准则 4。 |
| **`case_a2_018`** | A2 α | `partial` | **`needs_repair`** *(降级)* | 用户未提预算，Thought 两次将画像历史价位偏好 `500-1500元` 升级为当前“预算”，违反准则 1。 |
| **`case_a2_005`** | A2 δ | `needs_repair` | **`needs_repair`** *(维持)* | 除“步数充裕”元任务泄漏外，同期存在 T0–T1 重搜绕路与 T4–T6 3 步规格往返试探，绝不因单删关键词而升级。 |
| **`case_a2_003`** | A2 δ | `partial [2,3,4]` | **`partial [2,3,4]`** *(维持原审)* | 保留旧轨原审记录；A3.0 修复后新回归轨 `delta_case_a2_003_3a89fb1a` 独立盲审通过 `full`（3 步零瑕疵）。 |
| **`case_a2_010`** | A2 δ | `partial [1,2,3,4]` | **`partial [2,3,4]`** *(收紧)* | T0 `back to search` 与 T1 冗余重搜（首位仍为原首页第 1 条 `884699670716`）一并掩码。 |
| **`a1_self_hv_014`** | A1 自采 | `partial [2..5]` | **`needs_repair`** *(新检出降级)* | 独立盲审新发现 T3/T4/T5 连续三轮编造商品 `788148420805` 标题未见的“热敷”功能，且 T4 将 `h3时尚款` 误述为颜色选择（准则 2）。 |
| **`a1_self_hv_023`** | A1 自采 | `partial [4..8]` | **`partial [6,7,8]`** *(新检出收紧)* | 独立盲审新发现 T4 仍延续不透明 SKU `ar6632-600` “灰色已选”虚假陈述，T5 编造“中国李宁属于用户偏好品牌”（准则 2/4）。 |
| **`a1_self_hv_043`** | A1 自采 | `full` *(minor caveat)* | **`partial [0..4,6..8]`** *(降级掩码 T5)* | T5 在搜索列表页无任何配色信息时直接断言 `931199221793` 符合“深蓝色和黑色拼接款”（准则 2/5）。 |

- **保留价值案例确认**：`case_a2_002`（α）在可见证据下合理点击高匹配非目标 SKG 候选，维持 `partial_supervision_candidate`；`case_a2_016`（α）盲审推理干净，因后验 Lucene 未召回继续归为 `diagnostic_only`，**绝不构造为错误负例偏好标签**；`a1_self_hv_019` 完整保留 M1 去引号前置条件及 4 条 `audit_caveats`。

---

## 五、WP-A3.0-4：SFT-V2 Fail-Closed 门禁强化与修订干跑对比

### 5.1 核心门禁加固与自动化测试
在 `task_governance.py`、`sft_v2_data.py`、`sft_v2.py` 与 `train_sft_v2.py` 中落实全部 fail-closed 要求（详见 [`SFT_V2_ENGINEERING_CONTRACT.md`](SFT_V2_ENGINEERING_CONTRACT.md) Rev 1.1），新增 [`test_stage_a3_0_quality_patch.py`](../../tests/phase2/test_stage_a3_0_quality_patch.py) 与更新 [`test_sft_v2_engineering.py`](../../tests/phase2/test_sft_v2_engineering.py)，**12/12 自动化测试全部通过**（`3.38s`），覆盖全部 12 类异常输入与正常边界。

### 5.2 修订前后试点母库与 CPU Dry-Run 完整对照（[`dry_run_comparison_a2_vs_a3_0.json`](../../experiments/phase2/stage_a3_0/sft_v2_pilot_pool_rev2/dry_run_comparison_a2_vs_a3_0.json)）

| 统计维度 | A2 原版试点视图 (`v1`) | A3.0 严格复审原 A2 资产 (`v2`, 不含回归) | A3.0 修订试点视图 (`v2`, 纳入 3 例 CLI v2 回归) |
| --- | ---: | ---: | ---: |
| **母库总记录数** | `44` | `48` *(含 10 条派生 1-step 视图)* | `48` *(含 10 条派生 1-step 视图)* |
| **入选训练样本数** | `24` | **`22`** *(-2)* | **`22`** *(-2)* |
| **独立任务数 / 同源去重数** | `23` / `24` (`1` 同题双样) | **`22` / `22`** (`0` 同题重复) | **`22` / `22`** (`0` 同题重复) |
| **完整 / 局部监督样本数** | 未区分统计 | **`8` 完整 / `14` 局部** | **`11` 完整 / `11` 局部** |
| **携带显式 `audit_caveats` 样本数** | 投影期丢失 | **`15`** *(100% 保留)* | **`15`** *(100% 保留)* |
| **有效监督轮数** | `76` | **`63`** *(-13)* | **`75`** *(-1)* |
| **有效监督 Token 数（Qwen3）** | `9,037` | **`8,021`** *(-1,016)* | **`9,523`** *(+486)* |
| **总输入 Token 数** | `128,177` | `117,217` | `123,751` |
| **输入 Token / 监督 Token 比值** | `14.18×` | `14.61×` | **`12.99×`** |
| **Thought / Action / EOS 占比** | `89.06% / 10.10% / 0.84%` | `89.65% / 9.56% / 0.79%` | `89.82% / 9.39% / 0.79%` |
| **超长拒绝数 / 治理违规数** | `0` / `0` | **`0` / `0`** | **`0` / `0`** |
| **Manifest 哈希绑定与投影 SHA-256** | 无 | 已绑定 (`1f4cd10b...`) | 已绑定 (`b0ed8822...`) |

---

## 六、六类边界分层总结（严格区分已证与未决）

1. **已发现且已修复的实际缺陷**：
   - δ CLI `start`/`step` 长输出触发宿主工具中段截断（A2 13/13 会话受影响）→ 改用受限目录原子观测文件 + 写后回读 SHA-256 + `--ack-obs-sha256` 强制确认；
   - `sft_v2_replay.py` 无参考时误返 `verified_exact=True`、缺字段静默跳过及本地干预 `action_valid` 偏差（`None` vs `False`）→ 已全面修正并重验 45/45 前缀；
   - `sft_v2_teacher_cli.py` 运行时以 `forbidden_task_id` 扫描输出带来的侧信道风险及 `sft_v2_teacher_views.py` 非白名单/占位 `pass` 缺口 → 已全部重构为严格白名单；
   - A2 试点中价格参考过度断言（`012`）、材质混淆（`017`）、画像偏好升级为硬预算（`018`）、元任务泄漏（`005`）与 A1 自采遗漏幻觉（`014`/`023`/`043`）→ 已通过独立盲审修订账本与 3 例回归修正；
   - `sft_v2_data.py` / `task_governance.py` / `train_sft_v2.py` 非布尔 Mask、缺 `turn_records` 静默跳过、无证明放行转换任务、无哈希绑定及未授权训练直入风险 → 已全部 fail-closed 拦截并单测覆盖。
2. **尚未发生但值得防范的潜在风险**：
   - 共享文件系统下 `restricted_context_procedural` 依赖子代理遵纪与事后审计，若未来引入不受控第三方 Agent 仍需 OS 级目录权限隔离；
   - 强化“购前价格不确定性”提示后，Teacher 可能在某些案例上趋向过度保守子页查验（如 `case_a2_012` 回归多 4 步 `features/description`）；
   - 同模型家族承担 Teacher 与 Blind Auditor 仍存在潜在同源审美偏差；
   - 历史 2,613 条机械 Tier 1 中混有长试错离群轨（如连续 8–9 次翻页/切规格），若不加过滤会拉低分布质量。
3. **已得到实证支持的结论**：
   - 完整文件交付 + SHA-256 确认彻底消除长观测截断，使 `case_a2_003` 从 5 步绕路收敛为 3 步零瑕疵；
   - `raw_responses` 重放可 100% 逐轮复现全部 45 个学生错误前缀及其 22 项内部 Harness 状态；
   - 严格盲审能有效检出“终局 `r_succ=1.0` 但过程存在价格/材质/属性幻觉”的隐蔽缺陷；
   - 现有订阅 Agent 在 A3.0 补丁后稳定零报错运行，当前仍无充分理由立即启用外部付费 API。
4. **尚未解决的工程问题**：
   - 固定远程训练栈（`torch 2.8.0 + transformers 4.57.6 + trl 1.12.0 + peft 0.19.1`）上的 `SFTTrainer` + `PeftModel` 实机集成测试（本地 CPU venv 刻意未装远程依赖，留待 A4a 首步远端预检）；
   - 批量化生产时的多案例并发调度与自动转录审计流水线脚本（当前为小规模手工编排，待 A3 方案拍板后按需建设最小批处理包装）；
   - 提示词中对“有界核验 vs 过度查空子页”的进一步微调（针对 `case_a2_012` 回归观察）。
5. **留待 A3 数据生产回答的研究问题**：
   - 在更大独立任务集合（非小规模精选 20 题）上，构型 δ 与 α 的真实端到端审核通过率、失败分布与返工率；
   - 现有 240 条探针剩余仅 18 道全新独立题，是否补充一轮轻量 E1 本地 MLX rollout 以扩大独立任务覆盖；
   - 历史机械 Tier 1 抽样审核后的真实语义合格率与离群过滤阈值；
   - Thought 认知审慎度（承认参考价不确定性）与探索效率（避免冗余查子页）在更大样本上的平衡点。
6. **留待 A4a 训练实验回答的问题**：
   - 训练起点裁决：`base_fresh_lora`（E0）vs `adapter_continue`（E1）vs `merged_base_fresh_lora`；
   - 模板模式对冻结 V2.2 `eval_policy` 的实测影响：`empty_think_all_turns` vs `eval_policy_last_turn_only` vs `no_think`；
   - 顺风直达、单步 α 纠偏与多步 δ 恢复在 TRL 全局有效 Token 均值归一化下的最优名义 Token 占比，以及 `13–15×` 输入/监督 Token 比对收敛效率与泛化的实际影响；
   - 携带 `audit_caveats` 样本与零瑕疵样本混训对 E1 错买率与过探索率的边际影响。

---

## 七、全仓验收结果与停止声明

- **新增与 Phase II 专项单测**：`pytest -v tests/phase2/test_sft_v2_engineering.py tests/phase2/test_stage_a3_0_quality_patch.py` → **`12 passed, 0 failed`**；
- **全仓完整性校验**：`tools/handoff.py --verify --python /Users/zzy/Desktop/Coding/shop-rl/.venv-shopsim-cpu/bin/python` → **验证通过**（冻结合同未改动、实验记录只追加通过、数据/权重未混入、密钥 0 发现、相对 HEAD 0 新增测试回归）；
- **停止声明**：本轮工作严格止步于 **Stage A3.0 Review Gate**，未启动 A3.1 任何生产批次，请结合 [`A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md`](A3_PRODUCTION_READINESS_AND_OPEN_DECISIONS.md) 审阅裁决后续方向。
