# Phase II Stage A2 综合研究报告：A1 修正、真实前缀重放、因果隔离订阅 Agent Teacher 试点与 SFT-V2 工程验证

- **阶段定位**：Shopping-Agent-RL Phase II — **Stage A1 定向修正 + Stage A2 核心工程建设 + 真实小规模 Teacher 数据生产试点**（零正式 SFT 训练、零远程 GPU、零付费外部 Teacher API、零大规模新增学生 Rollout）
- **权威状态与修订规划**：[`collab/phase2/STATUS.md`](../../collab/phase2/STATUS.md) · [`STAGE_A_IMPROVED_SFT_PLAN.md`](STAGE_A_IMPROVED_SFT_PLAN.md)
- **A1 审阅修订记录**：[`STAGE_A1_REVIEW_AMENDMENTS.md`](STAGE_A1_REVIEW_AMENDMENTS.md)
- **SFT-V2 正式工程合同**：[`SFT_V2_ENGINEERING_CONTRACT.md`](SFT_V2_ENGINEERING_CONTRACT.md)
- **结构化实验与试点资产**：[`experiments/phase2/stage_a2/`](../../experiments/phase2/stage_a2/)

> **核心结论摘要（直击 A3 决策）**：
> 1. **A1 审阅问题全部复核确认并落地修正**：独立核查原生 `turns.jsonl` 证实 `a1_self_hv_011`、`a1_self_hv_014` 均存在严重 Turn 2 商品 ID 错位，且额外发现 `a1_self_hv_023`（原表误编 `022`）Turn 3 存在无依据英文色号幻觉；原 `5/14` 完整候选实际仅覆盖 4 题，修订后严格零瑕疵完整非平凡候选为 **`0/14`**，带轻微措辞备注完整候选 **`2/14`（仅 1 道独立任务 `931199221793`）**，另 **`3/14`（`011/014/023`）转为高价值 Turn-Masked 局部恢复候选**。历史机械 Tier 1 的 `101` 条遗漏已 100% 补齐分层（同组多规格切换 `48` + 多词改写单品 `37` + 翻页单品 `15` + 尾部换行符 4 步直达 `1`）并完成 `9/9` 补检（累计 `34/34`，`1.30%`，明确不代表全量 2,613 条已语义认证）。
> 2. **45 前缀复核与原始响应重放验真**：**`45/45` 原始分叉点与修订分叉点均通过 `raw_responses` 驱动 Harness V2.2 精确重放（100% SHA-256 逐轮一致）**；而仅重放 `prefix_executed_actions` 在含 M4 本地干预的 `021`/`024` 上实证发生观测与预算偏差（`43/45`）。逐例复核识别出 **`7` 例原学生动作本身合理**（不应强迫反向修改）、移动 **`9` 例分叉点**（4 例提前至列表选品、5 例推迟至改写/弃目标轮），最终 `44/45` 具研究价值，精准覆盖 A/B/C/G 四类决策状态。
> 3. **订阅 Agent 构型 α / δ / γ 真实试点全量跑通且零越界隔离**：基于独立全新上下文子会话 + 清洗后 Decision View / 受限 CLI（如实标注为 `restricted_context_procedural`，事后审计全部 `33/33` 个 Teacher 及盲审子会话零越界文件读取），完成 **18 例构型 α**（`18/18` 合法执行、0 干预、`17` 例通过局部监督、`1` 例查询改写后验未召回降为 `diagnostic_only`）与 **12 例正式构型 δ（含 4 例 γ 查询改写专项，另原生留档 1 例冒烟 CLI bug 中止）**：**`12/12` 真实环境终局满分 (`r_succ=1.0`, `56` 步交互, `0` 干预)**；经独立盲审严格把关（不以终局满分掩盖过程瑕疵），最终 **`9/12` 为完整恢复监督候选（38 轮）、`2/12` 为局部恢复候选（扣绕路后 7 轮）、`1/12` 因含元任务词“步数充裕”标为 `needs_repair`**。
> 4. **构型 δ 显著胜出为主力，且订阅 Agent 足以承担 A3 首轮主力生产（暂不急需启用付费 API）**：构型 δ 单例平均产出 `4.09` 有效监督轮 / `519.3 tok`（Thought 均 `111.4 tok`），优于构型 α（`1` 轮 / `162.9 tok`，Thought 偏长 `149.3 tok`），且 10 例重叠对照揭示了 α（偏好 `< prev`）与 δ（偏好 `back to search` + 强词重搜）的真实决策倾向差异。全试点 30 例并行生成仅耗时 ~4 分钟、人工操作 0 次、本地环境耗时总计仅 `7.6 秒`。**当前核心工程可解问题为 CLI 长历史截断，暂不需要为 A3 首轮启用付费外部 API**；仅当规模扩大至 >800–1,000 条、订阅触发限流或需异源跨模型盲审时，再按需引入外部 API。

---

## 一、Stage A1 审阅问题复核与定向修正结果（回答问题 1）

完整修订细节见 [`STAGE_A1_REVIEW_AMENDMENTS.md`](STAGE_A1_REVIEW_AMENDMENTS.md)，增量账本保存在 [`wp4_nontrivial_success_audit_14_rev1.json`](../../experiments/phase2/stage_a1/wp4_student_probe/wp4_nontrivial_success_audit_14_rev1.json) 与 [`wp2_tier1_strata_complete_rev1.json`](../../experiments/phase2/stage_a1/wp2_historical_migration/wp2_tier1_strata_complete_rev1.json)：

| 审阅项 | 原 Stage A1 表述 | 本轮复核与实证修正 |
| --- | --- | --- |
| **自采非平凡成功语义审核（§2.1）** | 宣称 `5/14` 干净完整候选（未披露仅覆盖 4 题） | **完全证实** `a1_self_hv_014`（科爱元素误认 SKG H5）与 `a1_self_hv_011`（儿童牙刷头误认康佳）存在严重 Turn 2 商品 ID 错位；**额外发现** `a1_self_hv_023`（原误编 `022`）Turn 3 对英文色号 `ar6632-600` 无依据断言为灰色，并修正 2 处 ID 错位（`022→023`, `041→038`）。修订后：**严格零瑕疵完整候选 `0/14`**；**带轻微措辞备注完整候选 `2/14`（`019`/`043`，仅覆盖 `1` 道独立任务 `931199221793`，净产出 `0.85 条/GPUh`）**；**Turn-Masked 局部恢复候选 `3/14`（`011/014/023`，保留前段错误前缀 Mask Loss，监督后段恢复）**；噪声 `9/14`。 |
| **历史 Tier 1 101 条遗漏分层（§2.2）** | 5 个互斥层合计 `2,512` 条，缺 `101` 条 | 查明系 `stage_a1_wp2_historical_v22_replay.py` 缺少 `else` 分支及 1 例尾部 `\n` 解析漏判（已修补脚本，无需重跑全量 4,335 条）。精准补齐 `101` 条：**同组规格切换 `48` + 多词改写单品 `37` + 翻页单品 `15` + 尾部换行 4 步直达 `1`**（总计精准 `2,613`）。分层抽检 `9/9` 通过（累计 `34/34 = 1.30%`），同时披露个别 8 次规格试错 / 9 页翻页离群轨，严守五层概念区分（抽检通过 ≠ 全量语义认证）。 |
| **关键结论表述严谨化（§2.3 & §6.3）** | “E1 完全不会回退”；`43/66` 高可恢复；有效 Token 占比称“梯度占比”；模板称“三端 100% 对齐”；60–130 tok 硬控 | ① 修正为 **E1 探索与恢复能力不可靠**（120 轨中 `11` 轨访问多品 `0` 成功、`14` 轨多词查询 `3` 成功）；② 明确 `thought_noticed_mismatch` 为启发式标签，`43/66` 为离线恢复潜力估计；③ 有效 Token 占比明确为**名义监督权重**（直接 Loss 系数），非实测梯度范数占比；④ 模板明确在冻结评测侧剥离历史空 think 时**不宣称三端 100% 逐 Token 一致**；⑤ `Pass@K=0/1` 不作 RL 硬准入；⑥ `60–130 tok` 定位为参考区间，自然随复杂度伸缩。 |

---

## 二、45 个学生错误前缀复核与可验证重放结果（回答问题 2–3）

复现脚本与完整账本：[`src/training/sft_v2_replay.py`](../../src/training/sft_v2_replay.py) · [`stage_a2_build_prefix_ledger.py`](../../scripts/phase2/stage_a2_build_prefix_ledger.py) · [`prefix_45_replay_verification.json`](../../experiments/phase2/stage_a2/prefix_45_replay_verification.json) · [`prefix_45_review_ledger.json`](../../experiments/phase2/stage_a2/prefix_45_review_ledger.json)。

### 2.1 重放保真验真：为何必须用 `raw_responses` 驱动 Harness

- **原始响应驱动重放（`raw_responses`）**：**`45 / 45 (100%)`** 原始分叉点与 **`45 / 45 (100%)`** 修订分叉点均与原生 `turns.jsonl` 逐轮 SHA-256 精确一致（含 `policy_observation_sent`、`available_actions`、`sent_to_env`、`executed_action`、`harness_intervention`、`tracker_state_snapshot` 计数器与双预算）。
- **仅重放 `prefix_executed_actions` 对照（实证风险）**：即便包装为标准 `Thought + Action`，仅 **`43 / 45`** 匹配，在含 M4 本地干预的 2 个前缀上直接失真：
  - `a1_err_prefix_021` (`749253634247`)：丢失 Turn 2 `soft_invalid_recovery` 本地拦截，导致**分叉点观测 `branch_obs_match = False`** 且 `total_blocking_interventions` 从 `1` 降为 `0`；
  - `a1_err_prefix_024` (`920488894783`)：丢失 Turn 5 `blocked_repeat_search` 本地拦截，导致 Turn 5–8 全部错位且预算计数器失真。

### 2.2 45 个原始候选前缀逐例复核分类

| 复核分类（45 个候选，覆盖 35 道唯一合法官方 SP 题） | 数量 | 占比 | 典型案例与处置 |
| --- | ---: | ---: | --- |
| **当前学生动作本身已不合理（保留原分叉点）** | **28** | 62.2% | `001/006/026/027/029/041`（购买前漏/错规格）、`002/003/004/005/008/013/014/024/025/028/030/031/034/043`（错品硬冲突）等 |
| **原学生动作合理 → 应推迟分叉点（`move_later`）** | **5** | 11.1% | `007/037`（无绿点回搜合理→推迟至 T4 改写）、`012`（错品回搜合理→推迟至 T8 弃目标）、`020`（回搜合理→推迟至 T3 改写）、`038`（回搜合理→推迟至 T4 改写） |
| **应提前分叉至列表选品点（`move_earlier`）** | **4** | 8.9% | `011/016/017/022`（均为严重的 T2 Thought–Action 商品 ID 错位；其中 `022` 原 T3 `< prev` 合理） |
| **原分叉点证据不足 / 存在多合理动作** | **5** | 11.1% | `010/040`（铝方通）、`023`（电动车座椅）、`033`（黄金隔片）、`044`（窗帘）— 不强判回退 |
| **保持正确行为 / 合理直接收束对照** | **1** | 2.2% | `035` (`936926496007`)：已在目标选齐唯一规格，E0 却查子页死循环 → 极佳的直接 `buy now` 收束对照 |
| **原动作合理但后续失败（保留作对照/边界）** | **1** | 2.2% | `009` (`781685061831`)：T3 无白红黑三拼色点 `back to search` 合理，后续买近替代品 |
| **不值得继续生产监督（跳过）** | **1** | 2.2% | `042`：与 `033` 同题重复且原已自退 |
| **合计具监督研究价值（`44/45`）** | **44** | **97.8%** | **决策类型分布**：A 列表选品 `5` · B 商品页核验恢复 `26` · C 购买前决策 `9` · G 查询改写 `5` |

### 2.3 最有效的分叉点类型（回答问题 3）

基于本轮复核与试点实证，**最高杠杆的四类分叉点**排序如下：
1. **B 类“存在明确可见硬冲突的商品页核验点”**（超预算如 `008/007`、缺核心颜色如 `009`、明显跨品类/错产地如 `005/010/011`）：信息最清晰、盲决策辨识度 100%、与 E1 最大短板（错买）精准对应；
2. **G 类“检索召回不足后的搜索框改写点”**（`016/017/020` 及错品回搜后的 `019`）：单次高质量改写即可将 0% 成功题拉升至 100% 满分，杠杆极高；
3. **C 类“购买前规格遗漏/错选/直接收束点”**（单值漏选 `012`、画像强规格错选 `013/014`、以及防机械回退的合理直接收束对照 `015`）：步数短（1–2 步）、直接攻克 V2.2 单值显式选择与 `[价格参考]` 跳价误判；
4. **A 类“列表页 ID–标题错位或跳过显著高匹配候选点”**（`001/003/004`）：专门治疗 8B 模型列表页张冠李戴与价格错误锚定（但须注意避免在列表页证据尚不足时强迫点击隐藏目标 ASIN，如 `002`）。

---

## 三、因果可见性三视图与隔离程度评估（回答问题 7）

工程实现：[`src/training/sft_v2_teacher_views.py`](../../src/training/sft_v2_teacher_views.py) · [`scripts/phase2/sft_v2_teacher_cli.py`](../../scripts/phase2/sft_v2_teacher_cli.py) · 审计记录：[`subagent_isolation_audit.json`](../../experiments/phase2/stage_a2/subagent_isolation_audit.json)。

1. **三视图物理分离落盘**：
   - `internal_case_store/cases.json`：保存完整 `task_id`、目标商品信息、原学生分叉响应与终局指标，**绝不向任何 Decision Teacher 或 Blind Auditor 暴露**；
   - `decision_views/case_a2_001..020.json`：匿名 Case ID、严格白名单、`assert_decision_view_clean` 自动拦截全部 23 个禁用键（`task_id`、`first_p1_rank`、`failure_mechanism`、`student_original_response_at_branch` 等），合法搜索结果列表中的商品 ID 保持原样不加任何目标标注；
   - `audit_views/blind/` 与 `audit_views/posterior/`：严格在 Teacher 执行冻结之后生成，分离“盲可见证据审”与“后验结果审”。
2. **本轮真实隔离级别与如实边界披露**：
   - **如实标注为 `restricted_context_procedural`（独立全新上下文 + 清洗后 Decision View / 窄 CLI 接口 + 事后 transcript 零越界工具调用审计），而非 OS 级强制物理隔离（`enforced_physical_isolation`）**。
   - **实证零越界审计**：自动核查全部 **33 个独立子会话**（18 个 α Teacher + 13 个 δ Teacher 含 1 例冒烟 + 2 个盲审员）的 `.system_generated/logs/transcript.jsonl`：**`33 / 33 (100%)` 零越界读取**（α 前 3 例 0 次工具调用、α 后 15 例仅读自己那 1 个 `decision_views/*.json`、δ 13 例仅运行 `sft_v2_teacher_cli.py`、2 个盲审员仅读 `audit_views/blind/*.json`）。
   - **冒烟捕获并修复的真实泄漏边角风险**：首次 δ 冒烟（`delta_case_a2_001_f7682798`）中，CLI `_emit_safe` 误将 Teacher 自身合法点击动作 `executed_action: click[852400162977]` 当作 metadata 拦截并抛出含 `task_id` 字样的错误——这反过来会向 Teacher 泄露该商品 ID 是目标！我们立即将 `executed_action` 加入合法观测放行白名单、脱敏错误消息、**原生归档作废该会话并拒绝继续使用该子代理**，以全新干净上下文重启该案例。
   - **尚未完全消除的残留风险**：Coding Agent 子会话在底层文件系统层面仍具备仓库只读权限（依赖系统提示 + 事后 transcript 审计保障，而非 OS/容器级强制禁读）；此外主对话与独立子会话虽上下文隔离，但使用同一订阅模型家族，存在一定同源风格/自审偏好。

---

## 四、构型 α、δ、γ 真实试点结果与 10 例重叠对照（回答问题 4–6、9）

实验产物：[`alpha_18_env_verified.json`](../../experiments/phase2/stage_a2/alpha_18_env_verified.json) · [`delta_sessions/`](../../experiments/phase2/stage_a2/delta_sessions/) · [`quality_audit_ledger_30.json`](../../experiments/phase2/stage_a2/quality_audit_ledger_30.json) · [`production_efficiency_report.json`](../../experiments/phase2/stage_a2/production_efficiency_report.json)。

### 4.1 构型 α（18 例单步局部纠偏）与构型 δ（12 例多轮恢复，含 4 例 γ 查询改写）总表

| 指标 | **构型 α（单步局部纠偏）** | **构型 δ（真多轮受限 CLI，含 4 例 γ）** |
| --- | ---: | ---: |
| 实际尝试案例数（独立唯一任务） | **18**（18 题） | **13 次运行**（12 正式案例 + 1 冒烟 CLI bug 中止归档） |
| 隔离零越界审计通过 | **18 / 18 (100%)** | **13 / 13 (100%)** |
| 真实 V2.2 环境合法执行 / 0 干预 | **18 / 18 (100%)** | **12 / 12 正式全完成（56/56 步合法，0 干预）** |
| 真实环境终局满分 (`r_succ = 1.0`) | `1/1`（`case_a2_015` 合理直接收束） | **`12 / 12 (100.0%)`**（含 `4/4` γ 查询改写全满分） |
| **分级质量审核结果（盲审 + 后验）** | `partial_supervision_candidate`: **17**<br>`diagnostic_only`: **1**（`016` 改写未进 Top-20） | `full_supervision_candidate`: **9**（38 轮）<br>`partial_supervision_candidate`: **2**（`003`/`010` 扣绕路后 7 轮）<br>`needs_repair`: **1**（`005` 含元词“步数充裕”）<br>`excluded`: **1**（冒烟中止） |
| 审核通过的有效监督轮数 / Qwen3 Token | **17 轮 / 2,769 tok**（均值 `162.9 tok/例`） | **45 轮 / 5,712 tok**（均值 `4.09 轮 / 519.3 tok/例`） |
| 均值 Thought / Action Token（每轮） | **`149.3` / `12.1` tok**（偏长） | **`111.4` / `12.5` tok**（稳落 60–130 参考区间） |
| 本地环境重放与执行总耗时 / 均值 | `1.114 s`（`62 ms/例`） | `6.478 s`（`0.54 s/例`，含每步确定性断点恢复） |
| 人工操作次数 | `0`（纯脚本 + 独立子会话编排） | `0`（修复冒烟 CLI bug 后全自动完成） |

### 4.2 10 例 α vs δ 重叠对照核心发现

在 `case_a2_001, 003, 005, 008, 009, 010, 012, 014, 016, 017` 10 个共享分叉点上，**`4/10` 首步动作完全一致**（`001` 选品、`009` 错品 `< prev`、`012` 补单值 `500ml`、`014` 改选带散热器规格），**`6/10` 呈现极具研究价值的策略分化**：

1. **错品页回退策略的系统性分化（`005/008/010`）**：承担单步任务的 α Teacher 全部选择 `click[< prev]`（轻量返回原列表核查已有候选），而承担端到端恢复责任的 δ Teacher 全部选择 `click[back to search]` + 结合画像强区分词直接重新精准检索——且全部成功！但独立盲审敏锐指出：在 `005`、`010` 上，首轮列表第 1 位其实已有目标候选，走 `back to search` 略多绕 1 步（因此在 `010` 盲审建议 Mask T3 绕路轮）。
2. **CLI 终端输出截断导致的真实工程退化（`case_a2_003`）**：α 通过 `read_file` 看到无截断完整 JSON，一步精准点击 Rank 1 `749253634247`；而 δ 通过 `run_command` 调 `sft_v2_teacher_cli.py start` 时因 stdout 预览中段截断漏看了历史首条，多绕 2 步 `back to search -> search` 才点到同一商品。**实证表明 CLI 须升级为将完整状态写入会话只读文件或支持紧凑历史展示**。
3. **构型 γ 查询改写的真实价值与事后筛选必要性（`016/017/019/020`）**：
   - 在 `case_a2_016`（8 万酒红色助听器），α 提出去品牌宽搜 `老年人耳聋专用正品助听器`（盲审逻辑无瑕，但事后真实 Lucene Top-20 未召回目标 → 降为 `diagnostic_only`），而 δ 结合画像另一高偏好品牌提出 `峰力 老年人耳聋专用正品助听器` 4 步一击满分！
   - 全部 4 例 δ+γ 专项（助听器换品牌、牛仔外套去价格噪声+同义词 `摇粒绒/羊羔绒`、PS5 跨品类改搜 `使命召唤21`、炼乳去强绑品牌 `安佳` 改用 `185g 挤压式 商用`）均 **4–6 步 100% 满分**，实证 γ 作为 δ 的专项能力价值极高且工程零额外复杂度。
4. **构型 α 的真实适用范围**：适合极低成本定向补充 **合理直接收束对照（`015`）**、**单步列表/规格精确纠偏（`002/004/013`）** 及 **单步偏好边界对照（`018`）**；但其单轮 Thought 偏长（`149.3 tok`），且缺乏后半程状态转移，**A3 应以构型 δ 为主力、构型 α 为定向补充**（同时 δ 轨迹可零额外成本派生单步视图供消融）。

---

## 五、生产效率分析与外部 API 必要性判断（回答问题 8）

- **真实可观测成本**：
  - 全部 30 例正式试点（分两波并行独立子会话）总墙钟耗时约 **4.0 分钟**，独立盲审 30 例耗时约 **1.5 分钟**，本地 CPU V2.2 环境执行总计仅 **7.6 秒**，人工交互操作 **0 次**，边际 API 费用 **\$0**。
  - **不可观测项如实标注**：订阅 Agent 后台的真实计费 Token 消耗量与剩余额度百分比 **不可观测（UNOBSERVABLE）**，绝不虚构。
- **核心判断：订阅 Agent 足以承担 A3 首轮主力生产，当前暂不需要启用付费外部 API**：
  1. **具体遇到的问题及归类**：
     - *工程/流程可解决*：① CLI `start` 长历史 stdout 截断（升级输出至会话只读文件即可根治）；② 少量元任务措辞如“步数充裕”（优化提示词 + 盲审规则）；③ α 单步 Thought 略偏长（提示词微调）。
     - *确需 API 才能彻底解决的边界*：① **OS/进程级强制零文件访问隔离**（API 调用进程天然无代码库读取权限）；② **真正的跨模型异源盲审**（消除同模型家族自审偏置）；③ **超大规模无人值守批处理（如 >800–1,000 条）或订阅额度触发硬限流时的稳定吞吐**。
  2. **若未来启用外部 API，建议优先验证的 3 件事**：
     - 复用本轮已落地的 `BranchedEnvSession` / `sft_v2_teacher_cli` 同一套接口，在同批 15–20 个重叠分叉点上对比订阅 Agent 与 API（如授权 GPT 6.2/6.3）的：① Thought 紧凑度与 Action Token 占比；② 复杂查询改写与多品恢复通过率；③ 单位审核通过监督轮/有效轨迹的精确美元成本；并测试由 API 担任异源盲审员与本地盲审的一致率。

---

## 六、SFT-V2 工程实现与试点母库预检结果（回答问题 9–10）

完整工程验证见 [`SFT_V2_ENGINEERING_CONTRACT.md`](SFT_V2_ENGINEERING_CONTRACT.md)、[`tests/phase2/test_sft_v2_engineering.py`](../../tests/phase2/test_sft_v2_engineering.py) 与 [`dry_run_preflight/sft_v2_preflight_report.json`](../../experiments/phase2/stage_a2/sft_v2_pilot_pool/dry_run_preflight/sft_v2_preflight_report.json)：

1. **试点母库与投影实测**：
   - 试点母库 [`master_pool.jsonl`](../../experiments/phase2/stage_a2/sft_v2_pilot_pool/master_pool.jsonl) 共入库 **44 条记录**（5 条 A1 修订自采候选 + 18 条 α + 12 条正式 δ + 9 条从 δ 派生、共享 `source_lineage_id` 的单步局部视图；另归档 1 例冒烟失败于审核账本）。
   - 经质量门禁与重复 lineage 防护投影出 [`selection_manifest_pilot_v1.json`](../../experiments/phase2/stage_a2/sft_v2_pilot_pool/selection_manifest_pilot_v1.json)（自动剔除 `needs_repair` 的 `delta 005`、`diagnostic_only` 的 `alpha 016` 及共享 lineage 派生视图），运行真实 `scripts/phase2/train_sft_v2.py --dry-run`（真实 `Qwen3-8B` Tokenizer + `empty_think_all_turns`）：
     - **治理门禁**：`violation_count = 0`（23 道唯一合法 `train_pool_v2_official_sp`，注册表 SHA-256 `ffcd13eb...`）；
     - **规模与 Token 组成**：`24` 条样本（`24` 唯一原生轨迹、`23` 唯一任务）、`0` 超长拒绝、`76` 有效监督轮、`9,037` 有效监督 Token、`128,177` 总输入 Token；其中 **`Thought 8,048 tok (89.06%)` · `Action 913 tok (10.10%)` · `EOS 76 tok (0.84%)`**；
     - **样本占比 vs 名义监督 Token 占比**：多步恢复 δ (`11` 条, `45.8%` 样本 → **`63.21%`** 名义监督 Token)；单步 α (`9` 条, `37.5%` 样本 → **`16.54%`** 名义监督 Token)；学生局部恢复 (`3` 条, `12.5%` → `13.27%`)；学生完整改写 (`1` 条, `4.2%` → `6.98%`)。
2. **代码与测试验证层次**：
   - `pytest tests/phase2/test_sft_v2_engineering.py` **`6/6 passed`**，包含真实 CPU 端到端 `sft_v2_data` → `DataLoader` → `make_sft_v2_data_collator` → 微型 `Qwen3ForCausalLM` → `num_items_in_batch` 全局有效 Token 均值 Gradient Accumulation (`bs=1, grad_accum=4`) 与 `bs=4` 数值等价验证；
   - 远端固定栈专属层次（`trl.SFTTrainer` + `peft.PeftModel` 双起点真实加载保存）已明确列为 A4a 远端预检必跑项。

---

## 七、面向 Stage A3 的初步数据生产方案与 A4a 待解训练问题（回答问题 11–12）

### 7.1 A3 正式数据生产初步建议（不提前冻结比例与训练参数）

基于本轮实测有效产出率（构型 δ 完整/局部审核通过率 `11/12 = 91.7%`，净产出约 `4.09` 有效轮/例；构型 α 局部审核通过率 `17/18 = 94.4%`）及 A1 历史资产底座：
1. **先修 1 项低成本 CLI 工程补丁再进 A3**：升级 `sft_v2_teacher_cli.py start/step` 将完整观测写只读会话文件，彻底消除长历史终端截断导致的 `case_a2_003` 类绕路；在提示词中轻度约束避免“步数充裕”等元词、引导 α Thought 控制在 80–120 tok。
2. **A3 候选分层母库构成建议（全部取自官方合法 SP 池 3,058 洁净题，暂不批量转 `TRAIN-single`）**：
   - **底座 1 — 历史 V2.2 机械 Tier 1 精选重投影（零生产成本，约 600–900 条）**：全量保留稀缺高质量子集（`61` 多品回退 + `124` 有界查子页 + 过滤长试错离群后的多规格/单值/多词改写精选），并大幅下采样 `1,554` 条 4 步顺风轨至约 200–350 条作同分布快速收束锚点；
   - **底座 2 — 学生自采精选（低成本，约 30–60 条局部恢复/未见题正例）**：主要复用 E1 高效采集更多真实错误前缀（从 `non_sft_563` 与 `sft_seen` 高难池抽取约 150–250 道新题做 E1 K=1 本地推理，预计仅需 ~1.5 小时本机 MLX）；
   - **主力新增 — 订阅 Agent 构型 δ（含 γ 改写专项，约 200–300 例真实错前缀接管）**：重点覆盖 B 错品回退恢复（~45%）、G 检索语义改写（~25%）、C 购买前多规格/单值/跳价决策（~20%）、A 列表选品防错位（~10%）；按本轮 91.7% 通过率与 ~4.1 有效轮/例估算，可产出 **~185–275 条高质量多步恢复轨（~750–1,120 有效监督轮，约 9.5 万–14 万有效 Token）**，分批并行编排总墙钟约 1.5–2.5 小时、\$0 API 费；
   - **定向补充 — 订阅 Agent 构型 α（约 80–120 例）**：专门补齐**合理直接收束对照**（防学成机械多逛/回退仪式）、**单步列表 ID 纠偏**与**高频单值/跳价决策点**。
3. **A3 质量审核流水线**：延续“机械重放与治理门禁 + 独立盲审（全量 δ 与抽检/全量 α）+ 后验环境/Lucene 核验”，严禁 `needs_repair` / `diagnostic_only` 入训练视图。

### 7.2 仍须留待 Stage A4a 轻量受控训练实验回答的问题

1. **训练起点裁决**：`base_fresh_lora`（E0 重训）vs `adapter_continue`（E1 续训）vs `merged_base_fresh_lora`（E1 合并扩 MLP）谁更能同时消除 E1 冲动错买、守住 93%+ 完成率且不复发 E0 子页死循环？
2. **顺风锚点 vs 逆风恢复的名义监督 Token 配比**：在保持快速收束不退化的前提下，多步恢复轨与单步纠偏轨的最佳有效 Token 占比区间是多少？
3. **Thought 长度与 Action 占比影响**：本轮试点母库中 Thought 占 `89.1%`、Action 仅占 `10.1%`，该比例对 8B 模型的动作准确率与推理速度是否带来稀释，是否需要进一步压缩 Teacher Thought 或在 A4a 消融 `no_think` vs `empty_think_all_turns`？
4. **对 Stage D RL 探索空间的保留**：Improved SFT 后的 $\theta_A$ 在边界高难题上的 `Pass@K` 分布与多步探索多样性如何变化？

---

## 八、停止线声明

本轮工作已完成全部 A1 定向修正、A2.1–A2.4 工程建设、30 例正式独立订阅 Agent 试点（+1 例冒烟归档）、独立盲审与后验分级、试点母库预检与回归测试，现**正式停止于 Stage A2**，等待项目负责人与讨论助手审阅，未启动 A3 正式批量数据生产、付费外部 API 或任何远程 GPU 训练。
