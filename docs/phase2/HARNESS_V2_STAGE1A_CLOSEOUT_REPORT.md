# Shopping-Agent-RL Phase II Stage 1A Closeout — Harness V2 Quality Patch 修订报告

> **工作线**：Harness Workstream (`phase2/stage1a-harness-v2`)
> **前置基线**：Base `fbbdfba` → WP4 `bb1e262` → WP5 `b7fe280` → **Closeout Quality Patch (`v2.1`)**
> **合规声明**：纯 CPU 局部修订与验证；**零 GPU/NPU/Apple GPU、零远程算力、零付费 API、零真实模型推理或训练、零修改 Phase I 冻结合同、零修改 Data Workstream (`Dev-SP-256 v1.1` / `Smoke-32 v1.1` / 治理注册表)**，未合并分支、未启动 WP6。

---

## 一、审阅问题逐项核实与闭环清单

| # | 审阅提出的问题 | 源码核实结果 | 本轮处理措施 | 保持不变的原设计 |
|---|---|---|---|---|
| **1** | **M4 服务端拒绝后恢复安全**：原 `on_env_invalid_step()` 未核验副作用即提示“页面状态未变化”并允许继续 | **成立**（真实漏洞：`rollout.py` 对任意 4xx `invalid_action` 或 HTTP 200 `action_valid=False` 均调用同一兜底函数，未检查 `step_done`、`post_obs == pre_obs` 或是否为 `buy now`） | 拆分为严格安全的 `on_env_malformed_error()` 与 `on_env_invalid_step()`；仅对 **HTTP 422 `malformed_action`**（确定未调用 `env.step`）及 **HTTP 200 `action_valid=False` 且逐字节核验 `done=False ∧ 非 buy now ∧ post_obs==pre_obs ∧ post_avail==pre_avail`** 允许有限恢复；其余一律安全中止为 `server_state_uncertain`；基础设施错误继续直接抛出 | 本地拦截恢复路径、不引入复杂事务框架 |
| **2** | **M4 不同值规格改选震荡保护**：原实现按累计不同值改选次数 $\ge 4$ 拦截，会误拦合法新值探索 `A→B→C→D→E→F` | **成立**（4,029 题增量核查显示全部 1,228 次改选中 442 次为新值探索，33 题探索了 $\ge 4$ 个不同新值） | 将同值重复点击保护与不同值震荡保护彻底解耦：**默认关闭不同值震荡保护（`option_oscillation_mode="off"`）**，并提供独立可选模式 `"revisit_guard"`（仅按旧值回访计数 `group_revisit_counts` 拦截周期回访如 `A→B→A→B→A`，**永不拦截全新值探索**，且触发后仍放行新值） | 保留并默认开启确定无进展的同值重复点击保护（0/8,173 观测变化） |
| **3** | **M1 紧邻多动作边界**：`search[灰色]click[buy now]` 无空格紧邻未被多动作正则捕获 | **成立**（`_MULTI_ACTION_TOKEN_RE` 仅匹配空白/标点前导，未匹配 `]` / `】` 紧邻的 `search[` / `click[`） | 增补 `_ADJACENT_ACTION_RE = r"[\]】]\s*(search\|click)[\[\【]"`，覆盖带空格、换行及无空格紧邻多动作；保持 `clickables` 精确命中优先，100% 保护合法内嵌方括号规格与合法含方括号搜索词 | 保守零猜测原则、双端共享 `parse_action_v2` |
| **4** | **M2 状态追踪降级过早恢复**：`tracking_degraded = parsed.degraded` 会随下一轮 HTML 正常而自动重置为 `False` | **成立**（若上一轮漏记一次有效点击，下一轮正常页面会误恢复可信状态） | 改为**商品级粘性降级（Sticky Item-Scoped Degradation）**：一旦当前商品出现解析异常、跨组歧义或未映射有效点击，即调用 `mark_degraded(reason)` 锁定降级，后续同商品页及子页往返均保持降级（关闭 M3 回显、M4 规格拦截与 M5 提醒），**仅在进入 `search`/`results` 或切新商品清空服务端状态后才安全恢复** | M2 同步上游状态机语义（子页往返保留、返回列表清空） |
| **5** | **V1/V2 协议身份与 Dev 随机条件**：默认 V1 路径 `expected_proto=None` 可静默误连 V2 服务端；Dev 模式未强校验 `train_rng` | **成立**（`eval_policy.py` 默认 V1 未传 `expected_protocol_version="v1"`，也未把 `train_rng` / `catalog_sha256` 纳入 Dev 健康校验） | 无论 V1/V2 均显式传递 `expected_protocol_version`（缺失字段的旧 V1 服务端兼容视作 `"v1"`，误连 `"v2"` 立即拒绝）；`--allow-dev-manifest` 默认强校验服务端 `train_rng == rng_contract(base_seed)`（附 `--allow-unseeded-dev-env` 调试逃生阀），`/health` 与 `eval_identity.json` 补录 `rng_mode`、`catalog_sha256`、`custom_manifest_sha256`、`single_threaded` | Phase I 冻结合同与历史补评入口 0 破坏 |
| **6** | **统一有效生成预算与阻塞边界语义**：`max_total_turns` 与 `max_action_steps` 双入口可能冲突 | **成立**（两参数未在 CLI 层冲突校验，也未落盘单一权威有效值） | `eval_policy.py` 在 `--harness-config` 显式冲突时直接 `ValueError` 拒绝，未覆盖时自动对齐 `max_action_steps`；`AgentRollout` 以 `effective_max_generation_turns = min(max_action_steps, harness_max)` 作为唯一循环与 M5 剩余轮数上限并落盘；明确文档与代码语义：**`max_consecutive_interventions=3` = 允许连续 3 次恢复反馈、第 4 次触发熔断；`max_total_interventions=6` = 允许单局累计 6 次恢复反馈、第 7 次熔断** | 30 / 3 / 6 默认参数值不变；本地拦截消耗生成轮数 |
| **7** | **Evaluation V2 解耦模型错误与系统失败**：原 `invalid_action_rate` 按终局终止状态统计，V2 下会掩盖“模型犯错但被恢复”的真实错误率 | **成立**（V2 软恢复使“模型犯错”与“系统终局终止”不再重合） | 原生 `TurnDecision` / `turns.jsonl` 新增 `raw_action_class` 与 `intervention_category`；`eval_v2_report.py` (`v1.2`) 新增 **`four_layer_audit`**（A 模型原始行为 / B Harness 干预 / C 模型恢复能力 / D 系统终局与成本），严格排除环境括号 bug 与 M5 合法下单提醒，缺失原生字段的旧日志显式标 `not_computable` 不视作 0 错误 | 保留 8 项终局指标、11 类粗分类与配对统计兼容 |

---

## 二、服务端拒绝动作后的最终安全恢复策略

为避免未经证实的假设或状态不同步，本轮将服务端异常与拒绝严格划分为四类（详见 [`src/harness/shop_harness.py`](../../src/harness/shop_harness.py) 与 [`src/training/rollout.py`](../../src/training/rollout.py)）：

1. **Path S1（确定未调用 `env.step` → 允许有限软恢复）**：`TeacherEnvError` 且 `status_code == 422` 且 `error_code == "malformed_action"`。经核对 `remote_teacher_env_service.py:385`，服务端在进入 `env.step()` 之前即返回 422，100% 无副作用、会话存活、当前 `available_actions` 可信。记录为 `server_malformed_recovery`（`m4_server_recovery`），消耗 1 轮总预算与阻塞干预预算。
2. **Path S2（HTTP 200 且 `action_valid=False` → 仅当 4 项安全门禁全过才允许恢复）**：
   - Gate 1：`step_done is False`（会话未终止）；
   - Gate 2：执行动作非 `click[buy now]`（绝不对可能已触发结算的购买动作做自动重试）；
   - Gate 3：服务端返回了完整非空的 `post_observation` 与 `post_available_actions`；
   - Gate 4：`post_observation == pre_observation` **且** `post_available_actions == pre_available_actions`（逐字节核证页面与按钮确未发生任何副作用）。
   - 全部通过才允许有限软恢复（`server_invalid_recovery`）；**任一门禁不通过即标记 `tracker.mark_degraded(...)` 并立即安全中止为 `server_state_uncertain`（`m4_server_unsafe_abort`）**，绝不向模型撒谎“页面状态未变化”。
3. **Path S3（未知 4xx / 非 422 `invalid_action` 错误 → 立即安全中止）**：无法证明 `env.step` 未执行或会话是否仍有效 → 中止为 `server_state_uncertain`。
4. **Path S4（连接失败、超时、HTTP 500/503/409 → 基础设施异常）**：继续直接 `raise TeacherEnvError`，由 `evaluate_policy` 记入 `errors.jsonl`（`infrastructure_error`），**绝不伪装成模型策略失败**。

---

## 三、最终 Harness V2 配置与默认行为说明（`v2.1`）

| 预设名 | M1 规范化 | M2 粘性追踪 | M3 状态回显+价格锚定 | M4 同值连点保护 | M4 不同值震荡保护 | M4 软恢复+安全中止 | M5 下单软提醒 | 定位 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `v1` (`NoOpV1Harness`) | 关 | 关 | 关 | 关 | 关 | 关 | 关 | Phase I 冻结基线与补评 |
| `v2_minimal_guard` | 开 | 开 | 关 | 开 (`block_all_redundant`) | **关 (`off`)** | 开 (`30/3/6`) | **关 (`off`)** | 零正常轮分布偏移对照组 |
| **`v2_default`（推荐默认）** | 开 | 开 | 开 | 开 (`block_all_redundant`) | **关 (`off`)** | 开 (`30/3/6`) | **关 (`off`)** | WP6 默认 V2 对照配置 |
| `v2_with_buy_remind` | 开 | 开 | 开 | 开 (`block_all_redundant`) | **关 (`off`)** | 开 (`30/3/6`) | 开 (`soft_remind_once`, `min_rem=2`) | M5 专项研究配置 |

> **关于 M5 的当前状态与未来研究问题**：M5 在 `v2_default` 中保持**默认关闭**。在 4,029 题历史数据中共有 651 次未选齐即点 `buy now`（其中 647 次 `r_option < 1`，249 次仅余单值有效组），但 CPU 脚本案例不能证明真实模型收益。未来在 WP6 / 后续真实模型评测中，可通过同题对比 `v2_default` vs `v2_with_buy_remind` 观察：① 收到提醒后模型实际补选并提高 `r_option` 的比例；② 是否在合法等效替代品（含非必选页面组）上产生无谓弃购或步数浪费；③ 补选第二规格触发跳价时，在 M3 价格锚定保护下 `08_B1` 弃购率是否保持不升。WP6 起步不强制一开始就跑完整 M5 消融。

---

## 四、Evaluation V2 四层解耦设计与直观示例

升级后的 `eval_v2_report.py` (`phase2-eval-v2-report-v1.2`) 在 `four_layer_audit` 中明确区分四个层面：
- **A. 模型原始行为 (`model_raw_behavior`)**：`raw_model_error_turn_rate`（逐轮）与 `episodes_with_raw_model_error_rate`（逐局），明确统计 `model_format_repairable`、`model_format_unparseable`、`model_ambiguous_output`、`model_invalid_action`；**绝不将 `valid_env_parser_bug_bracket`（环境解析 bug）、`valid_buy_with_unselected_groups`（M5 合法下单）或 `valid_but_redundant_reclick` 混作模型无效动作错误**；旧日志缺字段时标 `not_computable`（绝不默认零错误）。
- **B. Harness 干预 (`harness_interventions`)**：按大类 `intervention_category`（`m1_parser_compat`、`m1_format_normalization`、`m4_local_invalid_recovery`、`m4_local_loop_guard`、`m4_server_recovery`、`m4_budget_exhausted`、`m4_server_unsafe_abort`、`m5_soft_buy_reminder`）与细类双栏计数。
- **C. 模型恢复能力 (`model_recovery_dynamics`)**：严格区分“下一轮生成合法动作率（`m4_next_turn_valid_action_rate`）”、“下一轮真正推进环境率（`m4_next_turn_env_progress_rate`）”、“下一轮复错率（`m4_next_turn_repeat_error_rate`）”、“预算熔断率”、“服务端不确定中止率”与“恢复后最终成功局数（描述性统计，附因果边界声明）”。
- **D. 系统终局与成本 (`system_outcomes_and_cost`)**：`system_invalid_termination_rate`（与模型原始错误率分离）、`system_server_unsafe_abort_rate`、`mean_generation_turns`、`mean_env_steps`、`mean_extra_recovery_turns`。

**真实 CPU 四场景原生示例结果**（[`experiments/phase2/harness_v2_validation/closeout_v2_1/four_scenario_eval_v2_report.md`](../../experiments/phase2/harness_v2_validation/closeout_v2_1/four_scenario_eval_v2_report.md)，`provenance="synthetic_fixture"`，脚本化动作非真实 LLM 推理）：
- **场景 1 (`697892569507`)**：模型子页误点 `buy now`（原始错）→ M4 本地软恢复 → 模型回退并购买成功；
- **场景 2 (`931194526893`)**：合法内嵌方括号（环境 bug，不计模型错）+ 同值连点被 M4 拦截 + 合法 `buy now` 被 M5 提醒 → 补选 `8g` 成功；
- **场景 3 (`853213556344`)**：受控注入“服务端返回 `action_valid=False` 但 `post_observation` 已漂移” → 触发 Gate 4 安全中止 `server_state_uncertain`；
- **场景 4 (`577054232516`)**：连续 4 次模型无效点击 → 前 3 次恢复反馈、第 4 次触发 `invalid_action_exhausted` 熔断；
- **报表直观解耦效果**：模型原始错占 `6/23` 轮（`3/4` 局），环境括号 bug 单列 `1` 轮，同值连点单列 `1` 轮，M5 提醒单列 `1` 轮；系统无效终止仅 `1/4` 局，服务端不确定安全中止 `1/4` 局，平均额外恢复生成成本 `+1.75` 轮/题。

---

## 五、本轮实测验证与 WP6 集成准备条件

### 5.1 测试与校验结果（如实报告全貌）
- **定向 CPU + 真实 ShopSimulator/Lucene Pytest**（含新增 [`test_closeout_quality_patch.py`](../../tests/harness/test_closeout_quality_patch.py)）：**205 passed, 0 failed, 4 skipped (`9.21s`)**。
- **4,029 题历史增量离线检查**（[`closeout_4029_delta_check.json`](../../experiments/phase2/harness_v2_validation/closeout_v2_1/closeout_4029_delta_check.json)）：M2 粘性降级 `0 / 4,029` 误触；全部 1,228 次改选精确拆分为 442 次新值探索 + 786 次旧值回访（支持默认关闭不同值震荡保护）。
- **官方 `tools/handoff.py --verify --base fbbdfba`**（见下文实测输出）：确认相对 Stage 0A 基线回归 0、冻结合同未改动、新增宽泛 `except` 0 处；仓库原有 14 项因本机缺少远程/训练依赖或 untracked `data/` 导致的基线失败如实存在且未新增任何失败。

### 5.2 WP6 集成准备条件与接口注意事项
当前 Harness 工作线已完全满足 WP6 集成前准备条件。经只读查阅 Data Workstream (`phase2/stage0b-eval-dataset-production`) 的独立状态单 `STAGE_0B_DATA_STATUS.md`，双方文件修改面**零冲突**；WP6 合并两条分支后需完成以下 3 项集成工作（均留待 WP6 执行）：
1. **Dev v1.1 Overlay 加载集成**：Data Workstream 通过 `src/data/phase2_dataset_loader.py` 的 `apply_synthesized_overlay_to_product(product, overlay, verify_gt_sha256=True)` 为 `dev_sp_256_v1.1.jsonl` / `dev_smoke_32_v1.1.jsonl` 动态注入 `instruction_simple` 与 `user_persona`。WP6 需在 `remote_teacher_env_service.py`（或预构建带 SHA-256 指纹的 Dev runtime catalog JSON）中接入该 overlay，并确保 V1 与 V2 服务端加载完全相同的 overlay + `--train-seed 1`。
2. **首次真实 E1 模型对照验证**：先在 `dev_smoke_32_v1.1` 上分别跑 `E1 + v1`（连 `--protocol-version v1 --train-seed 1`）与 `E1 + v2_default`（连 `--protocol-version v2 --train-seed 1`），核对原生 `four_layer_audit`、M3 零样本 OOD 稳定性及 Apple GPU / 远端推理速度；再扩展至 `dev_sp_256_v1.1`。
3. **可选专项对比（视首次结果决定）**：按需补充 `v2_minimal_guard`（隔离 M3 影响）与 `v2_with_buy_remind`（评估 M5 真实收益与副作用）。
