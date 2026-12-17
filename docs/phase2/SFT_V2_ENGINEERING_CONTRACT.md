# Phase II Stage A：`SFT-V2` 正式数据与训练工程合同（Stage A3.0 Hardened · Rev 1.1）

- **文档状态**：**Stage A3.0 fail-closed 加固正式版（Rev 1.1）**（在 Stage A2 Rev 1.0 基础上完成 WP-A3.0-1/2/4 工程补丁；取代 A1 草案 [`SFT_V2_ENGINEERING_CONTRACT_DRAFT.md`](SFT_V2_ENGINEERING_CONTRACT_DRAFT.md)）
- **保护红线**：Phase I 冻结训练入口 [`scripts/train_sft.py`](../../scripts/train_sft.py)、[`src/training/sft_runtime_contract.py`](../../src/training/sft_runtime_contract.py)、[`src/training/sft_formal_gate.py`](../../src/training/sft_formal_gate.py) 与冻结 V2.2 评测入口 [`scripts/eval_policy.py`](../../scripts/eval_policy.py) **零修改保持冻结**。
- **已实现隔离模块**：
  - 前缀精确重放与分叉执行：[`src/training/sft_v2_replay.py`](../../src/training/sft_v2_replay.py)
  - 因果可见性三视图与严格白名单防泄漏守卫：[`src/training/sft_v2_teacher_views.py`](../../src/training/sft_v2_teacher_views.py)
  - 受限文件验真交互 CLI（v2）与单步执行器：[`scripts/phase2/sft_v2_teacher_cli.py`](../../scripts/phase2/sft_v2_teacher_cli.py) · [`scripts/phase2/sft_v2_alpha_runner.py`](../../scripts/phase2/sft_v2_alpha_runner.py)
  - 治理零泄漏与转换证明强门禁：[`src/data/task_governance.py`](../../src/data/task_governance.py)（`assert_sft_v2_task_ids_allowed`）
  - 母库投影、Fail-Closed 门禁、Turn-Mask、可配置模板与统计：[`src/training/sft_v2_data.py`](../../src/training/sft_v2_data.py)
  - 双起点初始化、正式训练授权护栏、Collator 与训练预检入口：[`src/training/sft_v2.py`](../../src/training/sft_v2.py) · [`scripts/phase2/train_sft_v2.py`](../../scripts/phase2/train_sft_v2.py)
  - 回归与 CPU 集成测试：[`tests/phase2/test_sft_v2_engineering.py`](../../tests/phase2/test_sft_v2_engineering.py) · [`tests/phase2/test_stage_a3_0_quality_patch.py`](../../tests/phase2/test_stage_a3_0_quality_patch.py)（`12/12 passed`）

---

## 一、原始数据母库、四类文本边界与多视图投影合同

1. **分层母库与质量门禁**：母库 JSONL（如 `experiments/phase2/stage_a2/sft_v2_pilot_pool/master_pool.jsonl`）可同时保存完整历史成功示范、学生自采完整/局部恢复、单步 Teacher 纠偏（α）、多步 Teacher 恢复（δ/γ）与原始错误前缀。每条记录强制携带 `review_status`（`full_supervision_candidate` / `partial_supervision_candidate` / `needs_repair` / `diagnostic_only` / `excluded`）。
   - `load_sft_v2_selection_view` **硬性拒绝**将 `needs_repair`、`diagnostic_only`、`excluded` 投影进入训练视图，**绝不以终局满分替代过程质量审核**。
2. **四类文本严格分界（已在 `validate_sft_v2_record` 强制校验）**：
   - `raw_model_response`（原始模型/Teacher 输出）
   - `normalized_action`（Harness M1 语义等价规范化动作）
   - `executed_action` + `observation_sent_sha256`（真实环境执行与 V2.2 反馈）
   - `messages` 监督目标文本：
     - 对 `turn_loss_mask[k] == False` 的学生错误前缀轮，**强制与 `raw_model_response` 逐字一致**（校验篡改即报错），真实保留学生错误历史与 M4 软反馈并全量掩码 `-100`；
     - 对 `turn_loss_mask[k] == True` 的监督轮，允许仅在标记 `action_canonicalized=true` 时对末尾 `Action:` 行做可追溯 M1 规范化。
3. **共享来源与防重复加权（`source_lineage_id`）**：
   - 支持从同一条多步恢复原生记录派生多个合法训练视图（如 `derive_single_step_view_from_recovery` 派生单步局部视图），共享相同 `source_lineage_id`；
   - `load_sft_v2_selection_view` 默认 `allow_duplicate_lineage=False`，**自动拦截同一 `selection_manifest` 内对同一原生轨迹无意重复加权**。

---

## 二、Turn-Masked SFT 与可配置模板合同

1. **三种显式可配置模板策略（`assistant_prefix_mode`）**：
   - `empty_think_all_turns`（默认推荐）：所有 assistant 轮统一以 `<|im_start|>assistant\n<think>\n\n</think>\n\n` 开头，4-token 空思考块 `[151667, 271, 151668, 271]` 全程掩码 `-100`，仅监督 `<content><|im_end|>`。
     - **精确对齐边界声明（Rev 1.0 校准）**：该模式与 Stage D `TokenTrace` 及推理待生成头逐 Token 对齐；但在冻结 `eval_policy.py` 仍剥离历史 assistant 轮空思考块的前提下，**不宣称训练、评测、RL 三端已 100% 逐 Token 一致**。本轮不修改冻结 V2.2 评测入口；若未来更改评测模板，须用相同权重重跑可比基线。
   - `no_think`：显式无 `<think>` 前缀（与 Phase I `sft_data.py` 兼容，供消融对照；实测发现 Qwen3 原生 `apply_chat_template` 在对话以 assistant 结尾时会自动给末轮插空 think，本实现已显式处理尾部哨兵 user 校验避免隐式漂移）。
   - `eval_policy_last_turn_only`：仅最后 assistant 轮带空 think 前缀（对齐单次 `eval_policy` 渲染，供消融对照）。
2. **Turn-Mask 硬性边界校验（已在真实 Qwen3-8B Tokenizer 验证）**：
   - 拒绝 `len(turn_loss_mask) != assistant_turn_count`；
   - 拒绝全 `False` 无有效监督样本（`ValueError("all-masked")`）；
   - 精确校验监督 `<|im_end|>` EOS 数量 == `sum(turn_loss_mask)`、无 token 跨掩码边界；
   - **零静默截断**：超过 `max_length`（默认 `32768`）显式抛出 `OverLengthSampleError` 或在批量统计中显式拒绝并记录，绝不静默截断尾部。

---

## 三、Loss 归一化、双口径统计与治理门禁合同

1. **Loss 归一化与名义权重口径**：
   - 沿用 `TRL 1.12.0 + Transformers 4.57.6` 默认全局有效 Token 均值归一化（`num_items_in_batch`）；
   - **概念严谨声明**：训练视图统计中的 `nominal_supervised_token_share_pct` 表示全局 Token 均值下每个有效监督 Token 的直接 Loss 系数占比（**名义监督权重**），**不等同于已测得的真实参数梯度范数贡献比例**。本轮不引入自定义 Action 加权或 `sample_weight`。
2. **强制多维训练视图报告（`train_sft_v2.py --dry-run` 自动输出）**：
   - 独立任务数、唯一原生轨迹数（`unique_native_lineages`）、实际训练样本数、超长拒绝数、有效监督轮数、有效监督 Token 数、总输入 Token 数、Thought / Action / EOS Token 数及占比，以及按 `sample_type`、`data_origin`、`capability_tag` 的样本数与名义监督 Token 占比。
3. **Phase II 治理零泄漏门禁（`assert_sft_v2_task_ids_allowed`）**：
   - 强制读取冻结注册表 `experiments/phase2/governance/task_governance_registry.csv.gz` 并记录 SHA-256；
   - 严禁任何 `dev_sp_256_v1_1`、`hard_slice_candidate`（含隔离同簇兄弟 `717784191483`）、`pilot_30_source`、`reserved_fresh_holdout_source`、`milestone_test_1343`、`rem_test_single_116` 及未知任务进入；
   - 默认 `allow_converted_single=False`，**未分配 `TRAIN-single` 未经正式 Spec V2 转换与审核前禁止直接充当 `single_persona` 监督数据**。

---

## 四、双起点初始化合同与本地/远端验证边界声明

1. **支持三种可配置 `init_mode`**：
   - `base_fresh_lora`（E0 Base + 新 LoRA）；
   - `adapter_continue`（E0 Base + `PeftModel.from_pretrained(..., is_trainable=True)`，校验 `r` 与 `target_modules` 一致并显式传 `peft_config=None` 防双层 PEFT 嵌套）；
   - `merged_base_fresh_lora`（先 `merge_and_unload()` 再挂新 LoRA，用于扩充 `target_modules` 至 MLP）。
2. **验证层次诚实披露（不修改本地冻结依赖、不启动远程 GPU）**：
   - **已在本机 CPU 端到端实测通过**：治理门禁（含受保护集/同簇/未转 single 拒绝）、因果三视图防泄漏、四类文本保真与重复 lineage 拦截、真实 Qwen3-8B Tokenizer 三种模板与多组合 Turn-Mask/EOS/超长拒绝、以及 `sft_v2_data` → `make_sft_v2_data_collator` → `DataLoader` → 微型 `Qwen3ForCausalLM` → `num_items_in_batch` 全局有效 Token 均值 Gradient Accumulation (`bs=1, grad_accum=4`) → `AdamW` 真实参数更新与 `bs=4` 全批次数值等价校验（误差 `< 1e-4`）；`train_sft_v2.py --dry-run` 在真实 24 条试点视图上端到端跑通。
   - **留待 A4a 远端固定训练栈（`torch 2.8.0 + transformers 4.57.6 + trl 1.12.0 + peft 0.19.1`）开机前补跑的最小预检**：因本机 `.venv-shopsim-cpu` 未安装 `accelerate` / `trl` / `peft`，`trl.SFTTrainer` + `peft.PeftModel.from_pretrained`（`adapter_continue` 与 `merged_base_fresh_lora` 真实加载保存）须在 A4a 远端 GPU 预检中执行 1 次 2-step 冒烟测试。

---

## 六、Stage A3.0 Fail-Closed 工程加固增量条款（Rev 1.1）

1. **Teacher CLI v2 完整观测文件交付与零侧信道合同（WP-A3.0-1 / WP-A3.0-2）**：
   - `start`、`state`、`step` 均将完整观测包原子写入会话受限目录 `obs_views/<session_id>/turn_XXX_*.json` 并执行写后回读 SHA-256 与字节长度校验（禁止静默截断）；stdout 仅输出 `<750 bytes` 严格白名单摘要；
   - `step` 强制校验 `--ack-obs-sha256` 及磁盘观测文件完整性，并逐轮重放 `prefix_turns_verified + teacher_turns` 验证 `verified_exact == True`；
   - 彻底移除运行时对隐藏 `task_id` 的字符串扫描，纯以结构化白名单键名保证零真值侧信道。
2. **精确重放状态分界合同（WP-A3.0-2）**：
   - `replay_to_branch` 严禁在无参考输入时返回 `verified_exact=True`，显式输出 `verification_status`（`verified_exact` / `unverified_no_reference` / `incomplete_reference` / `mismatch` / `replay_error`）、`verified_fields`（覆盖 `tracker_state_snapshot`、预算与干预）及 `unverifiable_fields` 历史边界。
3. **三视图严格结构化白名单（WP-A3.0-2）**：
   - `assert_decision_view_clean` 强制校验顶层/消息/可用动作白名单（未知字段 fail-closed）、前缀轮数与原文一致、以及无分叉学生响应/未来观测混入。
4. **SFT-V2 Fail-Closed 准入与正式训练授权合同（WP-A3.0-4）**：
   - `turn_loss_mask` 仅接受严格 Python `bool`（拒绝 `"false"`/`0`/`1`/`None`）；`turn_records` 缺失/错长 fail-closed 拦截；
   - 禁止 `source_lineage_id` / `scenario` / `source_pool` 静默默认值；监督轮仅允许原生一致、可追溯 M1 规范化或经审批且保持原 Action 不变的受控 Thought 修订；
   - 完整保留 `audit_caveats`、`masked_turn_reasons` 与 `verification_boundaries` 至投影视图与统计报告；
   - `train_pool_v2_single_unallocated` 即使开启 `allow_converted_single=True` 亦须提供逐题已审批 `conversion_proof`，否则 fail-closed 拒绝；
   - `selection_manifest` 强绑定 `master_pool_sha256` 与 `governance_registry_sha256`；`train_sft_v2.py` 非 `--dry-run` 必须同时具备 `--authorize-formal-training` 与 `approval_status="approved_for_formal_training"`，否则直接抛出 `FORMAL_TRAINING_BLOCKED`。
