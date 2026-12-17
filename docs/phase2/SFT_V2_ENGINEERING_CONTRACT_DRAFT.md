# Phase II Stage A：`SFT-V2` 数据与训练工程合同草案（WP-A1-3）

> **历史草案说明**：本文件为 Stage A1 期间产出的工程合同草案（只读保留以维持研究可追溯性）。在 Stage A2 完成代码落地、真机 Qwen3 Tokenizer / CPU 集成测试及试点预检后，**最新权威工程合同请以 [`SFT_V2_ENGINEERING_CONTRACT.md`](SFT_V2_ENGINEERING_CONTRACT.md) 为准**（亦已修正三端模板一致性表述与名义有效 Token 权重口径）。
>
> **文档状态**：草案（Stage A1 源码核查与最小合成验证产出，不代表 A2 正式代码已实现）。  
> **保护红线**：Phase I 冻结训练入口 [`scripts/train_sft.py`](../../scripts/train_sft.py)、[`src/training/sft_runtime_contract.py`](../../src/training/sft_runtime_contract.py) 与 [`src/training/sft_formal_gate.py`](../../src/training/sft_formal_gate.py) **保持原样只读冻结**；`SFT-V2` 必须在独立模块/入口（如 `scripts/phase2/train_sft_v2.py`、`src/training/sft_v2_data.py`）中实现。  
> **验证依据**：本合同所有技术结论均由固定远程依赖源码（`torch 2.8.0`、`transformers 4.57.6`、`trl 1.12.0`、`peft 0.19.1`）逐行核查及可复现验证脚本 [`scripts/phase2/stage_a1_wp3_contract_verification.py`](../../scripts/phase2/stage_a1_wp3_contract_verification.py)（产出 [`wp3_contract_verification.json`](../../experiments/phase2/stage_a1/wp3_sft_v2_contract/wp3_contract_verification.json)）实证确认。

---

## 一、多轮模板与 `<think>` Token 编码合同

### 1.1 现状三端差异（经实测 Qwen3-8B Tokenizer 确认）

在 `Qwen3-8B`（`enable_thinking=False`）下，空思考块 `<think>\n\n</think>\n\n` 精确对应 **4 个 token**（`[151667, 271, 151668, 271]`）。当前仓库三条工程路径存在明确不一致：

| 工程路径 | 源码位置 | 历史 Assistant 轮是否含 `<think>\n\n</think>\n\n` | 当前待生成 Assistant 轮是否含 `<think>\n\n</think>\n\n` | 实际影响 |
| --- | --- | :---: | :---: | --- |
| **Phase I SFT** | `src/training/sft_data.py:180` | **否**（`0` 次） | **否**（`0` 次） | `apply_chat_template(..., add_generation_prompt=False)` 对所有轮次均不插入空思考块，无论是否传 `enable_thinking=False`。 |
| **评测推理 (`eval_policy`)** | `src/training/policy.py:127` · `mlx_policy.py:108` | **否**（每轮重渲染时剥离历史轮） | **是**（`1` 次，末尾生成头） | 每轮在 `<|im_start|>assistant\n<think>\n\n</think>\n\n` 后生成；同时导致 MLX `trim_prompt_cache` 在第 $t+1$ 轮因第 $t$ 轮空思考块被剥离而重算第 $t$ 轮 assistant tokens（`common_prefix` 在系统+首轮观测处截断）。 |
| **在线 RL (`TokenTrace`)** | `src/training/token_trace.py:24` · `policy.py:201-221` | **是**（每轮追加保留，共 $T$ 次，`env_mask=0`） | **是**（`1` 次） | 追加式 token 流永不重分词历史，保证采样 log-prob 与策略重算 log-prob 逐 token 精确一致。 |

### 1.2 SFT-V2 推荐统一合同与基线可比性声明

1. **SFT-V2 训练侧采用显式可配置的 `assistant_prefix_mode`（默认 `empty_think_all_turns`，即对齐 `TokenTrace` 与推理生成头）**：
   - 每个 assistant 轮次以 `<|im_start|>assistant\n<think>\n\n</think>\n\n` 开头，其中 `<|im_start|>assistant\n<think>\n\n</think>\n\n` 全部掩码为 **`-100`**，仅对 `<content><|im_end|>` 计算监督 Loss。
   - **收益**：① 消除 Phase I SFT（从未在 `<think>\n\n</think>\n\n` 之后见过目标回复）与 `eval_policy`（每轮均在 `<think>\n\n</think>\n\n` 之后生成）在首 token 处的条件分布偏移；② 与 Stage D 在线 RL（`TokenTrace` 全轮保留 4-token 空思考块、`env_mask=0`）实现 **100% 逐 token 对齐**，避免进入 Stage D 时再次发生分布跳变或 log-prob 失配。
2. **评测侧 (`eval_policy.py` / `MLXQwenPolicy`) 暂不修改，以守住 V2.2 全量基线可比性**：
   - 在 `eval_policy.py` 保持冻结的前提下，当前待生成轮已精确匹配 `<think>\n\n</think>\n\n`，仅历史轮少了 4 个不可见空标签 token（语义一致且 100% 兼容既有 Full-E0 / Full-E1 `Dev-SP-256 v1.1` 冻结基线）。
   - **可比性红线**：若未来任何时候决定把 `eval_policy` 也改为追加式（历史轮保留 `<think>\n\n</think>\n\n`）以进一步提升 MLX KV-Cache 复用率，**必须先用新渲染器重跑 E0 / E1 基线，不得直接与旧 V2.2 冻结基线做跨口径比较**。

---

## 二、Turn-Mask 与损失归一化机制（源码与合成实验实证）

### 2.1 固定训练栈（`TRL 1.12.0 + Transformers 4.57.6 + PEFT 0.19.1`）精确梯度公式

经逐行核查本地固定依赖源码（`trl/trainer/sft_config.py:331`、`trl/trainer/sft_trainer.py:119-231, 1749-1791`、`transformers/trainer.py:628-641, 4059-4065, 5605-5622`），确认：

1. `SFTConfig` 在 `use_liger_kernel=False` 时默认启用 `loss_type="chunked_nll"`；
2. `Trainer.__init__` 对 `PeftModel` 解包至 `Qwen3ForCausalLM`，检测到 `forward(..., **kwargs)`，因此 **`self.model_accepts_loss_kwargs = True`**；
3. 每个优化步（`per_device_train_batch_size=1, gradient_accumulation_steps=32`），`Trainer.get_batch_samples` 预先统计整个 32-样本全局批次的**全部有效监督 token 总数**：
   $$N_{\text{global}} = \sum_{b=1}^{32} \sum_{t} \mathbb{I}[\text{labels}_{b,t} \neq -100] = \sum_{b=1}^{32} N_b$$
   （因序列位置 0 恒为 `<|im_start|>system` 且被掩码为 `-100`，shift 前后有效计数严格相等，无差一误差。）
4. `_chunked_cross_entropy_loss` 按 `loss_b = sum_{t in T_b} CE(t) / N_global` 归一化，且 `Trainer.training_step` 在 `model_accepts_loss_kwargs=True` 时**跳过** `/ gradient_accumulation_steps`。因此 32 个 microbatch 累加后的精确优化步目标为**全局 Token 级等权均值**：
   $$\mathcal{L}_{\text{step}} = \frac{\sum_{b=1}^{32} \sum_{t \in \mathcal{T}_b} \ell_{b,t}}{\sum_{b=1}^{32} N_b}$$

### 2.2 合成 PyTorch Autograd 验证与核心工程结论

在 `wp3_contract_verification.json` 的合成实验（混合 1 条 100-token 单轮 Turn-Mask 纠偏、2 条 320-token 4 步顺风轨、1 条 1,000-token 10 步恢复轨）中：

| 归一化模式 | 10-step 恢复 vs 1-turn 纠偏 样本梯度 L2 比 | 1-turn 纠偏 vs 10-step 恢复 单 Token 梯度比 | 工程含义 |
| --- | ---: | ---: | --- |
| **实测现行 `TRL 1.12.0` 全局 Token 均值** | **`3.825×`**（损失贡献 `10.0×`） | `2.615×`（同分布随机向量范数按 $\sqrt{N}$ 缩放，单 token 损失权重严格 `1 : 1`） | **不会发生单轮纠偏 10× 梯度爆炸**；真实风险反而是**单轮纠偏被长轨迹稀释**！ |
| 历史/回退 Microbatch 样本均值 (`/ grad_accum`) | `0.382×` | **`26.15×`**（单 token 损失权重 `10 : 1`） | 若自定义 `compute_loss_func` 且未传 `num_items_in_batch`，将静默翻转至样本等权、剧烈放大短纠偏噪声。 |

**样本条数配比 vs 实际有效梯度配比（极关键）**：

按实测 token 长度（4 步顺风约 `315 tok`、单步纠偏约 `105 tok`、多步恢复约 `850 tok`），在 `TRL 1.12.0` 下：
- 若按样本条数配 `60% 顺风 / 25% 单步纠偏 / 15% 多步恢复`，则实际有效监督 token（梯度）占比为 **`55.1% 顺风 / 7.7% 单步纠偏 / 37.2% 多步恢复`**；
- 若配 `50% 顺风 / 30% 单步纠偏 / 20% 多步恢复`，则有效监督 token 占比为 **`43.9% 顺风 / 8.8% 单步纠偏 / 47.4% 多步恢复`**。

**Thought vs Action Token 占比（真实统计）**：
- Phase I 冻结集（12,570 轮）：`Thought` 均值 **`58.05 tok`（`79.14%`）**，`Action` 均值 **`14.30 tok`（`19.49%`）**，`<|im_end|>` `1.00 tok`（`1.36%`）。
- Dev-SP-256 E1 V2.2（1,631 轮）：`Thought` 均值 **`74.75 tok`（`82.3%`）**，`Action` 均值 **`15.08 tok`（`16.6%`）**。
- *合同要求*：
  1. `SFT-V2` 视图构建与实验报告**必须同时披露“样本条数占比”与“有效监督 Token 占比”**；
  2. 严禁无意覆盖 `TRL 1.12.0` 的 `num_items_in_batch` 全局 token 归一化；如未来需测试显式 `sample_weight` 或 `action_token_weight`，必须作为独立受控实验开关并记录日志；
  3. 严禁在 `SFT-V2` 中引入冗长 250+ token 的外部大模型套话 `Thought`，否则 `Action` 监督占比将被进一步压低至 `<6%` 且严重拖慢 Stage D RL 采样吞吐。

---

## 三、四类文本边界与历史保真纪律

`SFT-V2` 数据母库与加载器必须严格区分以下四类文本，禁止混用：

| 文本层级 | 字段名 | 语义与处置规范 |
| --- | --- | --- |
| **1. 模型原始生成文本** | `raw_model_response` | 策略或 Teacher 实际输出的原文（含原始格式瑕疵），必须原样留档用于审计与溯源。 |
| **2. Harness 归一化动作** | `normalized_action` | 经 Harness V2.2 M1 保守修复的语义等价动作（如去引号/去首尾空白）。 |
| **3. 环境实际执行动作与结果** | `executed_action` + `env_observation_sent` | 实际发往 `ShopSimulator` 执行并产生真实状态转移的动作，及经 M3 状态回显后的完整可见观测。 |
| **4. 监督 Loss 目标文本** | `supervised_content`（写入 `messages`） | **仅针对 `turn_loss_mask[k] == True` 的监督轮**：若仅发生 M1 语义等价格式微瑕，允许将 `Action:` 替换为 `normalized_action`（避免教给学生格式瑕疵），同时记录 `action_canonicalized = true`。**针对 `turn_loss_mask[k] == False` 的学生错误前缀轮**：必须**100% 保留真实发生的历史文本与真实观测序列（包括 M4 软恢复反馈）并掩码为 `-100`**，严禁篡改前缀动作或伪造从未发生过的页面状态。 |

---

## 四、32K 长度预算、治理门禁与双起点续训合同

### 4.1 32K 上下文与截断合同
- V2.2 M3 状态回显（`[商品状态]` + `[价格参考]`）实测在商品详情页平均增加 **`+88.22 tok/轮`**（P50=`91`，P90=`118`，Max=`191`）。对典型 10–15 步恢复轨迹仅增 ~600–1,000 tokens，远低于 `32,768` 上限。
- **硬性规则**：延续 Phase I 的**零静默截断原则**——单条样本渲染后若超过 `max_length`（默认 `32,768`），在数据视图冻结与加载期直接显式报错拦截并记录超长原因，绝不在 Trainer 内静默截断尾部导致 `Action` 或 `<|im_end|>` 丢失。

### 4.2 强制接入 Phase II 治理门禁（修复 `train_sft.py` 缺口）
- 现有 `train_sft.py:78` 仅核对原始 `train` split，**不会拦截已划入 `Hard-Slice-100` 及同簇隔离兄弟 `717784191483` 的官方 `TRAIN-SP` 任务**。
- **`SFT-V2` 强制门禁**：加载任意样本前，必须读取冻结治理注册表 `experiments/phase2/governance/task_governance_registry.csv.gz` 并核验其 SHA-256：
  - 仅允许 `governance_role in {"train_pool_v2_official_sp", "train_pool_v2_single_unallocated"}` 且 `role_status != "available_unallocated_single_dev_rejected"`（若未来需显式排除 `version_a` 接触项亦支持开关校验）；
  - 任何落入 `dev_sp_256_v1_1`、`hard_slice_candidate`（含 `717784191483`）、`pilot_30_source`、`reserved_fresh_holdout_source`、`milestone_test_1343`、`rem_test_single_116` 的 `task_id` 直接 `raise ValueError("GOVERNANCE_LEAKAGE_VIOLATION")` 中止训练。

### 4.3 双初始化与 LoRA 继承合同（支持 E0 重训 vs E1 续训受控对照）
- `scripts/train_sft.py:59` 显式拒绝 `adapter_path`。`SFT-V2` 需新增清晰、可审计的初始化模式 `init_mode`：
  1. `base_fresh_lora`（`E0 Base` 起步）：从 `Qwen3-8B` Base 挂载全新 `LoraConfig`（支持配置 `r`、`alpha`、`target_modules`，如对照组 `[q/k/v/o_proj]` 或扩展至 MLP）。
  2. `adapter_continue`（`E1 Adapter` 续训）：从 `Qwen3-8B` Base 通过 `PeftModel.from_pretrained(model, adapter_path, is_trainable=True, local_files_only=True)` 加载已有 LoRA 权重继续训练（不复用旧 optimizer/scheduler 状态，因为数据分布与调度器全新；需校验 `adapter_config.json` 与当前 LoRA 结构一致，且显式校验不传入 `peft_config` 给 `SFTTrainer` 以免双层嵌套 PEFT！）。
  3. `merged_base_fresh_lora`（可选备选）：先将 E1 adapter 合并进 BF16 基座权重，再挂载新 LoRA（若需在 E1 基础上扩展 `target_modules` 至 MLP 时使用，避免直接续训时模块集合不匹配）。

---

## 五、`SFT-V2` 分层母库 JSONL Schema 草案（前向兼容 Stage B/C/D）

每条记录存储于隔离目录（如 `data/sft_v2_pool/`），包含训练投影字段与轻量前向兼容溯源字段：

```json
{
  "record_id": "sftv2_<uuid>",
  "schema_version": "sft-v2-record-v1",
  "task_id": "922242361311",
  "scenario": "single_persona",
  "source_pool": "train_pool_v2_official_sp",
  "governance_registry_sha256": "<sha256>",
  "sample_type": "full_positive | multi_step_recovery | single_step_patch",
  "data_origin": "historical_v22_reprojected | student_e0_self | student_e1_self | teacher_alpha | teacher_beta | teacher_gamma | teacher_delta | teacher_api",
  "capability_tags": ["wrong_first_click_backtrack", "multi_opt"],
  "harness_version": "v2.2-v2_default",
  "harness_config_sha256": "7b12670c359962ca767a8ee61b50f8dba7cd6300b972b5aa4c218036fc14a1d9",
  "env_protocol_version": "v2",
  "env_seed": 1,
  "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
  "turn_loss_mask": [false, false, true, true],
  "turn_records": [
    {
      "turn_index": 0,
      "actor": "student_e1 | teacher_sub | historical_gpt56",
      "raw_model_response": "...",
      "normalized_action": "...",
      "executed_action": "...",
      "action_canonicalized": false,
      "harness_intervention": "none",
      "observation_sent_sha256": "..."
    }
  ],
  "branch_metadata": {
    "branch_turn_index": 2,
    "prefix_model_id": "qwen3-8b-e1-mlx-q8",
    "student_original_response_at_branch": "Thought: ... Action: click[buy now]",
    "student_original_terminal_outcome": {"r_succ": 0.0, "r_option": 0.0, "purchased_asin": "..."},
    "diagnostic_critique": null
  },
  "verification": {
    "env_executed_ok": true,
    "v22_reward_metrics": {"r_succ": 1.0, "r_price": 1.0, "r_option": 1.0, "r_attribute": 1.0, "r_category": 1.0},
    "causal_visibility_reviewed": true,
    "review_tier": "Tier1 | Tier2_refreshed | New_Verified"
  }
}
```

> **前向兼容边界声明**：保留 `messages`、`turn_records` 与 `branch_metadata` 的目的是低成本留存真实原始现场，**并不假设** `student_original_response_at_branch` 与 Teacher 纠偏天然构成合格 Stage C DPO 对（仍需排除异源文风混杂），也**不假设**仅靠 `(task_id, env_seed, actions)` 未来就能 100% 复原历史现场。

---

## 六、面向 A2 的最小工程缺口清单（可直接复用 vs 必须新建）

| 能力项 | 现有代码复用状态 | A2 最小开发需求 |
| --- | --- | --- |
| Harness V2.2 (`M1-M5`) 与 `remote_teacher_env_service` V2 | **100% 直接复用** | 零修改，保持冻结。 |
| 治理注册表与隔离校验 (`src/data/task_governance.py`) | **直接复用基础逻辑** | 新增 1 个轻量只读门禁函数 `assert_sft_v2_task_ids_allowed(task_ids, registry_path)`。 |
| `SFTTrainer` / `SFTConfigSpec` 基础构造 (`src/training/sft.py`) | **核心配置逻辑可复用** | 新建 `src/training/sft_v2.py`：支持 `base_fresh_lora` 与 `adapter_continue`（防双层 PEFT 嵌套）、保留 TRL 1.12.0 全局 token 均值并记录有效 supervised token 统计。 |
| 多轮分词与 Turn-Mask (`src/training/sft_data.py`) | **字符偏移核验算法可复用** | 新建 `src/training/sft_v2_data.py`：支持 `turn_loss_mask` 逐轮掩码、`assistant_prefix_mode="empty_think_all_turns"`、M1 目标动作规范化与严格前缀原样保留、零静默截断校验。 |
| 训练入口 (`scripts/train_sft.py`) | **严禁改动（Phase I 冻结）** | 新建隔离入口 `scripts/phase2/train_sft_v2.py`（读取 `sft_v2_pool` + `selection_manifest` 视图 + 强制治理门禁）。 |
| 环境前缀重放与受限交互接口（服务 A2 数据生产试点） | 复用 `TeacherEnvClient` + `ShopHarnessV2` | 新建轻量 `scripts/phase2/sft_v2_env_stepper.py`：支持从任意训练侧学生错误前缀精确重放至分叉点 $t^*$，供构型 α / γ / δ 实测验真。 |
