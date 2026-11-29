# Current single_persona dataset deviation

The historical P3b-v1.1 collection plan targeted 6000 successful trajectories
per scenario (approximately two demonstrations per task) across two active
scenarios. The recorded run `formal-20260909T035508Z-17af7151` completed Pass A
for single_persona, reached 3000/3000 coverage slots, and was stopped before
Pass B/C when the teacher API budget was exhausted. Its collection status and
raw accepted artifacts remain historical and unchanged.

The current offline decision is a budgeted dataset freeze for
`single_persona` only. It starts from 2673 candidate accepted unique tasks and
freezes 2659 after offline terminal-integrity and target-id-exploitation gates;
there is one demonstration per task. Teacher models are retained as recorded.

`persona-policy-sanitizer-v1` removes identifier-only persona fields (including
`用户ID`) from policy-visible prompts. This changes the Persona policy-observation
contract; the historical Persona fixed-128 result is therefore historical only.
Future Base, SFT, Direct GRPO, and SFT→GRPO Persona runs must use this same
sanitizer version and a newly collected/evaluated sanitized Persona baseline.

## Dual context-cap runtime views

Correction: the immutable `single_persona_budgeted_v1` corpus freezes **2659**
examples (not 2668). Its content SHA256 remains
`e61bb4515d07da9a1c589454b9bfeefd31c57ed306675ac809998c1040e6646c`.

The original SFT target was `max_length=32768`, with all 2659 frozen examples
eligible and no trajectory truncation. Two Phase A GPU admissions OOMed on the
real longest example (`model_input_tokens=29430`). The approved response is to
keep the frozen teacher corpus unchanged and define two deterministic runtime
views using production `model_input_tokens`. Eligibility excludes a whole
example; trajectories are never truncated.

- Primary 16K candidate: 2643 eligible, 16 excluded (0.6017% of the corpus),
  898684/922052 supervised tokens retained (97.4657%). It removes all three
  `action_steps==30` examples; maximum retained action steps is 27.
- Fallback 12K candidate: 2629 eligible, 30 excluded (1.1282%),
  884768/922052 supervised tokens retained (95.9564%). It removes all three
  `action_steps==30` examples; maximum retained action steps is 24.

Neither cap is GPU-proven. Run 16K first. Run 12K only if 16K fails specifically
with CUDA OOM; correctness or preflight failures must be fixed instead. The
historical directory
`sft-gpu-admission-single-persona-v1-failed-eager-oom` is retained unchanged;
its name is historical and the eager attribution was not runtime-proven.

# Thesis scope (2026-11-18)

The graduation-thesis proposal narrows the required work to E0 (Base) and E1
(SFT) on `single_persona`, plus low-cost baselines (zero/few-shot, teacher
reference, data-size ablation) and error analysis. GRPO (E3 first, then E2) is
conditional on a dated decision gate and downgrade ladder. The DESIGN.md
experiment matrix remains the original paper-reproduction target. See
`docs/THESIS_SCOPE_AND_PLAN.md`.

# Optional Liger GRPO loss (T-011, 2026-11-20)

GRPO OOMed on AutoDL when TRL materialized full-vocabulary logits for a
~30K-token trajectory (a single 17.6 GiB allocation). `grpo.use_liger_kernel`
(default false) switches to TRL 1.12's `LigerFusedLinearGRPOLoss`, which
computes `lm_head` and the GRPO loss in chunks. Dependency: `liger-kernel==0.8.4`
(0.8.5 requires transformers>=5). When enabled, transformers also swaps
RMSNorm/RoPE/SwiGLU for Liger kernels, so it is a numerical-kernel deviation,
not only a memory change. `scripts/check_liger_grpo.py` on a tiny Qwen3 with the
real 151936 vocabulary (sulab 4090 D, separate model per path): loss identical,
max relative LoRA-gradient difference 1e-5 at 1K/4K/8K tokens and accum 1/4;
removing `tool_mask` changes Liger gradients (mask is applied); peak loss-path
memory 30.1 GB -> 1.7 GB at 2 x 8192 tokens. Real Qwen3-8B admission on AutoDL
is still required before any GRPO run uses it. Default runs are unchanged.

# Liger adopted for formal GRPO (T-012, 2026-11-20)

The student decided to enable `grpo.use_liger_kernel: true` in
`configs/training/grpo.yaml`. The `GRPOSpec` default stays `False`, so older
configs keep their identity; new formal GRPO runs get a new config identity.

Numerical changes to keep on record:

- The GRPO loss is computed by `LigerFusedLinearGRPOLoss` in chunks without
  materializing full-vocabulary logits. On a small Qwen3 (real vocabulary) the
  loss matched the standard TRL path exactly and LoRA gradients matched within
  2e-5 max relative difference (1K/4K/8K tokens, accumulation 1 and 4).
- Because `use_liger_kernel=True` also makes transformers patch RMSNorm, RoPE
  and SwiGLU with Liger Triton kernels, forward numerics differ slightly from
  the stock kernels in bf16. GRPO results are therefore not bit-comparable
  with any earlier non-Liger GRPO attempt; evaluation (E0/E1) is unaffected.
- `scripts/train_grpo.py` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  unless already set (allocator only; no numerical effect).
- Residual risk: the 32.5K-token worst-case probe peaked at 30.5 GiB on a 48 GB
  card, but an untested longer or more fragmented trajectory could still OOM;
  rely on checkpoint resume.

`scripts/fingerprint_upstream.sh` now exports `LC_ALL=C`; sulab reproduces the
AutoDL value `2c8373d7…`, so existing fingerprints are unchanged.

# T-014 项目级 G8/K8/50 双路线协议（2026-11-21，学生决定）

新增 `configs/training/grpo_project_g8k8_u50_{direct,sft_init}.yaml`，使用现有配置合并入口；
保留 `grpo.yaml`、project spec、DESIGN 的 G8/K32/200 原合同及历史记录不变。
本协议为 single_persona、Qwen3-8B、G8/K8/50、microbatch=1、accumulation=64、Liger=true；
单路线3200轨迹/400任务组，Direct与正式SFT final初始化各一条独立路线，seed=1和任务顺序相同。
预算缩减改变effective batch和总更新数；沿用linear scheduler规则，horizon随max_steps成为50，
不使用admission-only horizon override。checkpoint从20改为10，logging=1；不改变reward、loss、
optimizer/LR、sampling、32K/30/512、评测语义。不是paper-exact，不批准100步或更改算法。
旧run不改配置续跑，新协议使用新目录与身份。10/25步报告不暂停；50步保存完整恢复点与final。
**只批准协议与准备，老师GPU使用授权仍为PENDING；不能自动启动、排队或监听空闲卡。**
详见 `collab/T014_GRPO_G8K8_U50_HANDOFF.md`；本轮没有训练或新实验结果。

# T-005 数据量消融（2026-11-23，学生决定）

SFT-25 / SFT-50 用 `make_sft_subsets.py`（seed 1，按类目分层嵌套）生成 665 / 1330 条子集，
超参数与 E1 完全相同（4 epoch、有效 batch 32、lr 1e-5、LoRA r8/α16、32K），更新步数随数据量变为 84 / 168。
与 E1 的差别：训练在 sulab RTX 4090 D 48 GB（E1 在 AutoDL RTX PRO 6000 96 GB），沿用 E1 的 32K GPU 准入报告，
没有在 4090 D 上另做准入；`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（只影响显存分配）。
固定 128 题评测在 sulab 上跑（E0 / E1 的固定 128 题评测在 AutoDL），比较时需注明硬件不同。

# T-014 Direct GRPO Ascend 迁移与停止节点（2026-11-28）

Direct 的第 45–50 次 updates 在 Ascend 910B4 上完成，软件为 Python 3.12、torch 2.7.1+cpu、torch_npu 2.7.1.post2、CANN 8.5.2。原生 CUDA/Liger-Triton 组合没有机械迁移；实际路径为 Transformers 原生 Qwen3、SDPA、`liger-eager` 分块损失，以及 saved_tensors_hooks 将长序列 checkpoint 隐状态按原 dtype 卸载到主存。NPU allocator 使用 `expandable_segments:True`。这些后端、随机流和 kernel 差异不保证与 CUDA 逐 bit 一致。

从 NVIDIA checkpoint-44 恢复时逐项核对 288 个 AdamW 参数状态、LoRA、scheduler 和 LR。首次 NPU rollout 按既定迁移规则重新初始化 NPU RNG（seed=45），后续 NPU checkpoint 使用设备 RNG 状态；任务 schedule 和 global_step 保持连续。首次 Ascend 尝试曾完成第 45 步计算但未保存，随后 TRAIN Java 服务崩溃；正式进度按完整 checkpoint 计数，因此第 45 步从 checkpoint-44 重算。追加式 metrics 保留历史重复 rollout 和 resume 记录，不删除。

学生授权 Ascend 阶段仅把 `save_steps` 调为 1；G/K、context、reward、LR、算法和采样预算未变。最终 full-test 继续使用原 evaluator、manifest、逐题 seed 和生成合同，但实际推理后端为 Ascend Transformers，跨设备数值差异不隐藏。

2026-11-28 23:45 按学生计划在 506/1343 的完整前缀处停止评测。唯一 error 是人工 `KeyboardInterrupt`，`infrastructure_errors=0`；summary 保持 `complete=false`，506 题指标不得作为最终 full-test 结果。下一题为 manifest_index=506、episode_seed=507、task_id=941032515498。最终远端快照及训练资产已取回本机并校验，之后不再使用该 Ascend 实例。
