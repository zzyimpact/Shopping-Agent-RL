# 研究证据溯源、已有成果复用索引与数据完备性清单（EVIDENCE & ASSET INDEX）

## 1. 三层研究证据溯源矩阵（Inheritance vs. Verification vs. Original Discovery）

为便于后续开发者与审阅者精确追踪每一项结论的来源与可信度，下表划分本轮工作的三个证据层次：

| 层次 | 模块 / 结论主题 | 复用/核查的既有资产 | 本轮新增脚本 / 产物表 | 结论状态与修订说明 |
| --- | --- | --- | --- | --- |
| **Layer 1<br>直接继承** | • 四项基础审计框架（`TA-01..16`, `TR-01..11`, `EV-01..17`, `EA-01..18`）<br>• 548 项历史指标零误差复算（`EV-12`）<br>• 4,029 题环境重放逐轮 token 与终局一致性验证（`replay_pilot`, `replay_full`）<br>• GRPO LoRA 权重漂移（`‖ΔW‖_F ≈ 0.012` vs SFT `1.64`）与跨设备续训游标连续性 | `phase1_final/{teacher_audit, training_audit, eval_audit, engineering_audit, replay_pilot, replay_full}/` | 直接引用，不重复全仓基础复算 | **完全采信**（惟 `TA-11`“缺外部文件无法获取 TEST 指令文本”一项被本轮证伪纠偏） |
| **Layer 1+<br>历史本地继承** | • 受控共同完成集（`n=442`）质量拆解思路<br>• 上游 `web_agent_text_env.py:518-525` 单规格价格覆盖源码定位与 Teacher `T03/T04/T10` 案例<br>• Teacher 5,997 次尝试的四分母成功率口径与同题重试恢复概念 | `Shopping-Agent-RL-analysis/experiments/results/t004_full_test/{TEACHER_TRAJECTORY_ANALYSIS.md, BASE_SFT_BEHAVIOR_ANALYSIS.md, TRAJECTORY_CASEBOOK.md}` | 扩展至 E3、E2(542)、27B(512/1024) 全矩阵：`01_common_finish_controlled_quality.csv` | **继承并大幅扩展至全模型与 TEST 全量量化** |
| **Layer 2<br>独立复核与阶段整合** | • **老师侧进度 vs 本机可分析数据精确对账**：集成 `phase1-closeout-interim-v1` 新增 Direct NVIDIA `[506,542)` 36 题，形成 `n=542` 混合后端评测（`Δr_succ vs E0 = 0.00pp`）<br>• **完成老师未跑的 `P0-D2a`**：解析 Direct 36 题 427 轮原生 `policy_observation`（未点目标失败题中 63.0% 目标已曝光）<br>• **SFT 数据量消融混杂检验（`TR-10`）**：对齐第 80 步证明线性 LR 衰减斜率混杂<br>• **剩余 1,302 题翻转边界敏感性分析** | `episodes_long.csv.gz` + `direct-grpo-from506-partial36/` + `sft_loss_curves.csv` | `scripts/01_experimental_matrix_and_sensitivity.py`<br>`tables/01_*.csv`（4 张表）<br>`tables/03_sft_matched_step_loss_confound.csv` | **核实并量化不确定性边界**：证实 `E2 << E1` 与 `SFT-50% << E1` 数学稳健，而 `E2 vs E0` 细微排序仍对剩余 801 题敏感 |
| **Layer 3<br>本轮原创跨源实证** | • **全集 1,343 题零盲区 18 类互斥（MECE）归因树**（消除原 `B1/B2/B3` 非互斥与 137 题过程死循环误计入选择失败的缺陷）<br>• **`single_persona` 1,697 个目标规格线索全量溯源**（50.4% 明示、41.1% 藏于 Persona、4.1% 单有效项、**4.4% 真实欠定上限**）<br>• **多规格显示价格跳变陷阱在 TEST 全集的真实发生率（24.9% = 335 题）与 `C03/C04` 弃购现场证据** → 修正原 P1 方案反噬风险<br>• **Fixed-128 上 8B-SFT vs 27B-1024 机制解耦**：揭示 8B 触达率已追平 27B（`51.6% vs 50.0%`），差距 100% 在目标页转化率（`53.0% vs 76.6%`）<br>• **SFT 训练集多规格生存偏差因果链**（冻结集 `18.95%` vs TEST `25.17%` vs 失败池 `37.29%` → 诱发 `04_B1` 暴涨 3.6×）<br>• **`EA-03` TRAIN 组内 `price_upper` 漂移精确模拟**（`98.19%` 的 `G=8` 组内出现平均 `4.1` 个不同预算上限） | 关联 `fine_items_eval_train_all.json.gz` + `replay_E{0,1,3}.jsonl` + `responses.jsonl` + `27b-1024` + `teacher_profile.csv` | `scripts/02_deep_failure_and_observation_attribution.py`<br>`scripts/03_teacher_data_and_grpo_dynamics.py`<br>`scripts/04_generate_figures_and_casebook_data.py`<br>`tables/02_*.csv/json`, `03_*.csv/json`, `04_*.csv/json`<br>`figures/fig01..fig06.png` | **本轮核心新增工程认知**，直接重塑 Phase II 路线图 |

---

## 2. 结论稳定性分级：哪些结论已锁定，哪些待 1,302 题补齐后更新？

### A. 补评不敏感结论（建立在完整 1,343 题、冻结代码或全库真值之上，无需等待补评）
1. **E0 Base（`10.28%`）→ E1 SFT（`27.10%`）→ E3 SFT-init GRPO（`28.22%`）** 的正式全集表现、配对检验（`C1: +16.83pp, p=2e-36`；`C2: +1.12pp, p=0.34`）、受控共同完成集分解及 E1↔E3 对称翻转矩阵；
2. **E1 / E3 的核心能力瓶颈结构**：18 类 MECE 分布（`14_B2` 单点直买零回退占 18.0%、`04_B1` 漏选第二规格组占 6.6%、连点规格死循环共占 7.8%、`05_B1` 选错规格值占 4.4%、`13_B2` 等效商品规格错占 4.0%）；
3. **环境机制与工程审计事实**：`observation_mode="text"` 零回显、`web_agent_text_env.py:519-526` 多规格单价覆盖陷阱（影响 24.9% TEST 题）、`EA-01/02` 空 `<think>` 三端不一致、`EA-03` TRAIN 组内 `price_upper` 98.2% 随机分歧、`EA-08` 单次误点即死、`goal.py` 非二分匹配与颜色词截断漏洞；
4. **Teacher 数据资产画像与生存偏差**：多模型混合结构、4 步同质化率（70.8%）、多规格欠采样率（18.95% vs 失败池 37.29%）及现成可复用的 178 组同题成败对；
5. **不等待剩余评测即可启动 Stage 0–2 工程准备的总体决策**：即便 `E2 Direct`、`SFT-25%`、`SFT-50%` 跑完全部剩余题，在数学上也不可能追平 `E1`（所需剩余题成功率分别为 `38.3%`、`59.6%`、`108.9%`，见 `01_partial_eval_sensitivity_bounds.csv`），更不会改变当前主力模型（E1/E3）在 B1 与 B2 上的具体失败机制。

### B. 待剩余 1,302 题补齐后刷新的暂定结论（已在主报告中显式标注 `【部分评测暂定】`）
1. **E2 Direct GRPO 相对 E0 Base 的精确全集优劣（`C3`）与双重差分 `D1`**（当前 `n=542` 上 `10.52% vs 10.52%`，99% 合理全集区间 `[8.91%, 12.26%]`，剩余 801 题占比 59.6%，仍可能出现 `±2pp` 级别的统计显著正/负偏离）；
2. **SFT-25% 与 SFT-50% 在全集 1,343 题上的精确终值（`C5, C6, C7`）**（当前本机可分析 `n=893` 为 `10.75%`、`n=1164` 为 `14.52%`；老师 sulab 停机处另有 SFT-25% 新增 86 题与 SFT-50% 新增 42 题尚未打包发布，待最终 `phase1-final-closeout-v1` 一并合入）；
3. **Direct GRPO 全集混合后端（Ascend 506 + NVIDIA 837）完整错误分布**。

---

## 3. 本机实验资产状态与是否需要向老师补取数据？

- **本机资产核查结论**：在 `2026-12-04 10:54 CST` 完成 `phase1-closeout-interim-v1` 接收后，**已发布的全部 7 个 GitHub Releases（共 79 个附件）100% 已在本机持有并通过 SHA-256 校验**（清单见 `/Users/zzy/Desktop/Coding/shop-rl/phase1-assets-intake/LOCAL_ASSET_RECEIPT_MANIFEST.csv`）。此前担忧缺失的 4,029 题重放原文（`replay_E{0,1,3}.jsonl`）、诊断三大表（`badcase_bank.jsonl`, `pair_sets.csv`, `teacher_profile.csv`）、Direct `[506,542)` 36 题原生观测包以及 T-008 P0 吞吐原始运行均已到位。
- **是否需要现在联系老师补发未发布数据？**
  - **结论：当前不需要额外打扰老师单独打包 SFT-25% 新增 86 题（`[863,903)` + `[1120,1166)`）与 SFT-50% 新增 42 题（`[1164,1206)`）的中间停机碎片。**
  - **理由**：这两小段碎片仅占全集 6.4% 与 3.1%，合入后仍属未完成 partial 评测，对 SFT 剂量曲线的认识（`893` 题与 `1164` 题已高度稳定，99% 区间宽度仅 `±1.2pp` 与 `±0.9pp`）几乎无增量信息；等未来 GPU 空闲跑完剩余 1,302 题后，按原计划一次性接收终版 `phase1-final-closeout-v1` 最为干净高效。
- **永久性历史缺口（不可补回，已记录为教训并在 `PB-02` 根治）**：
  1. Phase I 两条正式 GRPO 训练期间的 3,200 条在线采样轨迹原文与逐条动作（当时 `log_completions=False` 未落盘）；
  2. Direct GRPO Ascend 续训中间步 `checkpoint-45..49`（已有 `checkpoint-44` 与 `checkpoint-50` 及 `final` adapter）；
  3. 27B vLLM 零样本参考运行的逐题确定性随机种子（请求未传 `seed`）。

---

## 4. 本轮可复现分析脚本一键重跑清单

在仓库根目录下使用任意安装了 `numpy, pandas, scipy, matplotlib` 的 Python 3.10+ 环境即可在 **15 秒内** 完整复现本目录全部 11 张统计表与 6 张诊断图（纯 CPU 只读运行，零副作用）：

```bash
PY=/Users/zzy/Desktop/Coding/shop-rl/.venv-retrospective-cpu/bin/python
$PY experiments/results/phase1_retrospective/scripts/01_experimental_matrix_and_sensitivity.py
$PY experiments/results/phase1_retrospective/scripts/02_deep_failure_and_observation_attribution.py
$PY experiments/results/phase1_retrospective/scripts/03_teacher_data_and_grpo_dynamics.py
$PY experiments/results/phase1_retrospective/scripts/04_generate_figures_and_casebook_data.py
```
