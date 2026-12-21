# Stage A Comprehensive Retrospective — Reproducible Analysis Workspace

本目录承载 **Phase II — Stage A SFT Comprehensive Retrospective & Independent Research Review**（`WP-Retrospective.0` 至 `WP-Retrospective.9`）的全部独立分析产物、机器可读统计表、出版级图表、静态交互式逐题浏览器及一键复现脚本。

本目录与既有阶段实验目录（`stage_a1`、`stage_a3_1`、`stage_a3_2`、`stage_a4a`、`stage_a4b`、`stage_a4c`）完全隔离，**未覆盖或修改任何既有冻结数据、权重或原生轨迹**。

## 目录结构

```text
experiments/phase2/stage_a_retrospective/
├── README.md                                  # 本说明文档
├── evidence_index.json                        # 机器可读研究证据索引（EV-01 ~ EV-14）
├── evidence_index.md                          # 人类可读研究证据索引与可信度分级
├── STAGE_A_NEXT_STEP_ROADMAP_MEMO.md          # 独立下一阶段研究路线决策备忘录（WP-Retrospective.7）
├── DELIVERY_ZIPS_MANIFEST.json                # 双 ZIP 交付包清单、CRC/解压核验与 SHA-256 哈希
├── data_profile/                              # WP-Retrospective.2 训练数据画像与三类配比
│   ├── training_datasets_profile.json         # Phase I / View3-Orig / View3-rev1 / View-A4b 精确画像（Qwen3-8B Tokenizer）
│   ├── three_ratios_comparison.json           # 独立样本 / 有效监督(轮+Token) / 累计曝光三类配比
│   ├── three_ratios_comparison.csv
│   ├── behavior_chains_supervision.json       # 完整决策链、商品页条件先验、首搜价噪与 Thought 词频审计
│   ├── behavior_chains_supervision.csv
│   └── masked_vs_unmasked_context_audit.json  # 掩码学生前缀 vs 未掩码监督目标分离审计
├── capability_analysis/                       # WP-Retrospective.3 / .4 / .5 能力矩阵与逐题对齐
│   ├── per_task_alignment_dev256.csv          # Dev-SP-256 v1.1 256 题 × 11 正式运行（2,816 轨）逐题对齐表
│   ├── per_task_alignment_dev256.json
│   ├── per_task_alignment_phase1_test1343_summary.json  # Phase I TEST-1343（1,343 题）严格分离历史背景摘要
│   ├── unified_capability_matrix.csv          # 全 11 运行 30+ 维度统一能力矩阵
│   ├── unified_capability_matrix.json         # 含全 11 运行、双种子均值与严格 MLX-202 子集
│   ├── task_flip_and_4x4_transitions.csv      # 模型间精确逐题 4×4 终局翻转与 McNemar 检验
│   ├── task_flip_and_4x4_transitions.json
│   ├── difficulty_and_slice_breakdown.csv     # 基线难度代理、任务结构、检索难度与事后行为切片
│   ├── difficulty_and_slice_breakdown.json
│   ├── data_to_behavior_links.json            # 剂量相关性、双通道反噬分解、Turn-0 价噪反证检验、子页重合检验、并集/顽固核分析
│   └── representative_trajectories_casebook.json  # 15 例核验无误的原生轨迹原文案例库（含精确文件行号）
├── figures/                                   # WP-Retrospective.5 出版级图表与交互式浏览器
│   ├── fig01_stage_a_research_lineage.{png,svg,pdf}
│   ├── fig02_per_task_outcome_matrix_256x11.{png,svg,pdf}
│   ├── fig03_difficulty_and_slice_comparison.{png,svg,pdf}
│   ├── fig04_task_flip_and_4x4_transitions.{png,svg,pdf}
│   ├── fig05_terminal_composition_and_pendulum.{png,svg,pdf}
│   ├── fig06_training_data_priors_and_dose_response.{png,svg,pdf}
│   ├── interactive_task_explorer.html         # 离线零依赖静态交互式逐题筛选与对照页面
│   └── chart_source_data/
│       ├── row_index_map_fig02.csv            # Fig 2 第 1–256 行精确任务 ID 与属性映射表
│       └── chart_source_summary.json
└── scripts/                                   # 端到端纯 CPU 可复现脚本
    ├── 01_build_training_data_profiles.py     # 需 .venv-shopsim-cpu（加载 Qwen3-8B Tokenizer）
    ├── 02_build_per_task_alignment_and_capabilities.py
    ├── 03_deep_data_to_behavior_and_casebook.py
    ├── 04_generate_visualizations.py
    ├── 05_build_interactive_html.py
    └── 06_verify_and_build_delivery_zips.py
```

## 关联权威文档

- 权威综合研究报告：`docs/phase2/STAGE_A_COMPREHENSIVE_RETROSPECTIVE_REPORT.md`
- 负责人快速审阅摘要：`STAGE_A_RETROSPECTIVE_EXECUTIVE_SUMMARY.md`
- 阶段索引与协作状态：`docs/phase2/README.md`、`collab/phase2/STATUS.md`

## 纯 CPU 一键复现命令

在工作区根目录 `/Users/zzy/Desktop/Coding/shop-rl` 执行：

```bash
# 1. 训练数据画像与三类配比（使用真实 Qwen3-8B Tokenizer）
.venv-shopsim-cpu/bin/python Shopping-Agent-RL/experiments/phase2/stage_a_retrospective/scripts/01_build_training_data_profiles.py

# 2. 逐题对齐与统一能力矩阵（Dev-SP-256 v1.1 2,816 轨 + Phase I TEST-1343 只读背景）
.venv-retrospective-cpu/bin/python Shopping-Agent-RL/experiments/phase2/stage_a_retrospective/scripts/02_build_per_task_alignment_and_capabilities.py

# 3. 双向“数据→行为”实证检验与 15 例原生轨迹原文案例库
.venv-retrospective-cpu/bin/python Shopping-Agent-RL/experiments/phase2/stage_a_retrospective/scripts/03_deep_data_to_behavior_and_casebook.py

# 4. 出版级向量/高清图表（SVG/PDF/PNG）与离线交互式 HTML 浏览器
MPLCONFIGDIR=/tmp/mpl .venv-retrospective-cpu/bin/python Shopping-Agent-RL/experiments/phase2/stage_a_retrospective/scripts/04_generate_visualizations.py
.venv-retrospective-cpu/bin/python Shopping-Agent-RL/experiments/phase2/stage_a_retrospective/scripts/05_build_interactive_html.py

# 5. 一致性验真、敏感信息扫描与双 ZIP 打包核验
.venv-retrospective-cpu/bin/python Shopping-Agent-RL/experiments/phase2/stage_a_retrospective/scripts/06_verify_and_build_delivery_zips.py
```
