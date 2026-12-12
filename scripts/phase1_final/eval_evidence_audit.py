#!/usr/bin/env python3
"""Phase I 收尾 WP02 §4：评测数据与证据完整性审计（只读、参数化、可重跑）。

用法（建议加 -I，避免从数据目录加载模块）：

    python3 -I scripts/phase1_final/eval_evidence_audit.py \
        --recv /data/ubuntu/hongfei_1/phase1-closeout/recv \
        --out experiments/results/phase1_final/eval_audit

输入：--recv 下各 Release 解包目录 <tag>/x/<附件名>/...（只读，不修改任何文件）。
输出（--out 下，分阶段写盘）：
  comparability_matrix.csv   每个评测运行一行：身份、题集、模型/adapter、commit、配置、设备、覆盖与审计结论
  checks.csv                 逐运行逐项检查结果（PASS/FAIL/WARN/INFO + 细节）
  recomputed_metrics.csv     从逐题 episodes 复算 8 项指标，并与 summary.json、仓库报告、归档索引、历史数字逐项核对
  episodes_long.csv.gz       统一逐题长表，主键 (run_id, manifest_index)
  （findings.csv 与 README.md 由审计者依据本脚本输出与 stdout 摘要人工撰写，本脚本不覆盖它们）

设计要点：
- 指标定义以仓库代码为准：复用 src/training/eval.py::evaluation_summary（以 AST 抽取函数源码执行，
  避免 import 时拉起 httpx/torch 依赖）与 src/rewards/shopsim_reward.py::METRIC_KEYS；
- 逐行不变量按 src/training/rollout.py 与 shopsim_reward.metrics_from_environment 的语义检查；
- 合并一致性按 scripts/merge_eval_shards.py 的规则（按 start_index 排序、前段越界多余题丢弃）复核；
- 运行身份（E0/E1/...、正式/部分/诊断/作废）来自本脚本内显式登记表 REGISTRY，未登记的运行会被标记。
"""
from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from rewards.shopsim_reward import METRIC_KEYS  # noqa: E402  纯 Python，无第三方依赖


def load_evaluation_summary():
    """从 src/training/eval.py 抽取 evaluation_summary 源码执行，保证与官方汇总口径一致。"""
    src = (REPO / "src/training/eval.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "evaluation_summary")
    ns: dict[str, Any] = {"Counter": Counter, "METRIC_KEYS": METRIC_KEYS}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "training/eval.py", "exec"), ns)
    return ns["evaluation_summary"]


evaluation_summary = load_evaluation_summary()

FULL_SHA = "610997d5cf8fadf611caf14fc8155a60d7ccbaae6391520d69b388f8270d3b09"
FIXED128_SHA = "0d9bfa893baead87362c01acf7c54e7fac4e452e95ff3b7f11f1f53ecafa6845"
FORMAL_GEN = {"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
              "do_sample": True, "max_context_tokens": 32768, "chat_template_kwargs": {"enable_thinking": False}}
TOL = 1e-12

# 历史/交接文档中的 Rsucc 线索（collab/phase1-closeout/03 §1、PHASE1_FINAL_HANDOFF）
HISTORICAL_RSUCC = {
    "sulab-base-full-single_persona-seed1-merged": ("E0 full-test 10.28%", 0.1028),
    "sulab-sft-full-single_persona-seed1-merged": ("E1 full-test 27.10%", 0.2710),
    "sulab-grpo-sft-init-final-full-single_persona-seed1-merged": ("E3 full-test 28.22%", 0.2822),
    "direct-grpo-final-fulltest-ascend-partial": ("E2 506 题部分 11.07%", 0.1107),
}

# ---------------------------------------------------------------------------------------------
# 运行登记表：run_id -> 身份。locate 为 recv 下相对路径（指向含 eval/ 的运行根目录）。
# identity: formal（正式，可进主表）/ partial（正式口径但未完成）/ shard（合并来源分片，不单独入表）
#           / duplicate（与其它目录逐字节相同的副本）/ aux（辅助，正式口径但题集为 fixed-128）
#           / diagnostic（诊断，改变了合同）/ invalidated（作废/中止/被取代）/ summary_only（只有 summary）
# canonical: 该运行的逐题行是否作为该实验在该题集上的“分析用”行（每个 实验×题集 只取一份）
# ---------------------------------------------------------------------------------------------
REGISTRY: list[dict[str, Any]] = [
    # --- full-test 1343 ---
    dict(run_id="sulab-base-full-single_persona-seed1-merged", experiment="E0", identity="formal", variant="merged",
         locate="t004-full-test-v1/x/sulab-base-full-single_persona-seed1-merged/sulab-base-full-single_persona-seed1-merged/run",
         canonical=True, note="T-004 合并成品：主运行[0,823)+分片[823,1343)"),
    dict(run_id="sulab-base-full-single_persona-seed1", experiment="E0", identity="shard", variant="raw",
         locate="t004-full-test-v1/x/sulab-base-full-single_persona-seed1/sulab-base-full-single_persona-seed1/run",
         canonical=False, note="主运行，0 起；合并只取 [0,823)，其后为与分片重叠的多余题"),
    dict(run_id="sulab-base-full-single_persona-seed1-from823", experiment="E0", identity="shard", variant="raw",
         locate="t004-full-test-v1/x/sulab-base-full-single_persona-seed1-from823/sulab-base-full-single_persona-seed1-from823/run",
         canonical=False, note="分片 --start-index 823"),
    dict(run_id="sulab-sft-full-single_persona-seed1-merged", experiment="E1", identity="formal", variant="merged",
         locate="t004-full-test-v1/x/sulab-sft-full-single_persona-seed1-merged/sulab-sft-full-single_persona-seed1-merged/run",
         canonical=True, note="T-004 合并成品：主运行[0,860)+分片[860,1343)"),
    dict(run_id="sulab-sft-full-single_persona-seed1", experiment="E1", identity="shard", variant="raw",
         locate="t004-full-test-v1/x/sulab-sft-full-single_persona-seed1/sulab-sft-full-single_persona-seed1/run",
         canonical=False, note="主运行，0 起；合并只取 [0,860)"),
    dict(run_id="sulab-sft-full-single_persona-seed1-from860", experiment="E1", identity="shard", variant="raw",
         locate="t004-full-test-v1/x/sulab-sft-full-single_persona-seed1-from860/sulab-sft-full-single_persona-seed1-from860/run",
         canonical=False, note="分片 --start-index 860"),
    dict(run_id="sulab-grpo-sft-init-final-full-single_persona-seed1-merged", experiment="E3", identity="formal",
         variant="merged",
         locate="t014-grpo-fulltest-handoff-v1/x/sulab-grpo-sft-init-final-full-single_persona-seed1-merged/sulab-grpo-sft-init-final-full-single_persona-seed1-merged/run",
         canonical=True, note="T-014 单源“合并”（来源为同名主运行 [0,1343)）"),
    dict(run_id="sulab-grpo-sft-init-final-full-single_persona-seed1", experiment="E3", identity="duplicate",
         variant="raw",
         locate="t014-grpo-fulltest-handoff-v1/x/sulab-grpo-sft-init-final-full-single_persona-seed1/sulab-grpo-sft-init-final-full-single_persona-seed1/run",
         canonical=False, note="E3 主运行（合并的唯一来源）"),
    dict(run_id="sulab-sft025-full-single_persona-seed1@t014-partial", archive_id="sulab-sft025-full-single_persona-seed1", experiment="SFT-25", identity="invalidated", variant="raw",
         locate="t014-grpo-fulltest-handoff-v1/x/sulab-sft025-full-single_persona-seed1/sulab-sft025-full-single_persona-seed1/run",
         canonical=False, note="t014 时点的部分快照 [0,863)，已被 closeout 完整分片取代"),
    dict(run_id="sulab-sft025-full-single_persona-seed1-from1090@t014-partial", archive_id="sulab-sft025-full-single_persona-seed1-from1090", experiment="SFT-25", identity="invalidated",
         variant="shard",
         locate="t014-grpo-fulltest-handoff-v1/x/sulab-sft025-full-single_persona-seed1-from1090/sulab-sft025-full-single_persona-seed1-from1090/run",
         canonical=False, note="t014 时点的部分快照 [1090,1120)，已被取代"),
    dict(run_id="sulab-sft050-full-single_persona-seed1@t014-partial", archive_id="sulab-sft050-full-single_persona-seed1", experiment="SFT-50", identity="invalidated", variant="raw",
         locate="t014-grpo-fulltest-handoff-v1/x/sulab-sft050-full-single_persona-seed1/sulab-sft050-full-single_persona-seed1/run",
         canonical=False, note="t014 时点的部分快照 [0,1164)，已被取代"),
    dict(run_id="direct-grpo-final-fulltest-ascend-partial", merge_source_name="fulltest", experiment="E2",
         identity="shard", variant="raw",
         locate="phase1-final-audit-handoff-v1/x/direct-grpo-fulltest-partial-and-ascend-logs/remote-final-20261128-2345/fulltest",
         canonical=False, note="Direct GRPO final adapter，Ascend 910B4 上 [0,506)；mixed-backend 合并的第一段"),
    dict(run_id="direct-grpo-ascend-20261126-fulltest-snapshot", experiment="E2", identity="summary_only",
         variant="raw",
         locate="phase1-final-audit-handoff-v1/x/direct-grpo-continuation-and-migration/direct-grpo-ascend-20261126/evaluation/fulltest",
         canonical=False, note="同一 Ascend 评测较早时刻的 summary 快照（无逐题文件）"),
    dict(run_id="mac-mps-direct-grpo-1000-1343", experiment="E2", identity="diagnostic", variant="shard",
         locate="phase1-final-audit-handoff-v1/x/mac-mps-diagnostics/mac-mps-direct-grpo-1000-1343/run",
         canonical=False, note="Mac MPS 尝试 [999,1343)，两次中断，0 题完成"),
    # --- 12-12 补齐（Release phase1-final-closeout-v1） ---
    dict(run_id="grpo-direct-final-full-single_persona-seed1-mixed-merged", archive_id=None, experiment="E2", identity="formal", variant="merged",
         locate="phase1-final-closeout-v1/x/direct-grpo-final-fulltest-1343/autodl-root/root/autodl-tmp/shop-rl-eval/runs/grpo-direct-final-full-single_persona-seed1-mixed-merged",
         canonical=True, note="mixed-backend 合并：Ascend [0,506) + sulab NVIDIA [506,1343) 四段；规则在启动补评前写定（STATUS 12-01 ~19:30）"),
    dict(run_id="sulab-grpo-direct-final-full-single_persona-seed1-from506", archive_id=None, experiment="E2", identity="shard", variant="raw",
         locate="phase1-final-closeout-v1/x/direct-grpo-final-fulltest-1343/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-grpo-direct-final-full-single_persona-seed1-from506",
         canonical=False, note="NVIDIA 分段 [506,895)，responses 每轮带 policy_observation"),
    dict(run_id="sulab-grpo-direct-final-full-single_persona-seed1-from895", archive_id=None, experiment="E2", identity="shard", variant="raw",
         locate="phase1-final-closeout-v1/x/direct-grpo-final-fulltest-1343/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-grpo-direct-final-full-single_persona-seed1-from895",
         canonical=False, note="NVIDIA 分段 [895,1013)，responses 每轮带 policy_observation"),
    dict(run_id="sulab-grpo-direct-final-full-single_persona-seed1-from1013", archive_id=None, experiment="E2", identity="shard", variant="raw",
         locate="phase1-final-closeout-v1/x/direct-grpo-final-fulltest-1343/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-grpo-direct-final-full-single_persona-seed1-from1013",
         canonical=False, note="NVIDIA 分段 [1013,1188)，responses 每轮带 policy_observation"),
    dict(run_id="sulab-grpo-direct-final-full-single_persona-seed1-from1188", archive_id=None, experiment="E2", identity="shard", variant="raw",
         locate="phase1-final-closeout-v1/x/direct-grpo-final-fulltest-1343/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-grpo-direct-final-full-single_persona-seed1-from1188",
         canonical=False, note="NVIDIA 分段 [1188,1343)，responses 每轮带 policy_observation"),
    dict(run_id="sulab-sft025-full-single_persona-seed1-merged", archive_id=None, experiment="SFT-25", identity="formal", variant="merged",
         locate="phase1-final-closeout-v1/x/sft-subsets-fulltest-1343/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-sft025-full-single_persona-seed1-merged",
         canonical=True, note="主段 [0,1090) + 分片 [1090,1343)"),
    dict(run_id="sulab-sft025-full-single_persona-seed1", archive_id=None, experiment="SFT-25", identity="shard", variant="raw",
         locate="phase1-final-closeout-v1/x/sft-subsets-fulltest-1343/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-sft025-full-single_persona-seed1",
         canonical=False, note="主段 [0,1090)"),
    dict(run_id="sulab-sft025-full-single_persona-seed1-from1090", archive_id=None, experiment="SFT-25", identity="shard", variant="raw",
         locate="phase1-final-closeout-v1/x/sft-subsets-fulltest-1343/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-sft025-full-single_persona-seed1-from1090",
         canonical=False, note="分片 [1090,1343)"),
    dict(run_id="sulab-sft050-full-single_persona-seed1-merged", archive_id=None, experiment="SFT-50", identity="formal", variant="merged",
         locate="phase1-final-closeout-v1/x/sft-subsets-fulltest-1343/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-sft050-full-single_persona-seed1-merged",
         canonical=True, note="单源“合并”（来源为同名主运行 [0,1343)）"),
    dict(run_id="sulab-sft050-full-single_persona-seed1", archive_id=None, experiment="SFT-50", identity="duplicate", variant="raw",
         locate="phase1-final-closeout-v1/x/sft-subsets-fulltest-1343/autodl-root/root/autodl-tmp/shop-rl-eval/runs/sulab-sft050-full-single_persona-seed1",
         canonical=False, note="主运行（合并的唯一来源）"),
    # --- fixed-128（single_persona） ---
    dict(run_id="base-single-persona-fixed128-sanitized-post32k-v1", experiment="E0", identity="aux", variant="raw",
         locate="t005-t014-fixed128-v1/x/base-single-persona-fixed128-sanitized-post32k-v1/base-single-persona-fixed128-sanitized-post32k-v1/run",
         canonical=True, note="fixed-128 正式 E0（AutoDL）"),
    dict(run_id="sft-single-persona-fixed128-sanitized-v1", experiment="E1", identity="aux", variant="raw",
         locate="t005-t014-fixed128-v1/x/sft-single-persona-fixed128-sanitized-v1/sft-single-persona-fixed128-sanitized-v1/run",
         canonical=True, note="fixed-128 正式 E1（AutoDL）"),
    dict(run_id="e1-sft025-128-single_persona-seed1", experiment="SFT-25", identity="aux", variant="raw",
         locate="t005-t014-fixed128-v1/x/e1-sft025-128-single_persona-seed1/e1-sft025-128-single_persona-seed1/run",
         canonical=True, note="fixed-128"),
    dict(run_id="e1-sft050-128-single_persona-seed1", experiment="SFT-50", identity="aux", variant="raw",
         locate="t005-t014-fixed128-v1/x/e1-sft050-128-single_persona-seed1/e1-sft050-128-single_persona-seed1/run",
         canonical=True, note="fixed-128"),
    dict(run_id="sulab-fewshot2-128-single_persona-seed1", experiment="few-shot-2", identity="aux", variant="raw",
         locate="t005-t014-fixed128-v1/x/sulab-fewshot2-128-single_persona-seed1/sulab-fewshot2-128-single_persona-seed1/run",
         canonical=True, note="基础模型 + 2 条 Teacher 示范"),
    dict(run_id="sulab-grpo-sft-init-ckpt26-128-single_persona-seed1", experiment="E3@ckpt26", identity="aux",
         variant="raw",
         locate="t005-t014-fixed128-v1/x/sulab-grpo-sft-init-ckpt26-128-single_persona-seed1/sulab-grpo-sft-init-ckpt26-128-single_persona-seed1/run",
         canonical=True, note="GRPO 中途 checkpoint，只看趋势"),
    dict(run_id="sulab-grpo-direct-ckpt14-128-single_persona-seed1", experiment="E2@ckpt14", identity="aux",
         variant="raw",
         locate="t005-t014-fixed128-v1/x/sulab-grpo-direct-ckpt14-128-single_persona-seed1/sulab-grpo-direct-ckpt14-128-single_persona-seed1/run",
         canonical=True, note="GRPO 中途 checkpoint，只看趋势"),
    dict(run_id="sulab-qwen38-27b-fp8-128-single_persona-seed1", experiment="27B-ref", identity="aux", variant="raw",
         locate="t010-27b-reference-v1/x/sulab-qwen38-27b-fp8-128-single_persona-seed1/sulab-qwen38-27b-fp8-128-single_persona-seed1/run",
         canonical=True, note="Qwen3.8-27B-FP8 vLLM，同 512-token 合同"),
    dict(run_id="sulab-qwen38-27b-fp8-128-tokens1024-diagnostic", experiment="27B-1024diag", identity="diagnostic",
         variant="raw",
         locate="t010-27b-reference-v1/x/sulab-qwen38-27b-fp8-128-tokens1024-diagnostic/sulab-qwen38-27b-fp8-128-tokens1024-diagnostic/run",
         canonical=True, note="max_new_tokens=1024 诊断，不进正式表"),
    # --- 早期/作废 ---
    dict(run_id="p6a-base-128-single-persona-seed1-v4", experiment="E0-early", identity="invalidated", variant="raw",
         locate="records-admission-early-evals-v1/x/p6a-base-128-single-persona-seed1-v4/p6a-base-128-single-persona-seed1-v4/run",
         canonical=False, note="被 base-single-persona-fixed128-sanitized-post32k-v1 取代"),
    dict(run_id="p6a-base-128-single-seed1-v4", experiment="E0-early(single)", identity="invalidated", variant="raw",
         locate="records-admission-early-evals-v1/x/p6a-base-128-single-seed1-v4/p6a-base-128-single-seed1-v4/run",
         canonical=False, note="single 场景（非 single_persona），不属于论文范围"),
    dict(run_id="p6a-base-128-single-seed1-v3", experiment="E0-early(single)", identity="invalidated", variant="raw",
         locate="records-admission-early-evals-v1/x/p6a-base-128-single-seed1-v3/p6a-base-128-single-seed1-v3/run",
         canonical=False, note="abort_status.json：旧上下文边界语义"),
    dict(run_id="p6a-base-128-single-seed1-v2", experiment="E0-early(single)", identity="invalidated", variant="raw",
         locate="records-admission-early-evals-v1/x/p6a-base-128-single-seed1-v2/p6a-base-128-single-seed1-v2/run",
         canonical=False, note="audit_status.json：暂停，贪心解码"),
    dict(run_id="p6a-base-128-single-seed1", experiment="E0-early(single)", identity="invalidated", variant="raw",
         locate="records-admission-early-evals-v1/x/p6a-base-128-single-seed1/p6a-base-128-single-seed1/run",
         canonical=False, note="invalidation.json：思考模式+贪心解码"),
    dict(run_id="p6a-decoding-diagnostic-nonthinking-sampling-seed1", experiment="decoding-diag(single)",
         identity="diagnostic", variant="raw",
         locate="records-admission-early-evals-v1/x/p6a-decoding-diagnostic-nonthinking-sampling-seed1/p6a-decoding-diagnostic-nonthinking-sampling-seed1/run",
         canonical=False, note="6 题解码参数诊断（single 场景）"),
]

# 本地可得的 adapter 副本：远端 adapter_path 的尾部 -> recv 下相对路径（按路径名推断，非评测时记录的哈希）
ADAPTER_CANDIDATES = {
    "sft-single-persona-full32k-4epochs-v1/checkpoints/final": [
        "t004-full-test-v1/x/sft-single-persona-full32k-4epochs-v1-final-adapter/sft-single-persona-full32k-4epochs-v1-final-adapter/run/adapter_model.safetensors",
        "t005-t014-fixed128-v1/x/sft-single-persona-full32k-4epochs-v1/sft-single-persona-full32k-4epochs-v1/run/checkpoints/final/adapter_model.safetensors"],
    "sulab-sft-single-persona-frac025-32k-4epochs-v1/checkpoints/final": [
        "t005-t014-fixed128-v1/x/sulab-sft-single-persona-frac025-32k-4epochs-v1/sulab-sft-single-persona-frac025-32k-4epochs-v1/run/checkpoints/final/adapter_model.safetensors"],
    "sulab-sft-single-persona-frac050-32k-4epochs-v1/checkpoints/final": [
        "t005-t014-fixed128-v1/x/sulab-sft-single-persona-frac050-32k-4epochs-v1/sulab-sft-single-persona-frac050-32k-4epochs-v1/run/checkpoints/final/adapter_model.safetensors"],
    "project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1/checkpoints/final": [
        "t014-grpo-fulltest-handoff-v1/x/project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1/project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1/run/checkpoints/final/adapter_model.safetensors"],
    "project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1/checkpoints/checkpoint-26": [
        "t005-t014-fixed128-v1/x/project-grpo-sft-init-checkpoint-26/project-grpo-sft-init-checkpoint-26/run/adapter_model.safetensors",
        "t014-grpo-fulltest-handoff-v1/x/project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1/project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1/run/checkpoints/checkpoint-26/adapter_model.safetensors"],
    "project-grpo-g8k8-u50-v1-direct-single_persona-seed1/checkpoints/checkpoint-14": [
        "t005-t014-fixed128-v1/x/project-grpo-direct-checkpoint-14/project-grpo-direct-checkpoint-14/run/adapter_model.safetensors",
        "t014-grpo-fulltest-handoff-v1/x/project-grpo-g8k8-u50-v1-direct-single_persona-seed1/project-grpo-g8k8-u50-v1-direct-single_persona-seed1/run/checkpoints/checkpoint-14/adapter_model.safetensors"],
    "shoprl/work/run/checkpoints/final": [
        "phase1-final-audit-handoff-v1/x/direct-grpo-final-adapter/training/final/adapter_model.safetensors"],
    "direct-grpo-final-adapter/training/final": [
        "phase1-final-audit-handoff-v1/x/direct-grpo-final-adapter/training/final/adapter_model.safetensors"],
    "direct-grpo-ascend-20261126/training/final": [
        "phase1-final-audit-handoff-v1/x/direct-grpo-final-adapter/training/final/adapter_model.safetensors"],
}

# 仓库内已有报告：报告文件 -> {报告中的名称: run_id}
REPORTS = {
    "experiments/results/t004_full_test/report.json": {"E0": "sulab-base-full-single_persona-seed1-merged",
                                                       "E1": "sulab-sft-full-single_persona-seed1-merged"},
    "experiments/results/t014_grpo_fulltest/report.json": {
        "E1": "sulab-sft-full-single_persona-seed1-merged",
        "GRPO-SFT初始化": "sulab-grpo-sft-init-final-full-single_persona-seed1-merged"},
}
FIXED_REPORTS = ["experiments/results/t005_t014_fixed128/report.json",
                 "experiments/results/t010_27b_reference/report.json"]


# ----------------------------------------------------------------------------- 工具函数
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def device_of(config: dict) -> str:
    mp = str(config.get("model_path") or "")
    if config.get("policy_endpoint"):
        return "sulab RTX 4090 D（vLLM docker 服务，FP8 权重）"
    if mp.startswith("/home/sulabuser"):
        return "sulab RTX 4090 D 48GB（单卡）"
    if mp.startswith("/root/"):
        return "AutoDL RTX PRO 6000 96GB"
    if mp.startswith("/home/ma-user"):
        return "Ascend 910B4（NPU）"
    if mp.startswith("/Users/"):
        return "Mac MPS"
    return "未知"


BACKEND_DEVICE = {"Ascend 910B4": "Ascend 910B4（NPU）", "NVIDIA RTX 4090 D (sulab)": "sulab RTX 4090 D 48GB（单卡）"}


def device_at(inf: dict, index: int | None = None) -> str:
    """合并目录的 model_path 已规范化，设备取 merge.json 各段 backend；index=None 时返回全部后端。"""
    segs = [(s["range"], s["backend"]) for s in (inf.get("merge") or {}).get("sources", []) if s.get("backend")]
    if not segs:
        return device_of(inf.get("config") or {})
    return " + ".join(dict.fromkeys(BACKEND_DEVICE[b] for (lo, hi), b in segs if index is None or lo <= index < hi))


def model_name(config: dict) -> str:
    mp = str(config.get("model_path") or "")
    if "27B" in mp:
        return "Qwen3.8-27B-FP8@" + mp.rsplit("/", 1)[-1][:12]
    if "b968826d" in mp:
        return "Qwen3-8B@b968826d"
    return "Qwen3-8B(" + mp + ")"


class Checks:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, run_id: str, check: str, result: str, detail: Any = ""):
        if not isinstance(detail, str):
            detail = json.dumps(detail, ensure_ascii=False, sort_keys=True)
        self.rows.append({"run_id": run_id, "check": check, "result": result, "detail": detail[:2000]})

    def result_of(self, run_id: str) -> dict[str, int]:
        c = Counter(r["result"] for r in self.rows if r["run_id"] == run_id)
        return dict(c)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None, gz: bool = False):
    fields = fields or (list(rows[0].keys()) if rows else [])
    opener = (lambda p: gzip.open(p, "wt", encoding="utf-8", newline="")) if gz else \
        (lambda p: p.open("w", encoding="utf-8", newline=""))
    with opener(path) as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ----------------------------------------------------------------------------- 题集
def load_manifests(recv: Path) -> dict[str, dict]:
    paths = {
        "full1343": recv / "t004-full-test-v1/test_single_persona.json",
        "fixed128": recv / "t005-t014-fixed128-v1/eval_128_single_persona.json",
        "fixed128_single": recv / "phase1-final-audit-handoff-v1/x/historical-analysis-and-preflight/preflight/p6a-prep/eval_128_single.json",
        "diag6_single": REPO / "configs/eval/diagnostic_6_single.json",
    }
    out = {}
    for name, p in paths.items():
        if not p.exists():
            continue
        data = read_json(p)
        items = data["tasks"] if isinstance(data, dict) else data
        ids = [str(x["task_id"]) if isinstance(x, dict) else str(x) for x in items]
        meta = {str(x["task_id"]): x for x in items if isinstance(x, dict)}
        out[name] = {"path": p, "sha256": sha256_file(p), "ids": ids, "meta": meta,
                     "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
    return out


def manifest_for(config: dict, manifests: dict) -> str | None:
    tm = str(config.get("task_manifest") or "")
    if tm.endswith("test_single_persona.json"):
        return "full1343"
    if tm.endswith("eval_128_single_persona.json"):
        return "fixed128"
    if tm.endswith("eval_128_single.json"):
        return "fixed128_single"
    if tm.endswith("diagnostic_6_single.json"):
        return "diag6_single"
    return None


# ----------------------------------------------------------------------------- 逐运行审计
def responses_by_episode(path: Path) -> tuple[dict, int, list]:
    """按 (manifest_index 或 task_id) 切分 responses；turn 回到 1 视为一次新尝试（中断后重跑）。"""
    groups: dict[Any, list[list[dict]]] = defaultdict(list)
    order: list = []
    n = 0
    if not path.exists():
        return {}, 0, []
    with path.open(encoding="utf-8") as fh:
        prev_key, prev_turn = None, None
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            key = r.get("manifest_index", r.get("task_id"))
            slim = {k: r.get(k) for k in ("turn", "generated_tokens", "at_token_cap", "model_called",
                                          "context_window_cap", "context_limit", "task_id", "episode_seed")}
            # 逐轮输出的指纹：用于比较同一题多次尝试（中断重跑）是否复现相同输出
            slim["h"] = hashlib.sha256(json.dumps([r.get("visible_response"), r.get("token_ids")],
                                                  ensure_ascii=False).encode()).hexdigest()[:16]
            if key != prev_key or (prev_turn is not None and (r.get("turn") or 0) <= prev_turn):
                groups[key].append([])
                if key not in order:
                    order.append(key)
            groups[key][-1].append(slim)
            prev_key, prev_turn = key, r.get("turn") or 0
    return groups, n, order


def row_invariants(row: dict, reward_alpha: float) -> list[str]:
    m = row.get("reward_metrics") or {}
    bad = []
    if any(k not in m for k in METRIC_KEYS):
        return ["missing_metric_keys"]
    strict = m["r_category"] * m["r_attribute"] * m["r_option"] * m["r_price"]
    if abs(strict - m["r_strict"]) > 1e-9:
        bad.append("r_strict!=prod(components)")
    if m["r_succ"] != float(m["r_strict"] == 1.0):
        bad.append("r_succ!=(r_strict==1)")
    if "r_alpha" in m and abs(m["r_alpha"] - (reward_alpha * m["r_strict"] + (1 - reward_alpha) * m["r_loose"])) > 1e-9:
        bad.append("r_alpha!=combine")
    st = row.get("status")
    if st == "success" and not (m["r_succ"] == 1 and m["r_finish"] == 1):
        bad.append("success_but_not_succ")
    if st == "terminal_unsuccessful" and not (m["r_finish"] == 1 and m["r_succ"] == 0):
        bad.append("terminal_unsuccessful_inconsistent")
    if st in {"invalid_action", "malformed_action", "max_steps", "context_limit"} and any(m[k] != 0 for k in METRIC_KEYS):
        bad.append("nonterminal_status_with_nonzero_metrics")
    if st not in {"success", "terminal_unsuccessful", "invalid_action", "malformed_action", "max_steps", "context_limit"}:
        bad.append(f"unknown_status:{st}")
    if row.get("steps") != len(row.get("actions") or []):
        bad.append("steps!=len(actions)")
    if st == "max_steps" and row.get("steps") != 30:
        bad.append("max_steps_but_steps!=30")
    if st in {"success", "terminal_unsuccessful"}:
        last = (row.get("actions") or [""])[-1].lower()
        if "buy now" not in last:
            bad.append("terminal_without_buy_now")
    if st == "malformed_action" and row.get("malformed_action_count") != 1:
        bad.append("malformed_count")
    if st == "invalid_action" and row.get("invalid_action_count") != 1:
        bad.append("invalid_count")
    for k in METRIC_KEYS:
        if not 0.0 <= float(m[k]) <= 1.0:
            bad.append(f"{k}_out_of_range")
    return bad


def audit_run(spec: dict, recv: Path, manifests: dict, checks: Checks, archive: Path) -> dict:
    rid = spec["run_id"]
    root = recv / spec["locate"]
    info: dict[str, Any] = {"spec": spec, "root": root, "rows": [], "summary": None}
    if not root.exists():
        checks.add(rid, "locate", "FAIL", f"目录不存在：{spec['locate']}")
        return info
    config = read_json(root / "config.json") or {}
    manifest = read_json(root / "run_manifest.json") or {}
    summary = read_json(root / "eval/summary.json")
    merge = read_json(root / "merge.json")
    info.update(config=config, manifest=manifest, summary=summary, merge=merge)
    rows = read_jsonl(root / "eval/episodes.jsonl")
    errors = read_jsonl(root / "eval/errors.jsonl")
    info["rows"], info["errors"] = rows, errors
    ep_path = root / "eval/episodes.jsonl"
    info["episodes_sha256"] = sha256_file(ep_path) if ep_path.exists() else None
    info["episodes_rel"] = str(ep_path.relative_to(recv)) if ep_path.exists() else ""

    # 归档 files.tsv 对照（逐文件 sha）
    # archive_id=None：新 Release 的运行，历史归档中的同名条目是旧的部分快照，不对照
    arch_dir = archive / (spec.get("archive_id", rid) or "__none__")
    if arch_dir.exists() and ep_path.exists():
        tsv = {line.split("\t")[0]: line.split("\t")[2] for line in
               (arch_dir / "files.tsv").read_text().splitlines()[1:] if line.count("\t") >= 2}
        for name in ("episodes.jsonl", "responses.jsonl", "summary.json", "errors.jsonl"):
            p = root / "eval" / name
            key = f"run/eval/{name}"
            if key in tsv and p.exists():
                ok = sha256_file(p) == tsv[key]
                checks.add(rid, f"archive_files_tsv_sha:{name}", "PASS" if ok else "FAIL",
                           {"archive": tsv[key][:16], "local": sha256_file(p)[:16]})
        arch_sum = read_json(arch_dir / "eval__summary.json")
        if arch_sum is not None and summary is not None:
            checks.add(rid, "archive_summary_equal", "PASS" if arch_sum == summary else "FAIL", "")
    elif not arch_dir.exists():
        checks.add(rid, "archive_entry", "INFO", "experiments/archive 无同名条目（新交接或摘要型运行）")

    # 控制台日志中的 TEST 服务健康信息（source_fingerprint / evaluation_rng），run_manifest 未记录这些字段
    import re as _re
    fps = Counter()
    for logdir in (root.parent / "logs", root.parent.parent / "logs", root / "logs"):
        if logdir.is_dir():
            for lp in logdir.rglob("*"):
                if lp.is_file() and lp.suffix in (".log", ".txt", ".json") and lp.stat().st_size < 200_000_000:
                    for mt in _re.finditer(rb'"source_fingerprint": ?"([^"]*)"', lp.read_bytes()):
                        fps[mt.group(1).decode()[:16]] += 1
    info["env_fingerprints"] = dict(fps)
    # 注意：source_fingerprint 是 remote_teacher_env_service.py 的 --source-fingerprint 启动参数（默认 "unknown"），
    # 不是服务端计算的哈希；scripts/eval_env.py 启动 TEST 服务时未传该参数。
    checks.add(rid, "env_source_fingerprint_label_in_logs",
               "PASS" if len(fps) == 1 and "unknown" not in fps else ("INFO" if not fps else "WARN"),
               {"labels": dict(fps), "note": "仅为启动参数标签，非计算值"} if fps else "日志中未找到 health 记录")

    # 题集
    mname = manifest_for(config, manifests)
    info["task_set"] = mname
    tasks = manifests[mname]["ids"] if mname in manifests else None
    inputs = (manifest.get("identity") or {}).get("inputs") or {}
    if mname in manifests:
        m = manifests[mname]
        if inputs.get("task_manifest_sha256"):
            checks.add(rid, "task_manifest_sha256", "PASS" if inputs["task_manifest_sha256"] == m["sha256"] else "FAIL",
                       {"run": inputs["task_manifest_sha256"][:16], "local": m["sha256"][:16]})
        if inputs.get("task_ids_sha256"):
            checks.add(rid, "task_ids_sha256", "PASS" if inputs["task_ids_sha256"] == m["ids_sha256"] else "FAIL", "")
    elif config:
        checks.add(rid, "task_manifest_known", "WARN", f"无法定位本地题集：{config.get('task_manifest')}")

    # 配置合同
    gen = config.get("generation") or {}
    if config:
        diff = {k: gen.get(k) for k in FORMAL_GEN if gen.get(k) != FORMAL_GEN[k]}
        other = {k: config.get(k) for k, v in (("seed", 1), ("base_seed", 1), ("max_action_steps", 30),
                                               ("reward_alpha", 1.0)) if config.get(k) != v}
        res = "PASS" if not diff and not other else ("INFO" if spec["identity"] in ("diagnostic", "invalidated") else "FAIL")
        checks.add(rid, "formal_contract", res, {"generation_diff": diff, "other_diff": other,
                                                 "formal_evaluation": config.get("formal_evaluation")})
    info["git_commit"] = manifest.get("git_commit")
    if manifest:
        checks.add(rid, "git_dirty", "PASS" if manifest.get("git_dirty") is False else "WARN",
                   {"commit": manifest.get("git_commit"), "dirty": manifest.get("git_dirty")})

    if not rows:
        checks.add(rid, "episodes_present", "INFO" if spec["identity"] in ("summary_only", "diagnostic") else "FAIL",
                   f"episodes={len(rows)}")
        return info

    # 题号/种子/覆盖
    start = int(config.get("start_index") or 0)
    idx = [r.get("manifest_index") for r in rows]
    has_idx = all(i is not None for i in idx)
    info["has_manifest_index"] = has_idx
    if has_idx:
        dup = [k for k, v in Counter(idx).items() if v > 1]
        contiguous = idx == list(range(start, start + len(rows)))
        seeds_ok = all(r.get("episode_seed") == 1 + r["manifest_index"] for r in rows)
        checks.add(rid, "manifest_index_contiguous_from_start", "PASS" if contiguous else "FAIL",
                   {"start_index": start, "first": idx[0], "last": idx[-1], "n": len(rows)})
        checks.add(rid, "duplicate_manifest_index", "PASS" if not dup else "FAIL", {"duplicates": dup[:20]})
        checks.add(rid, "episode_seed_eq_1_plus_index", "PASS" if seeds_ok else "FAIL", "")
        if tasks is not None:
            mism = [r["manifest_index"] for r in rows if r["manifest_index"] >= len(tasks)
                    or str(r["task_id"]) != tasks[r["manifest_index"]]]
            checks.add(rid, "task_id_matches_manifest_position", "PASS" if not mism else "FAIL",
                       {"mismatch_indices": mism[:20], "n_mismatch": len(mism)})
            info["coverage"] = (len(set(idx)), len(tasks))
            missing = sorted(set(range(len(tasks))) - set(idx))
            info["missing_ranges"] = ranges(missing)
    else:
        # 旧 schema：无 manifest_index，按清单顺序前缀比对 task_id
        if tasks is not None:
            ok = [str(r["task_id"]) for r in rows] == tasks[:len(rows)]
            checks.add(rid, "task_id_prefix_of_manifest(old_schema)", "PASS" if ok else "FAIL", f"n={len(rows)}")
            info["coverage"] = (len(rows), len(tasks))
            info["missing_ranges"] = ranges(list(range(len(rows), len(tasks))))
        checks.add(rid, "manifest_index_present", "INFO", "旧 schema 无 manifest_index/episode_seed 字段")
    dup_tid = [k for k, v in Counter(str(r["task_id"]) for r in rows).items() if v > 1]
    checks.add(rid, "duplicate_task_id", "PASS" if not dup_tid else "FAIL", {"duplicates": dup_tid[:20]})
    scen = Counter(r.get("scenario") for r in rows)
    checks.add(rid, "scenario", "PASS" if set(scen) == {config.get("scenario")} else "FAIL", dict(scen))

    # 逐行不变量
    alpha = float(config.get("reward_alpha", 1.0))
    viol = Counter()
    viol_examples = defaultdict(list)
    for r in rows:
        for v in row_invariants(r, alpha):
            viol[v] += 1
            if len(viol_examples[v]) < 5:
                viol_examples[v].append(r.get("manifest_index", r.get("task_id")))
    checks.add(rid, "row_invariants", "PASS" if not viol else "WARN",
               {"violations": dict(viol), "examples": dict(viol_examples)})
    info["invariant_violations"] = dict(viol)

    # 错误分类：模型失败（status）vs 基础设施/进程错误（errors.jsonl）
    ev = Counter((e.get("event"), e.get("error_type")) for e in errors)
    info["errors_by_type"] = {f"{a}:{b}": n for (a, b), n in ev.items()}
    done_tids = {str(r["task_id"]) for r in rows}
    err_rows = []
    for e in errors:
        tid = str(e.get("task_id"))
        err_rows.append({"task_id": tid, "event": e.get("event"), "error_type": e.get("error_type"),
                         "task_later_completed": tid in done_tids})
    info["error_rows"] = err_rows
    lost = [e for e in err_rows if not e["task_later_completed"]]
    # 未完成的报错题只允许出现在“运行末尾被中断”的情形
    checks.add(rid, "errors_rerun_completed", "PASS" if not lost else "INFO",
               {"errors": err_rows, "not_completed_in_this_dir": len(lost)})

    # responses 一致性
    groups, n_resp, order = responses_by_episode(root / "eval/responses.jsonl")
    info["responses_n"] = n_resp
    resp_stats = {}
    multi_attempt, turn_mismatch, tok_mismatch = [], [], []
    for r in rows:
        key = r.get("manifest_index", str(r["task_id"])) if has_idx else str(r["task_id"])
        atts = groups.get(key, [])
        last = atts[-1] if atts else []
        called = sum(1 for t in last if t.get("model_called") is not False)
        gsum = sum((t.get("generated_tokens") or 0) for t in last)
        resp_stats[key] = {"resp_attempts": len(atts), "resp_turns_last_attempt": len(last),
                           "resp_generated_tokens_sum": gsum if last else None,
                           "resp_any_token_cap": any(bool(t.get("at_token_cap")) for t in last) if last else None}
        if len(atts) > 1:
            multi_attempt.append(key)
        if last and called != r.get("generation_count"):
            turn_mismatch.append(key)
        if last and r.get("generated_tokens") is not None and gsum != r.get("generated_tokens"):
            tok_mismatch.append(key)
    # 多次尝试的前缀复现：被丢弃尝试的每一轮输出是否与最终尝试同轮一致
    rep = []
    for key in multi_attempt:
        atts = groups[key]
        final = [t["h"] for t in atts[-1]]
        for a in atts[:-1]:
            prev = [t["h"] for t in a]
            n = min(len(prev), len(final))
            same = sum(x == y for x, y in zip(prev[:n], final[:n]))
            rep.append({"key": key, "discarded_turns": len(prev), "final_turns": len(final),
                        "compared": n, "identical": same})
    info["retry_replay"] = rep
    # 被重跑的题是否都有 errors.jsonl 记录（否则说明存在未落盘的中断，例如进程被强杀）
    err_tids = {str(e.get("task_id")) for e in errors}
    key2tid = {(r.get("manifest_index") if has_idx else str(r["task_id"])): str(r["task_id"]) for r in rows}
    unexplained = [k for k in multi_attempt if key2tid.get(k) not in err_tids]
    info["retry_unexplained"] = unexplained
    if multi_attempt:
        checks.add(rid, "retry_has_error_record", "PASS" if not unexplained else "WARN",
                   {"multi_attempt": multi_attempt, "without_errors_jsonl_record": unexplained})
    if rep:
        allsame = all(x["identical"] == x["compared"] for x in rep)
        checks.add(rid, "retry_prefix_reproduces", "PASS" if allsame else "WARN", rep)
    done_keys = {(r.get("manifest_index") if has_idx else str(r["task_id"])) for r in rows}
    orphan = [k for k in groups if k not in done_keys]
    info["resp_stats"] = resp_stats
    no_resp = [k for k in done_keys if k not in groups]
    checks.add(rid, "responses_cover_episodes", "PASS" if not no_resp else "FAIL",
               {"episodes_without_responses": len(no_resp), "responses_rows": n_resp})
    checks.add(rid, "responses_generation_count_match(last_attempt)", "PASS" if not turn_mismatch else "WARN",
               {"n_mismatch": len(turn_mismatch), "examples": turn_mismatch[:10]})
    checks.add(rid, "responses_generated_tokens_match(last_attempt)", "PASS" if not tok_mismatch else "WARN",
               {"n_mismatch": len(tok_mismatch), "examples": tok_mismatch[:10]})
    checks.add(rid, "responses_multi_attempt_episodes", "INFO" if multi_attempt else "PASS",
               {"n": len(multi_attempt), "keys": multi_attempt[:20],
                "note": "中断/基础设施错误后重跑的题，responses 中保留了被丢弃尝试的逐轮输出"})
    checks.add(rid, "responses_orphan_episodes", "INFO" if orphan else "PASS",
               {"keys": orphan[:20], "note": "有逐轮输出但无 episode 行（运行在该题中途停止）"})
    info["multi_attempt"], info["orphan"] = multi_attempt, orphan

    # summary 复算
    recomputed = evaluation_summary(rows, scenario=config.get("scenario"), reward_alpha=alpha,
                                    expected=(len(tasks) - start) if tasks is not None else len(rows),
                                    invocation_s=0.0, errors=errors)
    info["recomputed"] = recomputed
    if summary is not None:
        diffs = {}
        for k in METRIC_KEYS:
            a, b = summary["metrics"].get(k), recomputed["metrics"][k]
            if a is None or abs(a - b) > TOL:
                diffs[k] = (a, b)
        checks.add(rid, "summary_metrics_recomputed", "PASS" if not diffs else "FAIL", diffs)
        sc_ok = summary.get("status_counts") == recomputed["status_counts"]
        checks.add(rid, "summary_status_counts", "PASS" if sc_ok else "FAIL",
                   {"summary": summary.get("status_counts"), "recomputed": recomputed["status_counts"]})
        dkeys = ("success_count", "finish_count", "action_count", "invalid_action_count", "malformed_action_count",
                 "max_steps_count", "context_limit_count", "infrastructure_errors", "error_count", "total_steps",
                 "total_generated_tokens", "total_input_tokens", "total_generation_count")
        dd = {k: (summary["diagnostics"].get(k), recomputed["diagnostics"].get(k)) for k in dkeys
              if k in summary.get("diagnostics", {}) and summary["diagnostics"].get(k) != recomputed["diagnostics"].get(k)}
        checks.add(rid, "summary_diagnostic_counts", "PASS" if not dd else "FAIL", dd)
        ep_ok = summary.get("episodes") == len(rows)
        checks.add(rid, "summary_episodes_eq_rows", "PASS" if ep_ok else "FAIL",
                   {"summary": summary.get("episodes"), "rows": len(rows),
                    "expected": summary.get("expected_episodes"), "complete": summary.get("complete")})
    return info


def ranges(xs: list[int]) -> str:
    if not xs:
        return ""
    out, lo, prev = [], xs[0], xs[0]
    for x in xs[1:]:
        if x == prev + 1:
            prev = x
            continue
        out.append(f"[{lo},{prev + 1})")
        lo = prev = x
    out.append(f"[{lo},{prev + 1})")
    return " ".join(out)


# ----------------------------------------------------------------------------- 合并一致性 / 重叠复测
def audit_merges(infos: dict, checks: Checks) -> list[dict]:
    """按 merge_eval_shards.py 规则复核：merged 第 i 行应等于覆盖 i 的来源分片中的同题行。"""
    results = []
    by_dirname = {}
    for rid, inf in infos.items():
        by_dirname[inf["spec"].get("merge_source_name", rid)] = inf
    for rid, inf in infos.items():
        merge = inf.get("merge")
        if not merge or not inf.get("rows"):
            continue
        rows = {r["manifest_index"]: r for r in inf["rows"]}
        used = set()
        for src in merge["sources"]:
            name = Path(src["dir"]).name
            lo, hi = src["range"]
            raw = by_dirname.get(name)
            if raw is None or not raw.get("rows"):
                checks.add(rid, f"merge_source_present:{name}", "FAIL", "来源分片本地缺失")
                continue
            sha_ok = raw.get("episodes_sha256") == src["episodes_sha256"]
            checks.add(rid, f"merge_source_sha256:{name}", "PASS" if sha_ok else "FAIL",
                       {"merge_json": src["episodes_sha256"][:16], "local": (raw.get("episodes_sha256") or "")[:16]})
            raw_rows = {r["manifest_index"]: r for r in raw["rows"] if lo <= r["manifest_index"] < hi}
            neq = [i for i in range(lo, hi) if rows.get(i) != raw_rows.get(i)]
            used.update(range(lo, hi))
            checks.add(rid, f"merge_rows_equal_source:{name}[{lo},{hi})", "PASS" if not neq else "FAIL",
                       {"n_rows": hi - lo, "n_unequal": len(neq), "examples": neq[:10],
                        "source_git_commit": src.get("git_commit")})
            dropped = sorted(r["manifest_index"] for r in raw["rows"] if not lo <= r["manifest_index"] < hi)
            results.append({"merged": rid, "source": name, "range": f"[{lo},{hi})", "sha_ok": sha_ok,
                            "rows_equal": not neq, "source_rows_dropped": ranges(dropped),
                            "source_git_commit": src.get("git_commit")})
        checks.add(rid, "merge_covers_all_rows", "PASS" if used == set(rows) else "FAIL",
                   {"merged_rows": len(rows), "covered": len(used)})
        # 合并 errors = 各来源 errors 拼接
        src_err = sum(len(by_dirname[Path(s["dir"]).name].get("errors", [])) for s in merge["sources"]
                      if Path(s["dir"]).name in by_dirname)
        checks.add(rid, "merge_errors_concat", "PASS" if src_err == len(inf.get("errors", [])) else "FAIL",
                   {"sources": src_err, "merged": len(inf.get("errors", []))})
    return results


def overlap_retest(infos: dict, checks: Checks) -> list[dict]:
    """同一实验、同一题号在两个原始目录中都被完整执行（主运行越过切点 + 分片）：复测一致性。"""
    out = []
    raw = [(rid, inf) for rid, inf in infos.items()
           if inf.get("rows") and inf["spec"]["variant"] in ("raw", "shard") and inf.get("task_set") == "full1343"
           and inf.get("has_manifest_index")]
    for i, (ra, ia) in enumerate(raw):
        for rb, ib in raw[i + 1:]:
            if ia["spec"]["experiment"] != ib["spec"]["experiment"]:
                continue
            a = {r["manifest_index"]: r for r in ia["rows"]}
            b = {r["manifest_index"]: r for r in ib["rows"]}
            common = sorted(set(a) & set(b))
            if not common or ia["spec"]["identity"] == "duplicate" or ib["spec"]["identity"] == "duplicate":
                continue
            same_actions = sum(a[k]["actions"] == b[k]["actions"] for k in common)
            same_status = sum(a[k]["status"] == b[k]["status"] for k in common)
            same_succ = sum(a[k]["reward_metrics"]["r_succ"] == b[k]["reward_metrics"]["r_succ"] for k in common)
            first_action_same = sum((a[k]["actions"][:1] == b[k]["actions"][:1]) for k in common)
            sa = sum(a[k]["reward_metrics"]["r_succ"] for k in common) / len(common)
            sb = sum(b[k]["reward_metrics"]["r_succ"] for k in common) / len(common)
            rec = {"experiment": ia["spec"]["experiment"], "run_a": ra, "run_b": rb, "overlap": ranges(common),
                   "n": len(common), "identical_actions": same_actions, "same_status": same_status,
                   "same_r_succ": same_succ, "same_first_action": first_action_same,
                   "r_succ_a": round(sa, 4), "r_succ_b": round(sb, 4),
                   "commit_a": ia.get("git_commit"), "commit_b": ib.get("git_commit")}
            out.append(rec)
            checks.add(f"{ra}|{rb}", "overlap_retest", "INFO", rec)
    return out


# ----------------------------------------------------------------------------- 指标核对
def compare_reports(infos: dict, recv: Path) -> list[dict]:
    rows = []

    def add(rid, source, metric, reported, note=""):
        inf = infos.get(rid)
        if not inf or not inf.get("recomputed"):
            return
        rec = inf["recomputed"]["metrics"][metric]
        diff = None if reported is None else reported - rec
        tol = 5e-5 if source.startswith("historical") else (5e-4 if source.startswith("archive_INDEX") else TOL)
        rows.append({"run_id": rid, "source": source, "metric": metric, "reported": reported,
                     "recomputed": rec, "abs_diff": None if diff is None else abs(diff),
                     "match": None if diff is None else abs(diff) <= tol, "tolerance": tol, "note": note})

    for rid, inf in infos.items():
        if inf.get("summary") and inf.get("recomputed"):
            for k in METRIC_KEYS:
                add(rid, "summary.json", k, inf["summary"]["metrics"].get(k))
    for rel, mapping in REPORTS.items():
        rep = read_json(REPO / rel)
        if not rep:
            continue
        for name, rid in mapping.items():
            for k in METRIC_KEYS:
                v = rep["metrics"].get(k, {}).get(name)
                add(rid, rel, k, v)
    for rel in FIXED_REPORTS:
        rep = read_json(REPO / rel)
        if not rep:
            continue
        name2dir = {r["name"]: Path(r["dir"]).name for r in rep["runs"]}
        for name, d in name2dir.items():
            for k in METRIC_KEYS:
                v = (rep["metrics"].get(name, {}).get(k) or {}).get("mean")
                add(d, rel + f"[{name}]", k, v)
    idx = read_json(REPO / "experiments/archive/index.json") or []
    by_archive = {s_["archive_id"]: s_["run_id"] for s_ in REGISTRY if s_.get("archive_id")}
    for e in idx:
        if e.get("metrics"):
            for k in METRIC_KEYS:
                if k in e["metrics"]:
                    add(by_archive.get(e["name"], e["name"]), "archive_index.json", k, e["metrics"][k])
    for rid, (label, v) in HISTORICAL_RSUCC.items():
        add(rid, "historical_handoff", "r_succ", v, label + "（两位小数百分比，容差 5e-5）")
    return rows


# ----------------------------------------------------------------------------- 长表
LONG_FIELDS = [
    "run_id", "experiment", "identity", "variant", "task_set", "canonical", "manifest_index", "full_test_index",
    "task_id", "episode_seed", "domain", "category", "status", *METRIC_KEYS, "r_alpha", "steps",
    "invalid_action_count", "malformed_action_count", "generation_count", "input_tokens", "generated_tokens",
    "full_trajectory_tokens", "observation_header_tokens", "generation_cap_count", "context_window_cap_count",
    "context_limit_at_step", "final_input_tokens", "remaining_context_tokens", "response_characters",
    "wall_time_s", "generation_time_s", "environment_wait_s", "last_action", "actions_json",
    "resp_attempts", "resp_turns_last_attempt", "resp_generated_tokens_sum", "resp_any_token_cap",
    "device", "git_commit", "source_file", "source_line",
]


def long_rows(infos: dict, manifests: dict) -> list[dict]:
    full_pos = {t: i for i, t in enumerate(manifests["full1343"]["ids"])}
    out = []
    for rid, inf in infos.items():
        spec, config = inf["spec"], inf.get("config") or {}
        meta = manifests.get(inf.get("task_set"), {}).get("meta", {})
        src_commit = [(s_["range"][0], s_["range"][1], s_["git_commit"]) for s_ in (inf.get("merge") or {}).get("sources", [])]
        for line_no, r in enumerate(inf.get("rows", []), start=1):
            m = r.get("reward_metrics") or {}
            key = r.get("manifest_index") if inf.get("has_manifest_index") else str(r["task_id"])
            rs = (inf.get("resp_stats") or {}).get(key, {})
            tid = str(r["task_id"])
            mi = r.get("manifest_index")
            if mi is None and inf.get("task_set") in manifests:
                mi = line_no - 1  # 旧 schema：按清单前缀位置补题号（已核对 task_id 前缀一致）
            out.append({
                "run_id": rid, "experiment": spec["experiment"], "identity": spec["identity"],
                "variant": spec["variant"], "task_set": inf.get("task_set"), "canonical": spec["canonical"],
                "manifest_index": mi, "full_test_index": full_pos.get(tid) if inf.get("task_set") in ("full1343", "fixed128") else None,
                "task_id": tid, "episode_seed": r.get("episode_seed"),
                "domain": (meta.get(tid) or {}).get("domain"), "category": (meta.get(tid) or {}).get("category"),
                "status": r.get("status"), **{k: m.get(k) for k in METRIC_KEYS}, "r_alpha": m.get("r_alpha"),
                **{k: r.get(k) for k in ("steps", "invalid_action_count", "malformed_action_count", "generation_count",
                                         "input_tokens", "generated_tokens", "full_trajectory_tokens",
                                         "observation_header_tokens", "generation_cap_count",
                                         "context_window_cap_count", "context_limit_at_step", "final_input_tokens",
                                         "remaining_context_tokens", "response_characters")},
                "wall_time_s": round(r["wall_time_s"], 3) if r.get("wall_time_s") is not None else None,
                "generation_time_s": round(r["generation_time_s"], 3) if r.get("generation_time_s") is not None else None,
                "environment_wait_s": round(r["environment_wait_s"], 3) if r.get("environment_wait_s") is not None else None,
                "last_action": (r.get("actions") or [None])[-1],
                "actions_json": json.dumps(r.get("actions") or [], ensure_ascii=False),
                **rs, "device": device_at(inf, mi),
                "git_commit": inf.get("git_commit") or next((c for lo, hi, c in src_commit if mi is not None and lo <= mi < hi), None),
                "source_file": inf.get("episodes_rel"), "source_line": line_no,
            })
    return out


# ----------------------------------------------------------------------------- 主流程
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-adapter-hash", action="store_true", help="跳过本地 adapter 副本的 sha256（较慢）")
    args = ap.parse_args(argv)
    recv, out = args.recv.resolve(), args.out
    out.mkdir(parents=True, exist_ok=True)
    archive = REPO / "experiments/archive"
    manifests = load_manifests(recv)
    checks = Checks()

    # 未登记运行检测
    registered = {(recv / s["locate"]).resolve() for s in REGISTRY}
    for summ in recv.glob("*/x/**/eval/summary.json"):
        root = summ.parent.parent.resolve()
        if root not in registered and "teacher" not in str(root):
            checks.add(str(root.relative_to(recv)), "unregistered_eval_run", "WARN", "存在 eval/summary.json 但未登记")

    # 阶段 1：逐运行审计
    infos: dict[str, dict] = {}
    for spec in REGISTRY:
        infos[spec["run_id"]] = audit_run(spec, recv, manifests, checks, archive)
        print(f"[audit] {spec['run_id']}: rows={len(infos[spec['run_id']].get('rows', []))}", file=sys.stderr)

    # 阶段 2：合并、复测、Ascend 快照
    merges = audit_merges(infos, checks)
    retest = overlap_retest(infos, checks)
    snap, part = infos.get("direct-grpo-ascend-20261126-fulltest-snapshot"), infos.get("direct-grpo-final-fulltest-ascend-partial")
    snapshot_check = None
    if snap and snap.get("summary") and part and part.get("rows"):
        n = snap["summary"]["episodes"]
        pre = evaluation_summary(part["rows"][:n], scenario="single_persona", reward_alpha=1.0, expected=1343,
                                 invocation_s=0.0, errors=[])
        d = {k: (snap["summary"]["metrics"][k], pre["metrics"][k]) for k in METRIC_KEYS
             if abs(snap["summary"]["metrics"][k] - pre["metrics"][k]) > TOL}
        sc = snap["summary"]["status_counts"] == pre["status_counts"]
        snapshot_check = {"n": n, "metric_diffs": d, "status_counts_equal": sc}
        checks.add("direct-grpo-ascend-20261126-fulltest-snapshot", "snapshot_equals_prefix_of_partial",
                   "PASS" if not d and sc else "FAIL", snapshot_check)

    # 同一实验在 fixed-128 与 full-test 上的同题结果（种子不同：fixed-128 seed=1+fixed 下标）
    cross = []
    for exp in ("E0", "E1", "SFT-25", "SFT-50"):
        fx = [inf for inf in infos.values() if inf["spec"]["experiment"] == exp and inf["spec"]["canonical"]
              and inf.get("task_set") == "fixed128" and inf.get("rows")]
        fu = [inf for inf in infos.values() if inf["spec"]["experiment"] == exp and inf["spec"]["canonical"]
              and inf.get("task_set") == "full1343" and inf.get("rows")]
        if not fx or not fu:
            continue
        a = {str(r["task_id"]): r for r in fx[0]["rows"]}
        b = {}
        for inf in fu:
            b.update({str(r["task_id"]): r for r in inf["rows"]})
        common = sorted(set(a) & set(b))
        if not common:
            continue
        sa = [a[t]["reward_metrics"]["r_succ"] for t in common]
        sb = [b[t]["reward_metrics"]["r_succ"] for t in common]
        rec = {"experiment": exp, "fixed128_run": fx[0]["spec"]["run_id"], "n_common": len(common),
               "r_succ_fixed128": round(sum(sa) / len(common), 4), "r_succ_full_same_tasks": round(sum(sb) / len(common), 4),
               "both_succ": sum(x == 1 and y == 1 for x, y in zip(sa, sb)),
               "only_fixed128": sum(x == 1 and y == 0 for x, y in zip(sa, sb)),
               "only_full": sum(x == 0 and y == 1 for x, y in zip(sa, sb)),
               "identical_actions": sum(a[t]["actions"] == b[t]["actions"] for t in common),
               "same_status": sum(a[t]["status"] == b[t]["status"] for t in common)}
        cross.append(rec)
        checks.add(f"{exp}:fixed128~full1343", "same_task_different_seed", "INFO", rec)

    # 阶段 3：adapter 哈希（本地副本，按路径推断）
    adapter_hash: dict[str, str] = {}
    if not args.skip_adapter_hash:
        for tail, cands in ADAPTER_CANDIDATES.items():
            hs = []
            for c in cands:
                p = recv / c
                if p.exists():
                    hs.append(sha256_file(p))
            if hs:
                adapter_hash[tail] = hs[0] if len(set(hs)) == 1 else "MISMATCH:" + ",".join(h[:12] for h in hs)

    # 写 checks.csv
    write_csv(out / "checks.csv", checks.rows, ["run_id", "check", "result", "detail"])

    # 阶段 4：可比性矩阵
    matrix = []
    for rid, inf in infos.items():
        spec, c, m = inf["spec"], inf.get("config") or {}, inf.get("manifest") or {}
        gen = c.get("generation") or {}
        ap_ = c.get("adapter_path")
        ah = ""
        if ap_:
            for tail, h in adapter_hash.items():
                if str(ap_).rstrip("/").endswith(tail):
                    ah = h
        cov = inf.get("coverage")
        res = checks.result_of(rid)
        summ = inf.get("summary") or {}
        matrix.append({
            "run_id": rid, "experiment": spec["experiment"], "identity": spec["identity"], "variant": spec["variant"],
            "canonical": spec["canonical"], "task_set": inf.get("task_set"), "scenario": c.get("scenario"),
            "episodes": len(inf.get("rows", [])) if inf.get("rows") else summ.get("episodes", 0),
            "expected_episodes": summ.get("expected_episodes"), "start_index": c.get("start_index") or 0,
            "covered_of_manifest": f"{cov[0]}/{cov[1]}" if cov else "",
            "missing_ranges": inf.get("missing_ranges", ""), "summary_complete": summ.get("complete"),
            "base_model": model_name(c) if c else "", "adapter_path": ap_ or "",
            "adapter_sha256_local_copy": ah,
            "few_shot": f"k={c.get('few_shot_k')},seed={c.get('few_shot_seed')},{c.get('few_shot_format')}" if c.get("few_shot_k") else "",
            "policy_backend": f"vLLM {c.get('served_model')}" if c.get("policy_endpoint") else ("HF transformers+PEFT" if c else ""),
            "git_commit": m.get("git_commit", "") or "+".join(dict.fromkeys(
                s_["git_commit"] for s_ in (inf.get("merge") or {}).get("sources", []))),
            "git_dirty": m.get("git_dirty"),
            "torch": (m.get("dependencies") or {}).get("torch"), "transformers": (m.get("dependencies") or {}).get("transformers"),
            "device": device_at(inf) if c else "",
            "precision(inferred)": ("FP8 权重（vLLM 服务端）" if c.get("policy_endpoint") else
                                    "bfloat16（src/training/policy.py 默认；config 未记录）") if c else "",
            "enable_thinking": (gen.get("chat_template_kwargs") or {}).get("enable_thinking"),
            "do_sample": gen.get("do_sample"), "temperature": gen.get("temperature"), "top_p": gen.get("top_p"),
            "top_k": gen.get("top_k"), "min_p": gen.get("min_p"), "max_new_tokens": gen.get("max_new_tokens"),
            "max_context_tokens": gen.get("max_context_tokens"), "max_action_steps": c.get("max_action_steps"),
            "seed": c.get("seed"), "base_seed": c.get("base_seed"),
            "sampling_seed_strategy": c.get("sampling_seed_strategy"),
            "environment_rng_strategy": c.get("environment_rng_strategy"),
            "context_boundary_strategy": c.get("context_boundary_strategy"),
            "reward_alpha(1=strict)": c.get("reward_alpha"), "formal_evaluation": c.get("formal_evaluation"),
            "diagnostic_only": c.get("diagnostic_only"),
            "r_succ_recomputed": (inf.get("recomputed") or {}).get("metrics", {}).get("r_succ"),
            "r_succ_summary": (summ.get("metrics") or {}).get("r_succ"),
            "status_counts": json.dumps((inf.get("recomputed") or {}).get("status_counts") or summ.get("status_counts") or {}, ensure_ascii=False),
            "env_source_fingerprint_logs": json.dumps(inf.get("env_fingerprints") or {}),
            "errors_jsonl": json.dumps(inf.get("errors_by_type") or {}, ensure_ascii=False),
            "resp_multi_attempt_episodes": len(inf.get("multi_attempt") or []),
            "resp_orphan_episodes": len(inf.get("orphan") or []),
            "row_invariant_violations": json.dumps(inf.get("invariant_violations") or {}, ensure_ascii=False),
            "checks_pass": res.get("PASS", 0), "checks_fail": res.get("FAIL", 0), "checks_warn": res.get("WARN", 0),
            "episodes_sha256": inf.get("episodes_sha256") or "", "note": spec["note"],
            "locate": spec["locate"],
        })
    write_csv(out / "comparability_matrix.csv", matrix)

    # 阶段 5：指标复算核对
    rec = []
    for rid, inf in infos.items():
        if not inf.get("recomputed"):
            continue
        r = inf["recomputed"]
        base = {"run_id": rid, "experiment": inf["spec"]["experiment"], "identity": inf["spec"]["identity"],
                "task_set": inf.get("task_set"), "n_episodes": r["episodes"]}
        rec.append({**base, "source": "RECOMPUTED", "metric": "", "reported": None, "recomputed": None,
                    **{k: r["metrics"][k] for k in METRIC_KEYS}, "abs_diff": None, "match": None})
    # 部分运行（前缀/区间覆盖）的同题子集参照：正式 full-test 模型在相同 manifest_index 集合上的指标
    formal = [inf for inf in infos.values() if inf["spec"]["identity"] == "formal" and inf.get("rows")]
    partial_groups: dict[str, list] = defaultdict(list)
    for inf in infos.values():
        if inf["spec"]["identity"] == "partial" and inf.get("rows"):
            partial_groups[inf["spec"]["experiment"]].append(inf)
    for exp, parts in partial_groups.items():
        idxs = {r["manifest_index"] for inf in parts for r in inf["rows"]}
        own = [r for inf in parts for r in inf["rows"]]
        targets = [(exp + "(合并已有部分)", own)] + [
            (f["spec"]["experiment"], [r for r in f["rows"] if r["manifest_index"] in idxs]) for f in formal]
        for name, rs in targets:
            sm = evaluation_summary(rs, scenario="single_persona", reward_alpha=1.0, expected=len(idxs),
                                    invocation_s=0.0, errors=[])
            rec.append({"run_id": name, "experiment": name.split("(")[0], "identity": "subset_reference",
                        "task_set": "full1343", "n_episodes": len(rs),
                        "source": f"SAME_INDEX_SUBSET_OF:{exp}:{ranges(sorted(idxs))}",
                        **{k: sm["metrics"][k] for k in METRIC_KEYS}})
    comp = compare_reports(infos, recv)
    for c in comp:
        inf = infos[c["run_id"]]
        rec.append({"run_id": c["run_id"], "experiment": inf["spec"]["experiment"], "identity": inf["spec"]["identity"],
                    "task_set": inf.get("task_set"), "n_episodes": len(inf.get("rows", [])),
                    "source": c["source"], "metric": c["metric"], "reported": c["reported"],
                    "recomputed": c["recomputed"], "abs_diff": c["abs_diff"], "match": c["match"],
                    "tolerance": c["tolerance"], "note": c["note"]})
    fields = ["run_id", "experiment", "identity", "task_set", "n_episodes", "source", *METRIC_KEYS,
              "metric", "reported", "recomputed", "abs_diff", "tolerance", "match", "note"]
    write_csv(out / "recomputed_metrics.csv", rec, fields)

    # 阶段 6：长表
    lr = long_rows(infos, manifests)
    write_csv(out / "episodes_long.csv.gz", lr, LONG_FIELDS, gz=True)

    # 阶段 7：机器可读摘要（stdout，供 README 引用）
    mism = [c for c in comp if c["match"] is False]
    print(json.dumps({
        "runs": len(infos), "long_rows": len(lr), "checks": Counter(r["result"] for r in checks.rows),
        "fail_checks": [r for r in checks.rows if r["result"] == "FAIL"],
        "warn_checks": [r for r in checks.rows if r["result"] == "WARN"],
        "metric_comparisons": len(comp), "metric_mismatches": mism,
        "merges": merges, "overlap_retest": retest,
        "fixed128_vs_full": cross,
        "retry_unexplained": {rid: inf.get("retry_unexplained") for rid, inf in infos.items() if inf.get("retry_unexplained")},
        "retry_replay": {rid: inf.get("retry_replay") for rid, inf in infos.items() if inf.get("retry_replay")}, "snapshot_check": snapshot_check,
        "adapter_hash": adapter_hash,
    }, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
