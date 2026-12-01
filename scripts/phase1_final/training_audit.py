#!/usr/bin/env python3
"""Phase I 收尾 WP02 §3：GRPO 两条路线 + SFT 三档训练记录审计（只读、可重跑）。

用法（建议加 -I，避免从数据目录加载模块）：

    # 统计阶段：只需标准库 + numpy
    python3 -I scripts/phase1_final/training_audit.py \
        --recv /data/ubuntu/hongfei_1/phase1-closeout/recv \
        --out experiments/results/phase1_final/training_audit \
        --stages grpo,ckpt,sft

    # 监督 token 复算（需 transformers 分词器，无需 torch）与作图（需 matplotlib）
    uv run --no-project --with transformers==4.57.6 --with jinja2 --with matplotlib --with numpy \
        python -I scripts/phase1_final/training_audit.py --recv ... --out ... --stages tokens,plots

设计要点：
- 所有输入只读；torch 序列化文件（optimizer/scheduler/rng）用受限 Unpickler 只解析结构与标量，
  不导入 torch，也不执行其中的任意类；
- 有效步以“resume 回滚 + 最后一次记录”为准，并与 checkpoint-50 的 trainer_state.log_history 逐项核对；
- 未记录的量（逐轨迹 reward、逐组 reward、轨迹文本）一律不推断；由聚合量反解的组内成功数多重集
  单独成表并标注为“推断”；
- 分阶段写盘：每个阶段结束即写文件，可用 --stages 只重跑部分阶段。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import pickle
import re
import statistics
import struct
import sys
import zipfile
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

# ---------------------------------------------------------------- 输入布局（相对 --recv）
T014 = "t014-grpo-fulltest-handoff-v1/x"
FINAL = "phase1-final-audit-handoff-v1/x"
T005 = "t005-t014-fixed128-v1/x"
RUN_D = "project-grpo-g8k8-u50-v1-direct-single_persona-seed1"
RUN_S = "project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1"
LAYOUT = {
    "direct_sulab_metrics": f"{T014}/{RUN_D}/{RUN_D}/run/metrics.jsonl",
    "direct_sulab_run": f"{T014}/{RUN_D}/{RUN_D}/run",
    "direct_rtx4_metrics": f"{FINAL}/direct-grpo-continuation-and-migration/ascend-migration/checkpoints/run/metrics.jsonl",
    "direct_rtx4_hashes": f"{FINAL}/direct-grpo-continuation-and-migration/ascend-migration/run-history/rtx-run.sha256",
    "direct_ascend_attempt1_metrics": f"{FINAL}/direct-grpo-fulltest-partial-and-ascend-logs/remote-final-20261128-2345/logs/attempt-20261126-004849/metrics.at-exit.jsonl",
    "direct_final_metrics": f"{FINAL}/direct-grpo-fulltest-partial-and-ascend-logs/remote-final-20261128-2345/run/metrics.jsonl",
    "direct_final_manifest": f"{FINAL}/direct-grpo-fulltest-partial-and-ascend-logs/remote-final-20261128-2345/run/run_manifest.json",
    "direct_ascend_trainlog": f"{FINAL}/direct-grpo-fulltest-partial-and-ascend-logs/remote-final-20261128-2345/logs/train.log",
    "direct_ascend_attempt1_trainlog": f"{FINAL}/direct-grpo-fulltest-partial-and-ascend-logs/remote-final-20261128-2345/logs/attempt-20261126-004849/train.log",
    "direct_ckpt44": f"{FINAL}/direct-grpo-checkpoint-44/checkpoints/run/checkpoints/checkpoint-44",
    "direct_ckpt50": f"{FINAL}/direct-grpo-checkpoint-50/training/checkpoint-50",
    "direct_final": f"{FINAL}/direct-grpo-final-adapter/training/final",
    "direct_ckpt14_t005": f"{T005}/project-grpo-direct-checkpoint-14/project-grpo-direct-checkpoint-14/run",
    "schedule": f"{FINAL}/direct-grpo-continuation-and-migration/ascend-migration/task-manifests/schedule.json",
    "train_manifest": f"{FINAL}/shopsimulator-replay-inputs/task-manifests/train_single_persona.json",
    "sftinit_metrics": f"{T014}/{RUN_S}/{RUN_S}/run/metrics.jsonl",
    "sftinit_run": f"{T014}/{RUN_S}/{RUN_S}/run",
    "sftinit_ckpt26_t005": f"{T005}/project-grpo-sft-init-checkpoint-26/project-grpo-sft-init-checkpoint-26/run",
    "sft_full": f"{T005}/sft-single-persona-full32k-4epochs-v1/sft-single-persona-full32k-4epochs-v1",
    "sft_frac025": f"{T005}/sulab-sft-single-persona-frac025-32k-4epochs-v1/sulab-sft-single-persona-frac025-32k-4epochs-v1",
    "sft_frac050": f"{T005}/sulab-sft-single-persona-frac050-32k-4epochs-v1/sulab-sft-single-persona-frac050-32k-4epochs-v1",
    "sft_frozen": f"{FINAL}/teacher-frozen-and-selection/data/sft_frozen/single_persona_budgeted_v1",
    "subset_frac025": f"{T005}/t005-t014-inputs/t005-t014-inputs/run/subsets/single_persona_budgeted_v1-frac025/selection_manifest.json",
    "subset_frac050": f"{T005}/t005-t014-inputs/t005-t014-inputs/run/subsets/single_persona_budgeted_v1-frac050/selection_manifest.json",
}
EXPECTED_ADAPTER_SHA_DIRECT = "52027b0d13c0c63703ab58c4abdf0375aecfcd0b1ae074a788fa204ff6ba27b0"
EXPECTED_SCHEDULE_SHA = "5678365c184055673da4c2dcbb42bf26c3d5ae2de98ee4eaa4004918ead7b16f"
G, K, MAX_STEPS, LR0 = 8, 8, 50, 1e-6
ROLLOUT_KEYS = ["reward_mean", "reward_std", "r_loose", "r_strict", "r_succ", "r_finish", "r_category",
                "r_attribute", "r_option", "r_price", "group_reward_std", "zero_variance_group_fraction",
                "episode_steps", "invalid_rate", "malformed_rate", "context_limit_rate",
                "generated_policy_tokens", "generated_tokens", "generation_wall_s", "environment_wait_s",
                "generated_tokens_per_second", "trajectories_per_hour", "rollout_wall_s"]
TRL_KEYS = ["loss", "grad_norm", "learning_rate", "num_tokens", "completions/mean_length",
            "completions/min_length", "completions/max_length", "completions/clipped_ratio",
            "completions/mean_terminated_length", "clip_ratio", "frac_reward_zero_std", "reward",
            "reward_std", "step_time", "epoch"]
UPDATE_KEYS = ["update_wall_s", "optimizer_update_wall_s", "gpu_peak_allocated_bytes",
               "gpu_peak_reserved_bytes", "npu_peak_allocated_bytes", "npu_peak_reserved_bytes", "peak_vram_bytes"]


# ---------------------------------------------------------------- 通用工具
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})


def fmt(v: Any) -> Any:
    if isinstance(v, float):
        return f"{v:.10g}"
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, ensure_ascii=False)
    return v


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def expected_lr(step: int) -> float:
    """TRL/HF 线性调度、warmup=0、horizon=50：第 s 次 update 使用的 lr。"""
    return LR0 * (MAX_STEPS - (step - 1)) / MAX_STEPS


# ---------------------------------------------------------------- 受限 torch 反序列化（不导入 torch）
class _Stub:
    def __init__(self, name, *args):
        self.name, self.args, self.state = name, args, None

    def __call__(self, *args, **kw):
        return _Stub(self.name, *args)

    def __setstate__(self, state):
        self.state = state

    def __repr__(self):
        return f"<{self.name}>"


class _TRef:
    def __init__(self, key, dtype, offset, size):
        self.key, self.dtype, self.offset, self.size = key, dtype, offset, tuple(size)


_DT = {"FloatStorage": ("f", 4), "LongStorage": ("q", 8), "IntStorage": ("i", 4),
       "DoubleStorage": ("d", 8), "ByteStorage": ("B", 1), "BFloat16Storage": (None, 2)}


def torch_load_struct(path: Path):
    """返回 (对象, 读取标量张量的函数, 设备重建器名称集合)。仅解析结构，不执行任意类。"""
    zf = zipfile.ZipFile(path)
    names = zf.namelist()
    root = names[0].split("/")[0]
    pkl = next(n for n in names if n.endswith("data.pkl"))
    rebuilders: set[str] = set()

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                rebuilders.add("torch._utils._rebuild_tensor_v2")
                return lambda storage, offset, size, stride, *a: _TRef(storage[0], storage[1], offset, size)
            if mod == "torch_npu.utils.storage" and name == "_rebuild_npu_tensor":
                rebuilders.add("torch_npu.utils.storage._rebuild_npu_tensor")
                return lambda storage, offset, size, stride, *a: _TRef(storage[0], storage[1], offset, size)
            if mod == "torch" and name.endswith("Storage"):
                return name
            if mod == "collections" and name == "OrderedDict":
                return OrderedDict
            if mod.split(".")[0] in {"torch", "torch_npu", "numpy", "transformers", "trl", "accelerate", "peft"}:
                return _Stub(f"{mod}.{name}")
            if mod == "_codecs" and name == "encode":  # numpy RNG 状态中的 bytes 序列化
                import codecs
                return codecs.encode
            if mod == "builtins" and name in {"set", "frozenset", "slice", "complex"}:
                return getattr(__builtins__, name) if not isinstance(__builtins__, dict) else __builtins__[name]
            raise pickle.UnpicklingError(f"拒绝加载 {mod}.{name}")

        def persistent_load(self, pid):
            return (pid[2], pid[1])

    obj = U(zf.open(pkl)).load()

    def read(t: _TRef):
        code, size = _DT.get(t.dtype if isinstance(t.dtype, str) else str(t.dtype), (None, 0))
        if code is None:
            return None
        n = 1
        for d in t.size:
            n *= d
        raw = zf.read(f"{root}/data/{t.key}")
        return struct.unpack(f"<{n}{code}", raw[t.offset * size:(t.offset + n) * size])

    return obj, read, rebuilders


# ---------------------------------------------------------------- safetensors（numpy）
def load_safetensors(path: Path) -> dict[str, Any]:
    import numpy as np
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
        base = 8 + n
        out = {}
        dmap = {"F32": np.float32, "F16": np.float16, "BF16": None}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            fh.seek(base + s)
            raw = fh.read(e - s)
            if meta["dtype"] == "BF16":
                arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=dmap[meta["dtype"]]).astype(np.float32)
            out[k] = arr.reshape(meta["shape"]).astype(np.float64)
    return out


def lora_pairs(weights: dict) -> dict[str, tuple]:
    pairs = {}
    for k in weights:
        if ".lora_A." in k:
            mod = k.split(".lora_A.")[0]
            pairs[mod] = (weights[k], weights[k.replace(".lora_A.", ".lora_B.")])
    return pairs


def delta_w_stats(cur: dict, prev: dict | None, scale: float) -> dict:
    """LoRA ΔW = scale·B·A。用 r×r 迹恒等式计算 Frobenius 范数，避免展开大矩阵。"""
    import numpy as np
    tot_sq = 0.0
    diff_sq = 0.0
    raw_sq = 0.0
    for mod, (a, b) in cur.items():
        btb = b.T @ b
        aat = a @ a.T
        tot_sq += scale ** 2 * float(np.trace(btb @ aat))
        raw_sq += float((a ** 2).sum() + (b ** 2).sum())
        if prev is not None:
            a2, b2 = prev[mod]
            n1 = float(np.trace(btb @ aat))
            n2 = float(np.trace((b2.T @ b2) @ (a2 @ a2.T)))
            cross = float(np.trace((b.T @ b2) @ (a2 @ a.T)))
            diff_sq += scale ** 2 * max(n1 + n2 - 2 * cross, 0.0)
    return {"deltaW_fro": math.sqrt(tot_sq), "lora_param_l2": math.sqrt(raw_sq),
            "deltaW_change_fro": math.sqrt(diff_sq) if prev is not None else None}


# ---------------------------------------------------------------- GRPO：事件解析
def device_of(resume_path: str | None, route: str) -> str:
    if resume_path is None or resume_path.startswith("/home/sulabuser"):
        return "sulab_RTX4090D"
    if resume_path.startswith("/root/autodl-tmp/direct-grpo-resume"):
        return "RTX-4_AutoDL_RTXPRO6000"
    if resume_path.startswith("/home/ma-user"):
        return "Ascend_910B4"
    return "unknown"


def parse_route(path: Path, route: str) -> dict:
    events = read_jsonl(path)
    sessions, records = [], []
    sess = None
    for line_no, ev in enumerate(events, start=1):
        kind = ev["event"]
        if kind in ("start", "resume"):
            rp = ev.get("resume_from_checkpoint")
            m = re.search(r"checkpoint-(\d+)$", rp or "")
            sess = {"session": len(sessions), "line": line_no, "kind": kind, "timestamp": ev["timestamp"],
                    "resume_from_step": int(m.group(1)) if m else 0, "resume_path": rp,
                    "device_segment": device_of(rp, route), "git_commit": ev.get("git_commit"),
                    "git_dirty": ev.get("git_dirty"), "torch": ev.get("dependencies", {}).get("torch"),
                    "save_steps_changed": ev.get("save_steps_changed"),
                    "path_changes": sorted((ev.get("path_changes") or {}).keys()),
                    "rollouts_logged": 0, "updates_logged": 0}
            sessions.append(sess)
            continue
        if kind == "rollout":
            step = ev["update_index"] + 1
            sess["rollouts_logged"] += 1
        elif kind == "update":
            step = ev["step"]
            sess["updates_logged"] += 1
        elif kind == "trl":
            step = ev["step"]
            if "train_runtime" in ev:
                kind = "trl_summary"
        else:
            step = None
        records.append({"line": line_no, "kind": kind, "step": step, "session": sess["session"], "ev": ev})
    # 有效判定：resume 从 checkpoint-c 恢复时，此前记录的 step>c 全部作废；最终每步取最后一条。
    status = {}
    for rec in records:
        status[rec["line"]] = "pending"
    for s in sessions[1:]:
        for rec in records:
            if rec["line"] < s["line"] and status[rec["line"]] == "pending" and rec["step"] is not None \
                    and rec["step"] > s["resume_from_step"]:
                status[rec["line"]] = "superseded_by_resume"
    by_step = defaultdict(lambda: defaultdict(list))
    for rec in records:
        if status[rec["line"]] == "pending" and rec["kind"] in ("rollout", "update", "trl"):
            by_step[rec["step"]][rec["kind"]].append(rec)
    effective = {}
    for step, kinds in by_step.items():
        for kind, lst in kinds.items():
            if len(lst) != 1:
                raise ValueError(f"{route} step {step} {kind} 有 {len(lst)} 条未作废记录")
            status[lst[0]["line"]] = "effective"
        if set(kinds) != {"rollout", "update", "trl"}:
            for kind, lst in kinds.items():
                status[lst[0]["line"]] = "rollout_not_consumed" if kind == "rollout" else "orphan"
            continue
        effective[step] = {k: v[0] for k, v in kinds.items()}
    for rec in records:
        if rec["kind"] == "trl_summary":
            status[rec["line"]] = "train_summary"
    # 作废 rollout 若同会话没有对应 update，标为“未被消费”
    for rec in records:
        if status[rec["line"]] == "superseded_by_resume" and rec["kind"] == "rollout":
            has_update = any(r["kind"] == "update" and r["step"] == rec["step"] and r["session"] == rec["session"]
                             for r in records)
            if not has_update:
                status[rec["line"]] = "rollout_not_consumed"
    return {"route": route, "events": events, "sessions": sessions, "records": records,
            "status": status, "effective": effective}


def group_info(ev: dict) -> list[dict]:
    tids, sidx = ev["task_ids"], ev["schedule_indices"]
    groups = []
    for start in range(0, len(tids), G):
        groups.append({"schedule_index": sidx[start], "task_id": tids[start],
                       "size": len(tids[start:start + G]),
                       "homogeneous": len(set(tids[start:start + G])) == 1 and len(set(sidx[start:start + G])) == 1})
    return groups


def binary_consistent(mean: float, std: float, n: int) -> bool:
    k = round(mean * n)
    if abs(k - mean * n) > 1e-6:
        return False
    exp = math.sqrt(k * (n - k) / (n * (n - 1))) if 0 < k < n else 0.0
    return abs(exp - std) < 1e-6


def solve_group_multiset(successes: int, zero_groups: int, mean_group_std: float) -> list[tuple]:
    """在二元奖励假设下，由 (总成功数, 零方差组数, 组内样本标准差均值) 反解 8 组成功数的多重集。"""
    std_k = [math.sqrt(k * (G - k) / (G * (G - 1))) for k in range(G + 1)]
    sols = []
    for combo in itertools.combinations_with_replacement(range(G + 1), K):
        if sum(combo) != successes:
            continue
        if sum(1 for k in combo if k in (0, G)) != zero_groups:
            continue
        if abs(sum(std_k[k] for k in combo) / K - mean_group_std) > 1e-9:
            continue
        sols.append(combo)
    return sols


def close(a, b, tol=1e-6) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def stage_grpo(recv: Path, out: Path) -> dict:
    P = {k: recv / v for k, v in LAYOUT.items()}
    summary: dict[str, Any] = {}

    # 1) 追加式 metrics 的字节前缀链
    chain = ["direct_sulab_metrics", "direct_rtx4_metrics", "direct_ascend_attempt1_metrics", "direct_final_metrics"]
    blobs = {k: P[k].read_bytes() for k in chain}
    prefix_rows = []
    for a, b in zip(chain, chain[1:]):
        prefix_rows.append({"shorter": a, "longer": b, "shorter_lines": blobs[a].count(b"\n"),
                            "longer_lines": blobs[b].count(b"\n"), "shorter_bytes": len(blobs[a]),
                            "longer_bytes": len(blobs[b]), "is_byte_prefix": blobs[b].startswith(blobs[a])})
    rtx_hashes = dict(line.split()[::-1] for line in P["direct_rtx4_hashes"].read_text().splitlines() if line.strip())
    summary["metrics_prefix_chain"] = prefix_rows
    summary["rtx4_metrics_sha256_matches_rtx_run_sha256"] = (
        sha256_file(P["direct_rtx4_metrics"]) == rtx_hashes.get("metrics.jsonl"))
    summary["direct_sulab_metrics_sha256"] = sha256_file(P["direct_sulab_metrics"])
    summary["direct_final_metrics_sha256"] = sha256_file(P["direct_final_metrics"])
    summary["sftinit_metrics_sha256"] = sha256_file(P["sftinit_metrics"])

    # 2) 调度：schedule.json 与由 TRAIN 清单 seed=1 重算的调度
    schedule = json.loads(P["schedule"].read_text())
    from training.runtime import json_hash  # 仓库同一哈希口径
    sched_check = {"schedule_json_len": len(schedule), "schedule_json_hash": json_hash(schedule),
                   "matches_manifest_task_schedule_sha256": json_hash(schedule) == EXPECTED_SCHEDULE_SHA,
                   "unique_tasks_in_400": len(set(schedule))}
    try:
        from training.eval import load_task_ids
        tasks = load_task_ids(P["train_manifest"], scenario="single_persona", split="train")
        rng_src = "training.eval.load_task_ids"
    except Exception as exc:  # 本机无依赖时退化为按清单顺序读取 task_id
        manifest = json.loads(P["train_manifest"].read_text())
        rows = manifest["tasks"] if isinstance(manifest, dict) and "tasks" in manifest else manifest
        tasks = [str(r["task_id"]) for r in rows]
        rng_src = f"fallback ({type(exc).__name__})"
    import random
    rng, rebuilt = random.Random(1), []
    while len(rebuilt) < G * MAX_STEPS:
        epoch = list(tasks)
        rng.shuffle(epoch)
        rebuilt.extend(epoch)
    rebuilt = rebuilt[:G * MAX_STEPS]
    sched_check.update({"train_manifest_sha256": sha256_file(P["train_manifest"]), "train_task_count": len(tasks),
                        "task_loader": rng_src, "recomputed_equals_schedule_json": rebuilt == schedule,
                        "recomputed_hash": json_hash(rebuilt)})
    summary["schedule"] = sched_check

    # 3) 解析两条路线
    routes = {"direct": parse_route(P["direct_final_metrics"], "direct"),
              "sft_init": parse_route(P["sftinit_metrics"], "sft_init")}
    manifests = {"direct": json.loads(P["direct_final_manifest"].read_text()),
                 "sft_init": json.loads((P["sftinit_run"] / "run_manifest.json").read_text())}
    final_states = {
        "direct": json.loads((P["direct_ckpt50"] / "trainer_state.json").read_text()),
        "sft_init": json.loads((P["sftinit_run"] / "checkpoints/checkpoint-50/trainer_state.json").read_text()),
    }

    step_rows, group_rows, attempt_rows, session_rows, multiset_rows = [], [], [], [], []
    for route, R in routes.items():
        sess_dev = {s["session"]: s["device_segment"] for s in R["sessions"]}
        for s in R["sessions"]:
            session_rows.append({"route": route, **{k: v for k, v in s.items() if k != "resume_path"},
                                 "resume_checkpoint": (s["resume_path"] or "").rsplit("/", 1)[-1]})
        for rec in R["records"]:
            ev = rec["ev"]
            row = {"route": route, "line": rec["line"], "event": rec["kind"], "step": rec["step"],
                   "session": rec["session"], "device_segment": sess_dev[rec["session"]],
                   "status": R["status"][rec["line"]]}
            if rec["kind"] == "rollout":
                row.update({"reward_mean": ev["reward_mean"], "zero_variance_group_fraction": ev["zero_variance_group_fraction"],
                            "schedule_index_min": min(ev["schedule_indices"]), "schedule_index_max": max(ev["schedule_indices"]),
                            "rollout_wall_s": ev["rollout_wall_s"], "n_trajectories": len(ev["task_ids"])})
            elif rec["kind"] == "trl":
                row.update({"loss": ev.get("loss"), "grad_norm": ev.get("grad_norm"), "learning_rate": ev.get("learning_rate"),
                            "reward_mean": ev.get("reward")})
            elif rec["kind"] == "update":
                row.update({"update_wall_s": ev.get("update_wall_s")})
            attempt_rows.append(row)

        log_hist = {h["step"]: h for h in final_states[route]["log_history"] if "loss" in h}
        for step in range(1, MAX_STEPS + 1):
            eff = R["effective"].get(step)
            if eff is None:
                step_rows.append({"route": route, "step": step, "present": False})
                continue
            ro, up, tr = eff["rollout"]["ev"], eff["update"]["ev"], eff["trl"]["ev"]
            groups = group_info(ro)
            exp_idx = list(range(G * (step - 1), G * step))
            idx_ok = [g["schedule_index"] for g in groups] == exp_idx and all(g["homogeneous"] for g in groups)
            tid_ok = [g["task_id"] for g in groups] == schedule[G * (step - 1):G * step]
            n = len(ro["task_ids"])
            succ = round(ro["reward_mean"] * n)
            zero_groups = round(ro["zero_variance_group_fraction"] * len(groups))
            is_bin = binary_consistent(ro["reward_mean"], ro["reward_std"], n) and close(ro["reward_mean"], ro["r_strict"])
            sols = solve_group_multiset(succ, zero_groups, ro["group_reward_std"]) if is_bin else []
            lh = log_hist.get(step, {})
            ts_match = all(close(tr.get(k), lh.get(k)) for k in ("loss", "grad_norm", "learning_rate", "num_tokens", "reward",
                                                                 "frac_reward_zero_std", "completions/mean_length"))
            n_logged = sum(1 for rec in R["records"] if rec["kind"] == "update" and rec["step"] == step)
            n_roll_logged = sum(1 for rec in R["records"] if rec["kind"] == "rollout" and rec["step"] == step)
            row = {"route": route, "step": step, "present": True,
                   "device_segment": sess_dev[eff["update"]["session"]], "session": eff["update"]["session"],
                   "metrics_line_rollout": eff["rollout"]["line"], "metrics_line_update": eff["update"]["line"],
                   "metrics_line_trl": eff["trl"]["line"],
                   "rollout_and_update_same_session": eff["rollout"]["session"] == eff["update"]["session"] == eff["trl"]["session"],
                   "n_update_logs_for_step": n_logged, "n_rollout_logs_for_step": n_roll_logged,
                   "n_groups": len(groups), "group_sizes": sorted(set(g["size"] for g in groups)),
                   "n_trajectories": n, "schedule_index_min": min(ro["schedule_indices"]),
                   "schedule_index_max": max(ro["schedule_indices"]), "schedule_indices_contiguous": idx_ok,
                   "task_ids_match_schedule": tid_ok, "task_ids": ";".join(g["task_id"] for g in groups),
                   **{k: ro.get(k) for k in ROLLOUT_KEYS},
                   "binary_reward_consistent": is_bin, "successes": round(ro["r_succ"] * n),
                   "zero_var_fraction_matches_trl": close(ro["zero_variance_group_fraction"], tr.get("frac_reward_zero_std")),
                   "zero_variance_groups": zero_groups,
                   "inferred_group_multisets": len(sols) if is_bin else None,
                   "inferred_all_fail_groups": (sols[0].count(0) if len(sols) == 1 else None),
                   "inferred_all_success_groups": (sols[0].count(G) if len(sols) == 1 else None),
                   "inferred_mixed_groups": (sum(1 for k in sols[0] if 0 < k < G) if len(sols) == 1 else None),
                   **{k: up.get(k) for k in UPDATE_KEYS},
                   **{("trl_" + k.replace("/", "_")): tr.get(k) for k in TRL_KEYS},
                   "lr_expected": expected_lr(step), "lr_matches_linear_schedule": close(tr.get("learning_rate"), expected_lr(step), 1e-9),
                   "trainer_state_log_matches": ts_match}
            step_rows.append(row)
            for gi, g in enumerate(groups):
                group_rows.append({"route": route, "step": step, "group_slot": gi, "schedule_index": g["schedule_index"],
                                   "task_id": g["task_id"], "G": g["size"], "homogeneous": g["homogeneous"],
                                   "device_segment": row["device_segment"],
                                   "per_group_reward": "NOT_RECORDED", "per_trajectory_rewards": "NOT_RECORDED"})
            for si, sol in enumerate(sols):
                multiset_rows.append({"route": route, "step": step, "solution": si, "n_solutions": len(sols),
                                      "success_counts_sorted": list(sol), "all_fail": sol.count(0),
                                      "all_success": sol.count(G), "mixed": sum(1 for k in sol if 0 < k < G)})

        # trainer_state 结构
        fs = final_states[route]
        summary[f"{route}_trainer_state"] = {"global_step": fs["global_step"], "max_steps": fs["max_steps"],
                                             "save_steps": fs["save_steps"], "epoch": fs["epoch"],
                                             "num_input_tokens_seen": fs.get("num_input_tokens_seen"),
                                             "log_history_loss_entries": len(log_hist)}
        summary[f"{route}_manifest"] = {
            "git_commit_at_start": manifests[route]["git_commit"],
            "config_sha256": manifests[route]["identity"]["inputs"]["config_sha256"],
            "task_schedule_sha256": manifests[route]["identity"]["inputs"]["task_schedule_sha256"],
            "train_task_manifest_sha256": manifests[route]["identity"]["inputs"]["train_task_manifest_sha256"],
            "lineage": manifests[route]["identity"]["inputs"]["lineage"]}

    # 重复尝试对照：作废记录与最终有效记录的数值是否相同（判断续训后 rollout 是否可逐值复现）
    dup_rows = []
    for route, R in routes.items():
        for rec in R["records"]:
            st = R["status"][rec["line"]]
            if rec["kind"] == "rollout" and st in ("superseded_by_resume", "rollout_not_consumed"):
                eff = R["effective"].get(rec["step"])
                e = eff["rollout"]["ev"] if eff else {}
                dup_rows.append({"route": route, "step": rec["step"], "line": rec["line"], "status": st,
                                 "device_segment": next(s["device_segment"] for s in R["sessions"] if s["session"] == rec["session"]),
                                 "same_task_ids_as_effective": rec["ev"]["task_ids"] == e.get("task_ids"),
                                 "reward_mean": rec["ev"]["reward_mean"], "effective_reward_mean": e.get("reward_mean"),
                                 "generated_tokens": rec["ev"]["generated_tokens"], "effective_generated_tokens": e.get("generated_tokens"),
                                 "identical_rollout_metrics": all(rec["ev"].get(k) == e.get(k) for k in
                                                                  ("reward_mean", "generated_tokens", "episode_steps", "invalid_rate")),
                                 "rollout_wall_s": rec["ev"]["rollout_wall_s"]})
            if rec["kind"] == "trl" and st == "superseded_by_resume":
                eff = R["effective"].get(rec["step"])
                e = eff["trl"]["ev"] if eff else {}
                dup_rows.append({"route": route, "step": rec["step"], "line": rec["line"], "status": st + "(trl)",
                                 "device_segment": next(s["device_segment"] for s in R["sessions"] if s["session"] == rec["session"]),
                                 "reward_mean": rec["ev"].get("reward"), "effective_reward_mean": e.get("reward"),
                                 "grad_norm": rec["ev"].get("grad_norm"), "effective_grad_norm": e.get("grad_norm"),
                                 "learning_rate": rec["ev"].get("learning_rate"), "effective_learning_rate": e.get("learning_rate")})

    # 两路线逐步配对
    pair_rows = []
    by = {(r["route"], r["step"]): r for r in step_rows if r.get("present")}
    for step in range(1, MAX_STEPS + 1):
        d, s = by.get(("direct", step)), by.get(("sft_init", step))
        if not d or not s:
            continue
        pair_rows.append({"step": step, "same_task_ids": d["task_ids"] == s["task_ids"],
                          "same_schedule_indices": (d["schedule_index_min"], d["schedule_index_max"]) == (s["schedule_index_min"], s["schedule_index_max"]),
                          "direct_device": d["device_segment"], "sft_init_device": s["device_segment"],
                          **{f"direct_{k}": d[k] for k in ("reward_mean", "r_succ", "r_loose", "zero_variance_group_fraction", "group_reward_std", "reward_std", "grad_norm" if False else "trl_grad_norm", "episode_steps", "invalid_rate", "trl_completions_mean_length")},
                          **{f"sft_init_{k}": s[k] for k in ("reward_mean", "r_succ", "r_loose", "zero_variance_group_fraction", "group_reward_std", "reward_std", "trl_grad_norm", "episode_steps", "invalid_rate", "trl_completions_mean_length")},
                          "diff_reward_mean_sft_minus_direct": s["reward_mean"] - d["reward_mean"],
                          "diff_successes_sft_minus_direct": s["successes"] - d["successes"]})

    write_csv(out / "grpo_steps.csv", step_rows)
    write_csv(out / "grpo_groups.csv", group_rows)
    write_csv(out / "grpo_group_success_multisets_inferred.csv", multiset_rows)
    write_csv(out / "grpo_log_events.csv", attempt_rows)
    write_csv(out / "grpo_sessions.csv", session_rows)
    write_csv(out / "grpo_repeated_attempts.csv", dup_rows)
    write_csv(out / "grpo_paired_steps.csv", pair_rows)
    write_csv(out / "metrics_prefix_chain.csv", prefix_rows)

    # 汇总
    def agg(route, lo, hi):
        rows = [r for r in step_rows if r["route"] == route and r.get("present") and lo <= r["step"] <= hi]
        if not rows:
            return {}
        res = {"steps": len(rows)}
        for k in ("reward_mean", "r_succ", "r_loose", "zero_variance_group_fraction", "group_reward_std", "trl_grad_norm",
                  "episode_steps", "invalid_rate", "context_limit_rate", "trl_completions_mean_length", "rollout_wall_s",
                  "update_wall_s", "trl_step_time"):
            vals = [r[k] for r in rows if r.get(k) is not None]
            res[k] = statistics.mean(vals) if vals else None
        res["successes_total"] = sum(r["successes"] or 0 for r in rows)
        res["trajectories_total"] = sum(r["n_trajectories"] for r in rows)
        res["zero_variance_groups_total"] = sum(r["zero_variance_groups"] for r in rows)
        res["groups_total"] = sum(r["n_groups"] for r in rows)
        ia = [r["inferred_all_fail_groups"] for r in rows]
        if all(v is not None for v in ia):
            res["inferred_all_fail_groups_total"] = sum(ia)
            res["inferred_all_success_groups_total"] = sum(r["inferred_all_success_groups"] for r in rows)
        return res

    for route in routes:
        rs = [r for r in step_rows if r["route"] == route and r.get("present")]
        summary[f"{route}_steps"] = {
            "effective_steps": len(rs), "steps_missing": [r["step"] for r in step_rows if r["route"] == route and not r.get("present")],
            "all_schedule_contiguous": all(r["schedule_indices_contiguous"] for r in rs),
            "all_task_ids_match_schedule": all(r["task_ids_match_schedule"] for r in rs),
            "all_lr_match_linear": all(r["lr_matches_linear_schedule"] for r in rs),
            "all_trainer_state_match": all(r["trainer_state_log_matches"] for r in rs),
            "binary_reward_steps": sum(1 for r in rs if r["binary_reward_consistent"]),
            "all_zero_var_fraction_matches_trl": all(r["zero_var_fraction_matches_trl"] for r in rs),
            "steps_with_unique_multiset": sum(1 for r in rs if r["inferred_group_multisets"] == 1),
            "device_segments": dict(Counter(r["device_segment"] for r in rs)),
            "log_lines": len(routes[route]["events"]),
            "event_status_counts": dict(Counter(f"{rec['kind']}:{routes[route]['status'][rec['line']]}" for rec in routes[route]["records"])),
            "sessions": len(routes[route]["sessions"]),
            "agg_all": agg(route, 1, 50), "agg_1_10": agg(route, 1, 10), "agg_41_50": agg(route, 41, 50),
            "agg_1_25": agg(route, 1, 25), "agg_26_50": agg(route, 26, 50),
            "agg_by_decile": {f"{lo}-{lo + 9}": agg(route, lo, lo + 9) for lo in (1, 11, 21, 31, 41)},
        }
        # 线性趋势（OLS 斜率，按步）
        xs = [r["step"] for r in rs]
        for k in ("reward_mean", "zero_variance_group_fraction", "r_loose"):
            ys = [r[k] for r in rs]
            mx, my = statistics.mean(xs), statistics.mean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
            resid = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
            se = math.sqrt(sum(e * e for e in resid) / (len(xs) - 2) / sxx)
            summary[f"{route}_steps"][f"ols_slope_{k}_per_step"] = {"slope": slope, "se": se,
                                                                    "slope_x49": slope * 49}
    # 设备段吞吐/显存与“未被消费”的计算量
    seg_rows = []
    for route in routes:
        for seg in dict.fromkeys(r["device_segment"] for r in step_rows if r["route"] == route and r.get("present")):
            rs = [r for r in step_rows if r["route"] == route and r.get("present") and r["device_segment"] == seg]

            def mean_of(k):
                vals = [r[k] for r in rs if r.get(k) not in (None, "")]
                return statistics.mean(vals) if vals else None

            def max_of(k):
                vals = [r[k] for r in rs if r.get(k) not in (None, "")]
                return max(vals) if vals else None
            seg_rows.append({"route": route, "device_segment": seg, "steps": f"{rs[0]['step']}-{rs[-1]['step']}",
                             "n_steps": len(rs), "mean_rollout_wall_s": mean_of("rollout_wall_s"),
                             "mean_generation_wall_s": mean_of("generation_wall_s"),
                             "mean_environment_wait_s": mean_of("environment_wait_s"),
                             "mean_update_wall_s": mean_of("update_wall_s"), "mean_trl_step_time_s": mean_of("trl_step_time"),
                             "sum_trl_step_time_h": sum(r["trl_step_time"] for r in rs) / 3600,
                             "mean_generated_tokens_per_s": mean_of("generated_tokens_per_second"),
                             "mean_trajectories_per_hour": mean_of("trajectories_per_hour"),
                             "max_gpu_peak_allocated_GiB": (max_of("gpu_peak_allocated_bytes") or 0) / 2 ** 30,
                             "max_npu_peak_allocated_GiB": (max_of("npu_peak_allocated_bytes") or 0) / 2 ** 30,
                             "max_peak_vram_GiB": (max_of("peak_vram_bytes") or 0) / 2 ** 30,
                             "mean_reward": mean_of("reward_mean")})
    for route, R in routes.items():
        lost = [rec for rec in R["records"] if rec["kind"] == "rollout" and R["status"][rec["line"]] != "effective"]
        lost_up = [rec for rec in R["records"] if rec["kind"] == "update" and R["status"][rec["line"]] != "effective"]
        summary[f"{route}_non_effective_compute"] = {
            "logged_rollouts_not_in_lineage": len(lost), "their_trajectories": sum(len(r["ev"]["task_ids"]) for r in lost),
            "their_rollout_wall_h": sum(r["ev"]["rollout_wall_s"] for r in lost) / 3600,
            "logged_updates_not_in_lineage": len(lost_up),
            "their_update_wall_h": sum(r["ev"]["update_wall_s"] for r in lost_up) / 3600,
            "effective_trajectories": G * K * len(R["effective"]),
            "note": "中断时尚未写盘的部分 rollout 不在 metrics 中，无法计数"}
    write_csv(out / "grpo_device_segments.csv", seg_rows)

    # 配对汇总
    diffs =[p["diff_reward_mean_sft_minus_direct"] for p in pair_rows]
    summary["paired"] = {"steps": len(pair_rows), "all_same_tasks": all(p["same_task_ids"] for p in pair_rows),
                         "mean_diff_reward_sft_minus_direct": statistics.mean(diffs),
                         "sd_diff": statistics.stdev(diffs),
                         "steps_sft_higher": sum(d > 0 for d in diffs), "steps_equal": sum(d == 0 for d in diffs),
                         "steps_direct_higher": sum(d < 0 for d in diffs)}
    # 符号检验（双侧，精确二项）
    n_nz = summary["paired"]["steps_sft_higher"] + summary["paired"]["steps_direct_higher"]
    kmin = min(summary["paired"]["steps_sft_higher"], summary["paired"]["steps_direct_higher"])
    p = sum(math.comb(n_nz, i) for i in range(0, kmin + 1)) / 2 ** n_nz * 2
    summary["paired"]["sign_test_two_sided_p"] = min(1.0, p)
    write_json(out / "summary_grpo.json", summary)
    return summary


# ---------------------------------------------------------------- 检查点审计
def stage_ckpt(recv: Path, out: Path) -> dict:
    import numpy as np  # noqa: F401  （safetensors 解析需要）
    P = {k: recv / v for k, v in LAYOUT.items()}
    rows = []
    ckpts = []
    for d in sorted((P["direct_sulab_run"] / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
        ckpts.append(("direct", int(d.name.split("-")[1]), "t014-grpo-fulltest-handoff-v1", d))
    ckpts.append(("direct", 14, "t005-t014-fixed128-v1(copy)", P["direct_ckpt14_t005"]))
    ckpts.append(("direct", 44, "phase1-final-audit-handoff-v1", P["direct_ckpt44"]))
    ckpts.append(("direct", 50, "phase1-final-audit-handoff-v1", P["direct_ckpt50"]))
    ckpts.append(("direct", 10 ** 6, "phase1-final-audit-handoff-v1(final)", P["direct_final"]))
    for d in sorted((P["sftinit_run"] / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
        ckpts.append(("sft_init", int(d.name.split("-")[1]), "t014-grpo-fulltest-handoff-v1", d))
    ckpts.append(("sft_init", 26, "t005-t014-fixed128-v1(copy)", P["sftinit_ckpt26_t005"]))
    ckpts.append(("sft_init", 10 ** 6, "t014-grpo-fulltest-handoff-v1(final)", P["sftinit_run"] / "checkpoints/final"))
    final_logs = {
        "direct": {h["step"]: h for h in json.loads((P["direct_ckpt50"] / "trainer_state.json").read_text())["log_history"] if "loss" in h},
        "sft_init": {h["step"]: h for h in json.loads((P["sftinit_run"] / "checkpoints/checkpoint-50/trainer_state.json").read_text())["log_history"] if "loss" in h},
    }
    rtx_hashes = dict(line.split()[::-1] for line in P["direct_rtx4_hashes"].read_text().splitlines() if line.strip())
    for route, step, source, d in ckpts:
        row = {"route": route, "checkpoint": "final" if step == 10 ** 6 else step, "source": source, "path": str(d.relative_to(recv))}
        files = {p.name for p in d.iterdir() if p.is_file()}
        for f in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin"):
            row[f"has_{f.split('.')[0]}"] = f in files
        if "adapter_model.safetensors" in files:
            row["adapter_sha256"] = sha256_file(d / "adapter_model.safetensors")
        if "trainer_state.json" in files:
            ts = json.loads((d / "trainer_state.json").read_text())
            row.update({"ts_global_step": ts["global_step"], "ts_save_steps": ts["save_steps"],
                        "ts_num_input_tokens_seen": ts.get("num_input_tokens_seen")})
            lh = [h for h in ts["log_history"] if "loss" in h]
            row["ts_log_entries"] = len(lh)
            row["ts_log_consistent_with_final_lineage"] = all(
                all(close(h.get(k), final_logs[route].get(h["step"], {}).get(k)) for k in ("loss", "grad_norm", "learning_rate", "reward", "num_tokens"))
                for h in lh)
        if "scheduler.pt" in files:
            obj, _, _ = torch_load_struct(d / "scheduler.pt")
            row.update({"sched_last_epoch": obj.get("last_epoch"), "sched_step_count": obj.get("_step_count"),
                        "sched_last_lr": obj.get("_last_lr")})
        if "optimizer.pt" in files:
            obj, read, rebuilders = torch_load_struct(d / "optimizer.pt")
            steps = Counter()
            for st in obj["state"].values():
                v = read(st["step"]) if isinstance(st.get("step"), _TRef) else None
                steps[v[0] if v else None] += 1
            row.update({"opt_param_states": len(obj["state"]), "opt_step_values": dict(steps),
                        "opt_group_lr": [g["lr"] for g in obj["param_groups"]],
                        "opt_group_sizes": [len(g["params"]) for g in obj["param_groups"]],
                        "opt_tensor_rebuilders": sorted(rebuilders)})
        if "rng_state.pth" in files:
            obj, _, _ = torch_load_struct(d / "rng_state.pth")
            row["rng_keys"] = sorted(obj.keys()) if isinstance(obj, dict) else str(type(obj))
        if route == "direct" and step == 44 and source.startswith("phase1"):
            mism = [f for f in files if f"checkpoints/checkpoint-44/{f}" in rtx_hashes
                    and sha256_file(d / f) != rtx_hashes[f"checkpoints/checkpoint-44/{f}"]]
            row["ckpt44_files_vs_rtx_run_sha256"] = f"{len(files) - len(mism)}/{len(files)} match; mismatched={mism}"
        rows.append(row)
    write_csv(out / "grpo_checkpoints.csv", rows)

    # LoRA ΔW 轨迹（参数确实更新的证据；不代表能力提升）
    import numpy as np
    cfg = json.loads((P["direct_ckpt50"] / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    drift_rows = []
    sft_init_adapter = lora_pairs(load_safetensors(recv / LAYOUT["sft_full"] / "run/checkpoints/final/adapter_model.safetensors"))
    sft_sha = sha256_file(recv / LAYOUT["sft_full"] / "run/checkpoints/final/adapter_model.safetensors")
    for route in ("direct", "sft_init"):
        seq = sorted({(r["checkpoint"], r["path"]) for r in rows if r["route"] == route and r.get("has_adapter_model")
                      and r["checkpoint"] != "final" and "(copy)" not in r["source"]}, key=lambda x: x[0])
        prev = None
        prev_step = 0
        ref = sft_init_adapter if route == "sft_init" else None
        if route == "sft_init":
            prev = sft_init_adapter
        for step, rel in seq:
            cur = lora_pairs(load_safetensors(recv / rel / "adapter_model.safetensors"))
            st = delta_w_stats(cur, prev, scale)
            vs_init = delta_w_stats(cur, ref, scale)["deltaW_change_fro"] if ref is not None else st["deltaW_fro"]
            drift_rows.append({"route": route, "checkpoint": step, "prev_checkpoint": prev_step,
                               "deltaW_fro_total": st["deltaW_fro"], "lora_param_l2": st["lora_param_l2"],
                               "deltaW_change_vs_prev_fro": st["deltaW_change_fro"],
                               "deltaW_change_vs_prev_per_step": (st["deltaW_change_fro"] / (step - prev_step)) if st["deltaW_change_fro"] is not None else None,
                               "deltaW_change_vs_init_fro": vs_init})
            prev, prev_step = cur, step
    write_csv(out / "grpo_lora_drift.csv", drift_rows)
    res = {"n_checkpoint_rows": len(rows), "sft_e1_final_adapter_sha256": sft_sha,
           "direct_final_eq_ckpt50": next(r["adapter_sha256"] for r in rows if r["route"] == "direct" and r["checkpoint"] == "final")
           == next(r["adapter_sha256"] for r in rows if r["route"] == "direct" and r["checkpoint"] == 50),
           "direct_final_adapter_sha256": next(r["adapter_sha256"] for r in rows if r["route"] == "direct" and r["checkpoint"] == "final"),
           "direct_final_matches_handoff_sha": next(r["adapter_sha256"] for r in rows if r["route"] == "direct" and r["checkpoint"] == "final") == EXPECTED_ADAPTER_SHA_DIRECT,
           "sft_init_final_eq_ckpt50": next(r["adapter_sha256"] for r in rows if r["route"] == "sft_init" and r["checkpoint"] == "final")
           == next(r["adapter_sha256"] for r in rows if r["route"] == "sft_init" and r["checkpoint"] == 50),
           "copies_identical": {f"{r['route']}-{r['checkpoint']}": r["adapter_sha256"] == next(
               x["adapter_sha256"] for x in rows if x["route"] == r["route"] and x["checkpoint"] == r["checkpoint"] and "(copy)" not in x["source"])
               for r in rows if "(copy)" in r["source"]},
           "sft_run_manifest_sha256": sha256_file(recv / LAYOUT["sft_full"] / "run/run_manifest.json")}
    write_json(out / "summary_ckpt.json", res)
    return res


# ---------------------------------------------------------------- SFT 三档
SFT_RUNS = [("E1_full_2659", "sft_full", 2659), ("SFT50_1330", "sft_frac050", 1330), ("SFT25_665", "sft_frac025", 665)]


def stage_sft(recv: Path, out: Path) -> dict:
    run_rows, curve_rows = [], []
    for label, key, n in SFT_RUNS:
        root = recv / LAYOUT[key]
        man = json.loads((root / "run/run_manifest.json").read_text())
        ev = read_jsonl(root / "run/metrics.jsonl")
        cfg = man["identity"]["config"]
        sft = cfg["sft"]
        contract = cfg["sft_runtime_contract"]
        logs = [e for e in ev if e["event"] == "sft" and "loss" in e]
        final = next(e for e in ev if e["event"] == "sft" and "train_runtime" in e)
        starts = [e for e in ev if e["event"] in ("start", "resume")]
        ck = sorted(p.name for p in (root / "run/checkpoints").iterdir() if p.is_dir())
        last_ck = max((p for p in (root / "run/checkpoints").glob("checkpoint-*")), key=lambda p: int(p.name.split("-")[1]))
        ts = json.loads((last_ck / "trainer_state.json").read_text())
        sched, _, _ = torch_load_struct(last_ck / "scheduler.pt")
        expected_updates = math.ceil(n / sft["effective_batch_size"]) * int(sft["num_train_epochs"])
        tail = n % sft["effective_batch_size"]
        device = ("AutoDL_RTXPRO6000_96GB" if cfg["output_dir"].startswith("/root/autodl-tmp")
                  else "sulab_RTX4090D_48GB" if cfg["output_dir"].startswith("/home/sulabuser") else "unknown")
        run_rows.append({
            "run": label, "run_dir": root.name, "selected_count": man["identity"]["inputs"]["selected_count"],
            "contract_eligible_count": contract["eligible_count"], "subset_fraction": contract.get("subset_fraction", 1.0),
            "selection_manifest_sha256": man["identity"]["inputs"]["selection_manifest_sha256"],
            "selected_content_sha256": man["identity"]["inputs"]["selected_content_sha256"],
            "epochs": sft["num_train_epochs"], "learning_rate": sft["learning_rate"], "effective_batch": sft["effective_batch_size"],
            "grad_accum": sft["gradient_accumulation_steps"], "max_length": sft["max_length"],
            "lora": f"r{sft['lora_r']}/a{sft['lora_alpha']}/{'+'.join(sft['target_modules'])}/drop{sft['lora_dropout']}",
            "seed": cfg["seed"], "logging_steps": sft["logging_steps"], "save_steps": sft["save_steps"],
            "expected_updates_ceil": expected_updates, "contract_formal_total_updates": contract["formal_total_updates"],
            "recorded_final_step": final["step"], "trainer_state_global_step": ts["global_step"],
            "scheduler_last_epoch": sched.get("last_epoch"), "final_epoch": final["epoch"],
            "last_microbatch_per_epoch_examples": tail if tail else sft["effective_batch_size"],
            "lr_horizon_matches_own_updates": close(logs[0]["learning_rate"], sft["learning_rate"] * (final["step"] - (logs[0]["step"] - 1)) / final["step"], 1e-9),
            "train_runtime_s": final["train_runtime"], "train_runtime_h": final["train_runtime"] / 3600,
            "sec_per_update": final["train_runtime"] / final["step"],
            "train_loss_mean_all_steps": final["train_loss"], "first_logged_loss": logs[0]["loss"], "last_logged_loss": logs[-1]["loss"],
            "min_logged_loss": min(e["loss"] for e in logs), "n_logged_points": len(logs),
            "trl_num_tokens_total": final["num_tokens"], "trl_num_tokens_per_epoch": final["num_tokens"] / sft["num_train_epochs"],
            "ts_num_input_tokens_seen": ts.get("num_input_tokens_seen"),
            "final_mean_token_accuracy": final.get("mean_token_accuracy"), "final_entropy": final.get("entropy"),
            "total_flos": final.get("total_flos"), "device_inferred_from_output_dir": device,
            "git_commit": man["git_commit"], "git_dirty": man["git_dirty"], "torch": man["dependencies"]["torch"],
            "start_timestamp": starts[0]["timestamp"], "n_start_or_resume": len(starts),
            "checkpoints": ck})
        for e in logs:
            curve_rows.append({"run": label, "step": e["step"], "epoch": e["epoch"], "loss": e["loss"],
                               "grad_norm": e["grad_norm"], "learning_rate": e["learning_rate"],
                               "entropy": e.get("entropy"), "mean_token_accuracy": e.get("mean_token_accuracy"),
                               "num_tokens_cum": e["num_tokens"],
                               "updates_fraction": e["step"] / final["step"]})
    write_csv(out / "sft_runs.csv", run_rows)
    write_csv(out / "sft_loss_curves.csv", curve_rows)
    return {"runs": run_rows}


# ---------------------------------------------------------------- 监督 token 复算（需要 transformers）
def stage_tokens(recv: Path, out: Path) -> dict:
    from transformers import AutoTokenizer
    from training.sft_data import tokenize_with_assistant_mask
    tok_dir = recv / LAYOUT["sft_full"] / "run/checkpoints/final"
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    rows = {}
    with open(recv / LAYOUT["sft_frozen"] / "train.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            enc = tokenize_with_assistant_mask(tok, r["messages"], max_length=32768)
            rows[r["accepted_id"]] = (len(enc["input_ids"]), sum(1 for x in enc["labels"] if x != -100))
    sets = {"E1_full_2659": list(rows)}
    for label, key in (("SFT50_1330", "subset_frac050"), ("SFT25_665", "subset_frac025")):
        sets[label] = [a["accepted_id"] for a in json.loads((recv / LAYOUT[key]).read_text())["artifacts"]]
    res = []
    for label, ids in sets.items():
        inp = [rows[i][0] for i in ids]
        sup = [rows[i][1] for i in ids]
        res.append({"run": label, "examples": len(ids), "missing_in_frozen": sum(1 for i in ids if i not in rows),
                    "model_input_tokens_per_epoch": sum(inp), "supervised_tokens_per_epoch": sum(sup),
                    "supervised_tokens_4_epochs": 4 * sum(sup), "model_input_tokens_4_epochs": 4 * sum(inp),
                    "supervised_fraction": sum(sup) / sum(inp), "supervised_mean": statistics.mean(sup),
                    "supervised_p50": statistics.median(sup), "supervised_max": max(sup),
                    "input_mean": statistics.mean(inp), "input_max": max(inp),
                    "subset_nested_in_parent": (set(ids) <= set(sets["SFT50_1330"])) if label == "SFT25_665" else None})
    write_csv(out / "sft_supervised_tokens.csv", res)
    return {"tokens": res, "tokenizer_dir": str(tok_dir.relative_to(recv))}


# ---------------------------------------------------------------- 作图
def stage_plots(recv: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fam in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei"):
        try:
            from matplotlib import font_manager
            font_manager.findfont(fam, fallback_to_default=False)
            plt.rcParams["font.family"] = fam
            break
        except Exception:
            continue
    steps = list(csv.DictReader(open(out / "grpo_steps.csv", encoding="utf-8")))
    colors = {"direct": "#2a6fdb", "sft_init": "#d9822b"}
    names = {"direct": "Direct GRPO (base init)", "sft_init": "SFT-init GRPO"}
    seg_marker = {"sulab_RTX4090D": "o", "RTX-4_AutoDL_RTXPRO6000": "s", "Ascend_910B4": "^"}

    def series(route, key):
        rs = [r for r in steps if r["route"] == route and r["present"] == "True"]
        return [int(r["step"]) for r in rs], [float(r[key]) for r in rs], [r["device_segment"] for r in rs]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, key, title in ((axes[0, 0], "reward_mean", "rollout reward mean (strict, 64 traj/step)"),
                           (axes[0, 1], "zero_variance_group_fraction", "zero-advantage group fraction (8 groups/step)"),
                           (axes[1, 0], "trl_grad_norm", "grad_norm (pre-clip)"),
                           (axes[1, 1], "trl_completions_mean_length", "mean completion tokens / trajectory")):
        for route in ("direct", "sft_init"):
            x, y, seg = series(route, key)
            ax.plot(x, y, color=colors[route], lw=1, alpha=0.5)
            for s, mk in seg_marker.items():
                xs = [a for a, b in zip(x, seg) if b == s]
                ys = [a for a, b in zip(y, seg) if b == s]
                if xs:
                    ax.scatter(xs, ys, color=colors[route], marker=mk, s=14,
                               label=f"{names[route]} · {s}" if key == "reward_mean" else None)
            if len(y) >= 5:
                ma = [sum(y[max(0, i - 4):i + 1]) / len(y[max(0, i - 4):i + 1]) for i in range(len(y))]
                ax.plot(x, ma, color=colors[route], lw=2)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    for ax in axes[1]:
        ax.set_xlabel("optimizer update (effective step, trainer_state global_step)")
    fig.suptitle("Formal GRPO training telemetry, single_persona seed=1, G8/K8, 50 updates (TRAIN rollouts, not TEST eval); thick = 5-step moving avg", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_grpo_training_curves.png", dpi=120)
    plt.close(fig)

    pairs = list(csv.DictReader(open(out / "grpo_paired_steps.csv", encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(10, 3.5))
    x = [int(p["step"]) for p in pairs]
    d = [float(p["diff_reward_mean_sft_minus_direct"]) for p in pairs]
    ax.bar(x, d, color=["#d9822b" if v > 0 else "#2a6fdb" for v in d])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("step (same 8 scheduled tasks in both routes)")
    ax.set_ylabel("reward mean: SFT-init − Direct")
    ax.set_title("Paired per-step reward difference (n=64 trajectories per route per step; training rollouts)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_grpo_paired_diff.png", dpi=120)
    plt.close(fig)

    drift = list(csv.DictReader(open(out / "grpo_lora_drift.csv", encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for route in ("direct", "sft_init"):
        rs = [r for r in drift if r["route"] == route]
        ax.plot([int(r["checkpoint"]) for r in rs], [float(r["deltaW_change_vs_init_fro"]) for r in rs], "o-",
                color=colors[route], ms=3, label=f"{names[route]}: ||ΔW(step) − ΔW(init)||_F")
    ax.set_xlabel("checkpoint step")
    ax.set_ylabel("Frobenius norm (sum over LoRA modules)")
    ax.set_title("LoRA effective-weight drift from GRPO init (parameter change ≠ capability gain)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_grpo_lora_drift.png", dpi=120)
    plt.close(fig)

    curves = list(csv.DictReader(open(out / "sft_loss_curves.csv", encoding="utf-8")))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for run, c in (("SFT25_665", "#9bbbe0"), ("SFT50_1330", "#4a86c8"), ("E1_full_2659", "#123f7a")):
        rs = [r for r in curves if r["run"] == run]
        axes[0].plot([float(r["epoch"]) for r in rs], [float(r["loss"]) for r in rs], "o-", ms=3, color=c, label=run)
        axes[1].plot([int(r["step"]) for r in rs], [float(r["loss"]) for r in rs], "o-", ms=3, color=c, label=run)
    axes[0].set_xlabel("epoch")
    axes[1].set_xlabel("optimizer update")
    for ax in axes:
        ax.set_ylabel("train loss (assistant tokens, 10-step log window)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Formal SFT runs, 4 epochs, eff. batch 32 (training loss only; not held-out capability)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_sft_loss.png", dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recv", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--stages", default="grpo,ckpt,sft,tokens,plots")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    fn = {"grpo": stage_grpo, "ckpt": stage_ckpt, "sft": stage_sft, "tokens": stage_tokens, "plots": stage_plots}
    for s in stages:
        print(f"[stage] {s}", flush=True)
        res = fn[s](args.recv.resolve(), args.out)
        if isinstance(res, dict) and s in ("sft", "tokens"):
            write_json(args.out / f"summary_{s}.json", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
