#!/usr/bin/env python3
"""WP03 最终实验分析：从统一逐题长表（或运行目录）生成正式总表、配对比较、切片、行为对照、噪声基线、训练曲线与证据索引。

只读输入，不加载模型、不连接环境、不需要 GPU：

    uv run --no-project --with numpy --with matplotlib --with pandas \\
        python3 scripts/phase1_final/analysis.py \\
        --config scripts/phase1_final/analysis_runs.json \\
        --out experiments/results/phase1_final/analysis

口径：
- 指标取 episodes 原值（eval_audit 已用 src/training/eval.py::evaluation_summary 复算 548 项一致）。
- 置信区间：按题配对自助法 95%（10000 次、种子 0），下标生成与 scripts/full_test_report.py::bootstrap
  逐个相同（random.Random(seed).randrange），同一题数的所有模型、指标共用同一组下标；运行时自检两者一致。
- r_succ 另做精确 McNemar（复用 full_test_report.mcnemar）；主要比较族（family=primary）报告
  Bonferroni（族大小固定为登记的比较数，含待补比较）与 Holm（仅当族内全部可算时）。
- identity=formal 的实验必须完整覆盖，否则报错；partial 只进“同题子集（描述性）”表。
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from full_test_report import METRICS, bootstrap as ref_bootstrap, ci as ref_ci, mcnemar  # noqa: E402
from analysis.error_taxonomy import CATEGORIES, CATEGORY_LABELS_ZH, classify_episode  # noqa: E402

STATUS_ORDER = ["success", "terminal_unsuccessful", "invalid_action", "malformed_action", "max_steps", "context_limit"]
NAV_CLICKS = {"back to search", "next >", "< prev", "description", "features", "reviews", "buy now", "attributes"}
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
IDENTITY_ZH = {"formal": "正式", "partial": "部分覆盖", "aux": "辅助", "diagnostic": "诊断"}
PENDING = "【待 E2/SFT-25/50 完整结果】"


# ----------------------------------------------------------------------------- 通用
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup_fonts() -> None:
    for cand in ("Noto Sans CJK SC", "Noto Sans SC", "Noto Serif CJK SC", "WenQuanYi Zen Hei"):
        if any(cand in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = [cand, "DejaVu Sans"]
            break
    plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 130, "font.size": 9,
                         "axes.unicode_minus": False, "lines.linewidth": 2})


_IDX: dict[tuple[int, int, int], np.ndarray] = {}


def boot_idx(n: int, B: int, seed: int) -> np.ndarray:
    """与 full_test_report.bootstrap 完全相同的下标序列（B×n）。"""
    key = (n, B, seed)
    if key not in _IDX:
        rng = random.Random(seed)
        arr = np.empty((B, n), dtype=np.int32)
        for b in range(B):
            arr[b] = [rng.randrange(n) for _ in range(n)]
        _IDX[key] = arr
    return _IDX[key]


def ci_np(samples: np.ndarray) -> tuple[float, float]:
    s = np.sort(samples)
    return float(s[int(0.025 * len(s))]), float(s[int(0.975 * len(s)) - 1])


def boot_means(x: np.ndarray, B: int, seed: int) -> np.ndarray:
    idx = boot_idx(len(x), B, seed)
    out = np.empty(B)
    for lo in range(0, B, 1000):  # 分块，控制内存
        out[lo:lo + 1000] = x[idx[lo:lo + 1000]].mean(axis=1)
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6g")


def norm_action(a: str) -> tuple[str, str]:
    a = str(a).strip()
    m = re.match(r"^(search|click)\[(.*)\]\s*$", a, flags=re.S | re.I)
    if not m:
        return "other", a
    return m.group(1).lower(), m.group(2).strip()


def action_features(actions: list[str], task_id: str) -> dict:
    """与 teacher_audit.py::extract 同口径的动作分类；single_persona 的 task_id 即目标商品 ID。"""
    norm = [norm_action(a) for a in actions]
    kinds = Counter(k for k, _ in norm)
    products = [arg for k, arg in norm if k == "click" and re.fullmatch(r"\d{8,14}", arg)]
    nav = Counter(arg.lower() for k, arg in norm if k == "click" and arg.lower() in NAV_CLICKS)
    options = sum(1 for k, arg in norm if k == "click" and arg.lower() not in NAV_CLICKS
                  and not re.fullmatch(r"\d{8,14}", arg))
    queries = [arg for k, arg in norm if k == "search"]
    bought = bool(norm) and norm[-1] == ("click", "buy now")
    last_prod = products[-1] if products else None
    return {
        "n_search": kinds.get("search", 0), "n_distinct_search": len(set(queries)),
        "n_product_clicks": len(products), "n_distinct_products": len(set(products)),
        "n_option_clicks": options, "n_detail_views": nav["description"] + nav["features"] + nav["reviews"] + nav["attributes"],
        "n_back_to_search": nav["back to search"], "n_next_page": nav["next >"], "n_prev": nav["< prev"],
        "clicked_target": task_id in products,
        "first_product_is_target": (products[0] == task_id) if products else False,
        "any_product_click": bool(products),
        "bought": bought, "bought_last_viewed_is_target": bought and last_prod == task_id,
        "first_query_chars": len(queries[0]) if queries else 0,
    }


# ----------------------------------------------------------------------------- 载入
class Data:
    def __init__(self, cfg: dict, cfg_path: Path):
        self.cfg = cfg
        self.cfg_path = cfg_path
        self.recv = Path(cfg["recv_root"])
        self.B = int(cfg["bootstrap"]["n"])
        self.seed = int(cfg["bootstrap"]["seed"])
        self.exps = {e["key"]: e for e in cfg["experiments"]}
        self.frames: dict[str, pd.DataFrame] = {}
        self.coverage: dict[str, dict] = {}
        self.input_hashes: dict[str, str] = {}

    def rp(self, p: str) -> Path:
        q = Path(p)
        if q.is_absolute():
            return q
        return (self.recv / q) if (self.recv / q).exists() else (ROOT / q)

    def manifest(self, task_set: str) -> list[dict]:
        doc = json.loads(self.rp(self.cfg["manifests"][task_set]).read_text())
        return doc.get("tasks", doc) if isinstance(doc, dict) else doc

    def load(self) -> None:
        lt_path = ROOT / self.cfg["long_table"]
        self.input_hashes[str(lt_path.relative_to(ROOT))] = hashlib.sha256(lt_path.read_bytes()).hexdigest()
        lt = pd.read_csv(lt_path, dtype={"task_id": str, "canonical": str}, low_memory=False)
        lt = lt[lt["canonical"] == "True"].copy()
        full_tasks = self.manifest("full1343")
        full_pos = {t["task_id"]: i for i, t in enumerate(full_tasks)}
        for key, e in self.exps.items():
            src = e["source"]
            if src["type"] == "long_table":
                df = lt[(lt["experiment"] == src["experiment"]) & (lt["task_set"] == e["task_set"])].copy()
            elif src["type"] == "episodes_dirs":
                df = self._from_dirs(e, src["dirs"], full_pos)
            else:
                raise SystemExit(f"{key}: 未知 source.type {src['type']}")
            df = df.sort_values("manifest_index").reset_index(drop=True)
            df["manifest_index"] = df["manifest_index"].astype(int)
            df["full_test_index"] = df["full_test_index"].astype(int)
            for m in METRICS:
                df[m] = df[m].astype(float)
            for c in ("steps", "generated_tokens", "generation_count", "invalid_action_count", "malformed_action_count",
                      "input_tokens"):
                df[c] = df[c].astype(float)
            df["exp"] = key
            idx = df["manifest_index"].tolist()
            dup = len(idx) - len(set(idx))
            n_exp = int(e["expected_n"])
            complete = (dup == 0 and sorted(idx) == list(range(n_exp)))
            ranges = _ranges(sorted(set(idx)))
            cov = {"n": len(df), "expected_n": n_exp, "complete": complete, "duplicates": dup,
                   "ranges": ranges, "missing_ranges": _ranges(sorted(set(range(n_exp)) - set(idx))),
                   "devices": dict(Counter(df["device"])), "run_ids": sorted(set(df["run_id"]))}
            if e["identity"] == "formal" and not complete:
                raise SystemExit(f"{key} 标为 formal 但覆盖不完整：{cov['n']}/{n_exp}，缺 {cov['missing_ranges']}")
            if e["identity"] == "partial" and complete:
                log(f"WARN {key} 已完整覆盖但仍标为 partial；确认合并与审计后请在配置中改为 formal")
            self.coverage[key] = cov
            self.frames[key] = df
            log(f"载入 {key}: {cov['n']}/{n_exp} complete={complete} identity={e['identity']}")

    def _from_dirs(self, e: dict, dirs: list[dict], full_pos: dict) -> pd.DataFrame:
        tasks = self.manifest(e["task_set"])
        rows = []
        for d in dirs:
            base = self.rp(d["dir"])
            run = base / "run" if (base / "run" / "eval").exists() else base
            ep = run / "eval" / "episodes.jsonl"
            self.input_hashes[str(ep)] = hashlib.sha256(ep.read_bytes()).hexdigest()
            lo, hi = d.get("range", [0, 10 ** 9])
            for line_no, line in enumerate(ep.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                r = json.loads(line)
                mi = int(r["manifest_index"])
                if not (lo <= mi < hi):
                    continue
                dev = d.get("device")
                for a, b, lab in d.get("device_by_range", []):
                    if a <= mi < b:
                        dev = lab
                t = tasks[mi]
                if str(t["task_id"]) != str(r["task_id"]):
                    raise SystemExit(f"{ep}:{line_no} task_id 与清单不符")
                rm = r["reward_metrics"]
                rows.append({"run_id": base.name, "experiment": e["key"], "identity": e["identity"],
                             "task_set": e["task_set"], "manifest_index": mi,
                             "full_test_index": full_pos.get(str(r["task_id"]), -1), "task_id": str(r["task_id"]),
                             "domain": t.get("domain", ""), "category": t.get("category", ""), "status": r["status"],
                             **{m: rm[m] for m in METRICS}, "steps": r["steps"],
                             "invalid_action_count": r["invalid_action_count"],
                             "malformed_action_count": r["malformed_action_count"],
                             "generation_count": r["generation_count"], "input_tokens": r["input_tokens"],
                             "generated_tokens": r["generated_tokens"],
                             "actions_json": json.dumps(r.get("actions") or [], ensure_ascii=False),
                             "device": dev, "source_file": str(ep), "source_line": line_no})
        return pd.DataFrame(rows)

    # 逐轮输出（最后一次尝试）
    def responses(self, key: str) -> dict[int, list[dict]]:
        df = self.frames[key]
        out: dict[int, list[dict]] = {}
        need = set(df["manifest_index"])
        for sf in sorted(set(df["source_file"])):
            p = Path(sf) if Path(sf).is_absolute() else self.recv / sf
            rp = p.parent / "responses.jsonl"
            if not rp.exists():
                continue
            cur: dict[int, list[dict]] = {}
            with rp.open() as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    mi = int(r["manifest_index"])
                    if mi not in need or r.get("model_called") is False:  # context_limit 时的占位记录，未调用模型
                        continue
                    vis = r.get("visible_response") or ""
                    rec = {"turn": int(r["turn"]), "vis": vis, "gen": int(r.get("generated_tokens") or 0),
                           "cap": bool(r.get("at_token_cap")), "inp": r.get("input_tokens_before_generation"),
                           "h": hashlib.sha1(json.dumps(r.get("token_ids") or vis).encode()).hexdigest()}
                    if rec["turn"] == 1 or mi not in cur:
                        cur[mi] = []
                    cur[mi].append(rec)
            # 只保留本文件负责的题（合并运行的分片各自 source_file）
            own = set(df.loc[df["source_file"] == sf, "manifest_index"])
            for mi, v in cur.items():
                if mi in own:
                    out[mi] = v
        return out


def _ranges(xs: list[int]) -> list[list[int]]:
    out = []
    for x in xs:
        if out and x == out[-1][1]:
            out[-1][1] = x + 1
        else:
            out.append([x, x + 1])
    return out


# ----------------------------------------------------------------------------- 分析
class Analysis:
    def __init__(self, data: Data, out: Path):
        self.d = data
        self.out = out
        self.tab = out / "tables"
        self.fig = out / "figures"
        self.tab.mkdir(parents=True, exist_ok=True)
        self.fig.mkdir(parents=True, exist_ok=True)
        self.stats: dict = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "bootstrap": data.cfg["bootstrap"]}
        self.resp: dict[str, dict] = {}
        self.feat: dict[str, pd.DataFrame] = {}

    # ---- 0. 自检：bootstrap 与既有工具逐值一致、E0→E1 与已发布 t004 报告一致
    def selfcheck(self) -> None:
        rnd = random.Random(123)
        col = [float(rnd.random() < 0.3) for _ in range(57)]
        ref = ref_bootstrap([col], n=300, seed=self.d.seed)[0]
        mine = boot_means(np.array(col), 300, self.d.seed)
        _IDX.pop((57, 300, self.d.seed), None)
        same = bool(np.allclose(np.array(ref), mine, atol=1e-12)) and ref_ci(ref) == ci_np(mine)
        checks = {"bootstrap_indices_identical_to_full_test_report": same}
        rep = ROOT / "experiments/results/t004_full_test/report.json"
        if rep.exists() and "E0" in self.d.frames and "E1" in self.d.frames:
            pub = json.loads(rep.read_text())["metrics"]["r_succ"]
            a, b = self.d.frames["E0"]["r_succ"].to_numpy(), self.d.frames["E1"]["r_succ"].to_numpy()
            dci = ci_np(boot_means(b, self.d.B, self.d.seed) - boot_means(a, self.d.B, self.d.seed))
            checks["t004_delta_ci_reproduced"] = bool(np.allclose(dci, pub["delta_ci"], atol=1e-12))
            checks["t004_delta_ci"] = {"published": pub["delta_ci"], "recomputed": dci}
        self.stats["selfcheck"] = checks
        log(f"自检 {checks}")
        if not same:
            raise SystemExit("bootstrap 自检失败")

    # ---- 1. 总表
    def main_table(self) -> None:
        rows = []
        for key, e in self.d.exps.items():
            df = self.d.frames[key]
            cov = self.d.coverage[key]
            r = {"experiment": key, "label": e["label"], "identity": e["identity"], "identity_zh": IDENTITY_ZH[e["identity"]],
                 "task_set": e["task_set"], "n": cov["n"], "expected_n": cov["expected_n"],
                 "coverage": cov["n"] / cov["expected_n"], "complete": cov["complete"],
                 "covered_ranges": json.dumps(cov["ranges"]), "missing_ranges": json.dumps(cov["missing_ranges"]),
                 "devices": json.dumps(cov["devices"], ensure_ascii=False), "run_ids": ";".join(cov["run_ids"]),
                 "in_formal_comparison": e["identity"] == "formal"}
            for m in METRICS:
                x = df[m].to_numpy()
                bm = boot_means(x, self.d.B, self.d.seed)
                lo, hi = ci_np(bm)
                r[m], r[m + "_ci_lo"], r[m + "_ci_hi"] = x.mean(), lo, hi
            r["n_success"] = int((df["r_succ"] >= 1).sum())
            for s in STATUS_ORDER:
                r["status_" + s] = int((df["status"] == s).sum())
            r["mean_steps"] = df["steps"].mean()
            r["mean_generated_tokens"] = df["generated_tokens"].mean()
            r["mean_generated_tokens_per_turn"] = (df["generated_tokens"] / df["generation_count"].clip(lower=1)).mean()
            rows.append(r)
        t = pd.DataFrame(rows)
        write_csv(t, self.tab / "main_metrics.csv")
        self.main = t
        self.stats["main_metrics"] = {r["experiment"]: {k: (r[k] if not isinstance(r[k], (np.floating, np.integer)) else r[k].item())
                                                        for k in ["identity", "task_set", "n", "expected_n", "complete", "n_success",
                                                                  *[x for m in METRICS for x in (m, m + "_ci_lo", m + "_ci_hi")]]}
                                      for r in rows}
        self.stats["coverage"] = self.d.coverage
        log("main_metrics.csv 完成")

    # ---- 2. 配对比较
    def _pair(self, a: str, b: str, idx_set=None) -> dict:
        A, Bf = self.d.frames[a].set_index("manifest_index"), self.d.frames[b].set_index("manifest_index")
        common = sorted(set(A.index) & set(Bf.index))
        if idx_set is not None:
            common = sorted(set(common) & set(idx_set))
        A, Bf = A.loc[common], Bf.loc[common]
        assert (A["task_id"].to_numpy() == Bf["task_id"].to_numpy()).all()
        res = {"n": len(common), "metrics": {}}
        for m in [*METRICS, "steps", "generated_tokens"]:
            x, y = A[m].to_numpy(float), Bf[m].to_numpy(float)
            sx, sy = boot_means(x, self.d.B, self.d.seed), boot_means(y, self.d.B, self.d.seed)
            res["metrics"][m] = {"a": x.mean(), "b": y.mean(), "delta": y.mean() - x.mean(), "delta_ci": ci_np(sy - sx),
                                 "improved": int((y > x).sum()) if m not in ("steps", "generated_tokens") else int((y < x).sum()),
                                 "worsened": int((y < x).sum()) if m not in ("steps", "generated_tokens") else int((y > x).sum()),
                                 "ties": int((y == x).sum())}
        sa, sb = A["r_succ"].to_numpy() >= 1, Bf["r_succ"].to_numpy() >= 1
        oa, ob = int((sa & ~sb).sum()), int((sb & ~sa).sum())
        res["mcnemar"] = {"both": int((sa & sb).sum()), "only_a": oa, "only_b": ob, "neither": int((~sa & ~sb).sum()),
                          "p_exact": mcnemar(oa, ob)}
        res["devices"] = {"a": dict(Counter(A["device"])), "b": dict(Counter(Bf["device"]))}
        return res

    def paired(self) -> None:
        comps = self.d.cfg["comparisons"]
        rows, partial_rows, results = [], [], {}
        fam_size = Counter(c["family"] for c in comps)
        for c in comps:
            ea, eb = self.d.exps[c["a"]], self.d.exps[c["b"]]
            ok = ea["identity"] != "partial" and eb["identity"] != "partial"
            base = {"comparison": c["id"], "label": c["label"], "a": c["a"], "b": c["b"], "family": c["family"],
                    "question": c["question"], "identity_a": ea["identity"], "identity_b": eb["identity"]}
            if not ok:
                rows.append({**base, "status": "pending_partial", "metric": "r_succ", "note": PENDING})
                res = self._pair(c["a"], c["b"])
                results[c["id"]] = {"status": "pending_partial", "partial_subset": res}
                for m, v in res["metrics"].items():
                    partial_rows.append({**base, "subset": "共同已覆盖题（前缀/区间，非随机样本）", "n": res["n"], "metric": m,
                                         "a_mean": v["a"], "b_mean": v["b"], "delta": v["delta"],
                                         "delta_ci_lo": v["delta_ci"][0], "delta_ci_hi": v["delta_ci"][1],
                                         "improved": v["improved"], "worsened": v["worsened"],
                                         "mcnemar_p_descriptive": res["mcnemar"]["p_exact"] if m == "r_succ" else None})
                continue
            res = self._pair(c["a"], c["b"])
            results[c["id"]] = {"status": "done", **res}
            for m, v in res["metrics"].items():
                rows.append({**base, "status": "done", "n": res["n"], "metric": m, "a_mean": v["a"], "b_mean": v["b"],
                             "delta": v["delta"], "delta_ci_lo": v["delta_ci"][0], "delta_ci_hi": v["delta_ci"][1],
                             "improved": v["improved"], "worsened": v["worsened"], "ties": v["ties"],
                             "mcnemar_both": res["mcnemar"]["both"] if m == "r_succ" else None,
                             "mcnemar_only_a": res["mcnemar"]["only_a"] if m == "r_succ" else None,
                             "mcnemar_only_b": res["mcnemar"]["only_b"] if m == "r_succ" else None,
                             "mcnemar_p": res["mcnemar"]["p_exact"] if m == "r_succ" else None,
                             "devices_a": json.dumps(res["devices"]["a"], ensure_ascii=False),
                             "devices_b": json.dumps(res["devices"]["b"], ensure_ascii=False)})
        t = pd.DataFrame(rows)
        # 多重比较：每族 r_succ 的 McNemar
        t["family_size_registered"] = t["family"].map(fam_size)
        t["p_bonferroni_family"] = None
        t["p_holm_family"] = None
        for fam, g in t[(t["metric"] == "r_succ")].groupby("family"):
            done = g[g["status"] == "done"]
            for i, r in done.iterrows():
                t.loc[i, "p_bonferroni_family"] = min(1.0, r["mcnemar_p"] * fam_size[fam])
            if len(done) == fam_size[fam]:
                for i, p in zip(done.index, holm(done["mcnemar_p"].tolist())):
                    t.loc[i, "p_holm_family"] = p
        write_csv(t, self.tab / "paired_comparisons.csv")
        write_csv(pd.DataFrame(partial_rows), self.tab / "paired_partial_subset_descriptive.csv")
        self.paired_t = t
        self.stats["paired"] = _jsonable(results)
        # DiD
        did_rows = []
        for dd in self.d.cfg.get("did", []):
            keys = dd["plus"] + dd["minus"]
            if any(self.d.exps[k]["identity"] != "formal" for k in keys):
                did_rows.append({"id": dd["id"], "label": dd["label"], "status": "pending_partial", "note": PENDING})
                continue
            fr = {k: self.d.frames[k].set_index("manifest_index") for k in keys}
            common = sorted(set.intersection(*[set(f.index) for f in fr.values()]))
            for m in ("r_succ", "r_strict"):
                val = sum(fr[k].loc[common, m].to_numpy() for k in dd["plus"]) - sum(fr[k].loc[common, m].to_numpy() for k in dd["minus"])
                # (E3−E1)−(E2−E0) = E3+E0−E1−E2
                bm = boot_means(val, self.d.B, self.d.seed)
                did_rows.append({"id": dd["id"], "label": dd["label"], "status": "done", "metric": m, "n": len(common),
                                 "estimate": val.mean(), "ci_lo": ci_np(bm)[0], "ci_hi": ci_np(bm)[1]})
        write_csv(pd.DataFrame(did_rows), self.tab / "did.csv")
        self.stats["did"] = did_rows
        log("paired_comparisons.csv / did.csv 完成")

    # ---- 3. 逐轮输出与行为特征
    def behavior(self) -> None:
        for key in self.d.exps:
            t0 = time.time()
            self.resp[key] = self.d.responses(key)
            log(f"responses {key}: {len(self.resp[key])} 题，{time.time() - t0:.1f}s")
        feats_all = []
        for key, df in self.d.frames.items():
            resp = self.resp[key]
            rows = []
            for r in df.itertuples(index=False):
                acts = json.loads(r.actions_json)
                f = action_features(acts, str(r.task_id))
                tax = classify_episode({"status": r.status, "actions": acts, "task_id": r.task_id,
                                        "reward_metrics": {m: getattr(r, m) for m in METRICS}})
                turns = resp.get(r.manifest_index, [])
                vis = [t["vis"] for t in turns]
                thought = [v.split("Action:")[0] for v in vis]
                rows.append({"exp": key, "manifest_index": r.manifest_index, **f, "primary": tax["primary"],
                             "looping": tax["looping"], "longest_identical_run": tax["longest_identical_run"],
                             "resp_turns": len(turns), "resp_turns_match": len(turns) == int(r.generation_count),
                             "turn1_input_tokens": turns[0]["inp"] if turns else None,
                             "mean_visible_chars": float(np.mean([len(v) for v in vis])) if vis else None,
                             "mean_thought_chars": float(np.mean([len(x) for x in thought])) if thought else None,
                             "turns_at_token_cap": sum(t["cap"] for t in turns),
                             "turns_without_action_tag": sum("Action:" not in v for v in vis)})
            fe = pd.DataFrame(rows)
            self.feat[key] = fe
            feats_all.append(fe)
        F = pd.concat(feats_all)
        self.F = F
        # 题目特征：首轮输入 token 数（system+persona+指令+首页，模型无关）跨模型一致性
        inv = {}
        for key in ("E0", "E1", "E3"):
            inv[key] = self.feat[key].set_index("manifest_index")["turn1_input_tokens"]
        same = (inv["E0"] == inv["E1"]) & (inv["E1"] == inv["E3"])
        self.stats["turn1_input_tokens_model_invariant"] = {"equal": int(same.sum()), "n": int(len(same))}
        self.stats["responses_turns_match_generation_count"] = {k: int(v["resp_turns_match"].sum()) for k, v in self.feat.items()}
        # 汇总表
        agg_cols = ["steps", "n_search", "n_distinct_search", "n_product_clicks", "n_distinct_products", "n_option_clicks",
                    "n_detail_views", "n_back_to_search", "n_next_page", "clicked_target", "first_product_is_target",
                    "bought", "bought_last_viewed_is_target", "looping", "mean_thought_chars", "first_query_chars",
                    "turns_at_token_cap", "turns_without_action_tag"]
        rows = []
        for key, fe in self.feat.items():
            df = self.d.frames[key].set_index("manifest_index")
            fe = fe.set_index("manifest_index").join(df[["steps", "r_succ", "generated_tokens"]])
            for subset, g in (("全部", fe), ("成功轨迹", fe[fe["r_succ"] >= 1]), ("失败轨迹", fe[fe["r_succ"] < 1])):
                r = {"experiment": key, "identity": self.d.exps[key]["identity"], "task_set": self.d.exps[key]["task_set"],
                     "subset": subset, "n": len(g)}
                for c in agg_cols:
                    r[c] = float(g[c].astype(float).mean()) if len(g) else None
                r["share_exactly_4_steps"] = float((g["steps"] == 4).mean()) if len(g) else None
                r["share_single_search"] = float((g["n_search"] == 1).mean()) if len(g) else None
                r["first_product_is_target_given_click"] = float(g.loc[g["any_product_click"], "first_product_is_target"].mean()) if g["any_product_click"].any() else None
                rows.append(r)
        td = json.loads((ROOT / self.d.cfg["teacher_audit"] / "distributions.json").read_text())["frozen"]
        rows.append({"experiment": "Teacher 冻结示范（TRAIN，2659 条，全部成功）", "identity": "reference", "task_set": "TRAIN",
                     "subset": "成功轨迹", "n": td["n"], "steps": td["steps"]["mean"], "n_search": td["n_search"]["mean"],
                     "n_distinct_products": td["n_distinct_products"]["mean"], "n_option_clicks": td["n_option_clicks"]["mean"],
                     "n_detail_views": td["n_detail_views"]["mean"], "n_back_to_search": td["n_back_to_search"]["mean"],
                     "share_single_search": td["share_single_search"], "first_product_is_target_given_click": td["share_first_product_click_is_goal"],
                     "share_exactly_4_steps": None})
        beh = pd.DataFrame(rows)
        write_csv(beh, self.tab / "behavior_summary.csv")
        self.beh = beh
        # 错误分类分布
        rows = []
        for key, fe in self.feat.items():
            c = Counter(fe["primary"])
            r = {"experiment": key, "identity": self.d.exps[key]["identity"], "task_set": self.d.exps[key]["task_set"], "n": len(fe)}
            for cat in CATEGORIES:
                r[cat] = c.get(cat, 0)
            rows.append(r)
        write_csv(pd.DataFrame(rows), self.tab / "error_taxonomy_counts.csv")
        log("behavior_summary.csv / error_taxonomy_counts.csv 完成")

    # ---- 4. 逐题配对长表 + 状态迁移 + Q1 对照
    def paired_long(self) -> None:
        full = [k for k, e in self.d.exps.items() if e["task_set"] == "full1343"]
        tasks = self.d.manifest("full1343")
        P = pd.DataFrame({"manifest_index": range(len(tasks)), "task_id": [t["task_id"] for t in tasks],
                          "domain": [t.get("domain") for t in tasks], "category": [t.get("category") for t in tasks]})
        P["category_depth"] = P["category"].fillna("").str.count("›") + 1
        tf = self.feat["E0"].set_index("manifest_index")["turn1_input_tokens"]
        P["turn1_input_tokens"] = P["manifest_index"].map(tf)
        # SFT 训练集（冻结 2659）类目覆盖：TEST 类目在冻结集中出现的条数（任务前特征）
        to = pd.read_csv(ROOT / self.d.cfg["teacher_audit"] / "task_outcomes.csv", dtype=str)
        frozen_cat = Counter(to.loc[to["frozen"] == "True", "category"])
        P["sft_train_category_count"] = P["category"].map(lambda c: frozen_cat.get(c, 0))
        for k in full:
            df = self.d.frames[k].set_index("manifest_index")
            fe = self.feat[k].set_index("manifest_index")
            for c in ("status", "r_succ", "r_strict", "r_finish", "steps", "generated_tokens", "device"):
                P[f"{k}__{c}"] = P["manifest_index"].map(df[c])
            P[f"{k}__primary"] = P["manifest_index"].map(fe["primary"])
            P[f"{k}__clicked_target"] = P["manifest_index"].map(fe["clicked_target"])
            P[f"{k}__covered"] = P["manifest_index"].isin(df.index)
        for c in self.d.cfg["comparisons"]:
            if c["a"] in full and c["b"] in full:
                a, b = P[f"{c['a']}__r_succ"], P[f"{c['b']}__r_succ"]
                lab = np.where(a.isna() | b.isna(), "not_covered",
                               np.where((a >= 1) & (b >= 1), "both_success",
                                        np.where((a < 1) & (b >= 1), "fixed", np.where((a >= 1) & (b < 1), "broken", "both_fail"))))
                P[f"{c['id']}__class"] = lab
        # E1 vs E3：同 seed 的逐轮输出是否逐 token 相同、首个分歧回合
        for a, b in (("E0", "E1"), ("E1", "E3")):
            ra, rb = self.resp[a], self.resp[b]
            first_div, ident = [], []
            for mi in P["manifest_index"]:
                ta, tb = ra.get(mi, []), rb.get(mi, [])
                k = 0
                while k < min(len(ta), len(tb)) and ta[k]["h"] == tb[k]["h"]:
                    k += 1
                same = k == len(ta) == len(tb) and len(ta) > 0
                ident.append(same)
                first_div.append(None if same else k + 1)
            P[f"{a}_{b}__identical_trajectory"] = ident
            P[f"{a}_{b}__first_divergent_turn"] = first_div
        P.to_csv(self.out / "paired_long.csv.gz", index=False, compression="gzip", float_format="%.6g")
        self.P = P
        log("paired_long.csv.gz 完成")
        # 迁移矩阵（错误分类），只对正式比较
        rows = []
        for c in self.d.cfg["comparisons"]:
            if f"{c['id']}__class" not in P or self.d.exps[c["a"]]["identity"] != "formal" or self.d.exps[c["b"]]["identity"] != "formal":
                continue
            ct = pd.crosstab(P[f"{c['a']}__primary"], P[f"{c['b']}__primary"])
            for i in ct.index:
                for j in ct.columns:
                    if ct.loc[i, j]:
                        rows.append({"comparison": c["id"], "a": c["a"], "b": c["b"], "from": i, "to": j, "count": int(ct.loc[i, j])})
        write_csv(pd.DataFrame(rows), self.tab / "taxonomy_transitions.csv")
        self.trans = pd.DataFrame(rows)
        # 同 seed 一致性
        sim = {}
        for a, b in (("E0", "E1"), ("E1", "E3")):
            col = P[f"{a}_{b}__identical_trajectory"]
            fd = P[f"{a}_{b}__first_divergent_turn"].dropna()
            sim[f"{a}_{b}"] = {"identical_trajectories": int(col.sum()), "n": int(len(col)),
                               "first_divergent_turn_counts": {str(int(k)): int(v) for k, v in fd.value_counts().sort_index().head(10).items()},
                               "identical_actions": int(sum(self.d.frames[a].set_index("manifest_index")["actions_json"]
                                                            == self.d.frames[b].set_index("manifest_index")["actions_json"]))}
        self.stats["same_seed_similarity"] = sim
        # Q1：按 C1 配对类别的行为对照
        rows = []
        if "C1__class" in P:
            for cls in ("fixed", "broken", "both_success", "both_fail"):
                ids = P.loc[P["C1__class"] == cls, "manifest_index"]
                for k in ("E0", "E1"):
                    fe = self.feat[k].set_index("manifest_index").loc[ids]
                    df = self.d.frames[k].set_index("manifest_index").loc[ids]
                    rows.append({"class": cls, "n": len(ids), "model": k, "mean_steps": df["steps"].mean(),
                                 "mean_generated_tokens": df["generated_tokens"].mean(),
                                 "clicked_target": fe["clicked_target"].mean(), "first_product_is_target": fe["first_product_is_target"].mean(),
                                 "bought": fe["bought"].mean(), "looping": fe["looping"].mean(),
                                 "n_search": fe["n_search"].mean(), "n_option_clicks": fe["n_option_clicks"].mean(),
                                 "n_detail_views": fe["n_detail_views"].mean(), "n_back_to_search": fe["n_back_to_search"].mean(),
                                 "mean_thought_chars": fe["mean_thought_chars"].mean(),
                                 "top_primary": json.dumps(dict(Counter(fe["primary"]).most_common(4)), ensure_ascii=False)})
        write_csv(pd.DataFrame(rows), self.tab / "q1_behavior_by_pair_class.csv")
        self.q1 = pd.DataFrame(rows)

    # ---- 5. 切片（描述性）
    def slices(self) -> None:
        P = self.P.copy()
        P["prompt_len_tertile"] = pd.qcut(P["turn1_input_tokens"], 3, labels=["T1短", "T2中", "T3长"]).astype(str)
        P["sft_cat_cover"] = pd.cut(P["sft_train_category_count"], [-1, 0, 5, 10 ** 6], labels=["0", "1–5", ">5"]).astype(str)
        P["category_depth"] = P["category_depth"].astype(str)
        formal_full = [k for k, e in self.d.exps.items() if e["task_set"] == "full1343" and e["identity"] == "formal"]
        comps = [c for c in self.d.cfg["comparisons"] if c["family"] == "primary"
                 and self.d.exps[c["a"]]["identity"] == "formal" and self.d.exps[c["b"]]["identity"] == "formal"]
        rows = []
        for dim, lab in (("domain", "领域（任务前特征）"), ("prompt_len_tertile", "首轮输入 token 三分位（任务前特征）"),
                         ("sft_cat_cover", "TEST 类目在 SFT 冻结集中的条数（任务前特征）"), ("category_depth", "类目层级深度（任务前特征）")):
            for val, g in P.groupby(dim):
                r = {"dimension": dim, "dimension_zh": lab, "value": val, "n": len(g)}
                for k in formal_full:
                    x = g[f"{k}__r_succ"].to_numpy(float)
                    lo, hi = ci_np(boot_means(x, self.d.B, self.d.seed))
                    r[f"{k}_r_succ"], r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = x.mean(), lo, hi
                for c in comps:
                    a, b = g[f"{c['a']}__r_succ"].to_numpy(float), g[f"{c['b']}__r_succ"].to_numpy(float)
                    d = boot_means(b, self.d.B, self.d.seed) - boot_means(a, self.d.B, self.d.seed)
                    oa, ob = int(((a >= 1) & (b < 1)).sum()), int(((b >= 1) & (a < 1)).sum())
                    r[f"{c['id']}_delta"], r[f"{c['id']}_ci_lo"], r[f"{c['id']}_ci_hi"] = b.mean() - a.mean(), *ci_np(d)
                    r[f"{c['id']}_fixed"], r[f"{c['id']}_broken"], r[f"{c['id']}_mcnemar_p"] = ob, oa, mcnemar(oa, ob)
                rows.append(r)
        S = pd.DataFrame(rows)
        for c in comps:  # 切片内 Holm（每个维度一族），只作探索性
            S[f"{c['id']}_p_holm_within_dim"] = None
            for dim, g in S.groupby("dimension"):
                for i, p in zip(g.index, holm(g[f"{c['id']}_mcnemar_p"].tolist())):
                    S.loc[i, f"{c['id']}_p_holm_within_dim"] = p
        write_csv(S, self.tab / "slices_task_features.csv")
        self.S = S
        # 依赖结果的切片（只描述）：终止状态、步数、生成 token
        rows = []
        for k in self.d.exps:
            df = self.d.frames[k]
            for s in STATUS_ORDER:
                g = df[df["status"] == s]
                rows.append({"experiment": k, "identity": self.d.exps[k]["identity"], "task_set": self.d.exps[k]["task_set"],
                             "dimension": "status", "value": s, "n": len(g), "share": len(g) / len(df),
                             "mean_steps": g["steps"].mean() if len(g) else None,
                             "mean_generated_tokens": g["generated_tokens"].mean() if len(g) else None,
                             "r_strict": g["r_strict"].mean() if len(g) else None})
            bins = [0, 4, 6, 10, 20, 29, 30]
            labs = ["≤4", "5–6", "7–10", "11–20", "21–29", "30"]
            sb = pd.cut(df["steps"], [-1, *bins[1:]], labels=labs)
            for v in labs:
                g = df[sb == v]
                rows.append({"experiment": k, "identity": self.d.exps[k]["identity"], "task_set": self.d.exps[k]["task_set"],
                             "dimension": "steps_bucket", "value": v, "n": len(g), "share": len(g) / len(df),
                             "r_succ": g["r_succ"].mean() if len(g) else None, "r_strict": g["r_strict"].mean() if len(g) else None})
            tb = pd.qcut(df["generated_tokens"], 4, duplicates="drop")
            for v, g in df.groupby(tb, observed=True):
                rows.append({"experiment": k, "identity": self.d.exps[k]["identity"], "task_set": self.d.exps[k]["task_set"],
                             "dimension": "generated_tokens_quartile", "value": str(v), "n": len(g), "share": len(g) / len(df),
                             "r_succ": g["r_succ"].mean(), "r_strict": g["r_strict"].mean()})
        write_csv(pd.DataFrame(rows), self.tab / "slices_outcome_dependent_descriptive.csv")
        log("切片完成")

    # ---- 6. 噪声基线
    def noise(self) -> None:
        rows = []
        for npair in self.d.cfg["noise_pairs"]:
            kf, k1 = npair["experiment_full"], npair["experiment_128"]
            F = self.d.frames[kf].set_index("full_test_index")
            G = self.d.frames[k1].set_index("full_test_index")
            common = sorted(set(F.index) & set(G.index))
            a, b = F.loc[common, "r_succ"].to_numpy() >= 1, G.loc[common, "r_succ"].to_numpy() >= 1
            dis = int((a != b).sum())
            lo, hi = wilson(dis, len(common))
            dstrict = np.abs(F.loc[common, "r_strict"].to_numpy() - G.loc[common, "r_strict"].to_numpy())
            same_act = int((F.loc[common, "actions_json"].to_numpy() == G.loc[common, "actions_json"].to_numpy()).sum())
            rows.append({"kind": "同模型·换 seed（fixed-128 vs full-test 同题）", "model_a": kf, "model_b": k1, "same_device": npair["same_device"],
                         "note": npair["note"], "n": len(common), "both_success": int((a & b).sum()), "only_a": int((a & ~b).sum()),
                         "only_b": int((b & ~a).sum()), "both_fail": int((~a & ~b).sum()), "discordant": dis,
                         "discordance_rate": dis / len(common), "disc_ci_lo": lo, "disc_ci_hi": hi,
                         "mean_abs_diff_r_strict": dstrict.mean(), "identical_action_sequences": same_act,
                         "implied_null_sd_pp_n1343": 100 * math.sqrt(dis / len(common) / 1343)})
        for c in self.d.cfg["comparisons"]:
            ea, eb = self.d.exps[c["a"]], self.d.exps[c["b"]]
            if ea["task_set"] != "full1343" or ea["identity"] != "formal" or eb["identity"] != "formal":
                continue
            A, Bf = self.d.frames[c["a"]], self.d.frames[c["b"]]
            a, b = A["r_succ"].to_numpy() >= 1, Bf["r_succ"].to_numpy() >= 1
            dis = int((a != b).sum())
            lo, hi = wilson(dis, len(a))
            rows.append({"kind": "不同模型·同 seed（full-test 正式）", "model_a": c["a"], "model_b": c["b"], "same_device": "E2" not in (c["a"], c["b"]),  # E2 为 mixed-backend
                         "note": c["label"], "n": len(a), "both_success": int((a & b).sum()), "only_a": int((a & ~b).sum()),
                         "only_b": int((b & ~a).sum()), "both_fail": int((~a & ~b).sum()), "discordant": dis,
                         "discordance_rate": dis / len(a), "disc_ci_lo": lo, "disc_ci_hi": hi,
                         "mean_abs_diff_r_strict": float(np.abs(A["r_strict"].to_numpy() - Bf["r_strict"].to_numpy()).mean()),
                         "identical_action_sequences": int((A["actions_json"].to_numpy() == Bf["actions_json"].to_numpy()).sum()),
                         "implied_null_sd_pp_n1343": None})
        N = pd.DataFrame(rows)
        write_csv(N, self.tab / "noise_baseline.csv")
        self.N = N
        same = N[N["kind"].str.startswith("同模型")]
        # 合并“同设备”两档（SFT-25/50）的翻转率，作为单次采样噪声的参照
        sd = same[same["same_device"] == True]  # noqa: E712
        pooled = (int(sd["discordant"].sum()), int(sd["n"].sum()))
        alls = (int(same["discordant"].sum()), int(same["n"].sum()))
        self.stats["noise"] = {
            "pooled_same_device": {"discordant": pooled[0], "n": pooled[1], "rate": pooled[0] / pooled[1], "wilson": wilson(*pooled),
                                   "implied_null_sd_pp_n1343": 100 * math.sqrt(pooled[0] / pooled[1] / 1343)},
            "pooled_all": {"discordant": alls[0], "n": alls[1], "rate": alls[0] / alls[1], "wilson": wilson(*alls),
                           "implied_null_sd_pp_n1343": 100 * math.sqrt(alls[0] / alls[1] / 1343)},
            "note": "单次采样下同一模型同一题换 seed 的 r_succ 翻转率 d；若两模型逐题成功概率相同且两次采样独立，"
                    "配对 Rsucc 差的标准差约 sqrt(d/n)。E1/E3 使用相同 seed 且参数漂移极小，两者采样并不独立，"
                    "因此该参照只用于量级判断，不作检验。"}
        log("noise_baseline.csv 完成")

    # ---- 7. SFT 数据量
    def sft_dose(self) -> None:
        runs = pd.read_csv(ROOT / self.d.cfg["training_audit"] / "sft_runs.csv")
        tok = runs.set_index("run")
        rows = []
        for s in self.d.cfg["sft_dose"]:
            r = {"run": s["run"], "examples": s["examples"]}
            if s["run"] in tok.index:
                t = tok.loc[s["run"]]
                r.update({"updates": int(t["trainer_state_global_step"]), "model_input_tokens_per_epoch": int(t["trl_num_tokens_per_epoch"]),
                          "train_device": t.get("device_inferred_from_output_dir", ""), "last_logged_loss": t["last_logged_loss"],
                          "final_mean_token_accuracy": t["final_mean_token_accuracy"]})
            else:
                r.update({"updates": 0})
            for which in ("fixed", "full"):
                k = s[which]
                e = self.d.exps[k]
                m = self.main.set_index("experiment").loc[k]
                r[f"{which}_identity"] = e["identity"]
                r[f"{which}_n"] = int(m["n"])
                r[f"{which}_devices"] = m["devices"]
                if e["identity"] == "partial":
                    r[f"{which}_r_succ"] = None
                    r[f"{which}_note"] = PENDING + f"（当前 {int(m['n'])}/{int(m['expected_n'])} 题，见同题子集表）"
                else:
                    for mm in ("r_succ", "r_strict"):
                        r[f"{which}_{mm}"], r[f"{which}_{mm}_ci_lo"], r[f"{which}_{mm}_ci_hi"] = m[mm], m[mm + "_ci_lo"], m[mm + "_ci_hi"]
            rows.append(r)
        D = pd.DataFrame(rows)
        write_csv(D, self.tab / "sft_dose.csv")
        self.D = D
        # 部分覆盖的同题子集参照（描述性）
        rows = []
        for k in ("SFT-25", "SFT-50", "E2"):
            if self.d.exps[k]["identity"] != "partial":
                continue
            idx = set(self.d.frames[k]["manifest_index"])
            r = {"partial_experiment": k, "n": len(idx), "ranges": json.dumps(self.d.coverage[k]["ranges"])}
            for kk in ("E0", "E1", "E3", "SFT-25", "SFT-50", "E2"):
                df = self.d.frames[kk]
                sub = df[df["manifest_index"].isin(idx)]
                if len(sub) == len(idx):
                    r[f"{kk}_r_succ"] = sub["r_succ"].mean()
                    r[f"{kk}_r_strict"] = sub["r_strict"].mean()
            rows.append(r)
        write_csv(pd.DataFrame(rows), self.tab / "partial_same_index_reference.csv")
        self.partial_ref = pd.DataFrame(rows)
        log("sft_dose.csv 完成")

    # ---- 8. Q4 参考与诊断
    def q4(self) -> None:
        rows = []
        for k in ("E0@128", "few-shot-2@128", "SFT-25@128", "SFT-50@128", "E1@128", "E3@ckpt26@128", "E2@ckpt14@128",
                  "27B-ref@128", "27B-1024diag@128"):
            df, fe = self.d.frames[k], self.feat[k]
            m = self.main.set_index("experiment").loc[k]
            turns = sum(len(v) for v in self.resp[k].values())
            cap = sum(t["cap"] for v in self.resp[k].values() for t in v)
            noact = sum("Action:" not in t["vis"] for v in self.resp[k].values() for t in v)
            rows.append({"experiment": k, "label": self.d.exps[k]["label"], "identity": self.d.exps[k]["identity"],
                         "devices": m["devices"], "n": len(df), "r_succ": m["r_succ"], "r_succ_ci_lo": m["r_succ_ci_lo"],
                         "r_succ_ci_hi": m["r_succ_ci_hi"], "r_strict": m["r_strict"], "r_finish": m["r_finish"],
                         **{"status_" + s: int((df["status"] == s).sum()) for s in STATUS_ORDER},
                         "episodes_with_token_cap": int((fe["turns_at_token_cap"] > 0).sum()),
                         "turns": turns, "turns_at_token_cap": cap, "turn_cap_rate": cap / turns if turns else None,
                         "turns_without_action_tag": noact,
                         "mean_generated_tokens_per_turn": float(df["generated_tokens"].sum() / max(1, df["generation_count"].sum())),
                         "mean_steps": df["steps"].mean(), "mean_thought_chars": fe["mean_thought_chars"].mean()})
        Q = pd.DataFrame(rows)
        write_csv(Q, self.tab / "q4_fixed128_reference.csv")
        self.Q4 = Q
        log("q4_fixed128_reference.csv 完成")

    # ---- 8b. GRPO 训练任务与 SFT 冻结示范的重叠（新发现，需主 Agent 复核）
    def grpo_overlap(self) -> None:
        ta, tea = ROOT / self.d.cfg["training_audit"], ROOT / self.d.cfg["teacher_audit"]
        to = pd.read_csv(tea / "task_outcomes.csv", dtype=str)
        frozen = set(to.loc[to["frozen"] == "True", "task_id"])
        g = pd.read_csv(ta / "grpo_steps.csv", dtype={"task_ids": str})
        g = g[g["present"] == True]  # noqa: E712
        ps = pd.read_csv(ta / "grpo_paired_steps.csv")
        rows = []
        for step, s in g[g["route"] == "sft_init"].sort_values("step").groupby("step"):
            ids = str(s.iloc[0]["task_ids"]).split(";")
            d = g[(g["route"] == "direct") & (g["step"] == step)]
            assert d.empty or str(d.iloc[0]["task_ids"]) == str(s.iloc[0]["task_ids"])
            pr = ps[ps["step"] == step].iloc[0]
            rows.append({"step": int(step), "n_tasks": len(ids), "n_in_sft_frozen": sum(t in frozen for t in ids),
                         "sft_init_reward_mean": pr["sft_init_reward_mean"], "direct_reward_mean": pr["direct_reward_mean"],
                         "diff_sft_minus_direct": pr["diff_reward_mean_sft_minus_direct"]})
        O = pd.DataFrame(rows)
        write_csv(O, self.tab / "grpo_schedule_sft_overlap.csv")
        res = {"tasks": int(O["n_tasks"].sum()), "in_sft_frozen": int(O["n_in_sft_frozen"].sum())}
        for col in ("sft_init_reward_mean", "direct_reward_mean", "diff_sft_minus_direct"):
            x, y = O["n_in_sft_frozen"].to_numpy(float), O[col].to_numpy(float)
            slope = float(np.polyfit(x, y, 1)[0]) if x.std() > 0 else None
            res[col] = {"pearson_r_vs_n_seen": float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else None, "ols_slope_per_seen_task": slope}
        res["note"] = ("GRPO 400 组 TRAIN 任务中有多少在 SFT 冻结示范（2659 条）里出现过；逐步只有聚合 reward（TR-08），"
                       "这里用每步 8 个任务中“见过”的个数与逐步 reward 做相关，仅描述性，n=50 步。Direct 未见过 SFT 数据，可作任务难度对照。")
        self.stats["grpo_schedule_sft_overlap"] = res
        log(f"GRPO 调度与 SFT 冻结集重叠：{res['in_sft_frozen']}/{res['tasks']}")

    # ---- 9. 代表性轨迹（程序化挑选，引用 run_id/manifest_index）
    def examples(self) -> None:
        P = self.P
        picks = []

        def pick(cond, why, models, n=1):
            for mi in P.loc[cond, "manifest_index"].head(n):
                picks.append((int(mi), why, models))

        if "C1__class" in P:
            pick((P["C1__class"] == "fixed") & (P["E0__primary"] == "invalid_action"), "C1 修复：E0 无效动作终止 → E1 成功", ("E0", "E1"))
            pick((P["C1__class"] == "fixed") & (P["E0__primary"] == "step_limit_loop"), "C1 修复：E0 30 步循环 → E1 成功", ("E0", "E1"))
            pick((P["C1__class"] == "fixed") & (P["E0__primary"] == "attribute_mismatch"), "C1 修复：E0 买错属性 → E1 成功", ("E0", "E1"))
            pick((P["C1__class"] == "broken"), "C1 退化：E0 成功 → E1 失败", ("E0", "E1"))
            pick((P["C1__class"] == "both_fail") & (P["E1__primary"] == "attribute_mismatch") & (P["E1__clicked_target"] == True),  # noqa: E712
                 "共同失败：E1 点开过目标商品但最终买错属性", ("E0", "E1"))
        if "C2__class" in P:
            pick((P["C2__class"] == "fixed") & (P["E1_E3__first_divergent_turn"] >= 2), "C2 修复：E1 失败 → E3 成功（前若干回合逐 token 相同）", ("E1", "E3"))
            pick((P["C2__class"] == "broken") & (P["E1_E3__first_divergent_turn"] >= 2), "C2 退化：E1 成功 → E3 失败（前若干回合逐 token 相同）", ("E1", "E3"))
        out = []
        for mi, why, models in picks:
            rec = {"manifest_index": mi, "task_id": P.loc[mi, "task_id"], "category": P.loc[mi, "category"], "why": why, "models": {}}
            for k in models:
                row = self.d.frames[k].set_index("manifest_index").loc[mi]
                turns = self.resp[k].get(mi, [])
                rec["models"][k] = {"run_id": row["run_id"], "status": row["status"], "primary": P.loc[mi, f"{k}__primary"],
                                    "r_succ": row["r_succ"], "r_strict": row["r_strict"], "steps": int(row["steps"]),
                                    "actions": json.loads(row["actions_json"]),
                                    "turn1_visible_excerpt": turns[0]["vis"][:600] if turns else None,
                                    "last_visible_excerpt": turns[-1]["vis"][:400] if turns else None}
            out.append(rec)
        (self.tab / "q1_q3_examples.json").write_text(json.dumps(_jsonable(out), ensure_ascii=False, indent=1) + "\n")
        self.examples_list = out
        log(f"代表性轨迹 {len(out)} 条")

    # ---- 10. 图
    def figures(self) -> None:
        setup_fonts()
        self._fig_main()
        self._fig_paired()
        self._fig_transitions()
        self._fig_slices()
        self._fig_behavior()
        self._fig_training()
        self._fig_dose()
        self._fig_noise()
        self._fig_q4()
        log("图完成")

    def _foot(self, fig, text):
        fig.text(0.01, 0.005, text, fontsize=7, color=INK2, ha="left", va="bottom", wrap=True)

    def _fig_main(self):
        t = self.main[(self.main["task_set"] == "full1343") & (self.main["identity"] == "formal")]
        fig, ax = plt.subplots(figsize=(10, 4.2))
        w = 0.8 / max(1, len(t))
        for i, (_, r) in enumerate(t.iterrows()):
            x = np.arange(len(METRICS)) + (i - (len(t) - 1) / 2) * w
            y = [r[m] for m in METRICS]
            err = [[r[m] - r[m + "_ci_lo"] for m in METRICS], [r[m + "_ci_hi"] - r[m] for m in METRICS]]
            ax.bar(x, y, w * 0.92, color=PALETTE[i], label=f"{r['label']}（n={r['n']}）", yerr=err, error_kw={"lw": 0.8, "ecolor": INK2})
        ax.set_xticks(range(len(METRICS)), METRICS)
        ax.set_ylim(0, 1)
        ax.set_ylabel("均值（95% 配对 bootstrap CI）")
        pend = [r["experiment"] for _, r in self.main.iterrows() if r["task_set"] == "full1343" and r["identity"] == "partial"]
        ax.set_title("正式 full-test 八指标（TEST 1343 题，single_persona，512 tok）" + (f"；未纳入：{'/'.join(pend)} 部分覆盖" if pend else ""))
        ax.legend(frameon=False, fontsize=8)
        self._foot(fig, "身份：正式；设备 sulab RTX 4090 D（E2 的 [0,506) 为 Ascend 910B4）；每题单次采样（seed=1+index）。数据：eval_audit/episodes_long.csv.gz canonical 行。")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(self.fig / "fig01_main_metrics_fulltest.png")
        plt.close(fig)

    def _fig_paired(self):
        t = self.paired_t[self.paired_t["metric"] == "r_succ"]
        fig, ax = plt.subplots(figsize=(10, 0.5 * len(t) + 1.6))
        ys = list(range(len(t)))[::-1]
        for y, (_, r) in zip(ys, t.iterrows()):
            lab = f"{r['comparison']} {r['label']}"
            if r["status"] == "done":
                col = PALETTE[0] if r["family"] == "primary" else (PALETTE[1] if r["family"] == "aux_fixed128" else PALETTE[6])
                ax.errorbar(100 * r["delta"], y, xerr=[[100 * (r["delta"] - r["delta_ci_lo"])], [100 * (r["delta_ci_hi"] - r["delta"])]],
                            fmt="o", color=col, ms=6, capsize=3, lw=1.5)
                ax.text(min(100 * r["delta"], 13.0), y + 0.3, f"n={int(r['n'])}，改善 {int(r['mcnemar_only_b'])} / 退化 {int(r['mcnemar_only_a'])}，McNemar p={r['mcnemar_p']:.2g}",
                        fontsize=7, color=INK2, ha="center")
            else:
                ax.text(0, y, PENDING, fontsize=8, color=INK2, ha="center", va="center")
            ax.text(-0.02, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks([])
        ax.set_xlabel("ΔRsucc（百分点，b−a；95% 配对 bootstrap CI）")
        ax.set_title("配对 ΔRsucc：蓝=正式 full-test，橙=fixed-128 辅助，紫=诊断", fontsize=9)
        self._foot(fig, "单训练 seed、每题单次采样；fixed-128 的 E0/E1 在 AutoDL、其余在 sulab（EV-02）；27B 不可逐题复现（EV-06）。")
        fig.tight_layout(rect=(0.32, 0.04, 1, 1))
        fig.savefig(self.fig / "fig02_paired_delta_rsucc.png")
        plt.close(fig)

    def _fig_transitions(self):
        if self.trans.empty:
            return
        comps = sorted(set(self.trans["comparison"]))
        fig, axes = plt.subplots(1, len(comps), figsize=(6.2 * len(comps), 5.6))
        axes = np.atleast_1d(axes)
        cats = [c for c in CATEGORIES if c in set(self.trans["from"]) | set(self.trans["to"])]
        for ax, cid in zip(axes, comps):
            g = self.trans[self.trans["comparison"] == cid]
            M = np.zeros((len(cats), len(cats)))
            for _, r in g.iterrows():
                M[cats.index(r["from"]), cats.index(r["to"])] = r["count"]
            ax.imshow(M, cmap="Blues", vmin=0)
            ax.grid(False)
            for i in range(len(cats)):
                for j in range(len(cats)):
                    if M[i, j]:
                        ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=7, color="white" if M[i, j] > M.max() / 2 else INK)
            zh = [CATEGORY_LABELS_ZH[c] for c in cats]
            ax.set_xticks(range(len(cats)), zh, rotation=60, ha="right", fontsize=7)
            ax.set_yticks(range(len(cats)), zh, fontsize=7)
            a, b = g.iloc[0]["a"], g.iloc[0]["b"]
            ax.set_xlabel(f"{b} 主类别")
            ax.set_ylabel(f"{a} 主类别")
            ax.set_title(f"{cid}：{a}→{b} 同题错误类别迁移（n=1343，正式）")
        self._foot(fig, "分类：src/analysis/error_taxonomy.py（依赖结果，只作描述）。")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(self.fig / "fig03_taxonomy_transitions.png")
        plt.close(fig)

    def _fig_slices(self):
        S = self.S
        formal_full = [k for k, e in self.d.exps.items() if e["task_set"] == "full1343" and e["identity"] == "formal"]
        dims = list(dict.fromkeys(S["dimension"]))
        fig, axes = plt.subplots(1, len(dims), figsize=(4.2 * len(dims), 4.2), gridspec_kw={"width_ratios": [max(2, (S["dimension"] == d).sum()) for d in dims]})
        for ax, dim in zip(axes, dims):
            g = S[S["dimension"] == dim].reset_index(drop=True)
            w = 0.8 / len(formal_full)
            for i, k in enumerate(formal_full):
                x = np.arange(len(g)) + (i - (len(formal_full) - 1) / 2) * w
                ax.bar(x, g[f"{k}_r_succ"], w * 0.92, color=PALETTE[i], label=k,
                       yerr=[g[f"{k}_r_succ"] - g[f"{k}_ci_lo"], g[f"{k}_ci_hi"] - g[f"{k}_r_succ"]], error_kw={"lw": 0.6, "ecolor": INK2})
            ax.set_xticks(range(len(g)), [f"{v}\n(n={n})" for v, n in zip(g["value"], g["n"])], fontsize=6.5,
                          rotation=45 if dim == "domain" else 0, ha="right" if dim == "domain" else "center")
            ax.set_title(g.iloc[0]["dimension_zh"], fontsize=8.5)
            ax.set_ylim(0, 0.6)
        axes[0].set_ylabel("Rsucc（95% bootstrap CI）")
        axes[0].legend(frameon=False, fontsize=8)
        self._foot(fig, "正式 full-test；切片为探索性描述，未做跨切片的总体校正（表中给维度内 Holm）。")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(self.fig / "fig04_slices_task_features.png")
        plt.close(fig)

    def _fig_behavior(self):
        keys = [k for k in ("E0", "E1", "E3") if k in self.feat]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        bins = np.arange(0.5, 31.5, 1)
        for i, k in enumerate(keys):
            axes[0].hist(self.d.frames[k]["steps"], bins=bins, histtype="step", lw=1.6, color=PALETTE[i], label=f"{k}（n={len(self.d.frames[k])}）")
        hist = json.loads((ROOT / self.d.cfg["teacher_audit"] / "distributions.json").read_text())["frozen_steps_hist"]
        xs = sorted(int(x) for x in hist)
        axes[0].step(xs, [hist[str(x)] * 1343 / 2659 for x in xs], where="mid", color=INK2, ls="--", lw=1.2, label="Teacher 冻结示范（按 1343 缩放）")
        axes[0].set_xlabel("轨迹步数")
        axes[0].set_ylabel("题数")
        axes[0].set_title("步数分布（依赖结果，描述）")
        axes[0].legend(frameon=False, fontsize=7)
        feats = ["clicked_target", "first_product_is_target", "bought", "looping"]
        zh = ["点开过目标商品", "首个点击即目标", "完成购买", "重复动作≥3"]
        w = 0.8 / len(keys)
        for i, k in enumerate(keys):
            v = [self.feat[k][f].astype(float).mean() for f in feats]
            axes[1].bar(np.arange(len(feats)) + (i - (len(keys) - 1) / 2) * w, v, w * 0.92, color=PALETTE[i], label=k)
        axes[1].set_xticks(range(len(feats)), zh)
        axes[1].set_ylim(0, 1)
        axes[1].set_title("行为指标（全部 1343 题的比例）")
        axes[1].legend(frameon=False, fontsize=8)
        st = STATUS_ORDER
        for i, k in enumerate(keys):
            df = self.d.frames[k]
            v = [(df["status"] == s).mean() for s in st]
            axes[2].bar(np.arange(len(st)) + (i - (len(keys) - 1) / 2) * w, v, w * 0.92, color=PALETTE[i], label=k)
        axes[2].set_xticks(range(len(st)), ["成功", "买错", "无效动作", "格式错误", "超步", "超上下文"])
        axes[2].set_title("终止状态比例")
        self._foot(fig, "正式 full-test（sulab）；Teacher 为 TRAIN 冻结 2659 条成功示范（不同任务，仅分布参照，不配对）。")
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(self.fig / "fig05_behavior.png")
        plt.close(fig)

    def _fig_training(self):
        ta = ROOT / self.d.cfg["training_audit"]
        g = pd.read_csv(ta / "grpo_steps.csv")
        g = g[g["present"] == True]  # noqa: E712
        dr = pd.read_csv(ta / "grpo_lora_drift.csv")
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        names = {"direct": "Direct（Base 起点）", "sft_init": "SFT-init"}
        for i, (route, lab) in enumerate(names.items()):
            s = g[g["route"] == route].sort_values("step")
            if s.empty:
                continue
            axes[0, 0].plot(s["step"], s["reward_mean"], color=PALETTE[i], lw=1, alpha=0.35)
            axes[0, 0].plot(s["step"], s["reward_mean"].rolling(5, center=True, min_periods=1).mean(), color=PALETTE[i], label=f"{lab}（5 步滑动）")
            axes[0, 1].plot(s["step"], s["zero_variance_group_fraction"], color=PALETTE[i], label=lab, marker="o", ms=2.5, lw=1)
            axes[1, 0].plot(s["step"], s["trl_grad_norm"], color=PALETTE[i], label=lab, lw=1.2)
            d = dr[dr["route"] == route].sort_values("checkpoint")
            axes[1, 1].plot(d["checkpoint"], d["deltaW_change_vs_init_fro"], color=PALETTE[i], label=lab, marker="o", ms=3)
        axes[0, 0].set_title("TRAIN rollout reward（r_strict 均值，每步 64 条）")
        axes[0, 1].set_title("零方差组比例（每步 8 组）")
        axes[1, 0].set_title("grad_norm（TRL 记录）")
        axes[1, 1].set_title("LoRA 有效权重相对起点漂移 ‖ΔW‖_F")
        for ax in axes.flat:
            ax.set_xlabel("有效 update")
            ax.legend(frameon=False, fontsize=7)
        self._foot(fig, "数据：training_audit/grpo_steps.csv、grpo_lora_drift.csv；两路线共用 400 组任务调度；TRAIN 奖励含未设种子的价格随机（TR-04/EA-03）；"
                        "Direct 43–50 步跨设备（TR-02）。SFT adapter 自身 ‖ΔW‖_F≈1.64，供量级对照。")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(self.fig / "fig06_grpo_training.png")
        plt.close(fig)
        sl = pd.read_csv(ta / "sft_loss_curves.csv")
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for i, (run, s) in enumerate(sl.groupby("run", sort=False)):
            axes[0].plot(s["step"], s["loss"], color=PALETTE[i], marker="o", ms=2.5, lw=1.4, label=run)
            axes[1].plot(s["epoch"], s["loss"], color=PALETTE[i], marker="o", ms=2.5, lw=1.4, label=run)
        axes[0].set_xlabel("optimizer update")
        axes[1].set_xlabel("epoch")
        for ax in axes:
            ax.set_ylabel("训练 loss（每 10 步记录）")
            ax.legend(frameon=False, fontsize=8)
        axes[0].set_title("SFT 训练 loss：按 update")
        axes[1].set_title("SFT 训练 loss：按 epoch")
        self._foot(fig, "数据：training_audit/sft_loss_curves.csv；E1 在 AutoDL RTX PRO 6000，SFT-25/50 在 sulab；三档同超参，LR 衰减 horizon=各自步数。")
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(self.fig / "fig07_sft_loss.png")
        plt.close(fig)

    def _fig_dose(self):
        D = self.D
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        x = D["examples"].to_numpy()
        for ax, which, title in ((axes[0], "fixed", "fixed-128（辅助）"), (axes[1], "full", "full-test 1343（正式）")):
            for _, r in D.iterrows():
                if pd.isna(r.get(f"{which}_r_succ")):
                    ax.annotate("待补", (r["examples"], 0.02), ha="center", fontsize=8, color=INK2)
                    continue
                dev = str(r[f"{which}_devices"])
                mk = "s" if "AutoDL" in dev else "o"
                ax.errorbar(r["examples"], r[f"{which}_r_succ"], yerr=[[r[f"{which}_r_succ"] - r[f"{which}_r_succ_ci_lo"]], [r[f"{which}_r_succ_ci_hi"] - r[f"{which}_r_succ"]]],
                            fmt=mk, color=PALETTE[0], ms=7, capsize=3)
                ax.annotate(f"{r[f'{which}_r_succ']:.3f}\n{int(r['updates'])} upd", (r["examples"], r[f"{which}_r_succ_ci_hi"] + 0.01), ha="center", fontsize=7, color=INK2)
            ax.set_xticks(x, [f"{int(v)}" for v in x])
            ax.set_xlabel("SFT 样本数（0=Base；4 epoch，updates 同比例变化）")
            ax.set_ylim(0, 0.5)
            ax.set_title(title)
        axes[0].set_ylabel("Rsucc（95% bootstrap CI）")
        if not self.partial_ref.empty:
            txt = "；".join(f"{r['partial_experiment']} 部分[{r['n']}题] {r.get(r['partial_experiment'] + '_r_succ', float('nan')):.3f}"
                           f" vs 同题 E0 {r.get('E0_r_succ', float('nan')):.3f}/E1 {r.get('E1_r_succ', float('nan')):.3f}"
                           for _, r in self.partial_ref.iterrows() if r["partial_experiment"] != "E2")
            axes[1].text(0.02, 0.97, "部分覆盖同题子集（描述性）：\n" + txt.replace("；", "\n"), transform=axes[1].transAxes, va="top", fontsize=7, color=INK2)
        self._foot(fig, "方块=AutoDL RTX PRO 6000，圆点=sulab RTX 4090 D（EV-02 跨设备）；数据量与 update 数、训练设备同时变化，不能单独归因于数据量。")
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(self.fig / "fig08_sft_dose.png")
        plt.close(fig)

    def _fig_noise(self):
        N = self.N
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(N) + 1.4))
        ys = list(range(len(N)))[::-1]
        for y, (_, r) in zip(ys, N.iterrows()):
            col = PALETTE[1] if r["kind"].startswith("同模型") else PALETTE[0]
            ax.errorbar(100 * r["discordance_rate"], y, xerr=[[100 * (r["discordance_rate"] - r["disc_ci_lo"])], [100 * (r["disc_ci_hi"] - r["discordance_rate"])]],
                        fmt="o", color=col, capsize=3, ms=6)
            lab = (f"{r['model_a']} 换 seed（n={r['n']}，{'同设备' if r['same_device'] else '跨设备'}）" if r["kind"].startswith("同模型")
                   else f"{r['model_a']} vs {r['model_b']}（n={r['n']}）")
            ax.text(-0.02, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8)
        ax.set_yticks([])
        ax.set_xlabel("Rsucc 逐题不一致率（%，Wilson 95% CI）")
        ax.set_title("噪声基线：橙=同一模型换 seed，蓝=不同模型同 seed")
        self._foot(fig, "同模型对：fixed-128 与 full-test 同题（seed 不同，EV-03/EV-15）；E0/E1 的 fixed-128 在 AutoDL。")
        fig.tight_layout(rect=(0.3, 0.05, 1, 1))
        fig.savefig(self.fig / "fig09_noise_baseline.png")
        plt.close(fig)

    def _fig_q4(self):
        Q = self.Q4
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        idcol = {"aux": PALETTE[0], "diagnostic": PALETTE[6]}
        for i, (_, r) in enumerate(Q.iterrows()):
            axes[0].errorbar(i, r["r_succ"], yerr=[[r["r_succ"] - r["r_succ_ci_lo"]], [r["r_succ_ci_hi"] - r["r_succ"]]], fmt="s" if "AutoDL" in r["devices"] else "o",
                             color=idcol[r["identity"]], capsize=3, ms=6)
            axes[1].bar(i, r["turn_cap_rate"], color=idcol[r["identity"]], width=0.6)
        labs = [e.replace("@128", "") for e in Q["experiment"]]
        for ax in axes:
            ax.set_xticks(range(len(Q)), labs, rotation=35, ha="right", fontsize=8)
        axes[0].set_ylabel("Rsucc（n=128，95% bootstrap CI）")
        axes[0].set_title("fixed-128：蓝=辅助，紫=诊断（1024 tok）")
        axes[1].set_ylabel("触及生成上限的回合比例")
        axes[1].set_title("逐回合截断率（responses.jsonl）")
        self._foot(fig, "方块=AutoDL，圆点=sulab；27B 为 vLLM FP8，未传 seed，不可逐题复现（EV-06）；1024-token 改变预算，不与 512 同口径对照。")
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(self.fig / "fig10_q4_fixed128_reference.png")
        plt.close(fig)

    # ---- 11. 证据索引与 stats
    def claims(self) -> None:
        pt = self.paired_t.set_index(["comparison", "metric"])
        mm = self.main.set_index("experiment")
        st = self.stats

        def pc(cid, m="r_succ"):
            if (cid, m) not in pt.index or pt.loc[(cid, m), "status"] != "done":
                return None
            return pt.loc[(cid, m)]

        rows = []

        def add(cid, text, ref, method, cred, lim, todo):
            rows.append({"claim_id": cid, "结论": text, "数据/代码引用": ref, "方法": method, "可信度": cred, "限制": lim, "待验证问题": todo})

        c1, c2 = pc("C1"), pc("C2")
        if c1 is not None:
            add("CL-01", f"SFT 使 full-test Rsucc 从 {c1['a_mean']:.4f} 升至 {c1['b_mean']:.4f}（Δ={100 * c1['delta']:+.2f}pp，95% CI [{100 * c1['delta_ci_lo']:.2f}, {100 * c1['delta_ci_hi']:.2f}]；"
                f"改善 {int(c1['mcnemar_only_b'])} / 退化 {int(c1['mcnemar_only_a'])}，McNemar p={c1['mcnemar_p']:.2g}）",
                "analysis/tables/paired_comparisons.csv C1；paired_long.csv.gz", "配对 bootstrap(10000,seed0)+精确 McNemar，Bonferroni 族 m=7", "高",
                "单训练 seed、每题单次采样；只说明这两个固定模型在本 TEST 上的差异", "跨 seed 训练稳定性")
        if c2 is not None:
            n = self.N
            nb = st["noise"]["pooled_same_device"]
            add("CL-02", f"SFT-init GRPO 相对 SFT 的 full-test Rsucc 差 Δ={100 * c2['delta']:+.2f}pp（CI [{100 * c2['delta_ci_lo']:.2f}, {100 * c2['delta_ci_hi']:.2f}]，"
                f"改善 {int(c2['mcnemar_only_b'])} / 退化 {int(c2['mcnemar_only_a'])}，McNemar p={c2['mcnemar_p']:.2g}）；未检出差异，不等于等效",
                "paired_comparisons.csv C2；noise_baseline.csv", "同上", "高（对“未检出”）",
                f"同模型换 seed 的逐题翻转率约 {100 * nb['rate']:.1f}%（同设备合并），两模型差异落在单次采样噪声量级内；CI 宽度不足以排除 ±2–3pp 的真实差异",
                "多 seed 重评 E1/E3 同题，估计题内方差后再检验")
        sim = st.get("same_seed_similarity", {}).get("E1_E3")
        if sim:
            add("CL-03", f"E3 与 E1 在相同逐题 seed 下有 {sim['identical_trajectories']}/{sim['n']} 题整条输出逐 token 相同、{sim['identical_actions']} 题动作序列相同；"
                "GRPO 对 SFT 策略的改变很小", "paired_long.csv.gz E1_E3__identical_trajectory；training_audit/grpo_lora_drift.csv（‖ΔW‖≈0.0125 vs SFT 1.64）",
                "逐轮 token_ids 哈希比较（最后一次尝试）", "高（事实）", "同 seed 下的可复现性依赖同设备逐 token 确定性（EV-11）",
                "在不同 seed 下比较两模型的行为分布")
        add("CL-04", "Base 的主要失败是过程失败（无效动作、30 步循环），SFT 主要修复这些过程失败；SFT 后剩余失败以“买错属性/规格”为主",
            "tables/error_taxonomy_counts.csv、taxonomy_transitions.csv、fig03", "src/analysis/error_taxonomy.py 主类别 + 同题迁移矩阵",
            "中高（描述性，分类依赖结果）", "分类规则启发式；无 Observation 原文（EV-05），无法判断当时页面是否提供足够信息", "重放部分轨迹取回页面后人工核对")
        b = self.beh.set_index(["experiment", "subset"])
        if ("E1", "成功轨迹") in b.index:
            e1s = b.loc[("E1", "成功轨迹")]
            add("CL-05", f"SFT 学到 Teacher 的“直达路径”：E1 成功轨迹平均 {e1s['steps']:.2f} 步、单次搜索占 {100 * e1s['share_single_search']:.1f}%、"
                f"首个点击即目标 {100 * e1s['first_product_is_target_given_click']:.1f}%（Teacher 冻结示范 4.73 步 / 94.5% / 97.5%）",
                "tables/behavior_summary.csv；teacher_audit/distributions.json", "动作序列程序化分类（与 teacher_audit 同口径）", "中（分布比较，不同任务集）",
                "Teacher 在 TRAIN、学生在 TEST，不配对；成功轨迹本身有选择偏差", "按首页目标排名分层比较（需重放取 Observation）")
        if any(self.d.exps[k]["identity"] != "formal" for k in ("SFT-25", "SFT-50")):
            add("CL-06", f"SFT 数据量：fixed-128 上 0/665/1330/2659 条对应 Rsucc 单调上升，但 SFT-25/50 的 full-test 尚不完整 {PENDING}；"
                "数据量与 update 数（84/168/336）、训练设备同时变化",
                "tables/sft_dose.csv、fig08；training_audit/sft_runs.csv", "聚合值 + bootstrap CI；fixed-128 SFT-25→50 同设备配对（A2）", "低–中（当前）",
                "fixed-128 n=128 CI 宽；E1 fixed-128 在 AutoDL（EV-02）", "full-test 完整后重跑 C5–C7")
        else:
            cs = [pc(k) for k in ("C5", "C6", "C7")]
            txt = "；".join(f"{n} Δ={100 * c['delta']:+.2f}pp（CI [{100 * c['delta_ci_lo']:.2f}, {100 * c['delta_ci_hi']:.2f}]，p={c['mcnemar_p']:.2g}）"
                           for n, c in zip(("0→25%", "25%→50%", "50%→100%"), cs))
            add("CL-06", f"SFT 数据量（full-test，n=1343，评测同为 sulab）：0/665/1330/2659 条的 Rsucc 单调上升；{txt}；增益集中在 50%→100%",
                "paired_comparisons.csv C5–C7；tables/sft_dose.csv、fig08；training_audit/sft_runs.csv", "配对 bootstrap + McNemar，Holm 族 m=7",
                "高（总分差异）；低（归因于数据量）", "数据量与 update 数（84/168/336）同比例变化，E1 训练设备不同，单训练 seed；不能写成 scaling law", "固定 update 数只变数据量的对照训练")
        if self.d.exps["E2"]["identity"] != "formal":
            add("CL-07", f"Direct GRPO 的 full-test 结果 {PENDING}；现有 [0,506) Ascend 部分仅作同题子集描述", "tables/paired_partial_subset_descriptive.csv（C3/C4）",
                "—", "待定", "EV-01 后端与题号区间混杂", "补跑完成后重跑 C3/C4/D1")
        else:
            c3, c4 = pc("C3"), pc("C4")
            add("CL-07", f"Direct GRPO 相对 Base Δ={100 * c3['delta']:+.2f}pp（CI [{100 * c3['delta_ci_lo']:.2f}, {100 * c3['delta_ci_hi']:.2f}]，p={c3['mcnemar_p']:.2g}）；"
                f"SFT-init vs Direct Δ={100 * c4['delta']:+.2f}pp", "paired_comparisons.csv C3/C4", "配对 bootstrap + McNemar", "中", "mixed-backend（EV-01）", "后端敏感性抽样")
        g = pd.read_csv(ROOT / self.d.cfg["training_audit"] / "grpo_paired_steps.csv")
        add("CL-08", f"训练分布上 SFT-init 路线每步 rollout reward 都高于 Direct（50/50 步，平均差 {g['diff_reward_mean_sft_minus_direct'].mean():+.3f}）；"
            "Direct 训练 reward 无可分辨的持续增长", "training_audit/grpo_paired_steps.csv、grpo_steps.csv、findings TR-05/TR-06；fig06",
            "同调度逐步配对差；OLS 斜率（training_audit）", "高（训练指标事实）", "TRAIN 奖励含环境价格随机（TR-04/EA-03）；无逐轨迹记录（TR-08）",
            "固定 TRAIN 价格种子后重复短程训练")
        add("CL-09", "GRPO 收益小的解释并列（学习信号弱/零方差组、LR 小+50 步预算、奖励噪声、格式不一致 EA-01/02、算法实为组内标准化 REINFORCE EA-06），现有数据不能区分",
            "training_audit findings TR-05/07；engineering_audit EA-01/02/03/06", "证据汇总（见 README Q3 表）", "—（假设集合）", "无逐轨迹/逐组记录", "见 README Q3 各条可证伪条件")
        q = self.Q4.set_index("experiment")
        if "27B-ref@128" in q.index:
            r, dg = q.loc["27B-ref@128"], q.loc["27B-1024diag@128"]
            add("CL-10", f"27B（512 tok）fixed-128 Rsucc {r['r_succ']:.3f}，回合截断率 {100 * r['turn_cap_rate']:.1f}%；放宽到 1024 tok 后 {dg['r_succ']:.3f}、截断率 {100 * dg['turn_cap_rate']:.1f}%，"
                "与“512-token 预算截断 27B 的长 Thought、导致格式失败”一致", "tables/q4_fixed128_reference.csv、fig10", "聚合值 + bootstrap CI + 逐回合截断统计", "中",
                "27B 不可逐题复现（EV-06）；1024 为诊断身份；n=128", "固定 seed 的 vLLM 重跑")
        nb = st["noise"]["pooled_same_device"]
        e1n = self.N[(self.N["model_a"] == "E1") & (self.N["model_b"] == "E1@128")]
        e1txt = (f"；E1 自身（跨设备）为 {100 * e1n.iloc[0]['discordance_rate']:.1f}%（n={int(e1n.iloc[0]['n'])}），对应约 {e1n.iloc[0]['implied_null_sd_pp_n1343']:.2f}pp"
                 if len(e1n) else "")
        add("CL-11", f"单次采样噪声大：同模型换 seed 的逐题 Rsucc 翻转率（SFT-25/50 同设备合并）{100 * nb['rate']:.1f}%（Wilson [{100 * nb['wilson'][0]:.1f}, {100 * nb['wilson'][1]:.1f}]），"
            f"对应 n=1343 时配对差的“同模型”标准差约 {nb['implied_null_sd_pp_n1343']:.2f}pp{e1txt}", "tables/noise_baseline.csv；eval_audit EV-03", "fixed-128 与 full-test 同题对照；Wilson CI",
            "中", "仅 SFT-25/50 同设备；fixed-128 题非随机抽样的 full 子集", "同设备多 seed 重评")
        ov = st.get("grpo_schedule_sft_overlap")
        if ov:
            add("CL-12", f"GRPO 400 个 TRAIN 任务中 {ov['in_sft_frozen']} 个（{100 * ov['in_sft_frozen'] / ov['tasks']:.1f}%）是 SFT 冻结示范的任务（Teacher 成功过、SFT 见过示范）；"
                f"逐步 reward 与“见过”任务数正相关，但 Direct 同样正相关（r={ov['direct_reward_mean']['pearson_r_vs_n_seen']:.2f} vs SFT-init {ov['sft_init_reward_mean']['pearson_r_vs_n_seen']:.2f}），"
                f"两路线差值几乎不相关（r={ov['diff_sft_minus_direct']['pearson_r_vs_n_seen']:.2f}）——更像任务易度效应而非记忆效应",
                "tables/grpo_schedule_sft_overlap.csv；teacher_audit/task_outcomes.csv；training_audit/grpo_steps.csv", "任务 ID 集合求交 + 逐步相关（n=50 步）",
                "事实（重叠）高；解释低", "无逐组 reward（TR-08），只能用每步 8 任务的聚合量；冻结任务由 Teacher 成功筛选，天然偏易",
                "需主 Agent 复核；若有逐组 reward，可直接比较见过/未见过任务的组内成功率与优势")
        C = pd.DataFrame(rows)
        C.to_csv(self.out / "claims.csv", index=False)
        log(f"claims.csv {len(C)} 条")

    def finish(self) -> None:
        self.stats["inputs_sha256"] = self.d.input_hashes
        self.stats["config_sha256"] = hashlib.sha256(self.d.cfg_path.read_bytes()).hexdigest()
        self.stats["identities"] = {k: e["identity"] for k, e in self.d.exps.items()}
        self.stats["pending"] = [k for k, e in self.d.exps.items() if e["identity"] == "partial"]
        (self.out / "stats.json").write_text(json.dumps(_jsonable(self.stats), ensure_ascii=False, indent=1) + "\n")
        log("stats.json 完成")


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "scripts/phase1_final/analysis_runs.json")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/results/phase1_final/analysis")
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    d = Data(cfg, args.config)
    d.load()
    a = Analysis(d, args.out)
    a.selfcheck()
    a.main_table()
    a.paired()
    a.behavior()
    a.paired_long()
    a.slices()
    a.noise()
    a.sft_dose()
    a.q4()
    a.grpo_overlap()
    a.examples()
    a.figures()
    a.claims()
    a.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
