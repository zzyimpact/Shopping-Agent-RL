#!/usr/bin/env python3
"""WP04 Agent 行为诊断与 Badcase Bank（Phase I 收尾，只读、参数化、可重跑）。

输入（只读）：
- 各评测运行的 ``eval/{episodes,responses,errors}.jsonl``（recv 下解包目录）；
- TEST / fixed-128 任务清单（领域、类目）；
- Teacher 原始采集 ``attempts/*.json``（TRAIN 任务，只做独立对照，不与学生配对）；
- 可选：``<out>/semantic_review.jsonl``（Agent 语义审查结果，按 badcase_id 合并）。

输出（``--out``）：
- ``per_episode_features.csv.gz``  每模型每题的程序化特征与规则标签；
- ``capability_profile.csv``        每模型能力画像（同题集口径）；
- ``business_metrics.csv``          业务/成本指标（只用实测值）；
- ``pair_sets.csv``                 同题对照集合成员与代表性样本标记；
- ``badcase_bank.jsonl``            Badcase Bank（失败全量 + evaluator 可疑成功）；
- ``teacher_profile.csv``           Teacher（TRAIN）独立画像；
- ``summary.json``                  报告引用的全部数字；
- ``review_packet.jsonl``（``--review-packet`` 时）供语义审查阅读的抽样轨迹摘录。

依据（事实）：
- task_id 即目标商品 ASIN：``scripts/remote_teacher_env_service.py`` reset 中
  ``selected = [p for p in products if str(p.get("asin")) == task_id]``；
  因此“是否进入目标商品页”= 动作序列中是否出现 ``click[<task_id>]``（只证明点过，不证明看到/理解）。
- 页面状态机：由 Teacher 原始 policy_observations 中“搜索功能是否可用/可点击的按钮”经验得到
  （SEARCH → search → RESULTS → 商品ID → ITEM → description/features/reviews → SUB；
  ``< prev`` SUB→ITEM、ITEM→RESULTS、RESULTS 第 n>1 页→上一页；``back to search`` → SEARCH）。
- 评测中任一无效/格式错误动作立即终止 episode（``src/training/rollout.py``，EA-08）。

E2 新数据（sulab 补跑，responses 每轮带 ``policy_observation``）到达后，用 ``--run`` 追加分段重跑，
见 README “重跑”。有 Observation 的运行会额外计算目标商品是否曝光、指令文本等。
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import gzip
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from analysis.error_taxonomy import classify_episode  # noqa: E402  复用已有终局主类别，避免口径冲突
from rewards.shopsim_reward import METRIC_KEYS  # noqa: E402
from rollout.protocol import trace_visible_action  # noqa: E402

DEFAULT_RECV = Path("/data/ubuntu/hongfei_1/phase1-closeout/recv")
DEFAULT_OUT = REPO / "experiments/results/phase1_final/diagnosis"
TEACHER_ATTEMPTS = ("phase1-final-audit-handoff-v1/x/teacher-raw-collection/data/teacher_raw/single_persona/"
                    "formal-20260909T035508Z-17af7151/attempts")

# ---------------------------------------------------------------------------
# 运行登记。每个实验由若干分段组成：(相对 recv 的 run 目录, 起, 止)；None 表示不截断。
# 与 eval_audit/REGISTRY 的 canonical 行一致。新补跑分段用 --run 追加，用 --drop 去掉默认分段。
# ---------------------------------------------------------------------------
T004 = "t004-full-test-v1/x"
T014 = "t014-grpo-fulltest-handoff-v1/x"
FIX = "t005-t014-fixed128-v1/x"
_EVAL = "autodl-root/root/autodl-tmp/shop-rl-eval/runs"
T15D = f"phase1-final-closeout-v1/x/direct-grpo-final-fulltest-1343/{_EVAL}"
T15S = f"phase1-final-closeout-v1/x/sft-subsets-fulltest-1343/{_EVAL}"
DEFAULT_RUNS: list[dict[str, Any]] = [
    dict(exp="E0", task_set="full1343", role="core",
         shards=[(f"{T004}/sulab-base-full-single_persona-seed1-merged/sulab-base-full-single_persona-seed1-merged/run", None, None)]),
    dict(exp="E1", task_set="full1343", role="core",
         shards=[(f"{T004}/sulab-sft-full-single_persona-seed1-merged/sulab-sft-full-single_persona-seed1-merged/run", None, None)]),
    dict(exp="E2", task_set="full1343", role="core",
         shards=[(f"{T15D}/grpo-direct-final-full-single_persona-seed1-mixed-merged", None, None)]),
    dict(exp="E3", task_set="full1343", role="core",
         shards=[(f"{T014}/sulab-grpo-sft-init-final-full-single_persona-seed1-merged/sulab-grpo-sft-init-final-full-single_persona-seed1-merged/run", None, None)]),
    dict(exp="SFT-25", task_set="full1343", role="ablation",
         shards=[(f"{T15S}/sulab-sft025-full-single_persona-seed1-merged", None, None)]),
    dict(exp="SFT-50", task_set="full1343", role="ablation",
         shards=[(f"{T15S}/sulab-sft050-full-single_persona-seed1-merged", None, None)]),
]
for _exp, _dir in [("E0", "base-single-persona-fixed128-sanitized-post32k-v1"),
                   ("E1", "sft-single-persona-fixed128-sanitized-v1"),
                   ("SFT-25", "e1-sft025-128-single_persona-seed1"),
                   ("SFT-50", "e1-sft050-128-single_persona-seed1"),
                   ("few-shot-2", "sulab-fewshot2-128-single_persona-seed1"),
                   ("E3@ckpt26", "sulab-grpo-sft-init-ckpt26-128-single_persona-seed1"),
                   ("E2@ckpt14", "sulab-grpo-direct-ckpt14-128-single_persona-seed1")]:
    DEFAULT_RUNS.append(dict(exp=_exp, task_set="fixed128", role="aux",
                             shards=[(f"{FIX}/{_dir}/{_dir}/run", None, None)]))
DEFAULT_RUNS.append(dict(exp="27B-ref", task_set="fixed128", role="aux",
                         shards=[("t010-27b-reference-v1/x/sulab-qwen38-27b-fp8-128-single_persona-seed1/"
                                  "sulab-qwen38-27b-fp8-128-single_persona-seed1/run", None, None)]))

MANIFESTS = {"full1343": "t004-full-test-v1/test_single_persona.json",
             "fixed128": "t005-t014-fixed128-v1/eval_128_single_persona.json"}
CORE = ("E0", "E1", "E2", "E3")
BANK_EXPS = CORE  # Badcase Bank 收录的实验（full-test）

NAV_BUTTONS = {"back to search", "next >", "< prev", "description", "features", "reviews",
               "buy now", "attributes"}
QUOTES = {'"', "'", "\u201c", "\u2018", "\u300c"}
SUBPAGE_BUTTONS = {"description", "features", "reviews", "attributes"}
COMPROMISE_RE = re.compile(
    r"(没有|未|并未|无法|没能|不能)(找到|发现|看到|完全|满足|符合|匹配|直接)|不完全|不太符合|不符合|最接近|相对符合|"
    r"替代|退而求其次|虽然.{0,30}(但|不过)|尽管.{0,30}(但|仍)")


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_dir(run_dir: Path) -> Path:
    return run_dir / "eval" if (run_dir / "eval" / "episodes.jsonl").exists() else run_dir


def device_of(run_dir: Path) -> str:
    cfg = run_dir / "config.json"
    mp = ""
    if cfg.exists():
        c = read_json(cfg)
        if c.get("policy_endpoint"):
            return "sulab RTX 4090 D（vLLM FP8）"
        mp = str(c.get("model_path") or "")
    if mp.startswith("/home/sulabuser"):
        return "sulab RTX 4090 D 48GB 单卡"
    if mp.startswith("/root/"):
        return "AutoDL RTX PRO 6000 96GB"
    if mp.startswith("/home/ma-user"):
        return "Ascend 910B4"
    return "未知"


def quantile(xs: list[float], q: float) -> float | None:
    xs = sorted(x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x)))
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] if lo == hi else xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def stable_rank(*parts: Any) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def short(text: str | None, n: int = 120) -> str:
    if not text:
        return ""
    t = re.sub(r"\s+", " ", str(text)).strip()
    return t if len(t) <= n else t[:n] + "…"


def thought_and_action(resp: str | None) -> tuple[str, str]:
    if not resp:
        return "", ""
    r = str(resp).replace("\\n", "\n")
    if "\nAction: " in r:
        th, ac = r.split("\nAction: ", 1)
    else:
        th, ac = r, ""
    th = re.sub(r"^\s*Thought:\s*", "", th.strip())
    return th, ac.strip()


# ---------------------------------------------------------------------------
# 读取运行
# ---------------------------------------------------------------------------
def load_responses(path: Path, wanted: set[int] | None) -> tuple[dict[int, list[dict]], dict[int, int]]:
    """最终尝试的逐轮输出（EV-09：turn 回到 1 或题号变化即新尝试；保留最后一次）。"""
    last: dict[int, list[dict]] = {}
    attempts: dict[int, int] = collections.Counter()
    if not path.exists():
        return last, attempts
    prev_key, prev_turn = None, None
    keep = ("turn", "visible_response", "generated_tokens", "at_token_cap", "context_limit",
            "context_window_cap", "input_tokens_before_generation", "policy_observation", "eos_reached",
            "ended_with_eos", "finish_reason")
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            key = r.get("manifest_index")
            if key is None or (wanted is not None and key not in wanted):
                prev_key, prev_turn = key, r.get("turn") or 0
                continue
            turn = r.get("turn") or 0
            if key != prev_key or (prev_turn is not None and turn <= prev_turn):
                last[key] = []
                attempts[key] += 1
            last[key].append({k: r.get(k) for k in keep if k in r})
            prev_key, prev_turn = key, turn
    return last, attempts


BACKEND_DEVICE = {"Ascend 910B4": "Ascend 910B4", "NVIDIA RTX 4090 D (sulab)": "sulab RTX 4090 D 48GB 单卡"}


def merged_backends(run_dir: Path) -> list[tuple[int, int, str]]:
    """跨后端合并目录的 model_path 已规范化，逐题设备取 merge.json 各段 backend。"""
    p = run_dir / "merge.json"
    if not p.exists():
        return []
    return [(*s["range"], BACKEND_DEVICE[s["backend"]]) for s in read_json(p)["sources"] if s.get("backend")]


def load_run(spec: dict, recv: Path, manifests: dict) -> list[dict]:
    rows = []
    seen = set()
    for rel, lo, hi in spec["shards"]:
        run_dir = recv / rel if not Path(rel).is_absolute() else Path(rel)
        ed = eval_dir(run_dir)
        ep_path = ed / "episodes.jsonl"
        if not ep_path.exists():
            raise SystemExit(f"缺少 {ep_path}")
        device, segs = device_of(run_dir), merged_backends(run_dir)
        eps = []
        with ep_path.open(encoding="utf-8") as fh:
            for ln, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                e = json.loads(line)
                mi = int(e["manifest_index"])
                if (lo is not None and mi < lo) or (hi is not None and mi >= hi):
                    continue
                if mi in seen:
                    raise SystemExit(f"{spec['exp']} 重复 manifest_index {mi}（检查 --run 区间）")
                seen.add(mi)
                e["_source_file"] = str(ep_path.relative_to(recv)) if ep_path.is_relative_to(recv) else str(ep_path)
                e["_source_line"] = ln
                e["_device"] = next((d for a, b, d in segs if a <= mi < b), device)
                eps.append(e)
        resp, attempts = load_responses(ed / "responses.jsonl", {int(e["manifest_index"]) for e in eps})
        infra = 0
        if (ed / "errors.jsonl").exists():
            infra = sum(1 for line in (ed / "errors.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
        for e in eps:
            mi = int(e["manifest_index"])
            e["_turns"] = resp.get(mi, [])
            e["_resp_attempts"] = attempts.get(mi, 0)
            e["_responses_file"] = str((ed / "responses.jsonl").relative_to(recv)) if ed.is_relative_to(recv) else str(ed / "responses.jsonl")
            e["_shard_infra_errors"] = infra
        rows.extend(eps)
    meta = manifests[spec["task_set"]]
    for e in rows:
        m = meta["meta"].get(str(e["task_id"]), {})
        e["_domain"], e["_category"] = m.get("domain", ""), m.get("category", "")
        ids = meta["ids"]
        mi = int(e["manifest_index"])
        if mi >= len(ids) or ids[mi] != str(e["task_id"]):
            raise SystemExit(f"{spec['exp']} idx {mi} 与清单不一致")
    rows.sort(key=lambda e: int(e["manifest_index"]))
    return rows


def load_manifests(recv: Path) -> dict:
    out = {}
    for name, rel in MANIFESTS.items():
        data = read_json(recv / rel)
        items = data["tasks"] if isinstance(data, dict) else data
        out[name] = {"ids": [str(x["task_id"]) for x in items],
                     "meta": {str(x["task_id"]): x for x in items}}
    return out


# ---------------------------------------------------------------------------
# 动作与页面状态机
# ---------------------------------------------------------------------------
def action_kind(action: str) -> tuple[str, str]:
    a = str(action).strip()
    if a.lower().startswith("search["):
        return "search", a[7:-1] if a.endswith("]") else a[7:]
    m = re.match(r"click\[(.*)\]$", a, re.S | re.I)
    if not m:
        return "other", a
    v = m.group(1).strip()
    lv = v.lower()
    if re.fullmatch(r"\d{9,}", v):
        return "product", v
    if lv in NAV_BUTTONS:
        return lv, v
    return "option", v


def norm_query(q: str) -> str:
    """与上游一致：action_arg.lower() 后按空格切分再以单空格拼接送入 Lucene。"""
    return " ".join(str(q).lower().split())


def allowed(page: str, kind: str, results_page: int) -> bool:
    if kind == "search":
        # 上游 SimServer.receive 只要带 keywords 就执行 search_results，与当前页面无关；
        # 服务端 action_valid 对非空 search 恒为 True（remote_teacher_env_service.py step）
        return True
    if kind == "back to search":
        return page in {"RESULTS", "ITEM", "SUB"}
    if kind == "next >":
        return page == "RESULTS"
    if kind == "< prev":
        return page in {"ITEM", "SUB"} or (page == "RESULTS" and results_page > 1)
    if kind == "product":
        return page == "RESULTS"
    if kind in SUBPAGE_BUTTONS or kind in {"buy now", "option"}:
        return page == "ITEM"
    return False


def simulate(actions: list[str]) -> dict[str, Any]:
    """按经验状态机推演页面；返回每步动作前的页面与购买推断。"""
    page, rp, item, q = "SEARCH", 0, None, None
    opts: dict[str, list[str]] = {}
    pages, inconsistent = [], []
    visited: list[tuple[str, int]] = []      # 每次进入结果页的 (规范化查询, 页码)，按步对齐见 page_ctx
    page_ctx: list[tuple[str, int] | None] = []  # 每个动作执行后若处于结果页则为 (查询, 页码)
    clicks: list[tuple[str, int, str]] = []  # (查询, 页码, 商品ID)
    bought, bought_opts = None, []
    for i, a in enumerate(actions):
        k, v = action_kind(a)
        pages.append(page)
        ok = allowed(page, k, rp)
        if not ok:
            inconsistent.append(i)
        if k == "search":
            page, rp, q = "RESULTS", 1, norm_query(v)
        elif k == "back to search" and ok:
            page = "SEARCH"
        elif k == "next >" and ok:
            rp += 1
        elif k == "< prev" and ok:
            page, rp = ("ITEM", rp) if page == "SUB" else ("RESULTS", rp) if page == "ITEM" else ("RESULTS", rp - 1)
        elif k == "product" and ok:
            if q is not None:
                clicks.append((q, rp, v))
            page, item = "ITEM", v
            opts[v] = []
        elif k in SUBPAGE_BUTTONS and ok:
            page = "SUB"
        elif k == "option" and ok and item is not None:
            opts.setdefault(item, []).append(v)
        elif k == "buy now" and ok:
            bought, bought_opts = item, list(opts.get(item, []))
        cur = (q, rp) if page == "RESULTS" and q is not None else None
        page_ctx.append(cur)
        if cur and (not visited or visited[-1] != cur):
            visited.append(cur)
    return {"visited": visited, "page_ctx": page_ctx, "clicks": clicks,"pages": pages, "inconsistent": inconsistent, "bought": bought, "bought_opts": bought_opts,
            "final_page": page, "final_rp": rp}


def loop_stats(actions: list[str]) -> dict[str, Any]:
    longest = run = 0
    for i, a in enumerate(actions):
        run = run + 1 if i and a == actions[i - 1] else 1
        longest = max(longest, run)
    # ABAB 往返：连续窗口内 a[i]==a[i-2] 且 a[i]!=a[i-1]
    osc = best = 0
    for i in range(2, len(actions)):
        if actions[i] == actions[i - 2] and actions[i] != actions[i - 1]:
            osc += 1
            best = max(best, osc)
        else:
            osc = 0
    counts = collections.Counter(actions)
    first_repeat = next((i for i, a in enumerate(actions) if a in actions[:i]), None)
    return {"longest_identical_run": longest, "max_oscillation_run": best,
            "max_repeat_of_one_action": max(counts.values(), default=0),
            "first_repeat_step": None if first_repeat is None else first_repeat + 1,
            "loop_strict": longest >= 3 or best >= 4}


def loop_type(kinds: list[tuple[str, str]]) -> str:
    """循环机制（只看动作类型序列；阈值为经验设定，见 taxonomy.md）。"""
    code = "".join({"search": "S", "product": "P", "option": "O", "back to search": "B", "< prev": "<",
                    "next >": "N", "description": "D", "features": "D", "reviews": "D", "attributes": "D",
                    "buy now": "$"}.get(k, "X") for k, _ in kinds)
    if re.search(r"O{5,}", code):
        return "option_reclick"
    if len(re.findall(r"SB", code)) >= 3 and code.count("P") == 0:
        return "search_back_no_click"
    if len(re.findall(r"D<", code)) >= 3:
        return "detail_page_oscillation"
    if len(re.findall(r"SB", code)) >= 3:
        return "search_back_cycle"
    qs = [v for k, v in kinds if k == "search"]
    if any(qs[i] == qs[i - 1] == qs[i - 2] for i in range(2, len(qs))):
        return "identical_search_repeat"
    if code.count("P") >= 3:
        return "product_hopping"
    return "other"


def malformed_kind(resp: str, cap: bool) -> str:
    r = str(resp or "").replace("\\n", "\n")
    if "\nAction: " not in r:
        return "token_cap_truncated" if cap else "no_action_marker"
    act = r.split("\nAction: ", 1)[1].strip()
    if not act:
        return "empty_action"
    m = re.match(r"(search|click)\[(.*)\]$", act, re.S)
    if m and ("[" in m.group(2) or "]" in m.group(2)):
        return "nested_bracket_option"
    if re.match(r"(search|click)\[", act) and act.count("[") != act.count("]"):
        return "unbalanced_bracket"
    if re.match(r"(search|click)\S", act) and "[" not in act:
        return "fullwidth_or_missing_bracket"
    if "\n" in act:
        return "trailing_text_after_action"
    return "other_noncanonical"


def invalid_kind(kind: str, page: str, results_page: int, quoted: bool = False) -> str:
    if kind == "buy now":
        return "buy_now_on_subpage" if page == "SUB" else f"buy_now_on_{page.lower()}"
    if kind == "option":
        if page == "ITEM":
            return "option_text_quoted" if quoted else "option_text_not_available"
        return f"option_click_on_{page.lower()}"
    if kind == "product":
        return "product_id_not_on_page" if page == "RESULTS" else f"product_click_on_{page.lower()}"
    if kind == "search":
        return "search_without_search_bar"
    if kind == "< prev" and page == "RESULTS" and results_page <= 1:
        return "prev_on_first_results_page"
    if kind in NAV_BUTTONS:
        return f"{kind.replace(' ', '_').replace('<', 'lt').replace('>', 'gt')}_unavailable_on_{page.lower()}"
    return "other"


# ---------------------------------------------------------------------------
# 逐题特征与规则标签
# ---------------------------------------------------------------------------
TAXONOMY = {
    # code: (能力维度, 中文说明, 可修复层, 证据性质)
    "TOOL.MALFORMED": ("Tool use", "输出不符合 Thought/Action 协议，环境未执行", "model/agent", "fact"),
    "TOOL.INVALID": ("Tool use", "动作格式合法但当前页面不可执行，episode 立即终止（EA-08）", "model/agent/eval", "fact"),
    "TOOL.NESTED_BRACKET": ("Tool use / System", "规格文本自带方括号，协议正则无法表达该点击", "system/agent", "fact"),
    "STATE.PAGE_CONFUSION": ("State/Context", "无效动作与推演页面类型不符（如在详情子页点购买/规格），即不清楚当前所在页面", "model/agent", "inference(高)"),
    "TOOL.OPTION_QUOTED": ("Tool use", "规格点击文本外加引号导致不匹配", "model/agent", "fact"),
    "STATE.LOOP": ("State/Context", "连续重复同一动作≥3 或 ABAB 往返≥4；或 30 步/上下文耗尽且识别出循环机制（loop_type）", "model/agent", "fact"),
    "STATE.OPTION_RECLICK": ("State/Context", "连续≥5 次点击规格（选规格后页面无可见变化，模型不知已选中）", "agent/data", "fact(行为)/inference(机制)"),
    "STATE.LEFT_TARGET_AFTER_OPTION": ("State/Context", "在目标商品页选规格后立即离开该商品且最终未买目标", "agent/data", "fact(行为)/inference(机制)"),
    "STATE.CONTEXT_LIMIT": ("State/Context", "对话超出 32k 上下文", "agent/system", "fact"),
    "TERM.NO_PURCHASE": ("Recovery/Termination", "30 步内未购买", "model/agent", "fact"),
    "TERM.BUY_DESPITE_SELF_REPORTED_MISMATCH": ("Recovery/Termination", "购买回合的 Thought 自述未完全满足需求仍购买（模型自述，弱证据）", "model/agent", "weak"),
    "SEARCH.SINGLE_SHOT": ("Search/Planning", "只搜索 1 次且只看 1 个商品即购买错误商品（无比较、无改写）", "data/model", "fact"),
    "SEARCH.NO_REWRITE_AFTER_FAIL": ("Search/Planning", "未买到/买错且全程未改写查询", "data/model", "fact"),
    "RETR_OR_SELECT.TARGET_NEVER_CLICKED": ("Retrieval 或 Grounding（不可区分）", "全程未点击目标商品；无 Observation 时无法区分未检索到与看到未选", "unknown", "fact(结果)/unknown(根因)"),
    "RETRIEVAL.TARGET_NOT_EXPOSED": ("Retrieval", "（有 Observation 时）目标商品从未出现在可点击列表", "data/model/agent", "fact"),
    "SELECT.TARGET_EXPOSED_NOT_CLICKED": ("Grounding/Selection", "目标出现在模型访问过的结果页但未点击（本题 Observation，或跨运行：同查询同页有运行点过目标）", "model/data", "fact/inference(跨运行)"),
    "GROUND.LEFT_TARGET": ("Grounding/Selection", "点过目标商品但最终买了别的或未买", "model/data", "fact"),
    "GROUND.OPTION_ON_TARGET": ("Grounding/Selection", "买的是目标商品（推断）但规格未全对", "model/data/agent", "inference(高)"),
    "GROUND.NO_OPTION_SELECTED": ("Grounding/Selection", "购买前未选择任何规格（违反提示规则 1）", "model/agent", "inference(高)"),
    "GROUND.ATTRIBUTE_NONTARGET": ("Grounding/Selection", "买了非目标商品且属性未全满足", "model/data", "fact"),
    "GROUND.OVER_BUDGET": ("Intent/Persona 或 Grounding", "购买价格超出预算（r_price=0）", "model/agent", "fact"),
    "GROUND.WRONG_CATEGORY": ("Intent/Persona 或 Grounding", "类目错误（r_category=0）", "model/data", "fact"),
    "EVAL.SUCCESS_NONTARGET": ("System/Evaluator", "判成功但购买的不是目标 ASIN（同 TA-06）", "eval", "inference(高)"),
    "EVAL.INVALID_TERMINATES": ("System/Evaluator", "无效动作即终止，上游提示称“页面不会变化”，评测更严（EA-08）", "eval/system", "fact"),
    "SYSTEM.INFRA_RETRY": ("System/Evaluator", "该题曾因基础设施中断重跑（不计模型失败）", "system", "fact"),
    "RECOVERY.RECOVERED": ("Recovery/Termination", "成功且途中返回搜索或看过≥2 个商品（正向）", "—", "fact"),
}

FIX_TABLE = {
    "TOOL.MALFORMED": ("agent:约束解码/动作语法校验后重采样；data:清洗 TA-09 噪声动作", "离线：对失败回合做约束解码重采样的格式合规率；在线：Dev 集小样本对照"),
    "TOOL.INVALID": ("agent:动作前按当前可点击列表校验并重采样（或软失败不终止）；data:加入页面状态感知示范", "同一 checkpoint，开/关动作校验各评一次 Dev 集，比较 invalid 率与 Rsucc"),
    "TOOL.NESTED_BRACKET": ("system:协议对含方括号的规格做转义或按序号点击", "统计受影响题数；修协议后重放这些题"),
    "STATE.PAGE_CONFUSION": ("agent:在 Observation 中显式给出页面类型；data:含详情页往返的示范", "重放 + 页面类型提示的 A/B"),
    "STATE.LOOP": ("agent:重复动作检测与强制换策略；model:恢复示范 SFT", "Dev 集上循环率、max_steps 率对照"),
    "STATE.CONTEXT_LIMIT": ("agent:历史压缩/只保留最近 k 轮页面", "长轨迹子集上对照"),
    "TERM.NO_PURCHASE": ("agent:步数预算提示；data:含终止决策的示范", "max_steps 率与平均步数"),
    "TERM.BUY_DESPITE_SELF_REPORTED_MISMATCH": ("agent:购买前约束核对（自检）→ 继续搜索", "购买前校验开/关对照；只用 Dev"),
    "SEARCH.SINGLE_SHOT": ("data:含比较/改写的示范（TA-08）；agent:至少比较 k 个候选", "Dev 集上首点即买比例与 Rsucc"),
    "SEARCH.NO_REWRITE_AFTER_FAIL": ("data:恢复示范；agent:失败后查询改写模板", "同上"),
    "RETR_OR_SELECT.TARGET_NEVER_CLICKED": ("eval:先补 Observation 日志/重放，区分检索与选择", "TEST 服务重放（经 token 数校验）后重标"),
    "RETRIEVAL.TARGET_NOT_EXPOSED": ("agent:查询改写/翻页；data:检索困难任务示范", "反事实重放：替换查询后续跑"),
    "SELECT.TARGET_EXPOSED_NOT_CLICKED": ("model:候选比较训练；agent:列表比对提示", "重放同状态下改选候选"),
    "GROUND.LEFT_TARGET": ("model/data:商品属性比对示范", "重放 + 语义审查"),
    "GROUND.OPTION_ON_TARGET": ("data:规格选择示范与 hard-case；agent:购买前规格核对", "重放到目标页后只重采规格动作"),
    "GROUND.NO_OPTION_SELECTED": ("agent:未选规格禁止 buy now", "规则拦截开/关对照"),
    "GROUND.ATTRIBUTE_NONTARGET": ("model/data:属性比对", "语义审查 + 重放"),
    "GROUND.OVER_BUDGET": ("agent:价格约束自检", "预算违规率"),
    "GROUND.WRONG_CATEGORY": ("model:意图理解", "语义审查"),
    "EVAL.SUCCESS_NONTARGET": ("eval:按 ASIN 或去重商品族判定", "逐条复核同标题商品"),
    "EVAL.INVALID_TERMINATES": ("eval:报告“容错评测”敏感性指标（无效动作不终止，k 次上限）", "在 Dev 上双口径评测"),
    "SYSTEM.INFRA_RETRY": ("system:日志完整性（EV-10）", "—"),
}


def episode_features(spec: dict, e: dict) -> dict[str, Any]:
    acts = [str(a) for a in e.get("actions") or []]
    kinds = [action_kind(a) for a in acts]
    task = str(e["task_id"])
    sim = simulate(acts)
    lp = loop_stats(acts)
    m = {k: float((e.get("reward_metrics") or {}).get(k, 0.0)) for k in METRIC_KEYS}
    cls = classify_episode(e)
    status = e["status"]
    turns = e["_turns"]
    searches = [v for k, v in kinds if k == "search"]
    products = [v for k, v in kinds if k == "product"]
    target_steps = [i + 1 for i, (k, v) in enumerate(kinds) if k == "product" and v == task]
    rewrites = sum(1 for i in range(1, len(searches)) if searches[i] != searches[i - 1])
    # 失败动作：invalid 时一般已追加在 actions 末尾；异常路径则取最后一轮输出
    fail_action, fail_page, inv_kind, mal_kind = "", "", "", ""
    last_resp = turns[-1]["visible_response"] if turns else ""
    if status == "invalid_action":
        _, ext = thought_and_action(last_resp)
        if acts and (not ext or ext == acts[-1] or trace_visible_action(last_resp)["extracted_action"].strip() == acts[-1]):
            fail_action, fail_page = acts[-1], sim["pages"][-1]
            pre = simulate(acts[:-1])
            fk, fv = action_kind(fail_action)
            inv_kind = invalid_kind(fk, pre["final_page"], pre["final_rp"], quoted=fv[:1] in QUOTES)
        else:
            fail_action = trace_visible_action(last_resp)["extracted_action"].strip()
            fail_page = sim["final_page"]
            inv_kind = "rejected_before_step:" + invalid_kind(action_kind(fail_action)[0], fail_page, sim["final_rp"])
    elif status == "malformed_action":
        fail_action = trace_visible_action(last_resp)["extracted_action"].strip()
        mal_kind = malformed_kind(last_resp, bool(turns and turns[-1].get("at_token_cap")))
    # 历史动作中的状态机不一致（不含末尾失败动作）
    hist_incons = [i for i in sim["inconsistent"] if not (status == "invalid_action" and i == len(acts) - 1)]
    finished = m["r_finish"] == 1.0
    bought = sim["bought"] if finished else None
    final_opts = sim["bought_opts"] if finished else []
    # 购买回合 Thought
    buy_thought = ""
    if finished and turns:
        buy_thought, _ = thought_and_action(turns[min(len(turns), len(acts)) - 1]["visible_response"])
    gen_tokens = [t.get("generated_tokens") or 0 for t in turns]
    # Observation（仅新 E2 等带 policy_observation 的运行）
    obs = [t.get("policy_observation") for t in turns]
    obs_avail = bool(turns) and all(isinstance(o, str) and o for o in obs)
    target_exposed_turn = None
    instruction = ""
    if obs_avail:
        instruction = obs[0].split("\n\n搜索功能是否可用", 1)[0]
        for i, o in enumerate(obs):
            mm = re.search(r"可点击的按钮: (\[.*\])\s*$", o, re.S)
            if mm and task in mm.group(1):
                target_exposed_turn = i + 1
                break
    # 在目标商品页点过规格后，下一动作即离开该商品（< prev / back to search / search）且最终未买目标
    left_after_opt = False
    cur = None
    for i, (k, v) in enumerate(kinds):
        if k == "product":
            cur = v
        if k == "option" and cur == task and i + 1 < len(kinds) and kinds[i + 1][0] in ("< prev", "back to search", "search"):
            left_after_opt = True
    if bought == task:
        left_after_opt = False
    f = {
        "experiment": spec["exp"], "task_set": spec["task_set"], "role": spec["role"],
        "manifest_index": int(e["manifest_index"]), "task_id": task, "episode_seed": e.get("episode_seed"),
        "domain": e["_domain"], "category": e["_category"], "device": e["_device"],
        "status": status, **{k: m[k] for k in METRIC_KEYS},
        "outcome_primary": cls["primary"], "mismatched_dimensions": "+".join(cls["mismatched_dimensions"]),
        "steps": len(acts), "generation_count": e.get("generation_count"),
        "n_search": len(searches), "n_distinct_search": len(set(searches)), "n_query_rewrites": rewrites,
        "n_repeat_search": len(searches) - len(set(searches)),
        "n_click": sum(1 for k, _ in kinds if k != "search"),
        "n_product_click": len(products), "n_distinct_products": len(set(products)),
        "n_option_click": sum(1 for k, _ in kinds if k == "option"),
        "n_detail_view": sum(1 for k, _ in kinds if k in SUBPAGE_BUTTONS),
        "n_next_page": sum(1 for k, _ in kinds if k == "next >"),
        "n_prev": sum(1 for k, _ in kinds if k == "< prev"),
        "n_back_to_search": sum(1 for k, _ in kinds if k == "back to search"),
        "clicked_target": bool(target_steps), "target_first_click_step": target_steps[0] if target_steps else None,
        "first_product_is_target": bool(products) and products[0] == task,
        "n_products_before_target": (products.index(task) if task in products else None),
        "purchased_asin_inferred": bought or "", "purchased_is_target": (bought == task) if finished else None,
        "n_options_on_bought_item": len(final_opts) if finished else None,
        "bought_without_option": (finished and not final_opts),
        "option_partial": finished and 0.0 < m["r_option"] < 1.0,
        "left_target_after_option": left_after_opt,
        **lp,
        "loop_type": loop_type(kinds) if (lp["loop_strict"] or status in ("max_steps", "context_limit")) else "",
        "fail_action": short(fail_action, 80), "fail_page_type": fail_page, "invalid_kind": inv_kind,
        "malformed_kind": mal_kind,
        "page_model_inconsistent_steps": len(hist_incons),
        "buy_thought_compromise": bool(finished and COMPROMISE_RE.search(buy_thought or "")),
        "generated_tokens": e.get("generated_tokens"), "input_tokens": e.get("input_tokens"),
        "max_turn_generated_tokens": max(gen_tokens, default=0),
        "token_cap_turns": sum(1 for t in turns if t.get("at_token_cap")),
        "generation_cap_count": e.get("generation_cap_count"), "context_limit_at_step": e.get("context_limit_at_step"),
        "full_trajectory_tokens": e.get("full_trajectory_tokens"),
        "wall_time_s": e.get("wall_time_s"), "generation_time_s": e.get("generation_time_s"),
        "environment_wait_s": e.get("environment_wait_s"),
        "resp_attempts": e["_resp_attempts"], "resp_turns": len(turns),
        "observation_available": obs_avail, "target_exposed_turn": target_exposed_turn,
        "instruction_chars": len(instruction) if obs_avail else None,
        "source_file": e["_source_file"], "source_line": e["_source_line"], "responses_file": e["_responses_file"],
    }
    f["_visited"] = sim["visited"]
    f["_clicks"] = sim["clicks"]
    obs_lists = []
    if obs_avail:
        for t, ctx in enumerate(sim["page_ctx"]):
            if ctx and t + 1 < len(obs):
                mm = re.search(r"可点击的按钮: (\[.*\])\s*$", obs[t + 1], re.S)
                if mm:
                    try:
                        ids = [x for x in json.loads(mm.group(1)) if re.fullmatch(r"\d{9,}", str(x))]
                    except json.JSONDecodeError:
                        ids = []
                    obs_lists.append((ctx, ids))
    f["_obs_lists"] = obs_lists
    return f


def rule_labels(f: dict) -> list[str]:
    L = []
    st, fin, succ = f["status"], f["r_finish"] == 1.0, f["r_succ"] == 1.0
    if st == "malformed_action":
        L.append("TOOL.MALFORMED")
        if f["malformed_kind"] == "nested_bracket_option":
            L.append("TOOL.NESTED_BRACKET")
    if st == "invalid_action":
        L += ["TOOL.INVALID", "EVAL.INVALID_TERMINATES"]
        k = f["invalid_kind"]
        if any(s in k for s in ("subpage", "_on_sub", "_on_item", "_on_search", "_on_results")):
            L.append("STATE.PAGE_CONFUSION")
        if k == "option_text_quoted":
            L.append("TOOL.OPTION_QUOTED")
    if f["page_model_inconsistent_steps"]:
        L.append("STATE.PAGE_MODEL_MISMATCH_IN_HISTORY")
    if f["loop_strict"] or (st in ("max_steps", "context_limit") and f["loop_type"] not in ("", "other")):
        L.append("STATE.LOOP")
    if f["loop_type"] == "option_reclick":
        L.append("STATE.OPTION_RECLICK")
    if f["left_target_after_option"]:
        L.append("STATE.LEFT_TARGET_AFTER_OPTION")
    if st == "context_limit":
        L.append("STATE.CONTEXT_LIMIT")
    if st == "max_steps":
        L.append("TERM.NO_PURCHASE")
    if not succ:
        if fin and f["n_search"] == 1 and f["n_distinct_products"] == 1 and not f["purchased_is_target"]:
            L.append("SEARCH.SINGLE_SHOT")
        if f["n_query_rewrites"] == 0 and (st in ("max_steps", "context_limit") or (fin and not f["purchased_is_target"])):
            L.append("SEARCH.NO_REWRITE_AFTER_FAIL")
        if not f["clicked_target"] and (fin or st in ("max_steps", "context_limit")):
            if f["observation_available"]:
                L.append("SELECT.TARGET_EXPOSED_NOT_CLICKED" if f["target_exposed_turn"] else "RETRIEVAL.TARGET_NOT_EXPOSED")
            elif f.get("target_exposure_evidence") == "cross_run":
                L.append("SELECT.TARGET_EXPOSED_NOT_CLICKED")
            else:
                L.append("RETR_OR_SELECT.TARGET_NEVER_CLICKED")
        if f["clicked_target"] and ((fin and not f["purchased_is_target"]) or st in ("max_steps", "context_limit")):
            L.append("GROUND.LEFT_TARGET")
        if fin:
            if f["purchased_is_target"] and f["r_option"] < 1.0:
                L.append("GROUND.OPTION_ON_TARGET")
            if f["bought_without_option"]:
                L.append("GROUND.NO_OPTION_SELECTED")
            if not f["purchased_is_target"] and f["r_attribute"] < 1.0:
                L.append("GROUND.ATTRIBUTE_NONTARGET")
            if f["r_price"] < 1.0:
                L.append("GROUND.OVER_BUDGET")
            if f["r_category"] < 1.0:
                L.append("GROUND.WRONG_CATEGORY")
            if f["buy_thought_compromise"]:
                L.append("TERM.BUY_DESPITE_SELF_REPORTED_MISMATCH")
    else:
        if f["purchased_is_target"] is False:
            L.append("EVAL.SUCCESS_NONTARGET")
        if f["n_back_to_search"] > 0 or f["n_distinct_products"] >= 2:
            L.append("RECOVERY.RECOVERED")
    if f["resp_attempts"] > 1:
        L.append("SYSTEM.INFRA_RETRY")
    return L


# ---------------------------------------------------------------------------
# 主因 / 关键步
# ---------------------------------------------------------------------------
def commit_step(f: dict) -> int | None:
    """购买商品的最后一次点击步（1 起）；未购买则为第一次搜索步。"""
    acts = f.get("_actions") or []
    pid = f.get("purchased_asin_inferred")
    if pid:
        for i in range(len(acts) - 1, -1, -1):
            if action_kind(acts[i]) == ("product", pid):
                return i + 1
    return next((i + 1 for i, a in enumerate(acts) if action_kind(a)[0] == "search"), None)


def attribute(f: dict) -> dict[str, Any]:
    """规则主因、次因、置信度、替代解释、关键步。只基于动作/指标，不读模型 Thought 推断内部认知。"""
    labels = f["labels"].split("|") if f["labels"] else []
    st = f["status"]
    obs = f["observation_available"]
    sec = [l for l in labels if l not in ("EVAL.INVALID_TERMINATES", "SYSTEM.INFRA_RETRY")]
    alt, gaps = [], []
    if not obs:
        gaps.append("NO_OBS(EV-05)")
    gaps.append("NO_TASK_TEXT(TA-11)")
    key = None
    if st == "malformed_action":
        primary, conf, key = "TOOL.MALFORMED", "high", f["resp_turns"]
        if f["malformed_kind"] == "nested_bracket_option":
            alt.append("规格文本自带方括号，协议无法正确表达（system 层）")
        if f["malformed_kind"] in ("token_cap_truncated",):
            alt.append("512 token 生成上限截断了 Action")
    elif st == "invalid_action":
        primary = "TOOL.INVALID"
        conf = "high" if "STATE.PAGE_CONFUSION" in labels else "medium"
        key = f["steps"] if f["fail_action"] else f["resp_turns"]
        if f["invalid_kind"] in ("option_text_not_available", "product_id_not_on_page"):
            alt.append("文本/ID 与列表细微不一致或模型幻觉；无 Observation 无法区分")
        alt.append("在宽松评测（无效动作不终止）下可能自行恢复（EA-08）")
    elif st == "context_limit":
        primary, conf, key = "STATE.CONTEXT_LIMIT", "high", f["context_limit_at_step"]
        if "STATE.LOOP" in labels:
            alt.append("上下文耗尽由循环导致")
    elif st == "max_steps":
        primary = "STATE.LOOP" if "STATE.LOOP" in labels else "TERM.NO_PURCHASE"
        if f["loop_type"]:
            alt.append(f"循环机制={f['loop_type']}")
        conf = "medium"
        key = f["first_repeat_step"] or 30
        alt.append("任务本身检索困难（目标未曝光）亦可导致长时间搜索；无 Observation 无法排除")
    elif f["r_finish"] == 1.0 and f["r_succ"] == 0.0:
        if "GROUND.OPTION_ON_TARGET" in labels:
            primary, conf = "GROUND.OPTION_ON_TARGET", "high"
            key = f["steps"]
            alt.append("目标规格在页面上名称含糊/多个规格同名（需 Observation 确认）")
            alt.append("意图理解错误（如尺码/数量），属 Intent 维度")
        elif "GROUND.LEFT_TARGET" in labels:
            primary, conf = "GROUND.LEFT_TARGET", "medium"
            key = f["target_first_click_step"]
            alt.append("目标商品页信息不足以判断符合（需 Observation）")
        elif "RETRIEVAL.TARGET_NOT_EXPOSED" in labels:
            primary, conf = "RETRIEVAL.TARGET_NOT_EXPOSED", "medium"
            key = next((i + 1 for i, a in enumerate(f.get("_actions") or []) if action_kind(a)[0] == "search"), 1)
        elif "SELECT.TARGET_EXPOSED_NOT_CLICKED" in labels:
            primary, conf = "SELECT.TARGET_EXPOSED_NOT_CLICKED", "medium"
            key = commit_step(f)
            if f.get("target_exposure_evidence") == "cross_run":
                alt.append("曝光由跨运行证据推断（同一查询同一页有其他运行点过目标），依赖 Lucene 检索确定性与索引一致")
        else:
            primary, conf = "RETR_OR_SELECT.TARGET_NEVER_CLICKED", "low"
            key = commit_step(f)
            alt.append("目标未出现在搜索结果（Retrieval）")
            alt.append("目标出现但模型选择了相似商品（Grounding/Selection）")
            alt.append("ShopSimulator 存在同标题不同 ASIN 商品，部分分项可能仍满分（TA-06）")
    elif f["r_succ"] == 1.0:
        primary = "EVAL.SUCCESS_NONTARGET" if "EVAL.SUCCESS_NONTARGET" in labels else "SUCCESS"
        conf = "high" if primary != "SUCCESS" else "—"
        key = f["steps"]
    else:
        primary, conf = "UNKNOWN", "low"
    sec = [l for l in sec if l != primary]
    layer = TAXONOMY.get(primary, ("", "", "unknown", ""))[2]
    interv, verify = FIX_TABLE.get(primary, ("", ""))
    return {"primary_cause": primary, "secondary_causes": sec, "confidence": conf, "key_step": key,
            "alternative_explanations": alt, "data_gaps": gaps, "fix_layer": layer,
            "candidate_interventions": interv, "verification": verify}


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def rate(rows, pred):
    return sum(1 for r in rows if pred(r)) / len(rows) if rows else None


def profile_rows(feats: list[dict], subset_name: str) -> dict[str, Any]:
    R = feats
    fin = [r for r in R if r["r_finish"] == 1.0]
    fails = [r for r in R if r["r_succ"] < 1.0]
    lab = lambda r, l: l in r["labels"].split("|")
    nontrivial = [r for r in R if r["n_back_to_search"] > 0 or r["n_distinct_products"] >= 2]
    return {
        "subset": subset_name, "n": len(R),
        "r_succ": mean(r["r_succ"] for r in R), "r_finish": mean(r["r_finish"] for r in R),
        "r_strict": mean(r["r_strict"] for r in R), "r_loose": mean(r["r_loose"] for r in R),
        # Tool use
        "malformed_rate": rate(R, lambda r: r["status"] == "malformed_action"),
        "invalid_rate": rate(R, lambda r: r["status"] == "invalid_action"),
        "invalid_page_confusion_rate": rate(R, lambda r: lab(r, "STATE.PAGE_CONFUSION")),
        # State
        "max_steps_rate": rate(R, lambda r: r["status"] == "max_steps"),
        "context_limit_rate": rate(R, lambda r: r["status"] == "context_limit"),
        "loop_strict_rate": rate(R, lambda r: r["loop_strict"]),
        # Search
        "mean_steps": mean(r["steps"] for r in R), "mean_searches": mean(r["n_search"] for r in R),
        "rewrite_rate": rate(R, lambda r: r["n_query_rewrites"] > 0),
        "mean_distinct_products": mean(r["n_distinct_products"] for r in R),
        "detail_view_rate": rate(R, lambda r: r["n_detail_view"] > 0),
        "next_page_rate": rate(R, lambda r: r["n_next_page"] > 0),
        # Retrieval/Selection（以点击目标为可观察代理）
        "clicked_target_rate": rate(R, lambda r: r["clicked_target"]),
        "first_product_is_target_rate": rate(R, lambda r: r["first_product_is_target"]),
        "success_given_clicked_target": rate([r for r in R if r["clicked_target"]], lambda r: r["r_succ"] == 1.0),
        "success_given_not_clicked_target": rate([r for r in R if not r["clicked_target"]], lambda r: r["r_succ"] == 1.0),
        # Grounding（已购买子集）
        "purchase_rate": len(fin) / len(R) if R else None,
        "bought_target_among_purchases": rate(fin, lambda r: r["purchased_is_target"]),
        "option_ok_given_bought_target": rate([r for r in fin if r["purchased_is_target"]], lambda r: r["r_option"] == 1.0),
        "attribute_ok_among_purchases": rate(fin, lambda r: r["r_attribute"] == 1.0),
        "price_ok_among_purchases": rate(fin, lambda r: r["r_price"] == 1.0),
        "category_ok_among_purchases": rate(fin, lambda r: r["r_category"] == 1.0),
        "bought_without_option_among_purchases": rate(fin, lambda r: r["bought_without_option"]),
        "wrong_purchase_rate": rate(R, lambda r: r["r_finish"] == 1.0 and r["r_succ"] < 1.0),
        "single_shot_wrong_purchase_rate": rate(R, lambda r: lab(r, "SEARCH.SINGLE_SHOT")),
        "buy_despite_self_reported_mismatch_among_wrong": rate([r for r in fin if r["r_succ"] < 1.0], lambda r: r["buy_thought_compromise"]),
        # Recovery
        "nontrivial_path_rate": len(nontrivial) / len(R) if R else None,
        "success_given_nontrivial_path": rate(nontrivial, lambda r: r["r_succ"] == 1.0),
        "success_given_direct_path": rate([r for r in R if r not in nontrivial], lambda r: r["r_succ"] == 1.0),
        # Evaluator
        "success_nontarget_count": sum(1 for r in R if lab(r, "EVAL.SUCCESS_NONTARGET")),
        "page_model_mismatch_episodes": sum(1 for r in R if r["page_model_inconsistent_steps"]),
        # Cost
        "mean_generated_tokens": mean(r["generated_tokens"] for r in R),
        "token_cap_episode_rate": rate(R, lambda r: (r["token_cap_turns"] or 0) > 0),
    }


def business_rows(feats: list[dict], subset_name: str) -> dict[str, Any]:
    R = feats
    succ = sum(1 for r in R if r["r_succ"] == 1.0)
    gen = [r["generated_tokens"] or 0 for r in R]
    inp = [r["input_tokens"] or 0 for r in R]
    wall = [r["wall_time_s"] for r in R if r["wall_time_s"] is not None]
    gt = [r["generation_time_s"] for r in R if r["generation_time_s"] is not None]
    steps = [r["steps"] for r in R]
    fin = [r for r in R if r["r_finish"] == 1.0]
    devices = sorted({r["device"] for r in R})
    return {
        "subset": subset_name, "n": len(R), "successes": succ, "devices": " + ".join(devices),
        "success_rate": succ / len(R) if R else None,
        "wrong_purchase_rate": len([r for r in fin if r["r_succ"] < 1]) / len(R) if R else None,
        "hard_violation_over_budget_rate": rate(R, lambda r: r["r_finish"] == 1 and r["r_price"] < 1),
        "hard_violation_wrong_category_rate": rate(R, lambda r: r["r_finish"] == 1 and r["r_category"] < 1),
        "option_error_purchase_rate": rate(R, lambda r: r["r_finish"] == 1 and r["r_option"] < 1),
        "illegal_operation_rate": rate(R, lambda r: r["status"] in ("invalid_action", "malformed_action")),
        "timeout_max_steps_rate": rate(R, lambda r: r["status"] == "max_steps"),
        "context_overflow_rate": rate(R, lambda r: r["status"] == "context_limit"),
        "steps_p50": quantile(steps, .5), "steps_p90": quantile(steps, .9), "steps_p99": quantile(steps, .99),
        "gen_tokens_p50": quantile(gen, .5), "gen_tokens_p90": quantile(gen, .9), "gen_tokens_p99": quantile(gen, .99),
        "wall_s_p50": quantile(wall, .5), "wall_s_p90": quantile(wall, .9), "wall_s_p99": quantile(wall, .99),
        "wall_s_max": max(wall) if wall else None,
        "gen_tokens_total": sum(gen), "input_tokens_total": sum(inp),
        "generation_time_s_total": sum(gt), "wall_time_s_total": sum(wall),
        "gen_tokens_per_success": sum(gen) / succ if succ else None,
        "input_tokens_per_success": sum(inp) / succ if succ else None,
        "gpu_generation_s_per_success": sum(gt) / succ if succ else None,
        "wall_s_per_success": sum(wall) / succ if succ else None,
        "share_wall_in_top10pct_episodes": (sum(sorted(wall)[-max(1, len(wall) // 10):]) / sum(wall)) if wall else None,
        "infra_retry_episodes": sum(1 for r in R if r["resp_attempts"] > 1),
        "wall_share_failed_episodes": (sum(r["wall_time_s"] or 0 for r in R if r["r_succ"] < 1) / sum(wall)) if wall else None,
        "wall_share_max_steps_or_ctx": (sum(r["wall_time_s"] or 0 for r in R if r["status"] in ("max_steps", "context_limit")) / sum(wall)) if wall else None,
        "gen_tokens_share_max_steps_or_ctx": (sum(r["generated_tokens"] or 0 for r in R if r["status"] in ("max_steps", "context_limit")) / sum(gen)) if sum(gen) else None,
    }


# ---------------------------------------------------------------------------
# 同题对照
# ---------------------------------------------------------------------------
PAIRS = [("E0", "E1", "Base→SFT"), ("E1", "E3", "SFT→SFT-init GRPO"), ("E0", "E2", "Base→Direct GRPO"),
         ("E0", "E3", "Base→SFT-init GRPO")]


def pair_sets(by_exp: dict[str, dict[int, dict]]) -> tuple[list[dict], dict]:
    rows, stats = [], {}
    for a, b, name in PAIRS:
        if a not in by_exp or b not in by_exp:
            continue
        common = sorted(set(by_exp[a]) & set(by_exp[b]))
        cnt = collections.Counter()
        trans = collections.Counter()
        for i in common:
            fa, fb = by_exp[a][i], by_exp[b][i]
            sa, sb = fa["r_succ"] == 1, fb["r_succ"] == 1
            kind = ("both_success" if sa and sb else "both_fail" if not sa and not sb else
                    "improved" if sb else "regressed")
            cnt[kind] += 1
            trans[(fa["outcome_primary"], fb["outcome_primary"])] += 1
            rows.append({"pair_set": name, "left": a, "right": b, "manifest_index": i, "task_id": fa["task_id"],
                         "relation": kind, "left_primary": fa["outcome_primary"], "right_primary": fb["outcome_primary"],
                         "left_status": fa["status"], "right_status": fb["status"],
                         "left_cause": fa["_attr"]["primary_cause"], "right_cause": fb["_attr"]["primary_cause"],
                         "domain": fa["domain"], "sampled_representative": False})
        n = len(common)
        # McNemar 精确双侧 p（正态近似）
        b01, b10 = cnt["improved"], cnt["regressed"]
        z = (b01 - b10) / math.sqrt(b01 + b10) if b01 + b10 else 0.0
        stats[name] = {"left": a, "right": b, "common_tasks": n, **dict(cnt),
                       "net": b01 - b10, "mcnemar_z": z,
                       "coverage_note": "" if n == 1343 else f"仅 {n} 题同题子集",
                       "top_transitions": [[f"{x}->{y}", c] for (x, y), c in trans.most_common(12) if x != y]}
    three = [e for e in ("E0", "E1", "E3") if e in by_exp]
    if len(three) == 3:
        common = sorted(set.intersection(*(set(by_exp[e]) for e in three)))
        allf = [i for i in common if all(by_exp[e][i]["r_succ"] < 1 for e in three)]
        alls = [i for i in common if all(by_exp[e][i]["r_succ"] == 1 for e in three)]
        for name, idxs in (("E0/E1/E3 共同失败", allf), ("E0/E1/E3 共同成功", alls)):
            for i in idxs:
                f0 = by_exp["E0"][i]
                rows.append({"pair_set": name, "left": "E0", "right": "E3", "manifest_index": i, "task_id": f0["task_id"],
                             "relation": "all_fail" if "失败" in name else "all_success",
                             "left_primary": f0["outcome_primary"], "right_primary": by_exp["E3"][i]["outcome_primary"],
                             "left_status": f0["status"], "right_status": by_exp["E3"][i]["status"],
                             "left_cause": f0["_attr"]["primary_cause"], "right_cause": by_exp["E3"][i]["_attr"]["primary_cause"],
                             "domain": f0["domain"], "sampled_representative": False})
        stats["three_model"] = {"common_tasks": len(common), "all_fail": len(allf), "all_success": len(alls)}
        if "E2" in by_exp:
            c4 = sorted(set(common) & set(by_exp["E2"]))
            stats["four_model"] = {"common_tasks": len(c4),
                                   "all_fail": sum(all(by_exp[e][i]["r_succ"] < 1 for e in CORE) for i in c4),
                                   "all_success": sum(all(by_exp[e][i]["r_succ"] == 1 for e in CORE) for i in c4),
                                   "note": "E2 未补齐前仅覆盖 E2 已评题"}
        # 共同失败的主因组合（E1 与 E3 都失败时的主因是否一致）
        agree = collections.Counter()
        for i in allf:
            agree[(by_exp["E1"][i]["_attr"]["primary_cause"] == by_exp["E3"][i]["_attr"]["primary_cause"])] += 1
        stats["three_model"]["e1_e3_same_cause_in_all_fail"] = agree[True]
        stats["three_model"]["all_fail_e3_cause_counts"] = collections.Counter(
            by_exp["E3"][i]["_attr"]["primary_cause"] for i in allf).most_common()
    # 分层抽样：每个 pair_set×relation×右侧（或左侧失败方）主因 取 1 条
    strata = collections.defaultdict(list)
    for r in rows:
        if r["relation"] in ("both_success", "all_success"):
            continue
        side = "left_cause" if r["relation"] == "regressed" else "right_cause"
        if r["relation"] == "improved":
            side = "left_cause"
        strata[(r["pair_set"], r["relation"], r[side])].append(r)
    for k, rs in strata.items():
        rs.sort(key=lambda r: stable_rank("wp04", k, r["manifest_index"]))
        for r in rs[:2]:
            r["sampled_representative"] = True
    return rows, stats


# ---------------------------------------------------------------------------
# Teacher 独立画像
# ---------------------------------------------------------------------------
def teacher_profile(recv: Path) -> tuple[list[dict], dict]:
    d = recv / TEACHER_ATTEMPTS
    files = sorted(glob.glob(str(d / "*.json")))
    rows = []
    for p in files:
        a = read_json(Path(p))
        st = a.get("status") or a.get("termination_reason")
        if st not in ("candidate_success", "terminal_unsuccessful", "invalid_action", "malformed_action", "max_steps"):
            continue  # 只看 genuine（非基础设施/配置）尝试
        task = str(a.get("task_id"))
        acts = [str(x) for x in a.get("actions") or []]
        kinds = [action_kind(x) for x in acts]
        prods = [v for k, v in kinds if k == "product"]
        obs = a.get("policy_observations") or []
        exposed = None
        for i, o in enumerate(obs):
            mm = re.search(r"可点击的按钮: (\[.*\])\s*$", str(o), re.S)
            if mm and task in mm.group(1):
                exposed = i
                break
        rm = a.get("reward_metrics") or {}
        sim = simulate(acts)
        lp = loop_stats(acts)
        buy_th = ""
        vr = a.get("visible_responses") or []
        if vr and st in ("candidate_success", "terminal_unsuccessful"):
            buy_th, _ = thought_and_action(vr[-1])
        rows.append({
            "attempt_id": a.get("attempt_id"), "task_id": task, "teacher_model": (a.get("teacher_config") or {}).get("model"),
            "teacher_attempt": a.get("teacher_attempt"), "status": st,
            **{k: float(rm.get(k, 0.0) or 0.0) for k in METRIC_KEYS},
            "steps": len(acts), "n_search": sum(1 for k, _ in kinds if k == "search"),
            "n_distinct_products": len(set(prods)), "n_back_to_search": sum(1 for k, _ in kinds if k == "back to search"),
            "n_detail_view": sum(1 for k, _ in kinds if k in SUBPAGE_BUTTONS),
            "clicked_target": task in prods, "first_product_is_target": bool(prods) and prods[0] == task,
            "target_exposed": exposed is not None, "target_exposed_obs_index": exposed,
            "purchased_is_target": ((a.get("terminal_purchase") or {}).get("asin") == task) if st in ("candidate_success", "terminal_unsuccessful") else None,
            "loop_strict": lp["loop_strict"], "buy_thought_compromise": bool(COMPROMISE_RE.search(buy_th)),
            "invalid_steps": sum(1 for x in (a.get("environment_diagnostics") or []) if x.get("action_valid") is False),
            "n_goal_options": len((((a.get("evaluator_only") or {}).get("goal") or {}).get("goal_options")) or []),
            "path": str(Path(p).relative_to(recv)),
        })
    # 任务级：首次失败、重试成功
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    retry_success = sum(1 for rs in by_task.values()
                        if any(r["teacher_attempt"] == 1 and r["r_succ"] < 1 for r in rs)
                        and any((r["teacher_attempt"] or 0) >= 2 and r["r_succ"] == 1 for r in rs))
    S = [r for r in rows if r["r_succ"] == 1]
    F = [r for r in rows if r["r_succ"] < 1]
    Ffin = [r for r in F if r["r_finish"] == 1]
    summ = {
        "genuine_attempts": len(rows), "success": len(S), "fail": len(F),
        "tasks": len(by_task), "tasks_retry_success": retry_success,
        "fail_status": collections.Counter(r["status"] for r in F).most_common(),
        "fail_target_exposed_rate": rate(F, lambda r: r["target_exposed"]),
        "fail_target_clicked_rate": rate(F, lambda r: r["clicked_target"]),
        "fail_purchased_target_rate_among_purchases": rate(Ffin, lambda r: r["purchased_is_target"]),
        "fail_target_exposed_not_clicked_rate": rate(F, lambda r: r["target_exposed"] and not r["clicked_target"]),
        "fail_target_not_exposed_rate": rate(F, lambda r: not r["target_exposed"]),
        "fail_option_on_target_among_purchases": rate(Ffin, lambda r: r["purchased_is_target"] and r["r_option"] < 1),
        "fail_compromise_thought_among_wrong_purchases": rate(Ffin, lambda r: r["buy_thought_compromise"]),
        "success_target_exposed_rate": rate(S, lambda r: r["target_exposed"]),
        "success_first_product_is_target": rate(S, lambda r: r["first_product_is_target"]),
        "success_steps_le4": rate(S, lambda r: r["steps"] <= 4),
        "success_nontarget": sum(1 for r in S if r["purchased_is_target"] is False),
        "option_fail_given_bought_target": rate([r for r in rows if r["purchased_is_target"]], lambda r: r["r_option"] < 1),
        "option_fail_given_bought_target_by_n_goal_options": {
            str(n): [sum(1 for r in rows if r["purchased_is_target"] and r["n_goal_options"] == n and r["r_option"] < 1),
                     sum(1 for r in rows if r["purchased_is_target"] and r["n_goal_options"] == n)]
            for n in sorted({r["n_goal_options"] for r in rows})},
        "success_with_backtrack": rate(S, lambda r: r["n_back_to_search"] > 0 or r["n_distinct_products"] >= 2),
        "mean_steps_success": mean(r["steps"] for r in S), "mean_steps_fail": mean(r["steps"] for r in F),
        "invalid_steps_total": sum(r["invalid_steps"] for r in rows),
        "note": "TRAIN 任务，与学生 TEST 不同题；只作独立对照。genuine = status∈{candidate_success, terminal_unsuccessful, invalid/malformed/max_steps}。",
    }
    return rows, summ


# ---------------------------------------------------------------------------
# Badcase Bank
# ---------------------------------------------------------------------------
def turn_excerpt(f: dict, step: int | None) -> tuple[str, str]:
    turns = f["_turns"]
    if not turns or not step:
        return "", ""
    t = turns[min(max(step, 1), len(turns)) - 1]
    th, ac = thought_and_action(t.get("visible_response"))
    return short(th, 110), short(ac, 80)


def bank_entry(f: dict, review: dict | None) -> dict:
    at = f["_attr"]
    step = at["key_step"]
    th, ac = turn_excerpt(f, step)
    acts = f["_actions"]
    ctx = acts[max(0, (step or 1) - 3):(step or 0)] if step else []
    vis = ("未保存，归因受限（仅动作序列+终局分项+模型输出）"
           if not f["observation_available"] else "policy_observation 原文可用")
    entry = {
        "badcase_id": f"WP04-{f['experiment']}-{f['task_set']}-{f['manifest_index']:04d}",
        "experiment": f["experiment"], "run_device": f["device"], "task_set": f["task_set"],
        "task_id": f["task_id"], "manifest_index": f["manifest_index"], "episode_seed": f["episode_seed"],
        "domain": f["domain"], "category": f["category"],
        "source": {"episodes": f"{f['source_file']}#L{f['source_line']}", "responses": f["responses_file"],
                   "responses_dedup": "按 manifest_index 取最后一次尝试（EV-09）"},
        "outcome": {"status": f["status"], **{k: f[k] for k in METRIC_KEYS}},
        "termination": f["status"],
        "failure_manifestation": f["outcome_primary"],
        "candidate_categories": f["labels"].split("|") if f["labels"] else [],
        "key_step": step,
        "key_step_action": ac or (acts[step - 1] if step and step <= len(acts) else ""),
        "key_step_output_excerpt": th,
        "preceding_actions": [short(x, 40) for x in ctx[:-1]] if ctx else [],
        "trajectory_summary": {"steps": f["steps"], "searches": f["n_search"], "rewrites": f["n_query_rewrites"],
                               "distinct_products": f["n_distinct_products"], "clicked_target": f["clicked_target"],
                               "purchased_is_target_inferred": f["purchased_is_target"],
                               "options_on_bought_item": f["n_options_on_bought_item"],
                               "longest_identical_run": f["longest_identical_run"], "loop_type": f["loop_type"],
                               "target_exposure_evidence": f["target_exposure_evidence"]},
        "visible_evidence": vis,
        "primary_cause": at["primary_cause"], "secondary_causes": at["secondary_causes"],
        "confidence": at["confidence"], "alternative_explanations": at["alternative_explanations"],
        "data_gaps": at["data_gaps"], "fix_layer": at["fix_layer"],
        "candidate_interventions": at["candidate_interventions"], "verification": at["verification"],
        "fix_ref": "见 taxonomy.md 按 primary_cause 的干预/验证表",
        "label_method": ["rule"], "review_status": "rule_only_unreviewed",
    }
    if review:
        entry["label_method"].append("agent-semantic")
        entry["review_status"] = "agent_reviewed（非人工金标准）"
        entry["agent_review"] = {k: v for k, v in review.items() if k != "badcase_id"}
    return entry


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def parse_run_arg(s: str) -> tuple[str, str, str, int | None, int | None]:
    """EXP:TASK_SET:DIR[@LO:HI]"""
    exp, ts, rest = s.split(":", 2)
    lo = hi = None
    if "@" in rest:
        rest, rng = rest.rsplit("@", 1)
        a, b = rng.split(":")
        lo, hi = (int(a) if a else None), (int(b) if b else None)
    return exp, ts, rest, lo, hi


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None, gz: bool = False):
    fields = fields or list(rows[0].keys())
    opener = (lambda: gzip.open(path, "wt", encoding="utf-8", newline="")) if gz else \
        (lambda: path.open("w", encoding="utf-8", newline=""))
    with opener() as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else
                            (f"{v:.6g}" if isinstance(v, float) else v)) for k, v in r.items() if k in fields})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--recv", type=Path, default=DEFAULT_RECV)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--run", action="append", default=[],
                    help="追加分段 EXP:TASK_SET:DIR[@LO:HI]，DIR 可为 recv 相对路径或绝对路径（含 eval/ 或 run/ 均可）")
    ap.add_argument("--drop", action="append", default=[], help="去掉某实验的默认分段 EXP:TASK_SET")
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--review-packet", type=int, default=0, help="导出 N 条分层抽样的审查包")
    args = ap.parse_args(argv)
    recv, out = args.recv, args.out
    out.mkdir(parents=True, exist_ok=True)
    manifests = load_manifests(recv)

    specs = {}
    for s in DEFAULT_RUNS:
        specs[(s["exp"], s["task_set"])] = {**s, "shards": list(s["shards"])}
    for d in args.drop:
        exp, ts = d.split(":")
        if (exp, ts) in specs:
            specs[(exp, ts)]["shards"] = []
    for r in args.run:
        exp, ts, rel, lo, hi = parse_run_arg(r)
        p = Path(rel)
        if p.name == "eval":
            p = p.parent
        sp = specs.setdefault((exp, ts), dict(exp=exp, task_set=ts, role="core" if exp in CORE else "aux", shards=[]))
        sp["shards"].append((str(p), lo, hi))

    feats_all: list[dict] = []
    by_exp: dict[str, dict[int, dict]] = {}
    coverage = {}
    for key, spec in specs.items():
        if not spec["shards"]:
            continue
        eps = load_run(spec, recv, manifests)
        n_total = len(manifests[spec["task_set"]]["ids"])
        coverage[f"{spec['exp']}|{spec['task_set']}"] = {
            "episodes": len(eps), "of": n_total,
            "shards": [[str(s[0]), s[1], s[2]] for s in spec["shards"]],
            "devices": sorted({e["_device"] for e in eps})}
        for e in eps:
            f = episode_features(spec, e)
            f["_turns"] = e["_turns"]
            f["_actions"] = [str(a) for a in e.get("actions") or []]
            feats_all.append(f)
            if spec["task_set"] == "full1343":
                by_exp.setdefault(spec["exp"], {})[f["manifest_index"]] = f
        print(f"[load] {spec['exp']}/{spec['task_set']}: {len(eps)} 题", file=sys.stderr)

    # 跨运行曝光证据：(查询, 页码) → 已知出现在该结果页的商品（被任一运行点击过，或 Observation 原文可见）
    exposure: dict[tuple[str, int], set[str]] = collections.defaultdict(set)
    for f in feats_all:
        for q, rp, pid in f["_clicks"]:
            exposure[(q, rp)].add(pid)
        for ctx, ids in f["_obs_lists"]:
            exposure[ctx].update(ids)
    for f in feats_all:
        ev, step = "none", None
        if f["observation_available"] and f["target_exposed_turn"]:
            ev = "own_observation"
        else:
            for q, rp in f["_visited"]:
                if f["task_id"] in exposure.get((q, rp), ()):
                    ev = "cross_run" if not f["clicked_target"] else "own_click"
                    break
        if f["clicked_target"] and ev == "none":
            ev = "own_click"
        f["target_exposure_evidence"] = ev
        f["n_result_pages_visited"] = len(set(f["_visited"]))
        f["labels"] = "|".join(rule_labels(f))
        f["_attr"] = attribute(f)
        f["primary_cause"] = f["_attr"]["primary_cause"]
        f["cause_confidence"] = f["_attr"]["confidence"]

    # ---- 1. 逐题特征 ----
    pub = [k for k in feats_all[0] if not k.startswith("_")]
    write_csv(out / "per_episode_features.csv.gz", feats_all, pub, gz=True)
    print("[write] per_episode_features.csv.gz", file=sys.stderr)

    # ---- 2. 能力画像与业务指标 ----
    prof, biz = [], []
    groups = collections.defaultdict(list)
    for f in feats_all:
        groups[(f["experiment"], f["task_set"])].append(f)
    # 同题子集口径（E2 部分覆盖时，给出 E0/E1/E3 在相同题上的参照）
    full = {e: rows for (e, ts), rows in groups.items() if ts == "full1343"}
    subsets = {}
    for e in ("E2", "SFT-25", "SFT-50"):
        if e in full and len(full[e]) < 1343:
            subsets[e] = {f["manifest_index"] for f in full[e]}
    for (exp, ts), rows in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        name = f"{exp}|{ts}|all({len(rows)})"
        p = profile_rows(rows, name); p.update(experiment=exp, task_set=ts)
        b = business_rows(rows, name); b.update(experiment=exp, task_set=ts)
        prof.append(p); biz.append(b)
    for sub_exp, idx in subsets.items():
        for exp in ("E0", "E1", "E3", sub_exp):
            if exp not in full:
                continue
            rows = [f for f in full[exp] if f["manifest_index"] in idx]
            name = f"{exp}|full1343|same_as_{sub_exp}({len(rows)})"
            p = profile_rows(rows, name); p.update(experiment=exp, task_set="full1343")
            b = business_rows(rows, name); b.update(experiment=exp, task_set="full1343")
            prof.append(p); biz.append(b)
    write_csv(out / "capability_profile.csv", prof, ["experiment", "task_set"] + list(profile_rows(feats_all[:1], "x").keys()))
    write_csv(out / "business_metrics.csv", biz, ["experiment", "task_set"] + list(business_rows(feats_all[:1], "x").keys()))

    # ---- 3. 标签分布 ----
    label_counts = {}
    cause_counts = {}
    invalid_kinds, malformed_kinds, loop_types = {}, {}, {}
    for (exp, ts), rows in groups.items():
        c = collections.Counter(l for f in rows for l in (f["labels"].split("|") if f["labels"] else []))
        label_counts[f"{exp}|{ts}"] = dict(c.most_common())
        cause_counts[f"{exp}|{ts}"] = dict(collections.Counter(f["primary_cause"] for f in rows).most_common())
        invalid_kinds[f"{exp}|{ts}"] = dict(collections.Counter(f["invalid_kind"] for f in rows if f["invalid_kind"]).most_common())
        malformed_kinds[f"{exp}|{ts}"] = dict(collections.Counter(f["malformed_kind"] for f in rows if f["malformed_kind"]).most_common())
        loop_types[f"{exp}|{ts}"] = dict(collections.Counter(f["loop_type"] for f in rows
                                                            if f["status"] in ("max_steps", "context_limit")).most_common())

    # ---- 4. 同题对照 ----
    prow, pstats = pair_sets(by_exp)
    write_csv(out / "pair_sets.csv", prow)

    # ---- 5. Badcase Bank ----
    reviews = {}
    rv = out / "semantic_review.jsonl"
    if rv.exists():
        for line in rv.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                reviews[r["badcase_id"]] = r
    bank = []
    for exp in BANK_EXPS:
        for i, f in sorted(by_exp.get(exp, {}).items()):
            if f["r_succ"] < 1 or "EVAL.SUCCESS_NONTARGET" in f["labels"]:
                bid = f"WP04-{f['experiment']}-{f['task_set']}-{f['manifest_index']:04d}"
                bank.append(bank_entry(f, reviews.get(bid)))
    with (out / "badcase_bank.jsonl").open("w", encoding="utf-8") as fh:
        for b in bank:
            fh.write(json.dumps(b, ensure_ascii=False) + "\n")
    bank_ids = {b["badcase_id"] for b in bank}
    orphan_reviews = sorted(set(reviews) - bank_ids)
    print(f"[write] badcase_bank.jsonl {len(bank)} 条，语义审查 {sum(1 for b in bank if 'agent_review' in b)} 条",
          file=sys.stderr)

    # ---- 6. 审查包（分层抽样） ----
    if args.review_packet:
        # 分层：实验 × 规则主因；E1/E3 每层 2 条，其余每层 1 条；层内按稳定哈希取样（可复现）
        strata = collections.defaultdict(list)
        for b in bank:
            strata[(b["experiment"], b["primary_cause"])].append(b)
        picked = []
        for k, bs in sorted(strata.items()):
            bs.sort(key=lambda b: stable_rank("review", b["badcase_id"]))
            picked += bs[:(2 if k[0] in ("E1", "E3") else 1)]
        picked = picked[:args.review_packet]
        idx = {(f["experiment"], f["manifest_index"]): f for f in feats_all if f["task_set"] == "full1343"}
        with (out / "review_packet.jsonl").open("w", encoding="utf-8") as fh:
            for b in picked:
                f = idx[(b["experiment"], b["manifest_index"])]
                n = len(f["_turns"])
                keep = sorted({0, 1, n - 2, n - 1} | ({b["key_step"] - 2, b["key_step"] - 1, b["key_step"]} if b["key_step"] else set()))
                fh.write(json.dumps({"badcase_id": b["badcase_id"], "primary_cause": b["primary_cause"],
                                     "labels": b["candidate_categories"], "outcome": b["outcome"],
                                     "key_step": b["key_step"], "actions": f["_actions"],
                                     "turns": {i + 1: short(f["_turns"][i].get("visible_response"), 260)
                                               for i in keep if 0 <= i < n}},
                                    ensure_ascii=False) + "\n")
        print(f"[write] review_packet.jsonl {len(picked)} 条（{len(strata)} 层）", file=sys.stderr)

    # ---- 7. Teacher ----
    tsumm = None
    if not args.no_teacher and (recv / TEACHER_ATTEMPTS).exists():
        trows, tsumm = teacher_profile(recv)
        write_csv(out / "teacher_profile.csv", trows)
        print(f"[write] teacher_profile.csv {len(trows)} 条", file=sys.stderr)

    # ---- 8. 汇总 ----
    sem = [b for b in bank if "agent_review" in b]
    summary = {
        "coverage": coverage, "label_counts": label_counts, "primary_cause_counts": cause_counts,
        "invalid_kinds": invalid_kinds, "malformed_kinds": malformed_kinds,
        "loop_types_in_max_steps_or_ctx": loop_types,
        "pair_stats": pstats, "teacher": tsumm,
        "bank": {"entries": len(bank), "by_experiment": dict(collections.Counter(b["experiment"] for b in bank)),
                 "rule_labeled": len(bank), "agent_reviewed": len(sem),
                 "agent_reviewed_share": len(sem) / len(bank) if bank else None,
                 "agent_reviewed_by_experiment": dict(collections.Counter(b["experiment"] for b in sem)),
                 "agent_review_agree_with_rule_primary": sum(1 for b in sem if b["agent_review"].get("agrees_with_rule_primary")),
                 "orphan_reviews": orphan_reviews,
                 "confidence": dict(collections.Counter(b["confidence"] for b in bank))},
        "inputs": {"recv": str(recv),
                   "full_manifest_sha256": sha256_file(recv / MANIFESTS["full1343"])},
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("[write] summary.json", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
