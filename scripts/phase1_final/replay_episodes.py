#!/usr/bin/env python3
"""WP02 §4 环境重放试点：用 task_id + 原始逐轮 visible_response 驱动 TEST 服务。

三个子命令：

- ``prepare``（本机）：从 ``episodes.jsonl`` + ``responses.jsonl`` 取最终尝试的逐轮输出
  （EV-09：按 manifest_index 分组、turn==1 处切分尝试，取轮数与终止状态相符的最后一次），
  写成重放输入 JSONL。只读原始记录。
- ``run``（sulab，CPU）：对每题按 ``AgentRollout.run`` 的调用序列 reset → 逐轮 step，
  终止规则与 rollout 一致（context_limit / malformed / 422 invalid / action_valid=False /
  done|over / 30 步）。记录逐轮 Observation、action_valid、done、终局 8 项指标。
  可选 ``--tokenizer``：用 Qwen3-8B tokenizer（仅分词，CPU）按 eval 的 chat template
  重算每轮生成前输入 token 数，与原始 ``input_tokens_before_generation`` 对照。
  只依赖标准库与仓库内无第三方依赖的 ``rollout.prompt`` / ``rollout.protocol`` /
  ``rewards.shopsim_reward``；不 import torch（``--tokenizer`` 时 transformers 会在
  CPU 上加载 tokenizer，调用方须设 ``CUDA_VISIBLE_DEVICES=""``）。
- ``compare``（本机）：对照原始记录，输出逐题 / 逐轮 CSV 与分级。

重放结果只写入新文件，并带 ``provenance: replay-derived`` 标记；不写回、不冒充原始记录，
也不调用任何模型生成内容。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rewards.shopsim_reward import METRIC_KEYS, metrics_from_environment  # noqa: E402
from rollout.prompt import append_turn, build_initial_messages, policy_context_from_reset  # noqa: E402
from rollout.protocol import trace_visible_action  # noqa: E402

ENVIRONMENT_VERSION = "task-scoped-v3-multisession"
EVALUATION_RNG = {"strategy": "test_runtime_task_session_sha256_v1", "formal_eval_seed": 1}
METRICS = (*METRIC_KEYS, "r_alpha")
# 终局时步数等于轮数的状态；其余状态在执行动作前就终止，轮数 = 步数 + 1。
STEP_EQUALS_TURNS = {"success", "terminal_unsuccessful", "max_steps"}


def sha(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------- prepare

def final_attempts(eval_dir: Path) -> tuple[list[dict], dict[int, list[dict]], dict[int, int]]:
    episodes = read_jsonl(eval_dir / "episodes.jsonl")
    attempts: dict[int, list[list[dict]]] = defaultdict(list)
    with (eval_dir / "responses.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            index = int(row["manifest_index"])
            if row["turn"] == 1 or not attempts[index]:
                attempts[index].append([])
            attempts[index][-1].append(row)
    chosen, counts = {}, {}
    for episode in episodes:
        index = int(episode["manifest_index"])
        steps, status = int(episode["steps"]), episode["status"]
        allowed = ({steps} if status in STEP_EQUALS_TURNS else
                   {steps, steps + 1} if status == "invalid_action" else {steps + 1})
        full = [a for a in attempts[index]
                if len(a) in allowed and [r["turn"] for r in a] == list(range(1, len(a) + 1))]
        if not full:
            raise ValueError(f"no complete final attempt for manifest_index {index}")
        chosen[index] = full[-1]
        counts[index] = len(attempts[index])
    return episodes, chosen, counts


def stratified_sample(episodes: list[dict], per_status: dict[str, int], seed: int,
                      forced: list[int]) -> list[int]:
    rng = random.Random(seed)
    by_status: dict[str, list[int]] = defaultdict(list)
    for episode in episodes:
        by_status[episode["status"]].append(int(episode["manifest_index"]))
    picked = list(dict.fromkeys(forced))
    for status, count in per_status.items():
        pool = sorted(i for i in by_status.get(status, []) if i not in picked)
        picked += rng.sample(pool, min(count, len(pool)))
    return picked


def cmd_prepare(args: argparse.Namespace) -> None:
    eval_dir = Path(args.eval_dir)
    episodes, chosen, counts = final_attempts(eval_dir)
    by_index = {int(e["manifest_index"]): e for e in episodes}
    if args.all:
        indices = sorted(by_index)
    elif args.indices:
        indices = [int(x) for x in args.indices.split(",")]
    else:
        per_status = dict((k, int(v)) for k, v in (item.split("=") for item in args.per_status.split(",")))
        forced = [int(x) for x in args.force_indices.split(",")] if args.force_indices else []
        indices = stratified_sample(episodes, per_status, args.seed, forced)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for index in indices:
            episode = by_index[index]
            turns = [{
                "turn": r["turn"],
                "visible_response": r["visible_response"],
                "context_limit": bool(r.get("context_limit")),
                "model_called": r.get("model_called", True),
                "input_tokens_before_generation": r.get("input_tokens_before_generation"),
                "policy_observation": r.get("policy_observation"),
            } for r in chosen[index]]
            handle.write(json.dumps({
                "run": args.label, "source_eval_dir": str(eval_dir),
                "task_id": str(episode["task_id"]), "scenario": episode["scenario"],
                "manifest_index": index, "attempts_in_responses": counts[index],
                "original": {key: episode.get(key) for key in (
                    "status", "steps", "actions", "reward_metrics", "invalid_action_count",
                    "malformed_action_count", "generation_count")},
                "turns": turns,
            }, ensure_ascii=False) + "\n")
    print(json.dumps({"written": len(indices), "out": str(out), "indices": indices}))


# ---------------------------------------------------------------- run

class EnvError(RuntimeError):
    def __init__(self, message: str, kind: str, status_code: int | None = None):
        super().__init__(message)
        self.kind, self.status_code = kind, status_code


def http(endpoint: str, method: str, path: str, body: dict | None = None, timeout: float = 120.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(endpoint + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        try:
            detail = json.load(exc).get("error", "remote error")
        except ValueError:
            detail = "remote error"
        # 与 TeacherEnvClient 相同的分类：只有这两种错误计为策略无效动作。
        kind = "invalid_action" if str(detail) in {"invalid_action", "malformed_action"} else "environment"
        raise EnvError(f"HTTP {exc.code}: {detail}", kind, exc.code) from exc
    except urllib.error.URLError as exc:
        raise EnvError(str(exc), "infrastructure") from exc


class TokenCounter:
    def __init__(self, path: str):
        from transformers import AutoTokenizer  # 仅分词；调用方须设 CUDA_VISIBLE_DEVICES=""
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def __call__(self, messages: list[dict[str, str]]) -> int:
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                 enable_thinking=False)
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return len(ids)


def replay_one(item: dict, endpoint: str, counter: TokenCounter | None, max_action_steps: int) -> dict:
    scenario, task_id = item["scenario"], item["task_id"]
    result = {
        "provenance": "replay-derived", "run": item["run"], "task_id": task_id,
        "manifest_index": item["manifest_index"], "scenario": scenario,
        "cold_start": None,
        "replay_started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "max_steps", "steps": 0, "actions": [], "invalid_action_count": 0,
        "malformed_action_count": 0, "reward_metrics": {k: 0.0 for k in METRICS},
        "turns": [], "error": None, "terminal_payload": None,
    }
    started = time.monotonic()
    session_id = None
    try:
        result["cold_start"] = not http(endpoint, "GET", "/health").get("runtime_loaded")
        reset = http(endpoint, "POST", "/reset", {"scenario": scenario, "task_id": task_id})
        session_id = reset.get("session_id")
        if (reset.get("evaluation_rng") != EVALUATION_RNG or reset.get("task_id") != task_id
                or reset.get("scenario") != scenario
                or reset.get("environment_version") != ENVIRONMENT_VERSION):
            raise EnvError("reset contract mismatch", "infrastructure")
        result["internal_slot"] = reset.get("internal_slot")
        result["prompt_hash"] = (reset.get("policy_context") or {}).get("prompt_hash")
        context = policy_context_from_reset(reset, scenario)
        observation = reset["policy_observation"]
        messages = build_initial_messages(context, observation)
        result["system_sha256"] = sha(messages[0]["content"])
        for source in item["turns"]:
            if result["steps"] >= max_action_steps:
                result["error"] = "recorded_turns_exceed_max_steps"
                break
            turn = {"turn": source["turn"], "observation_before": observation,
                    "observation_before_sha256": sha(observation)}
            if counter is not None:
                turn["input_tokens_replay"] = counter(messages)
            result["turns"].append(turn)
            response = source["visible_response"]
            if source.get("context_limit"):
                # 原始轮次因上下文预算被截断：rollout 不解析、不执行该动作。
                result["status"] = "context_limit"
                turn["terminated"] = "context_limit"
                break
            trace = trace_visible_action(response)
            if not trace["canonical"]:
                result["status"], turn["terminated"] = "malformed_action", "malformed_action"
                result["malformed_action_count"] += 1
                break
            try:
                payload = http(endpoint, "POST", "/step", {"session_id": session_id, "response": response})
            except EnvError as exc:
                if exc.kind != "invalid_action":
                    raise
                result["status"], turn["terminated"] = "invalid_action", "invalid_action_422"
                result["invalid_action_count"] += 1
                break
            if payload.get("session_id") != session_id or payload.get("task_id") != task_id:
                raise EnvError("step identity mismatch", "infrastructure")
            turn.update(action=str(payload.get("action", trace["extracted_action"])),
                        action_valid=payload.get("action_valid"),
                        done=bool(payload.get("done") or payload.get("over")))
            result["actions"].append(turn["action"])
            result["steps"] += 1
            messages = append_turn(messages, response, payload["policy_observation"])
            observation = payload["policy_observation"]
            turn["observation_after_sha256"] = sha(observation)
            if payload.get("action_valid") is False:
                result["status"], turn["terminated"] = "invalid_action", "action_valid_false"
                result["invalid_action_count"] += 1
                break
            if turn["done"]:
                result["reward_metrics"] = metrics_from_environment(payload, alpha=1.0)
                result["status"] = ("success" if result["reward_metrics"]["r_succ"] == 1.0
                                    else "terminal_unsuccessful")
                result["terminal_payload"] = {k: payload.get(k) for k in ("reward", "reward_detail", "done", "over")}
                turn["terminated"] = "done"
                break
        else:
            if result["steps"] < max_action_steps:
                result["error"] = "recorded_turns_exhausted_before_termination"
        result["final_observation"] = observation
        result["final_observation_sha256"] = sha(observation)
    except Exception as exc:  # 记录基础设施错误，不伪造终局
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["status"] = "replay_error"
    finally:
        if session_id:
            try:
                http(endpoint, "POST", "/release", {"session_id": session_id})
            except Exception as exc:  # pragma: no cover - 记录即可
                result["release_error"] = str(exc)
        result["wall_time_s"] = time.monotonic() - started
    return result


EXIT_STOP_FILE, EXIT_SERVICE_DOWN = 4, 3


def service_healthy(endpoint: str) -> bool:
    try:
        return http(endpoint, "GET", "/health", timeout=10).get("status") == "ok"
    except Exception:
        return False


def done_keys(out: Path) -> set:
    """已写盘的 (run, manifest_index, tag)；容忍中断时写了一半的末行。"""
    keys = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            keys.add((row["run"], row["manifest_index"], row.get("tag")))
    return keys


def cmd_run(args: argparse.Namespace) -> None:
    counter = TokenCounter(args.tokenizer) if args.tokenizer else None
    endpoint = args.endpoint.rstrip("/")
    out = Path(args.out)
    done = done_keys(out)  # 断点续跑：只追加，已完成的 (run, manifest_index, tag) 跳过
    if out.exists() and out.stat().st_size and not out.read_bytes().endswith(b"\n"):
        with out.open("a", encoding="utf-8") as handle:
            handle.write("\n")  # 截断的半行单独成行，读取时被忽略
    items = []
    for path in args.input:
        items += read_jsonl(Path(path))
    stop_file = Path(args.stop_file) if args.stop_file else None
    with out.open("a", encoding="utf-8") as handle:
        for item in items:
            key = (item["run"], item["manifest_index"], args.tag)
            if key in done:
                continue
            if stop_file is not None and stop_file.exists():
                print(json.dumps({"event": "stop_file", "next": key}), flush=True)
                sys.exit(EXIT_STOP_FILE)
            row = replay_one(item, endpoint, counter, args.max_action_steps)
            row["tag"] = args.tag
            if row["status"] == "replay_error" and not service_healthy(endpoint):
                # 服务掉线：该题不写盘，由驱动重启服务后续跑（重启后首题为冷启动，已逐题记录）。
                print(json.dumps({"event": "service_down", "next": key, "error": row["error"]}), flush=True)
                sys.exit(EXIT_SERVICE_DOWN)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(json.dumps({k: row.get(k) for k in ("run", "manifest_index", "task_id", "cold_start",
                                                    "status", "steps", "error", "wall_time_s")}), flush=True)


# ---------------------------------------------------------------- derive（不含原文的派生表）

NAV_BUTTONS = {"back to search", "next >", "< prev"}
ITEM_BUTTONS = {"back to search", "< prev", "description", "features", "reviews", "buy now"}
PAGE_RE = __import__("re").compile(r"^Page (\d+) \(Total results: (\d+)\)$")
PAGE_SIZE = 20  # 上游 TEST 服务每页结果数；compare 时校验每页不超过该值


def split_policy_observation(text: str) -> tuple[list[str], bool | None, list[str]]:
    """policy_observation = 页面文本 + "\\n\\n搜索功能是否可用: X" + "\\n\\n可点击的按钮: <JSON>"。"""
    main, clickables, search = text, [], None
    if "\n\n可点击的按钮: " in main:
        main, raw = main.rsplit("\n\n可点击的按钮: ", 1)
        try:
            clickables = [str(x) for x in json.loads(raw)]
        except ValueError:
            clickables = []
    if "\n\n搜索功能是否可用: " in main:
        main, raw = main.rsplit("\n\n搜索功能是否可用: ", 1)
        search = raw.strip() == "True"
    return main.split(" [SEP] "), search, clickables


def parse_page(text: str) -> dict:
    """按固定规则从一页 Observation 抽取结构化字段（不返回原文）。"""
    segs, search, clickables = split_policy_observation(text)
    lower = [c.lower() for c in clickables]
    info: dict = {"page_type": "other", "search_available": search, "result_ids": [],
                  "results_page": None, "results_total": None, "option_groups": None}
    if segs and segs[0].startswith("Thank you for shopping"):
        info["page_type"] = "purchase_done"
        if "Purchased" in segs:
            i = segs.index("Purchased")
            if i + 2 < len(segs) and segs[i + 1] == "asin":
                info["purchased_id"] = segs[i + 2]
        return info
    pages = [PAGE_RE.match(s) for s in segs]
    page = next((m for m in pages if m), None)
    if page:
        info.update(page_type="search_results", results_page=int(page.group(1)),
                    results_total=int(page.group(2)),
                    result_ids=[c for c, lc in zip(clickables, lower) if lc not in NAV_BUTTONS])
        return info
    if "buy now" in lower:
        info["page_type"] = "item_detail"
        option_values = {lc for lc in lower if lc not in ITEM_BUTTONS}
        try:
            start = segs.index("< Prev") + 1
            price = next(i for i in range(start, len(segs)) if segs[i].startswith("价格:"))
        except (ValueError, StopIteration):
            return info  # 无法定位规格区：option_groups 记为 None（不可解析）
        groups: dict[str, list[str]] = {}
        current = None
        for seg in segs[start:price - 1]:  # price-1 是商品标题
            if seg.lower() in option_values:
                groups.setdefault(current if current is not None else "?", []).append(seg)
            else:
                current = seg
                groups.setdefault(current, [])
        info["option_groups"] = groups
        return info
    if "< prev" in lower:
        info["page_type"] = "item_subpage"  # Description / Features / Reviews
    elif search and (len(segs) == 1 or segs[0] == "WebShop"):
        info["page_type"] = "search_home"  # 首轮指令页，或 Back to Search 后的搜索首页
    return info


def action_arg(action: str | None) -> tuple[str | None, str | None]:
    if not action or "[" not in action or not action.endswith("]"):
        return None, None
    name, arg = action.split("[", 1)
    return name, arg[:-1]


def derive_episode(replay: dict) -> tuple[list[dict], dict]:
    """逐轮派生行 + 题级曝光汇总。行对应“第 k 轮生成前模型看到的页面”及该轮执行的动作。"""
    target = str(replay["task_id"])
    observations = [t["observation_before"] for t in replay["turns"]]
    actions = [t.get("action") for t in replay["turns"]]
    if replay.get("final_observation") is not None and replay["steps"] == len(replay["turns"]):
        observations.append(replay["final_observation"])  # 最后一步执行后的页面
        actions.append(None)
    rows, last_results, product, selected, query = [], [], None, {}, None
    summary = {"target_ever_in_results": False, "target_first_rank_global": None,
               "target_ever_clicked": False, "target_detail_visited": False, "purchased_id": None,
               "n_search_actions": 0, "n_result_pages_seen": 0, "distinct_ids_seen": 0,
               "max_page_size": 0}
    seen: set[str] = set()
    for k, (text, action) in enumerate(zip(observations, actions), start=1):
        info = parse_page(text)
        ids = info["result_ids"]
        rank = ids.index(target) + 1 if target in ids else None
        rank_global = ((info["results_page"] - 1) * PAGE_SIZE + rank) if rank and info["results_page"] else None
        on_detail = info["page_type"] == "item_detail"
        if info["page_type"] == "search_results":
            last_results = ids
            summary["n_result_pages_seen"] += 1
            summary["max_page_size"] = max(summary["max_page_size"], len(ids))
            seen.update(ids)
            if rank:
                summary["target_ever_in_results"] = True
                if summary["target_first_rank_global"] is None:
                    summary["target_first_rank_global"] = rank_global
        if info.get("purchased_id"):
            summary["purchased_id"] = info["purchased_id"]
        detail_product = product if info["page_type"] in {"item_detail", "item_subpage"} else None
        if on_detail and detail_product == target:
            summary["target_detail_visited"] = True
        groups = info["option_groups"]
        rows.append({
            "run": replay["run"], "manifest_index": replay["manifest_index"], "task_id": target,
            "turn": k, "is_final_observation": action is None and k > len(replay["turns"]),
            "page_type": info["page_type"], "last_search_query": query,
            "results_page": info["results_page"], "results_total": info["results_total"],
            "n_results": len(ids), "result_ids": " ".join(ids),
            "target_in_results": rank is not None, "target_rank_in_page": rank,
            "target_rank_global": rank_global,
            "on_detail_page": on_detail, "detail_product_id": detail_product,
            "detail_is_target": detail_product == target if detail_product else None,
            "option_groups": (json.dumps({g: len(v) for g, v in groups.items()}, ensure_ascii=False)
                              if groups is not None else None),
            "selected_options": json.dumps(selected, ensure_ascii=False) if detail_product else None,
            "action": action, "action_clicks_target": action == f"click[{target}]",
        })
        # 按本轮动作更新导航状态（供下一轮使用）
        name, arg = action_arg(action)
        if name == "search":
            query, product, selected = arg, None, {}
            summary["n_search_actions"] += 1
        elif name == "click" and arg is not None:
            if info["page_type"] == "search_results" and arg in ids:
                product, selected = arg, {}
                if arg == target:
                    summary["target_ever_clicked"] = True
            elif on_detail and groups:
                for group, values in groups.items():
                    if arg.lower() in {v.lower() for v in values}:
                        selected[group] = next(v for v in values if v.lower() == arg.lower())
            elif arg.lower() == "back to search":
                product, selected = None, {}
            elif arg.lower() == "< prev" and info["page_type"] == "item_detail":
                product, selected = None, {}  # 详情页 < Prev 回到结果页
    summary["distinct_ids_seen"] = len(seen)
    summary["target_shown_not_clicked"] = summary["target_ever_in_results"] and not summary["target_ever_clicked"]
    return rows, summary


# ---------------------------------------------------------------- compare

def cmd_compare(args: argparse.Namespace) -> None:
    inputs = {}
    for path in args.input:
        for item in read_jsonl(Path(path)):
            inputs[(item["run"], item["manifest_index"])] = item
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    episode_rows, obs_rows = [], []
    exposure_writer = exposure_handle = None
    if args.exposure_out:
        import gzip
        exposure_handle = gzip.open(args.exposure_out, "wt", encoding="utf-8", newline="")
    lines = (line for path in args.replay for line in Path(path).open(encoding="utf-8"))
    for line in lines:
        try:
            replay = json.loads(line)
        except ValueError:
            continue  # 中断时写了一半的末行
        item = inputs[(replay["run"], replay["manifest_index"])]
        orig = item["original"]
        metric_diffs = [k for k in METRICS if abs(float(orig["reward_metrics"][k])
                                                   - float(replay["reward_metrics"][k])) > 1e-9]
        token_pairs = [(t.get("input_tokens_before_generation"), r.get("input_tokens_replay"))
                       for t, r in zip(item["turns"], replay["turns"])]
        token_checked = [p for p in token_pairs if p[0] is not None and p[1] is not None]
        token_match = (len(token_checked) == len(item["turns"]) and all(a == b for a, b in token_checked)
                       if token_checked else None)
        obs_pairs = [(t.get("policy_observation"), r.get("observation_before"))
                     for t, r in zip(item["turns"], replay["turns"])]
        has_obs = all(p[0] is not None for p in obs_pairs) and bool(obs_pairs)
        obs_match_count = sum(a == b for a, b in obs_pairs) if has_obs else None
        if has_obs:
            for turn, (a, b) in zip(item["turns"], obs_pairs):
                obs_rows.append({"run": replay["run"], "tag": replay.get("tag"),
                                 "manifest_index": replay["manifest_index"], "task_id": replay["task_id"],
                                 "turn": turn["turn"], "original_sha256": sha(a), "replay_sha256": sha(b),
                                 "exact_match": a == b, "original_chars": len(a), "replay_chars": len(b or "")})
        status_match = orig["status"] == replay["status"]
        steps_match = orig["steps"] == replay["steps"]
        actions_match = list(orig["actions"]) == list(replay["actions"])
        turns_consumed = len(replay["turns"]) == len(item["turns"])
        terminal_match = (status_match and steps_match and actions_match and not metric_diffs
                          and turns_consumed and replay.get("error") is None)
        if replay["status"] == "replay_error" or replay.get("error"):
            grade = "无法重建"
        elif not terminal_match:
            grade = "无法确认"
        elif has_obs:
            grade = ("原始记录（重放逐字复现）" if obs_match_count == len(obs_pairs) else "无法确认")
        elif token_match:
            grade = "经验证可重建（replay-derived）"
        else:
            grade = "无法确认"
        episode_rows.append({
            "run": replay["run"], "tag": replay.get("tag"), "manifest_index": replay["manifest_index"],
            "task_id": replay["task_id"], "cold_start": replay["cold_start"],
            "orig_status": orig["status"], "replay_status": replay["status"],
            "orig_steps": orig["steps"], "replay_steps": replay["steps"],
            "status_match": status_match, "steps_match": steps_match, "actions_match": actions_match,
            "metrics_match": not metric_diffs, "metric_diffs": ";".join(metric_diffs),
            "turns_recorded": len(item["turns"]), "turns_replayed": len(replay["turns"]),
            "terminal_match": terminal_match,
            "token_turns_checked": len(token_checked),
            "token_turns_match": sum(a == b for a, b in token_checked),
            "token_match_all": token_match,
            "obs_turns": len(obs_pairs) if has_obs else None, "obs_turns_exact": obs_match_count,
            "orig_r_succ": orig["reward_metrics"]["r_succ"], "replay_r_succ": replay["reward_metrics"]["r_succ"],
            "orig_r_loose": orig["reward_metrics"]["r_loose"], "replay_r_loose": replay["reward_metrics"]["r_loose"],
            "attempts_in_responses": item["attempts_in_responses"],
            "replay_error": replay.get("error"), "replay_wall_time_s": round(replay["wall_time_s"], 3),
            "grade": grade,
        })
        if exposure_handle is not None:
            rows, exposure = derive_episode(replay)
            if exposure_writer is None:
                exposure_writer = csv.DictWriter(exposure_handle, fieldnames=list(rows[0]))
                exposure_writer.writeheader()
            exposure_writer.writerows(rows)
            episode_rows[-1].update({"orig_r_succ_is_fail": float(orig["reward_metrics"]["r_succ"]) != 1.0,
                                     **{f"exp_{k}": v for k, v in exposure.items()}})
    if exposure_handle is not None:
        exposure_handle.close()
    mismatches = [row for row in episode_rows if not row["grade"].startswith(("经验证", "原始记录"))]
    for name, rows in ((args.results_name, episode_rows), ("observation_match.csv", obs_rows),
                       ("mismatches_" + args.results_name, mismatches)):
        if rows or (name.startswith("mismatches_") and episode_rows):  # 不一致清单即使为空也写表头
            with (out / name).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list((rows or episode_rows)[0]))
                writer.writeheader()
                writer.writerows(rows)
    summary: dict = {}
    for row in episode_rows:
        key = f'{row["run"]}/{row["tag"]}'
        s = summary.setdefault(key, Counter())
        s["episodes"] += 1
        for flag in ("status_match", "steps_match", "actions_match", "metrics_match", "terminal_match"):
            s[flag] += bool(row[flag])
        s["token_turns_checked"] += row["token_turns_checked"]
        s["token_turns_match"] += row["token_turns_match"]
        s["obs_turns"] += row["obs_turns"] or 0
        s["obs_turns_exact"] += row["obs_turns_exact"] or 0
        s["grade:" + row["grade"]] += 1
        s["replay_wall_time_s"] += row["replay_wall_time_s"]
        s["replay_steps"] += row["replay_steps"]
        if "exp_target_ever_in_results" in row and row["orig_r_succ_is_fail"]:
            s["fail_episodes"] += 1
            s["fail_target_never_in_results"] += not row["exp_target_ever_in_results"]
            s["fail_target_shown_not_clicked"] += bool(row["exp_target_shown_not_clicked"])
            s["fail_target_clicked"] += bool(row["exp_target_ever_clicked"])
            s["max_page_size"] = max(s["max_page_size"], row["exp_max_page_size"])
    print(json.dumps({k: dict(v) for k, v in summary.items()}, ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--all", action="store_true")
    p.add_argument("--indices")
    p.add_argument("--per-status", default="success=2,terminal_unsuccessful=2,invalid_action=2,"
                                           "max_steps=2,context_limit=2,malformed_action=1")
    p.add_argument("--force-indices", help="必选的 manifest_index（如各运行段首题）")
    p.add_argument("--seed", type=int, default=20261201)
    r = sub.add_parser("run")
    r.add_argument("--input", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--tag", default="main")
    r.add_argument("--endpoint", default="http://127.0.0.1:5200")
    r.add_argument("--tokenizer")
    r.add_argument("--max-action-steps", type=int, default=30)
    r.add_argument("--stop-file", help="该文件存在时，在下一题开始前安全退出（退出码 4）")
    c = sub.add_parser("compare")
    c.add_argument("--input", nargs="+", required=True)
    c.add_argument("--replay", nargs="+", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--results-name", default="replay_results.csv")
    c.add_argument("--exposure-out", help="写逐轮派生表（不含原文，.csv.gz），并在逐题表中加曝光列")
    args = parser.parse_args()
    {"prepare": cmd_prepare, "run": cmd_run, "compare": cmd_compare}[args.command](args)


if __name__ == "__main__":
    main()
