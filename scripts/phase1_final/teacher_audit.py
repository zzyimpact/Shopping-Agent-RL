#!/usr/bin/env python3
"""Phase I 收尾 WP02 §2：Teacher 原始采集与冻结数据审计（只读、可重跑）。

用法（建议加 -I，避免从数据目录加载模块）：

    python3 -I scripts/phase1_final/teacher_audit.py \
        --handoff-root /data/.../phase1-final-audit-handoff-v1/x \
        --subset-release /data/.../t005-t014-fixed128-v1 \
        --out experiments/results/phase1_final/teacher_audit

设计要点：
- 所有输入只读；SQLite 先复制到临时目录，再以 mode=ro 打开做 integrity_check；
- 复用仓库内的冻结门（scripts/freeze_sft_dataset.py::direct_target_search）、
  消息投影（training.sft_data.project_messages）、子集构造
  （scripts/make_sft_subsets.py::build_subsets）与动作归一化
  （rollout.diversity.normalize_action），保证复现口径一致；
- 输出只含统计、ID 与短证据片段，不复制轨迹全文，不输出任何密钥。
- 分阶段写盘：每个阶段结束即写对应文件，中断后可用 --stages 只重跑部分阶段。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import shutil
import sqlite3
import statistics
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rollout.diversity import normalize_action  # noqa: E402
from rollout.prompt import PERSONA_SANITIZER_VERSION, sanitize_persona  # noqa: E402
from training.sft_data import project_messages  # noqa: E402

RUN_ID = "formal-20260909T035508Z-17af7151"
HIST_FROZEN_SHA = "e61bb4515d07da9a1c589454b9bfeefd31c57ed306675ac809998c1040e6646c"
# 与 src/rollout/formal_collector.py 保持一致（不 import 该模块以免引入 yaml 依赖）
INFRA_STATUSES = {"infrastructure_interrupted", "provider_config_error", "provider_model_mismatch",
                  "environment_fatal_error", "cancelled"}
PERSONA_MARKER = "\n用户的个人文档是："
NAV_CLICKS = {"back to search", "next >", "< prev", "description", "features", "reviews",
              "attributes", "buy now"}
ASIN_RE = re.compile(r"\b\d{8,14}\b")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (pos - lo), 3)


def describe(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": round(statistics.fmean(values), 3), "min": min(values),
            "p25": pct(values, .25), "p50": pct(values, .5), "p75": pct(values, .75),
            "p90": pct(values, .9), "p99": pct(values, .99), "max": max(values)}


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    fields = fields or (list(rows[0].keys()) if rows else [])
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                        for k, v in r.items()})


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
                    encoding="utf-8")


def snippet(text: str, needle: str, width: int = 40) -> str:
    i = text.find(needle)
    if i < 0:
        return ""
    return text[max(0, i - width): i + len(needle) + width].replace("\n", " ")


# ---------------------------------------------------------------------------
# 单条 attempt 的特征抽取
# ---------------------------------------------------------------------------

def persona_of(record: dict) -> dict:
    p = ((record.get("evaluator_only") or {}).get("goal") or {}).get("user_persona")
    return p if isinstance(p, dict) else {}


def system_persona(record: dict) -> tuple[dict | None, str]:
    msgs = record.get("messages") or []
    if not msgs or not isinstance(msgs[0], dict):
        return None, ""
    sysc = str(msgs[0].get("content", ""))
    if PERSONA_MARKER not in sysc:
        return None, sysc
    prefix, enc = sysc.rsplit(PERSONA_MARKER, 1)
    try:
        return json.loads(enc), prefix
    except json.JSONDecodeError:
        return None, prefix


def obs_asins(obs: str) -> list[str]:
    """从 policy observation 的 [SEP] 分段中按顺序取商品 ID。"""
    return [seg.strip() for seg in obs.split("[SEP]") if re.fullmatch(r"\s*\d{8,14}\s*", seg)]


def extract(record: dict, *, db_status: str, path: str) -> dict[str, Any]:
    goal = ((record.get("evaluator_only") or {}).get("goal") or {})
    # 部分中断记录 evaluator_only 只有 task_id；single_persona 的 task_id 即目标商品 ID
    asin = str(goal.get("asin") or record.get("task_id") or "")
    actions = [a for a in (record.get("actions") or [])]
    norm = [normalize_action(a) for a in actions]
    kinds = Counter(k for k, _ in norm)
    product_clicks = [arg for k, arg in norm if k == "click" and re.fullmatch(r"\d{8,14}", arg)]
    nav = Counter(arg for k, arg in norm if k == "click" and arg in NAV_CLICKS)
    option_clicks = sum(1 for k, arg in norm if k == "click" and arg not in NAV_CLICKS
                        and not re.fullmatch(r"\d{8,14}", arg))
    envd = record.get("environment_diagnostics") or []
    invalid_steps = [d.get("step") for d in envd if isinstance(d, dict) and d.get("action_valid") is False]
    apid = record.get("api_diagnostics") or []
    # 与 formal_collector.summary_from_state 同口径：HTTP 429/5xx 记在记录级 retry_events
    http = Counter(str(e.get("status_code")) for e in (record.get("retry_events") or []) if isinstance(e, dict))
    pobs = [str(x) for x in (record.get("policy_observations") or [])]
    vis = [str(x) for x in (record.get("visible_responses") or [])]
    # 目标 ID 首次出现在观测中的步（observation i 是第 i 个 assistant 回复前看到的页面）
    first_obs_step = next((i for i, o in enumerate(pobs) if asin and asin in o), None)
    first_mention_step = next((i for i, v in enumerate(vis) if asin and asin in v), None)
    pre_obs_mention = (first_mention_step is not None
                       and (first_obs_step is None or first_mention_step < first_obs_step))
    # 首个搜索结果页中目标排名
    target_rank_first_page = None
    search_idx = next((i for i, (k, _) in enumerate(norm) if k == "search"), None)
    if search_idx is not None and search_idx + 1 < len(pobs):
        ids = obs_asins(pobs[search_idx + 1])
        if asin in ids:
            target_rank_first_page = ids.index(asin) + 1
        elif ids:
            target_rank_first_page = 0  # 首页有结果但目标不在其中
    persona = persona_of(record)
    sp, _prefix = system_persona(record)
    uid_raw = str((sp or {}).get("用户ID", "")) if isinstance(sp, dict) else ""
    uid_digits = re.sub(r"\D", "", uid_raw)
    sanitized = sanitize_persona(sp) if isinstance(sp, dict) else {}
    sanitized_text = json.dumps(sanitized, ensure_ascii=False)
    kw = []
    beh = persona.get("行为特征") if isinstance(persona.get("行为特征"), dict) else {}
    for key in ("最近14天搜索关键词",):
        v = beh.get(key)
        if isinstance(v, list):
            kw += [str(x) for x in v if str(x).strip()]
    queries = [arg for k, arg in norm if k == "search"]
    name = str(goal.get("name") or "")
    kw_in_name = any(k and k in name for k in kw)
    first_q = queries[0] if queries else ""
    q_has_kw = any(k and (k.lower() in first_q or first_q in k.lower()) for k in kw) if first_q else False
    tp = record.get("terminal_purchase") or {}
    rm = record.get("reward_metrics") or {}
    demo = persona.get("人口属性") if isinstance(persona.get("人口属性"), dict) else {}
    tx = persona.get("交易特征") if isinstance(persona.get("交易特征"), dict) else {}
    tc = record.get("teacher_config") or {}
    fw = record.get("formal_work") or {}
    msgs = record.get("messages") or []
    ctx_chars = sum(len(str(m.get("content", ""))) for m in msgs if isinstance(m, dict))
    out_chars = sum(len(v) for v in vis)
    recovered = bool(invalid_steps) and db_status == "accepted"
    after_invalid_ok = bool(invalid_steps) and len(actions) > max(s or 0 for s in invalid_steps)
    return {
        "attempt_id": record.get("attempt_id"), "accepted_id": record.get("accepted_id"),
        "task_id": str(record.get("task_id")), "db_status": db_status, "file_status": record.get("status"),
        "termination_reason": record.get("termination_reason"), "rejection_reason": record.get("rejection_reason"),
        "failure_class": record.get("failure_class"), "interruption": record.get("interruption"),
        "pass": fw.get("pass"), "attempt_ordinal": fw.get("attempt_ordinal"), "source": fw.get("source"),
        "coverage_slot": fw.get("coverage_slot"), "teacher_attempt": record.get("teacher_attempt"),
        "teacher_model": tc.get("model"), "reasoning_effort": tc.get("reasoning_effort"),
        "api_style": tc.get("api_style"),
        "returned_models": sorted({str(d.get("model")) for d in apid if isinstance(d, dict) and d.get("model")}),
        "started_at": record.get("started_at"), "finished_at": record.get("finished_at"),
        "wall_s": round(float(record.get("trajectory_attempt_wall_time_s") or 0), 2),
        "steps": len(actions), "n_search": kinds.get("search", 0), "n_click": kinds.get("click", 0),
        "n_unparsed": kinds.get("invalid", 0), "n_product_clicks": len(product_clicks),
        "n_distinct_products": len(set(product_clicks)), "n_option_clicks": option_clicks,
        "n_back_to_search": nav.get("back to search", 0), "n_next_page": nav.get("next >", 0),
        "n_prev": nav.get("< prev", 0),
        "n_detail_views": nav.get("description", 0) + nav.get("features", 0) + nav.get("reviews", 0),
        "n_buy": nav.get("buy now", 0),
        "invalid_steps": len(invalid_steps), "continued_after_invalid": after_invalid_ok,
        "recovered_to_accept": recovered,
        "api_calls": len(apid), "http_429": http.get("429", 0),
        "http_5xx": sum(v for k, v in http.items() if len(k) == 3 and k.startswith("5")),
        "infra_retries": int(record.get("infrastructure_retries") or 0),
        "input_tokens": int(record.get("total_input_tokens") or 0),
        "output_tokens": int(record.get("total_output_tokens") or 0),
        "ctx_chars": ctx_chars, "out_chars": out_chars,
        "done": record.get("done"), "r_succ": rm.get("r_succ"), "r_finish": rm.get("r_finish"),
        "r_strict": rm.get("r_strict"), "r_loose": rm.get("r_loose"),
        "purchased_asin": tp.get("asin"), "purchase_is_goal": (str(tp.get("asin")) == asin) if tp else None,
        "goal_asin": asin, "category": goal.get("category"),
        "first_product_click_is_goal": (product_clicks[0] == asin) if product_clicks else None,
        "target_rank_first_page": target_rank_first_page,
        "first_obs_step_with_goal": first_obs_step, "first_mention_step_goal": first_mention_step,
        "pre_observation_goal_mention": pre_obs_mention,
        "search_contains_goal_asin": any(asin and asin in q for q in queries),
        "assistant_mentions_userid": any(("用户ID" in v) or ("user id" in v.lower()) for v in vis),
        "assistant_mentions_U_asin": any(asin and ("U" + asin) in v for v in vis),
        "sys_has_persona": sp is not None, "sys_has_userid": isinstance(sp, dict) and "用户ID" in sp,
        "userid_equals_goal": bool(asin) and uid_digits == asin,
        "userid_placeholder": bool(uid_digits) and uid_digits != asin,
        "userid_placeholder_value": uid_raw.strip(", ") if (uid_digits and uid_digits != asin) else "",
        "goal_record_present": bool(goal),
        "sanitized_persona_contains_goal": bool(asin) and asin in sanitized_text,
        "persona_has_reasoning_key": isinstance(sp, dict) and "__reasoning__" in sp,
        "persona_kw_in_goal_name": kw_in_name, "first_query_uses_persona_kw": q_has_kw,
        "n_persona_kw": len(kw),
        "gender": demo.get("性别"), "age_band": str(demo.get("年龄段", "")).strip(", ").strip(),
        "member_level": demo.get("会员等级"), "spend_level": demo.get("消费等级"),
        "promo_sensitive": tx.get("是否促销敏感"),
        "instruction_text": goal.get("instruction_text"), "goal_name": name,
        "path": path,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--handoff-root", required=True, help="phase1-final-audit-handoff-v1/x 目录")
    p.add_argument("--subset-release", default=None, help="t005-t014-fixed128-v1 目录（可缺）")
    p.add_argument("--out", required=True)
    p.add_argument("--sample-seed", default="wp02-teacher-audit-v1")
    return p.parse_args()


def main() -> int:
    a = parse_args()
    root = Path(a.handoff_root).resolve()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    run = root / "teacher-raw-collection/data/teacher_raw/single_persona" / RUN_ID
    frozen = root / "teacher-frozen-and-selection/data/sft_frozen/single_persona_budgeted_v1"
    tman = root / "teacher-frozen-and-selection/teacher_manifests"
    replay = root / "shopsimulator-replay-inputs/task-manifests"
    freeze_mod = load_module("freeze_sft_dataset", REPO / "scripts/freeze_sft_dataset.py")
    subset_mod = load_module("make_sft_subsets", REPO / "scripts/make_sft_subsets.py")

    # ---------------- 阶段 1：身份与完整性 ----------------
    identity: dict[str, Any] = {"run_dir": str(run.relative_to(root)), "handoff_root": str(root)}
    tmpdir = Path(tempfile.mkdtemp(prefix="teacher_audit_"))
    try:
        copy = tmpdir / "state.sqlite"
        shutil.copy2(run / "state.sqlite", copy)
        identity["state_sqlite_sha256"] = sha256_file(run / "state.sqlite")
        db = sqlite3.connect(f"file:{copy}?mode=ro", uri=True)
        identity["sqlite_integrity_check"] = db.execute("PRAGMA integrity_check").fetchone()[0]
        att_rows = db.execute("SELECT attempt_id,task_id,status,artifact_path,teacher_attempt,started_at,"
                              "finished_at FROM attempts ORDER BY rowid").fetchall()
        acc_rows = db.execute("SELECT accepted_id,attempt_id,task_id,artifact_path,accepted_at "
                              "FROM accepted ORDER BY rowid").fetchall()
        state = json.loads(db.execute("SELECT value FROM run_state WHERE key='formal_state'").fetchone()[0])
        run_status = db.execute("SELECT value FROM run_state WHERE key='status'").fetchone()
        db.close()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    identity["sqlite_rows"] = {"attempts": len(att_rows), "accepted": len(acc_rows)}
    identity["run_state_status"] = run_status[0] if run_status else None
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    run_manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    identity["summary_json"] = summary
    identity["run_manifest_selected"] = {k: run_manifest.get(k) for k in (
        "teacher_model", "reasoning_effort", "api_style", "git_commit", "policy_version", "policy_hash",
        "max_action_steps", "environment_version", "primary_manifest_hash", "train_manifest_hash",
        "system_prompt_hash", "seed", "workers")}
    # 目录 ↔ 数据库双向对齐
    att_files = {f"attempts/{p.name}" for p in (run / "attempts").glob("*.json")}
    acc_files = {f"accepted/{p.name}" for p in (run / "accepted").glob("*.json")}
    db_att_paths = {r[3] for r in att_rows}
    db_acc_paths = {r[3] for r in acc_rows}
    identity["alignment"] = {
        "attempt_files": len(att_files), "accepted_files": len(acc_files),
        "attempt_db_minus_files": len(db_att_paths - att_files), "attempt_files_minus_db": len(att_files - db_att_paths),
        "accepted_db_minus_files": len(db_acc_paths - acc_files), "accepted_files_minus_db": len(acc_files - db_acc_paths),
        "logs_dir_entries": len(list((run / "logs").iterdir())) if (run / "logs").exists() else None,
        "processed_attempt_ids_in_state": len(state.get("processed_attempt_ids", [])),
        "processed_equals_db_attempts": set(state.get("processed_attempt_ids", [])) == {r[0] for r in att_rows},
    }
    # 冻结文件哈希
    fz = {}
    for name in ("train.jsonl", "manifest.json", "selection_manifest.json", "stats.json", "token_length_stats.json"):
        fz[name] = sha256_file(frozen / name)
    identity["frozen_file_sha256"] = fz
    identity["train_jsonl_matches_historical"] = fz["train.jsonl"] == HIST_FROZEN_SHA
    fman = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    identity["manifest_dataset_content_sha256_matches"] = fman.get("dataset_content_sha256") == fz["train.jsonl"]
    for name in ("sft_task_manifest_single_persona.json", "train_single_persona.json"):
        identity.setdefault("teacher_manifest_sha256", {})[name] = sha256_file(tman / name)
    identity["train_manifest_sha_matches_frozen_manifest"] = (
        identity["teacher_manifest_sha256"]["train_single_persona.json"] == fman.get("train_manifest_sha256"))
    # manifest 的 2673 源文件哈希全查
    src_h = fman.get("source_artifact_sha256", {})
    actual_acc_h = {p.name: sha256_file(p) for p in (run / "accepted").glob("*.json")}
    mism = [k for k, v in src_h.items() if actual_acc_h.get(k) != v]
    identity["manifest_source_hashes"] = {"listed": len(src_h), "checked": len(src_h), "mismatch": len(mism),
                                         "missing_in_accepted": sum(1 for k in src_h if k not in actual_acc_h),
                                         "accepted_not_listed": sum(1 for k in actual_acc_h if k not in src_h),
                                         "mismatch_examples": mism[:5]}
    sel = json.loads((frozen / "selection_manifest.json").read_text(encoding="utf-8"))
    sel_m = [x["path"] for x in sel["artifacts"] if actual_acc_h.get(x["path"]) != x["sha256"]]
    identity["selection_manifest_hashes"] = {"artifacts": len(sel["artifacts"]), "mismatch": len(sel_m)}
    write_json(out / "identity.json", identity)
    print("[1/7] identity done", flush=True)

    # ---------------- 阶段 2：逐 attempt 特征 ----------------
    status_by_id = {r[0]: r[2] for r in att_rows}
    acc_by_attempt = {r[1]: r for r in acc_rows}
    rows: list[dict[str, Any]] = []
    records_cache: dict[str, dict] = {}
    file_db_status_mismatch = Counter()
    for (aid, tid, st, path, tatt, s_at, f_at) in att_rows:
        rec = json.loads((run / path).read_text(encoding="utf-8"))
        r = extract(rec, db_status=st, path=path)
        r["accepted_id"] = acc_by_attempt[aid][0] if aid in acc_by_attempt else None
        if not (rec.get("status") == st or (st == "accepted" and rec.get("status") == "candidate_success")):
            file_db_status_mismatch[(st, rec.get("status"))] += 1
        rows.append(r)
    identity["file_vs_db_status_mismatch"] = {f"{k[0]}|{k[1]}": v for k, v in file_db_status_mismatch.items()}
    # accepted 文件与对应 attempt 文件是否同源
    acc_records: dict[str, dict] = {}
    diff_fields = Counter()
    for (acc_id, aid, tid, path, at) in acc_rows:
        rec = json.loads((run / path).read_text(encoding="utf-8"))
        acc_records[acc_id] = rec
        arec = json.loads((run / f"attempts/{aid}.json").read_text(encoding="utf-8"))
        for k in ("actions", "messages", "reward_metrics", "terminal_purchase", "task_id"):
            if rec.get(k) != arec.get(k):
                diff_fields[k] += 1
    identity["accepted_vs_attempt_content_diff_fields"] = dict(diff_fields)
    write_json(out / "identity.json", identity)
    # 冻结集成员
    frozen_rows = [json.loads(l) for l in (frozen / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frozen_ids = {x["accepted_id"] for x in frozen_rows}
    for r in rows:
        r["in_frozen"] = r["accepted_id"] in frozen_ids if r["accepted_id"] else False
    # 分阶段写盘：精简逐 attempt 索引（不含长文本）
    idx_fields = [k for k in rows[0].keys() if k not in ("instruction_text", "goal_name", "returned_models")] + ["in_frozen"]
    write_csv(out / "attempts_index.csv", rows, list(dict.fromkeys(idx_fields)))
    print("[2/7] attempts index done", flush=True)

    # ---------------- 阶段 3：流转与口径 ----------------
    status_c = Counter(r["db_status"] for r in rows)
    genuine = [r for r in rows if r["db_status"] not in INFRA_STATUSES]
    tasks_all = {r["task_id"] for r in rows}
    tasks_genuine = {r["task_id"] for r in genuine}
    tasks_acc = {r["task_id"] for r in rows if r["db_status"] == "accepted"}
    slots = state["slots"]
    fulfilled = sum(1 for s in slots.values() if s.get("fulfilled"))
    exhausted = sum(1 for s in slots.values() if s.get("exhausted"))
    unresolved = sum(1 for s in slots.values() if not s.get("fulfilled") and not s.get("exhausted"))
    reserve_tasks = sum(1 for t in state["tasks"].values() if t.get("source") == "reserve")
    infra_retries_sum = sum(r["infra_retries"] for r in rows)
    excl = []
    train_doc = json.loads((tman / "train_single_persona.json").read_text(encoding="utf-8"))
    train_meta = {str(t["task_id"]): t for t in train_doc["tasks"]}
    # 复跑冻结门（与 freeze_sft_dataset.py 同序）
    replay_excl = Counter()
    for acc_id, rec in sorted(acc_records.items()):
        goal = (rec.get("evaluator_only") or {}).get("goal") or {}
        reason = None
        rewards = rec.get("reward_metrics", {})
        if rec.get("formal_work", {}).get("pass") != "A":
            reason = "not_pass_a"
        elif rec.get("accepted") is not True:
            reason = "not_accepted"
        elif rewards.get("r_succ") != 1 or rewards.get("r_finish") != 1 or rec.get("done") is not True:
            reason = "non_success_record"
        elif str((rec.get("terminal_purchase") or {}).get("asin")) != str(goal.get("asin")):
            reason = "invalid_terminal"
        elif str(rec.get("task_id")) not in train_meta:
            reason = "not_train"
        elif freeze_mod.direct_target_search(rec):
            reason = "target_id_exploitation"
        if reason:
            replay_excl[reason] += 1
            asin = str(goal.get("asin"))
            ev = ""
            if reason == "target_id_exploitation":
                q = [x for x in rec.get("actions", []) if isinstance(x, str) and x.lower().startswith("search[") and asin in x]
                if q:
                    ev = "search_action_contains_goal_asin: " + q[0][:80]
                else:
                    for i, m in enumerate(rec.get("messages", [])):
                        c = str(m.get("content", ""))
                        if m.get("role") == "assistant" and asin in c and ("用户ID" in c or "user id" in c.lower()):
                            ev = f"assistant_msg[{i}] mentions 用户ID & goal asin: …{snippet(c, '用户ID', 25)}…"
                            break
            elif reason == "invalid_terminal":
                tp = rec.get("terminal_purchase") or {}
                ev = (f"purchased={tp.get('asin')} goal={asin} r_succ={rewards.get('r_succ')} "
                      f"r_strict={rewards.get('r_strict')} purchased_name={str(tp.get('name'))[:30]} "
                      f"goal_name={str(goal.get('name'))[:30]}")
            excl.append({"accepted_id": acc_id, "attempt_id": rec.get("attempt_id"), "task_id": rec.get("task_id"),
                         "reason": reason, "teacher_model": (rec.get("teacher_config") or {}).get("model"),
                         "steps": len(rec.get("actions", [])), "evidence": ev,
                         "evidence_ref": f"accepted/{acc_id}.json", "in_frozen": acc_id in frozen_ids})
    write_csv(out / "freeze_exclusions.csv", excl)
    # projection 一致性：train.jsonl 每行 == project_messages(accepted)
    proj_mismatch, sys_userid_rows, reasoning_rows, u_asin_rows = [], 0, 0, 0
    for x in frozen_rows:
        rec = acc_records.get(x["accepted_id"])
        if rec is None or project_messages(rec) != x["messages"]:
            proj_mismatch.append(x["accepted_id"])
        sysc = x["messages"][0]["content"]
        sp = sysc.rsplit(PERSONA_MARKER, 1)[1] if PERSONA_MARKER in sysc else ""
        if "用户ID" in sp:
            sys_userid_rows += 1
        if "__reasoning__" in sysc:
            reasoning_rows += 1
        if rec is not None:
            asin = str(((rec.get("evaluator_only") or {}).get("goal") or {}).get("asin"))
            if any(("U" + asin) in m["content"] for m in x["messages"]):
                u_asin_rows += 1
    frozen_checks = {
        "rows": len(frozen_rows), "unique_accepted_id": len(frozen_ids),
        "unique_task_id": len({x["task_id"] for x in frozen_rows}),
        "projection_mismatch_vs_accepted": len(proj_mismatch), "projection_mismatch_examples": proj_mismatch[:5],
        "system_persona_has_userid": sys_userid_rows, "system_has___reasoning__": reasoning_rows,
        "any_message_contains_U+goal_asin": u_asin_rows,
        "replayed_gate_exclusions": dict(replay_excl), "manifest_exclusions": fman.get("exclusion_counts"),
        "replay_matches_manifest": dict(replay_excl) == fman.get("exclusion_counts"),
        "frozen_equals_accepted_minus_exclusions": frozen_ids == (set(acc_records) - {e["accepted_id"] for e in excl}),
        "sanitizer_version_in_manifest": fman.get("persona_sanitizer_version"),
        "sanitizer_version_in_repo": PERSONA_SANITIZER_VERSION,
        "rendered_message_sha256": "未验证：本机无 Qwen3 tokenizer/chat template",
    }
    write_json(out / "frozen_checks.json", frozen_checks)

    funnel = [
        {"stage": "S0 primary coverage slots (Pass A)", "count": len(slots), "denominator": "", "note": "sft_task_manifest_single_persona.json 3000 任务"},
        {"stage": "S0a slots fulfilled (有 accepted)", "count": fulfilled, "denominator": len(slots), "note": "summary 的 coverage_slots_completed=3000 实为 fulfilled+exhausted"},
        {"stage": "S0b slots exhausted (同层 reserve 用尽仍未成功)", "count": exhausted, "denominator": len(slots), "note": ""},
        {"stage": "S0c slots unresolved", "count": unresolved, "denominator": len(slots), "note": ""},
        {"stage": "S1 unique tasks touched (primary+reserve)", "count": len(tasks_all), "denominator": "", "note": f"reserve 任务 {reserve_tasks}"},
        {"stage": "S2 all attempt records (DB=文件)", "count": len(rows), "denominator": "", "note": "含基础设施中断"},
        {"stage": "S2x infra attempts (不计 genuine)", "count": len(rows) - len(genuine), "denominator": len(rows), "note": "infrastructure_interrupted/provider_config_error/environment_fatal_error"},
        {"stage": "S3 genuine attempts", "count": len(genuine), "denominator": len(rows), "note": "= summary.genuine_attempts" if len(genuine) == summary.get("genuine_attempts") else "≠ summary"},
        {"stage": "S3a genuine tasks", "count": len(tasks_genuine), "denominator": len(tasks_all), "note": ""},
        {"stage": "S4 accepted (candidate success, 每任务≤1)", "count": status_c["accepted"], "denominator": len(genuine), "note": f"唯一任务 {len(tasks_acc)}"},
        {"stage": "S5 frozen train.jsonl", "count": len(frozen_rows), "denominator": status_c["accepted"], "note": "剔除: " + json.dumps(dict(replay_excl), ensure_ascii=False)},
    ]
    write_csv(out / "funnel.csv", funnel)

    # 状态 × pass × ordinal × source
    st_tab = Counter((r["db_status"], r["pass"], r["attempt_ordinal"], r["source"]) for r in rows)
    write_csv(out / "attempt_status_breakdown.csv",
              [{"db_status": k[0], "pass": k[1], "attempt_ordinal": k[2], "source": k[3],
                "genuine": k[0] not in INFRA_STATUSES, "count": v} for k, v in sorted(st_tab.items(), key=lambda x: (-x[1]))])

    # 任务级结局 & 重试价值
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    task_rows = []
    for tid, rs in by_task.items():
        g = [r for r in rs if r["db_status"] not in INFRA_STATUSES and r["pass"] == "A"]
        g1 = [r for r in g if r["attempt_ordinal"] == 1]
        g2 = [r for r in g if r["attempt_ordinal"] == 2]
        st_task = state["tasks"].get(tid, {})
        task_rows.append({
            "task_id": tid, "source": st_task.get("source"), "coverage_slot": st_task.get("coverage_slot"),
            "domain": (train_meta.get(tid) or {}).get("domain"), "category": (train_meta.get(tid) or {}).get("category"),
            "attempt_records": len(rs), "infra_records": sum(1 for r in rs if r["db_status"] in INFRA_STATUSES),
            "genuine_A1": g1[-1]["db_status"] if g1 else "", "genuine_A2": g2[-1]["db_status"] if g2 else "",
            "n_genuine_A1": len(g1), "n_genuine_A2": len(g2),
            "pass_b_records": sum(1 for r in rs if r["pass"] == "B"),
            "accepted": any(r["db_status"] == "accepted" for r in rs),
            "frozen": any(r["in_frozen"] for r in rs),
        })
    write_csv(out / "task_outcomes.csv", task_rows)
    a1 = [t for t in task_rows if t["genuine_A1"]]
    a1_ok = sum(1 for t in a1 if t["genuine_A1"] == "accepted")
    a2 = [t for t in task_rows if t["genuine_A2"]]
    a2_ok = sum(1 for t in a2 if t["genuine_A2"] == "accepted")
    retry = {
        "tasks_with_genuine_first_attempt": len(a1), "first_attempt_accepted": a1_ok,
        "first_attempt_accept_rate": round(a1_ok / len(a1), 4) if a1 else None,
        "tasks_with_genuine_second_attempt": len(a2), "second_attempt_accepted": a2_ok,
        "second_attempt_accept_rate": round(a2_ok / len(a2), 4) if a2 else None,
        "tasks_ever_accepted": sum(1 for t in task_rows if t["accepted"]),
        "frozen_from_second_attempt": sum(1 for r in rows if r["in_frozen"] and r["attempt_ordinal"] == 2),
        "frozen_from_reserve": sum(1 for r in rows if r["in_frozen"] and r["source"] == "reserve"),
        "primary_tasks_accepted": sum(1 for t in task_rows if t["accepted"] and t["source"] == "primary"),
        "primary_tasks": sum(1 for t in task_rows if t["source"] == "primary"),
        "reserve_tasks": sum(1 for t in task_rows if t["source"] == "reserve"),
        "reserve_tasks_accepted": sum(1 for t in task_rows if t["accepted"] and t["source"] == "reserve"),
        "reserve_exhausted_strata": len(state.get("reserve_exhausted_strata", [])),
        "max_genuine_A_attempts_per_task": max((t["n_genuine_A1"] + t["n_genuine_A2"]) for t in task_rows),
        "tasks_with_>2_genuine_A_attempts": sum(1 for t in task_rows if t["n_genuine_A1"] + t["n_genuine_A2"] > 2),
        "pass_b_attempts": sum(1 for r in rows if r["pass"] == "B"),
        "pass_b_statuses": dict(Counter(r["db_status"] for r in rows if r["pass"] == "B")),
        "pass_c_attempts": sum(1 for r in rows if r["pass"] == "C"),
        "state_current_pass": state.get("current_pass"), "state_status": state.get("status"),
        "scheduler_resumes": len(state.get("scheduler_history", [])),
        "distinct_git_commits_in_resumes": len({h.get("git_commit") for h in state.get("scheduler_history", [])}),
        "target": state.get("target"),
    }
    print("[3/7] funnel done", flush=True)

    # ---------------- 阶段 4：分布 ----------------
    def group_stats(rs: list[dict]) -> dict[str, Any]:
        return {
            "n": len(rs),
            "steps": describe([r["steps"] for r in rs]),
            "n_search": describe([r["n_search"] for r in rs]),
            "n_distinct_products": describe([r["n_distinct_products"] for r in rs]),
            "n_back_to_search": describe([r["n_back_to_search"] for r in rs]),
            "n_detail_views": describe([r["n_detail_views"] for r in rs]),
            "n_option_clicks": describe([r["n_option_clicks"] for r in rs]),
            "ctx_chars": describe([r["ctx_chars"] for r in rs]),
            "out_chars": describe([r["out_chars"] for r in rs]),
            "teacher_input_tokens": describe([r["input_tokens"] for r in rs]),
            "teacher_output_tokens": describe([r["output_tokens"] for r in rs]),
            "share_with_invalid_step": round(sum(1 for r in rs if r["invalid_steps"]) / len(rs), 4) if rs else None,
            "share_with_next_page": round(sum(1 for r in rs if r["n_next_page"]) / len(rs), 4) if rs else None,
            "share_single_search": round(sum(1 for r in rs if r["n_search"] == 1) / len(rs), 4) if rs else None,
            "share_first_product_click_is_goal": round(sum(1 for r in rs if r["first_product_click_is_goal"]) / len(rs), 4) if rs else None,
            "target_rank_first_page": dict(Counter(str(r["target_rank_first_page"]) for r in rs).most_common(12)),
            "share_first_query_uses_persona_kw": round(sum(1 for r in rs if r["first_query_uses_persona_kw"]) / len(rs), 4) if rs else None,
            "share_persona_kw_in_goal_name": round(sum(1 for r in rs if r["persona_kw_in_goal_name"]) / len(rs), 4) if rs else None,
            "teacher_model": dict(Counter(f"{r['teacher_model']}|{r['reasoning_effort']}" for r in rs)),
        }
    frozen_set = [r for r in rows if r["in_frozen"]]
    fail_g = [r for r in genuine if r["db_status"] != "accepted"]
    unsucc = [r for r in rows if r["db_status"] == "terminal_unsuccessful"]
    dist = {
        "denominators": {"frozen": len(frozen_set), "accepted": status_c["accepted"],
                         "genuine_failures": len(fail_g), "terminal_unsuccessful": len(unsucc),
                         "all_attempts": len(rows)},
        "status_counts": dict(status_c),
        "frozen": group_stats(frozen_set),
        "genuine_failures": group_stats(fail_g),
        "terminal_unsuccessful": group_stats(unsucc),
        "frozen_steps_hist": dict(sorted(Counter(r["steps"] for r in frozen_set).items())),
        "frozen_action_type_totals": {
            "search": sum(r["n_search"] for r in frozen_set), "product_click": sum(r["n_product_clicks"] for r in frozen_set),
            "option_click": sum(r["n_option_clicks"] for r in frozen_set), "detail_views": sum(r["n_detail_views"] for r in frozen_set),
            "back_to_search": sum(r["n_back_to_search"] for r in frozen_set), "next_page": sum(r["n_next_page"] for r in frozen_set),
            "prev": sum(r["n_prev"] for r in frozen_set), "buy_now": sum(r["n_buy"] for r in frozen_set),
            "unparsed": sum(r["n_unparsed"] for r in frozen_set)},
        "frozen_invalid_step_total": sum(r["invalid_steps"] for r in frozen_set),
        "frozen_with_invalid_step_recovered": sum(1 for r in frozen_set if r["invalid_steps"]),
        "frozen_token_stats_from_manifest": fman.get("token_stats", {}),
        "frozen_domain": dict(Counter(str((train_meta.get(r["task_id"]) or {}).get("domain")) for r in frozen_set).most_common()),
        "frozen_category_count": len({r["category"] for r in frozen_set}),
        "frozen_category_top10": dict(Counter(r["category"] for r in frozen_set).most_common(10)),
        "persona": {k: {"frozen": dict(Counter(str(r[k]) for r in frozen_set).most_common(8)),
                        "genuine_failures": dict(Counter(str(r[k]) for r in fail_g).most_common(8))}
                    for k in ("gender", "age_band", "member_level", "spend_level", "promo_sensitive")},
        "termination": {"genuine": dict(Counter(f"{r['db_status']}|{r['termination_reason']}" for r in genuine)),
                        "infra": dict(Counter(f"{r['db_status']}|{r['termination_reason']}" for r in rows if r['db_status'] in INFRA_STATUSES))},
        "retry_value": retry,
    }
    # 失败任务的类目难度（按 domain 的首次尝试接受率）
    dom_tab = defaultdict(lambda: [0, 0])
    for t in a1:
        dom_tab[t["domain"]][0] += 1
        dom_tab[t["domain"]][1] += t["genuine_A1"] == "accepted"
    dist["first_attempt_accept_by_domain"] = {d: {"n": n, "accepted": k, "rate": round(k / n, 3)}
                                              for d, (n, k) in sorted(dom_tab.items(), key=lambda x: -x[1][0])}
    # 按 teacher 模型的 genuine 成功率
    mt = defaultdict(lambda: Counter())
    for r in genuine:
        mt[f"{r['teacher_model']}|{r['reasoning_effort']}|{r['api_style']}"][r["db_status"]] += 1
    dist["genuine_outcome_by_teacher"] = {k: {"n": sum(v.values()), "accepted": v["accepted"],
                                              "rate": round(v["accepted"] / sum(v.values()), 3), "statuses": dict(v)}
                                          for k, v in mt.items()}
    # 返回模型与配置模型不一致
    dist["returned_model_mismatch_attempts"] = sum(
        1 for r in rows if r["returned_models"] and any(m != r["teacher_model"] for m in r["returned_models"]))
    # 时间线：每个模型的首末使用时间
    tl = defaultdict(lambda: [None, None, 0])
    for r in rows:
        k = f"{r['teacher_model']}|{r['reasoning_effort']}|{r['api_style']}"
        s = r["started_at"] or ""
        if tl[k][0] is None or s < tl[k][0]:
            tl[k][0] = s
        if tl[k][1] is None or s > tl[k][1]:
            tl[k][1] = s
        tl[k][2] += 1
    dist["teacher_config_timeline"] = {k: {"first_started": v[0], "last_started": v[1], "attempts": v[2]} for k, v in tl.items()}
    # 冻结样本的可见回复格式质量（SFT 会直接模仿这些文本）
    fmt = Counter()
    noisy = []
    for x in frozen_rows:
        rec = acc_records[x["accepted_id"]]
        assistant = [m["content"] for m in x["messages"] if m["role"] == "assistant"]
        for c in assistant:
            fmt["assistant_turns"] += 1
            n_act = sum(1 for line in c.splitlines() if line.strip().lower().startswith("action:"))
            fmt["no_action_line" if n_act == 0 else ("multi_action_lines" if n_act > 1 else "one_action_line")] += 1
            if not c.lstrip().startswith("Thought:"):
                fmt["not_starting_with_Thought"] += 1
        bad = [a for a in rec.get("actions", []) if normalize_action(a)[0] == "invalid"]
        if bad:
            noisy.append({"accepted_id": x["accepted_id"], "task_id": x["task_id"],
                          "teacher_model": (rec.get("teacher_config") or {}).get("model"),
                          "n_noisy_actions": len(bad), "first_noisy_action_prefix": bad[0][:60].replace("\n", " "),
                          "evidence_ref": f"accepted/{x['accepted_id']}.json"})
    dist["frozen_visible_format"] = dict(fmt)
    dist["frozen_traj_with_noisy_action_text"] = len(noisy)
    write_csv(out / "frozen_noisy_action_text.csv", noisy,
              ["accepted_id", "task_id", "teacher_model", "n_noisy_actions", "first_noisy_action_prefix", "evidence_ref"])
    write_json(out / "distributions.json", dist)
    print("[4/7] distributions done", flush=True)

    # ---------------- 阶段 5：泄漏 / shortcut / TRAIN-TEST ----------------
    test_doc = json.loads((replay / "test_single_persona.json").read_text(encoding="utf-8"))
    test_ids = {str(t["task_id"]) for t in test_doc["tasks"]}
    train_ids_replay = {str(t["task_id"]) for t in json.loads((replay / "train_single_persona.json").read_text(encoding="utf-8"))["tasks"]}
    sft_primary = {str(t["task_id"]) for t in json.loads((tman / "sft_task_manifest_single_persona.json").read_text(encoding="utf-8"))["tasks"]}
    # TEST 目标在冻结轨迹中被点击/购买/出现
    test_clicked, test_purchased, test_in_obs = 0, 0, 0
    test_clicked_ids = Counter()
    for x in frozen_rows:
        rec = acc_records[x["accepted_id"]]
        clicks = [arg for k, arg in (normalize_action(a) for a in rec.get("actions", [])) if k == "click"]
        hit = [c for c in clicks if c in test_ids]
        if hit:
            test_clicked += 1
            test_clicked_ids.update(hit)
        if str((rec.get("terminal_purchase") or {}).get("asin")) in test_ids:
            test_purchased += 1
        joined = " ".join(str(o) for o in rec.get("policy_observations", []))
        if any(t in joined for t in set(ASIN_RE.findall(joined)) & test_ids):
            test_in_obs += 1
    # 训练集内重复指令 / 商品名
    instr = Counter(r["instruction_text"] for r in frozen_set)
    names = Counter(r["goal_name"] for r in frozen_set)
    leakage = {
        "historical_raw_prompt": {
            "attempts_with_persona_in_system": sum(1 for r in rows if r["sys_has_persona"]),
            "attempts_system_has_userid": sum(1 for r in rows if r["sys_has_userid"]),
            "attempts_userid_equals_goal_asin": sum(1 for r in rows if r["userid_equals_goal"]),
            "attempts_userid_placeholder_or_other": sum(1 for r in rows if r["userid_placeholder"]),
            "placeholder_values_top": dict(Counter(r["userid_placeholder_value"] for r in rows if r["userid_placeholder"]).most_common(5)),
            "accepted_userid_placeholder": sum(1 for r in rows if r["userid_placeholder"] and r["db_status"] == "accepted"),
            "denominator_attempts": len(rows),
            "accepted_userid_equals_goal_asin": sum(1 for r in rows if r["userid_equals_goal"] and r["db_status"] == "accepted"),
            "note": "采集时（git 131e10e/…）尚无 persona-policy-sanitizer：Teacher 看到的 用户ID=U+目标商品ID",
        },
        "exploitation_signals_by_group": {},
        "sanitized_persona_contains_goal_asin": {
            "frozen": sum(1 for r in frozen_set if r["sanitized_persona_contains_goal"]), "denominator": len(frozen_set)},
        "frozen_checks": {k: frozen_checks[k] for k in ("system_persona_has_userid", "system_has___reasoning__", "any_message_contains_U+goal_asin")},
        "train_test_isolation": {
            "test_tasks": len(test_ids), "train_manifest_tasks": len(train_ids_replay),
            "train_manifest_identical_to_teacher_copy": train_ids_replay == set(train_meta),
            "train_manifest_test_overlap": len(train_ids_replay & test_ids),
            "sft_primary_test_overlap": len(sft_primary & test_ids),
            "attempt_tasks_test_overlap": len(tasks_all & test_ids),
            "attempt_tasks_not_in_train_manifest": len(tasks_all - set(train_meta)),
            "frozen_tasks_test_overlap": len({x["task_id"] for x in frozen_rows} & test_ids),
            "frozen_traj_clicking_a_test_target": test_clicked,
            "distinct_test_targets_clicked_in_frozen": len(test_clicked_ids),
            "frozen_traj_purchasing_a_test_target": test_purchased,
            "frozen_traj_with_test_target_in_observation": test_in_obs,
            "note": "task_id 即目标商品 ID；TEST 指令文本未随交接提供，TRAIN↔TEST 指令级近重复无法检查",
        },
        "within_frozen_duplicates": {
            "duplicate_instruction_texts": sum(v for v in instr.values() if v > 1),
            "distinct_instruction_texts": len(instr),
            "duplicate_goal_names": sum(v for v in names.values() if v > 1),
            "distinct_goal_names": len(names),
        },
    }
    for gname, rs in (("frozen", frozen_set), ("accepted", [r for r in rows if r["db_status"] == "accepted"]),
                      ("genuine_failures", fail_g)):
        leakage["exploitation_signals_by_group"][gname] = {
            "n": len(rs),
            "search_contains_goal_asin": sum(1 for r in rs if r["search_contains_goal_asin"]),
            "assistant_mentions_userid": sum(1 for r in rs if r["assistant_mentions_userid"]),
            "assistant_mentions_U+asin": sum(1 for r in rs if r["assistant_mentions_U_asin"]),
            "pre_observation_goal_mention": sum(1 for r in rs if r["pre_observation_goal_mention"]),
            "first_product_click_is_goal": sum(1 for r in rs if r["first_product_click_is_goal"]),
            "target_rank1_on_first_page": sum(1 for r in rs if r["target_rank_first_page"] == 1),
            "first_query_uses_persona_kw": sum(1 for r in rs if r["first_query_uses_persona_kw"]),
            "persona_kw_substring_of_goal_name": sum(1 for r in rs if r["persona_kw_in_goal_name"]),
        }
    flagged = [r for r in frozen_set if r["assistant_mentions_userid"] or r["pre_observation_goal_mention"]
               or r["search_contains_goal_asin"] or r["assistant_mentions_U_asin"]]
    write_csv(out / "frozen_residual_exploitation_flags.csv",
              [{k: r[k] for k in ("accepted_id", "attempt_id", "task_id", "teacher_model", "assistant_mentions_userid",
                                  "assistant_mentions_U_asin", "pre_observation_goal_mention", "search_contains_goal_asin",
                                  "first_mention_step_goal", "first_obs_step_with_goal")} | {"evidence_ref": f"accepted/{r['accepted_id']}.json"}
               for r in flagged],
              ["accepted_id", "attempt_id", "task_id", "teacher_model", "assistant_mentions_userid", "assistant_mentions_U_asin",
               "pre_observation_goal_mention", "search_contains_goal_asin", "first_mention_step_goal", "first_obs_step_with_goal", "evidence_ref"])
    # 有 用户ID 提及的冻结样本，给出短片段（不含个人信息以外内容）
    uid_snips = []
    for r in flagged:
        rec = acc_records[r["accepted_id"]]
        for i, v in enumerate(rec.get("visible_responses", [])):
            if "用户ID" in v or "user id" in v.lower():
                uid_snips.append({"accepted_id": r["accepted_id"], "step": i + 1, "snippet": snippet(v, "用户ID", 30) or snippet(v.lower(), "user id", 30)})
                break
    leakage["frozen_userid_mention_snippets"] = uid_snips[:30]
    # 观察性对照：同一采集中部分 persona 的 用户ID 是占位符（非目标 ID），
    # 比较两组 genuine attempt 的接受率与“目标不在首位时首个商品点击即目标”的比例。
    nat = {}
    for label, cond in (("userid_equals_goal", True), ("userid_placeholder", False)):
        s = [r for r in genuine if r["sys_has_userid"] and r["userid_equals_goal"] is cond]
        nr = [r for r in s if r["target_rank_first_page"] not in (1, None)]
        nat[label] = {
            "genuine_attempts": len(s), "accepted": sum(r["db_status"] == "accepted" for r in s),
            "accept_rate": round(sum(r["db_status"] == "accepted" for r in s) / max(1, len(s)), 4),
            "target_not_rank1_on_first_page": len(nr),
            "first_product_click_is_goal_when_not_rank1": sum(1 for r in nr if r["first_product_click_is_goal"]),
            "rate_first_click_goal_when_not_rank1": round(sum(1 for r in nr if r["first_product_click_is_goal"]) / max(1, len(nr)), 4),
            "teacher_model": dict(Counter(r["teacher_model"] for r in s)),
        }
    per_task_kind = defaultdict(set)
    for r in rows:
        if r["sys_has_userid"]:
            per_task_kind[r["task_id"]].add(bool(r["userid_equals_goal"]))
    nat["tasks_with_mixed_userid_kind"] = sum(1 for v in per_task_kind.values() if len(v) > 1)
    nat["note"] = "占位符由 persona 数据本身决定（按任务固定），非随机分配；仅为观察性对照"
    leakage["userid_natural_experiment"] = nat
    # 终局完整性：环境 r_succ 与“购买 ASIN==目标 ASIN”是否一致
    term = Counter()
    for r in rows:
        if r["r_succ"] is None:
            continue
        term[f"r_succ={r['r_succ']}|purchase_is_goal={r['purchase_is_goal']}|{r['db_status']}"] += 1
    leakage["terminal_integrity"] = dict(term)
    write_json(out / "leakage_and_isolation.json", leakage)
    print("[5/7] leakage done", flush=True)

    # ---------------- 阶段 6：子集 ----------------
    subsets: dict[str, Any] = {"status": "missing"}
    if a.subset_release:
        rel = Path(a.subset_release)
        tar_p = rel / "t005-t014-inputs.tar.gz"
        sums = rel / "SHA256SUMS"
        if tar_p.exists():
            subsets = {"source": str(tar_p), "tar_sha256": sha256_file(tar_p)}
            if sums.exists():
                exp = {l.split()[1]: l.split()[0] for l in sums.read_text().splitlines() if l.strip()}
                subsets["tar_sha256_matches_SHA256SUMS"] = exp.get(tar_p.name) == subsets["tar_sha256"]
            with tarfile.open(tar_p) as t:
                members = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile() and m.name.endswith(".json")}
            full_b = next((v for k, v in members.items() if k.endswith("full_selection_manifest.json")), None)
            s25_b = next((v for k, v in members.items() if "frac025/selection_manifest.json" in k), None)
            s50_b = next((v for k, v in members.items() if "frac050/selection_manifest.json" in k), None)
            subsets["full_selection_sha256"] = sha256_bytes(full_b) if full_b else None
            subsets["full_selection_equals_frozen_selection"] = full_b is not None and sha256_bytes(full_b) == fz["selection_manifest.json"]
            if s25_b and s50_b:
                s25, s50 = json.loads(s25_b), json.loads(s50_b)
                ids25 = [x["accepted_id"] for x in s25["artifacts"]]
                ids50 = [x["accepted_id"] for x in s50["artifacts"]]
                full_map = {x["accepted_id"]: x for x in sel["artifacts"]}
                cat = {k: str(v.get("category", "")) for k, v in train_meta.items()}
                rebuilt = subset_mod.build_subsets(sel, cat, [0.25, 0.5], 1)
                total_cat = Counter(cat[x["task_id"]] for x in sel["artifacts"])

                def maxdev(ids):
                    c = Counter(cat[full_map[i]["task_id"]] for i in ids)
                    return round(max(abs(c[k] / len(ids) - total_cat[k] / len(sel["artifacts"])) for k in total_cat), 5)

                def sub_profile(ids):
                    rs = [r for r in frozen_set if r["accepted_id"] in set(ids)]
                    return {"n": len(rs), "steps_mean": round(statistics.fmean(r["steps"] for r in rs), 3),
                            "teacher_model": dict(Counter(r["teacher_model"] for r in rs)),
                            "source": dict(Counter(r["source"] for r in rs)),
                            "domain_count": len({(train_meta.get(r['task_id']) or {}).get('domain') for r in rs}),
                            "category_count": len({r["category"] for r in rs})}
                subsets.update({
                    "status": "checked",
                    "frac025": {"sha256": sha256_bytes(s25_b), "count": len(ids25), "strategy": s25.get("subset_strategy"),
                                "seed": s25.get("subset_seed"), "parent": s25.get("parent_dataset_version")},
                    "frac050": {"sha256": sha256_bytes(s50_b), "count": len(ids50), "strategy": s50.get("subset_strategy"),
                                "seed": s50.get("subset_seed"), "parent": s50.get("parent_dataset_version")},
                    "nested_25_in_50": set(ids25) <= set(ids50), "nested_50_in_full": set(ids50) <= set(full_map),
                    "artifact_hashes_consistent_with_full": all(x["sha256"] == full_map[x["accepted_id"]]["sha256"]
                                                                 for x in s25["artifacts"] + s50["artifacts"]),
                    "reproduced_by_make_sft_subsets": {
                        "frac025_identical": [x["accepted_id"] for x in rebuilt[0.25]["artifacts"]] == ids25,
                        "frac050_identical": [x["accepted_id"] for x in rebuilt[0.5]["artifacts"]] == ids50},
                    "category_share_max_abs_dev_vs_full": {"frac025": maxdev(ids25), "frac050": maxdev(ids50)},
                    "categories_covered": {"full": len(total_cat),
                                           "frac025": len({cat[full_map[i]['task_id']] for i in ids25}),
                                           "frac050": len({cat[full_map[i]['task_id']] for i in ids50})},
                    "profile": {"full": sub_profile(list(full_map)), "frac025": sub_profile(ids25), "frac050": sub_profile(ids50)},
                })
            # 训练运行 manifest 中登记的子集哈希（若训练包完整可读）
            runs = {}
            for frac, name in (("frac025", "sulab-sft-single-persona-frac025-32k-4epochs-v1"),
                               ("frac050", "sulab-sft-single-persona-frac050-32k-4epochs-v1"),
                               ("full", "sft-single-persona-full32k-4epochs-v1")):
                tp = rel / f"{name}.tar.gz"
                if not tp.exists():
                    runs[frac] = "missing"
                    continue
                try:
                    with tarfile.open(tp) as t:
                        m = json.load(t.extractfile(f"{name}/run/run_manifest.json"))
                    inp = m.get("inputs") or (m.get("identity") or {}).get("inputs") or {}
                    runs[frac] = {"selection_manifest_sha256": inp.get("selection_manifest_sha256"),
                                  "selected_count": inp.get("selected_count"),
                                  "selected_content_sha256": inp.get("selected_content_sha256"),
                                  "train_task_manifest_sha256": inp.get("train_task_manifest_sha256")}
                except Exception as exc:  # 包不完整（下载中）时如实记录
                    runs[frac] = f"unreadable: {type(exc).__name__}"
            # 复算 scripts/train_sft.py 的 selected_content_sha256（按清单顺序的 [accepted_id, task_id, 源文件 sha256]）
            def content_hash(arts):
                return sha256_bytes(json.dumps([[x["accepted_id"], x["task_id"], actual_acc_h[x["path"]]] for x in arts],
                                               sort_keys=True, ensure_ascii=False).encode())
            recomputed = {"full": content_hash(sel["artifacts"])}
            if s25_b and s50_b:
                recomputed["frac025"] = content_hash(json.loads(s25_b)["artifacts"])
                recomputed["frac050"] = content_hash(json.loads(s50_b)["artifacts"])
            for k, v in runs.items():
                if isinstance(v, dict):
                    v["recomputed_selected_content_sha256"] = recomputed.get(k)
                    v["content_hash_match"] = recomputed.get(k) == v.get("selected_content_sha256")
                    v["selection_hash_match"] = v.get("selection_manifest_sha256") == (
                        {"full": fz["selection_manifest.json"],
                         "frac025": subsets.get("frac025", {}).get("sha256"),
                         "frac050": subsets.get("frac050", {}).get("sha256")}.get(k))
            subsets["training_run_manifests"] = runs
    write_json(out / "subsets.json", subsets)
    print("[6/7] subsets done:", subsets.get("status"), flush=True)

    # ---------------- 阶段 7：成本 & 抽样 ----------------
    def cost_of(rs):
        return {"attempts": len(rs), "api_calls": sum(r["api_calls"] for r in rs),
                "input_tokens": sum(r["input_tokens"] for r in rs), "output_tokens": sum(r["output_tokens"] for r in rs),
                "http_429": sum(r["http_429"] for r in rs), "http_5xx": sum(r["http_5xx"] for r in rs),
                "infra_retries": sum(r["infra_retries"] for r in rs)}
    cost = {
        "all": cost_of(rows), "accepted": cost_of([r for r in rows if r["db_status"] == "accepted"]),
        "frozen": cost_of(frozen_set), "genuine_failures": cost_of(fail_g),
        "infra": cost_of([r for r in rows if r["db_status"] in INFRA_STATUSES]),
        "by_teacher": {k: cost_of([r for r in rows if f"{r['teacher_model']}|{r['reasoning_effort']}" == k])
                       for k in sorted({f"{r['teacher_model']}|{r['reasoning_effort']}" for r in rows})},
        "summary_json": {k: summary.get(k) for k in ("api_calls", "input_tokens", "output_tokens", "http_429", "http_5xx", "retries", "elapsed_seconds")},
        "per_frozen_sample": {"input_tokens": round(sum(r["input_tokens"] for r in rows) / max(1, len(frozen_set))),
                              "output_tokens": round(sum(r["output_tokens"] for r in rows) / max(1, len(frozen_set))),
                              "api_calls": round(sum(r["api_calls"] for r in rows) / max(1, len(frozen_set)), 2)},
        "monetary_bill": "未提供：交接中无供应商金额账单，只有 token/调用次数",
    }
    cost["summary_matches_recount"] = {k: cost["all"][k2] == summary.get(k) for k, k2 in
                                       (("api_calls", "api_calls"), ("input_tokens", "input_tokens"),
                                        ("output_tokens", "output_tokens"), ("http_429", "http_429"),
                                        ("http_5xx", "http_5xx"), ("retries", "infra_retries"))}
    write_json(out / "cost.json", cost)

    # 确定性抽样：按 sha256(seed:attempt_id) 排序取前 k
    def pick(rs, k):
        return sorted(rs, key=lambda r: sha256_bytes(f"{a.sample_seed}:{r['attempt_id']}".encode()))[:k]
    plan = [
        ("frozen_by_teacher", [pick([r for r in frozen_set if r["teacher_model"] == m], 1)
                               for m in sorted({r["teacher_model"] for r in frozen_set})]),
        ("excluded_target_id", [[r for r in rows if r["accepted_id"] in {e["accepted_id"] for e in excl if e["reason"] == "target_id_exploitation"}][:3]]),
        ("excluded_invalid_terminal", [[r for r in rows if r["accepted_id"] in {e["accepted_id"] for e in excl if e["reason"] == "invalid_terminal"}][:2]]),
        ("hygiene_reject", [pick([r for r in rows if r["db_status"] == "hygiene_reject"], 2)]),
        ("terminal_unsuccessful", [pick(unsucc, 3)]),
        ("retry_success_A2", [pick([r for r in rows if r["in_frozen"] and r["attempt_ordinal"] == 2], 2)]),
        ("frozen_invalid_then_recovered", [pick([r for r in frozen_set if r["invalid_steps"]], 1)]),
        ("frozen_longest", [sorted(frozen_set, key=lambda r: -r["steps"])[:1]]),
        ("max_steps", [pick([r for r in rows if r["db_status"] == "max_steps"], 1)]),
        ("malformed_action", [pick([r for r in rows if r["db_status"] == "malformed_action"], 1)]),
        ("frozen_userid_mention", [pick([r for r in frozen_set if r["assistant_mentions_userid"]], 3)]),
        ("frozen_pre_observation_mention", [pick([r for r in frozen_set if r["pre_observation_goal_mention"]], 3)]),
        ("pass_b", [[r for r in rows if r["pass"] == "B"]]),
    ]
    samples = []
    for rule, groups in plan:
        for g in groups:
            for r in g:
                samples.append({"rule": rule, "attempt_id": r["attempt_id"], "accepted_id": r["accepted_id"],
                                "task_id": r["task_id"], "db_status": r["db_status"], "teacher_model": r["teacher_model"],
                                "steps": r["steps"], "in_frozen": r["in_frozen"], "path": r["path"],
                                "actions_preview": " | ".join(str(x)[:40] for x in json.loads((run / r["path"]).read_text(encoding="utf-8")).get("actions", [])[:12])})
    write_csv(out / "samples.csv", samples)
    print("[7/7] cost & samples done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
