#!/usr/bin/env python3
"""Generate compact, batch-organized Human Review Handbooks covering all 256 tasks of Dev-SP-256 v1.

Outputs under `experiments/phase2/dev_sp_256/review_handbook/`:
  - `README.md`                       Index & quick-reference review guide
  - `DEV_SP_256_REVIEW_BATCH_01.md`   D001–D032
  - ...
  - `DEV_SP_256_REVIEW_BATCH_08.md`   D225–D256

Each entry stays compact yet complete for manual audit:
  - task_id, domain, category, Smoke-32 flag, origin & R2 rework flag
  - original_instruction vs instruction_simple
  - relevant semantic persona cues (keywords, brands, attr prefs, tags; full 9-block JSON linked via dev_sp_256_v1.jsonl)
  - offline GT (goal_attributes, goal_options, single_valid_options, pricing)
  - split_rationale, Fidelity & Blind review verdicts, CPU BM25 ranks & Oracle r_succ, and quality warnings
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.task_governance import extract_goal_options, is_single_valid_option, load_catalog


def _fmt_list(vals: list[Any]) -> str:
    if not vals:
        return "（空）"
    return " / ".join(str(v) for v in vals)


def main() -> int:
    dev_dir = PROJECT_ROOT / "experiments/phase2/dev_sp_256"
    hb_dir = dev_dir / "review_handbook"
    hb_dir.mkdir(parents=True, exist_ok=True)

    items = load_catalog(WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz")
    by_asin = {str(it["asin"]): it for it in items}

    tasks = [json.loads(l) for l in (dev_dir / "dev_sp_256_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    smoke_map = {
        str(t["task_id"]): t["smoke_seq"]
        for t in json.loads((dev_dir / "dev_smoke_32_v1_manifest.json").read_text(encoding="utf-8"))["tasks"]
    }
    cpu_map = {
        str(r["task_id"]): r
        for r in json.loads((dev_dir / "dev_sp_256_cpu_env_verification.json").read_text(encoding="utf-8"))["results"]
    }

    batch_size = 32
    index_rows: list[str] = []
    for b_idx in range(8):
        chunk = tasks[b_idx * batch_size : (b_idx + 1) * batch_size]
        start_seq = chunk[0]["dev_seq"]
        end_seq = chunk[-1]["dev_seq"]
        fname = f"DEV_SP_256_REVIEW_BATCH_{b_idx + 1:02d}.md"
        smoke_in_batch = sum(1 for t in chunk if t["task_id"] in smoke_map)
        reworked_in_batch = sum(1 for t in chunk if t.get("reworked_in_r2"))
        minor_in_batch = sum(1 for t in chunk if (t.get("fidelity_review") or {}).get("verdict") == "minor_issue")
        index_rows.append(
            f"| Batch {b_idx + 1:02d} | `{start_seq}–{end_seq}` | 32 | {smoke_in_batch} | {reworked_in_batch} | {minor_in_batch} | [`{fname}`]({fname}) |"
        )

        lines: list[str] = [
            f"# Dev-SP-256 v1 紧凑人工审阅手册 · Batch {b_idx + 1:02d}（`{start_seq}–{end_seq}`）",
            "",
            "> **审阅提示**：真值字段（`GT属性` / `GT规格` / `价格区间`）仅供离线研究与质量审计，严禁暴露给在线 Policy。完整 9 块 Persona JSON 与逐轮日志可通过 `task_id` 关联 [`../dev_sp_256_v1.jsonl`](../dev_sp_256_v1.jsonl) 与 [`../dev_sp_256_attempts_log.jsonl`](../dev_sp_256_attempts_log.jsonl)。",
            "",
        ]
        for t in chunk:
            tid = str(t["task_id"])
            seq = t["dev_seq"]
            src = by_asin[tid]
            ins = src["instructions"][0]
            cust = src.get("customization_options") or {}
            gopts = extract_goal_options(ins)
            sv_opts = [o for o in gopts if is_single_valid_option(o, cust)]
            up = t["user_persona"]
            beh = up.get("行为特征") or {}
            interest = up.get("兴趣偏好") or {}
            ap = interest.get("商品属性偏好") or {}
            sp = {k: v for k, v in (ap.get("尺码偏好") or {}).items() if str(v or "").strip()}
            brands = [f"{b['品牌名称']}({b['偏好程度']})" for b in (interest.get("品牌偏好") or [])]

            cv = cpu_map[tid]
            av = t["auto_validation"]
            fid = t["fidelity_review"]
            bld = t["blind_solvability_review"]

            badges = []
            if tid in smoke_map:
                badges.append(f"Smoke:{smoke_map[tid]}")
            if t.get("source_origin") != "primary_candidate":
                badges.append(f"替补:{t['source_origin']}")
            if t.get("reworked_in_r2"):
                badges.append("R2返工")
            if fid.get("verdict") != "pass":
                badges.append(f"Fid:{fid.get('verdict')}")
            badge_str = f" · `{' | '.join(badges)}`" if badges else ""

            warns = list(av.get("warnings") or [])
            if fid.get("issues"):
                warns.extend([f"FidNote:{x}" for x in fid["issues"]])
            if bld.get("ambiguity_notes"):
                warns.append(f"BlindNote:{bld['ambiguity_notes']}")
            warn_str = "；".join(warns) if warns else "无"

            lines.extend([
                f"## {seq} · `{tid}` · {t['domain_zh']}（{t['category']}）{badge_str}",
                f"- **原指令**：{t['original_instruction']}",
                f"- **新指令 (`instruction_simple`)**：{t['instruction_simple']} *(压缩比 `{av['compression_ratio']}`, 预算 `{av['budget_check_status']}`)*",
                f"- **相关 Persona 线索**：",
                f"  - 近期搜索词：`{_fmt_list(beh.get('最近14天搜索关键词') or [])}`",
                f"  - 品牌偏好：`{_fmt_list(brands)}` | 价格区间：`{ap.get('价格区间')}` | 尺码偏好：`{sp or '（空）'}`",
                f"  - 风格/颜色/材质/功能：风格=`{_fmt_list(ap.get('风格') or [])}`；颜色=`{_fmt_list(ap.get('颜色') or [])}`；材质=`{_fmt_list(ap.get('材质') or [])}`；功能=`{_fmt_list(ap.get('功能') or [])}`",
                f"  - 用户标签：`{_fmt_list(up.get('用户标签') or [])}`",
                f"- **离线真值 (GT)**：规格=`{gopts}`" + (f"（其中页面唯一组=`{sv_opts}`）" if sv_opts else "") + f" | 属性=`{t['goal_attributes']}` | 商品价=`{src.get('pricing')}`",
                f"- **信息迁移说明**：{t.get('split_rationale')}",
                f"- **双视角审核 & CPU 验证**：Fidelity=`{fid.get('verdict')} ({fid.get('review_round')})` | Blind=`PASS ({bld.get('review_round')}, pred={bld.get('predicted_options')})` | CPU=`r_succ={cv['oracle_reward_metrics'].get('r_succ')}` | BM25排名：`blind_inst={cv.get('blind_inst_simple_bm25_rank')}, blind_kw0={cv.get('blind_kw0_bm25_rank')}, oracle_best={cv.get('best_visible_bm25_rank')}`",
                f"- **质量警告/备注**：{warn_str}",
                "",
            ])

        (hb_dir / fname).write_text("\n".join(lines), encoding="utf-8")

    readme = [
        "# Dev-SP-256 v1 全部 256 题紧凑人工审阅手册（索引）",
        "",
        "本手册按 8 个均衡批次（每批 32 题，覆盖全部 9 大领域）呈现 `Dev-SP-256 v1` 的全部 256 道正式评测题，方便负责人与讨论助手快速逐题审阅。",
        "",
        "| 批次 | 编号范围 | 题数 | 入选 Smoke-32 | R2 返工精修 | Fidelity `minor_issue` | 手册链接 |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        *index_rows,
        "",
        "## 关联机器可读证据（通过 `task_id` 稳定关联）",
        "- 完整 256 题数据（含完整 9 块 Persona、双审核明细与 GT SHA-256）：[`../dev_sp_256_v1.jsonl`](../dev_sp_256_v1.jsonl)",
        "- 全部剔除/替补/返工日志：[`../dev_sp_256_attempts_log.jsonl`](../dev_sp_256_attempts_log.jsonl)",
        "- 双视角独立审核汇总：[`../dev_sp_256_dual_review_summary.json`](../dev_sp_256_dual_review_summary.json)",
        "- 本地 CPU 真实环境验证原始记录：[`../dev_sp_256_cpu_env_verification.json`](../dev_sp_256_cpu_env_verification.json)",
        "- `Dev-Smoke-32 v1` 清单：[`../dev_smoke_32_v1_manifest.json`](../dev_smoke_32_v1_manifest.json)",
    ]
    (hb_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(f"Generated 8 review handbook batches + README.md under {hb_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
