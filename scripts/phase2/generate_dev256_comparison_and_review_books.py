#!/usr/bin/env python3
"""Compare Dev-SP-256 v1 against Official TRAIN-SP (3,323) & Pilot-30 under unified metrics + Lucene retrieval,
and generate compact human review handbooks (4 parts x 64 tasks) and comprehensive quality/distribution report.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts/phase2"))

from profile_official_train_sp import profile_task_collection, run_retrieval_study_cpu


def _clean_list(xs: Any) -> str:
    if not xs:
        return "无"
    return " / ".join(str(x) for x in xs)


def _format_compact_persona(p: dict[str, Any]) -> str:
    demo = p.get("人口属性") or {}
    reg = p.get("地区信息") or {}
    beh = p.get("行为特征") or {}
    ip = p.get("兴趣偏好") or {}
    ap = ip.get("商品属性偏好") or {}
    pr = ap.get("价格区间") or {}
    sz = {k: v for k, v in (ap.get("尺码偏好") or {}).items() if str(v).strip()}
    brands = [f"{b['品牌名称']}({b.get('偏好程度','')})" for b in (ip.get("品牌偏好") or []) if isinstance(b, dict)]
    parts = [
        f"画像：{demo.get('性别','')}/{demo.get('年龄段','')}/消费{demo.get('消费等级','')}/{reg.get('城市','')}{reg.get('区县','')}/{beh.get('常用设备','')}",
        f"近14天搜索：{_clean_list(beh.get('最近14天搜索关键词'))}",
        f"价格区间：{pr.get('最小值','?')}–{pr.get('最大值','?')}元" + (f" | 品牌：{_clean_list(brands)}" if brands else "") + (f" | 尺码：{sz}" if sz else ""),
        f"属性偏好：风格[{_clean_list(ap.get('风格'))}] · 颜色[{_clean_list(ap.get('颜色'))}] · 材质[{_clean_list(ap.get('材质'))}] · 功能[{_clean_list(ap.get('功能'))}]",
        f"用户标签：{_clean_list(p.get('用户标签'))}",
    ]
    return "\n".join(f"  - {line}" for line in parts)


def main() -> int:
    catalog_path = WORKSPACE_ROOT / "ShopSimulator-main/shop_env/data/fine_items_eval_train_all.json.gz"
    catalog_runtime = WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/catalog-fine-runtime.json"
    search_root = WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data"
    upstream_root = WORKSPACE_ROOT / "mac-mps-direct-grpo-1000-1343/environment/environment-data/ShopSimulator"

    dev_dir = PROJECT_ROOT / "experiments/phase2/dev_sp_256"
    prof_dir = PROJECT_ROOT / "experiments/phase2/stage0b_profile"
    rb_dir = dev_dir / "review_books"
    rb_dir.mkdir(parents=True, exist_ok=True)

    with gzip.open(catalog_path, "rt", encoding="utf-8") as fh:
        by_asin = {str(it["asin"]): it for it in json.load(fh)}

    dev_rows = [json.loads(l) for l in (dev_dir / "dev_sp_256_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    smoke_ids = {json.loads(l)["task_id"] for l in (dev_dir / "dev_smoke_32_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    cpu_ver = json.loads((dev_dir / "dev_sp_256_cpu_env_verification.json").read_text(encoding="utf-8"))
    cpu_by_id = {str(r["task_id"]): r for r in cpu_ver["results"]}

    # Build catalog-compatible items for Dev-SP-256 & Dev-Smoke-32
    dev_catalog_items = []
    smoke_catalog_items = []
    for r in dev_rows:
        src = dict(by_asin[str(r["task_id"])])
        ins0 = dict(src["instructions"][0])
        ins0["instruction_simple"] = r["instruction_simple"]
        src["instructions"] = [ins0]
        src["user_persona"] = r["user_persona"]
        dev_catalog_items.append(src)
        if r["task_id"] in smoke_ids:
            smoke_catalog_items.append(src)

    prof_dev = profile_task_collection("stage0b_Dev_SP_256_v1", dev_catalog_items)
    prof_smoke = profile_task_collection("stage0b_Dev_Smoke_32_v1", smoke_catalog_items)

    # Run identical CPU Lucene retrieval benchmark on Dev-SP-256 and Dev-Smoke-32
    ret_dev = run_retrieval_study_cpu(
        {
            "stage0b_Dev_SP_256_v1": dev_catalog_items,
            "stage0b_Dev_Smoke_32_v1": smoke_catalog_items,
        },
        catalog_runtime=catalog_runtime,
        search_root=search_root,
        upstream_root=upstream_root,
    )

    official_prof = json.loads((prof_dir / "official_train_sp_profile.json").read_text(encoding="utf-8"))

    def strip_priv(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    comparison = {
        "schema_version": "phase2-dev-sp-256-distribution-comparison-v1",
        "cohorts": {
            "official_TRAIN_SP_3323": official_prof["cohorts"]["official_TRAIN_SP_3323"],
            "official_Frozen_SFT_2659": official_prof["cohorts"]["official_Frozen_SFT_2659"],
            "stage0a_Pilot_30": official_prof["cohorts"]["stage0a_Pilot_30"],
            "stage0b_Dev_SP_256_v1": strip_priv(prof_dev),
            "stage0b_Dev_Smoke_32_v1": strip_priv(prof_smoke),
        },
        "retrieval_comparison": {
            "official_TRAIN_SP_3323": official_prof["retrieval_study_summary"]["groups"]["official_TRAIN_SP_3323"],
            "official_Frozen_SFT_2659": official_prof["retrieval_study_summary"]["groups"]["official_Frozen_SFT_2659"],
            "official_Teacher_Failed_598": official_prof["retrieval_study_summary"]["groups"]["official_Teacher_Failed_598"],
            "stage0a_Pilot_30": official_prof["retrieval_study_summary"]["groups"]["stage0a_Pilot_30"],
            "stage0b_Dev_SP_256_v1": {k: v for k, v in ret_dev["groups"]["stage0b_Dev_SP_256_v1"].items() if k != "per_task"},
            "stage0b_Dev_Smoke_32_v1": {k: v for k, v in ret_dev["groups"]["stage0b_Dev_Smoke_32_v1"].items() if k != "per_task"},
        },
        "cpu_env_verification_summary": {k: v for k, v in cpu_ver.items() if k != "results"},
    }
    (dev_dir / "dev_sp_256_distribution_comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Export CSV comparison across all 5 cohorts
    csv_rows = []
    for cname, cdata in comparison["cohorts"].items():
        A = cdata["A_task_structure"]
        B = cdata["B_information_allocation_unified"]
        C = cdata["C_style_and_density"]
        R = comparison["retrieval_comparison"].get(cname) or {}
        csv_rows.append({
            "cohort": cname,
            "n_tasks": cdata["count"],
            "multi_opt_pct": A["multi_opt_pct"],
            "single_val_group_pct": A["single_val_group_pct"],
            "opt_exceeds_budget_pct": A["opt_exceeds_budget_pct"],
            "opt_exclusive_simple_pct": B["option_exclusive_simple_pct"],
            "opt_redundant_both_pct": B["option_redundant_both_pct"],
            "opt_exclusive_persona_pct": B["option_exclusive_persona_pct"],
            "opt_added_beyond_orig_pct": B["option_added_beyond_orig_pct"],
            "task_persona_carries_either_pct": B["task_level_necessity"]["persona_carries_either_pct"],
            "orig_len_mean": C["orig_instruction_len"]["mean"],
            "simple_len_mean": C["simple_instruction_len"]["mean"],
            "comp_ratio_mean": C["compression_ratio"]["mean"],
            "kw_count_mean": C["search_keywords"]["count_per_task"]["mean"],
            "kw_len_mean": C["search_keywords"]["char_len_per_kw"]["mean"],
            "tags_count_mean": C["user_tags"]["count_per_task"]["mean"],
            "policy_chars_mean": C["rendered_policy_input_chars"]["mean"],
            "S1_inst_hit1_pct": R.get("S1_blind_inst_simple_only", {}).get("hit_at_1_pct"),
            "S2_kw0_hit1_pct": R.get("S2_blind_first_persona_kw_only", {}).get("hit_at_1_pct"),
            "S3_merged_hit1_pct": R.get("S3_blind_inst_plus_kw0_merged", {}).get("hit_at_1_pct"),
            "S4_fixed3_hit20_pct": R.get("S4_blind_fixed_3query_cumulative", {}).get("hit_at_20_pct"),
            "S5_hindsight_hit1_pct": R.get("S5_hindsight_best_visible_query", {}).get("hit_at_1_pct"),
        })
    with (dev_dir / "dev_sp_256_distribution_comparison.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Generate 4 compact human review handbooks (64 tasks each)
    for part_idx in range(4):
        chunk = dev_rows[part_idx * 64 : (part_idx + 1) * 64]
        start_seq = chunk[0]["dev_seq"]
        end_seq = chunk[-1]["dev_seq"]
        lines = [
            f"# Dev-SP-256 v1 紧凑版人工审阅手册 · Part {part_idx + 1}（{start_seq}–{end_seq}）",
            "",
            "> **关联说明**：完整 9 块 Persona、全部自动校验明细、逐轮返工记录与 CPU 环境轨迹均可通过稳定 `task_id` 关联至 `dev_sp_256_v1.jsonl`、`dev_sp_256_attempts_log.jsonl` 与 `dev_sp_256_cpu_env_verification.json`。本手册所含评分真值仅用于离线研究审阅，严禁进入 Policy 输入。",
            "",
        ]
        for r in chunk:
            tid = str(r["task_id"])
            cv = cpu_by_id.get(tid, {})
            sr = r["semantic_review"]
            av = r["auto_validation"]
            smoke_badge = " **[Dev-Smoke-32]**" if tid in smoke_ids else ""
            warn_str = "；".join(r["quality_notes"]) if r["quality_notes"] else "无"
            fb_tag = "⚠️兜底查询" if cv.get("used_fallback_query") else "可见查询"
            rank_str = f"BM25最优可见排位=#{cv.get('best_visible_bm25_rank')} ({fb_tag}), Oracle R_succ={cv.get('oracle_reward_metrics',{}).get('r_succ')}"

            lines.extend([
                f"### {r['dev_seq']} (`{tid}`){smoke_badge} · {r['domain_zh']} | {r['category']}",
                f"- **状态**：终版 `{r['final_round']}` (`{r['rework_status']}`) | 定价 `{r['pricing']}` | 压缩比 `{av['compression_ratio']}` | GT SHA256 `{r['ground_truth_sha256'][:12]}`",
                f"- **原指令**：{r['original_instruction']}",
                f"- **新指令**：{r['instruction_simple']}",
                "- **核心画像线索**：",
                _format_compact_persona(r["user_persona"]),
                f"- **评分真值（离线审计用）**：`goal_options={r['goal_options']}` | `goal_attributes={r['goal_attributes']}`",
                f"- **信息迁移说明**：{r['split_rationale']}",
                f"- **审核与验证**：自动门禁 `PASS` (预算 `{av['budget_check_status']}`) | Fidelity `{'PASS' if sr['fidelity_pass'] else 'FLAG'}` | Blind `{sr['blind_status']}` (`conf={sr['blind_confidence']}`) | CPU环境 `{rank_str}`",
                f"- **质量提示/警告**：{warn_str}",
                "",
            ])
        out_md = rb_dir / f"REVIEW_BOOK_PART{part_idx + 1}_{start_seq}_{end_seq}.md"
        out_md.write_text("\n".join(lines), encoding="utf-8")

    # Also update dev_sp_256_manifest.json & dev_smoke_32_manifest.json statuses to frozen_cpu_verified_v1
    for mname in ("dev_sp_256_manifest.json", "dev_smoke_32_manifest.json"):
        mp = dev_dir / mname
        mdata = json.loads(mp.read_text(encoding="utf-8"))
        mdata["status"] = "frozen_cpu_verified_v1"
        if mname == "dev_sp_256_manifest.json":
            mdata["cpu_env_verified_count"] = cpu_ver["env_solvable_count"]
            mdata["cpu_visible_bm25_top20_count"] = cpu_ver["visible_bm25_top20_count"]
            mdata["cpu_used_fallback_query_count"] = cpu_ver["used_fallback_query_count"]
        else:
            smoke_cpu = [cpu_by_id[t["task_id"]] for t in mdata["tasks"]]
            mdata["cpu_env_verified_count"] = sum(1 for x in smoke_cpu if x.get("env_solvable"))
            mdata["cpu_visible_bm25_top20_count"] = sum(1 for x in smoke_cpu if x.get("visible_bm25_in_top20"))
            mdata["cpu_used_fallback_query_count"] = sum(1 for x in smoke_cpu if x.get("used_fallback_query"))
        mp.write_text(json.dumps(mdata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("Comparison & 4 review handbooks generated successfully!")
    print(json.dumps(comparison["retrieval_comparison"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
