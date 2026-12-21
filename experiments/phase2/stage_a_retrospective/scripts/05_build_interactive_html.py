#!/usr/bin/env python3
"""WP-Retrospective.5.4 (Optional Bonus): Static Self-Contained Interactive HTML Explorer
for all 256 Dev-SP-256 v1.1 tasks across all 7 models (11 runs = 2,816 trajectories).

Allows the project lead to filter tasks by difficulty proxy, spec complexity, budget jump,
domain, flip pattern (e.g. E1->M1-Final S->NonBuy, WB->S, Stubborn All-Fail), and inspect
per-model outcomes, steps, subpage clicks, price noise, and trace references with zero external deps.

Output:
  experiments/phase2/stage_a_retrospective/figures/interactive_task_explorer.html
"""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path("/Users/zzy/Desktop/Coding/shop-rl/Shopping-Agent-RL")
CAP_DIR = REPO_ROOT / "experiments/phase2/stage_a_retrospective/capability_analysis"
OUT_HTML = REPO_ROOT / "experiments/phase2/stage_a_retrospective/figures/interactive_task_explorer.html"

MODEL_COLS = [
    ("e0_s1", "E0 (S1)"),
    ("e1_s1", "E1 (S1)"),
    ("a4a_s1", "A4a (S1)"),
    ("m1_31_s1", "M1-31 (S1)"),
    ("m2_30_s1", "M2-30 (S1)"),
    ("m1_final_s1", "M1-F (S1)"),
    ("m2_final_s1", "M2-F* (S1)"),
    ("e1_s2", "E1 (S2)"),
    ("a4a_s2", "A4a (S2)"),
    ("m1_final_s2", "M1-F (S2)"),
    ("m2_final_s2", "M2-F* (S2)"),
]


def main() -> int:
    tasks = json.loads((CAP_DIR / "per_task_alignment_dev256.json").read_text(encoding="utf-8"))
    slim = []
    for t in tasks:
        m_slim = {}
        for rk, _ in MODEL_COLS:
            m = t["models"][rk]
            m_slim[rk] = {
                "t4": m["terminal_4class"],
                "st": m["status"],
                "s": m["steps"],
                "rs": m["r_succ"],
                "fb": m["failure_behavior_bucket"],
                "be": m["backend"],
                "sp": m["subpage_clicks"],
                "rsp": m["repeat_subpage_clicks"],
                "pn": int(m["first_search_price_noise_sem"]),
                "rt": int(m["reached_target"]),
                "ex": int(m["exited_wrong_item"]),
                "ref": m["trace_ref"],
            }
        slim.append({
            "idx": t["manifest_index"],
            "seq": t["dev_seq"],
            "tid": t["task_id"],
            "dom": t["domain_zh"],
            "ins": t["instruction_simple"],
            "mo": int(t["is_multi_opt"]),
            "sv": int(t["has_single_val_group"]),
            "oj": int(t["opt_exceeds_budget"]),
            "eb": int(t["has_explicit_budget"]),
            "kw": t["blind_kw0_bucket"],
            "d4": t["diff_proxy_e0_e1_s1"],
            "d3": t["diff_proxy_e1_2seed"],
            "p7": t["s1_7models_pass_count"],
            "m": m_slim,
        })

    data_json = json.dumps(slim, ensure_ascii=False)
    cols_json = json.dumps(MODEL_COLS, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stage A Retrospective — Dev-SP-256 逐题多模型交互浏览器</title>
<style>
  :root {{ --succ:#2A9D8F; --tgtf:#E9A825; --wrgb:#D64550; --nonb:#4A3B6B; --bg:#F8FAFC; --ink:#0F172A; --muted:#475569; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", sans-serif; margin:0; padding:18px 22px; background:var(--bg); color:var(--ink); }}
  h1 {{ font-size:20px; margin:0 0 4px 0; }}
  .sub {{ font-size:13px; color:var(--muted); margin-bottom:14px; }}
  .bar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; background:#fff; padding:12px 14px; border:1px solid #CBD5E1; border-radius:8px; margin-bottom:12px; }}
  .bar label {{ font-size:12px; font-weight:600; color:#334155; display:flex; flex-direction:column; gap:3px; }}
  .bar select, .bar input {{ font-size:12px; padding:4px 8px; border:1px solid #CBD5E1; border-radius:5px; background:#fff; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:12px; margin-bottom:12px; font-size:12.5px; }}
  .pill {{ background:#fff; border:1px solid #CBD5E1; border-radius:6px; padding:6px 10px; font-weight:600; }}
  .legend {{ display:flex; gap:14px; flex-wrap:wrap; font-size:12px; margin-bottom:10px; align-items:center; }}
  .sw {{ display:inline-block; width:12px; height:12px; border-radius:3px; vertical-align:-2px; margin-right:4px; }}
  .tbl-wrap {{ overflow-x:auto; background:#fff; border:1px solid #CBD5E1; border-radius:8px; max-height:70vh; overflow-y:auto; }}
  table {{ border-collapse:collapse; width:100%; font-size:12px; }}
  th {{ position:sticky; top:0; background:#F1F5F9; padding:7px 6px; border-bottom:2px solid #CBD5E1; text-align:center; white-space:nowrap; z-index:2; }}
  th.left, td.left {{ text-align:left; }}
  td {{ padding:5px 6px; border-bottom:1px solid #E2E8F0; text-align:center; vertical-align:middle; }}
  tr:hover td {{ background:#F8FAFC; }}
  .cell {{ display:inline-block; padding:3px 6px; border-radius:4px; color:#fff; font-weight:600; font-size:11px; min-width:44px; cursor:pointer; }}
  .c-success {{ background:var(--succ); }}
  .c-target_item_purchase_failure {{ background:var(--tgtf); color:#0F172A; }}
  .c-wrong_item_purchase_failure {{ background:var(--wrgb); }}
  .c-non_buy_termination {{ background:var(--nonb); }}
  .tag {{ display:inline-block; font-size:10px; padding:1px 5px; border-radius:3px; background:#E2E8F0; color:#1E293B; margin-right:3px; }}
  .tag-mo {{ background:#DBEAFE; color:#1E40AF; }}
  .tag-oj {{ background:#FEF3C7; color:#92400E; }}
  .tag-sv {{ background:#E0E7FF; color:#3730A3; }}
  .detail {{ background:#fff; border:1px solid #94A3B8; border-radius:8px; padding:12px 14px; margin-top:12px; font-size:12.5px; display:none; }}
  .detail h3 {{ margin:0 0 6px 0; font-size:14px; }}
  .sep {{ border-left:2px solid #94A3B8 !important; }}
</style>
</head>
<body>
<h1>Phase II Stage A — Dev-SP-256 v1.1 逐题多模型能力演进交互浏览器</h1>
<div class="sub">覆盖全部 256 题 × 11 正式评测运行（Schedule 1 全 7 模型 + Schedule 2 四模型 = 2,816 轨，0 基础设施错误）。*M2-Final S1 索引 202..255 及 S2 全部采用 Colab L4 FP8 8-bit。点击任意色块查看该题全部模型明细与原生轨迹索引。</div>

<div class="bar">
  <label>基线难度代理 (E0/E1 S1)
    <select id="f_d4">
      <option value="all">全部 (256)</option>
      <option value="both_pass">E0 & E1 均胜 (103)</option>
      <option value="e1_only_pass">仅 E1 胜 (52)</option>
      <option value="e0_only_pass">仅 E0 胜 (29)</option>
      <option value="both_fail">E0 & E1 均败 (72)</option>
    </select>
  </label>
  <label>E1 双种子代理
    <select id="f_d3">
      <option value="all">全部</option>
      <option value="e1_both_seeds_pass">E1 双种子均胜 (120)</option>
      <option value="e1_one_seed_pass">E1 单种子胜 (72)</option>
      <option value="e1_both_seeds_fail">E1 双种子均败 (64)</option>
    </select>
  </label>
  <label>任务结构
    <select id="f_struct">
      <option value="all">全部</option>
      <option value="mo">多规格 (62)</option>
      <option value="so">单规格 (194)</option>
      <option value="sv">含单值组 (64)</option>
      <option value="oj">规格超预算 (79)</option>
    </select>
  </label>
  <label>典型翻转模式 (S1)
    <select id="f_flip">
      <option value="all">全部</option>
      <option value="e1_s_m1_nb">E1 胜 → M1-Final 未买 (反噬 23)</option>
      <option value="e1_wb_m1_s">E1 错买 → M1-Final 胜 (挽回 26)</option>
      <option value="e1_wb_m1_nb">E1 错买 → M1-Final 未买 (半截 21)</option>
      <option value="e1_s_m2_nb">E1 胜 → M2-Final 未买 (反噬 27)</option>
      <option value="e1_fail_a4a_s">E1 败 → A4a 胜 (32)</option>
      <option value="all7_pass">7 模型全胜 (56)</option>
      <option value="all7_fail">7 模型全败 顽固核心 (30)</option>
    </select>
  </label>
  <label>商品领域
    <select id="f_dom"><option value="all">全部领域</option></select>
  </label>
  <label>搜索 Task ID / Dev Seq / 指令词
    <input id="f_q" type="text" placeholder="如 672021524079 / D001 / COS服" />
  </label>
</div>

<div class="legend">
  <span><span class="sw" style="background:var(--succ)"></span>成功 (S)</span>
  <span><span class="sw" style="background:var(--tgtf)"></span>目标品买败 (TF)</span>
  <span><span class="sw" style="background:var(--wrgb)"></span>错品买败 (WB)</span>
  <span><span class="sw" style="background:var(--nonb)"></span>未购买终止 (NB)</span>
  <span style="color:#475569">格内数字为交互步数（如 S·4 表示 4 步成功，NB·30 表示 30 步未买）</span>
</div>

<div class="stats" id="stats_bar"></div>

<div class="tbl-wrap">
  <table id="main_tbl">
    <thead><tr id="hdr_row"></tr></thead>
    <tbody id="tbody"></tbody>
  </table>
</div>

<div class="detail" id="detail_box"></div>

<script>
const TASKS = {data_json};
const COLS = {cols_json};
const SHORT_T4 = {{
  "success": "S",
  "target_item_purchase_failure": "TF",
  "wrong_item_purchase_failure": "WB",
  "non_buy_termination": "NB"
}};

const domSel = document.getElementById("f_dom");
[...new Set(TASKS.map(t => t.dom))].sort().forEach(d => {{
  const o = document.createElement("option");
  o.value = d; o.textContent = d;
  domSel.appendChild(o);
}});

const hdr = document.getElementById("hdr_row");
hdr.innerHTML = `<th class="left">Seq / Task ID</th><th class="left">领域 & 属性</th><th>7模型胜</th>` +
  COLS.map(([k, lbl], i) => `<th class="${{i===7?'sep':''}}">${{lbl}}</th>`).join("");

function matchFlip(t, f) {{
  const m = t.m;
  if (f === "all") return true;
  if (f === "e1_s_m1_nb") return m.e1_s1.t4 === "success" && m.m1_final_s1.t4 === "non_buy_termination";
  if (f === "e1_wb_m1_s") return m.e1_s1.t4 === "wrong_item_purchase_failure" && m.m1_final_s1.t4 === "success";
  if (f === "e1_wb_m1_nb") return m.e1_s1.t4 === "wrong_item_purchase_failure" && m.m1_final_s1.t4 === "non_buy_termination";
  if (f === "e1_s_m2_nb") return m.e1_s1.t4 === "success" && m.m2_final_s1.t4 === "non_buy_termination";
  if (f === "e1_fail_a4a_s") return m.e1_s1.rs === 0 && m.a4a_s1.rs === 1;
  if (f === "all7_pass") return t.p7 === 7;
  if (f === "all7_fail") return t.p7 === 0;
  return true;
}}

function showDetail(t) {{
  const box = document.getElementById("detail_box");
  box.style.display = "block";
  const rows = COLS.map(([k, lbl]) => {{
    const x = t.m[k];
    return `<tr><td class="left"><b>${{lbl}}</b> (${{x.be}})</td><td><span class="cell c-${{x.t4}}">${{SHORT_T4[x.t4]}}</span></td><td>${{x.st}}</td><td>${{x.s}}</td><td>${{x.fb}}</td><td>${{x.rt?'是':'否'}}</td><td>${{x.sp}} (重${{x.rsp}})</td><td>${{x.pn?'有':'无'}}</td><td class="left" style="font-family:monospace;font-size:11px">${{x.ref}}</td></tr>`;
  }}).join("");
  box.innerHTML = `<h3>${{t.seq}} · Task ID: <code>${{t.tid}}</code> · ${{t.dom}} · S1通过 ${{t.p7}}/7</h3>
    <div style="margin-bottom:8px;color:#334155"><b>简化指令</b>：${{t.ins}} &nbsp;|&nbsp; <b>多规格</b>:${{t.mo?'是':'否'}} &nbsp;|&nbsp; <b>单值组</b>:${{t.sv?'是':'否'}} &nbsp;|&nbsp; <b>超预算</b>:${{t.oj?'是':'否'}} &nbsp;|&nbsp; <b>BM25</b>:${{t.kw}}</div>
    <table><thead><tr><th class="left">模型(后端)</th><th>终局</th><th>Status</th><th>步数</th><th>失败行为桶</th><th>达目标</th><th>子页(重)</th><th>首搜价噪</th><th class="left">原生轨迹索引</th></tr></thead><tbody>${{rows}}</tbody></table>`;
  box.scrollIntoView({{behavior:"smooth", block:"nearest"}});
}}

function render() {{
  const d4 = document.getElementById("f_d4").value;
  const d3 = document.getElementById("f_d3").value;
  const st = document.getElementById("f_struct").value;
  const fl = document.getElementById("f_flip").value;
  const dm = document.getElementById("f_dom").value;
  const q = document.getElementById("f_q").value.trim().toLowerCase();

  const filtered = TASKS.filter(t => {{
    if (d4 !== "all" && t.d4 !== d4) return false;
    if (d3 !== "all" && t.d3 !== d3) return false;
    if (st === "mo" && !t.mo) return false;
    if (st === "so" && t.mo) return false;
    if (st === "sv" && !t.sv) return false;
    if (st === "oj" && !t.oj) return false;
    if (!matchFlip(t, fl)) return false;
    if (dm !== "all" && t.dom !== dm) return false;
    if (q && !(t.tid.includes(q) || t.seq.toLowerCase().includes(q) || t.ins.toLowerCase().includes(q))) return false;
    return true;
  }});

  const n = filtered.length;
  const statsBar = document.getElementById("stats_bar");
  const s1Summary = COLS.slice(0, 7).map(([k, lbl]) => {{
    const c = filtered.filter(t => t.m[k].rs === 1).length;
    const p = n ? (100 * c / n).toFixed(1) : "0.0";
    return `<span class="pill">${{lbl}}: ${{p}}% (${{c}}/${{n}})</span>`;
  }}).join("");
  statsBar.innerHTML = `<span class="pill" style="background:#0F172A;color:#fff">当前筛选: ${{n}} / 256 题</span>` + s1Summary;

  const tbody = document.getElementById("tbody");
  tbody.innerHTML = "";
  filtered.forEach(t => {{
    const tr = document.createElement("tr");
    const tags = (t.mo ? '<span class="tag tag-mo">多规格</span>' : '<span class="tag">单规格</span>') +
                 (t.sv ? '<span class="tag tag-sv">单值</span>' : '') +
                 (t.oj ? '<span class="tag tag-oj">超预算</span>' : '');
    let cells = `<td class="left"><b>${{t.seq}}</b> <span style="font-family:monospace;color:#475569">${{t.tid}}</span></td>` +
                `<td class="left">${{t.dom}}<br>${{tags}}</td>` +
                `<td><b>${{t.p7}}/7</b></td>`;
    COLS.forEach(([k, _], i) => {{
      const x = t.m[k];
      const fp8 = (x.be === "colab_l4_fp8") ? "*" : "";
      cells += `<td class="${{i===7?'sep':''}}"><span class="cell c-${{x.t4}}" title="${{x.st}} | ${{x.fb}} | 步数:${{x.s}} | 子页:${{x.sp}}">${{SHORT_T4[x.t4]}}·${{x.s}}${{fp8}}</span></td>`;
    }});
    tr.innerHTML = cells;
    tr.onclick = () => showDetail(t);
    tbody.appendChild(tr);
  }});
}}

["f_d4","f_d3","f_struct","f_flip","f_dom"].forEach(id => document.getElementById(id).addEventListener("change", render));
document.getElementById("f_q").addEventListener("input", render);
render();
</script>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote interactive HTML explorer ({len(html):,} bytes) to {OUT_HTML}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
