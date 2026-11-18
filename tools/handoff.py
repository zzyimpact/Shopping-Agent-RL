#!/usr/bin/env python3
"""handoff.py — 把一方的 git 改动整理成给另一方的 review 包，并做本项目的机械验证。

用法:
  python3 tools/handoff.py --from claude --to codex
  python3 tools/handoff.py --from qwen --to claude --range HEAD~1..HEAD --verify
  python3 tools/handoff.py --verify                       # 只跑验证
  python3 tools/handoff.py --verify --ack-frozen T-012    # 人已拍板的冻结合同改动
参数:
  --from/--to    claude|codex|qwen（--to 缺省：claude→codex，codex→claude，qwen→claude）
  --base <ref>   审查 <ref>..HEAD；--range <a..b> 优先
  --verify       跑测试，检查冻结合同、实验记录只追加、数据产物、密钥，报告代码增量
  --ack-frozen   冻结合同改动已由人拍板，写任务号；不写则冻结改动判为未通过
  --python       跑测试用的解释器（默认当前解释器）
  --stdout       打印而不写文件
无 --base/--range 时：有未提交改动 → 对比 HEAD；否则 HEAD~1..HEAD。只用标准库 + git。
移植自 GMyhf/infomall-homogenization 的 tools/handoff.py，验证项按本项目改写。
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLLAB = ROOT / "collab"
AGENTS = ("claude", "codex", "qwen")
DEFAULT_TO = {"claude": "codex", "codex": "claude", "qwen": "claude"}
MAX_DIFF = 200_000

# 冻结合同：改这些文件或这些行需要人拍板（WORKFLOW.md §2）。
FROZEN_FILES = ("configs/training/eval_formal.yaml", "configs/spec/project.yaml")
# `[FROZEN]` 只在 DESIGN.md 里检查；其余标记只在代码与配置里检查（文档里提到它们不算改动）。
FROZEN_TOKENS = ("FIXED_IDS_HASH", "FORMAL_GENERATION", "DATASET_SHA256",
                 "SELECTION_SHA256", "MODEL_METADATA_SHA256", "SAMPLING_SEED_STRATEGY",
                 "ENVIRONMENT_RNG_STRATEGY", "PERSONA_SANITIZER_VERSION")
APPEND_ONLY = ("experiments/deviations.md",)
IMMUTABLE_GLOBS = ("experiments/datasets/",)          # 已有的冻结数据集记录不许改
ARTIFACT = re.compile(r"^(data|runs|checkpoints|models|outputs)/|\.(safetensors|ckpt|pt|pth|bin|sqlite)$")
SECRET = re.compile(r"sk-[A-Za-z0-9_\-]{16,}|sk-ant-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}"
                    r"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|(?i:password|passwd|密码)\s*[:：=]\s*\S{6,}")
NUM = re.compile(r"(?<![A-Za-z_\\])\d+(?:[.,]\d+)*")
CODE_GROWTH_WARN = 300   # 非测试代码净增行数超过此值时提醒（不判失败）

CHECKLIST = """## Review 检查清单（本项目红线）

- [ ] **任务边界**：改动是否只落在 PLAN 里该任务的 Allowed 范围内？有没有顺手改别的？
- [ ] **冻结合同**：`[FROZEN]`、固定 128 题哈希、数据集/模型哈希、正式评测生成参数、种子与 RNG 策略有没有被改？（见验证结果）
- [ ] **训练/测试隔离**：新代码有没有可能让 TEST 任务进入训练、少样本示范或 SFT 数据？
- [ ] **评分字段泄漏**：模型可见的消息里有没有目标商品、奖励细节等 evaluator-only 字段？画像脱敏是否还在？
- [ ] **续跑身份**：不传新参数时，旧 run 的 config/inputs 身份是否不变（`--resume` 不受影响）？
- [ ] **最小改动**：有没有防御性堆砌（层层 try/except、重复校验、为假想场景加的分支）？能复用的是否复用了？
- [ ] **测试**：新行为有没有对应测试？测试是否会在实现错误时真的失败？
- [ ] **数字出处**：文档里新增的结果数字，能否在对应 run 的 `eval/summary.json` 或产物里找到？
- [ ] **昂贵操作**：有没有替人触发 GPU 训练、付费 API 采集或删除 checkpoint？（应当只准备命令）"""


def git(args: list[str], soft: bool = False) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.rstrip("\n")
    except subprocess.CalledProcessError:
        if soft:
            return ""
        raise


def resolve(opts) -> tuple[str, list[str], str]:
    """返回（范围说明，git diff 参数，测试基线）。"""
    if opts.range:
        return opts.range, ["diff", opts.range], opts.range.split("..")[0]
    if opts.base:
        return f"{opts.base}..HEAD", ["diff", f"{opts.base}..HEAD"], opts.base
    if git(["status", "--porcelain", "--untracked-files=no"], soft=True):
        return "HEAD（未提交改动）", ["diff", "HEAD"], "HEAD"
    return "HEAD~1..HEAD", ["diff", "HEAD~1..HEAD"], "HEAD~1"


def split_files(diff: str):
    """按文件切 diff，返回 [(path, is_new_file, lines)]。"""
    files, cur, new, lines = [], None, False, []
    for line in diff.split("\n"):
        if line.startswith("diff --git"):
            if cur is not None:
                files.append((cur, new, lines))
            cur, new, lines = line.split(" b/")[-1], False, []
            continue
        if line.startswith("new file mode"):
            new = True
        if cur is not None:
            lines.append(line)
    if cur is not None:
        files.append((cur, new, lines))
    return files


def added(lines):
    return [l[1:] for l in lines if l.startswith("+") and not l.startswith("+++")]


def removed(lines):
    return [l[1:] for l in lines if l.startswith("-") and not l.startswith("---")]


def frozen_edits(diff: str) -> list[str]:
    hits = []
    for path, new, lines in split_files(diff):
        if path in FROZEN_FILES and (added(lines) or removed(lines)):
            hits.append(f"{path}（冻结文件）")
            continue
        if path == "DESIGN.md":
            tokens = ("[FROZEN]",)
        elif path.startswith(("src/", "scripts/", "configs/")) and path.endswith((".py", ".yaml", ".yml", ".json")):
            tokens = FROZEN_TOKENS
        else:
            continue
        for line in removed(lines) + added(lines):
            if any(token in line for token in tokens):
                hits.append(f"{path}: {line.strip()[:90]}")
    return hits


def append_only_edits(diff: str) -> list[str]:
    bad = []
    for path, new, lines in split_files(diff):
        if new:
            continue
        if path in APPEND_ONLY and removed(lines):
            bad.append(f"{path}: 删除或改写了 {len(removed(lines))} 行（只允许追加）")
        if path.startswith(IMMUTABLE_GLOBS) and (added(lines) or removed(lines)):
            bad.append(f"{path}: 已冻结的数据集记录被修改（应新建版本）")
    return bad


def artifact_files(diff: str) -> list[str]:
    return [path for path, _, _ in split_files(diff) if ARTIFACT.search(path)]


def number_changes(diff: str) -> dict[str, tuple[list[str], list[str]]]:
    """文档（.md）里增删的数字；纯措辞改动应为空。"""
    out = {}
    for path, _, lines in split_files(diff):
        if not path.endswith(".md") or path.startswith("collab/"):
            continue
        minus = collections.Counter(n for l in removed(lines) for n in NUM.findall(l))
        plus = collections.Counter(n for l in added(lines) for n in NUM.findall(l))
        gone, new = sorted((minus - plus).elements()), sorted((plus - minus).elements())
        if gone or new:
            out[path] = (gone, new)
    return out


def code_growth(diff: str) -> dict[str, int]:
    """非测试 Python 代码的净增行数，以及新增的宽泛异常处理。"""
    net, broad = 0, 0
    for path, _, lines in split_files(diff):
        if not path.endswith(".py") or path.startswith("tests/"):
            continue
        plus = [l for l in added(lines) if l.strip() and not l.strip().startswith("#")]
        minus = [l for l in removed(lines) if l.strip() and not l.strip().startswith("#")]
        net += len(plus) - len(minus)
        broad += sum(bool(re.match(r"\s*except(\s+(Exception|BaseException))?\s*(as\s+\w+)?\s*:", l)) for l in plus)
    return {"net_lines": net, "broad_excepts": broad}


def pytest_outcomes(python: str, cwd: Path) -> dict[str, str] | None:
    """在 cwd 跑 pytest，返回 {用例: passed|failed|skipped}；pytest 没跑起来返回 None。"""
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "junit.xml"
        env = {**os.environ, "PYTHONPATH": str(cwd / "src"), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
        subprocess.run([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={report}"],
                       cwd=cwd, env=env, capture_output=True, text=True)
        if not report.exists():
            return None
        tree = ET.parse(report)
    outcomes = {}
    for case in tree.iter("testcase"):
        name = f"{case.get('classname')}::{case.get('name')}"
        if case.find("skipped") is not None:
            outcomes[name] = "skipped"
        elif case.find("failure") is not None or case.find("error") is not None:
            outcomes[name] = "failed"
        else:
            outcomes[name] = "passed"
    return outcomes


def run_tests(python: str, base_ref: str) -> tuple[bool, str]:
    """当前工作区与基线各跑一遍；只有“基线通过（或新增）而现在失败”的用例算回归。

    本机缺 torch 等依赖、缺不入库的 data/ 时，两边同样失败，自动不计。
    """
    current = pytest_outcomes(python, ROOT)
    if current is None:
        return False, "测试：pytest 未运行（检查 --python 指定的解释器是否装了 pytest）"
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "base"
        if git(["worktree", "add", "--detach", "-q", str(tree), base_ref], soft=True) == "" and not tree.exists():
            return False, f"测试：无法检出基线 {base_ref}"
        try:
            base = pytest_outcomes(python, tree) or {}
        finally:
            git(["worktree", "remove", "--force", str(tree)], soft=True)
    counts = collections.Counter(current.values())
    regressions = sorted(name for name, status in current.items()
                         if status == "failed" and base.get(name, "passed") == "passed")
    preexisting = sum(status == "failed" and base.get(name) == "failed" for name, status in current.items())
    msg = (f"测试：通过 {counts['passed']}，失败 {counts['failed']}（其中基线上同样失败 {preexisting}，"
           f"多为本机缺依赖或缺本地 data/），跳过 {counts['skipped']}；相对 {base_ref} 的回归 {len(regressions)}")
    if regressions:
        msg += "：" + "，".join(regressions[:5])
    return not regressions and counts["passed"] > 0, msg


def verify(diff: str, *, python: str, ack_frozen: str | None, base_ref: str) -> tuple[bool, list[str]]:
    ok, msgs = True, []
    tests_ok, tests_msg = run_tests(python, base_ref)
    ok &= tests_ok
    msgs.append(tests_msg)
    frozen = frozen_edits(diff)
    if frozen and not ack_frozen:
        ok = False
        msgs.append("冻结合同被改动（需人拍板，拍板后加 --ack-frozen T-编号）：" + " | ".join(frozen[:5]))
    elif frozen:
        msgs.append(f"冻结合同改动 {len(frozen)} 处，已由 {ack_frozen} 拍板")
    else:
        msgs.append("冻结合同：未改动")
    bad = append_only_edits(diff)
    ok &= not bad
    msgs.append("实验记录：" + ("；".join(bad) if bad else "只追加，通过"))
    artifacts = artifact_files(diff)
    ok &= not artifacts
    msgs.append("数据/权重产物：" + ("混入 " + "，".join(artifacts[:5]) if artifacts else "未混入"))
    secrets = [l for l in diff.split("\n") if l.startswith("+") and SECRET.search(l)]
    ok &= not secrets
    msgs.append(f"密钥形状：{len(secrets)} 处，请检查" if secrets else "密钥：未发现")
    growth = code_growth(diff)
    note = "（偏大，请确认是否都必要）" if growth["net_lines"] > CODE_GROWTH_WARN else ""
    msgs.append(f"代码增量：非测试 Python 净增 {growth['net_lines']} 行，新增宽泛 except {growth['broad_excepts']} 处{note}")
    return ok, msgs


def plan_open() -> str:
    path = COLLAB / "PLAN.md"
    if not path.exists():
        return ""
    return "\n".join(l for l in path.read_text(encoding="utf8").split("\n")
                     if l.startswith("| T-") and "| Done |" not in l)


def notes_tail(who: str) -> str:
    path = COLLAB / f"NOTES-{who}.md"
    if not path.exists():
        return "（无）"
    text = path.read_text(encoding="utf8")
    parts = re.split(r"\n(?=## )", text)
    return parts[-1].strip() if len(parts) > 1 else text.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="frm", choices=AGENTS, default="claude")
    ap.add_argument("--to", choices=AGENTS)
    ap.add_argument("--base")
    ap.add_argument("--range")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--ack-frozen", metavar="T-编号")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--stdout", action="store_true")
    ap.add_argument("--out", default=str(COLLAB / "review-input.md"))
    opts = ap.parse_args()
    to = opts.to or DEFAULT_TO[opts.frm]
    rng, diff_args, base_ref = resolve(opts)
    diff = git(diff_args, soft=True)
    stat = git([*diff_args, "--stat"], soft=True)
    log = git(["log", "--oneline", rng], soft=True) if ".." in rng else ""
    vok, vmsg = (verify(diff, python=opts.python, ack_frozen=opts.ack_frozen, base_ref=base_ref) if opts.verify
                 else (None, ["（未运行，加 --verify）"]))
    only_verify = opts.verify and not any(a.startswith(("--from", "--to", "--out", "--stdout")) for a in sys.argv[1:])
    if only_verify:
        print("\n".join(vmsg))
        print("验证：" + ("通过" if vok else "未通过"))
        sys.exit(0 if vok else 1)
    body = [f"# Review 包 · {opts.frm} → {to}", "", f"- 范围：`{rng}`",
            f"- 分支：`{git(['rev-parse', '--abbrev-ref', 'HEAD'], soft=True)}` @ "
            f"`{git(['rev-parse', '--short', 'HEAD'], soft=True)}`", ""]
    if log:
        body += ["## 提交", "```", log, "```", ""]
    body += ["## 改动摘要", "```", stat or "（无改动）", "```", "", "## 增删的数字（文档）"]
    body += [f"- `{f}`：删去 {gone or '无'}；新增 {new or '无'}" for f, (gone, new) in number_changes(diff).items()] or ["- 无"]
    body += ["", f"## {opts.frm} 的说明（NOTES-{opts.frm}.md 最近一节）", "", notes_tail(opts.frm), "",
             "## PLAN 里未完成的任务", "", plan_open() or "（无）", "", CHECKLIST, "", "## 验证结果", ""]
    body += [f"- {m}" for m in vmsg] + ([f"- **总体：{'通过' if vok else '未通过'}**"] if opts.verify else [])
    shown = diff if len(diff) <= MAX_DIFF else diff[:MAX_DIFF] + f"\n…（diff 超过 {MAX_DIFF} 字节，已截断；完整内容用 git {' '.join(diff_args)}）"
    body += ["", "## Diff", "```diff", shown, "```", ""]
    text = "\n".join(body)
    if opts.stdout:
        print(text)
    else:
        Path(opts.out).write_text(text, encoding="utf8")
        print(f"已写 {opts.out}（{len(text):,} 字符）" + (f"；验证{'通过' if vok else '未通过'}" if opts.verify else ""))
    if opts.verify and not vok:
        sys.exit(1)


if __name__ == "__main__":
    main()
