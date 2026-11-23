#!/usr/bin/env python3
"""T-013 实验交接归档：小文件进 Git，大文件打包作 GitHub Release 附件，超大文件单独列出。

在实验所在机器上运行（读取运行目录、日志与运行环境），不修改任何运行目录：

    python3 scripts/archive_runs.py --code <运行时使用的代码目录> --python <训练环境解释器> \\
        --run sulab-fewshot2-128-single_persona-seed1=<runs 下的目录> \\
        --log sulab-fewshot2-128-single_persona-seed1=<logs/xxx.log> \\
        --extra queue=<run_queue.sh> --git-out experiments/archive --release-out <打包目录>

每个运行产出：
- Git（--git-out/<name>/）：run_manifest.json、config.json、summary.json、metrics.jsonl、errors.jsonl
  （存在且小于 --small-mb 时），files.tsv（运行目录与日志中每个文件的大小与 sha256），
  large_items.tsv（超过 --large-mb、未打包的文件，及其所在位置）；
- Release（--release-out/<name>.tar.gz）：运行目录与日志的完整拷贝（不含超大文件）；
- 所有运行共用：environment.json（软件依赖、GPU、CUDA、驱动、代码的 commit/branch/dirty）与 INDEX.md。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

SMALL_FILES = ("run_manifest.json", "config.json", "metrics.jsonl", "eval/summary.json", "eval/errors.jsonl")
PROBE = """import json, torch
print(json.dumps({"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
  "cudnn": torch.backends.cudnn.version(),
  "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}))"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(cmd, cwd=None) -> str:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else f"<failed: {result.stderr.strip()[-200:]}>"


def probe_torch(python: str):
    out = run([python, "-c", PROBE])
    return json.loads(out) if out.startswith("{") else {"error": out}


def capture_environment(code: Path, python: str) -> dict:
    driver = Path("/proc/driver/nvidia/version")
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(), "host": platform.node(),
        "platform": platform.platform(),
        "code": {"path": str(code), "commit": run(["git", "rev-parse", "HEAD"], code),
                 "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"], code),
                 "dirty_files": run(["git", "status", "--porcelain"], code).splitlines()},
        "python": run([python, "--version"]),
        "torch_cuda": probe_torch(python),
        "nvidia_driver": driver.read_text().splitlines()[0] if driver.exists() else None,
        "pip_freeze": run([python, "-m", "pip", "freeze"]).splitlines(),
    }


def walk(roots: dict[str, Path]):
    """产出 (归档内路径, 实际路径)；roots 的键是归档内的前缀。"""
    for prefix, root in roots.items():
        if root.is_file():
            yield f"{prefix}/{root.name}", root
        else:
            for path in sorted(p for p in root.rglob("*") if p.is_file()):
                yield f"{prefix}/{path.relative_to(root)}", path


def archive_run(name: str, run_dir: Path, logs: list[Path], *, git_out: Path, release_out: Path,
                small_mb: float, large_mb: float) -> dict:
    roots = {"run": run_dir, **{f"logs/{i}": log for i, log in enumerate(logs)}}
    target = git_out / name
    target.mkdir(parents=True, exist_ok=True)
    rows, large, packed = [], [], []
    for arcname, path in walk(roots):
        size = path.stat().st_size
        rows.append(f"{arcname}\t{size}\t{sha256(path)}")
        (large if size > large_mb * 2**20 else packed).append((arcname, path, size))
    (target / "files.tsv").write_text("path\tbytes\tsha256\n" + "\n".join(rows) + "\n")
    (target / "large_items.tsv").write_text("path\tbytes\tlocation\n" + "".join(
        f"{a}\t{s}\t{p.resolve()}\n" for a, p, s in large))
    for rel in SMALL_FILES:
        source = run_dir / rel
        if source.is_file() and source.stat().st_size <= small_mb * 2**20:
            shutil.copy2(source, target / rel.replace("/", "__"))
    release_out.mkdir(parents=True, exist_ok=True)
    tar_path = release_out / f"{name}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for arcname, path, _ in packed:
            tar.add(path, arcname=f"{name}/{arcname}")
    summary_path = run_dir / "eval/summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    return {"name": name, "files": len(rows), "large_items": len(large),
            "release_asset": tar_path.name, "release_bytes": tar_path.stat().st_size,
            "release_sha256": sha256(tar_path), "complete": summary.get("complete"),
            "episodes": summary.get("episodes"), "metrics": summary.get("metrics")}


def write_index(git_out: Path, entries: list[dict]) -> None:
    index = git_out / "index.json"  # 与已有索引按名字合并，可分批归档
    merged = {e["name"]: e for e in (json.loads(index.read_text()) if index.is_file() else [])}
    merged.update({e["name"]: e for e in entries})
    entries = sorted(merged.values(), key=lambda e: e["name"])
    lines = ["# 实验归档索引", "", "由 `scripts/archive_runs.py` 生成。每个运行目录下有 files.tsv（全部文件的 sha256）、"
             "large_items.tsv（未打包的大文件及位置）；完整原始文件见“Release”列所示 GitHub Release 中的同名附件。", "",
             "| 运行 | 完成 | 题数 | Rsucc | Release | 附件 | 大小 | sha256 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for e in entries:
        rsucc = (e.get("metrics") or {}).get("r_succ")
        lines.append(f"| {e['name']} | {e['complete']} | {e['episodes']} | "
                     f"{'' if rsucc is None else f'{rsucc:.3f}'} | {e.get('release_tag', '')} | {e['release_asset']} | "
                     f"{e['release_bytes'] / 2**20:.1f} MiB | `{e['release_sha256'][:16]}…` |")
    (git_out / "INDEX.md").write_text("\n".join(lines) + "\n")
    (git_out / "index.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n")


def pairs(values):
    result: dict[str, list[Path]] = {}
    for value in values or []:
        key, _, path = value.partition("=")
        result.setdefault(key, []).append(Path(path).expanduser())
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="NAME=运行目录")
    ap.add_argument("--log", action="append", help="NAME=该运行的日志文件（可重复）")
    ap.add_argument("--extra", action="append", help="NAME=其他文件或目录（启动脚本、服务日志、数据审计），单独打包")
    ap.add_argument("--code", required=True, type=Path, help="运行时使用的代码目录（记录 commit/branch/dirty）")
    ap.add_argument("--python", default="python3", help="运行时使用的解释器（记录依赖与 CUDA）")
    ap.add_argument("--git-out", type=Path, default=Path("experiments/archive"))
    ap.add_argument("--release-out", type=Path, required=True)
    ap.add_argument("--release-tag", help="这批附件所在的 GitHub Release 标签，写入索引")
    ap.add_argument("--small-mb", type=float, default=2.0, help="进 Git 的单个小文件上限")
    ap.add_argument("--large-mb", type=float, default=1024.0, help="超过此大小的文件不打包，只列出")
    args = ap.parse_args(argv)
    args.git_out.mkdir(parents=True, exist_ok=True)
    (args.git_out / "environment.json").write_text(
        json.dumps(capture_environment(args.code.resolve(), args.python), ensure_ascii=False, indent=2) + "\n")
    logs, entries = pairs(args.log), []
    groups = [(name, dirs[0], logs.get(name, [])) for name, dirs in pairs(args.run).items()]
    groups += [(name, paths[0], paths[1:]) for name, paths in pairs(args.extra).items()]
    for name, run_dir, run_logs in groups:
        entries.append(archive_run(name, run_dir, run_logs, git_out=args.git_out, release_out=args.release_out,
                                   small_mb=args.small_mb, large_mb=args.large_mb))
        print(json.dumps({k: v for k, v in entries[-1].items() if k != "metrics"}, ensure_ascii=False), flush=True)
    if args.release_tag:
        for entry in entries:
            entry["release_tag"] = args.release_tag
    write_index(args.git_out, entries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
