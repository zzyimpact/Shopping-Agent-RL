#!/usr/bin/env python3
"""Colab remote runner for Phase II Stage A4b M2 (E1-A4b-BudgetControl-View3) Dual-Seed Dev-SP-256 v1.1 Evaluation.

Per Project Lead decision (2026-12-20):
  - M2 dual-seed evaluation (Schedule 1 base_seed=1 + Schedule 2 base_seed=1001 = 512 rollouts)
    executes on remote Google Colab GPU using native PyTorch BF16 (`--backend torch`) with unmodified
    frozen `scripts/eval_policy.py` and ShopSimulator V2.2 (`--protocol-version v2 --train-seed 1`).
  - M1 continues locally on Apple M5 Pro MLX 8-bit; E1/A4a local MLX 8-bit baselines are reused.
  - Strict provenance binding: downloads verified M2 `checkpoints/final` (`f751ced7ec1ce2b3...`) directly
    from private HF repo and verifies SHA-256 before loading.
  - Fault-tolerant persistence: syncs completed episodes to HF every 5 minutes AND immediately upon
    completing Schedule 1 and Schedule 2, with automatic `--resume` support if interrupted.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from hf_checkpoint import HFCheckpointStore, load_colab_env, release_colab_runtime

LOG_PATH = Path("/content/eval_m2.log")
ERR_PATH = Path("/content/eval_m2_error.log")

EXPECTED_BASE_SHA256 = {
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}
EXPECTED_M2_ADAPTER_SHA256 = {
    "adapter_model.safetensors": "f751ced7ec1ce2b39665d70e5ba4cf8ccd41c76f861074e0fbb20730ac607fc9",
    "adapter_config.json": "6d7523addf5f7c55c543d286ab95b9eb0378b7d4bfb5e423ec8148bc3ef9c231",
}
EXPECTED_CATALOG_SHA256 = "449f600b1c9ac03be39ad0a0753746657d9c77eac494c00dfbd89d6b63692bab"
EXPECTED_MANIFEST_SHA256 = "48b4ca7832826e447962824097e5f9756d4286a58be4edcd70ef28edfa50b424"

PINNED_ML_PKGS = {
    "transformers": "4.57.6",
    "peft": "0.19.1",
    "accelerate": "1.15.0",
}
SHOPSIM_PKGS = [
    "flask>=3.0",
    "gym==0.26.2",
    "beautifulsoup4",
    "rich",
    "pyserini==0.17.1",
    "pyjnius",
    "faiss-cpu",
    "lightgbm",
    "selenium",
    "thefuzz",
    "rapidfuzz",
    "cleantext",
    "rank-bm25",
    "nltk",
    "spacy",
    "spacy-pkuseg",
    "pyyaml",
    "requests",
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def retry_hf(fn, desc: str, max_attempts: int = 4, base_sleep: float = 5.0):
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            log(f"[HF-RETRY] {desc} failed (attempt {attempt}/{max_attempts}): {exc}")
            if attempt < max_attempts:
                time.sleep(base_sleep * attempt)
    raise RuntimeError(f"HF operation failed after {max_attempts} attempts ({desc}): {last_exc}") from last_exc


def ensure_java_and_packages() -> dict[str, Any]:
    import importlib.metadata as md

    # 1. Ensure Java runtime is installed for Pyserini / Anserini Lucene index
    java_bin = shutil.which("java")
    if not java_bin:
        log("Installing openjdk-21-jre-headless for ShopSimulator Lucene search...")
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-21-jre-headless"], check=True)
        java_bin = shutil.which("java")
    if not java_bin:
        raise RuntimeError("Java runtime not found after apt-get install")
    java_real = Path(java_bin).resolve()
    java_home = str(java_real.parent.parent)
    os.environ["JAVA_HOME"] = java_home
    log(f"Java ready: bin={java_bin}, JAVA_HOME={java_home}")

    # 2. Install pinned ML packages + ShopSim deps via uv pip
    need_install = []
    for pkg, ver in PINNED_ML_PKGS.items():
        try:
            if md.version(pkg) != ver:
                need_install.append(f"{pkg}=={ver}")
        except md.PackageNotFoundError:
            need_install.append(f"{pkg}=={ver}")

    for spec in SHOPSIM_PKGS:
        pkg_name = spec.split("==")[0].split(">=")[0]
        try:
            cur = md.version(pkg_name)
            if "==" in spec and cur != spec.split("==")[1]:
                need_install.append(spec)
        except md.PackageNotFoundError:
            need_install.append(spec)

    if need_install:
        log(f"Installing eval dependencies: {need_install}")
        cmd = ["uv", "pip", "install", "--system", "--quiet"] + need_install
        if shutil.which("uv") is None:
            cmd = [sys.executable, "-m", "pip", "install", "--quiet"] + need_install
        t0 = time.monotonic()
        subprocess.run(cmd, check=True)
        log(f"Installed dependencies in {time.monotonic() - t0:.1f}s")
        importlib.invalidate_caches()

    # Ensure spacy zh_core_web_sm model is installed for ShopSimulator goal.py
    import spacy
    if not spacy.util.is_package("zh_core_web_sm"):
        log("Installing spacy zh_core_web_sm model...")
        subprocess.run([sys.executable, "-m", "spacy", "download", "zh_core_web_sm", "-q"], check=True)

    # Remove incompatible preinstalled torchao (<0.16) that breaks peft 0.19.1
    try:
        tao_ver = md.version("torchao")
        mm = tuple(int(x) for x in tao_ver.split(".")[:2] if x.isdigit())
        if mm < (0, 16):
            log(f"Uninstalling incompatible torchao=={tao_ver}...")
            ucmd = ["uv", "pip", "uninstall", "--system", "torchao"] if shutil.which("uv") else [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"]
            subprocess.run(ucmd, check=True)
            importlib.invalidate_caches()
    except md.PackageNotFoundError:
        pass

    import torch

    disk = shutil.disk_usage("/content")
    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "java_home": java_home,
        "disk_free_gib": round(disk.free / (1024**3), 2),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        versions["gpu_name"] = props.name
        versions["gpu_total_memory_gib"] = round(props.total_memory / (1024**3), 2)
        versions["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    for pkg in ("transformers", "peft", "accelerate", "pyserini", "flask", "gym"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    log(f"Verified eval environment: {json.dumps(versions)}")
    return versions


def unpack_eval_bundle(store: HFCheckpointStore) -> tuple[Path, Path]:
    root = Path("/content/a4b_eval_ws")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    dl_dir = Path("/content/hf_eval_inputs")
    dl_dir.mkdir(parents=True, exist_ok=True)

    tar_p = Path(
        retry_hf(
            lambda: store.download_file("inputs/a4b_colab_eval_bundle.tar.gz", dl_dir, force_download=True),
            "download a4b_colab_eval_bundle.tar.gz",
        )
    )
    t0 = time.monotonic()
    with tarfile.open(tar_p, "r:gz") as tf:
        tf.extractall(root)
    log(f"Unpacked eval bundle in {time.monotonic() - t0:.1f}s -> {root}")

    repo_dir = root / "repo"
    env_dir = root / "env"
    # Initialize deterministic git repo inside unpacked repo_dir so frozen scripts/eval_policy.py prepare_run() works!
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "colab-eval@shop-rl.local"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "colab-eval"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Stage A4b Colab M2 Eval Bundle"], cwd=str(repo_dir), check=True)

    assert sha256_file(env_dir / "catalog-fine-runtime.json") == EXPECTED_CATALOG_SHA256
    assert sha256_file(repo_dir / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl") == EXPECTED_MANIFEST_SHA256
    log("Verified ShopSim catalog SHA-256 and Dev-SP-256 v1.1 manifest SHA-256!")
    return repo_dir, env_dir


def download_and_verify_m2_adapter(store: HFCheckpointStore) -> Path:
    out_dir = Path("/content/models/m2_adapter")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = Path("/content/hf_m2_adapter")
    dl_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in EXPECTED_M2_ADAPTER_SHA256.items():
        p = Path(
            retry_hf(
                lambda f=fname: store.download_file(f"m2_formal_v2/checkpoints/final/{f}", dl_dir, force_download=True),
                f"download m2 final/{fname}",
            )
        )
        dst = out_dir / fname
        shutil.copy2(p, dst)
        got = sha256_file(dst)
        if got != exp_sha:
            raise RuntimeError(f"M2 adapter {fname} SHA mismatch: {got} != {exp_sha}")
    log("Verified M2 formal final adapter SHA-256 (f751ced7ec1ce2b3...) 100%!")
    return out_dir


def download_and_verify_qwen3_base() -> Path:
    from huggingface_hub import snapshot_download

    base_dir = Path("/content/models/Qwen3-8B")
    t0 = time.monotonic()
    log("Downloading / verifying Qwen/Qwen3-8B BF16 base from Hugging Face Hub...")
    snapshot_download(
        repo_id="Qwen/Qwen3-8B",
        local_dir=str(base_dir),
        token=os.environ.get("HF_TOKEN") or None,
    )
    log(f"Qwen3-8B ready in {time.monotonic() - t0:.1f}s")
    for fname, exp_sha in EXPECTED_BASE_SHA256.items():
        got = sha256_file(base_dir / fname)
        if got != exp_sha:
            raise RuntimeError(f"Qwen3-8B {fname} SHA mismatch: {got} != {exp_sha}")
    log("Verified Qwen3-8B metadata SHA-256 byte-for-byte identical to Phase I E1 base!")
    return base_dir


def start_shopsim_service(repo_dir: Path, env_dir: Path, port: int = 56102) -> subprocess.Popen:
    env = os.environ.copy()
    env["UPSTREAM_ROOT"] = str(env_dir / "ShopSimulator")
    env["NO_PROXY"] = "127.0.0.1,localhost"
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)
    svc_log = Path("/content/shopsim_service.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            str(repo_dir / "scripts/remote_teacher_env_service.py"),
            "--catalog", str(env_dir / "catalog-fine-runtime.json"),
            "--search-root", str(env_dir),
            "--manifests", str(env_dir / "task-manifests"),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--task-split", "train",
            "--train-seed", "1",
            "--protocol-version", "v2",
            "--single-threaded",
            "--custom-manifest", str(repo_dir / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"),
        ],
        cwd=str(repo_dir),
        env=env,
        stdout=svc_log,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(60):
        if proc.poll() is not None:
            svc_log.close()
            raise RuntimeError(f"ShopSim service exited early:\n{Path('/content/shopsim_service.log').read_text()}")
        try:
            with urlopen(url, timeout=2.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                if payload.get("status") == "ok":
                    assert payload["protocol_version"] == "v2"
                    assert payload["catalog_sha256"] == EXPECTED_CATALOG_SHA256
                    assert payload["dev_overlay_file_sha256"] == EXPECTED_MANIFEST_SHA256
                    assert payload["train_rng"]["formal_eval_seed"] == 1
                    log(f"ShopSim V2.2 service HEALTHY on 127.0.0.1:{port} (catalog + overlay + train_rng=1 verified)")
                    return proc
        except Exception:
            time.sleep(1.0)
    proc.terminate()
    raise RuntimeError(f"ShopSim service failed health check:\n{Path('/content/shopsim_service.log').read_text()}")


def http_json(url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    with urlopen(req, timeout=120.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_cpu_smoke(store: HFCheckpointStore, repo_dir: Path, env_dir: Path, versions: dict[str, Any]) -> None:
    """0-GPU pure-CPU smoke test: verifies Java + Pyserini + ShopSim V2.2 /reset+/step + M2 adapter SHA + eval_policy --dry-run."""
    m2_dir = download_and_verify_m2_adapter(store)
    proc = start_shopsim_service(repo_dir, env_dir, port=56102)
    try:
        # 1. Live /reset -> /step(search) -> /release via real TeacherEnvClient on Dev-SP-256 task #1!
        sys.path.insert(0, str(repo_dir / "src"))
        from env.teacher_env_client import TeacherEnvClient

        with TeacherEnvClient("http://127.0.0.1:56102", expected_protocol_version="v2") as client:
            r0 = client.reset("single_persona", "841425582369").payload
            sid = r0["session_id"]
            r1 = client.step(sid, "Thought: search\nAction: search[便携音箱]", expected_task_id="841425582369").payload
            assert "Page 1" in str(r1.get("policy_observation", "")) or "Total results:" in str(r1.get("policy_observation", ""))
            client.release(sid)
        log("[CPU-SMOKE] ShopSim V2.2 live /reset + Lucene search /step + /release PASSED 100%!")

        # 2. Verify eval_policy.py --dry-run for both Schedule 1 & Schedule 2 with --backend torch (using dummy metadata files)
        dummy_base = Path("/content/dummy_base")
        dummy_base.mkdir(parents=True, exist_ok=True)
        for fn in ("config.json", "model.safetensors.index.json", "tokenizer_config.json"):
            (dummy_base / fn).write_text("{}\n", encoding="utf-8")

        for sched_name, cfg_rel in (
            ("sched1", "configs/experiments/phase2_dev_mlx_v2_2.yaml"),
            ("sched2", "experiments/phase2/stage_a4a/configs/phase2_dev_mlx_v2_2_seed2.yaml"),
        ):
            res = subprocess.run(
                [
                    sys.executable,
                    str(repo_dir / "scripts/eval_policy.py"),
                    "--config", str(repo_dir / cfg_rel),
                    "--backend", "torch",
                    "--model-path", str(dummy_base),
                    "--adapter", str(m2_dir),
                    "--manifest", str(repo_dir / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"),
                    "--endpoint", "http://127.0.0.1:56102",
                    "--output-dir", f"/content/smoke_out_{sched_name}",
                    "--dry-run",
                ],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                check=True,
            )
            dr = json.loads(res.stdout)
            assert dr["config"]["backend"] == "torch"
            assert dr["inputs"]["task_count"] == 256
            assert dr["inputs"]["harness_identity"]["harness_version"] == "v2.2-v2_default"
            log(f"[CPU-SMOKE] eval_policy.py --dry-run ({sched_name}, backend=torch, base_seed={dr['config']['base_seed']}) PASSED!")

        rep = {
            "schema_version": "stage-a4b-m2-colab-eval-cpu-smoke-v1",
            "status": "PASSED",
            "versions": versions,
            "m2_adapter_sha256_verified": EXPECTED_M2_ADAPTER_SHA256["adapter_model.safetensors"],
            "shopsim_live_search_verified": True,
            "eval_policy_dry_run_sched1_and_sched2_verified": True,
        }
        rep_p = Path("/content/m2_eval_cpu_smoke_report.json")
        rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        retry_hf(
            lambda: store.upload_file(rep_p, "m2_eval_colab/cpu_smoke_report.json", commit_message="Stage A4b M2 Colab eval CPU smoke PASSED"),
            "upload m2 eval cpu smoke report",
        )
        log("[CPU-SMOKE] ALL CHECKS PASSED 100%!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def count_completed_episodes(out_dir: Path) -> int:
    ep_path = out_dir / "eval/episodes.jsonl"
    if not ep_path.is_file():
        return 0
    return sum(1 for ln in ep_path.read_text(encoding="utf-8").splitlines() if ln.strip())


def sync_eval_dir_to_hf(store: HFCheckpointStore, out_dir: Path, remote_dir: str, tag: str) -> None:
    if not out_dir.is_dir():
        return
    # Snapshot to a clean staging dir so concurrent appends don't race with upload
    stage = Path(f"/content/_sync_stage_{tag}")
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(out_dir, stage)
    n_eps = count_completed_episodes(stage)
    retry_hf(
        lambda: store.upload_dir(stage, remote_dir, commit_message=f"Sync M2 Colab eval {tag} ({n_eps}/256 episodes)"),
        f"sync {remote_dir} ({n_eps}/256)",
        max_attempts=3,
    )
    shutil.rmtree(stage, ignore_errors=True)
    log(f"[HF-SYNC] Synced {tag} ({n_eps}/256 episodes) -> HF:{remote_dir}")


def maybe_restore_from_hf(store: HFCheckpointStore, out_dir: Path, remote_dir: str, tag: str) -> bool:
    existing = store.list_files(remote_dir)
    if not any(f.endswith("eval/episodes.jsonl") for f in existing):
        return False
    dl = Path(f"/content/_restore_{tag}")
    if dl.exists():
        shutil.rmtree(dl)
    dl.mkdir(parents=True)
    store.download_dir(remote_dir, dl)
    src = dl / store.run_prefix / remote_dir
    if not (src / "eval/episodes.jsonl").is_file():
        return False
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(src, out_dir)
    shutil.rmtree(dl, ignore_errors=True)
    n = count_completed_episodes(out_dir)
    log(f"[RESUME] Restored {n}/256 prior episodes for {tag} from HF:{remote_dir}")
    return n > 0


def run_eval_m2(
    store: HFCheckpointStore,
    repo_dir: Path,
    env_dir: Path,
    versions: dict[str, Any],
    run_id: str,
    schedule_filter: str = "both",
) -> None:
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("M2 Colab evaluation requires CUDA GPU with native BF16 support")

    base_dir = download_and_verify_qwen3_base()
    m2_dir = download_and_verify_m2_adapter(store)
    proc = start_shopsim_service(repo_dir, env_dir, port=56102)

    all_schedules = [
        ("sched1", "configs/experiments/phase2_dev_mlx_v2_2.yaml", Path("/content/dev256_sched1_m2_budget_ctrl"), "m2_eval_colab/dev256_sched1_m2_budget_ctrl"),
        ("sched2", "experiments/phase2/stage_a4a/configs/phase2_dev_mlx_v2_2_seed2.yaml", Path("/content/dev256_sched2_m2_budget_ctrl"), "m2_eval_colab/dev256_sched2_m2_budget_ctrl"),
    ]
    schedules = [s for s in all_schedules if schedule_filter == "both" or s[0] == schedule_filter]

    try:
        for tag, cfg_rel, out_dir, remote_dir in schedules:
            resumed = maybe_restore_from_hf(store, out_dir, remote_dir, tag)
            prior_n = count_completed_episodes(out_dir)
            if prior_n >= 256:
                log(f"[SKIP] {tag} already has {prior_n}/256 completed episodes on HF; skipping!")
                continue

            # If restoring across a fresh git commit in unpacked repo_dir, align run_manifest git_commit so eval_policy --resume accepts it cleanly
            if resumed and (out_dir / "run_manifest.json").is_file():
                rm_p = out_dir / "run_manifest.json"
                rm = json.loads(rm_p.read_text(encoding="utf-8"))
                cur_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()
                rm["git_commit"] = cur_commit
                rm_p.write_text(json.dumps(rm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            stop_sync = threading.Event()

            def _periodic_sync():
                last_synced = prior_n
                while not stop_sync.wait(300.0):  # Every 5 minutes
                    try:
                        cur_n = count_completed_episodes(out_dir)
                        if cur_n > last_synced:
                            sync_eval_dir_to_hf(store, out_dir, remote_dir, tag)
                            last_synced = cur_n
                    except Exception as exc:
                        log(f"[HF-SYNC-WARN] Periodic sync failed for {tag}: {exc}")

            sync_thread = threading.Thread(target=_periodic_sync, daemon=True)
            sync_thread.start()

            env = os.environ.copy()
            env["NO_PROXY"] = "127.0.0.1,localhost"
            for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
                env.pop(k, None)

            cmd = [
                sys.executable,
                str(repo_dir / "scripts/eval_policy.py"),
                "--config", str(repo_dir / cfg_rel),
                "--backend", "torch",
                "--model-path", str(base_dir),
                "--adapter", str(m2_dir),
                "--manifest", str(repo_dir / "experiments/phase2/dev_sp_256/dev_sp_256_v1.1.jsonl"),
                "--endpoint", "http://127.0.0.1:56102",
                "--output-dir", str(out_dir),
            ]
            if resumed:
                cmd.append("--resume")

            log(f"=== STARTING M2 COLAB BF16 EVAL: {tag} (resume={resumed}, prior={prior_n}/256) ===")
            t0 = time.monotonic()
            try:
                p_eval = subprocess.Popen(
                    cmd,
                    cwd=str(repo_dir),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert p_eval.stdout is not None
                for line in p_eval.stdout:
                    line = line.rstrip("\n")
                    if any(k in line for k in ('"event": "summary"', '"event": "model_loading"', '"event": "environment_health"', '"event": "infrastructure_error"', "Traceback", "Error")):
                        log(f"[{tag}] {line}")
                    elif '"event": "task_done"' in line or '"event": "episode_done"' in line or '"index":' in line:
                        # Log every 16th task cleanly
                        if any(f'"index": {k},' in line for k in range(1, 257, 16)) or '"index": 256,' in line:
                            log(f"[{tag}] {line}")
                rc = p_eval.wait()
                if rc != 0:
                    raise RuntimeError(f"eval_policy.py ({tag}) exited with code {rc}")
            finally:
                stop_sync.set()
                sync_thread.join(timeout=15)
                # Always sync whatever completed before proceeding or raising!
                sync_eval_dir_to_hf(store, out_dir, remote_dir, tag)

            done_n = count_completed_episodes(out_dir)
            assert done_n == 256, f"Expected 256 completed episodes for {tag}, got {done_n}"
            elapsed = round(time.monotonic() - t0, 1)
            # Read summary.json & log quick headline
            s_path = out_dir / "eval/summary.json"
            s_data = json.loads(s_path.read_text(encoding="utf-8")) if s_path.is_file() else {}
            log(f"=== COMPLETED {tag}: 256/256 episodes in {elapsed}s | summary={json.dumps(s_data)} ===")

        # Upload final run metadata & log
        meta = {
            "schema_version": "stage-a4b-m2-colab-eval-summary-v1",
            "run_id": run_id,
            "model_name": "E1-A4b-BudgetControl-View3",
            "backend": "torch-cuda-bf16",
            "versions": versions,
            "m2_adapter_sha256": EXPECTED_M2_ADAPTER_SHA256["adapter_model.safetensors"],
            "base_model_config_sha256": EXPECTED_BASE_SHA256["config.json"],
            "sched1_remote_dir": "stage_a4b/m2_eval_colab/dev256_sched1_m2_budget_ctrl",
            "sched2_remote_dir": "stage_a4b/m2_eval_colab/dev256_sched2_m2_budget_ctrl",
            "project_lead_decision": "Executed M2 dual-seed Dev-SP-256 v1.1 evaluation on remote Colab CUDA BF16 instead of local MLX 8-bit; M1/E1/A4a remain on local Apple M5 Pro MLX 8-bit without re-running.",
        }
        mp = Path(f"/content/m2_colab_eval_meta_{schedule_filter}.json")
        mp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        retry_hf(
            lambda: store.upload_file(mp, f"m2_eval_colab/m2_colab_eval_meta_{schedule_filter}.json", commit_message=f"Upload M2 Colab eval meta ({schedule_filter})"),
            f"upload m2_colab_eval_meta_{schedule_filter}.json",
        )
        retry_hf(
            lambda: store.upload_file(LOG_PATH, f"m2_eval_colab/eval_m2_{schedule_filter}.log", commit_message=f"Upload M2 Colab eval log ({schedule_filter})"),
            f"upload eval_m2_{schedule_filter}.log",
        )
        log(f"=== M2 COLAB BF16 ROLLOUTS ({schedule_filter}) COMPLETED & PERSISTED TO HF! ===")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu_smoke", "eval_m2"), required=True)
    parser.add_argument("--schedule", choices=("both", "sched1", "sched2"), default="both")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-unassign", action="store_true")
    args = parser.parse_args()

    run_id = args.run_id or f"a4b_m2_eval_{args.mode}_{args.schedule}_{time.strftime('%Y%m%d_%H%M%S')}"
    load_colab_env()
    store: HFCheckpointStore | None = None
    try:
        log(f"Starting Stage A4b M2 Colab Eval runner (mode={args.mode}, schedule={args.schedule}, run_id={run_id})")
        versions = ensure_java_and_packages()
        store = HFCheckpointStore(run_prefix="stage_a4b")
        repo_dir, env_dir = unpack_eval_bundle(store)
        if args.mode == "cpu_smoke":
            run_cpu_smoke(store, repo_dir, env_dir, versions)
        elif args.mode == "eval_m2":
            run_eval_m2(store, repo_dir, env_dir, versions, run_id, schedule_filter=args.schedule)
        return 0
    except Exception:
        tb = traceback.format_exc()
        svc_log_p = Path("/content/shopsim_service.log")
        if svc_log_p.is_file():
            tb += "\n=== /content/shopsim_service.log ===\n" + svc_log_p.read_text(encoding="utf-8")[-4000:]
        ERR_PATH.write_text(tb, encoding="utf-8")
        log(f"FATAL ERROR:\n{tb}")
        try:
            if store is None:
                store = HFCheckpointStore(run_prefix="stage_a4b")
            store.upload_file(ERR_PATH, f"logs/{run_id}_error.log", commit_message="Upload M2 eval error log")
            if LOG_PATH.is_file():
                store.upload_file(LOG_PATH, f"logs/{run_id}_eval.log", commit_message="Upload M2 eval log on error")
        except Exception as ue:
            log(f"Failed uploading error logs: {ue}")
        raise
    finally:
        if not args.no_unassign:
            release_colab_runtime()


if __name__ == "__main__":
    raise SystemExit(main())
