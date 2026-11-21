import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SULAB = ROOT / "scripts" / "sulab"


@pytest.mark.parametrize("script", sorted(p.name for p in SULAB.glob("*.sh")))
def test_sulab_scripts_parse(script):
    subprocess.run(["bash", "-n", str(SULAB / script)], check=True)


@pytest.mark.parametrize("ps_rc,ps_out,inspect_rc,inspect_out,expected", [
    (1, "", 0, "", None),                            # docker ps 失败 → 不能当作空闲
    (0, "", 0, "", "0"),                             # 没有容器
    (0, "abc\n", 0, '[{"Capabilities":[["gpu"]]}]', "1"),
    (0, "abc\n", 0, "null", "0"),                    # 有容器但不申请 GPU
    (0, "abc\n", 1, "", None),                       # docker inspect 失败
])
def test_gpu_containers_treats_docker_failure_as_busy(tmp_path, ps_rc, ps_out, inspect_rc, inspect_out, expected):
    fake = tmp_path / "docker"
    fake.write_text(f"""#!/bin/bash
case $1 in ps) printf '{ps_out}'; exit {ps_rc};; inspect) printf '%s\\n' '{inspect_out}'; exit {inspect_rc};; esac
""")
    fake.chmod(0o755)
    result = subprocess.run(["bash", "-c", f"source {SULAB / 'shoprl_env.sh'}; gpu_containers"],
                            capture_output=True, text=True,
                            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"})
    if expected is None:
        assert result.returncode != 0
    else:
        assert result.returncode == 0 and result.stdout.strip() == expected


def test_restore_sigint_overrides_inherited_ignore():
    code = ("import sys,time; sys.path.insert(0, %r); sys.path.insert(0, %r)\n"
            "from eval_policy import restore_sigint\nrestore_sigint()\nprint('ready', flush=True)\n"
            "try:\n    time.sleep(30)\nexcept KeyboardInterrupt:\n    print('interrupted', flush=True)\n"
            % (str(ROOT / "scripts"), str(ROOT / "src")))
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))
    assert proc.stdout.readline().strip() == "ready"
    proc.send_signal(signal.SIGINT)
    out, _ = proc.communicate(timeout=20)
    assert "interrupted" in out
