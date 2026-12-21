"""Supervise both dev processes and their children on macOS and Linux."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
port = sys.argv[1]
children = []
stopping = False


def stop(signum, frame):
    global stopping
    stopping = True


signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
exit_code = 0
try:
    children.append(
        subprocess.Popen(
            [sys.executable, "-m", "harness_rua_workbench.cli", *sys.argv[2:]],
            cwd=Path.cwd(),
            start_new_session=True,
        )
    )
    children.append(
        subprocess.Popen(
            [
                "npm",
                "--prefix",
                str(root / "frontend"),
                "run",
                "dev",
                "--",
                "--port",
                "5173",
                "--strictPort",
            ],
            cwd=root,
            env={**os.environ, "BACKEND_PORT": port},
            start_new_session=True,
        )
    )
    while not stopping:
        ended = next((child for child in children if child.poll() is not None), None)
        if ended:
            exit_code = ended.returncode or 0
            break
        time.sleep(0.2)
finally:
    for child in children:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for child in children:
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
sys.exit(exit_code if exit_code >= 0 else 128 - exit_code)
