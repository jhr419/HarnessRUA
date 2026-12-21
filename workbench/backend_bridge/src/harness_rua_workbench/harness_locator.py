"""Only this boundary knows how to launch the external Harness interpreter."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException

from harness_rua_workbench.settings import setting


@dataclass(frozen=True)
class Harness:
    root: Path
    python: str
    output: Path

    def spawn(self, args, env=None, **kwargs):
        child = os.environ.copy()
        for k in (
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "PYTHONHOME",
            "VIRTUAL_ENV",
            "MODEL_NAME",
            "HARNESS_RUA_REASONING_EFFORT",
            "HARNESS_RUA_LLM_CLI_CMD",
            "HARNESS_RUA_LLM_CLI_BIN",
            "HARNESS_RUA_LLM_CLI_EXTRA_ARGS",
        ):
            child.pop(k, None)
            if k.startswith("HARNESS_RUA_"):
                child.pop(k.removeprefix("HARNESS_"), None)
        child.update(
            PYTHONPATH=os.pathsep.join(
                str(self.root / p) for p in ("src", "vendor/LIBERO")
            ),
            PYTHONUNBUFFERED="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        if (self.root / ".libero/config.yaml").exists():
            child["LIBERO_CONFIG_PATH"] = str(self.root / ".libero")
        child.update(env or {})
        try:
            return subprocess.Popen(
                [self.python, "-m", "harness_rua.cli", *args],
                cwd=self.root,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=child,
                **kwargs,
            )
        except OSError:
            raise HTTPException(503, "无法启动 Harness Python") from None

    def query(self, args, env=None, timeout=10):
        proc = self.spawn(args, env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            out, _ = proc.communicate(timeout=timeout)
            data = json.loads(out)
            if isinstance(data, dict):
                return data
        except subprocess.TimeoutExpired:
            terminate(proc)
        except ValueError:
            pass
        raise HTTPException(502, "Harness 没有及时返回有效 JSON，请检查环境或超时设置")


def terminate(proc):
    if proc.poll() is not None:
        return
    # Let the Harness parent reap its spawn workers and independent CLI sessions first.
    groups = {proc.pid}
    # CLI clients may run in sessions outside the worker group. Capture descendants
    # before terminating the parent, including when a stalled worker cannot cooperate.
    try:
        rows = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid=,pgid="], text=True, timeout=1
        )
        tree = [tuple(map(int, line.split())) for line in rows.splitlines()]
        pids = {proc.pid}
        while children := ({pid for pid, parent, _ in tree if parent in pids} - pids):
            pids.update(children)
        groups.update(g for pid, _, g in tree if pid in pids and g in pids)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    for group in groups:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait(timeout=3)


def locate(directory=None, python=None, output=None):
    explicit = directory or setting("HARNESS_DIR")
    roots = (
        [Path(explicit)]
        if explicit
        else [
            p / "harness"
            for p in (*Path(__file__).parents, Path.cwd(), *Path.cwd().parents)
        ]
    )
    for base in roots:
        root = base.expanduser().resolve()
        if not (root / "src/harness_rua/cli.py").is_file():
            continue
        options = (
            [python]
            if python
            else [
                root / ".venv-libero/bin/python",
                root / ".venv/bin/python",
                "python3",
            ]
        )
        for exe in options:
            path = shutil.which(str(Path(exe).expanduser()))
            if path:
                return Harness(
                    root,
                    str(Path(path).absolute()),
                    Path(output or root / "outputs").expanduser().resolve(),
                )
    return None
