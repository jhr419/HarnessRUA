"""Select a renderer before importing any simulator bindings."""

import ctypes.util
import os
import subprocess
import sys
import warnings


def configure_mujoco_platform(worker_rank: int = 0, num_gpus: int | None = None) -> str:
    if worker_rank < 0 or (num_gpus is not None and num_gpus < 0):
        raise ValueError("worker_rank and num_gpus must be non-negative")
    if sys.platform == "darwin":
        if os.environ.get("MUJOCO_GL") in {"egl", "osmesa"}:
            os.environ.pop("MUJOCO_GL")
            warnings.warn("Using native macOS CGL rendering", stacklevel=2)
        return "cgl"
    if sys.platform.startswith("linux"):
        if num_gpus is None:
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=False,
                )
                num_gpus = len(result.stdout.strip().splitlines()) if result.returncode == 0 else 0
            except (OSError, subprocess.TimeoutExpired):
                num_gpus = 0
        if "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = (
                "egl" if num_gpus and ctypes.util.find_library("EGL") else "osmesa"
            )
        if os.environ["MUJOCO_GL"] == "egl" and num_gpus:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(worker_rank % num_gpus)
        else:
            os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
        return os.environ["MUJOCO_GL"]
    return os.environ.get("MUJOCO_GL", "glfw")
