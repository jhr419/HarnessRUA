"""Translate the external loopback protocol to the existing V2 debug contracts."""

from __future__ import annotations

import json
import select
import subprocess
from http.client import HTTPConnection
from http.client import HTTPException as TransportError
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException
from pydantic import Field

from .harness_locator import terminate
from .job_manager import Options
from .manifest import normalize_manifest
from .protocol import CameraFramePacket, LiveSessionSnapshot
from .provider_hub import clean
from .step_gate import GateConflict
from .target_base import BaseDebugTarget, TargetGuardError


class Attach(Options):
    mode: Literal["demo", "harness"]
    env: Literal["mujoco_stub", "libero"] = "mujoco_stub"
    benchmark: str = Field(default="libero_spatial", pattern=r"^[a-zA-Z0-9_-]+$")
    task_id: int = Field(default=0, ge=0)
    seed: int = Field(default=0, ge=0)
    episode_idx: int = 0
    save_video: bool = False


class IpcHarnessLiveTarget(BaseDebugTarget):
    """Harness owns its gate; no second LiveSession worker should wrap it."""

    def __init__(self, req, hub, repo):
        if not hub.harness:
            raise HTTPException(503, "未连接 Harness")
        if req.episode_idx:
            raise HTTPException(422, "当前 Harness 断点接口只支持初态 0")
        profile = req.profile(hub)
        if req.env == "libero" and profile.llm_backend == "scripted":
            raise HTTPException(422, "LIBERO 需要真实模型")
        self.key = profile.api_key
        self.repo = repo
        self.env = req.env
        self.output = hub.harness.output / ("debug_" + uuid4().hex[:10])
        self.timeout = profile.timeout_s + 15
        args = [
            "--live-debug-ipc",
            "--ipc-port",
            "0",
            "--env",
            req.env,
            "--task-id",
            str(req.task_id),
            "--seed",
            str(req.seed),
            "--output-dir",
            str(self.output),
            *profile.flags(),
        ]
        if req.env == "libero":
            args += ["--benchmark", req.benchmark]
        for k, v in req.strategy().items():
            flag = k.removesuffix("_enabled").replace("_", "-")
            if isinstance(v, bool):
                if v or k != "save_video":
                    args.append(("--" if v else "--no-") + flag)
            else:
                args += ["--" + flag, str(v)]
        self.proc = hub.harness.spawn(
            args,
            profile.environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        try:
            if not select.select([self.proc.stdout], [], [], 45)[0]:
                raise ValueError()
            line = self.proc.stdout.readline()
            if not line.startswith(b"HARNESS_RUA_LIVE_IPC_READY "):
                raise ValueError()
            ready = json.loads(line.split(b" ", 1)[1])
            if ready["host"] != "127.0.0.1":
                raise ValueError()
            self.port = int(ready["port"])
            self.refresh()
            self.repo.register(self.output)
        except (ValueError, OSError, KeyError, TypeError, TransportError):
            terminate(self.proc)
            raise HTTPException(
                502, "断点启动失败，请检查任务、模型及 Harness 环境"
            ) from None

    def request(self, path, body=None, timeout=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=timeout or self.timeout)
        try:
            conn.request(
                "GET" if body is None else "POST",
                "/" + path,
                None if body is None else json.dumps(body),
            )
            r = conn.getresponse()
            data = json.loads(r.read())
            if r.status >= 400:
                raise GateConflict(clean(data.get("error", "IPC 请求被拒绝"), self.key))
            return data if path.startswith("camera/") else clean(data, self.key)
        except GateConflict:
            raise
        except (TransportError, OSError, ValueError):
            raise GateConflict("仿真进程连接中断，请重新挂载") from None
        finally:
            conn.close()

    def refresh(self):
        raw = self.request("manifest")
        for e in raw["exceptions"]:
            e["tier_id"] = e["level"]
        for s in raw["states"]:
            s["transitions"] = s.get("next_states", [])
        raw["cameras"] = [{"camera_id": c, "has_depth": True} for c in raw["cameras"]]
        self.manifest = normalize_manifest(raw, raw["episode_uid"], [], [], [])
        self.bundle = Path(raw["bundle_path"])

    def get_manifest(self):
        return self.manifest

    def get_camera_frame(self, camera_id):
        if camera_id not in [c.camera_id for c in self.manifest.cameras]:
            raise KeyError(camera_id)
        raw = self.request("camera/" + camera_id)
        for o in raw["overlays"]:
            o["camera_id"] = camera_id
            b = o["bbox"]
            if isinstance(b, dict):
                o["bbox"] = [b[k] for k in ("u1", "v1", "u2", "v2")]
        raw["rgb_jpeg_b64"] = raw.pop("rgb_jpeg_base64")
        raw["depth_u16_zlib_b64"] = raw.pop("depth_mm_zlib_base64")
        return CameraFramePacket(**raw)

    def get_snapshot(self):
        raw = self.request("snapshot")
        events = raw["recent_events"]
        for e in events:
            e["video_frame_idx"] = max(0, e.get("video_frame_idx", -1))
        mode = raw["gate_state"]
        return LiveSessionSnapshot(
            session_id=raw["episode_uid"],
            state_id=raw["state_id"],
            status={"paused": "paused", "estop": "estopped", "finished": "stopped"}.get(
                mode, "running"
            ),
            estop=mode == "estop",
            events=events,
            world=raw["world_state"],
            event_index=events[-1]["event_index"] if events else 0,
            gate={
                "mode": mode.upper(),
                "waiting": mode == "paused",
                "manual_active": False,
                "boundary": {"kind": raw["breakpoint"], "state_id": raw["state_id"]},
            },
            allowed_tools=raw["allowed_tools"],
        )

    def invoke_tool(self, name, arguments, *, bypass_state_guard=False):
        result = self.request(
            "invoke",
            {
                "name": name,
                "arguments": arguments,
                "bypass_state_guard": bypass_state_guard,
            },
        )
        if result.get("error") == "EXC_UNAUTHORIZED_TOOL":
            raise TargetGuardError("当前状态未授权")
        return result

    def run(self, gate, stop_event):
        self.control("run")
        stop_event.wait()
        self.close()

    @property
    def target(self):
        return self

    def snapshot(self):
        return self.get_snapshot()

    def invoke(self, name, arguments, bypass_state_guard):
        return self.invoke_tool(name, arguments, bypass_state_guard=bypass_state_guard)

    def index(self):
        if (
            self.bundle.resolve().is_relative_to(self.output)
            and (self.bundle / "summary.json").exists()
        ):
            self.repo.add_bundle(self.bundle)

    def control(self, command):
        self.request("control", {"action": command})
        if command == "reset":
            self.index()
            self.refresh()
        return self.snapshot()

    def close(self):
        if self.proc.poll() is None:
            try:
                self.request("shutdown", {}, timeout=3)
                self.proc.wait(timeout=5)
            except (GateConflict, subprocess.TimeoutExpired):
                terminate(self.proc)
        self.index()
