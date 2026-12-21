"""Deterministic synthetic pick/place target and portable sample bundle producer."""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from threading import Event, RLock
from typing import Literal
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field

from .protocol import (
    CameraFramePacket,
    DetectionOverlay,
    LiveSessionSnapshot,
    SyncedEventRecord,
    WorkbenchManifest,
    encode_depth_m_to_u16_zlib_b64,
)
from .step_gate import GateClosed, StepGate
from .target_base import BaseDebugTarget, TargetGuardError


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class DetectArgs(Arguments):
    camera_id: str = "agentview"
    label: str = "block"


class ProjectArgs(Arguments):
    camera_id: str = "agentview"
    pixel: list[float] = Field(
        default_factory=lambda: [160, 120], min_length=2, max_length=2
    )


class PlanArgs(Arguments):
    target_xyz: list[float] = Field(min_length=3, max_length=3)


class ExecuteArgs(Arguments):
    plan_id: str


class GripperArgs(Arguments):
    command: Literal["open", "close"]


class VerifyArgs(Arguments):
    predicate: Literal["held", "done"] = "done"


class DeltaArgs(Arguments):
    delta_xyz: list[float] = Field(min_length=3, max_length=3)


class ViewArgs(Arguments):
    camera_id: str


TOOL_ARGUMENTS = {
    "perc_detect_target": DetectArgs,
    "perc_project_3d": ProjectArgs,
    "plan_motion": PlanArgs,
    "exec_motion": ExecuteArgs,
    "exec_gripper": GripperArgs,
    "verify_physical_state": VerifyArgs,
    "recov_move_delta": DeltaArgs,
    "recov_adjust_view": ViewArgs,
    "recov_reset_safe": Arguments,
}
CAMERAS = ("agentview", "robot0_eye_in_hand")
STATE_TOOLS = {
    "INIT": ["perc_detect_target"],
    "PERCEIVE": ["perc_detect_target", "perc_project_3d"],
    "PLAN": ["plan_motion"],
    "EXECUTE": ["exec_motion", "exec_gripper", "verify_physical_state"],
    "LLM_RECOVERY": list(TOOL_ARGUMENTS),
    "DONE": [],
    "SAFE_STOP": [],
}


def render_scene(
    world: dict, camera_id: str, width=320, height=240
) -> tuple[Image.Image, np.ndarray]:
    image = Image.new("RGB", (width, height), (23, 31, 43))
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (12, 30, width - 12, height - 12), fill=(48, 64, 77), outline=(96, 130, 148)
    )
    x, y, _ = world.get("tcp_xyz", [0.3, 0, 0.2])
    u = int(width * (0.22 + x * 0.8))
    v = int(height * (0.55 + y * 0.5))
    if camera_id == CAMERAS[1]:
        u = width - u
    draw.rectangle((u - 16, v - 16, u + 16, v + 16), fill=(231, 158, 57))
    draw.line((width // 2, 35, u, v - 20), fill=(88, 201, 208), width=7)
    draw.text((18, 12), camera_id, fill=(224, 237, 245))
    yy, xx = np.mgrid[:height, :width]
    depth = (0.65 + xx / width * 0.2 + yy / height * 0.15).astype(np.float32)
    depth[max(0, v - 16) : v + 17, max(0, u - 16) : u + 17] = 0.48
    return image, depth


class DemoPickPlaceTarget(BaseDebugTarget):
    def __init__(self, *, scenario: str = "recovery", tick_s: float = 0.02):
        if scenario not in {"recovery", "workspace_failure"}:
            raise ValueError("Unknown demo scenario")
        self.scenario, self.tick_s = scenario, tick_s
        self._lock = RLock()
        self._reset()

    def _reset(self):
        with self._lock:
            self.session_id = uuid4().hex
            self.started = time.time()
            self.state_id = "INIT"
            self.sim_time = 0.0
            self.events: list[SyncedEventRecord] = []
            self.world = {
                "tcp_xyz": [0.3, 0, 0.2],
                "objects": {
                    "block": {
                        "object_id": "block",
                        "label": "orange block",
                        "xyz": [0.4, 0, 0.1],
                        "pose_world": {"xyz": [0.4, 0, 0.1]},
                        "size_xyz": [0.04, 0.04, 0.04],
                        "status": "observed",
                    }
                },
                "task_plan": [
                    {
                        "step_id": "0",
                        "action_desc": "pick_place",
                        "target_name": "orange block",
                        "dest_name": "placement area",
                        "completed": False,
                    }
                ],
                "verified_done": False,
                "holding": False,
                "placed": False,
                "active_camera": CAMERAS[0],
                "plans": {},
            }
            self.finished = False
            self.llm_images: dict[str, Image.Image] = {}
            self.recorded_frames: list[dict] = []
            self._capture()

    def _capture(self):
        self.recorded_frames.append(
            {
                "simulation_time": self.sim_time,
                "wall_clock_elapsed_s": max(0, time.time() - self.started),
                "state_id": self.state_id,
                "world": deepcopy(self.world),
            }
        )

    def get_manifest(self):
        return WorkbenchManifest.model_validate(
            {
                "episode_uid": self.session_id,
                "states": [
                    {
                        "state_id": state,
                        "allowed_tools": names,
                        "is_recovery": state == "LLM_RECOVERY",
                        "is_checkpoint": state in {"PERCEIVE", "PLAN"},
                        "is_terminal": state in {"DONE", "SAFE_STOP"},
                        "transitions": {
                            "INIT": ["PERCEIVE"],
                            "PERCEIVE": ["PLAN"],
                            "PLAN": ["EXECUTE", "LLM_RECOVERY", "SAFE_STOP"],
                            "LLM_RECOVERY": ["PLAN", "EXECUTE"],
                            "EXECUTE": ["DONE"],
                        }.get(state, []),
                    }
                    for state, names in STATE_TOOLS.items()
                ],
                "exceptions": [
                    {"tier_id": tier}
                    for tier in ("L1_RETRY", "LLM_RECOVERY", "SAFE_STOP")
                ],
                "tools": [
                    {
                        "name": name,
                        "description": f"Synthetic demo: {name}",
                        "parameters": model.model_json_schema(),
                    }
                    for name, model in TOOL_ARGUMENTS.items()
                ],
                "cameras": [
                    {
                        "camera_id": camera,
                        "width": 320,
                        "height": 240,
                        "has_depth": True,
                    }
                    for camera in CAMERAS
                ],
            }
        )

    def _event(self, kind, **fields):
        with self._lock:
            elapsed = time.time() - self.started
            self.events.append(
                SyncedEventRecord(
                    event_index=len(self.events),
                    type=kind,
                    wall_clock_s=max(0, elapsed),
                    sim_time_s=self.sim_time,
                    video_frame_idx=round(self.sim_time * 20),
                    timestamp=time.time(),
                    **deepcopy(fields),
                )
            )

    def get_snapshot(self):
        with self._lock:
            return LiveSessionSnapshot(
                session_id=self.session_id,
                status="stopped" if self.finished else "paused",
                state_id=self.state_id,
                event_index=max(0, len(self.events) - 1),
                world=self.world,
                events=self.events,
            ).model_copy(deep=True)

    def get_camera_frame(self, camera_id):
        if camera_id not in CAMERAS:
            raise KeyError(camera_id)
        world = self.get_snapshot().world
        image, depth = render_scene(world, camera_id)
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=85)
        return CameraFramePacket(
            camera_id=camera_id,
            width=320,
            height=240,
            rgb_jpeg_b64=base64.b64encode(output.getvalue()).decode(),
            depth_u16_zlib_b64=encode_depth_m_to_u16_zlib_b64(depth),
            K=[[280, 0, 160], [0, 280, 120], [0, 0, 1]],
            cam_to_world=np.eye(4).tolist(),
            timestamp=time.time(),
            overlays=[
                DetectionOverlay(
                    camera_id=camera_id,
                    label="block",
                    bbox_1000=[400, 400, 600, 650],
                    world_xyz=world["objects"]["block"]["xyz"],
                    size_mm=[40, 40, 40],
                    in_workspace=True,
                )
            ],
        )

    @staticmethod
    def _in_workspace(xyz):
        return all(
            lo <= value <= hi
            for value, lo, hi in zip(xyz, [0, -0.4, 0.02], [0.7, 0.4, 0.6])
        )

    def invoke_tool(self, name, arguments, *, bypass_state_guard=False):
        if name not in TOOL_ARGUMENTS:
            raise KeyError(name)
        args = TOOL_ARGUMENTS[name].model_validate(arguments).model_dump()
        if "camera_id" in args and args["camera_id"] not in CAMERAS:
            raise KeyError(args["camera_id"])
        with self._lock:
            if not bypass_state_guard and name not in STATE_TOOLS[self.state_id]:
                raise TargetGuardError(f"Tool {name} is not allowed in {self.state_id}")
            self._event(
                "ToolCallEvent",
                state_id=self.state_id,
                call={"name": name, "arguments": args},
            )
            result = self._apply(name, args)
            self._event(
                "ToolEvent",
                state_id=self.state_id,
                call={"name": name, "arguments": args},
                result=result,
            )
            return result

    def _apply(self, name, args):
        if name == "perc_detect_target":
            return {
                "ok": True,
                "camera_id": args["camera_id"],
                "bbox_1000": [400, 400, 600, 650],
            }
        if name == "perc_project_3d":
            return {
                "ok": True,
                "world_xyz": [0.4, 0, 0.1],
                "size_mm": [40, 40, 40],
                "in_workspace": True,
            }
        if name == "plan_motion":
            if not self._in_workspace(args["target_xyz"]):
                return {"ok": False, "error": "EXC_OUT_OF_WORKSPACE"}
            plan_id = f"plan_{len(self.world['plans']) + 1}"
            self.world["plans"][plan_id] = args["target_xyz"]
            return {"ok": True, "plan_id": plan_id}
        if name == "exec_motion":
            target = self.world["plans"].get(args["plan_id"])
            if target is None:
                return {"ok": False, "error": "UNKNOWN_PLAN"}
            if not self._in_workspace(target):
                return {"ok": False, "error": "EXC_OUT_OF_WORKSPACE"}
            self.world["tcp_xyz"] = list(target)
            self.world["placed"] = bool(self.world["holding"])
        elif name == "exec_gripper":
            self.world["holding"] = args["command"] == "close"
        elif name == "verify_physical_state":
            if args["predicate"] == "done":
                self.world["verified_done"] = bool(self.world["placed"])
                self.world["task_plan"][0]["completed"] = bool(self.world["placed"])
            return {
                "ok": True,
                "satisfied": self.world["holding"]
                if args["predicate"] == "held"
                else self.world["placed"],
            }
        elif name == "recov_move_delta":
            target = [x + d for x, d in zip(self.world["tcp_xyz"], args["delta_xyz"])]
            if max(abs(d) for d in args["delta_xyz"]) > 0.1 or not self._in_workspace(
                target
            ):
                return {"ok": False, "error": "EXC_OUT_OF_WORKSPACE"}
            self.world["tcp_xyz"] = target
        elif name == "recov_adjust_view":
            self.world["active_camera"] = args["camera_id"]
        elif name == "recov_reset_safe":
            self.world.update(tcp_xyz=[0.3, 0, 0.2], holding=False)
        return {"ok": True}

    def run(self, gate: StepGate, stop_event: Event):
        self._reset()
        self._event(
            "EpisodeStartEvent",
            job_id=f"demo_{self.scenario}",
            config={
                "benchmark": "synthetic_demo",
                "model": "scripted",
                "llm_backend": "scripted",
                "instruction": "Move the orange block to the placement area",
            },
        )

        def state(name):
            gate.checkpoint("StateEnter", state_id=name)
            if stop_event.is_set():
                return False
            with self._lock:
                self.state_id = name
                self._event(
                    "StateEnterEvent", state_id=name, snapshot=self.world.copy()
                )
            return True

        def tool(name, args):
            gate.checkpoint("PreToolUse", state_id=self.state_id, tool_name=name)
            if stop_event.is_set():
                raise GateClosed()
            result = self.invoke_tool(name, args)
            if name in {"exec_motion", "exec_gripper", "recov_move_delta"}:
                for _ in range(8):
                    gate.checkpoint("Tick", state_id=self.state_id, tool_name=name)
                    if stop_event.wait(self.tick_s):
                        raise GateClosed()
                    with self._lock:
                        self.sim_time += 0.05
                        self._capture()
            gate.checkpoint("PostToolUse", state_id=self.state_id, tool_name=name)
            return result

        def llm(purpose, response):
            with self._lock:
                call_index = sum(e.type == "LLMCallEvent" for e in self.events) + 1
                refs, urls = [], []
                for camera_index, camera in enumerate(CAMERAS):
                    ref = f"llm_frames/call_{call_index:03d}_img_{camera_index}.png"
                    self.llm_images[ref] = render_scene(self.world, camera)[0]
                    refs.append(ref)
                    image_bytes = io.BytesIO()
                    self.llm_images[ref].save(image_bytes, format="PNG")
                    urls.append(
                        "data:image/png;base64,"
                        + base64.b64encode(image_bytes.getvalue()).decode("ascii")
                    )
                world_context = deepcopy(self.world)
            self._event(
                "LLMCallEvent",
                purpose=purpose,
                messages=[
                    {"role": "system", "content": "Synthetic demo agent"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": json.dumps(world_context)},
                            {
                                "type": "text",
                                "text": "[Arm Spatial Summary]\ntcp_xyz: "
                                + str(world_context["tcp_xyz"])
                                + "\nAll positions in metres.",
                            },
                        ]
                        + (
                            [
                                {
                                    "type": "text",
                                    "text": "Recovery feedback: previous plan exceeded workspace; choose a safe target.",
                                }
                            ]
                            if purpose == "recovery"
                            else []
                        ),
                    },
                ],
                image_refs=refs,
                resolved_image_urls=urls,
                raw_response=response,
                prompt_tokens=32,
                completion_tokens=16,
                latency_ms=25,
            )

        if not state("INIT"):
            return
        llm("init_plan", {"task_plan": ["detect", "grasp", "place"]})
        if not state("PERCEIVE"):
            return
        tool("perc_detect_target", {})
        tool("perc_project_3d", {})
        if not state("PLAN"):
            return
        result = tool("plan_motion", {"target_xyz": [0.9, 0, 0.2]})
        self._event(
            "ExceptionEscalationEvent",
            from_level="L1_RETRY",
            to_level="SAFE_STOP"
            if self.scenario == "workspace_failure"
            else "LLM_RECOVERY",
            reason=result["error"],
        )
        if self.scenario == "workspace_failure":
            if not state("SAFE_STOP"):
                return
            success = False
        else:
            if not state("LLM_RECOVERY"):
                return
            llm(
                "recovery",
                {"tool_calls": [{"name": "recov_reset_safe", "arguments": {}}]},
            )
            tool("recov_reset_safe", {})
            tool("recov_adjust_view", {"camera_id": CAMERAS[1]})
            tool("recov_move_delta", {"delta_xyz": [0.02, 0, 0]})
            if not state("PLAN"):
                return
            plan = tool("plan_motion", {"target_xyz": [0.5, 0, 0.15]})
            if not state("EXECUTE"):
                return
            tool("exec_gripper", {"command": "close"})
            tool("exec_motion", {"plan_id": plan["plan_id"]})
            success = tool("verify_physical_state", {})["satisfied"]
            tool("exec_gripper", {"command": "open"})
            if not state("DONE"):
                return
        self._event(
            "EpisodeEndEvent",
            harness_done=success,
            objective_success=success,
            metrics={"recovery_triggers": int(self.scenario == "recovery")},
        )
        with self._lock:
            self.finished = True


def ensure_sample_replay_bundle(base_dir: Path) -> list[Path]:
    """Create two examples once, only in an empty library. Never touch external runs.

    Publication uses a temporary sibling folder so interrupted ffmpeg/writes cannot
    expose a half-written bundle. Missing/broken ffmpeg falls back to keyframe PNGs.
    """
    base_dir = Path(base_dir).expanduser().resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted((base_dir / "episodes").glob("*/events.jsonl"))
    if existing:
        return [path.parent for path in existing]
    if any(
        path.parent.parent.name == "episodes" for path in base_dir.rglob("events.jsonl")
    ) or any(base_dir.rglob("trajectories/*.jsonl")):
        return []
    parent = base_dir / "episodes"
    parent.mkdir(exist_ok=True)
    created = []
    for scenario in ("recovery", "workspace_failure"):
        uid = f"sample_{scenario}"
        destination = parent / uid
        if destination.exists():
            continue
        temporary = Path(tempfile.mkdtemp(prefix=".sample-", dir=base_dir))
        try:
            target = DemoPickPlaceTarget(scenario=scenario, tick_s=0)
            gate = StepGate()
            gate.control("run")
            target.run(gate, Event())
            snapshot = target.get_snapshot()
            events = [event.model_dump(mode="json") for event in snapshot.events]
            frame_count = max(40, max(e["video_frame_idx"] for e in events) + 1)
            frames = []
            rgb_frames = []
            (temporary / "llm_frames").mkdir()
            (temporary / "keyframes").mkdir()
            for frame_index in range(frame_count):
                captured = (
                    target.recorded_frames[frame_index]
                    if frame_index < len(target.recorded_frames)
                    else {
                        "world": snapshot.world,
                        "state_id": snapshot.state_id,
                        "simulation_time": target.sim_time,
                        "wall_clock_elapsed_s": events[-1]["wall_clock_s"],
                    }
                )
                state_id = captured["state_id"]
                scene = captured["world"]
                canvas = Image.new("RGB", (640, 264), (18, 24, 34))
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (12, 8),
                    f"{state_id} | Sim {captured['simulation_time']:.2f}s",
                    fill="white",
                )
                for camera_index, camera in enumerate(CAMERAS):
                    image, _ = render_scene(scene, camera)
                    canvas.paste(image, (camera_index * 320, 24))
                frames.append(
                    {
                        "frame_index": frame_index,
                        "simulation_time": captured["simulation_time"],
                        "wall_clock_elapsed_s": captured["wall_clock_elapsed_s"],
                        "state_id": state_id,
                        "cameras": list(CAMERAS),
                    }
                )
                rgb_frames.append(canvas.tobytes())
                if frame_index % 10 == 0:
                    canvas.save(
                        temporary / "keyframes" / f"frame_{frame_index:04d}.png"
                    )
            # Preserve precisely the synthetic views captured at each LLM call.
            for ref, image in target.llm_images.items():
                image.save(temporary / ref)
            ffmpeg = shutil.which("ffmpeg")
            has_video = False
            if ffmpeg:
                try:
                    completed = subprocess.run(
                        [
                            ffmpeg,
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-f",
                            "rawvideo",
                            "-pix_fmt",
                            "rgb24",
                            "-s",
                            "640x264",
                            "-r",
                            "20",
                            "-i",
                            "pipe:0",
                            "-an",
                            "-c:v",
                            "libx264",
                            "-pix_fmt",
                            "yuv420p",
                            "-movflags",
                            "+faststart",
                            str(temporary / "video.mp4"),
                        ],
                        input=b"".join(rgb_frames),
                        capture_output=True,
                        check=False,
                        timeout=20,
                    )
                    has_video = completed.returncode == 0
                except (OSError, subprocess.TimeoutExpired):
                    pass
            if not has_video:
                (temporary / "video.mp4").unlink(missing_ok=True)
            manifest = target.get_manifest().model_dump(mode="json")
            manifest.update(
                episode_uid=uid,
                bundle_version=1,
                job_id=f"demo_{scenario}",
                benchmark="synthetic_demo",
                instruction="Synthetic block pick/place demonstration",
                model="scripted",
                llm_backend="scripted",
                summary_metrics={
                    "recovery_triggers": int(scenario == "recovery"),
                    "video": {
                        "fps": 20,
                        "frames": frame_count,
                        "camera_width": 320,
                        "camera_height": 240,
                        "header_height": 24,
                        "cameras": list(CAMERAS),
                    },
                },
                keyframes=[
                    f"keyframes/frame_{i:04d}.png" for i in range(0, frame_count, 10)
                ],
            )
            (temporary / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            for name, rows in (("events", events), ("frames", frames)):
                (temporary / f"{name}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
                )
            temporary.rename(destination)
            created.append(destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    return created
