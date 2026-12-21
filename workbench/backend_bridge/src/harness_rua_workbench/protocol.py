"""Protocol v2 contracts; unknown producer fields survive JSON round trips."""
from __future__ import annotations

import base64
import zlib
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class ExtensibleModel(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)


class StateNodeSpec(ExtensibleModel):
    state_id: str
    label: str = ""
    allowed_tools: list[str] = Field(default_factory=list)
    transitions: list[str] = Field(default_factory=list)
    is_checkpoint: bool = False
    is_recovery: bool = False
    is_terminal: bool = False
    color: str | None = None


class ExceptionTierSpec(ExtensibleModel):
    tier_id: str
    label: str = ""
    color: str | None = None


class ToolSchemaSpec(ExtensibleModel):
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})
    result_schema: dict[str, Any] | None = None


class CameraSpec(ExtensibleModel):
    camera_id: str
    label: str = ""
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    has_depth: bool = False


class WorkbenchManifest(ExtensibleModel):
    protocol_version: Literal[2] = 2
    episode_uid: str = ""
    states: list[StateNodeSpec] = Field(default_factory=list)
    exceptions: list[ExceptionTierSpec] = Field(default_factory=list)
    tools: list[ToolSchemaSpec] = Field(default_factory=list)
    cameras: list[CameraSpec] = Field(default_factory=list)
    inferred: bool = False


class EpisodeListItem(ExtensibleModel):
    episode_uid: str
    layout_kind: Literal["bundle_v1", "legacy_v02"]
    job_id: str
    benchmark: str = ""
    task_id: int | str | None = None
    episode_idx: int | None = None
    seed: int | None = None
    instruction: str = ""
    model: str = ""
    llm_backend: str = ""
    harness_done: bool = False
    objective_success: bool = False
    false_positive: bool = False
    infra_crash: bool = False
    llm_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    recovery_triggers: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    wall_clock_s: float = Field(default=0, ge=0)
    sim_duration_s: float = Field(default=0, ge=0)
    video_fps: float = Field(default=20, gt=0)
    video_frames: int = Field(default=0, ge=0)
    has_video: bool = False
    started_at: str | float | None = None
    reasoning_effort: str | None = None
    perception_mode: str | None = None
    foresight: bool | None = None
    dynamic_review: bool | None = None
    replans: int = 0
    lift_contact_steps: int | None = None


class SyncedEventRecord(ExtensibleModel):
    event_index: int = Field(ge=0)
    type: str
    wall_clock_s: float = Field(ge=0)
    sim_time_s: float
    video_frame_idx: int = Field(ge=0)
    resolved_image_urls: list[str] = Field(default_factory=list)
    pruned_from_llm_context: bool = False


class VideoFrameMeta(ExtensibleModel):
    phase: str = "motion"
    active_tool: str = ""
    frame_index: int = Field(ge=0)
    simulation_time: float
    wall_clock_elapsed_s: float = Field(ge=0)
    state_id: str = ""


class StateSegment(ExtensibleModel):
    """Inclusive frame/event bounds. Zero-duration transitions use start == end."""
    state_id: str
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    start_event_idx: int | None = None
    end_event_idx: int | None = None
    is_recovery: bool = False
    is_terminal: bool = False


class EpisodeBundleDetail(ExtensibleModel):
    summary: EpisodeListItem
    decisions_md: str = ""
    decision_events: list[SyncedEventRecord] = Field(default_factory=list)
    decision_metrics: dict[str, Any] = Field(default_factory=dict)
    lift_contacts: list[dict[str, Any]] = Field(default_factory=list)
    manifest: WorkbenchManifest
    video_url: str | None = None
    video_cameras: list[str] = Field(default_factory=list)
    camera_width: int = Field(default=512, gt=0)
    camera_height: int = Field(default=512, gt=0)
    header_height: int = Field(default=0, ge=0)
    frames: list[VideoFrameMeta] = Field(default_factory=list)
    state_segments: list[StateSegment] = Field(default_factory=list)
    events: list[SyncedEventRecord] = Field(default_factory=list)


def encode_depth_m_to_u16_zlib_b64(depth_m: np.ndarray) -> str:
    """Little-endian uint16 millimetres, zlib wrapper for DecompressionStream(deflate).

    Zero is invalid; negative/nonfinite samples become zero, overflow saturates.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("Depth must be a 2D array")
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0)
    mm = np.rint(np.clip(depth, 0, 65.535) * 1000).astype("<u2")
    return base64.b64encode(zlib.compress(mm.tobytes())).decode("ascii")


def decode_u16_zlib_b64_to_depth_m(data: str, width: int, height: int) -> np.ndarray:
    if width <= 0 or height <= 0 or width * height > 16_777_216:
        raise ValueError("Invalid depth dimensions")
    expected = width * height * 2
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(data, validate=True), expected + 1)
    if len(raw) != expected or not decoder.eof or decoder.unused_data:
        raise ValueError("Depth payload does not match dimensions or contains trailing data")
    return np.frombuffer(raw, dtype="<u2").reshape(height, width).astype(np.float32) / 1000


class DetectionOverlay(ExtensibleModel):
    camera_id: str
    label: str = ""
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    bbox_1000: list[float] | None = Field(default=None, min_length=4, max_length=4)
    world_xyz: list[float] | None = Field(default=None, min_length=3, max_length=3)
    size_mm: list[float] | None = Field(default=None, min_length=3, max_length=3)
    in_workspace: bool | None = None


class CameraFramePacket(ExtensibleModel):
    camera_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    rgb_jpeg_b64: str
    depth_u16_zlib_b64: str | None = None
    depth_encoding: Literal["uint16_le_mm_zlib"] = "uint16_le_mm_zlib"
    K: list[list[float]]
    cam_to_world: list[list[float]]
    overlays: list[DetectionOverlay] = Field(default_factory=list)
    timestamp: float = 0


class LiveSessionSnapshot(ExtensibleModel):
    protocol_version: Literal[2] = 2
    session_id: str
    status: Literal["running", "paused", "stopped", "estopped", "error"] = "paused"
    state_id: str | None = None
    event_index: int = 0
    world: dict[str, Any] = Field(default_factory=dict)
    events: list[SyncedEventRecord] = Field(default_factory=list)
    estop: bool = False
    error: str | None = None


class ControlCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: Literal["run", "pause", "step_state", "step_tool", "reset", "estop", "clear_estop"]


class ManualToolInvokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    bypass_state_guard: bool = False
