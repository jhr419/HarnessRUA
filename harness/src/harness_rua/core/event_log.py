import json
import shutil
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from harness_rua.llm.prompt_loader import render


class BaseEvent(BaseModel):
    timestamp: float = Field(default_factory=time.time)
    event_index: int = -1
    wall_clock_s: float = 0.0
    wall_clock_elapsed_s: float = 0.0
    sim_time_s: float = 0.0
    video_frame_idx: int = -1


class EpisodeStartEvent(BaseEvent):
    type: Literal["EpisodeStartEvent"] = "EpisodeStartEvent"
    job_id: str
    config: dict[str, Any] = Field(default_factory=dict)


class StateEnterEvent(BaseEvent):
    type: Literal["StateEnterEvent"] = "StateEnterEvent"
    state_id: str
    is_checkpoint: bool = False
    snapshot: dict[str, Any] = Field(default_factory=dict)


class ToolCallEvent(BaseEvent):
    type: Literal["ToolCallEvent"] = "ToolCallEvent"
    state_id: str
    call: dict[str, Any]


class ToolResultEvent(BaseEvent):
    type: Literal["ToolResultEvent"] = "ToolResultEvent"
    state_id: str
    result: dict[str, Any]


class ToolEvent(BaseEvent):
    type: Literal["ToolEvent"] = "ToolEvent"
    state_id: str
    call: dict[str, Any]
    result: dict[str, Any]
    is_l1_retry: bool = False
    resolved: bool = False
    retry_group: str = ""
    attempt_idx: int = Field(default=0, ge=0)


class ExceptionEscalationEvent(BaseEvent):
    type: Literal["ExceptionEscalationEvent"] = "ExceptionEscalationEvent"
    from_level: str
    to_level: str
    reason: str


class LLMThinkingEvent(BaseEvent):
    type: Literal["LLMThinkingEvent"] = "LLMThinkingEvent"
    call_seq: int
    stage: Literal["request_started", "reasoning_delta", "decision_summary", "request_failed"]
    purpose: str
    state_id: str
    model: str | None = None
    reasoning_effort: str | None = None
    text: str


class LLMCallEvent(BaseEvent):
    call_seq: int = 0
    state_id: str = ""
    visual_marks: list[dict[str, Any]] = Field(default_factory=list)
    type: Literal["LLMCallEvent"] = "LLMCallEvent"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0
    raw_response: Any = None
    purpose: str = ""
    messages: list[dict[str, Any]] = Field(default_factory=list)
    image_refs: list[str] = Field(default_factory=list)


class ActionEvent(BaseEvent):
    type: Literal["ActionEvent"] = "ActionEvent"
    state_id: str
    action: str
    details: dict[str, Any]


class DecisionEvent(BaseEvent):
    type: Literal["DecisionEvent"] = "DecisionEvent"
    purpose: str
    scene_version: int
    action: str
    details: dict[str, Any] = Field(default_factory=dict)


class EpisodeEndEvent(BaseEvent):
    type: Literal["EpisodeEndEvent"] = "EpisodeEndEvent"
    harness_done: bool
    objective_success: bool
    metrics: dict[str, Any]
    infra_crash: bool = False


class EventLogger:
    """Single writer per episode; each append is flushed before returning."""

    def __init__(self, path: str | Path, clock_fn=None, bundle_root=None, on_event=None):
        self.started = time.monotonic()
        self.clock_fn = clock_fn
        self.on_event = on_event
        self.bundle_root = Path(bundle_root) if bundle_root else None
        self._bundle_file = (
            (self.bundle_root / "events.jsonl").open("w") if self.bundle_root else None
        )
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events = []  # policy history, excluding display-only telemetry
        self.timeline = []
        self.state_id = "INIT"
        self.request = None
        self._next_event_index = len(self.read(self.path)) if self.path.exists() else 0
        if self.path.exists() and self.path.stat().st_size:
            with self.path.open("rb") as existing:
                existing.seek(-1, 2)
                needs_newline = existing.read(1) != b"\n"
        else:
            needs_newline = False
        self._file = self.path.open("a", encoding="utf-8")
        if needs_newline:
            self._file.write("\n")
            self._file.flush()

    def begin_request(self, client, purpose):
        self.request = dict(
            call_seq=client.calls,
            purpose=purpose,
            state_id=self.state_id,
            model=getattr(client, "model", None),
            reasoning_effort=getattr(client, "reasoning_effort", None),
        )
        self.thought("request_started", f"Waiting for model ({purpose})...")

    def thought(self, stage, text):
        if self.request:
            self.append(LLMThinkingEvent(**self.request, stage=stage, text=text))

    def append(self, event: BaseEvent):
        from harness_rua.llm.redaction import redact

        if isinstance(event, LLMCallEvent) and self.request:
            from harness_rua.llm.thinking import decision

            event.call_seq = self.request["call_seq"]
            event.state_id = self.request["state_id"]
            self.thought(*decision(redact(event.raw_response or {}), event.purpose))
            self.request = None
            event.timestamp = time.time()
        data = redact(event.model_dump(mode="json"))
        if data.get("state_id"):
            self.state_id = data["state_id"]
        clock = self.clock_fn() if self.clock_fn else {}
        data.update(
            event_index=self._next_event_index,
            wall_clock_s=clock.get("wall_clock_elapsed_s", time.monotonic() - self.started),
            sim_time_s=clock.get("sim_time_s", 0.0),
            video_frame_idx=clock.get("video_frame_idx", -1),
        )
        data["wall_clock_elapsed_s"] = data["wall_clock_s"]
        # The callback only adds display metadata. Share large snapshots and
        # messages, but isolate the tool payload used by the next recovery prompt.
        policy_data = data.copy()
        if self.on_event and isinstance(event, ToolEvent):
            policy_data["result"] = deepcopy(data["result"])
        if self.on_event:
            self.on_event(data)
        if self._bundle_file:
            refs = data.get("image_refs", [])
            mapping = {ref: "llm_frames/" + Path(ref).name for ref in refs}
            for ref in refs:
                shutil.copy2(self.path.parent.parent / ref, self.bundle_root / mapping[ref])

            def rewrite(value):
                if isinstance(value, dict):
                    return {k: rewrite(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [rewrite(v) for v in value]
                return mapping.get(value, value) if isinstance(value, str) else value

            self._bundle_file.write(
                json.dumps(rewrite(deepcopy(data)), ensure_ascii=False, allow_nan=False) + "\n"
            )
            self._bundle_file.flush()
        self._file.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
        self._file.flush()
        if not isinstance(event, (LLMThinkingEvent, ActionEvent)):
            self.events.append(policy_data)
        self.timeline.append(data)
        self._next_event_index += 1

    def close(self):
        try:
            self._file.close()
        finally:
            if self._bundle_file:
                self._bundle_file.close()

    @staticmethod
    def read(path):
        events = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                # A killed worker may leave a partial final append.
                continue
        return events


class ContextRebuilder:
    def __init__(self, logger, world, tm, adapter):
        self.logger, self.world, self.tm, self.adapter = logger, world, tm, adapter
        self.checkpoint_rgb = None

    def checkpoint(self, rgb):
        self.checkpoint_rgb = rgb.copy()

    def rebuild(self, state_id: str, allowed_tools=(), recovery=False, all_views=False):
        from harness_rua.llm.client import SYSTEM_PROMPT, image_part

        events = self.logger.events
        resolved_groups = {
            e["retry_group"]
            for e in events
            if e["type"] == "ToolEvent" and e.get("resolved") and e.get("retry_group")
        }
        if recovery:
            start = max(
                (
                    i
                    for i, e in enumerate(events)
                    if e["type"] == "StateEnterEvent" and e["is_checkpoint"]
                ),
                default=0,
            )
            events = events[start:]
        trace = [
            e
            for e in events
            if e["type"] in {"ToolEvent", "StateEnterEvent"}
            and not (
                e["type"] == "ToolEvent"
                and not e["result"].get("ok", False)
                and e.get("retry_group") in resolved_groups
            )
        ]
        payload = {
            "state_id": state_id,
            "primary_arm_id": self.adapter.profile.arm_ids[0],
            "available_cameras": list(self.adapter.profile.camera_ids),
            "active_camera": self.world.active_camera,
            "allowed_tools": list(allowed_tools),
            "world": self.world.model_dump(mode="json"),
            "trace": trace[-10:],
        }
        if recovery:
            summary = payload["world"]
            # Keep full motion fingerprints on disk, not in the recovery prompt.
            for failure in summary.get("failure_memory", []):
                for key in ("trajectory", "attachments", "environment"):
                    failure.pop(key, None)
            summary["cached_plan_ids"] = list(summary.pop("cached_plans"))
            summary["excluded_regions"] = [
                {
                    "camera_id": r.get("camera_id"),
                    "label": r.get("label"),
                    "bbox_1000": [int(round(x)) for x in r.get("bbox_1000", [])],
                    "reason": r.get("reason", "failed candidate"),
                }
                for r in summary.get("excluded_regions", [])
            ]
            payload["pose_validity"] = {
                k: dict(version=v["pose_version"], valid=v["pose_valid"] and v["status"] != "stale")
                for k, v in summary["objects"].items()
            }
            summary["objects"] = {
                k: {
                    f: v[f]
                    for f in (
                        "object_id",
                        "label",
                        "status",
                        "size_xyz",
                    )
                }
                for k, v in summary["objects"].items()
            }
            payload["trace"] = [
                {"state_id": e["state_id"], "is_checkpoint": e.get("is_checkpoint", False)}
                if e["type"] == "StateEnterEvent"
                else {
                    "state_id": e["state_id"],
                    "call": e["call"],
                    "result": {
                        k: v
                        for k, v in e["result"].items()
                        if k
                        in {
                            "ok",
                            "error",
                            "message",
                            "execution",
                            "motion_evidence",
                            "applied_delta",
                            "data",
                        }
                    },
                }
                for e in trace[-10:]
            ]
        if recovery:
            profile = self.adapter.profile
            arm = self.adapter.get_arm_state(profile.arm_ids[0])
            payload["tcp_world"] = arm.tcp_pose_world.model_dump(mode="json")
            payload["gripper_width_m"] = arm.gripper_width_m
            payload["failure_memory_frame"] = "world"
            payload["image_order"] = (
                (["checkpoint"] if self.checkpoint_rgb is not None else [])
                + [self.world.active_camera]
                + (
                    [c for c in profile.camera_ids if c != self.world.active_camera]
                    if all_views
                    else []
                )
            )
            for entry in payload["trace"]:
                res = entry.get("result", {})
                if "data" in res:
                    res["data"] = {
                        k: v
                        for k, v in res["data"].items()
                        if k
                        in {
                            "plan_id",
                            "skill_id",
                            "approach",
                            "clearance_m",
                            "tcp_goal",
                            "verified",
                            "note",
                            "num_waypoints",
                            "applied_delta",
                        }
                    }
            payload["is_holding_object"] = self.world.is_holding_object(
                arm, min_width=profile.grasp_hold_min_width, max_width=profile.grasp_hold_max_width
            )
            contact = self.world.interaction_plans.get(self.world.active_interaction_plan_id)
            payload["is_engaged_with_target"] = bool(contact is not None and contact.engaged)
        text = json.dumps(payload, ensure_ascii=False)
        content = [{"type": "text", "text": text}]
        if recovery:
            self.adapter.sync_transforms(self.tm)
            profile = self.adapter.profile
            card = self.tm.format_arm_spatial_card(
                "arm_base",
                self.adapter.get_arm_state(profile.arm_ids[0]).tcp_pose_world,
                self.world.objects,
                (profile.workspace_min, profile.workspace_max),
                min_reach_xy=profile.min_reach_xy,
                min_x_base=profile.min_x_base,
                max_reach_xy=profile.max_reach_xy,
                max_reach_3d=profile.max_reach_3d,
                z_shoulder=profile.z_shoulder,
            )
            card += render("view_recovery")
            failed = [
                e["call"] for e in trace if e["type"] == "ToolEvent" and not e["result"].get("ok")
            ]
            if len(failed) >= 2 and failed[-1] == failed[-2]:
                card += render("repeat_warning")
            content.append({"type": "text", "text": card})
            if self.checkpoint_rgb is not None:
                content.append(image_part(self.checkpoint_rgb))
            content.append(image_part(self.adapter.get_camera_frame(self.world.active_camera).rgb))
            if all_views:
                for camera in profile.camera_ids:
                    if camera != self.world.active_camera:
                        content.append(
                            {"type": "text", "text": json.dumps({"current_view": camera})}
                        )
                        content.append(image_part(self.adapter.get_camera_frame(camera).rgb))
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
