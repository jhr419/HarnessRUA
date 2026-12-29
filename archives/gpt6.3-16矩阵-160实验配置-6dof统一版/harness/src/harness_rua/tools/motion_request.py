"""Motion options in the caller's frame and their controller-level meaning."""

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class MotionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    target_ref: str
    phase: Literal["grasp", "place", "pull_push", "press_turn"]
    frame: Literal["arm_base", "world"] = "arm_base"
    offset_xyz: list[float] | None = Field(default=None, min_length=3, max_length=3)
    contact_side: Literal["left", "right"] | None = None
    wrist_yaw_deg: float | None = Field(default=None, ge=-180, le=180)
    prefer_yaw: bool = False
    require_exact_offset: bool = False
    travel_m: float | None = None
    turn_degrees: float | None = None
    direction: str | None = None

    def vector(self, tm, frame):
        # Offsets are free vectors. A change in origin must not translate them.
        return tm.get_transform(frame, self.frame)[:3, :3] @ np.array(
            self.offset_xyz or [0.0, 0.0, 0.0]
        )

    def check(self, *, push=False, door=False):
        keys = []
        if self.contact_side and not push:
            keys.append("contact_side")
        if self.prefer_yaw and self.wrist_yaw_deg is None:
            keys.append("prefer_yaw")
        if self.direction is not None and self.phase not in ("pull_push", "press_turn"):
            keys.append("direction")
        if self.travel_m is not None and (
            door
            or not (
                self.phase == "pull_push"
                or (self.phase == "press_turn" and self.direction in (None, "press"))
            )
        ):
            keys.append("travel_m")
        if self.turn_degrees is not None and (
            door or self.direction != "turn" or self.phase != "press_turn"
        ):
            keys.append("turn_degrees")
        if (door or push) and any(self.offset_xyz or []):
            keys.append("offset_xyz")
        if keys:
            self.reject(keys, "select a supported contact side or reobserve the target")

    def yaw(self, supported):
        if self.wrist_yaw_deg is None:
            return None
        if supported:
            return self.wrist_yaw_deg
        if not self.prefer_yaw:
            self.reject(["wrist_yaw_deg"], "orientation fixed by geometry")
        return None

    @staticmethod
    def reject(keys, reason):
        from .tier1_core import ToolError

        raise ToolError("EXC_MOTION_CONSTRAINT", f"{', '.join(keys)}: {reason}")

    def effective(self, tm, result):
        return dict(
            target_ref=self.target_ref,
            phase=self.phase,
            offset_arm_base_m=(
                self.vector(tm, "arm_base") + result.get("offset_adjustment_m", [0, 0, 0])
            ).tolist(),
            contact_side=result.get("contact_side"),
            wrist_yaw_deg=result.get("wrist_yaw_deg"),
            direction=result.get("direction", self.direction),
            travel_m=result.get("travel_m"),
            turn_degrees=result.get("turn_degrees"),
            offset_relative_to="controller nominal contact or release",
            waypoints=result.get("num_waypoints"),
            contact_world=result.get("contact", result.get("tcp_goal")),
        )


def trace_motion(core, name, args, result, request_id):
    """Link one planning attempt to subsequent dispatch and measured outcome."""
    data = result.get("data", {})
    pid = data.get("plan_id") if name == "plan_motion" else args.get("plan_id")
    if name == "plan_motion":
        for key in (pid, data.get("exit_plan")):
            if key:
                core.plan_meta.setdefault(key, {})["action_request_id"] = request_id
        return dict(
            action_request_id=request_id,
            requested=args,
            plan_id=pid,
            effective=data.get("effective"),
            outcome="planned" if result["ok"] else "rejected",
            controller_id=data.get("controller_id", data.get("feature", args.get("phase"))),
            unmet_preferences=data.get("unmet_preferences", []),
            rejected=None
            if result["ok"]
            else dict(error=result.get("error"), reason=result.get("message"), applied=False),
        )
    meta = core.plan_meta.get(pid, {}) if isinstance(pid, str) else {}
    segments = core.dispatched_segments
    record = dict(
        action_request_id=meta.get("action_request_id", request_id),
        origin="plan_motion" if "action_request_id" in meta else "unlinked",
        plan_id=pid,
        dispatched=bool(segments),
        status=data.get("status", result.get("error")),
    )
    if segments:
        record["executed"] = segments
        try:
            arm = core.adapter.get_arm_state(args["arm_id"])
            record["observed"] = dict(
                tcp_world=arm.tcp_pose_world.model_dump(mode="json"),
                width_m=arm.gripper_width_m,
                contacts=getattr(core.adapter, "latest_contacts", None) if core.gt else None,
            )
        except Exception as ex:
            # An observation failure must never cause a second dispatch.
            record["observation_error"] = type(ex).__name__
    return record
