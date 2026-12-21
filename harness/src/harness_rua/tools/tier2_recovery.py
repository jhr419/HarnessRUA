import numpy as np
from scipy.spatial.transform import Rotation

from harness_rua.core.types import Pose3D
from harness_rua.llm.prompt_loader import render
from harness_rua.tools.tier1_core import ToolError

from .geometry import ceiling


class RecoveryTools:
    def __init__(self, core):
        self.core = core

    def recov_move_delta(
        self,
        arm_id: str,
        dxyz_m: list[float],
        drpy_deg: list[float] | None = None,
        frame: str = "arm_base",
    ):
        if self.core.engaged_interaction() is not None:
            raise ToolError("EXC_INTERACTION_ENGAGED", "Release contact before recovery deltas")
        if frame not in {"arm_base", "tool"}:
            raise ValueError("Unknown delta frame")
        xyz = np.asarray(dxyz_m, dtype=float)
        rpy = np.asarray(drpy_deg or [0, 0, 0], dtype=float)
        if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite(np.r_[xyz, rpy]).all():
            raise ValueError("Expected finite 3-vectors")
        xyz *= min(1.0, 0.08 / max(float(np.linalg.norm(xyz)), 1e-10))
        rpy *= min(1.0, 30 / max(float(np.linalg.norm(rpy)), 1e-10))
        self.core.world.verified_done = False
        delta = Pose3D.from_rpy_degrees(xyz, rpy, frame)
        # Compute the exact target first so the hook cannot bypass workspace checks.
        result = self.core.adapter.step_cartesian_delta(arm_id, delta, self.core.cancel_token)
        if not result.success:
            error = ToolError(result.status.value, result.message, execution=result)
            error.applied_delta = dict(frame=frame, dxyz_m=xyz.tolist(), drpy_deg=rpy.tolist())
            raise error
        return dict(
            **result.model_dump(mode="json"),
            applied_delta=dict(frame=frame, dxyz_m=xyz.tolist(), drpy_deg=rpy.tolist()),
        )

    def recov_adjust_view(self, camera_id: str):
        if camera_id not in self.core.adapter.profile.camera_ids:
            raise ValueError("Unknown camera")
        profile = self.core.adapter.profile
        tcp = self.core.adapter.get_arm_state(profile.arm_ids[0]).tcp_pose_world
        if camera_id == self.core.world.active_camera:
            previous = self.core.last_view_tcp.get(camera_id, self.core.home_pose)
            translation = np.linalg.norm(np.subtract(tcp.xyz, previous.xyz))
            angle = (
                Rotation.from_quat(previous.quat_xyzw).inv() * Rotation.from_quat(tcp.quat_xyzw)
            ).magnitude()
            wrist = "wrist" in camera_id.lower() or "eye_in_hand" in camera_id.lower()
            if not wrist or (translation < 0.01 and angle < np.deg2rad(3)):
                raise ToolError(
                    "EXC_NO_VIEW_CHANGE",
                    render(
                        "no_view_change", camera=repr(camera_id), choices=list(profile.camera_ids)
                    ),
                )
        frame = self.core.adapter.get_camera_frame(camera_id)
        self.core.last_view_tcp[camera_id] = tcp
        self.core.world.active_camera = camera_id
        return {"camera_id": camera_id, "timestamp": frame.timestamp}

    def recov_reset_safe(self, arm_id: str):
        core = self.core
        profile = core.adapter.profile
        holding = core.engaged_interaction() is None and core.world.is_holding_object(
            core.adapter.get_arm_state(arm_id),
            min_width=profile.grasp_hold_min_width,
            max_width=profile.grasp_hold_max_width,
        )
        if not holding:
            core.exec_gripper(arm_id, "open")
        core.adapter.sync_transforms(core.tm)
        tcp = core.tm.transform_pose(core.adapter.get_arm_state(arm_id).tcp_pose_world, "arm_base")
        rotation_error = (
            (
                Rotation.from_quat(tcp.quat_xyzw).inv()
                * Rotation.from_quat(core.adapter.profile.default_grasp_quat_xyzw)
            ).magnitude()
            * 180
            / np.pi
        )
        radius = np.hypot(*tcp.xyz[:2])
        configured = (
            core.adapter.profile.max_reach_xy is not None
            or core.adapter.profile.min_reach_xy is not None
        )
        old_budget = getattr(core.adapter, "max_substeps", None)
        if configured and (
            radius > 0.50
            or radius < 0.30
            or rotation_error > 10
            or tcp.xyz[2] >= core._safe_height()
        ):
            goal = tcp.model_copy(
                update={
                    "xyz": (
                        float(np.clip(tcp.xyz[0], 0.34, 0.45)),
                        float(np.clip(tcp.xyz[1], -0.18, 0.18)),
                        min(
                            core.skills.params.corridor_max,
                            ceiling(profile, [0.45, 0.18]),
                            max(
                                tcp.xyz[2] + (0.06 if tcp.xyz[2] <= core._safe_height() else 0),
                                core._safe_height(),
                            ),
                        ),
                    )
                }
            )
            goal = core.tm.transform_pose(goal, "world")
            core._check_pose(goal)
            old_budget = getattr(core.adapter, "max_substeps", None)
            try:
                if old_budget is not None:
                    core.adapter.max_substeps = max(160, old_budget)
                result = core.adapter.follow_waypoints(arm_id, [goal], core.cancel_token)
                if not result.success:
                    raise ToolError(result.status.value, result.message, execution=result)
            finally:
                if old_budget is not None:
                    core.adapter.max_substeps = old_budget
        else:
            core.lift(arm_id)
        core._check_pose(core.home_pose)
        try:
            if old_budget is not None:
                core.adapter.max_substeps = max(160, old_budget)
            result = core.adapter.follow_waypoints(arm_id, [core.home_pose], core.cancel_token)
        finally:
            if old_budget is not None:
                core.adapter.max_substeps = old_budget
        if not result.success:
            raise ToolError(result.status.value, result.message, execution=result)
        return result.model_dump(mode="json") | {"preserved_grasp": holding}
