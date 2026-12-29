from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, Field
from scipy.spatial.transform import Rotation

from harness_rua.core.transform import TransformManager
from harness_rua.core.types import ArmState, CameraFrame, CancelToken, ExecutionResult, Pose3D


class EmbodimentProfile(BaseModel):
    open_steps: int = Field(default=28, ge=1)
    transit_tol_m: float = Field(default=0.012, gt=0)
    transit_tol_deg: float = Field(default=6, gt=0)
    embodiment_id: str = "mujoco_stub"
    arm_ids: tuple[str, ...] = ("arm_0",)
    camera_ids: tuple[str, ...] = ("agentview", "wrist_cam")
    dof: int = 4
    workspace_min: tuple[float, float, float] = (-0.4, -0.4, 0.005)
    workspace_max: tuple[float, float, float] = (0.4, 0.4, 0.6)
    min_reach_xy: float | None = None
    min_x_base: float | None = None
    max_reach_xy: float | None = None
    max_reach_3d: float | None = None
    z_shoulder: float = 0.333
    default_z_safe: float = 0.25
    default_grasp_quat_xyzw: tuple[float, float, float, float] = (0, 0, 0, 1)
    gripper_open_val: float = 0.09
    gripper_closed_val: float = 0
    grasp_hold_min_width: float = 0.008
    grasp_hold_max_width: float = 0.04
    place_radius_m: float = 0.08
    track_held_pose: bool = False
    position_tolerance_m: float = 0.008
    orientation_tolerance_deg: float = 5.0
    gripper_closing_axis_tcp: tuple[float, float, float] = (0, 1, 0)
    interaction_open_axis_base: tuple[float, float, float] = (-1, 0, 0)
    interaction_stroke_m: float = Field(default=0.16, gt=0, le=0.3)
    interaction_retreat_m: float = Field(default=0.06, gt=0, le=0.15)
    interaction_press_depth_m: float = Field(default=0.012, gt=0, le=0.03)
    interaction_turn_yaw_deg: float = Field(default=45.0, ge=-90, le=90)

    @classmethod
    def from_yaml(cls, path: str | Path):
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))

    def contains(self, pose: Pose3D, tm: TransformManager) -> bool:
        xyz = tm.transform_pose(pose, "arm_base").xyz
        if self.min_reach_xy is not None and np.hypot(*xyz[:2]) < self.min_reach_xy:
            return False
        if self.min_x_base is not None and xyz[0] < self.min_x_base:
            return False
        if self.max_reach_xy is not None and np.hypot(*xyz[:2]) > self.max_reach_xy:
            return False
        if (
            self.max_reach_3d is not None
            and np.linalg.norm(np.array(xyz) - [0, 0, self.z_shoulder]) > self.max_reach_3d
        ):
            return False
        return bool(
            np.all(np.array(xyz) >= self.workspace_min)
            and np.all(np.array(xyz) <= self.workspace_max)
        )


class EnvAdapter(ABC):
    profile: EmbodimentProfile
    instruction: str
    perception_mode = "obs"

    def list_gt_entities(self) -> list[dict]:
        raise NotImplementedError("Ground truth unavailable. Use --perception-mode obs")

    @abstractmethod
    def reset(self, task_spec=None, seed=0) -> dict[str, CameraFrame]: ...

    @abstractmethod
    def get_camera_frame(self, camera_id: str) -> CameraFrame: ...

    @abstractmethod
    def get_arm_state(self, arm_id: str = "arm_0") -> ArmState: ...

    @abstractmethod
    def follow_waypoints(
        self, arm_id: str, waypoints: list[Pose3D], cancel_token: CancelToken | None = None
    ) -> ExecutionResult: ...

    @abstractmethod
    def set_gripper(self, arm_id: str, open_ratio: float) -> ExecutionResult: ...

    def _measured_result(self, arm_id, goal, **fields):
        arm = self.get_arm_state(arm_id)
        tcp = arm.tcp_pose_world
        if goal is not None and goal.frame_id == "world":
            fields["position_error_m"] = float(np.linalg.norm(np.subtract(goal.xyz, tcp.xyz)))
            fields["orientation_error_deg"] = float(
                np.rad2deg(
                    (
                        Rotation.from_quat(goal.quat_xyzw) * Rotation.from_quat(tcp.quat_xyzw).inv()
                    ).magnitude()
                )
            )
        return ExecutionResult(
            **fields, final_tcp_world=tcp, final_gripper_width_m=arm.gripper_width_m
        )

    def step_cartesian_delta(
        self, arm_id: str, delta: Pose3D, cancel_token: CancelToken | None = None
    ) -> ExecutionResult:
        current = self.get_arm_state(arm_id).tcp_pose_world
        r = Rotation.from_quat(current.quat_xyzw)
        if delta.frame_id == "tool":
            xyz = np.array(current.xyz) + r.apply(delta.xyz)
            rotation = r * Rotation.from_quat(delta.quat_xyzw)
        elif delta.frame_id == "arm_base":
            tm = TransformManager()
            self.sync_transforms(tm)
            base = tm.transform_pose(current, "arm_base")
            goal = Pose3D(
                xyz=tuple(np.array(base.xyz) + delta.xyz),
                frame_id="arm_base",
                quat_xyzw=tuple(
                    (
                        Rotation.from_quat(delta.quat_xyzw) * Rotation.from_quat(base.quat_xyzw)
                    ).as_quat()
                ),
            )
            return self.follow_waypoints(arm_id, [tm.transform_pose(goal, "world")], cancel_token)
        else:
            raise ValueError("delta frame must be arm_base or tool")
        return self.follow_waypoints(
            arm_id, [Pose3D(xyz=tuple(xyz), quat_xyzw=tuple(rotation.as_quat()))], cancel_token
        )

    @abstractmethod
    def sync_transforms(self, tm: TransformManager): ...

    @abstractmethod
    def evaluate_objective_success(self) -> bool:
        """External scoring only. Never register as an agent tool."""

    @abstractmethod
    def close(self): ...
