from dataclasses import dataclass
from enum import Enum
from threading import Event
from typing import Callable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.spatial.transform import Rotation


class Pose3D(BaseModel):
    model_config = ConfigDict(frozen=True)
    xyz: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float] = (0, 0, 0, 1)
    frame_id: str = "world"
    timestamp: float = 0.0

    @model_validator(mode="after")
    def validate_pose(self):
        if not np.isfinite((*self.xyz, *self.quat_xyzw, self.timestamp)).all():
            raise ValueError("Pose must be finite")
        if not self.frame_id or not np.isclose(np.linalg.norm(self.quat_xyzw), 1, atol=1e-5):
            raise ValueError("Pose requires a frame and unit quaternion")
        return self

    def to_matrix(self) -> np.ndarray:
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(self.quat_xyzw).as_matrix()
        matrix[:3, 3] = self.xyz
        return matrix

    @classmethod
    def from_matrix(cls, matrix: np.ndarray, frame_id="world", timestamp=0.0):
        return cls(
            xyz=tuple(matrix[:3, 3]),
            quat_xyzw=tuple(Rotation.from_matrix(matrix[:3, :3]).as_quat()),
            frame_id=frame_id,
            timestamp=timestamp,
        )

    def rpy_degrees(self) -> tuple[float, float, float]:
        return tuple(Rotation.from_quat(self.quat_xyzw).as_euler("xyz", degrees=True))

    @classmethod
    def from_rpy_degrees(cls, xyz, rpy_deg, frame_id="world", timestamp=0.0):
        return cls(
            xyz=tuple(xyz),
            frame_id=frame_id,
            timestamp=timestamp,
            quat_xyzw=tuple(Rotation.from_euler("xyz", rpy_deg, degrees=True).as_quat()),
        )


class BBox2D(BaseModel):
    u1: int
    v1: int
    u2: int
    v2: int
    score: float = Field(default=1.0, ge=0, le=1)
    label: str = ""

    @model_validator(mode="after")
    def validate_box(self):
        if self.u2 <= self.u1 or self.v2 <= self.v1:
            raise ValueError("Bounding box must have positive area")
        return self


@dataclass(frozen=True)
class CameraFrame:
    camera_id: str
    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    cam_to_world: np.ndarray
    timestamp: float

    def __post_init__(self):
        h, w = self.depth_m.shape
        if self.rgb.shape != (h, w, 3) or self.rgb.dtype != np.uint8:
            raise ValueError("Expected aligned RGB uint8 HxWx3")
        if self.depth_m.dtype != np.float32 or self.K.shape != (3, 3):
            raise ValueError("Expected float32 metric depth and 3x3 intrinsics")
        if self.cam_to_world.shape != (4, 4):
            raise ValueError("Expected 4x4 extrinsics")


class ArmState(BaseModel):
    arm_id: str
    joints: tuple[float, ...] = ()
    tcp_pose_world: Pose3D
    gripper_width_m: float
    is_stalled: bool = False


class ExecStatus(str, Enum):
    SUCCESS = "SUCCESS"
    TIMEOUT = "TIMEOUT"
    UNREACHABLE = "UNREACHABLE"
    COLLISION = "COLLISION"
    PREEMPTED = "PREEMPTED"
    ESTOP = "ESTOP"
    ERROR = "ERROR"


class ExecutionResult(BaseModel):
    status: ExecStatus
    message: str = ""
    substeps: int = 0
    final_tcp_world: Pose3D | None = None
    final_gripper_width_m: float | None = None
    position_error_m: float | None = None
    orientation_error_deg: float | None = None

    @property
    def success(self):
        return self.status == ExecStatus.SUCCESS


class CancelToken:
    def __init__(self, should_stop: Callable[[], bool] | None = None):
        self._event = Event()
        self._predicate = should_stop

    def cancel(self):
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set() or bool(self._predicate and self._predicate())
