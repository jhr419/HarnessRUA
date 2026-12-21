import numpy as np
import pytest

from harness_rua.core.transform import DepthInvalidError, TransformManager
from harness_rua.core.types import BBox2D, CameraFrame, Pose3D


def test_static_and_dynamic_tree():
    tm = TransformManager()
    tm.set_transform("world", "fixed", Pose3D(xyz=(1, 0, 1)).to_matrix())
    tm.set_transform("ee_tcp", "wrist", Pose3D(xyz=(0, 0, 0.1)).to_matrix())
    tm.set_transform("arm_base", "ee_tcp", Pose3D(xyz=(0.3, 0, 0.2)).to_matrix(), True)
    np.testing.assert_allclose(tm.get_transform("world", "wrist")[:3, 3], [0.3, 0, 0.3])
    tm.set_transform("arm_base", "ee_tcp", Pose3D(xyz=(0.4, 0, 0.2)).to_matrix(), True)
    assert tm.get_transform("world", "wrist")[0, 3] == 0.4
    assert tm.get_transform("world", "fixed")[0, 3] == 1
    tm.set_transform(
        "world", "base_link", Pose3D.from_rpy_degrees((1, 0, 0), (0, 0, 90)).to_matrix(), True
    )
    obj = tm.transform_pose(Pose3D(xyz=(1, 1, 0.1)), "arm_base")
    np.testing.assert_allclose(obj.xyz, [1, 0, 0.1], atol=1e-10)
    np.testing.assert_allclose(tm.transform_pose(obj, "world").xyz, [1, 1, 0.1])
    with pytest.raises(ValueError):
        tm.set_transform("wrist", "world", np.eye(4))


def test_depth_holes_and_pose_roundtrip():
    depth = np.ones((100, 100), dtype=np.float32)
    depth[::2, ::2] = 0
    depth[1::2, ::2] = np.nan
    frame = CameraFrame(
        "fixed",
        np.zeros((100, 100, 3), np.uint8),
        depth,
        np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]]),
        np.eye(4),
        7,
    )
    pose, extent = TransformManager().unproject_bbox_median(
        frame, BBox2D(u1=30, v1=30, u2=70, v2=70)
    )
    np.testing.assert_allclose(pose.xyz, [0, 0, 1])
    assert pose.timestamp == 7 and all(x >= 0 for x in extent)
    depth[:] = 0
    with pytest.raises(DepthInvalidError):
        TransformManager().unproject_bbox_median(frame, BBox2D(u1=0, v1=0, u2=10, v2=10))
    p = Pose3D.from_rpy_degrees((1, 2, 3), (10, 20, 30), "arm_base", 4)
    np.testing.assert_allclose(Pose3D.from_matrix(p.to_matrix()).rpy_degrees(), [10, 20, 30])


def test_hollow_object_top_grasp_does_not_use_interior_depth():
    depth = np.ones((100, 100), np.float32)
    depth[30:70, 30:70] = 0.95
    depth[42:58, 42:58] = 1.0  # central rays hit the interior, 5 cm below the rim
    extrinsic = np.diag([1.0, -1.0, -1.0, 1.0])
    extrinsic[2, 3] = 1.0
    frame = CameraFrame(
        "fixed",
        np.zeros((100, 100, 3), np.uint8),
        depth,
        np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]]),
        extrinsic,
        1.0,
    )
    box = BBox2D(u1=30, v1=30, u2=70, v2=70)
    tm = TransformManager()
    measured, _ = tm.unproject_bbox_median(frame, box)
    grasp = tm.estimate_top_grasp(frame, box)
    assert abs(measured.xyz[2]) < 1e-6
    np.testing.assert_allclose(grasp.xyz, [0, 0, 0.05], atol=1e-6)
    assert grasp.frame_id == "world" and grasp.timestamp == 1.0


def test_container_rim_grasp_uses_a_measured_wall():
    depth = np.ones((100, 100), np.float32)
    depth[30:70, 30:70] = 0.95
    depth[40:60, 40:60] = 1.0
    extrinsic = np.diag([1.0, -1.0, -1.0, 1.0])
    extrinsic[2, 3] = 1.0
    frame = CameraFrame(
        "fixed",
        np.zeros((100, 100, 3), np.uint8),
        depth,
        np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]]),
        extrinsic,
        1.0,
    )
    grasp = TransformManager().estimate_top_grasp(
        frame, BBox2D(u1=30, v1=30, u2=70, v2=70), np.array([1.0, 0.0, 0.0])
    )
    assert grasp.xyz[0] > 0.15  # observed wall, outside the empty central opening
    assert abs(grasp.xyz[1]) < 0.015
    assert abs(grasp.xyz[2] - 0.044) < 1e-6
