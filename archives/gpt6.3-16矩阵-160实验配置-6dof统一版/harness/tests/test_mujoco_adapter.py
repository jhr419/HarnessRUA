import numpy as np
import pytest

from harness_rua.adapters.mujoco_stub import NativeMuJoCoPickPlaceAdapter
from harness_rua.core.transform import TransformManager
from harness_rua.core.types import BBox2D, CancelToken, ExecStatus, Pose3D


@pytest.fixture
def adapter():
    env = NativeMuJoCoPickPlaceAdapter()
    yield env
    env.close()


def red_bbox(frame):
    r, g, b = frame.rgb.astype(float).transpose(2, 0, 1)
    ys, xs = np.nonzero((r > g * 1.8) & (r > b * 1.8) & (r > 60))
    assert len(xs) > 5
    return BBox2D(u1=int(xs.min()), v1=int(ys.min()), u2=int(xs.max()) + 1, v2=int(ys.max()) + 1)


@pytest.mark.parametrize("camera", ["agentview", "wrist_cam"])
def test_rgbd_roundtrip(adapter, camera):
    frame = adapter.get_camera_frame(camera)
    assert frame.rgb.dtype == np.uint8 and frame.depth_m.dtype == np.float32
    tm = TransformManager()
    adapter.sync_transforms(tm)
    pose, _ = tm.unproject_bbox_median(frame, red_bbox(frame))
    actual = adapter.data.body("target_cube").xpos.copy()
    assert np.linalg.norm(np.array(pose.xyz) - actual) < 0.015
    np.testing.assert_allclose(tm.get_transform("world", camera), frame.cam_to_world, atol=1e-12)


def test_physical_pick_place_and_empty_close(adapter):
    adapter.set_gripper("arm_0", 0)
    assert adapter.get_arm_state().gripper_width_m < 0.004
    adapter.set_gripper("arm_0", 1)
    assert adapter.follow_waypoints("arm_0", [Pose3D(xyz=(-0.12, 0, 0.025))]).success
    adapter.set_gripper("arm_0", 0)
    width = adapter.get_arm_state().gripper_width_m
    assert 0.008 < width < 0.04
    assert adapter.follow_waypoints(
        "arm_0",
        [
            Pose3D(xyz=(-0.12, 0, 0.25)),
            Pose3D(xyz=(0.16, 0.10, 0.25)),
            Pose3D(xyz=(0.16, 0.10, 0.055)),
        ],
    ).success
    adapter.set_gripper("arm_0", 1)
    adapter.follow_waypoints("arm_0", [Pose3D(xyz=(0.16, 0.10, 0.25))])
    assert adapter.evaluate_objective_success()
    token = CancelToken(lambda: True)
    result = adapter.follow_waypoints("arm_0", [Pose3D(xyz=(0, 0, 0.25))], token)
    assert result.status == ExecStatus.PREEMPTED


@pytest.mark.parametrize("camera", ["agentview", "wrist_cam"])
def test_ground_truth_projected_bbox(adapter, camera):
    from itertools import product

    frame = adapter.get_camera_frame(camera)
    center = adapter.data.body("target_cube").xpos.copy()
    corners = np.array([center + np.array(sign) * 0.012 for sign in product((-1, 1), repeat=3)])
    inv = np.linalg.inv(frame.cam_to_world)
    optical = (np.c_[corners, np.ones(8)] @ inv.T)[:, :3]
    pixels = optical @ frame.K.T
    pixels = pixels[:, :2] / pixels[:, 2:]
    lo, hi = np.floor(pixels.min(axis=0)).astype(int), np.ceil(pixels.max(axis=0)).astype(int)
    box = BBox2D(u1=lo[0], v1=lo[1], u2=hi[0], v2=hi[1])
    pose, _ = TransformManager().unproject_bbox_median(frame, box)
    assert np.linalg.norm(np.array(pose.xyz) - center) < 0.015
