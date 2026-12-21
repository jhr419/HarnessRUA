"""Opt-in native LIBERO checks, never silently substituted by a mock."""

import os

import numpy as np
import pytest

from harness_rua.core.transform import TransformManager
from harness_rua.core.types import CancelToken, ExecStatus, Pose3D

pytestmark = pytest.mark.skipif(
    os.environ.get("HARNESS_RUA_RUN_LIBERO_TESTS") != "1",
    reason="Set HARNESS_RUA_RUN_LIBERO_TESTS=1 with the pinned LIBERO environment",
)


@pytest.fixture(scope="module")
def real_adapter():
    from harness_rua.adapters.libero_adapter import LiberoEnvAdapter

    adapter = LiberoEnvAdapter()
    adapter.reset(seed=0)
    yield adapter
    adapter.close()


def test_real_rgbd_and_transforms(real_adapter):
    tm = TransformManager()
    real_adapter.sync_transforms(tm)
    for camera in real_adapter.profile.camera_ids:
        frame = real_adapter.get_camera_frame(camera)
        assert frame.rgb.shape == (512, 512, 3)
        assert np.isfinite(frame.depth_m).all() and (frame.depth_m > 0).all()
        np.testing.assert_allclose(tm.get_transform("world", camera), frame.cam_to_world, atol=1e-7)
    assert not real_adapter.evaluate_objective_success()


def test_real_osc_move_and_preemption(real_adapter):
    current = real_adapter.get_arm_state().tcp_pose_world
    goal = Pose3D(
        xyz=(current.xyz[0], current.xyz[1], current.xyz[2] + 0.05), quat_xyzw=current.quat_xyzw
    )
    result = real_adapter.follow_waypoints("arm_0", [goal])
    assert result.success
    measured = real_adapter.get_arm_state().tcp_pose_world
    assert np.linalg.norm(np.array(measured.xyz) - goal.xyz) < 0.008
    result = real_adapter.follow_waypoints("arm_0", [current], CancelToken(lambda: True))
    assert result.status == ExecStatus.PREEMPTED


def test_real_empty_close_and_open_width(real_adapter):
    real_adapter.set_gripper("arm_0", 0.0)
    empty_width = real_adapter.get_arm_state().gripper_width_m
    assert empty_width < real_adapter.profile.grasp_hold_min_width
    real_adapter.set_gripper("arm_0", 1.0)
    open_width = real_adapter.get_arm_state().gripper_width_m
    assert open_width > real_adapter.profile.grasp_hold_max_width


def test_real_control_step_observer_records_all_cameras(real_adapter):
    captures = []
    real_adapter.set_frame_observer(
        lambda views, timestamp: captures.append((views, timestamp)), width=64, height=64
    )
    try:
        real_adapter.hold_position(0.15)
    finally:
        real_adapter.set_frame_observer(None)
    assert len(captures) == 3
    np.testing.assert_allclose(np.diff([time for _, time in captures]), 0.05)
    for views, _ in captures:
        assert tuple(views) == real_adapter.profile.camera_ids
        assert all(rgb.shape == (64, 64, 3) for rgb in views.values())
        assert not np.array_equal(views["agentview"], views["robot0_eye_in_hand"])
