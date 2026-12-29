from types import SimpleNamespace

import numpy as np
import pytest
from test_grasp_recovery import setup_engine

from harness_rua.adapters.base import EmbodimentProfile
from harness_rua.adapters.libero_adapter import LiberoEnvAdapter
from harness_rua.core.types import BBox2D, CameraFrame, CancelToken, Pose3D
from harness_rua.tools.tier1_core import ToolError
from harness_rua.tools.tier2_recovery import RecoveryTools


@pytest.mark.parametrize("mode", ["held", "empty", "contact"])
def test_reset(tmp_path, mode):
    e, log = setup_engine(tmp_path, [])
    try:
        if mode == "contact":
            plan = e.core.plan_motion("arm_0", "item", "pull_push", direction="open")["plan_id"]
            e.world.active_interaction_plan_id = plan
            e.world.interaction_plans[plan].engaged = True
        if mode == "held":
            e.world.objects["item"].status = "held"
        e.adapter.width = 0.02
        result = RecoveryTools(e.core).recov_reset_safe("arm_0")
        assert result["preserved_grasp"] == (mode == "held")
        assert any(a[0] == "gripper" and a[1] == 1 for a in e.adapter.trace) == (mode != "held")
        if mode == "held":
            assert e._is_holding_object()
            e.core.exec_gripper("arm_0", "open")
            e.dest_ref = "item"
            for transition in ("FIND_PLACE", "PLAN_PLACE_PATH"):
                with pytest.raises(ToolError) as ex:
                    e._validate_recovery_transition(transition)
                assert ex.value.code == "EXC_OBJECT_DROPPED"
    finally:
        log.close()


@pytest.mark.parametrize("n", [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)])
def test_panel(tmp_path, n):
    e, log = setup_engine(tmp_path, [])
    try:
        n = np.array(n)
        transform = np.eye(4)
        transform[:3, :3] = np.column_stack((np.cross([0, 0, -1], -n), [0, 0, -1], -n))
        frame = CameraFrame(
            "cam",
            np.zeros((80, 80, 3), np.uint8),
            np.ones((80, 80), np.float32),
            np.array([[200, 0, 40], [0, 200, 40], [0, 0, 1]]),
            transform,
            0,
        )
        box = BBox2D(u1=30, v1=35, u2=50, v2=45)
        normal = e.tm.estimate_surface_outward_normal(frame, box)
        assert normal @ n > np.cos(np.deg2rad(5))
        e.world.objects["item"].outward_normal_base = tuple(normal)
        e.adapter.profile.workspace_max = (1, 1, 1)
        for direction in ("open", "close"):
            pid = e.core.plan_motion("arm_0", "item", "pull_push", direction=direction)["plan_id"]
            xyz = np.array([p.xyz for p in e.world.cached_plans[pid]])
            contact = e.world.interaction_plans[pid].contact_index
            np.testing.assert_allclose(xyz[2] - xyz[3], 0.12 * n, atol=1e-10)
            np.testing.assert_allclose(xyz[-2] - xyz[-3], 0.08 * n, atol=1e-10)
            np.testing.assert_allclose(
                xyz[-3] - xyz[contact], (0.16 if direction == "open" else -0.16) * n, atol=1e-10
            )
            assert np.max(np.linalg.norm(np.diff(xyz[contact:-2], axis=0), axis=1)) <= 0.015
        transform[:3, :3] = np.eye(3)
        assert e.tm.estimate_surface_outward_normal(frame, box) is None
    finally:
        log.close()


@pytest.mark.parametrize(
    "status,x",
    [("SUCCESS", 0), ("PREEMPTED", 0.1), ("TIMEOUT", 0.01), ("COLLISION", 0.1), ("UNREACHABLE", 2)],
)
def test_measured_telemetry(status, x):
    a = object.__new__(LiberoEnvAdapter)
    a.profile = EmbodimentProfile()
    a.max_substeps = 14
    a.gripper_command = 1
    a.sync_transforms = lambda tm: None
    a._step = lambda action: None
    pose = Pose3D(xyz=(0, 0, 0.2))
    a.get_arm_state = lambda arm_id: SimpleNamespace(tcp_pose_world=pose, gripper_width_m=0.019)
    result = a.follow_waypoints(
        "arm_0", [Pose3D(xyz=(x, 0, 0.2))], CancelToken(lambda: status == "PREEMPTED")
    )
    assert result.status.value == status
    assert result.final_tcp_world == pose and result.final_gripper_width_m == 0.019
    assert result.position_error_m == pytest.approx(x) and result.orientation_error_deg == 0
