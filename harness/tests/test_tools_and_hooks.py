import pytest

from harness_rua.adapters.mujoco_stub import NativeMuJoCoPickPlaceAdapter
from harness_rua.core.event_log import EventLogger
from harness_rua.core.transform import TransformManager
from harness_rua.core.world_state import WorldState
from harness_rua.tools.registry import ToolDispatcher, tool_schemas
from harness_rua.tools.tier1_core import ColorHeuristicDetector, CoreTools, ToolError


@pytest.fixture
def tools(tmp_path):
    adapter = NativeMuJoCoPickPlaceAdapter()
    logger = EventLogger(tmp_path / "tools.jsonl")
    core = CoreTools(adapter, TransformManager(), WorldState(), ColorHeuristicDetector())
    yield core, ToolDispatcher(core, logger)
    adapter.close()
    logger.close()


def locate(core, label):
    d = core.perc_detect_target("agentview", label)
    b = d["bbox"]
    return core.perc_project_3d("agentview", [b[k] for k in ("u1", "v1", "u2", "v2")], label)[
        "object_id"
    ]


def test_full_tool_pick_place(tools):
    core, dispatcher = tools
    target, dest = locate(core, "red cube"), locate(core, "green zone")
    core.exec_gripper("arm_0", "open")
    plan = core.plan_motion("arm_0", target, "grasp")
    core.exec_motion("arm_0", plan["plan_id"])
    core.exec_gripper("arm_0", "close")
    core.lift("arm_0")
    assert core.verify_physical_state("arm_0", "agentview", "grasp", target)["verified"]
    plan = core.plan_motion("arm_0", dest, "place")
    core.exec_motion("arm_0", plan["plan_id"])
    core.exec_gripper("arm_0", "open")
    core.lift("arm_0")
    core.verify_physical_state("arm_0", "agentview", "done", target, dest)
    assert dispatcher.on_stop()["ok"]
    assert core.adapter.evaluate_objective_success()


def test_empty_grasp_and_permissions(tools):
    core, dispatcher = tools
    target = locate(core, "red cube")
    core.exec_gripper("arm_0", "close")
    with pytest.raises(ToolError, match="EXC_EMPTY_GRASP"):
        core.verify_physical_state("arm_0", "agentview", "grasp", target)
    dispatcher.state_id = "FIND_OBJECT"
    dispatcher.allowed_tools = ("perc_detect_target", "perc_project_3d")
    result = dispatcher.call("recov_reset_safe", {"arm_id": "arm_0"})
    assert result["error"] == "EXC_UNAUTHORIZED_TOOL"
    assert not dispatcher.on_stop()["ok"]
    assert "evaluate_objective_success" not in str(tool_schemas())
    assert len(tool_schemas()) == 9


def test_recovery_clamps_and_workspace(tools):
    import numpy as np

    from harness_rua.core.types import ExecStatus, ExecutionResult, Pose3D
    from harness_rua.tools.tier2_recovery import RecoveryTools

    core, dispatcher = tools
    captured = []
    original = core.adapter.step_cartesian_delta
    core.adapter.step_cartesian_delta = lambda arm_id, delta, token: (
        captured.append(delta) or ExecutionResult(status=ExecStatus.SUCCESS)
    )
    try:
        RecoveryTools(core).recov_move_delta("arm_0", [1, 1, 1], [90, 90, 90], "tool")
        assert isinstance(captured[0], Pose3D) and captured[0].frame_id == "tool"
        assert np.linalg.norm(captured[0].xyz) <= 0.08000001
        assert np.linalg.norm(captured[0].rpy_degrees()) <= 30.000001
    finally:
        core.adapter.step_cartesian_delta = original
    target = locate(core, "red cube")
    with pytest.raises(ToolError, match="EXC_OUT_OF_WORKSPACE"):
        core.plan_motion("arm_0", target, "grasp", [2, 0, 0])


def test_place_compensates_measured_attachment_in_tcp_frame(tools):
    import numpy as np
    from scipy.spatial.transform import Rotation

    from harness_rua.core.types import Pose3D

    core, _ = tools
    target, dest = locate(core, "red cube"), locate(core, "green zone")
    core.world.objects[target].status = "held"
    offset = Pose3D(xyz=(0.03, 0.01, -0.05), frame_id="ee_tcp")
    core.world.grasp_offsets_tcp[target] = offset
    quat = tuple(Rotation.from_euler("z", 90, degrees=True).as_quat())
    core.adapter.profile.default_grasp_quat_xyzw = quat
    plan = core.plan_motion("arm_0", dest, "place")
    release = core.world.cached_plans[plan["plan_id"]][-1]
    object_at_release = np.array(release.xyz) + Rotation.from_quat(quat).apply(offset.xyz)
    np.testing.assert_allclose(
        object_at_release[:2], core.world.objects[dest].center_pose_world.xyz[:2]
    )
    assert object_at_release[2] >= core.world.objects[dest].pose_world.xyz[2] + 0.019
