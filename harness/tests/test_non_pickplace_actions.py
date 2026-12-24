"""Contact safety and routing contracts; deterministic unit doubles are not task scores."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from harness_rua.adapters.agent import ScriptedAdapter
from harness_rua.adapters.base import EmbodimentProfile
from harness_rua.core.transform import TransformManager
from harness_rua.core.types import ArmState, CameraFrame, ExecStatus, ExecutionResult, Pose3D
from harness_rua.core.world_state import TaskStep, TrackedObject3D, WorldState
from harness_rua.tools.registry import tool_schemas
from harness_rua.tools.tier1_core import (
    ColorHeuristicDetector,
    CoreTools,
    InteractionVerification,
    ToolError,
    VLMDetector,
)
from harness_rua.tools.tier2_recovery import RecoveryTools


@contextmanager
def raises_code(code):
    with pytest.raises(ToolError) as caught:
        yield
    assert caught.value.code == code


class RecordingAdapter(ScriptedAdapter):
    """Records commanded poses/gripper state without simulating contact physics."""

    def __init__(self):
        super().__init__()
        self.profile = EmbodimentProfile()
        self.pose = Pose3D(xyz=(0, -0.18, 0.25))
        self.width = 0.09
        self.trace = []
        self.fail_motion = None
        self.motion_count = 0

    def get_arm_state(self, arm_id="arm_0"):
        return ArmState(arm_id=arm_id, tcp_pose_world=self.pose, gripper_width_m=self.width)

    def sync_transforms(self, tm):
        tm.set_transform("arm_base", "ee_tcp", self.pose.to_matrix(), is_dynamic=True)

    def get_camera_frame(self, camera_id):
        return CameraFrame(
            camera_id,
            np.zeros((16, 16, 3), np.uint8),
            np.ones((16, 16), np.float32),
            np.eye(3),
            np.eye(4),
            0,
        )

    def follow_waypoints(self, arm_id, waypoints, cancel_token=None):
        self.motion_count += 1
        if self.motion_count == self.fail_motion:
            return ExecutionResult(status=ExecStatus.COLLISION)
        for pose in waypoints:
            self.trace.append(("motion", pose, self.width))
            self.pose = pose
        return ExecutionResult(status=ExecStatus.SUCCESS, substeps=len(waypoints))

    def set_gripper(self, arm_id, open_ratio):
        self.width = 0.09 if open_ratio else 0.02
        self.trace.append(("gripper", open_ratio, self.pose))
        return ExecutionResult(status=ExecStatus.SUCCESS)


def tracked(name, xyz=(0.1, 0, 0.1)):
    return TrackedObject3D(
        object_id=name,
        label=name,
        pose_world=Pose3D(xyz=xyz),
        size_xyz=(0.04, 0.04, 0.04),
        source_camera="agentview",
    )


@pytest.fixture
def core():
    return CoreTools(
        RecordingAdapter(),
        TransformManager(),
        WorldState(objects={"handle": tracked("handle")}),
        ColorHeuristicDetector(),
    )


def execute(core, phase="pull_push", direction="open"):
    pid = core.plan_motion("arm_0", "handle", phase, direction=direction)["plan_id"]
    core.exec_motion("arm_0", pid)
    return pid, core.world.interaction_plans[pid]


@pytest.mark.parametrize("action,direction", [("pull_push", "open"), ("press_turn", "turn")])
def test_task_step_optional_destination(action, direction):
    step = TaskStep(step_id="0", target_name="handle", action_desc=action, direction=direction)
    assert step.dest_name is None
    assert TaskStep(step_id="1", target_name="bowl", dest_name="drawer").action_desc == "pick_place"


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"action_desc": "pick_place", "dest_name": "drawer", "direction": "open"},
        {"action_desc": "pull_push", "direction": "turn"},
        {"action_desc": "press_turn", "direction": "push_left"},
        {"action_desc": "teleport"},
    ],
)
def test_task_step_rejects_invalid_primitive(kwargs):
    with pytest.raises(ValidationError):
        TaskStep(step_id="0", target_name="handle", **kwargs)


@pytest.mark.parametrize(
    "direction,axis",
    [
        ("open", (-1, 0, 0)),
        ("close", (1, 0, 0)),
        ("push_forward", (1, 0, 0)),
        ("push_back", (-1, 0, 0)),
        ("push_left", (0, 1, 0)),
        ("push_right", (0, -1, 0)),
    ],
)
def test_horizontal_stroke_and_release_before_retreat(core, direction, axis):
    pid, plan = execute(core, direction=direction)
    poses = core.world.cached_plans[pid]
    contact = poses[plan.contact_index]
    stroke = poses[plan.stroke_start : plan.retreat_start]
    np.testing.assert_allclose([p.xyz[2] for p in stroke], contact.xyz[2])
    np.testing.assert_allclose(np.subtract(stroke[-1].xyz, contact.xyz), np.array(axis) * 0.16)
    assert all(p.frame_id == "world" for p in poses)
    assert poses[plan.retreat_start].xyz[2] == contact.xyz[2]
    assert poses[-1].xyz[2] >= core.adapter.profile.default_z_safe
    trace = core.adapter.trace
    close = next(i for i, item in enumerate(trace) if item[:2] == ("gripper", 0))
    release = next(i for i in range(close + 1, len(trace)) if trace[i][:2] == ("gripper", 1))
    # Every commanded movement while the handle/push surface is engaged stays horizontal.
    assert all(
        item[1].xyz[2] == pytest.approx(contact.xyz[2]) for item in trace[close + 1 : release]
    )
    assert all(item[2] == 0.09 for item in trace[release + 1 :] if item[0] == "motion")
    assert plan.executed and plan.released and not plan.engaged
    assert core.world.objects["handle"].status != "held"


@pytest.mark.parametrize("direction", ["press", "turn"])
def test_press_turn_geometry(core, direction):
    pid, plan = execute(core, "press_turn", direction)
    poses = core.world.cached_plans[pid]
    contact = poses[plan.contact_index]
    assert poses[plan.contact_index - 1].xyz[2] == pytest.approx(contact.xyz[2] + 0.08)
    stroke = poses[plan.stroke_start : plan.retreat_start]
    if direction == "turn":
        np.testing.assert_allclose([p.xyz for p in stroke], np.tile(contact.xyz, (len(stroke), 1)))
        delta = (
            Rotation.from_quat(stroke[-1].quat_xyzw) * Rotation.from_quat(contact.quat_xyzw).inv()
        )
        np.testing.assert_allclose(delta.as_euler("xyz", degrees=True), [0, 0, 45], atol=1e-8)
    else:
        assert stroke[-1].xyz[2] == pytest.approx(contact.xyz[2] - 0.012)
    assert plan.released and poses[-1].xyz[2] >= core.adapter.profile.default_z_safe


def test_collision_never_lifts_engaged_handle(core):
    core.adapter.fail_motion = 3  # approach and contact succeeded; horizontal stroke collides
    pid = core.plan_motion("arm_0", "handle", "pull_push")["plan_id"]
    with raises_code("COLLISION"):
        core.exec_motion("arm_0", pid)
    assert core.engaged_interaction() is not None
    before = len(core.adapter.trace)
    for operation in (
        lambda: core.lift("arm_0"),
        lambda: core.exec_motion("arm_0", pid),
        lambda: RecoveryTools(core).recov_move_delta("arm_0", [0, 0, 0.08]),
    ):
        with raises_code("EXC_INTERACTION_ENGAGED"):
            operation()
    assert len(core.adapter.trace) == before
    RecoveryTools(core).recov_reset_safe("arm_0")
    assert core.adapter.trace[before][0:2] == ("gripper", 1)
    assert core.engaged_interaction() is None


@pytest.mark.parametrize("achieved,confidence", [(False, 1), (True, 0.2), (True, 0.9)])
def test_interaction_requires_visual_state_confirmation(core, achieved, confidence):
    execute(core)
    calls = []

    def verify(*args, **kwargs):
        calls.append((args, kwargs))
        return InteractionVerification(achieved=achieved, confidence=confidence)

    core.detector = SimpleNamespace(verify_interaction=verify)
    if achieved and confidence >= 0.3:
        assert core.verify_physical_state("arm_0", "agentview", "interact", "handle")["verified"]
    else:
        with raises_code("EXC_INTERACTION_UNCONFIRMED"):
            core.verify_physical_state("arm_0", "agentview", "interact", "handle")
        assert not core.world.verified_done
    assert calls[0][1]["reference_rgb"].shape == (16, 16, 3)


@pytest.mark.parametrize("unsafe", ["closed", "low", "not_released"])
def test_hard_safety_gate_precedes_visual_call(core, unsafe):
    _, plan = execute(core)

    def unexpected(*args, **kwargs):
        pytest.fail("visual verifier must not run before physical safety gates")

    core.detector = SimpleNamespace(verify_interaction=unexpected)
    if unsafe == "closed":
        core.adapter.width = 0.02
    elif unsafe == "low":
        core.adapter.pose = Pose3D(xyz=(0, 0, 0.05))
    else:
        plan.released = False
    with raises_code("EXC_NOT_SAFE_DONE"):
        core.verify_physical_state("arm_0", "agentview", "interact", "handle")


def test_presence_cannot_confirm_interaction_and_new_plan_invalidates_result(core):
    execute(core)
    with raises_code("EXC_INTERACTION_UNCONFIRMED"):
        core.verify_physical_state("arm_0", "agentview", "interact", "handle")
    core.plan_motion("arm_0", "handle", "pull_push")
    with raises_code("EXC_INTERACTION_NOT_EXECUTED"):
        core.verify_physical_state("arm_0", "agentview", "interact", "handle")


def test_invalid_stroke_rejected_before_execution(core):
    core.world.objects["handle"].pose_world = Pose3D(xyz=(-0.35, 0, 0.1))
    with raises_code("EXC_OUT_OF_WORKSPACE"):
        core.plan_motion("arm_0", "handle", "pull_push")
    assert not core.adapter.trace and not core.world.cached_plans
    core.adapter.profile.interaction_open_axis_base = (0, 0, 1)
    with pytest.raises(ValueError, match="horizontal"):
        core.plan_motion("arm_0", "handle", "pull_push")


def test_vlm_verification_receives_before_after_and_separate_purpose(core):
    class Client:
        def complete(self, messages, purpose):
            assert purpose == "verify_interact"
            assert sum(p["type"] == "image_url" for p in messages[0]["content"]) == 2
            return {"achieved": True, "confidence": 0.9, "note": "Drawer is visibly open"}

    core.detector = VLMDetector(Client())
    execute(core)
    assert core.verify_physical_state("arm_0", "agentview", "interact", "handle")["verified"]


@pytest.mark.parametrize(
    "direction,target", [("open", "middle drawer handle"), ("turn", "stove knob")]
)
@pytest.mark.parametrize("compound", [False, True])
def test_multistep_order(tmp_path, direction, target, compound):
    from test_v06_agent import call, decision, finish, run

    script = [
        decision(
            call(direction, target), plan_notes=[direction, "store"] if compound else [direction]
        )
    ]
    if compound:
        script.append(decision(call("pick_place", "bowl", destination="drawer")))
    e, r = run(tmp_path, [*script, finish()], RecordingAdapter())
    assert r["harness_done"] and [n for n, _ in e.adapter.calls] == [direction] + (
        ["pick_place"] if compound else []
    )
    assert r["llm_calls"] == 2 + compound and e.world.plan_version == 1
    assert target in str(e.llm.messages[1])


def test_static_schema_includes_interaction_primitives():
    schemas = tool_schemas()
    by_name = {s["function"]["name"]: s["function"]["parameters"] for s in schemas}
    assert by_name["plan_motion"]["properties"]["phase"]["enum"] == [
        "grasp",
        "place",
        "pull_push",
        "press_turn",
    ]
    assert by_name["verify_physical_state"]["properties"]["mode"]["enum"] == [
        "grasp",
        "done",
        "interact",
    ]
    assert len(schemas) == 9 and schemas == tool_schemas()
    assert "evaluate_objective_success" not in str(schemas)


def test_jammed_release_preserves_contact_and_prevents_retreat(core):
    original = core.adapter.set_gripper

    def jammed(arm_id, open_ratio):
        if open_ratio and core.engaged_interaction() is not None:
            return ExecutionResult(status=ExecStatus.SUCCESS)  # command accepted, fingers jammed
        return original(arm_id, open_ratio)

    core.adapter.set_gripper = jammed
    pid = core.plan_motion("arm_0", "handle", "pull_push")["plan_id"]
    with raises_code("EXC_INTERACTION_RELEASE_FAILED"):
        core.exec_motion("arm_0", pid)
    assert core.engaged_interaction() is not None
    assert core.adapter.motion_count == 3  # approach, contact and stroke only; no retreat or lift
    assert not core.world.interaction_plans[pid].released


def test_hard_gate_requires_actual_retreat_position(core):
    execute(core)
    core.adapter.pose = Pose3D(xyz=(0.3, 0.3, 0.25))
    with raises_code("EXC_NOT_SAFE_DONE"):
        core.verify_physical_state("arm_0", "agentview", "interact", "handle")


def test_interaction_completion_receives_instruction_for_on_off_semantics(core):
    core.world.instruction = "Turn off the stove"

    def verify(*args, **kwargs):
        assert kwargs["instruction"] == "Turn off the stove"
        return InteractionVerification(achieved=False, confidence=1, note="Still on")

    core.detector = SimpleNamespace(verify_interaction=verify)
    execute(core, "press_turn", "turn")
    with raises_code("EXC_INTERACTION_UNCONFIRMED"):
        core.verify_physical_state("arm_0", "agentview", "interact", "handle")


def test_interaction_invalidates_cached_destination_geometry(core):
    core.world.objects["drawer interior"] = tracked("drawer interior")
    core.detector = SimpleNamespace(
        verify_interaction=lambda *args, **kwargs: InteractionVerification(
            achieved=True, confidence=1
        )
    )
    execute(core)
    core.verify_physical_state("arm_0", "agentview", "interact", "handle")
    assert core.world.objects["handle"].status == "interacted"
    assert core.world.objects["drawer interior"].status == "stale"
