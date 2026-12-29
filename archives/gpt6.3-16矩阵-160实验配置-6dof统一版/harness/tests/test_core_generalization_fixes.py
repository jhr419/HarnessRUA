import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_contact_and_placement import setup_core
from test_non_pickplace_actions import tracked

from harness_rua.core.goals import check_prior, relative_region, superseded
from harness_rua.core.release import disengage
from harness_rua.core.skills import SkillContext, SkillRegistry
from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import TaskStep
from harness_rua.llm.cli_backends import build_cli_prompt
from harness_rua.llm.client import request_messages
from harness_rua.llm.prompt_loader import prompt_record, render
from harness_rua.tools.geometry import section_feature
from harness_rua.tools.gt import candidates
from harness_rua.tools.registry import ToolDispatcher
from harness_rua.tools.tier1_core import ToolError
from harness_rua.tools.tier2_recovery import RecoveryTools


@pytest.mark.parametrize(
    "desc",
    [
        "black bowl in the top drawer of a cabinet",
        "black bowl on the stove",
        "black bowl from the shelf",
    ],
)
def test_subject(desc):
    scene = {
        "bowl_1": dict(category="rigid_object"),
        "stove": dict(category="support_region"),
        "drawer": dict(category="articulated_drawer"),
    }
    assert candidates(scene, desc, grasp=True) == (["bowl_1"], True)
    assert candidates(scene, "stove", grasp=True)[0] == []


def test_ambiguous_and_protected():
    scene = {name: dict(category="rigid_object") for name in ("porcelain_mug", "white_yellow_mug")}
    assert candidates(scene, "white mug", grasp=True) == (list(scene), True)
    c = setup_core()
    c.world.objects["first"] = tracked("first")
    c.world.task_plan = [
        TaskStep(
            step_id="a",
            target_name="white mug",
            dest_name="plate",
            completed=True,
            bound_target="first",
        ),
        TaskStep(step_id="b", target_name="second", dest_name="other"),
    ]
    with pytest.raises(ToolError, match="EXC_ENTITY_PROTECTED"):
        c.plan_motion("arm_0", "first", "grasp")


def test_joint_final_recheck():
    c = setup_core()
    plan = [
        TaskStep(
            step_id=str(i),
            target_name="cup",
            dest_name=f"plate{i}",
            completed=True,
            bound_target="cup",
            bound_dest=f"plate{i}",
        )
        for i in range(2)
    ]
    c.world.task_plan = plan
    c.world.verified_done = True
    e = SimpleNamespace(
        world=c.world,
        primary_arm_id="arm_0",
        step_index=1,
        _call=Mock(side_effect=ToolError("EXC_PLACE_MISSED")),
    )
    with pytest.raises(ToolError) as exc:
        check_prior(e)
    assert exc.value.code == "EXC_PRIOR_STEP_DISTURBED" and e.step_index == 0
    assert not c.world.verified_done and not plan[0].completed
    plan[1].reuse_step_id = "0"
    assert superseded(plan[0], plan[1:])


def test_relative_support():
    c = setup_core()
    f = c.adapter.get_camera_frame("agentview")
    f.cam_to_world[:2, 0] = [0, -1]
    a = tracked("plate", (0.5, 0, 0.02))
    a.gt_entity_id = "a"
    b = tracked("item")
    b.gt_entity_id = "b"
    c.world.objects["plate"] = a
    dest = relative_region(a, b, "right of", f, "right of plate")
    assert dest.pose_world.xyz == pytest.approx((0.5, -0.09, 0))
    c.adapter.list_gt_entities.return_value = [
        dict(entity_id="a", pose_world=a.pose_world),
        dict(entity_id="b", pose_world=dest.pose_world),
    ]
    c.adapter.table_support = Mock(return_value=True)
    c.adapter.stable_contact = Mock(return_value=False)
    c.gt.placed(b, dest, 0.04)
    c.adapter.table_support.return_value = False
    with pytest.raises(ToolError):
        c.gt.placed(b, dest, 0.04)


def test_disengage():
    c = setup_core()
    c.world.objects["wide"] = tracked("wide")
    c.adapter.staged_release = True
    c.adapter.release_contacts = Mock(return_value={"leftfinger"})
    c.adapter.contact_side = Mock(return_value=-1)
    c.gt.live = Mock(side_effect=[dict(pose_world=Pose3D(xyz=(0, 0, z))) for z in [0.2, 0.23]])

    def call(name, arm_id, plan_id):
        c.adapter.pose = c.world.cached_plans[plan_id][0]

    disengage(
        SimpleNamespace(
            core=c, world=c.world, primary_arm_id="arm_0", target_ref="wide", _call=call
        )
    )
    assert c.adapter.pose.xyz == pytest.approx((0.43, -0.009, 0.36))
    assert [s["stage"] for s in c.plan_meta.values()] == [
        "release_probe",
        "snag_lower",
        "snag_disengage",
    ]


def test_high_reset_and_far_rim():
    c = setup_core()
    c.adapter.pose = Pose3D(xyz=(0.54, -0.3, 0.44))
    RecoveryTools(c).recov_reset_safe("arm_0")
    assert max(e[1].xyz[2] for e in c.adapter.trace if e[0] == "motion") <= 0.38
    obj = tracked("far", (0.837, 0, 0.08))
    obj.grasp_feature = "rim"
    obj.rim_radius = 0.052
    obj.rim_center = (0.837, 0)
    obj.grasp_pose_world = Pose3D(xyz=(0.837, -0.052, 0.1))
    c.world.objects["far"] = obj
    plan = c.plan_motion("arm_0", "far", "grasp")
    assert plan["tcp_goal"]["xyz"][0] == pytest.approx(0.785)
    assert plan["skill_id"] == "rim" and plan["transit"]


def test_ring_and_side_handle():
    theta = np.arange(16) * np.pi / 8
    centers = np.vstack(
        [np.column_stack([0.04 * np.cos(theta), 0.04 * np.sin(theta), np.zeros(16)]), [0.08, 0, 0]]
    )
    result = section_feature(
        centers,
        np.tile(np.diag([0.003, 0.005, 0.045]), (17, 1, 1)),
        np.full(3, -0.045),
        np.full(3, 0.045),
        SkillRegistry().params,
        np.array([0, 1, 0]),
    )
    assert result["grasp_feature"] == "rim" and result["handle_direction"][0] > 0.95


def test_section_axis():
    centers = np.array([[0, 0, 0.02], [0, 0, 0.07], [0, 0.05, 0.07], [0, 0.06, 0.075]])
    r = np.array(
        [
            np.diag(v)
            for v in [
                [0.045, 0.045, 0.02],
                [0.025, 0.022, 0.024],
                [0.006, 0.012, 0.02],
                [0.006, 0.008, 0.018],
            ]
        ]
    )
    result = section_feature(
        centers,
        r,
        np.array([-0.045, -0.045, 0]),
        np.array([0.045, 0.07, 0.1]),
        SkillRegistry().params,
        np.array([0, 1, 0]),
    )
    assert result["grasp_feature"] == "section" and abs(result["axis_world"][0]) > 0.99
    assert (
        SkillRegistry(enabled=False).select(SkillContext("grasp", "a", "section"))["skill_id"]
        == "baseline"
    )


def test_memory_blocks_reissued_geometry():
    c = setup_core()
    c.world.objects["item"] = tracked("item", (0.4, 0, 0.1))
    dispatcher = ToolDispatcher(c, Mock())
    dispatcher.allowed_tools = ["exec_motion"]
    c.adapter.fail_motion = 1
    for error in ["COLLISION", "EXC_NO_PROGRESS"]:
        pid = c.plan_motion("arm_0", "item", "grasp")["plan_id"]
        assert dispatcher.call("exec_motion", dict(arm_id="arm_0", plan_id=pid))["error"] == error
    assert c.adapter.motion_count == 1
    pid = c.plan_motion("arm_0", "item", "grasp", offset_xyz=[0.02, 0, 0])["plan_id"]
    assert dispatcher.call("exec_motion", dict(arm_id="arm_0", plan_id=pid))["ok"]


def test_prompt_separation():
    for purpose in ["init_plan", "recovery"]:
        messages = request_messages([], purpose)
        text = build_cli_prompt(messages, [])
        assert render(purpose) in messages[0]["content"] and render(purpose) in text
        assert prompt_record(text)["prompt_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert render("recovery") not in request_messages([], "init_plan")[0]["content"]
