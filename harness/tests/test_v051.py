from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from test_contact_and_placement import setup_core
from test_grasp_recovery import setup_engine
from test_non_pickplace_actions import tracked
from test_readonly_geometry import obstacle, scene

from harness_rua.core import autonomy
from harness_rua.core.types import BBox2D, ExecStatus, ExecutionResult, Pose3D
from harness_rua.tools.readonly.geometry import region_summary
from harness_rua.tools.tier1_core import Detection, ToolError


@pytest.fixture
def engine(tmp_path):
    e, log = setup_engine(tmp_path, [])
    e.state_id = "VERIFY_GRASP"
    e.autonomous_tools_enabled = True
    e.adapter.width = 0.02
    yield e
    log.close()


def test_recovery_verify(engine):
    e = engine
    args = dict(arm_id="arm_0", camera_id="agentview", target_ref="item", mode="grasp")
    for key in ("arm_id", "camera_id", "target_ref", "mode", "dest_ref"):
        assert autonomy.denied_request(
            e, [dict(name="verify_physical_state", arguments={**args, key: "other"})]
        )
    e.llm.responses = [
        dict(
            tool_calls=[dict(name="verify_physical_state", arguments=args)], transition="FIND_PLACE"
        )
    ]
    assert e._recover(ToolError("EXC_GRASP_UNCONFIRMED")) == "FIND_PLACE"
    assert e.world.objects["item"].status == "held"


@pytest.mark.parametrize("name", ["exec_motion", "exec_gripper"])
def test_recovery_denied(engine, name):
    e = engine
    e.llm.responses = [dict(tool_calls=[dict(name=name, arguments={})])] * 3
    assert e._recover(ToolError("EXC_EMPTY_GRASP")) == "SAFE_STOP"
    assert e.llm.calls == 2 and not e.adapter.trace
    feedback = str(e.llm.messages[-1])
    assert "allowed_recovery_tools" in feedback and "denied_tool" in feedback and name in feedback


@pytest.mark.parametrize("code", [ExecStatus.TIMEOUT, ExecStatus.COLLISION, ExecStatus.UNREACHABLE])
def test_measured_failure(engine, code):
    e = engine
    e.state_id = "GRASP_EXECUTE"
    e.adapter.follow_waypoints = lambda *_: ExecutionResult(
        status=code, final_tcp_world=e.adapter.pose, final_gripper_width_m=e.adapter.width
    )
    e.world.cached_plans["test"] = [e.adapter.pose]
    with pytest.raises(ToolError) as exc:
        e.core.exec_motion("arm_0", "test")
    assert exc.value.code == code.value and not e.core.gate.uncertain and not e.token.is_cancelled
    e.llm.responses = [dict(decision="stop")]
    assert e._recover(exc.value) == "SAFE_STOP" and e.llm.calls == 1


def test_real_exception(engine):
    e = engine
    e.adapter.follow_waypoints = Mock(side_effect=ConnectionError())
    with pytest.raises(ToolError) as exc:
        e.core.command("follow_waypoints", "arm_0", [e.adapter.pose])
    assert exc.value.code == "EXC_AUTH_UNKNOWN" and e.token.is_cancelled and e.core.gate.uncertain


def test_narrow_slot_and_probe(engine):
    e = engine
    e.autonomous_tools_enabled = False
    s = scene(slot=True, angle=12)
    part, d = s.bodies
    d = d.model_copy(update=dict(size=(0.25, 0.022, 0.02)))
    s = s.model_copy(update=dict(bodies=(part, d), unknown=("partial cover",)))
    info = region_summary(s, d)[0]
    assert info["support_type"] == "cradle_slot" and info["normal"][0] != 0
    dec = autonomy.Decision(e, s, "candidate_selection")
    cid = dec.choose(None)
    assert dec.rows[cid]["provisional_unknown"]
    assert dec.checks[cid]["data"]["verdict"] == "unknown"
    assert "insufficient support footprint" not in dec.checks[cid]["unknown"]
    with pytest.raises(ToolError, match="NO_SAFE_CANDIDATE"):
        autonomy.Decision(
            e, obstacle(scene(True), (0, 0, 0.15), size=(1, 1, 1)), "candidate_selection"
        ).choose(None)


def test_final_decision(engine):
    s = scene(True)
    d = autonomy.Decision(engine, s, "candidate_selection")
    q = dict(
        name=autonomy.OBJECT, arguments=dict(target_ref="part", observation_id=s.observation_id)
    )
    engine.llm.responses = [dict(queries=[q]), dict(queries=[q]), dict(decision="select")]
    assert d.consult([dict(role="user", content=[])])["decision"] == "select"
    msg = str(engine.llm.messages[-1])
    assert "budget exhausted" in msg and "schemas" not in msg and "allowed_refs" not in msg


def test_obs_preserves_offset_and_centers():
    c = setup_core(False)
    a = c.adapter
    a.width = 0.01
    obj = tracked("obj", (0.43, 0, 0.07))
    obj.rim_center = (0.39, 0)
    obj.grasp_feature = "rim"
    dest = tracked("dest", (0.44, 0, 0.06))
    c.world.objects = {"obj": obj, "dest": dest}
    a.pose = Pose3D(xyz=(0.43, 0, 0.07))
    c.capture_grasp_offset("obj")
    prior = c.world.grasp_offsets_tcp["obj"]
    assert prior.xyz[0] == pytest.approx(-0.04)
    a.pose = Pose3D(xyz=(0.43, 0, 0.32))
    c.detector = Mock()
    c.detector.detect.return_value = Detection(
        found=True, confidence=1, bbox=BBox2D(u1=1, v1=1, u2=14, v2=14)
    )
    c.tm.estimate_object_center = Mock(return_value=Pose3D(xyz=(0.3, 0, 0.32)))
    with pytest.raises(ToolError) as failure:
        c.verify_physical_state("arm_0", "agentview", "grasp", "obj")
    assert failure.value.code == "EXC_GRASP_UNCONFIRMED"
    assert c.world.grasp_offsets_tcp["obj"] == prior
    assert c.detector.detect.call_args_list[0].args[0].camera_id == "robot0_eye_in_hand"
    c.tm.estimate_object_center.return_value = Pose3D(xyz=(0.39, 0, 0.32))
    c.verify_physical_state("arm_0", "agentview", "grasp", "obj")
    pid = c.plan_motion("arm_0", "dest", "place")["plan_id"]
    release = c.world.cached_plans[pid][-1]
    goal = release.to_matrix() @ prior.to_matrix()
    assert np.linalg.norm(goal[:2, 3] - np.array(dest.pose_world.xyz[:2])) < 0.015
    a.list_gt_entities.assert_not_called()


def test_cap_query_instead_of_killing_decision(engine):
    s = scene(True)
    d = autonomy.Decision(engine, s, "candidate_selection")
    ans = d.query(
        "model", autonomy.PLAN, dict(step_ref="step", observation_id=s.observation_id, limit=12)
    )
    assert 0 < len(ans["data"]["candidates"]) <= 4


@pytest.mark.parametrize("delta", [0.0, 0.012])
def test_release_requires_stationary_center(delta):
    from harness_rua.tools.observed_geometry import stable_center

    core = setup_core(False)
    a = core.adapter
    a.hold_position = Mock()
    before = a.get_camera_frame("agentview")
    after = a.get_camera_frame("agentview")
    after = replace(after, timestamp=1)
    a.get_camera_frame = Mock(return_value=after)
    pose = Pose3D(xyz=(0, 0, 0.05))
    core.tm.estimate_object_center = Mock(return_value=Pose3D(xyz=(delta, 0, 0.05)))
    args = (core, before, None, tracked("object"), pose, np.zeros(3), 0.018)
    if delta:
        with pytest.raises(ToolError, match="shift"):
            stable_center(*args)
    else:
        assert stable_center(*args)["settling_shift_m"] == 0
    a.list_gt_entities.assert_not_called()
