import json

import numpy as np
import pytest
from test_contact_and_placement import setup_core
from test_grasp_recovery import setup_engine
from test_v04_task_skills import add

from harness_rua.core import planning
from harness_rua.core.event_log import EventLogger
from harness_rua.core.skills import motion_signature, prior_failure
from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import TaskStep
from harness_rua.tools.motion_request import MotionRequest
from harness_rua.tools.registry import ToolDispatcher, tool_schemas
from harness_rua.tools.tier1_core import ToolError


def rack():
    c = setup_core()
    add(c, "held", (0.4, 0, 0.08), (0.046, 0.045, 0.16), status="held")
    add(
        c,
        "support",
        (0.46, 0.10, 0.09),
        (0.30, 0.035, 0.04),
        "support_region",
        wide_axis_world=(1.0, 0.0),
    )
    return c


def pushing():
    c = setup_core()
    add(c, "flat", (0.32, -0.16, 0.015), (0.10, 0.10, 0.022))
    add(c, "goal", (0.55, 0.14, 0.01), (0.15, 0.15, 0.01), "relative_support_region")
    c.push_ref = "flat"
    return c


def test_raise_cannot_silently_reuse_cradle():
    c = rack()
    with pytest.raises(ToolError, match="offset_xyz"):
        c.plan_motion("arm_0", "support", "place", offset_xyz=[0.0, 0.0, 0.05])
    assert not c.world.cached_plans


def test_supported_offset_changes_release_and_exit():
    c = rack()
    old, new = [
        c.plan_motion("arm_0", "support", "place", offset_xyz=[v, 0.0, 0.0]) for v in (0.0, 0.05)
    ]
    for key in ["plan_id", "exit_plan"]:
        for a, b in zip(c.world.cached_plans[old[key]], c.world.cached_plans[new[key]]):
            assert np.subtract(b.xyz, a.xyz) == pytest.approx([0.05, 0.0, 0.0])


def test_push_offset_is_not_destination():
    c = pushing()
    with pytest.raises(ToolError, match="offset_xyz"):
        c.plan_motion("arm_0", "goal", "place", offset_xyz=[-0.025, 0.0, 0.0])


def test_reobserved_push_changes_entry():
    c = pushing()
    old = c.plan_motion("arm_0", "goal", "place")
    new = c.plan_motion("arm_0", "goal", "place", contact_side="left")
    assert new["contact"]["xyz"] != old["contact"]["xyz"]
    assert new["contact_side"] == "left"


def test_transfer_zero_yaw_and_frame():
    c = setup_core()
    add(c, "table", (0.41, 0, 0.05), (0.25, 0.25, 0.1))
    a, b, d = [
        c.plan_motion("arm_0", "table", "place", **kw)
        for kw in ({}, dict(offset_xyz=[0, 0, 0]), dict(wrist_yaw_deg=30, offset_xyz=[0.05, 0, 0]))
    ]
    assert a["tcp_goal"] == b["tcp_goal"]
    assert d["effective"]["wrist_yaw_deg"] == 30
    assert d["tcp_goal"]["quat_xyzw"] != a["tcp_goal"]["quat_xyzw"]
    assert d["tcp_goal"]["xyz"][0] == pytest.approx(0.46)
    t = Pose3D.from_rpy_degrees((3, 4, 5), (0, 0, 90)).to_matrix()
    c.tm.set_transform("world", "base_link", t, is_dynamic=True)
    r = MotionRequest(target_ref="table", phase="place", frame="world", offset_xyz=[0.05, 0, 0])
    assert r.vector(c.tm, "arm_base") == pytest.approx([0, -0.05, 0])
    schema = next(
        x["function"]["parameters"]
        for x in tool_schemas()
        if x["function"]["name"] == "plan_motion"
    )
    assert schema["properties"]["frame"]["enum"] == ["arm_base", "world"]


@pytest.mark.parametrize(
    "kw",
    [
        dict(frame="tool"),
        dict(offset_xyz=[0, 1]),
        dict(offset_xyz=[0, float("nan"), 0]),
        dict(wrist_yaw_deg=float("inf")),
    ],
)
def test_invalid_motion(tmp_path, kw):
    c = rack()
    log = EventLogger(tmp_path / "events.jsonl")
    try:
        d = ToolDispatcher(c, log)
        d.allowed_tools = ("plan_motion",)
        res = d.call("plan_motion", dict(arm_id="arm_0", phase="place", target_ref="support", **kw))
        assert not res["ok"] and not res["motion_audit"]["rejected"]["applied"]
        assert not c.world.cached_plans
        json.dumps(log.events, allow_nan=False)
    finally:
        log.close()


def test_cradle_required_optional_and_occupied():
    c = rack()
    for kw in (dict(offset_xyz=[0, 0.02, 0]), dict(wrist_yaw_deg=5), dict(contact_side="right")):
        with pytest.raises(ToolError, match=next(iter(kw))):
            c.plan_motion("arm_0", "support", "place", **kw)
    plan = c.plan_motion("arm_0", "support", "place", wrist_yaw_deg=10, prefer_yaw=True)
    assert plan["unmet_preferences"] == ["wrist_yaw_deg"]
    add(c, "protected", (0.55, 0.10, 0.09), (0.04, 0.04, 0.04), status="placed")
    with pytest.raises(ToolError, match="occupied"):
        c.plan_motion("arm_0", "support", "place", offset_xyz=[0.05, 0, 0])


@pytest.mark.parametrize("enclosed", [True, False])
def test_aperture_and_hinge_rejections(enclosed):
    c = setup_core()
    add(c, "held", (0.35, 0, 0.09), (0.11, 0.03, 0.134), status="held")
    add(
        c,
        "slot",
        (0.47, 0.08, 0.09),
        (0.0555, 0.124, 0.12),
        "container_region",
        enclosed_overhead=enclosed,
    )
    with pytest.raises(ToolError, match="offset_xyz"):
        c.plan_motion("arm_0", "slot", "place", offset_xyz=[0, 0, 0.01])
    c.world.objects.clear()
    add(
        c,
        "panel",
        (0.4, -0.10, 0.14),
        (0.02, 0.15, 0.18),
        "articulated_door",
        hinge_axis_world=(0, 0, 1),
        hinge_pivot_world=(0.4, 0.05, 0.14),
        lever_contact_world=(0.4, -0.10, 0.14),
    )
    with pytest.raises(ToolError, match="travel_m"):
        c.plan_motion("arm_0", "panel", "pull_push", direction="close", travel_m=0.1)
    assert not c.world.cached_plans


def test_path_equivalence_and_changes():
    c = pushing()
    pid = c.plan_motion("arm_0", "goal", "place")["plan_id"]
    old = motion_signature(c, pid)
    path = c.world.cached_plans[pid]
    c.world.active_camera = "wrist"
    pt = path[1]
    path[1] = Pose3D(xyz=np.add(pt.xyz, [1e-6, 0, 0]), quat_xyzw=-np.array(pt.quat_xyzw))
    assert prior_failure([old], motion_signature(c, pid))
    path[1] = Pose3D.from_rpy_degrees(pt.xyz, (1, 2, 3))
    assert not prior_failure([old], motion_signature(c, pid))
    path[1] = pt
    c.plan_meta[pid]["grip_before_contact"] = False
    assert not prior_failure([old], motion_signature(c, pid))
    c.plan_meta[pid]["grip_before_contact"] = True
    c.world.objects["goal"].pose_world = Pose3D(xyz=(0.51, 0.14, 0.01))
    assert not prior_failure([old], motion_signature(c, pid))


def test_failed_dispatch_not_replayed(tmp_path):
    c = pushing()
    log = EventLogger(tmp_path / "events.jsonl")
    try:
        c.adapter.fail_motion = 1
        d = ToolDispatcher(c, log)
        d.allowed_tools = ("plan_motion", "exec_motion")
        ids = []
        for i in range(2):
            p = d.call("plan_motion", dict(arm_id="arm_0", phase="place", target_ref="goal"))
            ids.append(p["motion_audit"]["action_request_id"])
            r = d.call("exec_motion", dict(arm_id="arm_0", plan_id=p["data"]["plan_id"]))
            a = r["motion_audit"]
            assert a["action_request_id"] == ids[-1]
            assert r["error"] == ("COLLISION" if i == 0 else "EXC_NO_PROGRESS")
            assert a["dispatched"] == (i == 0)
            assert ("observed" in a) == ("executed" in a) == (i == 0)
        assert ids[0] != ids[1] and c.adapter.motion_count == 1
    finally:
        log.close()


def push_engine(tmp_path):
    args = dict(arm_id="arm_0", phase="place", target_ref="goal", contact_side="left")
    e, log = setup_engine(
        tmp_path,
        [dict(tool_calls=[dict(name="plan_motion", arguments=args)], transition="FIND_OBJECT")],
    )
    c = pushing()
    e.world.objects = c.world.objects
    e.adapter.profile = c.adapter.profile
    e.world.task_plan = [
        TaskStep(step_id="0", target_name="flat", dest_name="goal", action_desc="planar_push")
    ]
    e.core.push_ref = e.target_ref = "flat"
    e.dest_ref = "goal"
    e.state_id = "PLACE_EXECUTE"
    e.plan_id = "previous"
    e.world.cached_plans[e.plan_id] = [e.adapter.pose]
    e.world.objects["goal"].anchor_ref = "base"
    return e, log


@pytest.mark.parametrize("issue", ["stale", "binding", "budget", "ok"])
def test_reobserve_push_intent(tmp_path, issue):
    e, log = push_engine(tmp_path)
    try:
        e.state_id = e._recover(ToolError("COLLISION"))
        assert e.state_id == "FIND_OBJECT" and e.plan_id is None
        with pytest.raises(ToolError, match="STALE"):
            e.core.exec_motion("arm_0", "previous")
        if issue == "budget":
            e.max_turns = 0
            e.run()
            assert e.push_intent is None
            return
        if issue == "stale":
            with pytest.raises(ToolError, match="STALE"):
                planning.consume_push(e)
            return
        seen = []

        def observe(name):
            seen.append(name)
            e.world.objects[name].status = "observed"
            return name

        e._locate = observe
        for state in ("FIND_OBJECT", "FIND_PLACE"):
            assert e.state_id == state
            e.state_id = e._execute()
        assert seen == ["flat", "goal"]
        if issue == "binding":
            e.world.objects["flat"].gt_entity_id = "other"
            with pytest.raises(ToolError, match="binding changed"):
                planning.consume_push(e)
        else:
            assert e.state_id == "PLAN_PLACE_PATH"
            e.dispatcher.allowed_tools = ("plan_motion",)
            assert e._execute() == "PLACE_EXECUTE"
            assert e.core.plan_meta[e.plan_id]["contact_side"] == "left"
        assert planning.consume_push(e) == {}
        assert not e.adapter.motion_count
    finally:
        log.close()


def test_push_no_progress_before_gripper(tmp_path):
    e, log = push_engine(tmp_path)
    try:
        pid = e.core.plan_motion("arm_0", "goal", "place")["plan_id"]
        e.world.failure_memory.append(motion_signature(e.core, pid))
        e.plan_id = pid
        with pytest.raises(ToolError, match="Previously failed"):
            e._execute()
        assert not e.adapter.trace
        assert e._recover(ToolError("EXC_NO_PROGRESS")) == "FIND_OBJECT"
        e.world.scene_version += 1
        assert e._recover(ToolError("EXC_NO_PROGRESS")) == "SAFE_STOP"
        assert e.push_intent is None
    finally:
        log.close()
