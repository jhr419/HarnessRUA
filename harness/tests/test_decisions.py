import json
from types import SimpleNamespace

import pytest
from test_grasp_recovery import setup_engine
from test_non_pickplace_actions import execute, tracked

from harness_rua.core import planning
from harness_rua.core.types import ExecStatus, ExecutionResult, Pose3D
from harness_rua.core.world_state import TaskStep
from harness_rua.llm.cli_backends import public_metadata
from harness_rua.llm.spec import resolve_llm_spec
from harness_rua.tools.tier1_core import InteractionVerification, ToolError


@pytest.fixture
def engine(tmp_path):
    e, log = setup_engine(tmp_path, [])
    e.dynamic_review = True
    yield e
    log.close()


def test_cli_public_summary_and_effort():
    lines = [
        {"type": "item.completed", "item": {"type": "reasoning", "text": "Summary"}},
        {"type": "item.completed", "item": {"type": "raw_reasoning", "text": "discard"}},
        {"type": "turn.completed", "usage": {"reasoning_output_tokens": 31}},
    ]
    assert public_metadata("\n".join(map(json.dumps, lines))) == dict(
        reasoning_summary=["Summary"], usage={"reasoning_output_tokens": 31}
    )
    assert resolve_llm_spec("codex-cli").reasoning_effort == "high"
    assert resolve_llm_spec("codex-cli", reasoning_effort="medium").reasoning_effort == "medium"


def test_recovery_plan_adopted_once(engine):
    e = engine
    e.world.task_plan = [
        TaskStep(step_id="0", action_desc="pull_push", target_name="item", direction="push_left")
    ]
    args = dict(
        target_ref="item",
        arm_id="arm_0",
        phase="pull_push",
        direction="push_left",
        travel_m=0.12,
        offset_xyz=[0.015, -0.025, 0.006],
    )
    e.llm.responses = [
        dict(tool_calls=[dict(name="plan_motion", arguments=args)], transition="PLAN_GRASP_PATH")
    ]
    e.state_id = "GRASP_EXECUTE"
    e.state_id = e._recover(ToolError("TIMEOUT"))
    assert e.state_id == "GRASP_EXECUTE"
    assert e.plan_id == "plan_0"
    e.dispatcher.state_id = e.state_id
    e.dispatcher.allowed_tools = e.states[e.state_id].allowed_tools
    assert e._execute() == "VERIFY_DONE"
    calls = [v["call"] for v in e.logger.events if v["type"] == "ToolEvent"]
    assert [v["name"] for v in calls] == ["plan_motion", "exec_motion"]
    assert calls[1]["arguments"]["plan_id"] == "plan_0"
    assert any(v.get("action") == "adopt_plan" for v in e.logger.events)


def test_reject_wrong_phase_stale_or_unbound(engine):
    args = dict(target_ref="item", arm_id="arm_0", phase="grasp")
    for change in [dict(phase="place"), dict(target_ref="another"), dict(arm_id="other")]:
        with pytest.raises(ToolError, match="MISMATCH"):
            planning.validate_adoption(engine, args | change, "PLAN_GRASP_PATH")
    engine.world.objects["item"].pose_valid = False
    with pytest.raises(ToolError, match="STALE"):
        planning.validate_adoption(engine, args, "PLAN_GRASP_PATH")


def test_place_handoff_preserves_grasp(engine):
    engine.world.objects["item"].status = "held"
    engine.adapter.width = 0.03
    engine.dest_ref = "dest"
    engine.world.objects["dest"] = tracked("dest")
    args = dict(target_ref="dest", arm_id="arm_0", phase="place", offset_xyz=[0, 0, 0.012])
    engine.llm.responses = [
        dict(tool_calls=[dict(name="plan_motion", arguments=args)], transition="PLAN_PLACE_PATH")
    ]
    assert engine._recover(ToolError("TIMEOUT")) == "PLACE_EXECUTE"
    assert engine.plan_id == "plan_0" and engine.adapter.width == 0.03


def test_review_insert_temporary_and_preserve_completed(engine):
    old = engine.world.task_plan[0]
    done = TaskStep(step_id="done", target_name="other", dest_name="goal", completed=True)
    engine.world.task_plan = [done, old]
    engine.step_index = 1
    engine.llm.responses = [
        dict(
            decision="replan",
            remaining_steps=[
                dict(
                    step_id="stage", target_name="item", dest_name="shelf", persistence="temporary"
                ),
                old.model_dump() | dict(reuse_step_id="stage"),
            ],
        )
    ]
    assert planning.review(engine) == "FIND_OBJECT"
    assert engine.world.task_plan[0].completed
    assert engine.world.task_plan[2].reuse_step_id == "stage"
    assert engine.target_ref is None and engine.replans == 1


def test_goal_changes_and_held_replan_blocked(engine):
    old = engine.world.task_plan[0]
    with pytest.raises(ToolError, match="GOAL_CHANGED"):
        planning.revise(
            engine, dict(remaining_steps=[old.model_dump() | dict(dest_name="wrong")]), "review"
        )
    engine.world.objects["item"].status = "held"
    with pytest.raises(ToolError, match="UNSAFE_REPLAN"):
        planning.revise(engine, {}, "review")
    assert engine.world.task_plan == [old]


def test_gt_refresh_and_obs_invalidation(engine):
    c = engine.core
    c.world.objects["handle"] = tracked("handle")
    execute(c)
    live = Pose3D(xyz=(0.1, 0.155, 0.1))
    c.gt = SimpleNamespace(
        interaction=lambda *_: InteractionVerification(
            achieved=True, confidence=1, note="verified"
        ),
        live=lambda _: dict(pose_world=live),
    )
    c.verify_physical_state("arm_0", "agentview", "interact", target_ref="handle", direction="open")
    obj = c.world.objects["handle"]
    assert obj.pose_world == live and obj.pose_valid and obj.pose_version == 1
    obj.pose_valid = False
    msg = engine.context.rebuild("LLM_RECOVERY", recovery=True)
    assert "handle: pose=unknown" in msg[-1]["content"][1]["text"]


def test_scene_forecast_and_obs_isolation(engine):
    c = engine.core
    frame = engine.adapter.get_camera_frame("agentview")

    def row(xyz):
        return dict(category="fixture", pose_world=Pose3D(xyz=xyz), size_xyz=(0.1, 0.1, 0.05))

    scene = dict(
        handle=row((0, 0, 0.2))
        | dict(
            region_id="drawer",
            joint_qpos=0,
            joint_range=(-0.16, 0),
            opening_sign=-1,
            outward_normal_base=(0, 1, 0),
        ),
        drawer=row((0, -0.05, 0.2)),
        payload=row((0, 0.15, 0.05)) | dict(movable=True),
    )
    c.gt = SimpleNamespace(scene=lambda: scene)
    assert planning.scene_evidence(c, frame)["entities"]["handle"][
        "potential_overhead_obstructions_for"
    ] == ["payload"]
    c.gt = None
    assert "entities" not in planning.scene_evidence(c, frame)


def test_clipping_and_stall_evidence(engine):
    e = engine
    e.adapter.step_cartesian_delta = lambda *_: ExecutionResult(
        status=ExecStatus.COLLISION, message="Waypoint 0 stalled", position_error_m=0.03
    )
    e.adapter.motion_target = dict(waypoint_index=0, target_world={"xyz": [1, 2, 3]})
    e.dispatcher.allowed_tools = ("recov_move_delta",)
    r = e.dispatcher.call("recov_move_delta", dict(arm_id="arm_0", dxyz_m=[0.16, 0, 0]))
    assert r["applied_delta"]["dxyz_m"] == [0.08, 0, 0]
    msg = e.context.rebuild("LLM_RECOVERY", recovery=True)
    payload = json.loads(msg[-1]["content"][0]["text"])
    res = payload["trace"][-1]["result"]
    assert res["motion_evidence"]["failure_kind"] == "controller_stall"
    assert res["execution"]["position_error_m"] == 0.03
    assert res["motion_evidence"]["waypoint_index"] == 0


@pytest.mark.parametrize("foresight", [False, True])
@pytest.mark.parametrize("review", [False, True])
def test_ablation_switches(engine, foresight, review):
    engine.foresight = foresight
    engine.dynamic_review = review
    engine.llm.responses = [
        dict(
            task_plan=[
                dict(step_id="0", action_desc="pull_push", target_name="item", direction="open"),
                dict(step_id="1", target_name="other", dest_name="area"),
            ]
        ),
        dict(decision="continue"),
    ]
    assert engine._execute() == "FIND_OBJECT"
    parts = engine.llm.messages[0][-1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == (2 if foresight else 1)
    engine.state_id = "VERIFY_DONE"
    engine._call = lambda *a, **kw: {"verified": True}
    assert engine._execute() == "FIND_OBJECT"
    assert engine.llm.calls == 1 + int(review)


def test_invalid_stage_repaired_before_motion(engine):
    engine.core.gt = SimpleNamespace()
    engine.staging_supports = {"item": ["shelf"]}
    stage = dict(step_id="a", target_name="item", dest_name="unknown", persistence="temporary")
    final = dict(step_id="b", target_name="item", dest_name="goal", reuse_step_id="a")
    engine.llm.responses = [
        dict(task_plan=[stage, final]),
        dict(task_plan=[stage | {"dest_name": "shelf"}, final]),
    ]
    steps, _ = planning.initial_plan(engine, [dict(role="user", content=[])])
    assert steps[0].dest_name == "shelf" and engine.adapter.motion_count == 0
    assert engine.logger.events[-1]["action"] == "rejected"


def test_realistic_joint_refresh_keeps_initial_reference(engine):
    from harness_rua.tools.gt import GroundTruth

    c = engine.core
    obj = tracked("handle")
    obj.joint_qpos = 0
    obj.opening_sign = -1
    obj.gt_entity_id = "part"
    obj.category = "articulated_drawer"
    obj.outward_normal_base = (1, 0, 0)
    c.world.objects["handle"] = obj
    live = dict(entity_id="part", pose_world=Pose3D(xyz=(0.1, 0.155, 0.1)), joint_qpos=-0.155)
    c.adapter.list_gt_entities = lambda: [live]
    c.gt = GroundTruth(c)
    execute(c)
    c.verify_physical_state("arm_0", "agentview", "interact", "handle", direction="open")
    assert obj.joint_qpos == -0.155 and obj.pose_world.xyz[1] == 0.155
    assert c.gt.interaction(obj, "open").achieved
    live["joint_qpos"] = 0
    assert not c.gt.interaction(obj, "open").achieved


def test_contact_screen_distinguishes_insertion(tmp_path):
    from harness_rua.runner.decision_audit import lift_contacts

    def event(sid, name, t, **args):
        return dict(
            type="ToolEvent",
            state_id=sid,
            call=dict(name=name, arguments=args),
            sim_time_s=t,
            result=dict(ok=True, data=dict(gt_entity_id="cup")),
        )

    events = [
        event("FIND_OBJECT", "perc_project_3d", 0),
        event("GRASP_EXECUTE", "exec_gripper", 1, action="close"),
        event("GRASP_EXECUTE", "exec_motion", 3),
    ]
    path = tmp_path / "physics.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                dict(
                    step=i,
                    sim_time_s=i,
                    contacts=[["cup_main", "gripper_finger"], ["cup_main", other]],
                )
            )
            for i, other in enumerate(["table", "plate", "plate", "panel", "drawer_base"])
        )
    )
    assert lift_contacts(events, path) == [dict(step=3, entity="cup", contact="panel")]


@pytest.mark.parametrize(
    "stable,dx,bottom,accepted",
    [
        (True, 0.0055, 0.00147, True),
        (False, 0.0055, 0.00147, False),
        (True, 0.05, 0.00147, False),
        (True, 0.005, 0.06, False),
        (True, 0, -0.01, False),
    ],
)
def test_named_support_requires_geometry_and_correct_contact(engine, stable, dx, bottom, accepted):
    from harness_rua.tools.gt import GroundTruth

    c = engine.core
    obj = tracked("payload")
    obj.gt_entity_id = "payload"
    dest = tracked("region")
    dest.gt_entity_id = "region"
    region = Pose3D(xyz=(0, 0, 1.12652))
    scene = [
        dict(
            entity_id="payload",
            body_origin=(0.005, 0.002, 1.1264),
            pose_world=Pose3D(xyz=(dx, 0.002, 1.12652 + 0.02527 + bottom)),
            size_xyz=(0.107, 0.107, 0.05054),
        ),
        dict(
            entity_id="region",
            category="support_region",
            support_owner="fixture",
            pose_world=region,
            center_pose_world=region,
            size_xyz=(0.25, 0.189, 0.00294),
        ),
    ]
    c.adapter.list_gt_entities = lambda: scene
    c.adapter.stable_contact = lambda first, second: (
        stable and (first, second) == ("payload", "fixture")
    )
    gt = GroundTruth(c)
    if accepted:
        assert gt.placed(obj, dest, 0.03)[0] == scene[0]["pose_world"]
    else:
        with pytest.raises(ToolError, match="center delta"):
            gt.placed(obj, dest, 0.03)
