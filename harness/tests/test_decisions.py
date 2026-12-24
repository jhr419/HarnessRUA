import json
from types import SimpleNamespace

import pytest
from test_grasp_recovery import setup_engine
from test_non_pickplace_actions import execute, tracked
from test_v06_agent import Result, ScriptedAdapter, call, decision, finish, run

from harness_rua.core import planning
from harness_rua.core.types import Pose3D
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


def test_plan_revision_after_failure(tmp_path):
    a = ScriptedAdapter([Result(status="failed", model_view={"error": "unreachable"})])
    initial = decision(call("pick", "payload"), plan_notes=["direct"])
    revised = decision(
        call("move", "home"),
        plan_notes=["retreat", "retry"],
        alternatives=["repeat"],
        rejected_reasons=["unreachable"],
        evidence_refs=["e3"],
    )
    e, r = run(tmp_path, [initial, revised, finish()], a)
    assert e.world.plan_version == 2 and e.world.plan_notes == revised["plan_notes"]
    assert [
        e.store.load(k)["notes"] for k, v in e.store.records.items() if v["kind"] == "plan"
    ] == [initial["plan_notes"], revised["plan_notes"]]
    assert r["protocol_errors"] == 0


def test_reject_wrong_phase_stale_or_unbound(tmp_path):
    e, r = run(tmp_path, [decision(call("pick", "x")), finish("e1"), finish("bogus")])
    assert (
        not r["harness_done"]
        and sum(ev.get("action") == "finish_rejected" for ev in e.logger.events) == 2
    )


def test_place_handoff_preserves_grasp(tmp_path):
    e, r = run(
        tmp_path,
        [
            decision(call("pick", "item")),
            decision(call("inspect_region_geometry", "shelf")),
            decision(call("place", "shelf")),
            finish(),
        ],
    )
    assert (
        '"held":"item"' in str(e.llm.messages[2])
        and e.world.scene["item"] == "shelf"
        and r["harness_done"]
    )


def test_review_insert_temporary_and_preserve_completed(tmp_path):
    e, r = run(
        tmp_path,
        [
            decision(call("pick_place", "a", destination="final")),
            decision(call("pick_place", "b", destination="stage")),
            decision(call("open", "door")),
            decision(call("pick_place", "b", destination="inside")),
            finish(),
        ],
    )
    assert e.world.scene == {"a": "final", "b": "inside", "door": "open"} and r["harness_done"]


def test_plan_notes_cannot_change_facts(tmp_path):
    e, r = run(
        tmp_path, [decision(call("pick", "item"), plan_notes=["Released everything"]), finish()]
    )
    assert not r["harness_done"] and e.world.robot["held"] == "item"
    assert e.world.instruction in e.llm.messages[-1][0]["content"]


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
    ref = engine.store.save("geometry", {}, ["handle"])
    engine.world.advance({"changed_entities": ["handle"]})
    assert not engine.store.valid(ref)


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


def test_stall_evidence(tmp_path):
    a = ScriptedAdapter(
        [
            Result(
                status="failed",
                model_view={"error": "stall"},
                measured={"phase": "approach", "deviation": 0.03, "waypoint": 0},
            )
        ]
    )
    e, r = run(tmp_path, [decision(call("move", "home")), finish()], a)
    assert e.world.failed_attempts[0]["deviation"] == 0.03 and "approach" in str(e.llm.messages[1])
    assert e.store.load("e2")["measured"]["waypoint"] == 0


@pytest.mark.parametrize("mode", ["M00", "M01", "M10", "M11"])
def test_ablation_switches(tmp_path, mode):
    e, r = run(
        tmp_path,
        [
            decision(call("open", "handle")),
            decision(call("pick_place", "item", destination="inside")),
            finish(),
        ],
        mode=mode,
    )
    assert r["llm_calls"] == 3 and len({msg[0]["content"] for msg in e.llm.messages}) == 1
    assert "verify_task" not in str(e.llm.messages)


def test_invalid_stage_repaired_before_motion(tmp_path):
    e, r = run(
        tmp_path,
        [
            decision(call("pick_place", "part")),
            decision(call("pick_place", "part", destination="table")),
            finish(),
        ],
    )
    assert (
        r["protocol_errors"] == 1 and len(e.adapter.calls) == 1 and e.world.scene["part"] == "table"
    )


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
