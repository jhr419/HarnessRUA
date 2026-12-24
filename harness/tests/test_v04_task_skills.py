"""Synthetic geometry fixtures. Neither benchmark names nor task IDs are needed."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_contact_and_placement import setup_core

from harness_rua.core.goals import relative_region
from harness_rua.core.skills import SkillRegistry
from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import TaskStep, TrackedObject3D
from harness_rua.tools import task_skills as ts
from harness_rua.tools.geometry import footprint
from harness_rua.tools.gt import candidates
from harness_rua.tools.tier1_core import ToolError


def add(core, key, xyz, size, category="rigid_object", **kwargs):
    item = TrackedObject3D(
        object_id=key,
        label=key,
        pose_world=Pose3D(xyz=xyz),
        size_xyz=size,
        category=category,
        source_camera="agentview",
        gt_entity_id=key,
        **kwargs,
    )
    core.world.objects[key] = item
    return item


def plan(core, item, phase, expected, **kwargs):
    result = core.plan_motion("arm_0", item.object_id, phase, **kwargs)
    assert result["skill_id"] == expected
    meta = core.plan_meta[result["plan_id"]]
    for k in ("skill_id", "feature", "skill_version", "trigger_reason", "selection_source"):
        assert meta[k] == result[k] and result[k]
    path = core.world.cached_plans[result["plan_id"]]
    assert ts.reachable(core, path)
    return path, core.world.cached_plans.get(meta.get("exit_plan"))


@pytest.mark.parametrize("blocked", [False, True])
def test_push(blocked):
    c = setup_core()
    obj = add(c, "flat", (0.32, -0.16, 0.015), (0.10, 0.10, 0.022))
    dest = add(c, "goal", (0.55, 0.14, 0.01), (0.15, 0.15, 0.01), "relative_support_region")
    step = TaskStep(step_id="a", target_name="flat", action_desc="pull_push", dest_name="goal")
    ts.route_step(c, step, obj)
    assert step.action_desc == "planar_push"
    if blocked:
        obstacle = add(c, "post", (0.435, -0.01, 0.05), (0.03, 0.03, 0.1))
        c.adapter.list_gt_entities.return_value = [
            dict(
                entity_id="post",
                pose_world=obstacle.pose_world,
                size_xyz=obstacle.size_xyz,
                movable=True,
            )
        ]
    path, _ = plan(c, dest, "place", "planar_push")
    assert len(path) == (10 if blocked else 5)
    for i in range(0, len(path), 5):
        high, entry, goal, back, up = path[i : i + 5]
        assert high.xyz[2] == up.xyz[2] > entry.xyz[2] == goal.xyz[2] == back.xyz[2]
        assert np.linalg.norm(np.subtract(back.xyz, goal.xyz)) == pytest.approx(0.035)
    assert np.linalg.norm(np.subtract(dest.pose_world.xyz[:2], path[-3].xyz[:2])) == pytest.approx(
        0.061
    )


def test_cradle():
    c = setup_core()
    obj = add(c, "tall", (0.4, 0, 0.08), (0.046, 0.045, 0.16), status="held")
    c.world.grasp_offsets_tcp[obj.object_id] = Pose3D(xyz=(0.01, 0, 0.04), frame_id="ee_tcp")
    dest = add(
        c,
        "rail",
        (0.46, 0.10, 0.09),
        (0.2, 0.035, 0.04),
        "support_region",
        wide_axis_world=(0.8, 0.6),
    )
    path, exit_path = plan(c, dest, "place", "oriented_rack_place")
    rot = Rotation.from_quat(path[-1].quat_xyzw)
    assert abs(rot.apply([0, 0, 1]) @ [0.8, 0.6, 0]) > np.cos(np.deg2rad(15))
    assert abs(rot.apply([0, 1, 0]) @ [0.8, 0.6, 0]) < 0.01
    assert path[-1].xyz + rot.apply((0.01, 0, 0.04)) == pytest.approx(dest.pose_world.xyz)
    assert exit_path[0].xyz[2] == path[-1].xyz[2]


def test_slot():
    c = setup_core()
    rot = Rotation.from_euler("z", 37, degrees=True)
    corners = rot.apply(np.array(list(product([-1, 1], repeat=3))) * [0.055, 0.015, 0.067])
    obj = add(c, "slim", (0.36, 0, 0.067), np.ptp(corners, axis=0), **footprint(corners))
    assert obj.obb_xy == pytest.approx((0.11, 0.03), abs=1e-6)
    c.slot_hint = dest = add(
        c, "slot", (0.47, 0.08, 0.09), (0.0555, 0.124, 0.12), "container_region"
    )
    path, _ = plan(c, obj, "grasp", "narrow_slot_grasp")
    close = Rotation.from_quat(path[-1].quat_xyzw).apply((0, 1, 0))
    assert abs(close @ rot.apply((0, 1, 0))) > 0.999
    assert path[-1].xyz[2] == pytest.approx(0.11)
    obj.status = "held"
    c.world.grasp_offsets_tcp[obj.object_id] = Pose3D(xyz=(0, 0, 0.043), frame_id="ee_tcp")
    path, exit_path = plan(c, dest, "place", "compartment_insert")
    assert abs(Rotation.from_quat(path[-1].quat_xyzw).apply((0, 1, 0))[0]) > 0.999
    assert path[-1].xyz[2] >= 0.15 + 0.012
    assert 0.04 < 0.15 - (path[-1].xyz[2] - 0.043 - 0.067) < 0.055
    assert exit_path[0] == path[0]


def test_side_cavity():
    c = setup_core()
    add(c, "payload", (0.4, 0, 0.045), (0.07, 0.07, 0.09), status="held")
    dest = add(
        c,
        "cavity",
        (0.44, 0.20, 0.13),
        (0.24, 0.16, 0.16),
        "container_region",
        enclosed_overhead=True,
        open_outward_normal_base=(0, -1, 0),
    )
    path, retreat = plan(c, dest, "place", "side_cavity_insert")
    assert path[0].xyz[1] == pytest.approx(0.0)
    assert path[1].xyz[2] == path[2].xyz[2] == pytest.approx(0.116)
    assert path[-1].xyz[2] == retreat[0].xyz[2] < retreat[1].xyz[2]
    assert retreat[0].xyz[1] == retreat[1].xyz[1] == path[0].xyz[1]
    assert all(g.xyz[2] < 0.21 for g in path + retreat if g.xyz[1] >= 0.12)
    dest.size_xyz = (0.24, 0.16, 0.08)
    with pytest.raises(ToolError, match="headroom"):
        c.plan_motion("arm_0", "cavity", "place")


@pytest.mark.parametrize("phase,direction", [("pull_push", "close"), ("press_turn", "turn")])
def test_hinge(phase, direction):
    c = setup_core()
    obj = add(
        c,
        "panel",
        (0.4, -0.10, 0.14),
        (0.02, 0.15, 0.18),
        "articulated_door",
        hinge_axis_world=(0, 0, 1),
        hinge_pivot_world=(0.4, 0.05, 0.14),
        lever_contact_world=(0.4, -0.10, 0.14),
        joint_range=(-2, 0),
        joint_qpos=-np.pi / 2,
    )
    path, _ = plan(c, obj, phase, "hinged_door_arc", direction=direction)
    arc = np.array([g.xyz for g in path[2:-2]]) - obj.hinge_pivot_world
    assert len(arc) > 12 and np.ptp(np.linalg.norm(arc, axis=1)) < 1e-6
    assert np.linalg.norm(np.subtract(path[-2].xyz, path[-3].xyz)) == pytest.approx(0.08)


@pytest.mark.parametrize("kind,size", [("box", (0.06, 0.05, 0.06)), ("bowl", (0.11, 0.11, 0.06))])
@pytest.mark.parametrize("category", ["support_region", "container_region"])
def test_regular(kind, size, category):
    c = setup_core()
    obj = add(c, kind, (0.4, 0, 0.08), size, status="held")
    dest = add(c, "destination", (0.46, 0.10, 0.09), (0.2, 0.16, 0.04), category)
    step = TaskStep(step_id="a", target_name=kind, dest_name="destination")
    ts.route_step(c, step, obj)
    assert step.action_desc == "pick_place"
    plan(c, dest, "place", "transfer")


def test_disabled(monkeypatch):
    monkeypatch.setenv("HARNESS_RUA_SKILLS", "0")
    c = setup_core()
    assert not SkillRegistry().enabled
    obj = add(c, "wide", (0.4, 0, 0.08), (0.14, 0.14, 0.02))
    dest = add(
        c,
        "covered",
        (0.46, 0.10, 0.09),
        (0.2, 0.16, 0.04),
        "container_region",
        enclosed_overhead=True,
    )
    s = TaskStep(step_id="a", target_name=obj.label, dest_name=dest.label)
    ts.route_step(c, s, obj)
    assert s.action_desc == "pick_place" and c.push_ref is None
    plan(c, obj, "grasp", "baseline")
    obj.status = "held"
    plan(c, dest, "place", "baseline")


def test_binding_and_relative():
    scene = {
        k: dict(category="container_region")
        for k in (
            "holder_front_contain_region",
            "holder_back_contain_region",
            "main_table_back_region",
        )
    }
    assert candidates(scene, "back compartment", lookup_role="destination")[0] == [
        "holder_back_contain_region"
    ]
    assert not candidates(scene, "main_table_back_region")[0]
    c = setup_core()
    obj = add(c, "disk", (0.4, 0, 0.02), (0.1, 0.1, 0.03))
    ref = add(c, "stand", (0.53, 0.05, 0.05), (0.2, 0.14, 0.10))
    frame = SimpleNamespace(camera_id="agentview", cam_to_world=np.eye(4))
    frame.cam_to_world[1, 2] = 1
    for word, sign in [("front of", -1), ("in front of", -1), ("behind", 1)]:
        area = relative_region(ref, obj, word, frame, "test", 0.035)
        assert area.pose_world.xyz == pytest.approx((0.53, 0.05 + sign * 0.155, 0))


def test_placement_order_in_engine(tmp_path):
    from test_grasp_recovery import setup_engine

    engine, log = setup_engine(tmp_path, [])
    try:
        c = engine.core
        c.adapter.profile = setup_core().adapter.profile
        c.world.objects["item"].status = "held"
        c.world.objects["item"].size_xyz = (0.06, 0.07, 0.09)
        area = add(
            c,
            "area",
            (0.44, 0.20, 0.13),
            (0.24, 0.16, 0.16),
            "container_region",
            enclosed_overhead=True,
            open_outward_normal_base=(0, -1, 0),
        )
        plan_data = c.plan_motion("arm_0", area.object_id, "place")
        engine.plan_id = plan_data["plan_id"]
        from harness_rua.core.release import release

        c.exec_motion("arm_0", engine.plan_id)
        release(c, "arm_0", "item", engine.plan_id)
        trace = c.adapter.trace
        assert [row[0] for row in trace] == ["motion"] * 4 + ["gripper", "motion", "motion"]
        assert trace[4][1] == 1
        assert trace[5][1].xyz[2] == trace[3][1].xyz[2] < trace[6][1].xyz[2]
        assert trace[5][1].xyz[1] == trace[6][1].xyz[1] < 0.12
        assert c.world.objects["item"].status == "released"
    finally:
        log.close()


def test_door_execution_and_endpoint():
    c = setup_core()
    obj = add(
        c,
        "panel",
        (0.4, -0.10, 0.14),
        (0.02, 0.15, 0.18),
        "articulated_door",
        hinge_axis_world=(0, 0, 1),
        hinge_pivot_world=(0.4, 0.05, 0.14),
        lever_contact_world=(0.4, -0.10, 0.14),
        joint_range=(-2, 0),
        joint_qpos=-np.pi / 2,
        closed_qpos=0,
    )
    data = c.plan_motion("arm_0", "panel", "pull_push", direction="close")
    c.adapter.list_gt_entities.side_effect = [
        [dict(entity_id="panel", category=obj.category, joint_qpos=q)] for q in [-0.7, -0.2, -0.03]
    ]
    result = c.exec_motion("arm_0", data["plan_id"])
    strokes = [a for a in result["actions"] if a["stage"] == "stroke"]
    assert len(strokes) == 3 and strokes[-1]["joint_endpoint_reached"]
    c.adapter.list_gt_entities.side_effect = None
    assert c.adapter.trace[0][:2] == ("gripper", 0.0)
    assert c.world.interaction_plans[data["plan_id"]].released
    for q, ok in [(-0.13, False), (-0.11, True)]:
        c.adapter.list_gt_entities.return_value = [
            dict(entity_id="panel", category=obj.category, joint_qpos=q)
        ]
        assert c.gt.interaction(obj, "close").achieved == ok


def test_shared_support_packing():
    c = setup_core(gt=False)
    placed = add(c, "first", (0.4, 0.01, 0.06), (0.08, 0.11, 0.11), status="placed")
    obj = add(c, "second", (0.3, 0, 0.08), (0.08, 0.10, 0.11), status="held")
    goal = add(c, "surface", (0.4, 0, 0.03), (0.15, 0.15, 0.01), "support_region")
    assert ts.pack(c, obj, goal) is None
    c.world.task_plan = [
        TaskStep(
            step_id="a",
            target_name="first",
            dest_name="surface",
            bound_target=placed.object_id,
            completed=True,
        )
    ]
    offset = ts.pack(c, obj, goal)
    assert np.linalg.norm(offset - [0, 0.01]) >= 0.08 - 0.01
    assert np.all(abs(offset) < 0.075)
    assert offset[1] < 0
    c.skills.enabled = False
    assert ts.pack(c, obj, goal) is None
    c.adapter.list_gt_entities.assert_not_called()


def test_observation_only_panel_and_depth():
    from harness_rua.tools.observed_geometry import landmarks, verify_depth

    c = setup_core(gt=False)
    obj = add(
        c,
        "door",
        (0.4, 0, 0.14),
        (0.14, 0.03, 0.12),
        bbox_1000=(200, 200, 800, 800),
        camera_to_world=np.eye(4).tolist(),
    )
    frame = c.adapter.get_camera_frame("agentview")
    frame.K[:2, :2] *= 60
    response = dict(
        kind="hinge", pivot=[200, 800], edge=[200, 200], latch=[800, 800], opening_sign=-1
    )
    c.detector = SimpleNamespace(client=SimpleNamespace(complete=lambda *a, **k: response))
    landmarks(c, obj, frame, "hinge")
    assert obj.category == "articulated_door" and obj.joint_qpos == pytest.approx(-np.pi / 2)
    before = frame.depth_m.copy()
    with pytest.raises(ToolError, match="depth change"):
        verify_depth(obj, before, frame, 0.018)
    frame.depth_m[3:13, 3:13] -= 0.03
    verify_depth(obj, before, frame, 0.018)
    c.adapter.list_gt_entities.assert_not_called()


def test_no_skills_cannot_enable_family_through_manifest(tmp_path, monkeypatch):
    import json
    from contextlib import nullcontext

    from harness_rua import cli
    from harness_rua.runner import system_api

    monkeypatch.setattr(cli, "clean_output", lambda: nullcontext(None))
    monkeypatch.setattr(system_api, "run_batch", lambda args, output, spec: spec)
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps(dict(skills_enabled=True, jobs=[dict(skills_enabled=True)])))
    args = ["--jobs-file", str(path)]
    for flags in [["--no-skills"], []]:
        if not flags:
            monkeypatch.setenv("HARNESS_RUA_SKILLS", "0")
        spec = cli.main(args + flags)
        assert spec["skills_enabled"] is spec["jobs"][0]["skills_enabled"] is False


def test_no_skills_planner():
    from harness_rua.llm.prompt_loader import render, system_for

    assert "planar_push" not in system_for("init_plan") + system_for("scene_review") + render(
        "foresight"
    )
    for name in ["foresight", "scene_review"]:
        assert "planar_push" in render(name, task_skills=True)


def test_no_skills_slot_and_hinge():
    c = setup_core()
    c.skills.enabled = False
    obj = add(c, "thin", (0.42, 0, 0.07), (0.11, 0.03, 0.14))
    c.slot_hint = add(c, "slot", (0.4, 0.12, 0.11), (0.12, 0.055, 0.12), "container_region")
    plan(c, obj, "grasp", "baseline")
    obj.status = "held"
    plan(c, c.slot_hint, "place", "baseline")
    obj.status = "observed"
    obj.hinge_pivot_world = (0.4, 0.15, 0.07)
    obj.lever_contact_world = obj.pose_world.xyz
    assert ts.door(c, obj, "press_turn", "turn") is None


def test_direction_and_fixture_binding():
    scene = {
        k: dict(category=kind, site_body="fixture")
        for k, kind in [
            ("unit_heating_region", "container_region"),
            ("unit_top_side", "support_region"),
            ("unit_door", "articulated_door"),
            ("unit", "support_region"),
        ]
    }
    assert candidates(scene, "inside the unit", lookup_role="destination")[0] == [
        "unit_heating_region"
    ]
    assert candidates(scene, "unit top", lookup_role="destination")[0] == ["unit_top_side"]
    assert candidates(scene, "close unit", interaction=True)[0] == ["unit_door"]
