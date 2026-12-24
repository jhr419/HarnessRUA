"""B1 uses frozen fixtures, never simulator predicates or controller execution."""

import io
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
from pydantic import ValidationError
from test_contact_and_placement import setup_core

from harness_rua.core.types import BBox2D, CameraFrame, Pose3D
from harness_rua.tools.readonly import QUERIES, ReadOnlyTools
from harness_rua.tools.readonly.candidates import Bounds, Constraints, generate
from harness_rua.tools.readonly.snapshot import (
    Arm,
    Body,
    ObservationSnapshot,
    Step,
    gt_bodies,
    observe,
    read_evidence,
)
from harness_rua.tools.readonly.sweep import evaluate, gaps
from harness_rua.tools.registry import tool_schemas
from harness_rua.tools.tier1_core import ToolError


def scene(push=False, slot=False, angle=0):
    size = (0.04, 0.03, 0.03) if push else (0.03, 0.032, 0.16) if slot else (0.06, 0.03, 0.042)
    item = Body(ref="part", size=size, pose=Pose3D(xyz=(0, 0, size[2] / 2)))
    floor = Pose3D.from_rpy_degrees((0.33, 0, -0.01), (0, angle, 0))
    dest = Body(
        ref="support",
        size=(0.25, 0.065 if slot else 0.24, 0.02),
        pose=floor,
        kind="surface",
        opening=floor.to_matrix()[:3, 2],
    )
    return ObservationSnapshot(
        source="gt",
        scene_version=1,
        timestamp_s=1,
        calibration="fixture",
        arm=Arm(tcp=Pose3D(xyz=(0, 0, 0.28), quat_xyzw=(1, 0, 0, 0)), width_m=0.09),
        bodies=(item, dest),
        steps=[
            Step(
                ref="step",
                target="part",
                dest="support",
                action="planar_push" if push else "pick_place",
            )
        ],
    )


def obstacle(s, xyz, size=(0.008, 0.008, 0.018), kind="wall"):
    body = Body(ref="barrier", size=size, pose=Pose3D(xyz=xyz), kind=kind)
    return s.model_copy(update=dict(bodies=(*s.bodies, body)))


def api(s, root, **kwargs):
    rt = ReadOnlyTools(s, root, **kwargs)

    def query(name, **args):
        before = s.model_dump_json()
        try:
            return rt.call(name, dict(observation_id=s.observation_id, **args))
        finally:
            assert s.model_dump_json() == before

    return query


def candidates(q, **kw):
    return q("plan_manipulation_candidates", step_ref="step", **kw)["data"]["candidates"]


def check(q, row):
    return q("check_motion_feasibility", candidate_id=row["candidate_id"])["data"]


def test_registry_and_scope(tmp_path):
    s = scene(True)
    assert not {r["function"]["name"] for r in tool_schemas()}.intersection(QUERIES)
    with pytest.raises(ValidationError):
        s.arm.width_m = 0
    q = api(s, tmp_path)
    with pytest.raises(ToolError, match="UNAUTHORIZED"):
        q("exec_motion")
    with pytest.raises(ValidationError):
        candidates(q, constraints={"offset_xyz": [0, 0, 0.05]})
    with pytest.raises(ValidationError):
        candidates(q, limit=25)
    with pytest.raises(ToolError, match="STALE"):
        ReadOnlyTools(s, tmp_path).call(
            "perc_get_object_geometry", dict(target_ref="part", observation_id="old")
        )
    rows = candidates(q)
    assert rows == candidates(q)
    later = s.model_copy(update=dict(scene_version=2, failed_paths=(rows[0]["path_key"],)))
    q2 = api(later, tmp_path)
    with pytest.raises(ToolError, match="UNKNOWN"):
        check(q2, rows[0])
    assert [r["contact_side"] for r in candidates(q2)] == ["left", "right"]
    assert not candidates(q2, constraints=dict(side="direct"))


def test_near_wall_has_safe_alternate(tmp_path):
    s = scene(True)
    q = api(s, tmp_path)
    assert check(q, candidates(q)[0])["verdict"] == "feasible"
    q = api(obstacle(s, (-0.055, 0.038, 0.075)), tmp_path)
    direct, left, right = candidates(q)
    assert direct["object_goal"] == right["object_goal"]
    assert left["entry"] != right["entry"]
    bad = check(q, direct)
    assert bad["verdict"] == "contact_predicted"
    assert ["palm", "barrier"] in [c["pair"] for c in bad["segments"][1]["conflicts"]]
    assert check(q, right)["verdict"] == "feasible"


def test_tilted_slot_and_direction(tmp_path):
    s = scene(slot=True, angle=24)
    q = api(s, tmp_path)
    out = q("perc_get_region_geometry", dest_ref="support")["data"]
    assert out["normal"][0] == pytest.approx(np.sin(np.deg2rad(24)))
    assert abs(out["slot_axis"][2]) > 0.39
    rows = candidates(q, limit=12)
    assert len(set(r["path_key"] for r in rows)) == len(rows)
    assert len({r["roll_deg"] for r in rows}) > 1
    assert len({tuple(r["contact"]["xyz"]) for r in rows}) > 1
    axes = [Pose3D.model_validate(r["object_goal"]).to_matrix()[:3, 2] for r in rows[:2]]
    assert axes[0] @ axes[1] == pytest.approx(-1)
    assert abs(axes[0] @ out["slot_axis"]) == pytest.approx(1)
    assert rows[0]["mode"] == "predicted" and rows[0]["object_in_tcp"]["frame_id"] == "ee_tcp"
    assert check(q, rows[0])["verdict"] != "feasible"


def test_held_requires_actual_offset(tmp_path):
    s = scene()
    a = s.arm.model_copy(update=dict(held="part", width_m=0.03))
    q = api(s.model_copy(update=dict(arm=a)), tmp_path)
    assert not candidates(q)
    grip = candidates(api(s, tmp_path))[0]
    a = a.model_copy(
        update=dict(
            tcp=Pose3D.model_validate(grip["contact"]),
            object_in_tcp=Pose3D.model_validate(grip["object_in_tcp"]),
        )
    )
    q = api(s.model_copy(update=dict(arm=a)), tmp_path)
    row = candidates(q)[0]
    assert row["mode"] == "measured"
    assert row["object_in_tcp"] == grip["object_in_tcp"]


def test_mid_rotation_then_palm_collision():
    s = obstacle(scene(slot=True), (-0.092, 0, 0.19), (0.012, 0.012, 0.012))
    p = Bounds()
    plan = next(generate(s, s.steps[0], Constraints(), p))
    before = s.model_dump_json()
    report, _ = evaluate(s, plan, p)
    rot = next(r for r in report["segments"] if r["stage"] == "rotate")
    assert rot["samples"] > 2
    assert any(c["pair"] == ["payload", "barrier"] and 0 < c["t"] < 1 for c in rot["conflicts"])
    barrier = s.body("barrier")
    for node in plan.nodes:
        if node.stage in {"lift", "rotate"}:
            a = (
                np.array([node.obj.xyz]),
                node.obj.to_matrix()[None, :3, :3],
                np.array(s.body("part").size) / 2,
            )
            assert gaps(a, (barrier.xyz, barrier.axes, np.array(barrier.size) / 2))[0] > 0.01
    assert any(
        ["palm", "support"] == c["pair"]
        for r in report["segments"]
        if r["stage"] == "place"
        for c in r["conflicts"]
    )
    assert before == s.model_dump_json()


@pytest.mark.parametrize("stage,z", [("release", 0.016), ("exit", 0.078)])
def test_jaw_open_and_only_exit(tmp_path, stage, z):
    # Narrow palm isolates the finger sweep on exit.
    s = obstacle(scene(), (0.33, 0.049, z), (0.008, 0.006, 0.006))
    q = api(s, tmp_path, bounds=Bounds(palm_m=(0.055, 0.05, 0.05)))
    report = check(q, candidates(q)[0])
    assert report["verdict"] == "contact_predicted"
    hits = [r for r in report["segments"] if r["conflicts"]]
    assert hits[0]["stage"] == stage
    assert hits[0]["conflicts"][0]["pair"][0].startswith("finger")


def test_open_support_and_allowed_contact(tmp_path):
    q = api(scene(), tmp_path)
    result = check(q, candidates(q)[0])
    assert result["verdict"] == "feasible"
    assert any(["finger_l", "part"] in r["permitted"] for r in result["segments"])
    assert all(r["error_m"] <= 0.00101 for r in result["segments"])
    s = scene().model_copy(update=dict(unknown=("missing cover",)))
    q = api(s, tmp_path)
    r = check(q, candidates(q)[0])
    assert r["verdict"] == "uncertain" and r["next_observation"]


def frame_boxes():
    depth = np.ones((90, 112), np.float32)
    depth[32:54, 20:42] = 0.97
    depth[36:48, 24:38] = 0.946
    depth[41, 29] = np.nan
    frame = CameraFrame(
        "front",
        np.zeros((90, 112, 3), np.uint8),
        depth,
        np.array([[420, 0, 56], [0, 420, 45], [0, 0, 1.0]]),
        np.eye(4),
        3,
    )
    return frame, dict(
        part=BBox2D(u1=20, v1=32, u2=42, v2=54), support=BBox2D(u1=67, v1=26, u2=108, v2=64)
    )


def test_obs_no_gt_cache_and_restore(tmp_path):
    core = setup_core(False)
    core.adapter.list_gt_entities.side_effect = AssertionError
    frame, boxes = frame_boxes()
    before = (
        core.world.model_dump_json(),
        core.adapter.pose,
        core.adapter.width,
        core.adapter.motion_count,
    )

    def observe_once():
        return observe(
            frame,
            boxes,
            regions={"support"},
            state=core.adapter.get_arm_state(),
            steps=scene(True).steps,
            scene_version=0,
            bundle_root=tmp_path,
        )

    s = observe_once()
    q = api(s, tmp_path)

    def worker(_):
        obj = q("perc_get_object_geometry", target_ref="part", features=["annotation"])
        region = q("perc_get_region_geometry", dest_ref="support")
        row = candidates(q)[0]
        assert check(q, row)["verdict"] != "feasible"
        return obj, region

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(worker, range(2))
    assert a == b and not a[0]["data"]["identifiable"]
    assert a[1]["data"]["available_bounds_m"] is None
    assert len(a[0]["evidence"]) == 4
    cloud, image, annotation = (
        s.body("part").cloud,
        s.body("part").image,
        a[0]["data"]["annotation"],
    )
    assert np.array_equal(
        frame.rgb, cv2.imdecode(np.frombuffer(read_evidence(tmp_path, image), np.uint8), 1)
    )
    with np.load(io.BytesIO(read_evidence(tmp_path, cloud)), allow_pickle=False) as z:
        assert len(z["points"]) == 483 and z["lengths"].sum() == len(z["contour"])
    assert (tmp_path / annotation["path"]).exists()
    assert "points" not in json.dumps(a[0]["data"])
    frame.depth_m[:] = np.nan
    missing = observe_once()
    assert missing.observation_id != s.observation_id
    assert not candidates(api(missing, tmp_path))
    assert before == (
        core.world.model_dump_json(),
        core.adapter.pose,
        core.adapter.width,
        core.adapter.motion_count,
    )
    core.adapter.list_gt_entities.assert_not_called()
    with pytest.raises(ValidationError):
        ObservationSnapshot.model_validate(dict(s.model_dump(), bodies=scene().bodies))


def test_axis_and_semantic_support(tmp_path):
    s = scene(slot=True)
    for name in ("part", "renamed"):
        item = s.body("part").model_copy(update=dict(ref=name))
        q = api(s.model_copy(update=dict(bodies=(item,))), tmp_path)
        obj = q("perc_get_object_geometry", target_ref=name)["data"]
        assert obj["horizontal_axis"] is None and obj["identifiable"]
    rows = gt_bodies(
        [
            dict(
                entity_id="support",
                pose_world=s.body("support").pose,
                size_xyz=(0.2, 0.1, 0.05),
                region_rotation=np.eye(3),
                region_half_size=(0.1, 0.05, 0.025),
                site_owner="fixture",
            )
        ]
    )
    q = api(s.model_copy(update=dict(bodies=(s.body("part"), *rows))), tmp_path)
    assert q("perc_get_region_geometry", dest_ref="support")["data"]["normal"] is None
    assert not candidates(q)


def test_workspace_and_a2_memory(tmp_path):
    from harness_rua.core.skills import pose_key
    from harness_rua.tools.readonly.snapshot import FailedTrace, Workspace

    s = scene(True)
    plan = next(generate(s, s.steps[0], Constraints(), Bounds()))
    record = dict(
        entity_ref="part", trajectory=[pose_key(n.tcp) for n in plan.nodes[1:]], plan_id="ignored"
    )
    t = s.model_copy(update=dict(failed_traces=FailedTrace.from_memory([record])))
    assert not candidates(api(t, tmp_path), constraints={"side": "direct"})
    core = setup_core(False)
    limits = Workspace.capture(core.adapter.profile, core.tm)
    q = api(s.model_copy(update=dict(workspace=limits)), tmp_path)
    report = check(q, candidates(q)[0])
    assert report["verdict"] == "unreachable"
    assert any(
        c["pair"] == ["tcp", "workspace"] for r in report["segments"] for c in r["conflicts"]
    )


def test_semantic_obstacles_and_unknown_bounds(tmp_path):
    s = obstacle(obstacle(scene(), (0.35, 0.09, 0.04)), (0.33, 0, 0.09), kind="roof")
    s = s.model_copy(
        update=dict(bodies=(*s.bodies[:-1], s.bodies[-1].model_copy(update=dict(ref="cover"))))
    )
    q = api(s, tmp_path)
    region = q("perc_get_region_geometry", dest_ref="support")["data"]
    assert region["roofs"] == ["cover"] and region["edges"] == ["barrier"]
    with pytest.raises(ValidationError):
        Bounds(finger_m=(-1, 0, 0))
    with pytest.raises(ValidationError):
        Bounds(sample_error_m=np.nan)


def test_shallow_region_depth_does_not_invent_object(tmp_path):
    frame, boxes = frame_boxes()
    s = observe(
        frame,
        boxes,
        regions=set(),
        state=setup_core(False).adapter.get_arm_state(),
        steps=scene().steps,
        scene_version=1,
        bundle_root=tmp_path,
    )
    q = api(s, tmp_path)
    data = q("perc_get_object_geometry", target_ref="support")["data"]
    assert data["size_m"][2] is None
    assert data["grasp_zones"] == [] and data["axis_3d"] is None
    cloud = s.body("part").cloud
    (tmp_path / cloud.path).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Damaged"):
        q("perc_get_object_geometry", target_ref="part")


def test_true_obs_worker_boundary(tmp_path):
    from harness_rua.tools.readonly.snapshot import capture

    core = setup_core(False)
    core.adapter.list_gt_entities.side_effect = AssertionError
    frame, boxes = frame_boxes()
    core.adapter.get_camera_frame = lambda _: frame

    def worker(_):
        s = capture(
            core.adapter,
            camera_id="front",
            steps=scene(True).steps,
            scene_version=1,
            boxes=boxes,
            regions={"support"},
            bundle_root=tmp_path,
        )
        q = api(s, tmp_path)
        first = candidates(q)
        assert first == candidates(q)
        assert check(q, first[0])["verdict"] != "feasible"
        return s

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(worker, range(2))
    assert a.observation_id == b.observation_id
    core.adapter.list_gt_entities.assert_not_called()


def test_native_paused_snapshot(tmp_path, monkeypatch):
    import os

    if os.getenv("HARNESS_RUA_RUN_LIBERO_TESTS") != "1":
        pytest.skip("Real LIBERO snapshot")
    from harness_rua.adapters.libero_adapter import LiberoEnvAdapter
    from harness_rua.tools.readonly.snapshot import capture

    def forbidden(*_):
        raise AssertionError("privileged access or simulation step")

    adapter = LiberoEnvAdapter()
    try:
        adapter.perception_mode = "gt"
        adapter.reset(seed=0)
        before = (
            adapter.get_arm_state(),
            adapter._step_count,
            adapter.get_camera_frame("agentview").timestamp,
        )
        monkeypatch.setattr(adapter, "_step", forbidden)
        monkeypatch.setattr(adapter.env.env, "_check_success", forbidden)
        kw = dict(camera_id="agentview", steps=(), scene_version=1, bundle_root=tmp_path)
        gt = capture(adapter, **kw)
        assert gt.source == "gt" and gt.bodies
        api(gt, tmp_path)("perc_get_object_geometry", target_ref=gt.bodies[0].ref)
        adapter.perception_mode = "obs"
        monkeypatch.setattr(adapter, "list_gt_entities", forbidden)
        obs = capture(adapter, boxes={"patch": BBox2D(u1=175, v1=175, u2=320, v2=320)}, **kw)
        assert obs.source == "obs" and obs.body("patch")
        api(obs, tmp_path)("perc_get_object_geometry", target_ref="patch", features=["annotation"])
        assert before == (
            adapter.get_arm_state(),
            adapter._step_count,
            adapter.get_camera_frame("agentview").timestamp,
        )
    finally:
        adapter.close()


def tilted_transfer():
    s = scene(slot=True, angle=24)
    item = Body(ref="part", size=(0.16, 0.03, 0.042), pose=Pose3D(xyz=(0, 0, 0.021)))
    return s.model_copy(update=dict(bodies=(item, s.bodies[1])))


def test_same_tilted_support_opposite_end_changes_verdict(tmp_path):
    q = api(tilted_transfer(), tmp_path)
    first, other = candidates(q, limit=2)
    assert first["object_goal"]["xyz"] == pytest.approx(other["object_goal"]["xyz"])
    assert check(q, first)["verdict"] == "feasible"
    assert check(q, other)["verdict"] == "contact_predicted"


def test_all_queries_leave_controller_state_unchanged(tmp_path):
    c = setup_core(False)
    c.adapter.list_gt_entities.side_effect = AssertionError
    c.world.failure_memory = [{"error": "TIMEOUT"}]
    c.world.cached_plans["prior"] = [c.adapter.pose]
    c.plan_meta["prior"] = dict(revoked=True)

    def baseline():
        return (
            c.world.model_dump_json(),
            json.dumps(c.plan_meta),
            c.adapter.pose,
            c.adapter.width,
            c.adapter.motion_count,
            tuple(c.adapter.trace),
        )

    initial = baseline()
    q = api(scene(True), tmp_path)
    for name, options in [
        ("perc_get_object_geometry", dict(target_ref="part")),
        ("perc_get_region_geometry", dict(dest_ref="support")),
    ]:
        q(name, **options)
        assert baseline() == initial
    rows = candidates(q)
    assert baseline() == initial
    for r in rows:
        check(q, r)
        assert baseline() == initial
    c.adapter.list_gt_entities.assert_not_called()
