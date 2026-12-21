import os
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_geometry_and_anchors import SceneAdapter, scene_frame
from test_non_pickplace_actions import RecordingAdapter, execute, tracked

from harness_rua import cli
from harness_rua.adapters.entities import entity
from harness_rua.core.transform import TransformManager
from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import WorldState
from harness_rua.tools.tier1_core import CoreTools, ToolError, VLMDetector


@pytest.mark.parametrize("env", ["libero", "mujoco_stub"])
def test_modes(monkeypatch, tmp_path, env):
    monkeypatch.delenv("HARNESS_RUA_PERCEPTION_MODE", raising=False)
    jobs = []
    monkeypatch.setattr(cli.ParallelRolloutRunner, "run", lambda self, js: jobs.extend(js) or {})
    args = ["--env", env, "--output-dir", str(tmp_path)]
    cli.main(args)
    monkeypatch.setenv("HARNESS_RUA_PERCEPTION_MODE", "obs")
    cli.main(args)
    cli.main(args + ["--perception-mode", "gt"])
    assert [j["perception_mode"] for j in jobs] == ["gt", "obs", "gt"]


def locate(c, label):
    result = c.perc_detect_target("cam", label)
    box = result["bbox"]
    assert 0 <= box["u1"] < box["u2"] <= 100 and 0 <= box["v1"] < box["v2"] <= 100
    data = c.perc_project_3d("cam", [box[k] for k in ("u1", "v1", "u2", "v2")], label)
    return result, c.world.objects[data["object_id"]]


def test_obs_rgbd():
    a = SceneAdapter(scene_frame())
    a.perception_mode = "obs"
    a.list_gt_entities = Mock(side_effect=AssertionError)
    client = Mock()
    client.complete.return_value = dict(found=True, bbox_1000=[300, 300, 700, 700], confidence=0.9)
    c = CoreTools(a, TransformManager(), WorldState(), VLMDetector(client))
    _, item = locate(c, "test")
    assert item.gt_entity_id is None and item.pose_world.xyz[2] == pytest.approx(0.05)
    assert client.complete.call_args.kwargs["purpose"] == "detect_target"
    a.list_gt_entities.assert_not_called()


def test_gt_projection_selection_and_verification():
    a = SceneAdapter(scene_frame())
    a.perception_mode = "gt"
    scene = [
        entity(k, "rigid_object", np.array([x - 0.02, -0.02, 0]), np.array([x + 0.02, 0.02, 0.04]))
        for k, x in [("black_bowl_1", -0.2), ("black_bowl_2", 0.2), ("alphabet_soup_1", 0)]
    ]
    scene.append(
        entity("plate_1", "support_region", np.array([-0.1, -0.1, 0]), np.array([0.1, 0.1, 0.01]))
    )
    a.list_gt_entities = lambda: scene
    client = Mock()
    c = CoreTools(a, TransformManager(), WorldState(), VLMDetector(client))
    _, obj = locate(c, "alphabet soup")
    _, dest = locate(c, "plate")
    client.complete.assert_not_called()
    client.complete.return_value = {"entity_id": "black_bowl_2"}
    result, bowl = locate(c, "black bowl between the plate and the ramekin")
    assert result["matched_entity_id"] == bowl.gt_entity_id == "black_bowl_2"
    assert result["bbox"]["u1"] > 50
    assert client.complete.call_args.kwargs["purpose"] == "select_gt_entity"
    assert client.complete.call_args.args[0][0]["content"][1]["type"] == "image_url"
    a.width = 0.022

    def verify(mode):
        return c.verify_physical_state("arm_0", "cam", mode, obj.object_id, dest.object_id)

    for pos in [(0, 0, 0.02), (0.2, 0, 0.29)]:
        scene[2]["pose_world"] = Pose3D(xyz=pos)
        with pytest.raises(ToolError):
            verify("grasp")
    scene[2]["pose_world"] = Pose3D(xyz=(0, 0, 0.28))
    assert verify("grasp")["verified"]
    assert c.world.grasp_offsets_tcp[obj.object_id].xyz[2] == pytest.approx(-0.02)
    a.width = 0.08
    with pytest.raises(ToolError):
        verify("done")
    scene[2]["pose_world"] = Pose3D(xyz=(0, 0, 0.025))
    assert verify("done")["verified"]
    assert client.complete.call_count == 1


@pytest.mark.parametrize("drawer", [True, False])
def test_joint_plan_and_verification(drawer):
    a = RecordingAdapter()
    a.perception_mode = "gt"
    obj = tracked("handle")
    obj.gt_entity_id = "joint"
    obj.joint_qpos = 0.0
    obj.category = "articulated_drawer" if drawer else "articulated_knob"
    live = {"entity_id": "joint", "joint_qpos": 0}
    a.list_gt_entities = lambda: [live]
    c = CoreTools(a, TransformManager(), WorldState(objects={"handle": obj}), None)
    if drawer:
        obj.outward_normal_base = (1, 0, 0)
        obj.opening_sign = -1
        pid, plan = execute(c)
    else:
        obj.hinge_pivot_world = (0.075, 0, 0.08)
        obj.hinge_axis_world = (0, 0, 1)
        obj.lever_contact_world = obj.pose_world.xyz
        pid, plan = execute(c, "press_turn", "turn")
    poses = c.world.cached_plans[pid]
    xyz = np.array([p.xyz for p in poses])
    i = plan.contact_index
    if drawer:
        closing = Rotation.from_quat(poses[i].quat_xyzw).apply([0, 1, 0])
        assert abs(closing[0]) == pytest.approx(1)
        np.testing.assert_allclose(
            xyz[i - 2 : i] - xyz[i], [[0.12, 0, 0.035], [0, 0, 0.035]], atol=1e-8
        )
        np.testing.assert_allclose(xyz[plan.retreat_start - 1] - xyz[i], [0.16, 0, 0])
    else:
        arc = xyz[i : plan.retreat_start, :2] - [0.075, 0]
        np.testing.assert_allclose(np.linalg.norm(arc, axis=1), 0.025)
        assert np.rad2deg(np.arctan2(*arc[-1, ::-1])) == pytest.approx(55)
    with pytest.raises(ToolError):
        c.verify_physical_state("arm_0", "cam", "interact", "handle")
    live["joint_qpos"] = -0.08 if drawer else 0.45
    with pytest.raises(ToolError):
        c.verify_physical_state("arm_0", "cam", "interact", "handle")
    live["joint_qpos"] = -0.15 if drawer else 0.55
    assert c.verify_physical_state("arm_0", "cam", "interact", "handle")["verified"]


@pytest.mark.skipif(os.getenv("HARNESS_RUA_RUN_LIBERO_TESTS") != "1", reason="Real LIBERO")
def test_judge_only_at_end(monkeypatch):
    from harness_rua.adapters.libero_adapter import LiberoEnvAdapter

    a = LiberoEnvAdapter("libero_goal", 0)
    try:
        judge = Mock(wraps=a.env.env._check_success)
        monkeypatch.setattr(a.env.env, "_check_success", judge)
        a.reset()
        scene = {s["entity_id"]: s for s in a.list_gt_entities()}
        assert scene["wooden_cabinet_1_cabinet_middle"]["opening_sign"] == -1
        knob = scene["flat_stove_1_button"]
        assert (
            np.linalg.norm(
                np.subtract(knob["lever_contact_world"][:2], knob["hinge_pivot_world"][:2])
            )
            > 0.012
        )
        judge.assert_not_called()
        a.evaluate_objective_success()
        judge.assert_called_once()
    finally:
        a.close()
