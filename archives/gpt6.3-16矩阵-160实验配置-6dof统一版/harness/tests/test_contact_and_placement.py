from collections import deque
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_non_pickplace_actions import RecordingAdapter, tracked

from harness_rua.adapters.base import EmbodimentProfile
from harness_rua.adapters.libero_adapter import LiberoEnvAdapter
from harness_rua.core.transform import TransformManager
from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import WorldState
from harness_rua.tools.contact import recalibrate
from harness_rua.tools.tier1_core import CoreTools, ToolError


def setup_core(gt=True):
    a = RecordingAdapter()
    a.perception_mode = "gt" if gt else "obs"
    a.profile = EmbodimentProfile.from_yaml(
        Path(__file__).parents[1] / "configs/embodiments/franka_panda_osc.yaml"
    )
    a.pose = Pose3D(xyz=(0.43, 0, 0.35))
    a.list_gt_entities = Mock(return_value=[])
    return CoreTools(a, TransformManager(), WorldState(), None)


@pytest.mark.parametrize("gt", [True, False])
def test_front_approach_axes_and_width(gt):
    c = setup_core(gt)
    obj = tracked("drawer handle", (0.56, -0.14, 0.11))
    obj.size_xyz = (0.089, 0.016, 0.016)
    obj.outward_normal_base = (0, 1, 0)
    c.adapter.set_contact_width = Mock()
    c.world.objects["target"] = obj
    plan = c.plan_motion("arm_0", "target", "pull_push", direction="open")
    assert plan["front_width_m"] == pytest.approx(0.04)
    p = c.world.cached_plans[plan["plan_id"]]
    approach = Rotation.from_quat(p[4].quat_xyzw)
    assert approach.apply([0, 0, 1])[1] < -0.95
    assert abs(approach.apply([0, 1, 0])[2]) > 0.95
    assert p[3].xyz[1] - p[4].xyz[1] >= 0.12
    if not gt:
        c.adapter.list_gt_entities.assert_not_called()


def test_post_closure_arc_and_translation():
    pivot = (0.4, 0, 0.08)
    goal = Pose3D(xyz=(0.425, 0, 0.1))
    measured = Pose3D.from_rpy_degrees((0.441, 0, 0.107), (0, 0, 2))
    arc = Pose3D.from_rpy_degrees((0.4, 0.025, 0.1), (0, 0, 90))
    new = recalibrate(goal, [arc], measured, pivot)[0]
    assert new.xyz == pytest.approx((0.4, 0.041, 0.107))
    assert new.rpy_degrees()[2] == pytest.approx(92)
    pull = recalibrate(goal, [Pose3D(xyz=(0.425, 0.16, 0.1))], measured)[0]
    assert pull.xyz == pytest.approx((0.441, 0.16, 0.107))


def test_grasp_checks_neighbor_and_lift():
    c = setup_core()
    obj = tracked("cup", (0.4, 0, 0.05))
    obj.gt_entity_id = "cup"
    obj.grasp_pose_world = Pose3D(xyz=(0.4, -0.05, 0.065))
    item = dict(entity_id="cup", pose_world=obj.pose_world)
    neighbor = dict(
        entity_id="other",
        pose_world=Pose3D(xyz=(0.4, -0.10, 0.055)),
        body_origin=(0.4, -0.1, 0.02),
        size_xyz=(0.08, 0.08, 0.09),
    )
    c.adapter.list_gt_entities.return_value = [item, neighbor]
    c.gt.prepare_grasp(obj)
    assert obj.grasp_pose_world.xyz[1] == pytest.approx(0.05)
    item["pose_world"] = Pose3D(xyz=(0.4, 0, 0.3))
    neighbor["pose_world"] = Pose3D(xyz=(0.4, -0.10, 0.31))
    with pytest.raises(ToolError, match="Additional objects"):
        c.gt.grasp(obj, c.adapter.pose)


@pytest.mark.parametrize(
    "distance,stable,ok", [(0.033, True, False), (0.01, False, False), (0.01, True, True)]
)
def test_support_contact_and_center_distance(distance, stable, ok):
    c = setup_core()
    dest = tracked("support", (0.4, 0, 0.02))
    item = tracked("cup", (0.4, 0, 0.04))
    for o in [dest, item]:
        o.gt_entity_id = o.label
    c.adapter.stable_contact = Mock(return_value=stable)
    c.adapter.list_gt_entities.return_value = [
        dict(
            entity_id="support",
            category="support_region",
            pose_world=dest.pose_world,
            center_pose_world=dest.pose_world,
            body_origin=(0.4, 0, 0.01),
        ),
        dict(
            entity_id="cup",
            pose_world=Pose3D(xyz=(0.4 + distance, 0, 0.04)),
            body_origin=(0.4 + 0.2, 0, 0.03),
            size_xyz=item.size_xyz,
        ),
    ]
    if ok:
        assert c.gt.placed(item, dest, 0.048)[0].xyz == pytest.approx((0.4 + distance, 0, 0.04))
    else:
        with pytest.raises(ToolError):
            c.gt.placed(item, dest, 0.048)


def test_stable_contact_requires_consecutive_samples():
    a = object.__new__(LiberoEnvAdapter)
    pair = frozenset(["x", "y"])
    a._contact_history = deque([set(), {pair}, {pair}])
    assert not a.stable_contact("x", "y")
    a._contact_history.append({pair})
    assert a.stable_contact("y", "x")


def test_center_first_and_offset_yaw():
    c = setup_core(False)
    dest = tracked("plate", (0.729, 0.189, 0.02))
    dest.size_xyz = (0.137, 0.137, 0.018)
    c.world.objects["goal"] = dest
    item = tracked("held")
    item.status = "held"
    c.world.objects["held"] = item
    offset = Pose3D(xyz=(0, 0.051, 0.018), frame_id="ee_tcp")
    c.world.grasp_offsets_tcp["held"] = offset
    p = c.plan_motion("arm_0", "goal", "place")
    tcp = c.world.cached_plans[p["plan_id"]][-1]
    center = np.array(tcp.xyz) + Rotation.from_quat(tcp.quat_xyzw).apply(offset.xyz)
    np.testing.assert_allclose(center[:2], dest.pose_world.xyz[:2])
    assert np.linalg.norm(tcp.xyz[:2]) <= 0.76
    c.adapter.list_gt_entities.assert_not_called()
