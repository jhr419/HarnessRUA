"""A score is an external observation, never an input to the decision."""

from unittest.mock import Mock

import pytest
from test_contact_and_placement import setup_core
from test_non_pickplace_actions import tracked

from harness_rua.core.types import Pose3D
from harness_rua.tools.tier1_core import ToolError


@pytest.mark.parametrize("feature", ["narrow_slot_insert", "side_cavity"])
def test_mesh_and_contact_independent_of_asset_origin(feature):
    c = setup_core()
    item = tracked("object", (0.4, 0, 0.08))
    dest = tracked("bay", (0.4, 0, 0.08))
    item.gt_entity_id = "payload"
    dest.gt_entity_id = "slot"
    c.placement_features[item.object_id] = feature
    slot = dict(
        entity_id="slot",
        category="container_region",
        site_owner="holder",
        pose_world=dest.pose_world,
        center_pose_world=dest.pose_world,
        size_xyz=(0.055, 0.125, 0.12),
    )
    payload = dict(entity_id="payload", pose_world=item.pose_world, body_origin=(0.4, 0, 0.005))
    c.adapter.list_gt_entities.return_value = [payload, slot]
    c.adapter.stable_contact = Mock(return_value=True)
    assert c.gt.placed(item, dest, 0.03)[0] == item.pose_world
    assert c.gt.placement_metrics == dict(
        within=True, stable_contact=True, center_delta_m=[0.0, 0.0, 0.0]
    )
    c.adapter.stable_contact.assert_called_once_with("payload", "holder")
    c.adapter.stable_contact.return_value = False
    with pytest.raises(ToolError):
        c.gt.placed(item, dest, 0.03)
    c.adapter.stable_contact.return_value = True
    payload.update(pose_world=Pose3D(xyz=(0.50, 0, 0.08)), body_origin=dest.pose_world.xyz)
    with pytest.raises(ToolError):
        c.gt.placed(item, dest, 0.03)


@pytest.mark.parametrize(
    "ref,held,expected",
    [
        ("current", None, True),
        ("missing", None, False),
        ("current", "item", False),
        ("e1", None, True),
    ],
)
def test_terminal_semantics_uses_only_observations(tmp_path, ref, held, expected):
    from test_v06_agent import ScriptedAdapter, finish, run

    a = ScriptedAdapter()
    a.robot["held"] = held
    a.evaluate_objective_success = Mock(side_effect=AssertionError)
    e, r = run(tmp_path, [finish(ref)], a)
    assert r["harness_done"] is expected
    assert r["llm_calls"] == 1 + (not expected)
    assert "objective_success" not in str(e.llm.messages)
    a.evaluate_objective_success.assert_not_called()
