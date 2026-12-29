"""A score is an external observation, never an input to the decision."""

from unittest.mock import Mock

import pytest
from test_contact_and_placement import setup_core
from test_grasp_recovery import setup_engine
from test_non_pickplace_actions import tracked

from harness_rua.core import completion
from harness_rua.core.types import Pose3D
from harness_rua.tools.tier1_core import ToolError, VLMDetector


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
    "verdict,expected",
    [("satisfied", True), ("unsatisfied", False), ("uncertain", False), ("yes", False)],
)
def test_terminal_semantics_uses_only_observations(tmp_path, verdict, expected):
    e, log = setup_engine(tmp_path, [])
    try:
        e.llm = Mock()
        e.llm.complete.return_value = {"verdict": verdict, "evidence": "The item is visible."}
        e.core.detector = VLMDetector(e.llm)
        e.core.initial_scene_rgb = e.adapter.get_camera_frame("agentview").rgb
        e.adapter.evaluate_objective_success = Mock(side_effect=AssertionError)
        step = e.world.task_plan[0]
        step.bound_target = "item"
        e.verification_evidence["item"] = completion.measurements(
            dict(stable_contact=True, body_origin=[0.0, 0.0, 0.0], objective_success=False)
        )
        assert not completion.confirm(e)
        e.world.verified_done = True
        assert not completion.confirm(e)
        e.llm.complete.assert_not_called()
        step.completed = True
        assert completion.confirm(e) is expected
        assert e.physical_success and e.world.verified_done is expected
        assert e.semantic_review["verdict"] == ("uncertain" if verdict == "yes" else verdict)
        call = e.llm.complete.call_args
        assert call.kwargs["purpose"] == "verify_task"
        content = call.args[0][0]["content"]
        assert len(content) == 2 + len(e.adapter.profile.camera_ids)
        text = content[0]["text"]
        assert e.world.instruction in text and "stable_contact" in text
        assert "body_origin" not in text and "objective_success" not in text
        e.adapter.evaluate_objective_success.assert_not_called()
        assert log.events[-1]["type"] == "DecisionEvent"
    finally:
        log.close()
