import base64
import io

import numpy as np
import pytest
from PIL import Image
from test_geometry_and_anchors import SceneAdapter, scene_frame, tracked
from test_grasp_recovery import setup_engine
from test_non_pickplace_actions import RecordingAdapter

from harness_rua.core.transform import TransformManager
from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import WorldState
from harness_rua.tools.tier1_core import ColorHeuristicDetector, CoreTools, ToolError, VLMDetector
from harness_rua.tools.tier2_recovery import RecoveryTools


@pytest.mark.parametrize("refined_found", [True, False])
def test_small_target_crop_and_global_pixel_mapping(refined_found):
    from harness_rua.core.types import CameraFrame

    frame = CameraFrame(
        "cam",
        np.zeros((512, 512, 3), np.uint8),
        np.ones((512, 512), np.float32),
        np.eye(3),
        np.eye(4),
        0,
    )
    calls = []

    class Client:
        def complete(self, messages, purpose):
            calls.append(purpose)
            text = messages[0]["content"][0]["text"]
            assert "selecting a box" not in text
            if purpose == "detect_target":
                assert "cylindrical cans" in text and "partially occluded" in text
                return {"found": True, "bbox_1000": [400, 400, 450, 450], "confidence": 1}
            assert purpose == "detect_target_zoom" and "LOCAL" in text and "original item" in text
            image = messages[0]["content"][1]["image_url"]["url"].split(",")[1]
            assert Image.open(io.BytesIO(base64.b64decode(image))).size == (512, 512)
            return {
                "found": refined_found,
                "bbox_1000": [250, 250, 750, 750] if refined_found else None,
                "confidence": 1,
            }

    result = VLMDetector(Client()).detect(frame, "original item")
    assert calls == ["detect_target", "detect_target_zoom"]
    assert result.found == refined_found
    if refined_found:
        assert [result.bbox.u1, result.bbox.v1, result.bbox.u2, result.bbox.v2] == [
            178,
            178,
            258,
            258,
        ]


@pytest.mark.parametrize(
    "purpose,box", [("detect_target", [100, 100, 900, 900]), ("verify_done", [400, 400, 450, 450])]
)
def test_zoom_is_not_used_for_large_target_or_other_purposes(purpose, box):
    calls = []

    class Client:
        def complete(self, messages, purpose):
            calls.append(purpose)
            return {"found": True, "bbox_1000": box, "confidence": 1}

    VLMDetector(Client()).detect(scene_frame(), "object", purpose)
    assert calls == [purpose]


def test_flat_floor_blocks_grasp_but_allows_place():
    from dataclasses import replace

    frame = scene_frame()
    frame = replace(frame, depth_m=np.ones_like(frame.depth_m))
    core = CoreTools(
        SceneAdapter(frame), TransformManager(), WorldState(), ColorHeuristicDetector()
    )
    ref = core.perc_project_3d("cam", [30, 30, 70, 70], "flat_region")["object_id"]
    assert core.world.objects[ref].protrusion_m == pytest.approx(0)
    with pytest.raises(ToolError) as error:
        core.plan_motion("arm_0", ref, "grasp")
    assert error.value.code == "EXC_FLAT_SURFACE"
    assert core.world.excluded_regions[0]["reason"].startswith("flat floor")
    assert not core.world.cached_plans
    assert core.plan_motion("arm_0", ref, "place")["plan_id"]


def test_minimum_grasp_height_uses_observed_support():
    obj = tracked("item", (0, 0, 0.001), (0.04, 0.04, 0.04))
    obj.protrusion_m = 0.04
    obj.support_z = 0
    core = CoreTools(
        SceneAdapter(scene_frame()),
        TransformManager(),
        WorldState(objects={"item": obj}),
        ColorHeuristicDetector(),
    )
    plan = core.plan_motion("arm_0", "item", "grasp", offset_xyz=[0, 0, -0.02])
    assert core.world.cached_plans[plan["plan_id"]][-1].xyz[2] == pytest.approx(0.016)


@pytest.mark.parametrize("xyz", [(0.06, -0.20, 0.05), (0.15, 0, 0.05)])
def test_panda_inner_envelope_blocks_dead_zone(xyz):
    adapter = RecordingAdapter()
    adapter.profile.workspace_max = (0.8, 0.8, 0.8)
    adapter.profile.min_reach_xy = 0.2
    adapter.profile.min_x_base = 0.08
    obj = tracked("item", xyz, (0.04,) * 3)
    core = CoreTools(
        adapter, TransformManager(), WorldState(objects={"item": obj}), ColorHeuristicDetector()
    )
    with pytest.raises(ToolError) as error:
        core.plan_motion("arm_0", "item", "grasp")
    assert error.value.code == "EXC_OUT_OF_WORKSPACE"
    assert not adapter.trace


def test_near_base_unlock_keeps_orientation_then_aligns_at_home():
    adapter = RecordingAdapter()
    adapter.profile.workspace_max = (0.8, 0.8, 0.8)
    adapter.profile.min_reach_xy = 0.2
    adapter.profile.min_x_base = 0.08
    adapter.profile.max_reach_xy = 0.7
    adapter.profile.max_reach_3d = 0.76
    adapter.profile.default_grasp_quat_xyzw = (1, 0, 0, 0)
    adapter.pose = Pose3D(xyz=(0.4, 0, 0.35), quat_xyzw=(1, 0, 0, 0))
    adapter.max_substeps = 100
    core = CoreTools(adapter, TransformManager(), WorldState(), ColorHeuristicDetector())
    adapter.pose = Pose3D.from_rpy_degrees((0.167, 0.085, 0.225), (180, 0, 15))
    current = adapter.pose
    budgets = []
    original = adapter.follow_waypoints

    def follow(*args, **kwargs):
        budgets.append(adapter.max_substeps)
        return original(*args, **kwargs)

    adapter.follow_waypoints = follow
    RecoveryTools(core).recov_reset_safe("arm_0")
    motion = [x[1] for x in adapter.trace if x[0] == "motion"]
    np.testing.assert_allclose(motion[0].quat_xyzw, current.quat_xyzw, atol=1e-12)
    assert motion[0].xyz == pytest.approx((0.34, 0.085, 0.285))
    assert motion[1] == core.home_pose
    assert budgets == [160, 160] and adapter.max_substeps == 100


def test_one_collision_is_excluded_and_prompt_omits_matrix(tmp_path):
    engine, logger = setup_engine(tmp_path, [{"tool_calls": [], "transition": "FIND_OBJECT"}])
    engine.state_id = "GRASP_EXECUTE"
    obj = engine.world.objects["item"]
    obj.source_camera = "agentview"
    obj.bbox_1000 = (314.2, 338.2, 374.2, 426.2)
    obj.camera_to_world = np.eye(4).tolist()

    class Client:
        def complete(self, messages, purpose):
            text = messages[0]["content"][0]["text"]
            assert "[314, 338, 374, 426]" in text and "COLLISION" in text
            assert "camera_to_world" not in text and "1.0, 0.0" not in text
            return {"found": False, "confidence": 1}

    engine.core.detector = VLMDetector(Client())
    try:
        assert engine._recover(ToolError("COLLISION")) == "FIND_OBJECT"
        assert len(engine.world.excluded_regions) == 1
        with pytest.raises(ToolError):
            engine.core.perc_detect_target("agentview", "item")
    finally:
        logger.close()
