import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_geometry_and_anchors import SceneAdapter, scene_frame, tracked

from harness_rua.core.event_log import ContextRebuilder, EventLogger, StateEnterEvent
from harness_rua.core.transform import TransformManager
from harness_rua.core.types import BBox2D, CameraFrame, Pose3D
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import parse_json_response
from harness_rua.tools.registry import ToolDispatcher
from harness_rua.tools.tier1_core import ColorHeuristicDetector, CoreTools, ToolError


def depth_scene(hollow=False):
    depth = np.full((100, 100), 1.5, np.float32)
    depth[25:75, 25:75] = 0.95
    if hollow:
        depth[40:60, 40:60] = 1.0
    extrinsic = np.diag([1.0, -1.0, -1.0, 1.0])
    extrinsic[2, 3] = 1
    return CameraFrame(
        "cam",
        np.zeros((100, 100, 3), np.uint8),
        depth,
        np.array([[200, 0, 50], [0, 200, 50], [0, 0, 1]]),
        extrinsic,
        0,
    )


@pytest.mark.parametrize("hollow", [False, True])
def test_foreground_and_ring_core(hollow):
    frame = depth_scene(hollow)
    box = BBox2D(u1=20, v1=20, u2=80, v2=80)
    tm = TransformManager()
    points, pixels = tm._extract_foreground_points(frame, box)
    assert len(points) == 2500 and len(pixels) == len(points)
    _, size = tm.unproject_bbox_median(frame, box)
    assert max(size[:2]) < 0.28
    assert tm.is_hollow_container(frame, box) == hollow
    adapter = SceneAdapter(frame)
    core = CoreTools(adapter, tm, WorldState(), ColorHeuristicDetector())
    obj = core.perc_project_3d("cam", [20, 20, 80, 80], "unnamed")["object_id"]
    tracked_obj = core.world.objects[obj]
    shift = np.linalg.norm(
        np.subtract(tracked_obj.grasp_pose_world.xyz[:2], tracked_obj.center_pose_world.xyz[:2])
    )
    assert (shift > 0.02) == hollow
    assert shift <= 0.65 * max(size[:2])


@pytest.mark.parametrize("missing", [False, True])
def test_wrist_fallback_does_not_bind_remote_distractor(missing, monkeypatch):
    adapter = SceneAdapter(scene_frame())
    adapter.profile.camera_ids = ("cam", "wrist_cam")
    world = WorldState(
        objects={
            "target": tracked("target", (0, 0, 0.05), (0.02,) * 3),
            "dest": tracked("basket", (0, 0, 0.05), (0.24, 0.24, 0.04)),
        }
    )
    core = CoreTools(adapter, TransformManager(), world, ColorHeuristicDetector())
    views = []
    original = world.objects["target"].model_dump()

    def detect(frame, desc, purpose):
        assert "anchor" in desc and purpose == "verify_done"
        assert world.objects["target"].model_dump() == original
        views.append(len(views))
        if missing and len(views) == 1:
            raise ToolError("EXC_NOT_FOUND")
        return {"bbox": {"u1": 30, "v1": 30, "u2": 70, "v2": 70}}

    monkeypatch.setattr(core, "_detect", detect)
    monkeypatch.setattr(
        core.tm,
        "estimate_object_center",
        lambda *args: Pose3D(xyz=(0.48 if len(views) == 1 else 0, 0, 0.05)),
    )
    result = core.verify_physical_state("arm_0", "cam", "done", "target", "dest")
    assert result["verified"] and len(views) == 2
    assert world.objects["target"].source_camera == "wrist_cam"
    assert world.objects["target"].center_pose_world.xyz[0] == 0


def test_both_views_reject_distractor_without_mutation(monkeypatch):
    adapter = SceneAdapter(scene_frame())
    adapter.profile.camera_ids = ("cam", "wrist_cam")
    world = WorldState(
        objects={
            "target": tracked("target", (0, 0, 0.05), (0.02,) * 3),
            "dest": tracked("dest", (0, 0, 0.05), (0.24, 0.24, 0.04)),
        }
    )
    core = CoreTools(adapter, TransformManager(), world, ColorHeuristicDetector())
    original = world.objects["target"].model_dump()
    monkeypatch.setattr(
        core, "_detect", lambda *a: {"bbox": {"u1": 30, "v1": 30, "u2": 70, "v2": 70}}
    )
    monkeypatch.setattr(core.tm, "estimate_object_center", lambda *a: Pose3D(xyz=(0.48, 0, 0.05)))
    with pytest.raises(ToolError, match="cam: distance=0.480000 m; wrist_cam: distance=0.480000 m"):
        core.verify_physical_state("arm_0", "cam", "done", "target", "dest")
    assert world.objects["target"].model_dump() == original


def test_slim_recovery_preserves_safety_and_spatial_card(tmp_path):
    adapter = SceneAdapter(scene_frame())
    world = WorldState(
        objects={"target": tracked("target", (0, 0, 0.05), (0.02,) * 3)},
        cached_plans={"plan_0": [Pose3D(xyz=(0.123456789, 0, 0.2))]},
    )
    logger = EventLogger(tmp_path / "slim.jsonl")
    try:
        logger.append(
            StateEnterEvent(
                state_id="VERIFY_GRASP", is_checkpoint=True, snapshot=world.model_dump(mode="json")
            )
        )
        messages = ContextRebuilder(logger, world, TransformManager(), adapter).rebuild(
            "LLM_RECOVERY", recovery=True
        )
        payload = json.loads(messages[-1]["content"][0]["text"])
        assert "cached_plans" not in payload["world"] and payload["world"]["cached_plan_ids"] == [
            "plan_0"
        ]
        assert "snapshot" not in json.dumps(payload) and ".123456789" not in json.dumps(payload)
        assert set(payload["world"]["objects"]["target"]) == {
            "object_id",
            "label",
            "status",
            "size_xyz",
        }
        assert payload["is_holding_object"] is False and payload["is_engaged_with_target"] is False
        assert "delta_from_tcp" in messages[-1]["content"][1]["text"]
    finally:
        logger.close()


@pytest.mark.parametrize(
    "text",
    [
        '{"x":1}',
        '```json\n{"x":1}\n```',
        'Before\n```json\n{"x":1}\n```\nAfter',
        'Explain {"x":1} done',
    ],
)
def test_json_extraction(text):
    assert parse_json_response(text) == {"x": 1}


@pytest.mark.parametrize("text", ["[]", "no JSON", "prefix {broken", "null"])
def test_invalid_json_stays_invalid(text):
    with pytest.raises(ValueError):
        parse_json_response(text)


def test_precise_tool_signature_and_no_action_on_bad_args(tmp_path):
    core = CoreTools(
        SceneAdapter(scene_frame()), TransformManager(), WorldState(), ColorHeuristicDetector()
    )
    logger = EventLogger(tmp_path / "tools.jsonl")
    try:
        dispatcher = ToolDispatcher(core, logger)
        dispatcher.allowed_tools = ("recov_move_delta",)
        result = dispatcher.call("recov_move_delta", {"arm_id": "arm_0", "delta_xyz": [0, 0, 0.01]})
        assert result["error"] == "EXC_INVALID_ARGS"
        assert "Required params: ['arm_id', 'dxyz_m']" in result["message"]
        assert "allowed params: ['arm_id', 'dxyz_m', 'drpy_deg', 'frame']" in result["message"]
    finally:
        logger.close()


def test_request_timeout_is_clipped_to_remaining_deadline(monkeypatch):
    import time

    from harness_rua.llm.client import OpenAICompatibleClient

    client = OpenAICompatibleClient(
        model="unit", api_key="unit", timeout=75, deadline_monotonic=time.monotonic() + 2
    )
    seen = []

    def create(**kwargs):
        seen.append(kwargs["timeout"])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="{}", tool_calls=None), finish_reason="stop"
                )
            ]
        )

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    try:
        assert client.complete([]) == {}
        assert 0 < seen[0] <= 2
    finally:
        client.client.close()
