import json
import time
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError
from test_geometry_and_anchors import SceneAdapter, scene_frame
from test_grasp_recovery import setup_engine
from test_non_pickplace_actions import RecordingAdapter, tracked

from harness_rua.core.transform import TransformManager
from harness_rua.core.types import BBox2D, Pose3D
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import OpenAICompatibleClient, is_infrastructure_error
from harness_rua.runner.budget import EpisodeBudgetExceeded
from harness_rua.tools.tier1_core import CoreTools, ToolError, VLMDetection, VLMDetector

WRIST = "robot0_eye_in_hand"


def test_empty_negative_and_invalid_positive():
    result = VLMDetection(found=False, bbox_1000=[], alt_bbox_1000=[])
    assert result.bbox_1000 is result.alt_bbox_1000 is None
    for box in ([], None, [1, 2, 1, 4], [0, 2, 1, 1], [1, 2, 3], [1, 2, 3, "4"]):
        with pytest.raises(ValidationError):
            VLMDetection(found=True, bbox_1000=box)


def test_immediate_rejection_and_alternate_mapping():
    frame = replace(
        scene_frame(),
        rgb=np.zeros((512, 512, 3), np.uint8),
        depth_m=np.ones((512, 512), np.float32),
    )
    world = WorldState()
    main = [50, 50, 100, 100]
    alt = [400, 400, 450, 450]
    calls = []

    class Client:
        def complete(self, messages, purpose):
            calls.append(purpose)
            if purpose == "detect_target":
                return dict(found=True, bbox_1000=main, alt_bbox_1000=alt, confidence=0.5)
            if len(calls) == 2:
                return dict(found=False, bbox_1000=[])
            assert world.excluded_regions[0]["reason"] == "zoom_rejected"
            assert world.excluded_regions[0]["bbox_1000"] == main
            return dict(found=True, bbox_1000=[250, 250, 750, 750], confidence=0.2)

    core = CoreTools(SceneAdapter(frame), TransformManager(), world, VLMDetector(Client()))
    for _ in range(2):
        box = core.perc_detect_target("cam", "item")["bbox"]
        assert [box[k] for k in ("u1", "v1", "u2", "v2")] == [178, 178, 258, 258]
    assert calls == [
        "detect_target",
        "detect_target_zoom",
        "detect_target_zoom",
        "detect_target",
        "detect_target_zoom",
    ]
    assert len(world.excluded_regions) == 1


def test_failed_area_can_be_refined_if_only_choice():
    class Client:
        def complete(self, messages, purpose):
            return dict(found=True, bbox_1000=[200, 200, 600, 600], confidence=0.8)

    assert (
        VLMDetector(Client())
        .detect(scene_frame(), "item", excluded_regions=[{"bbox_1000": [200, 200, 600, 600]}])
        .found
    )


@pytest.mark.parametrize("reject", [False, True])
def test_retry_only_after_new_exclusion_then_project_wrist(tmp_path, reject):
    engine, log = setup_engine(tmp_path, [])
    engine.adapter.profile.camera_ids = ("agentview", WRIST)
    engine.state_id = "FIND_OBJECT"
    engine.dispatcher.allowed_tools = engine.states["FIND_OBJECT"].allowed_tools
    engine.adapter.get_camera_frame = lambda camera_id: replace(scene_frame(), camera_id=camera_id)
    answers = iter(
        (
            [dict(found=True, bbox_1000=[50, 50, 100, 100], confidence=0.8), dict(found=False)]
            if reject
            else []
        )
        + [dict(found=False), dict(found=True, bbox_1000=[300, 300, 700, 700], confidence=0.9)]
    )

    class Client:
        def complete(self, messages, purpose):
            return next(answers)

    engine.core.detector = VLMDetector(Client())
    try:
        ref = engine._locate("item")
        assert engine.world.objects[ref].source_camera == WRIST
        assert engine.world.active_camera == "agentview"
        assert [
            e["call"]["arguments"]["camera_id"] for e in log.events if e["type"] == "ToolEvent"
        ] == ["agentview"] * (1 + reject) + [WRIST, WRIST]
    finally:
        log.close()


def test_view_guard_and_context(tmp_path):
    engine, log = setup_engine(tmp_path, [])
    engine.adapter.profile.camera_ids = ("agentview", WRIST)
    switch = engine.dispatcher.recovery.recov_adjust_view
    try:
        payload = json.loads(
            engine.context.rebuild("LLM_RECOVERY", recovery=True)[-1]["content"][0]["text"]
        )
        assert payload["available_cameras"] == ["agentview", WRIST]
        assert payload["active_camera"] == "agentview"
        for camera in ("agentview", WRIST):
            if camera == WRIST:
                switch(camera)
            with pytest.raises(ToolError) as exc:
                switch(camera)
            assert exc.value.code == "EXC_NO_VIEW_CHANGE"
        engine.adapter.pose = Pose3D(xyz=(0.015, -0.18, 0.25))
        switch(WRIST)
        engine.adapter.pose = Pose3D.from_rpy_degrees((0.015, -0.18, 0.25), (0, 0, 5))
        switch(WRIST)
    finally:
        log.close()


@pytest.mark.parametrize("span,hollow", [(0.06, False), (0.13, True)])
def test_oblique_surface_and_open_bowl(monkeypatch, span, hollow):
    tm = TransformManager()
    x, y = np.meshgrid(np.arange(-49, 50), np.arange(-49, 50))
    disk = x * x + y * y < 2500
    x, y = x[disk], y[disk]
    z = np.where(x * x + y * y > 625, 0.035, 0) if hollow else np.where(y < -20, 0.035, 0)
    points = np.column_stack((x * span / 100, y * span / 100, z))
    pixels = np.column_stack((x + 50, y + 50))
    monkeypatch.setattr(tm, "_extract_foreground_points", lambda *args: (points, pixels))
    assert tm.is_hollow_container(scene_frame(), BBox2D(u1=0, u2=100, v1=0, v2=100)) == hollow


@pytest.mark.parametrize("height", [0.002, 0.0079, 0.008, 0.01])
def test_flat_guard_boundary(height):
    obj = tracked("item")
    obj.protrusion_m = height
    core = CoreTools(
        RecordingAdapter(), TransformManager(), WorldState(objects={"item": obj}), None
    )
    if height < 0.008:
        with pytest.raises(ToolError) as exc:
            core.plan_motion("arm_0", "item", "grasp")
        assert exc.value.code == "EXC_FLAT_SURFACE"
    else:
        assert core.plan_motion("arm_0", "item", "grasp")["plan_id"]


def test_episode_expiry_is_not_request_timeout(tmp_path):
    engine, log = setup_engine(tmp_path, [])
    client = OpenAICompatibleClient(
        model="unit", api_key="unit", deadline_monotonic=time.monotonic() - 1, logger=log
    )
    try:
        engine.llm = client
        client.calls = 3
        result = engine.run()
        assert result["budget_exhausted"] and not result["infra_crash"]
        assert result["reason"] == str(EpisodeBudgetExceeded())
        assert not next(e for e in log.events if e["type"] == "LLMCallEvent")["raw_response"][
            "infra_crash"
        ]
        assert is_infrastructure_error(TimeoutError("endpoint"))
    finally:
        client.client.close()
        log.close()
