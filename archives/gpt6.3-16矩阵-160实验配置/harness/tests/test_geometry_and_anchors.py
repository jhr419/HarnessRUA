from types import SimpleNamespace

import numpy as np
import pytest

from harness_rua.adapters.base import EmbodimentProfile
from harness_rua.core.transform import TransformManager
from harness_rua.core.types import ArmState, BBox2D, CameraFrame, Pose3D
from harness_rua.core.world_state import TrackedObject3D, WorldState
from harness_rua.tools.tier1_core import ColorHeuristicDetector, CoreTools, ToolError, VLMDetector


def scene_frame(hollow=False):
    depth = np.ones((100, 100), np.float32)
    depth[30:70, 30:70] = 0.95
    if hollow:
        depth[42:58, 42:58] = 1.0
    matrix = np.diag([1.0, -1.0, -1.0, 1.0])
    matrix[2, 3] = 1.0
    return CameraFrame(
        "cam",
        np.zeros((100, 100, 3), np.uint8),
        depth,
        np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]]),
        matrix,
        2.0,
    )


class SceneAdapter:
    def __init__(self, frame):
        self.profile = EmbodimentProfile(place_radius_m=0.025, camera_ids=("cam",))
        self.frame = frame
        self.width = 0.09

    def get_arm_state(self, arm_id):
        return ArmState(
            arm_id=arm_id, tcp_pose_world=Pose3D(xyz=(0, 0, 0.3)), gripper_width_m=self.width
        )

    def get_camera_frame(self, camera_id):
        return self.frame

    def sync_transforms(self, tm):
        tm.set_transform(
            "arm_base", "ee_tcp", self.get_arm_state("arm_0").tcp_pose_world.to_matrix(), True
        )


@pytest.mark.parametrize(
    "label,hollow",
    [
        ("mystery_vessel", True),
        ("renamed_thing", True),
        ("mystery_vessel", False),
        ("bowl cup mug", False),
    ],
)
def test_rim_selection_depends_only_on_3d_depression(label, hollow, monkeypatch):
    from dataclasses import replace

    # Keep the synthetic vessel within the new 28 cm foreground-size contract.
    frame = scene_frame(hollow)
    frame = replace(frame, K=np.array([[110, 0, 50], [0, 110, 50], [0, 0, 1]]))
    adapter = SceneAdapter(frame)
    tm = TransformManager()
    core = CoreTools(adapter, tm, WorldState(), ColorHeuristicDetector())
    axes = []
    estimate = tm.estimate_top_grasp

    def record(*args, **kwargs):
        axes.append(kwargs["rim_axis_world"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(tm, "estimate_top_grasp", record)
    result = core.perc_project_3d("cam", [30, 30, 70, 70], label)
    assert (axes[0] is not None) == hollow
    if hollow:
        assert result["grasp_pose_world"]["xyz"][1] > 0.15
    else:
        np.testing.assert_allclose(result["grasp_pose_world"]["xyz"], [0, 0, 0.05], atol=1e-6)


def test_insufficient_rim_candidates_fall_back_to_top_ray(monkeypatch):
    tm = TransformManager()
    frame, box = scene_frame(True), BBox2D(u1=30, v1=30, u2=70, v2=70)
    normal = tm.estimate_top_grasp(frame, box)
    monkeypatch.setattr(tm, "estimate_object_center", lambda *_: Pose3D(xyz=(10, 10, 0.05)))
    fallback = tm.estimate_top_grasp(frame, box, np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(fallback.xyz, normal.xyz)


@pytest.mark.parametrize(
    "xyz,expected",
    [
        ((0, 0, 0.5), (500, 500)),
        ((0.1, 0, 0.5), (700, 500)),
        ((0, 0, 1.1), None),
        ((1, 0, 0.5), None),
        ((0, 1, 0.5), None),
    ],
)
def test_world_to_pixel_1000(xyz, expected):
    assert (
        TransformManager().project_world_to_pixel_1000(Pose3D(xyz=xyz), scene_frame()) == expected
    )


def test_projection_honors_moving_base_frame():
    tm = TransformManager()
    tm.set_transform("world", "base_link", Pose3D(xyz=(0.1, 0, 0)).to_matrix(), True)
    pose = Pose3D(xyz=(0, 0, 0.5), frame_id="arm_base")
    assert tm.project_world_to_pixel_1000(pose, scene_frame()) == (700, 500)


def tracked(name, xyz, size):
    return TrackedObject3D(
        object_id=name,
        label=name,
        pose_world=Pose3D(xyz=xyz),
        center_pose_world=Pose3D(xyz=xyz),
        size_xyz=size,
        source_camera="cam",
    )


@pytest.mark.parametrize("offset,passes", [(0.045, True), (0.10, False)])
def test_large_destination_adaptive_radius(offset, passes, monkeypatch):
    adapter = SceneAdapter(scene_frame())
    world = WorldState(
        objects={
            "target": tracked("target", (offset, 0, 0.05), (0.02, 0.02, 0.02)),
            "dest": tracked("dest", (0, 0, 0.05), (0.24, 0.24, 0.04)),
        }
    )
    core = CoreTools(adapter, TransformManager(), world, ColorHeuristicDetector())
    monkeypatch.setattr(
        core, "_detect", lambda *args: {"bbox": {"u1": 30, "v1": 30, "u2": 70, "v2": 70}}
    )
    monkeypatch.setattr(
        core.tm, "estimate_object_center", lambda *args: world.objects["target"].pose_world
    )
    if passes:
        assert core.verify_physical_state("arm_0", "cam", "done", "target", "dest")["verified"]
    else:
        with pytest.raises(ToolError, match="EXC_PLACE_MISSED"):
            core.verify_physical_state("arm_0", "cam", "done", "target", "dest")
        assert not world.verified_done


def test_vlm_verification_purposes_and_normalized_anchors():
    calls = []

    class Client:
        def complete(self, messages, purpose="general"):
            calls.append((purpose, messages[0]["content"][0]["text"]))
            return {"found": True, "bbox_1000": [300, 300, 700, 700], "confidence": 1.0}

    adapter = SceneAdapter(scene_frame())
    adapter.profile.track_held_pose = True
    world = WorldState(
        objects={
            "obj_mystery": tracked("mystery", (0, 0, 0.05), (0.02, 0.02, 0.02)),
            "dest": tracked("dest", (0, 0, 0.05), (0.24, 0.24, 0.04)),
        }
    )
    core = CoreTools(adapter, TransformManager(), world, VLMDetector(Client()))
    core.perc_detect_target("cam", "mystery")
    adapter.width = 0.02
    core.verify_physical_state("arm_0", "cam", "grasp", "obj_mystery")
    adapter.width = 0.09
    core.verify_physical_state("arm_0", "cam", "done", "obj_mystery", "dest")
    assert [p for p, _ in calls] == ["detect_target", "verify_held", "verify_done"]
    assert "(500, 500)" in calls[1][1] and "(500, 500)" in calls[2][1]


@pytest.mark.parametrize("reuse", [True, False])
def test_recording_reuses_observations_when_resolutions_match(reuse):
    from harness_rua.adapters.libero_adapter import LiberoEnvAdapter

    adapter = LiberoEnvAdapter.__new__(LiberoEnvAdapter)
    adapter.width = adapter.height = 512
    adapter.profile = EmbodimentProfile(camera_ids=("fixed", "wrist"))
    image = np.zeros((512, 512, 3), np.uint8)
    image[0, :, 0] = 255
    adapter.obs = {name + "_image": image for name in adapter.profile.camera_ids} if reuse else None
    rendered = []

    def render(width, height, **kwargs):
        rendered.append(kwargs["camera_name"])
        return image

    adapter.env = SimpleNamespace(
        env=SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(time=1.0), render=render))
    )
    captured = []
    adapter.set_frame_observer(lambda views, timestamp: captured.append((views, timestamp)))
    adapter._emit_video_frame()
    assert rendered == ([] if reuse else ["fixed", "wrist"])
    for rgb in captured[0][0].values():
        assert rgb.flags.c_contiguous
        assert (rgb[-1, :, 0] == 255).all() and not rgb[0].any()
