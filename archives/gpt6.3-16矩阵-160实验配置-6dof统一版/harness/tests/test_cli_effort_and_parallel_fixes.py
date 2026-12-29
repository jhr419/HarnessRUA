from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_geometry_and_anchors import SceneAdapter, scene_frame, tracked
from test_grasp_recovery import setup_engine

from harness_rua.adapters.base import EmbodimentProfile
from harness_rua.adapters.libero_adapter import LiberoEnvAdapter
from harness_rua.core.transform import TransformManager
from harness_rua.core.types import BBox2D, ExecStatus, ExecutionResult, Pose3D
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import create_llm_client
from harness_rua.tools.tier1_core import CoreTools, ToolError, VLMDetector


@pytest.mark.parametrize(
    "model", ["codex-cli:gpt-6.3@medium", "gpt-6.3-astra@medium", "gpt-6.3-astra"]
)
def test_effort(tmp_path, model):
    cfg = dict(model=model, llm_cli_bin="/bin/echo")
    if "@" not in model:
        cfg.update(reasoning_effort="medium", llm_backend="codex-cli")
    client = create_llm_client(cfg)
    cmd, _ = client._command(tmp_path, [], "hello", {})
    i = cmd.index("-m")
    assert cmd[i : i + 4] == ["-m", "gpt-6.3-astra", "-c", 'model_reasoning_effort="medium"']
    assert {"read-only", "--ignore-user-config", "mcp_servers={}", "--ephemeral"} <= set(cmd)
    with pytest.raises(ValueError):
        create_llm_client(dict(cfg, llm_cli_extra_args="-c arbitrary=true"))


def test_early_done_is_not_horizon():
    a = object.__new__(LiberoEnvAdapter)
    a._step_count = 0
    a.horizon = 3
    a.episode_terminated = False
    a.env = SimpleNamespace(step=lambda action: ({}, 0, True, {}))
    a._emit_video_frame = lambda: None
    a._step([])
    a._step([])
    assert not a.episode_terminated
    with pytest.raises(ToolError) as ex:
        a._step([])
    assert ex.value.code == "EXC_EPISODE_TERMINATED" and a._step_count == 3


def test_place_and_stale(tmp_path):
    e, log = setup_engine(tmp_path, [{"tool_calls": [], "transition": "FIND_PLACE"}])
    try:
        e.adapter.profile = EmbodimentProfile.from_yaml(
            Path(__file__).parents[1] / "configs/embodiments/franka_panda_osc.yaml"
        )
        e.adapter.pose = Pose3D(xyz=(0.4, 0, 0.35))
        obj = tracked("plate", (0.76, 0, 0.1), (0.2, 0.18, 0.02))
        obj.center_pose_world = obj.pose_world
        obj.bbox_1000 = (100, 100, 300, 300)
        obj.camera_to_world = np.eye(4).tolist()
        e.world.objects["plate"] = obj
        pid = e.core.plan_motion("arm_0", "plate", "place")["plan_id"]
        assert e.world.cached_plans[pid][-1].xyz[0] == pytest.approx(0.76)
        e.dest_ref = "plate"
        e.state_id = "PLAN_PLACE_PATH"
        e.world.objects["item"].status = "held"
        e.adapter.width = 0.03
        obj.center_pose_world = Pose3D(xyz=(0.95, 0, 0.1))
        with pytest.raises(ToolError) as ex:
            e.core.plan_motion("arm_0", "plate", "place")
        assert e._recover(ex.value) == "FIND_PLACE"
        assert obj.status == "stale" and e.dest_ref is None and e.world.excluded_regions
    finally:
        log.close()


@pytest.mark.parametrize(
    "gap,side,accepted", [(0.03, 0, True), (0.04, 0, False), (0.02, 0.02, False)]
)
def test_handle(tmp_path, monkeypatch, gap, side, accepted):
    e, log = setup_engine(tmp_path, [])
    try:
        obj = e.world.objects["item"]
        obj.outward_normal_base = (-1, 0, 0)
        points = np.tile(obj.pose_world.xyz, (100, 1))
        points[:20, 0] -= 0.035
        monkeypatch.setattr(e.tm, "_extract_foreground_points", lambda *args: (points, None))
        obj.front_offset_m = e.tm.front_offset(
            scene_frame(), BBox2D(u1=1, v1=1, u2=9, v2=9), obj.outward_normal_base, obj.pose_world
        )
        pid = e.core.plan_motion("arm_0", "item", "pull_push", direction="open")["plan_id"]
        goal = e.world.cached_plans[pid][e.world.interaction_plans[pid].contact_index]
        assert goal.xyz[0] == pytest.approx(obj.pose_world.xyz[0] - 0.026)
        orig = e.adapter.follow_waypoints

        def move(arm, poses, token):
            if poses == [goal]:
                e.adapter.pose = goal.model_copy(
                    update={"xyz": tuple(np.add(goal.xyz, (-gap, side, 0)))}
                )
                return ExecutionResult(status=ExecStatus.COLLISION, final_tcp_world=e.adapter.pose)
            return orig(arm, poses, token)

        e.adapter.follow_waypoints = move
        if accepted:
            result = e.core.exec_motion("arm_0", pid)
            assert any(x.get("contact_engaged") for x in result["actions"])
            assert any(x[:2] == ("gripper", 0) for x in e.adapter.trace)
        else:
            with pytest.raises(ToolError):
                e.core.exec_motion("arm_0", pid)
            assert not any(x[:2] == ("gripper", 0) for x in e.adapter.trace)
    finally:
        log.close()


def test_pair():
    seen = []

    class Client:
        def complete(self, messages, purpose):
            seen.extend(messages[0]["content"])
            return dict(found=False)

    frame = scene_frame()
    core = CoreTools(SceneAdapter(frame), TransformManager(), WorldState(), VLMDetector(Client()))
    core.initial_scene_rgb = 255 - frame.rgb
    with pytest.raises(ToolError):
        core._detect(frame, "item", "verify_done")
    images = [p["image_url"]["url"] for p in seen if p["type"] == "image_url"]
    assert len(set(images)) == 2
    assert "Before task" in seen[1]["text"] and "Current scene" in seen[3]["text"]
