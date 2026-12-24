import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from test_non_pickplace_actions import RecordingAdapter, tracked

from harness_rua.core.engine import HarnessEngine
from harness_rua.core.event_log import EventLogger
from harness_rua.core.transform import TransformManager
from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import TaskStep, WorldState
from harness_rua.llm.client import ScriptedMockLLMClient
from harness_rua.runner.episode_runner import run_single_episode
from harness_rua.tools.registry import ToolDispatcher
from harness_rua.tools.tier1_core import ColorHeuristicDetector, CoreTools, ToolError, VLMDetector
from harness_rua.tools.tier2_recovery import RecoveryTools


def setup_engine(tmp_path, responses):
    adapter = RecordingAdapter()
    logger = EventLogger(tmp_path / "events.jsonl")
    world = WorldState(
        instruction="move item",
        task_plan=[TaskStep(step_id="0", target_name="item", dest_name="dest")],
        objects={"item": tracked("item")},
    )
    llm = ScriptedMockLLMClient(responses=responses)
    engine = HarnessEngine(
        adapter, TransformManager(), world, logger, llm, ColorHeuristicDetector()
    )
    engine.tm = TransformManager()
    engine.core = CoreTools(adapter, engine.tm, world, ColorHeuristicDetector(), engine.token)
    engine.target_ref = "item"
    return engine, logger


def test_argument_errors_are_distinct_from_execution_value_error(tmp_path):
    engine, logger = setup_engine(tmp_path, [])
    try:
        dispatcher = ToolDispatcher(engine.core, logger)
        dispatcher.allowed_tools = ("exec_motion",)
        bad = dispatcher.call("exec_motion", {"bad_key": 1})
        assert bad["error"] == "EXC_INVALID_ARGS" and "Required params" in bad["message"]

        def internal(arm_id: str, plan_id: str):
            raise ValueError("internal controller failure")

        dispatcher._functions["exec_motion"] = internal
        bad = dispatcher.call("exec_motion", {"arm_id": "arm_0", "plan_id": "plan_0"})
        assert bad["error"] == "EXC_TOOL_ERROR" and bad["message"] == "internal controller failure"
    finally:
        logger.close()


def test_terminal_episode_stops_before_recovery_llm(tmp_path):
    from test_v06_agent import call, decision, finish

    engine, logger = setup_engine(tmp_path, [decision(call("move", "back")), finish()])

    def terminate(*a):
        raise ToolError("EXC_EPISODE_TERMINATED")

    engine.handlers["move"] = terminate
    try:
        r = engine.run()
        assert r["reason"] == "cancelled" and r["llm_calls"] == 1 and not r["infra_crash"]
    finally:
        logger.close()


def test_libero_done_is_sticky_and_final_frame_emitted():
    from harness_rua.adapters.libero_adapter import LiberoEnvAdapter

    adapter = object.__new__(LiberoEnvAdapter)
    calls = []
    adapter.episode_terminated = False
    adapter.horizon = 1
    adapter._step_count = 0
    adapter.env = SimpleNamespace(step=lambda a: (calls.append(a) or {}, 0, True, {}))
    adapter._emit_video_frame = lambda: calls.append("frame")
    for _ in range(2):
        with pytest.raises(ToolError) as caught:
            adapter._step([0])
        assert caught.value.code == "EXC_EPISODE_TERMINATED"
    assert len(calls) == 2 and calls[-1] == "frame"


def test_reach_gate_and_radial_reset():
    adapter = RecordingAdapter()
    adapter.profile.workspace_max = (0.8, 0.8, 0.8)
    adapter.profile.max_reach_xy = 0.70
    adapter.profile.max_reach_3d = 0.76
    adapter.pose = Pose3D(xyz=(0.4, 0, 0.35))
    core = CoreTools(
        adapter,
        TransformManager(),
        WorldState(objects={"far": tracked("far", (0.776, 0, 0.1))}),
        ColorHeuristicDetector(),
    )
    with pytest.raises(ToolError) as caught:
        core.plan_motion("arm_0", "far", "grasp")
    assert caught.value.code == "EXC_OUT_OF_WORKSPACE" and "xy_radius" in str(caught.value)
    assert not adapter.trace
    adapter.pose = Pose3D(xyz=(0.72, 0.1, 0.25))
    RecoveryTools(core).recov_reset_safe("arm_0")
    motions = [item[1] for item in adapter.trace if item[0] == "motion"]
    assert motions[0].xyz == pytest.approx((0.45, 0.1, 0.31))  # profile safe height .25
    assert motions[-1].xyz == core.home_pose.xyz


def test_empty_call_rejected(tmp_path):
    from test_v06_agent import decision, run

    e, result = run(tmp_path, [decision(), decision()])
    assert result["reason"] == "protocol_error" and result["llm_calls"] == 2 and not e.adapter.calls


def test_redetect_requires_new_observation(tmp_path):
    from test_v06_agent import call, decision, finish, run

    q = decision(call("locate_entity", "item"))
    e, r = run(tmp_path, [q, q, decision(call("observe_from", "item")), q, finish()])
    assert [n for n, _ in e.adapter.calls] == ["locate_entity", "observe_from", "locate_entity"]
    assert r["harness_done"]


def test_failed_box_reaches_vlm_as_negative_hint(tmp_path):
    engine, logger = setup_engine(tmp_path, [{"tool_calls": [], "transition": "FIND_OBJECT"}])
    engine.state_id = "PLAN_GRASP_PATH"
    obj = engine.world.objects["item"]
    obj.bbox_1000 = (1, 2, 3, 4)
    obj.camera_to_world = np.eye(4).tolist()
    obj.source_camera = "agentview"

    class Client:
        def complete(self, messages, purpose):
            text = messages[0]["content"][0]["text"]
            assert "DO NOT re-select" in text and "label_check" in text
            return {"found": False, "confidence": 0, "label_check": "no other match"}

    engine.core.detector = VLMDetector(Client())
    try:
        engine.core.exclude_target("item", "EXC_OUT_OF_WORKSPACE")
        with pytest.raises(ToolError):
            engine.core.perc_detect_target("agentview", "item")
    finally:
        logger.close()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg needed")
def test_episode_bundle_is_portable_with_synced_frames(tmp_path):
    result = run_single_episode(
        {
            "job_id": "bundle_test",
            "env": "mujoco_stub",
            "model": "scripted",
            "output_dir": str(tmp_path),
            "save_video": True,
            "timeout_s": 60,
        }
    )
    assert result["objective_success"], result
    bundle = tmp_path / "episodes" / result["episode_uid"]
    copied = tmp_path / "portable"
    shutil.copytree(bundle, copied)
    for name in ["manifest.json", "events.jsonl", "video.mp4", "frames.jsonl", "llm_frames"]:
        assert (copied / name).exists()
    events = [json.loads(x) for x in (copied / "events.jsonl").read_text().splitlines()]
    frames = [json.loads(x) for x in (copied / "frames.jsonl").read_text().splitlines()]
    assert events[0]["event_index"] == 0
    assert [e["event_index"] for e in events] == list(range(len(events)))
    assert all(0 <= e["video_frame_idx"] < len(frames) for e in events)
    assert all(e["sim_time_s"] >= 0 and e["wall_clock_s"] >= 0 for e in events)
    assert all("active_tool" in f for f in frames)
    for e in events:
        for ref in e.get("image_refs", []):
            assert ref.startswith("llm_frames/") and (copied / ref).exists()
    assert (tmp_path / "trajectories/bundle_test.jsonl").is_file()


def test_spherical_reach_is_checked_in_shoulder_frame():
    from harness_rua.adapters.base import EmbodimentProfile

    profile = EmbodimentProfile(workspace_max=(0.8, 0.8, 0.8), max_reach_xy=0.7, max_reach_3d=0.76)
    assert profile.contains(Pose3D(xyz=(0.4, 0, 0.35)), TransformManager())
    assert not profile.contains(Pose3D(xyz=(0.65, 0, 0.8)), TransformManager())


def test_finalize_clock_does_not_read_destroyed_adapter(tmp_path, monkeypatch):
    from harness_rua.adapters.mujoco_stub import NativeMuJoCoPickPlaceAdapter

    close = NativeMuJoCoPickPlaceAdapter.close
    state = NativeMuJoCoPickPlaceAdapter.get_arm_state

    def destroy(self):
        close(self)
        self._destroyed_for_test = True

    def guarded(self, *args, **kwargs):
        if getattr(self, "_destroyed_for_test", False):
            raise ValueError("reading destroyed adapter")
        return state(self, *args, **kwargs)

    monkeypatch.setattr(NativeMuJoCoPickPlaceAdapter, "close", destroy)
    monkeypatch.setattr(NativeMuJoCoPickPlaceAdapter, "get_arm_state", guarded)
    result = run_single_episode(
        {
            "job_id": "close_clock",
            "env": "mujoco_stub",
            "model": "scripted",
            "output_dir": str(tmp_path),
            "timeout_s": 30,
        }
    )
    assert result["harness_done"] and result["objective_success"]
    manifest = json.loads(
        (tmp_path / "episodes" / result["episode_uid"] / "manifest.json").read_text()
    )
    assert manifest["status"] == "complete"
