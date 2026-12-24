import json
import sys

import numpy as np
import pytest

from harness_rua import platform_setup
from harness_rua.adapters.libero_adapter import LiberoEnvAdapter
from harness_rua.core.event_log import ContextRebuilder, EventLogger, StateEnterEvent, ToolEvent
from harness_rua.core.transform import TransformManager
from harness_rua.core.types import CancelToken, ExecStatus, Pose3D
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import SYSTEM_PROMPT, OpenAICompatibleClient
from harness_rua.tools.registry import tool_schemas


def test_platform_selection(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    with pytest.warns(UserWarning):
        assert platform_setup.configure_mujoco_platform() == "cgl"
    import os

    assert "MUJOCO_GL" not in os.environ
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform_setup.ctypes.util, "find_library", lambda _: "libEGL.so")
    assert platform_setup.configure_mujoco_platform(5, 2) == "egl"
    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
    monkeypatch.delenv("MUJOCO_GL")
    assert platform_setup.configure_mujoco_platform(0, 0) == "osmesa"
    assert "MUJOCO_EGL_DEVICE_ID" not in os.environ
    with pytest.raises(ValueError):
        platform_setup.configure_mujoco_platform(-1, 1)


def test_topology_isolation_and_serialization():
    first, second = WorldState(), WorldState()
    first.topology["nodes"] = ["home"]
    assert second.topology == {}
    assert json.loads(first.model_dump_json())["topology"]["nodes"] == ["home"]
    token = CancelToken()
    assert not token.is_cancelled
    token.cancel()
    assert token.is_cancelled


def test_libero_closed_loop_contract(monkeypatch):
    # Contract test without importing optional simulator packages; this is NOT a LIBERO rollout.
    from harness_rua.adapters.base import EmbodimentProfile
    from harness_rua.core.types import ArmState

    env = LiberoEnvAdapter.__new__(LiberoEnvAdapter)
    env.profile = EmbodimentProfile()
    env.max_substeps = 40
    env.gripper_command = -0.7
    xyz = np.array([0.0, 0.0, 0.2])
    actions = []
    env.sync_transforms = lambda tm: None
    env.get_arm_state = lambda arm_id="arm_0": ArmState(
        arm_id=arm_id, tcp_pose_world=Pose3D(xyz=tuple(xyz)), gripper_width_m=0.08
    )

    def step(action):
        actions.append(action)
        xyz[:] += action[:3] * 0.05

    env._step = step
    goal = Pose3D(xyz=(0, 0, 0.25))
    assert env.follow_waypoints("arm_0", [goal]).success
    assert abs(xyz[2] - 0.25) < 0.008
    assert all(a[-1] == -0.7 for a in actions)
    assert (
        env.follow_waypoints("arm_0", [goal], CancelToken(lambda: True)).status
        == ExecStatus.PREEMPTED
    )
    xyz[:] = [0, 0, 0.2]
    env._step = lambda action: None
    stalled = env.follow_waypoints("arm_0", [goal])
    assert stalled.status == ExecStatus.TIMEOUT and stalled.substeps == 40
    env.max_substeps = 1
    assert env.follow_waypoints("arm_0", [goal]).status == ExecStatus.TIMEOUT


def test_checkpoint_context_repeat_warning(tmp_path):
    from harness_rua.adapters.mujoco_stub import NativeMuJoCoPickPlaceAdapter

    adapter = NativeMuJoCoPickPlaceAdapter()
    log = EventLogger(tmp_path / "ctx.jsonl")
    try:
        log.append(StateEnterEvent(state_id="FIND_OBJECT", is_checkpoint=True))
        log.append(ToolEvent(state_id="FIND_OBJECT", call={"name": "old"}, result={"ok": False}))
        log.append(StateEnterEvent(state_id="VERIFY_GRASP", is_checkpoint=True))
        for _ in range(12):
            log.append(
                ToolEvent(
                    state_id="VERIFY_GRASP",
                    call={"name": "repeat", "arguments": {}},
                    result={"ok": False, "error": "EXC_EMPTY_GRASP"},
                )
            )
        context = ContextRebuilder(log, WorldState(), TransformManager(), adapter)
        context.checkpoint(adapter.get_camera_frame("agentview").rgb)
        messages = context.rebuild("LLM_RECOVERY", recovery=True)
        text = json.dumps(messages)
        assert '"name": "old"' not in text
        assert "WARNING" in text
        trace = json.loads(messages[-1]["content"][0]["text"])["trace"]
        assert len(trace) == 10
        assert sum(p["type"] == "image_url" for p in messages[-1]["content"]) == 2
    finally:
        adapter.close()
        log.close()


def test_api_prefix_and_usage_logging(tmp_path):
    from types import SimpleNamespace

    requests = []
    log = EventLogger(tmp_path / "llm.jsonl")
    client = OpenAICompatibleClient(model="test", base_url="http://localhost:1/v1", logger=log)
    response = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4),
        choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None, content='{"ok":true}'))],
        model_dump=lambda **_: {"id": "mocked-http-response"},
    )

    def create(**kwargs):
        requests.append(kwargs)
        return response

    client.client.chat.completions.create = create
    try:
        for state in ("INIT", "LLM_RECOVERY"):
            assert client.complete(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": state}]
            ) == {"ok": True}
        assert requests[0]["tools"] == requests[1]["tools"] == tool_schemas()
        assert requests[0]["messages"][0] == requests[1]["messages"][0]
        assert len(log.events) == 2 and log.events[0]["prompt_tokens"] == 10
    finally:
        client.client.close()
        log.close()


def test_libero_depth_flip_and_optical_frame():
    from types import SimpleNamespace

    env = LiberoEnvAdapter.__new__(LiberoEnvAdapter)
    env.height, env.width = 6, 8
    near, far, expected_z = 0.1, 10.0, 1.25
    zbuffer = (1 - near / expected_z) / (1 - near / far)
    rgb = np.zeros((6, 8, 3), np.uint8)
    rgb[0, :, 0] = 200
    env.obs = {"agentview_image": rgb, "agentview_depth": np.full((6, 8, 1), zbuffer)}
    sim = SimpleNamespace(
        model=SimpleNamespace(
            vis=SimpleNamespace(map=SimpleNamespace(znear=near, zfar=far)),
            stat=SimpleNamespace(extent=1),
            camera_name2id=lambda _: 0,
            cam_fovy=np.array([60.0]),
        ),
        data=SimpleNamespace(
            time=1,
            get_camera_xmat=lambda _: np.eye(3),
            get_camera_xpos=lambda _: np.array([0.1, 0.2, 0.3]),
        ),
    )
    env.env = SimpleNamespace(env=SimpleNamespace(sim=sim))
    frame = env.get_camera_frame("agentview")
    np.testing.assert_allclose(frame.depth_m, expected_z)
    assert (frame.rgb[-1, :, 0] == 200).all() and not frame.rgb[0].any()
    np.testing.assert_array_equal(frame.cam_to_world[:3, :3], np.diag([1, -1, -1]))
    np.testing.assert_allclose(frame.cam_to_world[:3, 3], [0.1, 0.2, 0.3])


def test_failed_api_call_is_counted_and_logged(tmp_path):
    log = EventLogger(tmp_path / "api_failure.jsonl")
    client = OpenAICompatibleClient(model="test", base_url="http://localhost:1/v1", logger=log)

    def fail(**kwargs):
        raise TimeoutError("injected endpoint timeout")

    client.client.chat.completions.create = fail
    try:
        with pytest.raises(TimeoutError):
            client.complete([{"role": "user", "content": "test"}])
        assert client.calls == 1
        assert log.events[0]["raw_response"]["error_type"] == "TimeoutError"
    finally:
        client.client.close()
        log.close()


def test_direct_episode_deadline():
    import signal
    import time

    from harness_rua.runner.budget import episode_deadline

    if not hasattr(signal, "setitimer"):
        pytest.skip("POSIX direct debugging deadline")
    previous = signal.getsignal(signal.SIGALRM)
    with pytest.raises(TimeoutError, match="wall-clock budget"):
        with episode_deadline(0.02):
            time.sleep(0.05)
    assert signal.getsignal(signal.SIGALRM) == previous


def test_gateway_json_code_fences():
    from harness_rua.llm.client import parse_json_response

    assert parse_json_response('```json\n{"found":true}\n```') == {"found": True}
    assert parse_json_response(' {"found":false} ') == {"found": False}
    with pytest.raises(ValueError):
        parse_json_response("[1,2]")
    with pytest.raises(ValueError):
        parse_json_response("The object is found.")
