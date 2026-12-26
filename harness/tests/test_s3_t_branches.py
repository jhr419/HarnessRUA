import json
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_non_pickplace_actions import RecordingAdapter, raises_code, tracked

from harness_rua.core.engine import HarnessEngine
from harness_rua.core.event_log import EventLogger
from harness_rua.core.transform import TransformManager
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import OpenAICompatibleClient, ScriptedMockLLMClient
from harness_rua.tools.tier1_core import ToolError

POSE = (0, -0.18, 0.22, 0.7071, 0, 0, 0.7071)
ARGS = dict(step=["x", 1], pose=list(POSE), open=[], close=[], pick=["item"], place=["dest"])


@pytest.fixture
def make(tmp_path):
    log = EventLogger(tmp_path / "events.jsonl")

    def create(level=3, requests=()):
        adapter = RecordingAdapter()
        adapter.perception_mode = "gt"
        adapter.list_gt_entities = lambda: [
            dict(
                entity_id=k,
                pose_world=tracked(k).pose_world,
                size_xyz=(0.04,) * 3,
                answer_id="secret",
            )
            for k in ("item", "dest")
        ]
        responses = [dict(action=a, args=ARGS[a]) if isinstance(a, str) else a for a in requests]
        client = ScriptedMockLLMClient(responses + [dict(action="stop", args=[])])
        return HarnessEngine(
            adapter,
            TransformManager(),
            WorldState(instruction="transfer"),
            log,
            client,
            None,
            **({} if level is None else {"tool_level": level}),
        )

    yield create
    log.close()


def test_default(make):
    for level in (None, 3):
        e = make(level)
        assert e.state_id == "INIT" and e.tool_level == 3
    for level in (True, -1, 4, 0.0):
        with pytest.raises(ValueError):
            make(level)


@pytest.mark.parametrize(
    "level,requests",
    [
        (0, ["pose", "pick", "place"]),
        (1, ["step", "pick", "place"]),
        (2, ["step", "pose", "open", "close", "place"]),
    ],
)
def test_exclusive(make, level, requests):
    e = make(
        level, requests + [dict(action="stop", args=[1]), dict(action="open", args=[], extra=True)]
    )
    assert e.run()["reason"] == "stop"
    assert not e.adapter.trace and not e.world.task_plan and not e.recovery_triggers
    assert e.llm.calls == len(requests) + 3
    for message in e.llm.messages[1:]:
        parts = message[-1]["content"]
        assert len(parts) == 3 and "secret" not in parts[0]["text"]
        obs = json.loads(parts[0]["text"])
        assert obs["previous"]["code"] == "EXC_INVALID_ARGS"
        assert ("held_object_id" in obs) == (level == 2)


def test_repeat_pick(make):
    e = make(2, ["pick"])
    obj = tracked("other")
    obj.status = "held"
    e.world.objects["other"] = obj
    assert e.run()["reason"] == "stop"
    assert not e.adapter.trace and e.held_object_id == "other"


@pytest.mark.parametrize("level", [0, 1])
def test_no_implicit_lift(make, level):
    e = make(level, ["close"])
    result = e.run()
    assert result["reason"] == "stop" and e.state_id == "DECIDE"
    assert [t[0] for t in e.adapter.trace] == ["gripper"]
    assert not e.world.grasp_offsets_tcp and not e.held_object_id


def test_commands(make):
    c = make(1).core
    c.command = Mock(wraps=c.command)
    c.gate.dispatch = Mock(wraps=c.gate.dispatch)
    c.exec_pose("arm_0", *POSE)
    p = c.adapter.pose
    assert np.linalg.norm(p.quat_xyzw) == pytest.approx(1)
    c.exec_step("arm_0", "z", -1)
    assert c.adapter.pose.xyz == pytest.approx((0, -0.18, 0.20))
    c.exec_step("arm_0", "yaw", 1)
    q = Rotation.from_euler("z", 10, degrees=True) * Rotation.from_quat(p.quat_xyzw)
    assert c.adapter.pose.quat_xyzw == pytest.approx(q.as_quat())
    assert c.command.call_count == c.gate.dispatch.call_count == len(c.adapter.trace) == 3
    for bad in (0, float("nan"), float("inf"), True):
        with raises_code("EXC_INVALID_ARGS"):
            c.exec_pose("arm_0", 0, 0, 0.2, 0, 0, 0, bad)
    for args in [("u", 1), ("z", True), ("x", 1.0)]:
        with raises_code("EXC_INVALID_ARGS"):
            c.exec_step("arm_0", *args)
    assert c.command.call_count == 3


def test_failed_grasp_cleanup(make):
    e = make(2, ["pick"])
    e.core.verify_physical_state = Mock(side_effect=ToolError("EXC_EMPTY_GRASP"))
    assert e.run()["reason"] == "stop"
    assert "EXC_EMPTY_GRASP" in str(e.llm.messages[-1])
    assert not e.held_object_id and not e.world.cached_plans and not e.world.grasp_offsets_tcp


@pytest.mark.parametrize("level", [0, 1, 2])
def test_api(make, level):
    client = OpenAICompatibleClient(model="offline", api_key="unused")
    create = Mock(side_effect=RuntimeError("offline"))
    client.client.chat.completions.create = create
    try:
        with pytest.raises(RuntimeError):
            client.complete([], purpose=f"decide_t{level}")
        params = create.call_args.kwargs
        assert "tools" not in params and "tool_choice" not in params
        prompt = params["messages"][0]["content"]
        assert [s in prompt for s in ("step(", "pose(", "pick(")] == [i == level for i in range(3)]
    finally:
        client.client.close()


def test_cli_catalog(monkeypatch):
    from harness_rua.llm import cli_backends as cli

    build = cli.build_cli_prompt
    prompts = []

    def capture(*args, **kwargs):
        prompts.append(build(*args, **kwargs))
        raise RuntimeError("intercept before subprocess")

    monkeypatch.setattr(cli, "build_cli_prompt", capture)
    client = cli.CodexCLIClient(model="offline", binary="/usr/bin/false")
    for purpose in ("init_plan", "decide_t2", "decide_t1", "decide_t0"):
        with pytest.raises(RuntimeError, match="intercept"):
            client.complete([], purpose=purpose)
    assert "plan_motion" in prompts[0]
    for text, action in zip(prompts[1:], ("pick(", "pose(", "step(")):
        assert action in text and "plan_motion" not in text


@pytest.mark.parametrize(
    "code",
    [
        "COLLISION",
        "TIMEOUT",
        "EXC_OUT_OF_WORKSPACE",
        "EXC_EPISODE_TERMINATED",
        "EXC_AUTH_UNKNOWN",
        "EXC_AUTH_STOPPED",
    ],
)
def test_execution_error(make, code):
    e = make(0, ["step"])
    e.core.command = Mock(side_effect=ToolError(code))
    result = e.run()
    assert not e.recovery_triggers and not e.adapter.trace
    if code in ("COLLISION", "TIMEOUT", "EXC_OUT_OF_WORKSPACE"):
        assert result["reason"] == "stop" and code in str(e.llm.messages[-1])
    else:
        assert e.state_id == "SAFE_STOP" and result["reason"] == code and e.llm.calls == 1
