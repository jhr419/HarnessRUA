"""RoboDojo observation, motion, routing and native evidence contracts."""

import json
import re
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from harness_rua import cli
from harness_rua.adapters import robodojo_adapter as robo
from harness_rua.core.engine import HarnessEngine
from harness_rua.core.event_log import EventLogger
from harness_rua.core.transform import TransformManager
from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import OpenAICompatibleClient, ScriptedMockLLMClient
from harness_rua.llm.prompt_loader import system_for
from harness_rua.runner.robodojo import _native_result, debug_client

ACTIONS = [
    {"step", "open", "close", "stop"},
    {"pose", "open", "close", "stop"},
    {"grasp_at", "place_at", "push_along", "home", "stop"},
    {"pick_place_at", "push_along", "home", "stop"},
]


@pytest.mark.parametrize("s,t", list(product(range(4), repeat=2)))
def test_all_cells(s, t):
    text = system_for(f"decide_robodojo_s{s}_t{t}")
    assert "head, left_wrist, right_wrist" in text
    assert f"z={0.765 + 0.015 / 2:.4f}" in text
    assert "world X at zero yaw and world Y at 90 degrees" in text
    assert ("restarts the entire approach" in text) == (t == 2)
    assert ("descent stalls" in text) == (s == 3)
    assert "LIBERO" not in text and "object_id" not in text and "source_id" not in text
    assert ("Understand → Act → Review" in text) == (s >= 1)
    assert ("subgoals" in text) == (s >= 2)
    assert ("other wrist" in text) == (s >= 3)
    allowed = robo.RoboDojoAdapter.decide_actions[t].keys() | {"stop"}
    assert allowed == ACTIONS[t]
    contract = text.split("Actions: ")[1]
    assert set(re.findall(r"\b([a-z_]+)\(", contract)) | {"stop"} == allowed
    assert "stop" in contract
    assert "RoboDojo" not in system_for(f"decide_s{s}_t{t}")


class Guarded(dict):
    def __getitem__(self, key):
        if key in {"depth", "object_pose", "objects", "reward", "layout"}:
            raise AssertionError("Privileged channel accessed")
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default


class Rig:
    episode_step_limit = step_lim = 200
    episode_step = 0

    @property
    def success(self):
        raise AssertionError("Premature benchmark access")

    def get_obs(self):
        state = Guarded(object_pose="LEAK")
        for arm in robo.PROFILE.arm_ids:
            state[arm + "_arm_joint_state"] = np.zeros(6)
            state[arm + "_ee_joint_state"] = [1]
            state[arm + "_ee_pose"] = [0.2, -0.1, 1.0501, 0.5, -0.5, 0.5, 0.5]
        vision = {
            f"cam_{key}": Guarded(color=np.full((12, 8, 3), i, np.uint8), depth="LEAK")
            for i, key in enumerate(robo.PROFILE.camera_ids, 1)
        }
        return Guarded(
            state=state,
            vision=vision,
            instruction="lift the item",
            extra_info=Guarded(
                detailed_instruction="Return both arms.", layout="LEAK", reward="LEAK"
            ),
            objects="LEAK",
            reward="LEAK",
        )

    @property
    def take_action_cnt(self):
        return [self.episode_step]

    def take_action(self, action):
        self.episode_step += 1

    def is_episode_end(self):
        return self.episode_step >= self.step_lim


def engine_for(adapter, logger, client, t, s=3):
    adapter.reset()
    return HarnessEngine(
        adapter,
        TransformManager(),
        WorldState(instruction=adapter.instruction),
        logger,
        client,
        None,
        tool_level=t,
        scaffolding_level=s,
        max_turns=4,
    )


@pytest.mark.parametrize("t,steps", list(enumerate((1, 1, 8, 12))))
def test_debug_closed_loop(tmp_path, monkeypatch, t, steps):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig())
    path = tmp_path / "trajectories/ep.jsonl"
    logger = EventLogger(path)
    try:
        engine = engine_for(adapter, logger, debug_client(t, logger), t)
        outcome = engine.run()
    finally:
        logger.close()
    assert outcome["reason"] == "stop" and outcome["llm_calls"] == 2
    assert adapter._step_count == steps
    assert "LEAK" not in path.read_text()
    calls = [e for e in logger.events if e["type"] == "LLMCallEvent"]
    assert len(calls) == 2
    for call in calls:
        assert call["purpose"] == f"decide_robodojo_s3_t{t}"
        assert len(call["image_refs"]) == 3
        for i, ref in enumerate(call["image_refs"], 1):
            with Image.open(tmp_path / ref) as image:
                assert image.getpixel((0, 0)) == (i, i, i)
    state = json.loads(calls[1]["messages"][-1]["content"][0]["text"])
    assert "objects" not in state and set(state["arms"]) == {"left", "right"}
    assert state["remaining_steps"] == 200 - steps
    assert state["previous"]["status"] == "success"
    if t == 2:
        assert state["arms"]["right"]["tcp_pose_world"]["xyz"][2] == pytest.approx(0.94)
    assert np.isnan(adapter.get_camera_frame("head").depth_m).all()


@pytest.mark.parametrize("t", range(4))
def test_strict_dispatch_and_arm_validation(tmp_path, monkeypatch, t):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    logger = EventLogger(tmp_path / "test.jsonl")
    try:
        other = debug_client((t + 1) % 4, None).responses[0]
        bad_arm = debug_client(t, None).responses[0]
        bad_arm["args"][0] = "arm_0"
        client = ScriptedMockLLMClient([other, bad_arm, {"action": "stop", "args": []}])
        adapter = robo.RoboDojoAdapter(Rig())
        engine = engine_for(adapter, logger, client, t)
        engine.run()
        assert [x["code"] for x in engine.decide_history] == [
            "EXC_INVALID_ARGS",
            "EXC_INVALID_ARGS",
            None,
        ]
        assert adapter._step_count == 0
    finally:
        logger.close()


@pytest.mark.parametrize("level", [0, 1, 2])
@pytest.mark.parametrize("timeout", [False, True])
def test_measured_prefix_and_recoverable_timeout(monkeypatch, tmp_path, level, timeout):
    monkeypatch.setenv("EVAL_ENV_TYPE", "sim")
    rig = Rig()
    robots = [SimpleNamespace(gripper_joint_indices=[6, 7]) for _ in range(2)]
    art = SimpleNamespace(
        data=SimpleNamespace(joint_pos=np.array([[0] * 6 + [0.01, 0.013]])),
        root_physx_view=SimpleNamespace(
            get_dof_projected_joint_forces=lambda: np.array([[0] * 6 + [1.25, -1.25]])
        ),
    )
    rig.robot_manager = SimpleNamespace(
        robot_list=robots,
        robot_key=[art, art],
        get_robot_by_arm_name=lambda name: robots[int(name.startswith("right"))],
    )

    def plan(state, arm, goal, jaw):
        assert jaw is None, "Must not close if approach failed"
        if timeout:
            raise TimeoutError()
        return [{}] * 50, ""

    monkeypatch.setattr(
        robo,
        "_DirectEEF",
        lambda env: SimpleNamespace(
            plan=plan, pose=SimpleNamespace(pose_to_values=lambda raw: dict(x=0.2, y=-0.1, z=0.9))
        ),
    )
    logger = EventLogger(tmp_path / "trajectory.jsonl")
    try:
        client = debug_client(level, logger)
        adapter = robo.RoboDojoAdapter(rig)
        engine = engine_for(adapter, logger, client, level)
        outcome = engine.run()
        assert outcome["reason"] == "stop"
        assert not outcome["infra_crash"] and not engine.core.gate.uncertain
        assert engine.decide_history[0]["code"] == "TIMEOUT"
        assert rig.episode_step == (0 if timeout else 20)
        assert adapter.last_error["position_error_m"] > 0.01
        assert adapter.last_error["executed_steps"] <= 20
        reading = adapter.measured_state()["arms"]["left"]
        assert reading["gripper_width_m"] == pytest.approx(0.023)
        assert reading["gripper_command"] is None
        assert reading["finger_joint_forces_n"] == [1.25, -1.25]
        assert reading["tcp_pose_world"]["quat_xyzw"] == list(robo.TOP_DOWN)
        with pytest.raises(RuntimeError):
            adapter.evaluate_objective_success()
        receipts = [
            e["details"]
            for e in logger.timeline
            if e["type"] == "ActionEvent" and e["action"] == "receipt"
        ]
        assert receipts and all(r["status"] == "blocked" for r in receipts)
    finally:
        logger.close()


def test_direct_eef_wxyz_and_grasp_point(monkeypatch):
    calls = []
    direct = object.__new__(robo._DirectEEF)
    direct.pose = SimpleNamespace(
        POSITION_AXES=("x", "y", "z"),
        ANGLE_AXES=("pitch_deg", "roll_deg", "yaw_deg"),
        quat_to_angles=lambda q: calls.append(q.tolist()) or (0, 0, 0),
    )
    direct.policy = SimpleNamespace(
        _handle_motion=lambda name, args, obs: (
            calls.append(args["targets"])
            or SimpleNamespace(
                chunk=SimpleNamespace(
                    actions=[SimpleNamespace(data={"left_ee_joint_state": [0.5]})]
                )
            )
        )
    )
    direct.plan({}, "left", Pose3D(xyz=(0.2, -0.1, 0.9), quat_xyzw=robo.TOP_DOWN), None)
    assert calls[0] == [0.5, -0.5, 0.5, 0.5]
    assert calls[1]["left_z"] == 0.9
    direct.plan({}, "right", None, 0.0)
    assert calls[2] == {"right_gripper": 0}


def test_qwen_vllm_thinking_off(monkeypatch):
    calls = []
    client = OpenAICompatibleClient(model="Qwen3.8-27B", reasoning_effort="off", api_key="test")
    message = SimpleNamespace(content='{"action":"stop","args":[]}', tool_calls=None)
    monkeypatch.setattr(
        client.client.chat.completions,
        "create",
        lambda **kw: (
            calls.append(kw)
            or SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])
        ),
    )
    try:
        assert client.complete([], purpose="decide_robodojo_s2_t3")["action"] == "stop"
    finally:
        client.client.close()
    assert calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "reasoning_effort" not in calls[0] and "tools" not in calls[0]


def test_native_result_isolated_and_unique(tmp_path):
    source = tmp_path / "native/uid"
    source.mkdir(parents=True)
    bundle = SimpleNamespace(root=tmp_path / "evidence/uid", manifest={})
    bundle.root.mkdir(parents=True)
    for camera in robo.PROFILE.camera_ids:
        (source / f"episode_0000000_cam_{camera}_fail.mp4").write_bytes(b"test")
    details = {"0": dict(success=False, score=0.35, layout_id=0)}
    result = source / "_result.json"
    result.write_text(json.dumps(dict(score=35, details=details)))
    outcome = _native_result(source, bundle)
    assert outcome["objective_success"] is False and outcome["native_score"] == 0.35
    assert len(outcome["videos"]) == 3
    details["1"] = details["0"]
    result.write_text(json.dumps(dict(score=35, details=details)))
    with pytest.raises(ValueError):
        _native_result(source, bundle)


def test_no_scripted_in_sim(monkeypatch):
    monkeypatch.setenv("EVAL_ENV_TYPE", "sim")
    with pytest.raises(SystemExit):
        cli.main(["--env", "robodojo", "--llm-backend", "scripted"])


@pytest.mark.parametrize("limit,exhausted", [(1, True), (200, False)])
def test_native_end_is_neutral_on_last_turn(tmp_path, monkeypatch, limit, exhausted):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    rig = Rig()
    rig.episode_step_limit = limit
    rig.is_episode_end = lambda: rig.episode_step == 1
    logger = EventLogger(tmp_path / "trajectory.jsonl")
    try:
        engine = engine_for(robo.RoboDojoAdapter(rig), logger, debug_client(0, logger), 0)
        engine.max_turns = 1
        result = engine.run()
        assert result["reason"] == "simulator_end"
        assert result["budget_exhausted"] is exhausted
        assert result["llm_calls"] == 1 and not result["infra_crash"]
        assert not result["harness_done"]
    finally:
        logger.close()


def test_official_task_discovery_preserves_case(monkeypatch, tmp_path):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    monkeypatch.setenv("ROBODOJO_ROOT", str(tmp_path))
    catalog = tmp_path / "task/RoboDojo"
    (catalog / "tasks").mkdir(parents=True)
    (catalog / "config").mkdir()
    for name in ("_task", "push_T", "play_Xylophone", "general_pickup", "no_implementation"):
        (catalog / "config" / (name + ".yml")).touch()
        if name != "no_implementation":
            (catalog / "tasks" / (name + ".py")).touch()
    jobs = []
    runner = SimpleNamespace(run=lambda records: jobs.extend(records) or {})
    monkeypatch.setattr(cli, "ParallelRolloutRunner", lambda *a, **kw: runner)
    cli.main(
        [
            "--env",
            "robodojo",
            "--benchmark",
            "robodojo",
            "--robodojo-tasks",
            "all",
            "--llm-backend",
            "scripted",
        ]
    )
    assert [row["task_id"] for row in jobs] == ["general_pickup", "play_Xylophone", "push_T"]
    assert all(row["perception_mode"] == "obs" and row["scaffolding_level"] == 3 for row in jobs)


def test_three_view_continuous_recording(monkeypatch, tmp_path):
    import shutil

    import cv2

    from harness_rua.runner import robodojo as runner

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg required for the real recorder test")

    class CameraRig(Rig):
        calls = 0
        env_seeds = [0]
        obs_manager = SimpleNamespace(collect_freq=25)
        save_dir = tmp_path / "native"
        robot_manager = object()

        def get_obs(self):
            self.calls += 1
            raw = super().get_obs()
            for index, camera in enumerate(robo.PROFILE.camera_ids):
                view = np.zeros((48, 64, 3), np.uint8)
                view[:, :, index] = 190
                raw["vision"]["cam_" + camera]["color"] = view
            return raw

    rig = CameraRig()
    monkeypatch.setenv("EVAL_ENV_TYPE", "sim")
    monkeypatch.setattr(robo, "_finger_state", lambda manager, arm: ([0.02, 0.02], None))
    monkeypatch.setattr(
        robo,
        "_DirectEEF",
        lambda env: SimpleNamespace(
            plan=lambda *args: ([{}] * 3, ""),
            pose=SimpleNamespace(pose_to_values=lambda raw: dict(x=0.2, y=-0.1, z=0.9)),
        ),
    )
    monkeypatch.setattr(
        runner,
        "create_llm_client",
        lambda job, logger, **kw: debug_client(job["tool_level"], logger),
    )

    def launch(job, bundle):
        monkeypatch.setenv("RUA_ROBODOJO_JOB", json.dumps(dict(job, bundle_path=str(bundle.root))))
        runner.run_policy(rig)
        return json.loads((bundle.root / "policy.json").read_text())

    monkeypatch.setattr(runner, "_launch", launch)
    job = dict(
        output_dir=str(tmp_path),
        job_id="recording",
        benchmark="robodojo",
        task_id="offline",
        seed=0,
        episode_idx=0,
        model="test",
        llm_backend="api",
        reasoning_effort="off",
        tool_level=0,
        scaffolding_level=3,
        max_turns=4,
        timeout_s=30,
        perception_mode="obs",
    )
    summary = runner.run_robodojo_episode(job)
    assert not summary["infra_crash"], summary.get("error")
    root = tmp_path / "episodes" / summary["episode_uid"]
    frames = EventLogger.read(root / "frames.jsonl")
    steps = [f for f in frames if f["frame_kind"] == "control_step"]
    assert rig.calls == 4 and rig.episode_step == 3
    assert [s["sim_time_s"] for s in steps] == pytest.approx([0, 0.04, 0.08, 0.12])
    assert all(f["cameras"] == list(robo.PROFILE.camera_ids) for f in frames)
    events = EventLogger.read(root / "events.jsonl")
    assert all(0 <= e["video_frame_idx"] < len(frames) for e in events)
    assert events[-1]["video_frame_idx"] == len(frames) - 1
    assert events[-1]["sim_time_s"] == pytest.approx(0.12)
    assert any(e.get("action") == "receipt" and len(e["details"]["measured"]) == 3 for e in events)
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["video"] == "video.mp4" and manifest["frames"] == "frames.jsonl"
    media = tmp_path / "media" / job["job_id"]
    assert (media / "continuous.frames.jsonl").samefile(root / "frames.jsonl")
    assert (media / "continuous.mp4").samefile(root / "video.mp4")
    cap = cv2.VideoCapture(str(media / "continuous.mp4"))
    try:
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == len(frames)
        ok, pixels = cap.read()
        assert ok and pixels.shape == (48 + 40, 64 * 3, 3)
        assert [np.argmax(pixels[60, x, ::-1]) for x in [32, 96, 160]] == [0, 1, 2]
    finally:
        cap.release()


@pytest.mark.parametrize("s,t", list(product(range(4), repeat=2)))
def test_observation_contract_all_cells(tmp_path, monkeypatch, s, t):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig())
    logger = EventLogger(tmp_path / "trajectory.jsonl")
    client = debug_client(t, logger)
    try:
        engine_for(adapter, logger, client, t, s).run()
    finally:
        logger.close()
    before, after = [json.loads(m[-1]["content"][0]["text"]) for m in client.messages]
    assert "LEAK" not in json.dumps(client.messages)
    assert before["instruction"] == after["instruction"] == "lift the item\n\nReturn both arms."
    assert (
        before["initial_arms"]
        == after["initial_arms"]
        == {
            arm: {"tcp_pose_world": before["arms"][arm]["tcp_pose_world"]}
            for arm in ("left", "right")
        }
    )
    assert after["arms"] != before["arms"]


@pytest.mark.parametrize("extra", [None, {}, {"detailed_instruction": "   "}])
def test_short_instruction_fallback(monkeypatch, extra):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    rig = Rig()
    raw = rig.get_obs()
    raw["extra_info"] = extra
    rig.get_obs = lambda: raw
    adapter = robo.RoboDojoAdapter(rig)
    adapter.reset()
    assert adapter.instruction == "lift the item"


def run_commands(tmp_path, adapter, t, *commands):
    logger = EventLogger(tmp_path / "trajectory.jsonl")
    try:
        client = ScriptedMockLLMClient(commands, logger)
        engine = engine_for(adapter, logger, client, t)
        result = engine.run()
        assert not result["infra_crash"], result
        return [
            event["details"]["receipt"]
            for event in logger.events
            if event["type"] == "DecisionEvent" and event["action"] != "stop"
        ]
    finally:
        logger.close()


@pytest.mark.parametrize("level", [2, 3])
def test_home_after_sweep(tmp_path, monkeypatch, level):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig())
    arm = "right"
    push = dict(action="push_along", args=[arm, 0.1, -0.2, 0.8, 0.1, -0.1, 0.8])
    before, after = run_commands(tmp_path, adapter, level, push, dict(action="home", args=[arm]))
    initial = before["initial_arms"][arm]["tcp_pose_world"]
    assert before["arms"][arm]["tcp_pose_world"] != initial
    assert after["status"] == "success" and after["control_steps"] == 2
    assert after["last_error"]["position_error_m"] == pytest.approx(0)
    assert after["last_error"]["orientation_error_deg"] == pytest.approx(0)
    assert after["arms"][arm]["tcp_pose_world"] == initial
    assert before["arms"]["left"] == after["arms"]["left"]
    assert after["arms"][arm]["gripper_command"] == 1
    assert after["arms"][arm]["gripper_width_m"] == pytest.approx(0.088)
    assert after["arms"][arm]["home_position_error_m"] == pytest.approx(0)
    assert after["arms"][arm]["home_orientation_error_deg"] == pytest.approx(0)


@pytest.mark.parametrize("level", [2, 3])
def test_possible_hold_blocks_restart_and_home(tmp_path, monkeypatch, level):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig())
    grasp = debug_client(level, None).responses[0]
    arm = grasp["args"][0]
    step = adapter._debug_step

    def fail_transfer_and_return(key, goal, jaw):
        if adapter.may_be_holding[key] and adapter.last_completed_stage[key] == "lift":
            return [], "unreachable"
        return step(key, goal, jaw)

    monkeypatch.setattr(adapter, "_debug_step", fail_transfer_and_return)
    first, restart, home = run_commands(
        tmp_path, adapter, level, grasp, grasp, dict(action="home", args=[arm])
    )
    assert first["status"] == ("error" if level == 3 else "success")
    assert first["may_be_holding"] and first["last_completed_stage"] == "lift"
    for receipt in (restart, home):
        assert receipt["status"] == "error" and receipt["code"] == "MAY_BE_HOLDING"
        assert receipt["control_steps"] == 0 and receipt["may_be_holding"]
    assert adapter.commanded[arm] == 0


@pytest.mark.parametrize("blocked_stage", ["place_approach", "place_descend"])
@pytest.mark.parametrize("alternate_works", [True, False])
def test_transfer_recovery(tmp_path, monkeypatch, blocked_stage, alternate_works):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig())
    action = debug_client(3, None).responses[0]
    action["args"][3] = 0.77
    step = adapter._debug_step
    attempts, releases = [], []

    def fail_transfer(arm, goal, jaw):
        if adapter.may_be_holding[arm]:
            if jaw == 1:
                releases.append(adapter.arms[arm].tcp_pose_world.xyz)
            elif goal is not None and np.isclose(goal.xyz[0], -0.1):
                attempts.append(goal.xyz[2])
                if (
                    len(attempts) == (1 if blocked_stage == "place_approach" else 2)
                    or not alternate_works
                    and np.isclose(goal.xyz[2], 0.87)
                ):
                    return [], "unreachable"
        return step(arm, goal, jaw)

    monkeypatch.setattr(adapter, "_debug_step", fail_transfer)
    (receipt,) = run_commands(tmp_path, adapter, 3, action)
    expected = [0.90] if blocked_stage == "place_approach" else [0.90, 0.8]
    assert attempts == pytest.approx(expected + [0.87] + ([0.8] if alternate_works else []))
    assert not receipt["may_be_holding"] and len(releases) == 1
    if alternate_works:
        assert receipt["status"] == "success" and receipt["last_completed_stage"] == "retreat"
        assert releases[0] == pytest.approx([-0.1, -0.2, 0.8])
    else:
        assert (
            receipt["status"] == "error"
            and receipt["last_completed_stage"] == "lift_then_safe_return"
        )
        assert releases[0] == pytest.approx([-0.2, -0.15, 0.7725])
        assert adapter.arms["left"].tcp_pose_world.xyz[2] > releases[0][2]


@pytest.mark.parametrize(
    "interrupted,previous",
    [
        (1, None),
        (3, "approach"),
        (7, "close"),
        (8, "trial_lift"),
        (11, "place_descend"),
        (12, "release"),
    ],
    ids=["approach", "descend", "trial_lift", "lift", "release", "retreat"],
)
def test_truncated_macro(tmp_path, monkeypatch, interrupted, previous):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    rig = Rig()
    rig.step_lim = rig.episode_step_limit = interrupted
    adapter = robo.RoboDojoAdapter(rig)
    step = adapter._debug_step

    def interrupt(arm, goal, jaw):
        if rig.episode_step == interrupted - 1:
            # End before either reaching the pose or completing the gripper command.
            return [{}, {}], ""
        return step(arm, goal, jaw)

    monkeypatch.setattr(adapter, "_debug_step", interrupt)
    (receipt,) = run_commands(tmp_path, adapter, 3, debug_client(3, None).responses[0])
    assert receipt["status"] == "blocked" and receipt["code"] == "SIMULATOR_END"
    assert receipt["truncated_by_sim_end"] and receipt["last_completed_stage"] == previous
    assert receipt["control_steps"] == interrupted and receipt["remaining_steps"] == 0


@pytest.mark.parametrize("dx,dy,yaw", [(0.1, 0, 0), (0, 0.1, 90), (0.1, 0.1, 45), (0, 0, 0)])
def test_sweep_direction(dx, dy, yaw):
    sequence = robo._macro("push_along", [0, 0, 0.8, dx, dy, 0.8])
    expect = robo.Rotation.from_euler("z", yaw, degrees=True) * robo.Rotation.from_quat(
        robo.TOP_DOWN
    )
    assert sequence[1] == 0
    for pose in [sequence[0], *sequence[2:]]:
        assert pose.quat_xyzw == pytest.approx(expect.as_quat())


@pytest.mark.parametrize("level", range(4))
def test_close_dwell_and_slip_are_observations(tmp_path, monkeypatch, level):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig())
    action = (
        dict(action="close", args=["left"]) if level < 2 else debug_client(level, None).responses[0]
    )
    (receipt,) = run_commands(tmp_path, adapter, level, action)
    arm = action["args"][0]
    readings = receipt["arms"][arm]
    assert receipt["control_steps"] == (3, 3, 8, 12)[level]
    assert readings["suspected_slip"] and readings["gripper_width_before_lift"] == 0
    assert readings["gripper_width_after_lift"] == (None if level < 2 else 0)
    assert (
        readings["holding_phase"]
        == ("POSSIBLY_HELD_LOW", "POSSIBLY_HELD_LOW", "POSSIBLY_HELD_LIFTED", "EMPTY")[level]
    )
    assert receipt["status"] == "success"  # A zero width never triggers a regrasp.


@pytest.mark.parametrize("recover", [False, True])
def test_low_grasp_prevents_diagonal_drag(tmp_path, monkeypatch, recover):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig())
    step = adapter._debug_step
    goals = []

    def fail_lift(arm, goal, jaw):
        if adapter.may_be_holding[arm] and goal is not None:
            goals.append(goal.xyz)
            if len(goals) == 2 or (len(goals) == 3 and not recover):
                return [], "unreachable"
        return step(arm, goal, jaw)

    monkeypatch.setattr(adapter, "_debug_step", fail_lift)
    first, second = run_commands(
        tmp_path,
        adapter,
        2,
        debug_client(2, None).responses[0],
        dict(action="place_at", args=["right", 0.05, -0.1, 0.82, 0]),
    )
    assert first["arms"]["right"]["holding_phase"] == "POSSIBLY_HELD_LOW"
    assert np.allclose(goals[:3], [[0.2, -0.15, z] for z in (0.83, 0.94, 0.90)])
    if recover:
        assert goals[3] == pytest.approx([0.05, -0.1, 0.92])
        assert second["status"] == "success" and not second["may_be_holding"]
    else:
        assert len(goals) == 3 and second["code"] == "LIFT_BLOCKED"
        assert second["may_be_holding"] and adapter.commanded["right"] == 0


@pytest.mark.parametrize("success", [True, False])
def test_joint_home_after_cartesian_failure(tmp_path, monkeypatch, success):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig())
    step = adapter._debug_step
    calls = []

    def reject_home(arm, goal, jaw):
        if goal == adapter._initial_arm_poses[arm]:
            return [], "unreachable"
        return step(arm, goal, jaw)

    def joint(state, arm, target):
        calls.append((arm, target.copy()))
        if not success:
            return [], "joint failure"
        return step(arm, adapter._initial_arm_poses[arm], None)

    monkeypatch.setattr(adapter, "_debug_step", reject_home)
    adapter.direct = SimpleNamespace(plan_joint=joint)
    push = dict(action="push_along", args=["left", -0.2, -0.2, 0.8, -0.1, -0.2, 0.8])
    before, home = run_commands(tmp_path, adapter, 3, push, dict(action="home", args=["left"]))
    arm = home["arms"]["left"]
    assert len(calls) == 1 and calls[0][0] == "left" and np.array_equal(calls[0][1], np.zeros(6))
    assert arm["planner_mode"] == "joint" and arm["fallback_used"]
    assert home["status"] == ("success" if success else "error")
    assert home["control_steps"] == (2 if success else 0)
    assert arm["gripper_command"] == int(success)
    if not success:
        assert before["arms"]["left"]["tcp_pose_world"] == arm["tcp_pose_world"]


def test_joint_path_uses_upstream_resampler_and_other_arm_latch():
    direct = object.__new__(robo._DirectEEF)
    calls = []

    def plan(start, goal):
        calls.append((start, goal))
        return dict(status="Success", position=np.stack([start, goal]))

    direct.manager = SimpleNamespace(
        get_robot_by_arm_name=lambda arm: SimpleNamespace(robot_name=arm),
        planner={"right_arm": SimpleNamespace(plan_joint=plan)},
    )
    direct.policy = SimpleNamespace(
        _arm_steps=lambda paths: 2,
        _max_steps=20,
        _held_action_data=lambda obs: dict(left_ee_joint_state=[0], right_ee_joint_state=[1]),
        _resample_path=lambda path, n: np.stack([path.mean(axis=0), path[-1]]),
    )
    state = {"right_arm_joint_state": np.ones(6)}
    steps, _ = direct.plan_joint(state, "right", np.zeros(6))
    assert len(calls) == 1 and len(steps) == 2
    assert np.allclose(steps[0]["right_arm_joint_state"], 0.5)
    assert np.allclose(steps[1]["right_arm_joint_state"], 0)
    assert all(step["left_ee_joint_state"] == [0] for step in steps)


@pytest.mark.parametrize("failure", ["trial", "lift", "drift", "descent", "cut"])
def test_t3_failed_lift_only_releases_back_at_source(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    rig = Rig()
    adapter = robo.RoboDojoAdapter(rig)
    action = debug_client(3, None).responses[0]
    arm, x, y, z, *_ = action["args"]
    step = adapter._debug_step
    releases = []

    def fail(key, goal, jaw):
        if adapter.may_be_holding[key]:
            tcp = adapter.arms[key].tcp_pose_world
            if goal is not None:
                assert goal.xyz[:2] == pytest.approx((x, y))
                if goal.xyz[2] == pytest.approx(z + (0.03 if failure == "trial" else 0.14)):
                    if failure == "drift":
                        adapter.arms[key].tcp_pose_world = tcp.model_copy(
                            update={"xyz": (x + 0.02, y, tcp.xyz[2])}
                        )
                    return [], "unreachable"
                if failure == "descent" and np.isclose(goal.xyz[2], z):
                    return [], "unreachable"
            elif jaw == 1:
                releases.append(tcp.xyz)
                if failure == "cut":
                    rig.episode_step_limit = rig.step_lim = rig.episode_step + 1
                    return [{}, {}], ""
        return step(key, goal, jaw)

    monkeypatch.setattr(adapter, "_debug_step", fail)
    (r,) = run_commands(tmp_path, adapter, 3, action)
    assert r["arms"][arm]["fallback_used"]
    if failure in ("drift", "descent"):
        assert releases == [] and r["may_be_holding"] and r["status"] == "error"
        assert adapter.commanded[arm] == 0
    else:
        assert len(releases) == 1 and releases[0] == pytest.approx((x, y, z))
        if failure == "cut":
            assert r["truncated_by_sim_end"] and r["last_completed_stage"] == "return_descend"
        else:
            assert r["code"] == "LIFT_BLOCKED" and not r["may_be_holding"]
            assert r["last_completed_stage"] == "lift_failed_safe_return"
