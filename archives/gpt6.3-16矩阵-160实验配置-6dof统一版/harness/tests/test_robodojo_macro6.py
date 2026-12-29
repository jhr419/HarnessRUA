"""Opt-in 6-DoF macros and frozen 4B compatibility."""

import hashlib
import json
import runpy
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_locate3d_mainline import RGBRig, query
from test_robodojo_adapter import Rig, run_commands

from harness_rua import cli
from harness_rua.adapters import robodojo_adapter as robo
from harness_rua.core.engine import HarnessEngine
from harness_rua.core.event_log import EventLogger
from harness_rua.core.transform import TransformManager
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import ScriptedMockLLMClient
from harness_rua.llm.prompt_loader import system_for
from harness_rua.runner import parallel_runner
from harness_rua.runner.robodojo import debug_client


def test_arx_x5_feed_axis():
    forward = Rotation.from_quat(robo.TOP_DOWN).apply([1, 0, 0])
    np.testing.assert_array_equal(forward, [0, 0, -1])


# Frozen 4B FROZEN_MANIFEST.json, system_prompts[*].triangulate.
FROZEN = {
    "S0_T0": "de206d2e7684f0583e301fa1fa476f8a4ad1e30936081a57bc579abffd94a4d1",
    "S0_T1": "b5cc2a1a8a8767f03bd0e4aec7bc42c520790d602d6931379eea91e7c9e8d8a5",
    "S0_T2": "373b8523e4f5effb74f4b2a67ac1c1279f5a0470e80b18747190ab500abb302e",
    "S0_T3": "b806f7e808ecf495efdb92125301465d2a63410ab49a8c99d284919a2ef73bca",
    "S1_T0": "651d16c1315f52b51256a5fc46541a271343a343da354db06782dae8b927a995",
    "S1_T1": "603e44faf50aa5e8522eae71f2b988936492aa2bda8c3fde54a01ab9cd37b41c",
    "S1_T2": "b5c56459c68be99633d8b2aa576796f993d4fc232cba951300020e32ffa105cc",
    "S1_T3": "34473d0dfea75616209bc713ee45a7812977a36274332686559b58bcaddd8bb0",
    "S2_T0": "b00f89f3a6a7aaa8c3b265a70b237e66c46cd7b04ad1ffcd5d955a1179cc9d8a",
    "S2_T1": "043cce6bafc317d0797153a5b006b027a6abaccd80e95ae4d430bd0148fb01a1",
    "S2_T2": "394d5a8334518317a14b5986726e740c93f59547369f190b8744bf511dc228d7",
    "S2_T3": "0694d2a1477d47c4ca9f88a680df627cda5c3566131e834cf4cb47b21f0ed141",
    "S3_T0": "502b20f0ac8a09b4614c75d1eccaa414a595e8122c0da7d4f0cc448847b402f1",
    "S3_T1": "78dd0d1993f9823b3c4c40ed3d49b2ecf889c57a1a071ca78f59700f0a5e7837",
    "S3_T2": "acfac56a0b3b4100de05ad05573a1c2f80a7528a5ed068187fb5e617dcb72a3e",
    "S3_T3": "8aaa74227aad1a16f8f9ee789522df0c29ce3f85753a02166114d13a6f11c731",
}
GRASP = [-0.2, -0.15, 0.80, 0, 0, 0, 2]  # +X
PLACE = [-0.1, -0.20, 0.83, 0, 0, 1, 1]  # +Y
PICK = dict(action="pick_place_at", args=["left", *GRASP, *PLACE])


@pytest.mark.parametrize("s,t", list(product(range(4), repeat=2)))
def test_frozen_prompts_and_jobs(monkeypatch, s, t):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    key = f"decide_robodojo_s{s}_t{t}_triangulate"
    prompt = system_for(key)
    assert prompt == system_for(key, macro_dof=4)
    assert hashlib.sha256(prompt.encode()).hexdigest() == FROZEN[f"S{s}_T{t}"]
    new = system_for(key, macro_dof=6)
    args = [
        "--env",
        "robodojo",
        "--tool-level",
        str(t),
        "--scaffolding-level",
        str(s),
        "--llm-backend",
        "scripted",
        "--geometry-tool",
        "triangulate",
    ]
    jobs = cli.main(args, plan_only=True)
    assert cli.main(args + ["--macro-dof", "4"], plan_only=True) == jobs
    assert "macro_dof" not in jobs[0]
    six = cli.main(args + ["--macro-dof", "6"], plan_only=True)
    if t < 2:
        assert new == prompt and six == jobs
    else:
        assert six == [jobs[0] | {"macro_dof": 6}]
        assert new.split("Actions: ")[0] == prompt.split("Actions: ")[0]
        assert new.split("\nlocate_3d ")[1] == prompt.split("\nlocate_3d ")[1]
        assert "nonzero xyzw" in new and "local +X" in new and "0.10 m" in new
        assert "yaw_deg" not in new and "gyaw" not in new


@pytest.mark.parametrize("level", [2, 3])
def test_full_decide_with_query(tmp_path, monkeypatch, level):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    monkeypatch.delenv("ROBODOJO_ENABLE_METRIC_DEPTH", raising=False)
    adapter = robo.RoboDojoAdapter(RGBRig(), macro_dof=6)
    adapter.reset()
    legacy = robo.RoboDojoAdapter(Rig())
    assert legacy.decide_actions == robo.RoboDojoAdapter.decide_actions
    assert legacy.decide_actions[level] != adapter.decide_actions[level]
    act = debug_client(level, None, macro_dof=6).responses[0]
    outdated = debug_client(level, None).responses[0]
    logger = EventLogger(tmp_path / "trajectory.jsonl")
    try:
        client = ScriptedMockLLMClient([query(), outdated, act], logger)
        engine = HarnessEngine(
            adapter,
            TransformManager(),
            WorldState(instruction=adapter.instruction),
            logger,
            client,
            None,
            tool_level=level,
            scaffolding_level=3,
            geometry_tool="triangulate",
        )
        result = engine.run()
    finally:
        logger.close()
    macros = dict(grasp_at=8, place_at=8) if level == 2 else dict(pick_place_at=15)
    assert engine.action_arity == dict(push_along=7, home=1, stop=0, locate_3d=1, **macros)
    assert result["geometry_queries"] == 1 and result["motion_turns"] == 1
    assert adapter._step_count == (8 if level == 2 else 12)
    assert engine.decide_history[1]["code"] == "EXC_INVALID_ARGS"
    assert client.messages[0][0]["content"] == system_for(
        f"decide_robodojo_s3_t{level}", macro_dof=6, geometry_tool="triangulate"
    )
    assert "LEAK" not in json.dumps(client.messages)


@pytest.mark.parametrize("yaw", [0, 30, 90, -123.5, 180])
def test_top_down_equivalence(yaw):
    def converted(xyz, angle):
        q = Rotation.from_euler("z", angle, degrees=True) * Rotation.from_quat(robo.TOP_DOWN)
        return [*xyz, *q.as_quat()]

    a, b = GRASP[:3], PLACE[:3]
    old = robo._macro("pick_place_at", [*a, yaw, *b, -yaw])
    new = robo._macro6("pick_place_at", converted(a, yaw) + converted(b, -yaw))
    for left, right in zip(old, new, strict=True):
        if isinstance(left, float):
            assert left == right
        else:
            np.testing.assert_allclose(left.to_matrix(), right.to_matrix(), atol=1e-15)


def test_horizontal_tilt_floor_and_world_lift():
    steps = robo._macro6("pick_place_at", GRASP + PLACE)
    assert steps[0].xyz == pytest.approx([-0.30, -0.15, 0.8])
    assert steps[2].quat_xyzw == (0, 0, 0, 1)
    assert steps[4].xyz == pytest.approx([-0.2, -0.15, 0.83])
    assert steps[5].xyz == pytest.approx([-0.2, -0.15, 0.94])
    assert steps[6] == steps[-1] and steps[6].xyz == pytest.approx([-0.1, -0.3, 0.83])
    for angle in (-30, 30):
        q = Rotation.from_euler("y", angle, degrees=True).as_quat()
        pre = robo._retract([0, 0, 0.8], q, 0.1)
        assert pre == pytest.approx([-np.sqrt(3) / 20, 0, 0.7725 if angle < 0 else 0.85])
    assert robo._retract([0, 0, 0.75], GRASP[3:], 0.1) == pytest.approx([-0.1, 0, 0.7725])


@pytest.mark.parametrize("idx", [4, 11])
@pytest.mark.parametrize("bad", [0, 9e-7, True, "1", float("inf"), float("nan")])
def test_invalid_quaternion_never_moves(tmp_path, monkeypatch, idx, bad):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig(), macro_dof=6)
    args = PICK["args"].copy()
    args[idx : idx + 4] = [0, 0, 0, bad]
    (r,) = run_commands(tmp_path, adapter, 3, dict(action="pick_place_at", args=args))
    assert r["code"] == "EXC_INVALID_ARGS" and adapter._step_count == 0


@pytest.mark.parametrize("mode", ["lift", "alternate", "return", "blocked"])
def test_axial_recovery(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig(), macro_dof=6)
    step = adapter._debug_step
    attempts, released = [], []

    def fake(arm, goal, jaw):
        if adapter.may_be_holding[arm]:
            if jaw == 1:
                released.append(adapter.arms[arm].tcp_pose_world)
            elif goal is not None:
                attempts.append(goal)
                if (
                    mode == "lift"
                    and len(attempts) == 1
                    or mode != "lift"
                    and len(attempts) == 3
                    or mode in ("return", "blocked")
                    and len(attempts) == 4
                    or mode == "blocked"
                    and len(attempts) == 5
                ):
                    return [], "unreachable"
        return step(arm, goal, jaw)

    monkeypatch.setattr(adapter, "_debug_step", fake)
    (r,) = run_commands(tmp_path, adapter, 3, PICK)
    if mode != "lift":
        np.testing.assert_allclose(
            [p.xyz for p in attempts[2:4]], [[-0.1, -0.3, 0.83], [-0.1, -0.27, 0.83]]
        )
    if mode == "blocked":
        assert not released and r["code"] == "SAFE_RETURN_FAILED" and r["may_be_holding"]
        assert adapter.commanded["left"] == 0
        return
    assert len(released) == 1 and not r["may_be_holding"]
    tcp = adapter.arms["left"].tcp_pose_world
    if mode == "alternate":
        assert r["status"] == "success" and released[0].xyz == pytest.approx(PLACE[:3])
        assert tcp == attempts[3]
    else:
        assert r["code"] == ("LIFT_BLOCKED" if mode == "lift" else "TRANSFER_FAILED")
        assert released[0].xyz == pytest.approx(GRASP[:3])
        assert released[0].quat_xyzw == tcp.quat_xyzw == (0, 0, 0, 1)
        assert tcp.xyz == pytest.approx([-0.30 if mode == "lift" else -0.34, -0.15, 0.8])
        if mode == "return":
            assert attempts[4] == tcp


def test_low_hold_blocks_transfer_and_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig(), macro_dof=6)
    step = adapter._debug_step

    def fail(arm, goal, jaw):
        if adapter.may_be_holding[arm]:
            assert jaw is None and goal.xyz[:2] == pytest.approx(GRASP[:2])
            return [], "unreachable"
        return step(arm, goal, jaw)

    monkeypatch.setattr(adapter, "_debug_step", fail)
    grasp = dict(action="grasp_at", args=["left", *GRASP])
    place = dict(action="place_at", args=["left", *PLACE])
    a, b, c, d = run_commands(
        tmp_path, adapter, 2, grasp, place, grasp, dict(action="home", args=["left"])
    )
    assert a["arms"]["left"]["holding_phase"] == "POSSIBLY_HELD_LOW"
    assert b["code"] == "LIFT_BLOCKED" and b["may_be_holding"]
    assert c["code"] == d["code"] == "MAY_BE_HOLDING" and adapter.commanded["left"] == 0


def test_blocked_standalone_place_never_invents_source(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    adapter = robo.RoboDojoAdapter(Rig(), macro_dof=6)
    step = adapter._debug_step
    attempts = []

    def fail(arm, goal, jaw):
        if adapter.last_completed_stage[arm] == "lift":
            assert goal is not None
            attempts.append(goal.xyz)
            return [], "unreachable"
        return step(arm, goal, jaw)

    monkeypatch.setattr(adapter, "_debug_step", fail)
    grasp = dict(action="grasp_at", args=["left", *GRASP])
    place = dict(action="place_at", args=["left", *PLACE])
    _, r = run_commands(tmp_path, adapter, 2, grasp, place)
    assert r["code"] == "TRANSFER_FAILED" and r["may_be_holding"]
    assert adapter.commanded["left"] == 0
    np.testing.assert_allclose(attempts, [[-0.1, -0.3, 0.83], [-0.1, -0.27, 0.83]])


def test_resume_cannot_mix_modes(tmp_path, monkeypatch):
    runner = parallel_runner.ParallelRolloutRunner(tmp_path, resume=True)
    monkeypatch.setattr(parallel_runner, "completed_metrics", lambda path: {"infra_crash": False})
    with pytest.raises(ValueError, match="macro DoF"):
        runner.run([dict(job_id="task", macro_dof=6)])


def test_two_shard_dry_run(tmp_path, monkeypatch):
    monkeypatch.delenv("EVAL_ENV_TYPE", raising=False)
    run = runpy.run_path(str(Path(__file__).parents[1] / "scripts/run_st_matrix.py"))["main"]
    args = (
        "--env robodojo --benchmark robodojo --geometry-tool triangulate --macro-dof 6 "
        "--llm-backend codex-cli --model gpt-6.3-astra --reasoning-effort medium "
        "--s-levels 3 --t-levels 2,3 --seed 0 --episodes-per-task 1 --num-workers 1 "
        "--llm-timeout-s 180 --resume --dry-run"
    ).split()
    for shard, tasks in (("a", "insert_key,hang_mugs"), ("b", "insert_tubes,deposit_coin")):
        root = tmp_path / shard
        assert run(args + ["--robodojo-tasks", tasks, "--output-dir", str(root)]) == 0
        for t in (2, 3):
            jobs = json.loads((root / f"S3_T{t}/plan.json").read_text())
            assert [j["task_id"] for j in jobs] == tasks.split(",")
            for j in jobs:
                assert j["macro_dof"] == 6 and j["geometry_tool"] == "triangulate"
                assert j["perception_mode"] == "obs" and j["scaffolding_level"] == 3
                assert j["tool_level"] == t and j["max_turns"] == (30 if t == 2 else 20)
                assert j["timeout_s"] == 1200 and j["llm_timeout_s"] == 180
                assert j["num_workers"] == 1 and j["seed"] == j["episode_idx"] == 0
                assert j["llm_backend"] == "codex-cli" and j["model"] == "gpt-6.3-astra"
                assert j["reasoning_effort"] == "medium" and j["video_policy"] == "all"
