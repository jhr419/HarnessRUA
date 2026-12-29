"""Geometry, RGB-only DECIDE, motion budgets and transport admission."""

import json
import runpy
import sys
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from test_robodojo_adapter import ACTIONS, Rig

from harness_rua import cli
from harness_rua.adapters.robodojo_adapter import RoboDojoAdapter
from harness_rua.core.engine import ROBODOJO_TIMEOUT_S, HarnessEngine, default_turns
from harness_rua.core.event_log import EventLogger
from harness_rua.core.geometry_solver import Camera, LocateError, locate_3d, triangulate
from harness_rua.core.transform import TransformManager
from harness_rua.core.world_state import WorldState
from harness_rua.llm import cli_backends
from harness_rua.llm.cli_backends import CLIInfrastructureError, CodexCLIClient
from harness_rua.llm.cli_diagnostics import diagnostics
from harness_rua.llm.client import ScriptedMockLLMClient
from harness_rua.llm.prompt_loader import system_for
from harness_rua.tools.tier1_core import ToolError


def rig():
    result = {}
    for i, label in enumerate(("north", "south", "east")):
        m = np.eye(4)
        m[:3, 3] = [(0, 0, 0), (0.4, 0, 0), (0.10, -0.28, 0)][i]
        result[label] = Camera("exposure-43", "base", 1024, 768, 540 + 20 * i, 601, 512, 390, m)
    return result


def call(cams, pixels):
    return triangulate(cams, pixels, capture_id="exposure-43")


def project(cams, point=(0.13, 0.02, 1.12)):
    return {k: c.projection(np.array(point))[0].tolist() for k, c in cams.items()}


@pytest.mark.parametrize("names", [*combinations(rig(), 2), tuple(rig())])
def test_portable(names):
    cams = rig()
    pixels = {k: project(cams)[k] for k in names}
    d = call(cams, pixels)
    assert d["frame_id"] == "base" and d["capture_id"] == "exposure-43"
    np.testing.assert_allclose(d["xyz_m"], [0.13, 0.02, 1.12], atol=1e-7)
    assert max(d["residuals_px"].values()) < 1e-4 and d["ray_gap_mm"] < 1e-4
    assert all(v > 0 for v in d["sensitivity_mm_per_px"])
    assert call(cams, dict(reversed(list(pixels.items())))) == d


def test_noise_and_rejection():
    cams = rig()
    px = project(cams)
    px["south"][0] += 0.65
    assert np.linalg.norm(np.array(call(cams, px)["xyz_m"]) - [0.13, 0.02, 1.12]) < 0.005
    px["east"][1] += 85
    with pytest.raises(LocateError, match="inconsistent_views") as failure:
        call(cams, px)
    assert "xyz_m" not in failure.value.diagnostic


@pytest.mark.parametrize(
    "bad",
    [
        [False, 1],
        [0, 0, 1],
        [-0.1, 2],
        [1, 768],
        [1024, 0],
        [float("nan"), 0],
        [float("inf"), 30],
        ["1", 20],
        None,
        {"xyz": [1, 2, 3]},
    ],
)
def test_bad_pixel(bad):
    cams = rig()
    with pytest.raises(LocateError):
        call(cams, project(cams) | {"south": bad})


@pytest.mark.parametrize(
    "p,code",
    [
        ({"north": [10, 10]}, "need_two_views"),
        ([], "need_two_views"),
        ({"north": [10, 10], "object_pose": [2, 3]}, "unknown_view"),
        ({"north": [512, 390], "south": [512, 390]}, "poor_parallax"),
        ({"north": [412, 390], "south": [612, 390]}, "behind_camera"),
    ],
)
def test_bad_pair(p, code):
    with pytest.raises(LocateError, match=code):
        call(rig(), p)


@pytest.mark.parametrize(
    "attribute,value,code",
    [("capture_id", "previous", "stale_observation"), ("frame_id", "another", "frame_mismatch")],
)
def test_stale(attribute, value, code):
    cams = rig()
    px = project(cams)
    cams["east"] = replace(cams["east"], **{attribute: value})
    with pytest.raises(LocateError, match=code):
        call(cams, px)


@pytest.mark.parametrize(
    "kw",
    [
        dict(frame_from_optical=np.diag([1.0, 1.0, -1.0, 1.0])),
        dict(fy=0),
        dict(fx=np.inf),
        dict(width=0),
        dict(frame_id=""),
    ],
)
def test_bad_calibration(kw):
    with pytest.raises(LocateError):
        replace(rig()["north"], **kw)


def test_immutable_calibration():
    pose = np.eye(4)
    c = replace(rig()["north"], frame_from_optical=pose)
    pose[1, 3] = 100
    assert c.origin[1] == 0
    with pytest.raises(ValueError):
        c.frame_from_optical[1, 3] = 1


@pytest.mark.parametrize("size", range(1, 5))
@pytest.mark.parametrize("named", [False, True])
def test_batch_independent_points(size, named):
    cams = rig()
    xyz = [[0.13 + 0.02 * i, 0.01 * i, 1.12] for i in range(size)]
    batch = [project(cams, point) for point in xyz]
    if named:
        batch = {f"p{i}": px for i, px in enumerate(batch)}
    out = locate_3d(cams, batch, capture_id="exposure-43")
    assert set(out["points"]) == {("p" if named else "") + str(i) for i in range(size)}
    for result, point in zip(out["points"].values(), xyz, strict=True):
        assert result["status"] == "accepted" and set(result["residuals_px"]) == set(cams)
        assert result["parallax_deg"] >= 8 and result["ray_gap_mm"] < 0.001
        np.testing.assert_allclose(result["xyz_m"], point, atol=1e-7)
        assert len(result["sensitivity_mm_per_px"]) == 3


def test_joint_refinement_uses_every_view():
    cams = rig()
    px = project(cams)
    px["east"][1] += 2.0
    result = call(cams, px)
    xy_only = call(cams, {k: px[k] for k in ("north", "south")})

    def cost(x):
        return sum(
            np.linalg.norm(c.projection(np.array(x))[0] - px[k]) ** 2 for k, c in cams.items()
        )

    xyz = result["xyz_m"]
    assert cost(xyz) < cost(xy_only["xyz_m"]) < 4.01
    for direction in np.vstack([np.eye(3), -np.eye(3)]):
        assert cost(xyz) < cost(np.array(xyz) + 1e-5 * direction)


@pytest.mark.parametrize("points", [{}, [], 3, [{"a": [2, 3]}] * 5, {" ": {"v": [4, 6]}}])
def test_bad_batch_schema(points):
    with pytest.raises(LocateError):
        locate_3d(rig(), points, capture_id="exposure-43")


def test_mixed_batch_rejects_only_bad_points():
    cams = rig()
    px = project(cams)
    out = locate_3d(
        cams,
        {
            "good": px,
            "parallel": {"north": [512, 390], "south": [512, 390]},
            "outside": px | {"east": [0, 768]},
            "conflict": px | {"south": [px["south"][0], px["south"][1] + 70]},
        },
        capture_id="exposure-43",
    )["points"]
    assert out["good"]["xyz_m"] == [0.13, 0.02, 1.12]
    for name, code in (
        ("parallel", "poor_parallax"),
        ("outside", "pixel_out_of_bounds"),
        ("conflict", "inconsistent_views"),
    ):
        assert out[name] == {"status": "rejected", "code": code}


@pytest.mark.parametrize("focal,delta", [(200, 5), (1600, 14)])
def test_gap_and_residual_gates_independently(focal, delta):
    cams = {k: replace(c, fx=focal, fy=focal) for k, c in rig().items() if k != "east"}
    px = project(cams, (0.2, 0, 1.0))
    px["north"][1] += delta
    with pytest.raises(LocateError, match="inconsistent_views") as err:
        call(cams, px)
    why = err.value.diagnostic
    assert (why["ray_gap_mm"] > 15) == (focal == 200)
    assert (max(why["residuals_px"].values()) > 6) == (focal == 1600)


def test_sequence_guard():
    cams = {k: replace(c, capture_id="7") for k, c in rig().items()}
    px = project(cams)
    assert locate_3d(cams, px, obs_seq=7)["status"] == "accepted"
    assert locate_3d(cams, px, obs_seq=8) == dict(
        capture_id="8", obs_seq=8, status="rejected", code="stale_observation"
    )
    with pytest.raises(LocateError, match="stale_observation"):
        locate_3d(cams, px, obs_seq=8, capture_id="7")


class RGBRig(Rig):
    def get_obs(self):
        obs = super().get_obs()
        for k, v in enumerate(obs["vision"].values()):
            v["color"] = np.full((480, 640, 3), k + 1, np.uint8)
        return obs


def query():
    return dict(action="locate_3d", args=[{"head": [216.8, 251.7], "left_wrist": [319.5, 105.0]}])


def run(tmp_path, monkeypatch, t, s, actions, limit=4, rig=RGBRig, mode="triangulate"):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    monkeypatch.delenv("ROBODOJO_ENABLE_METRIC_DEPTH", raising=False)
    adapter = RoboDojoAdapter(rig())
    adapter.reset()
    logger = EventLogger(tmp_path / "events.jsonl")
    try:
        client = ScriptedMockLLMClient(list(actions), logger)
        engine = HarnessEngine(
            adapter,
            TransformManager(),
            WorldState(instruction=adapter.instruction),
            logger,
            client,
            None,
            tool_level=t,
            scaffolding_level=s,
            max_turns=limit,
            geometry_tool=mode,
        )
        original = adapter.measured_state()
        result = engine.run()
        receipts = [e["details"]["receipt"] for e in logger.events if e["type"] == "DecisionEvent"]
        obs = [json.loads(m[-1]["content"][0]["text"]) for m in client.messages]
        assert all(len(m[-1]["content"]) == 4 for m in client.messages)
        assert "LEAK" not in json.dumps(client.messages)
        for before, receipt in zip(obs, receipts, strict=True):
            if receipt["action"] == "locate_3d":
                assert receipt["control_steps"] == 0
                for key in original:
                    assert before[key] == receipt[key]
        return engine, obs, result, receipts
    finally:
        logger.close()


@pytest.mark.parametrize("s,t", list(product(range(4), repeat=2)))
def test_availability_and_budget(tmp_path, monkeypatch, s, t):
    engine, obs, r, receipts = run(tmp_path, monkeypatch, t, s, [query()])
    assert set(engine.action_arity) == ACTIONS[t] | ({"locate_3d"} if t else set())
    key = f"decide_robodojo_s{s}_t{t}"
    baseline = system_for(key)
    prompt = system_for(key, geometry_tool="triangulate")
    assert prompt.startswith(baseline) and "locate_3d" not in baseline
    assert engine.llm.messages[0][0]["content"] == prompt
    libero = f"decide_s{s}_t{t}"
    assert system_for(libero) == system_for(libero, geometry_tool="triangulate")
    assert default_turns(t, s, robodojo=True) == [150, 60, 30, 20][t]
    assert ROBODOJO_TIMEOUT_S[t] == [2400, 1500, 1200, 1200][t]
    assert len(obs) == r["llm_calls"] == 2
    assert obs[1]["previous"] == receipts[0]
    assert engine.adapter._step_count == 0
    if t == 0:
        assert prompt == baseline and "geometry_queries" not in r and "obs_seq" not in obs[0]
        assert "location" not in receipts[0] and receipts[0]["code"] == "EXC_INVALID_ARGS"
        return
    ref = "decide_robodojo_s0_t1"
    assert prompt[len(baseline) :] == system_for(ref + "_triangulate")[len(system_for(ref)) :]
    assert "locate_3d" in prompt and r["tool_calls"] == 1
    d = receipts[0]["location"]
    np.testing.assert_allclose(d["xyz_m"], [-0.2, -0.15, 0.81], atol=0.0005)
    assert obs[1]["recent_history"][-1]["location"]["xyz_m"] == d["xyz_m"]
    assert receipts[0]["status"] == "success" and not r["infra_crash"]
    assert r["motion_turns"] == 0 and r["geometry_queries"] == 1


@pytest.mark.parametrize("t", range(4))
def test_explicit_off_is_baseline(tmp_path, monkeypatch, t):
    engine, obs, r, receipts = run(tmp_path, monkeypatch, t, 3, [query()], mode="off")
    assert set(engine.action_arity) == ACTIONS[t]
    assert "locate_3d" not in engine.llm.messages[0][0]["content"]
    assert not {"obs_seq", "queries_remaining", "motion_turns_remaining"}.intersection(obs[0])
    assert not any(k.startswith("geometry_") for k in r)
    assert receipts[0]["code"] == "EXC_INVALID_ARGS"
    options = ["--env", "robodojo", "--tool-level", str(t), "--llm-backend", "scripted"]
    assert cli.main(options, plan_only=True) == cli.main(
        options + ["--geometry-tool", "off"], plan_only=True
    )


CLOSE = dict(action="close", args=["left"])
OFF_IMAGE = {"head": [640, 244], "left_wrist": [110, 50]}
REJECT = dict(action="locate_3d", args=[OFF_IMAGE])


def test_quota_and_actual_motion_turns(tmp_path, monkeypatch):
    engine, obs, r, receipts = run(
        tmp_path, monkeypatch, 1, 3, [query(), REJECT, query(), CLOSE, query(), CLOSE], limit=2
    )
    assert [a["queries_remaining"] for a in obs] == [2, 1, 0, 0, 2, 1]
    assert [a["motion_turns_remaining"] for a in obs] == [2, 2, 2, 2, 1, 1]
    assert [d["control_steps"] for d in receipts] == [0, 0, 0, 3, 0, 3]
    assert receipts[1]["next_required"] == "physical action or stop"
    assert receipts[2]["code"] == "LOCATE_QUERY_LIMIT" and "location" not in receipts[2]
    assert receipts[4]["location"]["obs_seq"] == 3
    assert obs[4]["recent_history"][0]["location"]["obs_seq"] == 0
    assert r["geometry_queries"] == 3 and r["max_queries_per_motion"] == 2
    assert r["geometry_points_passed"] == 2 and r["geometry_points_rejected"] == 1
    assert r["tool_calls"] == 5 and r["llm_calls"] == 6
    assert engine.turn == 6 and r["motion_turns"] == r["max_motion_turns"] == 2
    assert r["budget_exhausted"] and not r["infra_crash"]


def test_full_t1_budget_with_two_reads_per_motion(tmp_path, monkeypatch):
    actions = [REJECT, REJECT, {"action": "open", "args": ["left"]}] * 60
    _, _, r, receipts = run(tmp_path, monkeypatch, 1, 3, actions, limit=None)
    assert r["llm_calls"] == len(receipts) == 180
    assert r["motion_turns"] == r["max_motion_turns"] == 60
    assert r["geometry_points_rejected"] == r["geometry_queries"] == 120
    assert r["budget_exhausted"] and not r["infra_crash"]


def test_soft_rejections_leave_error_streak_untouched(tmp_path, monkeypatch):
    invalid = {"action": "locate_3d", "args": []}
    _, _, r, receipts = run(tmp_path, monkeypatch, 2, 3, [invalid] * 5 + [REJECT] * 3)
    assert [d["status"] for d in receipts[-3:]] == ["rejected", "rejected", "error"]
    assert receipts[-1]["code"] == "LOCATE_QUERY_LIMIT"
    assert r["reason"] == "consecutive_errors" and r["llm_calls"] == 8
    assert r["geometry_points_rejected"] == r["geometry_queries"] == 2
    assert r["motion_turns"] == 0 and not r["budget_exhausted"]


def test_zero_step_failure_does_not_refresh_quota(tmp_path, monkeypatch):
    def blocked(*args):
        raise ToolError("TIMEOUT")

    monkeypatch.setattr(RoboDojoAdapter, "execute_decision", blocked)
    _, _, r, receipts = run(tmp_path, monkeypatch, 1, 3, [query(), query(), CLOSE, query()])
    assert receipts[2]["code"] == "TIMEOUT" and receipts[3]["code"] == "LOCATE_QUERY_LIMIT"
    assert r["motion_turns"] == 1 and r["geometry_queries"] == 2


def test_history_and_partial_receipt(tmp_path, monkeypatch):
    batch = dict(action="locate_3d", args=[{"a": query()["args"][0], "b": OFF_IMAGE}])
    _, obs, r, receipts = run(tmp_path, monkeypatch, 1, 3, [batch] + [CLOSE] * 10, limit=12)
    assert receipts[0]["status"] == "partial"
    received = obs[1]["previous"]["location"]
    assert received["points"]["b"] == {"status": "rejected", "code": "pixel_out_of_bounds"}
    assert received["points"]["a"]["status"] == "accepted"
    recent = obs[10]["recent_history"][0]["location"]
    assert recent["obs_seq"] == 0 and set(recent["points"]) == {"a"}
    assert len(obs[11]["recent_history"]) == 10
    assert all("location" not in entry for entry in obs[11]["recent_history"])
    assert (
        r["geometry_points_rejected"] == r["geometry_points_passed"] == r["geometry_queries"] == 1
    )


@pytest.mark.parametrize("bad", [[], 1, [OFF_IMAGE] * 5, {"head": ["u", 2], "left_wrist": [1, 2]}])
def test_schema_error_charged(tmp_path, monkeypatch, bad):
    request = {"action": "locate_3d", "args": [bad]}
    _, _, r, rec = run(tmp_path, monkeypatch, 3, 0, [request] * 7)
    assert rec[0]["code"] == rec[1]["code"] == "EXC_INVALID_ARGS"
    assert rec[2]["code"] == "LOCATE_QUERY_LIMIT"
    assert r["llm_calls"] == 6 and r["reason"] == "consecutive_errors"
    assert r["motion_turns"] == 0 and not r["infra_crash"]


def test_stale_frame_rejects_whole_snapshot(tmp_path, monkeypatch):
    original = RoboDojoAdapter.get_camera_frame

    def mixed(adapter, view):
        frame = original(adapter, view)
        if view == "right_wrist":
            frame = replace(frame, timestamp=frame.timestamp - 1)
        return frame

    monkeypatch.setattr(RoboDojoAdapter, "get_camera_frame", mixed)
    _, obs, r, rec = run(tmp_path, monkeypatch, 1, 1, [query()])
    assert rec[0]["location"]["code"] == "stale_observation"
    assert "xyz_m" not in json.dumps(obs[1])
    assert r["geometry_points_rejected"] == 1 and not r["infra_crash"]


def test_rgb_only_contract(tmp_path, monkeypatch):
    _, _, _, rec = run(tmp_path, monkeypatch, 1, 3, [query()], rig=Rig)
    assert rec[0]["code"] == "LOCATE_UNAVAILABLE_CALIBRATION"
    adapter = RoboDojoAdapter(RGBRig())
    adapter.reset()
    arms = adapter.measured_state()["arms"]
    assert all(c.capture_id == "0" for c in adapter.calibrated_views(arms, 0).values())
    with pytest.raises(LocateError, match="stale_observation"):
        adapter.calibrated_views(arms, 1)
    monkeypatch.setenv("ROBODOJO_ENABLE_METRIC_DEPTH", "1")
    with pytest.raises(RuntimeError, match="RGB-only"):
        adapter.calibrated_views(arms, 0)


def test_matrix_dry_run_effective_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_ENV_TYPE", "sim")
    monkeypatch.setattr(cli, "ParallelRolloutRunner", Mock(side_effect=AssertionError))
    matrix = runpy.run_path(str(Path(__file__).parents[1] / "scripts/run_st_matrix.py"))["main"]
    matrix(
        [
            "--env",
            "robodojo",
            "--llm-backend",
            "codex-cli",
            "--geometry-tool",
            "triangulate",
            "--robodojo-tasks",
            "case_one,case_two",
            "--dry-run",
            "--output-dir",
            str(tmp_path),
        ]
    )
    for s, t in product(range(4), repeat=2):
        plan = json.loads((tmp_path / f"S{s}_T{t}/plan.json").read_text())
        assert [job["task_id"] for job in plan] == ["case_one", "case_two"]
        assert all(job["geometry_tool"] == ("triangulate" if t else "off") for job in plan)
        assert all(job["max_turns"] == (150, 60, 30, 20)[t] for job in plan)
        assert all(job["perception_mode"] == "obs" and job["video_policy"] == "all" for job in plan)
    assert not list(tmp_path.rglob("events.jsonl"))


CACHE_LINES = [
    "2026-12-28T05:10:37.158216Z ERROR codex_models_manager::manager: "
    "failed to load models cache: EOF while parsing a value at line 1 column 0",
    "2026-12-28T06:26:35.329540Z ERROR codex_models_manager::manager: "
    "failed to load models cache: EOF while parsing a string at line 1127 column 471",
]
STOP = '{"action":"stop","args":[]}'


def stream(text=STOP, completed=True):
    rows = [
        {"type": "thread.started"},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
    ]
    if completed:
        rows.append({"type": "turn.completed", "usage": {"input_tokens": 13, "output_tokens": 7}})
    return "\n".join(map(json.dumps, rows))


@pytest.mark.parametrize("warning", CACHE_LINES)
@pytest.mark.parametrize("fault", ["", "invalid", "mismatch", "nonzero", "partial", "other"])
def test_codex_cache_warning_in_real_client(tmp_path, monkeypatch, warning, fault):
    monkeypatch.setattr(cli_backends, "_sandbox", lambda command, scratch: command)
    answer = "broken" if fault == "invalid" else STOP
    stdout = stream(answer, completed=fault != "partial")
    file_text = '{"action":"open","args":[]}' if fault == "mismatch" else answer
    if fault == "other":
        warning += "\nERROR HTTP 401"
    log = EventLogger(tmp_path / "case.jsonl")
    client = CodexCLIClient(binary=sys.executable, logger=log)
    code = f"""import sys,pathlib
pathlib.Path('output.txt').write_text({file_text!r})
print({stdout!r})
print({warning!r}, file=sys.stderr)
sys.exit({int(fault == "nonzero")})"""
    client._command = Mock(return_value=([sys.executable, "-c", code], "input"))
    try:
        if fault:
            with pytest.raises(CLIInfrastructureError):
                client.complete([], purpose="decide_robodojo_s3_t1_triangulate")
            raw = log.events[-1]["raw_response"]
            assert raw["response_discarded"] and "parsed" not in raw
        else:
            assert client.complete([], purpose="decide_robodojo_s3_t1_triangulate") == json.loads(
                STOP
            )
            raw = log.events[-1]["raw_response"]
            assert raw["exit_code"] == 0 and not raw["stderr_error"]
            assert [w["kind"] for w in raw["transport_warnings"]] == ["model_cache_eof"]
            assert (
                log.events[-1]["prompt_tokens"] == 13 and log.events[-1]["completion_tokens"] == 7
            )
    finally:
        log.close()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{}",
        "[]",
        '{"action":"stop","args":null}',
        '{"action":"stop","args":[NaN]}',
        "prefix " + STOP,
    ],
)
def test_cache_eof_requires_decision(text):
    out = diagnostics(stream(text), CACHE_LINES[0], True, exit_code=0, decision_text=text)
    assert out["stderr_error"] and not out["transport_warnings"]


def test_cache_eof_fails_closed():
    for output, error, code, backend in [
        (stream(), CACHE_LINES[0], None, True),
        (stream(), CACHE_LINES[0], 0, False),
        (stream(), CACHE_LINES[0] + " authentication failed", 0, True),
        (stream() + '\n{"type":"turn.started"}', CACHE_LINES[0], 0, True),
        (stream().replace("turn.completed", "turn.failed"), CACHE_LINES[0], 0, True),
        ('{"type":"turn.completed"}', CACHE_LINES[0], 0, True),
    ]:
        out = diagnostics(output, error, backend, exit_code=code, decision_text=STOP)
        assert out["stderr_error"] and not out["transport_warnings"]


def test_codex_cache_warning_cannot_rescue_timeout(monkeypatch):
    monkeypatch.setattr(cli_backends, "_sandbox", lambda command, scratch: command)
    client = CodexCLIClient(binary=sys.executable, timeout=1)
    code = f"""import sys,time
print({stream()!r}, flush=True)
print({CACHE_LINES[1]!r}, file=sys.stderr, flush=True)
time.sleep(10)"""
    client._command = Mock(return_value=([sys.executable, "-c", code], "input"))
    with pytest.raises(CLIInfrastructureError) as failure:
        client.complete([], purpose="decide_robodojo_s3_t1_triangulate")
    assert failure.value.failure_kind == "timeout"
    assert failure.value.diagnostics["stderr_error"]
    assert not failure.value.diagnostics["transport_warnings"]


@pytest.mark.parametrize("previous_on", [False, True])
def test_resume_cannot_mix_geometry_modes(tmp_path, monkeypatch, previous_on):
    from harness_rua.runner import parallel_runner

    previous = {"infra_crash": False}
    job = {"job_id": "one", "env": "robodojo", "perception_mode": "obs"}
    (previous if previous_on else job)["geometry_tool"] = "triangulate"
    monkeypatch.setattr(parallel_runner, "completed_metrics", lambda path: previous)
    runner = parallel_runner.ParallelRolloutRunner(tmp_path, resume=True)
    with pytest.raises(ValueError, match="different geometry tool"):
        runner.run([job])
