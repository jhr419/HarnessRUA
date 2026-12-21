import base64
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient
from harness_rua_workbench.demo_target import (
    DemoPickPlaceTarget,
    ensure_sample_replay_bundle,
)
from harness_rua_workbench.episode_repo import EpisodeRepository
from harness_rua_workbench.protocol import decode_u16_zlib_b64_to_depth_m
from harness_rua_workbench.server import create_app
from harness_rua_workbench.step_gate import GateClosed, GateConflict, GateMode, StepGate
from PIL import Image
from starlette.websockets import WebSocketDisconnect


def wait_for(client, predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get("/api/v2/live/state")
        assert response.status_code == 200
        state = response.json()
        if predicate(state):
            return state
        time.sleep(0.005)
    pytest.fail(f"Timed out waiting for live state: {state}")


def command(client, name):
    return client.post("/api/v2/live/control", json={"command": name})


@pytest.fixture
def live_client(tmp_path):
    app = create_app([tmp_path], live_target=DemoPickPlaceTarget(tick_s=0.005))
    with TestClient(app) as client:
        yield client
    assert not app.state.live_session._thread.is_alive()


def test_step_gate_pretooluse_blocks_all_side_effects():
    gate = StepGate()
    executed = threading.Event()
    stopped = threading.Event()

    def worker():
        try:
            gate.checkpoint("PreToolUse", tool_name="foreign_tool")
            executed.set()
            gate.checkpoint("PostToolUse")
        except GateClosed:
            pass
        finally:
            stopped.set()

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert gate.wait_until_parked()
        assert not executed.is_set()
        assert gate.snapshot()["boundary"]["kind"] == "PreToolUse"
        gate.control("step_tool")
        assert executed.wait(1)
        assert gate.wait_until_parked()
        assert gate.snapshot()["boundary"]["kind"] == "PostToolUse"
        assert gate.mode == GateMode.PAUSED
    finally:
        gate.close()
        thread.join(1)
    assert stopped.is_set() and not thread.is_alive()


def test_state_step_stops_before_second_state_and_estop_is_latched():
    gate = StepGate()
    observed = []

    def worker():
        try:
            for state in ("custom_a", "custom_b"):
                gate.checkpoint("StateEnter", state_id=state)
                observed.append(state)
                gate.checkpoint("PreToolUse")
                observed.append("tool")
                gate.checkpoint("PostToolUse")
        except GateClosed:
            pass

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert gate.wait_until_parked()
        gate.control("step_state")
        assert gate.wait_until_parked()
        assert observed == ["custom_a", "tool"]
        assert gate.snapshot()["boundary"]["state_id"] == "custom_b"
        gate.control("estop")
        for name in ("run", "pause", "step_tool", "step_state"):
            with pytest.raises(GateConflict):
                gate.control(name)
        with pytest.raises(GateConflict), gate.manual_scope():
            pass
        gate.control("clear_estop")
        assert gate.mode == GateMode.PAUSED
        assert observed == ["custom_a", "tool"]
    finally:
        gate.close()
        thread.join(1)


def test_live_manifest_depth_and_single_tool_step(live_client):
    client = live_client
    assert client.get("/api/v2/mode").json()["has_live_target"]
    manifest = client.get("/api/v2/live/manifest").json()
    assert len(manifest["tools"]) == 9
    assert len(manifest["cameras"]) == 2
    assert all(tool["parameters"]["type"] == "object" for tool in manifest["tools"])
    for camera in manifest["cameras"]:
        packet = client.get(f"/api/v2/live/cameras/{camera['camera_id']}/frame").json()
        image = Image.open(io.BytesIO(base64.b64decode(packet["rgb_jpeg_b64"])))
        assert image.size == (packet["width"], packet["height"])
        depth = decode_u16_zlib_b64_to_depth_m(
            packet["depth_u16_zlib_b64"], packet["width"], packet["height"]
        )
        assert depth.shape == (240, 320) and np.all(depth > 0)
        assert np.asarray(packet["K"]).shape == (3, 3)
        assert np.asarray(packet["cam_to_world"]).shape == (4, 4)
    initial = client.get("/api/v2/live/state").json()
    assert initial["status"] == "paused" and initial["gate"]["waiting"]
    assert not any(event["type"] == "ToolEvent" for event in initial["events"])
    assert command(client, "step_tool").status_code == 200
    paused = wait_for(
        client,
        lambda s: s["status"] == "paused" and len(s["events"]) > len(initial["events"]),
    )
    assert (
        len([event for event in paused["events"] if event["type"] == "ToolEvent"]) == 1
    )
    assert paused["gate"]["boundary"]["kind"] == "PostToolUse"
    time.sleep(0.03)
    assert (
        client.get("/api/v2/live/state").json()["event_index"] == paused["event_index"]
    )


def test_manual_guard_bypass_workspace_and_estop(live_client):
    client = live_client
    body = {"name": "recov_move_delta", "arguments": {"delta_xyz": [0.02, 0, 0]}}
    assert client.post("/api/v2/live/tools/invoke", json=body).status_code == 403
    body["bypass_state_guard"] = True
    assert client.post("/api/v2/live/tools/invoke", json=body).json()["ok"]
    assert client.get("/api/v2/live/state").json()["world"]["tcp_xyz"][
        0
    ] == pytest.approx(0.32)
    body["arguments"]["delta_xyz"] = [3, 0, 0]
    response = client.post("/api/v2/live/tools/invoke", json=body)
    assert response.json() == {"ok": False, "error": "EXC_OUT_OF_WORKSPACE"}
    assert client.get("/api/v2/live/state").json()["world"]["tcp_xyz"][
        0
    ] == pytest.approx(0.32)
    assert command(client, "estop").json()["estop"]
    assert client.post("/api/v2/live/tools/invoke", json=body).status_code == 409
    for name in ("run", "reset", "step_tool"):
        assert command(client, name).status_code == 409
    assert command(client, "clear_estop").json()["status"] == "paused"
    assert command(client, "reset").status_code == 200
    reset = client.get("/api/v2/live/state").json()
    assert reset["world"]["tcp_xyz"] == [0.3, 0, 0.2]
    assert len(reset["events"]) == 1


def test_run_pause_reset_completion_and_running_sandbox_rejection(live_client):
    client = live_client
    session_id = client.get("/api/v2/live/state").json()["session_id"]
    assert command(client, "run").status_code == 200
    # Gate mode RUN forbids sandbox calls even before a mutation starts.
    assert (
        client.post(
            "/api/v2/live/tools/invoke", json={"name": "perc_detect_target"}
        ).status_code
        == 409
    )
    assert command(client, "pause").status_code == 200
    wait_for(client, lambda s: s["status"] == "paused")
    assert command(client, "run").status_code == 200
    ended = wait_for(client, lambda s: s["status"] == "stopped")
    assert ended["state_id"] == "DONE"
    assert ended["events"][-1]["objective_success"]
    assert command(client, "run").status_code == 409
    assert command(client, "reset").status_code == 200
    assert client.get("/api/v2/live/state").json()["session_id"] != session_id


def test_invalid_live_requests_and_offline_capabilities(live_client, tmp_path):
    client = live_client
    assert command(client, "invalid").status_code == 422
    assert client.get("/api/v2/live/cameras/unknown/frame").status_code == 404
    assert (
        client.post("/api/v2/live/tools/invoke", json={"name": "unknown"}).status_code
        == 404
    )
    bad = {
        "name": "plan_motion",
        "arguments": {"target_xyz": [1, 2]},
        "bypass_state_guard": True,
    }
    assert client.post("/api/v2/live/tools/invoke", json=bad).status_code == 422
    with TestClient(create_app([tmp_path])) as offline:
        assert not offline.get("/api/v2/mode").json()["has_live_target"]
        for path in ("manifest", "state", "cameras/any/frame"):
            assert offline.get("/api/v2/live/" + path).status_code == 404
        assert command(offline, "run").status_code == 404
        with pytest.raises(WebSocketDisconnect) as error, offline.websocket_connect("/ws/v2/live") as ws:
            ws.receive_json()
        assert error.value.code == 1008


def test_paused_target_keeps_replay_cameras_and_websocket_responsive(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("harness_rua_workbench.demo_target.shutil.which", lambda _: None)
    ensure_sample_replay_bundle(tmp_path)
    app = create_app([tmp_path], enable_live_demo=True)
    gate = app.state.live_session.gate
    checkpoint = gate.checkpoint

    def stop_before_tool(kind, **context):
        if kind == "PreToolUse":
            gate.control("pause")
        return checkpoint(kind, **context)

    gate.checkpoint = stop_before_tool
    with TestClient(app) as client:
        assert command(client, "run").status_code == 200
        parked = wait_for(
            client,
            lambda s: (
                s["status"] == "paused"
                and s["gate"]["boundary"]["kind"] == "PreToolUse"
            ),
        )
        assert not any(event["type"] == "ToolEvent" for event in parked["events"])
        with client.websocket_connect("/ws/v2/live") as ws:
            pushed = ws.receive_json()
            assert pushed["status"] == "paused"
            uid = "sample_recovery"
            paths = [
                "/api/v2/episodes",
                f"/api/v2/episodes/{uid}",
                "/api/v2/live/manifest",
                "/api/v2/live/cameras/agentview/frame",
                "/api/v2/live/cameras/robot0_eye_in_hand/frame",
                f"/api/v2/episodes/{uid}/assets/llm_frames/call_001_img_0.png",
            ]

            def fetch(path):
                return client.get(path).status_code

            # A hang is bounded by the test runner; response timings are generous CI budgets.
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=6) as pool:
                assert list(pool.map(fetch, paths)) == [200] * len(paths)
            assert time.monotonic() - started < 3
            assert ws.receive_json()["status"] == "paused"
            response = client.post(
                "/api/v2/live/tools/invoke", json={"name": "perc_detect_target"}
            )
            assert response.status_code == 200
            assert ws.receive_json()["status"] == "paused"
        assert client.get("/api/v2/live/state").json()["status"] == "paused"


def test_sample_bundle_fallback_idempotence_and_scenarios(tmp_path, monkeypatch):
    monkeypatch.setattr("harness_rua_workbench.demo_target.shutil.which", lambda _: None)
    created = ensure_sample_replay_bundle(tmp_path)
    assert len(created) == 2
    mtimes = {p: (p / "events.jsonl").stat().st_mtime_ns for p in created}
    assert set(ensure_sample_replay_bundle(tmp_path)) == set(created)
    assert mtimes == {p: (p / "events.jsonl").stat().st_mtime_ns for p in created}
    repo = EpisodeRepository([tmp_path])
    items = repo.list_episodes()
    assert len(items) == 2 and all(not item.has_video for item in items)
    assert len(repo.list_episodes(llm_backend="scripted")) == 2
    assert repo.list_episodes(llm_backend="api") == []
    for item in items:
        detail = repo.get_episode(item.episode_uid)
        assert detail.frames and detail.manifest.tools
        assert all(
            repo.asset_path(item.episode_uid, path).is_file()
            for path in detail.manifest.model_extra["keyframes"]
        )
        assert any(
            e.resolved_image_urls for e in detail.events if e.type == "LLMCallEvent"
        )
    success = repo.get_episode("sample_recovery")
    assert success.summary.objective_success and success.summary.recovery_triggers == 1
    assert any(seg.is_recovery for seg in success.state_segments)
    failure = repo.get_episode("sample_workspace_failure")
    assert not failure.summary.objective_success
    assert any(
        e.model_extra.get("result", {}).get("error") == "EXC_OUT_OF_WORKSPACE"
        for e in failure.events
    )
    assert failure.events[-1].model_extra["harness_done"] is False


def test_static_single_port_spa_assets_and_api_404(tmp_path):
    dist = tmp_path / "frontend/dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("<main>workbench</main>")
    (dist / "app.js").write_text('console.log("workbench")')
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    (dist / "escape.txt").symlink_to(secret)
    with TestClient(create_app([], frontend_dist=dist)) as client:
        assert client.get("/").text == "<main>workbench</main>"
        assert client.get("/replay/some-episode").status_code == 200
        assert client.get("/app.js").text == 'console.log("workbench")'
        assert client.get("/escape.txt").status_code == 404
        assert client.get("/%2e%2e/secret.txt").status_code == 404
        assert client.get("/api/v2/unknown").status_code == 404
        assert client.get("/missing.js").status_code == 404
        assert client.get("/api/v2/mode").json()["has_replay"]


def test_replay_api_safe_assets_filters_and_rescan(tmp_path, monkeypatch):
    monkeypatch.setattr("harness_rua_workbench.demo_target.shutil.which", lambda _: None)
    ensure_sample_replay_bundle(tmp_path)
    with TestClient(create_app([tmp_path])) as client:
        assert (
            len(
                client.get(
                    "/api/v2/episodes?benchmark=synthetic_demo&llm_backend=scripted&model=scripted&status=success"
                ).json()
            )
            == 1
        )
        assert len(client.post("/api/v2/episodes/rescan").json()) == 2
        detail = client.get("/api/v2/episodes/sample_recovery").json()
        url = next(
            e["resolved_image_urls"][0]
            for e in detail["events"]
            if e["resolved_image_urls"]
        )
        assert client.get(url).headers["content-type"] == "image/png"
        assert (
            client.get(
                "/api/v2/episodes/sample_recovery/assets/%2e%2e/manifest.json"
            ).status_code
            == 404
        )


def test_tool_step_from_midmotion_stops_after_inflight_tool():
    gate = StepGate()
    first_tick = threading.Event()
    continue_motion = threading.Event()
    actions = []

    def worker():
        try:
            gate.checkpoint("PreToolUse", tool_name="motion")
            actions.append("motion_started")
            first_tick.set()
            assert continue_motion.wait(1)
            gate.checkpoint("Tick", tool_name="motion")
            actions.append("motion_finished")
            gate.checkpoint("PostToolUse", tool_name="motion")
            gate.checkpoint("PreToolUse", tool_name="next_tool")
            actions.append("next_tool")
        except GateClosed:
            pass

    gate.control("run")
    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert first_tick.wait(1)
        gate.control("pause")
        continue_motion.set()
        assert gate.wait_until_parked()
        assert gate.snapshot()["boundary"]["kind"] == "Tick"
        gate.control("step_tool")
        assert gate.wait_until_parked()
        assert actions == ["motion_started", "motion_finished"]
        assert gate.snapshot()["boundary"]["kind"] == "PostToolUse"
    finally:
        gate.close()
        thread.join(1)


def test_manual_scope_reserves_parked_worker_without_holding_condition():
    gate = StepGate()
    completed = threading.Event()

    def worker():
        try:
            gate.checkpoint("PreToolUse")
            completed.set()
        except GateClosed:
            pass

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert gate.wait_until_parked()
        with gate.manual_scope():
            with pytest.raises(GateConflict):
                gate.control("run")
            # Emergency stop remains immediately available during a sandbox call.
            gate.control("estop")
            assert gate.mode == GateMode.ESTOP
        assert not completed.is_set()
    finally:
        gate.close()
        thread.join(1)


def test_cli_explicit_roots_never_generate_samples(tmp_path, monkeypatch):
    from harness_rua_workbench import cli, demo_target

    def forbidden(*args, **kwargs):
        pytest.fail("External roots must not trigger sample generation")

    monkeypatch.setattr(demo_target, "ensure_sample_replay_bundle", forbidden)
    captured = {}
    monkeypatch.setattr(
        cli.uvicorn, "run", lambda app, **kwargs: captured.update(app=app, **kwargs)
    )
    one, two = tmp_path / "one", tmp_path / "two"
    monkeypatch.setattr(
        "sys.argv",
        [
            "harness-rua-workbench",
            "--runs-dir",
            str(one),
            "--runs-dir",
            str(two),
            "--enable-live-demo",
            "--host",
            "0.0.0.0",
            "--port",
            "8877",
        ],
    )
    cli.main()
    assert captured["host"] == "0.0.0.0" and captured["port"] == 8877
    assert captured["app"].state.live_session is not None
    assert captured["app"].state.repository.runs_dirs == [one.resolve(), two.resolve()]
    assert not one.exists() and not two.exists()


def test_cli_default_generates_samples_and_supports_live_alias(tmp_path, monkeypatch):
    from harness_rua_workbench import cli

    monkeypatch.setattr("harness_rua_workbench.demo_target.shutil.which", lambda _: None)
    captured = {}
    monkeypatch.setattr(
        cli.uvicorn, "run", lambda app, **kwargs: captured.update(app=app, **kwargs)
    )
    monkeypatch.setattr(
        "sys.argv", ["harness-rua-workbench", "--sample-dir", str(tmp_path), "--live-demo"]
    )
    cli.main()
    assert len(captured["app"].state.repository.list_episodes()) == 2
    assert captured["app"].state.live_session is not None
    assert captured["host"] == "127.0.0.1"


def test_failed_encoder_falls_back_to_png(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "harness_rua_workbench.demo_target.shutil.which", lambda _: "/fake/ffmpeg"
    )
    monkeypatch.setattr(
        "harness_rua_workbench.demo_target.subprocess.run",
        lambda *a, **k: SimpleNamespace(returncode=1),
    )
    ensure_sample_replay_bundle(tmp_path)
    repo = EpisodeRepository([tmp_path])
    assert len(repo.list_episodes()) == 2
    assert not any(item.has_video for item in repo.list_episodes())


def test_actual_ffmpeg_samples_are_seekable_h264_when_encoder_available(tmp_path):
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is optional; PNG fallback is covered separately")
    encoders = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, check=False, timeout=5
    )
    if b"libx264" not in encoders.stdout:
        pytest.skip(
            "libx264 is unavailable; encoder failure fallback is covered separately"
        )
    ensure_sample_replay_bundle(tmp_path)
    repo = EpisodeRepository([tmp_path])
    for item in repo.list_episodes():
        assert item.has_video and item.video_frames == 40
        video = repo.location(item.episode_uid).video
        payload = video.read_bytes()
        assert 0 < payload.find(b"moov") < payload.find(b"mdat")  # +faststart
        decoded = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(video), "-f", "null", "-"],
            capture_output=True,
            timeout=10, check=False,
        )
        assert decoded.returncode == 0, decoded.stderr.decode()
        with TestClient(create_app(repository=repo)) as client:
            response = client.get(
                f"/api/v2/episodes/{item.episode_uid}/video",
                headers={"Range": "bytes=100-499"},
            )
            assert response.status_code == 206 and response.content == payload[100:500]


def test_estop_arriving_during_reset_is_not_lost():
    from harness_rua_workbench.live_session import LiveSession

    session = LiveSession(DemoPickPlaceTarget())
    session.start()
    closed = threading.Event()
    continue_reset = threading.Event()
    original_close = session.close

    def close_and_wait():
        original_close()
        closed.set()
        assert continue_reset.wait(2)

    session.close = close_and_wait
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(session.control, "reset")
            try:
                assert closed.wait(1)
                assert session.control("estop").estop
            finally:
                continue_reset.set()
            assert future.result(timeout=3).estop
        assert session.snapshot().status == "estopped"
        with pytest.raises(GateConflict):
            session.control("run")
        assert session.control("clear_estop").status == "paused"
    finally:
        continue_reset.set()
        session.close = original_close
        session.close()
