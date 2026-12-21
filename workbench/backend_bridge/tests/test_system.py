import base64
import json
import os
import stat
import time
import zlib

import pytest
from fastapi.testclient import TestClient
from harness_rua_workbench.harness_locator import locate
from harness_rua_workbench.server import create_app


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_RUA_WORKBENCH_CONFIG_DIR", str(tmp_path / "config"))
    if not locate():
        pytest.skip("external Harness checkout required")
    with TestClient(create_app([], output_root=tmp_path / "runs")) as c:
        yield c


def test_profiles_and_probe(service, tmp_path, monkeypatch):
    from harness_rua_workbench.harness_locator import Harness

    secret = "sk-testvalue-M6KP9320"
    calls = []

    def query(self, args, env=None, timeout=10):
        calls.append(args)
        assert secret not in str(args)
        if "--check-llm" in args:
            assert env["OPENAI_API_KEY"] == secret
            return {
                "ok": True,
                "elapsed_s": 0.12,
                "error": secret,
                "parsed": {"bbox_1000": [1, 2, 3, 4]},
            }
        return {
            "backends": [
                {
                    "backend": "codex-cli",
                    "binary": "/opt/bin/codex",
                    "auth_state": "logged_in",
                }
            ]
        }

    monkeypatch.setattr(Harness, "query", query)
    path = "/api/v2/providers"
    for _ in range(2):
        assert service.get(path + "/status").json()["backends"][0]["auth_state"] == "logged_in"
    assert len(calls) == 1
    assert (
        service.post(path + "/cli-login-assist", json={"backend": "codex-cli"}).json()["command"]
        == "/opt/bin/codex login"
    )
    r = service.post(
        path + "/profiles",
        json={
            "llm_backend": "api",
            "name": "local",
            "model": "test",
            "base_url": "http://localhost:7777/v1",
            "api_key": secret,
        },
    )
    assert secret not in r.text and r.json()["has_api_key"]
    pid = r.json()["profile_id"]
    f = tmp_path / "config/providers.json"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600 and secret in f.read_text()
    url = path + "/profiles/" + pid
    assert service.put(url, json={"api_key": "", "model": "test2"}).json()["has_api_key"]
    assert service.put(url, json={"base_url": "https://example.org"}).status_code == 422
    assert secret not in service.get(path + "/status").text
    assert (
        service.post(path + "/active", json={"profile_id": pid}).json()["active_profile_id"] == pid
    )
    r = service.post(path + "/test", json={"profile_id": pid})
    assert secret not in r.text and r.json()["bbox_1000"] == [1, 2, 3, 4]
    assert not service.put(url, json={"clear_api_key": True}).json()["has_api_key"]
    assert secret not in f.read_text() and service.delete(url).is_success


def launch(c, n):
    req = {
        "profile_id": "stub",
        "num_workers": min(n, 2),
        "jobs": [
            {
                "env": "mujoco_stub",
                "benchmark": "mujoco_stub",
                "task_id": 0,
                "episodes_per_task": n,
            }
        ],
        "save_video": False,
    }
    r = c.post("/api/v2/runs", json=req)
    assert r.is_success, r.text
    return r.json()["run_id"]


@pytest.mark.parametrize("n", [1, 2])
def test_stream_and_index(service, n):
    with service.websocket_connect("/ws/v2/runs") as ws:
        assert ws.receive_json()["runs"] == []
        rid = launch(service, n)
        seen = set()
        while True:
            run = ws.receive_json()["run"]
            assert run["run_id"] == rid
            seen.update(j.get("status") for j in run["jobs"])
            if run["status"] != "running":
                break
        assert run["status"] == "finished", run.get("stderr_tail")
        assert "running" in seen
        assert len(service.get("/api/v2/episodes").json()) == n
        assert {j["worker_rank"] for j in run["jobs"]} == set(range(n))
        for j in run["jobs"]:
            assert j["metrics"]["objective_success"]
            assert service.get("/api/v2/episodes/" + j["episode_uid"]).is_success


def test_cancel(service):
    rid = launch(service, 15)
    pid = service.app.state.manager.active[rid][0].pid
    end = time.monotonic() + 12
    while not service.get("/api/v2/runs/" + rid).json()["workers"]:
        assert time.monotonic() < end
        time.sleep(0.05)
    assert service.post(f"/api/v2/runs/{rid}/cancel").json()["status"] == "cancelled"
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)


def test_ipc(service):
    url = "/api/v2/live/"
    r = service.post(url + "attach", json={"mode": "harness", "profile_id": "stub"})
    assert r.json()["live_target_kind"] == "harness_ipc", r.text
    proc = service.app.state.live_session.proc
    assert service.get(url + "manifest").json()["tools"]

    def control(cmd):
        return service.post(url + "control", json={"command": cmd}).json()

    assert control("step_state")["state_id"] == "FIND_OBJECT"
    assert control("step_tool")["status"] == "paused"
    frame = service.get(url + "cameras/agentview/frame").json()
    assert (
        len(zlib.decompress(base64.b64decode(frame["depth_u16_zlib_b64"])))
        == frame["width"] * frame["height"] * 2
    )
    assert frame["overlays"]
    req = {"name": "exec_gripper", "arguments": {"arm_id": "arm_0", "action": "open"}}
    assert service.post(url + "tools/invoke", json=req).status_code == 403
    assert service.post(url + "tools/invoke", json=dict(req, bypass_state_guard=True)).json()["ok"]
    assert control("reset")["state_id"] == "INIT"
    assert service.post(url + "detach").json()["live_target_kind"] == "none"
    assert proc.poll() is not None


def test_archive_no_harness(tmp_path):
    path = tmp_path / "episodes/new"
    path.mkdir(parents=True)
    events = [
        {
            "type": "DecisionEvent",
            "purpose": "init_plan",
            "details": {"steps": [{"persistence": "temporary"}]},
        }
    ]
    for state, tool, data in [
        ("FIND_OBJECT", "perc_project_3d", {"gt_entity_id": "cup"}),
        ("GRASP_EXECUTE", "exec_gripper", {}),
        ("GRASP_EXECUTE", "exec_motion", {}),
    ]:
        events.append(
            {
                "type": "ToolEvent",
                "state_id": state,
                "sim_time_s": len(events),
                "call": {"name": tool, "arguments": {"action": "close"}},
                "result": {"ok": True, "data": data},
            }
        )
    (path / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    (path / "decisions.md").write_text("Test")
    (path / "physics.jsonl").write_text(
        '{"sim_time_s":2.5,"step":1,"contacts":[["cup_main","shelf"]]}'
    )
    with TestClient(create_app([tmp_path], harness_dir=tmp_path / "no-harness")) as c:
        assert not c.get("/api/v2/mode").json()["has_harness_runner"]
        detail = c.get("/api/v2/episodes/new").json()
        assert detail["decision_events"][0]["details"]["steps"][0]["persistence"] == "temporary"
        assert detail["decisions_md"] == "Test" and detail["summary"]["lift_contact_steps"] == 1


def test_portable_decision_history(tmp_path):
    from harness_rua_workbench.episode_repo import EpisodeRepository

    root = tmp_path / "episodes" / "sample"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text('{"episode_uid":"sample"}')
    (root / "decisions.md").write_text("temporary")
    events = [
        {"type": "EpisodeStartEvent", "config": {}},
        {
            "type": "DecisionEvent",
            "action": "plan",
            "details": {"steps": [{"persistence": "temporary"}]},
        },
        {"type": "EpisodeEndEvent", "metrics": {}},
    ]
    (root / "events.jsonl").write_text(
        "".join(json.dumps(dict(e, event_index=i)) + "\n" for i, e in enumerate(events))
    )
    repo = EpisodeRepository([tmp_path])
    assert not repo.scan_errors
    detail = repo.get_episode("sample")
    assert (
        detail.decisions_md
        and detail.decision_events[0].details["steps"][0]["persistence"] == "temporary"
    )


def test_real_check_and_job_secrets(service, tmp_path):
    """Exercise actual CLI env transport against a loopback-only vision endpoint."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from uuid import uuid4

    key = "sk-" + uuid4().hex
    observed = []

    class Gateway(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            observed.append(
                (
                    self.headers.get("Authorization") == f"Bearer {key}",
                    data.get("reasoning_effort"),
                )
            )
            response = json.dumps(
                {
                    "id": "test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "vision",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {"ok": True, "bbox_1000": [250, 250, 750, 750]}
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(response)

    with ThreadingHTTPServer(("127.0.0.1", 0), Gateway) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            profile = service.post(
                "/api/v2/providers/profiles",
                json={
                    "name": "unit",
                    "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                    "llm_backend": "api",
                    "api_key": key,
                    "model": "vision",
                    "reasoning_effort": "low",
                },
            ).json()
            req = {"profile_id": profile["profile_id"]}
            check = service.post("/api/v2/providers/test", json=req)
            assert key not in check.text and check.json()["ok"], check.status_code
            assert observed == [(True, "low")]
            r = service.post(
                "/api/v2/runs",
                json={
                    **req,
                    "jobs": [{"env": "mujoco_stub", "benchmark": "mujoco_stub", "task_id": 0}],
                    "save_video": False,
                },
            )
            rid = r.json()["run_id"]
            proc = service.app.state.manager.active[rid][0]
            assert key not in str(proc.args)
            proc.wait(timeout=25)
            assert key not in service.get("/api/v2/runs").text
            for path in (tmp_path / "runs").rglob("*"):
                if path.is_file() and path.suffix in (".json", ".jsonl", ".md", ".log"):
                    assert key not in path.read_text()
        finally:
            server.shutdown()
