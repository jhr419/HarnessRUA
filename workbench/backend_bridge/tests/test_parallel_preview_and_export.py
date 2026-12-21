import io
import json
import time
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from harness_rua_workbench.job_manager import LaunchRunRequest
from harness_rua_workbench.server import create_app
from pydantic import ValidationError


def write(path, rows):
    path.write_text("".join(json.dumps(e) + "\n" for e in rows))


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_RUA_WORKBENCH_CONFIG_DIR", str(tmp_path / "private"))
    root = tmp_path / "batch" / "episodes" / "u1"
    root.mkdir(parents=True)
    raw = [
        {
            "type": "EpisodeStartEvent",
            "config": {"instruction": "put milk inside", "api_key": "private-text"},
            "job_id": "j1",
        },
        {"type": "StateEnterEvent", "state_id": "FIND_OBJECT"},
        {
            "type": "LLMThinkingEvent",
            "purpose": "init_plan",
            "text": "Bearer SECRET123",
            "stage": "request_started",
        },
        {
            "type": "LLMCallEvent",
            "purpose": "init_plan",
            "raw_response": {"parsed": {"task_plan": [{"persistence": "temporary"}]}},
        },
        {
            "type": "ToolEvent",
            "state_id": "GRASP_EXECUTE",
            "result": {
                "ok": False,
                "error": "COLLISION",
                "message": "blocked",
                "execution": {"pos_error_m": 0.031},
            },
            "call": {"name": "exec_motion", "arguments": {"plan_id": "p"}},
            "sim_time_s": 0.4,
            "video_frame_idx": 1,
        },
        {
            "type": "EpisodeEndEvent",
            "metrics": {"recovery_triggers": 2},
            "objective_success": False,
        },
    ]
    write(root / "events.jsonl", [dict(e, event_index=i) for i, e in enumerate(raw)])
    write(
        root / "frames.jsonl",
        [
            {
                "frame_index": 0,
                "simulation_time": 0,
                "wall_clock_elapsed_s": 0,
                "phase": "thinking",
                "active_tool": "plan_motion",
                "visual_marks": [{"kind": "candidate"}],
            }
        ],
    )
    write(root / "physics.jsonl", [{"sim_time_s": 0.4, "contacts": [["cup", "drawer"]]}])
    (root / "manifest.json").write_text(
        json.dumps({"job_id": "j1", "model": "unit", "benchmark": "suite", "task_id": 7})
    )
    for f in ("decisions.md", "worker_stderr.log", "providers.json"):
        (root / f).write_text("sk-SECRET123 token=otherSecret")
    for folder in ("llm_frames", "checkpoints"):
        (root / folder).mkdir()
        (root / folder / "test.png").write_bytes(b"sample")
    (root / "checkpoints" / "secret.png").symlink_to(root / "providers.json")
    (root / "video.mp4").write_bytes(b"example")
    (tmp_path / "trajectories").mkdir()
    write(tmp_path / "trajectories" / "old.jsonl", [raw[0], raw[3], raw[4], raw[5]])
    legacy = tmp_path / "media" / "old"
    legacy.mkdir(parents=True)
    write(
        legacy / "continuous.frames.jsonl",
        [{"frame_index": 0, "wall_clock_elapsed_s": 0, "simulation_time": 0}],
    )
    (legacy / "INIT.png").write_bytes(b"image")
    (tmp_path / "sft_frames/old").mkdir(parents=True)
    (tmp_path / "sft_frames/old/obs.png").write_bytes(b"image")
    app = create_app([tmp_path], harness_dir=tmp_path / "no-harness")
    manager = app.state.manager
    manager.harness = SimpleNamespace(output=tmp_path.resolve())
    manager.runs["batch"] = {
        "jobs": {
            "a": {"status": "queued"},
            "b": {"status": "running", "bundle_path": str(root)},
        },
        "status": "finished",
    }
    with TestClient(app) as c:
        yield c, root, manager


def test_strategy():
    params = {
        "num_workers": 50,
        "jobs": [{"env": "libero", "benchmark": "libero_object", "task_id": 7}],
        "video_policy": "failures_or_recovery",
    }
    assert LaunchRunRequest(**params).strategy()["video_policy"] == "failures_or_recovery"
    assert (
        LaunchRunRequest(**dict(params, num_workers=64, video_policy="none")).strategy()[
            "save_video"
        ]
        is False
    )
    with pytest.raises(ValidationError):
        LaunchRunRequest(**dict(params, num_workers=0))


def test_lease_switch_and_incomplete_tail(bridge):
    c, root, manager = bridge
    url = "/api/v2/runs/batch/jobs/"
    assert c.post(url + "a/peek").json()["status"] == "queued"
    assert c.get(url + "b/preview.jpg").status_code == 204
    (root / "live_state.json").write_text('{"phase":"thinking"}')
    (root / "live_preview.jpg").write_bytes(b"jpeg")
    path = root / ".peek_until"
    d = c.post(url + "b/peek?after_event_idx=1").json()
    assert 4 < float(path.read_text()) - time.time() <= 5
    assert d["events"][0]["type"] == "LLMThinkingEvent"
    assert d["live_state"]["phase"] == "thinking"
    preview = c.get(d["preview_url"])
    assert preview.content == b"jpeg" and preview.headers["cache-control"] == "no-store"
    with (root / "events.jsonl").open("a") as f:
        f.write('{"type":"LLMThinkingEvent","event_index":6')
        f.flush()
        assert c.post(url + "b/peek?after_event_idx=5").json()["events"] == []
        f.write("}\n")
    assert c.post(url + "b/peek?after_event_idx=5").json()["events"][0]["event_index"] == 6
    second = root.parent / "second"
    second.mkdir()
    manager.runs["batch"]["jobs"]["a"].update(status="running", bundle_path=str(second))
    c.post(url + "a/peek").raise_for_status()
    assert path.exists() and (second / ".peek_until").exists()
    assert c.delete(url + "a/peek").status_code == 204 and not (second / ".peek_until").exists()
    manager.runs["batch"]["jobs"]["a"]["bundle_path"] = str(root.parents[2])
    assert c.get(url + "a/preview.jpg").status_code == 403


def test_export_and_legacy(bridge, monkeypatch):
    c, _, _ = bridge
    monkeypatch.setattr("harness_rua_workbench.diagnostic_pack.shutil.which", lambda _: None)
    url = "/api/v2/episodes/"
    new = c.get(url + "u1").json()
    assert new["frames"][0]["phase"] == "thinking" and new["frames"][0]["visual_marks"]
    assert new["events"][2]["type"] == "LLMThinkingEvent"
    old = c.get(url + "old").json()
    assert old["frames"][0]["phase"] == "motion" and old["frames"][0]["active_tool"] == ""
    for ids, video in [(["u1"], True), (["u1", "old"], False)]:
        r = (
            c.get(url + "u1/export-pack")
            if video
            else c.post(url + "export-pack", json={"episode_uids": ids, "include_video": False})
        )
        assert r.headers["content-type"] == "application/zip"
        with ZipFile(io.BytesIO(r.content)) as z:
            assert not z.testzip()
            assert ("episodes/u1/video.mp4" in z.namelist()) == video
            assert all(
                "providers.json" not in name and "secret.png" not in name for name in z.namelist()
            )
            for name in (
                "decisions.md",
                "worker_stderr.log",
                "llm_frames/test.png",
                "checkpoints/test.png",
                "physics.jsonl",
                "manifest.json",
                "frames.jsonl",
                "events.jsonl",
            ):
                assert "episodes/u1/" + name in z.namelist()
            if not video:
                for name in (
                    "llm_frames/obs.png",
                    "checkpoints/INIT.png",
                    "events.jsonl",
                    "manifest.json",
                    "frames.jsonl",
                ):
                    assert "episodes/old/" + name in z.namelist()
            brief = z.read("CODEX_DIAGNOSIS_BRIEF.md").decode()
            for word in (
                "put milk inside",
                "GRASP_EXECUTE",
                "COLLISION",
                "0.031",
                "cup ↔ drawer",
                "skills.yaml",
                "temporary",
            ):
                assert word in brief
            for name in z.namelist():
                data = z.read(name)
                assert all(v not in data for v in [b"SECRET123", b"private-text", b"otherSecret"])
                if name.endswith(".jsonl"):
                    for line in data.splitlines():
                        json.loads(line)
    assert c.post(url + "export-pack", json={"episode_uids": ["missing"]}).status_code == 404


@pytest.mark.parametrize("requested,count", [(80, 1), (80, 3), (80, 81), (2, 3)])
def test_effective_workers(bridge, monkeypatch, requested, count):
    c, _, manager = bridge
    task = {"task_id": 0, "num_init_states": 1}
    suite = {"benchmark": "mujoco_stub", "tasks": [task]}
    manager.tasks = {"environments": [{"env": "mujoco_stub", "suites": [suite]}]}
    manager.harness.spawn = lambda *args, **kwargs: None
    monkeypatch.setattr(manager, "tail", lambda *args: None)
    run = manager.launch(
        LaunchRunRequest(
            profile_id="stub",
            num_workers=requested,
            video_policy="failures_or_recovery",
            jobs=[
                {
                    "env": "mujoco_stub",
                    "benchmark": "mujoco_stub",
                    "task_id": 0,
                    "episodes_per_task": count,
                }
            ],
        )
    )
    rid = run["run_id"]
    manager.active.pop(rid)[1].join()
    batch = manager.harness.output / rid
    spec = json.loads((batch / "jobs_spec.json").read_text())
    assert len(spec["jobs"]) == count
    assert spec["num_workers"] == run["num_workers"] == min(requested, count)
    assert spec["video_policy"] == "failures_or_recovery"


def test_independent_leases_and_readers(bridge):
    from concurrent.futures import ThreadPoolExecutor

    c, root, manager = bridge
    paths = {}

    def url(j):
        return "/api/v2/runs/batch/jobs/" + j + "/peek"

    for i, j in enumerate("abc"):
        path = root.parent / j
        path.mkdir()
        paths[j] = path / ".peek_until"
        write(
            path / "events.jsonl",
            [dict(type="LLMThinkingEvent", event_index=n, text=j) for n in range(i + 1)],
        )
        manager.runs["batch"]["jobs"][j] = {"status": "running", "bundle_path": str(path)}
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda j: c.post(url(j)).json()["events"], "abc"))
    assert [len(r) for r in results] == [1, 2, 3]
    assert all(p.exists() for p in paths.values())
    c.delete(url("b")).raise_for_status()
    assert [p.exists() for p in paths.values()] == [True, False, True]
    for j, n in [("a", 1), ("c", 3)]:
        with (paths[j].parent / "events.jsonl").open("a") as f:
            print(json.dumps(dict(type="ToolEvent", event_index=n, text=j)), file=f)
        rows = c.post(url(j) + f"?after_event_idx={n - 1}").json()["events"]
        assert len(rows) == 1 and rows[0]["text"] == j
    c.post(url("a") + "?viewer=other").raise_for_status()
    c.delete(url("a")).raise_for_status()
    assert paths["a"].exists()
    c.delete(url("a") + "?viewer=other").raise_for_status()
    assert not paths["a"].exists()


def test_lease_expiry_does_not_evict_other_readers(bridge):
    c, root, manager = bridge
    peek = c.app.state.peek
    url = "/api/v2/runs/batch/jobs/"
    c.post(url + "b/peek").raise_for_status()
    stale = peek.sessions[root.resolve()]
    stale.last_access -= 6
    other = root.parent / "other"
    other.mkdir()
    manager.runs["batch"]["jobs"]["a"].update(status="running", bundle_path=str(other))
    c.post(url + "a/peek").raise_for_status()
    assert root.resolve() not in peek.sessions
    assert (other / ".peek_until").exists()
    c.post(url + "b/peek?after_event_idx=4").raise_for_status()
    assert peek.sessions[root.resolve()] is not stale
    assert (other / ".peek_until").exists()
