import base64
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_grasp_recovery import setup_engine
from test_non_pickplace_actions import tracked

from harness_rua.adapters.base import EmbodimentProfile
from harness_rua.core.types import ExecStatus, ExecutionResult, Pose3D
from harness_rua.tools.tier1_core import ToolError
from harness_rua.tools.transfer import corridor

ROOT = Path(__file__).resolve().parents[1]
CMD = [sys.executable, "-m", "harness_rua.cli"]
SECRET = "secret-test-only-123"
ENV = dict(
    os.environ,
    PYTHONPATH=str(ROOT / "src") + os.pathsep + os.getenv("PYTHONPATH", ""),
    OPENAI_API_KEY=SECRET,
)


def launch(*args):
    return subprocess.Popen(CMD + list(map(str, args)), env=ENV, stdout=subprocess.PIPE, text=True)


def test_catalog_and_probes():
    for flag, key in [("--list-tasks-json", "environments"), ("--probe-backends-json", "backends")]:
        text = subprocess.check_output(
            CMD + [flag, "--env", "mujoco_stub"], env=ENV, text=True, timeout=8
        )
        assert SECRET not in text
        data = json.loads(text)
        assert data["schema_version"] == 1 and data["harness_version"] == "0.6.1"
        if key == "backends":
            assert len(data[key]) == 6
        else:
            assert data[key][0]["suites"][0]["tasks"][0]["num_init_states"] == 1


def batch(tmp_path, n=2):
    jobs = tmp_path / "jobs.json"
    jobs.write_text(
        json.dumps(
            dict(
                output_dir=str(tmp_path / "batch"),
                num_workers=2,
                model="scripted",
                base_url="http://localhost/?token=" + SECRET,
                jobs=[
                    dict(
                        env="mujoco_stub",
                        benchmark="suite" + str(i % 2),
                        task_id=0,
                        seed=i,
                        skills_enabled=i % 2 == 0,
                    )
                    for i in range(n)
                ],
            )
        )
    )
    return jobs, tmp_path / "progress.jsonl"


def test_progress(tmp_path):
    jobs, progress = batch(tmp_path, 3)
    text = subprocess.check_output(
        CMD + ["--jobs-file", str(jobs), "--progress-file", str(progress), "--progress-jsonl"],
        text=True,
        env=ENV,
        timeout=55,
    )
    assert text == progress.read_text()
    rows = [json.loads(s) for s in text.splitlines()]
    assert rows[0]["event"] == "batch_started" and rows[-1]["event"] == "batch_finished"
    assert len({r["job_id"] for r in rows if r["event"] == "job_finished"}) == 3
    for r in rows:
        if r["event"] == "job_finished":
            assert r["metrics"]["objective_success"] and r["metrics"]["decision_metrics"]
            manifest = json.loads((Path(r["bundle_path"]) / "manifest.json").read_text())
            assert manifest["skills_enabled"] == r["job_id"].startswith("suite0")
    assert {r["worker_rank"] for r in rows if r["event"] == "job_started"} == {0, 1}
    assert any(r["event"] == "job_progress" and r["tool_calls"] > 0 for r in rows)
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".jsonl", ".md") and path != jobs:
            assert SECRET not in path.read_text()


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal handling")
def test_cancel(tmp_path):
    jobs, progress = batch(tmp_path, 12)
    p = launch("--jobs-file", jobs, "--progress-file", progress)
    try:
        end = time.monotonic() + 25
        while not progress.exists() or "job_started" not in progress.read_text():
            assert time.monotonic() < end and p.poll() is None
            time.sleep(0.03)
        children = subprocess.check_output(["ps", "-axo", "pid=,ppid="], text=True)
        ids = [
            int(line.split()[0]) for line in children.splitlines() if int(line.split()[1]) == p.pid
        ]
        assert ids
        p.send_signal(signal.SIGTERM)
        assert p.wait(10) != 0
        assert json.loads(progress.read_text().splitlines()[-1])["event"] == "batch_cancelled"
        for child in ids:
            for _ in range(30):
                try:
                    os.kill(child, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                pytest.fail(f"orphan {child}")
    finally:
        if p.poll() is None:
            p.kill()


def test_live(tmp_path):
    p = launch(
        "--live-debug-ipc", "--ipc-port", "127.0.0.1:0", "--output-dir", tmp_path, "--no-skills"
    )
    try:
        line = p.stdout.readline()
        assert line.startswith("HARNESS_RUA_LIVE_IPC_READY ")
        ready = json.loads(line.split(" ", 1)[1])
        url = "http://127.0.0.1:" + str(ready["port"]) + "/"

        def request(path, body=None):
            with urllib.request.urlopen(
                url + path, data=json.dumps(body).encode() if body is not None else None, timeout=15
            ) as r:
                return json.load(r)

        def control(action):
            return request("control", {"action": action})

        assert request("manifest")["skills_enabled"] is False
        assert control("pause")["gate_state"] == "paused"
        assert request("snapshot")["state_id"] == "AGENT"
        assert control("step_tool")["breakpoint"] == "tool"
        frame = request("camera/agentview")
        depth = zlib.decompress(base64.b64decode(frame["depth_mm_zlib_base64"]))
        assert len(depth) == frame["width"] * frame["height"] * 2
        assert (
            base64.b64decode(frame["rgb_jpeg_base64"]).startswith(b"\xff\xd8") and frame["overlays"]
        )
        call = dict(name="exec_gripper", arguments=dict(arm_id="arm_0", action="open"))
        from urllib.error import HTTPError

        for bypass in [True, False]:
            with pytest.raises(HTTPError, match="400"):
                request("invoke", dict(call, bypass_state_guard=bypass))
        assert request("invoke", dict(name="check_attachment", arguments={}))["status"] == "success"
        assert control("step_state")["state_id"] == "AGENT"
        assert control("estop")["gate_state"] == "estop"
        assert control("clear_estop")["gate_state"] == "paused"
        assert control("reset")["episode_uid"] != ready["episode_uid"]
        assert request("snapshot")["state_id"] == "AGENT"
        assert control("shutdown")["ok"]
        assert p.wait(10) == 0
    finally:
        if p.poll() is None:
            p.kill()


@pytest.mark.parametrize("gt", [True, False])
@pytest.mark.parametrize(
    "idx,dx,dz,angle,stall,ok",
    [
        (2, 0.005, 0.010, 1, True, True),
        (1, 0, 0.010, 1, True, False),
        (2, 0.03, 0.01, 1, True, False),
        (2, 0.01, 0.026, 1, True, False),
        (2, 0, -0.01, 1, True, False),
        (2, 0, 0.01, 8, True, False),
        (2, 0, 0.01, 0, False, False),
    ],
)
def test_settlement(tmp_path, gt, idx, dx, dz, angle, stall, ok):
    e, log = setup_engine(tmp_path, [])
    try:
        c = e.core
        c.world.objects["item"].status = "held"
        c.world.objects["item"].gt_entity_id = "payload"
        c.world.objects["dest"] = tracked("dest", (0.2, 0.1, 0.05))
        pid = c.plan_motion("arm_0", "dest", "place")["plan_id"]
        poses = c.world.cached_plans[pid]
        assert len(poses) == 3
        if gt:
            c.gt = SimpleNamespace()
            c.plan_meta[pid]["support_owner"] = "support"
        support = [True]
        c.adapter.vertical_support = lambda a, b: support[0] and (a, b) == ("payload", "support")
        c.adapter.vertical_stall = stall
        c.adapter.motion_target = dict(
            waypoint_index=idx, target_world=poses[idx].model_dump(mode="json")
        )
        result = ExecutionResult(
            status=ExecStatus.TIMEOUT,
            final_tcp_world=Pose3D(xyz=np.add(poses[-1].xyz, [dx, 0, dz])),
            orientation_error_deg=angle,
        )
        c.adapter.follow_waypoints = lambda *args: result
        if ok:
            assert c.exec_motion("arm_0", pid)["settled_on_support"]
            if gt:
                support[0] = False
                with pytest.raises(ToolError):
                    c.exec_motion("arm_0", pid)
        else:
            with pytest.raises(ToolError):
                c.exec_motion("arm_0", pid)
    finally:
        log.close()


def test_clearance_and_relay(tmp_path):
    e, log = setup_engine(tmp_path, [])
    try:
        c = e.core
        c.gt = SimpleNamespace()
        c.adapter.profile = EmbodimentProfile.from_yaml(
            Path(__file__).parents[1] / "configs/embodiments/franka_panda_osc.yaml"
        )
        held = c.world.objects["item"]
        held.gt_entity_id = "item"

        def pose(x, y, z):
            return Pose3D(xyz=(x, y, z), frame_id="arm_base")

        obstacle = dict(
            entity_id="fixture", pose_world=Pose3D(xyz=(0.72, 0, 0.38)), size_xyz=(0.03, 0.03, 0.08)
        )
        c.adapter.list_gt_entities = lambda: [obstacle]
        poses = [pose(0.72, -0.2, 0.35), pose(0.72, 0.2, 0.35), pose(0.72, 0.2, 0.1)]
        result = corridor(c, held, poses, poses[0])
        assert result[0].xyz[2] >= 0.505 - 1e-8
        obstacle.update(pose_world=Pose3D(xyz=(0.72, 0, 0.7)))
        result = corridor(c, held, poses, poses[0])
        assert len(result) > 3 and all(c.adapter.profile.contains(p, c.tm) for p in result)
        obstacle.update(size_xyz=(2, 2, 0.2))
        with pytest.raises(ToolError):
            corridor(c, held, poses, poses[0])
    finally:
        log.close()


def test_settlement_release_sequence(tmp_path):
    e, log = setup_engine(tmp_path, [])
    try:
        c = e.core
        item = c.world.objects["item"]
        item.status = "held"
        item.gt_entity_id = "payload"
        c.world.objects["dest"] = tracked("dest", (0.2, 0.1, 0.05))
        e.plan_id = c.plan_motion("arm_0", "dest", "place")["plan_id"]
        poses = c.world.cached_plans[e.plan_id]

        c.gt = SimpleNamespace(live=lambda obj: dict(pose_world=obj.pose_world))
        c.plan_meta[e.plan_id]["support_owner"] = "surface"
        a = c.adapter
        a.staged_release = True
        a.vertical_support = lambda item, owner: owner == "surface"
        a.vertical_stall = True
        a.motion_target = dict(waypoint_index=2, target_world=poses[-1].model_dump(mode="json"))
        a.width = 0.02
        contacts = iter([{"finger"}, set()])
        a.release_contacts = lambda _: next(contacts)
        a.contact_side = lambda *args: 1
        follow = a.follow_waypoints

        def execute(arm_id, waypoints, token, **options):
            if waypoints is poses:
                a.pose = Pose3D(xyz=np.add(poses[-1].xyz, [0, 0, 0.009]))
                return ExecutionResult(
                    status=ExecStatus.COLLISION, final_tcp_world=a.pose, orientation_error_deg=0.5
                )
            return follow(arm_id, waypoints, token)

        a.follow_waypoints = execute
        from harness_rua.core.release import release

        assert c.exec_motion("arm_0", e.plan_id)["settled_on_support"]
        release(c, "arm_0", "item", e.plan_id)
        assert item.status == "released"
        assert [t[0] for t in a.trace] == ["gripper", "motion", "motion", "motion"]
        assert a.trace[0][1] == 1
        delta = np.subtract(a.trace[2][1].xyz, a.trace[1][1].xyz)
        assert np.linalg.norm(delta) == pytest.approx(0.010)
        assert a.pose.xyz[2] >= c._safe_height()
    finally:
        log.close()


def test_obs_high_obstacle(tmp_path):
    e, log = setup_engine(tmp_path, [])
    try:
        c = e.core
        poses = [
            Pose3D(xyz=xyz, frame_id="arm_base")
            for xyz in [(0.0, -0.18, 0.25), (0.0, 0.18, 0.25), (0.0, 0.18, 0.1)]
        ]
        c.tm.depth_points = lambda frame: np.array([[0, 0, 0.30]] * 100 + [[0, -0.18, 0.65]] * 100)
        result = corridor(c, c.world.objects["item"], poses, poses[0])
        assert result[0].xyz[2] == pytest.approx(max(c.adapter.profile.default_z_safe, 0.385))
    finally:
        log.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_stop_cli_session():
    from harness_rua.runner.parallel_runner import terminate_tree

    script = """import sys, subprocess
p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
print(p.pid, flush=True)
p.wait()
"""
    with subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE) as worker:
        cli = int(worker.stdout.readline())
        try:
            terminate_tree(worker.pid)
            worker.wait(timeout=5)
            with pytest.raises(ProcessLookupError):
                os.kill(cli, 0)
        finally:
            if worker.poll() is None:
                os.killpg(cli, signal.SIGKILL)
