import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from harness_rua.core.event_log import EventLogger, StateEnterEvent
from harness_rua.core.types import Pose3D
from harness_rua.core.visual_marks import Projector, VisualMarks
from harness_rua.llm.cli_backends import CodexCLIClient
from harness_rua.runner.episode_runner import run_single_episode
from harness_rua.runner.evidence import prune_video, worker_stderr
from harness_rua.runner.system_api import prepare
from harness_rua.runner.video import MultiCameraVideoRecorder


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_hold_control_and_preview(tmp_path):
    cameras = ["fixed", "wrist"]
    views = {c: np.zeros((64, 64, 3), np.uint8) for c in cameras}
    video = MultiCameraVideoRecorder(
        tmp_path / "video.mp4",
        cameras,
        64,
        64,
        identity={"episode_uid": "uid", "job_id": "job", "instruction": "pick"},
    )
    log = EventLogger(tmp_path / "events.jsonl", clock_fn=video.clock)
    jpg = tmp_path / "live_preview.jpg"
    peek = tmp_path / ".peek_until"
    try:
        video.capture(views, 0)
        initial = jpg.stat().st_mtime_ns
        for i in range(2):
            time.sleep(0.3)
            log.append(StateEnterEvent(state_id="INIT"))
            assert initial == jpg.stat().st_mtime_ns
            peek.write_text(str(time.time() - 1))
        assert log.events[1]["video_frame_idx"] > log.events[0]["video_frame_idx"] > 0
        for i in range(1, 11):
            video.capture(views, i / 20)
        peek.write_text(str(time.time() + 1))
        time.sleep(0.5)
        assert jpg.stat().st_mtime_ns > initial
        state = json.loads((tmp_path / "live_state.json").read_text())
        assert state["sim_time_s"] == 0.5 and state["camera_ids"] == cameras
        assert (
            set(
                "episode_uid job_id instruction wall_clock_s video_frame_idx state_id phase active_tool llm_calls tool_calls recovery_triggers latest_thought latest_harness_action active_visual_marks camera_width camera_height header_height".split()
            )
            <= state.keys()
        )
        assert not list(tmp_path.glob("*.tmp"))
    finally:
        video.close("SUCCESS")
        log.close()
    frames = lines(video.frame_manifest_path)
    assert frames[0]["state_id"] == "INIT" and frames[0]["wall_clock_elapsed_s"] == 0
    assert sum(f["frame_kind"] == "control_step" for f in frames) == 11
    assert sum(f["frame_kind"] == "thinking_hold" for f in frames) >= 21
    assert {f["phase"] for f in frames} == {"thinking", "motion"}
    assert all(f["state_id"] == "SUCCESS" for f in frames[-10:])
    assert int(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                video.path,
            ]
        )
    ) == len(frames)


@pytest.mark.parametrize(
    "success,recovery,crash,keep",
    [
        (True, 0, False, False),
        (False, 0, False, True),
        (True, 1, False, True),
        (True, 0, True, True),
    ],
)
def test_retention(tmp_path, success, recovery, crash, keep):
    path = tmp_path / "video.mp4"
    path.touch()
    bundle = NS(root=tmp_path, manifest={})
    summary = dict(
        harness_done=True,
        objective_success=success,
        false_positive=not success,
        recovery_triggers=recovery,
        infra_crash=crash,
    )
    prune_video(bundle, tmp_path, "failures_or_recovery", summary)
    assert path.exists() == keep
    assert bool(bundle.manifest.get("video_pruned_by_policy")) != keep


@pytest.mark.parametrize("mode,policy", [("obs", "none"), ("gt", "failures_or_recovery")])
def test_bundle_marks_and_retention(tmp_path, mode, policy, monkeypatch):
    if policy == "none":
        monkeypatch.setattr("harness_rua.runner.video.shutil.which", lambda binary: None)
    job = dict(
        job_id="pick",
        output_dir=str(tmp_path),
        env="mujoco_stub",
        benchmark="mujoco_stub",
        task_id=0,
        model="scripted",
        perception_mode=mode,
        video_policy=policy,
    )
    with pytest.raises(ValueError, match="video_policy"):
        prepare(dict(jobs=[dict(job, video_policy="typo")]))
    summary = run_single_episode(job)
    root = Path(summary["bundle_path"])
    assert summary["objective_success"] and summary["harness_done"], summary
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["video_pruned_by_policy"] == (policy != "none")
    assert manifest["video"] is None and not (root / "video.mp4").exists()
    assert (root / "frames.jsonl").exists() == (policy != "none")
    assert (root / "checkpoints/999_END_SUCCESS.png").exists()
    assert list(root.glob("checkpoints/release_*PLACE_EXECUTE.png"))
    events = lines(root / "events.jsonl")
    marks = [
        m
        for row in events
        if row["type"] == "ToolEvent"
        for m in row["result"]["data"]["visual_marks"]
    ]
    for kind in ("target_lock", "dest_lock", "planned_path"):
        assert {m["camera_id"] for m in marks if m["kind"] == kind} == set(manifest["cameras"])
    assert any(m["polyline_1000"] for m in marks)
    for m in marks:
        for k in ("bbox_1000", "point_1000", "polyline_1000"):
            if m[k]:
                assert np.all((np.array(m[k]) >= 0) & (np.array(m[k]) <= 1000))


def test_focus_and_candidates():
    pose = Pose3D(xyz=(0, 0, 1))
    k = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    frame = Projector(k, np.eye(4), 100, 100)
    assert frame.point((0, 0, -1)) is None
    assert frame.box((0, 0, 1), (0.2, 0.2, 0.2)) == [389, 389, 611, 611]
    a = NS(
        camera_geometry=lambda c: (k, np.eye(4)),
        profile=NS(camera_ids=["a", "b"]),
        width=100,
        height=100,
    )
    core = NS(
        focus_candidates={
            name: dict(pose_world=pose, size_xyz=(0.2, 0.2, 0.2)) for name in ("one", "two")
        },
        focus_camera="b",
        focus_anchor=[12, 23],
    )
    visual = VisualMarks(NS(core=core, adapter=a, world=NS()))

    def call(purpose, **parsed):
        return visual.update(
            dict(type="LLMCallEvent", purpose=purpose, raw_response=dict(parsed=parsed))
        )

    candidates = call("select_gt_entity", entity_id="two")
    assert len(candidates) == 4 and all(m["selected"] == (m["label"] == "two") for m in candidates)
    assert call("verify_held", bbox_1000=[20, 30, 40, 50])[0]["point_1000"] == [12, 23]
    assert call("detect_target", bbox_1000=[20, 30, 40, 50])[0]["bbox_1000"] == [20, 30, 40, 50]


def test_stream_before_process_exit(tmp_path, monkeypatch):
    monkeypatch.setattr("harness_rua.llm.cli_backends._sandbox", lambda command, scratch: command)
    monkeypatch.setenv("HARNESS_RUA_REASONING_SUMMARY", "auto")
    path = tmp_path / "events.jsonl"
    binary = tmp_path / "stub"
    binary.write_text(f"""#!{sys.executable}
import sys,json,time
from pathlib import Path
sys.stdin.read()
print(json.dumps(dict(type="item.updated",item=dict(type="reasoning",text="Bearer sensitive-token",encrypted_content="never-log"))),flush=True)
for _ in range(200):
    if "reasoning_delta" in Path({str(path)!r}).read_text():break
    time.sleep(.01)
else:sys.exit(7)
Path("output.txt").write_text(json.dumps(dict(entity_id="two")))
""")
    binary.chmod(0o700)
    logger = EventLogger(path)
    try:
        client = CodexCLIClient(binary=str(binary), logger=logger, timeout=5)
        client.complete([dict(role="user", content="pick")], purpose="select_gt_entity")
    finally:
        logger.close()
    events = lines(path)
    assert [e["stage"] for e in events[:-1]] == [
        "request_started",
        "reasoning_delta",
        "decision_summary",
    ]
    assert {e["call_seq"] for e in events} == {1}
    assert "two" in events[-2]["text"]
    assert "sensitive-token" not in path.read_text() and "never-log" not in path.read_text()
    with worker_stderr(tmp_path):
        print("Bearer sensitive-token", file=sys.stderr)
        os.write(2, b"warning token=other-secret\n")
    text = (tmp_path / "worker_stderr.log").read_text()
    assert "sensitive-token" not in text and "other-secret" not in text and "warning" in text


def test_failed_tool_and_recovery_evidence(tmp_path, monkeypatch):
    from harness_rua.tools.tier1_core import CoreTools, ToolError

    def miss(*args, **kwargs):
        raise ToolError("EXC_NOT_FOUND", "simulated miss")

    monkeypatch.setattr(CoreTools, "perc_detect_target", miss)
    summary = run_single_episode(
        dict(
            job_id="failed",
            output_dir=str(tmp_path),
            model="scripted",
            perception_mode="obs",
            video_policy="failures_or_recovery",
            max_turns=2,
        )
    )
    root = Path(summary["bundle_path"])
    assert not summary["objective_success"] and (root / "video.mp4").is_file()
    assert (root / "checkpoints/999_END_FAILED.png").is_file()
    errors = [
        e
        for e in lines(root / "events.jsonl")
        if e["type"] == "ExceptionEscalationEvent"
        or (e["type"] == "ToolEvent" and not e["result"]["ok"])
    ]
    assert {e["type"] for e in errors} == {"ToolEvent", "ExceptionEscalationEvent"}
    for event in errors:
        assert len(list(root.glob(f"checkpoints/err_E{event['event_index']}_*.png"))) == 1


def test_api_public_decision_and_failure(tmp_path):
    from harness_rua.core.event_log import LLMCallEvent

    log = EventLogger(tmp_path / "api.jsonl")
    try:
        client = NS(calls=1, model="unit", reasoning_effort="medium")
        log.begin_request(client, "recovery")
        message = dict(content='{"transition":"FIND_OBJECT"}', reasoning_summary="recheck view")
        log.append(
            LLMCallEvent(purpose="recovery", raw_response=dict(choices=[dict(message=message)]))
        )
        client.calls += 1
        log.begin_request(client, "detect_target")
        log.append(
            LLMCallEvent(
                purpose="detect_target",
                raw_response=dict(error_type="Timeout", message="token=secretvalue"),
            )
        )
        failure = log.timeline[-2]
        assert failure["stage"] == "request_failed" and "secretvalue" not in log.path.read_text()
        assert (
            "recheck view" in log.timeline[1]["text"] and "FIND_OBJECT" in log.timeline[1]["text"]
        )
    finally:
        log.close()
