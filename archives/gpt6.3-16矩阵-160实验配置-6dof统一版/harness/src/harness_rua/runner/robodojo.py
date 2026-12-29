"""One official XPolicyLab launch and one independent evidence bundle per job."""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from harness_rua.adapters.robodojo_adapter import PROFILE, TOP_DOWN, RoboDojoAdapter
from harness_rua.core.engine import HarnessEngine
from harness_rua.core.event_log import EpisodeEndEvent, EpisodeStartEvent, EventLogger
from harness_rua.core.transform import TransformManager
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import ScriptedMockLLMClient, create_llm_client
from harness_rua.llm.redaction import redact
from harness_rua.runner.bundle import EpisodeBundle
from harness_rua.runner.episode_runner import trajectory_path
from harness_rua.runner.video import MultiCameraVideoRecorder


def debug_client(level, logger, *, macro_dof=4):
    rotation = TOP_DOWN if macro_dof == 6 else (0,)
    response = (
        dict(action="step", args=["right", "z", -1]),
        dict(action="pose", args=["left", -0.2, -0.15, 0.95, *TOP_DOWN]),
        dict(action="grasp_at", args=["right", 0.2, -0.15, 0.80, *rotation]),
        dict(
            action="pick_place_at",
            args=["left", -0.2, -0.15, 0.8, *rotation, -0.1, -0.2, 0.8, *rotation],
        ),
    )[level]
    return ScriptedMockLLMClient([response, dict(action="stop", args=[])], logger=logger)


def _start_video(adapter, root, job):
    """Capture only the RGB already fetched for each official control step."""
    height, width = adapter.rgb["head"].shape[:2]
    fps = float(adapter.env.obs_manager.collect_freq)
    video = MultiCameraVideoRecorder(
        root / "video.mp4",
        PROFILE.camera_ids,
        width=width,
        height=height,
        fps=fps,
        frame_manifest_path=root / "frames.jsonl",
        identity=dict(episode_uid=root.name, job_id=job["job_id"], instruction=adapter.instruction),
    )
    try:
        video.capture(adapter.rgb, 0.0)
        adapter.frame_observer = lambda views, step: video.capture(views, step / fps)
        media = Path(job["output_dir"]) / "media" / job["job_id"]
        media.mkdir(parents=True, exist_ok=True)
        for name, target in [
            ("continuous.mp4", "video.mp4"),
            ("continuous.frames.jsonl", "frames.jsonl"),
        ]:
            link = media / name
            if link.is_symlink():
                link.unlink()
            link.symlink_to(os.path.relpath(root / target, media))
    except Exception:
        video.close()
        raise
    return video


def _video_event(video, event):
    # DECIDE produces ActionEvents rather than the legacy FSM's ToolCallEvents.
    with video.lock:
        kind = event["type"]
        video.state_id = event.get("state_id") or video.state_id
        if kind == "LLMThinkingEvent":
            video.waiting = (
                event["purpose"] if event["stage"] in ("request_started", "reasoning_delta") else ""
            )
            video.stats.update(
                llm_calls=event["call_seq"],
                latest_thought={k: event[k] for k in ("stage", "text", "purpose", "call_seq")},
            )
        elif kind == "ActionEvent" and event["action"] == "command":
            video.active_tool = event["details"]["command"]
            video.stats["latest_harness_action"] = video.active_tool
        elif kind == "DecisionEvent":
            video.active_tool = ""
            video.stats["tool_calls"] += int(event["action"] not in ("stop", "invalid"))
            video.stats["latest_harness_action"] = event["action"]


def run_policy(task_env):
    """Called once inside the official evaluation client, after its own reset."""
    encoded = os.environ.pop("RUA_ROBODOJO_JOB", None)
    if not encoded:
        raise OSError("Unexpected second layout or missing HarnessRUA_ST job")
    job = json.loads(encoded)
    root = Path(job["bundle_path"])
    # Disallow silent replacement of this job if a simulator restarts a layout.
    (root / "policy.started").touch(exist_ok=False)
    logger = EventLogger(trajectory_path(job), bundle_root=root)
    start = time.monotonic()
    client = video = None
    info = {}
    try:
        adapter = RoboDojoAdapter(task_env, macro_dof=job.get("macro_dof", 4))
        adapter.reset()
        if not adapter.debug:
            info["native_dir"] = str(Path(task_env.save_dir).resolve())
            if int(task_env.env_seeds[0]) != 0:
                raise ValueError("Expected native layout 0")
            video = _start_video(adapter, root, job)
            logger.clock_fn = lambda: dict(**video.clock(), sim_time_s=video.last_sim_time)
            logger.on_event = lambda event: _video_event(video, event)
        info.update(instruction=adapter.instruction, debug=adapter.debug)
        logger.append(
            EpisodeStartEvent(
                job_id=job["job_id"],
                config={
                    k: job[k]
                    for k in (
                        "benchmark",
                        "task_id",
                        "seed",
                        "model",
                        "llm_backend",
                        "reasoning_effort",
                        "tool_level",
                        "scaffolding_level",
                        "max_turns",
                        "timeout_s",
                        "perception_mode",
                        "geometry_tool",
                        "macro_dof",
                    )
                    if k in job
                },
            )
        )
        if adapter.debug:
            if job["llm_backend"] != "scripted":
                raise ValueError("Debug transport requires the offline scripted backend")
            client = debug_client(job["tool_level"], logger, macro_dof=adapter.macro_dof)
        else:
            client = create_llm_client(job, logger=logger, start_monotonic=start)
        world = WorldState(instruction=adapter.instruction, active_camera="head")
        engine = HarnessEngine(
            adapter,
            TransformManager(),
            world,
            logger,
            client,
            None,
            tool_level=job["tool_level"],
            scaffolding_level=job["scaffolding_level"],
            max_turns=job["max_turns"],
            timeout_s=job["timeout_s"],
            geometry_tool=job.get("geometry_tool", "off"),
        )
        if hasattr(client, "cancel_token"):
            client.cancel_token = engine.token
        info.update(engine.run())
        if engine.core.gate.uncertain:
            raise RuntimeError("Controller command outcome unknown")
        info["control_steps"] = adapter._step_count
        info["policy_wall_clock_s"] = time.monotonic() - start
        if video:
            adapter.frame_observer = None
            # The simulator publishes its verdict only after this callback returns.
            video.close("SIMULATOR_END" if adapter.episode_terminated else "POLICY_END")
            info["video"] = video.metadata
        # Return without assigning success. RoboDojo runs final_check after policy return.
        (root / "policy.json").write_text(json.dumps(redact(info), indent=2))
    except Exception as exc:
        # The native client scores ordinary uncaught exceptions as task failures.
        # Transport/adapter failures must exit via its infrastructure path.
        error = redact(f"{type(exc).__name__}: {exc}")
        (root / "policy_error.txt").write_text(error)
        raise OSError(error) from None
    finally:
        logger.close()
        if video and not video.closed:
            adapter.frame_observer = None
            video.close("INFRA_ERROR")
        if client is not None and hasattr(client, "close"):
            client.close()
        elif client is not None and hasattr(client, "client"):
            client.client.close()


def _native_result(folder, bundle):
    if folder.name != bundle.root.name:
        raise ValueError("Native result belongs to a different run")
    source = folder / "_result.json"
    result = json.loads(source.read_text())
    details = result["details"]
    if len(details) != 1 or details["0"]["layout_id"] != 0:
        raise ValueError("Expected exactly one native evaluation on layout 0")
    verdict = details["0"]
    if type(verdict["success"]) is not bool or not 0 <= verdict["score"] <= 1:
        raise ValueError("Invalid native score")
    shutil.copy2(source, bundle.root / "_result.json")
    videos = {}
    for name in PROFILE.camera_ids:
        (video,) = folder.glob(f"*_cam_{name}_*.mp4")
        if video.stat().st_size == 0:
            raise ValueError(f"Empty video for {name}")
        shutil.copy2(video, bundle.root / video.name)
        videos[name] = video.name
    bundle.manifest.update(native_result="_result.json", videos=videos)
    return dict(
        objective_success=verdict["success"],
        native_score=verdict["score"],
        native_score_percent=result["score"],
        layout_id=0,
        videos=videos,
    )


def _launch(job, bundle):
    from harness_rua.runner.parallel_runner import terminate_tree

    sim = Path(os.environ["ROBODOJO_ROOT"]).resolve()
    slot = sim / "XPolicyLab/policy/HarnessRUA_ST/eval.sh"
    if not slot.is_file():
        raise FileNotFoundError(f"Link the HarnessRUA_ST slot at {slot.parent}")
    gpu = (
        str(job["worker_rank"] % job["num_gpus"])
        if job.get("num_gpus")
        else (os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    )
    cell = f"S{job['scaffolding_level']}_T{job['tool_level']}"
    argv = [
        "bash",
        str(slot),
        "RoboDojo",
        job["task_id"],
        cell,
        "arx_x5",
        "joint",
        str(job["seed"]),
        gpu,
        gpu,
        "native",
        "native",
    ]
    env = dict(
        os.environ,
        ROBODOJO_ROOT=str(sim),
        ROBODOJO_RUN_ID=bundle.root.name,
        RUA_ROBODOJO_JOB=json.dumps(dict(job, bundle_path=str(bundle.root))),
    )
    with (
        (bundle.root / "worker_stdout.log").open("w") as out,
        (bundle.root / "worker_stderr.log").open("w") as err,
    ):
        proc = subprocess.Popen(argv, stdout=out, stderr=err, env=env, start_new_session=True)
        try:
            code = proc.wait(timeout=job["timeout_s"] + job["worker_grace_s"] - 5)
        finally:
            if proc.poll() is None:
                terminate_tree(proc.pid)
                proc.kill()
                proc.wait()
    # The official client can catch a policy exception and exit with status 0.
    # Preserve the underlying diagnostic even when no policy.json was produced.
    failure = bundle.root / "policy_error.txt"
    if failure.is_file():
        raise RuntimeError(failure.read_text())
    if code:
        raise RuntimeError(f"XPolicyLab exited {code}. See worker_stderr.log")
    info = json.loads((bundle.root / "policy.json").read_text())
    if not info["debug"]:
        info.update(_native_result(Path(info["native_dir"]), bundle))
    return info


def run_robodojo_episode(job):
    start = time.monotonic()
    path = trajectory_path(job)
    if path.exists():
        archive = path.parent / "attempts" / f"{path.stem}.{time.time_ns()}"
        for item in (path, path.parent.parent / "sft_frames" / path.stem):
            if item.exists():
                target = archive / item.parent.name / item.name
                target.parent.mkdir(parents=True, exist_ok=True)
                item.rename(target)
    bundle = EpisodeBundle(job["output_dir"], job)
    bundle.manifest.update(
        embodiment=PROFILE.embodiment_id,
        cameras=list(PROFILE.camera_ids),
        worker_stderr="worker_stderr.log",
        worker_stdout="worker_stdout.log",
        video=None,
        frames=None,
        video_policy="none" if os.environ.get("EVAL_ENV_TYPE") == "debug" else "all",
        video_pruned_by_policy=False,
    )
    bundle.save()
    summary = {
        k: job[k]
        for k in (
            "job_id",
            "benchmark",
            "task_id",
            "episode_idx",
            "seed",
            "perception_mode",
            "scaffolding_level",
            "tool_level",
            "llm_backend",
            "model",
            "reasoning_effort",
        )
    }
    if "geometry_tool" in job:
        summary["geometry_tool"] = job["geometry_tool"]
    if "macro_dof" in job:
        summary["macro_dof"] = job["macro_dof"]
    summary.update(
        bundle_path=str(bundle.root),
        episode_uid=bundle.root.name,
        engine_mode="decide",
        objective_success=False,
        harness_done=False,
        false_positive=False,
        infra_crash=False,
        debug=os.environ.get("EVAL_ENV_TYPE") == "debug",
    )
    try:
        summary.update(_launch(job, bundle))
    except Exception as exc:
        summary.update(infra_crash=True, error=redact(f"{type(exc).__name__}: {exc}"))
    metadata = bundle.root / "video.video.json"
    if metadata.is_file() and not summary["debug"]:
        summary["video"] = json.loads(metadata.read_text())
        bundle.manifest.update(
            video="video.mp4",
            frames="frames.jsonl",
            checkpoints="checkpoints",
            live_state="live_state.json",
            live_preview="live_preview.jpg",
        )
    summary["wall_clock_s"] = time.monotonic() - start
    bundle.manifest.update(instruction=summary.get("instruction"), debug=summary["debug"])
    events = EventLogger.read(path) if path.exists() else []
    calls = [e for e in events if e["type"] == "LLMCallEvent"]
    summary["llm_calls"] = len(calls)
    for field in ("prompt_tokens", "completion_tokens"):
        summary[field] = sum(e[field] for e in calls)
    # Append to both logs after the official client has committed its final judgement.
    video = summary.get("video", {})
    logger = EventLogger(
        path,
        clock_fn=lambda: {
            "wall_clock_elapsed_s": summary["wall_clock_s"],
            "sim_time_s": video.get("end_simulation_time", 0.0),
            "video_frame_idx": video.get("frames", 0) - 1,
        },
    )
    try:
        if not events:
            logger.append(EpisodeStartEvent(job_id=job["job_id"]))
        logger.append(
            EpisodeEndEvent(
                harness_done=summary["harness_done"],
                objective_success=summary["objective_success"],
                metrics=summary,
                infra_crash=summary["infra_crash"],
            )
        )
        with (bundle.root / "events.jsonl").open("a") as stream:
            for event in logger.events:
                print(json.dumps(event, ensure_ascii=False), file=stream)
    finally:
        logger.close()
    bundle.finish(summary, events)
    return summary
