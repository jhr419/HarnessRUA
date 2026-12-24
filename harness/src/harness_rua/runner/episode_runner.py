import json
import shutil
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from harness_rua.core.event_log import EpisodeEndEvent, EpisodeStartEvent, EventLogger
from harness_rua.llm.client import is_infrastructure_error
from harness_rua.llm.redaction import redact
from harness_rua.platform_setup import configure_mujoco_platform
from harness_rua.runner import decision_audit
from harness_rua.runner.budget import EpisodeBudgetExceeded
from harness_rua.runner.evidence import Evidence, prune_video, worker_stderr
from harness_rua.settings import setting


@contextmanager
def _cleanup(summary, stage, field=None):
    try:
        yield
    except Exception as exc:
        detail = redact(f"{type(exc).__name__}: {exc}")
        summary.setdefault("cleanup_error", []).append(f"{stage}: {detail}")
        if field:
            summary[field] = detail


def trajectory_path(job_cfg):
    return Path(job_cfg["output_dir"]) / "trajectories" / f"{job_cfg['job_id']}.jsonl"


def run_single_episode(job_cfg: dict) -> dict:
    from harness_rua.llm.spec import resolve_job_spec
    from harness_rua.runner.budget import episode_deadline, episode_working_directory

    resolve_job_spec(job_cfg)
    job_cfg = dict(
        job_cfg,
        timeout_s=job_cfg.get("timeout_s") if job_cfg.get("timeout_s") is not None else (300.0),
    )
    job_cfg = dict(job_cfg, output_dir=str(Path(job_cfg["output_dir"]).resolve()))
    runtime_dir = Path(job_cfg["output_dir"]) / "runtime" / job_cfg["job_id"]
    with episode_deadline(job_cfg.get("timeout_s", 300)):
        with episode_working_directory(runtime_dir):
            return _run_single_episode(job_cfg)


def _run_single_episode(job_cfg: dict, live=None) -> dict:
    """All simulator, model, and logger state belongs to this episode only."""
    mode = job_cfg.get("perception_mode", setting("PERCEPTION_MODE", "gt"))
    if mode not in ("gt", "obs"):
        raise ValueError("Unknown perception mode")
    job_cfg = dict(job_cfg, perception_mode=mode)
    start = time.monotonic()
    from harness_rua.llm.spec import resolve_job_spec

    spec = resolve_job_spec(job_cfg)
    job_cfg = dict(
        job_cfg, llm_backend=spec.backend, model=spec.model, reasoning_effort=spec.reasoning_effort
    )
    configure_mujoco_platform(job_cfg.get("worker_rank", 0), job_cfg.get("num_gpus"))
    path = trajectory_path(job_cfg)
    if path.exists():
        # Mirror the output-root layout so archived SFT image_refs remain resolvable.
        archive = path.parent / "attempts" / f"{path.stem}.{time.time_ns()}"
        (archive / "trajectories").mkdir(parents=True)
        frames = path.parent.parent / "sft_frames" / path.stem
        if frames.exists():
            (archive / "sft_frames").mkdir()
            shutil.move(str(frames), archive / "sft_frames" / path.stem)
        path.rename(archive / "trajectories" / path.name)
    from harness_rua.runner.bundle import EpisodeBundle

    bundle = EpisodeBundle(job_cfg["output_dir"], job_cfg)
    with worker_stderr(bundle.root):
        return _record(job_cfg, live, mode, start, spec, path, bundle)


def _record(job_cfg, live, mode, start, spec, path, bundle):
    from harness_rua.core.visual_marks import VisualMarks
    from harness_rua.runner.video import MultiCameraVideoRecorder

    policy = job_cfg.get("video_policy") or ("all" if job_cfg.get("save_video", True) else "none")
    if policy not in ("all", "failures_or_recovery", "none"):
        raise ValueError("Invalid video_policy")
    continuous_video = policy != "none"
    media = Path(job_cfg["output_dir"]) / "media" / job_cfg["job_id"]
    bundle.manifest.update(
        video_policy=policy,
        video_pruned_by_policy=False,
        worker_stderr="worker_stderr.log",
        checkpoints="checkpoints",
        live_state="live_state.json",
        live_preview="live_preview.jpg",
    )
    if not continuous_video:
        bundle.manifest.update(video=None, frames=None)
    video = evidence = physics_stream = final_sim_time = None
    origin = 0.0

    def clock():
        if not video:
            return dict(
                wall_clock_elapsed_s=0, sim_time_s=0, video_frame_idx=0 if continuous_video else -1
            )
        sim = (
            final_sim_time
            if final_sim_time is not None
            else adapter.get_arm_state().tcp_pose_world.timestamp - origin
        )
        return dict(**video.clock(), sim_time_s=max(0, sim))

    engine = None

    def journal(event, **values):
        if job_cfg.get("_journal"):
            with open(job_cfg["_journal"], "a", encoding="utf8") as stream:
                print(
                    json.dumps(
                        redact(
                            dict(
                                event=event,
                                job_id=job_cfg["job_id"],
                                episode_uid=bundle.manifest["episode_uid"],
                                **values,
                            )
                        )
                    ),
                    file=stream,
                    flush=True,
                )

    def on_event(data):
        if engine and data["type"] in {
            "StateEnterEvent",
            "LLMCallEvent",
            "ExceptionEscalationEvent",
            "ToolEvent",
        }:
            journal(
                "job_progress",
                state_id=data.get("state_id", engine.dispatcher.state_id),
                event_type=data["type"],
                worker_rank=job_cfg.get("worker_rank", 0),
                step_index=engine.step_index,
                total_steps=len(engine.world.task_plan),
                llm_calls=client.calls,
                tool_calls=engine.dispatcher.total_calls,
                recovery_triggers=engine.recovery_triggers,
                wall_clock_s=time.monotonic() - start,
                sim_time_s=data["sim_time_s"],
            )

        if evidence and engine:
            evidence.event(data, engine)

    logger = EventLogger(path, clock_fn=clock, bundle_root=bundle.root, on_event=on_event)
    safe_config = {
        k: v
        for k, v in job_cfg.items()
        if k not in {"_journal", "base_url", "llm_cli_cmd", "llm_cli_extra_args"}
        and not any(word in k.lower() for word in ("key", "token", "password", "secret", "auth"))
    }
    logger.append(EpisodeStartEvent(job_id=job_cfg["job_id"], config=safe_config))
    adapter, video, client = None, None, None
    summary = {
        "job_id": job_cfg["job_id"],
        "perception_mode": mode,
        "episode_uid": bundle.manifest["episode_uid"],
        "llm_backend": spec.backend,
        "model": spec.model or "default",
        "reasoning_effort": spec.reasoning_effort,
        "bundle_path": str(bundle.root),
        "task_id": job_cfg.get("task_id", 0),
        "episode_idx": job_cfg.get("episode_idx", 0),
        "seed": job_cfg.get("seed", 0),
        "benchmark": job_cfg.get("benchmark", "mujoco_stub"),
        "physical_success": False,
        "semantic_review": None,
        "harness_done": False,
        "objective_success": False,
        "llm_calls": 0,
        "tool_calls": 0,
        "recovery_triggers": 0,
        "recovery_successes": 0,
        "infra_crash": False,
        "budget_exhausted": False,
    }
    try:
        from harness_rua.core.engine import HarnessEngine
        from harness_rua.core.transform import TransformManager
        from harness_rua.core.world_state import WorldState
        from harness_rua.llm.client import create_llm_client
        from harness_rua.tools.tier1_core import ColorHeuristicDetector, VLMDetector

        env_name = job_cfg.get("env", "mujoco_stub")
        if env_name == "mujoco_stub":
            from harness_rua.adapters.mujoco_stub import NativeMuJoCoPickPlaceAdapter

            adapter = NativeMuJoCoPickPlaceAdapter(
                job_cfg.get("worker_rank", 0), job_cfg.get("num_gpus")
            )
        elif env_name == "libero":
            from harness_rua.adapters.libero_adapter import LiberoEnvAdapter

            adapter = LiberoEnvAdapter(
                benchmark_name=job_cfg.get("benchmark", "libero_spatial"),
                task_id=job_cfg.get("task_id", 0),
                episode_idx=job_cfg.get("episode_idx", 0),
                worker_rank=job_cfg.get("worker_rank", 0),
                num_gpus=job_cfg.get("num_gpus"),
                suite_module=job_cfg.get("suite_module"),
                horizon=job_cfg.get("horizon", 3000),
            )
        else:
            raise ValueError(f"Unknown environment {env_name}")

        skills = job_cfg.get("skills_enabled", setting("SKILLS", "1") != "0")
        reasoning = job_cfg.get("reasoning_skills_enabled", setting("REASONING_SKILLS", "0") == "1")
        autonomous = job_cfg.get(
            "autonomous_tools_enabled", setting("AUTONOMOUS_TOOLS", "0") == "1"
        )
        summary["autonomous_tools_enabled"] = autonomous
        summary["reasoning_skills_enabled"] = reasoning
        journal(
            "job_started",
            bundle_path=str(bundle.root),
            worker_rank=job_cfg.get("worker_rank", 0),
            instruction=adapter.instruction,
            llm_backend=spec.backend,
            model=spec.model,
            reasoning_effort=spec.reasoning_effort,
            perception_mode=mode,
        )
        bundle.manifest.update(
            skills_enabled=skills,
            reasoning_skills_enabled=reasoning,
            autonomous_tools_enabled=autonomous,
            reasoning_summary=setting("REASONING_SUMMARY", "auto")
            if spec.backend == "codex-cli"
            else None,
            foresight=job_cfg.get("foresight", True),
            dynamic_review=job_cfg.get("dynamic_review", True) and spec.backend != "scripted",
            instruction=adapter.instruction,
            embodiment=adapter.profile.model_dump(mode="json"),
            cameras=list(adapter.profile.camera_ids),
            tools_schema=[],
        )
        bundle.save()
        if hasattr(adapter, "initialize"):
            adapter.initialize(job_cfg)
        adapter.perception_mode = mode
        initial = adapter.reset(seed=job_cfg.get("seed", 0))
        origin = adapter.get_arm_state().tcp_pose_world.timestamp
        video = MultiCameraVideoRecorder(
            bundle.root / "video.mp4",
            adapter.profile.camera_ids,
            width=adapter.width,
            height=adapter.height,
            encode=continuous_video,
            frame_manifest_path=bundle.root / "frames.jsonl",
            fps=adapter.env.env.control_freq if env_name == "libero" else 20,
            identity={k: bundle.manifest[k] for k in ("episode_uid", "job_id", "instruction")},
        )
        evidence = Evidence(video, adapter, origin, initial)
        if continuous_video:
            media.mkdir(parents=True, exist_ok=True)
            for legacy, target in [
                (media / "continuous.mp4", bundle.root / "video.mp4"),
                (media / "continuous.frames.jsonl", bundle.root / "frames.jsonl"),
            ]:
                if legacy.is_symlink() or legacy.exists():
                    legacy.unlink()
                legacy.symlink_to(target)

        if env_name == "libero" and mode == "gt":
            physics_stream = (bundle.root / "physics.jsonl").open("w", encoding="utf-8")
            adapter.recording_origin = origin
            adapter.physics_stream = physics_stream
            bundle.manifest["physics"] = "physics.jsonl"
            bundle.save()
        mock = spec.backend == "scripted"
        client = create_llm_client(job_cfg, logger=logger, start_monotonic=start)
        detector = ColorHeuristicDetector() if mock else VLMDetector(client)
        world = WorldState(instruction=adapter.instruction)
        remaining = job_cfg.get("timeout_s", 300) - (time.monotonic() - start)
        if remaining <= 0:
            raise EpisodeBudgetExceeded()
        engine = HarnessEngine(
            adapter,
            TransformManager(),
            world,
            logger,
            client,
            detector,
            max_turns=job_cfg.get("max_turns", 40),
            timeout_s=remaining,
            reasoning_skills_enabled=reasoning,
            autonomous_tools_enabled=autonomous,
            experiment=job_cfg.get("experiment"),
        )
        evidence.visual = VisualMarks(engine)
        bundle.manifest.update(
            tools_schema=engine.schemas(),
            experiment=engine.mode,
            completion="agent",
            evidence_index="evidence/index.jsonl",
        )
        bundle.save()
        if live:
            live.attach(engine, bundle)
        if hasattr(client, "cancel_token"):
            client.cancel_token = engine.token
        summary.update(engine.run())
        if live:
            live.gate("finished")
    except Exception as exc:
        traceback.print_exc()
        if isinstance(exc, EpisodeBudgetExceeded):
            summary.update(budget_exhausted=True, reason=str(exc))
        else:
            summary["error"] = type(exc).__name__ + ": " + str(exc)
        summary["infra_crash"] |= is_infrastructure_error(exc)
    finally:
        if adapter is not None:
            try:
                score_episode(adapter, summary, env_name)
            except Exception as exc:
                traceback.print_exc()
                summary["objective_error"] = str(exc)
        if physics_stream is not None:
            with _cleanup(summary, "physics_stream.close"):
                physics_stream.close()
        if client is not None:
            summary["llm_calls"] = client.calls
        events = logger.events
        llm_events = [e for e in events if e["type"] == "LLMCallEvent"]
        summary["prompt_tokens"] = sum(e["prompt_tokens"] for e in llm_events)
        summary["completion_tokens"] = sum(e["completion_tokens"] for e in llm_events)
        summary["collision_stall"] = any(
            e["type"] == "ToolEvent" and e["result"].get("error") in {"COLLISION", "STALL"}
            for e in events
        )
        # The external score never feeds back into the policy or the Harness verdict.
        comparable = (
            adapter is not None
            and not summary.get("objective_error")
            and not summary["infra_crash"]
        )
        summary["judge_disagreement"] = (
            (summary["harness_done"] != summary["objective_success"]) if comparable else None
        )
        summary["joint_result"] = joint_result(
            summary["harness_done"], summary["objective_success"], comparable
        )
        # Retain the historical, directional field for existing readers.
        summary["false_positive"] = (
            comparable and summary["harness_done"] and not summary["objective_success"]
        )
        if video is not None:
            with _cleanup(summary, "detach_observer"):
                adapter.set_frame_observer(None)
            terminal = (
                "SUCCESS" if summary["harness_done"] and not summary["infra_crash"] else "FAILED"
            )
            if summary["judge_disagreement"]:
                terminal = "HARNESS_ONLY" if summary["harness_done"] else "BENCHMARK_ONLY"
            if evidence:
                with _cleanup(summary, "evidence.refresh", "video_error"):
                    evidence.refresh()
            with _cleanup(summary, "video.close", "video_error"):
                video.close(terminal)
                if continuous_video:
                    summary["video"] = video.metadata
        if adapter is not None:
            with _cleanup(summary, "final_sim_time"):
                final_sim_time = (video.last_sim_time or 0.0) if video else 0.0
            with _cleanup(summary, "adapter.close", "close_error"):
                adapter.close()
        if client is not None and hasattr(client, "client"):
            with _cleanup(summary, "client.close", "client_close_error"):
                client.client.close()

        summary = redact(summary)
        summary["decision_metrics"] = {}
        with _cleanup(summary, "write_audit", "audit_error"):
            # The policy history omits ActionEvent receipts. Preserve them in the audit.
            summary["decision_metrics"] = decision_audit.write_audit(
                bundle.root, events=logger.timeline
            )
        with _cleanup(summary, "prune_video"):
            prune_video(bundle, media, policy, summary)
        summary["wall_clock_s"] = time.monotonic() - start
        try:
            with _cleanup(summary, "logger.append"):
                logger.append(
                    EpisodeEndEvent(
                        harness_done=summary["harness_done"],
                        objective_success=summary["objective_success"],
                        metrics=summary,
                        infra_crash=summary["infra_crash"],
                    )
                )
        finally:
            with _cleanup(summary, "logger.close"):
                logger.close()
        with _cleanup(summary, "bundle.finish"):
            bundle.finish(summary, logger.events)
    return summary


def joint_result(harness, objective, available=True):
    if not available or objective is None:
        return "UNAVAILABLE"
    if harness and objective:
        return "BOTH_SUCCESS"
    if harness:
        return "HARNESS_ONLY"
    if objective:
        return "BENCHMARK_ONLY"
    return "BOTH_FAILED"


def score_episode(adapter, summary, env_name):
    if env_name == "libero" and hasattr(adapter, "_step_count"):
        stamp = dict(
            control_step=adapter._step_count,
            sim_time_s=adapter.get_arm_state().tcp_pose_world.timestamp,
        )
        finish = summary.get("finish_observation") or {}
        aligned = all(finish.get(k) == v for k, v in stamp.items())
        summary.update(
            score_observation=dict(id=finish.get("id") if aligned else None, **stamp),
            finish_aligned=aligned if finish else None,
        )
    summary["objective_success"] = adapter.evaluate_objective_success()
