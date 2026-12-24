"""Offline semantic requests against LIBERO, never agent scores."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harness_rua.adapters.libero_adapter import LiberoEnvAdapter
from harness_rua.core.engine import HarnessEngine
from harness_rua.core.event_log import EpisodeEndEvent, EpisodeStartEvent, EventLogger
from harness_rua.core.transform import TransformManager
from harness_rua.core.visual_marks import VisualMarks
from harness_rua.core.world_state import WorldState
from harness_rua.runner.bundle import EpisodeBundle
from harness_rua.runner.evidence import Evidence
from harness_rua.runner.video import MultiCameraVideoRecorder

pytestmark = pytest.mark.skipif(
    os.getenv("HARNESS_RUA_RUN_LIBERO_TESTS") != "1", reason="native LIBERO required"
)
BOWL = "akita_black_bowl_1"
PLATE = "plate_1"
HANDLE = "wooden_cabinet_1_cabinet_middle"
KNOB = "flat_stove_1_button"
GOAL = "in front of flat_stove_1"
WINE = "wine_bottle_1"
RACK = "wine_rack_1"
CASES = [
    (
        9,
        label,
        [
            ("propose_candidates", WINE, dict(operation="pick", destination=RACK)),
            ("pick", WINE, dict(destination=RACK)),
        ],
    )
    for label in ("contact_predicted", "uncertain")
] + [
    (
        8,
        "combined",
        [
            ("locate_entity", BOWL),
            ("inspect_view", BOWL, dict(camera="agentview")),
            ("inspect_object_geometry", BOWL),
            ("inspect_region_geometry", PLATE),
            ("pick_place", BOWL, dict(destination=PLATE)),
        ],
    ),
    (8, "split", [("pick", BOWL), ("check_attachment", BOWL), ("place", PLATE)]),
    (0, "drawer", [("open", HANDLE), ("close", HANDLE)]),
    (0, "pull", [("pull", HANDLE)]),
    (7, "dial", [("turn", KNOB)]),
    (7, "press", [("press", KNOB)]),
    (
        5,
        "slide",
        [
            ("propose_candidates", PLATE, dict(operation="push", destination=GOAL)),
            (
                "check_action_feasibility",
                PLATE,
                dict(operation="push", destination=GOAL, strategy={"contact": "left"}),
            ),
            ("push", PLATE, dict(destination=GOAL)),
        ],
    ),
    (9, "view", [("move", "home"), ("observe_from", "wine_bottle_1"), ("move", "home")]),
]


@pytest.mark.parametrize("idx,label,actions", CASES, ids=[case[1] for case in CASES])
def test_real_tools(tmp_path, idx, label, actions, monkeypatch):
    root = Path(os.getenv("HARNESS_RUA_CAPABILITY_OUTPUT", tmp_path))
    job = dict(
        job_id=label,
        benchmark="libero_goal",
        task_id=idx,
        perception_mode="gt",
        llm_backend="none",
        model="none",
    )
    bundle = EpisodeBundle(root, job)
    path = bundle.root
    a = LiberoEnvAdapter(job["benchmark"], idx)
    a.initialize(job)
    video = logger = None
    rows = []
    try:
        initial = a.reset({"episode_idx": 0, "seed": 0})
        assert a._step_count == 10
        monkeypatch.setattr(a.env.env, "_check_success", lambda: pytest.fail("online scoring"))
        snap = a.observe()
        assert len(snap["frames"]) == 2 and all(
            f.rgb.shape == (512, 512, 3)
            and np.isfinite(f.depth_m).all()
            and f.depth_m.shape == (512, 512)
            for f in snap["frames"].values()
        )
        assert a._step_count == 10
        a.recording_origin = a.get_arm_state().tcp_pose_world.timestamp
        a.physics_stream = (path / "physics.jsonl").open("w")
        video = MultiCameraVideoRecorder(
            path / "video.mp4", a.profile.camera_ids, frame_manifest_path=path / "frames.jsonl"
        )
        ev = Evidence(video, a, a.recording_origin, initial)
        logger = EventLogger(
            path / "trajectory.jsonl",
            clock_fn=lambda: dict(
                **video.clock(),
                sim_time_s=a.get_arm_state().tcp_pose_world.timestamp - a.recording_origin,
            ),
            bundle_root=path,
        )
        logger.append(EpisodeStartEvent(job_id=label, config=job))
        engine = HarnessEngine(
            a,
            TransformManager(),
            WorldState(instruction=a.instruction),
            logger,
            SimpleNamespace(calls=0),
            experiment="M11",
        )
        ev.visual = VisualMarks(engine)
        logger.on_event = lambda data: ev.event(data, engine)
        bundle.manifest.update(
            instruction=a.instruction,
            cameras=list(a.profile.camera_ids),
            tools_schema=engine.schemas(),
            physics="physics.jsonl",
            capability=True,
        )
        assert len(engine.handlers) == 21

        def invoke(name, **args):
            engine.turn += 1
            engine.event("capability", name=name, arguments=args)
            before = a._step_count
            d, physical = engine.validate(
                dict(
                    thought="Offline capability request.",
                    action=dict(kind="call_tools", calls=[dict(name=name, arguments=args)]),
                    alternatives=["default"],
                    rejected_reasons=["check explicit selection"],
                    evidence_refs=["current"],
                )
            )
            out = engine.call(name, d.action.calls[0].arguments, origin="harness")
            assert physical or a._step_count == before
            rows.append(dict(name=name, args=args, steps=a._step_count - before, **out))
            (path / "requests.json").write_text(json.dumps(rows, indent=2))
            assert out["status"] not in ("unknown", "error", "cancelled"), out
            assert (
                len(
                    json.dumps(
                        out["model_view"], ensure_ascii=False, separators=(",", ":")
                    ).encode()
                )
                <= 1500
            )
            record = engine.store.load(out["audit_ref"])
            assert {"requested", "resolved", "measured"} <= record.keys()
            return out

        denied = invoke("pick", target=BOWL, strategy={"contact": "hook"})
        assert (
            denied["status"] == "failed" and "unmet" in denied["model_view"] and a._step_count == 10
        )
        if label == "uncertain":
            # Controlled evidence loss in the sweep only. Same native bodies, plan and physics.
            from harness_rua.tools import readonly

            evaluate = readonly.evaluate

            def partial(scene, plan, bounds):
                bodies = tuple(
                    b if b.ref == plan.target else b.model_copy(update=dict(kind="region"))
                    for b in scene.bodies
                )
                return evaluate(
                    scene.model_copy(
                        update=dict(bodies=bodies, unknown=("test: obstacle solids unavailable",))
                    ),
                    plan,
                    bounds,
                )

            monkeypatch.setattr(readonly, "evaluate", partial)
            bundle.manifest["evidence_mask"] = "obstacle solids unavailable in preflight"
        cid = None
        rows0 = []
        for name, target, *opts in actions:
            args = dict(target=target, **(opts[0] if opts else {}))
            if name == "pick" and cid:
                assert rows0[0]["verdict"] == label, rows0
                args["candidate_id"] = cid
            if name == "push":
                args["candidate_id"] = cid
            out = invoke(name, **args)
            if name == "push":
                assert engine.store.load(out["audit_ref"])["resolved"]["candidate_id"] == cid
                if not out["model_view"]["steps"]:
                    assert (
                        not rows0[0]["reachable"]
                        and out["model_view"]["error"] == "EXC_OUT_OF_WORKSPACE"
                    )
                stroke = invoke("push", target=target, strategy={"direction": "left"})
                assert (
                    stroke["model_view"]["steps"] > 0
                    and engine.store.load(stroke["audit_ref"])["resolved"]["direction"]
                    == "push_left"
                )

            if name in ("open", "pull", "turn", "press", "close", "pick", "pick_place", "place"):
                assert out["model_view"]["steps"] > 0 and "object_moved_mm" in out["model_view"]
            if name == "observe_from":
                assert out["model_view"]["view_changed"]
            if name == "propose_candidates":
                rows0 = out["model_view"]["candidates"]
                assert 0 < len(rows0) <= 5
                cid = rows0[0]["candidate_id"]
                assert (
                    invoke("inspect_candidate", candidate_id=cid)["model_view"]["candidate_id"]
                    == cid
                )
            if name == "inspect_object_geometry":
                assert invoke(name, **args)["model_view"]["cache_ref"] == out["audit_ref"]
            if name == "check_action_feasibility":
                assert out["model_view"]["candidates"]
                assert all(row["contact"] == "left" for row in out["model_view"]["candidates"])
        if label in ("contact_predicted", "uncertain"):
            assert engine.store.load(out["audit_ref"])["resolved"]["candidate_id"] == cid
            if a.held_ref():
                invoke("place", target=RACK)
        assert any(row["steps"] for row in rows) and a._step_count > 10
        assert (path / "physics.jsonl").stat().st_size > 0
        with monkeypatch.context() as m:
            m.setattr(a, "list_gt_entities", lambda: pytest.fail("OBS accessed GT"))
            a.initialize({"perception_mode": "obs"})
            assert not a.observe()["scene"]
        video.close("CAPABILITY")
        summary = dict(
            kind="capability",
            llm_calls=0,
            steps=a._step_count,
            requests=rows,
            video=video.metadata,
        )
        logger.append(
            EpisodeEndEvent(
                harness_done=False, objective_success=False, metrics=dict(kind="capability")
            )
        )
        bundle.finish(summary, logger.events)
        assert (path / "video.mp4").stat().st_size > 0 and (
            path / "frames.jsonl"
        ).stat().st_size > 0
    finally:
        if logger:
            logger.close()
        if video and not video.closed:
            video.close()
        if getattr(a, "physics_stream", None):
            a.physics_stream.close()
        a.close()


def test_native_budget_and_finish(tmp_path):
    from test_v06_agent import finish

    from harness_rua.runner.episode_runner import score_episode

    a = LiberoEnvAdapter("libero_goal", 9)
    a.initialize(dict(perception_mode="gt"))
    logger = EventLogger(tmp_path / "trace.jsonl", bundle_root=tmp_path)
    try:
        a.reset()
        home = a.get_arm_state().tcp_pose_world
        x, y, z = home.xyz
        high = home.model_copy(update=dict(xyz=(x, y, z + 0.22)))
        assert a.follow_waypoints("arm_0", [high]).success
        top = a.get_arm_state().tcp_pose_world
        low = top.model_copy(update=dict(xyz=(*top.xyz[:2], top.xyz[2] - 0.35)))
        result = a.follow_waypoints("arm_0", [low], speed_limit=0.2)
        assert result.success and result.substeps > 100, result

        def submit(*args, **kwargs):
            return finish()

        engine = HarnessEngine(
            a,
            TransformManager(),
            WorldState(instruction=a.instruction),
            logger,
            SimpleNamespace(complete=submit, calls=0),
            experiment="M11",
        )
        summary = engine.run()
        score_episode(a, summary, "libero")
        assert (
            summary["finish_aligned"]
            and summary["finish_observation"] == summary["score_observation"]
        )
        root = Path(os.getenv("HARNESS_RUA_CAPABILITY_OUTPUT", tmp_path))
        root.mkdir(exist_ok=True, parents=True)
        (root / "timing.json").write_text(
            json.dumps(dict(descent=result.model_dump(mode="json"), score=summary), default=str)
        )
    finally:
        a.close()
        logger.close()
