import json

import numpy as np
import pytest

from harness_rua.adapters.agent import ScriptedAdapter
from harness_rua.core.catalog import Result
from harness_rua.core.engine import HarnessEngine
from harness_rua.core.event_log import EventLogger
from harness_rua.core.working_set import Store, compact, encode
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import ScriptedMockLLMClient
from harness_rua.runner.bundle import read_bundle, rebuild_request
from harness_rua.runner.episode_runner import joint_result


def decision(*calls, kind="call_tools", **fields):
    action = {"kind": kind}
    if calls:
        action["calls"] = list(calls)
    return dict(thought="Assess the latest evidence.", action=action, **fields)


def call(name, target=None, **args):
    if target:
        args["target"] = target
    return dict(name=name, arguments=args)


def finish(ref="current"):
    return decision(
        kind="finish",
        alternatives=["continue"],
        rejected_reasons=["already placed"],
        evidence_refs=[ref],
    )


def run(path, script, adapter=None, mode="M11"):
    path.mkdir(exist_ok=True)
    logger = EventLogger(path / "test.jsonl", bundle_root=path)
    llm = ScriptedMockLLMClient(script.copy(), logger)
    engine = HarnessEngine(
        adapter or ScriptedAdapter(),
        None,
        WorldState(instruction="open drawer and put item inside"),
        logger,
        llm,
        experiment=mode,
    )
    try:
        return engine, engine.run()
    finally:
        logger.close()


def test_destination_staging_and_bundle(tmp_path):
    adapter = ScriptedAdapter()
    adapter.images = [np.zeros((8, 8, 3), np.uint8)] * 2
    e, r = run(
        tmp_path,
        [
            decision(
                call("inspect_region_geometry", "drawer"),
                plan_notes=["stage", "store"],
                skill_refs=["absent"],
            ),
            decision(call("pick_place", "item", destination="counter")),
            decision(call("open", "drawer")),
            decision(call("pick_place", "item", destination="drawer")),
            finish(),
        ],
        adapter,
    )
    assert r["harness_done"] and e.world.scene["item"] == "drawer"
    assert e.world.plan_version == 1 and e.world.plan_notes == ["stage", "store"]
    assert [args["target"] for _, args in adapter.calls] == ["drawer", "item", "drawer", "item"]
    requests = [x["details"] for x in e.logger.events if x.get("action") == "request"]
    assert len(requests) == 5
    assert len({x["parts"][0] for x in requests}) == 1
    for req, msg in zip(requests, e.llm.messages):
        assert rebuild_request(tmp_path, req["parts"]) == msg
        assert sum(req["sizes"]["after"]) <= 19000
        assert str(msg).count("data:image") == 2


def test_replan_with_attachment(tmp_path):
    robot = {"held": "item"}
    a = ScriptedAdapter(
        [
            Result(status="success", model_view={}, measured={"robot": robot}),
            Result(
                status="failed",
                model_view={"contact": "edge"},
                measured={"phase": "release", "robot": robot},
            ),
        ]
    )
    e, r = run(
        tmp_path,
        [
            decision(call("pick", "item")),
            decision(call("place", "slot")),
            finish(),
            decision(call("place", "table")),
            finish(),
        ],
        a,
    )
    assert r["harness_done"] and r["turns"] == 5 and e.world.scene["item"] == "table"
    assert "still holding" in str(e.llm.messages[3])
    assert (
        e.world.failed_attempts[0]["phase"] == "release" and e.world.failed_attempts[0]["previous"]
    )


@pytest.mark.parametrize(
    "other",
    [call("pick", "x"), call("locate_entity", "x"), call("fake"), call("move", "a", xyz=[1])],
)
def test_batch(tmp_path, other):
    bad = decision(call("pick", "y"), other)
    e, r = run(tmp_path, [bad, bad, finish()])
    assert not e.adapter.calls and r["protocol_errors"] == 2 and r["turns"] == 2
    e, r = run(
        tmp_path / "fix", [bad, decision(call("pick_place", "x", destination="s")), finish()]
    )
    assert r["protocol_errors"] == 1 and r["harness_done"]


def test_versions(tmp_path):
    w = WorldState()
    s = Store(w, tmp_path)
    a, b, image, robot = [s.save("test", {}, [k]) for k in ("a", "b", "observation", "robot")]
    w.advance({"robot_changed": True, "view_changed": True})
    assert s.valid(a) and not s.valid(image) and not s.valid(robot)
    w.advance({"changed_entities": ["a"]})
    assert not s.valid(a) and s.valid(b) and s.valid(s.save("test", {}, ["a"]))
    q = decision(call("inspect_object_geometry", "a"))
    e, r = run(tmp_path / "refresh", [q, decision(call("open", "a")), finish("e2"), q, finish()])
    assert len(e.adapter.calls) == 3 and r["turns"] == 5 and r["harness_done"]


def test_read_budget(tmp_path):
    q = decision(call("locate_entity", "thing"))
    e, r = run(tmp_path, [q, q, decision(call("read_skill", skill="push-access")), q, finish()])
    assert len(e.adapter.calls) == 1 and r["protocol_errors"] == 1
    assert '"new_evidence":false' in str(e.llm.messages[2])
    assert "push-access" in str(e.llm.messages[3]) and e.reads == 3


def test_stall(tmp_path):
    m = decision(call("move", "back"))
    e, r = run(tmp_path, [m, m, decision(call("observe_from", "above")), m, m, finish()])
    assert r["reason"] == "SAFE_STOP" and '"change_strategy":true' in str(e.llm.messages[4])
    e, r = run(tmp_path / "clear", [m, m, m, decision(call("push", "obstruction")), m, finish()])
    assert r["harness_done"] and e.stalls == 1


def test_contact_partial(tmp_path):
    a = ScriptedAdapter(
        [Result(status="partial", model_view={"contact": "rim"}, measured={"deviation": 1})]
    )
    e, r = run(tmp_path, [decision(call("push", "blocker")), finish()], a)
    assert r["harness_done"] and "rim" in str(e.llm.messages[1])


def test_unknown(tmp_path):
    a = ScriptedAdapter([Result(status="unknown", model_view={})])
    e, r = run(tmp_path, [decision(call("push", "blocker"))] * 2, a)
    assert r["reason"] == "unknown" and len(a.calls) == 1


@pytest.mark.parametrize("mode,count", [("M00", 14), ("M10", 16), ("M01", 19), ("M11", 21)])
def test_modes_obs(tmp_path, mode, count):
    class Obs(ScriptedAdapter):
        @property
        def list_gt_entities(self):
            raise AssertionError

    e, r = run(tmp_path, [finish()], Obs(), mode)
    assert len(e.handlers) == count and r["harness_done"]
    assert bool(e.reading.entries) == (mode[1] == "1")
    assert ("inspect_region_geometry" in e.handlers) == (mode[2] == "1")
    assert len(e.reading.initial) <= 3


def test_compact():
    v = compact(
        {"sweeps": ["测" * 1000] * 20, "candidates": [{"conflict": "palm", "uncertainty": "blind"}]}
    )
    assert (
        len(encode(v)) <= 1500
        and v["truncated"]
        and v["conflict"] == "palm"
        and v["uncertainty"] == "blind"
    )


def test_legacy(tmp_path):
    for name, obj in [
        ("manifest.json", {"bundle_version": 1}),
        ("events.jsonl", {"type": "ToolEvent"}),
    ]:
        (tmp_path / name).write_text(json.dumps(obj))
    before = [p.stat().st_mtime_ns for p in tmp_path.iterdir()]
    assert read_bundle(tmp_path) == ({"bundle_version": 1}, [{"type": "ToolEvent"}])
    assert before == [p.stat().st_mtime_ns for p in tmp_path.iterdir()]
    assert [
        joint_result(a, b)
        for a, b in [(True, True), (True, False), (False, True), (False, False), (False, None)]
    ] == ["BOTH_SUCCESS", "HARNESS_ONLY", "BENCHMARK_ONLY", "BOTH_FAILED", "UNAVAILABLE"]


def test_native_transfer(tmp_path):
    from harness_rua.adapters.mujoco_stub import NativeMuJoCoPickPlaceAdapter
    from harness_rua.core.transform import TransformManager
    from harness_rua.tools.tier1_core import ColorHeuristicDetector

    a = NativeMuJoCoPickPlaceAdapter()
    log = EventLogger(tmp_path / "episode.jsonl")
    try:
        llm = ScriptedMockLLMClient(
            [decision(call("pick_place", "red cube", destination="green goal zone")), finish()]
        )
        e = HarnessEngine(
            a,
            TransformManager(),
            WorldState(instruction=a.instruction),
            log,
            llm,
            ColorHeuristicDetector(),
        )
        result = e.run()
        assert result["harness_done"], e.feedback
        assert a.evaluate_objective_success()
    finally:
        log.close()
        a.close()


def test_plan_inheritance_stale_refs_and_truncation(tmp_path):
    q = decision(call("inspect_object_geometry", "cup"), plan_notes=["move"])
    e, r = run(tmp_path, [q, q, decision(call("push", "cup")), finish("e2"), finish()])
    assert e.world.plan_version == 1 and r["turns"] == 5
    assert '"rejected":"missing or stale evidence"' in str(e.llm.messages[4])
    rows = [{"candidate_id": str(i)} for i in range(7)]
    assert compact({"candidates": rows}) == {"candidates": rows[:5], "truncated": True}


def test_read_batch_is_atomic_on_invalid_arguments(tmp_path):
    q = decision(call("locate_entity", "valid"), call("read_skill", skill=""))
    e, r = run(tmp_path, [q, finish()])
    assert r["protocol_errors"] == 1 and not e.adapter.calls and not e.total_calls


def test_context_trimming_and_frame_replacement(tmp_path):
    class Crop(ScriptedAdapter):
        def execute(self, name, args, ctx):
            if name == "inspect_view":
                ctx["images"].append(np.ones((12, 12, 3), np.uint8))
            return super().execute(name, args, ctx)

    a = Crop()
    a.images = [np.zeros((12, 12, 3), np.uint8)] * 2
    script = [
        decision(call("inspect_view", camera="agentview")),
        decision(call("check_attachment")),
    ]
    script.extend(decision(call("push", "object" + str(i))) for i in range(14))
    e, r = run(tmp_path, [*script, finish()], a)
    assert r["harness_done"]
    assert [str(m).count("data:image") for m in e.llm.messages[:3]] == [2, 1, 2]
    assert len(json.loads(e.llm.messages[-1][-1]["content"][0]["text"])["recent"]) == 5
    assert all(
        sum(ev["details"]["sizes"]["after"]) <= 19000
        for ev in e.logger.events
        if ev.get("action") == "request"
    )
