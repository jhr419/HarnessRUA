"""Offline protocol checks. Fixtures supply observations, never outcome predicates."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import pytest
from test_grasp_recovery import setup_engine
from test_readonly_geometry import scene
from test_v06_agent import Result, ScriptedAdapter, call, decision, finish, run

from harness_rua.runner.system_api import prepare
from harness_rua.tools.tier1_core import ToolError


@pytest.fixture
def engine(tmp_path):
    e, log = setup_engine(tmp_path, [])
    yield e
    log.close()


@pytest.mark.parametrize("skills,tools", list(product([False, True], repeat=2)))
def test_switches(tmp_path, skills, tools):
    e, r = run(tmp_path, [finish()], mode=f"M{int(skills)}{int(tools)}")
    prompt = e.llm.messages[0][0]["content"]
    assert ("read_skill(" in prompt) == skills and ("propose_candidates(" in prompt) == tools
    assert r["llm_calls"] == 1
    spec = dict(env="mujoco_stub", task_id=0, benchmark="stub")
    jobs = prepare(
        dict(
            autonomous_tools_enabled=tools,
            reasoning_skills_enabled=skills,
            jobs=[spec, dict(spec, task_id=1, autonomous_tools_enabled=not tools)],
        )
    )
    assert [(j["reasoning_skills_enabled"], j["autonomous_tools_enabled"]) for j in jobs] == [
        (skills, tools),
        (skills, not tools),
    ]
    with pytest.raises(ValueError):
        prepare(dict(autonomous_tools_enabled=1, jobs=[spec]))


@pytest.mark.parametrize(
    "field",
    [
        "xyz",
        "yaw",
        "force",
        "speed",
        "request_id",
        "side_effect",
        "actor",
        "worker",
        "version",
        "step",
        "joints",
        "gripper",
        "arm_id",
        "path",
        "pose",
        "observation_id",
    ],
)
def test_model_cannot_override_runtime_or_control(tmp_path, field):
    bad = decision(call("pick", "part", **{field: "forged"}))
    e, r = run(tmp_path, [bad, bad])
    assert r["protocol_errors"] == 2 and not e.adapter.calls
    assert field in str(e.llm.messages[1])


def test_episode_isolation(tmp_path):
    q = decision(call("locate_entity", "item"))

    def episode(i):
        e, r = run(tmp_path / str(i), [q, q, finish()])
        assert len(e.adapter.calls) == 1 and r["harness_done"]
        return {ev["call"]["request_id"] for ev in e.logger.events if ev["type"] == "ToolEvent"}

    with ThreadPoolExecutor(2) as pool:
        ids = list(pool.map(episode, range(2)))
    assert len(ids[0] | ids[1]) == 4


def test_disconnect(engine):
    def lost(*a):
        raise ConnectionError("interrupted")

    engine.handlers["pick"] = lost
    engine.llm.responses = [decision(call("pick", "item"))] * 2
    with pytest.raises(ConnectionError):
        engine.run()
    assert engine.llm.calls == 1 and engine.total_calls == 1


def test_forged(tmp_path):
    bad = decision(call("pick", "item", candidate_id="fake"))
    e, r = run(tmp_path, [bad, finish()])
    assert not e.adapter.calls and r["protocol_errors"] == 1


def test_shared_budget(tmp_path):
    batch = decision(*[call("inspect_object_geometry", str(i)) for i in range(4)])
    e, r = run(
        tmp_path,
        [batch, decision(call("read_skill", skill="open-and-store")), batch, batch, finish()],
    )
    assert len(e.adapter.calls) == 4 and e.reads == 3 and r["protocol_errors"] == 1
    assert "Read budget exhausted" in str(e.llm.messages[-1])


@pytest.mark.parametrize("blocked", [True, False])
def test_composition(tmp_path, blocked):
    script = [
        decision(call("open", "handle")),
        decision(call("pick_place", "item", destination="inside")),
    ]
    if blocked:
        script.insert(0, decision(call("pick_place", "item", destination="platform")))
    e, r = run(tmp_path, [*script, finish()])
    assert set(e.reading.entries["open-and-store"].metadata.children) == {
        "obstacle-relocation",
        "articulated-interaction",
        "constrained-placement",
    }
    assert r["harness_done"] and len(e.adapter.calls) == 2 + blocked
    assert e.world.scene["item"] == "inside"
    assert [v["skill"] for v in e.reading.initial].count("open-and-store") == 1


@pytest.mark.parametrize("blocked,changed", list(product([True, False], repeat=2)))
def test_selection_to_dispatch(tmp_path, blocked, changed):
    row = dict(
        candidate_id="p",
        verdict="contact_predicted" if blocked else "feasible",
        contact="right" if blocked else "left",
    )
    a = ScriptedAdapter([Result(status="success", model_view={"candidates": [row]})])
    q = decision(call("propose_candidates", "item", operation="push"))
    act = decision(
        call("push", "item", candidate_id="p"),
        alternatives=["direct"],
        rejected_reasons=["poor access"],
        evidence_refs=["e2"],
    )
    e, r = run(
        tmp_path, [q] + ([decision(call("move", "home"))] if changed else []) + [act, finish()], a
    )
    assert r["protocol_errors"] == int(changed)
    assert any(name == "push" and args["candidate_id"] == "p" for name, args in a.calls) == (
        not changed
    )
    assert e.store.load("e2")["model_view"]["candidates"] == [row]


def test_unknown_obs_never_promoted(tmp_path):
    a = ScriptedAdapter(
        [Result(status="partial", model_view=dict(verdict="uncertain", uncertainty="occluded"))]
    )
    a.list_gt_entities = lambda: pytest.fail("OBS accessed GT")
    e, r = run(
        tmp_path,
        [decision(call("check_action_feasibility", "item", operation="push")), finish()],
        a,
    )
    assert (
        "occluded" in str(e.llm.messages[1])
        and e.store.load("e2")["model_view"]["verdict"] == "uncertain"
    )
    assert len(a.calls) == 1


def test_starting_support_contact(engine, tmp_path):
    from test_readonly_geometry import api, candidates, check

    from harness_rua.tools.readonly import ReadOnlyTools

    s = scene()
    floor = s.bodies[-1]
    initial = floor.model_copy(
        update=dict(ref="origin", pose=floor.pose.model_copy(update=dict(xyz=(0.0, 0.0, -0.01))))
    )
    base = s.model_copy(update=dict(bodies=(*s.bodies, initial)))
    q = api(base, tmp_path)
    row = next(r for r in candidates(q) if check(q, r)["verdict"] == "feasible")
    lower = initial.model_copy(
        update=dict(pose=initial.pose.model_copy(update=dict(xyz=(0.0, 0.0, -0.004))))
    )
    q = api(s.model_copy(update=dict(bodies=(*s.bodies, lower))), tmp_path)
    assert check(q, candidates(q)[0])["verdict"] == "contact_predicted"
    with pytest.raises(ToolError):
        ReadOnlyTools(base, tmp_path).resolve(row["candidate_id"])


@pytest.mark.parametrize("kind", ["finish", "stop"])
def test_terminal_cannot_smuggle_action(tmp_path, kind):
    bad = decision(call("open", "handle"), kind=kind)
    e, r = run(tmp_path, [bad, bad])
    assert not e.adapter.calls and not r["harness_done"] and r["protocol_errors"] == 2


def test_old_bundle(tmp_path):
    from harness_rua.runner.decision_audit import write_audit

    (tmp_path / "events.jsonl").write_text(
        '{"type":"EpisodeStartEvent","event_index":0,"sim_time_s":0}\n'
    )
    assert not any(write_audit(tmp_path)["receipts"].values())


def test_interrupted_restart_is_not_budget(tmp_path):
    a = ScriptedAdapter([Result(status="cancelled", model_view={})])
    e, r = run(tmp_path, [decision(call("turn", "dial"))] * 2, a)
    assert r["reason"] == "cancelled" and not r["budget_exhausted"] and len(a.calls) == 1


def test_native_collision_boundary(monkeypatch):
    import os

    if os.getenv("HARNESS_RUA_RUN_LIBERO_TESTS") != "1":
        pytest.skip("Real LIBERO collision geometry")
    from harness_rua.adapters.libero_adapter import LiberoEnvAdapter

    a = LiberoEnvAdapter()
    try:
        a.perception_mode = "gt"
        a.reset(seed=0)
        before = a.get_arm_state(), a._step_count
        monkeypatch.setattr(a.env.env, "_check_success", lambda: pytest.fail("predicate"))
        item = next(x for x in a.list_gt_entities() if x.get("body_origin"))
        bounds = a.collision_bounds(item["entity_id"])
        assert bounds and any(b.kind == "surface" for b in bounds)
        assert before == (a.get_arm_state(), a._step_count)
        a.perception_mode = "obs"
        with pytest.raises(ValueError):
            a.collision_bounds("any")
    finally:
        a.close()
