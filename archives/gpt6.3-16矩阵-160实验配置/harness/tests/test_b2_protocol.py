"""Offline protocol checks. Fixtures supply observations, never outcome predicates."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from types import SimpleNamespace

import pytest
from test_grasp_recovery import setup_engine
from test_non_pickplace_actions import tracked
from test_readonly_geometry import obstacle, scene

from harness_rua.core import autonomy, planning
from harness_rua.core.action_gate import ActionGate
from harness_rua.core.experience import Experience
from harness_rua.core.world_state import TaskStep
from harness_rua.runner.system_api import prepare
from harness_rua.tools.tier1_core import ToolError

CMD = ("set_gripper", "arm_0", 1.0)


@pytest.fixture
def engine(tmp_path):
    e, log = setup_engine(tmp_path, [])
    yield e
    log.close()


@pytest.mark.parametrize("skills,tools", list(product([False, True], repeat=2)))
def test_switches(engine, skills, tools):
    e = engine
    e.experience = Experience() if skills else None
    e.autonomous_tools_enabled = tools
    e.llm.responses = [{"decision": "continue"}]
    planning.begin_decision(e)
    planning.consult(e, [dict(role="user", content=[])], "scene_review")
    prompt = str(e.llm.messages)
    assert ("documents" in prompt) == skills
    assert ("allowed_refs" in prompt) == tools
    assert e.llm.calls == 1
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
    "change",
    [
        "expired",
        "refresh",
        "scene",
        "pose",
        "jaws",
        "held",
        "step",
        "options",
        "actor",
        "attachment",
        "method",
        "worker",
        "cancel",
        "version",
        "tcp_rotation",
        "joints",
    ],
)
def test_revoke(engine, change):
    e = engine
    g = e.core.gate
    g.clock = lambda: 0.0
    p = g.preview(*CMD)
    assert not e.adapter.trace
    cmd = CMD
    if change == "expired":
        g.clock = lambda: g.limits["ttl_s"]
    if change == "refresh":
        planning.begin_decision(e)
    if change == "scene":
        e.world.scene_version += 1
    if change == "pose":
        e.adapter.pose = tracked("x").pose_world
    if change == "jaws":
        e.adapter.width += 0.002
    if change == "held":
        e.world.objects["item"].status = "held"
    if change == "step":
        e.step_index += 1
    if change == "options":
        cmd = ("set_gripper", "arm_0", 0.0)
    if change == "actor":
        g.tool = {"name": "exec_motion"}
    if change == "attachment":
        e.world.grasp_offsets_tcp["item"] = e.adapter.pose
    if change == "method":
        cmd = ("set_contact_width", "arm_0", 0.03)
    if change == "worker":
        g = ActionGate(e)
    if change == "cancel":
        e.token.cancel()
    if change == "version":
        g.version = "new"
    if change == "tcp_rotation":
        e.adapter.pose = e.adapter.pose.from_rpy_degrees(e.adapter.pose.xyz, [0, 0, 2])
    if change == "joints":
        state = e.adapter.get_arm_state()
        e.adapter.get_arm_state = lambda arm: state.model_copy(update=dict(joints=(0.1,)))
    assert g.execute(p, "first", *cmd)[0]["status"] == (
        "stopped" if change == "cancel" else "blocked"
    )
    assert not e.adapter.trace


def test_concurrent_replay_and_restart(engine):
    e = engine
    g = e.core.gate
    pid = g.preview(*CMD)
    e.adapter.width += g.limits["width_m"]
    e.logger.clock_fn = lambda: dict(video_frame_idx=45, sim_time_s=7)
    e.adapter.get_camera_frame("agentview")
    with ThreadPoolExecutor(6) as pool:
        receipts = list(pool.map(lambda _: g.execute(pid, "repeat", *CMD)[0], range(12)))
    assert receipts == [receipts[0]] * 12 and receipts[0]["status"] == "executed"
    assert g.execute(pid, "new", *CMD)[0]["status"] == "blocked"
    assert ActionGate(e).execute(pid, "repeat", *CMD)[0] == receipts[0]
    assert len(e.adapter.trace) == 1
    assert e.logger.timeline[-1]["video_frame_idx"] == 45


def test_disconnect(engine):
    e = engine
    g = e.core.gate

    def lost(*args):
        assert g.lookup("u")["status"] == "unknown"
        raise ConnectionError()

    e.adapter.set_gripper = lost
    r = g.execute(g.preview(*CMD), "u", *CMD)[0]
    assert r["status"] == "unknown" and r["reconciliation"]["actual"]
    assert ActionGate(e).uncertain and e.token.is_cancelled
    assert g.lookup("u") == r


def test_forged(engine):
    engine.autonomous_tools_enabled = True
    s = scene(True)
    d = autonomy.Decision(engine, s, "candidate_selection")
    for name, args in [
        ("exec_motion", {}),
        (autonomy.OBJECT, dict(target_ref="other")),
        (autonomy.CHECK, dict(candidate_id="fake")),
        (autonomy.PLAN, dict(step_ref="step", inject="move")),
        (autonomy.PLAN, dict(step_ref="step", observation_id="old")),
    ]:
        with pytest.raises(ToolError):
            d.query("model", name, {"observation_id": s.observation_id, **args})
    assert not engine.adapter.trace
    assert engine.dispatcher.total_calls == 5


def test_shared_budget(engine):
    engine.autonomous_tools_enabled = True
    e = engine
    e.experience = Experience()
    s = scene(True)
    d = autonomy.Decision(e, s, "candidate_selection")
    q = dict(
        name=autonomy.OBJECT, arguments=dict(target_ref="part", observation_id=s.observation_id)
    )
    e.llm.responses = [
        dict(read_skill=dict(id="obstacle-relocation", section="main")),
        dict(queries=[q, q]),
        dict(queries=[q]),
    ]
    with pytest.raises(ToolError, match="BUDGET"):
        d.consult([dict(role="user", content=[])])
    assert e.llm.calls == 3 and e.extra_rounds == 2 and e.dispatcher.total_calls == 2


@pytest.mark.parametrize("blocked", [True, False])
def test_composition(engine, blocked):
    e = engine
    e.world.instruction = "open cabinet then put item inside"
    e.core.gt = SimpleNamespace()
    e.staging_supports = {"item": ["platform"]}
    e.experience = Experience()
    assert set(e.experience.entries["open-and-store"].metadata.children) == {
        "obstacle-relocation",
        "articulated-interaction",
        "constrained-placement",
    }
    opening = dict(step_id="open", action_desc="pull_push", target_name="handle", direction="open")
    store = dict(step_id="store", target_name="item", dest_name="inside")
    steps = [opening, store]
    if blocked:
        steps.insert(
            0,
            dict(step_id="tmp", target_name="item", dest_name="platform", persistence="temporary"),
        )
        store["reuse_step_id"] = "tmp"
    e.llm.responses = [dict(task_plan=steps)]
    e.world.task_plan, _ = planning.initial_plan(e, [dict(role="user", content=[])])
    assert len(e.world.task_plan) == 2 + blocked
    assert "open-and-store" in str(e.llm.messages)
    e.dynamic_review = True
    with pytest.raises(ToolError):
        planning.revise(e, dict(remaining_steps=list(reversed(steps))), "scene_review")
    assert not e.world.verified_done


def push_fixture(e, blocked):
    s = scene(True)
    if blocked:
        s = obstacle(s, (-0.055, 0.038, 0.075))
    e.world.scene_version = s.scene_version
    e.world.instruction = "slide part onto support"
    e.world.objects = {b.ref: tracked(b.ref, b.pose.xyz) for b in s.bodies}
    e.world.task_plan = [
        TaskStep(step_id="step", target_name="part", dest_name="support", action_desc="planar_push")
    ]
    e.target_ref = e.core.push_ref = "part"
    e.dest_ref = "support"
    e.adapter.pose = s.arm.tcp
    e.state_id = "PLAN_PLACE_PATH"
    e.autonomous_tools_enabled = True
    d = autonomy.Decision(e, s, "candidate_selection")
    rows = d.tools.call(autonomy.PLAN, dict(observation_id=s.observation_id, step_ref="step"))[
        "data"
    ]["candidates"]
    choices = [rows[0]] + ([rows[-1]] if blocked else [])
    e.llm.responses = [
        dict(
            decision="select",
            candidate_id=r["candidate_id"],
            reason="shortest route" if i == 0 else "right route clears barrier",
            constraints=["clearance"],
            alternatives="avoid left contact",
            evidence=[s.observation_id],
        )
        for i, r in enumerate(choices)
    ]
    return s


@pytest.mark.parametrize("blocked,replace", list(product([True, False], repeat=2)))
def test_selection_to_dispatch(engine, monkeypatch, blocked, replace):
    e = engine
    s = push_fixture(e, blocked)
    monkeypatch.setattr(autonomy, "snapshot", lambda *_: s)
    e.state_id = e._execute()
    assert e.state_id == "PLACE_EXECUTE" and not e.adapter.trace
    assert e.core.plan_meta[e.plan_id]["contact_side"] == ("right" if blocked else "direct")
    assert e.llm.calls == 1 + blocked
    e.dispatcher.allowed_tools = e.states[e.state_id].allowed_tools
    if replace:
        e.world.cached_plans[e.plan_id] = [e.adapter.pose]
        with pytest.raises(ToolError):
            e._execute()
        assert not e.adapter.trace
    else:
        assert e._execute() == "VERIFY_DONE" and not e.world.verified_done
        assert [r[1] for r in e.adapter.trace if r[0] == "motion"] == e.world.cached_plans[
            e.plan_id
        ]
        assert len([r for r in e.logger.timeline if r.get("action") == "receipt"]) == 3


def test_unknown_obs_never_promoted(engine):
    e = engine
    push_fixture(e, False)
    e.adapter.list_gt_entities = lambda: pytest.fail("OBS accessed GT")
    e.adapter.perception_mode = "obs"
    e.autonomous_tools_enabled = False
    with pytest.raises(ToolError, match="NO_SAFE_CANDIDATE"):
        e._execute()
    assert not e.adapter.trace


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
    assert check(q, candidates(q)[0])["verdict"] == "blocked"
    with pytest.raises(ToolError):
        ReadOnlyTools(base, tmp_path).resolve(row["candidate_id"])


def test_untrusted_choice_and_stop(engine):
    e = engine
    s = push_fixture(e, False)
    e.llm.responses = [dict(decision="select", candidate_id="fake"), dict(decision="stop")]
    with pytest.raises(ToolError, match="DECISION_STOP"):
        autonomy.Decision(e, s, "candidate_selection").choose(None)
    assert e.llm.calls == 2 and not e.adapter.trace


def test_old_bundle(tmp_path):
    from harness_rua.runner.decision_audit import write_audit

    (tmp_path / "events.jsonl").write_text(
        '{"type":"EpisodeStartEvent","event_index":0,"sim_time_s":0}\n'
    )
    assert not any(write_audit(tmp_path)["receipts"].values())


def test_recovery_stop_beats_action(engine):
    engine.autonomous_tools_enabled = True
    engine.llm.responses = [
        dict(
            decision="stop",
            tool_calls=[dict(name="recov_reset_safe", arguments=dict(arm_id="arm_0"))],
        )
    ]
    assert engine._recover(ToolError("COLLISION")) == "SAFE_STOP"
    assert not engine.adapter.trace


def test_interrupted_restart_is_not_budget(engine):
    e = engine
    g = e.core.gate

    def disconnect(*args):
        raise KeyboardInterrupt()

    e.adapter.set_gripper = disconnect
    with pytest.raises(KeyboardInterrupt):
        g.execute(g.preview(*CMD), "interrupted", *CMD)
    e.core.gate = ActionGate(e)
    assert e.core.gate.lookup("interrupted")["status"] == "unknown"
    result = e.run()
    assert result["reason"] == "EXC_AUTH_UNKNOWN" and not result["budget_exhausted"]
    assert not e.adapter.trace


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
