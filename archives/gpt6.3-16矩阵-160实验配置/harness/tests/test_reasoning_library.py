import json
import shutil
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from test_grasp_recovery import setup_engine

from harness_rua.core.experience import ROOT, Experience, library
from harness_rua.core.planning import consult
from harness_rua.llm.cli_backends import CodexCLIClient
from harness_rua.llm.client import OpenAICompatibleClient, image_part
from harness_rua.runner.system_api import prepare
from harness_rua.tools.tier1_core import ToolError

PLAN = dict(task_plan=[dict(step_id="0", target_name="item", dest_name="surface")])


def read(section):
    return {"read_skill": {"id": "constrained-placement", "section": section}}


@pytest.fixture
def engine(tmp_path):
    e, log = setup_engine(tmp_path, [])
    e.experience = Experience()
    e.world.instruction = "place item in rack"
    yield e
    log.close()


def ask(e):
    return consult(
        e,
        [
            dict(
                role="user",
                content=[
                    dict(type="text", text=e.world.instruction),
                    image_part(np.zeros((6, 6, 3), dtype=np.uint8)),
                ],
            )
        ],
        "init_plan",
    )


@pytest.mark.parametrize(
    "instruction,expected",
    [
        ("slide item", "push-access"),
        ("place renamed item in slot", "constrained-placement"),
        ("carry to table", None),
    ],
)
@pytest.mark.parametrize("backend", ["api", "cli"])
def test_transport(engine, backend, instruction, expected, monkeypatch):
    engine.world.instruction = instruction
    sent = []
    if backend == "api":
        client = OpenAICompatibleClient(model="unit", api_key="test", logger=engine.logger)

        def capture(**kw):
            sent.append(kw["messages"])
            return NS(
                choices=[NS(message=NS(content=json.dumps(PLAN), tool_calls=None))],
                usage=None,
                model_dump=lambda **kw: {"parsed": PLAN},
            )

        monkeypatch.setattr(client.client.chat.completions, "create", capture)
    else:
        client = CodexCLIClient(model="unit", binary="/bin/echo", logger=engine.logger)

        def run(cmd, payload, scratch, env):
            assert (scratch / "img_0.png").exists()
            sent.append(payload)
            (scratch / "output.txt").write_text(json.dumps(PLAN))
            return "", "", 0

        monkeypatch.setattr(client, "_run", run)
    engine.llm = client
    assert ask(engine) == PLAN and len(sent) == 1
    event = next(e for e in engine.logger.events if e["type"] == "LLMCallEvent")
    assert len(event["image_refs"]) == 1
    for key in engine.experience.entries:
        body = engine.experience.texts[key, "main"]
        for s in [sent[0], event["raw_response"]["rendered_prompt"]]:
            if backend == "api" and isinstance(s, str):
                s = json.loads(s)
            assert (
                json.dumps(body)[1:-1]
                in (s if isinstance(s, str) else s[-1]["content"][-1]["text"])
            ) == (key in ("plan-from-release", expected))


def test_read_and_deny(engine):
    engine.llm.responses = [read("playbook"), PLAN]
    assert ask(engine) == PLAN
    assert len(engine.llm.messages) == 2
    assert "blocked end" in str(engine.llm.messages[-1])
    assert not Experience().history
    for section in ("playbook", "results", "../escape"):
        engine.llm.responses = [read(section)]
        with pytest.raises(ToolError, match="SKILL_READ"):
            ask(engine)


def test_limits(engine):
    engine.llm.responses = [
        read("playbook"),
        read("experience"),
        {"read_skill": {"id": "push-access", "section": "main"}},
    ]
    with pytest.raises(ToolError, match="SKILL_READ"):
        ask(engine)
    engine.experience = Experience(limit=520)
    engine.llm.responses = [PLAN]
    ask(engine)
    assert "Compare grasp locations" not in str(engine.llm.messages[-1])
    engine.experience = Experience(capabilities=())
    with pytest.raises(ToolError, match="SKILL_CONTEXT"):
        ask(engine)
    engine.experience = None
    engine.llm.responses = [PLAN]
    assert ask(engine) == PLAN and "read_skill" not in str(engine.llm.messages[-1])


@pytest.mark.parametrize("problem", ["cycle", "version", "escape", "missing", "duplicate"])
def test_bad_package(tmp_path, problem):
    d = tmp_path / "skills"
    shutil.copytree(ROOT, d)
    main = d / "push-access/SKILL.md"
    if problem == "cycle":
        main.write_text(main.read_text().replace("  cues:", "  children: [push-access]\n  cues:"))
    if problem == "version":
        main.write_text(main.read_text().replace("0.1.0", "x"))
    if problem == "escape":
        main.unlink()
        main.symlink_to(Path(ROOT) / "push-access/SKILL.md")
    if problem == "missing":
        (d / "plan-from-release/SKILL.md").unlink()
    if problem == "duplicate":
        shutil.copytree(d / "push-access", d / "copy")
    with pytest.raises(ValueError):
        library(d)


def test_jobs():
    k = "reasoning_skills_enabled"
    jobs = [dict(env="mujoco_stub", benchmark="stub", task_id=i) for i in range(2)]
    jobs[1][k] = False
    assert [j[k] for j in prepare({k: True, "jobs": jobs})] == [True, False]
    with pytest.raises(ValueError):
        prepare({k: 1, "jobs": jobs})


def test_visible_scene_only(engine):
    engine.world.instruction = "place item on ledge"
    evidence = {
        "entities": {"ledge_region": {"kind": "support_region", "size": [0.25, 0.03, 0.02]}}
    }
    msg = [dict(role="user", content=[dict(type="text", text=json.dumps(evidence))])]
    assert engine.experience.rank(engine, msg)["constrained-placement"]["score"] == 1
    assert not engine.experience.rank(engine, [{"content": []}])["constrained-placement"]["score"]


def test_first_call_and_stop(engine):
    engine.llm.responses = [dict(decision="stop", reason="unknown")]
    assert not engine.run()["harness_done"]
    assert engine.llm.calls == 1 and engine.dispatcher.total_calls == 0


def test_cli_precedence(monkeypatch, tmp_path):
    from harness_rua import cli
    from harness_rua.runner import system_api

    path = tmp_path / "jobs.json"
    path.write_text(json.dumps({"jobs": [{"reasoning_skills_enabled": True}]}))
    monkeypatch.setattr(system_api, "run_batch", lambda args, output, spec: spec)
    assert (
        cli.main(["--jobs-file", str(path), "--no-reasoning-skills"])["jobs"][0][
            "reasoning_skills_enabled"
        ]
        is False
    )


def test_parallel_reasoning_isolation(tmp_path):
    from test_parallel_rollout import jobs

    from harness_rua.core.event_log import EventLogger
    from harness_rua.runner.parallel_runner import ParallelRolloutRunner

    tasks = jobs(2)
    for i, job in enumerate(tasks):
        job.update(reasoning_skills_enabled=bool(i), video_policy="none")
    results = ParallelRolloutRunner(tmp_path, num_workers=2).run(tasks)
    assert results["executed_jobs"] == 2
    assert all(row["decision_metrics"]["adopted_plans"] == 0 for row in results["results"])
    for job in tasks:
        events = EventLogger.read(tmp_path / "trajectories" / (job["job_id"] + ".jsonl"))
        enabled = job["reasoning_skills_enabled"]
        assert events[0]["config"]["reasoning_skills_enabled"] is enabled
        assert any(e.get("action") == "skill_context" for e in events) is enabled
        assert events[-1]["type"] == "EpisodeEndEvent"


def test_recovery_experience_from_contact(engine):
    engine.world.failure_memory.append({"error": "COLLISION"})
    engine.llm.responses = [dict(decision="stop")]
    consult(engine, [dict(role="user", content=[dict(type="text", text="current")])], "recovery")
    assert engine.llm.calls == 1
    assert "Observed failure" in str(engine.llm.messages[-1])
    assert not engine.experience.rounds
