import json
import shutil
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from test_v06_agent import ScriptedAdapter, call, decision, finish
from test_v06_agent import run as rollout

from harness_rua.core.experience import ROOT, library
from harness_rua.core.working_set import Reading
from harness_rua.llm.cli_backends import CodexCLIClient
from harness_rua.llm.client import OpenAICompatibleClient
from harness_rua.runner.system_api import prepare

PLAN = finish()


def read(section):
    return decision(call("read_skill", skill="constrained-placement", section=section))


@pytest.mark.parametrize(
    "instruction,expected",
    [
        ("slide item", "push-access"),
        ("place renamed item in slot", "constrained-placement"),
        ("carry to table", None),
    ],
)
@pytest.mark.parametrize("backend", ["api", "cli"])
def test_transport(tmp_path, backend, instruction, expected, monkeypatch):
    from harness_rua.core.engine import HarnessEngine
    from harness_rua.core.event_log import EventLogger
    from harness_rua.core.world_state import WorldState

    adapter = ScriptedAdapter()
    adapter.images = [np.zeros((6, 6, 3), dtype=np.uint8)]
    engine = HarnessEngine(
        adapter,
        None,
        WorldState(instruction=instruction),
        EventLogger(tmp_path / "events.jsonl"),
        None,
        experiment="M10",
    )
    sent = []
    if backend == "api":
        client = OpenAICompatibleClient(model="unit", api_key="test", logger=engine.logger)

        def capture(**kw):
            assert "tools" not in kw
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
    try:
        assert engine.run()["harness_done"] and len(sent) == 1
        event = next(e for e in engine.logger.events if e["type"] == "LLMCallEvent")
        assert len(event["image_refs"]) == 1
        for key in engine.reading.entries:
            body = json.dumps(engine.reading.texts[key, "main"], ensure_ascii=False)[1:-1]
            for data in [sent[0], event["raw_response"]["rendered_prompt"]]:
                if backend == "api":
                    if isinstance(data, str):
                        data = json.loads(data)
                    data = data[0]["content"]
                assert (body in data) == (key in ("plan-from-release", expected))
    finally:
        engine.logger.close()


def test_read_and_deny(tmp_path):
    e, r = rollout(tmp_path, [read("playbook"), read("playbook"), read("../escape"), finish()])
    assert "blocked end" in str(e.llm.messages[1])
    assert "cache_ref" in str(e.llm.messages[2])
    assert e.builder.history[-1]["status"] == ["error"] and r["harness_done"]
    assert len(e.reading.delivered) == len(e.reading.initial) + 1


def test_limits(tmp_path):
    e, r = rollout(
        tmp_path, [read("playbook"), read("experience"), read("main"), read("experience"), finish()]
    )
    assert e.reads == 3 and r["protocol_errors"] == 1 and len(e.reading.initial) <= 3
    e, r = rollout(tmp_path / "disabled", [read("main"), finish()], mode="M00")
    assert (
        r["protocol_errors"] == 1
        and not e.reading.entries
        and "read_skill(" not in e.builder.prefix
    )


@pytest.mark.parametrize("problem", ["cycle", "version", "escape", "missing", "duplicate"])
def test_bad_package(tmp_path, problem):
    d = tmp_path / "skills"
    shutil.copytree(ROOT, d)
    main = d / "push-access/SKILL.md"
    if problem == "cycle":
        main.write_text(main.read_text().replace("  cues:", "  children: [push-access]\n  cues:"))
    if problem == "version":
        main.write_text(main.read_text().replace('version: "0.1.1"', 'version: "x"'))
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


def test_visible_scene_only():
    assert (
        Reading("place item on ledge", ["elongated_support"], True).scores["constrained-placement"]
        == 1
    )
    assert not Reading("place item on ledge", [], True).scores["constrained-placement"]


def test_first_call_and_stop(tmp_path):
    stop = finish()
    stop["action"]["kind"] = "stop"
    e, r = rollout(tmp_path, [stop])
    assert r["reason"] == "stop" and e.llm.calls == 1 and not e.total_calls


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
        assert (
            any(e.get("action") == "start" and e["details"]["delivered"] for e in events) is enabled
        )
        assert events[-1]["type"] == "EpisodeEndEvent"


def test_recovery_experience_from_contact(tmp_path):
    from harness_rua.core.catalog import Result

    a = ScriptedAdapter([Result(status="failed", model_view={"error": "COLLISION"})])
    e, r = rollout(tmp_path, [decision(call("place", "slot")), read("experience"), finish()], a)
    assert (
        "COLLISION" in str(e.llm.messages[1])
        and ("constrained-placement", "experience") in e.reading.delivered
    )
    assert e.llm.calls == 3
