import json
from types import SimpleNamespace

import httpx
import pytest

from harness_rua.adapters.mujoco_stub import NativeMuJoCoPickPlaceAdapter
from harness_rua.core.engine import HarnessEngine
from harness_rua.core.event_log import EpisodeEndEvent, EpisodeStartEvent, EventLogger
from harness_rua.core.transform import TransformManager
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import ScriptedMockLLMClient
from harness_rua.runner.episode_runner import run_single_episode
from harness_rua.runner.parallel_runner import ParallelRolloutRunner, completed_metrics
from harness_rua.tools.tier1_core import ColorHeuristicDetector, Detection, ToolError


def task_plan():
    return {"task_plan": [{"step_id": "0", "target_name": "red cube", "dest_name": "green zone"}]}


class DestinationMisses(ColorHeuristicDetector):
    def __init__(self):
        super().__init__()
        self.remaining = 1

    def detect(self, frame, desc, purpose="detect_target"):
        if "green" in desc and purpose == "detect_target" and self.remaining:
            self.remaining -= 1
            return Detection(found=False, note="transient destination occlusion")
        return super().detect(frame, desc, purpose)


@pytest.mark.parametrize("illegal_first", [False, True])
def test_holding_recovery_resumes_place_without_opening_or_dropping(tmp_path, illegal_first):
    adapter = NativeMuJoCoPickPlaceAdapter()
    adapter.profile.arm_ids = ("manipulator_B",)
    logger = EventLogger(tmp_path / "trajectories/held.jsonl")
    responses = [task_plan()]
    if illegal_first:
        responses.append({"tool_calls": [], "transition": "FIND_OBJECT"})
    responses.append(
        {
            "tool_calls": [],  # Re-detect the destination while preserving the physical grasp.
            "transition": "FIND_PLACE",
        }
    )
    client = ScriptedMockLLMClient(responses=responses, logger=logger)
    world = WorldState(instruction=adapter.instruction)
    engine = HarnessEngine(adapter, TransformManager(), world, logger, client, DestinationMisses())
    opens = []
    physical_holds = []
    original_gripper = adapter.set_gripper

    def gripper(arm_id, ratio):
        assert arm_id == "manipulator_B"
        if ratio == 1:
            opens.append(engine.state_id)
        if world.objects and any(o.status == "held" for o in world.objects.values()):
            assert ratio == 0 or engine.state_id == "PLACE_EXECUTE"
        return original_gripper(arm_id, ratio)

    adapter.set_gripper = gripper
    original_complete = client.complete

    def complete(messages, purpose="general"):
        if purpose == "recovery":
            payload = json.loads(messages[-1]["content"][0]["text"])
            assert payload["is_holding_object"] is True
            assert payload["primary_arm_id"] == "manipulator_B"
            height = adapter.data.body("target_cube").xpos[2]
            assert height > 0.15
            physical_holds.append(height)
        return original_complete(messages, purpose)

    client.complete = complete
    try:
        result = engine.run()
        assert result["harness_done"] and adapter.evaluate_objective_success(), result
        assert not result["infra_crash"]
        assert result["recovery_triggers"] == result["recovery_successes"] == 1
        assert opens == ["GRASP_EXECUTE", "PLACE_EXECUTE"]
        assert len(physical_holds) == (2 if illegal_first else 1)
        tool_events = [e for e in logger.events if e["type"] == "ToolEvent"]
        assert all(
            e["call"]["arguments"].get("arm_id", "manipulator_B") == "manipulator_B"
            for e in tool_events
        )
        if illegal_first:
            assert "preserve the grasp" in json.dumps(client.messages[-1])
    finally:
        logger.close()
        adapter.close()


def test_retry_attempt_indices_and_initial_failure_pruning(tmp_path):
    adapter = NativeMuJoCoPickPlaceAdapter()
    logger = EventLogger(tmp_path / "trajectories/retry.jsonl")
    client = ScriptedMockLLMClient(logger=logger)
    engine = HarnessEngine(
        adapter,
        TransformManager(),
        WorldState(),
        logger,
        client,
        ColorHeuristicDetector(transient_misses=1),
    )
    try:
        assert engine.run()["harness_done"]
        events = [e for e in logger.events if e["type"] == "ToolEvent"]
        failed = next(e for e in events if e["result"].get("error") == "EXC_NOT_FOUND")
        assert failed["attempt_idx"] == 0 and not failed["is_l1_retry"]
        retry = next(
            e for e in events if e["retry_group"] == failed["retry_group"] and e["result"]["ok"]
        )
        assert retry["attempt_idx"] == 1 and retry["is_l1_retry"] and retry["resolved"]
        assert all(not e["is_l1_retry"] for e in events if e["attempt_idx"] == 0)
        assert "EXC_NOT_FOUND" not in json.dumps(engine.context.rebuild("VERIFY_DONE"))
        assert "EXC_NOT_FOUND" in logger.path.read_text()
    finally:
        logger.close()
        adapter.close()


def test_recovery_missing_references_are_rejected(tmp_path):
    adapter = NativeMuJoCoPickPlaceAdapter()
    logger = EventLogger(tmp_path / "refs.jsonl")
    engine = HarnessEngine(
        adapter,
        TransformManager(),
        WorldState(),
        logger,
        ScriptedMockLLMClient(),
        ColorHeuristicDetector(),
    )
    try:
        for state in ["PLAN_GRASP_PATH", "PLAN_PLACE_PATH"]:
            with pytest.raises(ToolError, match="known"):
                engine._validate_recovery_transition(state)
        with pytest.raises(ToolError, match="transition"):
            engine._validate_recovery_transition("DONE")
        assert set(engine.exceptions["LLM_RECOVERY"].next_states) == {
            "FIND_OBJECT",
            "PLAN_GRASP_PATH",
            "FIND_PLACE",
            "PLAN_PLACE_PATH",
        }
    finally:
        logger.close()
        adapter.close()


@pytest.mark.parametrize("failure_stage", ["init_plan", "detect_target"])
def test_unhandled_api_outage_is_infra_not_policy_failure(tmp_path, monkeypatch, failure_stage):
    from harness_rua.llm import client as client_module

    real_client = client_module.OpenAICompatibleClient

    def factory(**kwargs):
        client = real_client(**kwargs)
        calls = 0

        def create(**params):
            nonlocal calls
            calls += 1
            if failure_stage == "init_plan" or calls == 2:
                raise httpx.ConnectError("injected API transport failure")
            content = json.dumps(task_plan())
            return SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=content, tool_calls=None),
                    )
                ],
                model_dump=lambda **_: {"choices": [{"message": {"content": content}}]},
            )

        client.client.chat.completions.create = create
        return client

    monkeypatch.setattr(client_module, "OpenAICompatibleClient", factory)
    result = run_single_episode(
        {
            "job_id": "network",
            "perception_mode": "obs",
            "output_dir": str(tmp_path),
            "env": "mujoco_stub",
            "model": "test",
            "base_url": "http://localhost:1/v1",
            "timeout_s": 15,
        }
    )
    assert result["infra_crash"] and not result["harness_done"]
    assert result["recovery_triggers"] == 0
    events = EventLogger.read(tmp_path / "trajectories/network.jsonl")
    assert events[-1]["infra_crash"] and events[-1]["metrics"]["infra_crash"]
    failed = [e for e in events if e["type"] == "LLMCallEvent"][-1]
    assert failed["purpose"] == failure_stage and failed["raw_response"]["infra_crash"]


def test_turn_budget_policy_failure_is_not_infra(tmp_path):
    result = run_single_episode(
        {
            "job_id": "budget",
            "output_dir": str(tmp_path),
            "env": "mujoco_stub",
            "model": "scripted",
            "max_turns": 1,
            "timeout_s": 15,
        }
    )
    assert not result["infra_crash"] and not result["harness_done"]
    assert not EventLogger.read(tmp_path / "trajectories/budget.jsonl")[-1]["infra_crash"]


def test_resume_retry_crashes_preserves_normal_success_and_policy_failure(tmp_path):
    before = {}
    jobs = []
    for index, (done, infra) in enumerate([(True, False), (False, False), (False, True)]):
        job = {"job_id": f"job_{index}", "env": "mujoco_stub", "model": "scripted", "timeout_s": 15}
        jobs.append(job)
        logger = EventLogger(tmp_path / "trajectories" / f"job_{index}.jsonl")
        logger.append(EpisodeStartEvent(job_id=job["job_id"]))
        logger.append(
            EpisodeEndEvent(
                harness_done=done,
                objective_success=done,
                infra_crash=infra,
                metrics={
                    "job_id": job["job_id"],
                    "harness_done": done,
                    "objective_success": done,
                    "infra_crash": infra,
                },
            )
        )
        logger.close()
        before[index] = logger.path.read_bytes()
    regular = ParallelRolloutRunner(tmp_path, resume=True).run(jobs)
    assert regular["executed_jobs"] == 0 and regular["skipped_jobs"] == 3
    assert regular["infra_crashes"] == 1 and regular["infra_crash"]
    retried = ParallelRolloutRunner(tmp_path, resume=True, retry_crashes=True).run(jobs)
    assert retried["executed_jobs"] == 1 and retried["skipped_jobs"] == 2
    assert retried["infra_crashes"] == 0
    for index in (0, 1):
        assert (tmp_path / "trajectories" / f"job_{index}.jsonl").read_bytes() == before[index]
    assert completed_metrics(tmp_path / "trajectories/job_2.jsonl")["objective_success"]
    crash = ParallelRolloutRunner(tmp_path)._crash(
        jobs[2] | {"output_dir": str(tmp_path)}, "killed", 1.0
    )
    assert crash["infra_crash"]
    assert EventLogger.read(tmp_path / "trajectories/job_2.jsonl")[-1]["infra_crash"]


def test_cli_retry_crashes_requires_resume_and_passes_flag(tmp_path, monkeypatch):
    from harness_rua import cli

    with pytest.raises(SystemExit) as error:
        cli.main(["--retry-crashes"])
    assert error.value.code == 2
    captured = {}

    class Runner:
        def __init__(self, output, workers, gpus, resume, **kwargs):
            captured.update(resume=resume, **kwargs)

        def run(self, jobs):
            captured["jobs"] = jobs
            return {"results": []}

    monkeypatch.setattr(cli, "ParallelRolloutRunner", Runner)
    assert cli.main(["--resume", "--retry-crashes", "--output-dir", str(tmp_path)]) == 0
    assert captured["resume"] and captured["retry_crashes"]
    assert captured["jobs"][0]["max_completion_tokens"] == 2048
