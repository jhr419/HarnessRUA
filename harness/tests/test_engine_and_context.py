import json

import pytest

from harness_rua.adapters.mujoco_stub import NativeMuJoCoPickPlaceAdapter
from harness_rua.core.engine import HarnessEngine
from harness_rua.core.event_log import EpisodeEndEvent, EpisodeStartEvent, EventLogger
from harness_rua.core.transform import TransformManager
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import SYSTEM_PROMPT, ScriptedMockLLMClient
from harness_rua.tools.tier1_core import ColorHeuristicDetector


@pytest.mark.parametrize("misses,offset", [(0, 0), (1, 0), (0, 0.06)])
def test_engine_retries_and_recovery(tmp_path, misses, offset):
    adapter = NativeMuJoCoPickPlaceAdapter()
    logger = EventLogger(tmp_path / "episode.jsonl")
    client = ScriptedMockLLMClient(logger=logger)
    world = WorldState(instruction=adapter.instruction, topology={"reserved": []})
    engine = HarnessEngine(
        adapter,
        TransformManager(),
        world,
        logger,
        client,
        ColorHeuristicDetector(misses),
        initial_grasp_offset=(offset, 0, 0),
    )
    logger.append(EpisodeStartEvent(job_id="test"))
    try:
        result = engine.run()
        assert result["harness_done"], result
        assert adapter.evaluate_objective_success()
        logger.append(EpisodeEndEvent(harness_done=True, objective_success=True, metrics=result))
        events = EventLogger.read(logger.path)
        assert events[0]["type"] == "EpisodeStartEvent"
        assert events[-1]["type"] == "EpisodeEndEvent"
        assert events[-2]["type"] == "ToolEvent"
        if not offset:
            assert result["llm_calls"] <= 3
            assert not result["recovery_triggers"]
            assert len([e for e in events if e["type"] == "StateEnterEvent"]) == 9
        if misses:
            assert any(e.get("result", {}).get("error") == "EXC_NOT_FOUND" for e in events)
            messages = engine.context.rebuild("VERIFY_DONE")
            assert "EXC_NOT_FOUND" not in json.dumps(messages)
        if offset:
            assert result["recovery_triggers"] == 1
            assert result["recovery_successes"] == 1
            recovery = client.messages[1]
            assert recovery[0]["content"] == SYSTEM_PROMPT
            assert sum(p["type"] == "image_url" for p in recovery[-1]["content"]) == 2
            assert "delta_from_tcp" in json.dumps(recovery)
            assert "EXC_EMPTY_GRASP" in json.dumps(recovery)
        assert all(msg[0]["content"] == SYSTEM_PROMPT for msg in client.messages)
    finally:
        logger.close()
        adapter.close()
