import json

import pytest

from harness_rua.adapters.mujoco_stub import NativeMuJoCoPickPlaceAdapter
from harness_rua.core.engine import HarnessEngine
from harness_rua.core.event_log import EpisodeEndEvent, EpisodeStartEvent, EventLogger
from harness_rua.core.transform import TransformManager
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import ScriptedMockLLMClient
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
        assert events[-2]["action"] == "end"
        assert not result["recovery_triggers"]
        assert not any(e["type"] == "StateEnterEvent" for e in events)
        assert result["llm_calls"] == 2 + int(bool(misses)) + 2 * int(bool(offset))
        assert all(msg[0] == client.messages[0][0] for msg in client.messages)
        for message in client.messages:
            assert sum(p["type"] == "image_url" for p in message[-1]["content"]) == 2
        if misses or offset:
            code = "EXC_EMPTY_GRASP" if offset else "EXC_NOT_FOUND"
            assert code in json.dumps(client.messages[1])
            assert code in logger.path.read_text()
            assert engine.world.failed_attempts
        if offset:
            assert [
                ev["call"]["name"]
                for ev in events
                if ev["type"] == "ToolEvent" and ev["call"]["origin"] == "agent"
            ] == ["pick_place", "move", "pick_place"]
    finally:
        logger.close()
        adapter.close()
