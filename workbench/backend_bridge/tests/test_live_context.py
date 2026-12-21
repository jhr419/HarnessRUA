import base64
import io
from threading import Event

from harness_rua_workbench.demo_target import DemoPickPlaceTarget
from harness_rua_workbench.step_gate import StepGate
from PIL import Image


def test_demo_live_llm_input_images_and_world_context_are_exact():
    target = DemoPickPlaceTarget(tick_s=0)
    gate = StepGate()
    gate.control("run")
    target.run(gate, Event())
    snapshot = target.get_snapshot()
    calls = [event for event in snapshot.events if event.type == "LLMCallEvent"]
    assert len(calls) == 2
    for call in calls:
        assert len(call.resolved_image_urls) == len(call.image_refs) == 2
        for url, ref in zip(call.resolved_image_urls, call.image_refs):
            prefix, encoded = url.split(",", 1)
            assert prefix == "data:image/png;base64"
            decoded = Image.open(io.BytesIO(base64.b64decode(encoded)))
            assert decoded.size == (320, 240)
            assert decoded.tobytes() == target.llm_images[ref].tobytes()
    assert snapshot.world["verified_done"] is True
    assert snapshot.world["task_plan"][0]["completed"] is True
    first_state = next(
        event for event in snapshot.events if event.type == "StateEnterEvent"
    )
    assert first_state.snapshot["verified_done"] is False
    assert first_state.snapshot["task_plan"][0]["completed"] is False
    assert any(state.is_checkpoint for state in target.get_manifest().states)
