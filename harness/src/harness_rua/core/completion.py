"""Independent end-of-task review. No environment scoring or reward inputs."""

import json
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from harness_rua.core.goals import superseded
from harness_rua.core.planning import decision
from harness_rua.llm.client import image_part
from harness_rua.llm.prompt_loader import render
from harness_rua.tools.tier1_core import VLMDetector


class Verdict(BaseModel):
    verdict: Literal["satisfied", "unsatisfied", "uncertain"]
    evidence: str = Field(min_length=1)
    model_config = {"str_strip_whitespace": True}


def measurements(result):
    # Allow-list physical observations. Never forward a state snapshot, predicted
    # success, asset origin, failure memory, visual overlay or evaluator output.
    fields = (
        "gripper_width_m",
        "tcp_height_m",
        "center_delta_m",
        "stable_contact",
        "within",
        "table_support",
        "relative_error_m",
        "bottom_from_region_m",
        "center_distance_m",
        "settling_shift_m",
        "direction",
        "note",
    )
    return {key: result[key] for key in fields if key in result}


def review(client, instruction, steps, initial, views):
    images = []
    labels = []
    if initial is not None:
        labels.append("initial overview")
        images.append(image_part(initial))
    for camera, rgb in views.items():
        labels.append(f"current {camera}")
        images.append(image_part(rgb))
    if not views:
        return Verdict(verdict="uncertain", evidence="Missing final camera view")
    payload = dict(instruction=instruction, steps=steps, images_in_order=labels)
    prompt = render("verify_task", observations=json.dumps(payload, ensure_ascii=False))
    response = client.complete(
        [{"role": "user", "content": [{"type": "text", "text": prompt}, *images]}],
        purpose="verify_task",
    )
    try:
        return Verdict.model_validate(response)
    except ValidationError:
        return Verdict(verdict="uncertain", evidence="Invalid or unsupported review response")


def confirm(engine):
    """Invoked only after current and persistent goals pass their physical checks."""
    world = engine.world
    if (
        not world.verified_done
        or not world.task_plan
        or not all(s.completed for s in world.task_plan)
    ):
        return False
    engine.physical_success = True
    if not isinstance(engine.core.detector, VLMDetector):
        # Synthetic fixtures without a visual model retain physical-only verification.
        return True
    steps = []
    for i, s in enumerate(world.task_plan):
        steps.append(
            dict(
                target=s.target_name,
                destination=s.dest_name,
                action=s.action_desc,
                direction=s.direction,
                persistent=not superseded(s, world.task_plan[i + 1 :]),
                measurements=engine.verification_evidence.get(s.bound_target, {}),
            )
        )
    views = {
        cid: engine.adapter.get_camera_frame(cid).rgb for cid in engine.adapter.profile.camera_ids
    }
    verdict = review(engine.llm, world.instruction, steps, engine.core.initial_scene_rgb, views)
    engine.semantic_review = verdict.model_dump()
    decision(engine, "verify_task", verdict.verdict, evidence=verdict.evidence, steps=steps)
    if verdict.verdict == "satisfied":
        return True
    world.verified_done = False
    engine.reason = f"VERIFY_TASK {verdict.verdict}: {verdict.evidence}"
    return False
