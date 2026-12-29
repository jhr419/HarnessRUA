"""Persistent subgoals and support regions anchored in the initial viewer frame."""

import re

import numpy as np

from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import TrackedObject3D
from harness_rua.tools.tier1_core import ToolError

RELATIVE = re.compile(r"\b(left of|right of|(?:in )?front of|behind)\s+(?:the\s+)?(.+)$", re.I)


def relative_region(anchor, held, relation, frame, label, margin=0.05):
    right = frame.cam_to_world[:2, 0].astype(float)
    if np.linalg.norm(right) < 1e-6:
        raise ToolError("EXC_INVALID_REFERENCE_FRAME")
    right /= np.linalg.norm(right)
    away = np.array([-right[1], right[0]])
    if away @ frame.cam_to_world[:2, 2] < 0:
        away = -away
    axis = {
        "left of": -right,
        "right of": right,
        "behind": away,
        "front of": -away,
        "in front of": -away,
    }[relation.lower()]
    distance = 0.5 * (abs(axis) @ np.add(anchor.size_xyz[:2], held.size_xyz[:2])) + margin
    delta = axis * distance
    xy = np.add(anchor.pose_world.xyz[:2], delta)
    z = anchor.support_z
    if z is None:
        z = anchor.pose_world.xyz[2] - anchor.size_xyz[2] / 2
    pose = Pose3D(xyz=(*xy, z))
    return TrackedObject3D(
        object_id=f"relative_{anchor.object_id}_{relation.replace(' ', '_')}",
        label=label,
        source_camera=frame.camera_id,
        category="relative_support_region",
        pose_world=pose,
        center_pose_world=pose,
        support_z=z,
        size_xyz=(0.13, 0.13, 0.005),
        anchor_ref=anchor.object_id,
        anchor_offset=tuple(delta),
    )


def superseded(step, later):
    # A transient flag alone must never waive an unrelated placement.
    for other in later:
        if not other.completed:
            continue
        if other.reuse_step_id == step.step_id and other.bound_target == step.bound_target:
            return True
        if step.bound_target == other.bound_target and {
            step.bound_direction,
            other.bound_direction,
        } == {"open", "close"}:
            return True
    return False


def check_prior(engine):
    plan = engine.world.task_plan
    for i, prior in enumerate(plan):
        if i == engine.step_index or superseded(prior, plan[i + 1 :]):
            continue
        try:
            if not prior.completed or not prior.bound_target:
                raise ToolError("EXC_UNBOUND_STEP")
            if prior.action_desc in ("pick_place", "planar_push"):
                engine._call(
                    "verify_physical_state",
                    arm_id=engine.primary_arm_id,
                    camera_id=engine.world.active_camera,
                    mode="done",
                    target_ref=prior.bound_target,
                    dest_ref=prior.bound_dest,
                )
            else:
                core = engine.core
                obj = engine.world.objects[prior.bound_target]
                if core.gt:
                    result = core.gt.interaction(obj, prior.bound_direction)
                else:
                    frame = engine.adapter.get_camera_frame(obj.source_camera)
                    result = core.detector.verify_interaction(
                        frame,
                        obj.label,
                        prior.action_desc,
                        prior.bound_direction,
                        reference_rgb=core._interaction_reference_rgbs.get(prior.interaction_id),
                        reference_camera_id=obj.source_camera,
                        instruction=engine.world.instruction,
                    )
                if not result.achieved or result.confidence < 0.3:
                    raise ToolError("EXC_INTERACTION_UNCONFIRMED")
        except ToolError as exc:
            if exc.infra_crash:
                raise
            engine.world.verified_done = False
            prior.completed = False
            engine.step_index = i
            engine.target_ref = engine.dest_ref = None
            raise ToolError("EXC_PRIOR_STEP_DISTURBED", f"Step {prior.step_id}: {exc}") from exc
