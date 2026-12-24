"""Local, deterministic routing. No task identifiers or external plugin execution."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field

from harness_rua.settings import setting


class SkillSpec(BaseModel):
    name: str
    version: str
    phase: Literal["grasp", "place", "push", "interact"]
    feature: Literal[
        "default",
        "rim",
        "section",
        "planar_push",
        "oriented_cradle",
        "narrow_slot_grasp",
        "narrow_slot_insert",
        "side_cavity",
        "hinged_door",
    ]


@dataclass(frozen=True)
class SkillContext:
    phase: str
    entity_ref: str
    feature: str = "default"
    reason: str = ""


class Parameters(BaseModel):
    elongated_aspect_min: float = Field(gt=0)
    cradle_aspect_min: float = Field(gt=0)
    narrow_slot_max_m: float = Field(gt=0)
    upper_spine_top_margin_m: float = Field(gt=0)
    hinged_door_min_radius_m: float = Field(gt=0)
    vertical_axis_min: float = Field(gt=0)
    push_backoff_m: float = Field(gt=0)
    push_height_fraction: float = Field(gt=0)
    push_z_min: float = Field(gt=0)
    push_z_max: float = Field(gt=0)
    push_clearance: float = Field(gt=0)
    push_finger: float = Field(gt=0)
    push_retreat: float = Field(gt=0)
    dogleg_step: float = Field(gt=0)
    dogleg_limit: float = Field(gt=0)
    dogleg_resolution_m: float = Field(gt=0)
    dogleg_fraction_step: float = Field(gt=0)
    wrist_length_m: float = Field(gt=0)
    preferred_radius_m: float = Field(gt=0)
    cavity_pitch_step_deg: float = Field(gt=0)
    cavity_pitch_limit_deg: float = Field(gt=0)
    cradle_alignment_deg: float = Field(gt=0)
    packing_inset_m: float = Field(gt=0)
    flat_ratio: float = Field(gt=0)
    cavity_preentry_margin_m: float = Field(gt=0)
    cavity_bottom_gap: float = Field(gt=0)
    release_gap: float = Field(gt=0)
    roof_min: float = Field(gt=0)
    roof_max: float = Field(gt=0)
    wrist_margin: float = Field(gt=0)
    cradle_tilt_deg: float = Field(gt=0)
    cradle_retreat: float = Field(gt=0)
    slot_depth: float = Field(gt=0)
    slot_clearance: float = Field(gt=0)
    thin_ratio: float = Field(gt=0)
    door_radial_fraction: float = Field(gt=0)
    door_backoff: float = Field(gt=0)
    door_step_deg: float = Field(gt=0)
    door_overtravel_deg: float = Field(gt=0)
    door_max_deg: float = Field(gt=0)
    door_retreat: float = Field(gt=0)
    observed_open_deg: float = Field(gt=0, le=135)
    door_tolerance: float = Field(gt=0)
    depth_change: float = Field(gt=0)
    packing_slack: float = Field(gt=0)
    relative_margin: float = Field(gt=0)
    rim_sectors: int = Field(ge=4, le=32)
    high_z: float
    high_clearance: float = Field(gt=0)
    far_radius: float
    tilt_deg: float = Field(ge=0, le=20)
    corridor_max: float
    test_lift: float = Field(gt=0, le=0.05)
    snag_rise: float = Field(gt=0)
    lower: float = Field(gt=0, le=0.035)
    sidestep: float = Field(gt=0, le=0.012)
    narrow_limit: float
    wide_limit: float


class SkillRegistry:
    def __init__(self, path=None, enabled=None):
        config = yaml.safe_load(
            Path(path or Path(__file__).parents[1] / "configs/skills.yaml").read_text()
        )
        self.enabled = (
            (config["enabled"] and setting("SKILLS", "1") != "0") if enabled is None else enabled
        )
        self.params = Parameters.model_validate(config["parameters"])
        self.specs = [SkillSpec.model_validate(v) for v in config["strategies"]]
        if len({s.name for s in self.specs}) != len(self.specs):
            raise ValueError("Duplicate strategy")

    def select(self, ctx):
        options = [
            s for s in self.specs if s.phase == ctx.phase and s.feature in {ctx.feature, "default"}
        ]
        if not self.enabled:
            return dict(
                skill_id="baseline",
                skill_version="baseline",
                trigger_reason="skills disabled",
                selection_source="disabled",
                feature="default",
                candidate_skills=[],
            )
        if not options:
            raise ValueError("No compatible strategy")
        chosen = min(options, key=lambda s: s.feature != ctx.feature)
        return dict(
            skill_id=chosen.name,
            skill_version=chosen.version,
            feature=chosen.feature,
            trigger_reason=ctx.reason or f"{ctx.phase}: {chosen.feature}",
            selection_source="geometry",
            candidate_skills=[s.name for s in options],
        )


def pose_key(p):
    # Rotation matrices are continuous through quaternion sign changes.
    return [*p.xyz, *p.to_matrix()[:3, :3].flatten().tolist()]


def motion_signature(core, plan_id):
    """Geometry identity deliberately excludes camera and generated IDs."""
    path = core.world.cached_plans.get(plan_id, [])
    meta = core.plan_meta.get(plan_id, {})
    link = core.world.interaction_plans.get(plan_id)
    ref = link.target_ref if link else meta.get("entity_ref")
    if not path or not ref:
        return {}
    obj = core.world.objects[ref]
    phase = link.phase if link else meta.get("phase", meta.get("stage"))
    held = sorted(k for k, v in core.world.objects.items() if v.status == "held")
    return dict(
        entity_ref=ref,
        phase=phase,
        skill_id=meta.get("skill_id", phase),
        approach=meta.get("approach"),
        object_xyz=[round(x, 2) for x in obj.pose_world.xyz],
        goal=[*path[-1].xyz, *path[-1].quat_xyzw],
        trajectory=[pose_key(p) for p in path],
        grip=[
            link.direction,
            link.contact_index,
            link.stroke_start,
            link.retreat_start,
            link.grip_before_contact,
            link.front_width_m,
        ]
        if link
        else [meta.get("grip_before_contact", False), meta.get("stage")],
        contact_side=meta.get("contact_side"),
        held=held,
        attachments={
            k: pose_key(core.world.grasp_offsets_tcp[k])
            for k in held
            if k in core.world.grasp_offsets_tcp
        },
        environment={
            k: [*pose_key(o.pose_world), *o.size_xyz]
            for k, o in sorted(core.world.objects.items())
            if o.pose_valid and o.status != "stale" and not o.anchor_ref and k not in held
        },
    )


def prior_failure(memory, signature):
    if not signature:
        return None
    for record in memory:
        if "trajectory" not in signature:
            if all(record.get(k) == v for k, v in signature.items()):
                return record
            continue
        if any(record.get(k) != signature[k] for k in ("entity_ref", "phase", "held", "grip")):
            continue

        def close(a, b, tol):
            return np.shape(a) == np.shape(b) and np.allclose(a, b, atol=tol, rtol=0)

        if not close(record.get("trajectory", []), signature["trajectory"], 0.0005):
            continue
        if all(
            record.get(k, {}).keys() == signature[k].keys()
            and all(close(record[k][i], v, tol) for i, v in signature[k].items())
            for k, tol in (("attachments", 0.001), ("environment", 0.005))
        ):
            return record
    return None


def remember(memory, signature, error):
    record = prior_failure(memory, signature)
    if not record:
        record = dict(signature, attempts=0)
        memory.append(record)
    record.update(attempts=record["attempts"] + 1, error=error)
    return record.copy()
