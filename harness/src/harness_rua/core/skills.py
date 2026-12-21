"""Local, deterministic routing. No task identifiers or external plugin execution."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from harness_rua.settings import setting


class SkillSpec(BaseModel):
    name: str
    version: str
    phase: Literal["grasp", "place"]
    feature: Literal["default", "rim", "section"]


@dataclass(frozen=True)
class SkillContext:
    phase: str
    entity_ref: str
    feature: str = "default"


class Parameters(BaseModel):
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
            (config["enabled"] and setting("SKILLS", "1") != "0")
            if enabled is None
            else enabled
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
                selection_source="disabled",
                feature="default",
                candidate_skills=[],
            )
        if not options:
            raise ValueError("No compatible strategy")
        chosen = options[0]
        return dict(
            skill_id=chosen.name,
            skill_version=chosen.version,
            feature=chosen.feature,
            selection_source="geometry",
            candidate_skills=[s.name for s in options],
        )


def motion_signature(core, plan_id):
    """Compare executed geometry, not names or generated plan IDs."""
    path = core.world.cached_plans.get(plan_id, [])
    if not path:
        return {}
    meta = core.plan_meta.get(plan_id, {})
    interaction = core.world.interaction_plans.get(plan_id)
    ref = interaction.target_ref if interaction else meta.get("entity_ref")
    if ref is None:
        return {}
    pose = path[-1]
    obj = core.world.objects[ref]
    phase = interaction.phase if interaction else meta.get("phase", meta.get("stage"))
    return dict(
        entity_ref=ref,
        skill_id=meta.get("skill_id", phase),
        phase=phase,
        approach=meta.get("approach"),
        object_xyz=[round(x, 2) for x in obj.pose_world.xyz],
        goal=[round(x, 3) for x in (*pose.xyz, *pose.quat_xyzw)],
        path=[[round(x, 3) for x in p.xyz] for p in path[1:-1]],
        camera=core.world.active_camera,
        held=[k for k, v in core.world.objects.items() if v.status == "held"],
    )


def prior_failure(memory, signature):
    return (
        next((m for m in memory if all(m.get(k) == v for k, v in signature.items())), None)
        if signature
        else None
    )


def remember(memory, signature, error):
    record = prior_failure(memory, signature)
    if not record:
        record = dict(signature, attempts=0)
        memory.append(record)
    record.update(attempts=record["attempts"] + 1, error=error)
    return record.copy()
