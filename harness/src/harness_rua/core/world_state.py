from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from harness_rua.core.types import ArmState, Pose3D


class TrackedObject3D(BaseModel):
    movable: bool | None = None
    obb_xy: tuple[float, float] | None = None
    wide_axis_world: tuple[float, float] | None = None
    enclosed_overhead: bool = False
    open_outward_normal_base: tuple[float, float, float] | None = None
    closed_qpos: float | None = None
    gt_entity_id: str | None = None
    grasp_feature: str = "default"
    axis_world: tuple[float, float] | None = None
    rim_center: tuple[float, float] | None = None
    rim_radius: float | None = None
    handle_direction: tuple[float, float] | None = None
    anchor_ref: str | None = None
    anchor_offset: tuple[float, float] | None = None
    category: str | None = None
    hinge_pivot_world: tuple[float, float, float] | None = None
    hinge_axis_world: tuple[float, float, float] | None = None
    lever_contact_world: tuple[float, float, float] | None = None
    handle_axis_world: tuple[float, float, float] | None = None
    handle_center_world: tuple[float, float, float] | None = None
    opening_sign: int = 1
    joint_range: tuple[float, float] | None = None
    joint_qpos: float | None = None
    object_id: str
    label: str
    pose_world: Pose3D
    grasp_pose_world: Pose3D | None = None
    center_pose_world: Pose3D | None = None
    size_xyz: tuple[float, float, float]
    protrusion_m: float | None = None
    support_z: float | None = None
    front_offset_m: float | None = None
    outward_normal_base: tuple[float, float, float] | None = None
    source_camera: str
    bbox_1000: tuple[float, float, float, float] | None = None
    camera_to_world: list[list[float]] | None = None
    confidence: float = 1.0
    status: str = "observed"
    interaction_origin: Pose3D | None = None
    interaction_joint_origin: float | None = None
    pose_valid: bool = True
    pose_version: int = 0


ActionPrimitive = Literal["planar_push", "pick_place", "pull_push", "press_turn"]
InteractionDirection = Literal[
    "open", "close", "push_forward", "push_back", "push_left", "push_right", "press", "turn"
]


class TaskStep(BaseModel):
    step_id: str
    action_desc: ActionPrimitive = "pick_place"
    target_name: str
    dest_name: str | None = None
    direction: InteractionDirection | None = None
    completed: bool = False
    persistence: Literal["final", "temporary"] = "final"
    reuse_step_id: str | None = None
    bound_target: str | None = None
    bound_dest: str | None = None
    bound_direction: str | None = None
    interaction_id: str | None = None

    @model_validator(mode="after")
    def validate_primitive(self):
        if not self.target_name.strip():
            raise ValueError("target_name must not be empty")
        if self.action_desc in ("pick_place", "planar_push"):
            if not self.dest_name or not self.dest_name.strip():
                raise ValueError(f"{self.action_desc} requires dest_name")
            if self.direction is not None:
                raise ValueError(f"{self.action_desc} does not use an interaction direction")
        elif self.direction is not None:
            allowed = (
                {"open", "close", "push_forward", "push_back", "push_left", "push_right"}
                if self.action_desc == "pull_push"
                else {"press", "turn"}
            )
            if self.direction not in allowed:
                raise ValueError(f"Invalid direction for {self.action_desc}")
        return self


class InteractionPlan(BaseModel):
    phase: Literal["pull_push", "press_turn"]
    direction: InteractionDirection
    target_ref: str
    camera_id: str
    contact_index: int
    stroke_start: int
    retreat_start: int
    front_width_m: float | None = None
    grip_before_contact: bool = False
    engaged: bool = False
    released: bool = False
    executed: bool = False


class WorldState(BaseModel):
    robot_version: int = 0
    observation_version: int = 0
    entity_versions: dict[str, int] = Field(default_factory=dict)
    plan_notes: list[str] = Field(default_factory=list)
    plan_version: int = 0
    robot: dict = Field(default_factory=dict)
    scene: dict = Field(default_factory=dict)
    failed_attempts: list[dict] = Field(default_factory=list)

    def advance(self, updates):
        if updates.get("robot_changed"):
            self.robot_version += 1
        changed = updates.get("changed_entities", [])
        if changed or updates.get("scene_changed"):
            self.scene_version += 1
            for key in changed or ["*"]:
                self.entity_versions[key] = self.scene_version
        if (
            changed
            or updates.get("scene_changed")
            or updates.get("robot_changed")
            or updates.get("view_changed")
        ):
            self.observation_version += 1

    instruction: str = ""
    scene_version: int = 0
    task_plan: list[TaskStep] = Field(default_factory=list)
    objects: dict[str, TrackedObject3D] = Field(default_factory=dict)
    failure_memory: list[dict] = Field(default_factory=list)
    excluded_regions: list[dict] = Field(default_factory=list)
    cached_plans: dict[str, list[Pose3D] | tuple[Pose3D, ...]] = Field(default_factory=dict)
    interaction_plans: dict[str, InteractionPlan] = Field(default_factory=dict)
    active_interaction_plan_id: str | None = None
    last_interaction_plan_id: str | None = None
    grasp_offsets_tcp: dict[str, Pose3D] = Field(default_factory=dict)
    active_camera: str = "agentview"
    topology: dict[str, Any] = Field(default_factory=dict)
    verified_done: bool = False

    def is_holding_object(
        self, arm: ArmState, *, min_width: float, max_width: float, target_ref: str | None = None
    ) -> bool:
        objects = (
            [self.objects[target_ref]]
            if target_ref in self.objects
            else []
            if target_ref is not None
            else self.objects.values()
        )
        return bool(
            min_width <= arm.gripper_width_m <= max_width
            and any(obj.status == "held" for obj in objects)
        )
