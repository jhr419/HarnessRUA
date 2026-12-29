import json
import time
from itertools import count
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from harness_rua.core import autonomy, completion, planning
from harness_rua.core.event_log import (
    ContextRebuilder,
    ExceptionEscalationEvent,
    StateEnterEvent,
)
from harness_rua.core.geometry_solver import SCHEMA_ERRORS, LocateError, locate_3d, query_points
from harness_rua.core.goals import RELATIVE, check_prior, relative_region
from harness_rua.core.release import disengage
from harness_rua.core.types import CancelToken
from harness_rua.llm.client import is_infrastructure_error
from harness_rua.llm.prompt_loader import render
from harness_rua.runner.budget import EpisodeBudgetExceeded
from harness_rua.tools.registry import ToolDispatcher, tool_schemas
from harness_rua.tools.tier1_core import CoreTools, ToolError


class StateSpec(BaseModel):
    state_id: str
    name: str
    description: str
    allowed_tools: tuple[str, ...]
    next_states: tuple[str, ...]
    is_checkpoint: bool = False


class ExceptionSpec(BaseModel):
    level: str
    max_retries: int = 0
    max_steps: int = 0
    next_states: tuple[str, ...] = ()


class WorkflowSpec(BaseModel):
    states: list[StateSpec]
    exceptions: list[ExceptionSpec] = Field(default_factory=list)


ROBODOJO_TIMEOUT_S = (2400, 1500, 1200, 1200)


def default_turns(tool_level, scaffolding_level, *, robodojo=False):
    if robodojo:
        return (150, 60, 30, 20)[tool_level]
    return 80 if tool_level == 3 and scaffolding_level is None else (150, 60, 20, 10)[tool_level]


class HarnessEngine:
    def __init__(
        self,
        adapter,
        tm,
        world,
        logger,
        llm,
        detector,
        config_path=None,
        max_turns=None,
        timeout_s=60,
        initial_grasp_offset=(0.0, 0.0, 0.0),
        frame_callback=None,
        foresight=True,
        dynamic_review=None,
        reasoning_skills_enabled=False,
        autonomous_tools_enabled=False,
        tool_level: int = 3,
        scaffolding_level: int | None = None,
        geometry_tool: str = "off",
    ):
        if config_path is None:
            config_path = Path(__file__).parents[1] / "configs/tasks/pick_place_mvp.yaml"
        config = WorkflowSpec.model_validate(yaml.safe_load(Path(config_path).read_text()))
        self.states = {s.state_id: s for s in config.states}
        self.exceptions = {e.level: e for e in config.exceptions}
        self.adapter, self.tm, self.world, self.logger, self.llm = adapter, tm, world, logger, llm
        self.primary_arm_id = adapter.profile.arm_ids[0]
        self.infra_crash = False
        self.deadline = time.monotonic() + timeout_s
        self.live = None
        self.token = CancelToken(
            lambda: (
                time.monotonic() >= self.deadline
                or bool(self.live and self.live.interrupt.is_set())
            )
        )
        self.core = CoreTools(adapter, tm, world, detector, self.token)
        self.dispatcher = ToolDispatcher(self.core, logger)
        self.context = ContextRebuilder(logger, world, tm, adapter)
        self.turn = self.extra_rounds = 0
        self.initial_grasp_offset = initial_grasp_offset
        if type(tool_level) is not int or not 0 <= tool_level <= 3:
            raise ValueError("Invalid tool_level")
        self.tool_level = tool_level
        self.state_id = "INIT"
        if scaffolding_level is not None and (
            type(scaffolding_level) is not int or not 0 <= scaffolding_level <= 3
        ):
            raise ValueError("Invalid scaffolding_level")
        self.adapter_actions = getattr(adapter, "decide_actions", None)
        if self.adapter_actions and scaffolding_level is None:
            scaffolding_level = 3
        self.use_decide = scaffolding_level is not None or tool_level < 3
        self.scaffolding_level = (
            3 if scaffolding_level is None and self.use_decide else scaffolding_level
        )
        self.max_turns = (
            max_turns
            if max_turns is not None
            else default_turns(
                tool_level,
                scaffolding_level,
                robodojo=getattr(adapter, "decide_prefix", None) == "decide_robodojo",
            )
        )
        if geometry_tool not in ("off", "triangulate"):
            raise ValueError("Invalid geometry_tool")
        self.geometry_enabled = (
            geometry_tool == "triangulate"
            and getattr(adapter, "decide_prefix", None) == "decide_robodojo"
            and tool_level in (1, 2, 3)
        )
        if self.geometry_enabled:
            if self.core.gt is not None or getattr(adapter, "depth", None) is not None:
                raise ValueError("locate_3d requires RGB-only observations")
            self.max_motion_turns = self.max_turns
            self.max_queries_per_motion = 2
            self.motion_turns = self.queries_since_motion = 0
            self.geometry_queries = self.geometry_points_passed = self.geometry_points_rejected = 0
        if self.use_decide:
            self.decide_history = []
            self.consecutive_errors = 0
            if self.core.gt is None and not self.adapter_actions:
                raise ValueError("DECIDE requires GT perception")
            self.state_id = self.dispatcher.state_id = "DECIDE"
            self.last_receipt = None
            self.action_arity = (
                self.adapter_actions
                or (
                    dict(step=2, open=0, close=0),
                    dict(pose=7, open=0, close=0),
                    dict(pick=1, place=1),
                    dict(pick_place=2),
                )
            )[tool_level] | {"stop": 0}
            if self.geometry_enabled:
                self.action_arity["locate_3d"] = 1
            self.dispatcher.allowed_tools = tuple(self.action_arity)
        self.target_ref, self.dest_ref, self.plan_id = None, None, None
        self.step_index = 0
        self.recovery_triggers = 0
        self.recovery_successes = 0
        self._pending_recovery = False
        self.reason = ""
        self._last_empty_transition = None
        from harness_rua.llm.client import ScriptedMockLLMClient

        self.frame_callback = frame_callback
        from .experience import Experience

        self.experience = Experience() if reasoning_skills_enabled else None
        from .action_gate import ActionGate

        self.core.gate = ActionGate(self)
        self.autonomous_tools_enabled = autonomous_tools_enabled
        self.foresight = foresight
        self.multiview_recovery = not isinstance(llm, ScriptedMockLLMClient)
        self.dynamic_review = (
            not isinstance(llm, ScriptedMockLLMClient) if dynamic_review is None else dynamic_review
        )
        self.replans = 0
        self.push_intent = None
        self.repeated_errors = {}
        self.verification_evidence = {}
        self.physical_success = False
        self.semantic_review = None

    def _call(self, name, **args):
        retryable = name in {"perc_detect_target", "perc_project_3d", "exec_motion"}
        retry_count = self.exceptions["L1_RETRY"].max_retries if retryable else 0
        group = f"{len(self.logger.events)}:{name}"
        detecting = name == "perc_detect_target"
        alternate = None
        if detecting and self.state_id == "FIND_OBJECT":
            alternate = next(
                (c for c in self.adapter.profile.camera_ids if c != args["camera_id"]), None
            )
        retried_view = False
        for attempt in range(retry_count + 1):
            if self.token.is_cancelled:
                raise EpisodeBudgetExceeded()
            exclusions = len(self.world.excluded_regions)
            result = self.dispatcher.call(
                name,
                args,
                is_l1_retry=bool(retryable and attempt > 0),
                retry_group=group,
                attempt_idx=attempt,
            )
            if result["ok"]:
                if name == "verify_physical_state" and args.get("mode") in {"done", "interact"}:
                    self.verification_evidence[args["target_ref"]] = completion.measurements(
                        result["data"]
                    )
                if name == "plan_motion":
                    pid = result["data"]["plan_id"]
                    planning.check_progress(self, pid)
                    self.core.plan_meta[pid].setdefault("candidate_id", "controller-" + pid)
                    self.core.gate.seal(pid)
                    planning.decision(
                        self,
                        "controller",
                        "select_controller_plan",
                        actor="harness",
                        candidate_id=self.core.plan_meta[pid]["candidate_id"],
                        reason="controller path",
                        plan_id=pid,
                        action_request_id=result["motion_audit"]["action_request_id"],
                        state_id=self.state_id,
                    )
                if detecting:
                    return {**result["data"], "camera_id": args["camera_id"]}
                return result["data"]
            error = result["error"]
            if error == EpisodeBudgetExceeded.code:
                raise EpisodeBudgetExceeded()
            if result.get("infra_crash"):
                self.infra_crash = True
                raise ToolError(error, result.get("message", error), infra_crash=True)
            if name == "exec_motion" and result.get("failure_memory"):
                raise ToolError(error, result.get("message", error))
            if name == "exec_motion" and self.core.engaged_interaction() is not None:
                raise ToolError(error, result.get("message", error))
            if detecting and error == "EXC_NOT_FOUND" and attempt < retry_count:
                if not retried_view and len(self.world.excluded_regions) > exclusions:
                    retried_view = True
                    continue
                if alternate is not None:
                    args = {**args, "camera_id": alternate}
                    alternate = None
                    retried_view = False
                    continue
                raise ToolError(error, result.get("message", error))
            if (
                error not in {"EXC_NOT_FOUND", "EXC_DEPTH_INVALID", "TIMEOUT"}
                or attempt == retry_count
            ):
                raise ToolError(error, result.get("message", error))
        raise RuntimeError("unreachable")

    def _locate(self, label):
        d = self._call("perc_detect_target", camera_id=self.world.active_camera, target_desc=label)
        bbox = d["bbox"]
        return self._call(
            "perc_project_3d",
            camera_id=d["camera_id"],
            bbox=[bbox[k] for k in ("u1", "v1", "u2", "v2")],
            label=label,
        )["object_id"]

    def _lift(self):
        # Use the dispatcher for every physical action, including compound-stage retreat.
        tcp = self.tm.transform_pose(
            self.adapter.get_arm_state(self.primary_arm_id).tcp_pose_world, "arm_base"
        )
        from harness_rua.tools.geometry import ceiling

        z = min(
            max(tcp.xyz[2], self.core._safe_height()), ceiling(self.adapter.profile, tcp.xyz[:2])
        )
        goal = tcp.model_copy(update={"xyz": (tcp.xyz[0], tcp.xyz[1], z)})
        pid = f"plan_{len(self.world.cached_plans)}"
        self.world.cached_plans[pid] = [self.tm.transform_pose(goal, "world")]
        self._call("exec_motion", arm_id=self.primary_arm_id, plan_id=pid)

    def _execute(self):
        sid = self.state_id
        if sid == "INIT":
            messages = self.context.rebuild(sid, self.dispatcher.allowed_tools)
            from harness_rua.llm.client import image_part

            self.core.initial_scene_rgb = self.adapter.get_camera_frame(
                self.world.active_camera
            ).rgb.copy()
            if self.foresight:
                planning.add_views(self, messages[-1]["content"], initial=True)
            else:
                messages[-1]["content"].append(image_part(self.core.initial_scene_rgb))
            self.world.task_plan, result = planning.initial_plan(self, messages)
            planning.decision(
                self,
                "init_plan",
                "accepted",
                steps=self.world.task_plan,
                assessment=result.get("assessment"),
                foresight=self.foresight,
                dynamic_review=self.dynamic_review,
            )
        else:
            step = self.world.task_plan[self.step_index]
            if self.push_intent and (
                self.push_intent[0][0] != step.step_id or step.action_desc != "planar_push"
            ):
                self.push_intent = None
            if sid == "FIND_OBJECT":
                self.world.verified_done = False
                self.core.lookup_role = "target"
                self.target_ref = self._locate(step.target_name)
                if step.reuse_step_id and not any(
                    s.step_id == step.reuse_step_id
                    and s.completed
                    and s.bound_target == self.target_ref
                    for s in self.world.task_plan
                ):
                    raise ToolError("EXC_ENTITY_PROTECTED")
                for prior in self.world.task_plan:
                    if (
                        prior.completed
                        and prior.bound_target == self.target_ref
                        and prior.action_desc == step.action_desc == "pick_place"
                        and step.reuse_step_id != prior.step_id
                    ):
                        raise ToolError("EXC_ENTITY_PROTECTED")
                from harness_rua.tools.task_skills import route_step, slot_candidate

                obj = self.world.objects[self.target_ref]
                route_step(self.core, step, obj)
                if step.action_desc == "planar_push":
                    return "FIND_PLACE"
                if (
                    self.core.skills.enabled
                    and step.action_desc == "pick_place"
                    and slot_candidate(obj, self.core.skills.params)
                    and not RELATIVE.search(step.dest_name)
                    and self.core.adapter.profile.track_held_pose
                ):
                    # Resolve a possible slot before grasping. Avoid extra calls on routine OBS transfers.
                    import re

                    if self.core.gt:
                        from harness_rua.tools.gt import candidates

                        scene = self.core.gt.scene()
                        ids, _ = candidates(scene, step.dest_name, lookup_role="destination")
                        need = any(
                            scene[k]["category"] in {"container_region", "support_region"}
                            and min(scene[k]["size_xyz"][:2])
                            <= self.core.skills.params.narrow_slot_max_m
                            for k in ids
                        )
                    else:
                        need = bool(
                            re.search(r"slot|compartment|caddy|divider|rack", step.dest_name, re.I)
                        )
                    if need:
                        self.core.lookup_role = "destination"
                        try:
                            self.core.slot_hint = self.world.objects[self._locate(step.dest_name)]
                        finally:
                            self.core.lookup_role = "target"
            elif sid == "PLAN_GRASP_PATH":
                if autonomy.complex_step(self):
                    return autonomy.plan(self, self.core.slot_hint.object_id)
                if step.action_desc != "pick_place":
                    self.plan_id = self._call(
                        "plan_motion",
                        arm_id=self.primary_arm_id,
                        target_ref=self.target_ref,
                        phase=step.action_desc,
                        direction=step.direction,
                    )["plan_id"]
                    return "GRASP_EXECUTE"
                self.plan_id = self._call(
                    "plan_motion",
                    arm_id=self.primary_arm_id,
                    target_ref=self.target_ref,
                    phase="grasp",
                    offset_xyz=list(self.initial_grasp_offset),
                )["plan_id"]
                self.initial_grasp_offset = (0.0, 0.0, 0.0)
            elif sid == "GRASP_EXECUTE":
                self.core.gate.check(self.plan_id)
                selected = self.core.plan_meta.get(self.plan_id, {})
                if "start" in selected and (
                    self.core.gate.drift(selected["start"], self.core.gate.sample())
                    or self.core.gate.observation_id != selected["observation_id"]
                ):
                    raise ToolError("EXC_AUTH_STALE")
                if step.action_desc != "pick_place":
                    self._call("exec_motion", arm_id=self.primary_arm_id, plan_id=self.plan_id)
                    return "VERIFY_DONE"
                self._call("exec_gripper", arm_id=self.primary_arm_id, action="open")
                self._call("exec_motion", arm_id=self.primary_arm_id, plan_id=self.plan_id)
                self.core.capture_grasp_offset(self.target_ref)
                self._call("exec_gripper", arm_id=self.primary_arm_id, action="close")
                lift = self.core.plan_meta.get(self.plan_id, {}).get("lift_plan")
                if lift:
                    self._call("exec_motion", arm_id=self.primary_arm_id, plan_id=lift)
                else:
                    self._lift()
            elif sid == "VERIFY_GRASP":
                self._call(
                    "verify_physical_state",
                    arm_id=self.primary_arm_id,
                    camera_id=self.world.active_camera,
                    mode="grasp",
                    target_ref=self.target_ref,
                )
                self._mark_recovery_success()
                planning.decision(
                    self,
                    "controller",
                    "attachment_verified",
                    target_ref=self.target_ref,
                    measured=self.world.grasp_offsets_tcp.get(self.target_ref),
                )
            elif sid == "FIND_PLACE":
                self.core.lookup_role = "destination"
                match = RELATIVE.search(step.dest_name)
                if match and (
                    self.core.skills.enabled or match[1].lower() in {"left of", "right of"}
                ):
                    if self.core.skills.enabled:
                        self.core.lookup_role = "anchor"
                    anchor = self.world.objects[self._locate(match[2])]
                    frame = self.adapter.get_camera_frame(self.adapter.profile.camera_ids[0])
                    region = relative_region(
                        anchor,
                        self.world.objects[self.target_ref],
                        match[1],
                        frame,
                        step.dest_name,
                        self.core.skills.params.relative_margin
                        if self.core.skills.enabled
                        else 0.05,
                    )
                    region.pose_version = anchor.pose_version
                    self.world.objects[region.object_id] = region
                    self.dest_ref = region.object_id
                    return "PLAN_PLACE_PATH"
                existing = next(
                    (
                        o.object_id
                        for o in self.world.objects.values()
                        if o.label == step.dest_name and o.status == "observed"
                    ),
                    None,
                )
                self.dest_ref = (
                    self._locate(step.dest_name)
                    if self.push_intent
                    else existing or self._locate(step.dest_name)
                )
            elif sid == "PLAN_PLACE_PATH":
                if autonomy.complex_step(self) and (
                    hasattr(self.adapter, "perception_mode")
                    or self.autonomous_tools_enabled
                    or self.core.slot_hint
                ):
                    return autonomy.plan(
                        self, self.dest_ref, planning.consume_push(self).get("contact_side")
                    )
                self.plan_id = self._call(
                    "plan_motion",
                    arm_id=self.primary_arm_id,
                    target_ref=self.dest_ref,
                    phase="place",
                    **planning.consume_push(self),
                )["plan_id"]
            elif sid == "PLACE_EXECUTE":
                self.core.gate.check(self.plan_id)
                selected = self.core.plan_meta.get(self.plan_id, {})
                if "start" in selected and (
                    self.core.gate.drift(selected["start"], self.core.gate.sample())
                    or self.core.gate.observation_id != selected["observation_id"]
                ):
                    raise ToolError("EXC_AUTH_STALE")
                meta = self.core.plan_meta.get(self.plan_id, {})
                if step.action_desc == "planar_push":
                    if meta.get("feature") != "planar_push":
                        raise ToolError("EXC_PLAN_MISMATCH")
                    planning.check_progress(self, self.plan_id)
                    if "observation_id" not in meta:
                        raise ToolError("EXC_NO_SAFE_CANDIDATE")
                    self._call("exec_gripper", arm_id=self.primary_arm_id, action="close")
                self._call("exec_motion", arm_id=self.primary_arm_id, plan_id=self.plan_id)
                self._call("exec_gripper", arm_id=self.primary_arm_id, action="open")
                if "exit_plan" in meta:
                    self._call("exec_motion", arm_id=self.primary_arm_id, plan_id=meta["exit_plan"])
                elif step.action_desc != "planar_push":
                    disengage(self)
                    self._lift()
            elif sid == "VERIFY_DONE":
                if step.action_desc not in ("pick_place", "planar_push"):
                    self._call(
                        "verify_physical_state",
                        arm_id=self.primary_arm_id,
                        camera_id=self.world.active_camera,
                        mode="interact",
                        target_ref=self.target_ref,
                        direction=step.direction,
                    )
                else:
                    self._call(
                        "verify_physical_state",
                        arm_id=self.primary_arm_id,
                        camera_id=self.world.active_camera,
                        mode="done",
                        target_ref=self.target_ref,
                        dest_ref=self.dest_ref,
                    )
                self._mark_recovery_success()
                step.bound_target = self.target_ref
                step.bound_dest = self.dest_ref
                if step.action_desc not in ("pick_place", "planar_push"):
                    step.interaction_id = self.world.last_interaction_plan_id
                    step.bound_direction = step.direction or (
                        "open" if step.action_desc == "pull_push" else "press"
                    )
                if len(self.world.task_plan) > 1:
                    width = self.adapter.get_arm_state(self.primary_arm_id).gripper_width_m
                    if width < self.adapter.profile.grasp_hold_max_width or any(
                        o.status == "held" for o in self.world.objects.values()
                    ):
                        raise ToolError("EXC_RELEASE_UNCONFIRMED")
                    planning.decision(
                        self, "composition", "step_verified", step=step.step_id, width_m=width
                    )
                step.completed = True
                pending = [i for i, s in enumerate(self.world.task_plan) if not s.completed]
                if pending:
                    self.step_index = pending[0]
                    self.target_ref = self.dest_ref = None
                    planning.begin_decision(self)
                    if self.dynamic_review or self.autonomous_tools_enabled:
                        return planning.review(self)
                    return "FIND_OBJECT"
                if not self.dispatcher.on_stop()["ok"]:
                    raise ToolError("EXC_VERIFY_DONE_REQUIRED")
                return "DONE"
        return self.states[sid].next_states[0]

    def _mark_recovery_success(self):
        self.repeated_errors.clear()
        if self._pending_recovery:
            self.recovery_successes += 1
            self._pending_recovery = False

    def _is_holding_object(self):
        profile = self.adapter.profile
        return self.world.is_holding_object(
            self.adapter.get_arm_state(self.primary_arm_id),
            target_ref=self.target_ref,
            min_width=profile.grasp_hold_min_width,
            max_width=profile.grasp_hold_max_width,
        )

    def _validate_recovery_transition(self, transition):
        allowed = self.exceptions["LLM_RECOVERY"].next_states or (
            "FIND_OBJECT",
            "PLAN_GRASP_PATH",
            "FIND_PLACE",
            "PLAN_PLACE_PATH",
        )
        if transition not in allowed or transition not in self.states:
            raise ToolError(
                "EXC_INVALID_TRANSITION", f"Recovery transition must be one of {allowed}"
            )
        if transition == "PLAN_GRASP_PATH" and self.target_ref not in self.world.objects:
            raise ToolError("EXC_INVALID_TRANSITION", "PLAN_GRASP_PATH requires a known target_ref")
        if transition == "PLAN_PLACE_PATH" and self.dest_ref not in self.world.objects:
            raise ToolError("EXC_INVALID_TRANSITION", "PLAN_PLACE_PATH requires a known dest_ref")
        if self.core.engaged_interaction() is not None and transition in {
            "FIND_OBJECT",
            "PLAN_GRASP_PATH",
            "FIND_PLACE",
            "PLAN_PLACE_PATH",
        }:
            raise ToolError(
                "EXC_INTERACTION_ENGAGED", "Release/reset the constrained contact before resuming"
            )
        if (
            self.world.task_plan
            and self.world.task_plan[self.step_index].action_desc
            not in ("pick_place", "planar_push")
            and transition in {"FIND_PLACE", "PLAN_PLACE_PATH"}
        ):
            raise ToolError("EXC_INVALID_TRANSITION", "Interaction steps do not have a place chain")
        if (
            self.world.task_plan
            and self.world.task_plan[self.step_index].action_desc == "planar_push"
        ):
            if transition != "FIND_OBJECT":
                raise ToolError("EXC_INVALID_TRANSITION", "Reobserve before retrying a push")
            return
        if transition in {"FIND_PLACE", "PLAN_PLACE_PATH"} and not self._is_holding_object():
            raise ToolError(
                "EXC_OBJECT_DROPPED",
                "Gripper is no longer holding an object (is_holding_object=False); cannot resume FIND_PLACE/PLAN_PLACE_PATH with an empty gripper. Transition to FIND_OBJECT to re-grasp.",
            )
        if self._is_holding_object() and transition in {"FIND_OBJECT", "PLAN_GRASP_PATH"}:
            raise ToolError(
                "EXC_UNSAFE_REGRASP",
                "is_holding_object=True: preserve the grasp and "
                "resume FIND_PLACE or PLAN_PLACE_PATH; re-grasp requires explicit release/reset",
            )

    def _recover(self, error):
        self.push_intent = None
        if getattr(error, "code", "").startswith(
            ("EXC_AUTH", "EXC_QUERY", "EXC_DECISION", "EXC_UNAUTHORIZED", "EXC_NO_SAFE_CANDIDATE")
        ):
            self.reason = str(error)
            return "SAFE_STOP"
        if getattr(error, "code", "").startswith(
            ("EXC_SKILL", "EXC_UNSUPPORTED_CONSTRAINT", "EXC_INVALID_SKILL")
        ):
            self.reason = str(error)
            return "SAFE_STOP"
        # A reset or retry inside an aperture could lift straight through its roof.
        if (
            self.state_id == "PLACE_EXECUTE"
            and self.core.plan_meta.get(self.plan_id, {}).get("feature") == "side_cavity"
        ):
            self.reason = f"{getattr(error, 'code', 'EXC_TOOL_ERROR')}: {error}"
            return "SAFE_STOP"
        if getattr(error, "code", None) == "EXC_EPISODE_TERMINATED" or getattr(
            self.adapter, "episode_terminated", False
        ):
            self.reason = "EXC_EPISODE_TERMINATED: Simulator episode horizon reached"
            return "SAFE_STOP"
        if (
            self.state_id in {"PLAN_GRASP_PATH", "GRASP_EXECUTE", "VERIFY_GRASP"}
            and not (
                getattr(error, "code", None) in {"TIMEOUT", "COLLISION"}
                and any(e.get("result", {}).get("execution") for e in self.logger.events[-2:])
            )
            and getattr(error, "code", None)
            in {
                "EXC_OUT_OF_WORKSPACE",
                "EXC_FLAT_SURFACE",
                "COLLISION",
                "TIMEOUT",
                "EXC_EMPTY_GRASP",
            }
        ):
            self.core.exclude_target(self.target_ref, error.code)
        if (
            self.state_id == "PLAN_PLACE_PATH"
            and getattr(error, "code", None) == "EXC_OUT_OF_WORKSPACE"
        ):
            if self.dest_ref in self.world.objects:
                self.world.objects[self.dest_ref].status = "stale"
                self.core.exclude_target(self.dest_ref, error.code)
            self.dest_ref = None
        code = getattr(error, "code", None)
        if code in {"EXC_NO_PROGRESS", "EXC_NO_SAFE_CORRIDOR", "EXC_MOTION_CONSTRAINT"}:
            # Refreshing a camera alone cannot buy an unlimited retry budget.
            key = (self.step_index, self.state_id, code)
            self.repeated_errors[key] = self.repeated_errors.get(key, 0) + 1
            if self.repeated_errors[key] >= 2:
                self.reason = f"EXC_NO_PROGRESS: repeated {code} at {self.state_id}"
                planning.decision(self, "recovery", "stop", reason=self.reason)
                return "SAFE_STOP"
        if code == "EXC_NOT_FOUND":
            key = (self.step_index, self.state_id, code, self.world.scene_version, self.replans)
            self.repeated_errors[key] = self.repeated_errors.get(key, 0) + 1
            if self.repeated_errors[key] > 3:
                self.reason = f"EXC_NO_PROGRESS: repeated {code} at {self.state_id}"
                planning.decision(self, "recovery", "stop", reason=self.reason)
                return "SAFE_STOP"
        self.recovery_triggers += 1
        self._pending_recovery = True
        self.logger.append(
            ExceptionEscalationEvent(
                from_level="L1_RETRY", to_level="LLM_RECOVERY", reason=str(error)
            )
        )
        self.logger.state_id = "LLM_RECOVERY"
        self.dispatcher.state_id = "LLM_RECOVERY"
        self.dispatcher.allowed_tools = tuple(
            s["function"]["name"] for s in tool_schemas() if s["function"]["name"] != "exec_motion"
        )
        budget = self.exceptions["LLM_RECOVERY"].max_steps
        used = 0
        feedback = ""
        planning.begin_decision(self)
        while used < budget and not self.token.is_cancelled:
            used += 1
            try:
                messages = self.context.rebuild(
                    "LLM_RECOVERY",
                    self.dispatcher.allowed_tools,
                    recovery=True,
                    all_views=self.multiview_recovery,
                )
                messages[-1]["content"].append(
                    {
                        "type": "text",
                        "text": json.dumps(
                            dict(
                                allow_replan=planning.can_replan(self),
                                remaining_budget=budget - used + 1,
                                target_ref=self.target_ref,
                                dest_ref=self.dest_ref,
                                failed_state=self.state_id,
                                original_error=str(error),
                            )
                        ),
                    }
                )
                if self.core.gt:
                    frame = self.adapter.get_camera_frame(self.world.active_camera)
                    scene = planning.scene_evidence(self.core, frame)
                    scene["lookup_mode"] = "gt_entity_lookup"
                    scene["destination_lookup_requires_known_entity"] = True
                    self.staging_supports = scene["staging_supports"]
                    messages[-1]["content"].append({"type": "text", "text": json.dumps(scene)})
                if feedback:
                    messages[-1]["content"].append(
                        {"type": "text", "text": render("feedback", feedback=feedback)}
                    )
                response = planning.consult(self, messages, "recovery")
                planning.decision(self, "recovery", "proposal", response=response)
                if response.get("decision") == "stop":
                    planning.decision(self, "recovery", "stop")
                    self.reason = "Recovery requested safe stop"
                    return "SAFE_STOP"
                calls = response.get("tool_calls", [])
                if self.autonomous_tools_enabled:
                    for request in calls:
                        name = request.get("name")
                        arguments = request.get("arguments", {})
                        if (
                            name
                            not in {
                                "recov_adjust_view",
                                "recov_reset_safe",
                                "recov_move_delta",
                                "plan_motion",
                            }
                            or arguments.get("arm_id", self.primary_arm_id) != self.primary_arm_id
                        ):
                            raise ToolError("EXC_UNAUTHORIZED_TOOL")
                if response.get("decision") == "replan":
                    if calls:
                        raise ToolError("EXC_INVALID_TRANSITION")
                    planning.revise(self, response, "recovery")
                    self.reason = ""
                    return "FIND_OBJECT"
                if any(c["name"] == "exec_motion" for c in calls) or any(
                    c["name"] == "plan_motion" for c in calls[:-1]
                ):
                    raise ToolError("EXC_PLAN_MUST_BE_LAST")
                resume = None
                transition = response.get("transition")
                if not calls:
                    if (
                        transition not in {"FIND_OBJECT", "FIND_PLACE"}
                        or self._last_empty_transition == transition
                    ):
                        raise ToolError(
                            "EXC_EMPTY_RECOVERY",
                            "Empty tool_calls cannot transition back to PLAN_* without executing a recovery tool (e.g. recov_reset_safe / recov_adjust_view) or re-detecting via FIND_OBJECT.",
                        )
                    self._validate_recovery_transition(transition)
                    ref = self.target_ref if transition == "FIND_OBJECT" else self.dest_ref
                    if ref in self.world.objects:
                        self.world.objects[ref].status = "stale"
                    if transition == "FIND_OBJECT":
                        self.target_ref = None
                    else:
                        self.dest_ref = None
                    self._last_empty_transition = transition
                else:
                    self._last_empty_transition = None
                if len(calls) > budget - used + 1:
                    raise ToolError("EXC_RECOVERY_BUDGET")
                ok = True
                for i, call in enumerate(calls):
                    if i:
                        used += 1
                    if call["name"] == "plan_motion":
                        if self.world.task_plan[self.step_index].action_desc == "planar_push":
                            return planning.defer_push(self, call["arguments"], transition)
                        if autonomy.complex_step(self):
                            raise ToolError("EXC_PLAN_MISMATCH", "Reobserve before joint selection")
                        resume = planning.validate_adoption(self, call["arguments"], transition)
                        version = self.world.scene_version
                        start_pose = self.adapter.get_arm_state(self.primary_arm_id).tcp_pose_world
                    result = self.dispatcher.call(call["name"], call.get("arguments", {}))
                    if result.get("error") == EpisodeBudgetExceeded.code:
                        raise EpisodeBudgetExceeded()
                    if result.get("error") == "EXC_EPISODE_TERMINATED":
                        self.reason = result.get("message", "EXC_EPISODE_TERMINATED")
                        return "SAFE_STOP"
                    if result.get("infra_crash"):
                        raise ToolError(
                            "EXC_INFRASTRUCTURE",
                            result.get("message", "API failure"),
                            infra_crash=True,
                        )
                    if not result["ok"]:
                        feedback = json.dumps(result, ensure_ascii=False)
                        planning.decision(
                            self, "recovery", "tool_failed", call=call, feedback=result
                        )
                        ok = False
                        break
                if ok and response.get("transition") is not None:
                    transition = response["transition"]
                    self._validate_recovery_transition(transition)
                    if resume:
                        if (
                            version != self.world.scene_version
                            or self.adapter.get_arm_state(self.primary_arm_id).tcp_pose_world
                            != start_pose
                        ):
                            raise ToolError("EXC_STALE_PLAN")
                        pid = result["data"]["plan_id"]
                        for waypoint in self.world.cached_plans[pid]:
                            self.core._check_pose(waypoint)
                        planning.check_progress(self, pid)
                        self.plan_id = pid
                        self.core.gate.seal(pid)
                        planning.decision(
                            self,
                            "recovery",
                            "adopt_plan",
                            plan_id=pid,
                            action_request_id=result["motion_audit"]["action_request_id"],
                            arguments=calls[-1]["arguments"],
                            resume=resume,
                            start_pose=start_pose,
                        )
                        transition = resume
                    else:
                        planning.decision(self, "recovery", "resume", resume=transition)
                    self.reason = ""
                    return transition
            except EpisodeBudgetExceeded as exc:
                self.reason = str(exc)
                break
            except Exception as exc:
                feedback = self.reason = str(exc)
                planning.decision(self, "recovery", "rejected", reason=feedback)
                if getattr(exc, "code", "").startswith(
                    ("EXC_SKILL", "EXC_UNSUPPORTED_CONSTRAINT", "EXC_INVALID_SKILL")
                ):
                    break
                if is_infrastructure_error(exc):
                    self.infra_crash = True
                    break
        if self.core.gate.uncertain:
            self.reason = "EXC_AUTH_UNKNOWN"
        elif self.token.is_cancelled and not self.infra_crash:
            self.reason = str(EpisodeBudgetExceeded())
        self.logger.append(
            ExceptionEscalationEvent(
                from_level="LLM_RECOVERY", to_level="SAFE_STOP", reason=self.reason or str(error)
            )
        )
        return "SAFE_STOP"

    @property
    def held_object_id(self):
        return next((k for k, v in self.world.objects.items() if v.status == "held"), None)

    def _transfer(self, action, key, scene):
        from .world_state import TrackedObject3D

        pick = action == "pick"
        held = self.held_object_id
        if not isinstance(key, str) or key not in scene or key == held or pick != (held is None):
            raise ToolError("EXC_INVALID_ARGS", "Check scene ID and held_object_id")
        core, arm = self.core, self.primary_arm_id
        self.world.objects[key] = TrackedObject3D(
            object_id=key, gt_entity_id=key, label=key, source_camera="agentview", **scene[key]
        )
        pid = core.plan_motion(arm, key, "grasp" if pick else "place")["plan_id"]
        try:
            core.gate.seal(pid)
            if pick:
                core.exec_gripper(arm, "open")
            core.exec_motion(arm, pid)
            core.gate.tool = {"name": action, "arguments": {"plan_id": pid}}
            if pick:
                core.capture_grasp_offset(key)
            core.exec_gripper(arm, "close" if pick else "open")
            core.lift(arm)
            if pick:
                core.verify_physical_state(arm, "agentview", "grasp", key)
        finally:
            self.world.cached_plans.pop(pid, None)
            core.plan_meta.pop(pid, None)
            core.gate.seals.pop(pid, None)
            if pick and self.held_object_id is None:
                self.world.grasp_offsets_tcp.pop(key, None)

    def _query_geometry(self, obs, points, synchronized):
        """Admit at most two reads of this exposure. Never invoke the actuator."""
        if self.queries_since_motion >= self.max_queries_per_motion:
            raise ToolError("LOCATE_QUERY_LIMIT", "Execute a physical action or stop")
        self.queries_since_motion += 1
        self.geometry_queries += 1
        self.dispatcher.total_calls += 1
        seq = obs["obs_seq"]
        try:
            names, single = query_points(points)
        except LocateError as exc:
            raise ToolError("EXC_INVALID_ARGS", exc.code) from exc
        try:
            if not synchronized or self.adapter._step_count != seq:
                raise LocateError("stale_observation")
            views = self.adapter.calibrated_views(obs["arms"], seq)
            location = locate_3d(views, points, obs_seq=seq)
        except LocateError as exc:
            rejected = dict(status="rejected", code=exc.code)
            location = dict(capture_id=str(seq), obs_seq=seq)
            location.update(rejected if single else {"points": dict.fromkeys(names, rejected)})
        results = {"0": location} if single else location["points"]
        successes = {k: v for k, v in results.items() if v["status"] == "accepted"}
        self.geometry_points_passed += len(successes)
        self.geometry_points_rejected += len(results) - len(successes)
        summary = {}
        if successes:
            summary = dict(capture_id=str(seq), obs_seq=seq)
            if single:
                summary.update(frame_id=location["frame_id"], xyz_m=location["xyz_m"])
            else:
                summary["points"] = {
                    k: dict(frame_id=v["frame_id"], xyz_m=v["xyz_m"]) for k, v in successes.items()
                }
        codes = [v["code"] for v in results.values() if v["status"] == "rejected"]
        return location, summary, codes

    def _decide(self):
        from harness_rua.llm.client import image_part

        core, arm = self.core, self.primary_arm_id
        scene = core.gt.scene() if core.gt else {}

        def measured():
            if self.adapter_actions:
                return self.adapter.measured_state()
            state = self.adapter.get_arm_state(arm)
            result = dict(
                tcp_pose_world=state.tcp_pose_world.model_dump(mode="json"),
                gripper_width_m=state.gripper_width_m,
            )
            if self.tool_level in (2, 3):
                result["held_object_id"] = self.held_object_id
            return result

        start = getattr(self.adapter, "_step_count", 0)
        obs = dict(
            instruction=self.world.instruction,
            previous=self.last_receipt,
            recent_history=self.decide_history,
            **measured(),
        )
        if self.geometry_enabled:
            obs.update(
                obs_seq=start,
                queries_remaining=self.max_queries_per_motion - self.queries_since_motion,
                motion_turns_remaining=self.max_motion_turns - self.motion_turns,
            )
        if core.gt:
            obs["objects"] = {
                k: dict(xyz=v["pose_world"].xyz, size_xyz=v["size_xyz"]) for k, v in scene.items()
            }
        self.logger.append(StateEnterEvent(state_id="DECIDE", snapshot=obs))
        if self.live:
            self.live.gate("state")
        cameras = self.adapter.profile.camera_ids
        first = self.adapter.get_camera_frame(cameras[0])
        if self.frame_callback:
            self.frame_callback("DECIDE", first.rgb)
        frames = [first, *(self.adapter.get_camera_frame(cam) for cam in cameras[1:])]
        content = [dict(type="text", text=json.dumps(obs)), *(image_part(f.rgb) for f in frames)]
        prefix = self.adapter.decide_prefix if self.adapter_actions else "decide"
        purpose = f"{prefix}_s{self.scaffolding_level}_t{self.tool_level}"
        if self.tool_level in (2, 3) and getattr(self.adapter, "macro_dof", 4) == 6:
            purpose += "_macro6"
        if self.geometry_enabled:
            purpose += "_triangulate"
        thought = ""
        action, args = "invalid", []
        location = summary = None
        core.gate.refresh()
        try:
            try:
                req = self.llm.complete([dict(role="user", content=content)], purpose=purpose)
            except ValueError as exc:
                raise ToolError("EXC_INVALID_JSON", "Expected one JSON object") from exc
            if self.token.is_cancelled:
                raise EpisodeBudgetExceeded()
            if not isinstance(req, dict) or not isinstance(req.get("action"), str):
                raise ToolError("EXC_INVALID_ARGS")
            action, args = req["action"], req.get("args")
            if not isinstance(req.get("thought", ""), str):
                raise ToolError("EXC_INVALID_ARGS")
            thought = req.get("thought", "")[:400]
            if (
                not {"action", "args"} <= set(req) <= {"action", "args", "thought"}
                or not isinstance(args, list)
                or self.action_arity.get(action) != len(args)
            ):
                raise ToolError("EXC_INVALID_ARGS")
            outcome = dict(status="success")
            if action == "locate_3d":
                location, summary, codes = self._query_geometry(
                    obs, args[0], all(f.timestamp == start for f in frames)
                )
                if SCHEMA_ERRORS.intersection(codes):
                    raise ToolError("EXC_INVALID_ARGS", "Malformed point or camera specification")
                if codes:
                    outcome = dict(
                        status="partial" if summary else "rejected",
                        code="LOCATE_" + codes[0].upper(),
                    )
            elif action == "stop":
                self.reason = "stop"
            else:
                core.gate.tool = dict(name=action, arguments={"args": args})
                self.dispatcher.total_calls += 1
                if self.adapter_actions:
                    if args[0] not in self.adapter.profile.arm_ids:
                        raise ToolError("EXC_INVALID_ARGS")
                    self.primary_arm_id = args[0]
                    if self.geometry_enabled:
                        self.motion_turns += 1
                    self.adapter.execute_decision(action, args, core.command)
                    if self.adapter.episode_terminated:
                        self.reason = "simulator_end"
                elif action in ("open", "close"):
                    core.exec_gripper(arm, action)
                elif action == "pose":
                    core.exec_pose(arm, *args)
                elif action == "step":
                    core.exec_step(arm, *args)
                elif action == "pick_place":
                    src, dst = args
                    if (
                        self.held_object_id is not None
                        or src == dst
                        or not all(isinstance(k, str) and k.strip() and k in scene for k in args)
                    ):
                        raise ToolError("EXC_INVALID_ARGS")
                    self._transfer("pick", src, scene)
                    if self.held_object_id != src:
                        raise ToolError("EXC_GRASP_UNCONFIRMED")
                    self._transfer("place", dst, scene)
                else:
                    self._transfer(action, args[0], scene)
            if outcome["status"] == "success":
                self.consecutive_errors = 0
        except Exception as exc:
            outcome = dict(
                status="error", code=getattr(exc, "code", type(exc).__name__), message=str(exc)
            )
            if (
                not isinstance(exc, ToolError)
                or exc.infra_crash
                or core.gate.uncertain
                or self.token.is_cancelled
                or exc.code
                in ("EXC_EPISODE_TERMINATED", "EXC_AUTH_UNKNOWN", "EXC_AUTH_STOPPED", "CANCELLED")
            ):
                raise
            self.consecutive_errors += 1
            if self.consecutive_errors >= 6:
                self.reason = "consecutive_errors"
        finally:
            core.gate.tool = {}
            if (
                self.adapter_actions
                and isinstance(args, list)
                and args
                and args[0] in self.adapter.profile.arm_ids
            ):
                arm_id = args[0]
                if self.adapter.truncated_by_sim_end:
                    self.reason = "simulator_end"
                    outcome.update(status="blocked", code="SIMULATOR_END", truncated_by_sim_end=True)
                outcome.update(
                    last_completed_stage=self.adapter.last_completed_stage[arm_id],
                    may_be_holding=self.adapter.may_be_holding[arm_id],
                )
            self.last_receipt = dict(
                action=action,
                args=args,
                **outcome,
                **measured(),
                control_steps=getattr(self.adapter, "_step_count", 0) - start,
            )
            if self.geometry_enabled:
                if action != "locate_3d" and self.last_receipt["control_steps"] > 0:
                    self.queries_since_motion = 0
                remaining = self.max_queries_per_motion - self.queries_since_motion
                self.last_receipt["queries_remaining"] = remaining
                if not remaining:
                    self.last_receipt["next_required"] = "physical action or stop"
                if location is not None:
                    self.last_receipt["location"] = location
            self.decide_history.append(
                dict(
                    turn=self.turn,
                    action=action,
                    args=args,
                    status=outcome["status"],
                    code=outcome.get("code"),
                )
            )
            if summary:
                self.decide_history[-1]["location"] = summary
            del self.decide_history[:-10]
            planning.decision(
                self,
                purpose,
                action,
                thought=thought,
                turn=self.turn,
                receipt=self.last_receipt,
                llm_calls=self.llm.calls,
                reason=self.reason,
            )
        return self.reason in ("stop", "consecutive_errors", "simulator_end")

    def run(self):
        turns = count(1) if self.geometry_enabled else range(1, self.max_turns + 1)
        for self.turn in turns:
            if not self.geometry_enabled and self.turn + self.extra_rounds > self.max_turns:
                self.reason = "Turn budget exceeded"
                self.state_id = "SAFE_STOP"
                break
            if getattr(self.adapter, "episode_terminated", False):
                if self.adapter_actions:
                    self.reason = "simulator_end"
                    break
                self.reason = "EXC_EPISODE_TERMINATED: Simulator episode horizon reached"
                self.state_id = "SAFE_STOP"
                break
            if self.core.gate.uncertain:
                self.reason = "EXC_AUTH_UNKNOWN"
                self.state_id = "SAFE_STOP"
                break
            if self.token.is_cancelled:
                self.reason = str(EpisodeBudgetExceeded())
                self.state_id = "SAFE_STOP"
                break
            if not self.use_decide:
                spec = self.states[self.state_id]
                self.dispatcher.state_id = self.state_id
                self.dispatcher.allowed_tools = spec.allowed_tools
                self.logger.append(
                    StateEnterEvent(
                        state_id=self.state_id,
                        is_checkpoint=spec.is_checkpoint,
                        snapshot=self.world.model_dump(mode="json"),
                    )
                )
                if self.live:
                    self.live.gate("state")
                if spec.is_checkpoint or self.frame_callback:
                    rgb = self.adapter.get_camera_frame(self.world.active_camera).rgb
                    if spec.is_checkpoint:
                        self.context.checkpoint(rgb)
                    if self.frame_callback:
                        self.frame_callback(self.state_id, rgb)
            try:
                if self.use_decide:
                    if self._decide():
                        break
                    if self.geometry_enabled and self.motion_turns >= self.max_motion_turns:
                        self.reason = "Turn budget exceeded"
                        self.state_id = "SAFE_STOP"
                        break
                    continue
                next_state = self._execute()
                if next_state == "DONE":
                    if len(self.world.task_plan) > 1:
                        check_prior(self)
                    if not completion.confirm(self):
                        next_state = "SAFE_STOP"
                if next_state != "SAFE_STOP" and next_state not in spec.next_states:
                    raise ToolError("EXC_INVALID_TRANSITION")
            except Exception as exc:
                self.reason = str(exc)
                if self.core.gate.uncertain:
                    self.reason = "EXC_AUTH_UNKNOWN"
                    self.state_id = "SAFE_STOP"
                    break
                self.infra_crash |= is_infrastructure_error(exc)
                if self.use_decide and self.infra_crash:
                    self.state_id = "SAFE_STOP"
                    raise
                if not self.infra_crash and (
                    isinstance(exc, EpisodeBudgetExceeded) or self.token.is_cancelled
                ):
                    self.reason = str(EpisodeBudgetExceeded())
                    self.state_id = "SAFE_STOP"
                    break
                # Never move again just because a terminal visual review failed.
                if self.physical_success:
                    self.state_id = "SAFE_STOP"
                    break
                next_state = (
                    self._recover(exc)
                    if not self.use_decide
                    and not self.infra_crash
                    and not self.token.is_cancelled
                    and self.world.task_plan
                    else "SAFE_STOP"
                )
            self.state_id = next_state
            if next_state in {"DONE", "SAFE_STOP"}:
                break
        else:
            self.reason = "Turn budget exceeded"
            self.state_id = "SAFE_STOP"
        self.push_intent = None
        if self.state_id == "SAFE_STOP":
            # Hold current target; do not initiate a new move or drop a held object.
            self.token.cancel()
            self.logger.append(
                StateEnterEvent(state_id="SAFE_STOP", snapshot={"reason": self.reason})
            )
        geometry = {}
        if self.geometry_enabled:
            geometry = dict(
                geometry_tool="triangulate",
                max_queries_per_motion=self.max_queries_per_motion,
                max_motion_turns=self.max_motion_turns,
                motion_turns=self.motion_turns,
                geometry_queries=self.geometry_queries,
                geometry_points_passed=self.geometry_points_passed,
                geometry_points_rejected=self.geometry_points_rejected,
            )
        return {
            **geometry,
            "extra_decision_rounds": self.extra_rounds,
            "autonomous_tools_enabled": self.autonomous_tools_enabled,
            "reasoning_skills_enabled": self.experience is not None,
            "physical_success": self.physical_success,
            "semantic_review": self.semantic_review,
            "harness_done": self.state_id == "DONE" and self.world.verified_done,
            "llm_calls": self.llm.calls,
            "tool_calls": self.dispatcher.total_calls,
            "recovery_triggers": self.recovery_triggers,
            "recovery_successes": self.recovery_successes,
            "reason": self.reason,
            "infra_crash": self.infra_crash,
            "budget_exhausted": self.reason == str(EpisodeBudgetExceeded())
            or (
                self.use_decide
                and (
                    self.reason == "Turn budget exceeded"
                    or (
                        getattr(self.adapter, "episode_terminated", False)
                        and (not self.adapter_actions or self.adapter.remaining_steps <= 0)
                    )
                )
            ),
        }
