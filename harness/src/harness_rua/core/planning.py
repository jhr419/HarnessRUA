"""Scene evidence and validated edits to unfinished tasks."""

import json

import numpy as np

from harness_rua.core.event_log import DecisionEvent
from harness_rua.core.world_state import TaskStep
from harness_rua.llm.client import image_part
from harness_rua.llm.prompt_loader import render, task_guidance
from harness_rua.tools.tier1_core import ToolError


def decision(engine, purpose, action, **details):
    engine.logger.append(
        DecisionEvent(
            purpose=purpose,
            action=action,
            scene_version=engine.world.scene_version,
            details=details,
        )
    )


def scene_evidence(core, frame):
    core.adapter.sync_transforms(core.tm)
    base = core.tm.get_transform("arm_base", "world")
    result = dict(frame="arm_base", units="m", version=core.world.scene_version)
    arm = core.adapter.get_arm_state(core.adapter.profile.arm_ids[0])
    result["tcp"] = core.tm.transform_pose(arm.tcp_pose_world, "arm_base").model_dump(mode="json")
    result["gripper_width_m"] = arm.gripper_width_m
    profile = core.adapter.profile
    result["workspace"] = {
        k: getattr(profile, k)
        for k in (
            "workspace_min",
            "workspace_max",
            "min_reach_xy",
            "max_reach_xy",
            "min_x_base",
            "max_reach_3d",
        )
    }
    if not core.gt:
        # Image-aligned depth statistics. Never query the simulator in observation mode.
        depth = getattr(frame, "depth_m", None)
        if depth is not None:

            def median(patch):
                valid = patch[np.isfinite(patch) & (patch > 0) & (patch < 3)]
                return round(float(np.median(valid)), 3) if valid.size else None

            result["image_depth_medians_m"] = [
                [median(p) for p in np.array_split(row, 8, axis=1)]
                for row in np.array_split(depth, 8)
            ]
        return result
    scene = core.gt.scene()

    def xyz(e):
        return np.asarray(core.tm.transform_pose(e["pose_world"], "arm_base").xyz)

    def size(e):
        return abs(base[:3, :3]) @ e["size_xyz"]

    entities = {}
    for key, e in scene.items():
        info = dict(
            kind=e["category"], xyz=xyz(e).round(4).tolist(), size=size(e).round(4).tolist()
        )
        if "movable" in e:
            info["movable"] = e["movable"]
        if "joint_qpos" in e:
            info.update(joint=e["joint_qpos"], limits=e["joint_range"])
        if "outward_normal_base" in e and e.get("region_id") in scene:
            region = scene[e["region_id"]]
            travel = max(map(abs, e["joint_range"])) - e["joint_qpos"] * e["opening_sign"]
            delta = np.asarray(e["outward_normal_base"]) * travel
            a, b = xyz(region), xyz(e)
            lo = np.minimum(a - size(region) / 2, b - size(e) / 2) + np.minimum(delta, 0)
            hi = np.maximum(a + size(region) / 2, b + size(e) / 2) + np.maximum(delta, 0)
            risks = []
            for name, item in scene.items():
                if item.get("movable") and xyz(item)[2] < lo[2]:
                    center, half = xyz(item)[:2], size(item)[:2] / 2
                    if np.all(center + half >= lo[:2]) and np.all(center - half <= hi[:2]):
                        risks.append(name)
            info.update(
                region=e["region_id"],
                opening_delta=delta.round(4).tolist(),
                potential_overhead_obstructions_for=risks,
            )
        entities[key] = info
    if core.skills.enabled:
        from harness_rua.tools.task_skills import swept

        p = core.skills.params
        towards = -np.asarray(frame.cam_to_world[:2, 2])
        towards /= max(np.linalg.norm(towards), 1e-8)
        for k, e in scene.items():
            if not e.get("movable") or e["size_xyz"][2] >= min(e["size_xyz"][:2]) * p.flat_ratio:
                continue
            r = max(e["size_xyz"][:2]) / 2
            start = np.array(e["pose_world"].xyz[:2])
            boxes = [
                (key, np.array(v["pose_world"].xyz[:2]), np.array(v["size_xyz"][:2]) / 2)
                for key, v in scene.items()
                if key != k and v.get("movable")
            ]
            risks = {}
            for key, v in scene.items():
                if v.get("movable") is not False:
                    continue
                end = np.array(v["pose_world"].xyz[:2]) + towards * (
                    abs(towards) @ np.array(v["size_xyz"][:2]) / 2 + r + p.relative_margin
                )
                risks[key] = list(swept(start, end, r + p.push_clearance, boxes))
            entities[k]["push_blockers_to_front_of"] = risks
    result["entities"] = entities
    result["staging_supports"] = staging_supports(entities)
    for key, options in result["staging_supports"].items():
        result["staging_supports"][key] = [
            name
            for name in options
            if core.adapter.profile.contains(scene[name]["pose_world"], core.tm)
        ]
    return result


def add_views(engine, content, initial=False):
    cameras = list(dict.fromkeys([engine.world.active_camera, *engine.adapter.profile.camera_ids]))
    frame = engine.adapter.get_camera_frame(cameras[0])
    evidence = scene_evidence(engine.core, frame)
    engine.staging_supports = evidence.get("staging_supports", {})
    evidence["cameras_in_order"] = cameras
    content.append({"type": "text", "text": json.dumps(evidence)})
    if initial:
        content.append(
            {"type": "text", "text": render("foresight", task_skills=engine.core.skills.enabled)}
        )
    elif engine.core.skills.enabled:
        content.append({"type": "text", "text": task_guidance("scene_review")})
    for camera in cameras:
        content.append(
            image_part(
                frame.rgb if camera == cameras[0] else engine.adapter.get_camera_frame(camera).rgb
            )
        )


def parse_steps(raw, prefix=()):
    seen = {s.step_id: s for s in prefix}
    steps = []
    for data in raw:
        step = TaskStep.model_validate(data)
        if not step.step_id.strip() or step.step_id in seen:
            raise ToolError("EXC_INVALID_STEP_REFERENCE")
        if step.reuse_step_id is not None:
            ref = seen.get(step.reuse_step_id)
            if not ref or ref.action_desc != "pick_place" or step.action_desc != "pick_place":
                raise ToolError("EXC_INVALID_STEP_REFERENCE")
        step.completed = False
        step.bound_target = step.bound_dest = step.bound_direction = step.interaction_id = None
        seen[step.step_id] = step
        steps.append(step)
    if not steps:
        raise ToolError("EXC_EMPTY_TASK_PLAN")
    for step in steps:
        if (
            step.persistence == "temporary"
            and step.action_desc == "pick_place"
            and not any(s.reuse_step_id == step.step_id for s in steps)
        ):
            raise ToolError("EXC_UNUSED_TEMPORARY_STEP")
    return steps


def can_replan(engine):
    return (
        (engine.dynamic_review or getattr(engine, "autonomous_tools_enabled", False))
        and engine.replans < 3
        and not engine.core.engaged_interaction()
        and not any(o.status == "held" for o in engine.world.objects.values())
        and not any(s.completed for s in engine.world.task_plan[engine.step_index :])
    )


def revise(engine, response, purpose):
    if not can_replan(engine):
        raise ToolError("EXC_UNSAFE_REPLAN")
    plan = engine.world.task_plan
    prefix = plan[: engine.step_index]
    old = {s.step_id: s for s in plan[engine.step_index :]}
    new = parse_steps(response["remaining_steps"], prefix)
    check_staging(engine, new)
    ids = {s.step_id: s for s in new}
    if not old.keys() <= ids.keys() or len(new) > len(old) + 2:
        raise ToolError("EXC_GOAL_CHANGED")
    for s in new:
        if s.step_id not in old:
            if (
                s.persistence != "temporary"
                or s.action_desc != "pick_place"
                or s.reuse_step_id is not None
                or not any(
                    t.step_id in old
                    and t.reuse_step_id == s.step_id
                    and t.target_name == s.target_name
                    for t in new
                )
            ):
                raise ToolError("EXC_GOAL_CHANGED")
            continue
        prior = old[s.step_id]
        if any(
            getattr(prior, k) != getattr(s, k)
            for k in ("target_name", "dest_name", "action_desc", "direction", "persistence")
        ):
            raise ToolError("EXC_GOAL_CHANGED")
        if s.reuse_step_id != prior.reuse_step_id and (
            prior.reuse_step_id or s.reuse_step_id in old or s.reuse_step_id not in ids
        ):
            raise ToolError("EXC_GOAL_CHANGED")
    import re

    if re.search(
        r"\b(?:then|before|after|first|in order)\b|先|再|然后", engine.world.instruction, re.I
    ) and [s.step_id for s in new if s.step_id in old] != list(old):
        raise ToolError("EXC_GOAL_CHANGED")
    if new == list(old.values()):
        raise ToolError("EXC_NO_PROGRESS")
    engine.world.task_plan = prefix + new
    engine.target_ref = engine.dest_ref = engine.plan_id = None
    engine.world.verified_done = False
    engine.replans += 1
    decision(engine, purpose, "replan", previous=list(old.values()), accepted=new)


def consult(engine, messages, purpose):
    if getattr(engine, "autonomous_tools_enabled", False):
        from .autonomy import Decision, snapshot

        point = Decision(engine, snapshot(engine), purpose)
        point.rounds = getattr(engine, "point_rounds", 0)
        try:
            return point.consult(messages)
        finally:
            engine.point_rounds = point.rounds
    if getattr(engine, "experience", None):
        result = engine.experience.complete(engine, messages, purpose)
    else:
        result = engine.llm.complete(messages, purpose=purpose)
    if (
        "queries" in result
        or "candidate_id" in result
        or (purpose != "recovery" and result.get("tool_calls"))
    ):
        raise ToolError("EXC_UNAUTHORIZED_TOOL")
    return result


def begin_decision(engine):
    engine.point_rounds = 0
    if getattr(engine.core, "gate", None):
        engine.core.gate.refresh()
    if getattr(engine, "experience", None):
        engine.experience.rounds = 0


def review(engine):
    begin_decision(engine)
    payload = dict(
        instruction=engine.world.instruction,
        steps=[s.model_dump(mode="json") for s in engine.world.task_plan],
        allow_replan=can_replan(engine),
    )
    content = [{"type": "text", "text": json.dumps(payload)}]
    add_views(engine, content)
    response = consult(engine, [{"role": "user", "content": content}], "scene_review")
    choice = response.get("decision")
    decision(engine, "scene_review", "proposal", response=response)
    if choice == "continue":
        decision(
            engine,
            "scene_review",
            "continue",
            next_step=engine.world.task_plan[engine.step_index].step_id,
        )
    elif choice == "replan":
        revise(engine, response, "scene_review")
    elif choice == "stop":
        decision(engine, "scene_review", "stop")
        engine.reason = "Scene review requested safe stop"
        return "SAFE_STOP"
    else:
        raise ToolError("EXC_INVALID_REVIEW")
    return "FIND_OBJECT"


def validate_adoption(engine, args, transition):
    """Only hand off a freshly generated plan for this exact state, never a cached ID from the model."""
    engine._validate_recovery_transition(transition)
    step = engine.world.task_plan[engine.step_index]
    place = transition == "PLAN_PLACE_PATH"
    phase = (
        ("place" if place else "grasp") if step.action_desc == "pick_place" else step.action_desc
    )
    ref = engine.dest_ref if place else engine.target_ref
    if (
        transition not in {"PLAN_PLACE_PATH", "PLAN_GRASP_PATH"}
        or args.get("arm_id") != engine.primary_arm_id
        or args.get("phase") != phase
        or args.get("target_ref") != ref
        or (step.direction is not None and args.get("direction") != step.direction)
    ):
        raise ToolError("EXC_PLAN_MISMATCH")
    obj = engine.world.objects[ref]
    if not obj.pose_valid or obj.status == "stale":
        raise ToolError("EXC_STALE_PLAN")
    if place and (
        engine.target_ref not in engine.world.objects
        or engine.world.objects[engine.target_ref].status != "held"
    ):
        raise ToolError("EXC_OBJECT_DROPPED")
    if not place and any(o.status == "held" for o in engine.world.objects.values()):
        raise ToolError("EXC_UNSAFE_REGRASP")
    return "PLACE_EXECUTE" if place else "GRASP_EXECUTE"


def staging_supports(entities):
    """Named horizontal surfaces with footprint margin and no known overhead obstruction."""
    result = {}
    for key, item in entities.items():
        if not item.get("movable"):
            continue
        options = []
        required = np.asarray(item["size"][:2]) + 0.012
        for name, goal in entities.items():
            if goal["kind"] != "support_region" or goal.get("movable") or goal["size"][2] > 0.025:
                continue
            if np.any(np.asarray(goal["size"][:2]) < required):
                continue
            center = np.asarray(goal["xyz"])
            if any(
                other.get("movable")
                and other["xyz"][2] > center[2]
                and np.all(
                    np.abs(np.subtract(other["xyz"][:2], center[:2]))
                    < (required + other["size"][:2]) / 2
                )
                for other in entities.values()
            ):
                continue
            options.append(name)
        result[key] = options
    return result


def check_staging(engine, steps):
    if not engine.core.gt:
        return
    supports = getattr(engine, "staging_supports", {})
    for s in steps:
        if s.persistence == "temporary" and s.action_desc == "pick_place":
            if s.dest_name not in supports.get(s.target_name, []) or not any(
                later.reuse_step_id == s.step_id and later.target_name == s.target_name
                for later in steps
            ):
                raise ToolError(
                    "EXC_INVALID_STAGING",
                    f"Invalid temporary transfer {s.target_name} -> {s.dest_name}. Allowed supports: {supports}",
                )


def initial_plan(engine, messages):
    begin_decision(engine)
    if engine.core.skills.enabled and not engine.foresight:
        messages[-1]["content"].append(dict(type="text", text=task_guidance("foresight")))
    for attempt in range(2):
        result = consult(engine, messages, "init_plan")
        try:
            steps = parse_steps(result["task_plan"])
            if engine.foresight:
                check_staging(engine, steps)
            return steps, result
        except (ToolError, ValueError, KeyError) as exc:
            decision(engine, "init_plan", "rejected", reason=str(exc), response=result)
            if attempt or not engine.foresight:
                raise
            messages[-1]["content"].append(
                dict(type="text", text=render("plan_feedback", error=str(exc)))
            )


def check_progress(engine, pid):
    from .skills import motion_signature, prior_failure

    if prior_failure(engine.world.failure_memory, motion_signature(engine.core, pid)):
        decision(
            engine,
            "controller",
            "reject_repeat",
            plan_id=pid,
            action_request_id=engine.core.plan_meta.get(pid, {}).get("action_request_id"),
        )
        raise ToolError("EXC_NO_PROGRESS", "Previously failed trajectory")


def push_binding(engine, *, fresh=False):
    step = engine.world.task_plan[engine.step_index]

    def identity(ref):
        obj = engine.world.objects.get(ref)
        if not obj or not obj.pose_valid or obj.status == "stale":
            raise ToolError("EXC_STALE_PLAN")
        if fresh and obj.pose_version != engine.world.scene_version:
            raise ToolError("EXC_STALE_PLAN")
        return (ref, obj.gt_entity_id, obj.anchor_ref)

    return (
        step.step_id,
        step.target_name,
        step.dest_name,
        identity(engine.target_ref),
        identity(engine.dest_ref),
    )


def defer_push(engine, args, transition):
    """Defer semantic side only. Replanning requires both entities to be seen again."""
    if (
        transition not in {"FIND_OBJECT", "PLAN_PLACE_PATH"}
        or args.get("target_ref") != engine.dest_ref
        or args.get("arm_id") != engine.primary_arm_id
        or args.get("phase") != "place"
    ):
        raise ToolError("EXC_PLAN_MISMATCH")
    side = args.get("contact_side")
    if side not in ("left", "right") or set(args) - {
        "target_ref",
        "arm_id",
        "phase",
        "contact_side",
    }:
        raise ToolError(
            "EXC_MOTION_CONSTRAINT",
            "Reobserve before retrying a push. Supply contact_side only, no offset_xyz",
        )
    engine._validate_recovery_transition("FIND_OBJECT")
    if engine._is_holding_object():
        raise ToolError("EXC_UNSAFE_REGRASP")
    engine.push_intent = (push_binding(engine), side)
    if engine.plan_id:
        engine.core.plan_meta.setdefault(engine.plan_id, {})["revoked"] = True
        # Preserve the ID reservation, never reuse pre-observation waypoints.
        if engine.plan_id in engine.world.cached_plans:
            engine.world.cached_plans[engine.plan_id] = []
    engine.plan_id = None
    engine.world.objects[engine.target_ref].status = "stale"
    engine.world.objects[engine.dest_ref].status = "stale"
    decision(engine, "recovery", "deferred_push", binding=engine.push_intent[0], contact_side=side)
    return "FIND_OBJECT"


def consume_push(engine):
    intent, engine.push_intent = engine.push_intent, None
    if not intent:
        return {}
    binding, side = intent
    if binding != push_binding(engine, fresh=True) or engine.core.push_ref != engine.target_ref:
        raise ToolError("EXC_PLAN_MISMATCH", "Push binding changed after observation")
    return {"contact_side": side}
