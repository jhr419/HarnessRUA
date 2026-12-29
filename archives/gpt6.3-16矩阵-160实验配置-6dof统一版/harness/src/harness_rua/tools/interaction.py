"""Staged contact trajectories. Handles are constrained fixtures, not carried objects."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import InteractionPlan
from harness_rua.tools.contact import front_approach, partial_grip, recalibrate
from harness_rua.tools.tier1_core import ToolError


class InteractionTools:
    def __init__(self, core):
        self.core = core

    def plan(
        self,
        arm_id,
        target_ref,
        phase,
        direction=None,
        offset_xyz=None,
        travel_m=None,
        turn_degrees=None,
    ):
        core = self.core
        profile = core.adapter.profile
        if core.world.is_holding_object(
            core.adapter.get_arm_state(arm_id),
            min_width=profile.grasp_hold_min_width,
            max_width=profile.grasp_hold_max_width,
        ):
            raise ToolError(
                "EXC_OBJECT_HELD", "Place or release the carried object before interaction"
            )
        direction = direction or ("open" if phase == "pull_push" else "press")
        allowed = (
            {"open", "close", "push_forward", "push_back", "push_left", "push_right"}
            if phase == "pull_push"
            else {"press", "turn"}
        )
        if direction not in allowed:
            raise ValueError(f"Invalid direction {direction!r} for {phase}")
        core.adapter.sync_transforms(core.tm)
        obj = core.world.objects[target_ref]
        point = obj.handle_center_world if phase == "pull_push" else obj.lever_contact_world
        target = core.tm.transform_pose(Pose3D(xyz=point) if point else obj.pose_world, "arm_base")
        current = core.tm.transform_pose(
            core.adapter.get_arm_state(arm_id).tcp_pose_world, "arm_base"
        )
        offset = np.asarray(offset_xyz if offset_xyz is not None else (0, 0, 0), dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("Expected a finite offset 3-vector")
        contact = np.array(target.xyz) + offset
        safe = max(profile.default_z_safe, current.xyz[2], contact[2] + 0.08)
        quat = profile.default_grasp_quat_xyzw

        def pose(xyz, orientation=None):
            if orientation is None:
                orientation = quat
            return Pose3D(xyz=tuple(xyz), quat_xyzw=tuple(orientation), frame_id="arm_base")

        front_width = None
        approach = [pose((current.xyz[0], current.xyz[1], safe), current.quat_xyzw)]
        if phase == "pull_push":
            panel = direction in {"open", "close"}
            measured = core.world.objects[target_ref].outward_normal_base if panel else None
            opening_axis = np.asarray(measured or profile.interaction_open_axis_base, dtype=float)
            if abs(opening_axis[2]) > 1e-8 or np.linalg.norm(opening_axis[:2]) < 1e-8:
                raise ValueError("The configured pull axis must be horizontal and nonzero")
            opening_axis = opening_axis / np.linalg.norm(opening_axis)
            front = core.world.objects[target_ref].front_offset_m
            if direction == "open" and measured is not None and front is not None:
                contact += opening_axis * (front - 0.009)
            axes = {
                "open": opening_axis,
                "close": -opening_axis,
                "push_forward": np.array([1.0, 0, 0]),
                "push_back": np.array([-1.0, 0, 0]),
                "push_left": np.array([0, 1.0, 0]),
                "push_right": np.array([0, -1.0, 0]),
            }
            axis = axes[direction]
            retreat_axis = axis if direction == "open" else -axis
            if panel:
                # Straddle the bar along the panel normal using the shorter symmetric yaw.
                base = Rotation.from_quat(quat)
                closing = base.apply(profile.gripper_closing_axis_tcp)
                yaw = (
                    math.atan2(opening_axis[1], opening_axis[0])
                    + (0 if direction == "open" else math.pi / 2)
                    - math.atan2(closing[1], closing[0])
                )
                quat = (Rotation.from_euler("z", math.remainder(yaw, math.pi)) * base).as_quat()
            precontact = contact + retreat_axis * (0.12 if panel else profile.interaction_retreat_m)
            approach.append(pose((precontact[0], precontact[1], safe)))
            if direction == "open":
                above = np.array([0.0, 0.0, 0.035])
                approach.extend([pose(precontact + above), pose(contact + above)])
            else:
                approach.append(pose(precontact))
            approach.append(pose(contact))
            if (
                direction == "open"
                and hasattr(core.adapter, "set_contact_width")
                and (
                    obj.handle_center_world
                    or "drawer" in obj.label.lower()
                    or "handle" in obj.label.lower()
                )
            ):
                approach, front_width = front_approach(core, obj, contact, opening_axis)
                contact = np.array(approach[-1].xyz)
                quat = approach[-1].quat_xyzw
            travel = profile.interaction_stroke_m if travel_m is None else travel_m
            if not np.isfinite(travel) or not 0 < travel <= 0.3:
                raise ValueError("Horizontal travel must be in (0, 0.3] meters")
            count = max(1, math.ceil(travel / 0.01))
            stroke = [pose(contact + axis * travel * f) for f in np.linspace(0, 1, count + 1)[1:]]
            end = np.array(stroke[-1].xyz)
            retreat_point = end + retreat_axis * (0.08 if panel else profile.interaction_retreat_m)
            retreat = [pose(retreat_point), pose((retreat_point[0], retreat_point[1], safe))]
        else:
            approach += [
                pose((contact[0], contact[1], safe)),
                pose((contact[0], contact[1], contact[2] + 0.08)),
                pose(contact),
            ]
            if direction == "press":
                travel = profile.interaction_press_depth_m if travel_m is None else travel_m
                if not np.isfinite(travel) or not 0 < travel <= 0.03:
                    raise ValueError("Press travel must be in (0, 0.03] meters")
                count = max(1, math.ceil(travel / 0.004))
                stroke = [
                    pose(contact - np.array([0, 0, travel * f]))
                    for f in np.linspace(0, 1, count + 1)[1:]
                ]
            else:
                angle = profile.interaction_turn_yaw_deg if turn_degrees is None else turn_degrees
                if not np.isfinite(angle) or not 0 < abs(angle) <= 90:
                    raise ValueError("Turn angle must have magnitude in (0, 90] degrees")
                pivot = contact
                axis = np.array([0.0, 0.0, 1.0])
                if obj.hinge_pivot_world and obj.lever_contact_world:
                    anchor = core.tm.transform_pose(Pose3D(xyz=obj.hinge_pivot_world), "arm_base")
                    if np.linalg.norm(np.subtract(target.xyz[:2], anchor.xyz[:2])) > 0.012:
                        pivot = np.asarray(anchor.xyz)
                        axis = core.tm.get_transform("arm_base", "world")[:3, :3] @ np.asarray(
                            obj.hinge_axis_world or (0, 0, 1)
                        )
                        angle = (55 if turn_degrees is None else angle) * obj.opening_sign
                count = max(1, math.ceil(abs(angle) / 5))
                stroke = [
                    pose(
                        pivot
                        + Rotation.from_rotvec(axis * np.deg2rad(angle * f)).apply(contact - pivot),
                        (
                            Rotation.from_rotvec(axis * np.deg2rad(angle * f))
                            * Rotation.from_quat(quat)
                        ).as_quat(),
                    )
                    for f in np.linspace(0, 1, count + 1)[1:]
                ]
            retreat = [pose((*stroke[-1].xyz[:2], safe), stroke[-1].quat_xyzw)]
        waypoints = [core.tm.transform_pose(p, "world") for p in approach + stroke + retreat]
        for waypoint in waypoints:
            core._check_pose(waypoint)
        plan_id = f"plan_{len(core.world.cached_plans)}"
        core.world.cached_plans[plan_id] = waypoints
        core.world.last_interaction_plan_id = None
        core.world.interaction_plans[plan_id] = InteractionPlan(
            phase=phase,
            direction=direction,
            target_ref=target_ref,
            camera_id=core.world.active_camera,
            contact_index=len(approach) - 1,
            stroke_start=len(approach),
            retreat_start=len(approach) + len(stroke),
            front_width_m=front_width,
            grip_before_contact=direction not in {"open", "turn"},
        )
        core._interaction_reference_rgbs[plan_id] = core.adapter.get_camera_frame(
            core.world.active_camera
        ).rgb.copy()
        return {
            "plan_id": plan_id,
            "num_waypoints": len(waypoints),
            "front_width_m": front_width,
            "contact": waypoints[len(approach) - 1].model_dump(),
            "phase": phase,
            "direction": direction,
            "travel_m": travel if direction != "turn" else None,
            "turn_degrees": angle if direction == "turn" else None,
        }

    def execute(self, arm_id, plan_id):
        core = self.core
        if core.engaged_interaction() is not None:
            raise ToolError(
                "EXC_INTERACTION_ENGAGED", "Release the existing contact before restarting"
            )
        profile = core.adapter.profile
        if core.world.is_holding_object(
            core.adapter.get_arm_state(arm_id),
            min_width=profile.grasp_hold_min_width,
            max_width=profile.grasp_hold_max_width,
        ):
            raise ToolError("EXC_OBJECT_HELD", "Cannot start contact while carrying an object")
        plan = core.world.interaction_plans[plan_id]
        if plan.executed:
            raise ToolError(
                "EXC_INTERACTION_ALREADY_EXECUTED", "Re-plan before repeating an interaction"
            )
        poses = core.world.cached_plans[plan_id]
        plan.released = False
        core.world.last_interaction_plan_id = None
        actions = []
        total = 0

        def gripper(action):
            nonlocal total
            result = core.exec_gripper(arm_id, action)
            total += result.get("substeps", 0)
            actions.append({"stage": "gripper", "action": action, "result": result})

        def move(stage, targets):
            nonlocal total
            options = {}
            if stage == "stroke" and plan.front_width_m:
                options["pos_tol_m"] = 0.006
            if stage == "stroke" and plan.phase == "press_turn":
                options = dict(getattr(core.adapter, "contact_control", {}))
                if plan.direction == "press" and options:
                    options["pos_tol_m"] = 0.003
                elif options and not core.gt:
                    options["xy_tol_m"] = 0.025
            core.record_segment(stage, targets)
            result = core.command("follow_waypoints", arm_id, targets, **options)
            total += result.substeps
            actions.append({"stage": stage, "result": result.model_dump(mode="json")})
            if not result.success:
                if (
                    stage == "handle_contact"
                    and result.status.value in {"COLLISION", "TIMEOUT"}
                    and result.final_tcp_world is not None
                ):
                    goal = targets[-1]
                    tcp = result.final_tcp_world
                    outward = np.subtract(poses[plan.contact_index - 2].xyz, goal.xyz)
                    outward /= np.linalg.norm(outward)
                    residual = np.subtract(tcp.xyz, goal.xyz)
                    gap = float(residual @ outward)
                    transverse = np.linalg.norm(residual - gap * outward)
                    angle = (
                        Rotation.from_quat(tcp.quat_xyzw).inv() * Rotation.from_quat(goal.quat_xyzw)
                    ).magnitude()
                    if 0 <= gap < 0.038 and transverse < 0.015 and angle < np.deg2rad(8):
                        actions[-1].update(contact_engaged=True, normal_gap_m=gap)
                        return gap
                raise ToolError(
                    result.status.value, f"Interaction {stage}: {result.message}", execution=result
                )

        obj = core.world.objects[plan.target_ref]
        meta = core.plan_meta.get(plan_id, {})
        if meta.get("feature") == "hinged_door":
            gripper("close")
            move("approach", poses[: plan.stroke_start])
            plan.engaged = True
            core.world.active_interaction_plan_id = plan_id
            # The lever is offset from the panel. Stop at a measured joint end
            # instead of forcing a blocked wrist through the overtravel margin.
            stroke = poses[plan.stroke_start : plan.retreat_start]
            if core.gt:
                for waypoint in stroke:
                    move("stroke", [waypoint])
                    if core.gt.interaction(obj, plan.direction).achieved:
                        actions[-1]["joint_endpoint_reached"] = True
                        break
            else:
                move("stroke", stroke)
            move("retreat", poses[plan.retreat_start :])
            gripper("open")
            move("settle", [poses[-1]])
            plan.executed = True
            core.world.last_interaction_plan_id = plan_id
            return dict(meta, status="SUCCESS", actions=actions, substeps=total)
        gripper("open")
        if plan.front_width_m:
            total += partial_grip(core, arm_id, plan.front_width_m, actions)
        end = plan.contact_index if plan.grip_before_contact else plan.stroke_start
        stroke = poses[plan.stroke_start : plan.retreat_start]
        if plan.direction == "open" and not plan.front_width_m:
            move("approach", poses[: plan.contact_index])
            gap = move("handle_contact", [poses[plan.contact_index]])
            if gap:
                # Skip commanded points behind the measured contact to avoid pushing back in.
                point = poses[plan.contact_index]
                stroke = [p for p in stroke if np.linalg.norm(np.subtract(p.xyz, point.xyz)) > gap]
                if not stroke:
                    raise ToolError("EXC_NO_PULL_TRAVEL")
        else:
            move("approach", poses[:end])
        plan.engaged = True
        core.world.active_interaction_plan_id = plan_id
        core.world.objects[plan.target_ref].status = "engaged"
        gripper("close")
        if plan.grip_before_contact:
            move("contact", poses[plan.contact_index : plan.stroke_start])
        measured = core.adapter.get_arm_state(arm_id).tcp_pose_world
        turn = plan.direction == "turn"
        if plan.front_width_m or turn:
            pivot = obj.hinge_pivot_world if turn else None
            if turn and pivot is None:
                # Without an observed pivot rotate compliantly about the measured TCP.
                pivot = measured.xyz
            stroke = recalibrate(poses[plan.contact_index], stroke, measured, pivot)
            for point in stroke:
                core._check_pose(point)
            actions.append(
                dict(
                    stage="recalibrate",
                    measured_tcp=measured.model_dump(),
                    pivot=pivot,
                    first_goal=stroke[0].model_dump(),
                )
            )
            poses[plan.stroke_start : plan.retreat_start] = stroke
        if core.gt and obj.joint_qpos is not None and (plan.front_width_m or turn):
            for point in stroke:
                try:
                    move("stroke", [point])
                except ToolError as exc:
                    # Stop driving a joint at its limit, but never mask a collision.
                    if (
                        exc.code != "TIMEOUT"
                        or not core.gt.interaction(obj, plan.direction).achieved
                    ):
                        raise
                    actions[-1]["joint_limit_reached"] = True
                    break
                q = core.gt.live(obj)["joint_qpos"]
                actions[-1]["joint_qpos"] = q
                stop = 0.65 if turn else 0.95 * max(map(abs, obj.joint_range or (0.16, 0)))
                if q * obj.opening_sign >= stop:
                    break
        else:
            move("stroke", stroke)
        if plan.front_width_m:
            total += partial_grip(core, arm_id, plan.front_width_m, actions)
            loc = core.adapter.get_arm_state(arm_id).tcp_pose_world
            axis = np.subtract(stroke[-1].xyz, measured.xyz)
            axis /= np.linalg.norm(axis)
            away = np.array(loc.xyz) + 0.085 * axis
            retreat = [
                loc.model_copy(update={"xyz": tuple(away + [0, 0, dz])})
                for dz in (0.015, max(0.215, poses[-1].xyz[2] - away[2]))
            ]
            for point in retreat:
                core._check_pose(point)
            poses[plan.retreat_start :] = retreat
            move("retreat", retreat)
            gripper("open")
            # Opening can cause drift in delta control. Re-seat the unloaded wrist.
            move("settle", [retreat[-1]])
        elif turn and hasattr(core.adapter, "set_contact_width"):
            # Release before lifting, but avoid spreading into the burner until clear.
            total += partial_grip(core, arm_id, 0.04, actions)
            loc = core.adapter.get_arm_state(arm_id).tcp_pose_world
            poses[-1] = loc.model_copy(update={"xyz": (*loc.xyz[:2], poses[-1].xyz[2])})
            core._check_pose(poses[-1])
            move("retreat", [poses[-1]])
            gripper("open")
            move("settle", [poses[-1]])
        else:
            gripper("open")
            if turn:
                loc = core.adapter.get_arm_state(arm_id).tcp_pose_world
                poses[-1] = loc.model_copy(update={"xyz": (*loc.xyz[:2], poses[-1].xyz[2])})
                core._check_pose(poses[-1])
            move("retreat", poses[plan.retreat_start :])
        plan.executed = True
        core.world.last_interaction_plan_id = plan_id
        return {
            "status": "SUCCESS",
            "substeps": total,
            "actions": actions,
            "phase": plan.phase,
            "direction": plan.direction,
        }

    def verify(self, arm_id, camera_id, target_ref, direction=None):
        core = self.core
        core.world.verified_done = False
        plan_id = core.world.last_interaction_plan_id
        plan = core.world.interaction_plans.get(plan_id)
        if plan is None or not plan.executed or plan.target_ref != target_ref:
            raise ToolError("EXC_INTERACTION_NOT_EXECUTED")
        if direction is not None and direction != plan.direction:
            raise ToolError("EXC_INTERACTION_DIRECTION_MISMATCH")
        arm = core.adapter.get_arm_state(arm_id)
        core.adapter.sync_transforms(core.tm)
        tcp = core.tm.transform_pose(arm.tcp_pose_world, "arm_base")
        profile = core.adapter.profile
        retreat_goal = core.tm.transform_pose(core.world.cached_plans[plan_id][-1], "arm_base")
        tolerance = profile.position_tolerance_m
        if (
            core.engaged_interaction() is not None
            or not plan.released
            or arm.gripper_width_m < profile.grasp_hold_max_width
            or tcp.xyz[2] < max(profile.default_z_safe, retreat_goal.xyz[2]) - tolerance
            or np.linalg.norm(np.subtract(tcp.xyz, retreat_goal.xyz)) > tolerance
        ):
            raise ToolError(
                "EXC_NOT_SAFE_DONE", "Release and retreat before interaction verification"
            )
        verifier = getattr(core.detector, "verify_interaction", None)
        if not core.gt and verifier is None:
            raise ToolError("EXC_INTERACTION_VERIFICATION_UNAVAILABLE")
        frame = core.adapter.get_camera_frame(camera_id)
        obj = core.world.objects[target_ref]
        if not core.gt and core.plan_meta.get(plan_id, {}).get("feature") == "hinged_door":
            from .observed_geometry import verify_depth

            verify_depth(obj, core.door_depth, frame, core.skills.params.depth_change)
        result = (
            core.gt.interaction(obj, plan.direction)
            if core.gt
            else verifier(
                frame,
                obj.label,
                plan.phase,
                plan.direction,
                reference_rgb=core._interaction_reference_rgbs.get(plan_id),
                reference_camera_id=plan.camera_id,
                instruction=core.world.instruction,
            )
        )
        if not result.achieved or result.confidence < 0.3:
            raise ToolError("EXC_INTERACTION_UNCONFIRMED", result.note)
        # A moved fixture can invalidate its interior/support regions and nearby objects.
        # Preserve references for logs, but require fresh perception for the next transfer.
        for observed in core.world.objects.values():
            if observed.status == "observed":
                observed.status = "stale"
        core.world.scene_version += 1
        obj.status = "interacted"
        obj.pose_valid = False
        if core.gt:
            live = core.gt.live(obj)
            if obj.interaction_origin is None:
                obj.interaction_origin = obj.pose_world
                obj.interaction_joint_origin = obj.joint_qpos
            obj.joint_qpos = live.get("joint_qpos", obj.joint_qpos)
            obj.bbox_1000 = None
            obj.camera_to_world = None
            # Keep the original joint value for end-of-task displacement verification.
            for field in (
                "pose_world",
                "center_pose_world",
                "handle_center_world",
                "lever_contact_world",
                "grasp_pose_world",
            ):
                if field in live:
                    setattr(obj, field, live[field])
            obj.pose_valid = True
            obj.pose_version = core.world.scene_version
        core.world.verified_done = True
        return {
            "verified": True,
            "mode": "interact",
            "direction": plan.direction,
            "confidence": result.confidence,
            "note": result.note,
            "gripper_width_m": arm.gripper_width_m,
            "tcp_height_m": tcp.xyz[2],
        }
