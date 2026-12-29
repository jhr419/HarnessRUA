"""Task-family routing and waypoint synthesis in world coordinates.

No task IDs or asset names. Coordinates cross the arm-base boundary only for
reach, clearance and wrist orientation. Retreat paths are checked before motion.
"""

import math
import re

import numpy as np
from scipy.spatial.transform import Rotation

from harness_rua.core.skills import SkillContext
from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import InteractionPlan

from .geometry import yaw_for_axis
from .tier1_core import ToolError
from .transfer import distance


def unit(x):
    norm = np.linalg.norm(x)
    if norm < 1e-7:
        raise ToolError("EXC_INVALID_REFERENCE_FRAME", "degenerate horizontal axis")
    return np.asarray(x) / norm


def perp(a):
    return np.array([-a[1], a[0]])


def axes(o):
    x, y = o.size_xyz[:2]
    axis = unit(o.wide_axis_world or ((1, 0) if x >= y else (0, 1)))
    wide, thin = o.obb_xy or (max(x, y), min(x, y))
    return axis, wide, thin


def is_flat(obj, p):
    _, _, width = axes(obj)
    return width > p.narrow_slot_max_m and obj.size_xyz[2] < p.flat_ratio * width


def route_step(core, step, obj):
    core.push_ref = None
    core.slot_hint = None
    if not core.skills.enabled:
        if step.action_desc == "planar_push":
            step.action_desc = "pull_push"
            step.direction = "push_forward"
        return
    if obj.movable is False or (obj.category or "").startswith("articulated"):
        if step.action_desc == "planar_push":
            raise ToolError("EXC_INVALID_ARGS", "Cannot slide a fixed fixture")
        return
    if not step.dest_name:
        return
    if step.action_desc == "pull_push" or (
        step.action_desc == "pick_place"
        and (
            is_flat(obj, core.skills.params)
            or re.search(r"\b(push|slide)\b", core.world.instruction, re.I)
            and len(core.world.task_plan) == 1
        )
    ):
        step.action_desc = "planar_push"
        step.direction = None
    if step.action_desc == "planar_push":
        core.push_ref = obj.object_id


def slot_candidate(obj, p):
    return axes(obj)[2] <= p.narrow_slot_max_m


def narrow(obj, dest, p):
    if not dest or dest.category != "container_region" or dest.enclosed_overhead:
        return False
    _, width, opening = axes(dest)
    _, wide, thin = axes(obj)
    return (
        0 < thin <= opening <= p.narrow_slot_max_m
        and wide <= width
        and (thin <= p.thin_ratio * wide or obj.size_xyz[2] > dest.size_xyz[2])
    )


def pose(xyz, q):
    return Pose3D(xyz=tuple(xyz), quat_xyzw=tuple(q))


def safe_z(core):
    return core.tm.transform_pose(
        Pose3D(xyz=(0, 0, core._safe_height()), frame_id="arm_base"), "world"
    ).xyz[2]


def wrist(core, axis=None):
    q = (
        yaw_for_axis(core, axis)
        if axis is not None
        else core.adapter.profile.default_grasp_quat_xyzw
    )
    return core.tm.transform_pose(
        Pose3D(xyz=(0, 0, 0), quat_xyzw=q, frame_id="arm_base"), "world"
    ).quat_xyzw


def reachable(core, path):
    return all(core.adapter.profile.contains(g, core.tm) for g in path)


def save(core, ref, phase, feature, reason, path, retreat=(), **extra):
    for g in [*path, *retreat]:
        core._check_pose(g)
    sel = core.skills.select(SkillContext(phase, ref, feature, reason))
    pid = f"plan_{len(core.world.cached_plans)}"
    meta = dict(sel, entity_ref=ref, phase=phase, **extra)
    if retreat:
        rid = pid + "_exit"
        core.world.cached_plans[rid] = list(retreat)
        core.plan_meta[rid] = dict(meta, stage="release_retreat")
        meta["exit_plan"] = rid
    core.world.cached_plans[pid] = path
    core.plan_meta[pid] = meta
    return dict(meta, plan_id=pid, num_waypoints=len(path), tcp_goal=path[-1].model_dump())


def swept(a, b, r, obstacles):
    """Segment against inflated horizontal boxes (slab intersection)."""
    for name, xy, half in obstacles:
        lo, hi = 0.0, 1.0
        for i, d in enumerate(b - a):
            gap = xy[i] - a[i]
            extent = half[i] + r
            if abs(d) < 1e-9:
                if abs(gap) > extent:
                    hi = -1
            else:
                t = (gap + np.array([-extent, extent])) / d
                lo, hi = max(lo, min(t)), min(hi, max(t))
        if lo <= hi:
            yield name


def obstacles(core, obj):
    if core.gt:
        for key, e in core.gt.scene().items():
            if key != obj.gt_entity_id and "movable" in e:
                yield key, np.array(e["pose_world"].xyz[:2]), np.array(e["size_xyz"][:2]) / 2
    else:
        for key, o in core.world.objects.items():
            if key != obj.object_id and not o.anchor_ref and o.pose_valid:
                yield key, np.array(o.pose_world.xyz[:2]), np.array(o.size_xyz[:2]) / 2


def push(core, obj, dest, contact_side=None):
    p = core.skills.params
    start = np.array(obj.pose_world.xyz[:2])
    end = np.array(dest.pose_world.xyz[:2])
    r = max(obj.size_xyz[:2]) / 2
    bottom = (
        obj.support_z if obj.support_z is not None else obj.pose_world.xyz[2] - obj.size_xyz[2] / 2
    )
    z = bottom + np.clip(p.push_height_fraction * obj.size_xyz[2], p.push_z_min, p.push_z_max)
    safe = safe_z(core)
    boxes = list(obstacles(core, obj))
    clouds = None
    if not core.gt:
        points = core.tm.depth_points(core.adapter.get_camera_frame(obj.source_camera))
        clouds = points[
            (points[:, 2] > bottom + p.push_z_min)
            & (np.linalg.norm(points[:, :2] - start, axis=1) > r + p.push_clearance),
            :2,
        ]

    def segment(a, b):
        u = unit(b - a)
        entry = a - u * (r + p.push_backoff_m)
        goal = b - u * (r + p.push_finger)
        back = goal - u * p.push_retreat
        q = wrist(core, perp(u))
        path = [
            pose((*xy, h), q)
            for xy, h in [(entry, safe), (entry, z), (goal, z), (back, z), (back, safe)]
        ]
        if (
            not reachable(core, path)
            or any(swept(a, b, r + p.push_clearance, boxes))
            or any(swept(entry, goal, p.push_finger, boxes))
        ):
            return None
        if clouds is not None and np.any(distance(clouds, a, b) < r + p.push_clearance):
            return None
        return path

    path = None if contact_side else segment(start, end)
    if not path and not any(swept(end, end, r + p.push_clearance, boxes)):
        lateral = perp(unit(end - start))

        def relays():
            fractions = sorted(
                np.arange(p.dogleg_fraction_step, 1, p.dogleg_fraction_step),
                key=lambda t: abs(t - 0.5),
            )
            for shift in np.arange(
                p.dogleg_step, p.dogleg_limit + p.dogleg_step / 2, p.dogleg_step
            ):
                for sign in (1, -1):
                    for fraction in fractions:
                        yield start + (end - start) * fraction + sign * lateral * shift
            # A small first nudge can free the rear contact face in a tight corner.
            fine = np.arange(p.dogleg_step, 0, -p.dogleg_resolution_m)
            along = unit(end - start)
            for forward in fine:
                for shift in fine:
                    for sign in (1, -1):
                        yield start + along * forward + sign * lateral * shift

        for middle in relays():
            if contact_side:
                # Entry lies behind the push direction. Left is +90 degrees about world Z.
                side = float(lateral @ unit(start - middle))
                if side * (1 if contact_side == "left" else -1) < 0.25:
                    continue
            first = segment(start, middle)
            second = segment(middle, end) if first else None
            if second and core.adapter.profile.contains(pose((*middle, z), wrist(core)), core.tm):
                path = first + second
                break
    if not path:
        if contact_side:
            from .motion_request import MotionRequest

            MotionRequest.reject(
                ["contact_side"],
                f"{contact_side} blocked; clear obstacles or try the opposite side",
            )
        err = ToolError(
            "EXC_NO_SAFE_CORRIDOR",
            f"No reachable clear push corridor. Straight sweep obstacles: {list(swept(start, end, r + p.push_clearance, boxes))}",
        )
        err.skill = core.skills.select(
            SkillContext("push", obj.object_id, "planar_push", f"transfer r={r:.3f}m, blocked")
        )
        raise err
    return save(
        core,
        obj.object_id,
        "push",
        "planar_push",
        f"planar transfer r={r:.3f}m, {len(path) // 5} segment(s)",
        path,
        grip_before_contact=True,
        dest_ref=dest.object_id,
        contact=path[1].model_dump(),
        contact_side=contact_side,
    )


def door_radius(o):
    if o.hinge_pivot_world is None or o.lever_contact_world is None:
        return 0
    return np.linalg.norm(np.subtract(o.lever_contact_world[:2], o.hinge_pivot_world[:2]))


def door(core, obj, phase, direction, request=None):
    p = core.skills.params
    r = door_radius(obj)
    if (
        not core.skills.enabled
        or r <= 0
        or (r < p.hinged_door_min_radius_m and obj.category != "articulated_door")
        or abs((obj.hinge_axis_world or (0, 0, 1))[2]) < p.vertical_axis_min
    ):
        return
    if request:
        request.check(door=True)
        if (phase, direction) not in {
            ("pull_push", "open"),
            ("pull_push", "close"),
            ("press_turn", "turn"),
            ("pull_push", None),
            ("press_turn", None),
        }:
            request.reject(["direction"], "hinge requires open, close or turn")
    if obj.joint_qpos is None or not obj.joint_range:
        raise ToolError("EXC_NOT_FOUND", "Door angle unavailable")
    opening = direction == "open"
    endpoint = (
        max(obj.joint_range, key=abs)
        if opening
        else (obj.closed_qpos if obj.closed_qpos is not None else min(obj.joint_range, key=abs))
    )
    sign = np.sign((obj.hinge_axis_world or (0, 0, 1))[2])
    sweep = (endpoint - obj.joint_qpos) * sign
    sense = np.sign(sweep) or sign * obj.opening_sign * (1 if opening else -1)
    pivot = np.array(obj.hinge_pivot_world, dtype=float)
    pivot[2] = obj.lever_contact_world[2]
    ray = unit(np.subtract(obj.lever_contact_world[:2], pivot[:2]))
    tangent = sense * perp(ray)
    pre = pivot[:2] + ray * r * p.door_radial_fraction - tangent * p.door_backoff
    q = wrist(core, ray)
    path = [pose((*pre, safe_z(core)), q), pose((*pre, pivot[2]), q)]
    # Offset the pushing finger behind the plane; every stroke point has equal radius.
    radial = np.r_[ray * r * p.door_radial_fraction - tangent * p.push_finger, 0]
    angle = min(abs(np.rad2deg(sweep)) + p.door_overtravel_deg, p.door_max_deg)
    executed_angle = 0.0
    for a in np.linspace(0, angle, math.ceil(angle / p.door_step_deg) + 1):
        rot = Rotation.from_euler("z", sense * a, degrees=True)
        g = pose(pivot + rot.apply(radial), (rot * Rotation.from_quat(q)).as_quat())
        if not reachable(core, [g]):
            if a >= abs(np.rad2deg(sweep)):
                break
            raise ToolError("EXC_OUT_OF_WORKSPACE", "Door arc outside envelope")
        executed_angle = float(sense * a)
        path.append(g)
    exit_idx = len(path)
    relative = Rotation.from_quat(path[-1].quat_xyzw) * Rotation.from_quat(q).inv()
    outward = -relative.apply(np.r_[tangent, 0])
    back = np.asarray(path[-1].xyz) + outward * p.door_retreat
    path.extend(
        [pose(back, path[-1].quat_xyzw), pose((*back[:2], safe_z(core)), path[-1].quat_xyzw)]
    )
    result = save(
        core,
        obj.object_id,
        "interact",
        "hinged_door",
        f"vertical hinge R={r:.3f}m, sweep={sweep:.3f}rad",
        path,
        grip_before_contact=True,
        contact=path[2].model_dump(),
        direction=direction or "close",
        turn_degrees=executed_angle,
    )
    pid = result["plan_id"]
    camera = core.world.active_camera
    core.world.interaction_plans[pid] = InteractionPlan(
        phase=phase,
        direction=direction or "close",
        target_ref=obj.object_id,
        camera_id=camera,
        contact_index=1,
        stroke_start=2,
        retreat_start=exit_idx,
        grip_before_contact=True,
    )
    frame = core.adapter.get_camera_frame(camera)
    core._interaction_reference_rgbs[pid] = frame.rgb.copy()
    if not core.gt:
        core.door_depth = frame.depth_m.copy()
    return result


def pack(core, held, dest):
    """Place on the freest side of a shared support; never modify the fixture."""
    if not core.skills.enabled or dest.category != "support_region":
        return None
    center = np.array((dest.center_pose_world or dest.pose_world).xyz)
    half = np.array(dest.size_xyz[:2]) / 2
    occupied = []
    for s in core.world.task_plan:
        if not s.completed or s.bound_target not in core.world.objects:
            continue
        other = core.world.objects[s.bound_target]
        if other.object_id == held.object_id or other.status != "placed":
            continue
        xy = np.array((core.gt.live(other)["pose_world"] if core.gt else other.pose_world).xyz[:2])
        if np.all(abs(xy - center[:2]) <= half):
            occupied.append((xy, min(other.size_xyz[:2]) / 2))
    if not occupied:
        return None

    def gap(d):
        return min(np.linalg.norm(center[:2] + d - xy) - r for xy, r in occupied)

    inset = np.maximum(half - core.skills.params.packing_inset_m, 0)
    candidates = [
        inset * np.array(x)
        for x in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]
    ]
    for d in sorted(candidates, key=lambda d: np.linalg.norm(d)):
        if gap(d) >= min(held.size_xyz[:2]) / 2 - core.skills.params.packing_slack:
            best = max((v for v in candidates if np.linalg.norm(v) <= np.linalg.norm(d)), key=gap)
            return best
    raise ToolError("EXC_NO_SAFE_CORRIDOR", "No free support footprint")


def check_release(core, request, held, dest, center, extent, retreat=None):
    """Recheck a changed descent and exit against known neighboring bounds."""
    protected = {s.bound_target for s in core.world.task_plan if s.completed}
    for other in core.world.objects.values():
        if other.object_id in {dest.object_id, held.object_id} or other.anchor_ref:
            continue
        if not other.pose_valid or other.status == "stale":
            if other.object_id in protected:
                request.reject(["offset_xyz"], "reobserve protected object first")
            continue
        pos = np.asarray(other.pose_world.xyz)
        half = np.asarray(other.size_xyz) / 2
        if pos[2] + half[2] < center[2] - extent[2] / 2:
            continue
        if np.all(abs(center[:2] - pos[:2]) < extent[:2] / 2 + half[:2]):
            request.reject(["offset_xyz"], "occupied descent area; reobserve")
        if retreat is not None:
            a, b = retreat
            if any(swept(a[:2], b[:2], 0.015, [(other.object_id, pos[:2], half[:2])])):
                return False
    return True


def special_place(core, held, dest, request=None):
    p = core.skills.params
    axis, width, thin = axes(dest)
    h = held.size_xyz[2]
    diameter = max(held.size_xyz[:2])
    center = np.array((dest.center_pose_world or dest.pose_world).xyz)
    offset = core.world.grasp_offsets_tcp.get(held.object_id, Pose3D(xyz=(0, 0, 0)))
    safe = safe_z(core)

    def tcp(point, q):
        return point - Rotation.from_quat(q).apply(offset.xyz)

    cradle = (
        dest.category == "support_region"
        and h >= p.elongated_aspect_min * diameter
        and width >= p.cradle_aspect_min * thin
        and thin > 0
    )
    if request and (dest.enclosed_overhead or narrow(held, dest, p) or cradle):
        request.yaw(False)
        delta = request.vector(core.tm, "world")
        if np.any(delta):
            if dest.enclosed_overhead or narrow(held, dest, p):
                request.reject(["offset_xyz"], "constrained aperture; recenter or reobserve")
            axial = axis @ delta[:2]
            if (
                abs(delta[2]) > 1e-8
                or abs(perp(axis) @ delta[:2]) > 1e-8
                or abs(axial) + h / 2 + p.release_gap > width / 2
            ):
                request.reject(
                    ["offset_xyz"], "unsupported release; use an in-bounds axial displacement"
                )
            center += delta
            extent = np.r_[abs(axis) * h + abs(perp(axis)) * diameter, diameter]
            check_release(core, request, held, dest, center, extent)
    if dest.enclosed_overhead:
        if not dest.open_outward_normal_base:
            raise ToolError("EXC_NOT_FOUND", "Missing opening direction")
        n = unit(
            (core.tm.get_transform("world", "arm_base")[:3, :3] @ dest.open_outward_normal_base)[:2]
        )
        floor = center[2] - dest.size_xyz[2] / 2
        # Pitch toward the mouth's interior so the wrist stays on the outside.
        # Account for both the resulting payload envelope and the rotated grasp offset.
        down = Rotation.from_quat(wrist(core))
        # Offset orientation maps the held object's recorded world axes into TCP.
        payload = down * Rotation.from_quat(offset.quat_xyzw)
        extent = abs(payload.inv().apply(np.r_[n, 0])[:2]) @ held.size_xyz[:2]
        for angle in np.arange(0, p.cavity_pitch_limit_deg + 1e-8, p.cavity_pitch_step_deg):
            pitch = np.deg2rad(angle)
            projected = h * np.cos(pitch) + extent * np.sin(pitch)
            center[2] = floor + projected / 2 + p.release_gap
            q = (Rotation.from_rotvec(np.r_[perp(n), 0] * pitch) * down).as_quat()
            goal = tcp(center, q)
            entry = goal.copy()
            entry[2] += p.cavity_bottom_gap - p.release_gap
            top = max(
                entry[2] + p.wrist_margin * np.cos(pitch), floor + projected + p.cavity_bottom_gap
            )
            if top <= floor + dest.size_xyz[2]:
                break
        else:
            raise ToolError("EXC_NO_SAFE_CORRIDOR", "Insufficient headroom")
        outside = entry.copy()
        half_depth = (abs(n @ axis) * width + abs(n @ perp(axis)) * thin) / 2
        outside[:2] += n * (half_depth + p.cavity_preentry_margin_m)
        path = [pose((*outside[:2], safe), q), pose(outside, q), pose(entry, q), pose(goal, q)]
        retreat = [pose((*outside[:2], goal[2]), q), pose((*outside[:2], safe), q)]
        return save(
            core,
            dest.object_id,
            "place",
            "side_cavity",
            f"roof, outward={n.round(3).tolist()}, pitch={angle:g}deg",
            path,
            retreat,
        )
    if narrow(held, dest, p):
        q = wrist(core, perp(axis))
        rim = center[2] + dest.size_xyz[2] / 2
        center[2] = rim + h / 2 - min(p.slot_depth, dest.size_xyz[2] - p.release_gap)
        goal = tcp(center, q)
        goal[2] = max(goal[2], rim + p.slot_clearance)
        if goal[2] + Rotation.from_quat(q).apply(offset.xyz)[2] - h / 2 >= rim:
            raise ToolError("EXC_NO_SAFE_CORRIDOR", "Insufficient exposed length")
        high = pose((*goal[:2], max(safe, goal[2] + h)), q)
        return save(
            core,
            dest.object_id,
            "place",
            "narrow_slot_insert",
            f"opening={thin:.4f}m, thin={axes(held)[2]:.4f}m",
            [high, pose(goal, q)],
            [high],
        )
    if cradle:
        choices = []
        for a in [axis, -axis]:
            tilt = Rotation.from_rotvec(np.r_[perp(a), 0] * np.deg2rad(p.cradle_tilt_deg))
            q = (tilt * Rotation.from_quat(wrist(core, perp(a)))).as_quat()
            goal = tcp(center, q)
            high = pose((*goal[:2], max(safe, goal[2] + p.high_clearance)), q)
            back = goal + p.cradle_retreat * np.r_[a, 0]
            path = [high, pose(goal, q)]
            retreat = [pose(back, q), pose((*back[:2], high.xyz[2]), q)]
            if (
                request
                and np.any(delta)
                and not check_release(core, request, held, dest, center, extent, (goal, back))
            ):
                continue
            if reachable(core, path + retreat):
                # The folded-back wrist can collide with the base even with a valid TCP.
                wrist_xyz = goal + Rotation.from_quat(q).apply([0, 0, -p.wrist_length_m])
                wrist_pose = pose(wrist_xyz, q)
                radius = np.linalg.norm(core.tm.transform_pose(wrist_pose, "arm_base").xyz[:2])
                if reachable(core, [wrist_pose]):
                    choices.append((abs(radius - p.preferred_radius_m), path, retreat))
        if not choices:
            if request and np.any(delta):
                request.reject(
                    ["offset_xyz"], "release or retreat obstructed; reduce axial displacement"
                )
            raise ToolError("EXC_OUT_OF_WORKSPACE", "Neither cradle orientation reachable")
        _, path, retreat = min(choices, key=lambda t: t[0])
        return save(
            core,
            dest.object_id,
            "place",
            "oriented_cradle",
            f"H/D={h / diameter:.2f}, L/W={width / thin:.2f}",
            path,
            retreat,
        )
