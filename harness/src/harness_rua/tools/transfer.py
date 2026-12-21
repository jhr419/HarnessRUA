"""Payload clearance and contact-qualified end of a vertical placement."""

import numpy as np
from scipy.spatial.transform import Rotation

from harness_rua.core.types import ExecStatus

from .geometry import ceiling


def distance(xy, a, b):
    v = b - a
    t = np.clip((xy - a) @ v / max(v @ v, 1e-12), 0, 1)
    return np.linalg.norm(xy - a - t[..., None] * v, axis=-1)


def corridor(core, held, poses, current):
    from .tier1_core import ToolError

    profile = core.adapter.profile
    up, over, goal = poses
    a, b = (np.array(p.xyz[:2]) for p in (up, over))
    transform = core.tm.get_transform("arm_base", "world")
    obstacles = []
    points = None
    if core.gt:
        rows = [
            (e["pose_world"], e["size_xyz"])
            for e in core.adapter.list_gt_entities()
            if e["entity_id"] != held.gt_entity_id and "size_xyz" in e
        ]
    else:
        rows = [
            (o.pose_world, o.size_xyz)
            for o in core.world.objects.values()
            if o is not held and o.pose_valid and o.status != "stale"
        ]
        frame = core.adapter.get_camera_frame(profile.camera_ids[0])
        points = core.tm.depth_points(frame) @ transform[:3, :3].T + transform[:3, 3]
    for pose, size in rows:
        xyz = np.array(core.tm.transform_pose(pose, "arm_base").xyz)
        half = abs(transform[:3, :3]) @ np.asarray(size) / 2
        obstacles.append((xyz[:2], half[:2], xyz[2] + half[2]))
    offset = core.world.grasp_offsets_tcp.get(held.object_id)
    hang = held.size_xyz[2]
    lateral = 0.0
    if offset:
        offsets = [Rotation.from_quat(p.quat_xyzw).apply(offset.xyz) for p in (current, goal)]
        hang = max(0.0, max(held.size_xyz[2] / 2 - v[2] for v in offsets))
        lateral = max(np.linalg.norm(v[:2]) for v in offsets)
    span = max(0.09, core.adapter.get_arm_state().gripper_width_m, *held.size_xyz[:2])
    width = span / 2 + 0.035 + lateral
    if points is not None:
        # Only mask self points locally. An obstacle ahead may exceed the current TCP.
        near = np.linalg.norm(points[:, :2] - current.xyz[:2], axis=1) <= width
        points = points[~(near & (points[:, 2] >= current.xyz[2] - hang - 0.005))]

    def height(start, end):
        top = -np.inf
        for xy, half, z in obstacles:
            # Test the segment against a horizontally expanded AABB.
            delta = end - start
            low, high = 0.0, 1.0
            for i in range(2):
                extent = half[i] + width
                if abs(delta[i]) < 1e-9:
                    if abs(xy[i] - start[i]) > extent:
                        high = -1
                    continue
                t = (xy[i] - start[i] + np.array([-extent, extent])) / delta[i]
                low, high = max(low, min(t)), min(high, max(t))
            if low <= high:
                top = max(top, z)
        if points is not None and len(points):
            band = points[distance(points[:, :2], start, end) <= width, 2]
            if len(band):
                top = max(top, float(np.percentile(band, 95)))
        return max(profile.default_z_safe, top + hang + 0.045)

    def route(nodes):
        levels = []
        for start, end in zip(nodes, nodes[1:]):
            if profile.min_reach_xy and distance(np.zeros(2), start, end) < profile.min_reach_xy:
                return None
            cap = min(ceiling(profile, start), ceiling(profile, end)) - 0.00001
            required = height(start, end)
            if cap < required:
                return None
            levels.append(max(required, min(cap, up.xyz[2])))
        if levels[-1] <= goal.xyz[2] or levels[0] + 0.001 < current.xyz[2]:
            return None
        result = []
        for i, z in enumerate(levels):
            for xy in nodes[i : i + 2]:
                pose = up.model_copy(update={"xyz": (*xy, float(z))})
                if not profile.contains(pose, core.tm):
                    return None
                if not result or result[-1].xyz != pose.xyz:
                    result.append(pose)
        return result + [goal]

    direct = route([a, b])
    if direct:
        return direct
    for y in (0.0, 0.18, -0.18):
        node = np.array([np.sqrt(0.42**2 - y * y), y])
        detour = route([a, node, b])
        if detour:
            return detour
    raise ToolError("EXC_OUT_OF_WORKSPACE", "No reachable payload clearance corridor")


def settled(core, poses, meta, result):
    adapter = core.adapter
    if meta.get("phase") != "place":
        return False
    if result.status not in (ExecStatus.TIMEOUT, ExecStatus.COLLISION) or not meta.get(
        "final_descent"
    ):
        return False
    target = getattr(adapter, "motion_target", {})
    if (
        len(poses) < 2
        or target.get("waypoint_index") != len(poses) - 1
        or target.get("target_world") != poses[-1].model_dump(mode="json")
        or not getattr(adapter, "vertical_stall", False)
    ):
        return False
    if (
        not np.allclose(poses[-2].xyz[:2], poses[-1].xyz[:2])
        or poses[-2].xyz[2] <= poses[-1].xyz[2]
    ):
        return False
    held = core.world.objects.get(meta.get("held_ref"))
    dest = core.world.objects.get(meta.get("dest_ref"))
    if not held or held.status != "held" or not dest or not result.final_tcp_world:
        return False
    err = np.subtract(result.final_tcp_world.xyz, poses[-1].xyz)
    if not (
        np.linalg.norm(err[:2]) <= 0.022
        and 0 < err[2] <= 0.025
        and result.orientation_error_deg is not None
        and result.orientation_error_deg <= adapter.profile.orientation_tolerance_deg
    ):
        return False
    if not core.gt:
        return True
    owner = meta.get("support_owner")
    return bool(owner and held.gt_entity_id and adapter.vertical_support(held.gt_entity_id, owner))
