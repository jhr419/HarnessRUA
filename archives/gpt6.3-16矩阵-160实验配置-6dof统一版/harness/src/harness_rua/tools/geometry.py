"""Geometric grasp candidates. All scene inputs are in world coordinates."""

import numpy as np
from scipy.spatial.transform import Rotation

from harness_rua.core.types import Pose3D


def section_feature(centers, radii, lo, hi, params, closing_axis):
    # Horizontal slices through the oriented collision boxes. radii contains
    # the three rotated half-edge vectors, not a world-aligned bounding box.
    height = hi[2] - lo[2]
    half = np.abs(radii).sum(axis=2)
    if height < 0.035 or len(centers) < 3:
        return {}
    mask = (centers[:, 2] + half[:, 2] > hi[2] - 0.012) & (half[:, 2] > 0.01)
    wall = centers[mask, :2]
    if len(wall) >= 7:
        # Robust circle fit rejects a protruding side handle.
        center = np.median(wall, axis=0)
        for _ in range(4):
            dist = np.linalg.norm(wall - center, axis=1)
            fit = wall[
                np.abs(dist - np.median(dist))
                < max(0.005, np.percentile(abs(dist - np.median(dist)), 65) + 1e-6)
            ]
            if len(fit) < 5:
                break
            center = np.linalg.lstsq(
                2 * (fit - fit.mean(0)), (fit**2).sum(1) - (fit**2).sum(1).mean(), rcond=None
            )[0]
        relative = wall - center
        dist = np.linalg.norm(relative, axis=1)
        radius = np.median(dist)
        ring = relative[np.abs(dist - radius) < 0.005]
        angles = np.sort(np.arctan2(ring[:, 1], ring[:, 0]))
        # Require a hollow core, not a set of facets around a solid block.
        core = centers[mask, :2]
        blocked = np.any(np.all(np.abs(core - center) < half[mask, :2], axis=1))
        if (
            0.029 < radius < 0.09
            and len(ring) >= 7
            and not blocked
            and np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max() < 1.35
        ):
            ext = centers[:, :2] - center
            handle = ext[np.linalg.norm(ext, axis=1) > radius + 0.012]
            direction = None
            if len(handle) and np.linalg.norm(handle.mean(0)) > 0.01:
                direction = tuple(handle.mean(0) / np.linalg.norm(handle.mean(0)))
            depth = 0.008 if height < 0.08 else 0.014
            grasp = Pose3D(xyz=(*(center + radius * closing_axis[:2]), hi[2] - depth))
            return dict(
                grasp_feature="rim",
                rim_radius=float(radius),
                rim_center=tuple(center),
                handle_direction=direction,
                grasp_pose_world=grasp,
            )
    lower = centers[:, 2] - half[:, 2] < lo[2] + 0.4 * height
    if (
        not lower.any()
        or np.max(
            (centers[lower] + half[lower]).max(0)[:2] - (centers[lower] - half[lower]).min(0)[:2]
        )
        <= params.wide_limit
    ):
        return {}
    for frac in (0.78, 0.70, 0.85, 0.60):
        z = lo[2] + frac * height
        active = abs(centers[:, 2] - z) <= half[:, 2]
        if active.sum() < 2:
            continue
        xy = centers[active, :2]
        axis = np.linalg.eigh(np.cov(xy.T))[1][:, 0]
        along = np.array([-axis[1], axis[0]])
        origin = np.average(
            xy,
            axis=0,
            weights=np.maximum(1e-10, np.linalg.norm(radii[active], axis=1).prod(axis=1)),
        )
        # Test only material overlapping the finger pads along the long axis.
        span = np.abs(radii[active, :2].transpose(0, 2, 1) @ along).sum(1)
        at_pad = abs((xy - origin) @ along) < span + 0.011
        if not at_pad.any():
            continue
        projection = xy[at_pad] @ axis
        extent = np.abs(radii[active, :2].transpose(0, 2, 1) @ axis).sum(1)[at_pad]
        left, right = min(projection - extent), max(projection + extent)
        if 0.015 < right - left < params.narrow_limit:
            xy_goal = origin + ((left + right) / 2 - origin @ axis) * axis
            return dict(
                grasp_feature="section",
                axis_world=tuple(axis),
                grasp_pose_world=Pose3D(xyz=(*xy_goal, z)),
            )
    # A protruding central grip may start above the upper body. Require
    # usable exposed height and clearance from surrounding collision boxes.
    tops = centers[:, 2] + half[:, 2]
    peak = int(np.argmax(tops))
    exposure = hi[2] - np.delete(tops, peak).max()
    grip = centers[peak, :2]
    if exposure > 0.014 and np.linalg.norm(grip - np.median(centers[:, :2], axis=0)) < 0.025:
        axis = np.linalg.eigh(np.cov(centers[:, :2].T))[1][:, 0]
        span = 2 * abs(radii[peak, :2].T @ axis).sum()
        if 0.01 < span < params.narrow_limit:
            return dict(
                grasp_feature="section",
                axis_world=tuple(axis),
                grasp_pose_world=Pose3D(xyz=(*grip, hi[2] - min(0.012, exposure - 0.005))),
            )
    return {}


def yaw_for_axis(core, axis):
    profile = core.adapter.profile
    default = Rotation.from_quat(profile.default_grasp_quat_xyzw)
    current = default.apply(profile.gripper_closing_axis_tcp)
    desired = core.tm.get_transform("arm_base", "world")[:2, :2] @ axis
    delta = np.arctan2(*desired[::-1]) - np.arctan2(*current[1::-1])
    yaw = (delta + np.pi / 2) % np.pi - np.pi / 2
    return tuple((Rotation.from_euler("z", yaw) * default).as_quat())


def rim_options(core, obj, scene, points=None):
    profile = core.adapter.profile
    center = np.array(obj.rim_center)
    base = core.tm.get_transform("world", "arm_base")[:2, 3]
    start = np.arctan2(*(base - center)[::-1])
    nominal = np.asarray(obj.grasp_pose_world.xyz[:2]) - center
    start_angles = [np.arctan2(*nominal[::-1])]
    n = core.skills.params.rim_sectors
    options = []
    for a in start_angles + [start + 2 * np.pi * i / n for i in range(n)]:
        axis = np.array([np.cos(a), np.sin(a)])
        if obj.handle_direction and axis @ obj.handle_direction > 0.55:
            continue
        xy = center + axis * obj.rim_radius
        z = obj.grasp_pose_world.xyz[2]
        pose = Pose3D(xyz=(*xy, z))
        if not profile.contains(pose, core.tm):
            continue
        # An oriented palm and two open finger pads sweep upwards from contact.
        across = np.array([-axis[1], axis[0]])
        clearance = 0.07
        for offset, up, wide, deep in [
            (0, 0.055, 0.075, 0.039),
            (0.045, -0.01, 0.011, 0.013),
            (-0.045, -0.01, 0.011, 0.013),
        ]:
            p = xy + axis * offset
            for k, e in scene.items():
                if (
                    k == obj.gt_entity_id
                    or e.get("category") == "container_region"
                    and "body_origin" not in e
                ):
                    continue
                if "size_xyz" not in e:
                    continue
                half = np.array(e["size_xyz"]) / 2
                pos = e["pose_world"].xyz
                if pos[2] + half[2] < z + up:
                    continue
                rel = np.subtract(pos[:2], p)
                # Separating axes of the pad rectangle and obstacle AABB.
                gap = max(
                    abs(rel @ axis) - abs(axis) @ half[:2] - wide,
                    abs(rel @ across) - abs(across) @ half[:2] - deep,
                    max(abs(rel) - half[:2] - abs(axis) * wide - abs(across) * deep),
                )
                clearance = min(clearance, gap)
            if points is not None:
                diff = points[points[:, 2] > z + up, :2] - p
                if len(diff):
                    clearance = min(
                        clearance,
                        float(np.maximum(abs(diff @ axis) - wide, abs(diff @ across) - deep).min()),
                    )
        # Preserve the default yaw in open space.
        options.append((clearance, pose, tuple(axis)))
    return sorted(options, key=lambda o: -o[0])


def ceiling(profile, xy):
    limit = profile.workspace_max[2]
    if profile.max_reach_3d:
        limit = min(
            limit, profile.z_shoulder + np.sqrt(max(0, profile.max_reach_3d**2 - np.dot(xy, xy)))
        )
    return limit


def footprint(points):
    """Minimum-area horizontal OBB, independent of world yaw."""
    import cv2

    rect = cv2.minAreaRect(np.ascontiguousarray(np.asarray(points)[:, :2], dtype=np.float32))
    (_, _), (w, h), angle = rect
    yaw = np.deg2rad(angle + (90 if h > w else 0))
    return dict(
        obb_xy=(max(w, h), min(w, h)), wide_axis_world=(float(np.cos(yaw)), float(np.sin(yaw)))
    )
