"""Estimate fixture geometry from calibrated pixels. Never query the GT adapter."""

import re

import numpy as np

from harness_rua.core.types import Pose3D
from harness_rua.llm.client import image_part
from harness_rua.llm.prompt_loader import render

from .geometry import footprint
from .task_skills import perp, unit
from .tier1_core import ToolError


def surface_point(frame, pixel):
    x = np.asarray(pixel, dtype=float)
    if x.shape != (2,) or not np.all((0 <= x) & (x <= 1000)):
        raise ToolError("EXC_NOT_FOUND", "Invalid normalized landmark")
    h, w = frame.depth_m.shape
    u, v = np.rint(x * [w - 1, h - 1] / 1000).astype(int)
    patch = frame.depth_m[max(v - 1, 0) : v + 2, max(u - 1, 0) : u + 2]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if not valid.size:
        raise ToolError("EXC_NOT_FOUND", "Missing landmark depth")
    point = np.linalg.solve(frame.K, [u, v, 1]) * np.median(valid)
    return frame.cam_to_world[:3, :3] @ point + frame.cam_to_world[:3, 3]


def landmarks(core, obj, frame, kind):
    client = getattr(core.detector, "client", None)
    if not client:
        raise ToolError("EXC_NOT_FOUND", "No fixture landmark detector")
    content = [
        dict(type="text", text=render("fixture_landmarks", label=obj.label)),
        image_part(frame.rgb),
    ]
    data = client.complete([dict(role="user", content=content)], purpose="fixture_landmarks")
    if kind == "cavity" and data.get("kind") == "open_top":
        return
    if data.get("kind") != kind:
        raise ToolError("EXC_NOT_FOUND", "Fixture geometry is uncertain")
    p = core.skills.params

    def point(key):
        return surface_point(frame, data.get(key))

    if kind == "hinge":
        pivot, edge, latch = map(point, ("pivot", "edge", "latch"))
        ray = edge[:2] - pivot[:2]
        if np.linalg.norm(ray) < p.hinged_door_min_radius_m:
            raise ToolError("EXC_NOT_FOUND", "Short observed hinge radius")
        origin = unit(latch[:2] - pivot[:2])
        q = float(np.arctan2(ray @ perp(origin), ray @ origin))
        sign = data.get("opening_sign")
        if sign not in (-1, 1):
            raise ToolError("EXC_NOT_FOUND", "Unknown hinge handedness")
        obj.category = "articulated_door"
        obj.hinge_pivot_world = tuple(pivot)
        obj.lever_contact_world = tuple(edge)
        obj.hinge_axis_world = (0.0, 0.0, 1.0)
        obj.closed_qpos = 0.0
        obj.joint_qpos = q
        obj.opening_sign = sign
        obj.joint_range = tuple(sorted((0.0, sign * np.deg2rad(p.observed_open_deg))))
        return
    left, right, back, lintel = map(point, ("left", "right", "back", "lintel"))
    front = (left + right) / 2
    a = unit(right[:2] - left[:2])
    n = perp(a)
    n *= np.sign((front - back)[:2] @ n)
    depth = (front - back)[:2] @ n
    height = lintel[2] - front[2]
    width = np.linalg.norm((right - left)[:2])
    if not (depth > 0 and p.roof_min <= height <= p.roof_max):
        raise ToolError("EXC_NOT_FOUND", "Invalid aperture")
    obj.size_xyz = (*(abs(a) * width + abs(n) * depth), height)
    obj.obb_xy = (max(width, depth), min(width, depth))
    obj.wide_axis_world = tuple(a if width >= depth else n)
    obj.center_pose_world = Pose3D(xyz=front + np.r_[-n * depth / 2, height / 2])
    obj.enclosed_overhead = True
    obj.open_outward_normal_base = tuple(
        core.tm.get_transform("arm_base", "world")[:3, :3] @ np.r_[n, 0.0]
    )


def observe(core, obj, frame, box):
    points, _ = core.tm._extract_foreground_points(frame, box)
    if obj.support_z is not None and core.lookup_role == "target":
        raised = points[points[:, 2] > obj.support_z + core.skills.params.release_gap]
        if len(raised) >= 5:
            points = raised
    shape = footprint(points)
    obj.obb_xy = shape["obb_xy"]
    obj.wide_axis_world = shape["wide_axis_world"]
    text = obj.label.lower().replace("_", " ")
    if core.lookup_role == "destination":
        if re.search(
            r"\b(slot|compartment|caddy|contain|interior|inside|cavity|heating|oven|microwave)\b",
            text,
        ):
            obj.category = "container_region"
            if (
                re.search(r"\b(cavity|heating|oven|microwave|enclosed|roofed|interior)\b", text)
                and "drawer" not in text
            ):
                landmarks(core, obj, frame, "cavity")
        else:
            obj.category = "support_region"
    elif core.lookup_role == "target" and "door" in text and "drawer" not in text:
        landmarks(core, obj, frame, "hinge")


def verify_depth(obj, before, frame, threshold):
    if (
        before is None
        or frame.depth_m.shape != before.shape
        or obj.source_camera != frame.camera_id
        or not obj.bbox_1000
        or not np.allclose(obj.camera_to_world, frame.cam_to_world, atol=0.01)
    ):
        raise ToolError("EXC_INTERACTION_UNCONFIRMED", "No comparable panel depths")
    h, w = before.shape
    x, y, r, b = np.rint(np.clip(obj.bbox_1000, 0, 1000) * [w, h, w, h] / 1000).astype(int)
    pre, post = before[y:b, x:r], frame.depth_m[y:b, x:r]
    valid = np.isfinite(pre) & np.isfinite(post) & (pre > 0) & (post > 0)
    if not valid.any() or np.percentile(abs(pre[valid] - post[valid]), 90) < threshold:
        raise ToolError("EXC_INTERACTION_UNCONFIRMED", "Insufficient panel depth change")


def rim_fit(tm, frame, box, radius):
    """Fit the upper contour only with broad angular coverage and a consistent scale."""
    points, _ = tm._extract_foreground_points(frame, box)
    xy = points[points[:, 2] >= np.percentile(points[:, 2], 85) - 0.003, :2]
    if len(xy) < 20:
        return None
    # Trim outliers (finger pads, edges of a neighbouring support).
    for _ in range(3):
        design = np.column_stack((2 * xy, np.ones(len(xy))))
        x, y, _ = np.linalg.lstsq(design, (xy**2).sum(axis=1), rcond=None)[0]
        delta = xy - [x, y]
        dist = np.linalg.norm(delta, axis=1)
        r = np.median(dist)
        mask = abs(dist - r) < max(0.004, r * 0.12)
        if mask.sum() < max(15, len(xy) * 0.55):
            return None
        xy = xy[mask]
    angles = np.sort(np.arctan2(delta[mask, 1], delta[mask, 0]))
    if (
        np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max() > np.pi / 2
        or not 0.7 * radius < r < 1.4 * radius
    ):
        return None
    return (float(x), float(y))


def held_offset(core, tracked, tcp, camera_id, prior):
    wrist = "robot0_eye_in_hand"
    views = list(
        dict.fromkeys(
            [
                v
                for v in (wrist, camera_id, *core.adapter.profile.camera_ids)
                if v in core.adapter.profile.camera_ids or v == camera_id
            ]
        )
    )
    core.attachment_views = []
    for view in views:
        audit = dict(source=view, uncertainty="invalid calibration")
        core.attachment_views.append(audit)
        frame = core.adapter.get_camera_frame(view)
        if (
            frame.camera_id != view
            or not np.isfinite(frame.cam_to_world).all()
            or not np.isfinite(frame.K).all()
            or abs(np.linalg.det(frame.K)) < 1e-9
        ):
            continue
        anchor = core.tm.project_world_to_pixel_1000(tcp, frame)
        core.focus_camera, core.focus_anchor = view, anchor
        desc = render("verify_held", tracked_label=tracked.label, anchor=anchor)
        detection = core.detector.detect(frame, desc, purpose="verify_held")
        audit.update(confidence=detection.confidence, uncertainty="no reliable detection or depth")
        if not detection.found or detection.bbox is None or detection.confidence < 0.3:
            if "multiple" in detection.note.lower():
                break
            continue
        box = detection.bbox
        try:
            center = core.tm.estimate_object_center(frame, box)
            fit = (
                rim_fit(core.tm, frame, box, tracked.rim_radius)
                if tracked.rim_radius and view == wrist
                else None
            )
        except ValueError:
            continue
        if fit:
            center = center.model_copy(update=dict(xyz=(*fit, center.xyz[2])))
        measured = core.tm.transform_pose(center, "ee_tcp")
        audit.update(
            measured=measured.model_dump(mode="json"),
            delta_m=np.subtract(measured.xyz, prior.xyz).tolist() if prior else None,
            uncertainty="RGB-D center estimate",
            rim_fit=fit is not None,
        )
        if prior is None:
            return measured
        delta = np.subtract(measured.xyz, prior.xyz)
        if abs(delta[2]) > max(0.04, tracked.size_xyz[2]) or np.linalg.norm(delta[:2]) >= 0.03:
            continue
        if tracked.grasp_feature == "rim":
            if fit is None:
                return prior
            return prior.model_copy(update=dict(xyz=(*measured.xyz[:2], prior.xyz[2])))
        return measured
    raise ToolError("EXC_GRASP_UNCONFIRMED", "No consistent attachment observation")


def stable_center(core, frame, box, tracked, center, goal, limit):
    """Resample the same ROI with a stationary camera after a previewed hold."""
    core.command("hold_position", 0.2)
    later = core.adapter.get_camera_frame(frame.camera_id)
    if later.timestamp <= frame.timestamp or not np.allclose(
        later.cam_to_world, frame.cam_to_world, atol=0.005
    ):
        raise ToolError("EXC_PLACE_MISSED", "No fresh stationary observation")
    observed = core.tm.estimate_object_center(later, box)
    fit = rim_fit(core.tm, later, box, tracked.rim_radius) if tracked.rim_radius else None
    xyz = (*fit, observed.xyz[2]) if fit else observed.xyz
    drift = float(np.linalg.norm(np.subtract(xyz, center.xyz)))
    distance = float(np.linalg.norm(xyz[:2] - goal[:2]))
    if drift > 0.008 or distance >= limit:
        raise ToolError("EXC_PLACE_MISSED", f"shift={drift:.4f} m, center error={distance:.4f} m")
    return dict(center_distance_m=distance, settling_shift_m=drift)
