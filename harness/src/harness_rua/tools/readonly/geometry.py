"""Summaries of measured geometry and explicit support hypotheses."""

import io
from itertools import product

import cv2
import numpy as np

from ..geometry import footprint
from .snapshot import _save, read_evidence


def long_axis(b):
    order = np.argsort(b.size)
    return int(order[-1]), b.size[order[-1]] / b.size[order[-2]] >= 1.12


def grasp_zones(b):
    if b.section:
        return [np.array(b.section), b.xyz]
    axis, known = long_axis(b)
    if not known:
        return [b.xyz]
    v = b.axes[:, axis] * b.size[axis] * 0.2
    return [b.xyz, b.xyz + v, b.xyz - v]


def object_summary(b, root, features):
    unknown = list(b.unknown)
    axis, known = long_axis(b)
    if "depth holes or filtered pixels" in unknown or "unobserved thickness" in unknown:
        known = False
    # Global AABBs, especially in replay, cannot establish an intrinsic axis.
    known = known and b.source != "aabb"
    corners = (np.array(list(product((-0.5, 0.5), repeat=3))) * b.size) @ b.axes.T + b.xyz
    flat = footprint(corners)
    w, h = flat["obb_xy"]
    ratio = b.horizontal_ratio if b.cloud else w / h
    horizontal = (
        ratio is not None
        and ratio >= 1.12
        and b.source != "aabb"
        and "depth holes or filtered pixels" not in unknown
    )
    if not horizontal:
        unknown.append("horizontal axis")
    if not known:
        unknown.append("3D axis")
    if not b.cloud:
        unknown.append("no visible pixel contour")
    points = None
    evidence = []
    annotation = None
    if b.cloud:
        evidence = [b.cloud, b.image]
        with np.load(io.BytesIO(read_evidence(root, b.cloud)), allow_pickle=False) as z:
            points = z["points"]
            flat = footprint(points)
            if "annotation" in features:
                im = cv2.imdecode(
                    np.frombuffer(read_evidence(root, b.image), np.uint8), cv2.IMREAD_COLOR
                )
                lines = np.split(z["contour"], np.cumsum(z["lengths"])[:-1])
                cv2.drawContours(im, lines, -1, (0, 255, 255), 1)
                annotation = _save(root, ".png", cv2.imencode(".png", im)[1].tobytes())
                evidence.append(annotation)
    sections = []
    if known:
        for p in grasp_zones(b):
            widths = np.delete(b.size, axis)
            if points is not None:
                local = (points - p) @ b.axes
                band = local[abs(local[:, axis]) <= max(0.003, 0.05 * b.size[axis])]
                if len(band) < 5:
                    continue
                widths = np.delete(np.ptp(band, axis=0), axis)
            sections.append(dict(center=p, widths_m=widths))
    missing = "unobserved thickness" in unknown
    return (
        dict(
            center=b.pose.xyz,
            size_m=[None if missing and j == 2 else x for j, x in enumerate(b.size)],
            bounds_source=b.source,
            fitted_axes=b.axes if known else None,
            coverage="visible only" if b.cloud else "supplied bounds",
            contour=b.cloud,
            annotation=annotation,
            footprint_m=flat["obb_xy"],
            horizontal_axis=flat["wide_axis_world"] if horizontal else None,
            axis_3d=b.axes[:, axis] if known else None,
            identifiable=known,
            sections=sections,
            grasp_zones=[] if missing or (b.cloud and not known) else grasp_zones(b),
        ),
        unknown,
        evidence,
    )


def support(scene, dest):
    if dest.kind == "surface":
        return dest
    owner = scene.body(dest.support)
    if owner and owner.kind == "surface":
        return owner
    return None


def cradle(b, surface):
    return (
        surface is not None
        and "support normal" not in surface.unknown
        and max(b.size[:2]) >= 2.4 * min(b.size[:2])
        and abs(surface.axes[:, 2] @ b.axes[:, int(b.size[1] > b.size[0])]) < 0.1
    )


def region_summary(scene, b):
    surface = support(scene, b)
    unknown = list(b.unknown)
    up = None
    if surface and "support normal" not in surface.unknown:
        up = surface.axes[:, 2]
    else:
        unknown.append("physical support normal")
    opening = b.opening
    if opening is None:
        unknown.append("opening direction")
    a = int(b.size[1] > b.size[0])
    slot = b.axes[:, a] if max(b.size[:2]) >= 1.12 * min(b.size[:2]) and up is not None else None
    near = []
    for other in scene.bodies:
        if other in (surface, b) or other.kind == "region":
            continue
        rel = abs(b.axes.T @ (other.xyz - b.xyz))
        gap = rel - np.array(b.size) / 2 - abs(b.axes.T @ other.axes) @ np.array(other.size) / 2
        if max(gap) < 0.12:
            near.append(other)
    if b.source == "rgbd":
        unknown.extend(["hidden edges", "overhead coverage"])
    return (
        dict(
            semantic_ref=b.ref,
            support_ref=surface.ref if surface else None,
            normal=up,
            support_type="cradle_slot"
            if cradle(b, surface)
            else "plane"
            if up is not None
            else "unknown",
            slot_axis=slot,
            opening=opening,
            edges=[o.ref for o in near if o.kind == "wall"],
            roofs=[o.ref for o in near if o.kind == "roof"],
            neighbors=[o.ref for o in near],
            available_bounds_m=b.size if b.source not in ("aabb", "rgbd") and surface else None,
            footprint_center=b.pose.xyz,
            boundary_axes=b.axes if up is not None else None,
            occupied_by=[
                o.ref
                for o in near
                if np.all(
                    abs(b.axes.T @ (o.xyz - b.xyz))
                    <= np.array(b.size) / 2 + abs(b.axes.T @ o.axes) @ np.array(o.size) / 2
                )
            ],
        ),
        unknown,
        [v for v in [b.cloud, b.image] if v],
    )
