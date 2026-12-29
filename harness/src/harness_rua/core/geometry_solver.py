"""Triangulate synchronized RGB correspondences in a common metric frame."""

from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from typing import Mapping

import numpy as np


class LocateError(ValueError):
    """A rejection has a public diagnostic, never an estimated target."""

    def __init__(self, code: str, **diagnostic):
        super().__init__(code)
        self.code = code
        self.diagnostic = diagnostic


@dataclass(frozen=True, eq=False)
class Camera:
    """Rectified pinhole. +x right, +y down, +z forward. Translation in metres.

    A backend binds a synchronized RGB capture to its calibration/pose using the
    same capture_id. For moving cameras the transform must be sampled at exposure.
    """

    capture_id: str
    frame_id: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame_from_optical: np.ndarray

    def __post_init__(self):
        if not all(isinstance(x, str) and x for x in (self.frame_id, self.capture_id)):
            raise LocateError("missing_frame")
        if not all(type(v) is int and v > 0 for v in (self.width, self.height)):
            raise LocateError("invalid_size")
        if (
            not all(isfinite(v) for v in (self.fx, self.fy, self.cx, self.cy))
            or min(self.fx, self.fy) <= 0
        ):
            raise LocateError("invalid_intrinsics")
        m = np.array(self.frame_from_optical, dtype=float, copy=True)
        if (
            m.shape != (4, 4)
            or not np.isfinite(m).all()
            or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or np.linalg.det(m[:3, :3]) <= 0
        ):
            raise LocateError("invalid_extrinsics")
        m.flags.writeable = False
        object.__setattr__(self, "frame_from_optical", m)

    @property
    def origin(self):
        return self.frame_from_optical[:3, 3]

    def ray(self, uv):
        if (
            not isinstance(uv, (tuple, list))
            or len(uv) != 2
            or any(type(x) not in (float, int) for x in uv)
        ):
            raise LocateError("invalid_pixel")
        u, v = uv
        if not (0 <= u < self.width and 0 <= v < self.height):
            raise LocateError("pixel_out_of_bounds")
        d = self.frame_from_optical[:3, :3] @ [
            (u - self.cx) / self.fx,
            (v - self.cy) / self.fy,
            1.0,
        ]
        return d / np.linalg.norm(d)

    def projection(self, xyz):
        """Pixel and 2x3 derivative with respect to the point in the output frame."""
        r = self.frame_from_optical[:3, :3].T
        x, y, z = r @ (xyz - self.origin)
        if z <= 1e-8:
            raise LocateError("behind_camera")
        uv = np.array([self.cx + self.fx * x / z, self.cy + self.fy * y / z])
        j = np.array([[self.fx, 0, -self.fx * x / z], [0, self.fy, -self.fy * y / z]]) @ r / z
        return uv, j


def triangulate(
    cameras: Mapping[str, Camera], pixels: Mapping[str, list], *, capture_id: str
) -> dict:
    """Return an observed surface point, with no inferred offset, orientation or action.

    One RGB pixel per distinct view, in the coordinates of that view. Reject a
    bad correspondence as a whole. No monocular estimate or implicit view selection.
    """
    if not isinstance(pixels, Mapping) or len(pixels) < 2:
        raise LocateError("need_two_views")
    if len(pixels) > 3:
        raise LocateError("too_many_views")
    if any(type(k) is not str or k not in cameras for k in pixels):
        raise LocateError("unknown_view")
    names = sorted(pixels)
    cams = [cameras[k] for k in names]
    if any(c.capture_id != capture_id for c in cams):
        raise LocateError("stale_observation")
    if any(c.frame_id != cams[0].frame_id for c in cams):
        raise LocateError("frame_mismatch")
    rays = [c.ray(pixels[k]) for k, c in zip(names, cams)]
    angles = []
    gaps = []
    for i, j in combinations(range(len(cams)), 2):
        baseline = cams[j].origin - cams[i].origin
        normal = np.cross(rays[i], rays[j])
        sine = np.linalg.norm(normal)
        angles.append(float(np.degrees(np.arcsin(np.clip(sine, 0, 1)))))
        if sine > 1e-8:
            gaps.append(float(abs(normal @ baseline) / sine))
        else:
            gaps.append(float(np.linalg.norm(np.cross(baseline, rays[i]))))
    angle = max(angles)
    if angle < 8:
        raise LocateError("poor_parallax", parallax_deg=round(angle, 4))

    # Start with the point closest to all rays, then minimize reprojection error
    # with the actual pixel scales, including unequal focal lengths across views.
    planes = [np.eye(3) - np.outer(r, r) for r in rays]
    rhs = sum(a @ c.origin for a, c in zip(planes, cams))

    def linearize(point):
        projections, jacobians = zip(*(c.projection(point) for c in cams))
        errors = np.array([pixels[k] for k in names]) - np.array(projections)
        return errors, np.vstack(jacobians)

    try:
        with np.errstate(all="raise"):
            xyz = np.linalg.solve(sum(planes), rhs)
            for _ in range(6):
                errors, jac = linearize(xyz)
                dx = np.linalg.lstsq(jac, errors.ravel(), rcond=None)[0]
                xyz += dx
                if np.linalg.norm(dx) < 1e-9:
                    break
            errors, jac = linearize(xyz)
            if not np.isfinite(xyz).all() or np.linalg.matrix_rank(jac) < 3:
                raise LocateError("degenerate_geometry")
            residuals = np.linalg.norm(errors, axis=1)
            sensitivity = 1000 * np.linalg.norm(np.linalg.pinv(jac), axis=1)
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise LocateError("degenerate_geometry") from exc
    diagnostic = dict(
        parallax_deg=round(angle, 4),
        ray_gap_mm=round(1000 * max(gaps), 4),
        residuals_px={k: round(float(v), 4) for k, v in zip(names, residuals)},
    )
    if max(gaps) > 0.015 or max(residuals) > 6:
        raise LocateError("inconsistent_views", **diagnostic)
    return dict(
        capture_id=capture_id,
        frame_id=cams[0].frame_id,
        xyz_m=xyz.round(7).tolist(),
        sensitivity_mm_per_px=sensitivity.round(4).tolist(),
        **diagnostic,
    )


# Malformed point specifications are protocol errors. Geometric disagreement
# (including off-image coordinates and insufficient views) is a soft rejection.
SCHEMA_ERRORS = frozenset({"unknown_view", "invalid_pixel", "invalid_point", "too_many_views"})


def query_points(points):
    if not isinstance(points, (Mapping, list)) or not 1 <= len(points) <= 4:
        raise LocateError("expected_one_to_four_points")
    if isinstance(points, list):
        points = {str(i): v for i, v in enumerate(points)}
        single = False
    else:
        single = not any(isinstance(v, Mapping) for v in points.values())
        if single:
            points = {"0": points}
    if any(not isinstance(k, str) or not k.strip() for k in points):
        raise LocateError("invalid_point_name")
    return points, single


def locate_3d(cameras, points, *, capture_id=None, obs_seq=None):
    """One anonymous pixel map, 1..4 named maps, or an ordered list of maps.

    A numeric obs_seq is the control-step spelling of capture_id. The caller,
    never the model, binds it to the RGB exposure. No partial correspondences
    or estimates are published for rejected points.
    """
    if obs_seq is not None:
        if type(obs_seq) is not int or obs_seq < 0 or capture_id not in (None, str(obs_seq)):
            raise LocateError("stale_observation")
        capture_id = str(obs_seq)
    if not capture_id:
        raise LocateError("missing_frame")
    points, single = query_points(points)
    result = {"capture_id": capture_id}
    if obs_seq is not None:
        result["obs_seq"] = obs_seq
    locations = {}
    for name, pixels in points.items():
        try:
            if not isinstance(pixels, Mapping):
                raise LocateError("invalid_point")
            value = triangulate(cameras, pixels, capture_id=capture_id)
            locations[name] = dict(status="accepted", **value)
        except LocateError as exc:
            locations[name] = dict(status="rejected", code=exc.code)
    if single:
        return result | locations["0"]
    return result | {"points": locations}
