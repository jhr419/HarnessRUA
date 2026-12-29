import json
from collections import deque
from pathlib import Path

import numpy as np

from harness_rua.core.types import BBox2D, CameraFrame, Pose3D


class DepthInvalidError(ValueError):
    code = "EXC_DEPTH_INVALID"


class TransformManager:
    """Edges store T_parent_child: child coordinates mapped into parent coordinates."""

    def __init__(self):
        self._edges = {}
        self._dynamic = set()
        self.set_transform("world", "base_link", np.eye(4), is_dynamic=True)
        self.set_transform("base_link", "arm_base", np.eye(4))
        self.set_transform("arm_base", "ee_tcp", np.eye(4), is_dynamic=True)
        self.set_transform("ee_tcp", "camera_frame", np.eye(4))

    def set_transform(self, parent, child, matrix_4x4, is_dynamic=False):
        matrix = np.asarray(matrix_4x4, dtype=float)
        if parent == child or matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("Invalid transform")
        if not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError("Invalid homogeneous row")
        r = matrix[:3, :3]
        if not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(r), 1):
            raise ValueError("Rotation must belong to SO(3)")
        for p, c in self._edges:
            if c == child and p != parent:
                raise ValueError(f"Frame {child} already has a parent")
        # A new edge must not close a cycle.
        if (parent, child) not in self._edges:
            try:
                self.get_transform(parent, child)
            except KeyError:
                pass
            else:
                raise ValueError("Transform graph must be a tree")
        self._edges[parent, child] = matrix.copy()
        if is_dynamic:
            self._dynamic.add((parent, child))

    def load_extrinsics_json(self, path: str | Path):
        data = json.loads(Path(path).read_text())
        for edge in data.get("transforms", []) if isinstance(data, dict) else data:
            self.set_transform(
                edge["parent"], edge["child"], edge["matrix"], edge.get("is_dynamic", False)
            )

    def get_transform(self, target_frame, source_frame):
        if target_frame == source_frame:
            return np.eye(4)
        queue = deque([(source_frame, np.eye(4))])
        visited = {source_frame}
        while queue:
            frame, transform = queue.popleft()
            for (parent, child), matrix in self._edges.items():
                if frame == child:
                    neighbor, step = parent, matrix
                elif frame == parent:
                    neighbor, step = child, np.linalg.inv(matrix)
                else:
                    continue
                if neighbor in visited:
                    continue
                result = step @ transform
                if neighbor == target_frame:
                    return result
                visited.add(neighbor)
                queue.append((neighbor, result))
        raise KeyError(f"No transform {source_frame} -> {target_frame}")

    def transform_pose(self, pose: Pose3D, target_frame: str) -> Pose3D:
        return Pose3D.from_matrix(
            self.get_transform(target_frame, pose.frame_id) @ pose.to_matrix(),
            target_frame,
            pose.timestamp,
        )

    def _extract_foreground_points(self, frame: CameraFrame, bbox: BBox2D):
        """Return aligned world points and image pixels after optical-depth filtering."""
        h, w = frame.depth_m.shape
        u1, u2 = np.clip([bbox.u1, bbox.u2], 0, w)
        v1, v2 = np.clip([bbox.v1, bbox.v2], 0, h)
        crop = frame.depth_m[v1:v2, u1:u2]
        yy, xx = np.nonzero(np.isfinite(crop) & (crop > 0.05) & (crop < 2.5))
        depths = crop[yy, xx]
        if len(depths) < 5:
            raise DepthInvalidError("Fewer than five valid foreground samples")
        front = np.percentile(depths, 15)
        mask = (depths >= front - 0.015) & (depths <= front + 0.14)
        if mask.sum() >= 5:
            yy, xx, depths = yy[mask], xx[mask], depths[mask]
        pixels = np.column_stack((xx + u1, yy + v1))
        rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(frame.K).T
        world = (rays * depths[:, None]) @ frame.cam_to_world[:3, :3].T + frame.cam_to_world[:3, 3]
        return world, pixels

    @staticmethod
    def depth_points(frame):
        depth = frame.depth_m
        v, u = np.nonzero(np.isfinite(depth) & (depth > 0.05) & (depth < 2.5))
        rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(frame.K).T
        return (rays * depth[v, u, None]) @ frame.cam_to_world[:3, :3].T + frame.cam_to_world[:3, 3]

    def estimate_surface_outward_normal(
        self, frame: CameraFrame, bbox: BBox2D, target_frame: str = "arm_base"
    ) -> np.ndarray | None:
        import math

        h, w = frame.depth_m.shape
        mx, my = math.ceil(0.45 * (bbox.u2 - bbox.u1)), math.ceil(0.45 * (bbox.v2 - bbox.v1))
        x, y = max(0, bbox.u1 - mx), max(0, bbox.v1 - my)
        d = frame.depth_m[y : min(h, bbox.v2 + my), x : min(w, bbox.u2 + mx)]
        v, u = np.indices(d.shape)
        u += x
        v += y
        mask = (
            ((u < bbox.u1) | (u >= bbox.u2) | (v < bbox.v1) | (v >= bbox.v2))
            & np.isfinite(d)
            & (d > 0.05)
            & (d < 2.5)
        )
        if mask.sum() < 12:
            return None
        depths = d[mask]
        rays = np.column_stack((u[mask], v[mask], np.ones(len(depths)))) @ np.linalg.inv(frame.K).T
        transform = self.get_transform(target_frame, "world") @ frame.cam_to_world
        points = (rays * depths[:, None]) @ transform[:3, :3].T + transform[:3, 3]
        points = points[np.abs(depths - np.median(depths)) < 0.10]
        if len(points) < 12:
            return None
        center = points.mean(axis=0)
        _, s, axes = np.linalg.svd(points - center, full_matrices=False)
        normal = axes[-1]
        if s[1] < 1e-6 or s[2] > 0.6 * s[1] or abs(normal[2]) > 0.85:
            return None
        normal[2] = 0
        normal /= np.linalg.norm(normal)
        facing = normal @ (transform[:3, 3] - center)
        return normal * np.sign(facing) if abs(facing) > 1e-6 else None

    def front_offset(self, frame, bbox, normal_base, pose_world):
        points, _ = self._extract_foreground_points(frame, bbox)
        normal_world = self.get_transform("world", "arm_base")[:3, :3] @ normal_base
        return float(np.percentile((points - pose_world.xyz) @ normal_world, 88))

    def estimate_local_support(self, frame: CameraFrame, bbox: BBox2D, margin=20):
        """Observed world-Z support estimate from a surrounding RGB-D annulus."""
        points, _ = self._extract_foreground_points(frame, bbox)
        extent = np.percentile(points[:, 2], 90) - np.percentile(points[:, 2], 10)
        h, w = frame.depth_m.shape
        x1, x2 = np.clip([bbox.u1 - margin, bbox.u2 + margin], 0, w)
        y1, y2 = np.clip([bbox.v1 - margin, bbox.v2 + margin], 0, h)
        depth = frame.depth_m[y1:y2, x1:x2]
        yy, xx = np.indices(depth.shape)
        u, v = xx + x1, yy + y1
        mask = (
            ((u < bbox.u1) | (u >= bbox.u2) | (v < bbox.v1) | (v >= bbox.v2))
            & np.isfinite(depth)
            & (depth > 0.05)
            & (depth < 2.5)
        )
        if mask.sum() < 5:
            return None, float(extent)
        pixels = np.column_stack((u[mask], v[mask], np.ones(mask.sum())))
        optical = (pixels @ np.linalg.inv(frame.K).T) * depth[mask, None]
        world = optical @ frame.cam_to_world[:3, :3].T + frame.cam_to_world[:3, 3]
        support = float(np.percentile(world[:, 2], 25))
        return support, float(max(extent, np.percentile(points[:, 2], 90) - support))

    def is_hollow_container(self, frame: CameraFrame, bbox: BBox2D, min_hollow_span_m=0.072):
        points, pixels = self._extract_foreground_points(frame, bbox)
        extent = np.percentile(points, 90, axis=0) - np.percentile(points, 10, axis=0)
        if max(extent[:2]) <= min_hollow_span_m or min(extent[:2]) < 0.04 or max(extent[:2]) > 0.28:
            return False
        center = [(bbox.u1 + bbox.u2) / 2, (bbox.v1 + bbox.v2) / 2]
        dx, dy = ((pixels - center) / [bbox.u2 - bbox.u1, bbox.v2 - bbox.v1]).T
        # Compare the upper rim and side edges against the upper core, excluding the front wall.
        radius = np.maximum(abs(dx), abs(dy))
        rim = (radius >= 0.28) & (radius <= 0.48) & ((dy <= 0) | ((abs(dx) >= 0.28) & (dy <= 0.12)))
        core = (radius <= 0.22) & (dy <= 0)
        outer, inner = points[rim, 2], points[core, 2]
        return bool(
            len(outer) >= 5
            and len(inner) >= 5
            and np.percentile(outer, 80) - np.median(inner) > 0.012
        )

    def unproject_bbox_median(self, frame: CameraFrame, bbox: BBox2D, target_frame="world"):
        h, w = frame.depth_m.shape
        u1, u2 = np.clip([bbox.u1, bbox.u2], 0, w)
        v1, v2 = np.clip([bbox.v1, bbox.v2], 0, h)
        uc, vc = (u1 + u2) / 2, (v1 + v2) / 2
        du, dv = (u2 - u1) * 0.2, (v2 - v1) * 0.2
        crop = frame.depth_m[
            max(0, int(vc - dv)) : min(h, int(np.ceil(vc + dv))),
            max(0, int(uc - du)) : min(w, int(np.ceil(uc + du))),
        ]
        valid = crop[np.isfinite(crop) & (crop > 0.05) & (crop < 2.5)]
        if valid.size < 5:
            raise DepthInvalidError("Fewer than five valid central depth samples")
        z = float(np.median(valid))
        fx, fy, cx, cy = frame.K[0, 0], frame.K[1, 1], frame.K[0, 2], frame.K[1, 2]
        point = np.array([(uc - cx) * z / fx, (vc - cy) * z / fy, z, 1])
        world_xyz = (frame.cam_to_world @ point)[:3]
        pose = self.transform_pose(
            Pose3D(xyz=tuple(world_xyz), timestamp=frame.timestamp), target_frame
        )
        points, _ = self._extract_foreground_points(frame, bbox)
        points = points @ self.get_transform(target_frame, "world")[:3, :3].T
        extent = np.percentile(points, 90, axis=0) - np.percentile(points, 10, axis=0)
        return pose, tuple(float(x) for x in extent)

    def estimate_object_center(self, frame: CameraFrame, bbox: BBox2D) -> Pose3D:
        """Estimate an upper-surface footprint center, excluding lower table/background points."""
        world, _ = self._extract_foreground_points(frame, bbox)
        top = world[world[:, 2] >= np.percentile(world[:, 2], 80)]
        center = np.mean(np.percentile(top, [10, 90], axis=0), axis=0)
        center[2] = np.percentile(world[:, 2], 90)
        return Pose3D(xyz=tuple(center), timestamp=frame.timestamp)

    def estimate_top_grasp(
        self, frame: CameraFrame, bbox: BBox2D, rim_axis_world: np.ndarray | None = None
    ) -> Pose3D:
        """Intersect the bbox-center ray with the observed upper surface.

        A hollow object's center ray sees its interior. Its upper RGB-D surface is a
        better top-down grasp target. No simulator geometry or object coordinates are used.
        """
        height, width = frame.depth_m.shape
        u1, u2 = np.clip([bbox.u1, bbox.u2], 0, width)
        v1, v2 = np.clip([bbox.v1, bbox.v2], 0, height)
        points_world, _ = self._extract_foreground_points(frame, bbox)
        top_z = float(np.percentile(points_world[:, 2], 90))
        center_pixel = np.array([(u1 + u2) / 2, (v1 + v2) / 2, 1.0])
        ray = frame.cam_to_world[:3, :3] @ np.linalg.solve(frame.K, center_pixel)
        if abs(ray[2]) < 1e-6:
            raise DepthInvalidError("Camera ray is parallel to the top grasp plane")
        z_optical = (top_z - frame.cam_to_world[2, 3]) / ray[2]
        if not 0.05 < z_optical < 2.5:
            raise DepthInvalidError("Top grasp intersection is outside the valid depth range")
        xyz = frame.cam_to_world[:3, 3] + ray * z_optical
        if rim_axis_world is not None:
            # For open containers, both fingers can close in the empty interior.
            # Pick a measured rim point along the closing axis so one finger is
            # inside and the other outside the wall. A 6 mm insertion engages pads.
            axis = np.asarray(rim_axis_world, dtype=float).copy()
            axis[2] = 0.0
            norm = np.linalg.norm(axis)
            if norm < 1e-6:
                raise DepthInvalidError("Closing axis is not horizontal")
            axis /= norm
            center = np.array(self.estimate_object_center(frame, bbox).xyz)
            transverse = np.array([-axis[1], axis[0], 0.0])
            candidates = points_world[
                (points_world[:, 2] >= np.percentile(points_world[:, 2], 80))
                & (np.abs((points_world - center) @ transverse) < 0.015)
            ]
            if len(candidates) >= 5:
                projected = candidates @ axis
                rim = candidates[projected >= np.percentile(projected, 90)]
                xyz = np.median(rim, axis=0)
                xyz[2] -= 0.006
                size = np.percentile(points_world, 90, axis=0) - np.percentile(
                    points_world, 10, axis=0
                )
                if np.linalg.norm(xyz[:2] - center[:2]) > 0.65 * max(size[:2]):
                    xyz = center.copy()
        return Pose3D(xyz=tuple(xyz), frame_id="world", timestamp=frame.timestamp)

    def project_bounds(self, pose, size, frame):
        from itertools import product

        corners = np.asarray(pose.xyz) + np.array(list(product((-0.5, 0.5), repeat=3))) * size
        optical = (corners - frame.cam_to_world[:3, 3]) @ frame.cam_to_world[:3, :3]
        if np.any(optical[:, 2] <= 0):
            return None
        uv = (optical @ frame.K.T)[:, :2] / optical[:, 2, None]
        h, w = frame.rgb.shape[:2]
        lo = np.maximum(np.floor(uv.min(0)), 0)
        hi = np.minimum(np.ceil(uv.max(0)), [w, h])
        if np.any(hi <= lo):
            return None
        return BBox2D(u1=lo[0], v1=lo[1], u2=hi[0], v2=hi[1])

    def project_world_to_pixel_1000(
        self, pose_world: Pose3D, frame: CameraFrame
    ) -> tuple[int, int] | None:
        pose = self.transform_pose(pose_world, "world")
        optical = np.linalg.inv(frame.cam_to_world) @ np.r_[pose.xyz, 1.0]
        if not np.isfinite(optical).all() or optical[2] <= 0:
            return None
        pixel = frame.K @ optical[:3]
        u, v = pixel[:2] / pixel[2]
        height, width = frame.rgb.shape[:2]
        if not (0 <= u < width and 0 <= v < height):
            return None
        return int(round(u / width * 1000)), int(round(v / height * 1000))

    def format_arm_spatial_card(
        self,
        arm_base_frame,
        tcp_pose_world,
        objects_world,
        workspace_bounds,
        min_reach_xy=None,
        min_x_base=None,
        max_reach_xy=None,
        max_reach_3d=None,
        z_shoulder=0.333,
    ):
        tcp = np.array(self.transform_pose(tcp_pose_world, arm_base_frame).xyz)
        lo, hi = np.array(workspace_bounds)
        lines = [
            f"[Spatial Summary in frame '{arm_base_frame}' (+X forward, +Y left, +Z up)]",
            f"TCP xyz={tuple(np.round(tcp, 4))} m",
        ]
        for name, obj in objects_world.items():
            if not getattr(obj, "pose_valid", True) or getattr(obj, "status", None) == "stale":
                lines.append(f"{name}: pose=unknown")
                continue
            pose = obj.pose_world if hasattr(obj, "pose_world") else obj
            xyz = np.array(self.transform_pose(pose, arm_base_frame).xyz)
            lines.append(
                f"{name}: xyz={tuple(np.round(xyz, 4))} | "
                f"delta_from_tcp={tuple(np.round(xyz - tcp, 4))} | "
                f"in_workspace={bool(np.all(xyz >= lo) and np.all(xyz <= hi) and (min_reach_xy is None or np.hypot(*xyz[:2]) >= min_reach_xy) and (min_x_base is None or xyz[0] >= min_x_base) and (max_reach_xy is None or np.hypot(*xyz[:2]) <= max_reach_xy) and (max_reach_3d is None or np.linalg.norm(xyz - [0, 0, z_shoulder]) <= max_reach_3d))} | min_reach_xy={min_reach_xy}, min_x_base={min_x_base}, max_reach_xy={max_reach_xy}"
            )
        return "\n".join(lines)
