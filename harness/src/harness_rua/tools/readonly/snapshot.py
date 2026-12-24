"""One-way ingestion. Queries never receive an adapter, WorldState or plan cache."""

import hashlib
import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.spatial.transform import Rotation

from harness_rua.core.transform import DepthInvalidError, TransformManager
from harness_rua.core.types import Pose3D

from ..geometry import footprint

Vec = tuple[float, float, float]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Evidence(Frozen):
    path: str
    sha256: str


class Body(Frozen):
    ref: str = Field(min_length=1)
    pose: Pose3D
    size: Vec
    kind: Literal["solid", "surface", "region", "wall", "roof"] = "solid"
    source: Literal["bound", "rgbd", "semantic", "aabb"] = "bound"
    support: str | None = None
    opening: Vec | None = None
    section: Vec | None = None
    unknown: tuple[str, ...] = ()
    cloud: Evidence | None = None
    image: Evidence | None = None
    horizontal_ratio: float | None = None

    @model_validator(mode="after")
    def valid(self):
        if min(self.size) <= 0 or self.pose.frame_id != "world":
            raise ValueError("Expected a positive world-space volume")
        if self.opening and not np.isclose(np.linalg.norm(self.opening), 1):
            raise ValueError("Invalid opening normal")
        return self

    @property
    def xyz(self):
        return np.array(self.pose.xyz)

    @property
    def axes(self):
        return self.pose.to_matrix()[:3, :3]


class Step(Frozen):
    ref: str
    target: str
    dest: str
    action: Literal["pick_place", "planar_push"]


class Arm(Frozen):
    tcp: Pose3D
    width_m: float = Field(ge=0)
    joints: tuple[float, ...] = ()
    held: str | None = None
    object_in_tcp: Pose3D | None = None

    @model_validator(mode="after")
    def valid(self):
        if (
            self.tcp.frame_id != "world"
            or self.object_in_tcp
            and (not self.held or self.object_in_tcp.frame_id != "ee_tcp")
        ):
            raise ValueError("Invalid TCP or attachment frame")
        return self


class Workspace(Frozen):
    """Capsule of arm-base reach limits. No mutable profile or transforms."""

    base_world: Pose3D
    lower: Vec
    upper: Vec
    min_xy: float | None = None
    max_xy: float | None = None
    min_x: float | None = None
    max_3d: float | None = None
    shoulder: float = 0

    @classmethod
    def capture(cls, profile, tm):
        return cls(
            base_world=Pose3D.from_matrix(tm.get_transform("world", "arm_base")),
            lower=profile.workspace_min,
            upper=profile.workspace_max,
            min_xy=profile.min_reach_xy,
            max_xy=profile.max_reach_xy,
            min_x=profile.min_x_base,
            max_3d=profile.max_reach_3d,
            shoulder=profile.z_shoulder,
        )

    def outside(self, start, end):
        from ..transfer import distance

        mat = self.base_world.to_matrix()
        x = (np.array([start.xyz, end.xyz]) - mat[:3, 3]) @ mat[:3, :3]
        if self.min_xy is not None and distance(np.zeros(2), x[0, :2], x[1, :2]) < self.min_xy:
            return True
        return bool(
            np.any(x < self.lower)
            or np.any(x > self.upper)
            or self.min_x is not None
            and x[:, 0].min() < self.min_x
            or self.max_xy is not None
            and np.linalg.norm(x[:, :2], axis=1).max() > self.max_xy
            or self.max_3d is not None
            and np.linalg.norm(x - [0, 0, self.shoulder], axis=1).max() > self.max_3d
        )


class FailedTrace(Frozen):
    """Only A2 motion geometry from this same observation context."""

    ref: str
    trajectory: tuple[tuple[float, ...], ...]

    @classmethod
    def from_memory(cls, records):
        return tuple(
            cls(ref=r["entity_ref"], trajectory=r["trajectory"])
            for r in records
            if r.get("trajectory")
        )


class ObservationSnapshot(Frozen):
    source: Literal["gt", "obs"]
    scene_version: int = Field(ge=0)
    timestamp_s: float
    calibration: str = Field(min_length=1)
    arm: Arm
    bodies: tuple[Body, ...]
    steps: tuple[Step, ...]
    unknown: tuple[str, ...] = ()
    # Only fingerprints from the same perception mode and unchanged scene.
    failed_paths: tuple[str, ...] = ()
    failed_traces: tuple[FailedTrace, ...] = ()
    workspace: Workspace | None = None
    frame: Literal["world"] = "world"
    units: Literal["m,deg,xyzw"] = "m,deg,xyzw"

    @model_validator(mode="after")
    def provenance(self):
        for rows in (self.bodies, self.steps):
            if len({r.ref for r in rows}) != len(rows):
                raise ValueError("Duplicate observation reference")
        if self.source == "obs" and (
            not self.unknown or any(b.source != "rgbd" for b in self.bodies)
        ):
            raise ValueError("OBS requires partial RGB-D evidence only")
        return self

    @property
    def observation_id(self):
        return "obs-" + digest(self.model_dump(mode="json"))

    def body(self, ref):
        return next((b for b in self.bodies if b.ref == ref), None)


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def arm_state(state):
    return Arm(tcp=state.tcp_pose_world, width_m=state.gripper_width_m, joints=state.joints)


def gt_bodies(entities):
    """Consume supplied list_gt_entities rows. A semantic site is not a solid."""
    result = []
    for e in entities:
        pose = e["pose_world"]
        site = "site_owner" in e or "region_rotation" in e
        size = e["size_xyz"]
        if "region_rotation" in e:
            pose = Pose3D(
                xyz=pose.xyz, quat_xyzw=Rotation.from_matrix(e["region_rotation"]).as_quat()
            )
            size = 2 * np.array(e["region_half_size"])
        if min(size) <= 0:
            raise ValueError("Zero extent in supplied entity")
        section = (
            e.get("grasp_pose_world") if e.get("grasp_feature") in ("section", "rim") else None
        )
        result.append(
            Body(
                ref=e["entity_id"],
                pose=pose,
                size=size,
                kind="region" if site else "solid",
                source="semantic" if site else "aabb",
                support=e.get("site_owner") or e.get("support_owner"),
                section=section.xyz if section else None,
                unknown=("physical support plane",) if site else ("collision bound only",),
            )
        )
    return tuple(result)


def _save(root, ext, raw):
    sha = hashlib.sha256(raw).hexdigest()
    path = "geometry/" + sha + ext
    folder = root / "geometry"
    if folder.is_symlink():
        raise ValueError("Invalid evidence directory")
    folder.mkdir(exist_ok=True, parents=True)
    f = root / path
    if f.is_symlink():
        raise ValueError("Invalid evidence path")
    if not f.exists():
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(dir=folder, delete=False) as temp:
            temp.write(raw)
        Path(temp.name).replace(f)
    if hashlib.sha256(f.read_bytes()).hexdigest() != sha:
        raise ValueError("Damaged evidence")
    return Evidence(path=path, sha256=sha)


def read_evidence(root, ref):
    f = (root / ref.path).resolve()
    if not f.is_relative_to(root.resolve()):
        raise ValueError("Outside bundle")
    raw = f.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref.sha256:
        raise ValueError("Damaged evidence")
    return raw


def _visible(frame, box, ref, region, root):
    import io

    points, pixels = TransformManager()._extract_foreground_points(frame, box)
    mask = np.zeros(frame.depth_m.shape, np.uint8)
    mask[pixels[:, 1], pixels[:, 0]] = 255
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    # Store numeric arrays only. A visible mask is not a full object silhouette.
    raw = io.BytesIO()
    np.savez_compressed(
        raw,
        points=points,
        pixels=pixels,
        contour=np.vstack(contours)[:, 0],
        lengths=np.array([len(c) for c in contours]),
        K=frame.K,
        cam_to_world=frame.cam_to_world,
    )
    cloud = _save(root, ".npz", raw.getvalue())
    image = _save(
        root, ".png", cv2.imencode(".png", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))[1].tobytes()
    )
    center = points.mean(0)
    _, singular, vt = np.linalg.svd(points - center, full_matrices=False)
    if singular[1] < 1e-6:
        raise DepthInvalidError("Degenerate depth samples")
    axes = vt.T.copy()
    if axes[2, 2] < 0:
        axes[:, 2] *= -1
    axes[:, 1] = np.cross(axes[:, 2], axes[:, 0])
    coords = (points - center) @ axes
    lo, hi = coords.min(0), coords.max(0)
    size = hi - lo
    pose = Pose3D(
        xyz=center + axes @ ((hi + lo) / 2), quat_xyzw=Rotation.from_matrix(axes).as_quat()
    )
    width, depth = footprint(points)["obb_xy"]
    unknown = ["occluded volume", "unsegmented background"]
    if len(points) < (box.v2 - box.v1) * (box.u2 - box.u1):
        unknown.append("depth holes or filtered pixels")
    if region and (singular[2] > 0.12 * singular[1] or abs(axes[2, 2]) < 0.1):
        unknown.append("support normal")
    if size.min() < 1e-5:
        unknown.append("unobserved thickness")
    return Body(
        ref=ref,
        pose=pose,
        size=np.maximum(size, 1e-6),
        source="rgbd",
        kind="surface" if region else "solid",
        unknown=unknown,
        horizontal_ratio=width / depth if depth > 1e-6 else None,
        cloud=cloud,
        image=image,
    )


def observe(frame, boxes, *, regions, state, steps, scene_version, bundle_root, workspace=None):
    """RGB-D boundary. No simulator, GT labels, execution cache or hidden poses."""
    bodies = []
    missing = ["single view: incomplete obstacle coverage"]
    for ref, box in sorted(boxes.items()):
        try:
            bodies.append(_visible(frame, box, ref, ref in regions, bundle_root))
        except (DepthInvalidError, np.linalg.LinAlgError):
            missing.append(f"{ref}: insufficient depth")
    return ObservationSnapshot(
        source="obs",
        timestamp_s=frame.timestamp,
        scene_version=scene_version,
        calibration=frame.camera_id + "-" + digest([frame.K.tolist(), frame.cam_to_world.tolist()]),
        arm=arm_state(state),
        workspace=workspace,
        steps=steps,
        bodies=bodies,
        unknown=missing,
    )


def capture(
    adapter, *, camera_id, steps, scene_version, bundle_root, boxes=None, regions=(), workspace=None
):
    """One frame and arm sample from a paused adapter. OBS never looks up GT methods."""
    source = getattr(adapter, "perception_mode", "obs")
    if source not in ("obs", "gt"):
        raise ValueError("Invalid perception mode")
    frame = adapter.get_camera_frame(camera_id)
    state = adapter.get_arm_state()
    if source == "obs":
        return observe(
            frame,
            boxes or {},
            regions=regions,
            state=state,
            steps=steps,
            scene_version=scene_version,
            bundle_root=bundle_root,
            workspace=workspace,
        )
    return ObservationSnapshot(
        source="gt",
        timestamp_s=frame.timestamp,
        scene_version=scene_version,
        calibration="adapter world bounds",
        steps=steps,
        arm=arm_state(state),
        bodies=gt_bodies(adapter.list_gt_entities()),
        workspace=workspace,
        unknown=("unverified environment outside listed bounds",),
    )
