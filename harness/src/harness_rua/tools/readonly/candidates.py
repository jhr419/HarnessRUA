"""Pure kinematics. No plan IDs, controller cache writes or simulator calls."""

from itertools import product
from typing import Literal

import numpy as np
from pydantic import Field, model_validator
from scipy.spatial.transform import Rotation

from harness_rua.core.types import Pose3D

from ..task_skills import perp, unit
from .geometry import cradle, grasp_zones, long_axis, support
from .snapshot import Frozen, digest


class Bounds(Frozen):
    max_width_m: float = Field(default=0.09, gt=0)
    finger_m: tuple[float, float, float] = (0.016, 0.010, 0.036)
    palm_m: tuple[float, float, float] = (0.055, 0.105, 0.050)
    wrist_m: tuple[float, float, float] = (0.06, 0.06, 0.070)
    clearance_m: float = Field(default=0.001, ge=0)
    sample_error_m: float = Field(default=0.001, gt=0, le=0.01)
    contact_tol_m: float = Field(default=0.002, ge=0, le=0.005)
    lift_m: float = Field(default=0.14, gt=0)
    max_intervals: int = Field(default=1500, ge=1, le=10000)

    @model_validator(mode="after")
    def valid(self):
        if min(*self.finger_m, *self.wrist_m, *self.palm_m) <= 0:
            raise ValueError("Gripper dimensions must be positive")
        return self


class Constraints(Frozen):
    side: Literal["direct", "left", "right"] | None = None
    roll_deg: float | None = Field(default=None, ge=-180, le=180)


class Node(Frozen):
    stage: str
    tcp: Pose3D
    width: float = Field(ge=0)
    # The object is stationary, pushed in translation or rigidly attached.
    obj: Pose3D
    attached: bool = False


class Candidate(Frozen):
    target: str
    dest: str
    mode: Literal["predicted", "measured", "push"]
    nodes: tuple[Node, ...]
    attachment: Pose3D | None = None
    side: str | None = None
    roll_deg: float | None = None
    unknown: tuple[str, ...] = ()

    @property
    def path_key(self):
        # Independent of observation ID, labels, camera and quaternion signs.
        path = []
        for n in self.nodes:
            values = np.r_[n.tcp.to_matrix()[:3].ravel(), n.obj.to_matrix()[:3].ravel(), n.width]
            path.append((n.stage, n.attached, np.rint(values * 10000).astype(int).tolist()))
        return digest(path)

    def previously_failed(self, scene):
        from harness_rua.core.skills import pose_key

        if self.path_key in scene.failed_paths:
            return True
        # Match the whole failed A2 subpath, not just its terminal point.
        for record in scene.failed_traces:
            if record.ref not in (self.target, self.dest):
                continue
            path = np.array([pose_key(n.tcp) for n in self.nodes[1:]])
            count = len(record.trajectory)
            if count < 2:
                continue
            for i in range(len(path) - count + 1):
                if np.shape(record.trajectory) == path[i : i + count].shape and np.allclose(
                    record.trajectory, path[i : i + count], atol=0.0005, rtol=0
                ):
                    return True
        return False

    def summary(self, cid):
        contact = next((n for n in self.nodes if n.stage in ("contact", "grasp")), self.nodes[0])
        release = next((n for n in self.nodes if n.stage == "release"), None)
        entry = next((n for n in self.nodes if n.stage == "descent"), contact)
        rot = contact.tcp.to_matrix()[:3, :3]
        return dict(
            candidate_id=cid,
            path_key=self.path_key,
            mode=self.mode,
            contact_side=self.side,
            prerequisites=[
                "unchanged observation",
                "verified attachment" if self.attachment else "clear contact face",
            ],
            grip_axis=rot[:, 1],
            approach_axis=rot[:, 2],
            entry=entry.tcp,
            contact=contact.tcp,
            object_start=self.nodes[0].obj,
            object_goal=self.nodes[-1].obj,
            object_in_tcp=self.attachment,
            release=release.tcp if release else None,
            retreat=[n.tcp for n in self.nodes if n.stage == "retreat"],
            exit=self.nodes[-1].tcp,
            roll_deg=self.roll_deg,
            unknown=self.unknown,
        )


def pose(xyz, rot):
    return Pose3D(xyz=xyz, quat_xyzw=Rotation.from_matrix(rot).as_quat())


def shifted(p, delta):
    return Pose3D(xyz=np.add(p.xyz, delta), quat_xyzw=p.quat_xyzw)


def _push(scene, b, d, side, p, bend=0.34):
    start = b.xyz.copy()
    delta = d.xyz[:2] - start[:2]
    u = unit(delta)
    path = [start]
    if side != "direct":
        # Opposite first-stroke deflection puts the hand on the requested side.
        shift = perp(u) * np.linalg.norm(delta) * bend * (1 if side == "right" else -1)
        path.append(start + np.r_[delta / 2 + shift, 0])
    path.append(start + np.r_[delta, 0])
    nodes = [Node(stage="start", tcp=scene.arm.tcp, width=scene.arm.width_m, obj=b.pose)]
    for a, z in zip(path, path[1:]):
        axis = unit(z[:2] - a[:2])
        x = np.r_[axis, 0]
        rot = np.column_stack([x, np.r_[-perp(axis), 0], [0, 0, -1]])
        radius = abs(x @ b.axes) @ b.size / 2
        point = a - x * (radius + p.finger_m[0] / 2)
        # Keep the finger bottom above the inferred plane.
        point[2] = max(
            point[2], a[2] - abs(b.axes[2]) @ b.size / 2 + p.finger_m[2] / 2 + p.clearance_m * 3
        )
        contact = pose(point, rot)
        backoff = -x * max(0.03, p.palm_m[0] / 2)
        entry = shifted(contact, backoff)
        end = shifted(contact, z - a)
        retreat = shifted(end, backoff)
        up = np.array([0, 0, p.lift_m])
        for name, tcp, center in [
            ("approach", shifted(entry, up), a),
            ("descent", entry, a),
            ("contact", contact, a),
            ("push", end, z),
            ("retreat", retreat, z),
            ("exit", shifted(retreat, up), z),
        ]:
            nodes.append(Node(stage=name, tcp=tcp, width=0, obj=shifted(b.pose, center - start)))
    return Candidate(target=b.ref, dest=d.ref, mode="push", side=side, nodes=nodes)


def _grips(scene, b, p):
    if scene.arm.held:
        rel = scene.arm.object_in_tcp
        if rel and scene.arm.held == b.ref:
            yield scene.arm.tcp, scene.arm.width_m, rel
        return
    # Horizontal minimum span of the supplied 3D box, projected onto the jaws.
    axes = [v[:2] for v in b.axes.T if np.linalg.norm(v[:2]) > 1e-6]
    axes = [unit(v) for v in axes]
    jaw = min(axes, key=lambda v: abs(v @ b.axes[:2]) @ b.size)
    width = float(abs(jaw @ b.axes[:2]) @ b.size)
    if width > p.max_width_m:
        return
    rot = np.column_stack([np.r_[perp(jaw), 0], np.r_[jaw, 0], [0, 0, -1]])
    points = grasp_zones(b)
    top = abs(b.axes[2]) @ b.size / 2
    if top > p.finger_m[2] / 2:
        points.insert(0, b.xyz + np.array([0, 0, top - p.finger_m[2] / 2]))
    for point in points:
        tcp = pose(point, rot)
        rel = Pose3D.from_matrix(np.linalg.inv(tcp.to_matrix()) @ b.pose.to_matrix(), "ee_tcp")
        yield tcp, width, rel


def _placement(scene, b, d, grip, end_axes, roll, p, release_gap=0.0):
    tcp, width, rel = grip
    support_body = support(scene, d)
    n = support_body.axes[:, 2]
    surface = support_body.xyz + n * support_body.size[2] / 2
    origin = d.xyz + n * ((surface - d.xyz) @ n)
    center = origin + n * (abs(n @ end_axes) @ b.size / 2 + release_gap)
    obj_end = pose(center, end_axes)
    goal = Pose3D.from_matrix(obj_end.to_matrix() @ np.linalg.inv(rel.to_matrix()))
    nodes = [Node(stage="start", tcp=scene.arm.tcp, width=scene.arm.width_m, obj=b.pose)]
    if not scene.arm.held:
        nodes.extend(
            [
                Node(
                    stage="approach",
                    tcp=shifted(tcp, [0, 0, p.lift_m]),
                    width=p.max_width_m,
                    obj=b.pose,
                ),
                Node(stage="descent", tcp=tcp, width=p.max_width_m, obj=b.pose),
                Node(stage="grasp", tcp=tcp, width=width, obj=b.pose),
            ]
        )
    high = max(tcp.xyz[2], goal.xyz[2]) + p.lift_m
    before = shifted(tcp, [0, 0, high - tcp.xyz[2]])
    rotated = Pose3D(xyz=before.xyz, quat_xyzw=goal.quat_xyzw)
    # Approach and withdrawal follow the actual support or aperture normal.
    approach = shifted(goal, np.asarray(d.opening or n) * p.lift_m)
    for stage, point in [
        ("lift", before),
        ("rotate", rotated),
        ("transfer", approach),
        ("place", goal),
    ]:
        carried = Pose3D.from_matrix(point.to_matrix() @ rel.to_matrix())
        nodes.append(Node(stage=stage, tcp=point, width=width, obj=carried, attached=True))
    for stage, point in [("release", goal), ("exit", approach)]:
        nodes.append(Node(stage=stage, tcp=point, width=p.max_width_m, obj=obj_end))
    return Candidate(
        target=b.ref,
        dest=d.ref,
        mode="measured" if scene.arm.held else "predicted",
        nodes=nodes,
        attachment=rel,
        unknown=("short settling gap",) if release_gap else (),
        roll_deg=roll,
    )


def generate(scene, step, c, p, *, expanded=False):
    b, d = scene.body(step.target), scene.body(step.dest)
    if not b or not d or b.ref == d.ref:
        raise ValueError("missing or ambiguous target or destination")
    if "unobserved thickness" in b.unknown:
        raise ValueError("missing payload thickness")
    if step.action == "planar_push":
        if c.roll_deg is not None or scene.arm.held:
            raise ValueError("push requires empty jaws and no wrist roll")
        for side in [c.side] if c.side else ["direct", "left", "right"]:
            yield _push(scene, b, d, side, p)
        if expanded and len(scene.bodies) > 2:
            for bend in (0.16, 0.52):
                for side in [c.side] if c.side else ["left", "right"]:
                    if side != "direct":
                        yield _push(
                            scene,
                            b,
                            d,
                            side,
                            p.model_copy(update={"lift_m": p.lift_m + 0.04}),
                            bend,
                        )
        return
    if c.side:
        raise ValueError("contact side applies only to push")
    floor = support(scene, d)
    if not floor or "support normal" in floor.unknown:
        raise ValueError("physical support plane not established")
    if scene.arm.held:
        if scene.arm.held != b.ref or not scene.arm.object_in_tcp:
            raise ValueError("missing measured attachment")
        if not np.allclose(
            scene.arm.tcp.to_matrix() @ scene.arm.object_in_tcp.to_matrix(),
            b.pose.to_matrix(),
            atol=1e-4,
        ):
            raise ValueError("inconsistent measured attachment")
    long, known = long_axis(b)
    slot = max(d.size[:2]) >= 1.12 * min(d.size[:2])
    if slot and not known:
        raise ValueError("ambiguous payload axis")
    axis = d.axes[:, int(d.size[1] > d.size[0])] if slot else b.axes[:, long]
    rolls = [c.roll_deg] if c.roll_deg is not None else ([0, 90, -90, 180] if slot else [0])
    grips = list(_grips(scene, b, p))
    if not grips:
        raise ValueError("no grasp within jaw span")
    # Interleave grip, end and roll alternatives under small result budgets.
    variants = list(product(rolls, ([1, -1] if slot else [1])))
    if expanded and cradle(d, floor):
        # Compare both ends and rolls around the long axis. A small release
        # clearance is provisional and cannot certify final support.
        for roll, sign in variants:
            dst = axis * sign
            align, _ = Rotation.align_vectors([dst], [b.axes[:, long]])
            end = Rotation.from_rotvec(dst * np.deg2rad(roll)) * align
            gap = min(0.024, min(b.size) * 0.5)
            yield _placement(scene, b, d, grips[0], end.as_matrix() @ b.axes, roll, p, gap)
    for shift in range(len(grips)):
        for i, (roll, sign) in enumerate(variants):
            grip = grips[(shift + i // 2) % len(grips)]
            v = b.axes[:, long]
            dst = axis * sign
            cross = np.cross(v, dst)
            if np.linalg.norm(cross) < 1e-8:
                align = Rotation.from_rotvec(
                    np.pi * b.axes[:, (long + 1) % 3] if v @ dst < 0 else np.zeros(3)
                )
            else:
                align = Rotation.from_rotvec(unit(cross) * np.arccos(np.clip(v @ dst, -1, 1)))
            rot = Rotation.from_rotvec(dst * np.deg2rad(roll)) * align
            yield _placement(scene, b, d, grip, rot.as_matrix() @ b.axes, roll, p)
    if not scene.arm.held and len(scene.bodies) > 2:
        # Reverse the wrist, keeping the closing axis and recomputing attachment.
        for tcp, width, _ in grips:
            reverse = pose(tcp.xyz, tcp.to_matrix()[:3, :3] @ np.diag([-1, -1, 1]))
            rel = Pose3D.from_matrix(
                np.linalg.inv(reverse.to_matrix()) @ b.pose.to_matrix(), "ee_tcp"
            )
            raised = p.model_copy(update={"lift_m": p.lift_m + 0.04})
            for roll, sign in variants:
                alignment, _ = Rotation.align_vectors([axis * sign], [b.axes[:, long]])
                end = Rotation.from_rotvec(axis * sign * np.deg2rad(roll)) * alignment
                yield _placement(
                    scene, b, d, (reverse, width, rel), end.as_matrix() @ b.axes, roll, raised
                )
