"""Conservative swept boxes. A positive SAT separation is a distance lower bound."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import cradle, support


def gaps(left, right):
    """15 separating axes per sample for two OBBs with column basis vectors."""
    a, A, h = left
    b, B, k = right
    B = np.broadcast_to(B, A.shape)
    cross = np.cross(A.transpose(0, 2, 1)[:, :, None], B.transpose(0, 2, 1)[:, None]).reshape(
        len(A), 9, 3
    )
    norm = np.linalg.norm(cross, axis=2, keepdims=True)
    axes = np.concatenate(
        [A.transpose(0, 2, 1), B.transpose(0, 2, 1), cross / np.maximum(norm, 1e-10)], axis=1
    )
    projection = abs(np.einsum("nki,ni->nk", axes, a - b))
    dist = projection - (abs(axes @ A) @ h + abs(axes @ B) @ k)
    dist[:, 6:][norm[:, :, 0] < 1e-10] = -np.inf
    return dist.max(1)


def interpolation(a, b, radius, p):
    start = Rotation.from_quat(a.tcp.quat_xyzw)
    rotation = (Rotation.from_quat(b.tcp.quat_xyzw) * start.inv()).as_rotvec()
    dx = np.subtract(b.tcp.xyz, a.tcp.xyz)
    dw = b.width - a.width
    # Sum of TCP travel, angular arc at the farthest point and jaw travel.
    length = np.linalg.norm(dx) + np.linalg.norm(rotation) * radius + abs(dw) / 2
    if not b.attached:
        length += np.linalg.norm(np.subtract(a.obj.xyz, b.obj.xyz))
    n = min(p.max_intervals, max(1, math.ceil(length / (2 * p.sample_error_m))))
    t = np.linspace(0, 1, n + 1)[:, None]
    R = (Rotation.from_rotvec(t * rotation) * start).as_matrix()
    return t, a.tcp.xyz + t * dx, R, (a.width + t * dw) / 2, float(length / (2 * n))


def _segment(a, b, item, obstacles, plan, allowed_support, p):
    finger, palm, wrist = [np.array(size) / 2 for size in (p.finger_m, p.palm_m, p.wrist_m)]
    reach = finger[2] + 0.004
    radius = (
        reach
        + 2 * np.linalg.norm(palm)
        + 2 * np.linalg.norm(wrist)
        + np.linalg.norm(finger)
        + max(a.width, b.width) / 2
    )
    if b.attached:
        radius = max(radius, np.linalg.norm(plan.attachment.xyz) + np.linalg.norm(item.size) / 2)
    t, xyz, R, half_width, error = interpolation(a, b, radius, p)
    hands = {
        "finger_l": (xyz + (half_width + finger[1]) * R[:, :, 1], R, finger),
        "finger_r": (xyz - (half_width + finger[1]) * R[:, :, 1], R, finger),
        "palm": (xyz - (reach + palm[2]) * R[:, :, 2], R, palm),
        "wrist": (xyz - (reach + 2 * palm[2] + wrist[2]) * R[:, :, 2], R, wrist),
    }
    if b.attached:
        mat = plan.attachment.to_matrix()
        center = xyz + R @ mat[:3, 3]
        basis = R @ mat[:3, :3]
    else:
        center = a.obj.xyz + t * np.subtract(b.obj.xyz, a.obj.xyz)
        basis = np.broadcast_to(a.obj.to_matrix()[:3, :3], R.shape)
    payload = (center, basis, np.array(item.size) / 2)
    nearest = None
    collisions = []
    allowed = []
    uncertain = []

    def compare(part, box, ref, obstacle, permit=False, relative=False):
        nonlocal nearest
        raw = gaps(box, obstacle)
        # Moving together rigidly makes the internal hand/payload gap constant.
        bound = error
        if relative and b.attached:
            bound = 0.0
        elif relative and a.obj.xyz != b.obj.xyz:
            bound = 2 * error
        threshold = -p.contact_tol_m if permit else p.clearance_m
        i = int(np.argmin(raw))
        lower = float(raw[i] - bound)
        pair = [part, ref]
        if permit:
            if lower <= p.clearance_m:
                allowed.append(pair)
        elif nearest is None or lower < nearest["gap_m"]:
            nearest = dict(pair=pair, gap_m=lower)
        if lower < threshold - 1e-10:
            # Clearance margins alone are not sampled penetrations.
            hits = np.flatnonzero(raw < min(0, threshold) - 1e-10)
            j = int(hits[0]) if hits.size else i
            event = dict(
                pair=pair,
                t=float(t[j, 0]),
                tcp_xyz=xyz[j],
                part_center=box[0][j],
                gap_m=lower,
                sampled_gap_m=float(raw[j]),
            )
            (collisions if hits.size else uncertain).append(event)

    for part, box in hands.items():
        touch = part.startswith("finger") and (
            b.attached or b.stage in {"grasp", "release", "contact", "push", "retreat"}
        )
        compare(part, box, item.ref, payload, touch, True)
    # Conservative broad phase encloses every sampled OBB plus interpolation error.
    boxes = [*hands.values(), payload]
    lower = np.min([np.min(v[0], axis=0) - np.linalg.norm(v[2]) for v in boxes], axis=0)
    upper = np.max([np.max(v[0], axis=0) + np.linalg.norm(v[2]) for v in boxes], axis=0)
    for o in obstacles:
        half = abs(o.axes) @ o.size / 2 + error + p.clearance_m
        if np.any(o.xyz + half < lower) or np.any(o.xyz - half > upper):
            continue
        static = o.xyz, o.axes, np.array(o.size) / 2
        for part, box in hands.items():
            compare(part, box, o.ref, static)
        if b.attached or plan.mode == "push" or b.stage in ("release", "exit"):
            permitted = o.ref == allowed_support and b.stage in (
                "place",
                "release",
                "exit",
                "push",
                "retreat",
                "contact",
                "approach",
                "descent",
            )
            if plan.mode != "push" and b.stage not in ("place", "release", "exit"):
                permitted = False
            # A strictly separating lift may start in contact with the original support.
            # This exemption never covers fingers, lateral motion or penetration.
            if b.stage == "lift" and o.kind == "surface":
                local = o.axes.T @ np.subtract(a.obj.xyz, o.xyz)
                extent = abs(o.axes.T @ a.obj.to_matrix()[:3, :3]) @ item.size / 2
                delta = np.subtract(b.obj.xyz, a.obj.xyz)
                if (
                    o.axes[2, 2] > 0.99
                    and abs(local[2] - extent[2] - o.size[2] / 2) <= p.contact_tol_m
                    and np.all(abs(local[:2]) + extent[:2] <= np.array(o.size[:2]) / 2)
                    and delta[2] > 0
                    and np.linalg.norm(delta[:2]) < 1e-8
                ):
                    permitted = True
            compare("payload", payload, o.ref, static, permitted)
    if b.attached and not all([finger, item.ref] in allowed for finger in ("finger_l", "finger_r")):
        # A measured eccentric attachment can have only one pad on the
        # enclosing box. Keep missing contact evidence explicit for predictions.
        if plan.mode != "measured" or not any(name == item.ref for _, name in allowed):
            uncertain.append(dict(reason="bilateral payload contact unconfirmed"))
    if b.stage in {"grasp", "contact", "push"} and not any(
        k.startswith("finger") and name == item.ref for k, name in allowed
    ):
        uncertain.append(dict(reason="finger contact not established"))
    return dict(
        stage=b.stage,
        samples=len(t),
        error_m=error,
        nearest=nearest,
        conflicts=sorted(collisions, key=lambda e: e["t"]),
        permitted=allowed,
        uncertain=uncertain,
    )


def evaluate(scene, plan, p):
    item = scene.body(plan.target)
    dest = scene.body(plan.dest)
    surface = support(scene, dest)
    unknown = list(dict.fromkeys([*scene.unknown, *plan.unknown, *item.unknown, *dest.unknown]))
    obstacles = [o for o in scene.bodies if o.kind != "region" and o.ref != item.ref]
    for o in obstacles:
        if o.unknown:
            unknown.extend(o.unknown)
    if scene.arm.width_m > p.max_width_m:
        unknown.append("jaw opening outside configured bounds")
    if dest.opening is None and plan.mode != "push":
        unknown.append("opening direction unconfirmed")
    if not surface:
        unknown.append("support surface unverified")
    segments = [
        _segment(a, b, item, obstacles, plan, surface.ref if surface else None, p)
        for a, b in zip(plan.nodes, plan.nodes[1:])
    ]
    if scene.workspace:
        for segment, a, b in zip(segments, plan.nodes, plan.nodes[1:]):
            if scene.workspace.outside(a.tcp, b.tcp):
                segment["conflicts"].append(
                    dict(pair=["tcp", "workspace"], start=a.tcp.xyz, end=b.tcp.xyz)
                )
    if any(s["uncertain"] for s in segments):
        unknown.append("contact evidence or sampling margin insufficient")
    if surface:
        last = plan.nodes[-1].obj
        rel = surface.axes.T @ np.subtract(last.xyz, surface.xyz)
        extent = abs(surface.axes.T @ last.to_matrix()[:3, :3]) @ item.size / 2
        if abs(rel[2] - extent[2] - surface.size[2] / 2) > p.contact_tol_m:
            unknown.append("support contact not established")
        bounds = np.array(surface.size[:2]) / 2 + p.contact_tol_m
        if cradle(dest, surface):
            axis = dest.axes[:, int(dest.size[1] > dest.size[0])]
            delta = np.subtract(last.xyz, dest.xyz)
            span = abs(axis @ last.to_matrix()[:3, :3]) @ item.size / 2
            if abs(axis @ delta) + span > max(dest.size[:2]) / 2 + p.contact_tol_m or np.any(
                abs(rel[:2]) > bounds
            ):
                unknown.append("cradle center or longitudinal fit unconfirmed")
        elif np.any(abs(rel[:2]) + extent[:2] > bounds):
            unknown.append("insufficient support footprint")
    blocked = any(s["conflicts"] for s in segments)
    outside = any("workspace" in c["pair"] for s in segments for c in s["conflicts"])
    verdict = (
        "unreachable"
        if outside
        else "contact_predicted"
        if blocked
        else "uncertain"
        if unknown
        else "feasible"
    )
    return dict(
        verdict=verdict,
        unknown_reasons=list(
            dict.fromkeys(
                unknown
                + [v["reason"] for seg in segments for v in seg["uncertain"] if "reason" in v]
            )
        ),
        nearest_clearance_m=min(
            (s["nearest"]["gap_m"] for s in segments if s["nearest"]), default=None
        ),
        segments=segments,
        checked=["finger_l", "finger_r", "palm", "wrist", "payload", "supplied obstacles"],
        unchecked=([] if scene.workspace else ["TCP reach"])
        + ["arm links", "IK", "friction", "dynamic stability", "deformation"],
        next_observation="additional calibrated view or measured attachment" if unknown else None,
    ), list(dict.fromkeys(unknown))
