"""Adapt the current sensor boundary to the immutable B1 geometry registry."""

import numpy as np

from harness_rua.core.types import BBox2D
from harness_rua.tools.readonly.snapshot import (
    Body,
    FailedTrace,
    ObservationSnapshot,
    Step,
    Workspace,
    arm_state,
    gt_bodies,
    observe,
)


def snapshot(e, dest=None):
    c, w = e.core, e.world
    c.adapter.sync_transforms(c.tm)
    frame = c.adapter.get_camera_frame(w.active_camera)
    state = c.adapter.get_arm_state(e.primary_arm_id)
    workspace = Workspace.capture(c.adapter.profile, c.tm)
    steps = ()
    target = e.target_ref
    if dest and target and getattr(e, "operation", None):
        steps = (
            Step(
                ref="intent",
                target=target,
                dest=dest,
                action="planar_push" if e.operation == "push" else "pick_place",
            ),
        )
    elif dest and target and w.task_plan:
        task = w.task_plan[e.step_index]
        steps = (Step(ref=task.step_id, target=target, dest=dest, action=task.action_desc),)
    common = dict(steps=steps, scene_version=w.scene_version, workspace=workspace)
    if not c.gt:
        boxes = {}
        h, width = frame.rgb.shape[:2]
        for key, o in w.objects.items():
            if (
                o.status != "observed"
                or not o.pose_valid
                or o.pose_version != w.scene_version
                or o.source_camera != w.active_camera
                or o.camera_to_world is None
                or o.bbox_1000 is None
                or not np.allclose(o.camera_to_world, frame.cam_to_world)
            ):
                continue
            u, v, x, y = np.rint(np.array(o.bbox_1000) * [width, h, width, h] / 1000).astype(int)
            if 0 <= u < x <= width and 0 <= v < y <= h:
                boxes[key] = BBox2D(u1=u, v1=v, u2=x, v2=y)
        scene = observe(
            frame,
            boxes,
            regions=[dest or e.dest_ref],
            state=state,
            bundle_root=e.root if hasattr(e, "root") else c.gate.root,
            **common,
        )
    else:
        entities = c.gt.scene()
        if steps:
            objects = collision_scene(e, entities, target, dest)
            bodies, missing = objects
        else:
            bodies = gt_bodies(entities.values())
            missing = ("semantic scene only",)
        scene = ObservationSnapshot(
            source="gt",
            arm=arm_state(state),
            timestamp_s=frame.timestamp,
            calibration="world collision bounds" if steps else "world entity bounds",
            bodies=bodies,
            unknown=missing,
            **common,
        )
    held = next((k for k, o in w.objects.items() if o.status == "held"), None)
    arm = scene.arm.model_copy(update=dict(held=held, object_in_tcp=w.grasp_offsets_tcp.get(held)))
    return scene.model_copy(
        update=dict(arm=arm, failed_traces=FailedTrace.from_memory(w.failure_memory))
    )


def collision_scene(e, entities, target, dest):
    w = e.world
    obj, goal = w.objects[target], w.objects[dest]
    payload = entities.get(obj.gt_entity_id)
    if not payload or not hasattr(e.adapter, "collision_bounds"):
        return (), ("missing physical geometry",)
    item = Body(ref=target, pose=payload["pose_world"], size=payload["size_xyz"], source="aabb")
    region = entities.get(goal.gt_entity_id)
    if region:
        d = gt_bodies([region])[0].model_copy(update=dict(ref=dest, kind="region"))
    else:
        d = Body(
            ref=dest, pose=goal.pose_world, size=goal.size_xyz, kind="region", source="semantic"
        )
    boxes = e.adapter.collision_bounds(obj.gt_entity_id)
    return bind_support(item, d, boxes, bool(region or goal.anchor_ref))


def upward_face(box):
    """Re-index a collider without changing its occupied volume."""
    from scipy.spatial.transform import Rotation

    k = int(np.argmax(abs(box.axes[2])))
    indices = [(k + 1) % 3, (k + 2) % 3, k]
    axes = box.axes[:, indices]
    if axes[2, 2] < 0:
        axes[:, 1:] *= -1
    pose = box.pose.model_copy(update={"quat_xyzw": tuple(Rotation.from_matrix(axes).as_quat())})
    return box.model_copy(update=dict(size=tuple(box.size[i] for i in indices), pose=pose))


def bind_support(item, d, boxes, can_bind):
    boxes = tuple(upward_face(b) if b.kind == "surface" else b for b in boxes)
    # Only an actual oriented box face can certify support.
    narrow = max(d.size[:2]) >= 2.4 * min(d.size[:2])
    planes = []
    for b in boxes:
        if b.kind != "surface" or b.axes[2, 2] < 0.7:
            continue
        local = b.axes.T @ (d.xyz - b.xyz)
        edge_tol = 0.003 if narrow else 0.0
        if np.all(np.abs(local[:2]) <= np.array(b.size[:2]) / 2 + edge_tol) and abs(
            local[2] - b.size[2] / 2
        ) <= max(0.02, d.size[2] / 2 + 0.01):
            planes.append((abs(local[2] - b.size[2] / 2), b))
    if planes and can_bind:
        surface = min(planes, key=lambda x: x[0])[1]
        d = d.model_copy(
            update=dict(
                support=surface.ref, opening=d.opening or tuple(surface.axes[:, 2]), unknown=()
            )
        )
    return (item, d, *boxes), () if d.support and not d.unknown else ("support not established",)
