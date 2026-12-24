"""Measured, staged disengagement using the same dispatcher as the transfer."""

import numpy as np
from scipy.spatial.transform import Rotation


def probe(core, obj):
    if core.gt:
        return core.gt.live(obj)["pose_world"].xyz[2]
    # Upper surface under the fingers from a fixed RGB-D camera.
    frame = core.adapter.get_camera_frame(core.adapter.profile.camera_ids[0])
    pts = core.tm.depth_points(frame)
    tcp = core.adapter.get_arm_state().tcp_pose_world
    near = pts[
        (np.linalg.norm(pts[:, :2] - tcp.xyz[:2], axis=1) < 0.025)
        & (pts[:, 2] < tcp.xyz[2] - 0.005)
    ]
    return float(np.percentile(near[:, 2], 85)) if len(near) > 20 else None


def disengage(c, target_ref, arm_id):
    p = c.skills.params
    obj = c.world.objects[target_ref]
    if not getattr(c.adapter, "staged_release", False):
        return

    def move(delta, stage):
        tcp = c.adapter.get_arm_state(arm_id).tcp_pose_world
        goal = tcp.model_copy(update={"xyz": tuple(np.add(tcp.xyz, delta))})
        c._check_pose(goal)
        pid = f"plan_{len(c.world.cached_plans)}"
        c.world.cached_plans[pid] = [goal]
        c.plan_meta[pid] = dict(stage=stage, entity_ref=obj.object_id, skill_id="release")
        c.exec_motion(arm_id, pid)

    before = probe(c, obj)
    move([0, 0, p.test_lift], "release_probe")
    after = probe(c, obj)
    contacts = c.adapter.release_contacts(obj.gt_entity_id) if c.gt else set()
    if not contacts and (before is None or after is None or after - before <= p.snag_rise):
        return
    tcp = c.adapter.get_arm_state(arm_id).tcp_pose_world
    axis = Rotation.from_quat(tcp.quat_xyzw).apply(c.adapter.profile.gripper_closing_axis_tcp)
    axis[2] = 0
    axis /= max(np.linalg.norm(axis), 1e-9)
    # A single finger should move away from the held body, not across it.
    sign = c.adapter.contact_side(contacts, tcp, axis) if contacts else 0
    if not sign and c.gt:
        sign = np.sign(np.dot(np.subtract(tcp.xyz, c.gt.live(obj)["pose_world"].xyz), axis))
    if contacts and after - before <= p.snag_rise:
        delta = axis * sign * 0.008
        delta[2] = 0.006
        move(delta, "release_residual")
        if not c.adapter.release_contacts(obj.gt_entity_id):
            return
    move([0, 0, -min(p.lower, p.test_lift)], "snag_lower")
    move((sign or 1) * axis * p.sidestep, "snag_disengage")


def release(core, arm_id, target_ref, plan_id):
    """Open after arrival and follow the measured disengagement or planned exit."""
    core.exec_gripper(arm_id, "open")
    exit_id = core.plan_meta.get(plan_id, {}).get("exit_plan")
    if exit_id:
        core.exec_motion(arm_id, exit_id)
    else:
        disengage(core, target_ref, arm_id)
        core.lift(arm_id)
