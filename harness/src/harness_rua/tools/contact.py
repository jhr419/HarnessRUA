"""Front access to horizontal bars and post-closure contact calibration."""

import numpy as np
from scipy.spatial.transform import Rotation

from harness_rua.core.types import Pose3D
from harness_rua.tools.tier1_core import ToolError


def front_approach(core, obj, contact, normal):
    # The wrist housing needs room above the bar. Use less pitch under a second handle.
    if core.gt:
        centers = [
            e["handle_center_world"]
            for e in core.gt.scene().values()
            if e.get("handle_center_world")
        ]
        points = np.asarray(centers).reshape(-1, 3)
    else:
        points = core.tm.depth_points(core.adapter.get_camera_frame(obj.source_camera))
    transform = core.tm.get_transform("arm_base", "world")
    delta = points @ transform[:3, :3].T + transform[:3, 3] - contact
    overhead = np.any(
        (np.linalg.norm(delta[:, :2], axis=1) < 0.025)
        & (delta[:, 2] > 0.045)
        & (delta[:, 2] < 0.115)
    )
    tilt = 10 if overhead else 13
    yaw = Rotation.from_euler("z", np.arctan2(-normal[0], normal[1]))

    def pose(pos, pitch=90 + tilt):
        return Pose3D(
            xyz=pos,
            quat_xyzw=(yaw * Rotation.from_euler("x", pitch, degrees=True)).as_quat(),
            frame_id="arm_base",
        )

    # Rotate away from the fixture before lowering the open fingers.
    profile = core.adapter.profile
    clearance = (0.70 * (profile.max_reach_xy or 0.80), -0.01, profile.default_z_safe - 0.062)
    front = contact + 0.12 * normal
    goal = contact if overhead else contact - 0.003 * normal - [0, 0, 0.001]
    width = float(np.clip(obj.size_xyz[2] + 0.024, 0.04, 0.05))
    return [
        pose(clearance, 135),
        pose(clearance),
        pose(front + [0, 0, 0.105]),
        pose(front),
        pose(goal),
    ], width


def recalibrate(contact, stroke, tcp, pivot=None):
    """Preserve planned displacement/rotation while changing the grasp attachment."""
    reference = Rotation.from_quat(contact.quat_xyzw).inv()
    result = []
    for waypoint in stroke:
        if pivot is None:
            position = np.add(tcp.xyz, np.subtract(waypoint.xyz, contact.xyz))
            orientation = waypoint.quat_xyzw
        else:
            delta = Rotation.from_quat(waypoint.quat_xyzw) * reference
            position = np.add(pivot, delta.apply(np.subtract(tcp.xyz, pivot)))
            orientation = (delta * Rotation.from_quat(tcp.quat_xyzw)).as_quat()
        result.append(Pose3D(xyz=position, quat_xyzw=orientation))
    return result


def partial_grip(core, arm_id, width, actions):
    result = core.command("set_contact_width", arm_id, width)
    actions.append(dict(stage="partial_grip", width_m=width, result=result.model_dump(mode="json")))
    if not result.success:
        raise ToolError(result.status.value, "Preload width did not settle", execution=result)
    return result.substeps
