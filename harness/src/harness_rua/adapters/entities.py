"""Live MuJoCo geometry. No task predicates, rewards or initial-state labels."""

import numpy as np
from scipy.spatial.transform import Rotation

from harness_rua.core.types import Pose3D


def geom_bounds(m, d, ids):
    # geom_aabb is in geom coordinates, including the mesh's local offset.
    boxes = m.geom_aabb[ids]
    rot = d.geom_xmat[ids].reshape(-1, 3, 3)
    ctr = d.geom_xpos[ids] + (rot @ boxes[:, :3, None]).squeeze(-1)
    radii = (abs(rot) @ boxes[:, 3:, None]).squeeze(-1)
    return (ctr - radii).min(0), (ctr + radii).max(0)


def entity(name, category, lo, hi):
    center = Pose3D(xyz=(lo + hi) / 2)
    return dict(
        entity_id=name,
        category=category,
        pose_world=center,
        center_pose_world=center,
        grasp_pose_world=center,
        size_xyz=tuple(hi - lo),
        support_z=float(lo[2]),
        protrusion_m=float(hi[2] - lo[2]),
    )


def libero_entities(adapter):
    from harness_rua.core.skills import SkillRegistry
    from harness_rua.tools.geometry import section_feature

    if not hasattr(adapter, "_geometry_params"):
        adapter._geometry_params = SkillRegistry().params
    domain = adapter.env.env
    m, d = adapter.sim.model._model, adapter.sim.data._data
    base = d.xmat[m.body("robot0_base").id].reshape(3, 3)
    profile = adapter.profile
    closure = base @ Rotation.from_quat(profile.default_grasp_quat_xyzw).apply(
        profile.gripper_closing_axis_tcp
    )
    roots = tuple(domain.objects_dict) + tuple(domain.fixtures_dict)
    sites = {}
    for i in range(m.nsite):
        name = m.site(i).name
        if not name.startswith(tuple(r + "_" for r in roots)) or name.endswith("_default_site"):
            continue
        pos = d.site_xpos[i]
        rot = d.site_xmat[i].reshape(3, 3)
        half = abs(rot) @ m.site_size[i]
        container = name.endswith("_region") and ("contain" in name or "cabinet" in name)
        s = entity(
            name, "container_region" if container else "support_region", pos - half, pos + half
        )
        if container:
            s.update(region_rotation=rot.tolist(), region_half_size=tuple(m.site_size[i]))
        if not container:
            s["support_owner"] = max((r for r in roots if name.startswith(r + "_")), key=len)
        s["site_body"] = m.body(m.site_bodyid[i]).name
        sites[name] = s
    results = list(sites.values())
    for root in roots:
        bodies = [i for i in range(m.nbody) if m.body(i).name.startswith(root + "_")]
        ids = np.flatnonzero(np.isin(m.geom_bodyid, bodies))
        if not len(ids):
            continue
        collision = ids[m.geom_group[ids] == 0]
        lo, hi = geom_bounds(m, d, collision if len(collision) else ids)
        region = sites.get(root + "_contain_region") or sites.get(root + "_cook_region")
        category = (
            region["category"]
            if region
            else (
                "support_region"
                if "plate" in root or root in domain.fixtures_dict
                else "rigid_object"
            )
        )
        obj = entity(root, category, lo, hi)
        obj["movable"] = root in domain.objects_dict
        if root in domain.objects_dict:
            obj["body_origin"] = tuple(d.xpos[domain.obj_body_id[root]])
        if region:
            obj.update(center_pose_world=region["pose_world"], region_id=region["entity_id"])
        elif category == "support_region":
            obj["center_pose_world"] = Pose3D(xyz=(*obj["pose_world"].xyz[:2], hi[2]))
        else:
            grasp = (lo + hi) / 2
            grasp[2] = hi[2] - min(0.024, (hi[2] - lo[2]) * 0.45)
            obj["grasp_pose_world"] = Pose3D(xyz=grasp)
            if len(collision):
                boxes = m.geom_aabb[collision]
                rot = d.geom_xmat[collision].reshape(-1, 3, 3)
                ctr = d.geom_xpos[collision] + (rot @ boxes[:, :3, None]).squeeze(-1)
                obj.update(
                    section_feature(
                        ctr, rot * boxes[:, None, 3:], lo, hi, adapter._geometry_params, closure
                    )
                )
        results.append(obj)
        for b in bodies:
            j = m.body_jntadr[b]
            if j < 0 or m.jnt_type[j] not in (2, 3):
                continue
            geoms = collision[m.geom_bodyid[collision] == b]
            if not len(geoms):
                continue
            sign = 1 if abs(m.jnt_range[j, 1]) >= abs(m.jnt_range[j, 0]) else -1
            axis = d.xaxis[j]
            name = m.body(b).name
            if m.jnt_type[j] == 2:
                normal = axis * sign
                g = max(geoms, key=lambda i: d.geom_xpos[i] @ normal)
                part = entity(name, "articulated_drawer", *geom_bounds(m, d, [g]))
                region = next(
                    (
                        s
                        for n, s in sites.items()
                        if m.site_bodyid[m.site(n).id] == b and s["category"] == "container_region"
                    ),
                    None,
                )
                if region:
                    part.update(
                        center_pose_world=region["pose_world"], region_id=region["entity_id"]
                    )
                results.append(
                    entity(name + "_moving_bounds", "obstacle", *geom_bounds(m, d, geoms))
                )
                part.update(
                    handle_center_world=tuple(d.geom_xpos[g]),
                    outward_normal_base=tuple(base.T @ normal),
                    handle_axis_world=tuple(
                        d.geom_xmat[g].reshape(3, 3)[:, np.argmax(m.geom_size[g])]
                    ),
                )
            else:
                pivot = d.xanchor[j]
                # Reject the low circular flange. Choose the most eccentric upper pad.
                top = max(d.geom_xpos[geoms, 2])
                pads = [i for i in geoms if d.geom_xpos[i, 2] >= top - 0.004]
                g = max(pads, key=lambda i: np.linalg.norm(np.cross(d.geom_xpos[i] - pivot, axis)))
                part = entity(name, "articulated_knob", *geom_bounds(m, d, [g]))
                part.update(
                    hinge_pivot_world=tuple(pivot),
                    hinge_axis_world=tuple(axis),
                    lever_contact_world=tuple(d.geom_xpos[g]),
                )
            part.update(
                joint_range=tuple(m.jnt_range[j]),
                joint_qpos=float(d.qpos[m.jnt_qposadr[j]]),
                opening_sign=sign,
            )
            results.append(part)
    return results
