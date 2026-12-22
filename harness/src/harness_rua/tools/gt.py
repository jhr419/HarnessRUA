"""Ground-truth backend for the same detection, projection and verification tools."""

import re

import numpy as np

from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import TrackedObject3D
from harness_rua.llm.client import image_part
from harness_rua.llm.prompt_loader import render

from .tier1_core import InteractionVerification, ToolError


def candidates(scene, desc, interaction=False, *, grasp=False, lookup_role=None, skills=True):
    scene = {k: v for k, v in scene.items() if "_table_" not in k and not k.startswith("table_")}
    if grasp:
        scene = {
            k: v for k, v in scene.items() if v.get("movable", v["category"] == "rigid_object")
        }
    text = desc.lower().replace("_", " ")
    words = set(re.findall("[a-z]+", text))
    if lookup_role == "anchor":
        roots = {k: v for k, v in scene.items() if "movable" in v}
        if desc in roots:
            return [desc], False
        matches = [k for k in roots if words & set(k.split("_"))]
        if matches:
            return matches, False
    if (
        skills
        and interaction
        and not grasp
        and desc in scene
        and scene[desc]["category"].startswith("articulated")
    ):
        return [desc], False
    if skills and interaction and not grasp:
        doors = [
            k
            for k, e in scene.items()
            if e["category"] == "articulated_door"
            and ("door" in words or words & set(k.split("_")))
        ]
        if doors:
            return doors, False
    if (
        skills
        and not grasp
        and not interaction
        and lookup_role != "anchor"
        and not words & {"drawer", "drawers"}
        and (
            lookup_role == "destination"
            or words
            & {
                "compartment",
                "caddy",
                "slot",
                "rack",
                "microwave",
                "cavity",
                "heating",
                "interior",
                "inside",
                "front",
                "back",
                "left",
                "right",
                "top",
            }
        )
    ):
        if desc in scene and scene[desc].get("site_body"):
            return [desc], False
        scores = {}
        for name, e in scene.items():
            if not name.endswith(("_region", "_side")) or e["category"] not in (
                "container_region",
                "support_region",
            ):
                continue
            tags = set(name.split("_"))
            matched = words & tags - {
                "region",
                "side",
                "contain",
                "top",
                "front",
                "back",
                "left",
                "right",
            }
            side = words & {"front", "back", "left", "right", "top"}
            if not matched and not (
                side & tags
                and words & {"compartment", "slot", "interior"}
                and e["category"] == "container_region"
            ):
                continue
            if "cabinet" in tags and "top" in words and "side" not in tags:
                continue
            scores[name] = (
                len(matched)
                + 5 * len(side & tags)
                + 2 * int("heating" in tags and "top" not in words)
                + int("cook" in tags and "top" not in words)
            )
        if scores:
            return [k for k in scores if scores[k] == max(scores.values())], False
    if desc in scene:
        return [desc], False
    relation = re.search(
        r"\b(between|near|behind|beside|next to|left of|right of|in front of|closest to|on top of|on the left|on the right)\b",
        text,
    )
    if grasp:
        relation = re.search(
            r"\b(?:in front of|on top of|next to|left of|right of|closest to|in|inside|within|into|on|onto|atop|from|under|above|between|near|behind|beside)\b",
            text,
        )
        subject = text[: relation.start()] if relation else text
        nouns = [
            w for w in re.findall("[a-z]+", subject) if w not in {"a", "an", "the", "of", "and"}
        ]
        if nouns:
            words = set(nouns)
            group = [k for k in scene if nouns[-1] in re.findall("[a-z]+", k)]
            if len(group) > 1:
                return group, True
            scores = {k: len(words.intersection(re.findall("[a-z]+", k))) for k in scene}
            best = max(scores.values(), default=0)
            return [k for k in scores if best and scores[k] == best], bool(relation)
    if relation and relation.start() > 0:
        words = set(re.findall("[a-z]+", text[: relation.start()]))
    keys = list(scene)
    if words.intersection({"drawer", "drawers"}) or ("cabinet" in words and "handle" in words):
        region = (
            bool(words & {"interior", "inside", "opened", "compartment", "cavity"})
            and not interaction
        )
        kind = "container_region" if region else "articulated_drawer"
        levels = words & {"top", "middle", "bottom"}
        if words & {"upper", "uppermost", "topmost"}:
            levels.add("top")
        if "lower" in words:
            levels.add("bottom")
        return [
            k
            for k in keys
            if scene[k]["category"] == kind
            and (not region or "cabinet" in k or "drawer" in k)
            and (not levels or levels.intersection(k.split("_")))
        ], bool(relation)
    if words & {"knob", "lever", "switch", "dial", "button"} or ("stove" in words and interaction):
        return [k for k in keys if scene[k]["category"] == "articulated_knob"], bool(relation)
    if "stove" in words or "burner" in words:
        cook = [k for k in keys if k.endswith("_cook_region")]
        if cook:
            return cook, bool(relation)
    if {"cabinet", "top"} <= words:
        return [k for k in keys if "cabinet" in k and k.endswith("_top_side")], bool(relation)
    scores = {}
    for k in keys:
        if k.endswith(("_region", "_side", "_burner")) or scene[k]["category"].startswith(
            "articulated"
        ):
            continue
        tokens = set(re.findall("[a-z]+", k))
        scores[k] = len(words & tokens)
    best = max(scores.values(), default=0)
    return [k for k, v in scores.items() if best and v == best], bool(relation)


class GroundTruth:
    def __init__(self, core):
        self.core = core
        self.matches = {}
        self.before_lift = {}
        self.placement_metrics = {}

    def prepare_grasp(self, obj):
        scene = self.scene()
        self.before_lift = {
            k: e["pose_world"].xyz[2]
            for k, e in scene.items()
            if k != obj.gt_entity_id and e.get("body_origin") is not None
        }
        # Always start from the nominal rim on a retry.
        if obj.gt_entity_id in scene and scene[obj.gt_entity_id].get("grasp_pose_world"):
            obj.grasp_pose_world = scene[obj.gt_entity_id]["grasp_pose_world"]
        center = np.asarray(obj.pose_world.xyz)
        grasp = np.array((obj.grasp_pose_world or obj.pose_world).xyz)
        radial = grasp[:2] - center[:2]
        if obj.grasp_feature == "section" or np.linalg.norm(radial) < 0.03:
            return
        # Test both sides of a rim against the swept outer finger, not just TCP.
        axis = radial / np.linalg.norm(radial)

        # Check for a protruding drawer above the rim.
        for other in scene.values():
            if other.get("category") != "articulated_drawer":
                continue
            rel = np.subtract(other["pose_world"].xyz, center)
            if 0.04 < rel[2] < 0.21 and np.linalg.norm(rel[:2]) < 0.17:
                # Keep the wide palm outside the front corner and use an oblique rim chord.
                tangent = np.array([axis[1], -axis[0]])
                normal = self.core.tm.get_transform("world", "arm_base")[:3, :3] @ np.asarray(
                    other["outward_normal_base"]
                )
                outward = 1 if np.dot(axis, normal[:2]) >= 0 else -1
                side = -1 if np.dot(tangent, rel[:2]) > 0 else 1
                grasp[:2] = center[:2] + np.linalg.norm(radial) * (
                    0.8 * side * tangent + 0.6 * outward * axis
                )
                obj.grasp_pose_world = Pose3D(xyz=grasp)
                return

        def clearance(sign):
            finger = grasp.copy()
            finger[:2] = center[:2] + sign * (radial + 0.045 * axis)
            distances = []
            for k, e in scene.items():
                if k == obj.gt_entity_id or "body_origin" not in e:
                    continue
                half = np.array(e["size_xyz"]) / 2
                delta = np.subtract(finger, e["pose_world"].xyz)
                if delta[2] > half[2] + 0.015:
                    continue
                distances.append(np.linalg.norm(np.maximum(abs(delta[:2]) - half[:2], 0)))
            return min(distances, default=1.0)

        if clearance(1) < 0.024 and clearance(-1) > clearance(1):
            grasp[:2] = center[:2] - radial
            obj.grasp_pose_world = Pose3D(xyz=grasp)

    def scene(self):
        if hasattr(self.core.adapter, "task_skills_enabled"):
            self.core.adapter.task_skills_enabled = self.core.skills.enabled
        return {
            e["entity_id"]: e
            for e in self.core.adapter.list_gt_entities()
            if e.get("category") != "obstacle"
        }

    def live(self, tracked):
        item = self.scene().get(tracked.gt_entity_id)
        if not item:
            raise ToolError("EXC_NOT_FOUND", "Missing tracked entity")
        return item

    def detect(self, frame, desc):
        core = self.core
        core.adapter.sync_transforms(core.tm)
        scene = self.scene()
        active = next((s for s in core.world.task_plan if not s.completed), None)
        query = desc
        if active and core.lookup_role == "destination" and "drawer" in desc.lower():
            query = desc + " interior"
        grasp = bool(
            active
            and (
                active.action_desc in ("pick_place", "planar_push")
                or (
                    core.skills.enabled
                    and active.action_desc == "pull_push"
                    and active.dest_name
                    and active.direction not in ("open", "close")
                )
            )
            and core.lookup_role == "target"
        )
        ids, spatial = candidates(
            scene,
            query,
            active
            and active.action_desc not in ("pick_place", "planar_push")
            and core.lookup_role == "target",
            grasp=grasp,
            lookup_role=core.lookup_role,
            skills=core.skills.enabled,
        )
        protected = []
        if grasp:
            for prior in core.world.task_plan:
                if prior.completed and prior.bound_target in core.world.objects:
                    key = core.world.objects[prior.bound_target].gt_entity_id
                    if prior.step_id == active.reuse_step_id:
                        ids = [key] if key in scene else []
                        break
                    protected.append(key)
            ids = [k for k in ids if k not in protected]
        if not ids:
            raise ToolError("EXC_NOT_FOUND", desc)
        key = ids[0]
        if len(ids) > 1 or spatial:
            rows = []
            for name, item in scene.items():
                pose = item["pose_world"]
                xyz = core.tm.transform_pose(pose, "arm_base").xyz
                uv = core.tm.project_world_to_pixel_1000(pose, frame)
                rows.append((name, [round(v, 4) for v in xyz], uv))
            prompt = render(
                "select_gt_entity",
                desc=repr(desc),
                core_world_instruction=repr(core.world.instruction),
                ids=ids,
                rows=rows,
                protected=protected,
            )
            core.focus_candidates = {name: scene[name] for name in ids}
            response = core.detector.client.complete(
                [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": prompt}, image_part(frame.rgb)],
                    }
                ],
                purpose="select_gt_entity",
            )
            key = response.get("entity_id")
            if key not in ids:
                raise ToolError("EXC_NOT_FOUND", "Invalid entity selection")
        item = scene[key]
        box = core.tm.project_bounds(item["pose_world"], item["size_xyz"], frame)
        if box is None:
            raise ToolError("EXC_NOT_FOUND", "Outside view")
        self.matches[frame.camera_id, desc, (box.u1, box.v1, box.u2, box.v2)] = key
        box.label = desc
        return dict(
            found=True,
            bbox=box.model_dump(),
            confidence=1.0,
            matched_entity_id=key,
            note="",
            label_check=key,
        )

    def project(self, frame, bbox, label):
        key = self.matches.get((frame.camera_id, label, tuple(bbox)))
        item = self.scene().get(key)
        if item is None:
            raise ToolError("EXC_NOT_FOUND", "Need a matching detection")
        h, w = frame.rgb.shape[:2]
        obj = TrackedObject3D(
            object_id="obj_" + key,
            pose_version=self.core.world.scene_version,
            label=label,
            source_camera=frame.camera_id,
            gt_entity_id=key,
            bbox_1000=np.array(bbox) * 1000 / [w, h, w, h],
            camera_to_world=frame.cam_to_world.tolist(),
            **item,
        )
        self.core.world.objects[obj.object_id] = obj
        return obj.model_dump(mode="json", exclude={"camera_to_world"})

    def grasp(self, obj, tcp):
        scene = self.scene()
        current = scene[obj.gt_entity_id]["pose_world"]
        extras = [
            k
            for k, z in self.before_lift.items()
            if k in scene and scene[k]["pose_world"].xyz[2] - z > 0.04
        ]
        if extras:
            raise ToolError("EXC_MULTIPLE_GRASP", f"Additional objects lifted: {extras}")
        rise = current.xyz[2] - obj.pose_world.xyz[2]
        gap = np.linalg.norm(np.subtract(current.xyz, tcp.xyz))
        if rise < 0.04 or gap >= 0.12:
            raise ToolError("EXC_GRASP_UNCONFIRMED", f"rise={rise:.4f}, tcp distance={gap:.4f}")
        self.core.world.grasp_offsets_tcp[obj.object_id] = self.core.tm.transform_pose(
            current, "ee_tcp"
        )

    def placed(self, obj, dest, radius):
        scene = self.scene()
        item = scene.get(obj.gt_entity_id)
        goal = scene.get(dest.gt_entity_id)
        if item and dest.anchor_ref:
            anchor = scene.get(self.core.world.objects[dest.anchor_ref].gt_entity_id)
            if not anchor:
                raise ToolError("EXC_NOT_FOUND")
            delta = np.subtract(item["pose_world"].xyz[:2], anchor["pose_world"].xyz[:2])
            error = float(np.linalg.norm(delta - dest.anchor_offset))
            contact = self.core.adapter.table_support(obj.gt_entity_id)
            if (
                error > radius
                or not contact
                or self.core.adapter.stable_contact(obj.gt_entity_id, anchor["entity_id"])
            ):
                raise ToolError(
                    "EXC_PLACE_MISSED", f"relative error {error:.4f}, supported={contact}"
                )
            self.placement_metrics = dict(relative_error_m=error, table_support=contact)
            return item["pose_world"], item["pose_world"], obj.source_camera
        if not item or not goal:
            raise ToolError("EXC_NOT_FOUND")
        goal = scene.get(goal.get("region_id"), goal)
        pose = item["pose_world"]
        delta = np.subtract(pose.xyz, goal["center_pose_world"].xyz)
        self.placement_metrics = dict(center_delta_m=delta.tolist())
        feature = self.core.placement_features.get(obj.object_id)
        if self.core.push_ref == obj.object_id:
            stable = self.core.adapter.table_support(obj.gt_entity_id)
            self.placement_metrics.update(table_support=stable)
            ok = stable and np.linalg.norm(delta[:2]) <= radius
        elif feature in ("oriented_cradle", "packed"):
            owner = goal.get("support_owner", goal["entity_id"])
            stable = self.core.adapter.stable_contact(obj.gt_entity_id, owner)
            within = np.all(abs(delta[:2]) <= np.asarray(goal["size_xyz"][:2]) / 2)
            ok = stable and within
            if feature == "oriented_cradle":
                aligned = abs(np.dot(item["wide_axis_world"], goal["wide_axis_world"]))
                ok = (
                    ok
                    and aligned >= np.cos(np.deg2rad(self.core.skills.params.cradle_alignment_deg))
                    and item["size_xyz"][2] < obj.size_xyz[2]
                )
            self.placement_metrics.update(stable_contact=stable, within=bool(within))
        elif goal["category"] in ("container_region", "articulated_drawer"):
            local = np.asarray(goal.get("region_rotation", np.eye(3))).T @ delta
            bounds = goal.get("region_half_size", np.array(goal["size_xyz"]) / 2)
            ok = np.all(abs(local) <= bounds)
            if feature in ("narrow_slot_insert", "side_cavity"):
                # The body origin and the collision-mesh center may differ substantially.
                origin = np.subtract(item.get("body_origin", pose.xyz), goal["pose_world"].xyz)
                origin_local = np.asarray(goal.get("region_rotation", np.eye(3))).T @ origin
                stable = self.core.adapter.stable_contact(obj.gt_entity_id, goal["site_owner"])
                self.placement_metrics.update(
                    origin_local_m=origin_local.tolist(), stable_contact=stable
                )
                if ok and stable and np.any(abs(origin_local) > bounds):
                    raise ToolError(
                        "EXC_UNCONFIRMED_CONTAINMENT",
                        f"Stable mesh inside but origin outside: {origin_local.round(5).tolist()}",
                    )
                ok = ok and stable
        elif goal.get("support_owner"):
            # A site is a region in space, not a rigid body with a comparable model origin.
            owner = goal["support_owner"]
            stable = self.core.adapter.stable_contact(obj.gt_entity_id, owner)
            distance = float(np.linalg.norm(delta[:2]))
            bottom = float(delta[2] - item["size_xyz"][2] / 2)
            within = np.all(abs(delta[:2]) <= np.asarray(goal["size_xyz"][:2]) / 2)
            self.placement_metrics.update(
                support_owner=owner,
                stable_contact=stable,
                center_distance_m=distance,
                bottom_from_region_m=bottom,
            )
            ok = (
                stable
                and within
                and distance < min(radius, 0.03)
                and delta[2] > 0
                and bottom >= -goal["size_xyz"][2] / 2 - 0.002
                and abs(bottom) < 0.03
            )
        else:
            origins = np.subtract(
                item.get("body_origin", pose.xyz), goal.get("body_origin", goal["pose_world"].xyz)
            )
            distance = float(np.linalg.norm(origins[:2]))
            support = getattr(self.core.adapter, "stable_contact", None)
            stable = (
                support is None
                or "body_origin" not in goal
                or support(obj.gt_entity_id, dest.gt_entity_id)
            )
            self.placement_metrics.update(origin_distance_m=distance, stable_contact=stable)
            ok = (
                stable
                and origins[2] >= 0
                and distance < min(radius, 0.03)
                and abs(delta[2] - item["size_xyz"][2] / 2) < 0.03
            )
        if not ok:
            raise ToolError("EXC_PLACE_MISSED", f"center delta {delta} m")
        return pose, pose, obj.source_camera

    def interaction(self, obj, direction):
        current = self.live(obj)
        if obj.joint_qpos is not None:
            baseline = (
                obj.interaction_joint_origin
                if obj.interaction_joint_origin is not None
                else obj.joint_qpos
            )
            change = current["joint_qpos"] - baseline
            extent = max(map(abs, obj.joint_range)) if obj.joint_range else 0.16
            threshold = 0.90 * extent if obj.category == "articulated_drawer" else 0.50
            if obj.category == "articulated_door" and self.core.skills.enabled:
                goal = obj.closed_qpos if direction != "open" else max(obj.joint_range, key=abs)
                residual = abs(current["joint_qpos"] - goal)
                return InteractionVerification(
                    achieved=bool(residual <= self.core.skills.params.door_tolerance),
                    confidence=1,
                    note=f"joint residual {residual:.4f} rad",
                )
            position = current["joint_qpos"] * obj.opening_sign
            ok = (
                (position <= 0.005 and change * obj.opening_sign < 0)
                if direction == "close"
                else (position >= threshold and change * obj.opening_sign > 0)
            )
        else:
            change = np.linalg.norm(
                np.subtract(
                    current["pose_world"].xyz[:2],
                    (obj.interaction_origin or obj.pose_world).xyz[:2],
                )
            )
            ok = direction.startswith("push_") and change >= 0.05
        return InteractionVerification(
            achieved=bool(ok), confidence=1, note=f"Measured displacement {change:.5f}"
        )
