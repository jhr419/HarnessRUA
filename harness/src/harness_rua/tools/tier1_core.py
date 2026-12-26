import math
import re
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator
from scipy.spatial.transform import Rotation

from harness_rua.core.skills import SkillContext, SkillRegistry
from harness_rua.core.types import BBox2D, CameraFrame, Pose3D
from harness_rua.core.world_state import InteractionDirection, TrackedObject3D
from harness_rua.llm.prompt_loader import render

from .geometry import ceiling, rim_options, yaw_for_axis
from .motion_request import MotionRequest


class ToolError(RuntimeError):
    def __init__(self, code, message="", *, infra_crash=False, execution=None):
        self.execution = execution
        super().__init__(message or code)
        self.code = code
        self.infra_crash = infra_crash


class Detection(BaseModel):
    label_check: str = ""
    found: bool
    bbox: BBox2D | None = None
    confidence: float = 0
    note: str = ""


class InteractionVerification(BaseModel):
    achieved: bool
    confidence: float = Field(default=0.0, ge=0, le=1)
    note: str = ""


class VisionDetector(Protocol):
    def detect(
        self, frame: CameraFrame, target_desc: str, purpose: str = "detect_target"
    ) -> Detection: ...

    def verify_interaction(
        self,
        frame: CameraFrame,
        target_desc: str,
        action_desc: str,
        direction: str,
        *,
        reference_rgb=None,
        reference_camera_id=None,
        instruction: str = "",
    ) -> InteractionVerification: ...


class ColorHeuristicDetector:
    """Only for the synthetic red-cube / green-zone scene."""

    def __init__(self, transient_misses=0):
        self.transient_misses = transient_misses

    def verify_interaction(self, *args, **kwargs):
        return InteractionVerification(
            achieved=False,
            note="Color matching alone cannot confirm articulated interaction states",
        )

    def detect(self, frame, target_desc, purpose="detect_target"):
        if self.transient_misses:
            self.transient_misses -= 1
            return Detection(found=False, note="injected transient miss")
        r, g, b = frame.rgb.astype(float).transpose(2, 0, 1)
        if not any(word in target_desc.lower() for word in ("red", "cube")) and any(
            word in target_desc.lower() for word in ("green", "goal", "tray", "zone")
        ):
            mask = (g > r * 1.8) & (g > b * 1.8) & (g > 60)
        else:
            mask = (r > g * 1.8) & (r > b * 1.8) & (r > 60)
        yy, xx = np.nonzero(mask)
        if len(xx) < 5:
            return Detection(found=False, note="No matching colored region")
        return Detection(
            found=True,
            confidence=1.0,
            bbox=BBox2D(
                u1=int(xx.min()),
                v1=int(yy.min()),
                u2=int(xx.max()) + 1,
                v2=int(yy.max()) + 1,
                label=target_desc,
            ),
        )


class VLMDetection(BaseModel):
    label_check: str = ""
    found: bool
    bbox_1000: tuple[float, float, float, float] | None = None
    alt_bbox_1000: tuple[float, float, float, float] | None = None
    confidence: float = Field(default=0, ge=0, le=1)
    note: str = ""

    @field_validator("bbox_1000", "alt_bbox_1000", mode="before")
    @classmethod
    def normalize_box(cls, value):
        if value is None or value == []:
            return None
        if not isinstance(value, (list, tuple)) or any(type(x) not in (int, float) for x in value):
            raise ValueError("Expected numeric coordinates")
        return value

    @model_validator(mode="after")
    def validate_candidates(self):
        if not self.found:
            self.bbox_1000 = self.alt_bbox_1000 = None
            return self
        if self.bbox_1000 is None:
            raise ValueError("Positive detection requires bbox_1000")
        for box in (self.bbox_1000, self.alt_bbox_1000):
            if box is not None:
                x1, y1, x2, y2 = box
                if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
                    raise ValueError("Expected a positive-area normalized bounding box")
        return self


def _iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def _pixel_box(box, roi, label, confidence):
    x, y, w, h = roi
    return BBox2D(
        u1=x + int(box[0] * w / 1000),
        v1=y + int(box[1] * h / 1000),
        u2=x + int(np.ceil(box[2] * w / 1000)),
        v2=y + int(np.ceil(box[3] * h / 1000)),
        label=label,
        score=confidence,
    )


class VLMDetector:
    def __init__(self, client):
        self.client = client

    def verify_interaction(
        self,
        frame,
        target_desc,
        action_desc,
        direction,
        *,
        reference_rgb=None,
        reference_camera_id=None,
        instruction="",
    ):
        from harness_rua.llm.client import image_part

        content = [
            {
                "type": "text",
                "text": render(
                    "verify_interact",
                    action_desc=action_desc,
                    direction=direction,
                    target_desc=target_desc,
                    reference_camera_id=reference_camera_id,
                    frame_camera_id=frame.camera_id,
                    instruction=instruction,
                ),
            }
        ]
        if reference_rgb is not None:
            content += [{"type": "text", "text": render("before")}, image_part(reference_rgb)]
        content += [
            {"type": "text", "text": render("after")},
            image_part(frame.rgb),
        ]
        response = self.client.complete(
            [{"role": "user", "content": content}], purpose="verify_interact"
        )
        return InteractionVerification.model_validate(response)

    def _query(self, rgb, prompt, purpose, reference_rgb=None):
        from harness_rua.llm.client import image_part

        content = [{"type": "text", "text": prompt}]
        if reference_rgb is not None:
            content.extend(
                [
                    {"type": "text", "text": render("initial_scene")},
                    image_part(reference_rgb),
                    {"type": "text", "text": render("current_scene")},
                ]
            )
        content.append(image_part(rgb))
        response = self.client.complete([{"role": "user", "content": content}], purpose=purpose)
        return VLMDetection.model_validate(response)

    def _zoom(self, rgb, box, target_desc):
        from PIL import Image

        h, w = rgb.shape[:2]
        cw = min(w, max(160, 3 * (box.u2 - box.u1)))
        ch = min(h, max(160, 3 * (box.v2 - box.v1)))
        x = int(np.clip(round((box.u1 + box.u2 - cw) / 2), 0, w - cw))
        y = int(np.clip(round((box.v1 + box.v2 - ch) / 2), 0, h - ch))
        crop = Image.fromarray(rgb[y : y + ch, x : x + cw]).resize(
            (512, 512), Image.Resampling.LANCZOS
        )
        anchor = [
            round((box.u1 + box.u2 - 2 * x) * 500 / cw),
            round((box.v1 + box.v2 - 2 * y) * 500 / ch),
        ]
        self.focus_crop = (x, y, cw, ch)
        prompt = render("detect_target_zoom", target_desc=repr(target_desc), anchor=anchor)
        return self._query(np.asarray(crop), prompt, "detect_target_zoom"), (x, y, cw, ch)

    def detect(
        self,
        frame,
        target_desc,
        purpose="detect_target",
        excluded_regions=None,
        on_reject=None,
        reference_rgb=None,
    ):
        search = purpose == "detect_target"
        prompt = render("detect", target_desc=target_desc)
        regions = excluded_regions or []
        if search:
            prompt += render("detect_target")
            if regions:
                prompt += render("exclusions") + "; ".join(
                    f"{[round(x) for x in r['bbox_1000']]} ({r.get('reason', 'failed candidate')})"
                    for r in regions
                )
        if purpose == "verify_done" and reference_rgb is not None:
            prompt += render("compare")
        coarse = self._query(frame.rgb, prompt, purpose, reference_rgb)
        if not coarse.found:
            return Detection(**coarse.model_dump(exclude={"bbox_1000", "alt_bbox_1000"}))

        h, w = frame.rgb.shape[:2]
        excluded = [r["bbox_1000"] for r in regions]
        candidates = [coarse.bbox_1000]
        if search and coarse.alt_bbox_1000 is not None:
            candidates.append(coarse.alt_bbox_1000)
        # Previously failed candidates are fallback options. A fresh veto applies within this call.
        candidates.sort(key=lambda box: any(_iou(box, prior) > 0.5 for prior in excluded))
        rejected = []
        note = "Candidate already rejected in this crop pass"
        for candidate in candidates:
            if any(_iou(candidate, prior) > 0.5 for prior in rejected):
                continue
            result = coarse
            box = _pixel_box(candidate, (0, 0, w, h), target_desc, coarse.confidence)
            area = (candidate[2] - candidate[0]) * (candidate[3] - candidate[1])
            if search and area < 0.08 * 1000**2:
                result, roi = self._zoom(frame.rgb, box, target_desc)
                if not result.found:
                    note = (
                        result.note or result.label_check or "Local verification rejected candidate"
                    )
                    rejected.append(candidate)
                    if on_reject and candidate not in map(tuple, excluded):
                        on_reject(candidate)
                    continue
                box = _pixel_box(result.bbox_1000, roi, target_desc, result.confidence)
                mapped = (
                    box.u1 * 1000 / w,
                    box.v1 * 1000 / h,
                    box.u2 * 1000 / w,
                    box.v2 * 1000 / h,
                )
                if any(_iou(mapped, prior) > 0.5 for prior in rejected):
                    continue
            return Detection(
                found=True,
                bbox=box,
                confidence=result.confidence,
                label_check=result.label_check,
                note=result.note,
            )
        return Detection(found=False, note=note)


class CoreTools:
    def __init__(self, adapter, tm, world, detector, cancel_token=None):
        self.adapter, self.tm, self.world = adapter, tm, world
        self.detector, self.cancel_token = detector, cancel_token
        self.lookup_role = "target"
        self.focus_candidates = {}
        self.focus_camera = world.active_camera
        self.focus_anchor = None
        self.push_ref = self.slot_hint = None
        self.placement_features = {}
        self.skills = SkillRegistry()
        self.plan_meta = {}
        self.dispatched_segments = []
        self.rim_points = {}
        self.home_pose = adapter.get_arm_state(adapter.profile.arm_ids[0]).tcp_pose_world
        self.initial_scene_rgb = None
        self._interaction_reference_rgbs = {}
        self.last_view_tcp = {}
        self.gt = None
        if getattr(adapter, "perception_mode", "obs") == "gt":
            from .gt import GroundTruth

            self.gt = GroundTruth(self)

    def engaged_interaction(self):
        plan = self.world.interaction_plans.get(self.world.active_interaction_plan_id)
        return plan if plan is not None and plan.engaged else None

    def perc_detect_target(self, camera_id: str, target_desc: str):
        frame = self.adapter.get_camera_frame(camera_id)
        self.focus_candidates = {}
        self.last_view_tcp[camera_id] = self.adapter.get_arm_state(
            self.adapter.profile.arm_ids[0]
        ).tcp_pose_world
        if self.gt:
            return self.gt.detect(frame, target_desc)
        return self._detect(frame, target_desc, "detect_target")

    def _detect(self, frame, target_desc, purpose):
        self.focus_camera = frame.camera_id
        kwargs = {}
        if isinstance(self.detector, VLMDetector) and purpose == "verify_done":
            kwargs["reference_rgb"] = self.initial_scene_rgb
        if isinstance(self.detector, VLMDetector) and purpose == "detect_target":

            def reject(candidate):
                self.world.excluded_regions.append(
                    {
                        "camera_id": frame.camera_id,
                        "label": target_desc,
                        "bbox_1000": list(candidate),
                        "camera_to_world": frame.cam_to_world.tolist(),
                        "reason": "zoom_rejected",
                    }
                )

            kwargs["on_reject"] = reject
            kwargs["excluded_regions"] = [
                r
                for r in self.world.excluded_regions
                if r["camera_id"] == frame.camera_id
                and r["label"] == target_desc
                and np.allclose(r["camera_to_world"], frame.cam_to_world, atol=0.01)
            ]
        result = self.detector.detect(frame, target_desc, purpose=purpose, **kwargs)
        if not result.found or (purpose != "detect_target" and result.confidence < 0.3):
            raise ToolError("EXC_NOT_FOUND", result.note)
        return result.model_dump(mode="json")

    def perc_project_3d(self, camera_id: str, bbox: list[int], label: str):
        frame = self.adapter.get_camera_frame(camera_id)
        self.adapter.sync_transforms(self.tm)
        if self.gt:
            return self.gt.project(frame, bbox, label)
        box = BBox2D(u1=bbox[0], v1=bbox[1], u2=bbox[2], v2=bbox[3])
        normal = self.tm.estimate_surface_outward_normal(frame, box)
        pose, size = self.tm.unproject_bbox_median(frame, box)
        front = None if normal is None else self.tm.front_offset(frame, box, normal, pose)
        center = self.tm.estimate_object_center(frame, box)
        axis = None
        profile = self.adapter.profile
        if self.tm.is_hollow_container(
            frame, box, min_hollow_span_m=max(0.072, profile.grasp_hold_max_width * 0.95)
        ):
            closing_base = Rotation.from_quat(profile.default_grasp_quat_xyzw).apply(
                profile.gripper_closing_axis_tcp
            )
            axis = self.tm.get_transform("world", "arm_base")[:3, :3] @ closing_base
        grasp_pose = self.tm.estimate_top_grasp(frame, box, rim_axis_world=axis)
        if (
            axis is not None
            and np.linalg.norm(np.subtract(grasp_pose.xyz[:2], center.xyz[:2])) > 0.03
        ):
            # Compare visible obstacles outside the vessel on both sides of the rim.
            other = self.tm.estimate_top_grasp(frame, box, rim_axis_world=-axis)
            points = self.tm.depth_points(frame)

            def occupancy(point, side):
                outer = np.asarray(point.xyz) + side * 0.045 * axis
                return np.count_nonzero(
                    (np.linalg.norm(points[:, :2] - outer[:2], axis=1) < 0.022)
                    & (points[:, 2] > outer[2] - 0.016)
                )

            if occupancy(grasp_pose, 1) > max(4, occupancy(other, -1)):
                grasp_pose = other
        support_z, protrusion = self.tm.estimate_local_support(frame, box)
        object_id = "obj_" + re.sub(r"\W+", "_", label.lower()).strip("_")
        self.world.objects[object_id] = TrackedObject3D(
            object_id=object_id,
            pose_version=self.world.scene_version,
            label=label,
            pose_world=pose,
            grasp_pose_world=grasp_pose,
            center_pose_world=center,
            size_xyz=size,
            front_offset_m=front,
            outward_normal_base=None if normal is None else tuple(normal),
            support_z=support_z,
            protrusion_m=protrusion,
            source_camera=camera_id,
            bbox_1000=(
                bbox[0] / frame.rgb.shape[1] * 1000,
                bbox[1] / frame.rgb.shape[0] * 1000,
                bbox[2] / frame.rgb.shape[1] * 1000,
                bbox[3] / frame.rgb.shape[0] * 1000,
            ),
            camera_to_world=frame.cam_to_world.tolist(),
        )
        if self.skills.enabled:
            from .observed_geometry import observe

            observe(self, self.world.objects[object_id], frame, box)
        if axis is not None:
            distance = np.linalg.norm(np.subtract(grasp_pose.xyz[:2], center.xyz[:2]))
            if distance > 0.03:
                obj = self.world.objects[object_id]
                obj.grasp_feature = "rim"
                obj.rim_center = center.xyz[:2]
                obj.rim_radius = float(distance)
                self.rim_points[object_id] = self.tm.depth_points(frame)
        return {
            "object_id": object_id,
            "pose_world": pose.model_dump(),
            "grasp_pose_world": grasp_pose.model_dump(),
            "size_xyz": size,
            "front_offset_m": front,
            "outward_normal_base": None if normal is None else normal.tolist(),
            "support_z": support_z,
            "protrusion_m": protrusion,
        }

    def exclude_target(self, target_ref, reason):
        obj = self.world.objects.get(target_ref)
        if obj is None or obj.bbox_1000 is None or obj.camera_to_world is None:
            return
        region = {
            "camera_id": obj.source_camera,
            "label": obj.label,
            "bbox_1000": list(obj.bbox_1000),
            "xyz_world": list(obj.pose_world.xyz),
            "camera_to_world": obj.camera_to_world,
            "reason": str(reason),
        }
        for old in self.world.excluded_regions:
            if all(
                old.get(k) == region[k]
                for k in ("camera_id", "label", "bbox_1000", "camera_to_world")
            ):
                old["reason"] = str(reason)
                return
        self.world.excluded_regions.append(region)

    def _safe_height(self):
        return self.adapter.profile.default_z_safe

    def _check_pose(self, pose):
        self.adapter.sync_transforms(self.tm)
        if not self.adapter.profile.contains(pose, self.tm):
            xyz = self.tm.transform_pose(pose, "arm_base").xyz
            profile = self.adapter.profile
            raise ToolError(
                "EXC_OUT_OF_WORKSPACE",
                f"EXC_OUT_OF_WORKSPACE: Target xy_radius={np.hypot(*xyz[:2]):.3f}m outside workspace/reach envelope min_reach_xy={profile.min_reach_xy}, min_x_base={profile.min_x_base}, max_reach_xy={profile.max_reach_xy}, max_reach_3d={profile.max_reach_3d} (possible wrong object or unreachable pose)",
            )

    def plan_motion(
        self,
        arm_id: str,
        target_ref: str,
        phase: Literal["grasp", "place", "pull_push", "press_turn"],
        offset_xyz: list[float] | None = None,
        direction: InteractionDirection | None = None,
        travel_m: float | None = None,
        turn_degrees: float | None = None,
        frame: Literal["arm_base", "world"] = "arm_base",
        contact_side: Literal["left", "right"] | None = None,
        wrist_yaw_deg: float | None = None,
        prefer_yaw: bool = False,
        require_exact_offset: bool = False,
    ):
        request = MotionRequest(
            target_ref=target_ref,
            phase=phase,
            offset_xyz=offset_xyz,
            frame=frame,
            contact_side=contact_side,
            wrist_yaw_deg=wrist_yaw_deg,
            prefer_yaw=prefer_yaw,
            require_exact_offset=require_exact_offset,
            direction=direction,
            travel_m=travel_m,
            turn_degrees=turn_degrees,
        )
        self.adapter.sync_transforms(self.tm)
        request.check(
            push=bool(
                phase == "place"
                and self.skills.enabled
                and self.push_ref
                and not any(o.status == "held" for o in self.world.objects.values())
            )
        )
        result = self._plan(arm_id, request)
        result["effective"] = request.effective(self.tm, result)
        if request.wrist_yaw_deg is not None and result.get("wrist_yaw_deg") is None:
            result.setdefault("unmet_preferences", []).append("wrist_yaw_deg")
        return result

    def _plan(self, arm_id, request):
        phase, target_ref, direction = request.phase, request.target_ref, request.direction
        offset_xyz = request.vector(self.tm, "arm_base").tolist()
        travel_m, turn_degrees = request.travel_m, request.turn_degrees
        if phase in {"pull_push", "press_turn"}:
            request.yaw(False)
            from harness_rua.tools.interaction import InteractionTools

            from .task_skills import door

            self.adapter.sync_transforms(self.tm)
            if not any(o.status == "held" for o in self.world.objects.values()):
                result = door(self, self.world.objects[target_ref], phase, direction, request)
                if result:
                    return result
            result = InteractionTools(self).plan(
                arm_id, target_ref, phase, direction, offset_xyz, travel_m, turn_degrees
            )
            if not self.skills.enabled:
                disabled = self.skills.select(SkillContext("interact", target_ref))
                self.plan_meta[result["plan_id"]] = disabled
                result.update(disabled)
            return result
        if phase not in {"grasp", "place"}:
            raise ValueError("Unknown motion phase")
        tracked = self.world.objects[target_ref]
        if phase == "grasp" and tracked.protrusion_m is not None and tracked.protrusion_m < 0.008:
            self.exclude_target(target_ref, "flat floor/table (EXC_FLAT_SURFACE)")
            raise ToolError(
                "EXC_FLAT_SURFACE",
                f"Target bbox has only {tracked.protrusion_m * 1000:.1f}mm 3D height protrusion above surrounding surface; 2D box likely missed the 3D object and landed on flat floor/table",
            )
        if phase == "grasp":
            for prior in self.world.task_plan:
                if (
                    prior.completed
                    and prior.bound_target == target_ref
                    and prior.action_desc == "pick_place"
                ):
                    active = next((s for s in self.world.task_plan if not s.completed), None)
                    if not active or active.reuse_step_id != prior.step_id:
                        raise ToolError("EXC_ENTITY_PROTECTED")
        if phase == "grasp" and self.gt:
            self.gt.prepare_grasp(tracked)
        self.adapter.sync_transforms(self.tm)
        from . import task_skills as ts

        selection = self.skills.select(SkillContext(phase, target_ref, tracked.grasp_feature))
        packing = None
        if phase == "place" and self.skills.enabled:
            held = next((o for o in self.world.objects.values() if o.status == "held"), None)
            if self.push_ref and not held:
                request.yaw(False)
                return ts.push(
                    self, self.world.objects[self.push_ref], tracked, request.contact_side
                )
            if held:
                self.placement_features.pop(held.object_id, None)
                result = ts.special_place(self, held, tracked, request)
                if result:
                    self.placement_features[held.object_id] = result["feature"]
                    return result
                packing = ts.pack(self, held, tracked)
                if packing is not None:
                    selection.update(
                        packing_offset=packing.tolist(), trigger_reason="shared support"
                    )
                    self.placement_features[held.object_id] = "packed"
        axis = None
        if (
            phase == "grasp"
            and self.skills.enabled
            and ts.narrow(tracked, self.slot_hint, self.skills.params)
        ):
            axis = ts.perp(ts.axes(tracked)[0])
            margin = self.skills.params.upper_spine_top_margin_m
            xyz = np.asarray(tracked.pose_world.xyz).copy()
            xyz[2] += tracked.size_xyz[2] / 2 - margin
            tracked.grasp_pose_world = Pose3D(xyz=xyz)
            selection = self.skills.select(
                SkillContext(
                    "grasp",
                    target_ref,
                    "narrow_slot_grasp",
                    f"thin={ts.axes(tracked)[2]:.4f}m, opening={ts.axes(self.slot_hint)[2]:.4f}m",
                )
            )
        elif selection["feature"] == "rim":
            options = rim_options(
                self, tracked, self.gt.scene() if self.gt else {}, self.rim_points.get(target_ref)
            )
            if not options:
                raise ToolError("EXC_OUT_OF_WORKSPACE", "No reachable rim sector")
            prior = [
                v.get("approach")
                for v in self.world.failure_memory
                if v["entity_ref"] == target_ref
                and v.get("object_xyz") == [round(x, 2) for x in tracked.pose_world.xyz]
            ]
            for gap, pose, axis in options:
                approach = [round(float(v), 2) for v in axis]
                if approach not in prior:
                    selection.update(approach=approach, clearance_m=float(gap))
                    tracked.grasp_pose_world = pose
                    break
            else:
                raise ToolError("EXC_NO_PROGRESS")
        elif selection["feature"] == "section":
            axis = tracked.axis_world
        target = (
            (tracked.grasp_pose_world or tracked.pose_world)
            if phase == "grasp"
            else (tracked.center_pose_world or tracked.pose_world)
        )
        # Geometry is computed in the arm base, then typed world poses go to the adapter.
        self.adapter.sync_transforms(self.tm)
        if packing is not None:
            target = target.model_copy(update={"xyz": tuple(np.add(target.xyz, (*packing, 0)))})
        target_base = self.tm.transform_pose(target, "arm_base")
        current = self.tm.transform_pose(
            self.adapter.get_arm_state(arm_id).tcp_pose_world, "arm_base"
        )
        quat = (
            yaw_for_axis(self, axis)
            if axis is not None
            else self.adapter.profile.default_grasp_quat_xyzw
        )
        yaw = request.yaw(axis is None and selection["feature"] == "default" and packing is None)
        if yaw is not None:
            quat = tuple(
                (Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_quat(quat)).as_quat()
            )
            selection["wrist_yaw_deg"] = yaw
        xyz = np.array(target_base.xyz) + np.array(offset_xyz)
        requested_z = xyz[2]
        if (
            phase == "grasp"
            and tracked.support_z is not None
            and tracked.protrusion_m is not None
            and tracked.protrusion_m > 0.025
        ):
            support_point = tracked.pose_world.model_copy(
                update={
                    "xyz": (tracked.pose_world.xyz[0], tracked.pose_world.xyz[1], tracked.support_z)
                }
            )
            support_base_z = self.tm.transform_pose(support_point, "arm_base").xyz[2]
            xyz[2] = max(xyz[2], support_base_z + min(0.018, 0.4 * tracked.protrusion_m))
        if xyz[2] != requested_z:
            if request.require_exact_offset:
                request.reject(["offset_xyz"], "below support clearance; raise grasp")
            selection["offset_adjustment_m"] = [0.0, 0.0, float(xyz[2] - requested_z)]
        if phase == "place":
            if any(offset_xyz):
                world_delta = request.vector(self.tm, "world")
                if (
                    packing is not None
                    or np.any(np.abs(world_delta[:2]) > np.asarray(tracked.size_xyz[:2]) / 2)
                    or abs(world_delta[2]) > 0.02
                ):
                    request.reject(
                        ["offset_xyz"], "outside release margin or shared support; recenter"
                    )
                held = next((o for o in self.world.objects.values() if o.status == "held"), None)
                if held:
                    extent = np.array(held.size_xyz)
                    if np.any(world_delta[:2]) and np.any(
                        2 * abs(world_delta[:2]) + extent[:2] > tracked.size_xyz[:2]
                    ):
                        request.reject(["offset_xyz"], "insufficient footprint margin; recenter")
                    ts.check_release(
                        self, request, held, tracked, np.array(target.xyz) + world_delta, extent
                    )
            width = min(tracked.size_xyz[:2])
            held_height = max(
                (obj.size_xyz[2] for obj in self.world.objects.values() if obj.status == "held"),
                default=0.0,
            )
            clearance = max(0.04, held_height + 0.015)
            for object_id, obj in self.world.objects.items():
                if obj.status == "held" and object_id in self.world.grasp_offsets_tcp:
                    offset = self.world.grasp_offsets_tcp[object_id]
                    offset_in_base = Rotation.from_quat(quat).apply(offset.xyz)
                    # Prefer a yaw that brings an eccentric grip back inside the dexterous region.
                    if (
                        yaw is None
                        and np.linalg.norm(offset_in_base[:2]) > 0.03
                        and self.adapter.profile.max_reach_xy
                    ):
                        limit = 0.95 * self.adapter.profile.max_reach_xy
                        for degrees in (45, -45, 75, -75, 90, -90):
                            if np.linalg.norm(xyz[:2] - offset_in_base[:2]) <= limit:
                                break
                            candidate = Rotation.from_euler(
                                "z", degrees, degrees=True
                            ) * Rotation.from_quat(self.adapter.profile.default_grasp_quat_xyzw)
                            trial = candidate.apply(offset.xyz)
                            if np.linalg.norm(xyz[:2] - trial[:2]) < np.linalg.norm(
                                xyz[:2] - offset_in_base[:2]
                            ):
                                quat = tuple(candidate.as_quat())
                                offset_in_base = trial
                    xyz[:2] -= offset_in_base[:2]
                    clearance = max(clearance, -offset_in_base[2] + 0.02)
                    break
            xyz[2] += clearance
        profile = self.adapter.profile
        params = self.skills.params
        high = xyz[2] > params.high_z
        radius = np.linalg.norm(xyz[:2])
        outer = bool(
            selection["feature"] != "narrow_slot_grasp"
            and profile.max_reach_3d
            and (radius > params.far_radius or (high and radius > 0.5))
        )
        if outer:
            # Tilt local +Z (approach) outwards, leaving the wrist closer to the shoulder.
            tangent = np.array([-xyz[1], xyz[0], 0]) / radius
            tilt = Rotation.from_rotvec(-np.deg2rad(params.tilt_deg) * tangent)
            if phase == "place" and self.world.grasp_offsets_tcp:
                off = next(iter(self.world.grasp_offsets_tcp.values()))
                offset = Rotation.from_quat(quat).apply(off.xyz)
                xyz[:2] += (offset - tilt.apply(offset))[:2]
            quat = tuple((tilt * Rotation.from_quat(quat)).as_quat())
        safe = max(
            self._safe_height(), current.xyz[2], xyz[2] + (params.high_clearance if high else 0.1)
        )
        safe = min(safe, ceiling(profile, xyz[:2]), ceiling(profile, current.xyz[:2]))
        if safe < xyz[2]:
            raise ToolError("EXC_OUT_OF_WORKSPACE", "No vertical clearance")
        selection.update(entity_ref=target_ref, phase=phase, transit=outer)
        poses = [
            Pose3D(xyz=(current.xyz[0], current.xyz[1], safe), quat_xyzw=quat, frame_id="arm_base"),
            Pose3D(xyz=(xyz[0], xyz[1], safe), quat_xyzw=quat, frame_id="arm_base"),
            Pose3D(xyz=tuple(xyz), quat_xyzw=quat, frame_id="arm_base"),
        ]
        if phase == "place" and width >= 0.08 and not any(offset_xyz):
            # Only move inward if the offset-compensated TCP is genuinely unreachable.
            radius = np.linalg.norm(xyz[:2])
            if radius > 0:
                for shift in np.arange(0, min(0.020, 0.2 * width) + 1e-8, 0.001):
                    xy = xyz[:2] * (1 - shift / radius)
                    candidates = [p.model_copy(update={"xyz": (*xy, p.xyz[2])}) for p in poses[1:]]
                    if all(self.adapter.profile.contains(p, self.tm) for p in candidates):
                        poses[1:] = candidates
                        break
        if phase == "place":
            from .transfer import corridor

            held = next((o for o in self.world.objects.values() if o.status == "held"), None)
            if held is not None:
                poses = corridor(self, held, poses, current)
                owner = None
                if self.gt:
                    item = self.gt.scene().get(tracked.gt_entity_id, {})
                    owner = (
                        "table"
                        if tracked.anchor_ref
                        else (item.get("site_body") or tracked.gt_entity_id)
                    )
                selection.update(
                    final_descent=poses[-2].xyz[2] > poses[-1].xyz[2],
                    dest_ref=target_ref,
                    held_ref=held.object_id,
                    support_owner=owner,
                    release_z_base=poses[-1].xyz[2],
                    transit_heights_base=[p.xyz[2] for p in poses[:-1]],
                )
        world_poses = [self.tm.transform_pose(p, "world") for p in poses]
        for pose in world_poses:
            self._check_pose(pose)
        plan_id = f"plan_{len(self.world.cached_plans)}"
        self.world.cached_plans[plan_id] = tuple(world_poses)
        self.plan_meta[plan_id] = selection
        return {
            **selection,
            "plan_id": plan_id,
            "num_waypoints": len(poses),
            "tcp_goal": world_poses[-1].model_dump(),
        }

    def capture_grasp_offset(self, target_ref: str):
        if not self.adapter.profile.track_held_pose:
            return
        self.adapter.sync_transforms(self.tm)
        obj = self.world.objects[target_ref]
        self.world.grasp_offsets_tcp[target_ref] = self.tm.transform_pose(
            obj.center_pose_world or obj.pose_world, "ee_tcp"
        )

    gate = None

    def command(self, method, *args, **kwargs):
        if self.gate:
            return self.gate.dispatch(method, *args, **kwargs)
        if method in ("follow_waypoints", "step_cartesian_delta"):
            args = (*args, self.cancel_token)
        return getattr(self.adapter, method)(*args, **kwargs)

    def record_segment(self, stage, poses):
        self.dispatched_segments.append(
            dict(stage=stage, targets=[p.model_dump(mode="json") for p in poses])
        )

    def exec_pose(self, arm_id, x, y, z, qx, qy, qz, qw):
        q = (qx, qy, qz, qw)
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (x, y, z, *q)):
            raise ToolError("EXC_INVALID_ARGS")
        norm = math.hypot(*q)
        if norm <= 1e-6 or not math.isfinite(norm):
            raise ToolError("EXC_INVALID_ARGS")
        goal = Pose3D(xyz=(x, y, z), quat_xyzw=tuple(v / norm for v in q))
        self._check_pose(goal)
        result = self.command("follow_waypoints", arm_id, [goal])
        if not result.success:
            raise ToolError(result.status.value, result.message, execution=result)
        arm = self.adapter.get_arm_state(arm_id)
        return dict(
            status=result.status.value,
            tcp_pose_world=arm.tcp_pose_world.model_dump(mode="json"),
            gripper_width_m=arm.gripper_width_m,
        )

    def exec_step(self, arm_id, axis, sign):
        axes = ("x", "y", "z", "roll", "pitch", "yaw")
        if axis not in axes or type(sign) is not int or sign not in (-1, 1):
            raise ToolError("EXC_INVALID_ARGS")
        p = self.adapter.get_arm_state(arm_id).tcp_pose_world
        xyz, q = list(p.xyz), p.quat_xyzw
        i = axes.index(axis)
        if i < 3:
            xyz[i] += sign * 0.02
        else:
            delta = Rotation.from_euler(axes[i - 3], 10 * sign, degrees=True)
            q = (delta * Rotation.from_quat(q)).as_quat().tolist()
        return self.exec_pose(arm_id, *xyz, *q)

    def exec_motion(self, arm_id: str, plan_id: str):
        self.world.verified_done = False
        if self.engaged_interaction() is not None:
            raise ToolError(
                "EXC_INTERACTION_ENGAGED", "Release contact before starting another plan"
            )
        if self.plan_meta.get(plan_id, {}).get("revoked"):
            raise ToolError("EXC_STALE_PLAN")
        if self.gate:
            self.gate.check(plan_id)
        poses = self.world.cached_plans[plan_id]
        for pose in poses:
            self._check_pose(pose)
        if plan_id in self.world.interaction_plans:
            from harness_rua.tools.interaction import InteractionTools

            return InteractionTools(self).execute(arm_id, plan_id)
        meta = self.plan_meta.get(plan_id, {})
        kwargs = {}
        if getattr(self.adapter, "staged_release", False):
            if meta.get("transit"):
                kwargs["transit"] = True
            if "stage" in meta:
                kwargs["speed_limit"] = 0.2
        if self.gate:
            self.gate.tool = {
                "name": "exec_motion",
                "arguments": dict(arm_id=arm_id, plan_id=plan_id),
            }
        self.record_segment("motion", poses)
        result = self.command("follow_waypoints", arm_id, poses, **kwargs)
        if not result.success:
            from .transfer import settled

            if settled(self, poses, meta, result):
                return dict(
                    **meta,
                    status="SUCCESS",
                    settled_on_support=True,
                    execution=result.model_dump(mode="json"),
                )
            raise ToolError(result.status.value, result.message, execution=result)
        return result.model_dump(mode="json") | meta

    def exec_gripper(self, arm_id: str, action: str):
        self.world.verified_done = False
        if action not in {"open", "close"}:
            raise ValueError("action must be open or close")
        result = self.command("set_gripper", arm_id, float(action == "open"))
        if not result.success:
            raise ToolError(result.status.value, result.message, execution=result)
        if action == "open":
            contact = self.engaged_interaction()
            if contact is not None and (
                self.adapter.get_arm_state(arm_id).gripper_width_m
                < self.adapter.profile.grasp_hold_max_width
            ):
                raise ToolError(
                    "EXC_INTERACTION_RELEASE_FAILED",
                    "Gripper has not physically released the constrained contact",
                )
            for object_id, obj in self.world.objects.items():
                if obj.status == "held":
                    obj.status = "released"
                    obj.pose_valid = False
                    self.world.grasp_offsets_tcp.pop(object_id, None)
            if contact is not None:
                contact.engaged = False
                contact.released = True
                self.world.objects[contact.target_ref].status = "observed"
                self.world.active_interaction_plan_id = None
        return result.model_dump(mode="json")

    def lift(self, arm_id):
        if self.engaged_interaction() is not None:
            raise ToolError(
                "EXC_INTERACTION_ENGAGED", "Release the constrained handle before lifting"
            )
        self.world.verified_done = False
        self.adapter.sync_transforms(self.tm)
        tcp = self.tm.transform_pose(self.adapter.get_arm_state(arm_id).tcp_pose_world, "arm_base")
        target = tcp.model_copy(update={"xyz": (tcp.xyz[0], tcp.xyz[1], self._safe_height())})
        world = self.tm.transform_pose(target, "world")
        self._check_pose(world)
        result = self.command("follow_waypoints", arm_id, [world])
        if not result.success:
            raise ToolError(result.status.value, execution=result)
        return result.model_dump(mode="json")

    def verify_physical_state(
        self,
        arm_id: str,
        camera_id: str,
        mode: Literal["grasp", "done", "interact"],
        target_ref: str,
        dest_ref: str | None = None,
        direction: InteractionDirection | None = None,
    ):
        if mode == "interact":
            from harness_rua.tools.interaction import InteractionTools

            return InteractionTools(self).verify(arm_id, camera_id, target_ref, direction)
        profile = self.adapter.profile
        arm = self.adapter.get_arm_state(arm_id)
        self.adapter.sync_transforms(self.tm)
        tcp = self.tm.transform_pose(arm.tcp_pose_world, "arm_base")
        obj = self.tm.transform_pose(self.world.objects[target_ref].pose_world, "arm_base")
        if mode == "grasp":
            if arm.gripper_width_m < profile.grasp_hold_min_width:
                raise ToolError(
                    "EXC_EMPTY_GRASP",
                    f"EXC_EMPTY_GRASP: measured width={arm.gripper_width_m:.6f} m, "
                    f"minimum={profile.grasp_hold_min_width:.6f} m",
                )
            if not (
                arm.gripper_width_m <= profile.grasp_hold_max_width
                and tcp.xyz[2] >= obj.xyz[2] + 0.05
            ):
                raise ToolError("EXC_GRASP_UNCONFIRMED")
            tracked = self.world.objects[target_ref]
            if self.gt:
                self.gt.grasp(tracked, arm.tcp_pose_world)
            elif profile.track_held_pose:
                frame = self.adapter.get_camera_frame(camera_id)
                anchor = self.tm.project_world_to_pixel_1000(arm.tcp_pose_world, frame)
                self.focus_camera, self.focus_anchor = camera_id, anchor
                desc = render("verify_held", tracked_label=tracked.label, anchor=anchor)
                detection = self.detector.detect(frame, desc, purpose="verify_held")
                if not detection.found or detection.bbox is None:
                    raise ToolError("EXC_GRASP_UNCONFIRMED", "Held object not visible")
                held_pose, _ = self.tm.unproject_bbox_median(frame, detection.bbox)
                measured = self.tm.transform_pose(held_pose, "ee_tcp")
                prior = self.world.grasp_offsets_tcp.pop(target_ref, None)
                if prior and np.linalg.norm(np.subtract(measured.xyz[:2], prior.xyz[:2])) >= 0.03:
                    raise ToolError(
                        "EXC_GRASP_UNCONFIRMED", "Measured attachment conflicts with prediction"
                    )
                self.world.grasp_offsets_tcp[target_ref] = measured
            tracked.status = "held"
            tracked.pose_valid = False
        elif mode == "done":
            self.world.verified_done = False
            if (
                arm.gripper_width_m < profile.grasp_hold_max_width
                or tcp.xyz[2] < self._safe_height() * 0.8
            ):
                raise ToolError("EXC_NOT_SAFE_DONE")
            tracked = self.world.objects[target_ref]
            destination = self.world.objects[dest_ref]
            goal = np.array((destination.center_pose_world or destination.pose_world).xyz)
            effective_radius = min(
                0.12, max(profile.place_radius_m, 0.35 * min(destination.size_xyz[:2]))
            )
            if re.search(r"\b(plate|stove|saucer|burner)\b", destination.label.lower()):
                effective_radius = min(0.03, effective_radius)
            cameras = [camera_id] + [c for c in profile.camera_ids if c != camera_id][:1]
            observations = []
            confirmed = self.gt.placed(tracked, destination, effective_radius) if self.gt else None
            for view in [] if self.gt else cameras:
                frame = self.adapter.get_camera_frame(view)
                anchor = self.tm.project_world_to_pixel_1000(
                    destination.center_pose_world or destination.pose_world, frame
                )
                description = render(
                    "verify_done",
                    tracked_label=tracked.label,
                    destination_label=destination.label,
                    anchor=anchor,
                )
                try:
                    detection = self._detect(frame, description, "verify_done")
                except ToolError as exc:
                    if exc.code != "EXC_NOT_FOUND":
                        raise
                    observations.append(f"{view}: not found")
                    continue
                box = BBox2D.model_validate(detection["bbox"])
                # Compute the candidate without mutating the tracked object's identity/pose.
                measured, _ = self.tm.unproject_bbox_median(frame, box)
                center = self.tm.estimate_object_center(frame, box)
                distance = float(np.linalg.norm(np.array(center.xyz[:2]) - goal[:2]))
                observations.append(f"{view}: distance={distance:.6f} m")
                if self.push_ref == target_ref:
                    support, _ = self.tm.estimate_local_support(frame, box)
                    if (
                        support is None
                        or abs(support - goal[2]) > self.skills.params.depth_change
                        or abs(center.xyz[2] - tracked.size_xyz[2] / 2 - support)
                        > self.skills.params.depth_change
                    ):
                        observations.append(f"{view}: unconfirmed table support")
                        continue
                if distance < effective_radius:
                    confirmed = (measured, center, view)
                    break
            if confirmed is None:
                raise ToolError("EXC_PLACE_MISSED", "EXC_PLACE_MISSED: " + "; ".join(observations))
            tracked.pose_world, tracked.center_pose_world, tracked.source_camera = confirmed
            self.world.verified_done = True
            if tracked.status != "placed":
                self.world.scene_version += 1
            tracked.pose_valid = True
            tracked.pose_version = self.world.scene_version
            self.world.objects[target_ref].status = "placed"
        else:
            raise ValueError("Unknown verification mode")
        return {
            "verified": True,
            "mode": mode,
            "gripper_width_m": arm.gripper_width_m,
            "tcp_height_m": tcp.xyz[2],
            **(self.gt.placement_metrics if mode == "done" and self.gt else {}),
        }
