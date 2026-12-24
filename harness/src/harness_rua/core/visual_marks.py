"""Display-only geometry. Project on the simulator thread, without rendering."""

from itertools import product

import numpy as np

from harness_rua.llm.redaction import redact
from harness_rua.llm.thinking import answer


class Projector:
    def __init__(self, K, cam_to_world, width, height):
        self.transform = np.linalg.inv(cam_to_world)
        self.k = K
        self.scale = np.array([1000 / width, 1000 / height])

    def pixels(self, xyz):
        camera = np.asarray(xyz) @ self.transform[:3, :3].T + self.transform[:3, 3]
        visible = camera[camera[:, 2] > 0.02] @ self.k.T
        return visible[:, :2] / visible[:, 2:] * self.scale

    def point(self, xyz):
        uv = self.pixels([xyz])
        if len(uv) and np.all((uv >= 0) & (uv <= 1000)):
            return np.rint(uv[0]).astype(int).tolist()

    def box(self, center, size):
        corners = np.asarray(center) + np.array(list(product((-0.5, 0.5), repeat=3))) * size
        uv = self.pixels(corners)
        if len(uv):
            bounds = np.rint([uv.min(0), uv.max(0)]).clip(0, 1000).astype(int)
            if np.all(bounds[1] > bounds[0]):
                return bounds.ravel().tolist()

    def path(self, points):
        uv = self.pixels(points)
        if len(uv) >= 2 and np.all(uv.max(0) >= 0) and np.all(uv.min(0) <= 1000):
            return np.rint(uv).clip(0, 1000).astype(int).tolist()


def mark(kind, cid, label, lifecycle="transient", **fields):
    data = dict(
        mark_id=f"{kind}:{cid}:{label}",
        kind=kind,
        camera_id=cid,
        label=label,
        lifecycle=lifecycle,
        selected=None,
        bbox_1000=None,
        point_1000=None,
        polyline_1000=None,
        world_xyz=None,
        size_mm=None,
        in_workspace=None,
    )
    data.update(fields)
    return data


class VisualMarks:
    def __init__(self, engine):
        self.engine = engine
        self.core = getattr(engine.adapter, "core", getattr(engine,"core",None))
        self.adapter = engine.adapter
        self.clear()

    def clear(self):
        self.transient = []
        self.lock = None
        self.plan = []

    def cameras(self):
        a = self.adapter
        return {
            cid: Projector(*a.camera_geometry(cid), a.width, a.height)
            for cid in a.profile.camera_ids
        }

    def focus(self, purpose, response):
        core = self.core
        if purpose == "select_gt_entity":
            chosen = response.get("entity_id", response.get("selected_id"))
            self.transient = [
                mark(
                    "candidate",
                    cid,
                    name,
                    selected=name == chosen if chosen else None,
                    bbox_1000=p.box(item["pose_world"].xyz, item["size_xyz"]),
                    point_1000=p.point(item["pose_world"].xyz),
                    world_xyz=list(item["pose_world"].xyz),
                    size_mm=np.round(np.array(item["size_xyz"]) * 1000, 2).tolist(),
                )
                for cid, p in self.cameras().items()
                for name, item in core.focus_candidates.items()
            ]
        elif purpose in ("detect_target", "detect_target_zoom", "verify_held", "verify_done"):
            self.transient = []
            box = response.get("bbox_1000")
            if not (
                isinstance(box, (list, tuple))
                and len(box) == 4
                and all(isinstance(x, (int, float)) and np.isfinite(x) for x in box)
            ):
                box = None
            elif purpose == "detect_target_zoom":
                x, y, w, h = core.detector.focus_crop
                box = (np.array(box) * [w, h, w, h] + np.array([x, y, x, y]) * 1000) / (
                    [self.adapter.width, self.adapter.height] * 2
                )
            point = core.focus_anchor if purpose == "verify_held" else None
            if box is not None or point is not None:
                self.transient = [
                    mark(
                        "vlm_focus",
                        core.focus_camera,
                        purpose,
                        bbox_1000=np.rint(box).clip(0, 1000).astype(int).tolist()
                        if box is not None
                        else None,
                        point_1000=np.rint(point).clip(0, 1000).astype(int).tolist()
                        if point is not None
                        else None,
                    )
                ]

    def project(self):
        if not self.lock and not self.plan:
            return self.transient
        marks = list(self.transient)
        for cid, p in self.cameras().items():
            if self.lock:
                obj, dest = self.lock
                center = (obj.center_pose_world or obj.pose_world).xyz
                pose = obj.pose_world if dest else (obj.grasp_pose_world or obj.pose_world)
                point = self.plan[-1] if self.plan and self.contact is None else pose.xyz
                if self.plan and self.contact is not None:
                    point = self.contact
                marks.append(
                    mark(
                        "dest_lock" if dest else "target_lock",
                        cid,
                        self.lock_label,
                        "until_place_done" if dest else "until_grasp_done",
                        bbox_1000=p.box(center, obj.size_xyz),
                        point_1000=p.point(point),
                        world_xyz=list(center),
                        size_mm=np.round(np.array(obj.size_xyz) * 1000, 2).tolist(),
                        in_workspace=bool(self.adapter.profile.contains(pose, self.core.tm)),
                    )
                )
            if self.plan:
                marks.append(
                    mark(
                        "planned_path",
                        cid,
                        self.plan_id,
                        "until_motion_done",
                        **{
                            key: val
                            for key, val in self.core.plan_meta.get(self.plan_id, {}).items()
                            if key
                            in {
                                "skill_id",
                                "skill_version",
                                "feature",
                                "selection_source",
                                "trigger_reason",
                            }
                        },
                        point_1000=p.point(self.plan[-1]),
                        world_xyz=list(self.plan[-1]),
                        polyline_1000=p.path(self.plan),
                    )
                )
        return marks

    def update(self, event):
        kind = event["type"]
        world = self.engine.world
        sid = event.get("state_id")
        if kind == "StateEnterEvent":
            if sid in ("FIND_OBJECT", "FIND_PLACE", "VERIFY_GRASP", "VERIFY_DONE", "LLM_RECOVERY"):
                self.clear()
            if sid == "PLAN_PLACE_PATH" and self.engine.dest_ref in world.objects:
                self.lock = (world.objects[self.engine.dest_ref], True)
                self.lock_label = redact(self.lock[0].label)
        elif kind == "LLMThinkingEvent" and event["stage"] == "request_started":
            if event["purpose"] == "select_gt_entity":
                self.focus("select_gt_entity", {})
            elif event["purpose"] == "recovery":
                self.clear()
        elif kind == "LLMCallEvent":
            self.focus(event["purpose"], answer(event["raw_response"]))
        elif kind == "ToolEvent":
            name = event["call"]["name"]
            data = event["result"].get("data") or {}
            if name == "perc_project_3d" and data.get("object_id") in world.objects:
                self.transient = []
                self.lock = (
                    world.objects[data["object_id"]],
                    self.core.lookup_role == "destination",
                )
                self.lock_label = redact(self.lock[0].label)
            elif name == "plan_motion" and data.get("plan_id") in world.cached_plans:
                self.plan_id = data["plan_id"]
                self.plan = [p.xyz for p in world.cached_plans[self.plan_id]]
                self.contact = data.get("contact", {}).get("xyz")
            elif name == "exec_motion":
                self.plan = []
        self.transient = redact(self.transient)
        marks = redact(self.project())
        if kind == "ToolEvent" and isinstance(event["result"].get("data"), dict):
            event["result"]["data"]["visual_marks"] = marks
        elif kind in ("LLMCallEvent", "StateEnterEvent"):
            event["visual_marks"] = marks
        return marks
