"""LIBERO semantic bindings. Raw geometry stays in the episode evidence store."""

from types import SimpleNamespace

import numpy as np
from pydantic_core import to_jsonable_python

from harness_rua.adapters.agent import RobotAdapter
from harness_rua.core.catalog import REGISTERED, Result
from harness_rua.core.decision_scene import snapshot
from harness_rua.core.goals import RELATIVE, relative_region
from harness_rua.core.release import release
from harness_rua.core.types import Pose3D
from harness_rua.core.world_state import TrackedObject3D
from harness_rua.tools.gt import candidates
from harness_rua.tools.readonly import ReadOnlyTools
from harness_rua.tools.tier1_core import CoreTools, ToolError


def plain(data):
    return to_jsonable_python(
        data, fallback=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)
    )


class LiberoTools(RobotAdapter):
    agent_guide = "libero_tools"

    def initialize(self, config):
        mode = config.get("perception_mode", "obs")
        if mode not in ("gt", "obs"):
            raise ValueError(mode)
        self.perception_mode = mode
        if hasattr(self, "core") and bool(self.core.gt) != (mode == "gt"):
            from harness_rua.core.world_state import WorldState

            self.core.world = WorldState(instruction=self.instruction)
            self.bind(
                self.core.tm, self.core.world, self.core.detector, self.core.cancel_token, None
            )

    def bind(self, tm, world, detector, token, offset):
        self.core = CoreTools(self, tm, world, detector, token)
        self.candidate_cache = {}
        self.core.skills.enabled = True

    def get_tools(self):
        return {
            name: self.semantic
            for name in REGISTERED
            if name not in ("read_skill", "search_skills")
        }

    def held_ref(self):
        if not hasattr(self, "core"):
            return None
        return next((k for k, v in self.core.world.objects.items() if v.status == "held"), None)

    def observe(self):
        frames = {k: self.get_camera_frame(k) for k in self.profile.camera_ids}
        arm = self.get_arm_state()
        scene = {}
        features = []
        if self.perception_mode == "gt":
            for row in self.list_gt_entities():
                if row["category"] == "obstacle":
                    continue
                scene[row["entity_id"]] = [
                    row["category"],
                    *[round(float(x), 2) for x in row["pose_world"].xyz],
                ]
                if row["category"] == "support_region" and max(row["size_xyz"][:2]) > 2 * min(
                    row["size_xyz"][:2]
                ):
                    features = ["elongated_support"]
        return dict(
            clock=dict(control_step=self._step_count, sim_time_s=arm.tcp_pose_world.timestamp),
            images=[v.rgb for v in frames.values()],
            frames=frames,
            features=features,
            scene=scene,
            robot=dict(
                held=self.held_ref(),
                width_mm=round(arm.gripper_width_m * 1000, 2),
                tcp=[round(x, 3) for x in arm.tcp_pose_world.xyz],
            ),
        )

    def locate(self, desc, role="target", interaction=False):
        c = self.core
        w = c.world
        c.lookup_role = role
        cid = w.active_camera
        if c.gt:
            rows = c.gt.scene()
            key = desc.removeprefix("obj_")
            if key not in rows:
                ids, _ = candidates(rows, desc, interaction, lookup_role=role)
                if len(ids) != 1:
                    raise ToolError("EXC_AMBIGUOUS", f"Use one exact reference from {ids}")
                key = ids[0]
            ref = "obj_" + key
            old = w.objects.get(ref)
            if (
                old
                and old.pose_valid
                and old.pose_version
                >= max(w.entity_versions.get("*", 0), w.entity_versions.get(key, 0))
            ):
                return old
            row = rows[key]
            frame = self.get_camera_frame(cid)
            box = c.tm.project_bounds(row["pose_world"], row["size_xyz"], frame)
            obj = TrackedObject3D(
                object_id=ref,
                label=desc,
                gt_entity_id=key,
                source_camera=cid,
                pose_version=w.scene_version,
                **row,
            )
            if old and old.status == "held":
                obj.status = "held"
            if box:
                obj.bbox_1000 = tuple(
                    np.array([box.u1, box.v1, box.u2, box.v2])
                    * 1000
                    / [self.width, self.height, self.width, self.height]
                )
            w.objects[ref] = obj
        else:
            old = w.objects.get(desc)
            if old and old.pose_valid and old.pose_version == w.scene_version:
                return old
            label = old.label if old else desc
            hit = c.perc_detect_target(cid, label)
            row = c.perc_project_3d(cid, [hit["bbox"][k] for k in ("u1", "v1", "u2", "v2")], label)
            obj = w.objects[row["object_id"]]
            if old and old.object_id != obj.object_id:
                w.objects.pop(obj.object_id)
                obj.object_id = old.object_id
                w.objects[obj.object_id] = obj
        self.trace("perc_project_3d", obj.model_dump(mode="json"))
        return obj

    def destination(self, text, item):
        if not text:
            raise ToolError("EXC_ARGUMENT", "destination required")
        match = RELATIVE.search(text)
        if not match:
            return self.locate(text, "destination")
        anchor = self.locate(match[2], "anchor")
        obj = relative_region(
            anchor,
            item,
            match[1],
            self.get_camera_frame(self.world.active_camera),
            text,
            self.core.skills.params.relative_margin,
        )
        self.world.objects[obj.object_id] = obj
        return obj

    @property
    def world(self):
        return self.core.world

    def geometry(self, name, args, ctx):
        if name == "inspect_candidate":
            _, record = self.candidate_cache[args["candidate_id"]]
            return Result(status="success", model_view=record["summary"], resolved=record)
        trial = name in ("check_action_feasibility", "propose_candidates")
        op = args.get("operation")
        if trial and op not in ("pick_place", "push", "place", "pick"):
            raise ToolError(
                "EXC_UNSUPPORTED", "Trials support pick, place, pick_place or push with destination"
            )
        if op == "place":
            if not self.held_ref():
                raise ToolError("EXC_NOT_HELD")
            item = self.locate(self.held_ref())
        else:
            item = self.locate(
                args["target"], "destination" if name == "inspect_region_geometry" else "target"
            )
        dest = (
            self.destination(args["target"] if op == "place" else args.get("destination"), item)
            if trial
            else None
        )
        binding = SimpleNamespace(
            core=self.core,
            adapter=self,
            world=self.world,
            target_ref=item.object_id,
            dest_ref=item.object_id,
            primary_arm_id=self.arm,
            root=ctx["root"],
            operation=op,
        )
        scene = snapshot(binding, dest.object_id if dest else None)
        tools = ReadOnlyTools(scene, ctx["root"])

        def query(method, **kw):
            data = tools.call(method, dict(observation_id=scene.observation_id, **kw))
            self.trace(method, data)
            return data

        if not trial:
            key = item.gt_entity_id or item.object_id
            data = (
                query("perc_get_object_geometry", target_ref=key)
                if name == "inspect_object_geometry"
                else query("perc_get_region_geometry", dest_ref=key)
            )
            return Result(
                status="success" if data["data"] else "partial",
                model_view=dict(ref=item.object_id, uncertainty=data["unknown"], **data["data"]),
                resolved=data,
            )
        constraints = {"side": args["strategy"]["contact"]} if args.get("strategy") else {}
        plans = query(
            "plan_manipulation_candidates", step_ref="intent", constraints=constraints, limit=16
        )
        options = []
        for row in plans["data"].get("candidates", []):
            cid = row["candidate_id"]
            check = query("check_motion_feasibility", candidate_id=cid)
            data = check["data"]
            first = next(
                (
                    (seg.get("stage"), seg["conflicts"][0])
                    for seg in data["segments"]
                    if seg["conflicts"]
                ),
                None,
            )
            reachable = all(
                self.profile.contains(n.tcp, self.core.tm) for n in tools.resolve(cid).nodes[1:]
            )
            summary = dict(
                reachable=reachable,
                candidate_id=cid,
                verdict=data["verdict"] if reachable else "unreachable",
                clearance=data["nearest_clearance_m"],
                contact=row["contact_side"],
                roll=row["roll_deg"],
                first_conflict=[first[0], first[1].get("pair")] if first else None,
                uncertainty=data["unknown_reasons"][:1],
            )
            record = dict(row=row, check=check, summary=summary)
            self.candidate_cache[cid] = (tools.resolve(cid), record)
            options.append(summary)
        options.sort(
            key=lambda x: (
                not x["reachable"],
                {"feasible": 0, "uncertain": 1, "contact_predicted": 2}.get(x["verdict"], 3),
                -(x["clearance"] or 0),
            )
        )
        view = dict(count=len(options), candidates=options[:5], uncertainty=plans["unknown"][:2])
        return Result(
            status="success" if options else "partial",
            model_view=view,
            resolved=dict(plans=plans, checks=options),
        )

    def read(self, name, args, ctx):
        if name == "check_attachment":
            held = self.held_ref()
            match = not args.get("target") or bool(
                held
                and args["target"]
                in (held, self.world.objects[held].label, self.world.objects[held].gt_entity_id)
            )
            return Result(
                status="success",
                model_view=dict(
                    held=held,
                    width_mm=self.get_arm_state().gripper_width_m * 1000,
                    requested=args.get("target"),
                    confirmation="verified" if held and match else "unconfirmed",
                ),
            )
        if name == "inspect_view":
            frame = ctx["snapshot"]["frames"][args["camera"]]
            x, y, u, v = 0, 0, self.width, self.height
            if args.get("target"):
                obj = self.locate(args["target"])
                box = self.core.tm.project_bounds(obj.pose_world, obj.size_xyz, frame)
                if box is None:
                    raise ToolError("EXC_NOT_VISIBLE")
                x, y, u, v = box.u1, box.v1, box.u2, box.v2
            depth = frame.depth_m[y:v, x:u]
            valid = depth[np.isfinite(depth) & (depth > 0)]
            if not valid.size:
                raise ToolError("EXC_NO_DEPTH")
            ctx["images"].append(frame.rgb[y:v, x:u].copy())
            return Result(
                status="success",
                model_view=dict(
                    camera=frame.camera_id,
                    crop=[x, y, u, v],
                    median_depth_m=float(np.median(valid)),
                    valid_fraction=valid.size / depth.size,
                ),
            )
        if name == "locate_entity":
            obj = self.locate(args["target"])
            return Result(
                status="success",
                model_view=dict(
                    ref=obj.object_id,
                    category=obj.category,
                    xyz=[round(v, 2) for v in obj.pose_world.xyz],
                ),
                resolved=obj.model_dump(mode="json"),
            )
        return self.geometry(name, args, ctx)

    def plan(self, ref, phase, **kw):
        result = self.core.plan_motion(self.arm, ref, phase, **kw)
        return self.record_plan(result["plan_id"])

    def record_plan(self, pid):
        self.resolved["plans"].append(
            dict(
                plan_id=pid,
                meta=plain(self.core.plan_meta.get(pid, {})),
                waypoints=plain(self.world.cached_plans[pid]),
            )
        )
        self.trace("plan_motion", dict(plan_id=pid))
        return pid

    def execute_plan(self, pid):
        self.stage = "motion"
        result = self.core.exec_motion(self.arm, pid)
        self.trace("exec_motion", plain(result), "adapter")
        return result

    def operate(self, name, args, ctx):
        c = self.core
        arm = self.arm
        target = args["target"]
        held = self.held_ref()
        if name == "place" and not held:
            raise ToolError("EXC_NOT_HELD")
        if held and name not in ("move", "observe_from", "place"):
            raise ToolError("EXC_OBJECT_HELD")
        if c.engaged_interaction() and name == "move" and target == "home":
            c.exec_gripper(arm, "open")
        if name in ("move", "observe_from"):
            pose = c.home_pose
            if target != "home":
                obj = self.locate(target)
                x, y, z = obj.pose_world.xyz
                pose = Pose3D(
                    xyz=(x, y, max(z + 0.16, c._safe_height())), quat_xyzw=c.home_pose.quat_xyzw
                )
            c._check_pose(pose)
            self.resolved["goal"] = pose.model_dump(mode="json")
            self.stage = "move"
            r = c.command("follow_waypoints", arm, [pose])
            self.trace("move", r.model_dump(mode="json"), "adapter")
            if not r.success:
                raise ToolError(r.status.value, execution=r)
            return
        interaction = name in ("open", "close", "pull", "turn", "press")
        item = self.world.objects[held] if held else self.locate(target, interaction=interaction)
        ref = item.object_id
        self.resolved["target_ref"] = ref
        if name == "push" and "direction" in args.get("strategy", {}):
            direction = "push_" + args["strategy"]["direction"]
            self.resolved["direction"] = direction
            self.execute_plan(self.plan(ref, "pull_push", direction=direction))
            return
        if interaction:
            direction = "open" if name == "pull" else name
            phase = "press_turn" if name in ("press", "turn") else "pull_push"
            self.resolved["direction"] = direction
            self.execute_plan(self.plan(ref, phase, direction=direction))
            return
        dest = (
            self.destination(target if name == "place" else args.get("destination"), item)
            if name != "pick" or args.get("destination")
            else None
        )
        c.slot_hint = dest
        dest_ref = dest.object_id if dest else None
        self.resolved["destination_ref"] = dest_ref
        cid = args.get("candidate_id")
        pid = None
        if cid:
            from harness_rua.core.autonomy import materialize

            candidate, record = self.candidate_cache[cid]
            self.resolved["candidate_id"] = cid
            if candidate.mode == "predicted" and name == "pick_place":
                raise ToolError(
                    "EXC_UNSUPPORTED",
                    "Use pick with destination then measured place for a predicted candidate",
                )
            if candidate.mode == "predicted" and c.gt:
                c.gt.prepare_grasp(item)
            pid = materialize(c, ref, dest_ref, cid, candidate, record["check"]["observation_id"])
            self.record_plan(pid)
        if name == "push":
            c.push_ref = ref
            try:
                pid = pid or self.plan(
                    dest_ref, "place", contact_side=args.get("strategy", {}).get("contact")
                )
                c.exec_gripper(arm, "close")
                self.execute_plan(pid)
                c.exec_gripper(arm, "open")
            finally:
                c.push_ref = None
            return
        if name != "place":
            pid = pid or self.plan(ref, "grasp")
            c.exec_gripper(arm, "open")
            self.execute_plan(pid)
            c.capture_grasp_offset(ref)
            self.stage = "grasp"
            c.exec_gripper(arm, "close")
            lift = c.plan_meta[pid].get("lift_plan")
            if lift:
                self.execute_plan(lift)
            else:
                c.lift(arm)
            self.stage = "verify_attachment"
            predicted = self.world.grasp_offsets_tcp.get(ref)
            c.attachment_views = []
            try:
                c.verify_physical_state(arm, self.world.active_camera, "grasp", ref)
            finally:
                self.resolved["attachment"] = dict(
                    predicted=plain(predicted), views=c.attachment_views
                )
            self.trace("attachment", plain(self.world.grasp_offsets_tcp.get(ref)))
            pid = None
        if name != "pick":
            self.stage = "place"
            pid = pid or self.plan(dest_ref, "place")
            self.execute_plan(pid)
            self.stage = "release"
            release(c, arm, ref, pid)

    def semantic(self, name, args, ctx):
        self.trace = ctx["trace"]
        self.arm = self.profile.arm_ids[0]
        self.stage = "resolve"
        self.resolved = {"plans": []}
        op = args.get("operation", name)
        strategy = args.get("strategy", {})
        directional = (
            name == "push"
            and set(strategy) == {"direction"}
            and strategy["direction"] in ("back", "forward", "left", "right")
            and not {"candidate_id", "destination"}.intersection(args)
        )
        if (
            strategy
            and not directional
            and (
                op != "push"
                or set(strategy) != {"contact"}
                or strategy["contact"] not in ("left", "right")
                or "candidate_id" in args
            )
        ) or ("destination" in args and op not in ("pick_place", "pick", "push")):
            return Result(
                status="failed", model_view={"error": "unsupported parameters", "unmet": args}
            )
        if name == "inspect_view" and args.get("camera") not in self.profile.camera_ids:
            return Result(
                status="failed",
                model_view={"error": "unknown camera", "available": list(self.profile.camera_ids)},
            )
        if REGISTERED[name][0] == "read_only":
            return self.read(name, args, ctx)
        self.active_request = ctx["request_id"]
        start = self.get_arm_state()
        count = self._step_count
        prior = self.core.gt.scene() if self.core.gt else {}
        status = "success"
        view = {}
        try:
            self.operate(name, args, ctx)
        except ToolError as exc:
            if exc.infra_crash:
                raise
            status = (
                "cancelled"
                if exc.code == "EXC_EPISODE_TERMINATED"
                else "partial"
                if self._step_count > count
                else "failed"
            )
            view.update(error=exc.code, detail=str(exc))
            if exc.execution is not None:
                self.resolved["execution"] = plain(exc.execution)
        if self.release_step is not None and self.release_step >= count and status != "cancelled":
            hz = self.env.env.control_freq
            remaining = max(0, hz - (self._step_count - self.release_step))
            if remaining:
                self.hold_position(remaining / hz)
            self.resolved["settle_steps"] = remaining
        self.active_request = None
        end = self.get_arm_state()
        changed = []
        if self.core.gt:
            for key, row in self.core.gt.scene().items():
                if self.resolved.get("target_ref") == "obj_" + key and key in prior:
                    view["object_moved_mm"] = round(
                        float(
                            np.linalg.norm(
                                np.subtract(row["pose_world"].xyz, prior[key]["pose_world"].xyz)
                            )
                            * 1000
                        ),
                        2,
                    )
                    if row.get("joint_qpos") is not None:
                        view["joint_delta"] = round(
                            float(row["joint_qpos"] - prior[key]["joint_qpos"]), 5
                        )

                before = prior.get(key)
                if before and (
                    np.linalg.norm(np.subtract(row["pose_world"].xyz, before["pose_world"].xyz))
                    > 0.003
                    or abs((row.get("joint_qpos") or 0) - (before.get("joint_qpos") or 0)) > 0.003
                ):
                    changed.extend([key, "obj_" + key])
        motion = self._step_count > count
        delta = float(
            np.linalg.norm(np.subtract(end.tcp_pose_world.xyz, start.tcp_pose_world.xyz)) * 1000
        )
        view.update(
            phase=self.stage,
            held=self.held_ref(),
            width_mm=round(end.gripper_width_m * 1000, 2),
            tcp_delta_mm=round(delta, 2),
            steps=self._step_count - count,
        )
        if motion and name in ("observe_from", "move"):
            view["view_changed"] = bool(
                delta > 1
                or not np.allclose(
                    start.tcp_pose_world.quat_xyzw, end.tcp_pose_world.quat_xyzw, atol=0.01
                )
            )
        measured = dict(
            **view, step=self._step_count, tcp=end.tcp_pose_world.model_dump(mode="json")
        )
        return Result(
            status=status,
            model_view=view,
            state_updates=dict(
                robot_changed=motion,
                view_changed=motion,
                changed_entities=changed,
                scene_changed=motion and not self.core.gt and name not in ("move", "observe_from"),
            ),
            resolved=self.resolved,
            measured=measured,
        )
