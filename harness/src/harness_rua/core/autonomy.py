"""Per-decision evidence and candidate selection, separate from actuator permissions."""

import json

from harness_rua.core import planning
from harness_rua.core.decision_scene import snapshot
from harness_rua.llm.prompt_loader import render
from harness_rua.tools.readonly import QUERIES, ReadOnlyTools
from harness_rua.tools.readonly.candidates import Bounds
from harness_rua.tools.tier1_core import ToolError

PLAN = "plan_manipulation_candidates"
CHECK = "check_motion_feasibility"
OBJECT = "perc_get_object_geometry"
REGION = "perc_get_region_geometry"


def recovery_tools(e):
    tools = [
        "recov_adjust_view",
        "recov_reset_safe",
        "recov_move_delta",
        "plan_motion",
        "perc_detect_target",
        "perc_project_3d",
    ]
    if e.target_ref in e.world.objects and (
        e.state_id == "VERIFY_GRASP"
        or (e.state_id == "VERIFY_DONE" and e.dest_ref in e.world.objects)
    ):
        tools.append("verify_physical_state")
    return tuple(tools)


def denied_request(e, requests):
    allowed = recovery_tools(e)
    for call in requests:
        name = call.get("name")
        args = call.get("arguments", {})
        if name not in allowed or not isinstance(args, dict):
            return name, "tool unavailable in this recovery state"
        if args.get("arm_id", e.primary_arm_id) != e.primary_arm_id or (
            "camera_id" in args and args["camera_id"] not in e.adapter.profile.camera_ids
        ):
            return name, "arm or camera outside current observation"
        if name == "verify_physical_state":
            grasp = e.state_id == "VERIFY_GRASP"
            if (
                args.get("arm_id") != e.primary_arm_id
                or not args.get("camera_id")
                or args.get("target_ref") != e.target_ref
                or args.get("mode") != ("grasp" if grasp else "done")
                or args.get("dest_ref") != (None if grasp else e.dest_ref)
                or (not grasp and e.dest_ref not in e.world.objects)
                or set(args) - {"arm_id", "camera_id", "target_ref", "dest_ref", "mode"}
            ):
                return (
                    name,
                    "verification must match the failed phase, current arm, target and destination",
                )
    return None


def charge(engine):
    if (
        getattr(engine, "extra_rounds", 0) + getattr(engine, "turn", 0) >= engine.max_turns
        or engine.token.is_cancelled
    ):
        raise ToolError("EXC_DECISION_BUDGET")
    engine.extra_rounds = getattr(engine, "extra_rounds", 0) + 1


class Decision:
    def __init__(self, e, scene, purpose):
        self.engine = e
        self.scene = scene
        self.purpose = purpose
        self.tools = ReadOnlyTools(
            scene,
            e.core.gate.root,
            bounds=Bounds(lift_m=max(Bounds().lift_m, e.core._safe_height())),
        )
        self.rows = {}
        self.checks = {}
        self.history = []
        self.rounds = 0
        self.step = scene.steps[0] if scene.steps else None
        self.allowed = {}
        if self.step:
            self.allowed = {
                OBJECT: [self.step.target],
                REGION: [self.step.dest],
                PLAN: [self.step.ref],
                CHECK: [],
            }
        else:
            refs = [b.ref for b in scene.bodies]
            if purpose == "recovery":

                def ref(key):
                    obj = e.world.objects.get(key)
                    return obj.gt_entity_id if obj and e.core.gt else key

                self.allowed = {OBJECT: [ref(e.target_ref)], REGION: [ref(e.dest_ref)]}
            else:
                self.allowed = {OBJECT: refs, REGION: refs}
            self.allowed = {k: [r for r in v if r in refs] for k, v in self.allowed.items()}
        e.core.gate.refresh(scene.observation_id)

    def audit(self, action, **info):
        planning.decision(
            self.engine, self.purpose, action, observation_id=self.scene.observation_id, **info
        )

    def query(self, actor, name, args):
        self.engine.dispatcher.total_calls += 1
        try:
            if self.engine.token.is_cancelled:
                raise ToolError("TIMEOUT")
            if (
                (actor == "model" and not self.engine.autonomous_tools_enabled)
                or not isinstance(name, str)
                or name not in self.allowed
                or not isinstance(args, dict)
            ):
                raise ToolError("EXC_UNAUTHORIZED_TOOL")
            key = {
                OBJECT: "target_ref",
                REGION: "dest_ref",
                PLAN: "step_ref",
                CHECK: "candidate_id",
            }[name]
            if args.get(key) not in self.allowed[name]:
                raise ToolError("EXC_QUERY_SCOPE")
            if (
                actor == "model"
                and name == PLAN
                and type(args.get("limit")) is int
                and args["limit"] > 4
            ):
                self.audit("query_capped", name=name, requested=args["limit"], effective=4)
                args = dict(args, limit=4)
            result = self.tools.call(name, args)
        except (ValueError, TypeError, ToolError) as ex:
            self.audit("query_denied", actor=actor, name=name, arguments=args, reason=str(ex))
            raise ToolError("EXC_QUERY_DENIED", str(ex)) from ex
        if name == PLAN:
            self.rows.update({r["candidate_id"]: r for r in result["data"]["candidates"]})
            self.allowed[CHECK] = list(self.rows)
        if name == CHECK:
            self.checks[args["candidate_id"]] = result
        self.audit("query", actor=actor, name=name, arguments=args, result=result)
        return result

    def automatic(self, name, **kw):
        return self.query("harness", name, dict(observation_id=self.scene.observation_id, **kw))

    def consult(self, messages):
        e = self.engine
        last = messages[-1]
        history = self.history
        while True:
            if e.token.is_cancelled:
                raise ToolError("TIMEOUT")

            def build(rounds):
                context = dict(
                    observation_id=self.scene.observation_id, remaining=2 - rounds, results=history
                )
                if rounds < 2:
                    context.update(
                        allowed_refs=self.allowed,
                        schemas={
                            k: QUERIES[k].model_json_schema() for k, v in self.allowed.items() if v
                        },
                    )
                    if PLAN in context["schemas"]:
                        context["schemas"][PLAN]["properties"]["limit"]["maximum"] = 4
                payload = (
                    render("autonomous_tools" if rounds < 2 else "final_decision")
                    + "\n"
                    + json.dumps(context, ensure_ascii=False)
                )
                return [
                    *messages[:-1],
                    {**last, "content": [*last["content"], dict(type="text", text=payload)]},
                ]

            if e.experience:
                e.experience.rounds = self.rounds
                try:
                    result = e.experience.complete(e, messages, self.purpose, refresh=build)
                finally:
                    self.rounds = e.experience.rounds
            else:
                result = e.llm.complete(build(self.rounds), purpose=self.purpose)
            if (
                not isinstance(result, dict)
                or (result.get("tool_calls") and self.purpose != "recovery")
                or "read_skill" in result
            ):
                raise ToolError("EXC_UNAUTHORIZED_TOOL")
            if result.get("decision") == "stop" and self.purpose != "recovery":
                self.audit("stop", response=result)
                raise ToolError("EXC_DECISION_STOP")
            if "queries" not in result:
                if self.purpose != "candidate_selection" and "candidate_id" in result:
                    raise ToolError("EXC_QUERY_SCOPE")
                return result
            batch = result["queries"]
            if (
                self.rounds >= 2
                or set(result) != {"queries"}
                or not isinstance(batch, list)
                or not 1 <= len(batch) <= 4
            ):
                self.audit("query_denied", reason="invalid batch or exhausted budget")
                raise ToolError("EXC_DECISION_BUDGET")
            charge(e)
            self.rounds += 1
            for q in batch:
                if not isinstance(q, dict) or set(q) != {"name", "arguments"}:
                    raise ToolError("EXC_QUERY_DENIED")
                answer = self.query("model", q["name"], q["arguments"])
                history.append(dict(query=q, result=answer))

    def choose(self, required):
        e = self.engine
        response = {}
        rejected = {}
        self.automatic(
            PLAN, step_ref=self.step.ref, limit=8 if self.step.action == "planar_push" else 16
        )
        while True:
            for cid, row in self.rows.items():
                if cid not in self.checks:
                    self.automatic(CHECK, candidate_id=cid)
                result = self.checks[cid]
                data = result["data"]
                row.update(
                    verdict=data["verdict"],
                    unknown_reasons=data.get("unknown_reasons", []),
                    nearest_clearance_m=data.get("nearest_clearance_m"),
                )
                if data["verdict"] == "blocked" or (required and row["contact_side"] != required):
                    rejected[cid] = dict(
                        reason=result["unknown"] or result["data"]["verdict"],
                        conflicts=[
                            s
                            for s in result["data"]["segments"]
                            if s["conflicts"] or s["uncertain"]
                        ],
                        required_side=required,
                    )
            possible = [k for k in self.rows if k not in rejected]
            certified = [k for k in possible if self.rows[k]["verdict"] == "feasible"]
            provisional = [k for k in possible if self.rows[k]["verdict"] == "unknown"]

            def risk(k):
                row = self.rows[k]
                gap = row["nearest_clearance_m"]
                return (len(row["unknown_reasons"]), -gap if gap is not None else float("inf"))

            viable = certified or sorted(provisional, key=risk)
            for k, row in self.rows.items():
                row["provisional_unknown"] = not certified and k in provisional
            self.audit(
                "candidates",
                candidates=list(self.rows.values()),
                rejected=rejected,
                feasible=certified,
                selectable=viable,
            )
            if not e.autonomous_tools_enabled:
                cid = next(iter(viable), None)
                if not cid:
                    self.audit("no_solution", rejected=rejected)
                    raise ToolError("EXC_NO_SAFE_CANDIDATE")
                break
            if response:
                cid = response.get("candidate_id")
                if (
                    response.get("decision") == "select"
                    and isinstance(cid, str)
                    and cid in viable
                    and isinstance(response.get("reason"), str)
                    and response["reason"].strip()
                    and isinstance(response.get("evidence"), list)
                    and self.scene.observation_id in response["evidence"]
                    and response.get("alternatives")
                    and "constraints" in response
                ):
                    break
                self.audit(
                    "selection_denied",
                    response=response,
                    reason=rejected.get(str(cid), "invalid choice"),
                )
                if self.rounds >= 2:
                    raise ToolError("EXC_INVALID_SELECTION" if viable else "EXC_NO_SAFE_CANDIDATE")
                charge(e)
                self.rounds += 1
            info = dict(
                instruction=e.world.instruction,
                phase=e.state_id,
                step=self.step.model_dump(),
                steps=[s.model_dump(mode="json") for s in e.world.task_plan],
                allow_replan=planning.can_replan(e),
                options=list(self.rows.values()),
                feasible=certified,
                selectable=viable,
                rejected=rejected,
                last_rejected=response.get("candidate_id"),
                contact_side=required,
            )
            response = self.consult(
                [dict(role="user", content=[dict(type="text", text=json.dumps(info))])]
            )
            if not response or set(response) - {
                "decision",
                "candidate_id",
                "reason",
                "evidence",
                "alternatives",
                "constraints",
                "skill_refs",
                "rejected_skills",
                "remaining_steps",
                "assessment",
            }:
                raise ToolError("EXC_QUERY_DENIED")
            if response.get("decision") == "replan":
                planning.revise(e, response, self.purpose)
                return None
        self.audit(
            "selected",
            actor="model" if response else "harness",
            candidate_id=cid,
            response=response,
            required_side=required,
            checks=self.checks[cid],
            alternatives=rejected,
        )
        return cid


def complex_step(e):
    step = e.world.task_plan[e.step_index]
    return step.action_desc == "planar_push" or (
        step.action_desc == "pick_place" and e.core.slot_hint is not None
    )


def plan(e, dest, required=None):
    planning.begin_decision(e)
    scene = snapshot(e, dest)
    session = Decision(e, scene, "candidate_selection")
    start = e.core.gate.sample()
    cid = session.choose(required)
    if not cid:
        return "FIND_OBJECT"
    c = e.core
    if (
        e.token.is_cancelled
        or c.gate.drift(start, c.gate.sample())
        or c.gate.observation_id != scene.observation_id
        or e.world.scene_version != scene.scene_version
    ):
        raise ToolError("EXC_AUTH_STALE")
    candidate = session.tools.resolve(cid)
    grasp = e.state_id == "PLAN_GRASP_PATH"
    if candidate.mode != (
        "predicted" if grasp else "push" if session.step.action == "planar_push" else "measured"
    ):
        raise ToolError("EXC_PLAN_MISMATCH")
    if grasp and c.gt:
        c.gt.prepare_grasp(e.world.objects[e.target_ref])
    pid = materialize(
        c,
        e.target_ref,
        dest,
        cid,
        candidate,
        scene.observation_id,
        session.rows[cid]["provisional_unknown"],
        start,
    )
    meta = c.plan_meta[pid]
    poses = e.world.cached_plans[pid]
    for key in ("lift_plan", "exit_plan"):
        if key in meta:
            c.gate.seal(meta[key])
    c.gate.seal(pid)
    planning.check_progress(e, pid)
    e.plan_id = pid
    session.audit("materialized", plan_id=pid, effective=meta, waypoints=poses)
    return "GRASP_EXECUTE" if grasp else "PLACE_EXECUTE"


def materialize(
    c, target_ref, dest, cid, candidate, observation_id, provisional_unknown=False, start=None
):
    grasp = candidate.mode == "predicted"
    nodes = [
        n
        for n in candidate.nodes[1:]
        if candidate.mode == "push"
        or n.stage
        in (("approach", "descent") if grasp else ("lift", "rotate", "transfer", "place"))
    ]
    pid = "joint_" + str(len(c.world.cached_plans))
    meta = dict(
        candidate_id=cid,
        observation_id=observation_id,
        entity_ref=target_ref,
        dest_ref=dest,
        provisional_unknown=provisional_unknown,
        feature="planar_push" if candidate.mode == "push" else "joint_transfer",
        contact_side=candidate.side,
        stages=[n.stage for n in nodes],
        phase="grasp" if grasp else "place",
        action_request_id=pid,
        start=start,
        roll_deg=candidate.roll_deg,
    )
    poses = [n.tcp for n in nodes]
    for pose in poses:
        c._check_pose(pose)
    if candidate.mode == "predicted":
        lift = next(n.tcp for n in candidate.nodes if n.stage == "lift")
        c._check_pose(lift)
        meta["lift_plan"] = pid + "_lift"
        c.world.cached_plans[pid + "_lift"] = [lift]
        c.plan_meta[pid + "_lift"] = dict(stage="lift", candidate_id=cid)
    if candidate.mode == "measured":
        out = pid + "_exit"
        c._check_pose(candidate.nodes[-1].tcp)
        meta["exit_plan"] = out
        c.world.cached_plans[out] = [candidate.nodes[-1].tcp]
        c.plan_meta[out] = dict(candidate_id=cid, stage="exit")
    c.world.cached_plans[pid] = poses
    c.plan_meta[pid] = meta
    return pid
