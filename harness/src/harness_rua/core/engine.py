"""One episode, one stateless decision loop."""

import time
import uuid

from harness_rua.core.catalog import REGISTERED, Decision, Result, catalog
from harness_rua.core.event_log import DecisionEvent, ToolCallEvent, ToolEvent
from harness_rua.core.types import CancelToken
from harness_rua.core.working_set import ContextBuilder, Reading, Store, clip, compact, encode
from harness_rua.llm.cli_backends import CLIInfrastructureError
from harness_rua.llm.client import is_infrastructure_error
from harness_rua.runner.budget import EpisodeBudgetExceeded


class HarnessEngine:
    state_id = "AGENT"
    recovery_triggers = 0
    step_index = 0
    live = None
    total_calls = 0

    def __init__(
        self,
        adapter,
        tm,
        world,
        logger,
        llm,
        detector=None,
        config_path=None,
        max_turns=40,
        timeout_s=300,
        initial_grasp_offset=(0.0, 0.0, 0.0),
        frame_callback=None,
        reasoning_skills_enabled=False,
        autonomous_tools_enabled=False,
        **options,
    ):
        self.adapter, self.world, self.logger, self.llm = adapter, world, logger, llm
        if not world.instruction:
            world.instruction = getattr(adapter, "instruction", "")
        self.frame_callback = frame_callback
        self.max_turns = max_turns
        self.deadline = time.monotonic() + timeout_s
        self.token = CancelToken(
            lambda: (
                time.monotonic() >= self.deadline
                or bool(self.live and self.live.interrupt.is_set())
            )
        )
        self.dispatcher = self
        self.mode = (
            options.get("experiment")
            or f"M{int(reasoning_skills_enabled)}{int(autonomous_tools_enabled)}"
        )
        if hasattr(adapter, "bind"):
            adapter.bind(tm, world, detector, self.token, initial_grasp_offset)
        self.store = Store(
            world, (logger.bundle_root or logger.path.with_suffix(".bundle")) / "evidence"
        )
        self.snapshot = adapter.observe()
        self.reading = Reading(
            world.instruction, self.snapshot.get("features", []), self.mode[1] == "1"
        )
        handlers = dict(adapter.get_tools())
        if self.mode[1] == "1":
            handlers.update(read_skill=self.skill, search_skills=self.skill)
        self.handlers, signature = catalog(handlers, self.mode, config_path)
        if getattr(adapter, "agent_guide", None):
            from harness_rua.llm.prompt_loader import render

            signature += "\n" + render(adapter.agent_guide)
        self.allowed_tools = tuple(self.handlers)
        self.builder = ContextBuilder(world, signature, self.reading, self.store)
        self.reads = self.stalls = self.errors = self.turn = 0
        self.previous = None
        self.feedback = {}
        self.temp_images = []
        self.candidates = {}
        self.progress = {}
        self.prefix_hash = self.store.blob(self.builder.prefix)

    def skill(self, name, args, ctx):
        fn = self.reading.read if name == "read_skill" else self.reading.search
        return Result(status="success", model_view=fn(**args))

    def schemas(self):
        return [
            dict(
                type="function",
                function=dict(
                    name=n,
                    parameters=REGISTERED[n][1].model_json_schema(),
                    side_effect=REGISTERED[n][0],
                ),
            )
            for n in self.handlers
        ]

    def event(self, action, **details):
        self.logger.append(
            DecisionEvent(
                purpose="agent_decision",
                scene_version=self.world.scene_version,
                action=action,
                details=dict(turn=self.turn, **details),
            )
        )

    def observe(self):
        w = self.world
        w.robot = self.snapshot["robot"]
        w.scene = self.snapshot["scene"]
        images = self.temp_images or self.snapshot.get("images", [])
        self.temp_images = []
        self.obs = self.store.save(
            "observation",
            dict(robot=w.robot, scene=w.scene, clock=self.snapshot.get("clock")),
            ["observation"],
        )
        limits = dict(
            read_rounds_left=max(0, 3 - self.reads),
            change_strategy=self.stalls >= 3,
            **self.feedback,
        )
        messages, sizes = self.builder.build(self.obs, images[:2], limits)
        payload = [self.prefix_hash, *[self.store.blob(part) for part in messages[1]["content"]]]
        self.event("request", parts=payload, sizes=sizes, observation=self.obs)
        return messages

    def validate(self, raw):
        d = Decision.model_validate(raw)
        a = d.action
        if (a.kind == "call_tools") != bool(a.calls) or (
            a.kind != "call_tools" and "calls" in a.model_fields_set
        ):
            raise ValueError("Only call_tools accepts calls and needs at least one")
        physical = False
        for c in a.calls:
            if c.name not in self.handlers:
                raise ValueError("Unavailable tool " + c.name)
            effect, schema, fn = REGISTERED[c.name]
            physical |= effect == "physical"
            args = schema.model_validate(c.arguments).model_dump(exclude_none=True)
            c.arguments = {k: v for k, v in fn(**args).items() if v is not None}
            cid = args.get("candidate_id")
            if cid:
                source = self.candidates.get(cid)
                if not source or not self.store.valid(source):
                    raise ValueError("Unknown or stale candidate")
                if c.name != "inspect_candidate":
                    trial = self.store.load(source)["requested"]["arguments"]
                    if trial.get("operation") != c.name or any(
                        trial.get(k) != args.get(k) for k in ("target", "destination")
                    ):
                        raise ValueError("Candidate intent mismatch")
        if physical and len(a.calls) > 1:
            raise ValueError("One physical operation per turn")
        if a.calls and not physical and self.reads >= 3:
            raise ValueError("Read budget exhausted")
        revised = (
            self.world.plan_notes
            and d.plan_notes is not None
            and d.plan_notes != self.world.plan_notes
        )
        if (
            a.kind != "call_tools"
            or revised
            or any(c.arguments.get("candidate_id") for c in a.calls if physical)
        ) and not (d.evidence_refs and d.alternatives and d.rejected_reasons):
            raise ValueError("Supply evidence_refs, alternatives and rejected_reasons")
        return d, physical

    def deps(self, name, args):
        if name in ("read_skill", "search_skills"):
            return []
        if name in ("inspect_object_geometry", "inspect_region_geometry"):
            return [args["target"]]
        if name in ("propose_candidates", "inspect_candidate", "check_action_feasibility"):
            return ["scene", "robot"]
        return ["observation"]

    def call(self, name, args, origin="agent", parent=None):
        physical = REGISTERED[name][0] == "physical"
        deps = self.deps(name, args)
        versions = self.store.versions(deps)
        key = encode([name, args, versions])
        req = dict(
            name=name,
            arguments=args,
            origin=origin,
            parent=parent,
            request_id=uuid.uuid4().hex,
            versions=versions,
        )
        self.total_calls += 1
        self.logger.append(ToolCallEvent(state_id=self.state_id, call=req))
        cached = self.store.cache.get(key)
        if cached and not physical and self.store.valid(cached):
            self.progress = dict(task=False, scene=False, manipulation=False, evidence=False)
            result = Result(
                status=self.store.load(cached)["status"],
                model_view={"new_evidence": False, "cache_ref": cached},
                audit_ref=cached,
            )
        else:

            def trace(stage, data, source="tool_internal"):
                trace_id = uuid.uuid4().hex
                if stage in ("perc_project_3d", "plan_motion"):
                    self.logger.append(
                        ToolEvent(
                            state_id=self.state_id,
                            call=dict(
                                name=stage,
                                origin=source,
                                parent=req["request_id"],
                                request_id=trace_id,
                            ),
                            result=dict(ok=True, status="success", data=data),
                        )
                    )
                self.event(
                    stage,
                    origin=source,
                    parent=req["request_id"],
                    request_id=trace_id,
                    record=self.store.blob(data),
                )

            ctx = dict(
                trace=trace,
                root=self.store.path,
                request_id=req["request_id"],
                snapshot=self.snapshot,
                images=self.temp_images,
                candidate=self.store.load(self.candidates[args["candidate_id"]])
                if args.get("candidate_id")
                else None,
            )
            try:
                result = Result.model_validate(self.handlers[name](name, args, ctx))
                if not physical and result.state_updates:
                    raise ValueError("Read mutated state")
            except Exception as exc:
                if isinstance(exc, EpisodeBudgetExceeded) or is_infrastructure_error(exc):
                    raise
                code = getattr(exc, "code", None)
                result = Result(
                    status="cancelled"
                    if code == "EXC_EPISODE_TERMINATED"
                    else "failed"
                    if code
                    else ("unknown" if physical else "error"),
                    model_view={"error": code or type(exc).__name__, "detail": str(exc)},
                    state_updates={"scene_changed": True} if physical else {},
                )
            if physical:
                before = self.world.robot
                self.snapshot = self.adapter.observe()
                after = self.snapshot["robot"]
                updates = result.state_updates
                if before != after:
                    updates["robot_changed"] = True
                if result.status == "unknown":
                    updates.update(scene_changed=True, robot_changed=True)
                self.world.advance(updates)
                self.world.robot = after
                self.world.scene = self.snapshot["scene"]
                self.progress = dict(
                    task=bool(updates.get("task_progress")),
                    scene=bool(updates.get("changed_entities")),
                    manipulation=before.get("held") != after.get("held"),
                    evidence=bool(updates.get("view_changed")),
                )
                progress = any(self.progress[k] for k in ("task", "scene", "manipulation"))
                if progress:
                    self.stalls = 0
                elif name != "observe_from":
                    self.stalls += 1
                if result.status in ("failed", "error", "unknown", "partial") or (
                    not progress and name != "observe_from"
                ):
                    self.world.failed_attempts.append(
                        dict(
                            request=req,
                            previous=self.previous,
                            phase=result.measured.get("phase"),
                            deviation=result.measured.get("deviation"),
                            held=after.get("held"),
                            scene=self.world.scene,
                            reason=clip(result.model_view, 300),
                        )
                    )
                self.reads = 0
            view = result.model_view if name == "read_skill" else compact(result.model_view)
            ref = self.store.save(name, dict(requested=req, **result.model_dump()), deps, view)
            result.audit_ref = ref
            result.model_view = (
                view
                if name != "read_skill" or result.status != "success"
                else {k: v for k, v in view.items() if k != "text"}
            )
            if not physical:
                self.progress = dict(task=False, scene=False, manipulation=False, evidence=True)
                if result.status == "success":
                    self.store.cache[key] = ref
            for candidate in view.get("candidates", []):
                if isinstance(candidate, dict) and "candidate_id" in candidate:
                    self.candidates[candidate["candidate_id"]] = ref
        self.previous = req["request_id"]
        out = result.model_dump(exclude={"resolved", "measured"})
        self.logger.append(
            ToolEvent(
                state_id=self.state_id,
                call=req,
                result=dict(
                    **out,
                    ok=result.status == "success",
                    error=result.model_view.get("error"),
                    data={},
                ),
            )
        )
        if self.live and origin == "agent":
            self.live.gate("tool")
        return out

    def run(self):
        self.event(
            "start",
            mode=self.mode,
            scores=self.reading.scores,
            delivered=list(self.reading.delivered.values()),
        )
        correcting = False
        reason = "max_turns"
        for self.turn in range(1, self.max_turns + 1):
            if self.live:
                self.live.gate("state")
            if self.token.is_cancelled:
                reason = "timeout" if time.monotonic() >= self.deadline else "cancelled"
                break
            self.step_index = self.turn - 1
            messages = self.observe()
            for attr in ("timeout", "request_timeout"):
                if hasattr(self.llm, attr):
                    setattr(
                        self.llm,
                        attr,
                        min(
                            getattr(self.llm, attr) or 120,
                            120,
                            max(0.001, self.deadline - time.monotonic()),
                        ),
                    )
            try:
                raw = self.llm.complete(messages, purpose="agent_decision")
                if self.token.is_cancelled:
                    reason = "timeout" if time.monotonic() >= self.deadline else "cancelled"
                    break
                d, physical = self.validate(raw)
            except CLIInfrastructureError:
                raise
            except EpisodeBudgetExceeded:
                reason = "timeout"
                break
            except ValueError as exc:
                self.errors += 1
                self.feedback = {"protocol_error": str(exc)[:512]}
                self.event("invalid", **self.feedback)
                if correcting:
                    reason = "protocol_error"
                    break
                correcting = True
                continue
            correcting = False
            w = self.world
            if d.plan_notes is not None and d.plan_notes != w.plan_notes:
                w.plan_notes = d.plan_notes
                w.plan_version += 1
                self.store.save(
                    "plan", dict(turn=self.turn, version=w.plan_version, notes=w.plan_notes)
                )
            action = d.action
            self.event(
                action.kind,
                decision=d.model_dump(),
                invalid_skills=sorted(set(d.skill_refs) - self.reading.entries.keys()),
                plan_version=w.plan_version,
            )
            if action.kind == "stop":
                reason = "stop"
                break
            if action.kind == "finish":
                refs = [self.obs if k == "current" else k for k in d.evidence_refs]
                if not all(
                    self.store.valid(k)
                    and self.store.records[k]["kind"] not in ("plan", "read_skill", "search_skills")
                    for k in refs
                ):
                    self.feedback = {"rejected": "missing or stale evidence"}
                elif w.robot.get("held") and w.robot.get("release_required", True):
                    self.feedback = {"rejected": "still holding", "held": w.robot["held"]}
                else:
                    reason = "finish"
                    break
                self.event("finish_rejected", **self.feedback)
                continue
            if not physical:
                self.reads += 1
            results = [self.call(c.name, c.arguments) for c in action.calls]
            self.feedback = dict(results=results, progress=self.progress)
            self.builder.history.append(
                dict(
                    thought=d.thought[:160],
                    action=",".join(c.name for c in action.calls),
                    parameters=clip([c.arguments for c in action.calls], 450),
                    status=[r["status"] for r in results],
                    refs=[r["audit_ref"] for r in results],
                    outcome=clip(results, 500),
                )
            )
            if physical and results[0]["status"] in ("unknown", "cancelled"):
                reason = results[0]["status"]
                break
            if self.stalls >= 4:
                reason = "SAFE_STOP"
                break
        self.event("end", reason=reason)
        return dict(
            finish_observation=dict(id=self.obs, **self.snapshot.get("clock", {}))
            if reason == "finish"
            else None,
            harness_done=reason == "finish",
            reason=reason,
            protocol_errors=self.errors,
            turns=self.turn,
            tool_calls=self.total_calls,
            llm_calls=self.llm.calls,
            infra_crash=False,
            recovery_triggers=0,
            recovery_successes=0,
            budget_exhausted=reason in ("max_turns", "timeout"),
        )
