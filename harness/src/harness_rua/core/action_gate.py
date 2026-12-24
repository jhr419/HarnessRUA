"""Single-use controller authorizations. Only the owning worker has the command."""

import json
import sqlite3
import time
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from threading import RLock
from uuid import uuid4

import numpy as np
import yaml
from pydantic_core import to_jsonable_python
from scipy.spatial.transform import Rotation

from harness_rua.core.event_log import ActionEvent
from harness_rua.core.types import ExecutionResult, Pose3D
from harness_rua.llm.redaction import redact
from harness_rua.tools.tier1_core import ToolError

COMMANDS = {
    "follow_waypoints",
    "step_cartesian_delta",
    "set_gripper",
    "set_contact_width",
    "hold_position",
}


def uid(prefix):
    return prefix + "-" + uuid4().hex


def plain(data):
    return to_jsonable_python(data, fallback=lambda x: x.tolist())


class ActionGate:
    version = "controller-0.5-b2"

    def __init__(self, engine):
        self.engine = engine
        self.worker = uid("worker")
        log = engine.logger
        self.root = log.bundle_root or log.path.with_suffix(".evidence")
        self.episode = self.root.name
        self.db = self.root / "receipts.sqlite3"
        self.limits = yaml.safe_load(
            (Path(__file__).parents[1] / "configs/action_gate.yaml").read_text()
        )
        self.lock = RLock()
        self.tool = {}
        self.active = None
        engine.adapter.motion_observer = self.measure
        self.seals = {}
        self.clock = time.monotonic
        self.refresh()
        self.uncertain = False
        if self.db.exists():
            with closing(self.connect()) as db:
                self.uncertain = bool(
                    db.execute("select 1 from receipts where status='unknown'").fetchone()
                )

    def connect(self):
        self.root.mkdir(parents=True, exist_ok=True)
        if self.db.is_symlink():
            raise ValueError("invalid receipt store")
        db = sqlite3.connect(self.db, isolation_level=None)
        db.execute("CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY,status TEXT,data TEXT)")
        return db

    def refresh(self, observation_id=None):
        with self.lock:
            self.observation_id = observation_id or uid("obs")
            self.pending = None

    def event(self, action, **details):
        self.engine.logger.append(
            ActionEvent(state_id=self.engine.state_id, action=action, details=plain(details))
        )

    def selected_state(self, pid):
        e = self.engine
        meta = e.core.plan_meta[pid]
        return plain(
            [
                e.step_index,
                e.world.scene_version,
                e.world.cached_plans[pid],
                meta,
                e.world.grasp_offsets_tcp if meta.get("stage") not in ("exit", "lift") else None,
            ]
        )

    def seal(self, pid):
        self.seals[pid] = self.selected_state(pid)

    def check(self, pid):
        if pid in self.seals and self.seals[pid] != self.selected_state(pid):
            raise ToolError("EXC_AUTH_STALE", "Selected plan changed")

    def measure(self):
        if self.active is not None:
            self.active.append(self.sample())

    def sample(self):
        e = self.engine
        state = e.adapter.get_arm_state(e.primary_arm_id)
        return plain(
            dict(
                xyz=state.tcp_pose_world.xyz,
                quat=state.tcp_pose_world.quat_xyzw,
                joints=state.joints,
                width=state.gripper_width_m,
            )
        )

    def binding(self, method, args, options):
        e = self.engine
        pid = self.tool.get("arguments", {}).get("plan_id")
        if (
            not pid
            and self.tool.get("name") == "exec_gripper"
            and e.dispatcher.state_id != "LLM_RECOVERY"
        ):
            pid = e.plan_id
        meta = e.core.plan_meta.get(pid, {})
        return plain(
            dict(
                episode=self.episode,
                safety_limits=self.limits,
                worker=self.worker,
                step=e.step_index,
                task=e.world.task_plan[e.step_index]
                if e.step_index < len(e.world.task_plan)
                else None,
                state=e.state_id,
                dispatcher_state=e.dispatcher.state_id,
                permitted_tools=e.dispatcher.allowed_tools,
                scene=e.world.scene_version,
                observation_id=self.observation_id,
                held=sorted(k for k, v in e.world.objects.items() if v.status == "held"),
                attachment=e.world.grasp_offsets_tcp,
                contact=e.world.active_interaction_plan_id,
                controller=self.version,
                arm_profile=e.adapter.profile,
                target_ref=e.target_ref,
                dest_ref=e.dest_ref,
                plan_id=pid,
                tool=self.tool,
                candidate_id=meta.get("candidate_id", pid),
                effective=meta,
                trajectory=e.world.cached_plans.get(pid),
                command=method,
                args=args,
                options=options,
            )
        )

    def preview(self, method, *args, **options):
        with self.lock:
            if (
                not args
                or method not in COMMANDS
                or (method != "hold_position" and args[0] != self.engine.primary_arm_id)
            ):
                raise ToolError("EXC_UNAUTHORIZED_TOOL")
            pid = uid("preview")
            binding = self.binding(method, args, options)
            start = self.sample()
            immutable = (
                method == "follow_waypoints"
                and isinstance(args[1], tuple)
                and all(type(p) is Pose3D for p in args[1])
            )
            self.pending = (
                pid,
                self.clock(),
                deepcopy(binding),
                start,
                (method, args if immutable else deepcopy(args), deepcopy(options)),
            )
            self.event("preview", preview_id=pid, start=start, limits=self.limits, **binding)
            return pid

    def drift(self, a, b):
        rotation = (Rotation.from_quat(a["quat"]).inv() * Rotation.from_quat(b["quat"])).magnitude()
        return (
            np.linalg.norm(np.subtract(a["xyz"], b["xyz"])) > self.limits["position_m"] + 1e-12
            or np.degrees(rotation) > self.limits["orientation_deg"] + 1e-12
            or len(a["joints"]) != len(b["joints"])
            or max(abs(np.subtract(a["joints"], b["joints"])), default=0)
            > self.limits["joint_rad"] + 1e-12
            or abs(a["width"] - b["width"]) > self.limits["width_m"] + 1e-12
        )

    def lookup(self, request_id):
        if not self.db.exists():
            return None
        with closing(self.connect()) as db:
            row = db.execute("select data from receipts where id=?", (request_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def execute(self, preview_id, request_id, method, *args, **options):
        with self.lock, closing(self.connect()) as db:
            e = self.engine
            if not isinstance(request_id, str) or not request_id.strip():
                raise ToolError("EXC_AUTH_REQUEST")
            receipt = dict(
                preview_id=preview_id,
                request_id=request_id,
                worker=self.worker,
                observation_id=self.observation_id,
                status="unknown",
            )
            # Autocommit the uncertainty marker BEFORE dispatch, even on process death.
            claim = db.execute(
                "insert or ignore into receipts values (?,?,?)",
                (request_id, "unknown", json.dumps(receipt)),
            )
            if not claim.rowcount:
                return self.lookup(request_id), None
            pending, self.pending = self.pending, None
            if db.execute(
                "select 1 from receipts where status='unknown' and id!=?", (request_id,)
            ).fetchone():
                self.uncertain = True
            result = None
            try:
                current = self.sample()
                receipt["before"] = current
                if e.token.is_cancelled:
                    receipt.update(status="stopped", reason="cancelled")
                elif self.uncertain or not pending or pending[0] != preview_id:
                    receipt.update(status="blocked", reason="unavailable authorization")
                else:
                    _, created, binding, start, (op, params, kw) = pending
                    if binding != self.binding(method, args, options) or self.drift(start, current):
                        receipt.update(status="blocked", reason="binding or state changed")
                    elif self.clock() - created >= self.limits["ttl_s"]:
                        receipt.update(status="blocked", reason="expired")
                    else:
                        self.event(
                            "command", **receipt, command=op, candidate_id=binding["candidate_id"]
                        )
                        if op in ("follow_waypoints", "step_cartesian_delta"):
                            params = (*params, e.token)
                        if e.token.is_cancelled:
                            receipt.update(status="stopped", reason="cancelled")
                        elif (
                            self.clock() - created >= self.limits["ttl_s"]
                            or binding != self.binding(method, args, options)
                            or self.drift(start, self.sample())
                        ):
                            receipt.update(status="blocked", reason="authorization changed")
                        else:
                            self.active = []
                            try:
                                result = getattr(e.adapter, op)(*params, **kw)
                            finally:
                                receipt["measured"] = self.active
                                self.active = None
                            code = getattr(
                                getattr(result, "status", None),
                                "value",
                                "SUCCESS" if op == "hold_position" else "ERROR",
                            )
                            # A synchronous controller can report a measured failure.
                            # Missing endpoints and transport errors remain fail-closed.
                            measured = (
                                isinstance(result, ExecutionResult)
                                and result.final_tcp_world is not None
                                and result.final_tcp_world.frame_id == "world"
                                and np.isfinite(result.final_tcp_world.xyz).all()
                            )
                            receipt["execution_status"] = code
                            status = (
                                "stopped"
                                if e.token.is_cancelled or code in ("PREEMPTED", "ESTOP")
                                else "unknown"
                                if code == "ERROR"
                                or (code == "TIMEOUT" and not measured)
                                or (
                                    op != "hold_position"
                                    and not isinstance(result, ExecutionResult)
                                )
                                else "executed"
                                if code == "SUCCESS"
                                else "blocked"
                            )
                            if (
                                op == "follow_waypoints"
                                and measured
                                and code in ("COLLISION", "TIMEOUT")
                                and not e.token.is_cancelled
                            ):
                                from harness_rua.tools.transfer import settled

                                if settled(e.core, params[1], binding["effective"], result):
                                    status = "executed"
                                    receipt["settled_on_support"] = True
                            receipt.update(
                                status=status,
                                result=plain(result),
                                command=op,
                                candidate_id=binding["candidate_id"],
                            )
                            if e.core.gt:
                                receipt["contacts"] = getattr(e.adapter, "latest_contacts", None)
                            receipt["release_requested"] = op == "set_gripper" and params[-1] == 1
                receipt["after"] = self.sample()
                after = receipt["after"]
                if not np.isfinite(
                    [*after["xyz"], *after["quat"], *after["joints"], after["width"]]
                ).all():
                    raise ValueError("Invalid controller readback")
            except Exception as exc:
                receipt.update(status="unknown", reason=type(exc).__name__)
            finally:
                self.refresh()
            if receipt["status"] == "unknown":
                self.uncertain = True
                e.token.cancel()
                try:
                    receipt["reconciliation"] = dict(
                        persisted=self.lookup(request_id)["status"], actual=self.sample()
                    )
                except Exception:
                    receipt["reconciliation"] = None
            receipt = redact(receipt)
            db.execute(
                "update receipts set status=?, data=? where id=?",
                (receipt["status"], json.dumps(receipt), request_id),
            )
            self.event("receipt", **receipt)
            return receipt, result

    def dispatch(self, method, *args, **options):
        with self.lock:
            pid = self.preview(method, *args, **options)
            receipt, result = self.execute(pid, uid("request"), method, *args, **options)
            if receipt["status"] in ("stopped", "unknown") or (
                receipt["status"] == "blocked" and result is None
            ):
                raise ToolError(
                    "EXC_AUTH_" + receipt["status"].upper(),
                    receipt.get("reason", receipt["status"]),
                )
            return result
