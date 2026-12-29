import inspect
import math
from typing import Literal, get_type_hints

from pydantic import create_model

from harness_rua.core.event_log import ToolCallEvent, ToolEvent, ToolResultEvent
from harness_rua.core.skills import motion_signature, prior_failure, remember
from harness_rua.llm.client import is_infrastructure_error
from harness_rua.tools.tier1_core import CoreTools, ToolError
from harness_rua.tools.tier2_recovery import RecoveryTools

from .motion_request import trace_motion


def tool_schemas():
    """Fresh schema objects in a fixed order; no shared mutable module state."""
    schemas = []
    # The spec calls these eight tools, but names six core and three recovery functions.
    for cls, names in (
        (
            CoreTools,
            (
                "perc_detect_target",
                "perc_project_3d",
                "plan_motion",
                "exec_motion",
                "exec_gripper",
                "verify_physical_state",
            ),
        ),
        (RecoveryTools, ("recov_move_delta", "recov_adjust_view", "recov_reset_safe")),
    ):
        for name in names:
            function = getattr(cls, name)
            hints = get_type_hints(function)
            fields = {}
            for parameter in inspect.signature(function).parameters.values():
                if parameter.name == "self":
                    continue
                annotation = hints.get(parameter.name, str)
                if parameter.name == "phase":
                    annotation = Literal["grasp", "place", "pull_push", "press_turn"]
                elif parameter.name == "action":
                    annotation = Literal["open", "close"]
                elif parameter.name == "mode":
                    annotation = Literal["grasp", "done", "interact"]
                elif parameter.name == "frame" and name != "plan_motion":
                    annotation = Literal["arm_base", "tool"]
                default = ... if parameter.default is inspect.Parameter.empty else parameter.default
                fields[parameter.name] = (annotation, default)
            schema = create_model(name, **fields).model_json_schema()
            schema["additionalProperties"] = False
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": name.replace("_", " "),
                        "parameters": schema,
                    },
                }
            )
    return schemas


class ToolDispatcher:
    def __init__(self, core, logger):
        self.core, self.logger = core, logger
        self.recovery = RecoveryTools(core)
        self._functions = {
            s["function"]["name"]: getattr(
                self.recovery if s["function"]["name"].startswith("recov_") else core,
                s["function"]["name"],
            )
            for s in tool_schemas()
        }
        self.allowed_tools = ()
        self.state_id = "INIT"
        self.total_calls = 0
        self.live = None

    def pre_tool_use(self, name, arguments):
        if name not in self.allowed_tools or name not in self._functions:
            return {"ok": False, "error": "EXC_UNAUTHORIZED_TOOL", "tool": name}
        return None

    def call(self, name, arguments, *, is_l1_retry=False, retry_group="", attempt_idx=0):
        if self.live:
            self.live.gate("before_tool")
        self.total_calls += 1
        if name == "exec_motion":
            self.core.dispatched_segments = []

        def safe(value):
            if isinstance(value, list):
                return [safe(v) for v in value]
            if isinstance(value, dict):
                return {k: safe(v) for k, v in value.items()}
            if isinstance(value, float) and not math.isfinite(value):
                return "invalid-nonfinite"
            return value

        arguments = safe(arguments)
        call = {"name": name, "arguments": arguments}
        self.logger.append(ToolCallEvent(state_id=self.state_id, call=call))
        error = self.pre_tool_use(name, arguments)
        if error:
            result = error
        else:
            try:
                schema = next(
                    s["function"]["parameters"]
                    for s in tool_schemas()
                    if s["function"]["name"] == name
                )
                allowed = list(schema["properties"])
                required = schema.get("required", [])
                if set(arguments) - set(allowed) or set(required) - set(arguments):
                    raise TypeError("Unexpected or missing parameters")
                function = self._functions[name]
                hints = get_type_hints(function)
                fields = {
                    p.name: (
                        hints.get(p.name, str),
                        ... if p.default is inspect.Parameter.empty else p.default,
                    )
                    for p in inspect.signature(function).parameters.values()
                }
                validated = create_model(name + "Arguments", **fields).model_validate(
                    arguments, strict=True
                )
            except (TypeError, ValueError) as exc:
                result = {
                    "ok": False,
                    "error": "EXC_INVALID_ARGS",
                    "message": f"Invalid arguments for {name}: {exc}. Required params: "
                    f"{schema.get('required', [])}; allowed params: {list(schema['properties'])}.",
                }
            else:
                signature = {}
                try:
                    if name == "exec_motion":
                        signature = motion_signature(self.core, arguments["plan_id"])
                        if prior_failure(self.core.world.failure_memory, signature):
                            raise ToolError("EXC_NO_PROGRESS", "Previously failed trajectory")
                    if self.core.gate:
                        self.core.gate.tool = call
                    data = function(**validated.model_dump())
                    if name == "plan_motion" and isinstance(data, dict) and "skill_id" in data:
                        data["controller_id"] = data["skill_id"]
                    result = {"ok": True, "data": data}
                except Exception as exc:
                    result = {
                        "ok": False,
                        "error": getattr(exc, "code", "EXC_TOOL_ERROR"),
                        "message": str(exc),
                    }
                    if name == "plan_motion":
                        if hasattr(exc, "skill"):
                            result["rejected_skill"] = exc.skill
                        signature = dict(
                            options=arguments,
                            entity_ref=arguments.get("target_ref"),
                            phase=arguments.get("phase"),
                            skill_id=result.get("rejected_skill", {}).get("skill_id", "planning"),
                            offset=arguments.get("offset_xyz"),
                        )
                    if name == "verify_physical_state":
                        signature = dict(
                            entity_ref=arguments.get("target_ref"),
                            phase=arguments.get("mode"),
                            skill_id="verification",
                            destination=arguments.get("dest_ref"),
                        )
                    if (
                        signature
                        and result["error"] != "EXC_NO_PROGRESS"
                        and not is_infrastructure_error(exc)
                    ):
                        result["failure_memory"] = remember(
                            self.core.world.failure_memory, signature, result["error"]
                        )
                    if getattr(exc, "execution", None) is not None:
                        result["execution"] = exc.execution.model_dump(mode="json")
                        adapter = self.core.adapter
                        evidence = dict(getattr(adapter, "motion_target", {}))
                        if self.core.gt:
                            evidence["contacts_at_end"] = getattr(adapter, "latest_contacts", [])
                        if "stalled" in exc.execution.message:
                            evidence["failure_kind"] = "controller_stall"
                        if name == "exec_motion":
                            meta = self.core.plan_meta.get(arguments["plan_id"], {})
                            evidence.update(
                                {
                                    k: meta[k]
                                    for k in (
                                        "clearance_m",
                                        "approach",
                                        "skill_id",
                                        "skill_version",
                                        "feature",
                                        "selection_source",
                                        "trigger_reason",
                                    )
                                    if k in meta
                                }
                            )
                        result["motion_evidence"] = evidence
                        if "failure_memory" in result:
                            # Keep diagnostics outside the fields used for trajectory equality.
                            record = prior_failure(self.core.world.failure_memory, signature)
                            if record is not None:
                                record["last_execution"] = result["execution"]
                                record["motion_evidence"] = evidence
                                result["failure_memory"] = record.copy()
                    if hasattr(exc, "applied_delta"):
                        result["applied_delta"] = exc.applied_delta
                    if is_infrastructure_error(exc):
                        result.update(infra_crash=True, error="EXC_INFRASTRUCTURE")
        if name in {"plan_motion", "exec_motion"}:
            result["motion_audit"] = trace_motion(
                self.core, name, arguments, result, f"motion-{self.total_calls}"
            )
        self.logger.append(ToolResultEvent(state_id=self.state_id, result=result))
        self.logger.append(
            ToolEvent(
                state_id=self.state_id,
                call=call,
                result=result,
                is_l1_retry=is_l1_retry,
                retry_group=retry_group,
                resolved=is_l1_retry and result["ok"],
                attempt_idx=attempt_idx,
            )
        )
        if self.live:
            self.live.gate("tool")
        return result

    def on_stop(self):
        return {
            "ok": self.core.world.verified_done,
            "error": None if self.core.world.verified_done else "EXC_VERIFY_DONE_REQUIRED",
        }
