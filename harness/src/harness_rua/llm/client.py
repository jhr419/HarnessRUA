import base64
import io
import json
import os
import re
import time
from copy import deepcopy
from typing import Protocol

from PIL import Image

from harness_rua.core.event_log import LLMCallEvent
from harness_rua.llm.prompt_loader import prompt_record, render, system_for
from harness_rua.runner.budget import EpisodeBudgetExceeded
from harness_rua.settings import setting

SYSTEM_PROMPT = render("system")


def image_part(rgb):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


def parse_json_response(content: str) -> dict:
    text = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    try:
        data = json.loads(text)
    except ValueError:
        start = text.find("{")
        if start < 0:
            raise ValueError("No JSON object in model response") from None
        try:
            data, _ = json.JSONDecoder().raw_decode(text[start:])
        except ValueError as exc:
            raise ValueError("No complete JSON object in model response") from exc
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from the model")
    return data


def is_infrastructure_error(exc: BaseException) -> bool:
    """An exhausted episode budget is separate from an individual request timeout."""
    if isinstance(exc, EpisodeBudgetExceeded):
        return False
    import httpx
    from openai import APIError

    return bool(
        getattr(exc, "infra_crash", False)
        or isinstance(exc, (APIError, httpx.HTTPError, TimeoutError, ConnectionError))
    )


def request_messages(messages, purpose="general"):
    if purpose == "agent_decision":
        return messages
    return [
        {"role": "system", "content": system_for(purpose)},
        *(message for message in messages if message["role"] != "system"),
    ]


def messages_for_log(messages, logger, call_index, return_paths=False):
    """Externalize PNGs in a deep copy; paths are relative to the episode output root.

    For outputs/trajectories/job.jsonl, resolve image_refs against outputs/.
    The API always receives the original, unchanged data URLs.
    """
    snapshot = deepcopy(messages)
    image_refs = []
    root = logger.path.parent.parent
    folder = root / "sft_frames" / logger.path.stem

    def replace(value):
        if isinstance(value, dict):
            return {key: replace(item) for key, item in value.items()}
        if isinstance(value, list):
            return [replace(item) for item in value]
        if isinstance(value, str) and value.startswith("data:image/png;base64,"):
            png = base64.b64decode(value.split(",", 1)[1], validate=True)
            with Image.open(io.BytesIO(png)) as decoded:
                if decoded.format != "PNG":
                    raise ValueError("Expected PNG image data")
                decoded.verify()
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"call_{call_index:03d}_img_{len(image_refs)}.png"
            path.write_bytes(png)
            if getattr(logger, "bundle_root", None):
                (logger.bundle_root / "llm_frames").mkdir(exist_ok=True)
                (logger.bundle_root / "llm_frames" / path.name).write_bytes(png)
            relative = path.relative_to(root).as_posix()
            image_refs.append(relative)
            return relative
        return value

    logged = replace(snapshot)
    from harness_rua.llm.redaction import redact

    logged = redact(logged)
    if return_paths:
        return logged, image_refs, [(root / ref).resolve() for ref in image_refs]
    return logged, image_refs


class LLMClient(Protocol):
    def complete(self, messages: list[dict], purpose: str = "general") -> dict: ...


class OpenAICompatibleClient:
    def __init__(
        self,
        model=None,
        base_url=None,
        api_key=None,
        logger=None,
        timeout=75.0,
        deadline_monotonic: float | None = None,
        max_completion_tokens: int | None = 2048,
        reasoning_effort: str | None = None,
    ):
        from openai import OpenAI

        self.model = model or os.environ.get("MODEL_NAME")
        if not self.model:
            raise ValueError("Set MODEL_NAME or pass --model")
        if max_completion_tokens is not None and max_completion_tokens < 1:
            raise ValueError("max_completion_tokens must be positive or None")
        self.client = OpenAI(
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "local"),
            timeout=timeout,
            max_retries=0,
        )
        self.logger = logger
        self.calls = 0
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        self.request_timeout = timeout
        self.deadline_monotonic = deadline_monotonic

    def complete(self, messages, purpose: str = "general"):
        from harness_rua.tools.registry import tool_schemas

        messages = request_messages(messages, purpose)
        for attempt in range(2):
            start = time.monotonic()
            self.calls += 1
            if self.logger:
                self.logger.begin_request(self, purpose)
            logged, refs = (
                messages_for_log(messages, self.logger, self.calls) if self.logger else ([], [])
            )
            parameters = dict(
                model=self.model,
                messages=messages,
                tools=tool_schemas(),
                tool_choice="none",
                temperature=0,
                response_format={"type": "json_object"},
            )
            if purpose == "agent_decision":
                parameters.pop("tools")
                parameters.pop("tool_choice")
            if self.reasoning_effort:
                parameters["reasoning_effort"] = self.reasoning_effort
            if attempt == 0 and self.max_completion_tokens is not None:
                parameters["max_completion_tokens"] = self.max_completion_tokens
            try:
                if self.deadline_monotonic is not None:
                    remaining = self.deadline_monotonic - time.monotonic()
                    if remaining <= 0:
                        raise EpisodeBudgetExceeded()
                    parameters["timeout"] = min(self.request_timeout, remaining)
                response = self.client.chat.completions.create(**parameters)
            except Exception as exc:
                from httpx import TimeoutException
                from openai import APITimeoutError

                # The SDK can wrap the POSIX timer in a transport exception.
                cause = exc
                while cause.__cause__ is not None and cause.__cause__ is not cause:
                    cause = cause.__cause__
                if isinstance(cause, EpisodeBudgetExceeded) or (
                    self.deadline_monotonic is not None
                    and parameters.get("timeout", self.request_timeout) < self.request_timeout
                    and time.monotonic() >= self.deadline_monotonic
                    and isinstance(exc, (TimeoutError, TimeoutException, APITimeoutError))
                ):
                    exc = EpisodeBudgetExceeded()
                if self.logger:
                    self.logger.append(
                        LLMCallEvent(
                            purpose=purpose,
                            messages=logged,
                            image_refs=refs,
                            latency_ms=(time.monotonic() - start) * 1000,
                            raw_response={
                                **prompt_record(logged),
                                "backend": "api",
                                "model": self.model,
                                "error_type": type(exc).__name__,
                                "message": str(exc),
                                "infra_crash": is_infrastructure_error(exc),
                            },
                        )
                    )
                if isinstance(exc, EpisodeBudgetExceeded):
                    raise exc
                raise
            if self.logger:
                usage = response.usage
                self.logger.append(
                    LLMCallEvent(
                        purpose=purpose,
                        messages=logged,
                        image_refs=refs,
                        prompt_tokens=usage.prompt_tokens if usage else 0,
                        completion_tokens=usage.completion_tokens if usage else 0,
                        latency_ms=(time.monotonic() - start) * 1000,
                        raw_response=dict(
                            response.model_dump(mode="json"), backend="api", **prompt_record(logged)
                        ),
                    )
                )
            choice = response.choices[0]
            message = choice.message
            if (
                purpose != "agent_decision"
                and attempt == 0
                and self.max_completion_tokens is not None
                and getattr(choice, "finish_reason", None) == "length"
                and not (message.content or "").strip()
            ):
                continue  # One uncapped retry for gateways spending the cap on hidden tokens.
            if message.tool_calls:
                return {
                    "tool_calls": [
                        {"name": t.function.name, "arguments": json.loads(t.function.arguments)}
                        for t in message.tool_calls
                    ]
                }
            if not (message.content or "").strip():
                raise ValueError("Model returned no visible JSON content after completion")
            return parse_json_response(message.content)
        raise RuntimeError("Unreachable completion fallback")


class ScriptedMockLLMClient:
    """Offline scene-specific policy, explicitly separate from real LLM evaluation."""

    def __init__(self, responses=None, logger=None):
        self.default_policy = responses is None
        self.responses = list(responses or [])
        self.logger = logger
        self.calls = 0
        self.messages = []

    def complete(self, messages, purpose: str = "general"):
        messages = request_messages(messages, purpose)
        self.calls += 1
        if self.logger:
            self.logger.begin_request(self, purpose)
        self.messages.append(deepcopy(messages))
        if self.responses:
            result = self.responses.pop(0)
        elif purpose == "agent_decision" and self.default_policy:
            instruction = json.loads(messages[0]["content"].splitlines()[-1])["instruction"]
            match = re.fullmatch(
                r"Pick up (?:the )?(.+?) and place it in (?:the )?(.+?)\.?", instruction, re.I
            )
            feedback = json.loads(messages[-1]["content"][2]["text"])["feedback"]
            last = feedback.get("results", [{}])[-1]
            if (
                last.get("status") == "success"
                and "held" in last["model_view"]
                and not last["model_view"]["held"]
            ):
                result = dict(
                    thought="Transfer completed and the gripper is free.",
                    action={"kind": "finish"},
                    alternatives=["retry"],
                    rejected_reasons=["release confirmed"],
                    evidence_refs=["current"],
                )
            elif last.get("model_view", {}).get("error") == "EXC_EMPTY_GRASP":
                result = dict(
                    thought="Clear the view before another attempt.",
                    action=dict(
                        kind="call_tools", calls=[dict(name="move", arguments=dict(target="home"))]
                    ),
                )
            elif match and self.calls <= 3:
                name = (
                    "place"
                    if json.loads(messages[-1]["content"][2]["text"])["robot"].get("held")
                    else "pick_place"
                )
                args = (
                    dict(target=match[2])
                    if name == "place"
                    else dict(target=match[1], destination=match[2])
                )
                result = dict(
                    thought="Attempt the requested transfer.",
                    action=dict(kind="call_tools", calls=[dict(name=name, arguments=args)]),
                )
            else:
                result = dict(
                    thought="No scripted transfer available.",
                    action={"kind": "stop"},
                    alternatives=["retry"],
                    rejected_reasons=["no progress"],
                    evidence_refs=["current"],
                )
        elif purpose == "agent_decision":
            result = {
                "thought": "No further scripted actions.",
                "action": {"kind": "stop"},
                "alternatives": ["continue"],
                "rejected_reasons": ["no script"],
                "evidence_refs": ["current"],
            }
        elif purpose == "recovery" or '"state_id": "LLM_RECOVERY"' in json.dumps(
            messages, ensure_ascii=False
        ).replace('\\"', '"'):
            try:
                state = json.loads(messages[-1]["content"][0]["text"])
            except (ValueError, KeyError, TypeError):
                state = {}
            holding = state.get("is_holding_object", False)
            call = (
                {
                    "name": "recov_adjust_view",
                    "arguments": {
                        "camera_id": state.get("world", {}).get("active_camera", "agentview")
                    },
                }
                if holding
                else {
                    "name": "recov_reset_safe",
                    "arguments": {"arm_id": state.get("primary_arm_id", "arm_0")},
                }
            )
            result = {
                "tool_calls": [call],
                "transition": "FIND_PLACE" if holding else "FIND_OBJECT",
            }
        else:
            result = {
                "task_plan": [
                    {
                        "step_id": "0",
                        "action_desc": "pick_place",
                        "target_name": "red cube",
                        "dest_name": "green goal zone",
                    }
                ]
            }
        if self.logger:
            logged, refs = messages_for_log(messages, self.logger, self.calls)
            self.logger.append(
                LLMCallEvent(purpose=purpose, messages=logged, image_refs=refs, raw_response=result)
            )
        return result

    def close(self):
        pass


def create_llm_client(job_cfg, logger=None, start_monotonic=None):
    from harness_rua.llm.spec import resolve_job_spec

    spec = resolve_job_spec(job_cfg)
    if spec.backend == "scripted":
        if job_cfg.get("env", "mujoco_stub") != "mujoco_stub":
            raise ValueError("Scripted policy is only valid for the synthetic MuJoCo scene")
        return ScriptedMockLLMClient(logger=logger)
    timeout = job_cfg.get("llm_timeout_s") or (120.0)
    deadline = (
        start_monotonic + job_cfg.get("timeout_s", 300) if start_monotonic is not None else None
    )
    if spec.backend == "api":
        return OpenAICompatibleClient(
            model=spec.model,
            reasoning_effort=spec.reasoning_effort,
            base_url=job_cfg.get("base_url"),
            logger=logger,
            timeout=timeout,
            deadline_monotonic=deadline,
            max_completion_tokens=job_cfg.get("max_completion_tokens", 2048),
        )
    from harness_rua.llm.cli_backends import (
        ClaudeCLIClient,
        CodexCLIClient,
        CustomCLIClient,
        GeminiCLIClient,
    )

    cls = {
        "codex-cli": CodexCLIClient,
        "claude-cli": ClaudeCLIClient,
        "gemini-cli": GeminiCLIClient,
        "custom-cli": CustomCLIClient,
    }[spec.backend]
    return cls(
        model=spec.model,
        reasoning_effort=spec.reasoning_effort,
        binary=job_cfg.get("llm_cli_bin") or setting("LLM_CLI_BIN"),
        extra_args=job_cfg.get("llm_cli_extra_args") or setting("LLM_CLI_EXTRA_ARGS", ""),
        cmd_template=job_cfg.get("llm_cli_cmd") or setting("LLM_CLI_CMD"),
        logger=logger,
        timeout=timeout,
        deadline_monotonic=deadline,
    )
