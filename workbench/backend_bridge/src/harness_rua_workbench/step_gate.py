"""Cooperative breakpoints. Condition.wait is called only by the target thread."""

from __future__ import annotations

from contextlib import contextmanager
from enum import Enum
from threading import Condition


class GateMode(str, Enum):
    RUN = "RUN"
    PAUSED = "PAUSED"
    STEP_STATE = "STEP_STATE"
    STEP_TOOL = "STEP_TOOL"
    ESTOP = "ESTOP"


class GateClosed(Exception):
    """Session cancellation, including reset and application shutdown."""


class GateConflict(ValueError):
    pass


class StepGate:
    def __init__(self):
        self._condition = Condition()
        self._mode = GateMode.PAUSED
        self._closed = False
        self._waiting = False
        self._manual_active = False
        self._boundary: dict = {}
        self._state_started = False
        self._tool_started = False

    def wait_until_parked(self, timeout: float = 2) -> bool:
        with self._condition:
            return (
                self._condition.wait_for(lambda: self._waiting or self._closed, timeout)
                and self._waiting
            )

    @property
    def mode(self) -> GateMode:
        with self._condition:
            return self._mode

    def snapshot(self) -> dict:
        with self._condition:
            return {
                "mode": self._mode.value,
                "waiting": self._waiting,
                "boundary": dict(self._boundary),
                "manual_active": self._manual_active,
            }

    def control(self, command: str):
        with self._condition:
            if self._closed:
                raise GateConflict("Session is closed")
            if command == "estop":
                self._mode = GateMode.ESTOP
            elif command == "clear_estop":
                if self._mode == GateMode.ESTOP:
                    self._mode = GateMode.PAUSED
            else:
                if self._mode == GateMode.ESTOP:
                    raise GateConflict("Clear emergency stop before continuing")
                if self._manual_active:
                    raise GateConflict("A manual tool is executing")
                modes = {
                    "run": GateMode.RUN,
                    "pause": GateMode.PAUSED,
                    "step_state": GateMode.STEP_STATE,
                    "step_tool": GateMode.STEP_TOOL,
                }
                if command not in modes:
                    raise ValueError("Unknown gate command")
                if command.startswith("step_") and not (
                    self._mode == GateMode.PAUSED and self._waiting
                ):
                    raise GateConflict("Single stepping requires a parked target")
                self._mode = modes[command]
                self._state_started = self._boundary.get("kind") not in {
                    "StateEnter",
                    None,
                }
                self._tool_started = (
                    command == "step_tool" and self._boundary.get("kind") == "Tick"
                )
                if self._mode in {
                    GateMode.RUN,
                    GateMode.STEP_STATE,
                    GateMode.STEP_TOOL,
                }:
                    self._waiting = False
            self._condition.notify_all()

    def checkpoint(self, kind: str, **context):
        """PreToolUse runs before *any* tool side effect. PostToolUse ends a tool step.

        A state step runs the current state (or admits the pending state) and parks
        before the next StateEnter. A tool step parks immediately after one tool.
        Tick checkpoints allow cooperative pause/estop during longer motions.
        """
        with self._condition:
            self._boundary = {"kind": kind, **context}
            while True:
                if self._closed:
                    self._waiting = False
                    raise GateClosed()
                if not self._manual_active and self._mode not in {
                    GateMode.PAUSED,
                    GateMode.ESTOP,
                }:
                    if self._mode == GateMode.STEP_STATE and kind == "StateEnter":
                        if self._state_started:
                            self._mode = GateMode.PAUSED
                            continue
                        self._state_started = True
                    if self._mode == GateMode.STEP_TOOL:
                        if (kind == "PreToolUse" and self._tool_started) or (
                            kind == "PostToolUse" and self._tool_started
                        ):
                            self._mode = GateMode.PAUSED
                            continue
                        if kind == "PreToolUse":
                            self._tool_started = True
                    self._waiting = False
                    return
                self._waiting = True
                self._condition.notify_all()
                self._condition.wait()

    @contextmanager
    def manual_scope(self):
        with self._condition:
            if (
                self._closed
                or self._mode != GateMode.PAUSED
                or not self._waiting
                or self._manual_active
            ):
                raise GateConflict(
                    "Manual tools require a parked, paused target without emergency stop"
                )
            self._manual_active = True
        try:
            yield
        finally:
            with self._condition:
                self._manual_active = False
                self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
