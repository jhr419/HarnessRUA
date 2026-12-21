"""Own the optional live worker independently of FastAPI and its asyncio loop."""

from __future__ import annotations

from threading import Event, RLock, Thread

from .protocol import LiveSessionSnapshot
from .step_gate import GateClosed, GateConflict, GateMode, StepGate
from .target_base import BaseDebugTarget


class LiveSession:
    def __init__(self, target: BaseDebugTarget):
        self.target = target
        self.gate = StepGate()
        self._stop = Event()
        self._emergency_stop = Event()
        self._operations = RLock()
        self._thread: Thread | None = None
        self._error: str | None = None
        self._finished = False

    def start(self):
        with self._operations:
            if self._thread and self._thread.is_alive():
                return
            self._finished = False
            self._error = None
            if self._emergency_stop.is_set():
                self.gate.control("estop")
            gate, stop = self.gate, self._stop

            def worker():
                try:
                    self.target.run(gate, stop)
                except GateClosed:
                    pass
                except Exception as exc:  # noqa: BLE001 - isolate third-party target failures
                    self._error = f"{type(exc).__name__}: {exc}"
                finally:
                    self._finished = True

            self._thread = Thread(target=worker, name="rua-live-target", daemon=True)
            self._thread.start()
            if not self.gate.wait_until_parked(timeout=2) and not self._finished:
                self.close()
                raise GateConflict("Live target did not reach its initial breakpoint")

    def close(self):
        with self._operations:
            self._stop.set()
            self.gate.close()
            if self._thread:
                self._thread.join(timeout=3)
                if self._thread.is_alive():
                    raise GateConflict("Live target failed to stop cooperatively")

    def control(self, command: str):
        # Emergency stop must not queue behind a manual call or session reset.
        if command == "estop":
            self._emergency_stop.set()
            try:
                self.gate.control(command)
            except GateConflict:
                # A reset may be between closing the old gate and starting the new.
                # The session latch is applied before the new worker is launched.
                pass
            return self.snapshot()
        with self._operations:
            if command == "reset":
                if self._emergency_stop.is_set() or self.gate.mode == GateMode.ESTOP:
                    raise GateConflict("Clear emergency stop before reset")
                self.close()
                self.gate = StepGate()
                self._stop = Event()
                self.start()
            else:
                if command == "clear_estop":
                    self._emergency_stop.clear()
                if self._finished and command in {"run", "step_state", "step_tool"}:
                    raise GateConflict("Episode ended; reset before continuing")
                self.gate.control(command)
            return self.snapshot()

    def invoke(self, name: str, arguments: dict, bypass_state_guard: bool):
        with self._operations, self.gate.manual_scope():
            if self._emergency_stop.is_set():
                raise GateConflict("Clear emergency stop before invoking tools")
            return self.target.invoke_tool(
                name, arguments, bypass_state_guard=bypass_state_guard
            )

    def snapshot(self) -> LiveSessionSnapshot:
        snapshot = self.target.get_snapshot()
        gate = self.gate.snapshot()
        estop = self._emergency_stop.is_set() or gate["mode"] == "ESTOP"
        status = (
            "estopped"
            if estop
            else "error"
            if self._error
            else "stopped"
            if self._finished
            else "paused"
            if gate["waiting"] and gate["mode"] == "PAUSED"
            else "running"
        )
        return snapshot.model_copy(
            update={
                "status": status,
                "estop": estop,
                "error": self._error,
                "gate": gate,
            }
        )
