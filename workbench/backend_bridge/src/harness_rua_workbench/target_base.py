"""Five-method adapter. No harness imports, web types, or simulator dependency."""

from abc import ABC, abstractmethod
from threading import Event
from typing import Any

from .protocol import CameraFramePacket, LiveSessionSnapshot, WorkbenchManifest
from .step_gate import StepGate


class TargetGuardError(ValueError):
    """Tool denied by the active state permissions."""


class BaseDebugTarget(ABC):
    @abstractmethod
    def get_manifest(self) -> WorkbenchManifest: ...

    @abstractmethod
    def get_snapshot(self) -> LiveSessionSnapshot: ...

    @abstractmethod
    def get_camera_frame(self, camera_id: str) -> CameraFramePacket: ...

    @abstractmethod
    def invoke_tool(
        self, name: str, arguments: dict[str, Any], *, bypass_state_guard: bool = False
    ) -> dict: ...

    @abstractmethod
    def run(self, gate: StepGate, stop_event: Event) -> None:
        """Start a fresh episode, honoring StateEnter/PreToolUse/PostToolUse gates.

        All blocking execution belongs to this worker. Restarting run resets the
        target. Honor stop_event and gate.close(), including in long operations.
        Snapshot/camera methods must remain safe while this worker is parked.
        """
