"""Python adapter contract and offline deterministic fixture."""

from abc import ABC, abstractmethod
from copy import deepcopy

from harness_rua.core.catalog import REGISTERED, Result


class RobotAdapter(ABC):
    @abstractmethod
    def initialize(self, config): ...
    @abstractmethod
    def reset(self, task): ...
    @abstractmethod
    def get_tools(self): ...
    @abstractmethod
    def observe(self): ...
    @abstractmethod
    def close(self): ...


class ScriptedAdapter(RobotAdapter):
    def __init__(self, receipts=()):
        self.initialize({})
        self.reset("")
        self.receipts = list(receipts)

    def initialize(self, config):
        self.mode = config.get("mode", "obs")

    def reset(self, task):
        self.task = task
        self.calls = []
        self.robot = {"held": None}
        self.scene = {}
        self.images = []

    def get_tools(self):
        return {n: self.execute for n in REGISTERED if n not in ("read_skill", "search_skills")}

    def observe(self):
        return dict(robot=deepcopy(self.robot), scene=deepcopy(self.scene), images=self.images)

    def execute(self, name, args, context):
        self.calls.append((name, args))
        if self.receipts:
            result = self.receipts.pop(0)
            self.robot.update(result.measured.get("robot", {}))
            return result
        if REGISTERED[name][0] == "read_only":
            return Result(status="success", model_view=args)
        target = args["target"]
        changes = {}
        if name == "pick":
            self.robot["held"] = target
        elif name in ("pick_place", "place"):
            changes[self.robot["held"] or target] = args.get("destination", target)
            self.robot["held"] = None
        elif name not in ("move", "observe_from"):
            changes[target] = name
        different = [k for k, v in changes.items() if self.scene.get(k) != v]
        self.scene.update(changes)
        return Result(
            status="success",
            model_view=changes,
            resolved=args,
            measured={"robot": dict(self.robot)},
            state_updates={"robot_changed": True, "changed_entities": different},
        )

    def close(self):
        pass
