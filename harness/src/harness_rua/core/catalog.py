"""Episode-static Python tools. Effect and input schema belong to the implementation."""

import inspect
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model

ROOT = Path(__file__).parents[1]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Strategy(Strict):
    part: Text | None = None
    approach: Text | None = None
    contact: Text | None = None
    relation: Text | None = None
    alignment: Text | None = None
    direction: Text | None = None
    withdrawal: Text | None = None


class Result(Strict):
    status: Literal["success", "partial", "failed", "unknown", "error", "cancelled"]
    model_view: dict
    state_updates: dict = Field(default_factory=dict)
    audit_ref: str = ""
    resolved: dict = Field(default_factory=dict)
    measured: dict = Field(default_factory=dict)


class Call(Strict):
    name: Text
    arguments: dict = Field(default_factory=dict)


class Action(Strict):
    kind: Literal["call_tools", "finish", "stop"]
    calls: list[Call] = Field(default_factory=list, max_length=4)


class Decision(Strict):
    thought: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=900)]
    plan_notes: list[Text] | None = Field(default=None, max_length=16)
    skill_refs: list[Text] = Field(default_factory=list)
    evidence_refs: list[Text] = Field(default_factory=list)
    alternatives: list[Text] = Field(default_factory=list)
    rejected_reasons: list[Text] = Field(default_factory=list)
    action: Action


REGISTERED = {}


def register(*names, effect="read_only"):
    def decorate(fn):
        for name in names:
            if name in REGISTERED or effect not in ("read_only", "physical"):
                raise ValueError(name)
            fields = {
                p.name: (p.annotation, ... if p.default is p.empty else p.default)
                for p in inspect.signature(fn).parameters.values()
            }
            REGISTERED[name] = (effect, create_model(name, __base__=Strict, **fields), fn)
        return fn

    return decorate


@register("locate_entity", "inspect_object_geometry", "inspect_region_geometry")
def inspect_target(target: Text):
    return {"target": target}


@register("inspect_view")
def inspect_view(camera: Text, target: Text | None = None):
    return locals()


@register("check_attachment")
def attachment(target: Text | None = None):
    return locals()


@register("propose_candidates", "check_action_feasibility")
def trial(
    operation: Literal[
        "pick_place", "pick", "place", "move", "open", "close", "push", "pull", "press", "turn"
    ],
    target: Text,
    destination: Text | None = None,
    strategy: Strategy | None = None,
):
    return locals()


@register("inspect_candidate")
def inspect_candidate(candidate_id: Text):
    return locals()


@register("search_skills")
def search(query: Text):
    return locals()


@register("read_skill")
def read(skill: Text, section: Text = "main"):
    return locals()


@register("pick_place", effect="physical")
def transfer(
    target: Text,
    destination: Text,
    strategy: Strategy | None = None,
    candidate_id: Text | None = None,
):
    return locals()


@register(
    "pick",
    "place",
    "move",
    "open",
    "close",
    "push",
    "pull",
    "press",
    "turn",
    "observe_from",
    effect="physical",
)
def operate(
    target: Text,
    destination: Text | None = None,
    strategy: Strategy | None = None,
    candidate_id: Text | None = None,
):
    return locals()


def catalog(handlers, mode, config=None):
    groups = yaml.safe_load(Path(config or ROOT / "configs/agent.yaml").read_text())
    docs = dict(
        line.split(" | ", 1) for line in (ROOT / "prompts/agent_tools.md").read_text().splitlines()
    )
    declared = [n for group in ("base", "geometry", "skills") for n in groups[group]]
    if (
        set(declared) != set(REGISTERED)
        or len(declared) != len(REGISTERED)
        or set(docs) != set(REGISTERED)
        or mode not in ("M00", "M01", "M10", "M11")
    ):
        raise ValueError("Invalid catalog or experiment")
    names = (
        groups["base"]
        + (groups["geometry"] if mode[2] == "1" else [])
        + (groups["skills"] if mode[1] == "1" else [])
    )
    enabled = {
        n: handlers[n] for n in names if n in handlers and n not in groups.get("disabled", [])
    }
    lines = []
    for n in enabled:
        effect, schema, _ = REGISTERED[n]
        args = ",".join(
            k + ("" if v.is_required() else "?") for k, v in schema.model_fields.items()
        )
        lines.append(f"{n}({args}) {effect} {docs[n]}")
    return enabled, "\n".join(lines)
