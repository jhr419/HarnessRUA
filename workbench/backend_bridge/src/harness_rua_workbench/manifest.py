"""Normalize producer manifests and infer missing schema from observed events only."""
from __future__ import annotations

from typing import Any

from .protocol import WorkbenchManifest


def observed_schema(value: Any) -> dict:
    if value is None:
        return {"type": "null"}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if isinstance(value, dict):
        return {"type": "object", "properties": {k: observed_schema(v) for k, v in value.items()}}
    if isinstance(value, list):
        choices = []
        for item in value:
            schema = observed_schema(item)
            if schema not in choices:
                choices.append(schema)
        return {"type": "array", "items": choices[0] if len(choices) == 1 else
                {"anyOf": choices} if choices else {}}
    return {"type": "string"}


def merge_schema(left: dict, right: dict) -> dict:
    if left == right:
        return left
    if left.get("type") == right.get("type") == "object":
        props = dict(left.get("properties", {}))
        for key, value in right.get("properties", {}).items():
            props[key] = merge_schema(props[key], value) if key in props else value
        return {"type": "object", "properties": props}
    options = left.get("anyOf", [left]).copy()
    for choice in right.get("anyOf", [right]):
        if choice not in options:
            options.append(choice)
    return {"anyOf": options}


def normalize_manifest(raw: dict, uid: str, events: list[dict], frames: list, cameras: list[str]):
    states, tools, exceptions, camera_specs = {}, {}, {}, {}
    inferred = not bool(raw)
    for item in raw.get("states", []):
        spec = {"state_id": item} if isinstance(item, str) else dict(item)
        states[spec["state_id"]] = spec
    for item in raw.get("tools", raw.get("tools_schema", [])):
        spec = dict(item.get("function", item))
        tools[spec["name"]] = spec
    for item in raw.get("exceptions", []):
        spec = {"tier_id": item} if isinstance(item, str) else dict(item)
        exceptions[spec["tier_id"]] = spec
    for item in raw.get("cameras", []):
        spec = {"camera_id": item} if isinstance(item, str) else dict(item)
        camera_specs[spec["camera_id"]] = spec
    for camera in cameras:
        camera_specs.setdefault(camera, {"camera_id": camera})
    previous = None
    current_state = None
    for event in events:
        state = event.get("state_id")
        if state:
            if state not in states:
                states[state] = {"state_id": state}
                inferred = True
            current_state = state
        if event.get("type") == "StateEnterEvent" and state:
            states[state].setdefault("is_checkpoint", event.get("is_checkpoint", False))
            if previous and previous != state:
                destinations = states[previous].setdefault("transitions", [])
                if state not in destinations:
                    destinations.append(state)
            previous = state
        if event.get("type") == "ExceptionEscalationEvent":
            for level in (event.get("from_level"), event.get("to_level")):
                if level:
                    exceptions.setdefault(level, {"tier_id": level})
            level = event.get("to_level")
            if level in states:
                states[level].setdefault("is_recovery", True)
        if event.get("purpose") == "recovery" and current_state:
            states[current_state].setdefault("is_recovery", True)
        if event.get("type") == "EpisodeEndEvent" and event.get("harness_done") and current_state:
            states[current_state].setdefault("is_terminal", True)
        call = event.get("call", {})
        name = call.get("name")
        if name:
            schema = observed_schema(call.get("arguments", {}))
            if name not in tools:
                tools[name] = {"name": name, "parameters": schema, "inferred": True}
                inferred = True
            elif tools[name].get("inferred"):
                tools[name]["parameters"] = merge_schema(tools[name]["parameters"], schema)
            if state:
                names = states[state].setdefault("allowed_tools", [])
                if name not in names:
                    names.append(name)
        snapshot = event.get("snapshot", {})
        camera = snapshot.get("active_camera")
        if camera:
            camera_specs.setdefault(camera, {"camera_id": camera})
    for frame in frames:
        if frame.state_id and frame.state_id not in states:
            states[frame.state_id] = {"state_id": frame.state_id}
            inferred = True
    return WorkbenchManifest.model_validate({
        **raw, "protocol_version": 2, "episode_uid": uid, "states": list(states.values()),
        "tools": list(tools.values()), "exceptions": list(exceptions.values()),
        "cameras": list(camera_specs.values()), "inferred": inferred,
    })
