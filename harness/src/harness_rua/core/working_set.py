"""Bounded episode context and immutable evidence snapshots."""

import hashlib
import json
from pathlib import Path

from harness_rua.core.catalog import ROOT
from harness_rua.core.experience import library
from harness_rua.llm.client import image_part
from harness_rua.llm.redaction import redact


def encode(data):
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def clip(value, limit):
    return encode(value)[:limit].decode(errors="ignore")


def compact(value):
    if isinstance(value.get("candidates"), list) and len(value["candidates"]) > 5:
        value = {**value, "candidates": value["candidates"][:5], "truncated": True}
    if len(encode(value)) <= 1500:
        return value
    out = {"truncated": True}

    def retain(data):
        if isinstance(data, list):
            for item in data:
                retain(item)
        if isinstance(data, dict):
            for key, item in data.items():
                if (
                    key
                    in (
                        "conflict",
                        "first_conflict",
                        "uncertainty",
                        "unknown",
                        "phase",
                        "verdict",
                        "clearance",
                        "candidate_id",
                    )
                    and key not in out
                ):
                    candidate = {**out, key: item if len(encode(item)) < 250 else clip(item, 200)}
                    if len(encode(candidate)) <= 1250:
                        out.update(candidate)
                retain(item)

    retain(value)
    for key, item in value.items():
        if key in out:
            continue
        if len(encode({**out, key: item})) <= 1500:
            out[key] = item
        elif isinstance(item, list):
            items = []
            for v in item[:5]:
                if len(encode({**out, key: [*items, v]})) > 1500:
                    break
                items.append(v)
            if items:
                out[key] = items
    return out


class Store:
    def __init__(self, world, path):
        self.world = world
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.records = {}
        self.cache = {}

    def blob(self, value):
        raw = encode(redact(value))
        digest = hashlib.sha256(raw).hexdigest()
        path = self.path / (digest + ".json")
        if not path.exists():
            path.write_bytes(raw)
        return digest

    def versions(self, deps):
        w = self.world
        return {
            d: getattr(w, d + "_version")
            if d in ("observation", "scene", "robot")
            else max(w.entity_versions.get(d, 0), w.entity_versions.get("*", 0))
            for d in deps
        }

    def save(self, kind, value, deps=(), view=None):
        key = f"e{len(self.records) + 1}"
        entry = dict(kind=kind, versions=self.versions(deps), hash=self.blob(value), view=view)
        self.records[key] = entry
        with (self.path / "index.jsonl").open("ab") as f:
            f.write(encode(redact({key: entry})) + b"\n")
        return key

    def valid(self, key):
        rec = self.records.get(key)
        return bool(rec and rec["versions"] == self.versions(rec["versions"]))

    def load(self, key):
        return json.loads((self.path / (self.records[key]["hash"] + ".json")).read_bytes())


class Reading:
    def __init__(self, instruction, features, enabled):
        self.entries, self.texts = library() if enabled else ({}, {})
        self.scores = {}
        self.delivered = {}
        self.index = {}
        for key, e in self.entries.items():
            m = e.metadata
            score = sum(c.lower() in instruction.lower() for c in m.cues + m.actions) + sum(
                f in features for f in m.features
            )
            self.scores[key] = score if set(m.capabilities) <= {"observation", *features} else 0
            self.index[key] = dict(description=e.description, sections=m.sections)
        top = sorted(
            (k for k in self.scores if self.scores[k] and k != "plan-from-release"),
            key=lambda k: (-self.scores[k], -len(self.entries[k].metadata.children), k),
        )[:2]
        self.initial = [self.read(k) for k in ["plan-from-release", *top]] if enabled else []

    def read(self, skill, section="main"):
        text = self.texts[skill, section]
        data = dict(
            skill=skill,
            section=section,
            version=self.entries[skill].metadata.version,
            hash=hashlib.sha256(text.encode()).hexdigest(),
        )
        self.delivered[skill, section] = data
        return dict(**data, text=text)

    def search(self, query):
        return {
            k: v
            for k, v in self.index.items()
            if query.lower() in (k + " " + v["description"]).lower()
        }


class ContextBuilder:
    # Conservative UTF-8 byte budgeting. Reserve 1024 estimated tokens per image.
    def __init__(self, world, tools, reading, store):
        self.world, self.store = world, store
        self.history = []
        self.prefix = (
            (ROOT / "prompts/agent.md").read_text()
            + tools
            + "\n"
            + encode(
                dict(instruction=world.instruction, skills=reading.index, initial=reading.initial)
            ).decode()
        )
        if len(self.prefix.encode()) > 15000:
            raise ValueError("static context over budget")

    def build(self, observation, images, feedback):
        w = self.world
        old = [
            f"{i + 1} {item['action']} {item['status']}" for i, item in enumerate(self.history[:-5])
        ]
        history = dict(
            plan=w.plan_notes,
            failures=[
                {
                    **f,
                    "request": {
                        k: v for k, v in f["request"].items() if k in ("name", "arguments")
                    },
                    "scene": clip(f["scene"], 350),
                }
                for f in w.failed_attempts[-4:]
            ],
            recent=self.history[-5:],
            milestones=old,
        )
        evidence = {
            k: v["view"]
            for k, v in reversed(list(self.store.records.items()))
            if v["view"] is not None and self.store.valid(k)
        }
        now = dict(
            observation=observation,
            feedback=feedback,
            robot=w.robot,
            scene=w.scene,
            versions=self.store.versions(["robot", "scene", "observation"]),
        )
        zones = [history, evidence, now]

        def estimate():
            sizes = [(len(self.prefix.encode()) + 2) // 3] + [
                (len(encode(x)) + 2) // 3 for x in zones
            ]
            sizes[-1] += 1024 * len(images)
            return sizes

        before = estimate()
        for key in ("milestones", "failures", "recent"):
            while len(encode(history)) > 12000 and history[key]:
                history[key].pop(0)
        while len(encode(evidence)) > 15000:
            evidence.pop(next(reversed(evidence)))
        for key in ("scene", "robot", "feedback"):
            if len(encode(now)) > 8800:
                now[key] = compact(now[key])
        if any(a > b for a, b in zip(estimate(), [5000, 4000, 5000, 5000])):
            raise ValueError("context over budget")
        content = [{"type": "text", "text": encode(d).decode()} for d in zones]
        content.extend(image_part(i) for i in images[:2])
        return [
            {"role": "system", "content": self.prefix},
            {"role": "user", "content": content},
        ], dict(before=before, after=estimate())
