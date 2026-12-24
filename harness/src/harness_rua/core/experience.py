"""Episode-local, read-only advisory documents. No host skill discovery."""

import hashlib
import json
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from harness_rua.llm.prompt_loader import render
from harness_rua.tools.tier1_core import ToolError

ROOT = Path(__file__).parents[1] / "skills"


class Metadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    level: str = Field(default="related", pattern="^(base|related)$")
    cues: list[str] = []
    capabilities: list[str] = []
    actions: list[str] = []
    features: list[str] = []
    sections: list[str] = []
    children: list[str] = []


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern="^[a-z0-9]+(-[a-z0-9]+)*$")
    description: str = Field(min_length=1, max_length=512)
    metadata: Metadata


def library(root=ROOT):
    entries, texts = {}, {}

    def read(path):
        if path.resolve() != path.absolute() or not path.is_file():
            raise ValueError(f"Invalid skill resource {path}")
        return path.read_text(encoding="utf8").strip()

    for path in sorted(root.glob("*/SKILL.md")):
        start, header, body = read(path).split("---", 2)
        entry = Entry.model_validate(yaml.safe_load(header))
        key = entry.name
        if start or not body.strip() or path.parent.name != key or key in entries:
            raise ValueError(f"Invalid skill {key}")
        entries[key] = entry
        texts[key, "main"] = body.strip()
        for section in entry.metadata.sections:
            if (
                not re.fullmatch("[a-z0-9-]+", section)
                or section in {"results", "main"}
                or (key, section) in texts
            ):
                raise ValueError("Invalid section")
            texts[key, section] = read(path.parent / "references" / (section + ".md"))
    done = set()

    def visit(k, path):
        if k in path or k not in entries:
            raise ValueError(f"Invalid skill dependency {k}")
        if k not in done:
            for child in entries[k].metadata.children:
                visit(child, path | {k})
            done.add(k)

    for k in entries:
        visit(k, set())
    if not any(e.metadata.level == "base" for e in entries.values()):
        raise ValueError("Missing base skill")
    return entries, texts


class Experience:
    def __init__(self, root=ROOT, capabilities=("observation",), limit=6000):
        self.entries, self.texts = library(root)
        self.available = set(capabilities)
        self.limit = limit
        self.history = []
        self.calls = 0
        self.rounds = 0

    def rank(self, engine, messages):
        # Consume only evidence already present in the decision request.
        features = set()
        for part in messages[-1]["content"]:
            text = part.get("text", "")
            if not text.startswith("{"):
                continue
            try:
                scene = json.loads(text)
            except ValueError:
                continue
            if not isinstance(scene, dict) or not isinstance(scene.get("entities"), dict):
                continue
            for key, entity in scene["entities"].items():
                words = set(re.findall(r"[a-z]+", key.lower())) - {
                    "region",
                    "top",
                    "side",
                    "support",
                }
                if not words.intersection(re.findall(r"[a-z]+", engine.world.instruction.lower())):
                    continue
                x, y, _ = entity.get("size", [0, 0, 0])
                if (
                    entity.get("kind") in {"support_region", "container_region"}
                    and 0 < min(x, y) < max(x, y) / 2.4
                ):
                    features.add("elongated_support")
                if (
                    entity.get("push_blockers_to_front_of")
                    and "front of" in engine.world.instruction.lower()
                ):
                    features.add("push_corridor")
        instruction = engine.world.instruction.lower()
        step = (
            next((s for s in engine.world.task_plan if not s.completed), None)
            if engine.state_id != "INIT"
            else None
        )
        scored = {}
        for k, e in self.entries.items():
            m = e.metadata
            hits = [
                c
                for c in m.cues
                if (
                    c in instruction
                    if not c.isascii()
                    else re.search(r"\b" + re.escape(c) + r"\b", instruction)
                )
            ]
            action = bool(step and step.action_desc in m.actions)
            scored[k] = dict(
                hits=hits,
                score=len(hits) + 2 * action + len(features.intersection(m.features)),
                features=sorted(features.intersection(m.features)),
                action=action,
                missing=sorted(set(m.capabilities) - self.available),
            )
        return scored

    def complete(self, engine, messages, purpose, *, refresh=None):
        from harness_rua.core.planning import decision

        scores = self.rank(engine, messages)
        catalog = {
            k: dict(
                description=e.description,
                sections=["main", *e.metadata.sections],
                children=e.metadata.children,
            )
            for k, e in self.entries.items()
            if not scores[k]["missing"]
        }
        docs = []

        def include(k, s, level):
            if (
                k not in catalog
                or s not in catalog[k]["sections"]
                or any(d["id"] == k and d["section"] == s for d in docs)
            ):
                return False
            text = self.texts[k, s]
            if sum(len(d["body"]) for d in docs) + len(text) > self.limit:
                return False
            docs.append(
                dict(
                    id=k,
                    section=s,
                    level=level,
                    version=self.entries[k].metadata.version,
                    sha256=hashlib.sha256(text.encode()).hexdigest(),
                    body=text,
                )
            )
            return True

        for k, e in self.entries.items():
            if e.metadata.level == "base" and not include(k, "main", "L1"):
                raise ToolError("EXC_SKILL_CONTEXT")
        for k in sorted(catalog, key=lambda k: (-scores[k]["score"], k)):
            if scores[k]["score"] and self.entries[k].metadata.level != "base":
                if sum(d["level"] == "L2" for d in docs) >= 2 or not include(k, "main", "L2"):
                    scores[k]["trimmed"] = True
        for key, section in reversed(self.history):
            if not include(key, section, "L3"):
                scores[key]["skipped_duplicate_or_limit"] = True
        # An observed contact failure can supply a case without another model round.
        if purpose == "recovery" and engine.world.failure_memory:
            error = engine.world.failure_memory[-1].get("error")
            if error in {"COLLISION", "TIMEOUT", "EXC_NO_SAFE_CORRIDOR"}:
                for doc in tuple(docs):
                    key = doc["id"]
                    if doc["level"] == "L2" and "experience" in catalog[key]["sections"]:
                        if include(key, "experience", "L3"):
                            scores[key]["symptom"] = error
                        else:
                            scores[key]["skipped_duplicate_or_limit"] = True
        for n in range(self.rounds, 3):
            if engine.token.is_cancelled:
                raise ToolError("TIMEOUT")
            self.calls += 1
            context = dict(
                catalog=catalog,
                documents=docs,
                reads_remaining=2 - n,
                scene_version=engine.world.scene_version,
            )
            if refresh:
                messages = refresh(n)
            payload = (
                render("reasoning_skills" if n < 2 else "final_decision")
                + "\n"
                + json.dumps(context, ensure_ascii=False)
            )
            last = {
                **messages[-1],
                "content": [*messages[-1]["content"], dict(type="text", text=payload)],
            }
            audit = dict(
                request=self.calls,
                call_seq=getattr(engine.llm, "calls", 0) + 1,
                documents=docs,
                scores=scores,
            )
            decision(engine, purpose, "skill_context", **audit)
            result = engine.llm.complete([*messages[:-1], last], purpose=purpose)
            request = result.get("read_skill")
            if "read_skill" not in result:
                ids = {d["id"] for d in docs}
                refs = result.get("skill_refs") or []
                if not isinstance(refs, list) or not all(
                    isinstance(k, str) and k in ids for k in refs
                ):
                    raise ToolError("EXC_INVALID_SKILL_REFERENCE")
                decision(
                    engine,
                    purpose,
                    "skill_response",
                    request=self.calls,
                    reasoning_skill_ids=sorted(ids),
                    references=refs,
                    rejected=result.get("rejected_skills"),
                )
                steps = result.get("task_plan") or result.get("remaining_steps") or []
                if result.get("decision") == "stop" and purpose == "init_plan":
                    raise ToolError("EXC_SKILL_STOP", str(result.get("reason", "")))
                if any("required_constraints" in x for x in [result, *steps]):
                    raise ToolError("EXC_UNSUPPORTED_CONSTRAINT")
                return result
            valid = (
                n < 2
                and len(result) == 1
                and isinstance(request, dict)
                and set(request) == {"id", "section"}
                and all(isinstance(v, str) for v in request.values())
                and include(request["id"], request["section"], "L3")
            )
            decision(
                engine,
                purpose,
                "skill_read" if valid else "skill_denied",
                request=self.calls,
                read=request,
            )
            if not valid:
                raise ToolError("EXC_SKILL_READ")
            from .autonomy import charge

            charge(engine)
            self.rounds += 1
            self.history.append((request["id"], request["section"]))
